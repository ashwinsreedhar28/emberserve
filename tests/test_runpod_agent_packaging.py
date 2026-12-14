"""Unit tests for Runpod Serverless/Hub agentic packaging, MEMLOCK L2 fallback, and SVReg calibrator CLI."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from emberserve.cli import build_parser
from emberserve.config import MLAConfig, ModelConfig
from emberserve.kv.cache import PagedKVCache, PagedLatentCache
from emberserve.kv.l2_cache import HostKVCache
from emberserve.steering import load_steering_profiles_safetensors

ROOT = Path(__file__).resolve().parents[1]
GIB = 1 << 30


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_qwen2_7b_config(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "vocab_size": 152064,
                "hidden_size": 3584,
                "intermediate_size": 18944,
                "num_hidden_layers": 28,
                "num_attention_heads": 28,
                "num_key_value_heads": 4,
                "max_position_embeddings": 32768,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "eos_token_id": 151645,
            }
        ),
        encoding="utf-8",
    )


def _write_moonlight_mla_config(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v3",
                "vocab_size": 163840,
                "hidden_size": 2048,
                "intermediate_size": 11264,
                "num_hidden_layers": 27,
                "num_attention_heads": 16,
                "num_key_value_heads": 16,
                "kv_lora_rank": 512,
                "q_lora_rank": None,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "moe_intermediate_size": 1408,
                "n_routed_experts": 64,
                "num_experts_per_tok": 6,
                "n_shared_experts": 2,
                "first_k_dense_replace": 1,
                "eos_token_id": 163586,
            }
        ),
        encoding="utf-8",
    )


def test_host_kv_cache_memlock_fallback_and_exact_fp8_roundtrip(monkeypatch) -> None:
    gqa_cfg = ModelConfig.tiny(
        num_hidden_layers=3,
        hidden_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    n_blk, bs = 8, 16

    # 1. Verify force_pin_failure triggers clean RuntimeWarning, unpinned fallback, and exact FP8 parity.
    with pytest.warns(RuntimeWarning, match="falling back to pageable host DRAM"):
        host_fb = HostKVCache(
            gqa_cfg,
            num_blocks=n_blk,
            block_size=bs,
            l1_device="cpu",
            l1_dtype=torch.float16,
            host_kv_dtype="fp8",
            force_pin_failure=True,
        )
    assert host_fb.pin_requested is True
    assert host_fb.pin is False
    assert host_fb.pin_fallback_unpinned is True
    assert len(host_fb.k_host) == 3 and len(host_fb.v_host) == 3
    assert len(host_fb.k_mean) == 3 and len(host_fb.k_scale) == 3 and len(host_fb.v_scale) == 3
    assert all(not t.is_pinned() for t in host_fb.k_host + host_fb.v_host)

    host_ref = HostKVCache(
        gqa_cfg,
        num_blocks=n_blk,
        block_size=bs,
        l1_device="cpu",
        l1_dtype=torch.float16,
        host_kv_dtype="fp8",
    )
    assert host_ref.pin_requested is False
    assert host_ref.pin_fallback_unpinned is False

    torch.manual_seed(123)
    l1_fb = PagedKVCache(gqa_cfg, num_blocks=n_blk, block_size=bs, device="cpu", dtype=torch.float16)
    l1_ref = PagedKVCache(gqa_cfg, num_blocks=n_blk, block_size=bs, device="cpu", dtype=torch.float16)
    k_src = (torch.randn(n_blk, bs, 2, 64) * 2.5 + 12.0).to(torch.float16)
    v_src = (torch.randn(n_blk, bs, 2, 64) * 1.4).to(torch.float16)
    for layer in range(3):
        l1_fb.k_cache[layer].copy_(k_src)
        l1_fb.v_cache[layer].copy_(v_src)
        l1_ref.k_cache[layer].copy_(k_src)
        l1_ref.v_cache[layer].copy_(v_src)

    pairs = [(n_blk - 1 - i, i) for i in range(n_blk)]
    host_fb.spill_blocks(l1_fb, pairs)
    host_ref.spill_blocks(l1_ref, pairs)
    l1_fb.reset()
    l1_ref.reset()

    host_fb.begin_prefetch(l1_fb, pairs, pipelined=True)
    host_fb.end_prefetch(l1_fb)
    host_ref.begin_prefetch(l1_ref, pairs, pipelined=True)
    host_ref.end_prefetch(l1_ref)

    for layer in range(3):
        assert torch.equal(l1_fb.k_cache[layer], l1_ref.k_cache[layer])
        assert torch.equal(l1_fb.v_cache[layer], l1_ref.v_cache[layer])
        assert torch.allclose(l1_fb.k_cache[layer].float(), k_src.float(), atol=0.35, rtol=0.08)
        assert torch.allclose(l1_fb.v_cache[layer].float(), v_src.float(), atol=0.35, rtol=0.08)

    # 2. Verify mid-allocation cudaErrorMemoryAllocation on MLA via _alloc_host_slab monkeypatch.
    mla_cfg = ModelConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        attention_bias=False,
        model_type="deepseek_v3",
        mla=MLAConfig(
            q_lora_rank=None,
            kv_lora_rank=32,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=16,
        ),
    )
    orig_alloc = HostKVCache._alloc_host_slab
    calls = {"pinned_attempts": 0}

    def flaky_alloc(self: HostKVCache, shape, dtype, *, fill_one: bool = False):
        if self.pin:
            calls["pinned_attempts"] += 1
            if calls["pinned_attempts"] >= 2:
                raise RuntimeError("cudaErrorMemoryAllocation: out of RLIMIT_MEMLOCK")
            return torch.zeros(shape, dtype=dtype, pin_memory=False)
        return orig_alloc(self, shape, dtype, fill_one=fill_one)

    monkeypatch.setattr(HostKVCache, "_alloc_host_slab", flaky_alloc)
    with pytest.warns(RuntimeWarning, match="cudaErrorMemoryAllocation"):
        mla_host = HostKVCache(
            mla_cfg,
            num_blocks=4,
            block_size=8,
            l1_device="cpu",
            l1_dtype=torch.bfloat16,
            host_kv_dtype="fp8",
            pin_memory=True,
        )
    assert calls["pinned_attempts"] == 2
    assert mla_host.pin_requested is True
    assert mla_host.pin is False
    assert mla_host.pin_fallback_unpinned is True

    mla_l1 = PagedLatentCache(mla_cfg, num_blocks=4, block_size=8, device="cpu", dtype=torch.bfloat16)
    lat_src = torch.randn(4, 8, 40, dtype=torch.bfloat16)
    mla_l1.latent[0].copy_(lat_src)
    mla_l1.latent[1].copy_(lat_src * 0.5)
    mla_host.spill_blocks(mla_l1, [(1, 2)])
    mla_l1.reset()
    mla_host.begin_prefetch(mla_l1, [(2, 0)], pipelined=False)
    assert torch.allclose(mla_l1.latent[0][0].float(), lat_src[1].float(), atol=0.25, rtol=0.1)


def test_cgroup_ram_sizing_and_serve_command_agent_mode(tmp_path, monkeypatch, capsys) -> None:
    main = _load_module("runpod_main", ROOT / "deploy" / "runpod" / "main.py")

    qwen_dir = tmp_path / "qwen7b"
    mla_dir = tmp_path / "moonlight"
    _write_qwen2_7b_config(qwen_dir)
    _write_moonlight_mla_config(mla_dir)

    qwen_cfg = ModelConfig.from_hf_dir(qwen_dir)
    mla_cfg = ModelConfig.from_hf_dir(mla_dir)

    # Exact per-block byte parity against HostKVCache across GQA/MLA and FP16/FP8.
    for cfg in (qwen_cfg, mla_cfg):
        for h_dt in ("fp16", "fp8"):
            expected = HostKVCache(
                cfg,
                num_blocks=1,
                block_size=256,
                l1_device="cpu",
                l1_dtype=torch.float16,
                host_kv_dtype=h_dt,
            ).bytes_per_block_all_layers()
            actual = main._host_kv_bytes_per_block(
                cfg, dtype_str="float16", block_size=256, host_kv_dtype=h_dt
            )
            assert actual == expected
        fp16_b = main._host_kv_bytes_per_block(
            cfg, dtype_str="float16", block_size=256, host_kv_dtype="fp16"
        )
        fp8_b = main._host_kv_bytes_per_block(
            cfg, dtype_str="float16", block_size=256, host_kv_dtype="fp8"
        )
        assert fp8_b / fp16_b == pytest.approx(0.5078125, rel=1e-6)

    # Mock 32 GiB container cgroup (2 GiB used -> 30 GiB available; 30% reserve = 9.6 GiB -> 20.4 GiB usable).
    cg_max = tmp_path / "memory.max"
    cg_cur = tmp_path / "memory.current"
    meminfo = tmp_path / "meminfo"
    cg_max.write_text(str(32 * GIB), encoding="utf-8")
    cg_cur.write_text(str(2 * GIB), encoding="utf-8")
    meminfo.write_text(
        f"MemTotal: {(256 * GIB) // 1024} kB\nMemAvailable: {(200 * GIB) // 1024} kB\n",
        encoding="utf-8",
    )
    # Also simulate a tight 64 MiB RLIMIT_MEMLOCK to confirm blocks are NOT clamped to MEMLOCK.
    monkeypatch.setattr(main.resource, "getrlimit", lambda _r: (64 * 1024 * 1024, 64 * 1024 * 1024))

    budget = main.detect_host_ram_budget_bytes(
        cgroup_max_path=cg_max,
        cgroup_cur_path=cg_cur,
        meminfo_path=meminfo,
    )
    assert budget["cgroup_limited"] is True
    assert budget["limit_bytes"] == 32 * GIB
    assert budget["available_container_bytes"] == 30 * GIB
    assert budget["memlock_unlimited"] is False
    assert budget["memlock_bytes"] == 64 * 1024 * 1024
    expected_usable = 30 * GIB - int(0.30 * (32 * GIB))
    assert budget["usable_l2_bytes"] == expected_usable

    n_qwen = main.compute_host_kv_blocks(
        qwen_dir,
        dtype_str="float16",
        block_size=256,
        host_kv_dtype="fp8",
        host_kv_gb="auto",
        cgroup_max_path=cg_max,
        cgroup_cur_path=cg_cur,
        meminfo_path=meminfo,
    )
    err_note = capsys.readouterr().err
    assert "exceeds RLIMIT_MEMLOCK" in err_note
    qwen_fp8_b = main._host_kv_bytes_per_block(
        qwen_cfg, dtype_str="float16", block_size=256, host_kv_dtype="fp8"
    )
    assert n_qwen == expected_usable // qwen_fp8_b
    assert 2500 <= n_qwen <= 3200
    assert n_qwen * qwen_fp8_b <= expected_usable

    n_mla = main.compute_host_kv_blocks(
        mla_dir,
        dtype_str="bfloat16",
        block_size=256,
        host_kv_dtype="fp8",
        host_kv_gb="auto",
        cgroup_max_path=cg_max,
        cgroup_cur_path=cg_cur,
        meminfo_path=meminfo,
    )
    mla_fp8_b = main._host_kv_bytes_per_block(
        mla_cfg, dtype_str="bfloat16", block_size=256, host_kv_dtype="fp8"
    )
    assert n_mla == expected_usable // mla_fp8_b
    assert 5000 <= n_mla <= 5800
    assert n_mla * mla_fp8_b <= expected_usable
    capsys.readouterr()

    # Wire detect_host_ram_budget_bytes into serve_command for AGENT_MODE=1 checks.
    for key in (
        "AGENT_MODE",
        "PREFIX_CACHING",
        "ENABLE_DAG_EVICTION",
        "HOST_KV_DTYPE",
        "HOST_KV_GB",
        "NUM_HOST_BLOCKS",
        "LAYER_PIPELINED_PREFETCH",
        "STEERING_PROFILES",
        "EXTRA_SERVE_ARGS",
    ):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setattr(main, "detect_host_ram_budget_bytes", lambda: budget)

    # AGENT_MODE unset -> legacy defaults unchanged.
    base_cmd = main.serve_command(str(qwen_dir))
    assert "--enable-prefix-caching" not in base_cmd
    assert "--enable-dag-eviction" not in base_cmd
    assert "--num-host-blocks" not in base_cmd
    assert "--host-kv-dtype" not in base_cmd

    # AGENT_MODE=1 + missing STEERING_PROFILES -> sets agentic flags and warns gracefully on stderr.
    missing_steer = tmp_path / "runpod-volume" / "missing_profiles.safetensors"
    monkeypatch.setenv("AGENT_MODE", "1")
    monkeypatch.setenv("LAYER_PIPELINED_PREFETCH", "auto")
    monkeypatch.setenv("STEERING_PROFILES", str(missing_steer))

    agent_cmd = main.serve_command(str(qwen_dir))
    stderr_out = capsys.readouterr().err
    assert f"[worker] warning: STEERING_PROFILES={missing_steer} not found, starting without steering profiles" in stderr_out
    assert "--steering-profiles" not in agent_cmd
    assert "--enable-prefix-caching" in agent_cmd
    assert "--enable-dag-eviction" in agent_cmd
    assert agent_cmd[agent_cmd.index("--num-host-blocks") + 1] == str(n_qwen)
    assert agent_cmd[agent_cmd.index("--host-kv-dtype") + 1] == "fp8"
    assert agent_cmd[agent_cmd.index("--layer-pipelined-prefetch") + 1] == "auto"

    # Existing STEERING_PROFILES file + explicit env overrides win over AGENT_MODE defaults.
    present_steer = tmp_path / "profiles.safetensors"
    present_steer.write_bytes(b"stub")
    monkeypatch.setenv("STEERING_PROFILES", str(present_steer))
    monkeypatch.setenv("NUM_HOST_BLOCKS", "512")
    monkeypatch.setenv("HOST_KV_DTYPE", "fp16")
    monkeypatch.setenv("ENABLE_DAG_EVICTION", "0")

    override_cmd = main.serve_command(str(qwen_dir))
    assert "--enable-dag-eviction" not in override_cmd
    assert override_cmd[override_cmd.index("--num-host-blocks") + 1] == "512"
    assert override_cmd[override_cmd.index("--host-kv-dtype") + 1] == "fp16"
    assert override_cmd[override_cmd.index("--steering-profiles") + 1] == str(present_steer)

    # Full CLI parser round-trip check.
    parsed = build_parser().parse_args(override_cmd[override_cmd.index("emberserve.cli") + 1 :])
    assert parsed.num_host_blocks == 512
    assert parsed.host_kv_dtype == "fp16"
    assert parsed.enable_prefix_caching is True
    assert parsed.enable_dag_eviction is False
    assert parsed.steering_profiles == str(present_steer)


def test_runpod_hub_and_tests_json_schema_and_readme_no_em_dash() -> None:
    hub_path = ROOT / ".runpod" / "hub.json"
    tests_path = ROOT / ".runpod" / "tests.json"
    assert hub_path.is_file() and tests_path.is_file()

    hub = json.loads(hub_path.read_text(encoding="utf-8"))
    assert hub["type"] == "serverless"
    assert hub["category"] == "language"
    assert isinstance(hub["title"], str) and hub["title"]
    assert isinstance(hub["description"], str) and hub["description"]

    cfg = hub["config"]
    assert cfg["runsOn"] == "GPU"
    assert cfg["containerDiskInGb"] == 40
    assert cfg["gpuCount"] == 1
    assert cfg["gpuIds"] == "AMPERE_24,ADA_24,ADA_48_PRO,AMPERE_80,HOPPER_141"

    preset_names = {p["name"] for p in cfg["presets"]}
    assert "Qwen2.5-7B Agent Mode (24GB + FP8 Host L2)" in preset_names
    assert "Qwen3-8B Agent Mode (24GB + FP8 Host L2)" in preset_names

    env_keys = {e["key"] for e in cfg["env"]}
    required_env = {
        "MODEL_REPO",
        "AGENT_MODE",
        "HOST_KV_GB",
        "HOST_KV_DTYPE",
        "ENABLE_DAG_EVICTION",
        "MAX_MODEL_LEN",
        "STEERING_PROFILES",
        "HF_TOKEN",
    }
    assert required_env <= env_keys

    tests_doc = json.loads(tests_path.read_text(encoding="utf-8"))
    assert isinstance(tests_doc["tests"], list) and len(tests_doc["tests"]) >= 1
    handler = _load_module("runpod_handler", ROOT / "deploy" / "runpod" / "handler.py")
    for case in tests_doc["tests"]:
        assert isinstance(case["name"], str) and case["name"]
        payload = case["input"]
        assert isinstance(payload, dict)
        assert "input" not in payload, "Runpod Hub tests.json input must not double-nest 'input'"
        route, method, body = handler.normalize_job_input(payload)
        assert route == "/v1/chat/completions" and method == "POST" and isinstance(body, dict)

    tcfg = tests_doc["config"]
    assert tcfg["gpuTypeId"] == "NVIDIA GeForce RTX 4090"
    assert tcfg["containerDiskInGb"] == 40
    assert isinstance(tcfg["env"], list) and any(e["key"] == "AGENT_MODE" for e in tcfg["env"])

    readme_text = (ROOT / "deploy" / "runpod" / "README.md").read_text(encoding="utf-8")
    agent_section = readme_text.split("## Agent Mode, Host-DRAM L2 Tiering, Steering, and Runpod Hub", 1)[1]
    agent_prose = agent_section.split("## Benchmark it", 1)[0]
    assert "\u2014" not in agent_prose
    assert "AGENT_MODE=1" in agent_prose and "HOST_KV_GB=auto" in agent_prose
    assert "/runpod-volume" in agent_prose


def test_calibrate_steering_safetensors_cli_pass_and_svreg_reject(tmp_path) -> None:
    calibrator = _load_module(
        "calibrate_steering_safetensors",
        ROOT / "scripts" / "calibrate_steering_safetensors.py",
    )

    pairs_file = tmp_path / "pairs.jsonl"
    rows = [
        {
            "positive": f"Answer concisely #{i}: {i} + {i + 1} = {2 * i + 1}.",
            "negative": (
                f"Verbose preamble #{i}: let us restate the entire prompt at length before computing "
                f"{i} plus {i + 1}, which eventually equals {2 * i + 1} after unnecessary repetition."
            ),
        }
        for i in range(8)
    ]
    pairs_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # 1. PASS case: surgical rank-1 orthogonal erasure (--alpha-rms-frac 0.0) -> rc == 0, loadable .safetensors.
    pass_out = tmp_path / "safe_dsc.safetensors"
    pass_audit = tmp_path / "safe_audit.json"
    rc_pass = calibrator.main(
        [
            "--tiny",
            "--pairs-jsonl",
            str(pairs_file),
            "--out",
            str(pass_out),
            "--audit-json",
            str(pass_audit),
            "--profile-name",
            "concise_dsc",
            "--rank",
            "1",
            "--beta",
            "1.0",
            "--alpha-rms-frac",
            "0.0",
        ]
    )
    assert rc_pass == 0
    assert pass_out.is_file()
    assert pass_audit.is_file()

    audit_ok = json.loads(pass_audit.read_text(encoding="utf-8"))
    assert audit_ok["passed"] is True
    assert audit_ok["out_written"] is True
    assert audit_ok["exit_code"] == 0
    assert audit_ok["splits"] == {
        "n_total_pairs": 8,
        "n_calibration_pairs": 6,
        "n_validation_pairs": 2,
        "overlap_prompt_count": 0,
    }

    loaded = load_steering_profiles_safetensors(pass_out)
    assert set(loaded.keys()) == {"concise_dsc"}
    assert set(loaded["concise_dsc"].keys()) == {1, 2}
    for ls in loaded["concise_dsc"].values():
        assert ls.rank == 1 and ls.beta == 1.0 and ls.alpha == 0.0

    # 2. REJECT case via real subprocess exit code: --alpha-rms-frac 1.35 -> rc == 2, .safetensors NOT written.
    reject_out = tmp_path / "unsafe_dsc.safetensors"
    reject_audit = tmp_path / "unsafe_audit.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "calibrate_steering_safetensors.py"),
            "--tiny",
            "--pairs-jsonl",
            str(pairs_file),
            "--out",
            str(reject_out),
            "--audit-json",
            str(reject_audit),
            "--alpha-rms-frac",
            "1.35",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2, (proc.stdout, proc.stderr)
    assert not reject_out.exists()
    assert reject_audit.is_file()

    audit_bad = json.loads(reject_audit.read_text(encoding="utf-8"))
    assert audit_bad["passed"] is False
    assert audit_bad["out_written"] is False
    assert audit_bad["exit_code"] == 2
    assert audit_bad["svreg"]["summary"]["rms_drift_exceeded"] is True
