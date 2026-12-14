"""Wave 3 tests: CLI flags, MoE-aware L2 crossover, .safetensors steering profiles,
OpenAI HTTP steering (`steering_profile`, `steer_start_pos`, `steer_start_message_idx`),
and `/metrics` telemetry across `AsyncLLMEngine` and `AsyncEngineCoreClient`."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import numpy as np
import pytest
import torch

from emberserve.cli import build_parser, engine_config_from_args
from emberserve.config import EngineConfig, MLAConfig, ModelConfig, MoEConfig
from emberserve.engine import LLMEngine
from emberserve.kv.l2_cache import HostKVCache
from emberserve.model.qwen2 import Qwen2ForCausalLM, reset_parameters_deterministic
from emberserve.server.app import create_app
from emberserve.server.async_engine import AsyncEngineCoreClient, AsyncLLMEngine
from emberserve.server.engine_core import EngineSpec
from emberserve.steering import (
    LayerSteering,
    SubspaceSteeringSpec,
    load_steering_profiles_safetensors,
    save_steering_profiles_safetensors,
)
from tests.stub_tokenizer import StubTokenizer, install

TELEMETRY_METRICS = (
    "kv_host_blocks_total",
    "kv_l2_blocks_cached",
    "prefix_cache_hits_total",
    "prefix_cache_misses_total",
    "prefix_cache_l2_hits_total",
    "prefix_cache_l2_spills_total",
    "prefix_cache_evictions_total",
    "prefix_cache_l2_evictions_total",
    "prefix_cache_compaction_reclaimed_total",
    "prefix_cache_sleeping_protected_total",
    "dag_compactions_detected_total",
    "dag_branches_detected_total",
    "l2_h2d_blocks_total",
    "l2_d2h_blocks_total",
    "l2_h2d_bytes_total",
    "l2_d2h_bytes_total",
    "l2_pipelined_steps_total",
    "l2_bulk_steps_total",
    "pd_transitions_total",
    "graph_captures_total",
    "graph_replays_total",
    "steering_profiles_loaded",
)


def _make_profiles_file(path: Path, hidden_size: int = 64) -> Path:
    rng = np.random.default_rng(42)
    b0 = rng.standard_normal((1, hidden_size))
    b1 = rng.standard_normal((2, hidden_size))
    v1 = rng.standard_normal(hidden_size)
    profiles = {
        "orth_r1": {0: LayerSteering(basis=b0, beta=1.0), 1: LayerSteering(basis=b0, beta=1.0)},
        "guided_r2": {
            0: LayerSteering(basis=b1, beta=1.0, vector=v1, alpha=0.5),
            1: LayerSteering(basis=b1, beta=1.0, vector=v1, alpha=0.5),
        },
    }
    return save_steering_profiles_safetensors(path, profiles)


def test_cli_l2_dag_and_steering_flags(tmp_path: Path) -> None:
    (tmp_path / "model.safetensors").write_bytes(b"\0" * 1024)
    sf = _make_profiles_file(tmp_path / "profiles.safetensors")

    args = build_parser().parse_args(
        [
            "serve",
            "--model",
            str(tmp_path),
            "--device",
            "cpu",
            "--num-host-blocks",
            "64",
            "--host-kv-dtype",
            "fp8",
            "--layer-pipelined-prefetch",
            "false",
            "--enable-dag-eviction",
            "--steering-profiles",
            str(sf),
        ]
    )
    cfg = engine_config_from_args(args)
    assert cfg.enable_prefix_caching is True
    assert cfg.num_host_blocks == 64
    assert cfg.host_kv_dtype == "fp8"
    assert cfg.layer_pipelined_prefetch is False
    assert cfg.enable_dag_eviction is True
    assert cfg.steering_profiles_path == str(sf)


def test_moe_aware_l2_prefetch_crossover() -> None:
    # Dense GQA 7B-like geometry: 28 layers, 4 kv heads, 128 head_dim, fp16 -> 56 KiB/tok,
    # block_size=256 -> 14 MiB/block across layers.
    dense_cfg = ModelConfig(
        vocab_size=1024,
        hidden_size=3584,
        intermediate_size=18944,
        num_hidden_layers=28,
        num_attention_heads=28,
        num_key_value_heads=4,
    )
    dense_l2 = HostKVCache(
        dense_cfg, num_blocks=16, block_size=256, l1_device="cpu", l1_dtype=torch.float16
    )
    # 2 blocks = 28 MiB (< 48 MiB) -> bulk; 4 blocks = 56 MiB (>= 48 MiB) -> pipelined!
    assert dense_l2.should_pipeline_prefetch(n_blocks=2, step_tokens=64) is False
    assert dense_l2.should_pipeline_prefetch(n_blocks=4, step_tokens=64) is True
    assert dense_l2.should_pipeline_prefetch(n_blocks=2, step_tokens=256) is True

    # Sparse MoE + MLA geometry (`config.moe is not None`): 27 layers, 576 latent_dim, bf16 ->
    # 31,104 B/tok -> 7.59 MiB/block at block_size=256.
    moe_cfg = ModelConfig(
        vocab_size=1024,
        hidden_size=2048,
        intermediate_size=8192,
        num_hidden_layers=27,
        num_attention_heads=16,
        num_key_value_heads=16,
        model_type="deepseek_v3",
        mla=MLAConfig(
            q_lora_rank=None,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
        ),
        moe=MoEConfig(
            hidden_size=2048,
            moe_intermediate_size=1408,
            n_routed_experts=64,
            num_experts_per_tok=6,
            n_shared_experts=2,
        ),
    )
    moe_l2 = HostKVCache(
        moe_cfg, num_blocks=32, block_size=256, l1_device="cpu", l1_dtype=torch.bfloat16
    )
    # 8 blocks = ~60.8 MiB (>= 48 MiB but < 128 MiB) -> bulk on MoE!
    assert moe_l2.should_pipeline_prefetch(n_blocks=8, step_tokens=64) is False
    # 16 blocks = ~121.5 MiB (< 128 MiB) -> bulk; 18 blocks = ~136.7 MiB (>= 128 MiB) -> pipelined!
    assert moe_l2.should_pipeline_prefetch(n_blocks=16, step_tokens=64) is False
    assert moe_l2.should_pipeline_prefetch(n_blocks=18, step_tokens=64) is True
    assert moe_l2.should_pipeline_prefetch(n_blocks=8, step_tokens=256) is True


def test_safetensors_steering_roundtrip_and_zero_pickle_enforcement(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="forbidden"):
        save_steering_profiles_safetensors(
            tmp_path / "bad.pkl", {"p": {0: LayerSteering(vector=np.ones(16))}}
        )
    with pytest.raises(ValueError, match="forbidden"):
        load_steering_profiles_safetensors(tmp_path / "bad.pickle")

    sf = _make_profiles_file(tmp_path / "good.safetensors", hidden_size=32)
    loaded = load_steering_profiles_safetensors(sf)
    assert set(loaded) == {"orth_r1", "guided_r2"}
    assert loaded["orth_r1"][0].rank == 1
    assert loaded["guided_r2"][1].rank == 2
    assert loaded["guided_r2"][1].alpha == pytest.approx(0.5)

    # Verify exact block_salt determinism across save/load round-trip.
    sf2 = save_steering_profiles_safetensors(tmp_path / "good2.safetensors", loaded)
    loaded2 = load_steering_profiles_safetensors(sf2)
    s1 = SubspaceSteeringSpec(loaded["guided_r2"], steer_start_pos=32)
    s2 = SubspaceSteeringSpec(loaded2["guided_r2"], steer_start_pos=32)
    assert s1.block_salt == s2.block_salt and s1.block_salt != 0

    # Also test hand-authored `<profile>.layer.<L>.basis` fallback format.
    from safetensors.torch import save_file

    raw_sf = tmp_path / "fallback.safetensors"
    save_file(
        {"custom.layer.1.basis": torch.eye(2, 16, dtype=torch.float32)},
        str(raw_sf),
        metadata={"custom.layer.1.beta": "0.75"},
    )
    fb = load_steering_profiles_safetensors(raw_sf)
    assert "custom" in fb and fb["custom"][1].rank == 2 and fb["custom"][1].beta == pytest.approx(0.75)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_http_steering_and_metrics_in_process_and_subprocess(tmp_path: Path) -> None:
    sf = _make_profiles_file(tmp_path / "http_profiles.safetensors", hidden_size=64)
    mcfg = ModelConfig.tiny()
    model = Qwen2ForCausalLM(mcfg).eval()
    reset_parameters_deterministic(model, seed=0)

    ecfg = EngineConfig(
        device="cpu",
        dtype=torch.float32,
        block_size=8,
        num_gpu_blocks=128,
        enable_prefix_caching=True,
        num_host_blocks=64,
        host_kv_dtype="fp8",
        enable_dag_eviction=True,
        steering_profiles_path=str(sf),
        capture_steering_diagnostics=True,
        max_num_seqs=16,
        max_num_batched_tokens=512,
        max_model_len=512,
    )
    eng = install(LLMEngine(model, mcfg, ecfg, tokenizer=None))
    aeng = AsyncLLMEngine(eng)
    app = create_app(aeng, "tiny", manage_lifespan=False)
    aeng.start()

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as http:
            # 1. Unknown steering_profile returns clean 400 in both non-stream and stream modes.
            r_bad = await http.post(
                "/v1/completions",
                json={"model": "tiny", "prompt": "hello", "steering_profile": "missing"},
            )
            assert r_bad.status_code == 400 and "unknown steering_profile" in r_bad.text
            r_bad_s = await http.post(
                "/v1/completions",
                json={
                    "model": "tiny",
                    "prompt": "hello",
                    "steering_profile": "missing",
                    "stream": True,
                },
            )
            assert r_bad_s.status_code == 400

            # 2. Isolated stock chat completion vs concurrent 3-branch shared-prefix chat completions.
            shared_msgs = [
                {"role": "system", "content": "You are a precise assistant for unit testing."},
                {"role": "user", "content": "Example question one with enough bytes for blocks."},
                {"role": "assistant", "content": "Example answer one with matching block bytes."},
                {"role": "user", "content": "Solve target query alpha."},
            ]
            r_iso = await http.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny",
                    "messages": shared_msgs,
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "ignore_eos": True,
                },
            )
            assert r_iso.status_code == 200
            iso_text = r_iso.json()["choices"][0]["message"]["content"]

            res_stock, res_r1, res_r2 = await asyncio.gather(
                http.post(
                    "/v1/chat/completions",
                    json={
                        "model": "tiny",
                        "messages": shared_msgs,
                        "max_tokens": 8,
                        "temperature": 0.0,
                        "ignore_eos": True,
                    },
                ),
                http.post(
                    "/v1/chat/completions",
                    json={
                        "model": "tiny",
                        "messages": shared_msgs,
                        "max_tokens": 8,
                        "temperature": 0.0,
                        "ignore_eos": True,
                        "steering_profile": "orth_r1",
                        "steer_start_message_idx": 3,
                    },
                ),
                http.post(
                    "/v1/chat/completions",
                    json={
                        "model": "tiny",
                        "messages": shared_msgs,
                        "max_tokens": 8,
                        "temperature": 0.0,
                        "ignore_eos": True,
                        "steering_profile": "guided_r2",
                        "steer_start_message_idx": 3,
                    },
                ),
            )
            assert res_stock.status_code == 200 and res_r1.status_code == 200 and res_r2.status_code == 200
            assert res_stock.json()["choices"][0]["message"]["content"] == iso_text
            r1_text = res_r1.json()["choices"][0]["message"]["content"]
            r2_text = res_r2.json()["choices"][0]["message"]["content"]
            assert r1_text != iso_text or r2_text != iso_text

            # Verify SVReg diagnostic capture across live HTTP requests.
            svreg = eng.steering_svreg_report()
            assert "orth_r1" in svreg and "guided_r2" in svreg
            assert svreg["orth_r1"]["schema"] == "dsc_svreg_profile_v1"

            # Verify /metrics JSON + Prometheus format include all Wave 3 telemetry keys.
            await asyncio.sleep(0.02)
            m = (await http.get("/metrics")).json()
            for key in TELEMETRY_METRICS:
                assert key in m, f"missing metric {key}"
            assert m["kv_host_blocks_total"] == 64
            assert m["steering_profiles_loaded"] == 2
            assert m["prefix_cache_hits_total"] > 0

            prom = (await http.get("/metrics", params={"format": "prometheus"})).text
            assert "emberserve_prefix_cache_hits_total " in prom
            assert "emberserve_steering_profiles_loaded 2" in prom
    finally:
        aeng.stop()

    # 3. Verify subprocess `AsyncEngineCoreClient` delivers identical steered outputs and metrics!
    core_cfg = EngineConfig(
        device="cpu",
        dtype=torch.float32,
        block_size=8,
        num_gpu_blocks=128,
        enable_prefix_caching=True,
        num_host_blocks=64,
        host_kv_dtype="fp8",
        enable_dag_eviction=True,
        steering_profiles_path=str(sf),
        max_num_seqs=16,
        max_num_batched_tokens=512,
        max_model_len=512,
    )
    spec = EngineSpec(core_cfg, tiny=True, tiny_seed=0)
    core_client = AsyncEngineCoreClient(spec, StubTokenizer())
    core_app = create_app(core_client, "tiny", manage_lifespan=True)
    async with core_app.router.lifespan_context(core_app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=core_app), base_url="http://core"
        ) as http:
            r_sub = await http.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny",
                    "messages": shared_msgs,
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "ignore_eos": True,
                    "steering_profile": "guided_r2",
                    "steer_start_message_idx": 3,
                },
            )
            assert r_sub.status_code == 200
            assert r_sub.json()["choices"][0]["message"]["content"] == r2_text
            await asyncio.sleep(0.05)
            m_core = (await http.get("/metrics")).json()
            for key in TELEMETRY_METRICS:
                assert key in m_core, f"core metrics missing {key}"
            assert m_core["steering_profiles_loaded"] == 2
            assert m_core["kv_host_blocks_total"] == 64


def test_wave3_benchmark_scripts_tiny_cpu_smoke(tmp_path: Path) -> None:
    import json
    from scripts import bench_http_agent_replay, bench_steering_task_eval

    replay_json = tmp_path / "replay_smoke.json"
    rc1 = bench_http_agent_replay.main(
        [
            "--tiny",
            "--num-sessions",
            "6",
            "--gen-tokens",
            "6",
            "--transport",
            "asgi",
            "--json",
            str(replay_json),
        ]
    )
    assert rc1 == 0
    rep = json.loads(replay_json.read_text())
    assert set(rep["policies"]) == {
        "l1_only_lru",
        "l1_l2_fp8_flat_lru",
        "l1_l2_fp8_stateless_dag",
    }
    dag_pol = rep["policies"]["l1_l2_fp8_stateless_dag"]
    assert dag_pol["server_metrics"]["dag_compactions_detected_total"] > 0
    assert dag_pol["server_metrics"]["dag_branches_detected_total"] > 0
    assert dag_pol["prefix_block_hit_rate"] >= rep["policies"]["l1_only_lru"]["prefix_block_hit_rate"]

    steer_json = tmp_path / "steer_smoke.json"
    rc2 = bench_steering_task_eval.main(
        [
            "--tiny",
            "--n-fewshot",
            "2",
            "--n-cal",
            "2",
            "--n-eval",
            "3",
            "--max-tokens",
            "8",
            "--transport",
            "asgi",
            "--json",
            str(steer_json),
        ]
    )
    assert rc2 == 0
    st = json.loads(steer_json.read_text())
    assert st["cross_branch_http_parity"]["zero_cross_branch_contamination"] is True
    assert st["branches"]["dsc_concise_orth_r1"]["svreg_gate"]["passed"] is True
    assert st["branches"]["over_steered_collapse_ctrl"]["svreg_gate"]["passed"] is False
