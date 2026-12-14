"""CPU unit tests for scripts/bench_pcie_kv_overlap.py analytical PCIe Gen5 x16 roofline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import bench_pcie_kv_overlap as bench  # noqa: E402


@pytest.mark.parametrize(
    "preset_name",
    ["tiny", "qwen2.5-0.5b", "qwen2.5-7b", "qwen3-8b", "llama-3.1-8b", "moonlight-16b-a3b"],
)
def test_kv_bytes_matches_model_config_and_fp8_halves_traffic(preset_name: str) -> None:
    _, cfg = bench.resolve_model_config(preset_name)
    per_layer_fp16 = bench.kv_bytes_per_token_per_layer(cfg, "fp16")
    per_layer_bf16 = bench.kv_bytes_per_token_per_layer(cfg, "bf16")
    per_layer_fp8 = bench.kv_bytes_per_token_per_layer(cfg, "fp8")

    assert per_layer_fp16 == per_layer_bf16
    assert per_layer_fp16 * cfg.num_hidden_layers == cfg.kv_bytes_per_token(torch.float16)
    assert per_layer_fp16 == 2 * per_layer_fp8


def test_pipeline_closed_form_identities_compute_and_pcie_regimes() -> None:
    # 1. Compute-dominated regime: c = 0.5 ms >= h = 0.2 ms across L = 10 layers.
    sim_comp = bench.simulate_layer_pipeline([0.5] * 10, [0.2] * 10, cross_step_layer0=False)
    assert sim_comp["compute_total_ms"] == pytest.approx(5.0)
    assert sim_comp["h2d_total_ms"] == pytest.approx(2.0)
    assert sim_comp["serial_step_ms"] == pytest.approx(7.0)
    assert sim_comp["pipelined_step_ms"] == pytest.approx(5.2)  # L*c + h
    assert sim_comp["exposed_stall_ms"] == pytest.approx(0.2)   # only layer 0 cold-start
    assert sim_comp["h2d_overlap_pct"] == pytest.approx(90.0)   # (L - 1) / L = 9 / 10

    # With cross-step async scheduling, layer 0 H2D is hidden behind previous step compute.
    sim_cross = bench.simulate_layer_pipeline([0.5] * 10, [0.2] * 10, cross_step_layer0=True)
    assert sim_cross["pipelined_step_ms"] == pytest.approx(5.0)
    assert sim_cross["exposed_stall_ms"] == pytest.approx(0.0)
    assert sim_cross["h2d_overlap_pct"] == pytest.approx(100.0)

    # 2. PCIe-dominated regime: h = 1.0 ms > c = 0.25 ms across L = 8 layers.
    sim_pcie = bench.simulate_layer_pipeline([0.25] * 8, [1.0] * 8, cross_step_layer0=False)
    assert sim_pcie["compute_total_ms"] == pytest.approx(2.0)
    assert sim_pcie["h2d_total_ms"] == pytest.approx(8.0)
    assert sim_pcie["pipelined_step_ms"] == pytest.approx(8.25)        # L*h + c
    assert sim_pcie["overlapped_h2d_ms"] == pytest.approx(7 * 0.25)    # (L - 1) * c
    assert sim_pcie["exposed_stall_ms"] == pytest.approx(8.0 - 1.75)   # L*h - (L - 1)*c
    assert sim_pcie["pipelined_step_ms"] == pytest.approx(
        sim_pcie["compute_total_ms"] + sim_pcie["exposed_stall_ms"]
    )

    # 3. Zero-restore boundary: 0 H2D bytes -> 0 stall, 0% overlap, 1.0x speedup.
    sim_zero = bench.simulate_layer_pipeline([0.4] * 4, [0.0] * 4)
    assert sim_zero["h2d_total_ms"] == 0.0
    assert sim_zero["exposed_stall_ms"] == 0.0
    assert sim_zero["h2d_overlap_pct"] == 0.0
    assert sim_zero["speedup_vs_serial"] == pytest.approx(1.0)


def test_pcie_gen5_vs_nvlink_c2c_and_fp8_scaling_on_7b() -> None:
    _, cfg = bench.resolve_model_config("qwen2.5-7b")
    gpu = bench.GPU_PROFILES["h100_pcie"]
    gen5 = bench.INTERCONNECT_PROFILES["pcie_gen5_x16"]
    gen4 = bench.INTERCONNECT_PROFILES["pcie_gen4_x16"]
    c2c = bench.INTERCONNECT_PROFILES["nvlink_c2c_gb300"]

    fp16_32k = bench.evaluate_point(
        cfg, gpu, gen5, batch_tokens=1, context_len=32768, kv_dtype="fp16"
    )
    fp8_32k = bench.evaluate_point(
        cfg, gpu, gen5, batch_tokens=1, context_len=32768, kv_dtype="fp8"
    )
    c2c_32k = bench.evaluate_point(
        cfg, gpu, c2c, batch_tokens=1, context_len=32768, kv_dtype="fp16"
    )
    gen4_32k = bench.evaluate_point(
        cfg, gpu, gen4, batch_tokens=1, context_len=32768, kv_dtype="fp16"
    )

    assert fp16_32k["total_h2d_mb"] == pytest.approx(2.0 * fp8_32k["total_h2d_mb"])
    assert fp8_32k["exposed_stall_ms"] < fp16_32k["exposed_stall_ms"]
    assert fp8_32k["h2d_overlap_pct"] > fp16_32k["h2d_overlap_pct"]
    # At fixed per-layer compute time, FP8 KV strictly doubles zero-stall token capacity;
    # end-to-end at 32K context, FP8 also cuts HBM KV read time (~6%), yielding >1.85x tokens.
    assert bench.max_zero_interlayer_stall_tokens(0.30, cfg, gen5, "fp8") == pytest.approx(
        2 * bench.max_zero_interlayer_stall_tokens(0.30, cfg, gen5, "fp16"), abs=1
    )
    assert fp8_32k["layer_compute_ms_mean"] < fp16_32k["layer_compute_ms_mean"]
    assert fp8_32k["max_zero_interlayer_stall_tokens"] > int(
        1.85 * fp16_32k["max_zero_interlayer_stall_tokens"]
    )
    assert c2c_32k["exposed_stall_ms"] < fp16_32k["exposed_stall_ms"] < gen4_32k["exposed_stall_ms"]

    # High-token prefill / selective-decoding burst transitions to compute-bound and hides more KV.
    burst_2048 = bench.evaluate_point(
        cfg, gpu, gen5, batch_tokens=2048, context_len=32768, kv_dtype="fp16"
    )
    assert fp16_32k["layer_bound"] == "memory"
    assert burst_2048["layer_bound"] == "compute"
    assert burst_2048["max_zero_interlayer_stall_tokens"] > fp16_32k["max_zero_interlayer_stall_tokens"]
    assert burst_2048["h2d_overlap_pct"] > fp16_32k["h2d_overlap_pct"]


def test_cli_analytical_json_and_model_dir_and_no_cuda_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_dir = tmp_path / "custom_qwen"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "vocab_size": 1024,
                "hidden_size": 512,
                "intermediate_size": 1536,
                "num_hidden_layers": 8,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "eos_token_id": 1,
            }
        )
    )
    out_json = tmp_path / "roofline.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench_pcie_kv_overlap.py",
            "--mode",
            "analytical",
            "--model-dir",
            str(cfg_dir),
            "--gpu",
            "h100_pcie",
            "--interconnect",
            "pcie_gen5_x16",
            "--batch-tokens",
            "1,256",
            "--context-lens",
            "2048,8192",
            "--kv-dtypes",
            "fp16,fp8",
            "--json",
            str(out_json),
        ],
    )
    assert bench.main() == 0
    stdout = capsys.readouterr().out
    assert "Analytical KV prefetch roofline" in stdout
    payload = json.loads(out_json.read_text())
    assert payload["model"] == "custom_qwen"
    assert len(payload["rows"]) == 8

    if not torch.cuda.is_available():
        monkeypatch.setattr(sys, "argv", ["bench_pcie_kv_overlap.py", "--mode", "cuda"])
        with pytest.raises(SystemExit, match="requires a CUDA device"):
            bench.main()
