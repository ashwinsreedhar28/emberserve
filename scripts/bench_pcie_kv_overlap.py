"""Analytical PCIe Gen5 x16 roofline + CUDA microbenchmark for layer-pipelined L2->L1 KV prefetch.

    # $0 CPU analytical roofline across batch tokens, context lengths, and FP16 vs FP8 KV:
    .venv/bin/python scripts/bench_pcie_kv_overlap.py --mode analytical \
        --model qwen2.5-7b --gpu h100_pcie --interconnect pcie_gen5_x16 \
        --batch-tokens 1,16,64,256,512,2048 --context-lens 1024,4096,16384,32768 \
        --kv-dtypes fp16,fp8 --json results/pcie_roofline_7b.json

    # GPU microbenchmark (on RTX 4090 / L40S smoke pod or H100 PCIe 80 GB pod; NVTX-instrumented):
    .venv/bin/python scripts/bench_pcie_kv_overlap.py --mode cuda \
        --model qwen2.5-7b --batch-tokens 1,64,512 --context-lens 4096,16384 \
        --kv-dtypes fp16,fp8 --nsys

Models a two-tier KV cache (L1 GPU HBM backed by L2 pinned host DRAM) where a dedicated
`kv_prefetch_stream` transfers layer `l + 1` KV blocks H2D asynchronously while the compute
stream executes layer `l`, synchronized via lightweight per-layer CUDA events.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emberserve.config import MLAConfig, ModelConfig, MoEConfig  # noqa: E402


@dataclass(frozen=True)
class InterconnectSpec:
    name: str
    raw_unidirectional_gbps: float
    sustained_h2d_gbps: float
    dma_launch_us: float


@dataclass(frozen=True)
class GPUSpec:
    name: str
    hbm_raw_gbps: float
    hbm_efficiency: float
    fp16_tc_tflops: float
    tc_efficiency: float
    layer_launch_floor_us: float

    @property
    def effective_hbm_gbps(self) -> float:
        return self.hbm_raw_gbps * self.hbm_efficiency

    @property
    def effective_tc_tflops(self) -> float:
        return self.fp16_tc_tflops * self.tc_efficiency


INTERCONNECT_PROFILES: dict[str, InterconnectSpec] = {
    "pcie_gen5_x16": InterconnectSpec(
        name="pcie_gen5_x16",
        raw_unidirectional_gbps=63.015,
        sustained_h2d_gbps=55.0,
        dma_launch_us=2.0,
    ),
    "pcie_gen4_x16": InterconnectSpec(
        name="pcie_gen4_x16",
        raw_unidirectional_gbps=31.508,
        sustained_h2d_gbps=27.5,
        dma_launch_us=2.5,
    ),
    "nvlink_c2c_gb300": InterconnectSpec(
        name="nvlink_c2c_gb300",
        raw_unidirectional_gbps=450.0,
        sustained_h2d_gbps=410.0,
        dma_launch_us=0.5,
    ),
}

GPU_PROFILES: dict[str, GPUSpec] = {
    "h100_pcie": GPUSpec(
        name="h100_pcie",
        hbm_raw_gbps=2000.0,
        hbm_efficiency=0.82,
        fp16_tc_tflops=756.5,
        tc_efficiency=0.72,
        layer_launch_floor_us=15.0,
    ),
    "h100_nvl": GPUSpec(
        name="h100_nvl",
        hbm_raw_gbps=3900.0,
        hbm_efficiency=0.82,
        fp16_tc_tflops=835.5,
        tc_efficiency=0.74,
        layer_launch_floor_us=14.0,
    ),
    "h100_sxm": GPUSpec(
        name="h100_sxm",
        hbm_raw_gbps=3350.0,
        hbm_efficiency=0.82,
        fp16_tc_tflops=989.5,
        tc_efficiency=0.75,
        layer_launch_floor_us=14.0,
    ),
    "h200_sxm": GPUSpec(
        name="h200_sxm",
        hbm_raw_gbps=4800.0,
        hbm_efficiency=0.82,
        fp16_tc_tflops=989.5,
        tc_efficiency=0.75,
        layer_launch_floor_us=14.0,
    ),
    "a100_sxm": GPUSpec(
        name="a100_sxm",
        hbm_raw_gbps=2039.0,
        hbm_efficiency=0.82,
        fp16_tc_tflops=312.0,
        tc_efficiency=0.75,
        layer_launch_floor_us=16.0,
    ),
    "l40s": GPUSpec(
        name="l40s",
        hbm_raw_gbps=864.0,
        hbm_efficiency=0.80,
        fp16_tc_tflops=362.05,
        tc_efficiency=0.70,
        layer_launch_floor_us=16.0,
    ),
    "rtx_4090": GPUSpec(
        name="rtx_4090",
        hbm_raw_gbps=1008.0,
        hbm_efficiency=0.80,
        fp16_tc_tflops=165.2,
        tc_efficiency=0.72,
        layer_launch_floor_us=16.0,
    ),
}

KV_ELEMENT_BYTES: dict[str, int] = {
    "fp16": 2,
    "bf16": 2,
    "fp8": 1,
}

FLASH_Q_TILE = 128


def preset_model_configs() -> dict[str, ModelConfig]:
    return {
        "tiny": ModelConfig.tiny(),
        "qwen2.5-0.5b": ModelConfig(),
        "qwen2.5-7b": ModelConfig(
            vocab_size=152064,
            hidden_size=3584,
            intermediate_size=18944,
            num_hidden_layers=28,
            num_attention_heads=28,
            num_key_value_heads=4,
            head_dim=128,
        ),
        "qwen3-8b": ModelConfig(
            vocab_size=151936,
            hidden_size=4096,
            intermediate_size=12288,
            num_hidden_layers=36,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            attention_bias=False,
            model_type="qwen3",
            qk_norm=True,
        ),
        "llama-3.1-8b": ModelConfig(
            vocab_size=128256,
            hidden_size=4096,
            intermediate_size=14336,
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            attention_bias=False,
            model_type="llama",
        ),
        "moonlight-16b-a3b": ModelConfig(
            vocab_size=163840,
            hidden_size=2048,
            intermediate_size=11264,
            num_hidden_layers=27,
            num_attention_heads=16,
            num_key_value_heads=16,
            attention_bias=False,
            model_type="deepseek_v3",
            first_k_dense_replace=1,
            moe_layer_freq=1,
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
        ),
    }


def resolve_model_config(model: str, model_dir: str | None = None) -> tuple[str, ModelConfig]:
    if model_dir:
        p = Path(model_dir)
        return p.name, ModelConfig.from_hf_dir(p)
    presets = preset_model_configs()
    key = model.lower()
    if key not in presets:
        raise ValueError(f"unknown model preset {model!r}; choose from {sorted(presets)}")
    return key, presets[key]


def kv_bytes_per_token_per_layer(config: ModelConfig, kv_dtype: str) -> int:
    """Bytes stored per cached token in a single transformer layer."""
    key = kv_dtype.lower()
    if key not in KV_ELEMENT_BYTES:
        raise ValueError(f"unsupported kv_dtype {kv_dtype!r}; choose from {sorted(KV_ELEMENT_BYTES)}")
    esize = KV_ELEMENT_BYTES[key]
    if config.mla is not None:
        return config.mla.latent_dim * esize
    return 2 * config.num_key_value_heads * config.head_dim * esize


def layer_weight_and_flop_counts(
    config: ModelConfig,
    layer_idx: int,
    batch_tokens: int,
    weight_elem_bytes: int = 2,
) -> tuple[int, float]:
    """Return `(active_weight_bytes_read, linear_flops)` for `layer_idx` at `batch_tokens`."""
    assert batch_tokens > 0
    h = config.hidden_size
    if config.mla is not None:
        mla = config.mla
        if mla.q_lora_rank is None:
            q_params = h * (config.num_attention_heads * mla.qk_head_dim)
        else:
            q_params = h * mla.q_lora_rank + mla.q_lora_rank * (
                config.num_attention_heads * mla.qk_head_dim
            )
        kv_down = h * mla.latent_dim
        kv_up = mla.kv_lora_rank * (
            config.num_attention_heads * (mla.qk_nope_head_dim + mla.v_head_dim)
        )
        o_params = (config.num_attention_heads * mla.v_head_dim) * h
        attn_read_params = q_params + kv_down + kv_up + o_params
        attn_linear_flops = 2.0 * batch_tokens * attn_read_params
    else:
        q_dim = config.num_attention_heads * config.head_dim
        kv_dim = config.num_key_value_heads * config.head_dim
        attn_read_params = h * (q_dim + 2 * kv_dim) + q_dim * h
        attn_linear_flops = 2.0 * batch_tokens * attn_read_params

    if config.is_moe_layer(layer_idx) and config.moe is not None:
        moe = config.moe
        expert_params = 3 * h * moe.moe_intermediate_size
        shared_params = moe.n_shared_experts * expert_params
        # Expected distinct routed experts touched under uniform token routing across batch_tokens.
        p_miss = (1.0 - moe.num_experts_per_tok / moe.n_routed_experts) ** batch_tokens
        expected_unique_routed = moe.n_routed_experts * (1.0 - p_miss)
        router_params = h * moe.n_routed_experts
        mlp_read_params = router_params + shared_params + expected_unique_routed * expert_params
        per_tok_mlp_params = router_params + (moe.n_shared_experts + moe.num_experts_per_tok) * expert_params
        mlp_flops = 2.0 * batch_tokens * per_tok_mlp_params
    else:
        mlp_params = 3 * h * config.intermediate_size
        mlp_read_params = mlp_params
        mlp_flops = 2.0 * batch_tokens * mlp_params

    norm_params = 2 * h + (2 * config.head_dim if config.qk_norm else 0)
    weight_bytes = int(round((attn_read_params + mlp_read_params + norm_params) * weight_elem_bytes))
    return weight_bytes, attn_linear_flops + mlp_flops


def estimate_layer_compute_ms(
    config: ModelConfig,
    gpu: GPUSpec,
    layer_idx: int,
    batch_tokens: int,
    context_len: int,
    kv_dtype: str,
    num_seqs: int = 1,
    weight_elem_bytes: int = 2,
) -> dict[str, float]:
    """Roofline compute duration for a single layer in milliseconds."""
    assert batch_tokens > 0 and context_len > 0 and num_seqs > 0
    q_per_seq = max(1, batch_tokens // num_seqs)
    eff_ctx = max(context_len, q_per_seq)
    cached_before = max(0, eff_ctx - q_per_seq)

    weight_bytes, linear_flops = layer_weight_and_flop_counts(
        config, layer_idx, batch_tokens, weight_elem_bytes=weight_elem_bytes
    )
    b_kv = kv_bytes_per_token_per_layer(config, kv_dtype)
    q_tiles = math.ceil(q_per_seq / FLASH_Q_TILE)
    kv_hbm_bytes = batch_tokens * b_kv + num_seqs * q_tiles * eff_ctx * b_kv

    if config.mla is not None:
        eff_head_dim = config.mla.qk_head_dim + config.mla.v_head_dim
        attn_flops = (
            2.0
            * batch_tokens
            * config.num_attention_heads
            * eff_head_dim
            * (cached_before + 0.5 * (q_per_seq + 1))
        )
    else:
        attn_flops = (
            4.0
            * batch_tokens
            * config.num_attention_heads
            * config.head_dim
            * (cached_before + 0.5 * (q_per_seq + 1))
        )

    total_hbm_bytes = weight_bytes + kv_hbm_bytes
    total_flops = linear_flops + attn_flops
    # 1 GB/s = 1e6 B/ms; 1 TFLOP/s = 1e9 FLOP/ms.
    mem_ms = total_hbm_bytes / (gpu.effective_hbm_gbps * 1e6)
    math_ms = total_flops / (gpu.effective_tc_tflops * 1e9)
    floor_ms = gpu.layer_launch_floor_us * 1e-3
    comp_ms = max(mem_ms, math_ms, floor_ms)
    bound = "memory" if mem_ms >= math_ms and mem_ms >= floor_ms else (
        "compute" if math_ms >= floor_ms else "launch_floor"
    )
    return {
        "compute_ms": comp_ms,
        "mem_ms": mem_ms,
        "math_ms": math_ms,
        "floor_ms": floor_ms,
        "hbm_bytes": float(total_hbm_bytes),
        "flops": total_flops,
        "bound": bound,
    }


def estimate_layer_h2d_ms(
    config: ModelConfig,
    link: InterconnectSpec,
    restore_tokens: int,
    kv_dtype: str,
    link_bw_override_gbps: float | None = None,
) -> tuple[float, int]:
    """Return `(layer_h2d_ms, layer_h2d_bytes)` for restoring `restore_tokens` in one layer."""
    assert restore_tokens >= 0
    if restore_tokens == 0:
        return 0.0, 0
    b_kv = kv_bytes_per_token_per_layer(config, kv_dtype)
    nbytes = restore_tokens * b_kv
    bw_gbps = link_bw_override_gbps if link_bw_override_gbps is not None else link.sustained_h2d_gbps
    if bw_gbps <= 0:
        raise ValueError(f"interconnect bandwidth must be positive, got {bw_gbps}")
    h2d_ms = link.dma_launch_us * 1e-3 + nbytes / (bw_gbps * 1e6)
    return h2d_ms, nbytes


def _merge_float_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for s, e in sorted(intervals):
        if e <= s:
            continue
        if not out or s > out[-1][1]:
            out.append((s, e))
        else:
            out[-1] = (out[-1][0], max(out[-1][1], e))
    return out


def _intersect_float_intervals(
    a_raw: list[tuple[float, float]], b_raw: list[tuple[float, float]]
) -> float:
    a = _merge_float_intervals(a_raw)
    b = _merge_float_intervals(b_raw)
    total = 0.0
    i = j = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            total += e - s
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return total


def simulate_layer_pipeline(
    layer_compute_ms: list[float],
    layer_h2d_ms: list[float],
    *,
    cross_step_layer0: bool = False,
    prev_step_compute_ms: float | None = None,
) -> dict[str, float]:
    """Exact two-stream timeline simulation (`kv_prefetch_stream` + `compute_stream`).

    Without `cross_step_layer0`, layer 0 H2D starts at t=0 on `kv_prefetch_stream`, and
    each layer `l` on `compute_stream` begins at `max(c_end[l-1], h_end[l])`.
    With `cross_step_layer0`, layer 0 H2D starts during the previous step `[-h_0, 0]`,
    overlapping up to `prev_step_compute_ms` (defaults to `sum(layer_compute_ms)`) of
    active prior-step GPU compute.
    """
    assert len(layer_compute_ms) == len(layer_h2d_ms) and len(layer_compute_ms) > 0
    num_layers = len(layer_compute_ms)
    comp_total = sum(layer_compute_ms)
    h2d_total = sum(layer_h2d_ms)
    if h2d_total <= 0.0:
        return {
            "compute_total_ms": comp_total,
            "h2d_total_ms": 0.0,
            "serial_step_ms": comp_total,
            "pipelined_step_ms": comp_total,
            "exposed_stall_ms": 0.0,
            "overlapped_h2d_ms": 0.0,
            "h2d_overlap_pct": 0.0,
            "speedup_vs_serial": 1.0,
        }

    h2d_ivs: list[tuple[float, float]] = []
    comp_ivs: list[tuple[float, float]] = []

    if cross_step_layer0:
        prior_comp = comp_total if prev_step_compute_ms is None else max(0.0, prev_step_compute_ms)
        if prior_comp > 0.0:
            comp_ivs.append((-prior_comp, 0.0))
        h0 = layer_h2d_ms[0]
        h2d_ivs.append((-h0, 0.0))
        h_cursor = 0.0
        c_cursor = 0.0
        for idx in range(num_layers):
            if idx > 0:
                h_start = h_cursor
                h_end = h_start + layer_h2d_ms[idx]
                h2d_ivs.append((h_start, h_end))
                h_cursor = h_end
                ready = h_end
            else:
                ready = 0.0
            c_start = max(c_cursor, ready)
            c_end = c_start + layer_compute_ms[idx]
            comp_ivs.append((c_start, c_end))
            c_cursor = c_end
        pipelined_step_ms = c_cursor
    else:
        h_cursor = 0.0
        c_cursor = 0.0
        for idx in range(num_layers):
            h_start = h_cursor
            h_end = h_start + layer_h2d_ms[idx]
            h2d_ivs.append((h_start, h_end))
            h_cursor = h_end
            c_start = max(c_cursor, h_end)
            c_end = c_start + layer_compute_ms[idx]
            comp_ivs.append((c_start, c_end))
            c_cursor = c_end
        pipelined_step_ms = c_cursor

    overlapped_ms = min(h2d_total, _intersect_float_intervals(h2d_ivs, comp_ivs))
    exposed_stall_ms = max(0.0, h2d_total - overlapped_ms)
    serial_step_ms = comp_total + h2d_total
    overlap_pct = 100.0 * overlapped_ms / h2d_total if h2d_total > 0.0 else 0.0
    speedup = serial_step_ms / pipelined_step_ms if pipelined_step_ms > 0.0 else 1.0
    return {
        "compute_total_ms": comp_total,
        "h2d_total_ms": h2d_total,
        "serial_step_ms": serial_step_ms,
        "pipelined_step_ms": pipelined_step_ms,
        "exposed_stall_ms": exposed_stall_ms,
        "overlapped_h2d_ms": overlapped_ms,
        "h2d_overlap_pct": overlap_pct,
        "speedup_vs_serial": speedup,
    }


def max_zero_interlayer_stall_tokens(
    layer_compute_ms: float,
    config: ModelConfig,
    link: InterconnectSpec,
    kv_dtype: str,
    link_bw_override_gbps: float | None = None,
) -> int:
    """Maximum cached tokens restorable per step without stalling layers `1..L-1`."""
    bw_gbps = link_bw_override_gbps if link_bw_override_gbps is not None else link.sustained_h2d_gbps
    avail_ms = max(0.0, layer_compute_ms - link.dma_launch_us * 1e-3)
    b_kv = kv_bytes_per_token_per_layer(config, kv_dtype)
    return int((avail_ms * bw_gbps * 1e6) // b_kv)


def evaluate_point(
    config: ModelConfig,
    gpu: GPUSpec,
    link: InterconnectSpec,
    *,
    batch_tokens: int,
    context_len: int,
    restore_tokens: int | None = None,
    kv_dtype: str = "fp16",
    num_seqs: int = 1,
    cross_step_layer0: bool = False,
    link_bw_override_gbps: float | None = None,
) -> dict:
    """Analytical roofline point for one `(batch_tokens, context_len, kv_dtype)` tuple."""
    restore = context_len if restore_tokens is None else restore_tokens
    layer_ests = [
        estimate_layer_compute_ms(
            config, gpu, layer_idx=i, batch_tokens=batch_tokens,
            context_len=context_len, kv_dtype=kv_dtype, num_seqs=num_seqs,
        )
        for i in range(config.num_hidden_layers)
    ]
    layer_comp = [e["compute_ms"] for e in layer_ests]
    h2d_layer_ms, h2d_layer_bytes = estimate_layer_h2d_ms(
        config, link, restore_tokens=restore, kv_dtype=kv_dtype,
        link_bw_override_gbps=link_bw_override_gbps,
    )
    layer_h2d = [h2d_layer_ms] * config.num_hidden_layers
    sim = simulate_layer_pipeline(
        layer_comp, layer_h2d, cross_step_layer0=cross_step_layer0,
    )
    min_layer_comp = min(layer_comp)
    zero_stall_toks = max_zero_interlayer_stall_tokens(
        min_layer_comp, config, link, kv_dtype,
        link_bw_override_gbps=link_bw_override_gbps,
    )
    return {
        "batch_tokens": batch_tokens,
        "num_seqs": num_seqs,
        "context_len": context_len,
        "restore_tokens": restore,
        "kv_dtype": kv_dtype,
        "num_layers": config.num_hidden_layers,
        "kv_bytes_per_tok_layer": kv_bytes_per_token_per_layer(config, kv_dtype),
        "total_h2d_mb": (h2d_layer_bytes * config.num_hidden_layers) / 1e6,
        "layer_compute_ms_mean": sum(layer_comp) / len(layer_comp),
        "layer_h2d_ms": h2d_layer_ms,
        "layer_bound": layer_ests[-1]["bound"],
        "max_zero_interlayer_stall_tokens": zero_stall_toks,
        **sim,
    }


def run_analytical_sweep(
    config: ModelConfig,
    gpu: GPUSpec,
    link: InterconnectSpec,
    *,
    batch_tokens_list: list[int],
    context_lens: list[int],
    kv_dtypes: list[str],
    restore_tokens: int | None = None,
    cross_step_layer0: bool = False,
    link_bw_override_gbps: float | None = None,
) -> list[dict]:
    rows = []
    for kv_dtype in kv_dtypes:
        for ctx in context_lens:
            for btok in batch_tokens_list:
                rows.append(
                    evaluate_point(
                        config,
                        gpu,
                        link,
                        batch_tokens=btok,
                        context_len=ctx,
                        restore_tokens=restore_tokens,
                        kv_dtype=kv_dtype,
                        cross_step_layer0=cross_step_layer0,
                        link_bw_override_gbps=link_bw_override_gbps,
                    )
                )
    return rows


def run_cuda_microbenchmark(
    config: ModelConfig,
    *,
    batch_tokens_list: list[int],
    context_lens: list[int],
    kv_dtypes: list[str],
    iters: int = 20,
    warmup: int = 5,
    nsys: bool = False,
) -> list[dict]:
    """Empirical CUDA microbenchmark comparing serialized vs layer-pipelined pinned H2D + GEMM."""
    if not torch.cuda.is_available():
        raise SystemExit("--mode cuda requires a CUDA device (run --mode analytical on CPU)")
    device = torch.device("cuda")
    num_layers = config.num_hidden_layers
    h = config.hidden_size
    inter = config.intermediate_size
    qkv_out = (config.num_attention_heads + 2 * config.num_key_value_heads) * config.head_dim

    # Allocate representative per-layer FP16 projection weights once in HBM.
    w_qkv = [torch.empty((h, qkv_out), device=device, dtype=torch.float16).normal_(0, 0.02)
             for _ in range(num_layers)]
    w_up = [torch.empty((h, inter), device=device, dtype=torch.float16).normal_(0, 0.02)
            for _ in range(num_layers)]
    w_down = [torch.empty((inter, h), device=device, dtype=torch.float16).normal_(0, 0.02)
              for _ in range(num_layers)]

    prefetch_stream = torch.cuda.Stream(device=device)
    compute_stream = torch.cuda.current_stream(device=device)
    rows: list[dict] = []

    if nsys:
        torch.cuda.synchronize(device)
        torch.cuda.profiler.start()
    try:
        for kv_dtype in kv_dtypes:
            b_kv = kv_bytes_per_token_per_layer(config, kv_dtype)
            storage_dtype = torch.uint8 if kv_dtype == "fp8" else torch.float16
            elem_bytes = 1 if kv_dtype == "fp8" else 2
            row_elems = b_kv // elem_bytes
            for ctx in context_lens:
                host_l2 = [
                    torch.zeros((ctx, row_elems), dtype=storage_dtype, pin_memory=True)
                    for _ in range(num_layers)
                ]
                dev_l1 = [
                    torch.empty((ctx, row_elems), dtype=storage_dtype, device=device)
                    for _ in range(num_layers)
                ]
                for btok in batch_tokens_list:
                    x = torch.randn((btok, h), device=device, dtype=torch.float16)
                    events = [torch.cuda.Event(enable_timing=False) for _ in range(num_layers)]

                    def run_one(pipelined: bool) -> None:
                        if not pipelined:
                            for i in range(num_layers):
                                dev_l1[i].copy_(host_l2[i], non_blocking=True)
                            cur = x
                            for i in range(num_layers):
                                _ = cur @ w_qkv[i]
                                cur = (cur @ w_up[i]) @ w_down[i]
                            return
                        with torch.cuda.stream(prefetch_stream):
                            for i in range(num_layers):
                                dev_l1[i].copy_(host_l2[i], non_blocking=True)
                                events[i].record(prefetch_stream)
                        cur = x
                        for i in range(num_layers):
                            compute_stream.wait_event(events[i])
                            _ = cur @ w_qkv[i]
                            cur = (cur @ w_up[i]) @ w_down[i]

                    for _ in range(warmup):
                        run_one(False)
                        run_one(True)
                    torch.cuda.synchronize(device)

                    t0 = time.perf_counter()
                    for _ in range(iters):
                        run_one(False)
                    torch.cuda.synchronize(device)
                    serial_ms = (time.perf_counter() - t0) * 1e3 / iters

                    t0 = time.perf_counter()
                    for _ in range(iters):
                        if nsys:
                            torch.cuda.nvtx.range_push(f"decode N={btok}")
                        run_one(True)
                        if nsys:
                            torch.cuda.nvtx.range_pop()
                    torch.cuda.synchronize(device)
                    pipelined_ms = (time.perf_counter() - t0) * 1e3 / iters

                    rows.append({
                        "mode": "cuda",
                        "kv_dtype": kv_dtype,
                        "context_len": ctx,
                        "batch_tokens": btok,
                        "total_h2d_mb": (ctx * b_kv * num_layers) / 1e6,
                        "serial_step_ms": serial_ms,
                        "pipelined_step_ms": pipelined_ms,
                        "speedup_vs_serial": serial_ms / pipelined_ms if pipelined_ms > 0 else 1.0,
                    })
    finally:
        if nsys:
            torch.cuda.synchronize(device)
            torch.cuda.profiler.stop()
    return rows


def _parse_int_list(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"expected comma-separated positive integers, got {raw!r}")
    return vals


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["analytical", "cuda"], default="analytical")
    ap.add_argument("--model", default="qwen2.5-7b",
                    help="preset name (qwen2.5-0.5b, qwen2.5-7b, qwen3-8b, llama-3.1-8b, "
                         "moonlight-16b-a3b) when --model-dir is omitted")
    ap.add_argument("--model-dir", default=None, help="optional local HF config.json directory")
    ap.add_argument("--gpu", default="h100_pcie", choices=sorted(GPU_PROFILES))
    ap.add_argument("--interconnect", default="pcie_gen5_x16", choices=sorted(INTERCONNECT_PROFILES))
    ap.add_argument("--link-bw-gbps", type=float, default=None,
                    help="override sustained unidirectional H2D link bandwidth in GB/s")
    ap.add_argument("--batch-tokens", default="1,16,64,256,512,2048")
    ap.add_argument("--context-lens", default="1024,4096,16384,32768")
    ap.add_argument("--restore-tokens", type=int, default=None,
                    help="explicit L2->L1 tokens restored (default: full context_len)")
    ap.add_argument("--kv-dtypes", default="fp16,fp8")
    ap.add_argument("--cross-step-layer0", action="store_true",
                    help="overlap layer-0 H2D prefetch with previous step compute")
    ap.add_argument("--iters", type=int, default=20, help="iterations for --mode cuda")
    ap.add_argument("--nsys", action="store_true", help="emit NVTX ranges + profiler start/stop")
    ap.add_argument("--json", default=None, help="write structured results JSON to this path")
    args = ap.parse_args()

    model_name, mcfg = resolve_model_config(args.model, args.model_dir)
    batch_tokens_list = _parse_int_list(args.batch_tokens)
    context_lens = _parse_int_list(args.context_lens)
    kv_dtypes = [x.strip().lower() for x in args.kv_dtypes.split(",") if x.strip()]

    if args.mode == "cuda":
        rows = run_cuda_microbenchmark(
            mcfg,
            batch_tokens_list=batch_tokens_list,
            context_lens=context_lens,
            kv_dtypes=kv_dtypes,
            iters=args.iters,
            nsys=args.nsys,
        )
        print(f"CUDA microbenchmark: model={model_name} device={torch.cuda.get_device_name(0)}")
        hdr = f"{'dtype':>6} {'ctx':>7} {'btok':>6} {'h2d_MB':>8} {'serial_ms':>10} {'pipe_ms':>10} {'speedup':>8}"
        print(hdr)
        for r in rows:
            print(f"{r['kv_dtype']:>6} {r['context_len']:>7} {r['batch_tokens']:>6} "
                  f"{r['total_h2d_mb']:>8.2f} {r['serial_step_ms']:>10.3f} "
                  f"{r['pipelined_step_ms']:>10.3f} {r['speedup_vs_serial']:>7.2f}x")
    else:
        gpu = GPU_PROFILES[args.gpu]
        link = INTERCONNECT_PROFILES[args.interconnect]
        eff_bw = args.link_bw_gbps if args.link_bw_gbps is not None else link.sustained_h2d_gbps
        rows = run_analytical_sweep(
            mcfg,
            gpu,
            link,
            batch_tokens_list=batch_tokens_list,
            context_lens=context_lens,
            kv_dtypes=kv_dtypes,
            restore_tokens=args.restore_tokens,
            cross_step_layer0=args.cross_step_layer0,
            link_bw_override_gbps=args.link_bw_gbps,
        )
        print(f"Analytical KV prefetch roofline: model={model_name} ({mcfg.num_hidden_layers}L) "
              f"gpu={gpu.name} link={link.name} ({eff_bw:.1f} GB/s) "
              f"cross_step={args.cross_step_layer0}")
        cols = (
            ("dtype", 6), ("ctx", 7), ("btok", 6), ("h2d_MB", 8), ("comp_ms", 9),
            ("h2d_ms", 9), ("serial_ms", 10), ("pipe_ms", 9), ("stall_ms", 9),
            ("ovlp_pct", 9), ("max_0stall", 11),
        )
        print(" ".join(f"{name:>{w}}" for name, w in cols))
        for r in rows:
            print(
                f"{r['kv_dtype']:>6} {r['context_len']:>7} {r['batch_tokens']:>6} "
                f"{r['total_h2d_mb']:>8.2f} {r['compute_total_ms']:>9.3f} "
                f"{r['h2d_total_ms']:>9.3f} {r['serial_step_ms']:>10.3f} "
                f"{r['pipelined_step_ms']:>9.3f} {r['exposed_stall_ms']:>9.3f} "
                f"{r['h2d_overlap_pct']:>8.1f}% {r['max_zero_interlayer_stall_tokens']:>11}"
            )

    if args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "kind": "bench_pcie_kv_overlap",
            "mode": args.mode,
            "model": model_name,
            "gpu": asdict(GPU_PROFILES[args.gpu]) if args.mode == "analytical" else torch.cuda.get_device_name(0),
            "interconnect": asdict(INTERCONNECT_PROFILES[args.interconnect]),
            "link_bw_override_gbps": args.link_bw_gbps,
            "cross_step_layer0": args.cross_step_layer0,
            "rows": rows,
        }
        out_path.write_text(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
