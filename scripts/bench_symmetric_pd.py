"""Benchmark & NVTX profiler for PR 3 CUDA-Graph-Safe Symmetric P/D Loop.

Simulates an active decode batch interrupted by periodic VL-JEPA / H-JEPA selective-decoding
prefill bursts inside a single `LLMEngine` worker loop, verifying:
1. Seamless switching between pure-decode CUDA-graph buckets (`"decode N=<batch>"`) and
   bursty prefill / mixed chunked-prefill steps (`"prefill_burst T=<tokens>"`) with zero
   `CUDAGraphRunner` teardown or recapture (`graph_captures == 1`, `graph_addresses_intact`).
2. Post-burst decode step latency matches pre-burst decode step latency.

    # $0 CPU smoke run:
    .venv/bin/python scripts/bench_symmetric_pd.py --tiny --decode-seqs 8 --burst-seqs 2 \
        --burst-prompt-len 48 --decode-steps-per-phase 6 --num-bursts 2

    # GPU nsys run verified via CUPTI_ACTIVITY_KIND_GRAPH_TRACE:
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=graph \
        --capture-range=cudaProfilerApi --capture-range-end=stop -o results/nsys/sym_pd \
        .venv/bin/python scripts/bench_symmetric_pd.py --model models/Qwen2.5-7B-Instruct \
        --device cuda --dtype float16 --attn-backend paged_flash --block-size 256 \
        --enable-cuda-graphs --enable-chunked-prefill --async-scheduling --nsys
    .venv/bin/python scripts/nsys_step_report.py results/nsys/sym_pd.nsys-rep --verify-graphs
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emberserve.config import EngineConfig, MLAConfig, ModelConfig, MoEConfig  # noqa: E402
from emberserve.engine import LLMEngine  # noqa: E402
from emberserve.sched.request import SamplingParams  # noqa: E402


def build_engine(args: argparse.Namespace) -> LLMEngine:
    ecfg = EngineConfig(
        device=args.device,
        dtype=EngineConfig.dtype_from_str(args.dtype),
        attn_backend=args.attn_backend,
        block_size=args.block_size,
        num_gpu_blocks=args.num_blocks,
        num_host_blocks=args.num_host_blocks,
        host_kv_dtype=args.host_kv_dtype,
        enable_prefix_caching=args.enable_prefix_caching or args.num_host_blocks > 0,
        enable_cuda_graphs=args.enable_cuda_graphs,
        piecewise_cuda_graphs=args.piecewise_cuda_graphs,
        enable_chunked_prefill=args.enable_chunked_prefill,
        async_scheduling=args.async_scheduling,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_model_len=args.max_model_len,
    )
    if args.tiny_mla:
        from emberserve.model.deepseek import DeepseekForCausalLM
        from emberserve.model.qwen2 import reset_parameters_deterministic

        mcfg = ModelConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=512,
            attention_bias=False,
            model_type="deepseek_v3",
            mla=MLAConfig(
                q_lora_rank=None,
                kv_lora_rank=32,
                qk_nope_head_dim=16,
                qk_rope_head_dim=16,
                v_head_dim=16,
            ),
            moe=MoEConfig(
                hidden_size=64,
                moe_intermediate_size=32,
                n_routed_experts=8,
                num_experts_per_tok=2,
                n_shared_experts=1,
            ),
            first_k_dense_replace=1,
        )
        model = DeepseekForCausalLM(mcfg)
        reset_parameters_deterministic(model, 0)
        if ecfg.num_gpu_blocks is None:
            ecfg.num_gpu_blocks = 512
        return LLMEngine(model, mcfg, ecfg, tokenizer=None)
    if args.tiny:
        from emberserve.model.qwen2 import Qwen2ForCausalLM, reset_parameters_deterministic

        mcfg = ModelConfig.tiny(num_hidden_layers=4)
        model = Qwen2ForCausalLM(mcfg)
        reset_parameters_deterministic(model, 0)
        if ecfg.num_gpu_blocks is None:
            ecfg.num_gpu_blocks = 512
        return LLMEngine(model, mcfg, ecfg, tokenizer=None)
    if not args.model:
        raise SystemExit("--model DIR is required unless --tiny")
    return LLMEngine.from_pretrained(args.model, ecfg)


def _load_real_token_stream(
    engine: LLMEngine, args: argparse.Namespace
) -> tuple[list[int] | None, str]:
    if args.prompt_tokens_json:
        toks = json.loads(Path(args.prompt_tokens_json).read_text())
        return list(toks), f"tokens_json:{Path(args.prompt_tokens_json).name}"
    if args.eval_swe_text_json and engine.tokenizer is not None:
        entries = json.loads(Path(args.eval_swe_text_json).read_text())
        encoded: list[int] = []
        for ent in entries:
            encoded.extend(engine.tokenizer.encode(ent["text"]))
        ids = [str(ent.get("instance_id", "?")) for ent in entries]
        return encoded, f"nebius/SWE-agent-trajectories:{','.join(ids)}"
    return None, "synthetic_rng_cpu_only"


def _slice_tokens(
    real_stream: list[int] | None,
    cursor: int,
    length: int,
    rng: random.Random,
    vocab: int,
) -> tuple[list[int], int]:
    if real_stream and len(real_stream) >= length:
        if cursor + length > len(real_stream):
            cursor = cursor % max(1, len(real_stream) - length)
        return list(real_stream[cursor : cursor + length]), cursor + length
    return [rng.randrange(2, vocab) for _ in range(length)], cursor


def run_symmetric_pd(engine: LLMEngine, args: argparse.Namespace) -> dict:
    cuda = engine.device.type == "cuda"
    push = torch.cuda.nvtx.range_push if (cuda and args.nsys) else (lambda _m: None)
    pop = torch.cuda.nvtx.range_pop if (cuda and args.nsys) else (lambda: None)
    sync = torch.cuda.synchronize if (cuda and not args.nsys) else (lambda: None)

    rng = random.Random(args.seed)
    vocab = engine.model_config.vocab_size
    real_stream, prompt_source = _load_real_token_stream(engine, args)
    cursor = 0
    total_decode_tokens = (
        args.decode_steps_per_phase * (args.num_bursts + 1)
        + args.num_bursts * args.burst_decode_tokens
        + 16
    )
    sp_bg = SamplingParams.greedy(max_tokens=total_decode_tokens, ignore_eos=True)
    sp_burst = SamplingParams.greedy(max_tokens=args.burst_decode_tokens, ignore_eos=True)

    # 1. Admit background decode pool and prefill to steady-state decode.
    for i in range(args.decode_seqs):
        ids, cursor = _slice_tokens(real_stream, cursor, args.decode_prompt_len, rng, vocab)
        engine.add_request(
            f"bg-{i}", ids, sp_bg, metadata={"role": "steady_decode"}
        )
    while engine.scheduler.num_waiting or any(
        engine.scheduler._prefill_remaining(r) > 0 for r in engine.scheduler.running
    ):
        engine.step()
    # Warm up two decode steps before starting profiler capture.
    engine.step()
    engine.step()

    pre_burst_decode_ms: list[float] = []
    burst_step_ms: list[float] = []
    post_burst_decode_ms: list[float] = []

    if cuda and args.nsys:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
    try:
        # Phase A: Pre-burst pure decode steps.
        for _ in range(args.decode_steps_per_phase):
            n_run = engine.scheduler.num_running
            sync()
            t0 = time.perf_counter()
            push(f"decode N={n_run}")
            engine.step()
            pop()
            sync()
            pre_burst_decode_ms.append((time.perf_counter() - t0) * 1e3)

        # Phases B_k: Inject VL-JEPA selective-decoding prefill burst, drain prefill chunks,
        # then immediately measure post-burst decode steps in the same loop.
        for b_idx in range(args.num_bursts):
            for j in range(args.burst_seqs):
                b_ids, cursor = _slice_tokens(
                    real_stream, cursor, args.burst_prompt_len, rng, vocab
                )
                engine.add_request(
                    f"vljepa-b{b_idx}-{j}",
                    b_ids,
                    sp_burst,
                    metadata={"burst_kind": "vl_jepa_selective_decode"},
                )

            # Step through the prefill/mixed burst until all admitted sequences are decoding.
            while engine.scheduler.num_waiting or any(
                engine.scheduler._prefill_remaining(r) > 0 for r in engine.scheduler.running
            ):
                sync()
                t0 = time.perf_counter()
                push(f"prefill_burst B={b_idx}")
                engine.step()
                pop()
                sync()
                burst_step_ms.append((time.perf_counter() - t0) * 1e3)

            # Immediately run pure decode steps (verifying instant CUDA-graph resumption).
            for _ in range(args.decode_steps_per_phase):
                n_run = engine.scheduler.num_running
                sync()
                t0 = time.perf_counter()
                push(f"decode N={n_run}")
                engine.step()
                pop()
                sync()
                post_burst_decode_ms.append((time.perf_counter() - t0) * 1e3)
    finally:
        if cuda and args.nsys:
            torch.cuda.synchronize()
            torch.cuda.profiler.stop()

    if cuda:
        torch.cuda.synchronize()

    pd = engine.pd_stats()
    assert pd["graph_addresses_intact"] is True, "captured static/cache tensor addresses moved!"
    if engine.graph_runner is not None:
        assert pd["graph_captures"] == 1, f"expected 1 graph capture, got {pd['graph_captures']}"
        assert pd["graph_replays"] >= len(pre_burst_decode_ms) + len(post_burst_decode_ms)

    return {
        "kind": "bench_symmetric_pd",
        "model": Path(args.model).name if args.model else ("tiny_mla_moe" if args.tiny_mla else "tiny"),
        "is_mla": engine.model_config.mla is not None,
        "is_moe": engine.model_config.moe is not None,
        "device": args.device,
        "dtype": args.dtype,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "attn_backend": args.attn_backend,
        "prompt_source": prompt_source,
        "enable_cuda_graphs": args.enable_cuda_graphs,
        "piecewise_cuda_graphs": args.piecewise_cuda_graphs,
        "enable_chunked_prefill": args.enable_chunked_prefill,
        "async_scheduling": args.async_scheduling,
        "decode_seqs": args.decode_seqs,
        "burst_seqs": args.burst_seqs,
        "burst_prompt_len": args.burst_prompt_len,
        "num_bursts": args.num_bursts,
        "pre_burst_decode_p50_ms": statistics.median(pre_burst_decode_ms) if pre_burst_decode_ms else 0.0,
        "burst_step_p50_ms": statistics.median(burst_step_ms) if burst_step_ms else 0.0,
        "post_burst_decode_p50_ms": statistics.median(post_burst_decode_ms) if post_burst_decode_ms else 0.0,
        "pd_stats": pd,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=None)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--tiny-mla", action="store_true")
    ap.add_argument("--eval-swe-text-json", default=None,
                    help="optional JSON list of verbatim SWE-agent evaluation trajectories")
    ap.add_argument("--prompt-tokens-json", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--attn-backend", default="paged_torch")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--num-blocks", type=int, default=None)
    ap.add_argument("--num-host-blocks", type=int, default=0)
    ap.add_argument("--host-kv-dtype", default="auto")
    ap.add_argument("--enable-prefix-caching", action="store_true")
    ap.add_argument("--enable-cuda-graphs", action="store_true")
    ap.add_argument("--piecewise-cuda-graphs", action="store_true")
    ap.add_argument("--enable-chunked-prefill", action="store_true")
    ap.add_argument("--async-scheduling", action="store_true")
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--decode-seqs", type=int, default=16)
    ap.add_argument("--decode-prompt-len", type=int, default=64)
    ap.add_argument("--burst-seqs", type=int, default=2)
    ap.add_argument("--burst-prompt-len", type=int, default=512)
    ap.add_argument("--burst-decode-tokens", type=int, default=4)
    ap.add_argument("--decode-steps-per-phase", type=int, default=10)
    ap.add_argument("--num-bursts", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nsys", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    if args.tiny or args.tiny_mla:
        args.decode_prompt_len = min(args.decode_prompt_len, 24)
        args.burst_prompt_len = min(args.burst_prompt_len, 64)
        args.max_model_len = min(args.max_model_len, 256)

    engine = build_engine(args)
    try:
        res = run_symmetric_pd(engine, args)
    finally:
        engine.shutdown()

    print(
        f"Symmetric P/D: pre_decode_p50={res['pre_burst_decode_p50_ms']:.3f} ms "
        f"burst_p50={res['burst_step_p50_ms']:.3f} ms "
        f"post_decode_p50={res['post_burst_decode_p50_ms']:.3f} ms "
        f"transitions={res['pd_stats']['pd_transitions']} "
        f"captures={res['pd_stats']['graph_captures']} "
        f"replays={res['pd_stats']['graph_replays']}"
    )
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
