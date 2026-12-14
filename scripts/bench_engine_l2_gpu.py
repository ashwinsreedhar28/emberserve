"""End-to-end LLMEngine L2 Host-DRAM KV prefetch & exact float64 full-vocab KL benchmark.

Evaluates `LLMEngine` across four paired arms on multi-block cached contexts evicted to L2:
  1. `no_l2_recompute`: L1-only cache (`num_host_blocks=0`), forcing full prefill recompute
  2. `l2_fp16_serialized`: L2 pinned DRAM (`host_kv_dtype=auto`, `layer_pipelined_prefetch=False`)
  3. `l2_fp16_pipelined`: L2 pinned DRAM (`host_kv_dtype=auto`, `layer_pipelined_prefetch=True`)
  4. `l2_fp8_pipelined`: L2 pinned DRAM (`host_kv_dtype=fp8`, `layer_pipelined_prefetch=True`)

Also computes exact `float64` full-vocabulary KL divergence `D_KL(P_fp16 || P_fp8)` and greedy
token agreement on wake-step logits (never using top-K lower bounds).

    # $0 CPU smoke check:
    .venv/bin/python scripts/bench_engine_l2_gpu.py --tiny --context-tokens 64 --query-tokens 8

    # GPU H100 PCIe / NVL benchmark on Qwen2.5-7B-Instruct:
    .venv/bin/python scripts/bench_engine_l2_gpu.py --model models/Qwen2.5-7B-Instruct \
        --device cuda --dtype float16 --attn-backend paged_flash --block-size 256 \
        --context-tokens 4096,8192,16384 --query-tokens 64 --iters 8 \
        --json results/evolving_infra_7b_engine_l2.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emberserve.config import EngineConfig, MLAConfig, ModelConfig, MoEConfig  # noqa: E402
from emberserve.engine import LLMEngine  # noqa: E402
from emberserve.kv.prefix_cache import EvictionPriority  # noqa: E402
from emberserve.model.deepseek import DeepseekForCausalLM  # noqa: E402
from emberserve.model.qwen2 import Qwen2ForCausalLM, reset_parameters_deterministic  # noqa: E402
from emberserve.model.weights import load_model  # noqa: E402
from emberserve.sched.request import SamplingParams  # noqa: E402


def _deterministic_prompt_ids(vocab_size: int, length: int, tag: str) -> list[int]:
    """Deterministic prompt ids derived from verbatim text/hash seeds."""
    out: list[int] = []
    counter = 0
    seed = tag.encode("utf-8")
    while len(out) < length:
        digest = hashlib.blake2b(seed + counter.to_bytes(4, "little"), digest_size=32).digest()
        for off in range(0, 32, 4):
            val = int.from_bytes(digest[off : off + 4], "little")
            out.append(2 + (val % (vocab_size - 4)))
            if len(out) >= length:
                break
        counter += 1
    return out


def _exact_float64_kl(logits_ref: torch.Tensor, logits_approx: torch.Tensor) -> dict[str, float]:
    """Exact full-vocabulary float64 KL divergence D_KL(P_ref || P_approx) in nats."""
    ref64 = logits_ref.detach().to(device="cpu", dtype=torch.float64)
    app64 = logits_approx.detach().to(device="cpu", dtype=torch.float64)
    log_p = torch.log_softmax(ref64, dim=-1)
    log_q = torch.log_softmax(app64, dim=-1)
    p = log_p.exp()
    kl = (p * (log_p - log_q)).sum(dim=-1)
    top1_match = float((ref64.argmax(dim=-1) == app64.argmax(dim=-1)).to(torch.float64).mean().item())
    return {
        "mean_kl_nats": float(kl.mean().item()),
        "p50_kl_nats": float(kl.median().item()),
        "max_kl_nats": float(kl.max().item()),
        "top1_match_rate": top1_match,
    }


def benchmark_context_size(
    model: torch.nn.Module,
    mcfg: ModelConfig,
    *,
    device: str,
    dtype: torch.dtype,
    attn_backend: str,
    block_size: int,
    ctx_tokens: int,
    query_tokens: int,
    iters: int,
    prompt_source_tokens: list[int] | None = None,
) -> dict:
    assert ctx_tokens % block_size == 0, (ctx_tokens, block_size)
    ctx_blocks = ctx_tokens // block_size
    wake_len = ctx_tokens + query_tokens
    wake_blocks = (wake_len + block_size - 1) // block_size
    # Size L1 tightly so two half-L1 churn prompts evict 100% of the sleeping prefix into L2
    # while keeping every single prompt strictly <= wake_len (within max_position_embeddings).
    l1_blocks = wake_blocks + 2
    l2_blocks = ctx_blocks * 4 + 32
    churn_part_blocks = (l1_blocks + 1) // 2
    churn_part_len = churn_part_blocks * block_size + 1
    max_len = max(wake_len, churn_part_len) + 16
    cuda = device.startswith("cuda")
    sync = torch.cuda.synchronize if cuda else (lambda: None)

    vocab = mcfg.vocab_size
    if prompt_source_tokens and len(prompt_source_tokens) >= wake_len:
        base_ctx = list(prompt_source_tokens[:ctx_tokens])
        query_sfx = list(prompt_source_tokens[ctx_tokens:wake_len])
    else:
        base_ctx = _deterministic_prompt_ids(vocab, ctx_tokens, f"ctx:{ctx_tokens}")
        query_sfx = _deterministic_prompt_ids(vocab, query_tokens, f"q:{ctx_tokens}:{query_tokens}")
    churn_prompt_a = _deterministic_prompt_ids(
        vocab, churn_part_len, f"churn_a:{ctx_tokens}"
    )
    churn_prompt_b = _deterministic_prompt_ids(
        vocab, churn_part_len, f"churn_b:{ctx_tokens}"
    )

    arms: tuple[tuple[str, int, str, bool | str], ...] = (
        ("no_l2_recompute", 0, "auto", False),
        ("l2_fp16_serialized", l2_blocks, "auto", False),
        ("l2_fp16_pipelined", l2_blocks, "auto", True),
        ("l2_fp16_auto", l2_blocks, "auto", "auto"),
        ("l2_fp8_serialized", l2_blocks, "fp8", False),
        ("l2_fp8_pipelined", l2_blocks, "fp8", True),
        ("l2_fp8_auto", l2_blocks, "fp8", "auto"),
    )
    arm_results: dict[str, dict] = {}
    wake_logits_by_arm: dict[str, torch.Tensor] = {}

    for arm_name, n_host, h_dtype, pipelined in arms:
        ecfg = EngineConfig(
            device=device,
            dtype=dtype,
            attn_backend=attn_backend,
            block_size=block_size,
            num_gpu_blocks=l1_blocks,
            num_host_blocks=n_host,
            host_kv_dtype=h_dtype,
            layer_pipelined_prefetch=pipelined,
            enable_prefix_caching=True,
            enable_dag_eviction=True,
            enable_cuda_graphs=False,
            max_num_seqs=8,
            max_num_batched_tokens=max_len,
            max_model_len=max_len,
        )
        eng = LLMEngine(model, mcfg, ecfg, tokenizer=None)
        sp = SamplingParams.greedy(1, ignore_eos=True)

        # Capture exact wake-step logits on iteration 0 for full-vocabulary float64 KL audit.
        p_init = base_ctx + [query_sfx[0]]
        eng.add_request("seed-0", p_init, sp)
        while eng.has_unfinished_requests():
            eng.step()
        for c_idx, cp in enumerate((churn_prompt_a, churn_prompt_b)):
            eng.add_request(f"churn-0-{c_idx}", cp, sp)
            while eng.has_unfinished_requests():
                eng.step()
        h2d_kl_before = eng.host_cache.h2d_blocks_copied if eng.host_cache is not None else 0
        eng.add_request("wake-kl", base_ctx + query_sfx, sp)
        so_kl = eng.scheduler.schedule()
        wake_logits_by_arm[arm_name] = eng.step_logits(so_kl, all_positions=True).detach().cpu()
        if n_host > 0:
            assert eng.host_cache is not None
            assert eng.host_cache.h2d_blocks_copied - h2d_kl_before == ctx_blocks, (
                f"{arm_name}: expected {ctx_blocks} L2->L1 blocks on KL check"
            )
        eng.reset()

        # 1 untimed warmup iteration (it = -1) + `iters` timed iterations (0 .. iters - 1).
        wake_latencies_ms: list[float] = []
        evict_d2h_latencies_ms: list[float] = []
        h2d_blocks_total = 0
        for it in range(-1, iters):
            salt = it + 2
            prefix_it = [(base_ctx[0] + salt) % (vocab - 4) + 2] + base_ctx[1:]
            eng.add_request(f"sleep-{it}", prefix_it + [query_sfx[0]], sp)
            while eng.has_unfinished_requests():
                eng.step()

            # Evict sleeping prefix out of L1 (spilling 100% of `ctx_blocks` into L2 when n_host > 0).
            churn_it_a = [(churn_prompt_a[0] + salt) % (vocab - 4) + 2] + churn_prompt_a[1:]
            churn_it_b = [(churn_prompt_b[0] + salt) % (vocab - 4) + 2] + churn_prompt_b[1:]
            sync()
            t_ev0 = time.perf_counter()
            for c_idx, c_seq in enumerate((churn_it_a, churn_it_b)):
                eng.add_request(f"evict-{it}-{c_idx}", c_seq, sp)
                while eng.has_unfinished_requests():
                    eng.step()
            sync()
            ev_ms = (time.perf_counter() - t_ev0) * 1e3

            # Mark temporary churn blocks DEAD_COMPACTED so `wake-{it}` measures pure L2->L1 H2D
            # restoration + `query_tokens` compute without an unrelated D2H spill of `churn_it`.
            pc = eng.block_manager._prefix
            if pc is not None:
                for c_seq in (churn_it_a, churn_it_b):
                    for h_c in eng.block_manager.full_chain_hashes(c_seq):
                        pc.set_hash_priority(h_c, EvictionPriority.DEAD_COMPACTED)

            before_h2d = eng.host_cache.h2d_blocks_copied if eng.host_cache is not None else 0
            before_d2h = eng.host_cache.d2h_blocks_copied if eng.host_cache is not None else 0
            sync()
            t0 = time.perf_counter()
            eng.add_request(f"wake-{it}", prefix_it + query_sfx, sp)
            while eng.has_unfinished_requests():
                eng.step()
            sync()
            w_ms = (time.perf_counter() - t0) * 1e3

            after_h2d = eng.host_cache.h2d_blocks_copied if eng.host_cache is not None else 0
            after_d2h = eng.host_cache.d2h_blocks_copied if eng.host_cache is not None else 0
            restored_now = after_h2d - before_h2d
            spilled_on_wake = after_d2h - before_d2h
            if n_host > 0:
                assert restored_now == ctx_blocks, (
                    f"{arm_name} iter {it}: expected {ctx_blocks} L2 blocks restored, got {restored_now}"
                )
                assert spilled_on_wake == 0, (
                    f"{arm_name} iter {it}: expected 0 D2H blocks on wake, got {spilled_on_wake}"
                )
            if it >= 0:
                wake_latencies_ms.append(w_ms)
                evict_d2h_latencies_ms.append(ev_ms)
                h2d_blocks_total += restored_now

        wake_latencies_ms.sort()
        q25 = wake_latencies_ms[len(wake_latencies_ms) // 4]
        q75 = wake_latencies_ms[(3 * len(wake_latencies_ms)) // 4]
        hc = eng.host_cache
        arm_results[arm_name] = {
            "wake_p50_ms": statistics.median(wake_latencies_ms),
            "wake_mean_ms": statistics.mean(wake_latencies_ms),
            "wake_iqr_ms": [q25, q75],
            "evict_d2h_step_p50_ms": statistics.median(evict_d2h_latencies_ms),
            "h2d_blocks_per_wake": h2d_blocks_total / max(1, iters),
            "prefill_tokens_computed_on_wake": query_tokens if n_host > 0 else wake_len,
            "l2_bytes_per_token": (
                hc.bytes_per_block_all_layers() / block_size if hc is not None else 0.0
            ),
            "pipelined_prefetch_steps": hc.pipelined_prefetch_steps if hc is not None else 0,
            "bulk_prefetch_steps": hc.bulk_prefetch_steps if hc is not None else 0,
            "last_prefetch_was_pipelined": (
                hc.last_prefetch_was_pipelined if hc is not None else False
            ),
        }

    kl_fp16_pipe_vs_recompute = _exact_float64_kl(
        wake_logits_by_arm["no_l2_recompute"][-query_tokens:],
        wake_logits_by_arm["l2_fp16_pipelined"],
    )
    kl_fp8_vs_fp16 = _exact_float64_kl(
        wake_logits_by_arm["l2_fp16_pipelined"],
        wake_logits_by_arm["l2_fp8_pipelined"],
    )
    kl_fp8_auto_vs_fp16_auto = _exact_float64_kl(
        wake_logits_by_arm["l2_fp16_auto"],
        wake_logits_by_arm["l2_fp8_auto"],
    )
    return {
        "context_tokens": ctx_tokens,
        "query_tokens": query_tokens,
        "arms": arm_results,
        "speedup_fp16_pipe_vs_recompute": (
            arm_results["no_l2_recompute"]["wake_p50_ms"]
            / arm_results["l2_fp16_pipelined"]["wake_p50_ms"]
        ),
        "speedup_fp16_auto_vs_recompute": (
            arm_results["no_l2_recompute"]["wake_p50_ms"]
            / arm_results["l2_fp16_auto"]["wake_p50_ms"]
        ),
        "speedup_fp8_pipe_vs_fp16_serial": (
            arm_results["l2_fp16_serialized"]["wake_p50_ms"]
            / arm_results["l2_fp8_pipelined"]["wake_p50_ms"]
        ),
        "speedup_fp8_auto_vs_fp16_serial": (
            arm_results["l2_fp16_serialized"]["wake_p50_ms"]
            / arm_results["l2_fp8_auto"]["wake_p50_ms"]
        ),
        "speedup_fp8_pipe_vs_recompute": (
            arm_results["no_l2_recompute"]["wake_p50_ms"]
            / arm_results["l2_fp8_pipelined"]["wake_p50_ms"]
        ),
        "speedup_fp8_auto_vs_recompute": (
            arm_results["no_l2_recompute"]["wake_p50_ms"]
            / arm_results["l2_fp8_auto"]["wake_p50_ms"]
        ),
        "exact_float64_full_vocab_kl": {
            "fp16_l2_vs_full_recompute": kl_fp16_pipe_vs_recompute,
            "fp8_l2_vs_fp16_l2": kl_fp8_vs_fp16,
            "fp8_auto_vs_fp16_auto": kl_fp8_auto_vs_fp16_auto,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=None)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--tiny-mla", action="store_true",
                    help="run $0 CPU smoke check on a tiny MLA + MoE DeepseekForCausalLM")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--attn-backend", default="paged_torch")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--context-tokens", default="4096,8192,16384")
    ap.add_argument("--query-tokens", default="64",
                    help="comma-separated query token counts appended on wake (e.g. 64 or 64,512)")
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--prompt-tokens-json", default=None,
                    help="optional JSON file of tokenized real public trajectory tokens")
    ap.add_argument("--eval-swe-text-json", default=None,
                    help="optional JSON list of verbatim SWE-agent evaluation trajectories to tokenize")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    dtype = EngineConfig.dtype_from_str(args.dtype)
    if args.tiny_mla:
        mcfg = ModelConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=4096,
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
        model: torch.nn.Module = DeepseekForCausalLM(mcfg)
        reset_parameters_deterministic(model, 17)
        model = model.to(args.device, dtype).eval()
        model_name = "tiny_mla_moe"
    elif args.tiny:
        mcfg = ModelConfig.tiny(num_hidden_layers=4, max_position_embeddings=4096)
        model = Qwen2ForCausalLM(mcfg)
        reset_parameters_deterministic(model, 11)
        model = model.to(args.device, dtype).eval()
        model_name = "tiny"
    else:
        if not args.model:
            raise SystemExit("--model DIR required unless --tiny or --tiny-mla")
        model = load_model(args.model, device=args.device, dtype=dtype).eval()
        mcfg = ModelConfig.from_hf_dir(args.model)
        model_name = Path(args.model).name

    real_tokens: list[int] | None = None
    prompt_source = "deterministic_hash"
    if args.prompt_tokens_json:
        real_tokens = json.loads(Path(args.prompt_tokens_json).read_text())
        prompt_source = f"tokens_json:{Path(args.prompt_tokens_json).name}"
    elif args.eval_swe_text_json and args.model:
        from emberserve.tokenizer import Tokenizer, has_tokenizer

        if has_tokenizer(args.model):
            tok = Tokenizer(args.model)
            entries = json.loads(Path(args.eval_swe_text_json).read_text())
            encoded: list[int] = []
            for ent in entries:
                encoded.extend(tok.encode(ent["text"]))
            real_tokens = encoded
            ids = [str(ent.get("instance_id", "?")) for ent in entries]
            prompt_source = f"nebius/SWE-agent-trajectories:{','.join(ids)}"

    ctx_list = [int(x.strip()) for x in args.context_tokens.split(",") if x.strip()]
    q_list = [int(x.strip()) for x in str(args.query_tokens).split(",") if x.strip()]
    rows = []
    for q_tok in q_list:
        for ctx in ctx_list:
            r = benchmark_context_size(
                model,
                mcfg,
                device=args.device,
                dtype=dtype,
                attn_backend=args.attn_backend,
                block_size=args.block_size,
                ctx_tokens=ctx,
                query_tokens=q_tok,
                iters=args.iters,
                prompt_source_tokens=real_tokens,
            )
            rows.append(r)
            a = r["arms"]
            kl8 = r["exact_float64_full_vocab_kl"]["fp8_l2_vs_fp16_l2"]
            print(
                f"ctx={ctx:>6} q={q_tok:>4} | "
                f"recomp={a['no_l2_recompute']['wake_p50_ms']:>7.2f} ms | "
                f"fp16_ser={a['l2_fp16_serialized']['wake_p50_ms']:>7.2f} | "
                f"fp16_pipe={a['l2_fp16_pipelined']['wake_p50_ms']:>7.2f} | "
                f"fp16_auto={a['l2_fp16_auto']['wake_p50_ms']:>7.2f} | "
                f"fp8_ser={a['l2_fp8_serialized']['wake_p50_ms']:>7.2f} | "
                f"fp8_pipe={a['l2_fp8_pipelined']['wake_p50_ms']:>7.2f} | "
                f"fp8_auto={a['l2_fp8_auto']['wake_p50_ms']:>7.2f} ms "
                f"({r['speedup_fp8_auto_vs_recompute']:.2f}x vs recomp, "
                f"FP8 full-vocab KL mean={kl8['mean_kl_nats']:.2e} max={kl8['max_kl_nats']:.2e} "
                f"top1={kl8['top1_match_rate']*100:.1f}%)",
                flush=True,
            )

    if args.json:
        out_p = Path(args.json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {
                    "kind": "bench_engine_l2_gpu",
                    "model": model_name,
                    "is_mla": mcfg.mla is not None,
                    "is_moe": mcfg.moe is not None,
                    "model_kv_bytes_per_token_l1": mcfg.kv_bytes_per_token(dtype),
                    "device": args.device,
                    "dtype": args.dtype,
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                    "attn_backend": args.attn_backend,
                    "block_size": args.block_size,
                    "iters": args.iters,
                    "prompt_source": prompt_source,
                    "prompt_source_total_tokens": len(real_tokens) if real_tokens else 0,
                    "rows": rows,
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
