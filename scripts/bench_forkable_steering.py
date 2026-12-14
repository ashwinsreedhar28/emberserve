"""Gap D benchmark: Forkable Steered-vs-Unsteered KV Prefix Sharing + Inline SVReg Diagnostic.

Evaluates `1` unsteered stock rollout + `K = 3` differently-steered DSC branches sharing a
multi-thousand-token SWE-agent prefix up to `steer_start_pos`, comparing:
  1. `unshared_independent`: prefix caching disabled (equivalent to mutating weights or lacking
     causal block-hash salting, requiring `1 + K` full prefix KV allocations and prefills).
  2. `forkable_l1_shared`: 100% of pre-fork L1 KV blocks shared across unsteered stock + `K`
     steered branches (`0.0` cross-branch contamination on unsteered logits, `K / (1 + K)`
     physical prefix block savings).
  3. `forkable_l2_fp8_wake`: shared prefix spilled to pinned Host-DRAM L2 (`host_kv_dtype="fp8"`,
     `layer_pipelined_prefetch="auto"`), restored once on wake, and shared across all `1 + K`
     concurrent branches.

Also extracts contrastive subspaces from real corpus activations and runs exact `float64`
`compute_svreg_profile` (256 random unit directions on `S^{d-1}` and `span(Q_target)^perp`) on
the captured rollout hidden states, verifying zero off-target collapse on surgical DSC steering
while confirming detection on a rank-collapsed negative control.

    # $0 CPU smoke check (dense GQA and MLA+MoE):
    .venv/bin/python scripts/bench_forkable_steering.py --tiny --prefix-tokens 64 --suffix-tokens 16 --gen-tokens 8
    .venv/bin/python scripts/bench_forkable_steering.py --tiny-mla --prefix-tokens 64 --suffix-tokens 16 --gen-tokens 8

    # GPU H100 benchmark on Qwen2.5-7B-Instruct or Moonlight-16B-A3B-Instruct:
    .venv/bin/python scripts/bench_forkable_steering.py --model models/Qwen2.5-7B-Instruct \
        --device cuda --dtype float16 --attn-backend paged_flash --block-size 256 \
        --prefix-tokens 8192 --suffix-tokens 64 --gen-tokens 32 --iters 5 \
        --eval-swe-text-json eval_swe_text.json \
        --json results/evolving_infra_h100_forkable_steering_7b.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emberserve.config import EngineConfig, MLAConfig, ModelConfig, MoEConfig  # noqa: E402
from emberserve.engine import LLMEngine  # noqa: E402
from emberserve.kv.prefix_cache import EvictionPriority  # noqa: E402
from emberserve.model.deepseek import DeepseekForCausalLM  # noqa: E402
from emberserve.model.qwen2 import Qwen2ForCausalLM, reset_parameters_deterministic  # noqa: E402
from emberserve.model.weights import load_model  # noqa: E402
from emberserve.sched.request import SamplingParams  # noqa: E402
from emberserve.steering import (  # noqa: E402
    LayerSteering,
    SubspaceSteeringSpec,
    compute_svreg_profile,
    orthonormal_basis_f64,
)


def _deterministic_tokens(vocab_size: int, length: int, tag: str) -> list[int]:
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


def _extract_corpus_subspaces(
    model: torch.nn.Module,
    mcfg: ModelConfig,
    *,
    device: str,
    dtype: torch.dtype,
    attn_backend: str,
    block_size: int,
    tokens_a: list[int],
    tokens_b: list[int],
    mid_layers: list[int],
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Extract real contrastive rank-1 and rank-4 orthonormal bases across `mid_layers`."""
    probe_specs: list[SubspaceSteeringSpec] = []
    d = mcfg.hidden_size
    dummy_v = np.zeros(d, dtype=np.float64)
    dummy_v[0] = 1.0
    max_len = max(len(tokens_a), len(tokens_b)) + block_size * 2

    ecfg = EngineConfig(
        device=device,
        dtype=dtype,
        attn_backend=attn_backend,
        block_size=block_size,
        num_gpu_blocks=(max_len // block_size) * 4 + 16,
        enable_prefix_caching=False,
        max_num_seqs=4,
        max_num_batched_tokens=max_len,
        max_model_len=max_len,
    )
    eng = LLMEngine(model, mcfg, ecfg, tokenizer=None)
    sp = SamplingParams.greedy(1, ignore_eos=True)
    for idx, seq_toks in enumerate((tokens_a, tokens_b)):
        # beta=0, alpha=1e-30 -> zero perturbation to activations while capturing post-layer states
        spec = SubspaceSteeringSpec(
            {li: LayerSteering(vector=dummy_v, alpha=1e-30, beta=0.0) for li in mid_layers},
            steer_start_pos=0,
            label=f"probe_{idx}",
            capture_diagnostics=True,
        )
        probe_specs.append(spec)
        eng.add_request(f"probe-{idx}", seq_toks, sp, steering=spec)
        while eng.has_unfinished_requests():
            eng.step()

    acts_a, _ = probe_specs[0].captured_activations()
    acts_b, _ = probe_specs[1].captured_activations()
    rank1_by_layer: dict[int, np.ndarray] = {}
    rank4_by_layer: dict[int, np.ndarray] = {}
    for li in mid_layers:
        xa = acts_a[li].double().numpy()
        xb = acts_b[li].double().numpy()
        mean_diff = xa.mean(axis=0) - xb.mean(axis=0)
        q1 = orthonormal_basis_f64(mean_diff)
        if q1.shape[0] == 0:
            fallback = np.zeros((1, d), dtype=np.float64)
            fallback[0, li % d] = 1.0
            q1 = fallback
        centered = xa - xb.mean(axis=0, keepdims=True)
        centered = centered - (centered @ q1.T) @ q1
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        take = min(3, vh.shape[0], max(0, d - 1))
        q4 = orthonormal_basis_f64(np.vstack([q1, vh[:take]]) if take > 0 else q1)
        rank1_by_layer[li] = q1
        rank4_by_layer[li] = q4
    return rank1_by_layer, rank4_by_layer


def run_forkable_benchmark(
    model: torch.nn.Module,
    mcfg: ModelConfig,
    *,
    device: str,
    dtype: torch.dtype,
    attn_backend: str,
    block_size: int,
    prefix_tokens: int,
    suffix_tokens: int,
    gen_tokens: int,
    iters: int,
    real_tokens: list[int] | None,
    prompt_source: str,
) -> dict:
    assert prefix_tokens % block_size == 0, (prefix_tokens, block_size)
    cuda = device.startswith("cuda")
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    vocab = mcfg.vocab_size
    n_layers = mcfg.num_hidden_layers
    lo = max(0, n_layers // 4)
    hi = max(lo + 1, (3 * n_layers) // 4)
    mid_layers = list(range(lo, min(n_layers, lo + max(1, min(6, hi - lo)))))

    need_total = prefix_tokens + 4 * max(suffix_tokens, 64) + 512
    if real_tokens and len(real_tokens) >= need_total:
        shared_prefix = list(real_tokens[:prefix_tokens])
        suffix_pool = [
            list(
                real_tokens[
                    prefix_tokens + b * suffix_tokens : prefix_tokens + (b + 1) * suffix_tokens
                ]
            )
            for b in range(4)
        ]
        probe_len = min(256, max(32, suffix_tokens * 2))
        probe_a = list(real_tokens[prefix_tokens : prefix_tokens + probe_len])
        probe_b = list(
            real_tokens[prefix_tokens + probe_len : prefix_tokens + 2 * probe_len]
        )
    else:
        shared_prefix = _deterministic_tokens(vocab, prefix_tokens, f"shared:{prefix_tokens}")
        suffix_pool = [
            _deterministic_tokens(vocab, suffix_tokens, f"sfx:{b}:{suffix_tokens}")
            for b in range(4)
        ]
        probe_a = _deterministic_tokens(vocab, 64, "probe_a")
        probe_b = _deterministic_tokens(vocab, 64, "probe_b")

    # Branch 0 and Branch 1 share the EXACT SAME suffix tokens too on the parity check so we verify
    # causal salting prevents post-fork KV collisions even when raw token IDs are 100% identical!
    branch_prompts = [
        shared_prefix + suffix_pool[0],
        shared_prefix + suffix_pool[0],
        shared_prefix + suffix_pool[1],
        shared_prefix + suffix_pool[2],
    ]

    rank1_basis, rank4_basis = _extract_corpus_subspaces(
        model,
        mcfg,
        device=device,
        dtype=dtype,
        attn_backend=attn_backend,
        block_size=block_size,
        tokens_a=probe_a,
        tokens_b=probe_b,
        mid_layers=mid_layers,
    )

    def make_branch_specs(*, capture: bool) -> list[SubspaceSteeringSpec | None]:
        s1 = SubspaceSteeringSpec(
            {li: LayerSteering(basis=rank1_basis[li], beta=1.0) for li in mid_layers},
            steer_start_pos=prefix_tokens,
            label="dsc_orth_rank1",
            capture_diagnostics=capture,
        )
        s2 = SubspaceSteeringSpec(
            {li: LayerSteering(basis=rank4_basis[li], beta=1.0) for li in mid_layers},
            steer_start_pos=prefix_tokens,
            label="dsc_orth_rank4",
            capture_diagnostics=capture,
        )
        s3 = SubspaceSteeringSpec(
            {
                li: LayerSteering(
                    basis=rank1_basis[li],
                    beta=1.0,
                    vector=rank1_basis[li][0],
                    alpha=-0.35,
                )
                for li in mid_layers
            },
            steer_start_pos=prefix_tokens,
            label="dsc_orth_plus_additive",
            capture_diagnostics=False,
        )
        return [None, s1, s2, s3]

    n_branches = 4
    prefix_blocks = prefix_tokens // block_size
    per_branch_post_blocks = (suffix_tokens + gen_tokens + block_size - 1) // block_size + 1
    max_seq_len = prefix_tokens + suffix_tokens + gen_tokens + block_size

    # 1. Exact Contamination & Parity Audit + Inline SVReg Diagnostic Capture.
    sp_gen = SamplingParams.greedy(gen_tokens, ignore_eos=True)
    sp_one = SamplingParams.greedy(1, ignore_eos=True)
    ref_ecfg = EngineConfig(
        device=device,
        dtype=dtype,
        attn_backend=attn_backend,
        block_size=block_size,
        num_gpu_blocks=n_branches * (prefix_blocks + per_branch_post_blocks) + 16,
        enable_prefix_caching=False,
        max_num_seqs=16,
        max_num_batched_tokens=n_branches * max_seq_len,
        max_model_len=max_seq_len,
    )
    eng_iso = LLMEngine(model, mcfg, ref_ecfg, tokenizer=None)
    # Isolated unsteered logits & multi-token greedy trajectory
    eng_iso.add_request("iso-log-0", branch_prompts[0], sp_one)
    iso_unsteered_logits = eng_iso.step_logits(
        eng_iso.scheduler.schedule(), all_positions=False
    ).detach().cpu()
    eng_iso.reset()

    iso_specs = make_branch_specs(capture=False)
    iso_outputs: dict[int, list[int]] = {}
    for b_idx in range(n_branches):
        eng_iso.add_request(
            f"iso-{b_idx}", branch_prompts[b_idx], sp_gen, steering=iso_specs[b_idx]
        )
        out_toks: list[int] = []
        while eng_iso.has_unfinished_requests():
            for ro in eng_iso.step():
                if ro.finished:
                    out_toks = list(ro.output_token_ids)
        iso_outputs[b_idx] = out_toks
        eng_iso.reset()

    # Shared-prefix concurrent multi-branch execution + SVReg activation capture
    shared_ecfg = EngineConfig(
        device=device,
        dtype=dtype,
        attn_backend=attn_backend,
        block_size=block_size,
        num_gpu_blocks=prefix_blocks + n_branches * per_branch_post_blocks + 16,
        enable_prefix_caching=True,
        enable_dag_eviction=True,
        max_num_seqs=16,
        max_num_batched_tokens=n_branches * max_seq_len,
        max_model_len=max_seq_len,
    )
    eng_sh = LLMEngine(model, mcfg, shared_ecfg, tokenizer=None)
    # Populate shared prefix cache once, then fork all 4 branches concurrently!
    eng_sh.add_request("seed-prefix", shared_prefix + [branch_prompts[0][prefix_tokens]], sp_one)
    while eng_sh.has_unfinished_requests():
        eng_sh.step()

    diag_specs = make_branch_specs(capture=True)
    for b_idx in range(n_branches):
        eng_sh.add_request(
            f"sh-log-{b_idx}", branch_prompts[b_idx], sp_one, steering=diag_specs[b_idx]
        )
    so_sh_log = eng_sh.scheduler.schedule()
    assert len(so_sh_log.scheduled) == n_branches
    # Every single branch (unsteered AND 3 steered!) must reuse 100% of `prefix_tokens`!
    assert all(r.num_computed_tokens == prefix_tokens for r in so_sh_log.scheduled), [
        r.num_computed_tokens for r in so_sh_log.scheduled
    ]
    shared_logits = eng_sh.step_logits(so_sh_log, all_positions=False).detach().cpu()
    unsteered_logit_max_abs_diff = float(
        (iso_unsteered_logits[0].double() - shared_logits[0].double()).abs().max().item()
    )
    b0_vs_b1_logit_max_abs_diff = float(
        (shared_logits[0].double() - shared_logits[1].double()).abs().max().item()
    )
    assert b0_vs_b1_logit_max_abs_diff > 1e-4, "steered branch 1 did not diverge from unsteered!"
    eng_sh.reset()

    # Full multi-step concurrent generation + SVReg diagnostic capture
    eng_sh.add_request("seed-prefix-2", shared_prefix + [branch_prompts[0][prefix_tokens]], sp_one)
    while eng_sh.has_unfinished_requests():
        eng_sh.step()
    cap_specs = make_branch_specs(capture=True)
    for b_idx in range(n_branches):
        eng_sh.add_request(
            f"fork-{b_idx}", branch_prompts[b_idx], sp_gen, steering=cap_specs[b_idx]
        )
    shared_outputs: dict[int, list[int]] = {}
    peak_used_blocks_shared = 0
    while eng_sh.has_unfinished_requests():
        peak_used_blocks_shared = max(peak_used_blocks_shared, eng_sh.block_manager.stats().num_used)
        for ro in eng_sh.step():
            if ro.finished:
                b_i = int(ro.request_id.split("-")[1])
                shared_outputs[b_i] = list(ro.output_token_ids)

    unsteered_exact_token_match = shared_outputs[0] == iso_outputs[0]
    steered_exact_token_matches = [
        shared_outputs[b_i] == iso_outputs[b_i] for b_i in range(1, n_branches)
    ]

    assert cap_specs[1] is not None and cap_specs[2] is not None
    svreg_rank1 = cap_specs[1].svreg_profile(n_directions=256, seed=20261101)
    svreg_rank4 = cap_specs[2].svreg_profile(n_directions=256, seed=20261101)

    # Negative control: RMS-rescaled off-target rank collapse (retains only top-2 principal axes
    # in span(Q_target)^perp and rescales per-sample RMS back to pre-edit RMS).
    acts_before_r1, _ = cap_specs[1].captured_activations()
    collapsed_after: dict[int, np.ndarray] = {}
    for li, xb_t in acts_before_r1.items():
        xb = xb_t.double().numpy()
        q_tgt = rank1_basis[li]
        xb_off = xb - (xb @ q_tgt.T) @ q_tgt
        _, _, vh_c = np.linalg.svd(xb_off - xb_off.mean(axis=0, keepdims=True), full_matrices=False)
        keep_axes = vh_c[: min(2, vh_c.shape[0])]
        xa_c = (xb_off @ keep_axes.T) @ keep_axes
        rms_b = np.sqrt(np.mean(np.square(xb), axis=1, keepdims=True)).clip(min=1e-12)
        rms_a = np.sqrt(np.mean(np.square(xa_c), axis=1, keepdims=True)).clip(min=1e-12)
        collapsed_after[li] = xa_c * (rms_b / rms_a)
    svreg_collapse_ctrl = compute_svreg_profile(
        acts_before_r1,
        collapsed_after,
        target_subspace={li: rank1_basis[li] for li in acts_before_r1},
        n_directions=256,
        seed=20261101,
    )
    assert svreg_rank1["summary"]["off_target_collapse_detected"] is False
    assert svreg_collapse_ctrl["summary"]["off_target_collapse_detected"] is True

    # 2. Timed Rollout Comparison (`1` untimed warmup + `iters` timed iterations):
    # Arm A: Unshared independent 4-branch rollout (`enable_prefix_caching=False`).
    unshared_ms: list[float] = []
    peak_blocks_unshared = 0
    eng_unsh = LLMEngine(model, mcfg, ref_ecfg, tokenizer=None)
    for it in range(-1, iters):
        specs_it = make_branch_specs(capture=False)
        sync()
        t0 = time.perf_counter()
        for b_idx in range(n_branches):
            eng_unsh.add_request(
                f"u-{it}-{b_idx}", branch_prompts[b_idx], sp_gen, steering=specs_it[b_idx]
            )
        while eng_unsh.has_unfinished_requests():
            peak_blocks_unshared = max(
                peak_blocks_unshared, eng_unsh.block_manager.stats().num_used
            )
            eng_unsh.step()
        sync()
        dt_ms = (time.perf_counter() - t0) * 1e3
        if it >= 0:
            unshared_ms.append(dt_ms)
        eng_unsh.reset()

    # Arm B: Forkable L1-shared 4-branch rollout (prefix warm in L1, 4 branches admitted & decoded).
    l1_shared_ms: list[float] = []
    eng_l1 = LLMEngine(model, mcfg, shared_ecfg, tokenizer=None)
    for it in range(-1, iters):
        salt = it + 2
        p_it = [(shared_prefix[0] + salt) % (vocab - 4) + 2] + shared_prefix[1:]
        eng_l1.add_request(f"warm-{it}", p_it + [suffix_pool[0][0]], sp_one)
        while eng_l1.has_unfinished_requests():
            eng_l1.step()
        specs_it = make_branch_specs(capture=False)
        sync()
        t0 = time.perf_counter()
        for b_idx, sfx in enumerate(
            (suffix_pool[0], suffix_pool[0], suffix_pool[1], suffix_pool[2])
        ):
            eng_l1.add_request(
                f"l1-{it}-{b_idx}", p_it + sfx, sp_gen, steering=specs_it[b_idx]
            )
        while eng_l1.has_unfinished_requests():
            eng_l1.step()
        sync()
        dt_ms = (time.perf_counter() - t0) * 1e3
        if it >= 0:
            l1_shared_ms.append(dt_ms)
        eng_l1.reset()

    # Arm C: Forkable L2-FP8 Host-DRAM wake -> 4-branch shared fan-out!
    l2_fanout_l1_blocks = prefix_blocks + n_branches * per_branch_post_blocks + 4
    churn_part_len = ((l2_fanout_l1_blocks + 1) // 2) * block_size + 1
    churn_toks_a = _deterministic_tokens(vocab, churn_part_len, f"churn_fork_a:{prefix_tokens}")
    churn_toks_b = _deterministic_tokens(vocab, churn_part_len, f"churn_fork_b:{prefix_tokens}")
    max_l2_len = max(max_seq_len, churn_part_len + 16)
    l2_ecfg = EngineConfig(
        device=device,
        dtype=dtype,
        attn_backend=attn_backend,
        block_size=block_size,
        num_gpu_blocks=l2_fanout_l1_blocks,
        num_host_blocks=prefix_blocks * 4 + 32,
        host_kv_dtype="fp8",
        layer_pipelined_prefetch="auto",
        enable_prefix_caching=True,
        enable_dag_eviction=True,
        max_num_seqs=16,
        max_num_batched_tokens=max(n_branches * (suffix_tokens + 16), max_l2_len),
        max_model_len=max_l2_len,
    )
    eng_l2 = LLMEngine(model, mcfg, l2_ecfg, tokenizer=None)
    l2_shared_ms: list[float] = []
    l2_h2d_blocks_per_fanout: list[int] = []
    for it in range(-1, iters):
        salt = it + 2
        p_it = [(shared_prefix[0] + salt) % (vocab - 4) + 2] + shared_prefix[1:]
        eng_l2.add_request(f"sleep-{it}", p_it + [suffix_pool[0][0]], sp_one)
        while eng_l2.has_unfinished_requests():
            eng_l2.step()
        c_it_a = [(churn_toks_a[0] + salt) % (vocab - 4) + 2] + churn_toks_a[1:]
        c_it_b = [(churn_toks_b[0] + salt) % (vocab - 4) + 2] + churn_toks_b[1:]
        for c_idx, c_seq in enumerate((c_it_a, c_it_b)):
            eng_l2.add_request(f"churn-{it}-{c_idx}", c_seq, sp_one)
            while eng_l2.has_unfinished_requests():
                eng_l2.step()
        pc = eng_l2.block_manager._prefix
        if pc is not None:
            for c_seq in (c_it_a, c_it_b):
                for h_c in eng_l2.block_manager.full_chain_hashes(c_seq):
                    pc.set_hash_priority(h_c, EvictionPriority.DEAD_COMPACTED)

        assert eng_l2.host_cache is not None
        h2d_before = eng_l2.host_cache.h2d_blocks_copied
        specs_it = make_branch_specs(capture=False)
        sync()
        t0 = time.perf_counter()
        for b_idx, sfx in enumerate(
            (suffix_pool[0], suffix_pool[0], suffix_pool[1], suffix_pool[2])
        ):
            eng_l2.add_request(
                f"l2-{it}-{b_idx}", p_it + sfx, sp_gen, steering=specs_it[b_idx]
            )
        while eng_l2.has_unfinished_requests():
            eng_l2.step()
        sync()
        dt_ms = (time.perf_counter() - t0) * 1e3
        restored = eng_l2.host_cache.h2d_blocks_copied - h2d_before
        # All 4 branches share the SINGLE L2->L1 restoration of `prefix_blocks`!
        assert restored == prefix_blocks, (
            f"expected 1x L2->L1 restore ({prefix_blocks} blocks) for 4 branches, got {restored}"
        )
        if it >= 0:
            l2_shared_ms.append(dt_ms)
            l2_h2d_blocks_per_fanout.append(restored)
        eng_l2.reset()

    def _stats(xs: list[float]) -> dict[str, float | list[float]]:
        s = sorted(xs)
        return {
            "p50_ms": statistics.median(s),
            "mean_ms": statistics.mean(s),
            "iqr_ms": [s[len(s) // 4], s[(3 * len(s)) // 4]],
        }

    u_st = _stats(unshared_ms)
    l1_st = _stats(l1_shared_ms)
    l2_st = _stats(l2_shared_ms)
    bytes_per_block = mcfg.kv_bytes_per_token(dtype) * block_size

    return {
        "prefix_tokens": prefix_tokens,
        "suffix_tokens": suffix_tokens,
        "gen_tokens": gen_tokens,
        "num_branches_total": n_branches,
        "num_steered_branches": n_branches - 1,
        "steered_mid_layers": mid_layers,
        "prompt_source": prompt_source,
        "causal_safety_audit": {
            "unsteered_max_abs_logit_diff_vs_isolated": unsteered_logit_max_abs_diff,
            "unsteered_vs_steered_same_tokens_logit_diff": b0_vs_b1_logit_max_abs_diff,
            "unsteered_exact_greedy_trajectory_match": unsteered_exact_token_match,
            "steered_exact_greedy_trajectory_matches": steered_exact_token_matches,
        },
        "kv_memory_footprint": {
            "prefix_blocks_single_copy": prefix_blocks,
            "prefix_blocks_unshared_4x": prefix_blocks * n_branches,
            "prefix_kv_block_reduction_pct": 100.0 * (1.0 - 1.0 / n_branches),
            "peak_l1_blocks_unshared": peak_blocks_unshared,
            "peak_l1_blocks_forkable_shared": peak_used_blocks_shared,
            "peak_l1_bytes_unshared_mib": (peak_blocks_unshared * bytes_per_block) / (1024**2),
            "peak_l1_bytes_forkable_shared_mib": (
                peak_used_blocks_shared * bytes_per_block
            ) / (1024**2),
            "l2_h2d_blocks_restored_for_4_branches": (
                sum(l2_h2d_blocks_per_fanout) / max(1, len(l2_h2d_blocks_per_fanout))
            ),
        },
        "arms": {
            "unshared_independent_4branch": u_st,
            "forkable_l1_shared_4branch": l1_st,
            "forkable_l2_fp8_wake_4branch": l2_st,
        },
        "speedup_l1_shared_vs_unshared": float(u_st["p50_ms"]) / float(l1_st["p50_ms"]),  # type: ignore[arg-type]
        "speedup_l2_fp8_wake_vs_unshared": float(u_st["p50_ms"]) / float(l2_st["p50_ms"]),  # type: ignore[arg-type]
        "svreg_diagnostics": {
            "dsc_orth_rank1_summary": svreg_rank1["summary"],
            "dsc_orth_rank4_summary": svreg_rank4["summary"],
            "rms_preserved_collapse_control_summary": svreg_collapse_ctrl["summary"],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=None)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--tiny-mla", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--attn-backend", default="paged_torch")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--prefix-tokens", type=int, default=4096)
    ap.add_argument("--suffix-tokens", type=int, default=64)
    ap.add_argument("--gen-tokens", type=int, default=32)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--eval-swe-text-json", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    dtype = EngineConfig.dtype_from_str(args.dtype)
    if args.tiny_mla:
        mcfg = ModelConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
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
        reset_parameters_deterministic(model, 23)
        model = model.to(args.device, dtype).eval()
        model_name = "tiny_mla_moe"
    elif args.tiny:
        mcfg = ModelConfig.tiny(num_hidden_layers=4, max_position_embeddings=4096)
        model = Qwen2ForCausalLM(mcfg)
        reset_parameters_deterministic(model, 19)
        model = model.to(args.device, dtype).eval()
        model_name = "tiny"
    else:
        if not args.model:
            raise SystemExit("--model DIR required unless --tiny or --tiny-mla")
        model = load_model(args.model, device=args.device, dtype=dtype).eval()
        mcfg = ModelConfig.from_hf_dir(args.model)
        model_name = Path(args.model).name

    real_tokens: list[int] | None = None
    prompt_source = "deterministic_hash_cpu_smoke"
    if args.eval_swe_text_json and args.model:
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

    res = run_forkable_benchmark(
        model,
        mcfg,
        device=args.device,
        dtype=dtype,
        attn_backend=args.attn_backend,
        block_size=args.block_size,
        prefix_tokens=args.prefix_tokens,
        suffix_tokens=args.suffix_tokens,
        gen_tokens=args.gen_tokens,
        iters=args.iters,
        real_tokens=real_tokens,
        prompt_source=prompt_source,
    )
    out_obj = {
        "kind": "bench_forkable_steering",
        "model": model_name,
        "is_mla": mcfg.mla is not None,
        "is_moe": mcfg.moe is not None,
        "device": args.device,
        "dtype": args.dtype,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "attn_backend": args.attn_backend,
        "block_size": args.block_size,
        "iters": args.iters,
        **res,
    }
    a = res["arms"]
    sv1 = res["svreg_diagnostics"]["dsc_orth_rank1_summary"]
    svc = res["svreg_diagnostics"]["rms_preserved_collapse_control_summary"]
    print(
        f"[{model_name}] prefix={args.prefix_tokens} (1+3 branches) | "
        f"unshared={a['unshared_independent_4branch']['p50_ms']:.2f} ms | "
        f"L1_shared={a['forkable_l1_shared_4branch']['p50_ms']:.2f} ms "
        f"({res['speedup_l1_shared_vs_unshared']:.2f}x) | "
        f"L2_fp8_wake={a['forkable_l2_fp8_wake_4branch']['p50_ms']:.2f} ms "
        f"({res['speedup_l2_fp8_wake_vs_unshared']:.2f}x) | "
        f"unsteered_logit_diff={res['causal_safety_audit']['unsteered_max_abs_logit_diff_vs_isolated']:.2e} | "
        f"SVReg off-target q05={sv1['worst_off_target_min_quantile_slice_var_ratio']:.4f} "
        f"(ctrl_collapsed={svc['off_target_collapse_detected']})",
        flush=True,
    )
    if args.json:
        out_p = Path(args.json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out_obj, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
