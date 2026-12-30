"""Standalone SVReg-gated zero-pickle `.safetensors` contrastive steering calibrator CLI.

Splits `--pairs-jsonl` (`{"positive": "...", "negative": "..."}`) into a disjoint calibration
slice (first 75%, min 2 pairs) and a held-out SVReg validation slice (last 25%, min 1 pair),
extracts mid-layer contrastive `LayerSteering` operators (erasing the `negative - positive`
subspace and optionally pushing `+alpha` along `positive - negative`), runs `LLMEngine` over
the held-out validation prompts with `capture_diagnostics=True`, and audits the rollout
activations with exact `float64` `compute_svreg_profile`.

If `svreg["summary"]["passed"]` is False and `--allow-unsafe` is not set, `--out` is skipped
(or removed if pre-existing) and the CLI exits with return code `2`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

# Prevent OpenBLAS / MKL thread-pool futex thrashing inside CPU-quota-capped GPU containers
# during float64 SVD (`np.linalg.svd`) on 32-128 core multi-tenant hosts.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emberserve.config import EngineConfig, ModelConfig  # noqa: E402
from emberserve.engine import LLMEngine  # noqa: E402
from emberserve.model.deepseek import DeepseekForCausalLM  # noqa: E402
from emberserve.model.qwen2 import Qwen2ForCausalLM, reset_parameters_deterministic  # noqa: E402
from emberserve.model.weights import load_model  # noqa: E402
from emberserve.sched.request import SamplingParams  # noqa: E402
from emberserve.steering import (  # noqa: E402
    LayerSteering,
    SubspaceSteeringSpec,
    _check_safetensors_path,
    compute_latent_geometry_profile,
    compute_svreg_profile,
    orthonormal_basis_f64,
    save_steering_profiles_safetensors,
)
from emberserve.tokenizer import Tokenizer, has_tokenizer  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _pair_steer_start_pos(p_ids: list[int], n_ids: list[int]) -> int:
    """Return causal post-prefix offset (always skipping BOS token 0 when len >= 3).

    For paired prompts sharing a user/question prefix (e.g. `Q: ...\\nA: <pos>` vs
    `Q: ...\\nA: <neg>`), `p_ids[:lcp] == n_ids[:lcp]` produce identical causal
    activations, so including `0..lcp-1` in unequal-length sequence means injects a
    `(1/len(neg) - 1/len(pos)) * sum_{t < lcp} h[t]` attention-sink artifact.
    """
    lcp = _common_prefix_len(p_ids, n_ids)
    max_safe = max(0, min(len(p_ids), len(n_ids)) - 2)
    return min(max(1, lcp), max_safe)


def _encode_prompt(text: str, tokenizer: Tokenizer | None, vocab_size: int) -> list[int]:
    if tokenizer is not None:
        ids = list(tokenizer.encode(text))
    else:
        span = max(1, vocab_size - 2)
        ids = [2 + (b % span) for b in text.encode("utf-8")]
    if len(ids) < 2:
        ids = (ids + [2, 3])[:2]
    return ids


def load_and_split_pairs(
    jsonl_path: Path,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"pairs JSONL file not found: {jsonl_path}")

    pairs: list[dict[str, str]] = []
    for line_no, raw_line in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if not isinstance(obj, dict):
            raise ValueError(f"{jsonl_path}:{line_no}: expected JSON object")
        pos = str(obj.get("positive", "")).strip()
        neg = str(obj.get("negative", "")).strip()
        if not pos or not neg:
            raise ValueError(f"{jsonl_path}:{line_no}: both 'positive' and 'negative' must be non-empty")
        if pos == neg:
            raise ValueError(f"{jsonl_path}:{line_no}: 'positive' and 'negative' must differ")
        pairs.append({"positive": pos, "negative": neg})

    n_total = len(pairs)
    if n_total < 3:
        raise ValueError(
            f"Need >= 3 contrastive pairs for disjoint calibration (min 2) + validation (min 1), got {n_total}"
        )

    n_cal = min(n_total - 1, max(2, int(0.75 * n_total)))
    cal_pairs = pairs[:n_cal]
    val_pairs = pairs[n_cal:]

    cal_texts = {p["positive"] for p in cal_pairs} | {p["negative"] for p in cal_pairs}
    val_texts = {p["positive"] for p in val_pairs} | {p["negative"] for p in val_pairs}
    overlap = cal_texts & val_texts
    if overlap:
        raise ValueError(
            f"Calibration and held-out SVReg validation splits overlap on {len(overlap)} prompt(s)"
        )
    return cal_pairs, val_pairs


def _select_mid_layers(num_hidden_layers: int) -> list[int]:
    lo = max(0, num_hidden_layers // 4)
    hi = max(lo + 1, (3 * num_hidden_layers) // 4)
    return list(range(lo, min(num_hidden_layers, lo + max(1, min(6, hi - lo)))))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Calibrate and SVReg-gate a zero-pickle .safetensors activation steering profile."
    )
    p.add_argument("--model", default=None, help="HF snapshot directory (required unless --tiny)")
    p.add_argument("--tiny", action="store_true", help="Use deterministic $0 CPU tiny model fixture")
    p.add_argument("--pairs-jsonl", required=True, help="JSONL file of {'positive': ..., 'negative': ...}")
    p.add_argument("--out", required=True, help="Output .safetensors path")
    p.add_argument("--audit-json", default=None, help="Optional output path for JSON SVReg audit report")
    p.add_argument("--profile-name", default="custom_dsc", help="Steering profile name inside .safetensors")
    p.add_argument("--rank", type=int, default=1, help="Subspace erasure rank (>= 1)")
    p.add_argument("--beta", type=float, default=1.0, help="Orthogonal projection strength beta")
    p.add_argument(
        "--alpha-rms-frac",
        type=float,
        default=0.0,
        help="Additive push along (positive - negative) in units of calibration layer RMS * sqrt(d_model)",
    )
    p.add_argument(
        "--collapse-floor",
        type=float,
        default=0.50,
        help="Minimum allowed off-target 5th-percentile slice variance ratio",
    )
    p.add_argument(
        "--rms-drift-tol",
        type=float,
        default=0.10,
        help="Maximum allowed relative hidden-state RMS drift on held-out validation rollouts",
    )
    p.add_argument(
        "--allow-unsafe",
        action="store_true",
        help="Write --out even when held-out SVReg validation fails (default: reject with exit code 2)",
    )
    p.add_argument("--device", default=None, help="Execution device (default: cpu for --tiny, else auto)")
    p.add_argument(
        "--dtype",
        choices=["float32", "float16", "bfloat16"],
        default=None,
        help="Model dtype (default: float32 on CPU, float16 on CUDA)",
    )
    p.add_argument("--attn-backend", default=None, help="Attention backend override")
    p.add_argument("--block-size", type=int, default=None, help="KV block size override")
    p.add_argument("--val-gen-tokens", type=int, default=4, help="Generated tokens per validation prompt")
    p.add_argument("--n-directions", type=int, default=256, help="SVReg random unit slice directions")
    p.add_argument("--seed", type=int, default=20261101, help="Deterministic SVReg and tiny-model seed")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.tiny and not args.model:
        raise SystemExit("error: either --model <dir> or --tiny is required")

    out_path = _check_safetensors_path(args.out)
    profile_name = str(args.profile_name).strip()
    if not profile_name:
        raise ValueError("--profile-name must be non-empty")
    if args.rank < 1:
        raise ValueError(f"--rank must be >= 1, got {args.rank}")
    if float(args.beta) == 0.0 and float(args.alpha_rms_frac) == 0.0:
        raise ValueError("At least one of --beta or --alpha-rms-frac must be non-zero")

    cal_pairs, val_pairs = load_and_split_pairs(Path(args.pairs_jsonl))

    if args.tiny:
        device = args.device or "cpu"
        dtype_str = args.dtype or "float32"
        dtype = EngineConfig.dtype_from_str(dtype_str)
        mcfg = ModelConfig.tiny(num_hidden_layers=4, max_position_embeddings=2048)
        model: torch.nn.Module = Qwen2ForCausalLM(mcfg)
        reset_parameters_deterministic(model, int(args.seed) & 0x7FFFFFFF)
        model = model.to(device=device, dtype=dtype).eval()
        tokenizer: Tokenizer | None = None
        model_tag = "tiny_cpu_fixture"
    else:
        assert args.model is not None
        model_dir = Path(args.model)
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype_str = args.dtype or ("float16" if device.startswith("cuda") else "float32")
        dtype = EngineConfig.dtype_from_str(dtype_str)
        mcfg = ModelConfig.from_hf_dir(model_dir)
        model = load_model(model_dir, device=device, dtype=dtype)
        tokenizer = Tokenizer(model_dir) if has_tokenizer(model_dir) else None
        model_tag = str(model_dir)

    if args.rank >= mcfg.hidden_size:
        raise ValueError(
            f"--rank ({args.rank}) must be < model hidden_size ({mcfg.hidden_size}) so off-target complement exists"
        )

    is_cuda = device.startswith("cuda")
    is_mla = mcfg.mla is not None
    if args.attn_backend:
        attn_backend = args.attn_backend
    elif is_mla:
        attn_backend = "mla_triton" if is_cuda else "mla_torch"
    else:
        attn_backend = "paged_flash" if is_cuda else "paged_torch"
    block_size = args.block_size or (256 if is_cuda else 16)

    mid_layers = _select_mid_layers(mcfg.num_hidden_layers)
    d_model = mcfg.hidden_size
    cap_tokens = min(int(mcfg.max_position_embeddings) - max(16, block_size), 2048)

    cal_encoded: list[tuple[list[int], list[int], int]] = []
    max_seq = 16
    for pair in cal_pairs:
        p_ids = _encode_prompt(pair["positive"], tokenizer, mcfg.vocab_size)[:cap_tokens]
        n_ids = _encode_prompt(pair["negative"], tokenizer, mcfg.vocab_size)[:cap_tokens]
        s_pos = _pair_steer_start_pos(p_ids, n_ids)
        cal_encoded.append((p_ids, n_ids, s_pos))
        max_seq = max(max_seq, len(p_ids), len(n_ids))

    val_encoded: list[tuple[list[int], int]] = []
    val_gen = max(2, int(args.val_gen_tokens))
    for pair in val_pairs:
        p_ids = _encode_prompt(pair["positive"], tokenizer, mcfg.vocab_size)[:cap_tokens]
        n_ids = _encode_prompt(pair["negative"], tokenizer, mcfg.vocab_size)[:cap_tokens]
        s_pos = _pair_steer_start_pos(p_ids, n_ids)
        val_encoded.append((n_ids, s_pos))
        val_encoded.append((p_ids, s_pos))
        max_seq = max(max_seq, len(p_ids) + val_gen, len(n_ids) + val_gen)

    max_model_len = max_seq + 2 * block_size
    num_blocks = max(32, (max_model_len // block_size + 2) * 4 + 16)

    def _make_engine() -> LLMEngine:
        assert isinstance(model, (Qwen2ForCausalLM, DeepseekForCausalLM))
        return LLMEngine(
            model,  # type: ignore[arg-type]
            mcfg,
            EngineConfig(
                device=device,
                dtype=dtype,
                attn_backend=attn_backend,
                block_size=block_size,
                num_gpu_blocks=num_blocks,
                enable_prefix_caching=False,
                max_num_seqs=8,
                max_num_batched_tokens=max_model_len * 2,
                max_model_len=max_model_len,
            ),
            tokenizer=None,
        )

    # 1. Capture unsteered post-layer activations across calibration pairs.
    cal_eng = _make_engine()
    dummy_v = np.zeros(d_model, dtype=np.float64)
    dummy_v[0] = 1.0
    sp_probe = SamplingParams.greedy(1, ignore_eos=True)

    pos_acts_by_layer: dict[int, list[np.ndarray]] = {li: [] for li in mid_layers}
    neg_acts_by_layer: dict[int, list[np.ndarray]] = {li: [] for li in mid_layers}
    for idx, (p_ids, n_ids, s_pos) in enumerate(cal_encoded):
        for kind, seq_ids, bucket in (
            ("pos", p_ids, pos_acts_by_layer),
            ("neg", n_ids, neg_acts_by_layer),
        ):
            probe = SubspaceSteeringSpec(
                {li: LayerSteering(vector=dummy_v, alpha=1e-30, beta=0.0) for li in mid_layers},
                steer_start_pos=s_pos,
                label=f"cal_{kind}_{idx}",
                capture_diagnostics=True,
            )
            cal_eng.add_request(f"cal-{kind}-{idx}", seq_ids, sp_probe, steering=probe)
            while cal_eng.has_unfinished_requests():
                cal_eng.step()
            captured_before, _ = probe.captured_activations()
            for li in mid_layers:
                bucket[li].append(captured_before[li].double().numpy())
            cal_eng.reset()
    del cal_eng

    # 2. Construct per-layer contrastive LayerSteering operators.
    layer_map: dict[int, LayerSteering] = {}
    cal_rms_by_layer: dict[str, float] = {}
    alpha_by_layer: dict[str, float] = {}

    for li in mid_layers:
        pos_list = pos_acts_by_layer[li]
        neg_list = neg_acts_by_layer[li]
        pair_diffs = np.stack(
            [neg_arr.mean(axis=0) - pos_arr.mean(axis=0) for pos_arr, neg_arr in zip(pos_list, neg_list)],
            axis=0,
        )
        mean_neg_minus_pos = pair_diffs.mean(axis=0)
        q1 = orthonormal_basis_f64(mean_neg_minus_pos)
        if q1.shape[0] == 0:
            q1 = np.zeros((1, d_model), dtype=np.float64)
            q1[0, li % d_model] = 1.0

        neg_pooled = np.vstack(neg_list)
        pos_pooled = np.vstack(pos_list)
        if args.rank > 1:
            res = np.vstack([pair_diffs, neg_pooled - neg_pooled.mean(axis=0, keepdims=True)])
            res = res - (res @ q1.T) @ q1
            _, _, vh = np.linalg.svd(res, full_matrices=False)
            take = min(int(args.rank) - 1, vh.shape[0], max(0, d_model - 1 - q1.shape[0]))
            q_basis = orthonormal_basis_f64(np.vstack([q1, vh[:take]]) if take > 0 else q1)
        else:
            q_basis = q1

        # Exact unit vector along (positive - negative), preserving orientation prior to SVD sign canonicalization.
        pos_minus_neg = -mean_neg_minus_pos
        pmn_norm = float(np.linalg.norm(pos_minus_neg))
        if pmn_norm > 1e-12:
            pos_unit = pos_minus_neg / pmn_norm
        else:
            pos_unit = -q1[0]

        pooled_all = np.vstack([pos_pooled, neg_pooled])
        rms_l = float(np.mean(np.sqrt(np.mean(np.square(pooled_all), axis=1))))
        alpha_l = float(args.alpha_rms_frac) * rms_l * math.sqrt(float(d_model))

        cal_rms_by_layer[str(li)] = round(rms_l, 6)
        alpha_by_layer[str(li)] = round(alpha_l, 6)
        layer_map[li] = LayerSteering(
            basis=q_basis,
            beta=float(args.beta),
            vector=pos_unit if alpha_l != 0.0 else None,
            alpha=alpha_l if alpha_l != 0.0 else 0.0,
        )

    # 3. Run LLMEngine over held-out validation prompts at each pair's post-prefix offset.
    val_eng = _make_engine()
    val_before_chunks: dict[int, list[torch.Tensor]] = {li: [] for li in mid_layers}
    val_after_chunks: dict[int, list[torch.Tensor]] = {li: [] for li in mid_layers}
    sp_val = SamplingParams.greedy(val_gen, ignore_eos=True)
    target_subspaces: dict[int, np.ndarray] | None = None
    for idx, (seq_ids, s_pos) in enumerate(val_encoded):
        val_spec = SubspaceSteeringSpec(
            layer_map,
            steer_start_pos=s_pos,
            label=f"{profile_name}_val_{idx}",
            capture_diagnostics=True,
        )
        if target_subspaces is None:
            target_subspaces = val_spec.target_subspaces()
        val_eng.add_request(f"val-{idx}", seq_ids, sp_val, steering=val_spec)
        while val_eng.has_unfinished_requests():
            val_eng.step()
        b_i, a_i = val_spec.captured_activations()
        for li in mid_layers:
            if li in b_i:
                val_before_chunks[li].append(b_i[li])
                val_after_chunks[li].append(a_i[li])
        val_eng.reset()
    del val_eng

    before_val = {li: torch.cat(chunks, dim=0) for li, chunks in val_before_chunks.items() if chunks}
    after_val = {li: torch.cat(chunks, dim=0) for li, chunks in val_after_chunks.items() if chunks}
    svreg = compute_svreg_profile(
        before_val,
        after_val,
        target_subspace=target_subspaces,
        n_directions=int(args.n_directions),
        seed=int(args.seed),
        collapse_ratio_floor=float(args.collapse_floor),
        rms_drift_tol=float(args.rms_drift_tol),
    )
    latent_geometry = compute_latent_geometry_profile(
        before_val,
        after_val,
        target_subspace=target_subspaces,
        n_directions=int(args.n_directions),
        seed=int(args.seed),
    )

    passed = bool(svreg["summary"]["passed"])
    should_write = passed or bool(args.allow_unsafe)

    out_sha256: str | None = None
    if should_write:
        save_steering_profiles_safetensors(
            out_path,
            {profile_name: layer_map},
            extra_metadata={
                "calibrator": "calibrate_steering_safetensors_v1",
                "model": model_tag,
                "svreg_passed": "true" if passed else "false",
                "steered_layers": json.dumps(mid_layers),
            },
        )
        out_sha256 = _sha256_file(out_path)
        exit_code = 0
        gate_action = "saved" if passed else "saved_allow_unsafe"
    else:
        if out_path.exists():
            out_path.unlink()
        exit_code = 2
        gate_action = "rejected"

    audit: dict[str, Any] = {
        "schema": "emberserve_steering_calibration_audit_v1",
        "model": model_tag,
        "profile_name": profile_name,
        "rank": int(args.rank),
        "beta": float(args.beta),
        "alpha_rms_frac": float(args.alpha_rms_frac),
        "collapse_floor": float(args.collapse_floor),
        "rms_drift_tol": float(args.rms_drift_tol),
        "allow_unsafe": bool(args.allow_unsafe),
        "splits": {
            "n_total_pairs": len(cal_pairs) + len(val_pairs),
            "n_calibration_pairs": len(cal_pairs),
            "n_validation_pairs": len(val_pairs),
            "overlap_prompt_count": 0,
        },
        "steered_layers": mid_layers,
        "calibration_rms_by_layer": cal_rms_by_layer,
        "alpha_by_layer": alpha_by_layer,
        "passed": passed,
        "gate_action": gate_action,
        "out_written": should_write,
        "out_path": str(out_path) if should_write else None,
        "out_sha256": out_sha256,
        "exit_code": exit_code,
        "svreg": svreg,
        "latent_geometry": latent_geometry,
    }

    if args.audit_json:
        audit_path = Path(args.audit_json)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary = svreg["summary"]
    geom_summary = latent_geometry["summary"]
    msg = (
        f"[calibrate] profile={profile_name} passed={passed} action={gate_action} "
        f"off_target_min_q={summary['worst_off_target_min_quantile_slice_var_ratio']} "
        f"max_abs_rms_rel_drift={summary['max_abs_rms_rel_drift']:.4f} "
        f"min_l2_spearman={geom_summary['min_pairwise_l2_spearman']:.4f} "
        f"min_knn_jaccard={geom_summary['min_platonic_knn_jaccard']:.4f}"
    )
    print(msg, file=sys.stdout if exit_code == 0 else sys.stderr, flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
