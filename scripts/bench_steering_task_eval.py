"""Downstream public-benchmark (`openai/gsm8k`) HTTP `/v1/chat/completions` steering + SVReg eval.

End-to-end live server evaluation bridging forkable KV prefix sharing, `.safetensors` per-request
activation subspace steering (`steer_start_message_idx`), inline `float64` `compute_svreg_profile`
gating, and held-out downstream reasoning accuracy:

1. Verifies pinned `openai/gsm8k` (`gated=False`, MIT, commit `740312add88f...`) parquet SHA-256
   digests and `0` 8-gram overlap between calibration (`train:0000..train:0023`) and evaluation
   (`test:0000..test:0031`) rows against `REPRODUCIBILITY_LOCK.json`.
2. Uses `train:0014..train:0023` (`10` calibration problems) to extract contrastive verbose-vs-concise
   residual subspaces across mid-network layers and serializes `3` named profiles to a zero-pickle
   `.safetensors` bundle (`save_steering_profiles_safetensors`):
     * `dsc_concise_orth_r1`: surgical rank-1 verbose-subspace orthogonal erasure (`beta=1.0`).
     * `dsc_concise_guided_r2`: surgical rank-2 orthogonal erasure (`beta=1.0`) + RMS-calibrated
       concise direction (`alpha = 0.03 * rms_cal * sqrt(d_model)`).
     * `over_steered_collapse_ctrl`: intentionally unregularized rank-4 + high-amplitude shift
       (`alpha = 1.35 * rms_cal * sqrt(d_model)`) serving as a negative control for SVReg rejection.
3. Boots `emberserve` FastAPI/HTTP server (`create_app` with `--steering-profiles` `.safetensors`)
   and serves `1` unsteered stock + `3` steered profiles concurrently over `/v1/chat/completions`
   (`stream=True`), sharing a `29`-message (`1` system + `14`-shot `train:0000..train:0013`,
   `~2,350`-token) chat prefix via `steer_start_message_idx=29` across `32` held-out GSM8K test
   problems (`128` live chat completions).
4. Reports `lm-evaluation-harness`-compatible `strict_match` (`#### <num>`) and `flexible_extract`
   exact-match accuracy with paired bootstrap 95% CIs, generated token efficiency, 4-branch HTTP
   TTFT & wall-clock speedup vs. unshared serving, live cross-branch contamination parity check,
   and `float64` `compute_svreg_profile` pass/reject verdicts over the live HTTP activations.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import math
import random
import re
import socket
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import torch
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emberserve.config import EngineConfig, ModelConfig  # noqa: E402
from emberserve.engine import LLMEngine  # noqa: E402
from emberserve.model.qwen2 import Qwen2ForCausalLM, reset_parameters_deterministic  # noqa: E402
from emberserve.model.weights import load_model  # noqa: E402
from emberserve.sched.request import SamplingParams  # noqa: E402
from emberserve.server.app import create_app  # noqa: E402
from emberserve.server.async_engine import AsyncLLMEngine  # noqa: E402
from emberserve.steering import (  # noqa: E402
    LayerSteering,
    SubspaceSteeringSpec,
    orthonormal_basis_f64,
    save_steering_profiles_safetensors,
)
from emberserve.tokenizer import Tokenizer, has_tokenizer  # noqa: E402

DEFAULT_LOCK = Path(__file__).resolve().parents[1] / "REPRODUCIBILITY_LOCK.json"
STRICT_ANS_RE = re.compile(r"####\s*([\-+]?\d[\d,]*(?:\.\d+)?)")
BOXED_ANS_RE = re.compile(r"\\boxed\{\s*([\-+]?\d[\d,]*(?:\.\d+)?)\s*\}")
FLEX_NUM_RE = re.compile(r"[\-+]?\d[\d,]*(?:\.\d+)?")
CALC_TAG_RE = re.compile(r"<<([^<>]+)>>")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_num_str(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = raw.replace(",", "").strip().lstrip("+")
    if not cleaned:
        return None
    try:
        val = float(cleaned)
        if math.isfinite(val) and abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        return f"{val:.6f}".rstrip("0").rstrip(".")
    except ValueError:
        return cleaned


def extract_gold_answer(answer_text: str) -> str:
    m = STRICT_ANS_RE.search(answer_text)
    if m is None:
        raise ValueError(f"GSM8K gold answer missing '#### <num>': {answer_text[-60:]!r}")
    norm = _normalize_num_str(m.group(1))
    assert norm is not None
    return norm


def extract_predicted_answers(text: str) -> tuple[str | None, str | None]:
    """Return `(strict_match, flexible_extract)` matching `lm-evaluation-harness` GSM8K filters."""
    m_strict = STRICT_ANS_RE.search(text)
    strict_val = _normalize_num_str(m_strict.group(1)) if m_strict else None

    if strict_val is not None:
        return strict_val, strict_val
    m_box = BOXED_ANS_RE.search(text)
    if m_box is not None:
        box_val = _normalize_num_str(m_box.group(1))
        return None, box_val
    nums = FLEX_NUM_RE.findall(text)
    flex_val = _normalize_num_str(nums[-1]) if nums else None
    return None, flex_val


def _concise_answer_from_gsm8k(answer_text: str) -> str:
    """Derive a compact equation-only chain strictly from verbatim GSM8K `<<...>>` annotations."""
    gold = extract_gold_answer(answer_text)
    calcs = CALC_TAG_RE.findall(answer_text)
    if calcs:
        return "; ".join(calcs) + f"\n#### {gold}"
    lines = [ln.strip() for ln in answer_text.strip().splitlines() if ln.strip()]
    return "\n".join(lines[-2:])


def _ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    toks = re.findall(r"\w+", text.lower())
    return {tuple(toks[i : i + n]) for i in range(max(0, len(toks) - n + 1))}


def load_verified_gsm8k(
    lock_path: Path, gsm8k_dir: Path, *, n_fewshot: int, n_cal: int, n_eval: int
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    import pyarrow.parquet as pq

    lock = json.loads(lock_path.read_text())
    ds = lock["datasets"]["openai/gsm8k"]
    for fmeta in ds["files"]:
        fp = gsm8k_dir / fmeta["path"]
        if not fp.exists():
            raise FileNotFoundError(f"missing pinned GSM8K file: {fp}")
        if fp.stat().st_size != int(fmeta["size_bytes"]):
            raise ValueError(f"size mismatch on {fp}: {fp.stat().st_size} != {fmeta['size_bytes']}")
        actual_sha = _sha256_file(fp)
        if actual_sha != fmeta["sha256"]:
            raise ValueError(f"SHA-256 mismatch on {fp}: {actual_sha} != {fmeta['sha256']}")

    train_rows = pq.ParquetFile(gsm8k_dir / "main/train-00000-of-00001.parquet").read().to_pylist()
    test_rows = pq.ParquetFile(gsm8k_dir / "main/test-00000-of-00001.parquet").read().to_pylist()

    cal_ids = ds["calibration_instance_ids"]
    eval_ids = ds["evaluation_instance_ids"]
    if n_fewshot + n_cal > len(cal_ids):
        raise ValueError(
            f"n_fewshot ({n_fewshot}) + n_cal ({n_cal}) exceeds pinned calibration_instance_ids ({len(cal_ids)})"
        )
    if n_eval > len(eval_ids):
        raise ValueError(
            f"n_eval ({n_eval}) exceeds pinned evaluation_instance_ids ({len(eval_ids)})"
        )

    def _pick(rows: list[dict], ids: list[str], prefix: str) -> list[dict[str, str]]:
        out = []
        for iid in ids:
            sp, idx_s = iid.split(":")
            assert sp == prefix
            r = rows[int(idx_s)]
            out.append(
                {
                    "id": iid,
                    "question": str(r["question"]).strip(),
                    "answer": str(r["answer"]).strip(),
                    "gold": extract_gold_answer(str(r["answer"])),
                }
            )
        return out

    fewshot = _pick(train_rows, cal_ids[:n_fewshot], "train")
    calib = _pick(train_rows, cal_ids[n_fewshot : n_fewshot + n_cal], "train")
    eval_items = _pick(test_rows, eval_ids[:n_eval], "test")

    cal_ng: set[tuple[str, ...]] = set()
    for r in fewshot + calib:
        cal_ng |= _ngrams(r["question"], 8)
    eval_ng: set[tuple[str, ...]] = set()
    for r in eval_items:
        eval_ng |= _ngrams(r["question"], 8)
    overlap = len(cal_ng & eval_ng)
    if overlap != 0:
        raise ValueError(f"8-gram leak between GSM8K calibration and evaluation: {overlap}")

    meta = {
        "hf_repo": ds["hf_repo"],
        "commit_sha": ds["commit_sha"],
        "gated": ds["gated"],
        "sha256_verified": True,
        "eight_gram_overlap_count": overlap,
        "fewshot_ids": [r["id"] for r in fewshot],
        "calibration_ids": [r["id"] for r in calib],
        "evaluation_ids": [r["id"] for r in eval_items],
    }
    return fewshot, calib, eval_items, meta


def _tiny_gsm_fixtures(
    n_fewshot: int, n_cal: int, n_eval: int
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    """Tiny arithmetic items used strictly inside `$0` CPU `--tiny` smoke tests."""

    def _mk(prefix: str, idx: int) -> dict[str, str]:
        a = 3 + idx
        b = 5 + (idx % 7)
        ans = a + b
        return {
            "id": f"{prefix}:{idx:04d}",
            "question": f"Item {prefix}-{idx}: combine {a} apples and {b} pears.",
            "answer": f"We add {a} and {b} together <<{a}+{b}={ans}>>.\n#### {ans}",
            "gold": str(ans),
        }

    fewshot = [_mk("train", i) for i in range(n_fewshot)]
    calib = [_mk("train", n_fewshot + i) for i in range(n_cal)]
    eval_items = [_mk("test", i) for i in range(n_eval)]
    return (
        fewshot,
        calib,
        eval_items,
        {"hf_repo": "tiny_cpu_fixture", "sha256_verified": False, "eight_gram_overlap_count": 0},
    )


def calibrate_and_save_safetensors_profiles(
    model: torch.nn.Module,
    mcfg: ModelConfig,
    tokenizer,
    calib_items: list[dict[str, str]],
    *,
    device: str,
    dtype: torch.dtype,
    attn_backend: str,
    block_size: int,
    out_safetensors: Path,
) -> dict[str, Any]:
    """Calibrate 3 steering profiles on `calib_items` and write a zero-pickle `.safetensors` file."""
    n_layers = mcfg.num_hidden_layers
    lo = max(0, n_layers // 4)
    hi = max(lo + 1, (3 * n_layers) // 4)
    mid_layers = list(range(lo, min(n_layers, lo + max(1, min(6, hi - lo)))))
    d_model = mcfg.hidden_size

    concise_msgs: list[dict[str, str]] = []
    verbose_msgs: list[dict[str, str]] = []
    for item in calib_items:
        concise_msgs.append({"role": "user", "content": item["question"]})
        concise_msgs.append(
            {"role": "assistant", "content": _concise_answer_from_gsm8k(item["answer"])}
        )
        # Verbose pairing uses strictly the item's own verbatim question restatement + wordy answer.
        verbose_msgs.append({"role": "user", "content": item["question"]})
        verbose_msgs.append(
            {"role": "assistant", "content": f"{item['question']}\n{item['answer']}"}
        )

    toks_concise = tokenizer.apply_chat_template(concise_msgs, add_generation_prompt=False)
    toks_verbose = tokenizer.apply_chat_template(verbose_msgs, add_generation_prompt=False)
    cap_len = min(max(len(toks_concise), len(toks_verbose)), 4096)
    toks_concise = toks_concise[:cap_len]
    toks_verbose = toks_verbose[:cap_len]

    max_len = max(len(toks_concise), len(toks_verbose)) + 2 * block_size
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
    dummy_v = np.zeros(d_model, dtype=np.float64)
    dummy_v[0] = 1.0
    sp = SamplingParams.greedy(1, ignore_eos=True)
    probes: list[SubspaceSteeringSpec] = []
    for idx, seq_ids in enumerate((toks_concise, toks_verbose)):
        spec = SubspaceSteeringSpec(
            {li: LayerSteering(vector=dummy_v, alpha=1e-30, beta=0.0) for li in mid_layers},
            steer_start_pos=0,
            label=f"cal_probe_{idx}",
            capture_diagnostics=True,
        )
        probes.append(spec)
        eng.add_request(f"cal-{idx}", seq_ids, sp, steering=spec)
        while eng.has_unfinished_requests():
            eng.step()

    acts_concise, _ = probes[0].captured_activations()
    acts_verbose, _ = probes[1].captured_activations()
    del eng

    prof_r1: dict[int, LayerSteering] = {}
    prof_r2_guided: dict[int, LayerSteering] = {}
    prof_collapse_ctrl: dict[int, LayerSteering] = {}
    cal_rms_by_layer: dict[int, float] = {}

    for li in mid_layers:
        xc = acts_concise[li].double().numpy()
        xv = acts_verbose[li].double().numpy()
        rms_l = float(np.mean(np.sqrt(np.mean(np.square(xv), axis=1))))
        cal_rms_by_layer[li] = round(rms_l, 5)

        diff_vc = xv.mean(axis=0) - xc.mean(axis=0)
        q1 = orthonormal_basis_f64(diff_vc)
        if q1.shape[0] == 0:
            q1 = np.zeros((1, d_model), dtype=np.float64)
            q1[0, li % d_model] = 1.0

        centered = xv - xv.mean(axis=0, keepdims=True)
        centered = centered - (centered @ q1.T) @ q1
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        q2 = orthonormal_basis_f64(np.vstack([q1, vh[:1]]) if vh.shape[0] >= 1 else q1)
        take4 = min(3, vh.shape[0], max(0, d_model - 1))
        q4 = orthonormal_basis_f64(np.vstack([q1, vh[:take4]]) if take4 > 0 else q1)

        # Concise direction = `-q1[0]` (`mean(concise) - mean(verbose)` normalized).
        concise_unit = -q1[0]
        unit_scale = rms_l * math.sqrt(float(d_model))

        prof_r1[li] = LayerSteering(basis=q1, beta=1.0)
        prof_r2_guided[li] = LayerSteering(
            basis=q2, beta=1.0, vector=concise_unit, alpha=0.025 * unit_scale
        )
        # Unregularized over-steered control: rank-4 projection + large 1.35x RMS shift (>10% tol).
        prof_collapse_ctrl[li] = LayerSteering(
            basis=q4, beta=1.0, vector=q1[0], alpha=1.35 * unit_scale
        )

    profiles = {
        "dsc_concise_orth_r1": prof_r1,
        "dsc_concise_guided_r2": prof_r2_guided,
        "over_steered_collapse_ctrl": prof_collapse_ctrl,
    }
    save_steering_profiles_safetensors(
        out_safetensors,
        profiles,
        extra_metadata={"benchmark": "openai/gsm8k", "layers": json.dumps(mid_layers)},
    )
    return {
        "profiles_safetensors_path": str(out_safetensors),
        "profiles_safetensors_bytes": out_safetensors.stat().st_size,
        "profiles_safetensors_sha256": _sha256_file(out_safetensors),
        "steered_layers": mid_layers,
        "calibration_rms_by_layer": cal_rms_by_layer,
        "calibration_tokens": {"concise": len(toks_concise), "verbose": len(toks_verbose)},
    }


def _build_shared_fewshot_messages(fewshot: list[dict[str, str]]) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "Solve grade-school math word problems step by step. "
                "End your response with the final numeric answer on its own line in the exact "
                "format '#### <number>'."
            ),
        }
    ]
    for ex in fewshot:
        msgs.append({"role": "user", "content": ex["question"]})
        msgs.append({"role": "assistant", "content": ex["answer"]})
    return msgs


@contextlib.asynccontextmanager
async def _open_http_target(app, transport_mode: str):
    if transport_mode == "asgi":
        transport = httpx.ASGITransport(app=app)
        limits = httpx.Limits(max_connections=64, max_keepalive_connections=64)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://emberserve.local", limits=limits, timeout=240.0
        ) as client:
            yield client
        return

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", port=port, log_level="error", lifespan="off", access_log=False
        )
    )
    thread = threading.Thread(target=srv.run, name="emberserve-steer-uvicorn", daemon=True)
    thread.start()
    deadline = time.perf_counter() + 15.0
    while not srv.started:
        if time.perf_counter() > deadline:
            raise TimeoutError("uvicorn server failed to start")
        await asyncio.sleep(0.01)
    try:
        limits = httpx.Limits(max_connections=64, max_keepalive_connections=64)
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}", limits=limits, timeout=240.0
        ) as client:
            yield client
    finally:
        srv.should_exit = True
        thread.join(timeout=10.0)


async def _chat_completion_stream(
    client: httpx.AsyncClient,
    *,
    model_name: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    steering_profile: str | None,
    steer_start_message_idx: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    if steering_profile is not None:
        payload["steering_profile"] = steering_profile
        payload["steer_start_message_idx"] = steer_start_message_idx

    t0 = time.perf_counter()
    first_content_t: float | None = None
    parts: list[str] = []
    usage: dict[str, int] = {}
    finish_reason: str | None = None

    async with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
        if resp.status_code != 200:
            body = await resp.aread()
            raise RuntimeError(
                f"HTTP {resp.status_code} ({steering_profile}): {body.decode(errors='replace')}"
            )
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            data_s = line[5:].strip()
            if data_s == "[DONE]":
                break
            chunk = json.loads(data_s)
            choice = chunk["choices"][0]
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                if first_content_t is None:
                    first_content_t = time.perf_counter()
                parts.append(content)
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]
            if chunk.get("usage"):
                usage = chunk["usage"]

    end_t = time.perf_counter()
    ttft_ms = ((first_content_t or end_t) - t0) * 1e3
    e2e_ms = (end_t - t0) * 1e3
    return {
        "text": "".join(parts),
        "finish_reason": finish_reason,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "ttft_ms": ttft_ms,
        "e2e_ms": e2e_ms,
    }


def _paired_acc_bootstrap_ci(
    stock_hits: list[int], branch_hits: list[int], n_boot: int = 2000, seed: int = 20261214
) -> dict[str, float]:
    n = len(stock_hits)
    assert n == len(branch_hits) and n > 0
    diffs = [b - s for s, b in zip(stock_hits, branch_hits, strict=True)]
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    discordant_gain = sum(1 for s, b in zip(stock_hits, branch_hits) if s == 0 and b == 1)
    discordant_loss = sum(1 for s, b in zip(stock_hits, branch_hits) if s == 1 and b == 0)
    return {
        "n_items": n,
        "delta_accuracy": round(sum(diffs) / n, 4),
        "ci95_lo": round(means[int(0.025 * (n_boot - 1))], 4),
        "ci95_hi": round(means[int(0.975 * (n_boot - 1))], 4),
        "discordant_gains": discordant_gain,
        "discordant_losses": discordant_loss,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="GSM8K HTTP /v1/chat/completions forkable steering + SVReg benchmark"
    )
    p.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    p.add_argument("--gsm8k-dir", type=Path, default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    p.add_argument(
        "--attn-backend",
        choices=["paged_torch", "paged_flash", "paged_triton", "mla_torch", "mla_triton"],
        default="paged_torch",
    )
    p.add_argument("--enable-cuda-graphs", action="store_true")
    p.add_argument("--block-size", type=int, default=None)
    p.add_argument("--n-fewshot", type=int, default=None)
    p.add_argument("--n-cal", type=int, default=None)
    p.add_argument("--n-eval", type=int, default=None)
    p.add_argument("--latency-compare-groups", type=int, default=None)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--group-concurrency", type=int, default=2)
    p.add_argument("--transport", choices=["tcp", "asgi"], default=None)
    p.add_argument("--profiles-out", type=Path, default=None)
    p.add_argument("--json", type=Path, default=None)
    args = p.parse_args(argv)

    if not args.tiny and (not args.model or args.gsm8k_dir is None):
        raise SystemExit("pass --model <dir> --gsm8k-dir <dir> or --tiny")

    cuda = args.device.startswith("cuda")
    dt = EngineConfig.dtype_from_str(args.dtype)
    block_size = args.block_size or (256 if cuda else 16)
    transport_mode = args.transport or ("tcp" if cuda else "asgi")
    n_fewshot = args.n_fewshot if args.n_fewshot is not None else (14 if not args.tiny else 3)
    n_cal = args.n_cal if args.n_cal is not None else (10 if not args.tiny else 3)
    n_eval = args.n_eval if args.n_eval is not None else (32 if not args.tiny else 4)
    lat_groups = (
        args.latency_compare_groups
        if args.latency_compare_groups is not None
        else min(n_eval, 8 if not args.tiny else n_eval)
    )
    max_tokens = args.max_tokens if args.max_tokens is not None else (224 if not args.tiny else 12)

    if args.tiny:
        from tests.stub_tokenizer import StubTokenizer, install

        fewshot, calib, eval_items, ds_meta = _tiny_gsm_fixtures(n_fewshot, n_cal, n_eval)
        mcfg = ModelConfig.tiny(max_position_embeddings=2048)
        model: torch.nn.Module = Qwen2ForCausalLM(mcfg).to(device=args.device, dtype=dt).eval()
        reset_parameters_deterministic(model, seed=0)
        tokenizer: Any = StubTokenizer()
        model_label = "tiny_qwen2"
    else:
        assert args.model is not None and args.gsm8k_dir is not None
        fewshot, calib, eval_items, ds_meta = load_verified_gsm8k(
            args.lock, args.gsm8k_dir, n_fewshot=n_fewshot, n_cal=n_cal, n_eval=n_eval
        )
        mcfg = ModelConfig.from_hf_dir(args.model)
        model = load_model(args.model, device=args.device, dtype=dt).eval()
        if not has_tokenizer(args.model):
            raise RuntimeError(f"model {args.model} has no tokenizer")
        tokenizer = Tokenizer(args.model)
        model_label = Path(args.model).name

    with tempfile.TemporaryDirectory(prefix="embsteer_") as tmp_dir:
        sf_path = args.profiles_out or (Path(tmp_dir) / "gsm8k_steering_profiles.safetensors")
        cal_meta = calibrate_and_save_safetensors_profiles(
            model,
            mcfg,
            tokenizer,
            calib,
            device=args.device,
            dtype=dt,
            attn_backend=args.attn_backend,
            block_size=block_size,
            out_safetensors=sf_path,
        )

        shared_prefix_msgs = _build_shared_fewshot_messages(fewshot)
        steer_start_msg_idx = len(shared_prefix_msgs)
        shared_prefix_ids = tokenizer.apply_chat_template(
            shared_prefix_msgs, add_generation_prompt=False
        )
        shared_prefix_full_blocks = len(shared_prefix_ids) // block_size

        branches: list[tuple[str, str | None]] = [
            ("unsteered_stock", None),
            ("dsc_concise_orth_r1", "dsc_concise_orth_r1"),
            ("dsc_concise_guided_r2", "dsc_concise_guided_r2"),
            ("over_steered_collapse_ctrl", "over_steered_collapse_ctrl"),
        ]

        max_model_len = max(4096, len(shared_prefix_ids) + 512 + max_tokens + 2 * block_size)
        l1_blocks = max(128, (max_model_len // block_size) * 10)
        l2_blocks = max(96, l1_blocks)

        async def _evaluate_http(
            items_subset: list[dict[str, str]],
            *,
            enable_prefix_cache: bool,
            capture_svreg: bool,
            only_stock: bool = False,
        ) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], dict[str, Any]]:
            ecfg = EngineConfig(
                device=args.device,
                dtype=dt,
                attn_backend=args.attn_backend,
                block_size=block_size,
                num_gpu_blocks=l1_blocks + (1 if (args.enable_cuda_graphs and cuda) else 0),
                enable_prefix_caching=enable_prefix_cache,
                num_host_blocks=l2_blocks if enable_prefix_cache else 0,
                host_kv_dtype="fp8" if enable_prefix_cache else "auto",
                layer_pipelined_prefetch="auto",
                enable_dag_eviction=enable_prefix_cache,
                steering_profiles_path=str(sf_path),
                capture_steering_diagnostics=capture_svreg,
                enable_cuda_graphs=args.enable_cuda_graphs and cuda,
                enable_chunked_prefill=cuda,
                async_scheduling=False,
                max_num_seqs=max(8, args.group_concurrency * 4),
                max_num_batched_tokens=4096 if cuda else max_model_len,
                max_model_len=max_model_len,
            )
            eng = LLMEngine(model, mcfg, ecfg, tokenizer=None if args.tiny else tokenizer)
            if args.tiny:
                install(eng)
            aeng = AsyncLLMEngine(eng)
            app = create_app(aeng, model_label, manage_lifespan=False)
            aeng.start()

            active_branches = [branches[0]] if only_stock else branches
            per_branch: dict[str, list[dict[str, Any]]] = {b[0]: [] for b in active_branches}
            sem = asyncio.Semaphore(max(1, args.group_concurrency))

            try:
                async with _open_http_target(app, transport_mode) as client:
                    assert (await client.get("/health")).status_code == 200

                    async def _run_item(item_idx: int, item: dict[str, str]) -> list[tuple[str, dict]]:
                        async with sem:
                            msgs = [*shared_prefix_msgs, {"role": "user", "content": item["question"]}]
                            res_list = await asyncio.gather(
                                *(
                                    _chat_completion_stream(
                                        client,
                                        model_name=model_label,
                                        messages=msgs,
                                        max_tokens=max_tokens,
                                        steering_profile=prof,
                                        steer_start_message_idx=steer_start_msg_idx,
                                    )
                                    for _bname, prof in active_branches
                                )
                            )
                            return [
                                (
                                    active_branches[bi][0],
                                    {
                                        "item_idx": item_idx,
                                        "id": item["id"],
                                        "gold": item["gold"],
                                        **res_list[bi],
                                    },
                                )
                                for bi in range(len(active_branches))
                            ]

                    if cuda:
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    grouped = await asyncio.gather(
                        *(_run_item(idx, it) for idx, it in enumerate(items_subset))
                    )
                    if cuda:
                        torch.cuda.synchronize()
                    wall_s = time.perf_counter() - t0

                    await asyncio.sleep(0.03)
                    srv_metrics = (await client.get("/metrics")).json()
                    svreg_map = eng.steering_svreg_report() if capture_svreg else {}
            finally:
                aeng.stop()
                eng.release_graphs()
                del aeng
                del eng
                if cuda:
                    torch.cuda.empty_cache()

            for item_rows in grouped:
                for bname, rec in item_rows:
                    per_branch[bname].append(rec)
            for rows in per_branch.values():
                rows.sort(key=lambda r: r["item_idx"])

            perf = {
                "wall_clock_s": round(wall_s, 4),
                "num_items": len(items_subset),
                "num_requests": sum(len(v) for v in per_branch.values()),
                "server_metrics": srv_metrics,
            }
            return perf, per_branch, svreg_map

        async def _orchestrate():
            # 1. Isolated unsteered stock check on first 4 items to prove 0 cross-branch HTTP contamination.
            _, isolated_stock, _ = await _evaluate_http(
                eval_items[: min(4, len(eval_items))],
                enable_prefix_cache=True,
                capture_svreg=False,
                only_stock=True,
            )
            # 2. Unshared 4-branch baseline on `lat_groups` items (no prefix caching, no SVReg overhead).
            unshared_perf, unshared_rows, _ = await _evaluate_http(
                eval_items[:lat_groups],
                enable_prefix_cache=False,
                capture_svreg=False,
            )
            # 3. Shared-prefix 4-branch timing run on the exact same `lat_groups` items (no SVReg overhead).
            shared_lat_perf, shared_lat_rows, _ = await _evaluate_http(
                eval_items[:lat_groups],
                enable_prefix_cache=True,
                capture_svreg=False,
            )
            # 4. Full held-out GSM8K task + inline float64 SVReg evaluation across all `n_eval` items.
            full_perf, full_rows, svreg_map = await _evaluate_http(
                eval_items,
                enable_prefix_cache=True,
                capture_svreg=True,
            )
            return (
                isolated_stock,
                unshared_perf,
                unshared_rows,
                shared_lat_perf,
                shared_lat_rows,
                full_perf,
                full_rows,
                svreg_map,
            )

        (
            isolated_stock,
            unshared_perf,
            unshared_rows,
            shared_lat_perf,
            shared_lat_rows,
            full_perf,
            full_rows,
            svreg_map,
        ) = asyncio.run(_orchestrate())

    # Verify exact greedy parity between isolated stock HTTP and concurrent 4-branch shared-cache HTTP.
    iso_list = isolated_stock["unsteered_stock"]
    shared_stock_head = full_rows["unsteered_stock"][: len(iso_list)]
    parity_matches = sum(
        1 for a, b in zip(iso_list, shared_stock_head, strict=True) if a["text"] == b["text"]
    )

    branch_summaries: dict[str, Any] = {}
    stock_strict_vec: list[int] = []
    stock_flex_vec: list[int] = []

    for bname, prof_key in branches:
        rows = full_rows[bname]
        strict_hits: list[int] = []
        flex_hits: list[int] = []
        comp_toks: list[int] = []
        ttfts: list[float] = []
        for r in rows:
            s_ans, f_ans = extract_predicted_answers(r["text"])
            strict_hits.append(1 if s_ans == r["gold"] else 0)
            flex_hits.append(1 if f_ans == r["gold"] else 0)
            comp_toks.append(int(r["completion_tokens"]))
            ttfts.append(float(r["ttft_ms"]))

        if bname == "unsteered_stock":
            stock_strict_vec = strict_hits
            stock_flex_vec = flex_hits

        sv_summary = svreg_map.get(prof_key, {}).get("summary") if prof_key else None
        branch_summaries[bname] = {
            "steering_profile": prof_key,
            "n_eval": len(rows),
            "strict_exact_match": round(sum(strict_hits) / len(rows), 4),
            "strict_correct": sum(strict_hits),
            "flexible_exact_match": round(sum(flex_hits) / len(rows), 4),
            "flexible_correct": sum(flex_hits),
            "mean_completion_tokens": round(float(statistics.fmean(comp_toks)), 2),
            "median_completion_tokens": round(float(statistics.median(comp_toks)), 2),
            "median_ttft_ms": round(float(statistics.median(ttfts)), 3),
            "paired_strict_vs_stock": (
                _paired_acc_bootstrap_ci(stock_strict_vec, strict_hits)
                if bname != "unsteered_stock"
                else None
            ),
            "paired_flexible_vs_stock": (
                _paired_acc_bootstrap_ci(stock_flex_vec, flex_hits)
                if bname != "unsteered_stock"
                else None
            ),
            "svreg_gate": sv_summary,
        }

    unshared_ttfts = [
        r["ttft_ms"] for rows in unshared_rows.values() for r in rows
    ]
    shared_ttfts = [
        r["ttft_ms"] for rows in shared_lat_rows.values() for r in rows
    ]
    sm_lat = shared_lat_perf["server_metrics"]
    lat_hits = int(sm_lat.get("prefix_cache_hits_total", 0))
    lat_misses = int(sm_lat.get("prefix_cache_misses_total", 0))

    # Theoretical physical prefix KV block footprint per 4-branch problem group:
    # Unshared allocates 4 * shared_prefix_full_blocks; forkable shared allocates 1 * shared_prefix_full_blocks.
    unshared_prefix_blocks_per_group = 4 * shared_prefix_full_blocks
    shared_prefix_blocks_per_group = shared_prefix_full_blocks

    report = {
        "schema": "evolving_infra_http_steering_task_eval_v1",
        "model": model_label,
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if cuda and torch.cuda.is_available() else "cpu",
        "dtype": args.dtype,
        "attn_backend": args.attn_backend,
        "enable_cuda_graphs": bool(args.enable_cuda_graphs and cuda),
        "transport": transport_mode,
        "block_size": block_size,
        "dataset": ds_meta,
        "calibration": cal_meta,
        "shared_prefix": {
            "n_fewshot_examples": n_fewshot,
            "steer_start_message_idx": steer_start_msg_idx,
            "shared_prefix_tokens": len(shared_prefix_ids),
            "shared_prefix_full_blocks": shared_prefix_full_blocks,
            "unshared_4branch_prefix_blocks": unshared_prefix_blocks_per_group,
            "forkable_4branch_prefix_blocks": shared_prefix_blocks_per_group,
            "prefix_kv_block_reduction_pct": round(
                100.0
                * (1.0 - shared_prefix_blocks_per_group / max(1, unshared_prefix_blocks_per_group)),
                2,
            ),
        },
        "cross_branch_http_parity": {
            "checked_items": len(iso_list),
            "exact_greedy_text_matches": parity_matches,
            "zero_cross_branch_contamination": parity_matches == len(iso_list),
        },
        "four_branch_http_latency_comparison": {
            "num_problem_groups": lat_groups,
            "num_requests": lat_groups * 4,
            "unshared_wall_clock_s": unshared_perf["wall_clock_s"],
            "forkable_shared_wall_clock_s": shared_lat_perf["wall_clock_s"],
            "wall_clock_speedup": round(
                unshared_perf["wall_clock_s"] / max(shared_lat_perf["wall_clock_s"], 1e-6), 4
            ),
            "unshared_ttft_p50_ms": round(float(statistics.median(unshared_ttfts)), 3),
            "forkable_shared_ttft_p50_ms": round(float(statistics.median(shared_ttfts)), 3),
            "ttft_p50_speedup": round(
                float(statistics.median(unshared_ttfts))
                / max(float(statistics.median(shared_ttfts)), 1e-6),
                4,
            ),
            "forkable_prefix_block_hit_rate": round(
                lat_hits / max(1, lat_hits + lat_misses), 4
            ),
            "forkable_server_metrics": sm_lat,
        },
        "full_eval_server_perf": full_perf,
        "branches": branch_summaries,
    }

    print(
        f"GSM8K HTTP Steering + SVReg Eval ({model_label}, n_eval={n_eval}, "
        f"shared_prefix={len(shared_prefix_ids)} tok / {shared_prefix_full_blocks} blks, "
        f"steer_start_message_idx={steer_start_msg_idx}):"
    )
    lat_cmp = report["four_branch_http_latency_comparison"]
    print(
        f"  4-branch HTTP speedup: wall {lat_cmp['unshared_wall_clock_s']:.2f}s -> "
        f"{lat_cmp['forkable_shared_wall_clock_s']:.2f}s ({lat_cmp['wall_clock_speedup']:.2f}x), "
        f"TTFT p50 {lat_cmp['unshared_ttft_p50_ms']:.1f} -> "
        f"{lat_cmp['forkable_shared_ttft_p50_ms']:.1f}ms ({lat_cmp['ttft_p50_speedup']:.2f}x), "
        f"parity={parity_matches}/{len(iso_list)}"
    )
    for bname, bs in branch_summaries.items():
        sv = bs["svreg_gate"]
        sv_str = (
            f"SVReg={'PASS' if sv['passed'] else 'REJECT'} "
            f"(off_q05={sv['worst_off_target_min_quantile_slice_var_ratio']:.4f}, "
            f"rms_drift={sv['max_abs_rms_rel_drift']:.4f})"
            if sv is not None
            else "SVReg=baseline"
        )
        print(
            f"  {bname:27s}  strict={bs['strict_correct']:2d}/{bs['n_eval']} "
            f"({bs['strict_exact_match']*100:5.1f}%)  "
            f"flex={bs['flexible_correct']:2d}/{bs['n_eval']} "
            f"({bs['flexible_exact_match']*100:5.1f}%)  "
            f"toks={bs['mean_completion_tokens']:5.1f}  {sv_str}"
        )

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
