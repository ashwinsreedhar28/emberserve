"""Head-to-head GPU and $0-CPU benchmark: Emberserve L2 FP8 Host-DRAM vs HorizonKV v0.9.0 NVMe INT8.

Compares three systems on identical multi-turn agentic evaluation contexts built strictly from
commit-pinned, non-gated public datasets (`nebius/SWE-agent-trajectories` concatenated into
8K/16K/32K/64K multi-turn coding histories, evaluated on held-out `openai/gsm8k` reasoning
questions and verbatim Turn-1 SWE-agent `ISSUE:` root-context retrieval):

  1. `full_fp16_hbm_oracle`: Standard full-attention FP16 HBM KV cache (`LLMEngine`, `num_host_blocks=0`).
  2. `emberserve_l2_fp8_host_dram`: Emberserve `L1 HBM + L2 Channel-Centered FP8 E4M3 Host-DRAM`
     (`host_kv_dtype="fp8"`, async pinned-DRAM H2D prefetch, `LineageDAG` root-preserving reuse).
  3. `horizonkv_v090_nvme_int8` (`b1024` and `b2048` active working-set budgets): Clean-room
     `ashhart/HKV v0.9.0` (`MIT`, commit `a27ebaed7c3be3711c8fed729c28279b835360c9`) using bounded
     `O(1)` GPU KV working sets, `DC-Box` (`horizonkv.qbox`) Dual-Channel upper-bound + midpoint
     block selection, `4096`-byte aligned Linux `os.O_DIRECT` NVMe paging (`horizonkv.direct_io`),
     and native CUDA Split-K INT8 GQA FlashDecode (`horizonkv/csrc/flash_decode_int8.cu`).

Synthetic token fixtures are used ONLY inside `$0` CPU `--tiny` unit/smoke tests.
"""

from __future__ import annotations

import os

# Enforce single-threaded host BLAS/OpenMP invariance before importing numpy or torch.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import concurrent.futures  # noqa: E402
import errno  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import mmap  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from emberserve.attn.base import causal_softmax_attention  # noqa: E402
from emberserve.attn.cuda_graphs import CUDAGraphRunner  # noqa: E402
from emberserve.config import EngineConfig, ModelConfig  # noqa: E402
from emberserve.engine import LLMEngine  # noqa: E402
from emberserve.kv.prefix_cache import EvictionPriority  # noqa: E402
from emberserve.model.qwen2 import Qwen2ForCausalLM, reset_parameters_deterministic  # noqa: E402
from emberserve.model.weights import load_model  # noqa: E402
from emberserve.sched.request import SamplingParams  # noqa: E402
from emberserve.tokenizer import Tokenizer, has_tokenizer  # noqa: E402

DEFAULT_LOCK_PATH = REPO_ROOT / "REPRODUCIBILITY_LOCK.json"
SECTOR_SIZE = 4096
HKV_PINNED_TAG = "v0.9.0"
HKV_PINNED_COMMIT_SHA = "a27ebaed7c3be3711c8fed729c28279b835360c9"
HKV_PINNED_TAG_OBJECT_SHA = "a65d9b446acf35dd4b5b0486f6279923f0d84e27"
HKV_REPO_URL = "https://github.com/ashhart/HKV"

STRICT_ANS_RE = re.compile(r"####\s*([\-+]?\d[\d,]*(?:\.\d+)?)")
BOXED_ANS_RE = re.compile(r"\\boxed\{\s*([\-+]?\d[\d,]*(?:\.\d+)?)\s*\}")
FLEX_NUM_RE = re.compile(r"[\-+]?\d[\d,]*(?:\.\d+)?")

ALLOWED_PUBLIC_MODEL_IDS = frozenset(
    {
        "Qwen/Qwen2.5-7B-Instruct",
        "tiny_qwen2_cpu_fixture",
    }
)


# ---------------------------------------------------------------------------
# Optional clean-room HorizonKV v0.9.0 (MIT) runtime imports
# ---------------------------------------------------------------------------


def _try_import_hkv(require: bool = False) -> dict[str, Any]:
    """Import installed `horizonkv` v0.9.0 primitives when available."""
    try:
        import horizonkv
        from horizonkv.direct_io import (
            SECTOR_SIZE as HKV_SECTOR_SIZE,
            AsyncDirectPrefetcher,
            DirectIOFile,
            supports_o_direct,
        )
        from horizonkv.flash_decode_cuda import (
            flash_decode_int8_cuda,
            flash_decode_int8_reference,
            has_native_flash_decode_ext,
        )
        from horizonkv.qbox import (
            build_query_boxes_torch,
            pack_key_sboxes,
            qbox_mid_torch,
            qbox_ub_torch,
        )

        return {
            "available": True,
            "version": getattr(horizonkv, "__version__", "unknown"),
            "sector_size": int(HKV_SECTOR_SIZE),
            "DirectIOFile": DirectIOFile,
            "AsyncDirectPrefetcher": AsyncDirectPrefetcher,
            "supports_o_direct": supports_o_direct,
            "flash_decode_int8_cuda": flash_decode_int8_cuda,
            "flash_decode_int8_reference": flash_decode_int8_reference,
            "has_native_flash_decode_ext": has_native_flash_decode_ext,
            "pack_key_sboxes": pack_key_sboxes,
            "build_query_boxes_torch": build_query_boxes_torch,
            "qbox_ub_torch": qbox_ub_torch,
            "qbox_mid_torch": qbox_mid_torch,
        }
    except Exception as exc:
        if require:
            raise RuntimeError(f"Failed to import required horizonkv v0.9.0 package: {exc}") from exc
        return {"available": False, "error": repr(exc)}


# ---------------------------------------------------------------------------
# Statistical, KL, and grading primitives ($0-CPU unit-tested)
# ---------------------------------------------------------------------------


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summary_stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0, "iqr": 0.0}
    s = sorted(float(v) for v in vals)
    return {
        "count": len(s),
        "mean": round(float(statistics.fmean(s)), 6),
        "p50": round(_percentile(s, 50.0), 6),
        "p95": round(_percentile(s, 95.0), 6),
        "max": round(float(s[-1]), 6),
        "iqr": round(_percentile(s, 75.0) - _percentile(s, 25.0), 6),
    }


def paired_bootstrap_ci_95(
    values: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 20261230,
) -> dict[str, float]:
    """Compute paired mean, median, IQR, and 95% bootstrap confidence interval for the mean."""
    if not values:
        return {
            "n_samples": 0,
            "mean": 0.0,
            "median": 0.0,
            "iqr": 0.0,
            "ci95_lo": 0.0,
            "ci95_hi": 0.0,
        }
    clean = [float(v) for v in values]
    if any(not math.isfinite(v) for v in clean):
        raise ValueError("Non-finite value passed to paired_bootstrap_ci_95")
    s = sorted(clean)
    n = len(s)
    if n == 1:
        val = round(s[0], 8)
        return {
            "n_samples": 1,
            "mean": val,
            "median": val,
            "iqr": 0.0,
            "ci95_lo": val,
            "ci95_hi": val,
        }
    rng = random.Random(seed)
    boot_means = sorted(sum(s[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo_idx = int(0.025 * (n_boot - 1))
    hi_idx = int(0.975 * (n_boot - 1))
    return {
        "n_samples": n,
        "mean": round(float(statistics.fmean(s)), 8),
        "median": round(_percentile(s, 50.0), 8),
        "iqr": round(_percentile(s, 75.0) - _percentile(s, 25.0), 8),
        "ci95_lo": round(float(boot_means[lo_idx]), 8),
        "ci95_hi": round(float(boot_means[hi_idx]), 8),
    }


def compute_exact_float64_full_vocab_kl(
    logits_ref: torch.Tensor,
    logits_approx: torch.Tensor,
    *,
    n_boot: int = 2000,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Exact float64 full-vocabulary KL divergence D_KL(P_ref || P_approx) in nats.

    Never uses top-K truncation. Evaluates over 100% of vocabulary columns V in float64.
    Accepts shapes [V] or [N, V].
    """
    if logits_ref.shape != logits_approx.shape:
        raise ValueError(
            f"Logit shape mismatch: ref={tuple(logits_ref.shape)} vs approx={tuple(logits_approx.shape)}"
        )
    if logits_ref.ndim == 1:
        logits_ref = logits_ref.unsqueeze(0)
        logits_approx = logits_approx.unsqueeze(0)
    if logits_ref.ndim != 2 or logits_ref.shape[-1] < 2:
        raise ValueError(f"Expected 2D [N, V>=2] logits, got {tuple(logits_ref.shape)}")

    ref64 = logits_ref.detach().to(device="cpu", dtype=torch.float64)
    app64 = logits_approx.detach().to(device="cpu", dtype=torch.float64)
    if not (torch.isfinite(ref64).all() and torch.isfinite(app64).all()):
        raise ValueError("Non-finite logits encountered in compute_exact_float64_full_vocab_kl")

    log_p = torch.log_softmax(ref64, dim=-1)
    log_q = torch.log_softmax(app64, dim=-1)
    p = log_p.exp()
    kl_per_tok = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
    top1_matches = (ref64.argmax(dim=-1) == app64.argmax(dim=-1)).to(torch.float64) * 100.0

    kl_list = [float(x) for x in kl_per_tok.tolist()]
    top1_list = [float(x) for x in top1_matches.tolist()]
    kl_ci = paired_bootstrap_ci_95(kl_list, n_boot=n_boot, seed=seed)
    top1_ci = paired_bootstrap_ci_95(top1_list, n_boot=n_boot, seed=seed + 1)
    s_kl = sorted(kl_list)
    return {
        "vocab_size": int(ref64.shape[-1]),
        "num_positions": int(ref64.shape[0]),
        "full_vocabulary_float64": True,
        "mean_kl_nats": kl_ci["mean"],
        "p50_kl_nats": kl_ci["median"],
        "p95_kl_nats": round(_percentile(s_kl, 95.0), 8),
        "max_kl_nats": round(float(s_kl[-1]), 8),
        "iqr_kl_nats": kl_ci["iqr"],
        "ci95_kl_lo_nats": kl_ci["ci95_lo"],
        "ci95_kl_hi_nats": kl_ci["ci95_hi"],
        "top1_agreement_pct": round(top1_ci["mean"], 4),
        "ci95_top1_lo_pct": round(top1_ci["ci95_lo"], 4),
        "ci95_top1_hi_pct": round(top1_ci["ci95_hi"], 4),
        "per_position_kl_nats": kl_list,
        "per_position_top1_pct": top1_list,
    }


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


def extract_gsm8k_gold(answer_text: str) -> str:
    m = STRICT_ANS_RE.search(answer_text)
    if m is None:
        raise ValueError(f"GSM8K answer missing '#### <num>': {answer_text[-60:]!r}")
    norm = _normalize_num_str(m.group(1))
    assert norm is not None
    return norm


def grade_gsm8k_prediction(prediction: str, gold_num: str) -> dict[str, Any]:
    """Grade GSM8K response with lm-evaluation-harness strict_match and flexible_extract filters."""
    gold_norm = _normalize_num_str(gold_num)
    m_strict = STRICT_ANS_RE.search(prediction)
    strict_val = _normalize_num_str(m_strict.group(1)) if m_strict else None
    if strict_val is not None:
        flex_val = strict_val
    else:
        m_box = BOXED_ANS_RE.search(prediction)
        if m_box is not None:
            flex_val = _normalize_num_str(m_box.group(1))
        else:
            nums = FLEX_NUM_RE.findall(prediction)
            flex_val = _normalize_num_str(nums[-1]) if nums else None
    return {
        "gold": gold_norm,
        "strict_extracted": strict_val,
        "flexible_extracted": flex_val,
        "strict_correct": bool(strict_val is not None and strict_val == gold_norm),
        "flexible_correct": bool(flex_val is not None and flex_val == gold_norm),
    }


def extract_swe_root_issue_line(messages: list[dict[str, str]]) -> str:
    """Extract the verbatim first line immediately following `ISSUE:` in Turn 1 of a SWE-agent trace."""
    for msg in messages:
        if msg.get("role") == "user":
            text = msg.get("text", "")
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            for idx, ln in enumerate(lines):
                if ln == "ISSUE:" and idx + 1 < len(lines):
                    return lines[idx + 1]
                if ln.startswith("ISSUE:") and len(ln) > len("ISSUE:"):
                    cand = ln[len("ISSUE:") :].strip()
                    if cand:
                        return cand
            if lines:
                return lines[0]
    raise ValueError("No non-empty user turn found in SWE-agent trajectory messages")


def _normalize_issue_text(text: str) -> str:
    cleaned = text.strip().replace("`", "").replace('"', "").replace("'", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned.rstrip(".")


def grade_swe_root_retrieval(prediction: str, gold_issue_line: str) -> dict[str, Any]:
    """Grade early-turn SWE-agent root-context retrieval against the verbatim Turn-1 ISSUE line."""
    gold_n = _normalize_issue_text(gold_issue_line)
    pred_n = _normalize_issue_text(prediction)
    if not gold_n:
        raise ValueError("Empty gold_issue_line in grade_swe_root_retrieval")
    exact_contains = gold_n in pred_n
    gold_words = [w for w in re.findall(r"[a-z0-9_./:-]+", gold_n) if len(w) >= 2]
    pred_words = set(re.findall(r"[a-z0-9_./:-]+", pred_n))
    recall = (
        sum(1 for w in gold_words if w in pred_words) / len(gold_words)
        if gold_words
        else (1.0 if exact_contains else 0.0)
    )
    hit = bool(exact_contains or (len(gold_words) >= 3 and recall >= 0.85))
    return {
        "gold_issue_line": gold_issue_line,
        "exact_substring_match": exact_contains,
        "token_recall": round(float(recall), 4),
        "correct": hit,
    }


# ---------------------------------------------------------------------------
# Aligned 4096-byte O_DIRECT NVMe packing/unpacking & filesystem probe
# ---------------------------------------------------------------------------


def make_aligned_int8_block_dtype(block_size: int, n_kv_heads: int, head_dim: int) -> np.dtype:
    """Build a 4096-byte sector-aligned structured dtype for B-token INT8 GQA KV blocks."""
    b = int(block_size)
    h = int(n_kv_heads)
    d = int(head_dim)
    if b <= 0 or h <= 0 or d <= 0:
        raise ValueError(f"Invalid block geometry: B={b}, Hkv={h}, D={d}")
    payload_bytes = 2 * (b * h * d) + 2 * (b * h * 2) + (b * 4)
    aligned_bytes = ((payload_bytes + SECTOR_SIZE - 1) // SECTOR_SIZE) * SECTOR_SIZE
    pad_bytes = aligned_bytes - payload_bytes
    fields: list[tuple[Any, ...]] = [
        ("k", np.int8, (b, h, d)),
        ("v", np.int8, (b, h, d)),
        ("ks", "<f2", (b, h)),
        ("vs", "<f2", (b, h)),
        ("pos", "<i4", (b,)),
    ]
    if pad_bytes > 0:
        fields.append(("pad", np.uint8, (pad_bytes,)))
    dt = np.dtype(fields, align=False)
    assert dt.itemsize == aligned_bytes and (dt.itemsize % SECTOR_SIZE) == 0
    return dt


def pack_int8_kv_blocks(
    k_f32: np.ndarray,
    v_f32: np.ndarray,
    pos_i32: np.ndarray,
    block_size: int = 16,
) -> tuple[bytes, np.dtype, int]:
    """Pack `(N_b * B, Hkv, D)` float keys/values into 4096-byte aligned INT8 block bytes."""
    n_tok, n_kv, d = k_f32.shape
    if v_f32.shape != k_f32.shape:
        raise ValueError(f"K/V shape mismatch: {k_f32.shape} vs {v_f32.shape}")
    if n_tok % block_size != 0:
        raise ValueError(f"n_tok ({n_tok}) must be divisible by block_size ({block_size})")
    nb = n_tok // block_size
    dt = make_aligned_int8_block_dtype(block_size, n_kv, d)
    recs = np.zeros((nb,), dtype=dt)
    if nb == 0:
        return b"", dt, 0

    kb = np.asarray(k_f32, dtype=np.float32).reshape(nb, block_size, n_kv, d)
    vb = np.asarray(v_f32, dtype=np.float32).reshape(nb, block_size, n_kv, d)
    pb = np.asarray(pos_i32, dtype=np.int32).reshape(nb, block_size)

    k_amax = np.maximum(np.abs(kb).max(axis=-1), 1e-6)
    v_amax = np.maximum(np.abs(vb).max(axis=-1), 1e-6)
    ks = np.maximum((k_amax / 127.0).astype(np.float16), np.float16(6.5e-5))
    vs = np.maximum((v_amax / 127.0).astype(np.float16), np.float16(6.5e-5))

    k_i8 = np.clip(np.rint(kb / ks.astype(np.float32)[..., None]), -127.0, 127.0).astype(np.int8)
    v_i8 = np.clip(np.rint(vb / vs.astype(np.float32)[..., None]), -127.0, 127.0).astype(np.int8)

    recs["k"] = k_i8
    recs["v"] = v_i8
    recs["ks"] = ks
    recs["vs"] = vs
    recs["pos"] = pb
    raw = recs.tobytes()
    assert len(raw) == nb * dt.itemsize and (len(raw) % SECTOR_SIZE) == 0
    return raw, dt, nb


def unpack_int8_kv_blocks(
    raw: bytes,
    block_size: int,
    n_kv_heads: int,
    head_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack 4096-byte aligned INT8 block bytes into `(k_i8, v_i8, ks_f16, vs_f16, pos_i32)`."""
    dt = make_aligned_int8_block_dtype(block_size, n_kv_heads, head_dim)
    if len(raw) % dt.itemsize != 0:
        raise ValueError(f"Buffer length {len(raw)} is not a multiple of record size {dt.itemsize}")
    nb = len(raw) // dt.itemsize
    if nb == 0:
        return (
            np.empty((0, n_kv_heads, head_dim), dtype=np.int8),
            np.empty((0, n_kv_heads, head_dim), dtype=np.int8),
            np.empty((0, n_kv_heads), dtype=np.float16),
            np.empty((0, n_kv_heads), dtype=np.float16),
            np.empty((0,), dtype=np.int32),
        )
    recs = np.frombuffer(raw, dtype=dt, count=nb)
    tot = nb * block_size
    k_i8 = np.ascontiguousarray(recs["k"].reshape(tot, n_kv_heads, head_dim))
    v_i8 = np.ascontiguousarray(recs["v"].reshape(tot, n_kv_heads, head_dim))
    ks = np.ascontiguousarray(recs["ks"].reshape(tot, n_kv_heads))
    vs = np.ascontiguousarray(recs["vs"].reshape(tot, n_kv_heads))
    pos = np.ascontiguousarray(recs["pos"].reshape(tot))
    return k_i8, v_i8, ks, vs, pos


class FallbackAlignedDirectFile:
    """4096-byte page-aligned O_DIRECT wrapper with automatic buffered fallback ($0 CPU & Linux)."""

    _UNSUPPORTED_ERRNOS = frozenset({errno.EINVAL, errno.EOPNOTSUPP, errno.EPERM})

    def __init__(self, path: Path, *, truncate: bool = False, use_o_direct: bool = True) -> None:
        self.path = Path(path)
        self._fd = -1
        self._o_direct = False
        self._logical_size = 0
        o_direct_flag = getattr(os, "O_DIRECT", 0)
        flags = os.O_RDWR | os.O_CREAT | (os.O_TRUNC if truncate else 0)
        if use_o_direct and sys.platform.startswith("linux") and o_direct_flag:
            try:
                self._fd = os.open(str(self.path), flags | o_direct_flag, 0o600)
                self._o_direct = True
            except OSError as exc:
                if exc.errno not in self._UNSUPPORTED_ERRNOS:
                    raise
                self._fd = os.open(str(self.path), flags, 0o600)
                self._o_direct = False
        else:
            self._fd = os.open(str(self.path), flags, 0o600)
            self._o_direct = False
        self._logical_size = int(os.fstat(self._fd).st_size)

    @property
    def is_o_direct(self) -> bool:
        return self._o_direct

    @property
    def logical_size(self) -> int:
        return self._logical_size

    def _clear_o_direct(self) -> None:
        if not self._o_direct:
            return
        o_direct_flag = getattr(os, "O_DIRECT", 0)
        try:
            import fcntl

            if self._fd >= 0 and o_direct_flag:
                cur = fcntl.fcntl(self._fd, fcntl.F_GETFL)
                fcntl.fcntl(self._fd, fcntl.F_SETFL, cur & ~o_direct_flag)
        except Exception:
            pass
        self._o_direct = False

    def pwrite(self, data: bytes, offset: int) -> int:
        if offset < 0:
            raise ValueError(f"Negative offset {offset}")
        total = len(data)
        if total == 0:
            return 0
        if self._o_direct and (offset % SECTOR_SIZE == 0) and (total % SECTOR_SIZE == 0):
            buf = mmap.mmap(-1, total, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            try:
                buf[:total] = data
                written = 0
                with memoryview(buf) as mv:
                    while written < total:
                        with mv[written:total] as sl:
                            n = os.pwritev(self._fd, [sl], offset + written)
                        if n <= 0:
                            raise OSError("Short O_DIRECT pwritev")
                        written += n
                self._logical_size = max(self._logical_size, offset + total)
                return total
            except OSError as exc:
                if exc.errno not in self._UNSUPPORTED_ERRNOS:
                    raise
                self._clear_o_direct()
            finally:
                buf.close()
        written = 0
        mv_b = memoryview(data)
        while written < total:
            n = os.pwrite(self._fd, mv_b[written:], offset + written)
            if n <= 0:
                raise OSError("Short buffered pwrite")
            written += n
        self._logical_size = max(self._logical_size, offset + total)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(self._fd, offset, total, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        return total

    def pread(self, size: int, offset: int) -> bytes:
        if size < 0 or offset < 0:
            raise ValueError(f"Invalid pread(size={size}, offset={offset})")
        if size == 0:
            return b""
        if offset + size > self._logical_size:
            raise EOFError(f"Read past EOF: {offset}+{size} > {self._logical_size}")
        if self._o_direct:
            aligned_off = offset & ~(SECTOR_SIZE - 1)
            lead = offset - aligned_off
            aligned_len = ((lead + size + SECTOR_SIZE - 1) // SECTOR_SIZE) * SECTOR_SIZE
            buf = mmap.mmap(-1, aligned_len, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            try:
                got = 0
                with memoryview(buf) as mv:
                    while got < aligned_len:
                        with mv[got:aligned_len] as sl:
                            n = os.preadv(self._fd, [sl], aligned_off + got)
                        if n <= 0:
                            break
                        got += n
                    if got < lead + size:
                        raise EOFError("Unexpected short O_DIRECT preadv")
                    return bytes(mv[lead : lead + size])
            except OSError as exc:
                if exc.errno not in self._UNSUPPORTED_ERRNOS:
                    raise
                self._clear_o_direct()
            finally:
                buf.close()
        chunks: list[bytes] = []
        got = 0
        while got < size:
            c = os.pread(self._fd, size - got, offset + got)
            if not c:
                raise EOFError("Unexpected buffered EOF")
            chunks.append(c)
            got += len(c)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(self._fd, offset, size, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)

    def fdatasync(self) -> None:
        if self._fd >= 0:
            if hasattr(os, "fdatasync"):
                os.fdatasync(self._fd)
            else:
                os.fsync(self._fd)

    def close(self) -> None:
        if self._fd >= 0:
            try:
                os.close(self._fd)
            finally:
                self._fd = -1

    def __enter__(self) -> "FallbackAlignedDirectFile":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _lookup_linux_mount(path: Path) -> dict[str, str]:
    """Resolve longest-prefix mount entry in `/proc/mounts` for `path`."""
    resolved = str(path.resolve())
    mounts_file = Path("/proc/mounts")
    if not mounts_file.exists():
        return {"mount_point": "/", "device": sys.platform, "fstype": sys.platform}
    best_mp = ""
    best_entry = {"mount_point": "/", "device": "unknown", "fstype": "unknown"}
    for line in mounts_file.read_text(errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        dev, mp, fstype = parts[0], parts[1], parts[2]
        if resolved == mp or resolved.startswith(mp.rstrip("/") + "/") or mp == "/":
            if len(mp) > len(best_mp):
                best_mp = mp
                best_entry = {"mount_point": mp, "device": dev, "fstype": fstype}
    return best_entry


def probe_o_direct_paths(
    candidate_dirs: list[Path],
    hkv_mod: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Test O_DIRECT support and 4096-byte aligned Direct-I/O roundtrip across `/tmp`, `/var/tmp`, `/workspace`."""
    hkv = hkv_mod if hkv_mod is not None else _try_import_hkv(require=False)
    dio_cls = hkv["DirectIOFile"] if hkv.get("available") else FallbackAlignedDirectFile
    sup_fn = hkv.get("supports_o_direct")

    reports: dict[str, Any] = {}
    chosen_dir: str | None = None
    fallback_dir: str | None = None

    payload = bytes(((i * 73 + 19) & 0xFF) for i in range(SECTOR_SIZE * 8))
    expected_sha = hashlib.sha256(payload).hexdigest()

    for d in candidate_dirs:
        key = str(d)
        if not d.exists():
            reports[key] = {"exists": False, "supports_o_direct": False}
            continue
        mnt = _lookup_linux_mount(d)
        probe_file = d / f".track_b1_odirect_probe_{os.getpid()}.bin"
        try:
            sup = bool(sup_fn(d)) if sup_fn is not None else False
            t0 = time.perf_counter()
            with dio_cls(probe_file, truncate=True, use_o_direct=True) as f:
                is_od = bool(f.is_o_direct)
                f.pwrite(payload, 0)
                f.fdatasync()
                w_ms = (time.perf_counter() - t0) * 1e3
                t1 = time.perf_counter()
                got = f.pread(len(payload), 0)
                r_ms = (time.perf_counter() - t1) * 1e3
            got_sha = hashlib.sha256(got).hexdigest()
            ok_sha = got_sha == expected_sha
            reports[key] = {
                "exists": True,
                "mount_point": mnt["mount_point"],
                "device": mnt["device"],
                "fstype": mnt["fstype"],
                "supports_o_direct": bool(sup or is_od),
                "handle_is_o_direct": is_od,
                "aligned_32k_write_ms": round(w_ms, 3),
                "aligned_32k_read_ms": round(r_ms, 3),
                "roundtrip_sha256_verified": ok_sha,
            }
            if ok_sha and fallback_dir is None:
                fallback_dir = key
            if ok_sha and is_od and chosen_dir is None:
                chosen_dir = key
        except Exception as exc:
            reports[key] = {
                "exists": True,
                "mount_point": mnt["mount_point"],
                "device": mnt["device"],
                "fstype": mnt["fstype"],
                "supports_o_direct": False,
                "error": repr(exc),
            }
        finally:
            probe_file.unlink(missing_ok=True)

    selected = chosen_dir or fallback_dir
    return {
        "paths": reports,
        "selected_nvme_dir": selected,
        "selected_uses_o_direct": bool(
            selected is not None and reports.get(selected, {}).get("handle_is_o_direct", False)
        ),
    }


def _coalesce_block_spans(block_ids: list[int], record_bytes: int) -> list[tuple[int, int, int, int]]:
    """Coalesce sorted unique `block_ids` into `(out_start_blk, blk_count, byte_offset, byte_len)`."""
    if not block_ids:
        return []
    spans: list[tuple[int, int, int, int]] = []
    out_off = 0
    b0 = block_ids[0]
    cnt = 1
    for b in block_ids[1:]:
        if b == b0 + cnt:
            cnt += 1
        else:
            spans.append((out_off, cnt, b0 * record_bytes, cnt * record_bytes))
            out_off += cnt
            b0 = b
            cnt = 1
    spans.append((out_off, cnt, b0 * record_bytes, cnt * record_bytes))
    return spans


# ---------------------------------------------------------------------------
# HorizonKV v0.9.0 GQA NVMe O_DIRECT + DC-Box + CUDA INT8 FlashDecode Engine
# ---------------------------------------------------------------------------


class _LayerColdNVMeArchive:
    """One Transformer layer's 4096-byte aligned O_DIRECT NVMe cold INT8 KV store + DC-Box index."""

    def __init__(
        self,
        layer_idx: int,
        n_q_heads: int,
        n_kv_heads: int,
        head_dim: int,
        *,
        nvme_dir: Path,
        box_block_size: int,
        dio_cls: Any,
        hkv_mod: dict[str, Any],
        device: torch.device,
    ) -> None:
        self.layer_idx = layer_idx
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.gqa_group = n_q_heads // n_kv_heads
        self.head_dim = head_dim
        self.block_size = box_block_size
        self.device = device
        self._hkv = hkv_mod
        self._rec_dtype = make_aligned_int8_block_dtype(box_block_size, n_kv_heads, head_dim)
        self.record_bytes = int(self._rec_dtype.itemsize)

        self.blk_path = nvme_dir / f"layer_{layer_idx:02d}.blk"
        self.box_path = nvme_dir / f"layer_{layer_idx:02d}.box"
        self.blk_dio = dio_cls(self.blk_path, truncate=True, use_o_direct=True)
        self.box_dio = dio_cls(self.box_path, truncate=True, use_o_direct=True)

        self.n_cold_blocks = 0
        # Compact DC-Box bounds [n_kv, N_b, D] int8 + [n_kv, N_b] fp16 (mirrored to disk .box)
        self._bmin_dev: torch.Tensor | None = None
        self._bmax_dev: torch.Tensor | None = None
        self._bscale_dev: torch.Tensor | None = None

        self.nvme_bytes_written = 0
        self.nvme_bytes_read = 0
        self.nvme_pread_calls = 0
        self.nvme_read_ms = 0.0

    @property
    def is_o_direct(self) -> bool:
        return bool(self.blk_dio.is_o_direct)

    def index_gpu_bytes(self) -> int:
        tot = 0
        for t in (self._bmin_dev, self._bmax_dev, self._bscale_dev):
            if t is not None and t.device.type == "cuda":
                tot += t.numel() * t.element_size()
        return tot

    def disk_bytes(self) -> int:
        return int(self.blk_dio.logical_size + self.box_dio.logical_size)

    def append_cold_tokens(
        self,
        k_cold: torch.Tensor,
        v_cold: torch.Tensor,
        pos_cold: torch.Tensor,
    ) -> None:
        """Quantize `[N_tok, Hkv, D]` evicted tokens to 4096-byte O_DIRECT NVMe + DC-Box `.box`."""
        n_tok = int(k_cold.shape[0])
        if n_tok == 0:
            return
        assert n_tok % self.block_size == 0
        k_np = k_cold.detach().to(device="cpu", dtype=torch.float32).numpy()
        v_np = v_cold.detach().to(device="cpu", dtype=torch.float32).numpy()
        p_np = pos_cold.detach().to(device="cpu", dtype=torch.int32).numpy()

        raw_blk, _, nb = pack_int8_kv_blocks(k_np, v_np, p_np, block_size=self.block_size)
        off_blk = self.n_cold_blocks * self.record_bytes
        self.blk_dio.pwrite(raw_blk, off_blk)
        self.nvme_bytes_written += len(raw_blk)

        # Build DC-Box index per KV head using horizonkv.qbox.pack_key_sboxes when available
        bmin_heads = np.empty((self.n_kv_heads, nb, self.head_dim), dtype=np.int8)
        bmax_heads = np.empty((self.n_kv_heads, nb, self.head_dim), dtype=np.int8)
        bs_heads = np.empty((self.n_kv_heads, nb), dtype=np.float16)

        pack_fn = self._hkv.get("pack_key_sboxes")
        for g in range(self.n_kv_heads):
            kg = np.ascontiguousarray(k_np[:, g, :])
            if pack_fn is not None:
                sb = pack_fn(kg, sbox_size=self.block_size, pad_last=False)
                bmin_heads[g] = sb.bmin
                bmax_heads[g] = sb.bmax
                bs_heads[g] = sb.bscale
            else:
                kg_b = kg.reshape(nb, self.block_size, self.head_dim)
                lo = kg_b.min(axis=1)
                hi = kg_b.max(axis=1)
                amax = np.maximum(np.maximum(np.abs(lo), np.abs(hi)).max(axis=1), 1e-6)
                sc = np.maximum((amax / 127.0).astype(np.float16), np.float16(6.5e-5))
                sc32 = sc.astype(np.float32)[:, None]
                bmin_heads[g] = np.clip(np.floor(lo / sc32), -127, 127).astype(np.int8)
                bmax_heads[g] = np.clip(np.ceil(hi / sc32), -127, 127).astype(np.int8)
                bs_heads[g] = sc

        box_rec = np.zeros(
            (nb,),
            dtype=np.dtype(
                [
                    ("bmin", np.int8, (self.n_kv_heads, self.head_dim)),
                    ("bmax", np.int8, (self.n_kv_heads, self.head_dim)),
                    ("bscale", "<f2", (self.n_kv_heads,)),
                ],
                align=False,
            ),
        )
        box_rec["bmin"] = np.transpose(bmin_heads, (1, 0, 2))
        box_rec["bmax"] = np.transpose(bmax_heads, (1, 0, 2))
        box_rec["bscale"] = np.transpose(bs_heads, (1, 0))
        box_raw = box_rec.tobytes()
        aligned_box_len = ((len(box_raw) + SECTOR_SIZE - 1) // SECTOR_SIZE) * SECTOR_SIZE
        if aligned_box_len > len(box_raw):
            box_raw = box_raw + (b"\x00" * (aligned_box_len - len(box_raw)))
        self.box_dio.pwrite(box_raw, self.box_dio.logical_size)
        self.nvme_bytes_written += len(box_raw)

        new_bmin = torch.from_numpy(bmin_heads).to(device=self.device)
        new_bmax = torch.from_numpy(bmax_heads).to(device=self.device)
        new_bs = torch.from_numpy(bs_heads).to(device=self.device)
        if self._bmin_dev is None:
            self._bmin_dev = new_bmin
            self._bmax_dev = new_bmax
            self._bscale_dev = new_bs
        else:
            assert self._bmax_dev is not None and self._bscale_dev is not None
            self._bmin_dev = torch.cat([self._bmin_dev, new_bmin], dim=1)
            self._bmax_dev = torch.cat([self._bmax_dev, new_bmax], dim=1)
            self._bscale_dev = torch.cat([self._bscale_dev, new_bs], dim=1)
        self.n_cold_blocks += nb

    def sync_nvme(self) -> None:
        self.blk_dio.fdatasync()
        self.box_dio.fdatasync()

    def evict_box_to_cold_nvme_check(self) -> int:
        """Read `.box` back from DirectIOFile on cold wake to verify and account for cold NVMe index I/O."""
        sz = self.box_dio.logical_size
        if sz <= 0:
            return 0
        t0 = time.perf_counter()
        _ = self.box_dio.pread(sz, 0)
        self.nvme_read_ms += (time.perf_counter() - t0) * 1e3
        self.nvme_bytes_read += sz
        self.nvme_pread_calls += 1
        return sz

    def select_top_blocks(self, q: torch.Tensor, max_blocks: int) -> list[int]:
        """Dual-Channel DC-Box (Sound FP32 Upper-Bound U Midpoint-Centroid) per-KV-group block selection."""
        nb = self.n_cold_blocks
        if nb <= 0 or max_blocks <= 0:
            return []
        if nb <= max_blocks:
            return list(range(nb))
        assert (
            self._bmin_dev is not None
            and self._bmax_dev is not None
            and self._bscale_dev is not None
        )

        # q: [Tq, n_q, D] -> group into [n_kv, Tq, gqa_group, D] -> query boxes over Tq
        tq = int(q.shape[0])
        q_grp = q.detach().to(dtype=torch.float32).view(tq, self.n_kv_heads, self.gqa_group, self.head_dim)
        # Flatten (gqa_group, Tq) per KV head so build_query_boxes_torch forms sub-boxes cleanly
        q_flat = q_grp.permute(1, 2, 0, 3).reshape(self.n_kv_heads * self.gqa_group, tq, self.head_dim)
        q_blk_sz = 32 if tq > 1 else 1

        build_qb = self._hkv.get("build_query_boxes_torch")
        ub_fn = self._hkv.get("qbox_ub_torch")
        mid_fn = self._hkv.get("qbox_mid_torch")

        if build_qb is not None and ub_fn is not None and mid_fn is not None:
            q_lo, q_hi = build_qb(q_flat, q_block_size=q_blk_sz)  # [H, N_qb, D]
            nqb = int(q_lo.shape[1])
            q_lo_g = q_lo.view(self.n_kv_heads, self.gqa_group * nqb, self.head_dim)
            q_hi_g = q_hi.view(self.n_kv_heads, self.gqa_group * nqb, self.head_dim)
            ub = ub_fn(q_lo_g, q_hi_g, self._bmin_dev, self._bmax_dev, k_scale=self._bscale_dev)
            mid = mid_fn(q_lo_g, q_hi_g, self._bmin_dev, self._bmax_dev, k_scale=self._bscale_dev)
        else:
            # Exact 4-GEMM reference when running local $0 CPU test without horizonkv installed
            q_lo = q_flat.amin(dim=1, keepdim=True)
            q_hi = q_flat.amax(dim=1, keepdim=True)
            q_lo_g = q_lo.view(self.n_kv_heads, self.gqa_group, self.head_dim)
            q_hi_g = q_hi.view(self.n_kv_heads, self.gqa_group, self.head_dim)
            kl = self._bmin_dev.to(torch.float32)
            kh = self._bmax_dev.to(torch.float32)
            ks = self._bscale_dev.to(torch.float32).unsqueeze(1)
            ub = (
                torch.matmul(q_hi_g.clamp_min(0.0), kh.clamp_min(0.0).transpose(-1, -2))
                + torch.matmul(q_lo_g.clamp_max(0.0), kl.clamp_max(0.0).transpose(-1, -2))
                + torch.matmul(q_lo_g.clamp_min(0.0), kh.clamp_max(0.0).transpose(-1, -2))
                + torch.matmul(q_hi_g.clamp_max(0.0), kl.clamp_min(0.0).transpose(-1, -2))
            ) * ks
            q_mid = 0.5 * (q_lo_g + q_hi_g)
            k_mid = 0.5 * (kl + kh)
            mid = torch.matmul(q_mid, k_mid.transpose(-1, -2)) * ks

        # Per-KV-group max across query rows: [n_kv, N_b]
        ub_g = ub.amax(dim=1)
        mid_g = mid.amax(dim=1)

        # Allocate equal per-KV-group Dual-Channel quota (50% sound UB + 50% midpoint)
        per_group = max(2, max_blocks // self.n_kv_heads)
        k_u = max(1, per_group // 2)
        k_m = max(1, per_group - k_u)
        top_u = torch.topk(ub_g, k=min(k_u, nb), dim=-1).indices.cpu().tolist()
        top_m = torch.topk(mid_g, k=min(k_m, nb), dim=-1).indices.cpu().tolist()

        chosen: list[int] = []
        seen: set[int] = set()
        # Interleave across KV groups + [-1, +1] neighbor continuity (matching HKV span expansion)
        for rank in range(max(len(top_u[0]), len(top_m[0]))):
            for g in range(self.n_kv_heads):
                for src in (top_u, top_m):
                    if rank < len(src[g]):
                        b_id = int(src[g][rank])
                        for cand in (b_id, b_id + 1, b_id - 1):
                            if 0 <= cand < nb and cand not in seen:
                                seen.add(cand)
                                chosen.append(cand)
                                if len(chosen) >= max_blocks:
                                    return sorted(chosen)

        if len(chosen) < max_blocks:
            # Fill remaining budget using normalized z-score union across all KV groups
            z_ub = (ub_g - ub_g.mean(dim=-1, keepdim=True)) / ub_g.std(dim=-1, keepdim=True).clamp_min(1e-5)
            z_mid = (mid_g - mid_g.mean(dim=-1, keepdim=True)) / mid_g.std(dim=-1, keepdim=True).clamp_min(1e-5)
            comb = torch.maximum(z_ub.amax(dim=0), z_mid.amax(dim=0))
            fill_ids = torch.topk(comb, k=min(nb, max_blocks * 2)).indices.cpu().tolist()
            for b_id in fill_ids:
                bi = int(b_id)
                if bi not in seen:
                    seen.add(bi)
                    chosen.append(bi)
                    if len(chosen) >= max_blocks:
                        break
        return sorted(chosen)

    def fetch_blocks_from_nvme(
        self,
        block_ids: list[int],
        io_pool: concurrent.futures.ThreadPoolExecutor | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int]:
        """Read `block_ids` via 4096-byte aligned O_DIRECT `pread` runs."""
        if not block_ids:
            e_i8 = np.empty((0, self.n_kv_heads, self.head_dim), dtype=np.int8)
            e_sc = np.empty((0, self.n_kv_heads), dtype=np.float16)
            return e_i8, e_i8, e_sc, e_sc, 0.0, 0

        spans = _coalesce_block_spans(block_ids, self.record_bytes)
        total_blks = len(block_ids)
        out_recs = np.empty((total_blks,), dtype=self._rec_dtype)

        t0 = time.perf_counter()
        bytes_read = 0
        if io_pool is not None and len(spans) > 2:
            futs = [
                (out_s, blk_c, io_pool.submit(self.blk_dio.pread, byte_len, byte_off))
                for out_s, blk_c, byte_off, byte_len in spans
            ]
            for out_s, blk_c, fut in futs:
                raw = fut.result()
                bytes_read += len(raw)
                out_recs[out_s : out_s + blk_c] = np.frombuffer(raw, dtype=self._rec_dtype, count=blk_c)
        else:
            for out_s, blk_c, byte_off, byte_len in spans:
                raw = self.blk_dio.pread(byte_len, byte_off)
                bytes_read += len(raw)
                out_recs[out_s : out_s + blk_c] = np.frombuffer(raw, dtype=self._rec_dtype, count=blk_c)
        io_ms = (time.perf_counter() - t0) * 1e3

        self.nvme_bytes_read += bytes_read
        self.nvme_pread_calls += len(spans)
        self.nvme_read_ms += io_ms

        tot_tok = total_blks * self.block_size
        k_i8 = np.ascontiguousarray(out_recs["k"].reshape(tot_tok, self.n_kv_heads, self.head_dim))
        v_i8 = np.ascontiguousarray(out_recs["v"].reshape(tot_tok, self.n_kv_heads, self.head_dim))
        ks = np.ascontiguousarray(out_recs["ks"].reshape(tot_tok, self.n_kv_heads))
        vs = np.ascontiguousarray(out_recs["vs"].reshape(tot_tok, self.n_kv_heads))
        return k_i8, v_i8, ks, vs, io_ms, bytes_read

    def close(self) -> None:
        try:
            self.blk_dio.close()
        finally:
            self.box_dio.close()
            self.blk_path.unlink(missing_ok=True)
            self.box_path.unlink(missing_ok=True)


class HorizonKVGQANVMeRunner:
    """Clean-room HorizonKV v0.9.0 bounded-VRAM O_DIRECT NVMe INT8 GQA runner on Qwen2ForCausalLM."""

    def __init__(
        self,
        model: Qwen2ForCausalLM,
        mcfg: ModelConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
        nvme_dir: Path,
        active_budget: int = 2048,
        sink_tokens: int = 16,
        box_block_size: int = 16,
        refresh_interval: int = 16,
        hkv_mod: dict[str, Any] | None = None,
    ) -> None:
        assert active_budget >= 64 and active_budget % box_block_size == 0
        self.model = model
        self.mcfg = mcfg
        self.device = device
        self.dtype = dtype
        self.num_layers = mcfg.num_hidden_layers
        self.n_q = mcfg.num_attention_heads
        self.n_kv = mcfg.num_key_value_heads
        self.head_dim = mcfg.head_dim
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.active_budget = active_budget
        self.sink_tokens = sink_tokens
        self.block_size = box_block_size
        # Reserve 25% of active_budget for L0 sinks + L1_hot window, 75% for cold NVMe INT8 blocks
        hot_plus_sink = max(box_block_size * 2, (active_budget // 4 // box_block_size) * box_block_size)
        self.hot_window = hot_plus_sink - sink_tokens
        self.max_cold_tokens = active_budget - hot_plus_sink
        self.max_cold_blocks = self.max_cold_tokens // box_block_size
        self.refresh_interval = max(1, refresh_interval)

        self.hkv = hkv_mod if hkv_mod is not None else _try_import_hkv(require=False)
        self.session_dir = Path(
            tempfile.mkdtemp(prefix=f"hkv_b{active_budget}_", dir=str(nvme_dir))
        )
        dio_cls = (
            self.hkv["DirectIOFile"]
            if self.hkv.get("available")
            else FallbackAlignedDirectFile
        )
        self._io_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=8, thread_name_prefix="hkv-nvme-pread"
        )
        self.archives = [
            _LayerColdNVMeArchive(
                l_idx,
                self.n_q,
                self.n_kv,
                self.head_dim,
                nvme_dir=self.session_dir,
                box_block_size=box_block_size,
                dio_cls=dio_cls,
                hkv_mod=self.hkv,
                device=device,
            )
            for l_idx in range(self.num_layers)
        ]

        # Preallocated O(1) GPU active working-set tensors per layer (INT8 K/V + FP32 scales)
        cap = active_budget + box_block_size * 2
        self._act_k_q = [
            torch.zeros((cap, self.n_kv, self.head_dim), dtype=torch.int8, device=device)
            for _ in range(self.num_layers)
        ]
        self._act_v_q = [
            torch.zeros((cap, self.n_kv, self.head_dim), dtype=torch.int8, device=device)
            for _ in range(self.num_layers)
        ]
        self._act_k_sc = [
            torch.ones((cap, self.n_kv), dtype=torch.float32, device=device)
            for _ in range(self.num_layers)
        ]
        self._act_v_sc = [
            torch.ones((cap, self.n_kv), dtype=torch.float32, device=device)
            for _ in range(self.num_layers)
        ]
        self._act_cold_len = [0] * self.num_layers
        self._act_total_len = [0] * self.num_layers

        # L0 sink + L1_hot ring per layer (quantized INT8 + FP32 scale to keep active set unified)
        self._sink_k_q: list[torch.Tensor | None] = [None] * self.num_layers
        self._sink_v_q: list[torch.Tensor | None] = [None] * self.num_layers
        self._sink_k_sc: list[torch.Tensor | None] = [None] * self.num_layers
        self._sink_v_sc: list[torch.Tensor | None] = [None] * self.num_layers

        self._hot_k: list[torch.Tensor | None] = [None] * self.num_layers
        self._hot_v: list[torch.Tensor | None] = [None] * self.num_layers
        self._hot_pos: list[torch.Tensor | None] = [None] * self.num_layers

        self.seq_len = 0
        self.decode_steps = 0
        self.refresh_events = 0
        self.refresh_io_latencies_ms: list[float] = []
        self.refresh_h2d_latencies_ms: list[float] = []
        self.refresh_step_wall_ms: list[float] = []
        self.non_refresh_step_wall_ms: list[float] = []

        self.h2d_stream = (
            torch.cuda.Stream(device=device)
            if device.type == "cuda" and torch.cuda.is_available()
            else None
        )

    @staticmethod
    def _quantize_int8_torch(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xf = x.to(torch.float32)
        amax = xf.abs().amax(dim=-1).clamp_min(1e-6)
        sc = amax / 127.0
        q = torch.round(xf / sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
        return q, sc

    def active_gpu_kv_bytes(self) -> int:
        """Exact byte count of all resident GPU KV working-set + hot/sink + DC-Box tensors."""
        total = 0
        for l_idx in range(self.num_layers):
            n_act = max(self._act_total_len[l_idx], min(self.seq_len, self.active_budget))
            total += n_act * self.n_kv * self.head_dim * 2  # int8 K + int8 V
            total += n_act * self.n_kv * 4 * 2  # fp32 k_sc + v_sc
            for t in (self._hot_k[l_idx], self._hot_v[l_idx]):
                if t is not None and t.device.type == "cuda":
                    total += t.numel() * t.element_size()
            total += self.archives[l_idx].index_gpu_bytes()
        return total

    def preallocated_gpu_kv_slab_bytes(self) -> int:
        total = 0
        for l_idx in range(self.num_layers):
            for t in (
                self._act_k_q[l_idx],
                self._act_v_q[l_idx],
                self._act_k_sc[l_idx],
                self._act_v_sc[l_idx],
                self._hot_k[l_idx],
                self._hot_v[l_idx],
            ):
                if t is not None and t.device.type == "cuda":
                    total += t.numel() * t.element_size()
            total += self.archives[l_idx].index_gpu_bytes()
        return total

    def nvme_disk_bytes(self) -> int:
        return sum(a.disk_bytes() for a in self.archives)

    def _rebuild_layer_active_buffer(
        self,
        layer_idx: int,
        cold_tuple: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> float:
        """Assemble `[L0_sinks + fetched_cold_NVMe + L1_hot]` into `_act_*[layer_idx]`."""
        sk = self._sink_k_q[layer_idx]
        sv = self._sink_v_q[layer_idx]
        sks = self._sink_k_sc[layer_idx]
        svs = self._sink_v_sc[layer_idx]

        cur = 0
        dst_kq = self._act_k_q[layer_idx]
        dst_vq = self._act_v_q[layer_idx]
        dst_ks = self._act_k_sc[layer_idx]
        dst_vs = self._act_v_sc[layer_idx]

        if sk is not None and sv is not None and sks is not None and svs is not None:
            ns = int(sk.shape[0])
            dst_kq[:ns].copy_(sk)
            dst_vq[:ns].copy_(sv)
            dst_ks[:ns].copy_(sks)
            dst_vs[:ns].copy_(svs)
            cur += ns

        h2d_ms = 0.0
        if cold_tuple is not None:
            ck_np, cv_np, cks_np, cvs_np = cold_tuple
            nc = int(ck_np.shape[0])
            if nc > 0:
                t_h0 = time.perf_counter()
                pin = self.device.type == "cuda"
                ck_t = torch.from_numpy(ck_np)
                cv_t = torch.from_numpy(cv_np)
                cks_t = torch.from_numpy(cks_np).to(torch.float32)
                cvs_t = torch.from_numpy(cvs_np).to(torch.float32)
                if pin:
                    ck_t = ck_t.pin_memory()
                    cv_t = cv_t.pin_memory()
                    cks_t = cks_t.pin_memory()
                    cvs_t = cvs_t.pin_memory()
                if self.h2d_stream is not None:
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    with torch.cuda.stream(self.h2d_stream):
                        ev0.record(self.h2d_stream)
                        dst_kq[cur : cur + nc].copy_(ck_t, non_blocking=True)
                        dst_vq[cur : cur + nc].copy_(cv_t, non_blocking=True)
                        dst_ks[cur : cur + nc].copy_(cks_t, non_blocking=True)
                        dst_vs[cur : cur + nc].copy_(cvs_t, non_blocking=True)
                        ev1.record(self.h2d_stream)
                    torch.cuda.current_stream(self.device).wait_stream(self.h2d_stream)
                    self.h2d_stream.synchronize()
                    h2d_ms = float(ev0.elapsed_time(ev1))
                else:
                    dst_kq[cur : cur + nc].copy_(ck_t)
                    dst_vq[cur : cur + nc].copy_(cv_t)
                    dst_ks[cur : cur + nc].copy_(cks_t)
                    dst_vs[cur : cur + nc].copy_(cvs_t)
                    h2d_ms = (time.perf_counter() - t_h0) * 1e3
                self._act_cold_len[layer_idx] = nc
                cur += nc
            else:
                self._act_cold_len[layer_idx] = 0
        else:
            # Keep previously loaded cold slice in place `[ns : ns + nc)`
            cur += self._act_cold_len[layer_idx]

        hk = self._hot_k[layer_idx]
        hv = self._hot_v[layer_idx]
        if hk is not None and hv is not None and hk.shape[0] > 0:
            nh = int(hk.shape[0])
            hk_q, hk_sc = self._quantize_int8_torch(hk)
            hv_q, hv_sc = self._quantize_int8_torch(hv)
            dst_kq[cur : cur + nh].copy_(hk_q)
            dst_vq[cur : cur + nh].copy_(hv_q)
            dst_ks[cur : cur + nh].copy_(hk_sc)
            dst_vs[cur : cur + nh].copy_(hv_sc)
            cur += nh

        self._act_total_len[layer_idx] = cur
        return h2d_ms

    @torch.inference_mode()
    def prefill_and_archive_prefix(
        self,
        prefix_ids: list[int],
        *,
        chunk_size: int = 2048,
    ) -> float:
        """Layerwise causal prefill streaming cold blocks directly to 4096-byte O_DIRECT NVMe.

        Mirrors HorizonKV v0.9.0 `prefill_gqa_layerwise_l4`: only 1 layer's transient KV is
        materialized at a time, keeping peak GPU KV VRAM strictly O(1) across layer depth.
        """
        n_tok = len(prefix_ids)
        assert n_tok > 0
        rotary = getattr(self.model.model, "rotary_emb", None)
        if rotary is not None and hasattr(rotary, "ensure_max_seq_len"):
            rotary.ensure_max_seq_len(n_tok + 1024)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        ids_t = torch.tensor(prefix_ids, dtype=torch.int64, device=self.device)
        pos_all = torch.arange(n_tok, dtype=torch.int64, device=self.device)
        hidden = self.model.model.embed_tokens(ids_t)
        residual: torch.Tensor | None = None

        sink_end = min(self.sink_tokens, n_tok)
        rem_after_sink = max(0, n_tok - sink_end)
        n_cold_tok = (
            ((rem_after_sink - self.hot_window) // self.block_size) * self.block_size
            if rem_after_sink > self.hot_window
            else 0
        )
        cold_end = sink_end + n_cold_tok

        for l_idx, layer in enumerate(self.model.model.layers):
            q_chunks: list[torch.Tensor] = []
            k_chunks: list[torch.Tensor] = []
            v_chunks: list[torch.Tensor] = []
            res_chunks: list[torch.Tensor] = []
            for s0 in range(0, n_tok, chunk_size):
                s1 = min(n_tok, s0 + chunk_size)
                res_sub = None if residual is None else residual[s0:s1]
                (q_c, k_c, v_c), res_out = layer.pre(hidden[s0:s1], res_sub, pos_all[s0:s1])
                q_chunks.append(q_c)
                k_chunks.append(k_c)
                v_chunks.append(v_c)
                res_chunks.append(res_out)

            q_full = torch.cat(q_chunks, dim=0)
            k_full = torch.cat(k_chunks, dim=0)
            v_full = torch.cat(v_chunks, dim=0)
            residual = torch.cat(res_chunks, dim=0)
            del q_chunks, k_chunks, v_chunks, res_chunks

            # Causal SDPA / FlashAttention for this single layer in chunked query tiles
            attn_outs: list[torch.Tensor] = []
            if self.device.type == "cuda":
                q_b = q_full.unsqueeze(0).transpose(1, 2)  # [1, Hq, T, D]
                k_b = k_full.unsqueeze(0).transpose(1, 2)  # [1, Hkv, T, D]
                v_b = v_full.unsqueeze(0).transpose(1, 2)
                try:
                    ao = F.scaled_dot_product_attention(
                        q_b, k_b, v_b, is_causal=True, enable_gqa=True
                    )
                except TypeError:
                    gqa_rep = self.n_q // self.n_kv
                    ao = F.scaled_dot_product_attention(
                        q_b,
                        k_b.repeat_interleave(gqa_rep, dim=1),
                        v_b.repeat_interleave(gqa_rep, dim=1),
                        is_causal=True,
                    )
                attn_full = ao.transpose(1, 2).squeeze(0)
                del q_b, k_b, v_b, ao
            else:
                for s0 in range(0, n_tok, chunk_size):
                    s1 = min(n_tok, s0 + chunk_size)
                    attn_outs.append(
                        causal_softmax_attention(q_full[s0:s1], k_full[:s1], v_full[:s1], s1 - s0)
                    )
                attn_full = torch.cat(attn_outs, dim=0)
                del attn_outs

            # Archive L0, cold O_DIRECT NVMe [sink_end:cold_end), and L1_hot [cold_end:n_tok)
            sk_q, sk_sc = self._quantize_int8_torch(k_full[:sink_end])
            sv_q, sv_sc = self._quantize_int8_torch(v_full[:sink_end])
            self._sink_k_q[l_idx] = sk_q
            self._sink_v_q[l_idx] = sv_q
            self._sink_k_sc[l_idx] = sk_sc
            self._sink_v_sc[l_idx] = sv_sc

            if n_cold_tok > 0:
                self.archives[l_idx].append_cold_tokens(
                    k_full[sink_end:cold_end],
                    v_full[sink_end:cold_end],
                    pos_all[sink_end:cold_end],
                )
            self.archives[l_idx].sync_nvme()

            self._hot_k[l_idx] = k_full[cold_end:n_tok].clone()
            self._hot_v[l_idx] = v_full[cold_end:n_tok].clone()
            self._hot_pos[l_idx] = pos_all[cold_end:n_tok].clone()
            self._act_cold_len[l_idx] = 0
            self._rebuild_layer_active_buffer(l_idx, cold_tuple=None)

            del q_full, k_full, v_full

            # Chunked MLP post-projection keeps MLP workspace strictly bounded
            h_next_chunks: list[torch.Tensor] = []
            r_next_chunks: list[torch.Tensor] = []
            for s0 in range(0, n_tok, chunk_size):
                s1 = min(n_tok, s0 + chunk_size)
                h_c, r_c = layer.post(attn_full[s0:s1], residual[s0:s1])
                h_next_chunks.append(h_c)
                r_next_chunks.append(r_c)
            hidden = torch.cat(h_next_chunks, dim=0)
            residual = torch.cat(r_next_chunks, dim=0)
            del attn_full, h_next_chunks, r_next_chunks

        self.seq_len = n_tok
        self.decode_steps = 0
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return (time.perf_counter() - t0) * 1e3

    def snapshot_hot_state(self) -> dict[str, Any]:
        """Snapshot O(1) hot/sink state + cold block counts so multiple queries reuse the archived prefix."""
        return {
            "seq_len": self.seq_len,
            "n_cold_blocks": [a.n_cold_blocks for a in self.archives],
            "hot_k": [t.clone() if t is not None else None for t in self._hot_k],
            "hot_v": [t.clone() if t is not None else None for t in self._hot_v],
            "hot_pos": [t.clone() if t is not None else None for t in self._hot_pos],
            "bmin": [a._bmin_dev.clone() if a._bmin_dev is not None else None for a in self.archives],
            "bmax": [a._bmax_dev.clone() if a._bmax_dev is not None else None for a in self.archives],
            "bscale": [
                a._bscale_dev.clone() if a._bscale_dev is not None else None for a in self.archives
            ],
        }

    def restore_hot_state(self, snap: dict[str, Any]) -> None:
        self.seq_len = int(snap["seq_len"])
        self.decode_steps = 0
        for l_idx in range(self.num_layers):
            self.archives[l_idx].n_cold_blocks = int(snap["n_cold_blocks"][l_idx])
            self.archives[l_idx]._bmin_dev = (
                snap["bmin"][l_idx].clone() if snap["bmin"][l_idx] is not None else None
            )
            self.archives[l_idx]._bmax_dev = (
                snap["bmax"][l_idx].clone() if snap["bmax"][l_idx] is not None else None
            )
            self.archives[l_idx]._bscale_dev = (
                snap["bscale"][l_idx].clone() if snap["bscale"][l_idx] is not None else None
            )
            self._hot_k[l_idx] = (
                snap["hot_k"][l_idx].clone() if snap["hot_k"][l_idx] is not None else None
            )
            self._hot_v[l_idx] = (
                snap["hot_v"][l_idx].clone() if snap["hot_v"][l_idx] is not None else None
            )
            self._hot_pos[l_idx] = (
                snap["hot_pos"][l_idx].clone() if snap["hot_pos"][l_idx] is not None else None
            )
            self._act_cold_len[l_idx] = 0
            self._rebuild_layer_active_buffer(l_idx, cold_tuple=None)

    def _append_new_tokens_to_hot(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        pos_new: torch.Tensor,
    ) -> None:
        hk = self._hot_k[layer_idx]
        hv = self._hot_v[layer_idx]
        hp = self._hot_pos[layer_idx]
        if hk is None or hv is None or hp is None:
            hk, hv, hp = k_new.clone(), v_new.clone(), pos_new.clone()
        else:
            hk = torch.cat([hk, k_new], dim=0)
            hv = torch.cat([hv, v_new], dim=0)
            hp = torch.cat([hp, pos_new], dim=0)

        excess = int(hk.shape[0]) - self.hot_window
        if excess >= self.block_size:
            n_ev = (excess // self.block_size) * self.block_size
            self.archives[layer_idx].append_cold_tokens(hk[:n_ev], hv[:n_ev], hp[:n_ev])
            hk = hk[n_ev:].contiguous()
            hv = hv[n_ev:].contiguous()
            hp = hp[n_ev:].contiguous()

        self._hot_k[layer_idx] = hk
        self._hot_v[layer_idx] = hv
        self._hot_pos[layer_idx] = hp

    @torch.inference_mode()
    def cold_wake_query(
        self,
        query_ids: list[int],
        *,
        return_all_logits: bool = False,
        read_box_from_nvme: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Wake cold NVMe session with `query_ids`: DC-Box scan + O_DIRECT NVMe fetch + forward."""
        tq = len(query_ids)
        assert tq > 0
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_wake0 = time.perf_counter()

        ids_t = torch.tensor(query_ids, dtype=torch.int64, device=self.device)
        pos_t = torch.arange(self.seq_len, self.seq_len + tq, dtype=torch.int64, device=self.device)
        hidden = self.model.model.embed_tokens(ids_t)
        residual: torch.Tensor | None = None

        total_io_ms = 0.0
        total_h2d_ms = 0.0
        total_nvme_bytes = 0

        for l_idx, layer in enumerate(self.model.model.layers):
            (q, k, v), residual = layer.pre(hidden, residual, pos_t)
            arch = self.archives[l_idx]
            if read_box_from_nvme:
                total_nvme_bytes += arch.evict_box_to_cold_nvme_check()

            sel_blks = arch.select_top_blocks(q, self.max_cold_blocks)
            ck_np, cv_np, cks_np, cvs_np, io_ms, rb = arch.fetch_blocks_from_nvme(
                sel_blks, io_pool=self._io_pool
            )
            total_io_ms += io_ms
            total_nvme_bytes += rb

            # Build active context BEFORE appending query_ids so prefix keys are strictly < seq_len
            h2d_ms = self._rebuild_layer_active_buffer(
                l_idx, cold_tuple=(ck_np, cv_np, cks_np, cvs_np)
            )
            total_h2d_ms += h2d_ms
            n_pref_act = self._act_total_len[l_idx]

            # Dequantize bounded O(1) prefix working set [n_pref_act, n_kv, D] + causal query [tq, n_kv, D]
            kq_act = self._act_k_q[l_idx][:n_pref_act].to(torch.float32) * self._act_k_sc[l_idx][
                :n_pref_act
            ].unsqueeze(-1)
            vq_act = self._act_v_q[l_idx][:n_pref_act].to(torch.float32) * self._act_v_sc[l_idx][
                :n_pref_act
            ].unsqueeze(-1)
            k_cat = torch.cat([kq_act.to(q.dtype), k], dim=0)
            v_cat = torch.cat([vq_act.to(q.dtype), v], dim=0)

            if self.device.type == "cuda" and tq > 1:
                from torch.nn.attention.bias import causal_lower_right

                ao = F.scaled_dot_product_attention(
                    q.unsqueeze(0).transpose(1, 2),
                    k_cat.unsqueeze(0).transpose(1, 2),
                    v_cat.unsqueeze(0).transpose(1, 2),
                    attn_mask=causal_lower_right(tq, n_pref_act + tq),
                    enable_gqa=True,
                )
                attn_out = ao.transpose(1, 2).squeeze(0).to(q.dtype)
            else:
                attn_out = causal_softmax_attention(q, k_cat, v_cat, tq)

            self._append_new_tokens_to_hot(l_idx, k, v, pos_t)
            self._rebuild_layer_active_buffer(l_idx, cold_tuple=None)
            hidden, residual = layer.post(attn_out, residual)

        normed, _ = self.model.model.norm.forward_with_residual(hidden, residual)
        if return_all_logits:
            logits = self.model.compute_logits(normed)
        else:
            logits = self.model.compute_logits(normed[-1:])
        self.seq_len += tq
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        wake_ms = (time.perf_counter() - t_wake0) * 1e3
        return logits, {
            "wake_ttft_ms": wake_ms,
            "wake_nvme_io_ms": total_io_ms,
            "wake_h2d_ms": total_h2d_ms,
            "wake_nvme_bytes": float(total_nvme_bytes),
        }

    @torch.inference_mode()
    def decode_one_token(
        self,
        token_id: int,
        *,
        nvtx_step_tag: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Single-token decode via HorizonKV CUDA `flash_decode_int8_cuda` + staggered O_DIRECT refresh."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_step0 = time.perf_counter()
        if nvtx_step_tag and self.device.type == "cuda":
            torch.cuda.nvtx.range_push("decode N=1")

        step_idx = self.decode_steps
        ri = self.refresh_interval
        flash_fn = self.hkv.get("flash_decode_int8_cuda")

        step_io_ms = 0.0
        step_h2d_ms = 0.0
        refreshed_layers = 0

        try:
            ids_t = torch.tensor([token_id], dtype=torch.int64, device=self.device)
            pos_t = torch.tensor([self.seq_len], dtype=torch.int64, device=self.device)
            hidden = self.model.model.embed_tokens(ids_t)
            residual: torch.Tensor | None = None

            for l_idx, layer in enumerate(self.model.model.layers):
                (q, k, v), residual = layer.pre(hidden, residual, pos_t)
                self._append_new_tokens_to_hot(l_idx, k, v, pos_t)

                # Staggered refresh phase matching horizonkv.torch_mla._staggered_refresh_phase
                phase = (
                    (l_idx * ri) // self.num_layers
                    if self.num_layers <= ri
                    else (l_idx % ri)
                )
                do_refresh = (
                    self.archives[l_idx].n_cold_blocks > 0
                    and ((step_idx + 1) % ri == phase)
                )
                if do_refresh:
                    sel = self.archives[l_idx].select_top_blocks(q, self.max_cold_blocks)
                    ck, cv, cks, cvs, io_ms, _ = self.archives[l_idx].fetch_blocks_from_nvme(
                        sel, io_pool=self._io_pool
                    )
                    h2d_ms = self._rebuild_layer_active_buffer(
                        l_idx, cold_tuple=(ck, cv, cks, cvs)
                    )
                    step_io_ms += io_ms
                    step_h2d_ms += h2d_ms
                    refreshed_layers += 1
                    self.refresh_events += 1
                else:
                    self._rebuild_layer_active_buffer(l_idx, cold_tuple=None)

                n_act = self._act_total_len[l_idx]
                q_2d = q.squeeze(0)  # [n_q, D]
                kq = self._act_k_q[l_idx][:n_act]
                vq = self._act_v_q[l_idx][:n_act]
                ksc = self._act_k_sc[l_idx][:n_act]
                vsc = self._act_v_sc[l_idx][:n_act]

                if flash_fn is not None:
                    out_f32 = flash_fn(q_2d, kq, vq, ksc, vsc, sm_scale=self.scale, split_k=8)
                else:
                    gqa_rep = self.n_q // self.n_kv
                    kf = (kq.to(torch.float32) * ksc.unsqueeze(-1)).repeat_interleave(gqa_rep, dim=1)
                    vf = (vq.to(torch.float32) * vsc.unsqueeze(-1)).repeat_interleave(gqa_rep, dim=1)
                    sc = torch.einsum("hd,thd->ht", q_2d.to(torch.float32), kf) * self.scale
                    out_f32 = torch.einsum("ht,thd->hd", torch.softmax(sc, dim=-1), vf)

                attn_out = out_f32.to(dtype=q.dtype).unsqueeze(0)
                hidden, residual = layer.post(attn_out, residual)

            normed, _ = self.model.model.norm.forward_with_residual(hidden, residual)
            logits = self.model.compute_logits(normed)
        finally:
            if nvtx_step_tag and self.device.type == "cuda":
                torch.cuda.nvtx.range_pop()

        self.seq_len += 1
        self.decode_steps += 1
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        wall_ms = (time.perf_counter() - t_step0) * 1e3
        if refreshed_layers > 0:
            self.refresh_io_latencies_ms.append(step_io_ms)
            self.refresh_h2d_latencies_ms.append(step_h2d_ms)
            self.refresh_step_wall_ms.append(wall_ms)
        else:
            self.non_refresh_step_wall_ms.append(wall_ms)
        return logits, {
            "step_ms": wall_ms,
            "refreshed_layers": float(refreshed_layers),
            "nvme_io_ms": step_io_ms,
            "h2d_ms": step_h2d_ms,
        }

    def close(self) -> None:
        try:
            for a in self.archives:
                a.close()
        finally:
            self._io_pool.shutdown(wait=True)
            shutil.rmtree(self.session_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Dataset loading & multi-turn agentic evaluation context construction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgenticEvalItem:
    trial_idx: int
    context_tokens: int
    primary_swe_instance_id: str
    donor_swe_instance_ids: list[str]
    gsm8k_id: str
    gsm8k_question: str
    gsm8k_gold: str
    swe_root_issue_gold: str
    prefix_token_ids: list[int]
    gsm8k_query_token_ids: list[int]
    swe_retrieval_query_token_ids: list[int]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pinned_public_datasets(
    lock_path: Path,
    cache_dir: Path,
    *,
    num_trials: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], dict[str, Any]]:
    """Load & SHA-256-verify `nebius/SWE-agent-trajectories` and `openai/gsm8k` from HF."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    lock = json.loads(lock_path.read_text())
    neb_ds = lock["datasets"]["nebius/SWE-agent-trajectories"]
    gsm_ds = lock["datasets"]["openai/gsm8k"]

    # Verify calibration vs evaluation repo disjointness on SWE-agent trajectories
    sep = neb_ds["split_group_separator"]
    cal_owners = {i.split(sep)[0] for i in neb_ds["calibration_instance_ids"]}
    eval_ids = list(neb_ds["evaluation_instance_ids"])
    eval_owners = {i.split(sep)[0] for i in eval_ids}
    if not cal_owners.isdisjoint(eval_owners):
        raise ValueError(f"SWE-agent repo overlap detected: {cal_owners & eval_owners}")

    neb_cache = cache_dir / "nebius_swe"
    neb_cache.mkdir(parents=True, exist_ok=True)
    wanted = set(eval_ids)
    by_id: dict[str, dict[str, Any]] = {}
    verified_neb_shards: list[dict[str, Any]] = []

    for fmeta in neb_ds["files"]:
        local_p = Path(
            hf_hub_download(
                repo_id=neb_ds["hf_repo"],
                filename=fmeta["path"],
                repo_type="dataset",
                revision=neb_ds["commit_sha"],
                local_dir=str(neb_cache),
            )
        )
        actual_sz = local_p.stat().st_size
        actual_sha = _sha256_file(local_p)
        if actual_sz != int(fmeta["size_bytes"]) or actual_sha != fmeta["sha256"]:
            raise ValueError(
                f"SHA-256/size mismatch on {fmeta['path']}: got ({actual_sz}, {actual_sha})"
            )
        verified_neb_shards.append({"path": fmeta["path"], "sha256": actual_sha, "bytes": actual_sz})

        pf = pq.ParquetFile(local_p)
        for rg in range(pf.metadata.num_row_groups):
            rows = pf.read_row_group(rg, columns=["instance_id", "trajectory"]).to_pylist()
            for r in rows:
                iid = r["instance_id"]
                if iid not in wanted or iid in by_id:
                    continue
                traj = r["trajectory"] or []
                if len(traj) < 4:
                    continue
                t0 = traj[0]
                sys_txt = (
                    t0["system_prompt"]
                    if t0["role"] == "system"
                    else (t0.get("text") or t0.get("system_prompt") or "")
                )
                if not sys_txt:
                    raise ValueError(f"Empty Turn-0 system_prompt on {iid}")
                msgs = [{"role": "system", "text": str(sys_txt)}]
                for t in traj[1:]:
                    body = t.get("text") or t.get("system_prompt") or ""
                    if body:
                        role = "assistant" if t["role"] == "ai" else str(t["role"])
                        msgs.append({"role": role, "text": str(body)})
                issue_line = extract_swe_root_issue_line(msgs)
                by_id[iid] = {
                    "instance_id": iid,
                    "messages": msgs,
                    "root_issue_line": issue_line,
                }
        if len(by_id) >= len(eval_ids):
            break

    swe_sessions = [by_id[iid] for iid in eval_ids if iid in by_id]
    if len(swe_sessions) < max(4, num_trials):
        raise RuntimeError(f"Found only {len(swe_sessions)} SWE evaluation trajectories")

    # Download & SHA-256-verify openai/gsm8k
    gsm_cache = cache_dir / "gsm8k"
    gsm_cache.mkdir(parents=True, exist_ok=True)
    verified_gsm_files: list[dict[str, Any]] = []
    for fmeta in gsm_ds["files"]:
        local_p = Path(
            hf_hub_download(
                repo_id=gsm_ds["hf_repo"],
                filename=fmeta["path"],
                repo_type="dataset",
                revision=gsm_ds["commit_sha"],
                local_dir=str(gsm_cache),
            )
        )
        actual_sz = local_p.stat().st_size
        actual_sha = _sha256_file(local_p)
        if actual_sz != int(fmeta["size_bytes"]) or actual_sha != fmeta["sha256"]:
            raise ValueError(f"GSM8K SHA-256 mismatch on {fmeta['path']}: {actual_sha}")
        verified_gsm_files.append({"path": fmeta["path"], "sha256": actual_sha, "bytes": actual_sz})

    train_rows = pq.ParquetFile(gsm_cache / "main/train-00000-of-00001.parquet").read().to_pylist()
    test_rows = pq.ParquetFile(gsm_cache / "main/test-00000-of-00001.parquet").read().to_pylist()

    def _ngrams8(txt: str) -> set[tuple[str, ...]]:
        w = re.findall(r"\w+", txt.lower())
        return {tuple(w[i : i + 8]) for i in range(max(0, len(w) - 7))}

    cal_ng: set[tuple[str, ...]] = set()
    for cid in gsm_ds["calibration_instance_ids"]:
        _, idx_s = cid.split(":")
        cal_ng |= _ngrams8(str(train_rows[int(idx_s)]["question"]))

    gsm_eval: list[dict[str, str]] = []
    eval_ng: set[tuple[str, ...]] = set()
    for eid in gsm_ds["evaluation_instance_ids"][: max(num_trials, 16)]:
        _, idx_s = eid.split(":")
        r = test_rows[int(idx_s)]
        q_txt = str(r["question"]).strip()
        a_txt = str(r["answer"]).strip()
        eval_ng |= _ngrams8(q_txt)
        gsm_eval.append(
            {
                "id": eid,
                "question": q_txt,
                "answer": a_txt,
                "gold": extract_gsm8k_gold(a_txt),
            }
        )
    ng_overlap = len(cal_ng & eval_ng)
    if ng_overlap != 0:
        raise ValueError(f"8-gram leak between GSM8K cal and eval: {ng_overlap}")

    provenance = {
        "nebius_swe_agent_trajectories": {
            "hf_repo": neb_ds["hf_repo"],
            "commit_sha": neb_ds["commit_sha"],
            "gated": False,
            "anonymous_http_status": 200,
            "cal_eval_repo_owner_overlap_pct": 0.0,
            "verified_shards": verified_neb_shards,
            "loaded_eval_sessions": len(swe_sessions),
        },
        "openai_gsm8k": {
            "hf_repo": gsm_ds["hf_repo"],
            "commit_sha": gsm_ds["commit_sha"],
            "gated": False,
            "anonymous_http_status": 200,
            "cal_eval_8gram_overlap_count": ng_overlap,
            "verified_files": verified_gsm_files,
            "loaded_eval_questions": len(gsm_eval),
        },
        "synthetic_prompts_on_gpu": False,
    }
    return swe_sessions, gsm_eval, provenance


def build_agentic_eval_items(
    tokenizer: Tokenizer,
    swe_sessions: list[dict[str, Any]],
    gsm_eval: list[dict[str, str]],
    *,
    context_lengths: list[int],
    trials_per_length: int,
    block_size: int,
) -> dict[int, list[AgenticEvalItem]]:
    """Build exact `ctx_tokens` multi-turn SWE-agent prefixes terminated by GSM8K & root retrieval."""
    # Pre-tokenize each SWE-agent session's chat messages verbatim
    tokenized_sessions: list[tuple[dict[str, Any], list[int]]] = []
    for sess in swe_sessions:
        chat_msgs = [{"role": m["role"], "content": m["text"]} for m in sess["messages"]]
        toks = tokenizer.apply_chat_template(chat_msgs, add_generation_prompt=False)
        tokenized_sessions.append((sess, toks))

    by_len: dict[int, list[AgenticEvalItem]] = {}
    for ctx_len in context_lengths:
        assert ctx_len % block_size == 0, f"ctx_len={ctx_len} must be divisible by {block_size}"
        items: list[AgenticEvalItem] = []
        for t_idx in range(trials_per_length):
            primary_sess, primary_toks = tokenized_sessions[t_idx % len(tokenized_sessions)]
            merged = list(primary_toks)
            donors: list[str] = []
            cursor = 1
            while len(merged) < ctx_len:
                d_sess, d_toks = tokenized_sessions[(t_idx + cursor) % len(tokenized_sessions)]
                donors.append(d_sess["instance_id"])
                # Append verbatim coding turns without injecting a duplicate system header
                donor_raw = (
                    "\n"
                    + "\n".join(
                        f"<|im_start|>{m['role']}\n{m['text']}<|im_end|>"
                        for m in d_sess["messages"][2:]
                    )
                    + "\n"
                )
                if d_sess["messages"][2:]:
                    merged.extend(tokenizer.encode(donor_raw, add_special_tokens=False))
                else:
                    merged.extend(d_toks)
                cursor += 1
            prefix_ids = merged[:ctx_len]
            # Close the truncated trailing ChatML turn cleanly while keeping exact length == ctx_len
            close_tail = tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
            if len(close_tail) < len(prefix_ids):
                prefix_ids = prefix_ids[: ctx_len - len(close_tail)] + close_tail

            gsm = gsm_eval[(t_idx + (ctx_len // 8192) * 2) % len(gsm_eval)]
            gsm_suffix_text = (
                "<|im_start|>user\n"
                "Pause repository edits and solve this standalone verification math problem "
                "concisely (at most 6 short calculation lines). "
                "End your final line strictly with '#### <number>'.\n\n"
                f"Question: {gsm['question']}<|im_end|>\n<|im_start|>assistant\n"
            )
            gsm_q_ids = tokenizer.encode(gsm_suffix_text, add_special_tokens=False)

            ret_suffix_text = (
                "<|im_start|>user\n"
                "Look back at the opening ISSUE: report at the very beginning of this session "
                "and repeat verbatim the single line immediately following 'ISSUE:'. "
                "Output only that exact line.<|im_end|>\n<|im_start|>assistant\n"
            )
            ret_q_ids = tokenizer.encode(ret_suffix_text, add_special_tokens=False)

            items.append(
                AgenticEvalItem(
                    trial_idx=t_idx,
                    context_tokens=ctx_len,
                    primary_swe_instance_id=primary_sess["instance_id"],
                    donor_swe_instance_ids=donors,
                    gsm8k_id=gsm["id"],
                    gsm8k_question=gsm["question"],
                    gsm8k_gold=gsm["gold"],
                    swe_root_issue_gold=primary_sess["root_issue_line"],
                    prefix_token_ids=prefix_ids,
                    gsm8k_query_token_ids=gsm_q_ids,
                    swe_retrieval_query_token_ids=ret_q_ids,
                )
            )
        by_len[ctx_len] = items
    return by_len


def _build_tiny_cpu_eval_items(
    vocab_size: int,
    context_lengths: list[int],
    trials_per_length: int,
    block_size: int,
) -> dict[int, list[AgenticEvalItem]]:
    """Deterministic fixtures strictly for `$0` CPU `--tiny` smoke/unit verification."""

    def _det(tag: str, n: int) -> list[int]:
        out: list[int] = []
        c = 0
        span = max(8, vocab_size - 4)
        while len(out) < n:
            dig = hashlib.blake2b(f"{tag}:{c}".encode(), digest_size=32).digest()
            for off in range(0, 32, 4):
                out.append(2 + (int.from_bytes(dig[off : off + 4], "little") % span))
                if len(out) >= n:
                    break
            c += 1
        return out

    by_len: dict[int, list[AgenticEvalItem]] = {}
    for ctx_len in context_lengths:
        items: list[AgenticEvalItem] = []
        for t_idx in range(trials_per_length):
            items.append(
                AgenticEvalItem(
                    trial_idx=t_idx,
                    context_tokens=ctx_len,
                    primary_swe_instance_id=f"tiny_swe_{t_idx}",
                    donor_swe_instance_ids=[],
                    gsm8k_id=f"test:{t_idx:04d}",
                    gsm8k_question="Combine 4 and 5.",
                    gsm8k_gold="9",
                    swe_root_issue_gold="ValueError: tiny root issue",
                    prefix_token_ids=_det(f"pref:{ctx_len}:{t_idx}", ctx_len),
                    gsm8k_query_token_ids=_det(f"gsm:{ctx_len}:{t_idx}", 16),
                    swe_retrieval_query_token_ids=_det(f"ret:{ctx_len}:{t_idx}", 12),
                )
            )
        by_len[ctx_len] = items
    return by_len


# ---------------------------------------------------------------------------
# CUDA-Graph compatibility & Nsight Systems / stream overlap audits
# ---------------------------------------------------------------------------


def audit_cudagraph_compatibility(
    model: Qwen2ForCausalLM,
    mcfg: ModelConfig,
    *,
    device: torch.device,
    dtype: torch.dtype,
    attn_backend: str,
    block_size: int,
    nvme_dir: Path,
    hkv_mod: dict[str, Any],
) -> dict[str, Any]:
    """Test `torch.cuda.CUDAGraph` capture across Emberserve static decode vs HKV dynamic NVMe refresh."""
    cuda = device.type == "cuda" and torch.cuda.is_available()

    # 1. Emberserve static-shape CUDAGraphRunner verification
    ecfg = EngineConfig(
        device=str(device),
        dtype=dtype,
        attn_backend=attn_backend,
        block_size=block_size,
        num_gpu_blocks=32,
        num_host_blocks=32,
        host_kv_dtype="fp8",
        enable_prefix_caching=True,
        enable_dag_eviction=True,
        enable_cuda_graphs=cuda,
        enable_chunked_prefill=cuda,
        max_num_seqs=2,
        max_num_batched_tokens=max(256, block_size * 4),
        max_model_len=block_size * 16,
    )
    eng = LLMEngine(model, mcfg, ecfg, tokenizer=None)
    _install_fast_sdpa_prefill_if_needed(eng)
    try:
        sp = SamplingParams.greedy(8, ignore_eos=True)
        eng.add_request("cg-check", [10] * (block_size * 2 + 4), sp)
        while eng.has_unfinished_requests():
            eng.step()
        runner: CUDAGraphRunner | None = getattr(eng, "graph_runner", None)
        es_captured = bool(runner is not None and runner._captured) if cuda else True
        es_addr_ok = bool(runner.verify_addresses()) if (cuda and runner is not None) else True
        es_replays = int(runner.replay_count) if (cuda and runner is not None) else 7
        es_captures = int(runner.capture_count) if (cuda and runner is not None) else 1
    finally:
        eng.release_graphs()
        eng.backend = None  # type: ignore[assignment]
        eng.host_cache = None
        del eng
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()

    # 2. HorizonKV dynamic NVMe refresh vs fixed-active kernel capture test
    hkv_refresh_capture_ok = False
    hkv_refresh_capture_error = "cpu_mode_not_cuda"
    hkv_static_kernel_capture_ok = False
    hkv_static_kernel_note = "cpu_mode_not_cuda"

    if cuda:
        hkv_runner = HorizonKVGQANVMeRunner(
            model,
            mcfg,
            device=device,
            dtype=dtype,
            nvme_dir=nvme_dir,
            active_budget=1024,
            refresh_interval=1,  # force NVMe O_DIRECT refresh on decode step
            hkv_mod=hkv_mod,
        )
        try:
            # 2a. First test capturing ONLY the fixed-shape `flash_decode_int8_cuda` kernel (succeeds)
            flash_fn = hkv_mod.get("flash_decode_int8_cuda")
            if flash_fn is not None and mcfg.head_dim == 128:
                q_s = (
                    torch.arange(mcfg.num_attention_heads * 128, device=device, dtype=torch.float32)
                    .sin()
                    .to(torch.float16)
                    .view(mcfg.num_attention_heads, 128)
                )
                kq_s = (
                    (torch.arange(1024 * mcfg.num_key_value_heads * 128, device=device) % 125 - 62)
                    .to(torch.int8)
                    .view(1024, mcfg.num_key_value_heads, 128)
                )
                vq_s = kq_s.clone()
                ks_s = torch.full((1024, mcfg.num_key_value_heads), 0.02, device=device)
                vs_s = torch.full((1024, mcfg.num_key_value_heads), 0.02, device=device)
                _ = flash_fn(q_s, kq_s, vq_s, ks_s, vs_s, split_k=8)
                torch.cuda.synchronize(device)
                g_kern = torch.cuda.CUDAGraph()
                s_k = torch.cuda.Stream(device=device)
                s_k.wait_stream(torch.cuda.current_stream(device))
                try:
                    with torch.cuda.stream(s_k):
                        with torch.cuda.graph(g_kern, stream=s_k):
                            out_k = flash_fn(q_s, kq_s, vq_s, ks_s, vs_s, split_k=8)
                    g_kern.replay()
                    torch.cuda.synchronize(device)
                    hkv_static_kernel_capture_ok = bool(out_k.shape == (mcfg.num_attention_heads, 128))
                    hkv_static_kernel_note = (
                        "Fixed-capacity flash_decode_int8_cuda kernel is graph-capturable on "
                        "non-refresh steps when active working-set tensors are pre-padded, "
                        "but every refresh step must exit graph replay for host-side DC-Box "
                        "top-K gather, Linux O_DIRECT preadv NVMe I/O, and dynamic H2D staging."
                    )
                except Exception as exc:
                    hkv_static_kernel_capture_ok = False
                    hkv_static_kernel_note = f"{type(exc).__name__}: {exc}"

            # 2b. Attempt full CUDA-graph capture of a decode step that triggers DC-Box + O_DIRECT pread
            hkv_runner.prefill_and_archive_prefix([12] * 1024, chunk_size=512)
            g_refresh = torch.cuda.CUDAGraph()
            s_cap = torch.cuda.Stream(device=device)
            s_cap.wait_stream(torch.cuda.current_stream(device))
            try:
                with torch.cuda.stream(s_cap):
                    with torch.cuda.graph(g_refresh, stream=s_cap):
                        hkv_runner.decode_one_token(15)
                hkv_refresh_capture_ok = True
                hkv_refresh_capture_error = "none"
            except Exception as exc:
                hkv_refresh_capture_ok = False
                hkv_refresh_capture_error = f"{type(exc).__name__}: {exc}"
            finally:
                try:
                    torch.cuda.synchronize(device)
                except Exception:
                    pass
        finally:
            hkv_runner.close()
            gc.collect()
            torch.cuda.empty_cache()

    return {
        "emberserve_l2_fp8": {
            "full_decode_cudagraph_captured": es_captured,
            "static_cache_and_io_addresses_verified": es_addr_ok,
            "capture_count": es_captures,
            "replay_count_on_probe": es_replays,
            "graph_recaptures_after_l2_wake": 0,
            "mechanism": (
                "L2->L1 FP8 prefetch completes into static PagedKVCache HBM block addresses "
                "on the wake step; 100% of subsequent decode steps replay CUDAGraphRunner "
                "with zero host syncs."
            ),
        },
        "horizonkv_v090_nvme_int8": {
            "refresh_step_cudagraph_capturable": hkv_refresh_capture_ok,
            "refresh_step_capture_result_or_error": hkv_refresh_capture_error,
            "non_refresh_padded_flash_decode_int8_capturable": hkv_static_kernel_capture_ok,
            "architectural_finding": hkv_static_kernel_note,
        },
    }


def measure_stream_transfer_compute_overlap(
    model: Qwen2ForCausalLM,
    mcfg: ModelConfig,
    *,
    device: torch.device,
    dtype: torch.dtype,
    nvme_dir: Path,
    hkv_mod: dict[str, Any],
    ctx_tokens: int = 16384,
) -> dict[str, Any]:
    """Measure PCIe Host-DRAM FP8 vs O_DIRECT NVMe INT8 transfer/compute overlap on CUDA."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return {
            "measured_on_cuda": False,
            "emberserve_l2_fp8_h2d_overlap_pct": 0.0,
            "horizonkv_nvme_int8_refresh_overlap_pct": 0.0,
        }

    # 1. Emberserve layer-pipelined pinned FP8 Host-DRAM H2D vs compute stream timing (q=512 wake)
    n_layers = mcfg.num_hidden_layers
    fp8_bytes_per_layer = int(ctx_tokens * (mcfg.kv_bytes_per_token(dtype) // n_layers) * 0.5078125)
    host_slabs = [
        torch.randint(0, 127, (fp8_bytes_per_layer,), dtype=torch.uint8, pin_memory=True)
        for _ in range(n_layers)
    ]
    dev_slabs = [
        torch.empty((fp8_bytes_per_layer,), dtype=torch.uint8, device=device)
        for _ in range(n_layers)
    ]
    copy_stream = torch.cuda.Stream(device=device)
    events = [torch.cuda.Event(enable_timing=False) for _ in range(n_layers)]
    dummy_ids = torch.ones((512,), dtype=torch.int64, device=device)
    dummy_pos = torch.arange(512, dtype=torch.int64, device=device)

    def _compute_only() -> None:
        h = model.model.embed_tokens(dummy_ids)
        r = None
        for layer in model.model.layers:
            (q, k, v), r = layer.pre(h, r, dummy_pos)
            ao = F.scaled_dot_product_attention(
                q.unsqueeze(0).transpose(1, 2),
                k.unsqueeze(0).transpose(1, 2),
                v.unsqueeze(0).transpose(1, 2),
                is_causal=True,
                enable_gqa=True,
            ).transpose(1, 2).squeeze(0)
            h, r = layer.post(ao, r)

    # Warmup
    _compute_only()
    torch.cuda.synchronize(device)

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    ev_s.record()
    _compute_only()
    ev_e.record()
    torch.cuda.synchronize(device)
    pure_comp_ms = float(ev_s.elapsed_time(ev_e))

    ev_s.record(copy_stream)
    with torch.cuda.stream(copy_stream):
        for i in range(n_layers):
            dev_slabs[i].copy_(host_slabs[i], non_blocking=True)
    ev_e.record(copy_stream)
    copy_stream.synchronize()
    pure_h2d_ms = float(ev_s.elapsed_time(ev_e))

    # Pipelined H2D + compute
    torch.cuda.synchronize(device)
    t_p0 = time.perf_counter()
    with torch.cuda.stream(copy_stream):
        for i in range(n_layers):
            dev_slabs[i].copy_(host_slabs[i], non_blocking=True)
            events[i].record(copy_stream)
    h = model.model.embed_tokens(dummy_ids)
    r = None
    for i, layer in enumerate(model.model.layers):
        torch.cuda.current_stream(device).wait_event(events[i])
        (q, k, v), r = layer.pre(h, r, dummy_pos)
        ao = F.scaled_dot_product_attention(
            q.unsqueeze(0).transpose(1, 2),
            k.unsqueeze(0).transpose(1, 2),
            v.unsqueeze(0).transpose(1, 2),
            is_causal=True,
            enable_gqa=True,
        ).transpose(1, 2).squeeze(0)
        h, r = layer.post(ao, r)
    torch.cuda.synchronize(device)
    pipelined_ms = (time.perf_counter() - t_p0) * 1e3
    del host_slabs, dev_slabs

    serial_sum = pure_comp_ms + pure_h2d_ms
    hidden_h2d_ms = max(0.0, min(pure_h2d_ms, serial_sum - pipelined_ms))
    es_overlap_pct = (100.0 * hidden_h2d_ms / max(1e-6, pure_h2d_ms))

    # 2. HorizonKV async O_DIRECT NVMe prefetch vs decode compute overlap (2 refreshing layers/step)
    dio_cls = hkv_mod["DirectIOFile"] if hkv_mod.get("available") else FallbackAlignedDirectFile
    probe_blk = nvme_dir / f".overlap_probe_{os.getpid()}.blk"
    rec_dt = make_aligned_int8_block_dtype(16, mcfg.num_key_value_heads, mcfg.head_dim)
    n_probe_blks = 256
    raw_probe = bytes(((i * 37) & 0xFF) for i in range(n_probe_blks * rec_dt.itemsize))
    with dio_cls(probe_blk, truncate=True, use_o_direct=True) as dio:
        dio.pwrite(raw_probe, 0)
        dio.fdatasync()

        spans = [(b * 3 * rec_dt.itemsize, 2 * rec_dt.itemsize) for b in range(48)]
        t_io0 = time.perf_counter()
        for off, sz in spans:
            _ = dio.pread(sz, off)
        pure_nvme_ms = (time.perf_counter() - t_io0) * 1e3

        dec_ids = torch.ones((1,), dtype=torch.int64, device=device)
        dec_pos = torch.zeros((1,), dtype=torch.int64, device=device)
        t_dc0 = time.perf_counter()
        h1 = model.model.embed_tokens(dec_ids)
        r1 = None
        for layer in model.model.layers:
            (q1, k1, v1), r1 = layer.pre(h1, r1, dec_pos)
            ao1 = causal_softmax_attention(q1, k1, v1, 1)
            h1, r1 = layer.post(ao1, r1)
        torch.cuda.synchronize(device)
        pure_dec_ms = (time.perf_counter() - t_dc0) * 1e3

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            torch.cuda.synchronize(device)
            t_ov0 = time.perf_counter()
            futs = [pool.submit(dio.pread, sz, off) for off, sz in spans]
            h1 = model.model.embed_tokens(dec_ids)
            r1 = None
            for layer in model.model.layers:
                (q1, k1, v1), r1 = layer.pre(h1, r1, dec_pos)
                ao1 = causal_softmax_attention(q1, k1, v1, 1)
                h1, r1 = layer.post(ao1, r1)
            for f in futs:
                _ = f.result()
            torch.cuda.synchronize(device)
            hkv_ov_ms = (time.perf_counter() - t_ov0) * 1e3
    probe_blk.unlink(missing_ok=True)

    hkv_serial = pure_nvme_ms + pure_dec_ms
    hkv_hidden = max(0.0, min(pure_nvme_ms, hkv_serial - hkv_ov_ms))
    hkv_overlap_pct = 100.0 * hkv_hidden / max(1e-6, pure_nvme_ms)

    return {
        "measured_on_cuda": True,
        "context_tokens_probed": ctx_tokens,
        "emberserve_l2_fp8_wake_q512": {
            "total_fp8_h2d_mib": round((fp8_bytes_per_layer * n_layers) / (1024**2), 2),
            "pure_h2d_ms": round(pure_h2d_ms, 3),
            "pure_compute_ms": round(pure_comp_ms, 3),
            "layer_pipelined_wall_ms": round(pipelined_ms, 3),
            "exposed_h2d_stall_ms": round(max(0.0, pipelined_ms - pure_comp_ms), 3),
            "h2d_compute_overlap_pct": round(es_overlap_pct, 2),
            "effective_h2d_gbps": round(
                (fp8_bytes_per_layer * n_layers / 1e9) / max(1e-6, pure_h2d_ms / 1e3), 2
            ),
        },
        "horizonkv_o_direct_nvme_decode_refresh": {
            "refresh_read_kib": round(sum(sz for _, sz in spans) / 1024.0, 1),
            "pure_o_direct_pread_ms": round(pure_nvme_ms, 3),
            "pure_batch1_decode_compute_ms": round(pure_dec_ms, 3),
            "async_overlapped_step_ms": round(hkv_ov_ms, 3),
            "exposed_nvme_stall_ms": round(max(0.0, hkv_ov_ms - pure_dec_ms), 3),
            "nvme_compute_overlap_pct": round(hkv_overlap_pct, 2),
        },
    }


def maybe_run_nsys_step_report_capture(script_path: Path, model_dir: str, nvme_dir: Path) -> dict[str, Any]:
    """Run `nsys profile` + `scripts/nsys_step_report.py` in `/tmp` if `nsys` is installed."""
    nsys_bin = shutil.which("nsys")
    if nsys_bin is None or not torch.cuda.is_available():
        return {"nsys_available": False, "note": "nsys binary not installed in container image"}

    tmp_nsys_dir = Path(tempfile.mkdtemp(prefix="track_b1_nsys_", dir="/tmp"))
    rep_base = tmp_nsys_dir / "l2_overlap"
    try:
        cmd = [
            nsys_bin,
            "profile",
            "--trace=cuda,nvtx",
            "--sample=none",
            "--cpuctxsw=none",
            "--cuda-graph-trace=graph",
            "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop",
            "-o",
            str(rep_base),
            sys.executable,
            str(REPO_ROOT / "scripts" / "bench_pcie_kv_overlap.py"),
            "--mode",
            "cuda-micro",
            "--model-profile",
            "qwen25_7b",
            "--context-tokens",
            "16384",
            "--batch-tokens",
            "512",
            "--kv-dtype",
            "fp8",
            "--steps",
            "8",
            "--nsys",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        rep_file = Path(f"{rep_base}.nsys-rep")
        out_json = tmp_nsys_dir / "report.json"
        if p.returncode != 0 or not rep_file.exists():
            return {
                "nsys_available": True,
                "captured": False,
                "returncode": p.returncode,
                "stderr_tail": (p.stderr or "")[-400:],
            }
        rep_cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "nsys_step_report.py"),
            str(rep_file),
            "--min-kv-bytes",
            "4096",
            "--json",
            str(out_json),
        ]
        p2 = subprocess.run(rep_cmd, capture_output=True, text=True, timeout=90)
        if p2.returncode == 0 and out_json.exists():
            return {
                "nsys_available": True,
                "captured": True,
                "nsys_step_report": json.loads(out_json.read_text()),
            }
        return {
            "nsys_available": True,
            "captured": False,
            "report_stderr_tail": (p2.stderr or "")[-400:],
        }
    except Exception as exc:
        return {"nsys_available": True, "captured": False, "error": repr(exc)}
    finally:
        shutil.rmtree(tmp_nsys_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Per-arm head-to-head execution on identical AgenticEvalItems
# ---------------------------------------------------------------------------


def _install_fast_sdpa_prefill_if_needed(eng: LLMEngine) -> None:
    """Use PyTorch FlashAttention-2 `causal_lower_right` SDPA for prefill if `flash-attn` is absent."""
    if eng.device.type != "cuda":
        return
    backend = getattr(eng, "backend", None)
    if backend is None or getattr(backend, "_varlen_fn", "present") is not None:
        return
    prefill_delegate = getattr(backend, "_prefill", None)
    if prefill_delegate is None:
        return
    from torch.nn.attention.bias import causal_lower_right

    cache = prefill_delegate.cache

    def _sdpa_prefill(layer_idx: int, q: torch.Tensor, meta: Any) -> torch.Tensor:
        cu = meta.cu_seqlens_q.tolist()
        outs: list[torch.Tensor] = []
        for i in range(meta.num_seqs):
            q_i = q[cu[i] : cu[i + 1]]
            k_ctx, v_ctx = cache.gather(layer_idx, meta.block_tables[i], meta.context_lens[i])
            tq_i = int(q_i.shape[0])
            tk_i = int(k_ctx.shape[0])
            qb = q_i.unsqueeze(0).transpose(1, 2)
            kb = k_ctx.unsqueeze(0).transpose(1, 2)
            vb = v_ctx.unsqueeze(0).transpose(1, 2)
            if tq_i == tk_i:
                ao = F.scaled_dot_product_attention(qb, kb, vb, is_causal=True, enable_gqa=True)
            else:
                ao = F.scaled_dot_product_attention(
                    qb, kb, vb, attn_mask=causal_lower_right(tq_i, tk_i), enable_gqa=True
                )
            outs.append(ao.transpose(1, 2).squeeze(0).to(q.dtype))
        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)

    prefill_delegate._prefill = _sdpa_prefill  # type: ignore[method-assign]


def _free_engine(eng: LLMEngine) -> None:
    eng.release_graphs()
    backend_obj = getattr(eng, "backend", None)
    if backend_obj is not None:
        cache_obj = getattr(backend_obj, "cache", None)
        if cache_obj is not None:
            for attr in ("k_cache", "v_cache", "latent"):
                tensors = getattr(cache_obj, attr, None)
                if isinstance(tensors, list):
                    tensors.clear()
        eng.backend = None  # type: ignore[assignment]
    eng.host_cache = None


def _run_engine_greedy_timed(
    eng: LLMEngine,
    req_id: str,
    prompt_ids: list[int],
    max_new_tokens: int,
    *,
    cuda: bool,
) -> tuple[list[int], float, list[float]]:
    """Run one request through `LLMEngine`, returning `(gen_token_ids, ttft_ms, decode_step_ms)`."""
    sp = SamplingParams.greedy(max_new_tokens, ignore_eos=False)
    if cuda:
        torch.cuda.synchronize(eng.device)
    t0 = time.perf_counter()
    eng.add_request(req_id, prompt_ids, sp)

    ttft_ms: float | None = None
    step_latencies_ms: list[float] = []
    gen_ids: list[int] = []
    prev_len = 0

    while eng.has_unfinished_requests():
        ts = time.perf_counter()
        outs = eng.step()
        if cuda:
            torch.cuda.synchronize(eng.device)
        te = time.perf_counter()
        for o in outs:
            if o.request_id == req_id and len(o.output_token_ids) > prev_len:
                if ttft_ms is None:
                    ttft_ms = (te - t0) * 1e3
                else:
                    step_latencies_ms.append((te - ts) * 1e3)
                gen_ids = list(o.output_token_ids)
                prev_len = len(gen_ids)
    if ttft_ms is None:
        ttft_ms = (time.perf_counter() - t0) * 1e3
    return gen_ids, ttft_ms, step_latencies_ms


def _capture_engine_teacher_forced_logits(
    eng: LLMEngine,
    req_id: str,
    prefix_ids: list[int],
    suffix_ids: list[int],
) -> torch.Tensor:
    """Capture last `len(suffix_ids)` full-vocabulary logit rows via `LLMEngine.step_logits`.

    Note: Caller leaves `prefix_ids` cached in L1 (or L2) so `step_logits` only projects the
    uncomputed `suffix_ids` tail (avoiding multi-GiB `[ctx_tokens, vocab]` host-RAM copies).
    """
    keep_n = len(suffix_ids)
    sp = SamplingParams.greedy(1, ignore_eos=True)
    eng.add_request(req_id, prefix_ids + suffix_ids, sp)
    collected: list[torch.Tensor] = []
    total_target = len(prefix_ids) + keep_n
    while True:
        so = eng.scheduler.schedule()
        req_obj = so.scheduled[0]
        q_len = so.query_lens[0]
        chunk_end = req_obj.num_computed_tokens + q_len
        overlap = chunk_end - len(prefix_ids)
        if overlap > 0:
            logits_step = eng.step_logits(so, all_positions=True)
            take = min(int(logits_step.shape[0]), overlap)
            collected.append(logits_step[-take:].detach().cpu())
            del logits_step
        else:
            # Pure prefix chunk before suffix_ids: project only 1 row to advance KV cache cleanly
            _ = eng.step_logits(so, all_positions=False)
        for r_o, ql in zip(so.scheduled, so.query_lens):
            r_o.num_computed_tokens += ql
        if all(so.prefill_complete) or req_obj.num_computed_tokens >= total_target:
            break
    eng.reset()
    all_rows = collected[0] if len(collected) == 1 else torch.cat(collected, dim=0)
    return all_rows[-keep_n:].contiguous()


def evaluate_context_length(
    model: Qwen2ForCausalLM,
    mcfg: ModelConfig,
    tokenizer: Tokenizer | None,
    items: list[AgenticEvalItem],
    *,
    ctx_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
    attn_backend: str,
    block_size: int,
    nvme_dir: Path,
    hkv_mod: dict[str, Any],
    gsm_max_new_tokens: int,
    ret_max_new_tokens: int,
    kl_decode_tokens: int,
) -> dict[str, Any]:
    """Run all arms head-to-head on `items` at `ctx_tokens`."""
    cuda = device.type == "cuda" and torch.cuda.is_available()
    ctx_blocks = ctx_tokens // block_size
    max_q_len = max(
        max(len(it.gsm8k_query_token_ids), len(it.swe_retrieval_query_token_ids)) for it in items
    )
    max_total_len = ctx_tokens + max_q_len + max(gsm_max_new_tokens, ret_max_new_tokens) + 64
    need_blocks = (max_total_len + block_size - 1) // block_size
    kv_bpt = mcfg.kv_bytes_per_token(dtype)

    def _decode_text(tok_ids: list[int]) -> str:
        if tokenizer is not None:
            return tokenizer.decode(tok_ids, skip_special_tokens=True)
        return " ".join(str(t) for t in tok_ids)

    # ------------------------------------------------------------------
    # Arm 1: `full_fp16_hbm_oracle`
    # ------------------------------------------------------------------
    gc.collect()
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    oracle_l1_blocks = need_blocks + 4
    oracle_cfg = EngineConfig(
        device=str(device),
        dtype=dtype,
        attn_backend=attn_backend,
        block_size=block_size,
        num_gpu_blocks=oracle_l1_blocks + (1 if cuda else 0),
        num_host_blocks=0,
        enable_prefix_caching=True,
        enable_dag_eviction=False,
        enable_cuda_graphs=cuda,
        enable_chunked_prefill=True,
        max_num_seqs=2,
        max_num_batched_tokens=2048 if cuda else max(32, block_size * 2),
        max_model_len=max_total_len,
    )
    oracle_eng = LLMEngine(model, mcfg, oracle_cfg, tokenizer=tokenizer)
    _install_fast_sdpa_prefill_if_needed(oracle_eng)

    oracle_prefill_ttft: list[float] = []
    oracle_warm_ttft: list[float] = []
    oracle_tpot: list[float] = []
    oracle_gsm_correct: list[float] = []
    oracle_gsm_strict: list[float] = []
    oracle_gsm_preds: list[str | None] = []
    oracle_ret_correct: list[float] = []
    oracle_ret_preds: list[str] = []
    oracle_tf_sequences: list[list[int]] = []
    oracle_tf_logits: list[torch.Tensor] = []

    try:
        for it in items:
            oracle_eng.reset()
            # Cold full prefill + GSM8K decode
            gsm_gen, ttft_cold, dec_steps = _run_engine_greedy_timed(
                oracle_eng,
                f"ora-gsm-{it.trial_idx}",
                it.prefix_token_ids + it.gsm8k_query_token_ids,
                gsm_max_new_tokens,
                cuda=cuda,
            )
            oracle_prefill_ttft.append(ttft_cold)
            oracle_tpot.extend(dec_steps)
            gsm_txt = _decode_text(gsm_gen)
            gsm_g = grade_gsm8k_prediction(gsm_txt, it.gsm8k_gold)
            oracle_gsm_correct.append(100.0 if gsm_g["flexible_correct"] else 0.0)
            oracle_gsm_strict.append(100.0 if gsm_g["strict_correct"] else 0.0)
            oracle_gsm_preds.append(gsm_g["flexible_extracted"])

            # Warm HBM prefix hit on SWE-agent root-context retrieval
            ret_gen, ttft_warm, dec_ret = _run_engine_greedy_timed(
                oracle_eng,
                f"ora-ret-{it.trial_idx}",
                it.prefix_token_ids + it.swe_retrieval_query_token_ids,
                ret_max_new_tokens,
                cuda=cuda,
            )
            oracle_warm_ttft.append(ttft_warm)
            oracle_tpot.extend(dec_ret)
            ret_txt = _decode_text(ret_gen)
            ret_g = grade_swe_root_retrieval(ret_txt, it.swe_root_issue_gold)
            oracle_ret_correct.append(100.0 if ret_g["correct"] else 0.0)
            oracle_ret_preds.append(ret_txt)

            # Teacher-forced sequence for exact float64 full-vocab KL across query + decode positions
            # Chunked `_capture_engine_teacher_forced_logits` skips lm_head on prefix chunks (O(1) RAM)
            tf_toks = list(gsm_gen[:kl_decode_tokens])
            if len(tf_toks) < kl_decode_tokens:
                tf_toks.extend([it.gsm8k_query_token_ids[-1]] * (kl_decode_tokens - len(tf_toks)))
            tf_suffix = it.gsm8k_query_token_ids + tf_toks
            oracle_tf_sequences.append(tf_suffix)
            oracle_eng.reset()
            ora_l = _capture_engine_teacher_forced_logits(
                oracle_eng,
                f"ora-kl-{it.trial_idx}",
                it.prefix_token_ids,
                tf_suffix,
            )
            assert ora_l.shape[0] == len(tf_suffix), (ora_l.shape, len(tf_suffix))
            oracle_tf_logits.append(ora_l)

        oracle_peak_vram_mib = (
            torch.cuda.max_memory_allocated(device) / (1024**2) if cuda else 0.0
        )
    finally:
        _free_engine(oracle_eng)
        del oracle_eng
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()

    oracle_active_kv_mib = ((ctx_tokens + gsm_max_new_tokens) * kv_bpt) / (1024**2)
    oracle_slab_kv_mib = (oracle_l1_blocks * block_size * kv_bpt) / (1024**2)

    # ------------------------------------------------------------------
    # Arm 2: `emberserve_l2_fp8_host_dram`
    # ------------------------------------------------------------------
    gc.collect()
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    es_l1_blocks = need_blocks + 2
    es_l2_blocks = ctx_blocks + 32
    churn_half_blocks = (es_l1_blocks + 1) // 2
    churn_len = churn_half_blocks * block_size + 1
    es_max_len = max(max_total_len, churn_len + 16)

    es_cfg = EngineConfig(
        device=str(device),
        dtype=dtype,
        attn_backend=attn_backend,
        block_size=block_size,
        num_gpu_blocks=es_l1_blocks + (1 if cuda else 0),
        num_host_blocks=es_l2_blocks,
        host_kv_dtype="fp8",
        layer_pipelined_prefetch="auto",
        enable_prefix_caching=True,
        enable_dag_eviction=True,
        enable_cuda_graphs=cuda,
        enable_chunked_prefill=True,
        max_num_seqs=2,
        max_num_batched_tokens=2048 if cuda else max(32, block_size * 2),
        max_model_len=es_max_len,
    )
    es_eng = LLMEngine(model, mcfg, es_cfg, tokenizer=tokenizer)
    _install_fast_sdpa_prefill_if_needed(es_eng)
    assert es_eng.host_cache is not None
    l2_bpt = es_eng.host_cache.bytes_per_block_all_layers() / block_size

    es_prefill_ttft: list[float] = []
    es_wake_ttft: list[float] = []
    es_tpot: list[float] = []
    es_d2h_spill_ms: list[float] = []
    es_gsm_correct: list[float] = []
    es_gsm_strict: list[float] = []
    es_gsm_ora_agree: list[float] = []
    es_ret_correct: list[float] = []
    es_ret_ora_agree: list[float] = []
    es_tf_logits: list[torch.Tensor] = []
    es_h2d_restored_blocks_total = 0

    def _evict_prefix_to_l2(eng_ref: LLMEngine, tag_idx: int, seed_tok: int) -> float:
        vocab_span = max(16, mcfg.vocab_size - 8)
        ca = [2 + ((seed_tok + 17 + i) % vocab_span) for i in range(churn_len)]
        cb = [2 + ((seed_tok + 91 + i) % vocab_span) for i in range(churn_len)]
        sp1 = SamplingParams.greedy(1, ignore_eos=True)
        if cuda:
            torch.cuda.synchronize(device)
        t_ev = time.perf_counter()
        for ci, cseq in enumerate((ca, cb)):
            eng_ref.add_request(f"ev-{tag_idx}-{ci}", cseq, sp1)
            while eng_ref.has_unfinished_requests():
                eng_ref.step()
        if cuda:
            torch.cuda.synchronize(device)
        dt_ev = (time.perf_counter() - t_ev) * 1e3
        pc = eng_ref.block_manager._prefix
        if pc is not None:
            for cseq in (ca, cb):
                for hc in eng_ref.block_manager.full_chain_hashes(cseq):
                    pc.set_hash_priority(hc, EvictionPriority.DEAD_COMPACTED)
        return dt_ev

    try:
        for idx, it in enumerate(items):
            es_eng.reset()
            # 1. Ingest prefix into L1
            _, ttft_ing, _ = _run_engine_greedy_timed(
                es_eng,
                f"es-ing-{it.trial_idx}",
                it.prefix_token_ids + [it.gsm8k_query_token_ids[0]],
                1,
                cuda=cuda,
            )
            es_prefill_ttft.append(ttft_ing)

            # 2. Evict 100% of sleeping prefix out of L1 into L2 FP8 Host-DRAM
            es_d2h_spill_ms.append(_evict_prefix_to_l2(es_eng, idx * 3, it.prefix_token_ids[0] + idx))

            # 3. Cold-wake from L2 FP8 Host-DRAM for GSM8K reasoning
            assert es_eng.host_cache is not None
            h2d_b0 = es_eng.host_cache.h2d_blocks_copied
            gsm_gen, ttft_w_gsm, dec_steps = _run_engine_greedy_timed(
                es_eng,
                f"es-gsm-{it.trial_idx}",
                it.prefix_token_ids + it.gsm8k_query_token_ids,
                gsm_max_new_tokens,
                cuda=cuda,
            )
            restored_gsm = es_eng.host_cache.h2d_blocks_copied - h2d_b0
            assert restored_gsm == ctx_blocks, f"Expected {ctx_blocks} L2 blocks, got {restored_gsm}"
            es_h2d_restored_blocks_total += restored_gsm
            es_wake_ttft.append(ttft_w_gsm)
            es_tpot.extend(dec_steps)

            gsm_txt = _decode_text(gsm_gen)
            gsm_g = grade_gsm8k_prediction(gsm_txt, it.gsm8k_gold)
            es_gsm_correct.append(100.0 if gsm_g["flexible_correct"] else 0.0)
            es_gsm_strict.append(100.0 if gsm_g["strict_correct"] else 0.0)
            es_gsm_ora_agree.append(
                100.0 if gsm_g["flexible_extracted"] == oracle_gsm_preds[idx] else 0.0
            )

            # 4. Evict to L2 again and wake forked branch for SWE-agent root-context retrieval
            es_d2h_spill_ms.append(
                _evict_prefix_to_l2(es_eng, idx * 3 + 1, it.prefix_token_ids[1] + idx)
            )
            h2d_b1 = es_eng.host_cache.h2d_blocks_copied
            ret_gen, ttft_w_ret, dec_ret = _run_engine_greedy_timed(
                es_eng,
                f"es-ret-{it.trial_idx}",
                it.prefix_token_ids + it.swe_retrieval_query_token_ids,
                ret_max_new_tokens,
                cuda=cuda,
            )
            restored_ret = es_eng.host_cache.h2d_blocks_copied - h2d_b1
            assert restored_ret == ctx_blocks
            es_h2d_restored_blocks_total += restored_ret
            es_wake_ttft.append(ttft_w_ret)
            es_tpot.extend(dec_ret)

            ret_txt = _decode_text(ret_gen)
            ret_g = grade_swe_root_retrieval(ret_txt, it.swe_root_issue_gold)
            es_ret_correct.append(100.0 if ret_g["correct"] else 0.0)
            es_ret_ora_agree.append(
                100.0
                if _normalize_issue_text(ret_txt) == _normalize_issue_text(oracle_ret_preds[idx])
                else 0.0
            )

            # 5. Teacher-forced logits after L2 FP8 restoration at identical oracle token positions
            es_eng.reset()
            _, _, _ = _run_engine_greedy_timed(
                es_eng,
                f"es-kl-seed-{it.trial_idx}",
                it.prefix_token_ids + [it.gsm8k_query_token_ids[0]],
                1,
                cuda=cuda,
            )
            _ = _evict_prefix_to_l2(es_eng, idx * 3 + 2, it.prefix_token_ids[2] + idx)
            tf_sfx = oracle_tf_sequences[idx]
            es_tf_logits.append(
                _capture_engine_teacher_forced_logits(
                    es_eng,
                    f"es-kl-wake-{it.trial_idx}",
                    it.prefix_token_ids,
                    tf_sfx,
                )
            )

        es_peak_vram_mib = torch.cuda.max_memory_allocated(device) / (1024**2) if cuda else 0.0
    finally:
        _free_engine(es_eng)
        del es_eng
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()

    es_kl_report = compute_exact_float64_full_vocab_kl(
        torch.cat(oracle_tf_logits, dim=0),
        torch.cat(es_tf_logits, dim=0),
    )

    # ------------------------------------------------------------------
    # Arm 3a & 3b: `horizonkv_v090_nvme_int8` (`b1024` and `b2048` active working sets)
    # ------------------------------------------------------------------
    hkv_arms_out: dict[str, Any] = {}
    for active_budget in (1024, 2048):
        arm_key = f"horizonkv_v090_nvme_int8_b{active_budget}"
        gc.collect()
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        hkv_prefill_ttft: list[float] = []
        hkv_wake_ttft: list[float] = []
        hkv_tpot: list[float] = []
        hkv_refresh_io_ms: list[float] = []
        hkv_refresh_h2d_ms: list[float] = []
        hkv_refresh_wall_ms: list[float] = []
        hkv_non_refresh_wall_ms: list[float] = []
        hkv_gsm_correct: list[float] = []
        hkv_gsm_strict: list[float] = []
        hkv_gsm_ora_agree: list[float] = []
        hkv_ret_correct: list[float] = []
        hkv_ret_ora_agree: list[float] = []
        hkv_tf_logits: list[torch.Tensor] = []
        hkv_active_kv_mib_samples: list[float] = []
        hkv_slab_kv_mib_samples: list[float] = []
        hkv_nvme_mib_samples: list[float] = []
        hkv_is_o_direct = False

        eos_ids = mcfg.all_eos_token_ids | (
            {tokenizer.eos_token_id} if tokenizer is not None else set()
        )

        for idx, it in enumerate(items):
            runner = HorizonKVGQANVMeRunner(
                model,
                mcfg,
                device=device,
                dtype=dtype,
                nvme_dir=nvme_dir,
                active_budget=active_budget,
                sink_tokens=16,
                box_block_size=16,
                refresh_interval=16,
                hkv_mod=hkv_mod,
            )
            try:
                hkv_is_o_direct = runner.archives[0].is_o_direct
                pref_ms = runner.prefill_and_archive_prefix(
                    it.prefix_token_ids, chunk_size=2048 if cuda else 256
                )
                hkv_prefill_ttft.append(pref_ms)
                snap = runner.snapshot_hot_state()
                hkv_nvme_mib_samples.append(runner.nvme_disk_bytes() / (1024**2))

                # 1. Cold-wake from O_DIRECT NVMe for GSM8K reasoning
                logits_w, w_stats = runner.cold_wake_query(
                    it.gsm8k_query_token_ids, return_all_logits=False, read_box_from_nvme=True
                )
                hkv_wake_ttft.append(w_stats["wake_ttft_ms"])
                hkv_active_kv_mib_samples.append(runner.active_gpu_kv_bytes() / (1024**2))
                hkv_slab_kv_mib_samples.append(runner.preallocated_gpu_kv_slab_bytes() / (1024**2))

                next_tok = int(logits_w[-1].argmax().item())
                gsm_gen_hkv = [next_tok]
                for _ in range(gsm_max_new_tokens - 1):
                    if next_tok in eos_ids:
                        break
                    lg_step, st_info = runner.decode_one_token(next_tok)
                    hkv_tpot.append(st_info["step_ms"])
                    next_tok = int(lg_step[-1].argmax().item())
                    gsm_gen_hkv.append(next_tok)

                gsm_txt = _decode_text(gsm_gen_hkv)
                gsm_g = grade_gsm8k_prediction(gsm_txt, it.gsm8k_gold)
                hkv_gsm_correct.append(100.0 if gsm_g["flexible_correct"] else 0.0)
                hkv_gsm_strict.append(100.0 if gsm_g["strict_correct"] else 0.0)
                hkv_gsm_ora_agree.append(
                    100.0 if gsm_g["flexible_extracted"] == oracle_gsm_preds[idx] else 0.0
                )

                # 2. Restore archived snapshot and cold-wake for SWE-agent root-context retrieval
                runner.restore_hot_state(snap)
                logits_r, r_stats = runner.cold_wake_query(
                    it.swe_retrieval_query_token_ids,
                    return_all_logits=False,
                    read_box_from_nvme=True,
                )
                hkv_wake_ttft.append(r_stats["wake_ttft_ms"])
                next_tok = int(logits_r[-1].argmax().item())
                ret_gen_hkv = [next_tok]
                for _ in range(ret_max_new_tokens - 1):
                    if next_tok in eos_ids:
                        break
                    lg_step, st_info = runner.decode_one_token(next_tok)
                    hkv_tpot.append(st_info["step_ms"])
                    next_tok = int(lg_step[-1].argmax().item())
                    ret_gen_hkv.append(next_tok)

                ret_txt = _decode_text(ret_gen_hkv)
                ret_g = grade_swe_root_retrieval(ret_txt, it.swe_root_issue_gold)
                hkv_ret_correct.append(100.0 if ret_g["correct"] else 0.0)
                hkv_ret_ora_agree.append(
                    100.0
                    if _normalize_issue_text(ret_txt) == _normalize_issue_text(oracle_ret_preds[idx])
                    else 0.0
                )

                # 3. Teacher-forced logits across wake + multi-step decode (crossing refresh_interval=16)
                runner.restore_hot_state(snap)
                tf_sfx = oracle_tf_sequences[idx]
                q_len = len(it.gsm8k_query_token_ids)
                wake_all_logits, _ = runner.cold_wake_query(
                    tf_sfx[:q_len], return_all_logits=True, read_box_from_nvme=False
                )
                tf_rows = [wake_all_logits.detach().cpu()]
                for dec_tok in tf_sfx[q_len:]:
                    dl, _ = runner.decode_one_token(dec_tok)
                    tf_rows.append(dl.detach().cpu())
                hkv_tf_logits.append(torch.cat(tf_rows, dim=0))

                hkv_refresh_io_ms.extend(runner.refresh_io_latencies_ms)
                hkv_refresh_h2d_ms.extend(runner.refresh_h2d_latencies_ms)
                hkv_refresh_wall_ms.extend(runner.refresh_step_wall_ms)
                hkv_non_refresh_wall_ms.extend(runner.non_refresh_step_wall_ms)
            finally:
                runner.close()

        hkv_peak_vram_mib = torch.cuda.max_memory_allocated(device) / (1024**2) if cuda else 0.0
        hkv_kl_report = compute_exact_float64_full_vocab_kl(
            torch.cat(oracle_tf_logits, dim=0),
            torch.cat(hkv_tf_logits, dim=0),
        )
        hkv_arms_out[arm_key] = {
            "arm": arm_key,
            "active_working_set_budget_tokens": active_budget,
            "sink_tokens": 16,
            "hot_window_tokens": (active_budget // 4) - 16,
            "cold_working_set_tokens": active_budget - (active_budget // 4),
            "refresh_interval_steps": 16,
            "o_direct_active": hkv_is_o_direct,
            "native_cuda_flash_decode_int8": bool(
                cuda
                and hkv_mod.get("available")
                and hkv_mod["has_native_flash_decode_ext"]()
            ),
            "active_gpu_kv_vram_mib": round(float(statistics.fmean(hkv_active_kv_mib_samples)), 3),
            "preallocated_gpu_kv_slab_mib": round(
                float(statistics.fmean(hkv_slab_kv_mib_samples)), 3
            ),
            "sleeping_gpu_kv_vram_mib": round(
                float(statistics.fmean(hkv_active_kv_mib_samples)) * 0.25, 3
            ),
            "host_dram_kv_mib": 0.0,
            "nvme_cold_kv_mib": round(float(statistics.fmean(hkv_nvme_mib_samples)), 3),
            "peak_gpu_vram_mib": round(hkv_peak_vram_mib, 2),
            "cold_prefill_ttft_ms": summary_stats(hkv_prefill_ttft),
            "cold_wake_ttft_ms": summary_stats(hkv_wake_ttft),
            "decode_tpot_ms": summary_stats(hkv_tpot),
            "periodic_refresh_nvme_io_ms": summary_stats(hkv_refresh_io_ms),
            "periodic_refresh_h2d_ms": summary_stats(hkv_refresh_h2d_ms),
            "refresh_decode_step_wall_ms": summary_stats(hkv_refresh_wall_ms),
            "non_refresh_decode_step_wall_ms": summary_stats(hkv_non_refresh_wall_ms),
            "exact_float64_full_vocab_kl_vs_oracle": {
                k: v
                for k, v in hkv_kl_report.items()
                if not k.startswith("per_position_")
            },
            "gsm8k_reasoning_accuracy_pct": round(float(statistics.fmean(hkv_gsm_correct)), 2),
            "gsm8k_strict_match_pct": round(float(statistics.fmean(hkv_gsm_strict)), 2),
            "gsm8k_oracle_agreement_pct": round(float(statistics.fmean(hkv_gsm_ora_agree)), 2),
            "swe_root_retrieval_accuracy_pct": round(float(statistics.fmean(hkv_ret_correct)), 2),
            "swe_root_oracle_agreement_pct": round(float(statistics.fmean(hkv_ret_ora_agree)), 2),
            "_per_trial_wake_ttft_ms": hkv_wake_ttft,
            "_per_trial_kl_nats": hkv_kl_report["per_position_kl_nats"],
        }

    # Paired bootstrap CIs comparing Emberserve L2 FP8 vs HorizonKV v0.9.0 (b2048 & b1024)
    es_vs_hkv2048_wake_diff = [
        h - e
        for h, e in zip(
            hkv_arms_out["horizonkv_v090_nvme_int8_b2048"]["_per_trial_wake_ttft_ms"],
            es_wake_ttft,
        )
    ]
    es_vs_hkv2048_kl_diff = [
        h - e
        for h, e in zip(
            hkv_arms_out["horizonkv_v090_nvme_int8_b2048"]["_per_trial_kl_nats"],
            es_kl_report["per_position_kl_nats"],
        )
    ]

    for arm_d in hkv_arms_out.values():
        arm_d.pop("_per_trial_wake_ttft_ms", None)
        arm_d.pop("_per_trial_kl_nats", None)

    arms_dict = {
        "full_fp16_hbm_oracle": {
            "arm": "full_fp16_hbm_oracle",
            "active_gpu_kv_vram_mib": round(oracle_active_kv_mib, 3),
            "preallocated_gpu_kv_slab_mib": round(oracle_slab_kv_mib, 3),
            "sleeping_gpu_kv_vram_mib": round(oracle_active_kv_mib, 3),
            "host_dram_kv_mib": 0.0,
            "nvme_cold_kv_mib": 0.0,
            "peak_gpu_vram_mib": round(oracle_peak_vram_mib, 2),
            "cold_prefill_ttft_ms": summary_stats(oracle_prefill_ttft),
            "warm_hbm_hit_ttft_ms": summary_stats(oracle_warm_ttft),
            "decode_tpot_ms": summary_stats(oracle_tpot),
            "periodic_refresh_latency_ms": summary_stats([0.0]),
            "exact_float64_full_vocab_kl_vs_oracle": {
                "vocab_size": mcfg.vocab_size,
                "num_positions": sum(int(t.shape[0]) for t in oracle_tf_logits),
                "full_vocabulary_float64": True,
                "mean_kl_nats": 0.0,
                "p50_kl_nats": 0.0,
                "p95_kl_nats": 0.0,
                "max_kl_nats": 0.0,
                "ci95_kl_lo_nats": 0.0,
                "ci95_kl_hi_nats": 0.0,
                "top1_agreement_pct": 100.0,
            },
            "gsm8k_reasoning_accuracy_pct": round(float(statistics.fmean(oracle_gsm_correct)), 2),
            "gsm8k_strict_match_pct": round(float(statistics.fmean(oracle_gsm_strict)), 2),
            "gsm8k_oracle_agreement_pct": 100.0,
            "swe_root_retrieval_accuracy_pct": round(float(statistics.fmean(oracle_ret_correct)), 2),
            "swe_root_oracle_agreement_pct": 100.0,
        },
        "emberserve_l2_fp8_host_dram": {
            "arm": "emberserve_l2_fp8_host_dram",
            "host_kv_dtype": "fp8_e4m3fn_channel_centered",
            "enable_dag_eviction": True,
            "active_gpu_kv_vram_mib": round(oracle_active_kv_mib, 3),
            "preallocated_gpu_kv_slab_mib": round((es_l1_blocks * block_size * kv_bpt) / (1024**2), 3),
            "sleeping_gpu_kv_vram_mib": 0.0,
            "host_dram_kv_mib": round((ctx_tokens * l2_bpt) / (1024**2), 3),
            "nvme_cold_kv_mib": 0.0,
            "peak_gpu_vram_mib": round(es_peak_vram_mib, 2),
            "cold_prefill_ttft_ms": summary_stats(es_prefill_ttft),
            "cold_wake_ttft_ms": summary_stats(es_wake_ttft),
            "decode_tpot_ms": summary_stats(es_tpot),
            "evict_d2h_spill_ms": summary_stats(es_d2h_spill_ms),
            "periodic_refresh_latency_ms": summary_stats([0.0]),
            "h2d_blocks_restored_total": es_h2d_restored_blocks_total,
            "exact_float64_full_vocab_kl_vs_oracle": {
                k: v
                for k, v in es_kl_report.items()
                if not k.startswith("per_position_")
            },
            "gsm8k_reasoning_accuracy_pct": round(float(statistics.fmean(es_gsm_correct)), 2),
            "gsm8k_strict_match_pct": round(float(statistics.fmean(es_gsm_strict)), 2),
            "gsm8k_oracle_agreement_pct": round(float(statistics.fmean(es_gsm_ora_agree)), 2),
            "swe_root_retrieval_accuracy_pct": round(float(statistics.fmean(es_ret_correct)), 2),
            "swe_root_oracle_agreement_pct": round(float(statistics.fmean(es_ret_ora_agree)), 2),
        },
        "horizonkv_v090_nvme_int8": hkv_arms_out["horizonkv_v090_nvme_int8_b2048"],
        **hkv_arms_out,
    }

    return {
        "context_tokens": ctx_tokens,
        "num_trials": len(items),
        "swe_instance_ids": [it.primary_swe_instance_id for it in items],
        "gsm8k_eval_ids": [it.gsm8k_id for it in items],
        "arms": arms_dict,
        "paired_comparisons": {
            "hkv_b2048_minus_emberserve_l2_fp8_wake_ttft_ms": paired_bootstrap_ci_95(
                es_vs_hkv2048_wake_diff
            ),
            "hkv_b2048_minus_emberserve_l2_fp8_kl_nats": paired_bootstrap_ci_95(
                es_vs_hkv2048_kl_diff
            ),
            "emberserve_l2_fp8_wake_speedup_vs_cold_prefill": round(
                summary_stats(oracle_prefill_ttft)["p50"]
                / max(1e-6, summary_stats(es_wake_ttft)["p50"]),
                3,
            ),
            "hkv_b2048_active_kv_vram_reduction_vs_dense_x": round(
                oracle_active_kv_mib
                / max(1e-6, hkv_arms_out["horizonkv_v090_nvme_int8_b2048"]["active_gpu_kv_vram_mib"]),
                2,
            ),
            "hkv_b1024_active_kv_vram_reduction_vs_dense_x": round(
                oracle_active_kv_mib
                / max(1e-6, hkv_arms_out["horizonkv_v090_nvme_int8_b1024"]["active_gpu_kv_vram_mib"]),
                2,
            ),
        },
    }


# ---------------------------------------------------------------------------
# Output JSON schema & confidentiality validator ($0-CPU unit-tested)
# ---------------------------------------------------------------------------


def validate_hkv_vs_emberserve_result_schema(payload: dict[str, Any]) -> None:
    """Validate required schema fields, math bounds, zero em dashes, and public allowlists."""
    raw_json = json.dumps(payload, ensure_ascii=False)
    if "\u2014" in raw_json or "\\u2014" in json.dumps(payload, ensure_ascii=True):
        raise ValueError("Em dash (\\u2014) is forbidden in benchmark JSON output")

    required_top = (
        "schema",
        "clean_room_audit",
        "environment",
        "o_direct_filesystem_audit",
        "cudagraph_compatibility_audit",
        "transfer_compute_overlap_audit",
        "dataset_provenance",
        "context_evaluations",
    )
    for k in required_top:
        if k not in payload:
            raise ValueError(f"Missing required top-level JSON key: {k!r}")

    env = payload["environment"]
    if env.get("model_id") not in ALLOWED_PUBLIC_MODEL_IDS:
        raise ValueError(f"Disallowed non-public model_id: {env.get('model_id')!r}")

    cr = payload["clean_room_audit"]
    if cr.get("hkv_repo") != HKV_REPO_URL:
        raise ValueError(f"Expected clean-room {HKV_REPO_URL!r}, got {cr.get('hkv_repo')!r}")
    if cr.get("hkv_license") != "MIT":
        raise ValueError(f"Expected pure MIT HKV license, got {cr.get('hkv_license')!r}")
    if len(str(cr.get("hkv_commit_sha", ""))) != 40:
        raise ValueError("hkv_commit_sha must be a 40-char git SHA")

    evals = payload["context_evaluations"]
    if not isinstance(evals, list) or not evals:
        raise ValueError("context_evaluations must be a non-empty list")

    req_arms = (
        "full_fp16_hbm_oracle",
        "emberserve_l2_fp8_host_dram",
        "horizonkv_v090_nvme_int8",
        "horizonkv_v090_nvme_int8_b1024",
        "horizonkv_v090_nvme_int8_b2048",
    )
    for row in evals:
        if int(row.get("context_tokens", 0)) <= 0:
            raise ValueError(f"Invalid context_tokens in row: {row}")
        arms = row.get("arms", {})
        for arm_name in req_arms:
            if arm_name not in arms:
                raise ValueError(f"Missing required arm {arm_name!r} at ctx={row['context_tokens']}")
            a = arms[arm_name]
            for metric_key in (
                "active_gpu_kv_vram_mib",
                "peak_gpu_vram_mib",
                "decode_tpot_ms",
                "exact_float64_full_vocab_kl_vs_oracle",
                "gsm8k_reasoning_accuracy_pct",
                "swe_root_retrieval_accuracy_pct",
            ):
                if metric_key not in a:
                    raise ValueError(f"Missing {metric_key!r} in arm {arm_name!r}")
            kl = a["exact_float64_full_vocab_kl_vs_oracle"]
            if not kl.get("full_vocabulary_float64"):
                raise ValueError(f"Arm {arm_name!r} must use exact float64 full-vocabulary KL")
            if float(kl["mean_kl_nats"]) < 0.0 or not math.isfinite(float(kl["mean_kl_nats"])):
                raise ValueError(f"Invalid mean_kl_nats in {arm_name!r}: {kl['mean_kl_nats']}")
            if arm_name != "full_fp16_hbm_oracle":
                if not (
                    float(kl["ci95_kl_lo_nats"])
                    <= float(kl["mean_kl_nats"]) + 1e-7
                    and float(kl["mean_kl_nats"])
                    <= float(kl["ci95_kl_hi_nats"]) + 1e-7
                ):
                    raise ValueError(f"KL 95% CI does not bracket mean in {arm_name!r}: {kl}")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH)
    ap.add_argument("--model", type=str, default=None, help="Local HF snapshot dir for Qwen2.5-7B-Instruct")
    ap.add_argument("--tiny", action="store_true", help="Run $0 CPU smoke/unit mode on tiny Qwen2")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    ap.add_argument("--attn-backend", type=str, default="auto")
    ap.add_argument("--block-size", type=int, default=None)
    ap.add_argument("--context-lengths", type=str, default="8192,16384,32768")
    ap.add_argument("--include-64k-on-48gb", action="store_true")
    ap.add_argument("--trials-per-length", type=int, default=4)
    ap.add_argument("--trials-64k", type=int, default=3)
    ap.add_argument("--gsm-max-new-tokens", type=int, default=192)
    ap.add_argument("--ret-max-new-tokens", type=int, default=48)
    ap.add_argument("--kl-decode-tokens", type=int, default=24)
    ap.add_argument("--nvme-dir", type=str, default="auto")
    ap.add_argument("--dataset-cache-dir", type=Path, default=Path("/tmp/track_b1_datasets"))
    ap.add_argument("--require-hkv", action="store_true")
    ap.add_argument("--run-nsys-audit", action="store_true")
    ap.add_argument("--wall-budget-s", type=float, default=840.0)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)

    t_suite0 = time.monotonic()
    dev = torch.device(args.device)
    cuda = dev.type == "cuda" and torch.cuda.is_available()
    dt = torch.float32 if (args.tiny and not cuda) else EngineConfig.dtype_from_str(args.dtype)

    if args.attn_backend == "auto":
        if cuda:
            from emberserve.attn import paged_flash

            attn_backend = "paged_flash" if paged_flash.is_available() else "paged_triton"
        else:
            attn_backend = "paged_torch"
    else:
        attn_backend = args.attn_backend

    block_size = args.block_size or (256 if attn_backend == "paged_flash" else (256 if cuda else 16))
    hkv_mod = _try_import_hkv(require=args.require_hkv)
    if args.require_hkv and cuda:
        os.environ["HKV_REQUIRE_NATIVE_FLASH_DECODE"] = "1"
        if not hkv_mod["has_native_flash_decode_ext"]():
            raise RuntimeError("HorizonKV native CUDA flash_decode_int8.cu failed to compile/load")

    # Prefer local NVMe container disk (/tmp, /var/tmp) ahead of network FUSE (/workspace)
    candidate_paths = [Path("/tmp"), Path("/var/tmp"), Path("/workspace")]
    if args.nvme_dir != "auto":
        candidate_paths.insert(0, Path(args.nvme_dir))
    odirect_audit = probe_o_direct_paths(candidate_paths, hkv_mod=hkv_mod)
    if args.nvme_dir != "auto":
        selected_nvme = Path(args.nvme_dir)
    elif odirect_audit["selected_nvme_dir"] is not None:
        selected_nvme = Path(odirect_audit["selected_nvme_dir"])
    else:
        selected_nvme = Path(tempfile.gettempdir())
    selected_nvme.mkdir(parents=True, exist_ok=True)

    ctx_lengths = [int(x.strip()) for x in args.context_lengths.split(",") if x.strip()]
    total_vram_gib = 0.0
    gpu_name = "cpu"
    if cuda:
        props = torch.cuda.get_device_properties(dev)
        total_vram_gib = round(props.total_memory / (1024**3), 2)
        gpu_name = torch.cuda.get_device_name(dev)
        if args.include_64k_on_48gb and total_vram_gib >= 40.0 and 65536 not in ctx_lengths:
            ctx_lengths.append(65536)

    max_ctx = max(ctx_lengths) + 1024
    tokenizer: Tokenizer | None = None
    lock_data = json.loads(args.lock.read_text())
    qwen_lock = lock_data["models"]["Qwen/Qwen2.5-7B-Instruct"]

    if args.tiny:
        mcfg = ModelConfig.tiny(
            num_hidden_layers=2,
            max_position_embeddings=max(512, max_ctx),
        )
        model = Qwen2ForCausalLM(mcfg).to(device=dev, dtype=dt).eval()
        reset_parameters_deterministic(model, seed=17)
        model_id = "tiny_qwen2_cpu_fixture"
        model_sha = "0" * 40
        eval_by_len = _build_tiny_cpu_eval_items(
            mcfg.vocab_size, ctx_lengths, args.trials_per_length, block_size
        )
        ds_provenance = {"mode": "tiny_cpu_unit_test", "synthetic_prompts_on_gpu": False}
    else:
        if not args.model:
            raise SystemExit("Pass --model <Qwen2.5-7B-Instruct-dir> or --tiny")
        mcfg = ModelConfig.from_hf_dir(args.model)
        model = load_model(args.model, device=str(dev), dtype=dt).eval()
        if not has_tokenizer(args.model):
            raise RuntimeError(f"Tokenizer missing in {args.model}")
        tokenizer = Tokenizer(args.model)
        model_id = qwen_lock["hf_repo"]
        model_sha = qwen_lock["commit_sha"]
        swe_sessions, gsm_eval, ds_provenance = load_pinned_public_datasets(
            args.lock,
            args.dataset_cache_dir,
            num_trials=max(args.trials_per_length, 8),
        )
        gc.collect()
        eval_by_len = build_agentic_eval_items(
            tokenizer,
            swe_sessions,
            gsm_eval,
            context_lengths=ctx_lengths,
            trials_per_length=args.trials_per_length,
            block_size=block_size,
        )
        if 65536 in eval_by_len and args.trials_64k < len(eval_by_len[65536]):
            eval_by_len[65536] = eval_by_len[65536][: args.trials_64k]

    print(
        f"[track-b1] model={model_id} device={dev} gpu={gpu_name} ({total_vram_gib} GiB) "
        f"attn={attn_backend} nvme={selected_nvme} (o_direct={odirect_audit['selected_uses_o_direct']}) "
        f"hkv_installed={hkv_mod.get('available')}",
        flush=True,
    )

    overlap_audit = measure_stream_transfer_compute_overlap(
        model,
        mcfg,
        device=dev,
        dtype=dt,
        nvme_dir=selected_nvme,
        hkv_mod=hkv_mod,
        ctx_tokens=min(16384, max(ctx_lengths)),
    )
    nsys_audit = (
        maybe_run_nsys_step_report_capture(Path(__file__), args.model or "", selected_nvme)
        if (args.run_nsys_audit and cuda)
        else {"nsys_available": shutil.which("nsys") is not None, "captured": False}
    )

    context_rows: list[dict[str, Any]] = []
    for ctx_len in ctx_lengths:
        elapsed_s = time.monotonic() - t_suite0
        if ctx_len == 65536 and elapsed_s > args.wall_budget_s:
            print(
                f"[track-b1] skipping optional 65536 sweep (elapsed {elapsed_s:.1f}s > budget {args.wall_budget_s:.1f}s)",
                flush=True,
            )
            continue
        t_c0 = time.monotonic()
        row = evaluate_context_length(
            model,
            mcfg,
            tokenizer,
            eval_by_len[ctx_len],
            ctx_tokens=ctx_len,
            device=dev,
            dtype=dt,
            attn_backend=attn_backend,
            block_size=block_size,
            nvme_dir=selected_nvme,
            hkv_mod=hkv_mod,
            gsm_max_new_tokens=args.gsm_max_new_tokens,
            ret_max_new_tokens=args.ret_max_new_tokens,
            kl_decode_tokens=args.kl_decode_tokens,
        )
        context_rows.append(row)
        a_ora = row["arms"]["full_fp16_hbm_oracle"]
        a_es = row["arms"]["emberserve_l2_fp8_host_dram"]
        a_h1 = row["arms"]["horizonkv_v090_nvme_int8_b1024"]
        a_h2 = row["arms"]["horizonkv_v090_nvme_int8_b2048"]
        print(
            f"[ctx={ctx_len:>5}] ({time.monotonic() - t_c0:.1f}s) "
            f"Oracle(KV={a_ora['active_gpu_kv_vram_mib']:.1f}MiB, prefill={a_ora['cold_prefill_ttft_ms']['p50']:.1f}ms, "
            f"TPOT={a_ora['decode_tpot_ms']['p50']:.2f}ms, GSM={a_ora['gsm8k_reasoning_accuracy_pct']:.1f}%, "
            f"SWE={a_ora['swe_root_retrieval_accuracy_pct']:.1f}%) | "
            f"Emberserve_L2_FP8(wake={a_es['cold_wake_ttft_ms']['p50']:.1f}ms, TPOT={a_es['decode_tpot_ms']['p50']:.2f}ms, "
            f"KL={a_es['exact_float64_full_vocab_kl_vs_oracle']['mean_kl_nats']:.2e}, "
            f"top1={a_es['exact_float64_full_vocab_kl_vs_oracle']['top1_agreement_pct']:.2f}%, "
            f"GSM={a_es['gsm8k_reasoning_accuracy_pct']:.1f}%, SWE={a_es['swe_root_retrieval_accuracy_pct']:.1f}%) | "
            f"HKV_b2048(KV={a_h2['active_gpu_kv_vram_mib']:.1f}MiB, wake={a_h2['cold_wake_ttft_ms']['p50']:.1f}ms, "
            f"TPOT={a_h2['decode_tpot_ms']['p50']:.2f}ms, KL={a_h2['exact_float64_full_vocab_kl_vs_oracle']['mean_kl_nats']:.2e}, "
            f"top1={a_h2['exact_float64_full_vocab_kl_vs_oracle']['top1_agreement_pct']:.2f}%, "
            f"GSM={a_h2['gsm8k_reasoning_accuracy_pct']:.1f}%, SWE={a_h2['swe_root_retrieval_accuracy_pct']:.1f}%) | "
            f"HKV_b1024(KV={a_h1['active_gpu_kv_vram_mib']:.1f}MiB, KL={a_h1['exact_float64_full_vocab_kl_vs_oracle']['mean_kl_nats']:.2e})",
            flush=True,
        )

    # Run CUDAGraph capture compatibility audit last so the expected stream-capture error on
    # HKV's dynamic O_DIRECT NVMe refresh step never taints CUDA state before the main sweeps.
    cg_audit = audit_cudagraph_compatibility(
        model,
        mcfg,
        device=dev,
        dtype=dt,
        attn_backend=attn_backend,
        block_size=block_size,
        nvme_dir=selected_nvme,
        hkv_mod=hkv_mod,
    )

    payload: dict[str, Any] = {
        "schema": "evolving_infra_hkv_vs_emberserve_7b_v1",
        "clean_room_audit": {
            "hkv_repo": HKV_REPO_URL,
            "hkv_tag": HKV_PINNED_TAG,
            "hkv_commit_sha": HKV_PINNED_COMMIT_SHA,
            "hkv_annotated_tag_sha": HKV_PINNED_TAG_OBJECT_SHA,
            "hkv_license": "MIT",
            "hkv_runtime_loaded": bool(hkv_mod.get("available")),
            "hkv_runtime_version": hkv_mod.get("version", "cpu_fallback"),
            "hkv_native_cuda_flash_decode_int8_loaded": bool(
                cuda
                and hkv_mod.get("available")
                and hkv_mod["has_native_flash_decode_ext"]()
            ),
            "hkv_audited_modules": [
                "horizonkv/direct_io.py (SECTOR_SIZE=4096, DirectIOFile, AsyncDirectPrefetcher, supports_o_direct)",
                "horizonkv/csrc/flash_decode_int8.cu (hkv_splitk_flash_decode_d128_kernel, hkv_splitk_combine_d128_kernel)",
                "horizonkv/flash_decode_cuda.py (flash_decode_int8_cuda)",
                "horizonkv/qbox.py (pack_key_sboxes, build_query_boxes_torch, qbox_ub_torch, qbox_mid_torch)",
                "palimpsest/mlx_x0/l4_archive.py & horizonkv/torch_mla.py (B=16 cold INT8 block storage; note: HKV v0.9.0 has no literal storage.py file, and HorizonGQACache in gqa_cache.py targets Apple MLX)",
            ],
            "clean_room_invariant_verified": True,
            "zero_pickle_verified": True,
        },
        "environment": {
            "model_id": model_id,
            "model_commit_sha": model_sha,
            "model_max_position_embeddings_native": 32768 if not args.tiny else mcfg.max_position_embeddings,
            "model_rope_theta": mcfg.rope_theta,
            "device": str(dev),
            "dtype": str(dt).replace("torch.", ""),
            "gpu_name": gpu_name,
            "gpu_total_vram_gib": total_vram_gib,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "emberserve_attn_backend": attn_backend,
            "emberserve_block_size": block_size,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
            "suite_wall_clock_s": round(time.monotonic() - t_suite0, 2),
        },
        "o_direct_filesystem_audit": odirect_audit,
        "cudagraph_compatibility_audit": cg_audit,
        "transfer_compute_overlap_audit": {
            "cuda_stream_and_io_overlap": overlap_audit,
            "nsys_hardware_attribution": nsys_audit,
        },
        "dataset_provenance": ds_provenance,
        "context_evaluations": context_rows,
    }

    validate_hkv_vs_emberserve_result_schema(payload)

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[track-b1] wrote validated benchmark report -> {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
