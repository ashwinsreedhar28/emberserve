"""Forkable per-request activation subspace steering and inline SVReg geometry diagnostics.

Bridges prefix-shared multi-branch KV caching with representation-space interventions
(orthogonal subspace erasure `x - beta * (x @ Q^T) @ Q` and/or additive steering `+ alpha * v`):

* Tokens at positions `< spec.steer_start_pos` remain unsteered (`0.0` ULP delta), so under
  causal attention their L1 GPU HBM and L2 Host-DRAM KV blocks are mathematically identical
  across unsteered stock and `K` differently-steered branches (`PrefixCache` block salt `0`
  for `block_idx < steer_start_pos // block_size`).
* Blocks at `block_idx >= steer_start_pos // block_size` mix `spec.block_salt` (a deterministic
  non-zero 64-bit blake2b digest of the steering operator and `steer_start_pos`) into the
  prefix chain hash, guaranteeing zero cross-branch KV contamination while allowing identical
  steering specs to share post-fork blocks.
* Includes read-only `float64` `compute_svreg_profile` (Sliced Variance Regularization;
  Ren et al., Nov 2026) to audit off-target dimensional collapse along `span(Q_target)^perp`
  and RMS drift on real rollout activations.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor

if TYPE_CHECKING:
    from emberserve.sched.request import Request

MASK64 = (1 << 64) - 1


def _as_readonly_float64(x: Any) -> np.ndarray:
    """Convert an array-like or PyTorch tensor (including bf16/fp16) to a read-only float64 copy."""
    if isinstance(x, Tensor):
        arr = np.array(x.detach().double().cpu().numpy(), dtype=np.float64, copy=True)
    else:
        arr = np.array(x, dtype=np.float64, copy=True)
    arr.setflags(write=False)
    return arr


def orthonormal_basis_f64(vectors: Any, tol: float = 1e-7) -> np.ndarray:
    """Return orthonormal float64 rows `(r, d)` spanning `vectors` via SVD."""
    arr = _as_readonly_float64(vectors)
    if arr.ndim == 1:
        if float(np.linalg.norm(arr)) <= tol:
            return np.zeros((0, arr.shape[0]), dtype=np.float64)
        mat = arr[None, :]
    elif arr.ndim == 2:
        if arr.shape[0] == 0:
            return np.zeros((0, arr.shape[1]), dtype=np.float64)
        mat = arr
    else:
        raise ValueError(f"subspace basis must be 1D (d,) or 2D (r, d), got shape {arr.shape}")
    _, s, vh = np.linalg.svd(mat, full_matrices=False)
    if s.size == 0 or float(s[0]) <= tol:
        return np.zeros((0, mat.shape[1]), dtype=np.float64)
    keep = s > max(tol, tol * float(s[0]))
    out = np.array(vh[keep], dtype=np.float64, copy=True)
    # Canonicalize row signs (largest-magnitude entry positive) so equivalent subspaces
    # produce identical deterministic blake2b block salts.
    for row_i in range(out.shape[0]):
        pivot = int(np.argmax(np.abs(out[row_i])))
        if out[row_i, pivot] < 0.0:
            out[row_i] = -out[row_i]
    out.setflags(write=False)
    return out


class LayerSteering:
    """One layer's steering operator: `S_l(x) = x - beta * (x @ Q_l^T) @ Q_l + alpha * v_l`."""

    def __init__(
        self,
        *,
        basis: Tensor | np.ndarray | None = None,
        beta: float = 1.0,
        vector: Tensor | np.ndarray | None = None,
        alpha: float = 1.0,
    ) -> None:
        if basis is None and vector is None:
            raise ValueError("LayerSteering requires at least one of basis or vector")
        if not np.isfinite(float(beta)) or not np.isfinite(float(alpha)):
            raise ValueError(f"beta and alpha must be finite, got beta={beta}, alpha={alpha}")

        self.beta = float(beta)
        self.alpha = float(alpha)
        self.basis_f64: np.ndarray | None = None
        self.basis_cpu_f32: Tensor | None = None
        self.vector_f64: np.ndarray | None = None
        self.vector_cpu_f32: Tensor | None = None
        self.hidden_size = 0

        if basis is not None:
            q64 = orthonormal_basis_f64(basis)
            if q64.shape[0] > 0:
                self.basis_f64 = q64
                self.basis_cpu_f32 = torch.from_numpy(q64.astype(np.float32, copy=True))
                self.hidden_size = int(q64.shape[1])

        if vector is not None:
            v64 = _as_readonly_float64(vector)
            if v64.ndim != 1 or v64.shape[0] < 1:
                raise ValueError(f"steering vector must be 1D (d,), got shape {v64.shape}")
            if self.hidden_size and int(v64.shape[0]) != self.hidden_size:
                raise ValueError(
                    f"vector width {v64.shape[0]} != basis width {self.hidden_size}"
                )
            self.hidden_size = int(v64.shape[0])
            self.vector_f64 = v64
            self.vector_cpu_f32 = torch.from_numpy(v64.astype(np.float32, copy=True))

        self._dev_cache: dict[torch.device, tuple[Tensor | None, Tensor | None]] = {}

    @property
    def rank(self) -> int:
        return int(self.basis_f64.shape[0]) if self.basis_f64 is not None else 0

    @property
    def is_noop(self) -> bool:
        no_proj = self.basis_cpu_f32 is None or self.beta == 0.0
        no_vec = self.vector_cpu_f32 is None or self.alpha == 0.0
        return no_proj and no_vec

    def device_tensors(self, device: torch.device) -> tuple[Tensor | None, Tensor | None]:
        cached = self._dev_cache.get(device)
        if cached is not None:
            return cached
        with torch.inference_mode(False):
            b_dev = (
                self.basis_cpu_f32.to(device=device, dtype=torch.float32)
                if (self.basis_cpu_f32 is not None and self.beta != 0.0)
                else None
            )
            v_dev = (
                self.vector_cpu_f32.to(device=device, dtype=torch.float32)
                if (self.vector_cpu_f32 is not None and self.alpha != 0.0)
                else None
            )
        pair = (b_dev, v_dev)
        self._dev_cache[device] = pair
        return pair

    def update_digest(self, h: hashlib.blake2b) -> None:
        h.update(struct.pack("<ddI", self.beta, self.alpha, self.rank))
        if self.basis_f64 is not None and self.beta != 0.0:
            h.update(np.round(self.basis_f64, 7).astype("<f8").tobytes())
        if self.vector_f64 is not None and self.alpha != 0.0:
            h.update(np.round(self.vector_f64, 7).astype("<f8").tobytes())


class SubspaceSteeringSpec:
    """Per-request steering configuration with causal fork position and prefix-cache salt."""

    def __init__(
        self,
        layers: Mapping[int, LayerSteering],
        *,
        steer_start_pos: int = 0,
        label: str = "",
        capture_diagnostics: bool = False,
        on_record: Callable[[int, Tensor, Tensor], None] | None = None,
    ) -> None:
        if int(steer_start_pos) < 0:
            raise ValueError(f"steer_start_pos must be >= 0, got {steer_start_pos}")
        self.steer_start_pos = int(steer_start_pos)
        self.label = str(label)
        self.capture_diagnostics = bool(capture_diagnostics)
        self._on_record = on_record
        clean_layers: dict[int, LayerSteering] = {}
        for k, v in sorted(layers.items(), key=lambda item: int(item[0])):
            li = int(k)
            if li < 0:
                raise ValueError(f"layer index must be >= 0, got {li}")
            if not v.is_noop:
                clean_layers[li] = v
        self.layers: dict[int, LayerSteering] = clean_layers
        self.block_salt: int = self._compute_salt()
        self._captured_before: dict[int, list[Tensor]] = {}
        self._captured_after: dict[int, list[Tensor]] = {}

    def _compute_salt(self) -> int:
        if not self.layers:
            return 0
        h = hashlib.blake2b(digest_size=8, person=b"embsteer")
        h.update(struct.pack("<QI", self.steer_start_pos, len(self.layers)))
        for layer_idx, ls in self.layers.items():
            h.update(struct.pack("<I", layer_idx))
            ls.update_digest(h)
        val = int.from_bytes(h.digest(), "little") & MASK64
        return val if val != 0 else 1

    def clear_diagnostics(self) -> None:
        self._captured_before.clear()
        self._captured_after.clear()

    def record_activations(
        self, layer_idx: int, x_before: Tensor, x_after: Tensor
    ) -> None:
        with torch.inference_mode(False):
            xb = x_before.detach().to(device="cpu", dtype=torch.float32).clone()
            xa = x_after.detach().to(device="cpu", dtype=torch.float32).clone()
        self._captured_before.setdefault(layer_idx, []).append(xb)
        self._captured_after.setdefault(layer_idx, []).append(xa)
        if self._on_record is not None:
            self._on_record(layer_idx, xb, xa)

    def captured_activations(self) -> tuple[dict[int, Tensor], dict[int, Tensor]]:
        before = {k: torch.cat(v, dim=0) for k, v in sorted(self._captured_before.items()) if v}
        after = {k: torch.cat(v, dim=0) for k, v in sorted(self._captured_after.items()) if v}
        return before, after

    def target_subspaces(self) -> dict[int, np.ndarray] | None:
        out: dict[int, np.ndarray] = {}
        for k, ls in self.layers.items():
            if ls.basis_f64 is None:
                return None
            out[k] = ls.basis_f64
        return out if out else None

    def svreg_profile(self, **kwargs: Any) -> dict[str, Any]:
        """Run exact `float64` `compute_svreg_profile` over captured rollout activations."""
        before, after = self.captured_activations()
        if not before:
            raise ValueError(
                "No captured activations on this SubspaceSteeringSpec; "
                "initialize with capture_diagnostics=True and run >=2 steered tokens."
            )
        tgt_all = self.target_subspaces()
        tgt = (
            {k: tgt_all[k] for k in before if k in tgt_all}
            if (tgt_all is not None and all(k in tgt_all for k in before))
            else None
        )
        return compute_svreg_profile(before, after, target_subspace=tgt, **kwargs)


@dataclass
class _LayerBatchEntry:
    spec: SubspaceSteeringSpec
    layer_steering: LayerSteering
    rows: slice | Tensor
    basis_f32: Tensor | None
    vector_f32: Tensor | None


@dataclass
class BatchSteeringPlan:
    """Per-step execution plan mapping steered packed token rows at each decoder layer."""

    by_layer: dict[int, list[_LayerBatchEntry]] = field(default_factory=dict)

    @classmethod
    def from_step(
        cls,
        scheduled: Sequence["Request"],
        query_lens: Sequence[int],
        starts: Sequence[int],
        device: torch.device,
    ) -> "BatchSteeringPlan | None":
        # Group packed row ranges by SubspaceSteeringSpec identity.
        spec_order: list[SubspaceSteeringSpec] = []
        spec_ranges: dict[int, list[tuple[int, int]]] = {}
        row_off = 0
        for req, qlen, start in zip(scheduled, query_lens, starts, strict=True):
            st: SubspaceSteeringSpec | None = getattr(req, "steering", None)
            if st is not None and st.layers and qlen > 0:
                end_pos = start + qlen
                s_pos = max(start, st.steer_start_pos)
                if s_pos < end_pos:
                    r0 = row_off + (s_pos - start)
                    r1 = row_off + qlen
                    sid = id(st)
                    if sid not in spec_ranges:
                        spec_order.append(st)
                        spec_ranges[sid] = [(r0, r1)]
                    else:
                        prev_r0, prev_r1 = spec_ranges[sid][-1]
                        if prev_r1 == r0:
                            spec_ranges[sid][-1] = (prev_r0, r1)
                        else:
                            spec_ranges[sid].append((r0, r1))
            row_off += qlen

        if not spec_order:
            return None

        by_layer: dict[int, list[_LayerBatchEntry]] = {}
        for st in spec_order:
            ranges = spec_ranges[id(st)]
            if len(ranges) == 1:
                r0, r1 = ranges[0]
                rows_sel: slice | Tensor = slice(r0, r1)
            else:
                flat_rows: list[int] = []
                for r0, r1 in ranges:
                    flat_rows.extend(range(r0, r1))
                rows_sel = torch.tensor(flat_rows, dtype=torch.long, device=device)
            for layer_idx, ls in st.layers.items():
                b_dev, v_dev = ls.device_tensors(device)
                if b_dev is None and v_dev is None:
                    continue
                by_layer.setdefault(layer_idx, []).append(
                    _LayerBatchEntry(
                        spec=st,
                        layer_steering=ls,
                        rows=rows_sel,
                        basis_f32=b_dev,
                        vector_f32=v_dev,
                    )
                )
        return cls(by_layer=by_layer) if by_layer else None

    def apply_after_layer(
        self, layer_idx: int, hidden: Tensor, residual: Tensor
    ) -> tuple[Tensor, Tensor]:
        entries = self.by_layer.get(layer_idx)
        if not entries:
            return hidden, residual
        if hidden.requires_grad:
            hidden = hidden.clone()
        if residual.requires_grad:
            residual = residual.clone()

        for entry in entries:
            rows = entry.rows
            x_before = hidden[rows] + residual[rows]
            xf = x_before.float()
            ls = entry.layer_steering
            if entry.basis_f32 is not None and ls.beta != 0.0:
                coeff = xf @ entry.basis_f32.t()
                xf = xf - ls.beta * (coeff @ entry.basis_f32)
            if entry.vector_f32 is not None and ls.alpha != 0.0:
                xf = xf + ls.alpha * entry.vector_f32
            x_after = xf.to(hidden.dtype)
            if entry.spec.capture_diagnostics:
                entry.spec.record_activations(layer_idx, x_before, x_after)
            residual[rows] = x_after
            hidden[rows] = 0
        return hidden, residual


# ---- Read-only float64 SVReg representation geometry diagnostic -----------------------


def _format_layer_key(raw_key: Any) -> int | str:
    if isinstance(raw_key, bool):
        return str(raw_key)
    if isinstance(raw_key, (int, np.integer)):
        return int(raw_key)
    if isinstance(raw_key, str):
        return raw_key
    if isinstance(raw_key, tuple):
        return ":".join(str(part) for part in raw_key)
    return str(raw_key)


def _format_quantile_key(q: float) -> str:
    pct = float(q) * 100.0
    rounded = round(pct)
    if abs(pct - rounded) < 1e-9:
        return f"q{int(rounded):02d}"
    txt = f"{pct:.4f}".rstrip("0").rstrip(".")
    return f"q{txt}"


def _normalize_layered_activations(
    acts: Any, *, arg_name: str
) -> tuple[bool, list[tuple[Any, int | str, np.ndarray]]]:
    if isinstance(acts, Mapping):
        if not acts:
            raise ValueError(f"{arg_name} mapping must be non-empty")
        raw_keys = list(acts.keys())
        try:
            ordered_keys = sorted(raw_keys)
        except TypeError:
            ordered_keys = sorted(raw_keys, key=lambda k: (type(k).__qualname__, str(k)))
        items: list[tuple[Any, int | str, np.ndarray]] = []
        for rk in ordered_keys:
            arr = _as_readonly_float64(acts[rk])
            if arr.ndim == 3:
                arr = arr.reshape(-1, arr.shape[-1])
                arr.setflags(write=False)
            elif arr.ndim != 2:
                raise ValueError(
                    f"{arg_name}[{rk!r}] must be 2D (N, d) or 3D (B, T, d), got shape {arr.shape}"
                )
            items.append((rk, _format_layer_key(rk), arr))
        return True, items

    arr = _as_readonly_float64(acts)
    if arr.ndim == 2:
        return False, [(0, 0, arr)]
    if arr.ndim == 3:
        n_layers = int(arr.shape[1])
        if n_layers < 1:
            raise ValueError(f"{arg_name} 3D array must have L >= 1, got shape {arr.shape}")
        items = []
        for li in range(n_layers):
            sub = np.array(arr[:, li, :], dtype=np.float64, copy=False)
            sub.setflags(write=False)
            items.append((li, li, sub))
        return False, items
    raise ValueError(f"{arg_name} must be 2D (N, d), 3D (N, L, d), or Mapping, got {arr.shape}")


def _resolve_per_layer_subspace_basis(
    spec: Any,
    *,
    layer_entries: list[tuple[Any, int | str, np.ndarray]],
    was_single_2d: bool,
    spec_name: str,
    tol: float = 1e-7,
) -> list[np.ndarray]:
    n_layers = len(layer_entries)
    if isinstance(spec, Mapping):
        bases: list[np.ndarray] = []
        for rk, lk, mat in layer_entries:
            d_l = int(mat.shape[1])
            if rk in spec:
                raw_b = spec[rk]
            elif lk in spec:
                raw_b = spec[lk]
            else:
                raise ValueError(f"{spec_name} mapping is missing layer key {rk!r}")
            b_arr = _as_readonly_float64(raw_b)
            if b_arr.ndim not in (1, 2) or b_arr.shape[-1] != d_l:
                raise ValueError(
                    f"{spec_name}[{rk!r}] must have shape (d,) or (r, d) with d={d_l}, got {b_arr.shape}"
                )
            bases.append(orthonormal_basis_f64(b_arr, tol=tol))
        return bases

    b_arr = _as_readonly_float64(spec)
    if b_arr.ndim == 1:
        bases = []
        for _rk, lk, mat in layer_entries:
            d_l = int(mat.shape[1])
            if b_arr.shape[0] != d_l:
                raise ValueError(
                    f"{spec_name} 1D direction width {b_arr.shape[0]} != layer {lk!r} d_model={d_l}"
                )
            bases.append(orthonormal_basis_f64(b_arr, tol=tol))
        return bases
    if b_arr.ndim == 2:
        if was_single_2d:
            d_0 = int(layer_entries[0][2].shape[1])
            if b_arr.shape[1] != d_0:
                raise ValueError(f"{spec_name} 2D basis width {b_arr.shape[1]} != d_model={d_0}")
            return [orthonormal_basis_f64(b_arr, tol=tol)]
        if b_arr.shape[0] != n_layers:
            raise ValueError(
                f"{spec_name} 2D array must have leading dimension n_layers={n_layers}, got {b_arr.shape}"
            )
        return [orthonormal_basis_f64(b_arr[idx_l], tol=tol) for idx_l in range(n_layers)]
    if b_arr.ndim == 3:
        if b_arr.shape[0] != n_layers:
            raise ValueError(
                f"{spec_name} 3D array leading axis {b_arr.shape[0]} != n_layers={n_layers}"
            )
        return [orthonormal_basis_f64(b_arr[idx_l], tol=tol) for idx_l in range(n_layers)]
    raise ValueError(f"Unsupported {spec_name} ndim={b_arr.ndim} (shape {b_arr.shape})")


def _sample_unit_directions_f64(
    n_directions: int,
    d_model: int,
    rng: np.random.Generator,
    *,
    orth_basis: np.ndarray | None = None,
    eps: float = 1e-12,
) -> np.ndarray:
    raw = rng.standard_normal((n_directions, d_model), dtype=np.float64)
    if orth_basis is not None and orth_basis.size > 0:
        r = int(orth_basis.shape[0])
        if r >= d_model:
            raise ValueError(
                f"target_subspace rank {r} spans full d_model={d_model}; orthogonal complement is trivial"
            )
        raw = raw - (raw @ orth_basis.T) @ orth_basis
        raw = raw - (raw @ orth_basis.T) @ orth_basis
    norms = np.linalg.norm(raw, axis=1)
    bad_idx = np.flatnonzero(norms <= eps)
    if bad_idx.size > 0:
        if orth_basis is not None and orth_basis.size > 0:
            _, _, vt = np.linalg.svd(orth_basis, full_matrices=True)
            null_basis = vt[orth_basis.shape[0] :]
            for bi in bad_idx:
                raw[bi] = null_basis[int(bi) % null_basis.shape[0]]
                norms[bi] = float(np.linalg.norm(raw[bi]))
        else:
            for bi in bad_idx:
                raw[bi] = 0.0
                raw[bi, int(bi) % d_model] = 1.0
                norms[bi] = 1.0
    unit_dirs = raw / norms[:, None]
    unit_dirs.setflags(write=False)
    return unit_dirs


def _evaluate_slice_variance_metrics(
    x_before: np.ndarray,
    x_after: np.ndarray,
    unit_dirs: np.ndarray,
    *,
    q_sorted: tuple[float, ...],
    q_keys: tuple[str, ...],
    min_q_key: str,
    ddof: int,
    collapse_ratio_floor: float,
    eps: float,
) -> dict[str, Any]:
    proj_before = x_before @ unit_dirs.T
    proj_after = x_after @ unit_dirs.T
    var_before = np.var(proj_before, axis=0, ddof=ddof)
    var_after = np.var(proj_after, axis=0, ddof=ddof)

    both_silent = (var_before <= eps) & (var_after <= eps)
    paired_ratios = np.where(both_silent, 1.0, var_after / np.maximum(var_before, eps))

    q_vals_before = np.quantile(var_before, q_sorted)
    q_vals_after = np.quantile(var_after, q_sorted)
    q_vals_paired = np.quantile(paired_ratios, q_sorted)

    q_before_map: dict[str, float] = {}
    q_after_map: dict[str, float] = {}
    paired_q_map: dict[str, float] = {}
    marginal_q_map: dict[str, float] = {}
    for idx_q, qk in enumerate(q_keys):
        vb_q = float(q_vals_before[idx_q])
        va_q = float(q_vals_after[idx_q])
        q_before_map[qk] = vb_q
        q_after_map[qk] = va_q
        paired_q_map[qk] = float(q_vals_paired[idx_q])
        marginal_q_map[qk] = 1.0 if (vb_q <= eps and va_q <= eps) else float(va_q / max(vb_q, eps))

    sum_vb = float(np.sum(var_before))
    sum_va = float(np.sum(var_after))
    trace_ratio = 1.0 if (sum_vb <= eps and sum_va <= eps) else float(sum_va / max(sum_vb, eps))
    min_q_ratio = paired_q_map[min_q_key]
    min_q_marginal = marginal_q_map[min_q_key]
    scale_norm_min_q = float(min_q_ratio / max(trace_ratio, eps))
    svreg_hinge = float(np.mean(np.maximum(0.0, 1.0 - np.sqrt(np.maximum(0.0, paired_ratios)))))
    collapsed_frac = float(np.mean(paired_ratios < collapse_ratio_floor))

    return {
        "slice_var_before": {
            "min": float(np.min(var_before)),
            "mean": float(np.mean(var_before)),
            "std": float(np.std(var_before)),
            "max": float(np.max(var_before)),
            "quantiles": q_before_map,
        },
        "slice_var_after": {
            "min": float(np.min(var_after)),
            "mean": float(np.mean(var_after)),
            "std": float(np.std(var_after)),
            "max": float(np.max(var_after)),
            "quantiles": q_after_map,
        },
        "paired_slice_var_ratio_quantiles": paired_q_map,
        "marginal_slice_var_ratio_quantiles": marginal_q_map,
        "min_slice_var_ratio": float(np.min(paired_ratios)),
        "min_quantile_slice_var_ratio": min_q_ratio,
        "min_quantile_marginal_var_ratio": min_q_marginal,
        "median_slice_var_ratio": float(np.median(paired_ratios)),
        "mean_slice_var_ratio": float(np.mean(paired_ratios)),
        "max_slice_var_ratio": float(np.max(paired_ratios)),
        "trace_var_ratio": trace_ratio,
        "scale_normalized_min_quantile_var_ratio": scale_norm_min_q,
        "svreg_std_floor_hinge": svreg_hinge,
        "collapsed_slice_fraction": collapsed_frac,
    }


def compute_svreg_profile(
    acts_before: Any,
    acts_after: Any | None = None,
    *,
    projector: Any | None = None,
    projector_beta: float = 1.0,
    target_subspace: Any | None = None,
    n_directions: int = 256,
    seed: int = 20261101,
    quantiles: Sequence[float] = (0.01, 0.05, 0.10, 0.25, 0.50),
    min_quantile: float = 0.05,
    ddof: int = 0,
    collapse_ratio_floor: float = 0.50,
    rms_drift_tol: float = 0.10,
    share_directions_across_layers: bool = True,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Read-only `float64` Sliced Variance Regularization (SVReg) representation diagnostic."""
    if int(n_directions) < 1:
        raise ValueError(f"n_directions must be >= 1, got {n_directions}")
    if int(ddof) < 0:
        raise ValueError(f"ddof must be >= 0, got {ddof}")
    if float(eps) <= 0.0 or not np.isfinite(float(eps)):
        raise ValueError(f"eps must be finite and > 0, got {eps}")
    if float(collapse_ratio_floor) < 0.0 or not np.isfinite(float(collapse_ratio_floor)):
        raise ValueError(f"collapse_ratio_floor must be finite and >= 0, got {collapse_ratio_floor}")
    if float(rms_drift_tol) < 0.0 or not np.isfinite(float(rms_drift_tol)):
        raise ValueError(f"rms_drift_tol must be finite and >= 0, got {rms_drift_tol}")
    if acts_after is None and projector is None:
        raise ValueError("Must provide either acts_after or projector")

    min_q = float(min_quantile)
    if not np.isfinite(min_q) or not (0.0 <= min_q <= 1.0):
        raise ValueError(f"min_quantile must lie in [0.0, 1.0], got {min_quantile}")
    raw_qs = list(quantiles)
    if not raw_qs:
        raise ValueError("quantiles must be non-empty")
    for q_v in raw_qs:
        qf = float(q_v)
        if not np.isfinite(qf) or not (0.0 <= qf <= 1.0):
            raise ValueError(f"All quantiles must lie in [0.0, 1.0], got {q_v}")

    merged_qs = sorted({round(float(q_v), 8) for q_v in raw_qs} | {round(min_q, 8)})
    q_sorted = tuple(merged_qs)
    q_keys = tuple(_format_quantile_key(qv) for qv in q_sorted)
    min_q_key = _format_quantile_key(round(min_q, 8))

    is_map_b, before_entries = _normalize_layered_activations(acts_before, arg_name="acts_before")
    was_single_2d = (not is_map_b) and (_as_readonly_float64(acts_before).ndim == 2)

    if acts_after is not None:
        is_map_a, after_entries = _normalize_layered_activations(acts_after, arg_name="acts_after")
        if is_map_b != is_map_a:
            raise ValueError("acts_before and acts_after must both be Mappings or both be arrays")
        if len(before_entries) != len(after_entries):
            raise ValueError(
                f"Layer count mismatch: acts_before={len(before_entries)}, acts_after={len(after_entries)}"
            )
        paired_after: list[np.ndarray] = []
        for (rk_b, lk_b, xb), (rk_a, _lk_a, xa) in zip(before_entries, after_entries):
            if is_map_b and rk_b != rk_a:
                raise ValueError(f"Layer key mismatch: {rk_b!r} vs {rk_a!r}")
            if xb.shape != xa.shape:
                raise ValueError(f"Shape mismatch at layer {lk_b!r}: {xb.shape} vs {xa.shape}")
            paired_after.append(xa)
    else:
        proj_bases = _resolve_per_layer_subspace_basis(
            projector,
            layer_entries=before_entries,
            was_single_2d=was_single_2d,
            spec_name="projector",
        )
        beta_f = float(projector_beta)
        paired_after = []
        for (_rk_b, _lk_b, xb), q_mat in zip(before_entries, proj_bases):
            if q_mat.size == 0:
                xa = xb
            else:
                xa = xb - beta_f * ((xb @ q_mat.T) @ q_mat)
                xa.setflags(write=False)
            paired_after.append(xa)

    for (_rk, lk, xb), xa in zip(before_entries, paired_after):
        n_s, d_m = xb.shape
        if d_m < 1:
            raise ValueError(f"Layer {lk!r} must have d_model >= 1, got {d_m}")
        if n_s < max(2, int(ddof) + 1):
            raise ValueError(
                f"Layer {lk!r} requires >= {max(2, int(ddof) + 1)} samples, got {n_s}"
            )
        if not np.all(np.isfinite(xb)) or not np.all(np.isfinite(xa)):
            raise ValueError(f"Non-finite activations at layer {lk!r}")

    target_bases: list[np.ndarray] | None = None
    if target_subspace is not None:
        target_bases = _resolve_per_layer_subspace_basis(
            target_subspace,
            layer_entries=before_entries,
            was_single_2d=was_single_2d,
            spec_name="target_subspace",
        )

    m_dirs = int(n_directions)
    ddof_i = int(ddof)
    floor_f = float(collapse_ratio_floor)
    rms_tol_f = float(rms_drift_tol)
    eps_f = float(eps)

    seed_u64 = int(seed) & MASK64
    rng = np.random.default_rng(seed_u64)
    rng_off = np.random.default_rng(np.random.SeedSequence([seed_u64, 0x53565245]))
    shared_dirs_by_d: dict[int, np.ndarray] = {}

    layers_out: list[dict[str, Any]] = []
    for idx_l, ((_rk, lk, xb), xa) in enumerate(zip(before_entries, paired_after)):
        n_s, d_m = int(xb.shape[0]), int(xb.shape[1])
        if share_directions_across_layers:
            if d_m not in shared_dirs_by_d:
                shared_dirs_by_d[d_m] = _sample_unit_directions_f64(m_dirs, d_m, rng, eps=eps_f)
            u_dirs = shared_dirs_by_d[d_m]
        else:
            u_dirs = _sample_unit_directions_f64(m_dirs, d_m, rng, eps=eps_f)

        sv_metrics = _evaluate_slice_variance_metrics(
            xb,
            xa,
            u_dirs,
            q_sorted=q_sorted,
            q_keys=q_keys,
            min_q_key=min_q_key,
            ddof=ddof_i,
            collapse_ratio_floor=floor_f,
            eps=eps_f,
        )

        sample_rms_b = np.sqrt(np.mean(np.square(xb), axis=1))
        sample_rms_a = np.sqrt(np.mean(np.square(xa), axis=1))
        rms_b = float(np.mean(sample_rms_b))
        rms_a = float(np.mean(sample_rms_a))
        rms_drift = float(rms_a - rms_b)
        if rms_b <= eps_f and rms_a <= eps_f:
            rms_ratio = 1.0
            rms_rel_drift = 0.0
        else:
            rms_ratio = float(rms_a / max(rms_b, eps_f))
            rms_rel_drift = float(rms_drift / max(rms_b, eps_f))

        sample_both_zero = (sample_rms_b <= eps_f) & (sample_rms_a <= eps_f)
        sample_rms_ratios = np.where(
            sample_both_zero, 1.0, sample_rms_a / np.maximum(sample_rms_b, eps_f)
        )

        off_target_metrics: dict[str, Any] | None = None
        if target_bases is not None:
            q_tgt = target_bases[idx_l]
            u_off = _sample_unit_directions_f64(
                m_dirs, d_m, rng_off, orth_basis=q_tgt, eps=eps_f
            )
            off_eval = _evaluate_slice_variance_metrics(
                xb,
                xa,
                u_off,
                q_sorted=q_sorted,
                q_keys=q_keys,
                min_q_key=min_q_key,
                ddof=ddof_i,
                collapse_ratio_floor=floor_f,
                eps=eps_f,
            )
            off_target_metrics = {"target_rank": int(q_tgt.shape[0]), **off_eval}

        active_min_q_ratio = (
            off_target_metrics["min_quantile_slice_var_ratio"]
            if off_target_metrics is not None
            else sv_metrics["min_quantile_slice_var_ratio"]
        )
        collapse_flag = bool(active_min_q_ratio < floor_f)
        rms_flag = bool(abs(rms_rel_drift) > rms_tol_f)

        layers_out.append(
            {
                "layer": lk,
                "n_samples": n_s,
                "d_model": d_m,
                **sv_metrics,
                "rms_before": rms_b,
                "rms_after": rms_a,
                "rms_drift": rms_drift,
                "rms_rel_drift": rms_rel_drift,
                "rms_ratio": rms_ratio,
                "min_sample_rms_ratio": float(np.min(sample_rms_ratios)),
                "max_sample_rms_ratio": float(np.max(sample_rms_ratios)),
                "off_target": off_target_metrics,
                "off_target_collapse_detected": collapse_flag,
                "rms_drift_exceeded": rms_flag,
                "passed": bool(not collapse_flag and not rms_flag),
            }
        )

    worst_q_row = min(layers_out, key=lambda r: r["min_quantile_slice_var_ratio"])
    max_rms_row = max(layers_out, key=lambda r: abs(r["rms_rel_drift"]))
    collapsed_layers = [r["layer"] for r in layers_out if r["off_target_collapse_detected"]]
    rms_drift_layers = [r["layer"] for r in layers_out if r["rms_drift_exceeded"]]
    worst_off_target_min_q: float | None = None
    if target_bases is not None:
        worst_off_target_min_q = float(
            min(
                r["off_target"]["min_quantile_slice_var_ratio"]
                for r in layers_out
                if r["off_target"] is not None
            )
        )

    any_collapse = len(collapsed_layers) > 0
    any_rms_drift = len(rms_drift_layers) > 0
    return {
        "schema": "dsc_svreg_profile_v1",
        "contains_raw_text": False,
        "n_layers": len(layers_out),
        "n_samples": min(r["n_samples"] for r in layers_out),
        "n_directions": m_dirs,
        "seed": int(seed),
        "ddof": ddof_i,
        "quantiles": list(q_sorted),
        "min_quantile": round(min_q, 8),
        "min_quantile_key": min_q_key,
        "collapse_ratio_floor": floor_f,
        "rms_drift_tol": rms_tol_f,
        "share_directions_across_layers": bool(share_directions_across_layers),
        "has_target_subspace": target_bases is not None,
        "summary": {
            "worst_min_quantile_slice_var_ratio": float(
                worst_q_row["min_quantile_slice_var_ratio"]
            ),
            "worst_min_quantile_layer": worst_q_row["layer"],
            "mean_min_quantile_slice_var_ratio": float(
                np.mean([r["min_quantile_slice_var_ratio"] for r in layers_out])
            ),
            "worst_min_slice_var_ratio": float(
                min(r["min_slice_var_ratio"] for r in layers_out)
            ),
            "worst_min_quantile_marginal_var_ratio": float(
                min(r["min_quantile_marginal_var_ratio"] for r in layers_out)
            ),
            "worst_scale_normalized_min_quantile_var_ratio": float(
                min(r["scale_normalized_min_quantile_var_ratio"] for r in layers_out)
            ),
            "max_svreg_std_floor_hinge": float(
                max(r["svreg_std_floor_hinge"] for r in layers_out)
            ),
            "max_collapsed_slice_fraction": float(
                max(r["collapsed_slice_fraction"] for r in layers_out)
            ),
            "max_abs_rms_drift": float(max(abs(r["rms_drift"]) for r in layers_out)),
            "max_abs_rms_rel_drift": float(max(abs(r["rms_rel_drift"]) for r in layers_out)),
            "max_rms_drift_layer": max_rms_row["layer"],
            "min_rms_ratio": float(min(r["rms_ratio"] for r in layers_out)),
            "max_rms_ratio": float(max(r["rms_ratio"] for r in layers_out)),
            "worst_off_target_min_quantile_slice_var_ratio": worst_off_target_min_q,
            "n_collapsed_layers": len(collapsed_layers),
            "n_rms_drift_layers": len(rms_drift_layers),
            "collapsed_layers": collapsed_layers,
            "rms_drift_layers": rms_drift_layers,
            "off_target_collapse_detected": any_collapse,
            "rms_drift_exceeded": any_rms_drift,
            "passed": bool(not any_collapse and not any_rms_drift),
        },
        "layers": layers_out,
    }


_FALLBACK_KEY_RE = re.compile(r"^(?P<profile>.+)\.layer\.(?P<layer>\d+)\.(?P<kind>basis|vector)$")
_FORBIDDEN_PICKLE_EXTS = {".pkl", ".pickle", ".pt", ".pth", ".bin"}


def _check_safetensors_path(path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    if p.suffix.lower() in _FORBIDDEN_PICKLE_EXTS:
        raise ValueError(
            f"pickle/torch-archive steering profile {p.name!r} is forbidden; use .safetensors"
        )
    return p


def save_steering_profiles_safetensors(
    path: str | os.PathLike[str],
    profiles: Mapping[str, Mapping[int, LayerSteering]],
    *,
    extra_metadata: Mapping[str, str] | None = None,
) -> Path:
    """Serialize named per-layer `LayerSteering` profiles into one zero-pickle `.safetensors` file."""
    from safetensors.torch import save_file

    out_path = _check_safetensors_path(path)
    if not profiles:
        raise ValueError("profiles mapping must be non-empty")

    tensors: dict[str, Tensor] = {}
    manifest_profiles: dict[str, Any] = {}
    with torch.inference_mode(False):
        for p_idx, (profile_name, layer_map) in enumerate(sorted(profiles.items())):
            name = str(profile_name).strip()
            if not name:
                raise ValueError("steering profile name must be non-empty")
            if not layer_map:
                raise ValueError(f"steering profile {name!r} has no layers")
            layers_meta: dict[str, Any] = {}
            for raw_layer, ls in sorted(layer_map.items(), key=lambda kv: int(kv[0])):
                li = int(raw_layer)
                if li < 0:
                    raise ValueError(f"layer index must be >= 0, got {li}")
                b_key: str | None = None
                v_key: str | None = None
                if ls.basis_f64 is not None:
                    b_key = f"p{p_idx}.layer.{li}.basis"
                    tensors[b_key] = torch.from_numpy(np.array(ls.basis_f64, dtype=np.float64, copy=True))
                if ls.vector_f64 is not None:
                    v_key = f"p{p_idx}.layer.{li}.vector"
                    tensors[v_key] = torch.from_numpy(np.array(ls.vector_f64, dtype=np.float64, copy=True))
                if b_key is None and v_key is None:
                    raise ValueError(f"profile {name!r} layer {li} has neither basis nor vector")
                layers_meta[str(li)] = {
                    "beta": float(ls.beta),
                    "alpha": float(ls.alpha),
                    "basis_key": b_key,
                    "vector_key": v_key,
                }
            manifest_profiles[name] = {"layers": layers_meta}

    meta: dict[str, str] = {
        "emberserve_steering_v1": json.dumps(
            {"schema": "emberserve_steering_v1", "profiles": manifest_profiles},
            sort_keys=True,
        )
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            if k != "emberserve_steering_v1":
                meta[str(k)] = str(v)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path), metadata=meta)
    return out_path


def load_steering_profiles_safetensors(
    path: str | os.PathLike[str],
) -> dict[str, dict[int, LayerSteering]]:
    """Load named per-layer `LayerSteering` profiles from a zero-pickle `.safetensors` file."""
    from safetensors import safe_open

    in_path = _check_safetensors_path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"steering profiles file not found: {in_path}")

    out: dict[str, dict[int, LayerSteering]] = {}
    with torch.inference_mode(False), safe_open(str(in_path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        raw_manifest = meta.get("emberserve_steering_v1")
        if raw_manifest:
            parsed = json.loads(raw_manifest)
            prof_map = parsed.get("profiles", {})
            for prof_name, p_entry in prof_map.items():
                layers_dict: dict[int, LayerSteering] = {}
                for li_str, l_entry in p_entry.get("layers", {}).items():
                    li = int(li_str)
                    b_key = l_entry.get("basis_key")
                    v_key = l_entry.get("vector_key")
                    basis = f.get_tensor(b_key) if b_key else None
                    vector = f.get_tensor(v_key) if v_key else None
                    layers_dict[li] = LayerSteering(
                        basis=basis,
                        beta=float(l_entry.get("beta", 1.0)),
                        vector=vector,
                        alpha=float(l_entry.get("alpha", 1.0)),
                    )
                if layers_dict:
                    out[str(prof_name)] = layers_dict
            return out

        grouped: dict[str, dict[int, dict[str, Tensor]]] = {}
        for tkey in f.keys():
            m = _FALLBACK_KEY_RE.match(tkey)
            if m is None:
                raise ValueError(
                    f"unrecognized steering tensor key {tkey!r} (expected '<profile>.layer.<L>.basis|vector')"
                )
            prof = m.group("profile")
            li = int(m.group("layer"))
            kind = m.group("kind")
            grouped.setdefault(prof, {}).setdefault(li, {})[kind] = f.get_tensor(tkey)

        for prof_name, by_layer in sorted(grouped.items()):
            layers_dict = {}
            for li, parts in sorted(by_layer.items()):
                beta = float(meta.get(f"{prof_name}.layer.{li}.beta", "1.0"))
                alpha = float(meta.get(f"{prof_name}.layer.{li}.alpha", "1.0"))
                layers_dict[li] = LayerSteering(
                    basis=parts.get("basis"),
                    beta=beta,
                    vector=parts.get("vector"),
                    alpha=alpha,
                )
            out[prof_name] = layers_dict
    return out


__all__ = [
    "BatchSteeringPlan",
    "LayerSteering",
    "SubspaceSteeringSpec",
    "compute_svreg_profile",
    "load_steering_profiles_safetensors",
    "orthonormal_basis_f64",
    "save_steering_profiles_safetensors",
]
