"""HostKVCache: L2 pinned Host-DRAM KV block tier with async layer-pipelined prefetch.

Pairs with `PagedKVCache` or `PagedLatentCache` (L1 GPU HBM). Physical L2 block ids
`[0, num_blocks)` are managed by `PrefixCache` / `BlockManager`.

On CUDA:
* Host storage is allocated once with `pin_memory=True` (outside `InferenceMode` so buffers
  remain mutable from both `@torch.inference_mode()` steps and eager `step_logits` calls).
* `kv_prefetch_stream` transfers L2 -> L1 blocks per layer and records `_h2d_events[layer]`.
  `PagedKVCache.write(layer, ...)` calls the installed wait callback so `compute_stream`
  waits only on `_h2d_events[layer]` while `kv_prefetch_stream` continues transferring
  layers `layer + 1 .. L - 1` concurrently.
* `host_kv_dtype="fp8"` stores 1-byte `float8_e4m3fn` payloads in pinned host DRAM using
  channel-centered Key/Latent residuals (`fp16` per-block channel mean + `fp16` scale) and
  per-token-head Value `fp16` scales (~50.8% of FP16 bytes at `block_size=256`), coalescing
  host DMA runs and executing fused `float16` `addcmul` dequantization per layer without
  `float32` intermediate HBM traffic.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Union

import torch
from torch import Tensor

from emberserve.config import ModelConfig
from emberserve.kv.cache import PagedKVCache, PagedLatentCache

L1Cache = Union[PagedKVCache, PagedLatentCache]
FP8_E4M3_MAX = 448.0
INV_FP8_E4M3_MAX = 1.0 / 448.0
# Normal float16 minimum is 2^-14 ~= 6.10e-5; 6.5e-5 avoids subnormal underflow while
# preserving values down to 6.5e-5 * 2^-9 ~= 1.27e-7 via float8_e4m3fn subnormals.
FP16_SCALE_FLOOR = 6.5e-5
DIRECT_RUN_THRESHOLD = 4


def coalesce_block_runs(pairs: list[tuple[int, int]]) -> list[tuple[int, int, int]]:
    """Collapse `[(src, dst), ...]` into contiguous `(src_start, dst_start, count)` runs."""
    if not pairs:
        return []
    dedup: dict[int, int] = {}
    for src, dst in pairs:
        dedup[dst] = src
    ordered = [(src, dst) for dst, src in dedup.items()]
    runs: list[tuple[int, int, int]] = []
    s0, d0 = ordered[0]
    cnt = 1
    for src, dst in ordered[1:]:
        if src == s0 + cnt and dst == d0 + cnt:
            cnt += 1
        else:
            runs.append((s0, d0, cnt))
            s0, d0, cnt = src, dst, 1
    runs.append((s0, d0, cnt))
    return runs


def _coalesce_1d_runs(indices: list[int]) -> list[tuple[int, int, int]]:
    """Collapse `indices` into `(batch_offset, index_start, count)` contiguous runs."""
    if not indices:
        return []
    runs: list[tuple[int, int, int]] = []
    off0 = 0
    v0 = indices[0]
    cnt = 1
    for i in range(1, len(indices)):
        if indices[i] == v0 + cnt:
            cnt += 1
        else:
            runs.append((off0, v0, cnt))
            off0 = i
            v0 = indices[i]
            cnt = 1
    runs.append((off0, v0, cnt))
    return runs


def _resolve_host_dtype(host_kv_dtype: str, l1_dtype: torch.dtype) -> tuple[torch.dtype, bool]:
    key = host_kv_dtype.lower()
    if key in ("auto", "same"):
        return l1_dtype, False
    if key in ("fp16", "float16"):
        return torch.float16, False
    if key in ("bf16", "bfloat16"):
        return torch.bfloat16, False
    if key in ("fp32", "float32"):
        return torch.float32, False
    if key in ("fp8", "fp8_e4m3", "float8_e4m3fn"):
        return torch.float8_e4m3fn, True
    raise ValueError(f"unsupported host_kv_dtype {host_kv_dtype!r}")


@dataclass
class _TransferPlan:
    n_blocks: int
    direct_runs: list[tuple[int, int, int]]
    host_runs: list[tuple[int, int, int]]  # (batch_off, host_start, count)
    dev_contig_start: int | None           # int start if device indices form 1 ascending run
    dev_idx: Tensor | None                 # [n_blocks] int64 on device (or CPU when !pin)


class HostKVCache:
    """Pinned Host-DRAM L2 block storage + dedicated H2D/D2H copy streams."""

    def __init__(
        self,
        config: ModelConfig,
        num_blocks: int,
        block_size: int,
        l1_device: str | torch.device,
        l1_dtype: torch.dtype,
        host_kv_dtype: str = "auto",
        *,
        pin_memory: bool | None = None,
        force_pin_failure: bool = False,
    ) -> None:
        assert num_blocks > 0 and block_size > 0, (num_blocks, block_size)
        self.config = config
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.l1_device = torch.device(l1_device)
        self.l1_dtype = l1_dtype
        self.storage_dtype, self.is_fp8 = _resolve_host_dtype(host_kv_dtype, l1_dtype)
        self.num_layers = config.num_hidden_layers
        self.is_mla = config.mla is not None
        self._force_pin_failure = bool(force_pin_failure)
        if pin_memory is not None:
            self.pin = bool(pin_memory)
        elif self._force_pin_failure:
            self.pin = True
        else:
            self.pin = self.l1_device.type == "cuda" and torch.cuda.is_available()
        self.pin_requested: bool = self.pin
        self.pin_fallback_unpinned: bool = False
        # Per-channel Key/Latent scaling across tokens when block_size >= 8 (smaller metadata
        # and immune to channel bias + token-0 sink outliers); per-token scaling for tiny blocks.
        self.key_amax_dim = 1 if block_size >= 8 else -1
        # Native 2-byte metadata dtype matching L1 when fp16/bf16 so fused addcmul avoids casts.
        self.meta_dtype = (
            l1_dtype if l1_dtype in (torch.float16, torch.bfloat16) else torch.float16
        )

        if self.is_mla:
            assert config.mla is not None
            self.latent_dim = config.mla.latent_dim
        else:
            self.num_kv_heads = config.num_key_value_heads
            self.head_dim = config.head_dim

        self._clear_host_slabs()
        with torch.inference_mode(False):
            try:
                self._allocate_host_slabs()
            except (RuntimeError, MemoryError, OSError) as exc:
                if not self.pin:
                    raise
                self._clear_host_slabs()
                warnings.warn(
                    f"HostKVCache pinned host allocation failed ({exc}); falling back to "
                    "pageable host DRAM (pin_memory=False). Increase RLIMIT_MEMLOCK (ulimit -l) "
                    "for async pinned DMA.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.pin = False
                self.pin_fallback_unpinned = True
                self._allocate_host_slabs()

        self.kv_prefetch_stream: torch.cuda.Stream | None = None
        self.kv_d2h_stream: torch.cuda.Stream | None = None
        self._h2d_events: list[torch.cuda.Event] = []
        self._d2h_done_event: torch.cuda.Event | None = None
        self._compute_ready_event: torch.cuda.Event | None = None
        if self.pin and self.l1_device.type == "cuda" and torch.cuda.is_available():
            self.kv_prefetch_stream = torch.cuda.Stream(device=self.l1_device)
            self.kv_d2h_stream = torch.cuda.Stream(device=self.l1_device)
            self._h2d_events = [
                torch.cuda.Event(enable_timing=False) for _ in range(self.num_layers)
            ]
            self._d2h_done_event = torch.cuda.Event(enable_timing=False)
            self._compute_ready_event = torch.cuda.Event(enable_timing=False)

        # Device staging & non-blocking index ring buffers (allocated outside InferenceMode).
        self._fp8_stage_k: Tensor | None = None
        self._fp8_stage_v: Tensor | None = None
        self._fp8_stage_km: Tensor | None = None
        self._fp8_stage_ks: Tensor | None = None
        self._fp8_stage_vs: Tensor | None = None
        self._deq_stage_k: Tensor | None = None
        self._deq_stage_v: Tensor | None = None
        self._val_stage_a: Tensor | None = None
        self._val_stage_b: Tensor | None = None

        self._h2d_pin_ring: list[Tensor] = []
        self._d2h_pin_ring: list[Tensor] = []
        self._h2d_ring_slot = 0
        self._d2h_ring_slot = 0
        self._h2d_dev_idx: Tensor | None = None
        self._d2h_dev_idx: Tensor | None = None

        # Per-step prefetch tracking & telemetry.
        self._awaited: list[bool] = [False] * self.num_layers
        self.last_pipelined_layers: list[int] = []
        self.last_prefetch_was_pipelined = False
        self.h2d_blocks_copied = 0
        self.d2h_blocks_copied = 0
        self.h2d_bytes_copied = 0
        self.d2h_bytes_copied = 0
        self.prefetch_steps = 0
        self.pipelined_prefetch_steps = 0
        self.bulk_prefetch_steps = 0
        self.spill_steps = 0

    def _clear_host_slabs(self) -> None:
        self.latent_host: list[Tensor] = []
        self.latent_mean: list[Tensor] = []
        self.latent_scale: list[Tensor] = []
        self.k_host: list[Tensor] = []
        self.v_host: list[Tensor] = []
        self.k_mean: list[Tensor] = []
        self.k_scale: list[Tensor] = []
        self.v_scale: list[Tensor] = []

    def _alloc_host_slab(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        fill_one: bool = False,
    ) -> Tensor:
        if self.pin and self._force_pin_failure:
            raise RuntimeError("cudaErrorMemoryAllocation: simulated RLIMIT_MEMLOCK failure")
        fn = torch.ones if fill_one else torch.zeros
        return fn(shape, dtype=dtype, pin_memory=self.pin)

    def _allocate_host_slabs(self) -> None:
        num_blocks = self.num_blocks
        block_size = self.block_size
        if self.is_mla:
            shape = (num_blocks, block_size, self.latent_dim)
            self.latent_host = [
                self._alloc_host_slab(shape, self.storage_dtype)
                for _ in range(self.num_layers)
            ]
            if self.is_fp8:
                m_shape = (num_blocks, 1, self.latent_dim)
                s_shape = (
                    (num_blocks, 1, self.latent_dim)
                    if self.key_amax_dim == 1
                    else (num_blocks, block_size, 1)
                )
                self.latent_mean = [
                    self._alloc_host_slab(m_shape, self.meta_dtype)
                    for _ in range(self.num_layers)
                ]
                self.latent_scale = [
                    self._alloc_host_slab(s_shape, self.meta_dtype, fill_one=True)
                    for _ in range(self.num_layers)
                ]
        else:
            shape = (num_blocks, block_size, self.num_kv_heads, self.head_dim)
            self.k_host = [
                self._alloc_host_slab(shape, self.storage_dtype)
                for _ in range(self.num_layers)
            ]
            self.v_host = [
                self._alloc_host_slab(shape, self.storage_dtype)
                for _ in range(self.num_layers)
            ]
            if self.is_fp8:
                km_shape = (num_blocks, 1, self.num_kv_heads, self.head_dim)
                ks_shape = (
                    (num_blocks, 1, self.num_kv_heads, self.head_dim)
                    if self.key_amax_dim == 1
                    else (num_blocks, block_size, self.num_kv_heads, 1)
                )
                vs_shape = (num_blocks, block_size, self.num_kv_heads, 1)
                self.k_mean = [
                    self._alloc_host_slab(km_shape, self.meta_dtype)
                    for _ in range(self.num_layers)
                ]
                self.k_scale = [
                    self._alloc_host_slab(ks_shape, self.meta_dtype, fill_one=True)
                    for _ in range(self.num_layers)
                ]
                self.v_scale = [
                    self._alloc_host_slab(vs_shape, self.meta_dtype, fill_one=True)
                    for _ in range(self.num_layers)
                ]

    def memory_bytes(self) -> int:
        tensors = (
            self.k_host
            + self.v_host
            + self.latent_host
            + self.k_mean
            + self.latent_mean
            + self.k_scale
            + self.v_scale
            + self.latent_scale
        )
        return sum(t.numel() * t.element_size() for t in tensors)

    def bytes_per_block_all_layers(self) -> int:
        return self.memory_bytes() // self.num_blocks

    def _ensure_index_buffers(self, need_blocks: int, *, is_h2d: bool) -> tuple[Tensor, Tensor]:
        cap = max(need_blocks, 64)
        if is_h2d:
            if not self._h2d_pin_ring or self._h2d_pin_ring[0].numel() < need_blocks:
                with torch.inference_mode(False):
                    self._h2d_pin_ring = [
                        torch.empty(cap, dtype=torch.long, pin_memory=self.pin)
                        for _ in range(4)
                    ]
                    self._h2d_dev_idx = torch.empty(
                        cap, dtype=torch.long, device=self.l1_device
                    )
            slot = self._h2d_ring_slot
            self._h2d_ring_slot = (slot + 1) & 3
            assert self._h2d_dev_idx is not None
            return self._h2d_pin_ring[slot], self._h2d_dev_idx
        if not self._d2h_pin_ring or self._d2h_pin_ring[0].numel() < need_blocks:
            with torch.inference_mode(False):
                self._d2h_pin_ring = [
                    torch.empty(cap, dtype=torch.long, pin_memory=self.pin)
                    for _ in range(4)
                ]
                self._d2h_dev_idx = torch.empty(cap, dtype=torch.long, device=self.l1_device)
        slot = self._d2h_ring_slot
        self._d2h_ring_slot = (slot + 1) & 3
        assert self._d2h_dev_idx is not None
        return self._d2h_pin_ring[slot], self._d2h_dev_idx

    def _ensure_h2d_stage(self, need_blocks: int, *, need_val_stage: bool) -> None:
        if not self.pin:
            return
        cap = max(need_blocks, 16)
        if self.is_fp8:
            if self._fp8_stage_k is not None and self._fp8_stage_k.shape[0] >= need_blocks:
                return
            with torch.inference_mode(False):
                if self.is_mla:
                    shape = (cap, self.block_size, self.latent_dim)
                    s_shape = (
                        (cap, 1, self.latent_dim)
                        if self.key_amax_dim == 1
                        else (cap, self.block_size, 1)
                    )
                    self._fp8_stage_k = torch.empty(
                        shape, dtype=torch.float8_e4m3fn, device=self.l1_device
                    )
                    self._fp8_stage_km = torch.empty(
                        (cap, 1, self.latent_dim),
                        dtype=self.meta_dtype,
                        device=self.l1_device,
                    )
                    self._fp8_stage_ks = torch.empty(
                        s_shape, dtype=self.meta_dtype, device=self.l1_device
                    )
                    self._deq_stage_k = torch.empty(
                        shape, dtype=self.l1_dtype, device=self.l1_device
                    )
                else:
                    shape = (cap, self.block_size, self.num_kv_heads, self.head_dim)
                    km_shape = (cap, 1, self.num_kv_heads, self.head_dim)
                    ks_shape = (
                        (cap, 1, self.num_kv_heads, self.head_dim)
                        if self.key_amax_dim == 1
                        else (cap, self.block_size, self.num_kv_heads, 1)
                    )
                    vs_shape = (cap, self.block_size, self.num_kv_heads, 1)
                    self._fp8_stage_k = torch.empty(
                        shape, dtype=torch.float8_e4m3fn, device=self.l1_device
                    )
                    self._fp8_stage_v = torch.empty(
                        shape, dtype=torch.float8_e4m3fn, device=self.l1_device
                    )
                    self._fp8_stage_km = torch.empty(
                        km_shape, dtype=self.meta_dtype, device=self.l1_device
                    )
                    self._fp8_stage_ks = torch.empty(
                        ks_shape, dtype=self.meta_dtype, device=self.l1_device
                    )
                    self._fp8_stage_vs = torch.empty(
                        vs_shape, dtype=self.meta_dtype, device=self.l1_device
                    )
                    self._deq_stage_k = torch.empty(
                        shape, dtype=self.l1_dtype, device=self.l1_device
                    )
                    self._deq_stage_v = torch.empty(
                        shape, dtype=self.l1_dtype, device=self.l1_device
                    )
        elif need_val_stage:
            if self._val_stage_a is not None and self._val_stage_a.shape[0] >= need_blocks:
                return
            with torch.inference_mode(False):
                if self.is_mla:
                    self._val_stage_a = torch.empty(
                        (cap, self.block_size, self.latent_dim),
                        dtype=self.storage_dtype,
                        device=self.l1_device,
                    )
                else:
                    shape = (cap, self.block_size, self.num_kv_heads, self.head_dim)
                    self._val_stage_a = torch.empty(
                        shape, dtype=self.storage_dtype, device=self.l1_device
                    )
                    self._val_stage_b = torch.empty(
                        shape, dtype=self.storage_dtype, device=self.l1_device
                    )

    def _build_d2h_plan(self, pairs: list[tuple[int, int]]) -> _TransferPlan | None:
        if not pairs:
            return None
        dedup: dict[int, int] = {}
        for l1_src, l2_dst in pairs:
            dedup[l2_dst] = l1_src
        clean = [(src, dst) for dst, src in dedup.items()]
        direct_runs = coalesce_block_runs(clean)
        n = len(clean)

        by_host = sorted(clean, key=lambda p: p[1])
        dev_srcs = [p[0] for p in by_host]
        host_dsts = [p[1] for p in by_host]
        host_runs = _coalesce_1d_runs(host_dsts)
        dev_runs = _coalesce_1d_runs(dev_srcs)
        dev_contig_start = dev_runs[0][1] if len(dev_runs) == 1 else None

        need_gather = (
            self.is_fp8
            or self.storage_dtype != self.l1_dtype
            or len(direct_runs) > DIRECT_RUN_THRESHOLD
        )
        dev_idx: Tensor | None = None
        if need_gather and dev_contig_start is None:
            if self.pin:
                pin_buf, dev_buf = self._ensure_index_buffers(n, is_h2d=False)
                pin_buf.numpy()[:n] = dev_srcs
                dev_idx = dev_buf[:n]
                dev_idx.copy_(pin_buf[:n], non_blocking=True)
            else:
                dev_idx = torch.tensor(dev_srcs, dtype=torch.long, device=self.l1_device)

        return _TransferPlan(
            n_blocks=n,
            direct_runs=direct_runs,
            host_runs=host_runs,
            dev_contig_start=dev_contig_start,
            dev_idx=dev_idx,
        )

    def _build_h2d_plan(self, pairs: list[tuple[int, int]]) -> _TransferPlan | None:
        if not pairs:
            return None
        dedup: dict[int, int] = {}
        for l2_src, l1_dst in pairs:
            dedup[l1_dst] = l2_src
        clean = [(src, dst) for dst, src in dedup.items()]
        direct_runs = coalesce_block_runs(clean)
        n = len(clean)

        by_host = sorted(clean, key=lambda p: p[0])
        host_srcs = [p[0] for p in by_host]
        dev_dsts = [p[1] for p in by_host]
        host_runs = _coalesce_1d_runs(host_srcs)
        dev_runs = _coalesce_1d_runs(dev_dsts)
        dev_contig_start = dev_runs[0][1] if len(dev_runs) == 1 else None

        need_stage = (
            self.is_fp8
            or self.storage_dtype != self.l1_dtype
            or len(direct_runs) > DIRECT_RUN_THRESHOLD
        )
        if self.pin:
            self._ensure_h2d_stage(n, need_val_stage=(not self.is_fp8 and need_stage))
        dev_idx: Tensor | None = None
        if need_stage and dev_contig_start is None:
            if self.pin:
                pin_buf, dev_buf = self._ensure_index_buffers(n, is_h2d=True)
                pin_buf.numpy()[:n] = dev_dsts
                dev_idx = dev_buf[:n]
                dev_idx.copy_(pin_buf[:n], non_blocking=True)
            else:
                dev_idx = torch.tensor(dev_dsts, dtype=torch.long, device=self.l1_device)

        return _TransferPlan(
            n_blocks=n,
            direct_runs=direct_runs,
            host_runs=host_runs,
            dev_contig_start=dev_contig_start,
            dev_idx=dev_idx,
        )

    def _copy_tensor_d2h(
        self,
        dev_t: Tensor,
        host_t: Tensor,
        plan: _TransferPlan,
        *,
        host_s: Tensor | None = None,
        host_m: Tensor | None = None,
        amax_dim: int = -1,
    ) -> None:
        if (
            not self.is_fp8
            and dev_t.dtype == self.storage_dtype
            and len(plan.direct_runs) <= DIRECT_RUN_THRESHOLD
        ):
            for s0, d0, cnt in plan.direct_runs:
                host_t[d0 : d0 + cnt].copy_(dev_t[s0 : s0 + cnt], non_blocking=self.pin)
            return

        n = plan.n_blocks
        if plan.dev_contig_start is not None:
            s0 = plan.dev_contig_start
            src_batch = dev_t[s0 : s0 + n]
        else:
            assert plan.dev_idx is not None
            src_batch = dev_t.index_select(0, plan.dev_idx)

        if not self.is_fp8:
            src_cast = (
                src_batch
                if src_batch.dtype == self.storage_dtype
                else src_batch.to(self.storage_dtype)
            )
            for boff, hd0, cnt in plan.host_runs:
                host_t[hd0 : hd0 + cnt].copy_(
                    src_cast[boff : boff + cnt], non_blocking=self.pin
                )
            return

        assert host_s is not None
        # Compute in native 16-bit on CUDA when possible to avoid 2x float32 HBM expansion.
        work_dt = (
            src_batch.dtype
            if src_batch.dtype in (torch.float16, torch.bfloat16)
            else torch.float32
        )
        sb = src_batch if src_batch.dtype == work_dt else src_batch.to(work_dt)
        if host_m is not None:
            mu_w = sb.mean(dim=1, keepdim=True, dtype=torch.float32).to(work_dt)
            res = sb - mu_w
            mu = mu_w if mu_w.dtype == self.meta_dtype else mu_w.to(self.meta_dtype)
        else:
            mu = None
            res = sb
        sc_w = (res.abs().amax(dim=amax_dim, keepdim=True) * INV_FP8_E4M3_MAX).clamp_min(
            FP16_SCALE_FLOOR
        )
        q = (res / sc_w).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        scale = sc_w if sc_w.dtype == self.meta_dtype else sc_w.to(self.meta_dtype)
        for boff, hd0, cnt in plan.host_runs:
            host_t[hd0 : hd0 + cnt].copy_(q[boff : boff + cnt], non_blocking=self.pin)
            host_s[hd0 : hd0 + cnt].copy_(scale[boff : boff + cnt], non_blocking=self.pin)
            if host_m is not None and mu is not None:
                host_m[hd0 : hd0 + cnt].copy_(mu[boff : boff + cnt], non_blocking=self.pin)

    def _scatter_to_device(self, dev_t: Tensor, batch: Tensor, plan: _TransferPlan) -> None:
        if plan.dev_contig_start is not None:
            d0 = plan.dev_contig_start
            dev_t[d0 : d0 + plan.n_blocks].copy_(batch)
        else:
            assert plan.dev_idx is not None
            dev_t.index_copy_(0, plan.dev_idx, batch)

    def _copy_tensor_h2d(
        self,
        host_t: Tensor,
        dev_t: Tensor,
        plan: _TransferPlan,
        *,
        host_s: Tensor | None = None,
        host_m: Tensor | None = None,
        stage_q: Tensor | None = None,
        stage_s: Tensor | None = None,
        stage_m: Tensor | None = None,
        deq_stage: Tensor | None = None,
        stage_val: Tensor | None = None,
    ) -> None:
        if (
            not self.is_fp8
            and dev_t.dtype == self.storage_dtype
            and len(plan.direct_runs) <= DIRECT_RUN_THRESHOLD
        ):
            for s0, d0, cnt in plan.direct_runs:
                dev_t[d0 : d0 + cnt].copy_(host_t[s0 : s0 + cnt], non_blocking=self.pin)
            return

        n = plan.n_blocks
        if not self.is_fp8:
            if self.pin:
                assert stage_val is not None
                sv = stage_val[:n]
                for boff, hs0, cnt in plan.host_runs:
                    sv[boff : boff + cnt].copy_(host_t[hs0 : hs0 + cnt], non_blocking=True)
                cast_v = sv if sv.dtype == dev_t.dtype else sv.to(dev_t.dtype)
                self._scatter_to_device(dev_t, cast_v, plan)
            else:
                for s0, d0, cnt in plan.direct_runs:
                    dev_t[d0 : d0 + cnt].copy_(host_t[s0 : s0 + cnt].to(dev_t.dtype))
            return

        assert host_s is not None
        if self.pin:
            assert stage_q is not None and stage_s is not None and deq_stage is not None
            sq = stage_q[:n]
            ss = stage_s[:n]
            sm = stage_m[:n] if (host_m is not None and stage_m is not None) else None
            for boff, hs0, cnt in plan.host_runs:
                sq[boff : boff + cnt].copy_(host_t[hs0 : hs0 + cnt], non_blocking=True)
                ss[boff : boff + cnt].copy_(host_s[hs0 : hs0 + cnt], non_blocking=True)
                if sm is not None and host_m is not None:
                    sm[boff : boff + cnt].copy_(host_m[hs0 : hs0 + cnt], non_blocking=True)
            dt = dev_t.dtype
            ss_dt = ss if ss.dtype == dt else ss.to(dt)
            out_target = (
                dev_t[plan.dev_contig_start : plan.dev_contig_start + n]
                if plan.dev_contig_start is not None
                else deq_stage[:n]
            )
            if sm is not None:
                sm_dt = sm if sm.dtype == dt else sm.to(dt)
                torch.addcmul(sm_dt, sq.to(dt), ss_dt, out=out_target)
            else:
                torch.mul(sq.to(dt), ss_dt, out=out_target)
            if plan.dev_contig_start is None:
                assert plan.dev_idx is not None
                dev_t.index_copy_(0, plan.dev_idx, out_target)
        else:
            for s0, d0, cnt in plan.direct_runs:
                dt = dev_t.dtype
                hq = host_t[s0 : s0 + cnt].to(dt)
                hs = host_s[s0 : s0 + cnt].to(dt)
                if host_m is not None:
                    deq = torch.addcmul(host_m[s0 : s0 + cnt].to(dt), hq, hs)
                else:
                    deq = hq * hs
                dev_t[d0 : d0 + cnt].copy_(deq)

    def _copy_layer_h2d(
        self, l1_cache: L1Cache, layer_idx: int, plan: _TransferPlan
    ) -> None:
        if self.is_mla:
            assert isinstance(l1_cache, PagedLatentCache)
            hs = self.latent_scale[layer_idx] if self.is_fp8 else None
            hm = self.latent_mean[layer_idx] if self.is_fp8 else None
            self._copy_tensor_h2d(
                self.latent_host[layer_idx],
                l1_cache.latent[layer_idx],
                plan,
                host_s=hs,
                host_m=hm,
                stage_q=self._fp8_stage_k,
                stage_s=self._fp8_stage_ks,
                stage_m=self._fp8_stage_km,
                deq_stage=self._deq_stage_k,
                stage_val=self._val_stage_a,
            )
        else:
            assert isinstance(l1_cache, PagedKVCache)
            ks = self.k_scale[layer_idx] if self.is_fp8 else None
            km = self.k_mean[layer_idx] if self.is_fp8 else None
            vs = self.v_scale[layer_idx] if self.is_fp8 else None
            self._copy_tensor_h2d(
                self.k_host[layer_idx],
                l1_cache.k_cache[layer_idx],
                plan,
                host_s=ks,
                host_m=km,
                stage_q=self._fp8_stage_k,
                stage_s=self._fp8_stage_ks,
                stage_m=self._fp8_stage_km,
                deq_stage=self._deq_stage_k,
                stage_val=self._val_stage_a,
            )
            self._copy_tensor_h2d(
                self.v_host[layer_idx],
                l1_cache.v_cache[layer_idx],
                plan,
                host_s=vs,
                host_m=None,
                stage_q=self._fp8_stage_v,
                stage_s=self._fp8_stage_vs,
                stage_m=None,
                deq_stage=self._deq_stage_v,
                stage_val=self._val_stage_b,
            )

    def spill_blocks(
        self,
        l1_cache: L1Cache,
        pairs: list[tuple[int, int]],
        *,
        block_overwrite_guard: bool = True,
    ) -> None:
        """Copy `[(l1_src, l2_dst), ...]` from L1 to L2 across all layers.

        When `block_overwrite_guard` is True, GPU compute and H2D prefetch streams wait on
        the D2H completion event before overwriting recycled `l1_src` blocks (device-side
        event wait only, no host synchronization).
        """
        if not pairs:
            return

        def _do_copy() -> int:
            plan = self._build_d2h_plan(pairs)
            if plan is None:
                return 0
            for layer_idx in range(self.num_layers):
                if self.is_mla:
                    assert isinstance(l1_cache, PagedLatentCache)
                    hs = self.latent_scale[layer_idx] if self.is_fp8 else None
                    hm = self.latent_mean[layer_idx] if self.is_fp8 else None
                    self._copy_tensor_d2h(
                        l1_cache.latent[layer_idx],
                        self.latent_host[layer_idx],
                        plan,
                        host_s=hs,
                        host_m=hm,
                        amax_dim=self.key_amax_dim,
                    )
                else:
                    assert isinstance(l1_cache, PagedKVCache)
                    ks = self.k_scale[layer_idx] if self.is_fp8 else None
                    km = self.k_mean[layer_idx] if self.is_fp8 else None
                    vs = self.v_scale[layer_idx] if self.is_fp8 else None
                    self._copy_tensor_d2h(
                        l1_cache.k_cache[layer_idx],
                        self.k_host[layer_idx],
                        plan,
                        host_s=ks,
                        host_m=km,
                        amax_dim=self.key_amax_dim,
                    )
                    self._copy_tensor_d2h(
                        l1_cache.v_cache[layer_idx],
                        self.v_host[layer_idx],
                        plan,
                        host_s=vs,
                        host_m=None,
                        amax_dim=-1,
                    )
            return plan.n_blocks

        if self.pin:
            assert self.kv_d2h_stream is not None
            assert self._compute_ready_event is not None and self._d2h_done_event is not None
            compute_stream = torch.cuda.current_stream(self.l1_device)
            self._compute_ready_event.record(compute_stream)
            self.kv_d2h_stream.wait_event(self._compute_ready_event)
            with torch.cuda.stream(self.kv_d2h_stream):
                n_blocks = _do_copy()
                if n_blocks > 0:
                    self._d2h_done_event.record(self.kv_d2h_stream)
            if n_blocks > 0 and block_overwrite_guard:
                compute_stream.wait_event(self._d2h_done_event)
                assert self.kv_prefetch_stream is not None
                self.kv_prefetch_stream.wait_event(self._d2h_done_event)
        else:
            n_blocks = _do_copy()

        if n_blocks > 0:
            self.d2h_blocks_copied += n_blocks
            self.d2h_bytes_copied += n_blocks * self.bytes_per_block_all_layers()
            self.spill_steps += 1

    def should_pipeline_prefetch(
        self,
        n_blocks: int,
        step_tokens: int,
        *,
        min_compute_tokens: int = 256,
        min_h2d_bytes: int | None = None,
    ) -> bool:
        """Decide whether per-layer event-pipelined H2D beats single-event bulk upfront H2D.

        Per-layer stream-event pipelining pays `num_layers` cross-stream event waits (~0.8 ms
        across 27-28 layers). On dense GQA models (`config.moe is None`, ~5 kernels/layer),
        overlapping layer `l + 1` H2D with layer `l` compute wins once the H2D payload is
        `>= 48 MiB` (covering `>= 2K` context wakes in both FP16 and FP8). On sparse MoE + MLA
        models (`config.moe is not None`, higher per-layer kernel launch density and compact
        576-dim latents), single-event bulk upfront H2D avoids event/dispatch contention up to
        `128 MiB`, above which (or when `step_tokens >= min_compute_tokens`) pipelining wins.
        """
        if n_blocks <= 0 or self.num_layers <= 1:
            return False
        if step_tokens >= min_compute_tokens:
            return True
        threshold = (
            min_h2d_bytes
            if min_h2d_bytes is not None
            else ((128 * 1024 * 1024) if self.config.moe is not None else (48 * 1024 * 1024))
        )
        h2d_bytes = n_blocks * self.bytes_per_block_all_layers()
        return h2d_bytes >= threshold

    def resolve_pipelined(
        self,
        pipelined: bool | str,
        *,
        n_blocks: int,
        step_tokens: int = 0,
    ) -> bool:
        """Resolve `True | False | 'auto'` into a concrete per-step pipelining decision."""
        if isinstance(pipelined, str):
            key = pipelined.strip().lower()
            if key == "auto":
                return self.should_pipeline_prefetch(n_blocks, step_tokens)
            if key in ("true", "1", "yes", "on", "pipelined"):
                return True
            if key in ("false", "0", "no", "off", "bulk", "serialized"):
                return False
            raise ValueError(f"unsupported layer_pipelined_prefetch={pipelined!r}")
        return bool(pipelined)

    def begin_prefetch(
        self,
        l1_cache: L1Cache,
        pairs: list[tuple[int, int]],
        *,
        pipelined: bool | str = True,
        step_tokens: int = 0,
    ) -> bool:
        """Restore `[(l2_src, l1_dst), ...]` into L1, either layer-pipelined or bulk upfront.

        Returns True iff per-layer wait callbacks were installed on `l1_cache`.
        """
        if not pairs:
            self.last_prefetch_was_pipelined = False
            return False
        self._awaited = [False] * self.num_layers
        self.last_pipelined_layers = []

        if self.pin:
            assert self.kv_prefetch_stream is not None
            assert self._compute_ready_event is not None
            compute_stream = torch.cuda.current_stream(self.l1_device)
            self._compute_ready_event.record(compute_stream)
            self.kv_prefetch_stream.wait_event(self._compute_ready_event)
            with torch.cuda.stream(self.kv_prefetch_stream):
                plan = self._build_h2d_plan(pairs)
                if plan is None:
                    self.last_prefetch_was_pipelined = False
                    return False
                use_pipelined = self.resolve_pipelined(
                    pipelined, n_blocks=plan.n_blocks, step_tokens=step_tokens
                )
                self.last_prefetch_was_pipelined = use_pipelined
                self.h2d_blocks_copied += plan.n_blocks
                self.h2d_bytes_copied += plan.n_blocks * self.bytes_per_block_all_layers()
                self.prefetch_steps += 1
                if use_pipelined:
                    self.pipelined_prefetch_steps += 1
                    for layer_idx in range(self.num_layers):
                        self._copy_layer_h2d(l1_cache, layer_idx, plan)
                        self._h2d_events[layer_idx].record(self.kv_prefetch_stream)
                else:
                    self.bulk_prefetch_steps += 1
                    for layer_idx in range(self.num_layers):
                        self._copy_layer_h2d(l1_cache, layer_idx, plan)
                    self._h2d_events[self.num_layers - 1].record(self.kv_prefetch_stream)

            if not use_pipelined:
                compute_stream.wait_event(self._h2d_events[self.num_layers - 1])
                l1_cache.set_prefetch_wait(None)
                return False

            def _wait_cuda(layer_idx: int) -> None:
                if not self._awaited[layer_idx]:
                    self._awaited[layer_idx] = True
                    self.last_pipelined_layers.append(layer_idx)
                    torch.cuda.current_stream(self.l1_device).wait_event(
                        self._h2d_events[layer_idx]
                    )

            l1_cache.set_prefetch_wait(_wait_cuda)
            return True

        plan = self._build_h2d_plan(pairs)
        if plan is None:
            self.last_prefetch_was_pipelined = False
            return False
        use_pipelined = self.resolve_pipelined(
            pipelined, n_blocks=plan.n_blocks, step_tokens=step_tokens
        )
        self.last_prefetch_was_pipelined = use_pipelined
        self.h2d_blocks_copied += plan.n_blocks
        self.h2d_bytes_copied += plan.n_blocks * self.bytes_per_block_all_layers()
        self.prefetch_steps += 1

        if not use_pipelined:
            self.bulk_prefetch_steps += 1
            for layer_idx in range(self.num_layers):
                self._copy_layer_h2d(l1_cache, layer_idx, plan)
            l1_cache.set_prefetch_wait(None)
            return False

        self.pipelined_prefetch_steps += 1

        def _wait_cpu(layer_idx: int) -> None:
            if not self._awaited[layer_idx]:
                self._awaited[layer_idx] = True
                self.last_pipelined_layers.append(layer_idx)
                self._copy_layer_h2d(l1_cache, layer_idx, plan)

        l1_cache.set_prefetch_wait(_wait_cpu)
        return True

    def end_prefetch(self, l1_cache: L1Cache) -> None:
        """Finish a step's layer-pipelined prefetch (flushes any unvisited layers on CPU)."""
        wait_fn = l1_cache._prefetch_wait_fn
        if wait_fn is not None:
            for layer_idx in range(self.num_layers):
                if not self._awaited[layer_idx]:
                    wait_fn(layer_idx)
        l1_cache.set_prefetch_wait(None)

    def reset(self) -> None:
        for t in self.k_host + self.v_host + self.latent_host:
            t.zero_()
        for m in self.k_mean + self.latent_mean:
            m.zero_()
        for s in self.k_scale + self.v_scale + self.latent_scale:
            s.fill_(1.0)
        self.last_pipelined_layers = []
        self.last_prefetch_was_pipelined = False
        self.h2d_blocks_copied = 0
        self.d2h_blocks_copied = 0
        self.h2d_bytes_copied = 0
        self.d2h_bytes_copied = 0
        self.prefetch_steps = 0
        self.pipelined_prefetch_steps = 0
        self.bulk_prefetch_steps = 0
        self.spill_steps = 0
