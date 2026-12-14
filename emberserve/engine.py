"""LLMEngine: the step loop that ties scheduler, block manager, model, attention backend
and sampler together. One `step()` = one scheduler decision + one model forward + one
sampled token per scheduled sequence.

    engine = LLMEngine.from_pretrained("models/Qwen2.5-0.5B-Instruct")
    engine.add_request("r0", "Hello", SamplingParams.greedy(32))
    while engine.has_unfinished_requests():
        for out in engine.step():
            ...

With `EngineConfig.async_scheduling` a `step()` launches the next batch and returns the
outputs of the PREVIOUS one (see `_PendingStep`): same tokens, one step of latency inside
the engine, and the GPU never waits for the scheduler.
"""

from __future__ import annotations

import gc
import os
import threading
import time
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from emberserve import dist as tpdist
from emberserve.attn.base import AttentionBackend, AttnMetadata
from emberserve.attn.naive import NaiveAttentionBackend
from emberserve.attn.paged_torch import PagedTorchAttentionBackend
from emberserve import steptrace
from emberserve.config import EngineConfig, ModelConfig
from emberserve.devutil import index_tensor
from emberserve.kv.block_manager import BlockManager
from emberserve.kv.cache import PagedKVCache
from emberserve.kv.l2_cache import HostKVCache
from emberserve.model.qwen2 import Qwen2ForCausalLM
from emberserve.model.weights import load_model
from emberserve.sampling import Sampler, check_stop
from emberserve.sched.request import FinishReason, Request, RequestOutput, SamplingParams
from emberserve.sched.scheduler import Scheduler, SchedulerOutput
from emberserve.steering import (
    BatchSteeringPlan,
    LayerSteering,
    SubspaceSteeringSpec,
    compute_svreg_profile,
    load_steering_profiles_safetensors,
)
from emberserve.tokenizer import IncrementalDetokenizer, Tokenizer, has_tokenizer


@dataclass
class StepStats:
    step: int
    is_prefill: bool
    num_seqs: int
    num_tokens: int
    num_preempted: int
    forward_ms: float
    sample_ms: float
    kv_utilization: float
    num_free_blocks: int
    # num_prefill_tokens + num_decode_tokens == num_tokens. A decode token is one new slot
    # for a request whose prefill is done; everything else (prompt, recompute after
    # preemption, chunked-prefill chunks) is a prefill token.
    num_prefill_tokens: int = 0
    num_decode_tokens: int = 0


# Backends whose decode step reads only static device tensors (meta.context_lens_t /
# meta.block_tables_nonneg) and can therefore be captured into a CUDA graph.
GRAPH_CAPABLE_BACKENDS = ("paged_flash", "paged_triton", "mla_triton")


@dataclass
class _PendingStep:
    """A launched step whose sampled tokens have not been read back yet.

    `sampled_dev[j]` is the token of `sampled_reqs[j]` (the rows with
    `prefill_complete`), still on the device; on CUDA a non-blocking copy of it into a
    pinned host buffer was enqueued right after sampling and `event` marks its completion,
    so reading the tokens waits for that copy only, never for the step launched after it.
    """

    so: SchedulerOutput
    sampled_reqs: list[Request]
    sampled_dev: torch.Tensor
    host: torch.Tensor | None = None
    event: torch.cuda.Event | None = None
    trace: "steptrace.StepRecord | None" = None

    def tokens(self) -> list[int]:
        if self.event is not None:
            self.event.synchronize()
            assert self.host is not None
            return self.host[:self.sampled_dev.shape[0]].tolist()
        return self.sampled_dev.tolist()


@dataclass
class StepPlan:
    """The host-side description of one step's inputs: what `_plan_inputs` computes from
    the scheduler's decision and `_materialize` turns into device tensors. Plain lists so it
    pickles small; under tensor parallelism the driver broadcasts it and every rank
    materializes the same tensors (`dist.py`)."""

    is_prefill: bool
    paged: bool
    seq_ids: list[int]
    query_lens: list[int]
    starts: list[int]
    context_lens: list[int]
    tokens: list[int]
    positions: list[int]
    slots: list[int]
    cu: list[int]
    tables: list[list[int]]
    fill_rows: list[int] = field(default_factory=list)
    fill_src: list[int] = field(default_factory=list)
    logit_rows: list[int] = field(default_factory=list)
    pending_identity: bool = False
    d2h_pairs: list[tuple[int, int]] = field(default_factory=list)
    h2d_pairs: list[tuple[int, int]] = field(default_factory=list)


KV_WORKSPACE_BYTES = 1 << 30  # graph mempool, allocator slack, sampler scratch, Triton/cuBLAS
MIN_GPU_BLOCKS = 64


def activation_reserve_bytes(model_config: ModelConfig, engine_config: EngineConfig) -> int:
    """Memory the engine needs outside the cache at its busiest step, kept free when the
    cache is sized: KV_WORKSPACE_BYTES plus the two allocations that scale with the
    configuration — the MLP's gate/up activations for one prefill chunk
    (`max_num_batched_tokens x intermediate x 2` in the model dtype) and the logits for the
    largest decode batch (`max_num_seqs x vocab`, fp16 plus the fp32 copy the sampler
    takes). About 1.4 GB for the 7B at the CLI defaults, 1.3 GB for the 0.5B.

    Without chunked prefill the largest prefill is not bounded by the budget: a preempted
    request re-prefills its whole history alone in one step (up to `max_model_len` tokens;
    see `Scheduler._schedule_prefill`), so that is what the MLP term is sized for."""
    esize = torch.tensor([], dtype=engine_config.dtype).element_size()
    chunk = engine_config.max_num_batched_tokens
    if not engine_config.enable_chunked_prefill:
        chunk = max(chunk, engine_config.max_model_len)
    mlp = chunk * model_config.intermediate_size * 2 * esize
    logits = engine_config.max_num_seqs * model_config.vocab_size * (esize + 4)
    return KV_WORKSPACE_BYTES + mlp + logits


def kv_blocks_for(free_bytes: int, utilization: float, bytes_per_block: int,
                  reserve_bytes: int = KV_WORKSPACE_BYTES) -> int:
    """KV blocks that fit in `free_bytes` of device memory read *with the weights already
    resident*: `free * utilization - reserve`, floored at MIN_GPU_BLOCKS.

    The weights are not subtracted here. They used to be, on top of a `free` that already
    excluded them, and an 80 GB card never noticed (7B: 42 GB of cache instead of 57) while
    a 24 GB card serving the 7B went to the 64-block floor — 16K tokens of cache, about 30
    sequences in flight, 1,118 tok/s on an RTX 4090 where the batch should have been KV-bound
    at three times that. The reserve is `activation_reserve_bytes`: on the same card a
    hand-set 512 blocks (7.0 GiB) left 71 MiB for the bucket-256 graph capture and failed."""
    budget = int(free_bytes * utilization) - reserve_bytes
    return max(budget // bytes_per_block, MIN_GPU_BLOCKS)


FINAL_TEXT_KEEP = 1024  # finished requests whose text `output_text` can still return

GRAPHS_BEFORE_WEIGHTS_ENV = "EMBERSERVE_GRAPHS_BEFORE_WEIGHTS"


def graphs_before_weights(engine_config: EngineConfig) -> bool:
    """Whether `from_pretrained` builds the engine (KV cache, CUDA graphs) before loading the
    weights (`LLMEngine._from_pretrained_graphs_first`).

    EMBERSERVE_GRAPHS_BEFORE_WEIGHTS=1 or 0 decides; unset, it is on exactly when the
    checkpoint may still be downloading (EMBERSERVE_WAIT_WEIGHTS_S, set by the Serverless
    worker's small image), where the capture then runs while the engine would otherwise
    wait. With the weights on disk it saves nothing (capture and load run back to back
    either way), so the default order stays. Never for tensor parallelism (the ranks load
    shards through a different path), int8 (quantizing replaces the weight tensors after
    the load) or latent-attention models (loading folds a rope permutation into the
    weights and flips a flag the forward branches on, so a graph captured before would
    record the unfolded path)."""
    flag = os.environ.get(GRAPHS_BEFORE_WEIGHTS_ENV, "").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    if flag not in ("1", "true", "yes", "on") and not os.environ.get("EMBERSERVE_WAIT_WEIGHTS_S"):
        return False
    if engine_config.tensor_parallel_size != 1 or engine_config.quantization:
        return False
    if engine_config.model_dir is None:
        return False
    return ModelConfig.from_hf_dir(engine_config.model_dir).mla is None


def _tensor_addresses(model: torch.nn.Module) -> dict[str, int]:
    """Storage address of every parameter and buffer, by name."""
    out = {f"p:{n}": p.data_ptr() for n, p in model.named_parameters(remove_duplicate=False)}
    out.update({f"b:{n}": b.data_ptr() for n, b in model.named_buffers(remove_duplicate=False)
                if b is not None})
    return out


def default_num_blocks(model_config: ModelConfig, engine_config: EngineConfig) -> int:
    """How many KV blocks to allocate when the user did not say.

    CUDA: `kv_blocks_for` over the device's free memory, which is read after
    `from_pretrained` / `build_tp_model` have loaded the weights. CPU/MPS: a fixed 2048
    blocks (block_size 16 -> 32K cached tokens), which is ~800 MB at fp32 for the 0.5B
    model and plenty for local correctness work.
    """
    bytes_per_block = model_config.kv_bytes_per_token(engine_config.dtype) * engine_config.block_size
    if engine_config.device.startswith("cuda") and torch.cuda.is_available():
        free, _total = torch.cuda.mem_get_info(torch.device(engine_config.device))
        return kv_blocks_for(free, engine_config.gpu_memory_utilization, bytes_per_block,
                             activation_reserve_bytes(model_config, engine_config))
    return 2048


class LLMEngine:
    def __init__(self, model: Qwen2ForCausalLM, model_config: ModelConfig,
                 engine_config: EngineConfig, tokenizer: Tokenizer | None = None) -> None:
        self.model = model.eval()
        self.model_config = model_config
        self.config = engine_config
        rotary = getattr(getattr(self.model, "model", None), "rotary_emb", None)
        if rotary is not None and hasattr(rotary, "ensure_max_seq_len"):
            rotary.ensure_max_seq_len(engine_config.max_model_len)
        self.device = torch.device(engine_config.device)
        self.dtype = engine_config.dtype
        self.tokenizer = tokenizer
        self.detok = IncrementalDetokenizer(tokenizer)
        self.eos_token_id = tokenizer.eos_token_id if tokenizer else model_config.eos_token_id
        # Every id that ends generation: the config's list plus the tokenizer's own eos.
        self.eos_token_ids: frozenset[int] = model_config.all_eos_token_ids | {self.eos_token_id}
        # Tensor parallelism (dist.py): this rank's share of the heads decides the KV cache
        # geometry; `model_config` stays the full model (vocabulary, eos ids) and
        # `local_config` is what the cache and the attention backend are built from.
        self.tp = tpdist.get_tp()
        if engine_config.tensor_parallel_size != self.tp.size:
            raise ValueError(f"tensor_parallel_size={engine_config.tensor_parallel_size} but the "
                             f"process group has {self.tp.size} rank(s); build a tensor-parallel "
                             "engine with LLMEngine.from_pretrained / launch_tp")
        self.local_config = model_config.shard(self.tp.size)
        self._tp_workers: list = []
        # True from the plan broadcast until this rank's forward has been launched: a step
        # that raises in between leaves the workers waiting on collectives that will never
        # come, and `shutdown()` must kill them rather than wait on a broadcast of its own.
        self._tp_step_open = False

        self.boot_phases: dict[str, float] = {}
        self.boot_notes = ""
        t_phase = time.perf_counter()
        num_blocks = engine_config.num_gpu_blocks or default_num_blocks(self.local_config, engine_config)
        num_blocks = tpdist.all_reduce_min(num_blocks)  # every rank's cache has the same shape
        engine_config.num_gpu_blocks = num_blocks
        if engine_config.attn_backend == "naive":
            # The naive backend has no shared physical blocks, so prefix reuse is impossible.
            engine_config.enable_prefix_caching = False
            engine_config.num_host_blocks = 0
            engine_config.enable_dag_eviction = False
        # CUDA graphs need one scratch KV block the BlockManager never hands out
        # (padding rows of a graph bucket write their k/v there). See attn/cuda_graphs.py.
        use_graphs = (engine_config.enable_cuda_graphs and self.device.type == "cuda"
                      and engine_config.attn_backend in GRAPH_CAPABLE_BACKENDS)
        if engine_config.enable_cuda_graphs and not use_graphs:
            warnings.warn("enable_cuda_graphs ignored: needs device=cuda and attn_backend in "
                          f"{GRAPH_CAPABLE_BACKENDS}", stacklevel=2)
        self.scratch_block: int | None = num_blocks - 1 if use_graphs else None
        self.block_manager = BlockManager(num_blocks - 1 if use_graphs else num_blocks,
                                          engine_config.block_size)
        self.scheduler = Scheduler(engine_config, self.block_manager)
        self.backend: AttentionBackend = self._make_backend(num_blocks)
        self.host_cache: HostKVCache | None = None
        if engine_config.num_host_blocks > 0 and hasattr(self.backend, "cache"):
            self.host_cache = HostKVCache(
                self.local_config,
                engine_config.num_host_blocks,
                engine_config.block_size,
                l1_device=self.device,
                l1_dtype=self.dtype,
                host_kv_dtype=engine_config.host_kv_dtype,
            )
        self.sampler = Sampler(self.device)
        self.boot_phases["kv_cache_s"] = time.perf_counter() - t_phase  # sizing + allocation
        self.graph_runner = None
        self.piecewise_runner = None
        if use_graphs:
            self._capture_graphs()
        elif engine_config.piecewise_cuda_graphs:
            warnings.warn("piecewise_cuda_graphs ignored: needs enable_cuda_graphs on CUDA",
                          stacklevel=2)
        self._next_seq_id = 0
        # Full text of recently finished requests for `output_text` (bounded: nothing in the
        # server or `LLM.generate` reads it, and it used to keep every request forever).
        self._final_text: OrderedDict[str, str] = OrderedDict()
        self._step_count = 0
        self.stats: list[StepStats] = []
        self.keep_stats = True
        # Symmetric P/D loop & CUDA-graph transition counters (PR 3).
        self.pd_transitions = 0
        self.decode_graph_steps = 0
        self.prefill_or_mixed_steps = 0
        self._last_step_was_prefill: bool | None = None
        self._active_pipelined_prefetch = False
        self._staged_step_tokens = 0
        # Named activation steering profiles loaded from `.safetensors` (`--steering-profiles`).
        self.steering_profiles: dict[str, dict[int, LayerSteering]] = {}
        if engine_config.steering_profiles_path:
            self.steering_profiles = load_steering_profiles_safetensors(
                engine_config.steering_profiles_path
            )
        self._profile_captured_before: dict[str, dict[int, list[torch.Tensor]]] = {}
        self._profile_captured_after: dict[str, dict[int, list[torch.Tensor]]] = {}
        # Async scheduling state: the launched-but-unread step, and two pinned host
        # buffers its tokens land in (alternating, so a buffer is never overwritten before
        # the step that filled it has been resolved).
        self.async_scheduling = bool(engine_config.async_scheduling)
        self._pending: _PendingStep | None = None
        self._host_bufs: list[torch.Tensor] = []
        self._host_idx = 0
        self._pin_i64: list[torch.Tensor | None] = [None, None]
        self._pin_i32: list[torch.Tensor | None] = [None, None]
        self._pin_idx = 0
        if self.async_scheduling and self.device.type == "cuda":
            self._host_bufs = [torch.empty(engine_config.max_num_seqs, dtype=torch.int64,
                                           pin_memory=True) for _ in range(2)]
        # Whether the last `step()` call scheduled any work (distinguishes "nothing to do"
        # from "launched, outputs come next call" for the callers' stuck-queue check).
        self.last_step_scheduled = False
        # Speculative decoding (spec.py): n-gram size and draft count; needs the last
        # token on the host before the next schedule, so it turns the async lookahead off.
        self.spec_ngram = int(engine_config.speculative_ngram)
        self.spec_k = int(engine_config.num_speculative_tokens) if self.spec_ngram > 0 else 0
        if self.spec_k > 0 and self.async_scheduling:
            warnings.warn("speculative decoding needs the sampled token on the host before the "
                          "next step is scheduled: async_scheduling turned off", stacklevel=2)
            self.async_scheduling = False
            self._host_bufs = []
        # Speculation counters (drafts proposed / accepted), for /metrics and the tests.
        self.spec_drafted = 0
        self.spec_accepted = 0
        # Per-step trace (steptrace.py), only with EMBERSERVE_STEP_TRACE set; driver only.
        self._tracer: steptrace.StepTracer | None = None
        self._open_trace()

    def _open_trace(self) -> None:
        path = steptrace.trace_path()
        if path is None or not self.tp.is_driver:
            return
        if self._tracer is not None:
            self._tracer.close()
        self._tracer = steptrace.StepTracer(path, cuda=self.device.type == "cuda",
                                            boot=self.boot_phases)

    def _trace_record(self, so: SchedulerOutput, t_start: float, sched_ms: float) -> "steptrace.StepRecord":
        graph = self.graph_runner is not None and not so.is_prefill
        piecewise = self.piecewise_runner is not None and not graph
        kind, n_dec, n_pre, n_pre_seqs, max_chunk = steptrace.classify(list(so.query_lens), graph, piecewise)
        return steptrace.StepRecord(step=self._step_count, kind=kind, n_seqs=len(so.scheduled),
                                    n_decode=n_dec, n_prefill_tokens=n_pre, n_prefill_seqs=n_pre_seqs,
                                    max_chunk=max_chunk, t_start=t_start, host_sched_ms=sched_ms)

    # ---- construction -----------------------------------------------------------
    def _capture_graphs(self) -> None:
        """Install and capture the CUDA-graph decode runner (attn/cuda_graphs.py) and, when
        configured, the piecewise runner for mixed steps (attn/piecewise_graphs.py)."""
        cfg = self.config
        from emberserve.attn.cuda_graphs import CUDAGraphRunner

        self.graph_runner = CUDAGraphRunner(
            self.model, self.backend, max_model_len=cfg.max_model_len,
            block_size=cfg.block_size, scratch_block=self.scratch_block,
            max_batch=cfg.max_num_seqs, device=self.device)
        t_phase = time.perf_counter()
        self.graph_runner.capture()
        self.boot_phases["capture_full_graphs_s"] = time.perf_counter() - t_phase
        if cfg.piecewise_cuda_graphs:
            from emberserve.attn.piecewise_graphs import PiecewiseGraphRunner, token_buckets
            max_tokens = max(cfg.max_num_batched_tokens, cfg.max_num_seqs)
            self.piecewise_runner = PiecewiseGraphRunner(
                self.model, self.backend, max_tokens=max_tokens,
                buckets=token_buckets(max_tokens, cfg.piecewise_bucket_step),
                device=self.device)
            t_phase = time.perf_counter()
            self.piecewise_runner.capture()
            self.boot_phases["capture_piecewise_graphs_s"] = time.perf_counter() - t_phase

    def _make_backend(self, num_blocks: int) -> AttentionBackend:
        name = self.config.attn_backend
        cfg = self.local_config
        if self.model_config.mla is not None:
            from emberserve.kv.cache import PagedLatentCache

            cache = PagedLatentCache(cfg, num_blocks, self.config.block_size,
                                     self.device, self.dtype)
            # The dense backend names map onto their latent-attention counterparts so the
            # CLI defaults (paged_flash / paged_triton on CUDA) work unchanged.
            if name in ("mla_triton", "paged_flash", "paged_triton"):
                from emberserve.attn.mla_triton import MLATritonBackend

                return MLATritonBackend(cfg, cache)  # type: ignore[return-value]
            if name in ("mla_torch", "naive", "paged_torch"):
                from emberserve.attn.mla_torch import MLATorchBackend

                return MLATorchBackend(cfg, cache)  # type: ignore[return-value]
            raise ValueError(f"unknown attn_backend {name!r} for a latent-attention model")
        if name == "naive":
            return NaiveAttentionBackend(cfg, self.device, self.dtype)
        if name == "paged_torch":
            cache = PagedKVCache(cfg, num_blocks, self.config.block_size,
                                 self.device, self.dtype)
            return PagedTorchAttentionBackend(cfg, cache)
        if name == "paged_flash":
            from emberserve.attn.paged_flash import PagedFlashAttentionBackend
            cache = PagedKVCache(cfg, num_blocks, self.config.block_size,
                                 self.device, self.dtype)
            return PagedFlashAttentionBackend(cfg, cache)
        if name == "paged_triton":
            from emberserve.attn.paged_triton import PagedTritonAttentionBackend
            cache = PagedKVCache(cfg, num_blocks, self.config.block_size,
                                 self.device, self.dtype)
            return PagedTritonAttentionBackend(cfg, cache)
        raise ValueError(f"unknown attn_backend {name!r}")

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, engine_config: EngineConfig | None = None,
                        load_tokenizer: bool = True, **overrides) -> "LLMEngine":
        engine_config = engine_config or EngineConfig()
        for k, v in overrides.items():
            setattr(engine_config, k, v)
        engine_config.model_dir = str(model_dir)
        if engine_config.tensor_parallel_size > 1:
            return cls.launch_tp(tpdist.WorkerSpec(engine_config, model_dir=str(model_dir)),
                                 load_tokenizer=load_tokenizer)
        if graphs_before_weights(engine_config):
            return cls._from_pretrained_graphs_first(model_dir, engine_config, load_tokenizer)
        t0 = time.perf_counter()
        model = load_model(model_dir, device=engine_config.device, dtype=engine_config.dtype)
        if engine_config.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()  # the load's copies are done: the phase is honest
        load_s = time.perf_counter() - t0
        quant_s = 0.0
        if engine_config.quantization:
            from emberserve.model.quant import quantize_model

            t0 = time.perf_counter()
            quantize_model(model, engine_config.quantization)
            quant_s = time.perf_counter() - t0
        model_config = ModelConfig.from_hf_dir(model_dir)
        tokenizer = None
        if load_tokenizer and has_tokenizer(model_dir):
            try:
                tokenizer = Tokenizer(model_dir)
            except ImportError:
                tokenizer = None
        engine = cls(model, model_config, engine_config, tokenizer)
        stats = getattr(model, "load_stats", None)  # the streaming loader's (model/fastload.py)
        read = {"weights_read_s": stats.seconds} if stats is not None else {}
        engine.boot_phases = {"load_weights_s": load_s, **read,
                              **({"quantize_s": quant_s} if quant_s else {}), **engine.boot_phases}
        if stats is not None:
            engine.boot_notes = (f"weights {stats.bytes / 1e9:.2f} GB in {stats.seconds:.2f} s = "
                                 f"{stats.gb_per_s:.2f} GB/s ({stats.threads} readers, "
                                 f"{stats.buffer_mb:g} MB buffers"
                                 + (f", {stats.wait_seconds:.2f} s waiting for the download"
                                    if stats.wait_seconds else "") + ")")
        engine._open_trace()  # (re-)writes the trace header with the load phase included
        return engine

    @classmethod
    def _from_pretrained_graphs_first(cls, model_dir: str | Path, engine_config: EngineConfig,
                                      load_tokenizer: bool) -> "LLMEngine":
        """`from_pretrained` with the engine built *before* the weights are loaded: the KV
        cache is sized and allocated and the CUDA graphs are captured on the model's empty
        (zeroed) parameters, then the checkpoint is streamed into those same parameters.

        Why: on a Serverless worker with a small image the engine waits for the weights to
        download, and everything after the last shard lands is on the critical path. For
        Qwen3-8B on an RTX 4090 that tail was 4.9-7.0 s, 3.3-4.5 s of it graph capture,
        which needs only the parameters' addresses and shapes, not their values. Captured
        first, it runs inside the wait (see `graphs_before_weights`).

        Exact: a CUDA graph replays the kernels recorded at capture against the same
        addresses, and the loader copies into each parameter's existing storage (never
        rebinding it), so after the load the graphs compute on the real weights. Kernel
        choices depend on shapes, not values. The KV cache is sized from the same free
        memory as when it is sized after the load, since the parameters are already
        allocated; the loader's own device memory is one buffer (64 MB) for casting,
        inside the activation reserve. As a guard, every parameter and buffer address is
        compared before and after the load, and the graphs are captured again if any moved."""
        from emberserve.model.weights import build_empty_model, load_weights_into

        device, dtype = engine_config.device, engine_config.dtype
        cuda = device.startswith("cuda") and torch.cuda.is_available()
        t0 = time.perf_counter()
        model = build_empty_model(model_dir, device=device, dtype=dtype)
        with torch.no_grad():
            for p in model.parameters():  # finite values for the warmup forwards
                p.zero_()
        build_s = time.perf_counter() - t0
        model_config = ModelConfig.from_hf_dir(model_dir)
        tokenizer = None
        if load_tokenizer and has_tokenizer(model_dir):
            try:
                tokenizer = Tokenizer(model_dir)
            except ImportError:
                tokenizer = None
        engine = cls(model, model_config, engine_config, tokenizer)  # KV cache, graphs
        before = _tensor_addresses(model)
        t0 = time.perf_counter()
        load_weights_into(model, model_dir, device=device, dtype=dtype)
        if cuda:
            torch.cuda.synchronize()
        load_s = time.perf_counter() - t0
        recaptured = False
        if _tensor_addresses(model) != before and engine.graph_runner is not None:
            warnings.warn("a parameter's storage moved while the weights loaded: capturing "
                          "the CUDA graphs again", stacklevel=2)
            engine.release_graphs()
            engine._capture_graphs()
            recaptured = True
        stats = getattr(model, "load_stats", None)
        engine.boot_phases = {"build_model_s": build_s, **engine.boot_phases,
                              "load_weights_s": load_s,
                              **({"weights_read_s": stats.seconds} if stats is not None else {})}
        notes = ["engine built before the weights" + (", graphs captured again" if recaptured else "")]
        if stats is not None:
            notes.insert(0, f"weights {stats.bytes / 1e9:.2f} GB in {stats.seconds:.2f} s = "
                            f"{stats.gb_per_s:.2f} GB/s ({stats.threads} readers, "
                            f"{stats.buffer_mb:g} MB buffers"
                            + (f", {stats.wait_seconds:.2f} s waiting for the download"
                               if stats.wait_seconds else "") + ")")
        engine.boot_notes = "; ".join(notes)
        engine._open_trace()
        return engine

    @classmethod
    def launch_tp(cls, spec: "tpdist.WorkerSpec", load_tokenizer: bool = True) -> "LLMEngine":
        """Build the driver (rank 0) of a tensor-parallel engine in this process: start the
        worker processes, join the group, load this rank's shard, construct. The workers
        build the same engine from the same spec and then run `worker_loop`; `shutdown()`
        (or garbage collection of the driver) stops them."""
        ecfg = spec.engine_config
        world = ecfg.tensor_parallel_size
        init_method = f"tcp://127.0.0.1:{tpdist.free_port()}"
        procs = tpdist.spawn_workers(spec, world, init_method)
        ecfg.device = tpdist.rank_device(ecfg.device, 0)
        try:
            tpdist.init_tp(0, world, init_method, ecfg.device)
            model, model_config = tpdist.build_tp_model(spec, ecfg.device, ecfg.dtype)
            tokenizer = None
            if spec.model_dir and load_tokenizer and has_tokenizer(spec.model_dir):
                try:
                    tokenizer = Tokenizer(spec.model_dir)
                except ImportError:
                    tokenizer = None
            engine = cls(model, model_config, ecfg, tokenizer)
        except BaseException:
            for p in procs:
                p.kill()
            tpdist.destroy_tp()
            raise
        engine._tp_workers = procs
        return engine

    def shutdown(self) -> None:
        """Leave the tensor-parallel group (any rank; the driver stops its workers first).
        Idempotent."""
        driver = self.tp.size > 1 and self.tp.is_driver and tpdist.is_initialized()
        failed = False
        if driver:
            if self._tp_step_open:
                # A step raised after its plan went out: the workers are (or will be) blocked
                # in collectives nothing pairs with, so a "stop" broadcast would hang here
                # and hide the exception. Kill them and tear the group down with a timeout.
                failed = True
                for p in self._tp_workers:
                    p.kill()
            else:
                tpdist.broadcast_object(("stop",))
        if tpdist.is_initialized():
            # NCCL will neither destroy nor abort a communicator while a CUDA graph that
            # captured its collectives exists: drop the graphs first, on every rank, then
            # leave the group *before* the driver waits for the worker processes.
            def teardown() -> None:
                self.release_graphs()
                tpdist.destroy_tp(timeout_s=15.0 if failed else 60.0)

            if not failed:
                teardown()
            else:
                # Both steps start with a device sync, and a collective whose peer was just
                # killed may never finish, so the sync may never return: bound the whole
                # teardown (the process is on its way out with the step's exception).
                t = threading.Thread(target=teardown, name="emberserve-tp-teardown", daemon=True)
                t.start()
                t.join(30.0)
                if t.is_alive():
                    warnings.warn("tensor-parallel teardown did not finish in 30 s after a "
                                  "failed step; abandoning it", stacklevel=2)
        if driver:
            tpdist.stop_workers(self._tp_workers)
            self._tp_workers = []
        self.tp = tpdist.get_tp()

    def release_graphs(self) -> None:
        """Destroy the captured CUDA graphs (the engine falls back to eager steps)."""
        for runner in (self.graph_runner, self.piecewise_runner):
            if runner is not None:
                runner.release()
        self.graph_runner = self.piecewise_runner = None
        if self.device.type == "cuda":
            gc.collect()
            torch.cuda.synchronize(self.device)

    def __del__(self) -> None:
        try:
            if getattr(self, "_tp_workers", None):
                self.shutdown()
        except Exception:  # noqa: BLE001
            pass

    def worker_loop(self) -> None:
        """Rank > 0: follow the driver's steps until it says stop. Each message is a
        `StepPlan`; the worker materializes it, receives the driver's input ids and runs
        the same forward (whose collectives pair with the driver's)."""
        assert self.tp.size > 1 and not self.tp.is_driver
        with torch.inference_mode():
            while True:
                msg = tpdist.broadcast_object(None)
                if msg[0] == "stop":
                    return
                if msg[0] == "reset":
                    self.backend.reset()
                    continue
                plan: StepPlan = msg[1]
                input_ids, meta = self._materialize(plan)
                self._execute_kv_transfers(
                    plan.d2h_pairs, plan.h2d_pairs, step_tokens=len(plan.tokens)
                )
                tpdist.broadcast_tensor(input_ids)
                self._forward(input_ids, meta, plan.is_prefill)

    # ---- steering profiles & telemetry ----------------------------------------------
    def validate_steering_profile(self, profile: str | None) -> None:
        if profile is None:
            return
        if self.tp.size > 1:
            raise ValueError(
                "per-request activation steering currently requires tensor_parallel_size=1"
            )
        if profile not in self.steering_profiles:
            avail = sorted(self.steering_profiles)
            raise ValueError(
                f"unknown steering_profile {profile!r}; loaded profiles: {avail}"
            )

    def resolve_steering(
        self, profile: str | None, steer_start_pos: int = 0
    ) -> SubspaceSteeringSpec | None:
        if profile is None:
            return None
        self.validate_steering_profile(profile)
        on_rec = None
        cap = bool(self.config.capture_steering_diagnostics)
        if cap:
            prof_key = str(profile)

            def _record(layer_idx: int, xb: torch.Tensor, xa: torch.Tensor) -> None:
                self._profile_captured_before.setdefault(prof_key, {}).setdefault(
                    layer_idx, []
                ).append(xb)
                self._profile_captured_after.setdefault(prof_key, {}).setdefault(
                    layer_idx, []
                ).append(xa)

            on_rec = _record
        return SubspaceSteeringSpec(
            self.steering_profiles[profile],
            steer_start_pos=int(steer_start_pos),
            label=str(profile),
            capture_diagnostics=cap,
            on_record=on_rec,
        )

    def clear_steering_diagnostics(self) -> None:
        self._profile_captured_before.clear()
        self._profile_captured_after.clear()

    def steering_svreg_report(
        self, profile: str | None = None, **kwargs
    ) -> dict[str, dict]:
        names = [profile] if profile is not None else sorted(self._profile_captured_before)
        out: dict[str, dict] = {}
        for name in names:
            assert name is not None
            b_map = self._profile_captured_before.get(name, {})
            a_map = self._profile_captured_after.get(name, {})
            if not b_map:
                continue
            before = {k: torch.cat(v, dim=0) for k, v in sorted(b_map.items()) if v}
            after = {k: torch.cat(v, dim=0) for k, v in sorted(a_map.items()) if v}
            layers = self.steering_profiles.get(name, {})
            tgt = {
                k: layers[k].basis_f64
                for k in before
                if k in layers and layers[k].basis_f64 is not None
            }
            target_subspace = tgt if len(tgt) == len(before) and tgt else None
            out[name] = compute_svreg_profile(
                before, after, target_subspace=target_subspace, **kwargs
            )
        return out

    def telemetry_metrics(self) -> dict[str, int]:
        st = self.block_manager.stats()
        pc = st.prefix_cache
        prefix_obj = getattr(self.block_manager, "_prefix", None)
        dag = getattr(prefix_obj, "dag", None) if prefix_obj is not None else None
        hc = self.host_cache
        gr = self.graph_runner
        pr = self.piecewise_runner
        return {
            "kv_host_blocks_total": int(st.num_host_blocks),
            "kv_l2_blocks_cached": int(pc.num_l2_cached_blocks) if pc is not None else 0,
            "prefix_cache_hits_total": int(pc.hits) if pc is not None else 0,
            "prefix_cache_misses_total": int(pc.misses) if pc is not None else 0,
            "prefix_cache_l2_hits_total": int(pc.l2_hits) if pc is not None else 0,
            "prefix_cache_l2_spills_total": int(pc.l2_spills) if pc is not None else 0,
            "prefix_cache_evictions_total": int(pc.evictions) if pc is not None else 0,
            "prefix_cache_l2_evictions_total": int(pc.l2_evictions) if pc is not None else 0,
            "prefix_cache_compaction_reclaimed_total": (
                int(pc.compaction_reclaimed) if pc is not None else 0
            ),
            "prefix_cache_sleeping_protected_total": (
                int(pc.sleeping_protected) if pc is not None else 0
            ),
            "dag_compactions_detected_total": (
                int(dag.compactions_detected) if dag is not None else 0
            ),
            "dag_branches_detected_total": (
                int(dag.branches_detected) if dag is not None else 0
            ),
            "l2_h2d_blocks_total": int(hc.h2d_blocks_copied) if hc is not None else 0,
            "l2_d2h_blocks_total": int(hc.d2h_blocks_copied) if hc is not None else 0,
            "l2_h2d_bytes_total": int(hc.h2d_bytes_copied) if hc is not None else 0,
            "l2_d2h_bytes_total": int(hc.d2h_bytes_copied) if hc is not None else 0,
            "l2_pipelined_steps_total": int(hc.pipelined_prefetch_steps) if hc is not None else 0,
            "l2_bulk_steps_total": int(hc.bulk_prefetch_steps) if hc is not None else 0,
            "pd_transitions_total": int(self.pd_transitions),
            "graph_captures_total": int(getattr(gr, "capture_count", 0))
            + int(getattr(pr, "capture_count", 0)),
            "graph_replays_total": int(getattr(gr, "replay_count", 0))
            + int(getattr(pr, "replay_count", 0)),
            "steering_profiles_loaded": len(self.steering_profiles),
        }

    # ---- request API ----------------------------------------------------------------
    def add_request(self, request_id: str, prompt: str | list[int],
                    sampling_params: SamplingParams | None = None,
                    arrival_time: float | None = None, metadata: dict | None = None,
                    steering: SubspaceSteeringSpec | None = None) -> Request:
        if steering is not None and self.tp.size > 1:
            raise ValueError(
                "per-request activation steering currently requires tensor_parallel_size=1"
            )
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise ValueError("engine has no tokenizer; pass prompt token ids")
            prompt_ids = self.tokenizer.encode(prompt)
        else:
            prompt_ids = list(prompt)
        if prompt_ids and (max(prompt_ids) >= self.model_config.vocab_size or min(prompt_ids) < 0):
            raise ValueError(f"prompt token id out of vocabulary (vocab_size "
                             f"{self.model_config.vocab_size})")
        req = Request(request_id=request_id, prompt_token_ids=prompt_ids,
                      sampling_params=sampling_params or SamplingParams(),
                      seq_id=self._next_seq_id, metadata=metadata or {},
                      steering=steering)
        if arrival_time is not None:
            req.arrival_time = arrival_time
        self._next_seq_id += 1
        self.scheduler.add_request(req)
        return req

    def abort_request(self, request_id: str) -> None:
        req = self.scheduler.abort_request(request_id)
        if req is not None:
            self.backend.free_sequence(req.seq_id)
            self.detok.reset(request_id)

    def has_unfinished_requests(self) -> bool:
        return self.scheduler.has_unfinished_requests() or self._pending is not None

    # ---- the step ---------------------------------------------------------------------
    @torch.inference_mode()
    def step(self) -> list[RequestOutput]:
        tr = self._tracer
        if tr is None:
            return self._step_async() if self.async_scheduling else self._step_sync()
        tr.begin_step()
        self._trace_current = None
        try:
            return self._step_async() if self.async_scheduling else self._step_sync()
        finally:
            tr.end_step(self._trace_current)

    def _step_sync(self) -> list[RequestOutput]:
        tr = self._tracer
        t_sched = time.perf_counter()
        sched_out = self.scheduler.schedule()
        for req in sched_out.preempted:
            # Recompute-on-readmit: the backend must drop whatever it held for this seq.
            self.backend.free_sequence(req.seq_id)
        self.last_step_scheduled = not sched_out.is_empty
        if sched_out.is_empty:
            if tr is not None:
                tr.idle()
            return []
        self._step_count += 1
        rec = None
        if tr is not None:
            t_built = time.perf_counter()
            rec = self._trace_current = self._trace_record(sched_out, t_sched, (t_built - t_sched) * 1e3)

        input_ids, meta = self._build_inputs(sched_out)
        self._prepare_kv_transfers()
        t0 = time.perf_counter()
        if rec is not None:
            rec.host_build_ms = (t0 - t_built) * 1e3
            rec.ev_start = tr.event()
        logits = self._forward(input_ids, meta, sched_out)
        t1 = time.perf_counter()
        # Only rows whose prefill completes this step get a token; a partial prefill
        # chunk's last-token logits are meaningless (its next chunk continues the prompt).
        complete = sched_out.prefill_complete
        if meta.logit_indices is not None:
            # speculative step: one logits row per query position of a draft sequence
            sampled = self._sample_draft_rows(logits, sched_out)
        elif all(complete):
            sampled = self.sampler.sample(logits, sched_out.scheduled)
        else:
            idx = [i for i, c in enumerate(complete) if c]
            reqs = [sched_out.scheduled[i] for i in idx]
            sampled_rows = (self.sampler.sample(logits.index_select(0, index_tensor(idx, torch.long, logits.device)), reqs)
                            if idx else [])
            sampled = [None] * len(complete)
            for i, tok in zip(idx, sampled_rows, strict=True):
                sampled[i] = tok
        t2 = time.perf_counter()
        if rec is not None:
            rec.ev_end = tr.event()
            rec.host_launch_ms = (t1 - t0) * 1e3

        self._advance(sched_out)
        outputs = self._postprocess(sched_out, sampled)
        if self.spec_k:
            self._propose_drafts(sched_out)
        if rec is not None:
            rec.host_resolve_ms = (time.perf_counter() - t1) * 1e3  # sample (a sync) + postprocess
            tr.finish(rec)
        if self.keep_stats:
            st = self.block_manager.stats()
            self.stats.append(StepStats(
                step=self._step_count, is_prefill=sched_out.is_prefill,
                num_seqs=len(sched_out.scheduled), num_tokens=sched_out.num_tokens,
                num_preempted=len(sched_out.preempted), forward_ms=(t1 - t0) * 1e3,
                sample_ms=(t2 - t1) * 1e3, kv_utilization=st.utilization,
                num_free_blocks=st.num_free,
                num_prefill_tokens=sched_out.num_prefill_tokens,
                num_decode_tokens=sched_out.num_decode_tokens))
        return outputs

    # ---- speculative decoding ------------------------------------------------------------
    def _sample_draft_rows(self, logits: torch.Tensor, so: SchedulerOutput) -> list:
        """`logits` holds, per scheduled request, either its last row or (draft rows) one
        row per query position. Returns per request: an int, a list of ints (draft rows,
        `query_len` of them), or None (partial chunk)."""
        reqs: list[Request] = []
        keep: list[int] = []  # logits rows that belong to completed rows
        pos = 0
        for req, qlen, done in zip(so.scheduled, so.query_lens, so.prefill_complete, strict=True):
            count = qlen if req.draft_tokens else 1
            if done:
                reqs.extend([req] * count)
                keep.extend(range(pos, pos + count))
            pos += count
        assert pos == logits.shape[0], (pos, logits.shape)
        flat = self.sampler.sample(logits[keep] if len(keep) < pos else logits, reqs) if reqs else []
        out: list = []
        pos = 0
        for req, qlen, done in zip(so.scheduled, so.query_lens, so.prefill_complete, strict=True):
            if not done:
                out.append(None)
            elif req.draft_tokens:
                out.append(flat[pos:pos + qlen])
                pos += qlen
            else:
                out.append(flat[pos])
                pos += 1
        return out

    def _propose_drafts(self, so: SchedulerOutput) -> None:
        """Guess the next tokens of every greedy request that will decode next step."""
        from emberserve.spec import propose_ngram

        for req in so.scheduled:
            req.draft_tokens = []
            if req.is_finished or not req.sampling_params.is_greedy or req.is_prefill:
                continue
            room = min(req.sampling_params.max_tokens - req.num_output_tokens,
                       self.config.max_model_len - req.num_tokens) - 1
            k = min(self.spec_k, room)
            if k <= 0:
                continue
            req.draft_tokens = propose_ngram(req.all_token_ids, self.spec_ngram, k)

    def _prepare_kv_transfers(self) -> bool:
        """Execute pending L1->L2 eviction spills and initiate L2->L1 async prefetch.

        Returns True iff layer-pipelined H2D prefetch callbacks are active for this step.
        """
        d2h = getattr(self, "_staged_d2h", None) or self.block_manager.consume_pending_d2h()
        h2d = getattr(self, "_staged_h2d", None) or self.block_manager.consume_pending_h2d()
        step_tokens = getattr(self, "_staged_step_tokens", 0)
        self._staged_d2h = []
        self._staged_h2d = []
        self._staged_step_tokens = 0
        return self._execute_kv_transfers(d2h, h2d, step_tokens=step_tokens)

    def _execute_kv_transfers(
        self,
        d2h: list[tuple[int, int]],
        h2d: list[tuple[int, int]],
        *,
        step_tokens: int = 0,
    ) -> bool:
        self._active_pipelined_prefetch = False
        if self.host_cache is None:
            return False
        l1_cache = getattr(self.backend, "cache", None)
        assert l1_cache is not None
        if d2h:
            self.host_cache.spill_blocks(l1_cache, d2h, block_overwrite_guard=True)
        if h2d:
            self._active_pipelined_prefetch = self.host_cache.begin_prefetch(
                l1_cache,
                h2d,
                pipelined=self.config.layer_pipelined_prefetch,
                step_tokens=step_tokens,
            )
            return self._active_pipelined_prefetch
        return False

    def _forward(self, input_ids: torch.Tensor, meta: AttnMetadata,
                 so: SchedulerOutput | bool, *,
                 has_pipelined_prefetch: bool | None = None) -> torch.Tensor:
        is_prefill = so if isinstance(so, bool) else so.is_prefill
        if self._last_step_was_prefill is not None and self._last_step_was_prefill != is_prefill:
            self.pd_transitions += 1
        self._last_step_was_prefill = is_prefill

        active_pipe = (
            self._active_pipelined_prefetch
            if has_pipelined_prefetch is None
            else has_pipelined_prefetch
        )
        self._active_pipelined_prefetch = False
        l1_cache = getattr(self.backend, "cache", None) if active_pipe else None
        try:
            if (
                self.graph_runner is not None
                and not is_prefill
                and not active_pipe
                and meta.steering_plan is None
            ):
                self.decode_graph_steps += 1
                logits = self.graph_runner.run(input_ids, meta, clone_logits=False)
            elif self.piecewise_runner is not None:
                self.prefill_or_mixed_steps += 1
                logits = self.piecewise_runner.run(input_ids, meta)
            else:
                self.prefill_or_mixed_steps += 1
                hidden = self.model(input_ids, self.backend, meta)
                logits = self.model.compute_logits(hidden, meta)
        finally:
            if active_pipe and self.host_cache is not None and l1_cache is not None:
                self.host_cache.end_prefetch(l1_cache)
        self._tp_step_open = False  # every collective of this step is enqueued
        return logits

    @staticmethod
    def _advance(so: SchedulerOutput) -> None:
        """Account the K/V this step writes. Independent of the sampled tokens, so under
        async scheduling it happens at launch, before the next schedule() looks."""
        for req, qlen in zip(so.scheduled, so.query_lens, strict=True):
            req.num_computed_tokens += qlen

    def _step_async(self) -> list[RequestOutput]:
        """Launch this step, then resolve the previous one.

        Order matters: `_build_inputs` reads the previous step's sampled tensor for the
        decode rows whose token is still on the device (`Request.pending_row`), so the
        launch goes first, and only then are the previous tokens read back (their
        device->host copy was enqueued before this step's kernels, so the wait is short)
        and turned into outputs. Requests that finished meanwhile (aborted, or ended by
        the previous step's token) are skipped when this step resolves.
        """
        tr = self._tracer
        if self._pending is not None and any(
                r.sampling_params.repetition_penalty != 1.0 for r in self._pending.sampled_reqs):
            # The repetition penalty reads the request's token history on the host, and the
            # token the pending step sampled is not in it yet: launching now would let that
            # token escape the penalty. Resolve first (these steps run synchronously).
            pending, self._pending = self._pending, None
            t_res = time.perf_counter()
            outputs = self._resolve(pending, set())
            if tr is not None:
                if pending.trace is not None:
                    pending.trace.host_resolve_ms = (time.perf_counter() - t_res) * 1e3
                    tr.finish(pending.trace)
                if not self.has_unfinished_requests():
                    tr.idle()  # drained: the gap before the next request's step is not host lag
            self.last_step_scheduled = True  # progress was made; not a stuck queue
            return outputs
        t_sched = time.perf_counter()
        sched_out = self.scheduler.schedule()
        for req in sched_out.preempted:
            self.backend.free_sequence(req.seq_id)
        self.last_step_scheduled = not sched_out.is_empty
        launched: _PendingStep | None = None
        rec = None
        if not sched_out.is_empty:
            self._step_count += 1
            if tr is not None:
                t_built = time.perf_counter()
                rec = self._trace_current = self._trace_record(sched_out, t_sched,
                                                               (t_built - t_sched) * 1e3)
            input_ids, meta = self._build_inputs(sched_out)
            self._prepare_kv_transfers()
            t0 = time.perf_counter()
            if rec is not None:
                rec.host_build_ms = (t0 - t_built) * 1e3
                rec.ev_start = tr.event()
            logits = self._forward(input_ids, meta, sched_out)
            complete = sched_out.prefill_complete
            if all(complete):
                reqs = list(sched_out.scheduled)
                sampled_dev = self.sampler.sample_tensor(logits, reqs)
            else:
                idx = [i for i, c in enumerate(complete) if c]
                reqs = [sched_out.scheduled[i] for i in idx]
                # (an index tensor from a Python list would be a synchronizing copy)
                sampled_dev = (self.sampler.sample_tensor(
                    logits.index_select(0, index_tensor(idx, torch.long, logits.device)), reqs)
                    if idx else torch.empty(0, dtype=torch.int64, device=logits.device))
            host = event = None
            if self._host_bufs:
                host = self._host_bufs[self._host_idx]
                self._host_idx ^= 1
                host[:sampled_dev.shape[0]].copy_(sampled_dev, non_blocking=True)
                event = torch.cuda.Event()
                event.record()
            t1 = time.perf_counter()
            if rec is not None:
                rec.ev_end = tr.event()
                rec.host_launch_ms = (t1 - t0) * 1e3
            self._advance(sched_out)
            # The rows sampled here own the pending tokens now; every other scheduled row
            # (a partial chunk) has nothing outstanding.
            for req in sched_out.scheduled:
                req.pending_row = None
            for j, req in enumerate(reqs):
                req.pending_row = j
            launched = _PendingStep(sched_out, reqs, sampled_dev, host, event, trace=rec)
            if self.keep_stats:
                st = self.block_manager.stats()
                self.stats.append(StepStats(
                    step=self._step_count, is_prefill=sched_out.is_prefill,
                    num_seqs=len(sched_out.scheduled), num_tokens=sched_out.num_tokens,
                    num_preempted=len(sched_out.preempted), forward_ms=(t1 - t0) * 1e3,
                    sample_ms=0.0, kv_utilization=st.utilization, num_free_blocks=st.num_free,
                    num_prefill_tokens=sched_out.num_prefill_tokens,
                    num_decode_tokens=sched_out.num_decode_tokens))
        outputs: list[RequestOutput] = []
        if self._pending is not None:
            # Rows re-sampled by the step just launched keep their (new) pending_row.
            pending = self._pending
            if (launched is not None
                    and len(launched.sampled_reqs) == len(pending.sampled_reqs)
                    and all(a is b for a, b in zip(launched.sampled_reqs, pending.sampled_reqs))):
                keep: set[int] | None = None  # every pending row was re-launched
            else:
                keep = {id(r) for r in launched.sampled_reqs} if launched is not None else set()
            t_res = time.perf_counter()
            outputs = self._resolve(pending, keep)
            prev = pending.trace
            if prev is not None and tr is not None:
                prev.host_resolve_ms = (time.perf_counter() - t_res) * 1e3
                tr.finish(prev)
        if launched is None and tr is not None:
            tr.idle()  # nothing queued behind: the next step's GPU gap is not host lag
        self._pending = launched
        return outputs

    def _resolve(self, pending: _PendingStep, keep: set[int] | None) -> list[RequestOutput]:
        tokens = pending.tokens()
        so = pending.so
        s_reqs = pending.sampled_reqs
        if len(s_reqs) == len(so.scheduled):
            if keep is not None:
                for req in s_reqs:
                    if id(req) not in keep:
                        req.pending_row = None
            return self._postprocess(so, tokens)
        sampled: list[int | None] = [None] * len(so.scheduled)
        by_id = {id(r): i for i, r in enumerate(so.scheduled)}
        for req, tok in zip(s_reqs, tokens, strict=True):
            sampled[by_id[id(req)]] = tok
            if keep is not None and id(req) not in keep:
                req.pending_row = None
        return self._postprocess(so, sampled)

    @torch.inference_mode()
    def step_logits(self, so: SchedulerOutput, all_positions: bool = False) -> torch.Tensor:
        """The scheduled step's logits without sampling or bookkeeping (the golden checks).
        `all_positions` projects every token's row, not only each sequence's last one. The
        choice travels in the plan, so under tensor parallelism every rank gathers the same
        logits shape: calling the model directly on the driver with a different row set
        while the workers ran the plan's is a collective mismatch, i.e. a hang."""
        plan = self._plan_inputs(so)
        if all_positions:
            plan.logit_rows = list(range(len(plan.tokens)))
        if self.tp.size > 1:
            self._tp_step_open = True
            tpdist.broadcast_object(("step", plan))
        input_ids, meta = self._materialize(plan)
        if any(r.steering is not None for r in so.scheduled):
            meta.steering_plan = BatchSteeringPlan.from_step(
                so.scheduled, so.query_lens, plan.starts, self.device
            )
        has_pipe = self._execute_kv_transfers(
            plan.d2h_pairs, plan.h2d_pairs, step_tokens=len(plan.tokens)
        )
        if self.tp.size > 1:
            tpdist.broadcast_tensor(input_ids)
        l1_cache = getattr(self.backend, "cache", None) if has_pipe else None
        try:
            logits = self.model.compute_logits(self.model(input_ids, self.backend, meta), meta)
        finally:
            self._active_pipelined_prefetch = False
            if has_pipe and self.host_cache is not None and l1_cache is not None:
                self.host_cache.end_prefetch(l1_cache)
        self._tp_step_open = False
        return logits

    def _build_inputs(self, so: SchedulerOutput) -> tuple[torch.Tensor, AttnMetadata]:
        """Per-step tensors in two host->device copies (one int64, one int32) instead of one
        per field: at 200 running sequences the original six `torch.tensor(..., device=cuda)`
        calls plus a per-row block-table build were ~2 ms of a ~8 ms step. Under tensor
        parallelism the plan goes to the workers first, and the finished `input_ids` (which
        may hold tokens gathered on the device) after."""
        plan = self._plan_inputs(so)
        if self.tp.size > 1:
            self._tp_step_open = True
            tpdist.broadcast_object(("step", plan))
        input_ids, meta = self._materialize(plan)
        if any(r.steering is not None for r in so.scheduled):
            meta.steering_plan = BatchSteeringPlan.from_step(
                so.scheduled, so.query_lens, plan.starts, self.device
            )
        self._staged_d2h = plan.d2h_pairs
        self._staged_h2d = plan.h2d_pairs
        self._staged_step_tokens = len(plan.tokens)
        if self.tp.size > 1:
            tpdist.broadcast_tensor(input_ids)
        return input_ids, meta

    def _plan_inputs(self, so: SchedulerOutput) -> StepPlan:
        reqs = so.scheduled
        bm = self.block_manager
        bs = self.config.block_size
        paged = self.config.attn_backend != "naive" or self.model_config.mla is not None
        d2h_pairs = bm.consume_pending_d2h()
        h2d_pairs = bm.consume_pending_h2d()
        if not so.is_prefill:
            b = len(reqs)
            bm_tables = bm._tables if paged else None
            seq_ids: list[int] = []
            positions: list[int] = []
            slots: list[int] = []
            context_lens: list[int] = []
            tables: list[list[int]] = []
            tokens: list[int] = []
            fill_rows: list[int] = []
            fill_src: list[int] = []
            all_pending_identity = b > 0
            for idx_r, r in enumerate(reqs):
                sid = r.seq_id
                seq_ids.append(sid)
                start = r.num_computed_tokens
                positions.append(start)
                context_lens.append(start + 1)
                p_ids = r.prompt_token_ids
                o_ids = r.output_token_ids
                n_prompt = len(p_ids)
                if start == n_prompt + len(o_ids):
                    prow = r.pending_row
                    assert prow is not None, (1, prow, r.request_id)
                    if prow != idx_r:
                        all_pending_identity = False
                    fill_rows.append(idx_r)
                    fill_src.append(prow)
                    tokens.append(0)
                else:
                    all_pending_identity = False
                    tokens.append(p_ids[start] if start < n_prompt else o_ids[start - n_prompt])
                if paged:
                    table = bm_tables[sid]  # type: ignore[index]
                    tables.append(table)
                    slots.append(table[start // bs] * bs + start % bs)
            return StepPlan(
                is_prefill=False, paged=paged, seq_ids=seq_ids, query_lens=[1] * b,
                starts=positions, context_lens=context_lens, tokens=tokens, positions=positions,
                slots=slots, cu=list(range(b + 1)), tables=tables, fill_rows=fill_rows,
                fill_src=fill_src, logit_rows=[], pending_identity=all_pending_identity,
                d2h_pairs=d2h_pairs, h2d_pairs=h2d_pairs,
            )

        seq_ids = [r.seq_id for r in reqs]
        starts = [r.num_computed_tokens for r in reqs]
        tokens = []
        positions = []
        slots = []
        context_lens = []
        cu = [0]
        tables = []
        fill_rows = []  # packed rows whose token is still on the device
        fill_src = []  # ... and its row in the pending step's sampled tensor
        logit_rows: list[int] = []  # speculative: every row of a draft sequence
        any_drafts = False
        for r, start, qlen in zip(reqs, starts, so.query_lens, strict=True):
            end = start + qlen
            if r.draft_tokens:  # the real last token followed by the guesses
                known = r.all_token_ids + r.draft_tokens
                any_drafts = True
                logit_rows.extend(range(len(tokens), len(tokens) + qlen))
                ids = known[start:end]
                assert len(ids) == qlen, (len(ids), qlen, r.request_id)
                tokens.extend(ids)
            else:
                logit_rows.append(len(tokens) + qlen - 1)
                p_ids = r.prompt_token_ids
                o_ids = r.output_token_ids
                n_prompt = len(p_ids)
                n_known = n_prompt + len(o_ids)
                if start == n_known:  # async: the token at `start` was sampled last step
                    assert qlen == 1 and r.pending_row is not None, (qlen, r.pending_row, r.request_id)
                    fill_rows.append(len(tokens))
                    fill_src.append(r.pending_row)
                    tokens.append(0)
                elif qlen == 1:
                    tokens.append(p_ids[start] if start < n_prompt else o_ids[start - n_prompt])
                else:
                    ids = (p_ids[start:end] if end <= n_prompt else (p_ids + o_ids)[start:end])
                    assert len(ids) == qlen, (len(ids), qlen, r.request_id)
                    tokens.extend(ids)
            context_lens.append(end)
            cu.append(cu[-1] + qlen)
            if qlen == 1:
                positions.append(start)
            else:
                positions.extend(range(start, end))
            if paged:
                table = bm.get_block_table(r.seq_id)
                tables.append(table)
                if qlen == 1:
                    slots.append(table[start // bs] * bs + start % bs)
                else:
                    slots.extend(table[p // bs] * bs + p % bs for p in range(start, end))
        if not any_drafts:
            logit_rows = []  # the default (last row per sequence) is computed on the device
        return StepPlan(is_prefill=so.is_prefill, paged=paged, seq_ids=seq_ids,
                        query_lens=list(so.query_lens), starts=starts, context_lens=context_lens,
                        tokens=tokens, positions=positions, slots=slots, cu=cu, tables=tables,
                        fill_rows=fill_rows, fill_src=fill_src, logit_rows=logit_rows,
                        d2h_pairs=d2h_pairs, h2d_pairs=h2d_pairs)

    @staticmethod
    def _get_pin_buf(bufs: list[torch.Tensor | None], slot: int, need: int,
                     dtype: torch.dtype) -> torch.Tensor:
        buf = bufs[slot]
        if buf is None or buf.numel() < need:
            buf = torch.empty(max(need, 4096), dtype=dtype, pin_memory=True)
            bufs[slot] = buf
        return buf[:need]

    def _materialize(self, plan: StepPlan) -> tuple[torch.Tensor, AttnMetadata]:
        """The plan's device tensors. Rows whose token is still on the device (`fill_rows`)
        are gathered from the pending step's sampled tensor on the driver; a worker leaves
        them and receives the driver's finished `input_ids` instead."""
        tokens, positions, slots = plan.tokens, plan.positions, plan.slots
        fill_rows, fill_src, logit_rows = plan.fill_rows, plan.fill_src, plan.logit_rows
        n, b = len(tokens), len(plan.seq_ids)
        dev = self.device
        pin = dev.type == "cuda"
        paged, tables, bs = plan.paged, plan.tables, self.config.block_size
        fast_async_decode = plan.pending_identity and self.tp.is_driver and not logit_rows

        # Pack BOTH int64 and int32 host staging buffers before launching H2D transfers so
        # the GPU never stalls mid-step waiting for Python to build block tables.
        if fast_async_decode:
            n64 = n + len(slots)
        else:
            n64 = 2 * n + len(slots) + len(fill_rows) + len(fill_src) + len(logit_rows)

        max_blocks = max((len(t) for t in tables), default=0) if paged else 0
        n32 = 2 * b + 1 + (b * max_blocks if paged and max_blocks else 0)

        if pin:
            slot = self._pin_idx
            self._pin_idx ^= 1
            h64_t = self._get_pin_buf(self._pin_i64, slot, n64, torch.int64)
            h32_t = self._get_pin_buf(self._pin_i32, slot, n32, torch.int32)
            h64 = h64_t.numpy()
            h32 = h32_t.numpy()
        else:
            h64 = np.empty(n64, dtype=np.int64)
            h32 = np.empty(n32, dtype=np.int32)
            h64_t = torch.from_numpy(h64)
            h32_t = torch.from_numpy(h32)

        if fast_async_decode:
            h64[:n] = positions
            if slots:
                h64[n:n + len(slots)] = slots
        else:
            h64[:n] = tokens
            h64[n:2 * n] = positions
            o = 2 * n
            if slots:
                h64[o:o + len(slots)] = slots
                o += len(slots)
            if fill_rows:
                m = len(fill_rows)
                h64[o:o + m] = fill_rows
                h64[o + m:o + 2 * m] = fill_src
                o += 2 * m
            if logit_rows:
                h64[o:o + len(logit_rows)] = logit_rows

        h32[:b] = plan.context_lens
        h32[b:2 * b + 1] = plan.cu
        decode_nonneg_bt = False
        if paged and max_blocks:
            bt_view = h32[2 * b + 1:].reshape(b, max_blocks)
            pad_val = 0 if not plan.is_prefill else -1
            decode_nonneg_bt = not plan.is_prefill
            if all(len(t) == max_blocks for t in tables):
                bt_view[:] = tables
            else:
                bt_view.fill(pad_val)
                for row_i, t in enumerate(tables):
                    bt_view[row_i, :len(t)] = t

        # Fire H2D copies back-to-back now that all host packing is finished.
        i64 = h64_t.to(dev, non_blocking=pin) if dev.type != "cpu" else h64_t
        i32 = h32_t.to(dev, non_blocking=pin) if dev.type != "cpu" else h32_t

        pos_slot_2d: torch.Tensor | None = None
        if fast_async_decode:
            assert self._pending is not None
            input_ids = self._pending.sampled_dev[:n]
            if paged:
                pos_slot_2d = i64.view(2, n)
                pos = pos_slot_2d[0]
                slot_mapping: torch.Tensor | None = pos_slot_2d[1]
            else:
                pos = i64[:n]
                slot_mapping = None
            logit_indices = None
        else:
            input_ids, pos = i64[:n], i64[n:2 * n]
            slot_mapping = i64[2 * n:3 * n] if paged else None
            if paged and not plan.is_prefill:
                pos_slot_2d = i64[n:3 * n].view(2, n)
            o = 2 * n + len(slots)
            if fill_rows:
                m = len(fill_rows)
                if self.tp.is_driver:
                    assert self._pending is not None
                    input_ids.index_copy_(0, i64[o:o + m],
                                          self._pending.sampled_dev.index_select(0, i64[o + m:o + 2 * m]))
                o += 2 * m
            logit_indices = i64[o:o + len(logit_rows)] if logit_rows else None

        meta = AttnMetadata(
            is_prefill=plan.is_prefill, seq_ids=plan.seq_ids, query_lens=list(plan.query_lens),
            context_lens=plan.context_lens, positions=pos,
            num_cached_tokens=plan.starts if plan.is_prefill else [],
            cu_seqlens_q=i32[b:2 * b + 1],
        )
        meta.context_lens_t = i32[:b]
        meta.logit_indices = logit_indices
        meta.pos_slot_2d = pos_slot_2d
        if paged:
            meta.slot_mapping = slot_mapping
            meta.block_tables = i32[2 * b + 1:2 * b + 1 + b * max_blocks].view(b, max_blocks)
            if decode_nonneg_bt:
                meta.block_tables_nonneg = meta.block_tables
            meta.block_size = bs
        return input_ids, meta

    def _postprocess(self, so: SchedulerOutput, sampled: list[int | None]) -> list[RequestOutput]:
        """Append/stop-check the sampled rows (`_advance` has already accounted the K/V).
        `sampled[i]` is None exactly where `so.prefill_complete[i]` is False. Detokenization
        for all sampled rows happens in one batched call."""
        now = time.perf_counter()
        eos_ids = self.eos_token_ids
        max_model_len = self.config.max_model_len
        emitted: list[tuple[Request, list[int], FinishReason | None]] = []
        for req, tok, qlen, done in zip(so.scheduled, sampled, so.query_lens, so.prefill_complete,
                                        strict=True):
            if not done:
                assert tok is None
                continue  # partial prefill chunk: K/V written, nothing to emit yet
            assert tok is not None
            if req.is_finished:
                continue  # async: aborted, or ended by its previous token, after this launch
            if isinstance(tok, list):  # speculative: verify the drafts against the model's rows
                new_tokens = self._verify_drafts(req, tok, qlen)
                reason = None
                kept: list[int] = []
                for t in new_tokens:
                    req.append_output(t)
                    kept.append(t)
                    reason = check_stop(req, t, eos_ids, max_model_len)
                    if reason is not None:
                        break
            else:
                out_ids = req.output_token_ids
                out_ids.append(tok)
                kept = [tok]
                sp = req.sampling_params
                if (tok in eos_ids and not sp.ignore_eos) or (sp.stop_token_ids and tok in sp.stop_token_ids):
                    reason = FinishReason.STOP
                elif len(out_ids) >= sp.max_tokens or len(req.prompt_token_ids) + len(out_ids) >= max_model_len:
                    reason = FinishReason.LENGTH
                else:
                    reason = None
            if req.first_token_time is None:
                req.first_token_time = now
            emitted.append((req, kept, reason))
        if not emitted:
            return []
        if self.detok.tokenizer is None:
            outputs: list[RequestOutput] = []
            for req, toks, reason in emitted:
                if reason is not None:
                    self.scheduler.finish_request(req, reason)
                    self.backend.free_sequence(req.seq_id)
                    self._final_text[req.request_id] = ""
                    while len(self._final_text) > FINAL_TEXT_KEEP:
                        self._final_text.popitem(last=False)
                outputs.append(RequestOutput(
                    request_id=req.request_id, new_token_ids=toks,
                    output_token_ids=list(req.output_token_ids), finished=reason is not None,
                    finish_reason=reason, text_delta="",
                    metrics=self._metrics(req) if reason is not None else {}))
            return outputs
        deltas = self.detok.update_batch(
            [r.request_id for r, _, _ in emitted], [r.output_token_ids for r, _, _ in emitted],
            [r.sampling_params.stop for r, _, _ in emitted],
            finals=[reason is not None for _, _, reason in emitted])
        outputs = []
        for (req, toks, reason), (text_delta, matched_stop) in zip(emitted, deltas, strict=True):
            if matched_stop is not None and reason is None:
                reason = FinishReason.STOP
            if reason is not None:
                self.scheduler.finish_request(req, reason)
                self.backend.free_sequence(req.seq_id)
                self._final_text[req.request_id] = self.detok.text(req.request_id)
                while len(self._final_text) > FINAL_TEXT_KEEP:
                    self._final_text.popitem(last=False)
                self.detok.reset(req.request_id)
            outputs.append(RequestOutput(
                request_id=req.request_id, new_token_ids=toks,
                output_token_ids=list(req.output_token_ids), finished=reason is not None,
                finish_reason=reason, text_delta=text_delta,
                metrics=self._metrics(req) if reason is not None else {}))
        return outputs

    def _verify_drafts(self, req: Request, rows: list[int], qlen: int) -> list[int]:
        """`rows[j]` is the model's greedy token at query position j (input: the real last
        token for j = 0, draft j-1 after). Keep the drafts the model agreed with plus its
        own token after them; give the rejected positions' K/V slots back."""
        from emberserve.spec import accepted_prefix

        drafts = req.draft_tokens
        assert qlen == 1 + len(drafts) == len(rows), (qlen, len(drafts), len(rows))
        a = accepted_prefix(drafts, rows)
        self.spec_drafted += len(drafts)
        self.spec_accepted += a
        # `_advance` counted all qlen positions as computed; only the first a + 1 hold
        # tokens the sequence actually has (last real token + accepted drafts).
        req.num_computed_tokens -= len(drafts) - a
        self.block_manager.truncate(req.seq_id, req.num_computed_tokens)
        req.draft_tokens = []
        return drafts[:a] + [rows[a]]

    @staticmethod
    def _metrics(req: Request) -> dict:
        m = {"num_prompt_tokens": req.num_prompt_tokens,
             "num_output_tokens": req.num_output_tokens}
        if req.first_token_time and req.arrival_time:
            m["ttft_s"] = req.first_token_time - req.arrival_time
        if req.finished_time and req.first_token_time and req.num_output_tokens > 1:
            m["tpot_s"] = (req.finished_time - req.first_token_time) / (req.num_output_tokens - 1)
        if req.finished_time and req.arrival_time:
            m["e2e_s"] = req.finished_time - req.arrival_time
        return m

    # ---- convenience -------------------------------------------------------------------
    def output_text(self, request_id: str) -> str:
        """Text so far for a live request, or the full text of a finished one (popped; the
        last `FINAL_TEXT_KEEP` finished requests are kept)."""
        if request_id in self._final_text:
            return self._final_text.pop(request_id)
        return self.detok.text(request_id)

    def pd_stats(self) -> dict[str, int | bool]:
        """Telemetry for symmetric P/D transitions, CUDA graph reuse, and L2 KV transfers."""
        gr = self.graph_runner
        hc = self.host_cache
        return {
            "pd_transitions": self.pd_transitions,
            "decode_graph_steps": self.decode_graph_steps,
            "prefill_or_mixed_steps": self.prefill_or_mixed_steps,
            "graph_captures": gr.capture_count if gr is not None else 0,
            "graph_replays": gr.replay_count if gr is not None else 0,
            "graph_eager_fallbacks": gr.eager_fallback_count if gr is not None else 0,
            "graph_addresses_intact": gr.verify_addresses() if gr is not None else True,
            "l2_h2d_blocks": hc.h2d_blocks_copied if hc is not None else 0,
            "l2_d2h_blocks": hc.d2h_blocks_copied if hc is not None else 0,
            "l2_h2d_bytes": hc.h2d_bytes_copied if hc is not None else 0,
            "l2_d2h_bytes": hc.d2h_bytes_copied if hc is not None else 0,
            "l2_pipelined_steps": hc.pipelined_prefetch_steps if hc is not None else 0,
            "l2_bulk_steps": hc.bulk_prefetch_steps if hc is not None else 0,
        }

    def reset(self) -> None:
        """Drop all requests and cache state (used between benchmark runs)."""
        self._pending = None
        self._final_text.clear()
        if self.tp.size > 1 and self.tp.is_driver:
            tpdist.broadcast_object(("reset",))
        for rid in [r.request_id for r in list(self.scheduler.running) + list(self.scheduler.waiting)]:
            self.abort_request(rid)
        self.backend.reset()
        if self.host_cache is not None:
            self.host_cache.reset()
        self.block_manager.reset()
        self.stats.clear()
        self.pd_transitions = 0
        self.decode_graph_steps = 0
        self.prefill_or_mixed_steps = 0
        self._last_step_was_prefill = None
