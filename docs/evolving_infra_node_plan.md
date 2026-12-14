# Evolving Infra on Commodity PCIe Gen5 Nodes: Systems Design Plan

Part of [emberserve](../README.md). Branch: `evolving-infra-node` (stacked on `opt-host-step` `873e204` and `nsys-step-profile` `4d6f00c`).

## 1. Problem Statement & Hardware Gap

Evolving Infra (arXiv:2611.12304, Nov 2026) demonstrates node-level KV tiering, dynamic prefill/decode role shifting, and agentic context lifecycle management, but relies on two assumptions absent from commodity cloud deployments:

1. **Coherent NVLink-C2C interconnect (~900 GB/s bidirectional, ~450 GB/s unidirectional):** On GB300 superchips, restoring 32,768 cached tokens of Qwen2.5-7B FP16 KV (`1.88 GB` across 28 layers, `57.3 KB/tok`) takes `~4.2 ms` total (`~0.15 ms/layer`), which sits below a single H100/B200 batch-1 layer weight-read floor (`~0.17 ms/layer`). Even coarse or synchronous host-to-device (H2D) transfers appear nearly free. On commodity x86 Runpod H100/H200 pods connected via **PCIe Gen5 x16** (`64.0 GB/s` raw unidirectional, `~52-56 GB/s` sustained pinned DMA payload), that same 32K-token FP16 KV restore takes **`34.2 ms`** (`1.22 ms/layer`) - an 8.2x unidirectional bandwidth cliff that stalls decode TPOT unless transfers are pipelined per layer on an independent copy stream and optionally compressed to FP8.
2. **Explicit client lifecycle hooks:** Evolving Infra assumes cooperating agent frameworks emit explicit RPCs on context compaction, tool-wait sleep, and sub-agent fork/join. Production inference endpoints expose a **stateless OpenAI `/v1/chat/completions` API** (`emberserve/server/app.py`), where agent harnesses silently rewrite middle conversation turns during compaction and pause parent branches across multi-second tool executions without out-of-band signals.

Additionally, multimodal and selective-decoding workloads (including **VL-JEPA / H-JEPA** architectures that scan continuous input streams in latent space and intermittently trigger high-token selective-decoding prefill bursts) require a single worker loop to absorb sudden prefill spikes and immediately return to low-latency decode without invalidating or recapturing CUDA graphs.

---

## 2. Current `emberserve` Touchpoint Audit

| Subsystem | Current Implementation | Gap for PCIe Gen5 Agentic / Multimodal Serving |
|---|---|---|
| **Nsight Systems Attribution** (`scripts/profile_step.py`, `scripts/nsys_step_report.py`, `tests/test_nsys_step_report.py`) | Maps `KERNEL`, `MEMCPY`, `MEMSET`, and `GRAPH_TRACE` rows via `(globalPid >> 24, correlationId)` to `"decode N=<batch>"` NVTX ranges; reports `period_ms`, `busy_ms`, `in_step_idle_ms`, `between_idle_ms`, `busy_pct`, `launch_api_ms`, and `sync_ms`. | Treats `CUPTI_ACTIVITY_KIND_MEMCPY` as undifferentiated GPU busy time; does not inspect `copyKind`, `bytes`, or `streamId`, and cannot separate hidden copy-stream H2D overlap from exposed H2D GPU stalls or D2H eviction spills. |
| **KV Cache & Block Bookkeeping** (`emberserve/kv/cache.py`, `emberserve/kv/block_manager.py`, `emberserve/kv/prefix_cache.py`) | Single-tier HBM `PagedKVCache` (`[num_blocks, block_size, Hkv, D]`) and `PagedLatentCache` (`[num_blocks, block_size, latent_dim]`); `BlockManager` tracks a single HBM free deque + refcounts; `PrefixCache` indexes 64-bit `blake2b` prefix-chained hashes (`prev_hash`, `token_ids`) with a flat timestamp-LRU `_evictable` `OrderedDict`. | Evicting a block destroys its KV permanently (requiring full recompute on re-admission); prefix-chained hashing + flat LRU cannot distinguish dead pre-compaction middle blocks from sleeping parent sub-agent branches. |
| **Scheduler, Graphs & Step Loop** (`emberserve/sched/scheduler.py`, `emberserve/attn/cuda_graphs.py`, `emberserve/attn/piecewise_graphs.py`, `emberserve/engine.py`) | Continuous batching (`_schedule_prefill`, `_schedule_decode`, `_schedule_chunked`); `CUDAGraphRunner` captures full-model decode buckets `(1..256)` using static device buffers and `scratch_block = num_blocks - 1`; `_step_async` pipelines host step `N+1` over GPU step `N` via double-buffered pinned `_pin_i64`/`_pin_i32`. | No async L2->L1 prefetch stage before or inside `_forward`; transitions between large prefill bursts (e.g., VL-JEPA selective-decoding spikes) and padded decode buckets lack explicit copy-stream event barriers, graph-pool isolation invariants, and `GRAPH_TRACE` regression gates against graph teardown/recapture. |

---

## 3. Four-PR Architecture & Milestone Plan

```mermaid
flowchart LR
    PR1["PR 1: nsys Copy-Stream Overlap Attribution"] --> PR2["PR 2: Pinned Host-DRAM L2 & Layer-Pipelined Prefetch"]
    PR2 --> PR3["PR 3: CUDA-Graph-Safe Symmetric P/D Loop"]
    PR2 --> PR4["PR 4: Stateless Compaction & Sleeping-Branch Eviction"]
```

### PR 1: `nsys` Copy-Stream Overlap Attribution

**Goal:** Measure H2D/D2H KV DMA traffic and quantify exact hardware overlap against active compute kernels and CUDA graph replays from Nsight Systems SQLite exports, without breaking legacy minimal SQLite schemas.

* **Schema Inspection (`scripts/nsys_step_report.py`):**
  * Dynamically probe `PRAGMA table_info(CUPTI_ACTIVITY_KIND_MEMCPY)` for optional columns `globalPid`, `copyKind`, `bytes`, and `streamId` (falling back to `NULL` when absent so existing 3-column `(start, end, correlationId)` test fixtures behave identically).
  * Scope attribution by `(globalPid >> 24, correlationId)` when `globalPid` is present (isolating multi-process / TP worker traces) and fall back to bare `correlationId` otherwise.
  * Map CUPTI `CUpti_ActivityMemcpyKind` codes: `copyKind == 1` (`HTOD`) and `copyKind == 2` (`DTOH`), with optional `--min-kv-bytes` filtering (default `0`; set e.g. `4096` on full-engine traces to exclude sub-kilobyte `_materialize` / `_PendingStep` metadata copies from KV transfer totals while retaining them in overall `busy_ms` and `ops`).
* **Interval Set Algebra:**
  * For each attributed decode step $i$, let $H_i$ be the set of H2D KV intervals, $D_i$ the set of D2H KV intervals, and $C_{\text{proc}}$ the union of all compute intervals (`CUPTI_ACTIVITY_KIND_KERNEL` and `CUPTI_ACTIVITY_KIND_GRAPH_TRACE`, excluding `MEMCPY` and `MEMSET`) attributed to the process's decode steps (capturing both intra-step layer-pipelined compute overlap and cross-step `--async-scheduling` compute overlap).
  * Per-step H2D KV time: $|U_{H_i}| = \text{union\_ns}(H_i)$; per-step D2H KV time: $|U_{D_i}| = \text{union\_ns}(D_i)$.
  * Per-step exposed H2D stall (H2D intervals where neither a compute kernel nor a graph trace is active on the GPU):
    $$\text{exposed\_ns}(H_i, C_{\text{proc}}) = |U_{H_i}| - |U_{H_i} \cap C_{\text{proc}}| = \text{union\_ns}(H_i) - \text{clipped\_union\_ns}(C_{\text{proc}}, U_{H_i})$$
  * Report per-batch medians `h2d_kv_ms`, `d2h_kv_ms`, and `h2d_exposed_stall_ms` alongside window-wide `h2d_overlap_pct`:
    $$\text{h2d\_overlap\_pct} = \begin{cases} 100.0 \times \dfrac{|U_H| - |U_H \setminus C_{\text{proc}}|}{|U_H|} & \text{if } |U_H| > 0 \\ 0.0 & \text{if } |U_H| = 0 \end{cases}$$
    where $U_H = \bigcup_{a \in \text{measured}} U_{H_a}$. Computing `h2d_overlap_pct` over the union of measured steps avoids a `0.0%` median artifact on bursty workloads where >50% of steady-state decode steps perform zero H2D transfers.
* **Verification (`tests/test_nsys_step_report.py`):** Deterministic synthetic SQLite tests covering (1) 100% hidden H2D overlap on a separate `streamId`, (2) partial H2D overlap, (3) serialized H2D stall (`0%` overlap), (4) concurrent D2H spill (verifying D2H does not mask H2D stall when compute is idle), (5) multi-process `globalPid` isolation, and (6) legacy column-light SQLite fixtures.

---

### PR 2: Pinned Host-DRAM L2 Tier & Layer-Pipelined Async Prefetch

**Goal:** Hide PCIe Gen5 x16 KV restoration latency underneath per-layer transformer compute using a two-tier block allocator and a dedicated DMA stream synchronized via lightweight CUDA events.

* **Two-Tier KV Storage (`emberserve/kv/cache.py` & `emberserve/kv/l2_cache.py`):**
  * **L1 (GPU HBM):** Existing `PagedKVCache` / `PagedLatentCache` tensors (`[num_l1_blocks, block_size, ...]`), preserving static base pointers so `CUDAGraphRunner` and `flash_attn_with_kvcache` require zero kernel signature changes.
  * **L2 (Pinned Host DRAM):** Page-locked host tensors allocated once at engine init (`pin_memory=True`) across dense (`[num_l2_blocks, block_size, Hkv, D]`) and MLA (`[num_l2_blocks, block_size, latent_dim]`) caches, supporting lossless `fp16`/`bf16` and optional ~2x bandwidth-compressed `fp8_e4m3fn` storage (KIVI-style channel-centered Key/Latent residuals with per-block channel `fp16`/`bf16` mean and scale plus per-token-head Value scales, `50.78%` of FP16 bytes at `block_size=256`, coalesced host DMA slabs, and fused 16-bit `torch.addcmul` dequantization).
* **Two-Tier Block State Machine (`emberserve/kv/block_manager.py`):**
  * Extend block residency states: `L1_REFERENCED`, `L1_EVICTABLE`, `L2_RESIDENT` (hash indexed in `PrefixCache` -> `l2_block_id`, zero L1 footprint), and `FREE`.
  * On L1 pressure, clean `L1_EVICTABLE` blocks demote to `L2_RESIDENT` via async D2H copy on `kv_d2h_stream` (recording `ev_d2h_done[l1_block]` before L1 overwrite; dirty blocks already mirrored to L2 skip D2H).
* **Layer-Pipelined Async H2D Prefetch (`emberserve/engine.py`, `emberserve/model/qwen2.py`):**
  * Dedicated non-blocking stream `kv_prefetch_stream = torch.cuda.Stream()` and pre-allocated per-layer `torch.cuda.Event(enable_timing=False)` array `ev_h2d_done[0..L-1]`.
  * When a scheduled sequence hits $m$ blocks in `L2_RESIDENT`, `BlockManager` reserves $m$ target L1 blocks immediately so block tables are static before step launch:
    1. Before layer `0` (or overlapping the tail of step `N-1` under `async_scheduling`), enqueue async H2D copies for layer `0` L2->L1 blocks on `kv_prefetch_stream` and record `ev_h2d_done[0]`.
    2. For layer $l \in [0, L-1]$: compute stream executes `compute_stream.wait_event(ev_h2d_done[l])`; concurrently, `kv_prefetch_stream` enqueues layer $l + 1$ block copies (`non_blocking=True` gather/scatter via pinned host staging or batched `cudaMemcpyAsync`) and records `ev_h2d_done[l + 1]` before layer $l$ attention + MLP run on `compute_stream`.
  * Note on CUDA graphs: Steps requiring L2->L1 restoration execute on the admission/wake step (prefill or piecewise-graph mixed step); once resident in L1, subsequent pure decode steps replay full `CUDAGraphRunner` buckets with zero stream-wait nodes inside the captured decode graph.
* **Roofline & Microbenchmark (`scripts/bench_pcie_kv_overlap.py`):**
  * **Analytical mode (`$0` CPU):** Exact two-stream event timeline recurrence comparing per-layer compute time $T_{\text{comp,layer}} = \max(T_{\text{hbm}}, T_{\text{math}}, t_{\text{floor}})$ against per-layer H2D DMA time $T_{\text{h2d,layer}} = t_{\text{dma}} + \text{Bytes}_{\text{h2d,layer}} / B_{\text{link,eff}}$ across interconnect profiles (`pcie_gen5_x16`, `pcie_gen4_x16`, `nvlink_c2c_gb300`), GPU profiles (`h100_sxm`, `h100_pcie`, `h200_sxm`), batch token counts, context lengths, and `fp16` vs. `fp8` KV.
  * **CUDA microbenchmark mode (Pod):** Allocates real pinned L2 slabs and HBM L1 caches, executes serialized vs. layer-pipelined H2D + GEMM/attention steps wrapped in `"decode N=<batch>"` NVTX ranges, and validates measured `nsys_step_report.py` `h2d_overlap_pct` and `h2d_exposed_stall_ms` against the analytical model.

---

### PR 3: CUDA-Graph-Safe Symmetric P/D Loop

**Goal:** Absorb bursty prefill spikes (including VL-JEPA / H-JEPA selective-decoding bursts) interleaved with steady-state decode inside a single worker loop with zero `CUDAGraphRunner` teardown, recapture, or memory-pool corruption.

* **Execution Routing & Pool Hygiene (`emberserve/attn/cuda_graphs.py`, `emberserve/attn/piecewise_graphs.py`, `emberserve/engine.py`):**
  * **Strict Address Invariant:** `CUDAGraphRunner` binds parameter pointers, `PagedKVCache` base pointers, and its own static input/output tensors (`input_ids`, `_pos_slot`, `block_tables`, `context_lens`, `logits`) at capture time. Assert `_tensor_addresses(model)` and KV cache `data_ptr()` stability across P<->D transitions.
  * **Memory Pool Isolation:** Eager prefill bursts (`is_prefill=True`, e.g., a 4K-8K token VL-JEPA selective-decoding burst) run on the default stream allocator inside the pre-reserved `activation_reserve_bytes` budget (`emberserve/engine.py`), never aliasing `CUDAGraphRunner._pool` while a decode step is in flight. When `PiecewiseGraphRunner` is enabled, prefill/mixed chunks route through `(graphs_pre[l, T], eager attend, graphs_post[l, T])` and pure decode steps (`not so.is_prefill`) immediately route back to `CUDAGraphRunner.run`.
  * **Padding & Async Handoff Hygiene:** When transitioning `Decode(B1) -> PrefillBurst(P) -> Decode(B2)`, `_dirty_rows` in `CUDAGraphRunner` tracks the last replayed decode batch `B1` (not `P`), zero-filling `[B2, _dirty_rows)` to `scratch_block` cleanly; `_PendingStep` resolves variable-row `sampled_reqs` across mixed-to-decode boundaries without forcing a host sync when `repetition_penalty == 1.0`.
  * **Selective-Decoding Burst Harness:** Add a deterministic workload generator modeling VL-JEPA selective-decoding arrivals (bursty $K$-token latent/encoder-triggered prefill chunks injected into $N$ ongoing decode streams at configurable duty cycles).
* **Verification:** Assert via `nsys` SQLite inspection that `CUPTI_ACTIVITY_KIND_GRAPH_TRACE` launches match the exact count of pure-decode steps, zero `cudaGraphInstantiate` / `cudaGraphExecDestroy` calls occur after `cudaProfilerStart`, and logits match eager reference within FP16/BF16 tolerance.

---

### PR 4: Zero-Touch Stateless Compaction & Sleeping-Branch Eviction

**Goal:** Infer context compaction and sub-agent branching purely from stateless `/v1/chat/completions` token sequences, immediately freeing superseded middle blocks while preserving sleeping parent branches in L2 Host DRAM.

* **Failure Mode of Chained-Prefix LRU (`emberserve/kv/prefix_cache.py`):**
  * Suppose an agent at turn $t$ has tokenized prompt $[P_{0..k-1},\; M_{k..m},\; S_{m+1..n}]$ (system/task prefix $P$, stale file views / verbose tool logs $M$, recent working suffix $S$).
  * Before turn $t+1$, the client harness compacts $M_{k..m} \to C_{k..k'}$ ($k' \ll m$) and sends $[P_{0..k-1},\; C_{k..k'},\; S'_{k'+1..n'}]$.
  * Simultaneously, a parent orchestrator branch $B_{\text{parent}}$ pauses for 15-60 seconds waiting on a sub-agent or test suite run.
  * Under pure timestamp LRU, the just-touched dead blocks $M_{k..m}$ and stale-prefix blocks $S_{m+1..n}$ have *newer* timestamps than $B_{\text{parent}}$, causing L1/L2 eviction to drop $B_{\text{parent}}$ while retaining dead pre-compaction blocks that will never be queried again.
* **Rolling Chunk-Hash DAG Lineage Inference:**
  * Alongside the causal prefix-chain hash $h_{\text{chain}}(i) = \text{blake2b}(h_{\text{chain}}(i-1), \text{toks}_i)$ (used for exact causal KV reuse), compute a position-independent chunk hash $h_{\text{chunk}}(i) = \text{blake2b}(\text{NONE}, \text{toks}_i)$ (or rolling Rabin/buzhash anchor at message/block boundaries, $O(1)$ per token / $O(\text{blocks})$ per turn, pure Python/C-stdlib `blake2b`).
  * Maintain a lightweight bounded `LineageTracker` over recent stateless trajectories keyed by root prefix hash $h_{\text{chain}}(\min(r, \text{root\_blocks}))$:
    1. **Compaction Detection:** When a new request shares prefix blocks $[0..k-1]$ with a recent leaf $L_{\text{prev}}$ ($k \ge 1$), diverges at block $k$, has shorter or rewritten interior, and re-matches $\ge 1$ position-independent chunk/anchor hashes from $L_{\text{prev}}$'s tail (or shrinks total length while continuing the same root + tool-schema prefix with no concurrent sibling activity), classify $L_{\text{prev}}$'s suffix blocks $[k..\text{end}]$ with `ref_count == 0` as **`DEAD_COMPACTED` (Tier 0 eviction priority)**: reclaim immediately in L1 without wasting PCIe D2H bandwidth spilling them to L2.
    2. **Sleeping-Branch Detection:** When two or more trajectories diverge from an internal prefix node $h_{\text{chain}}(p)$ (sub-agent fan-out or tree search) or a leaf ends at a tool-call stop sequence without a successor yet within the tool-wait horizon $\tau_{\text{sleep}}$, tag blocks $[0..p]$ and paused tool-wait leaves as **`SLEEPING_BRANCH` (protected in L2)**: demote from L1 to L2 under HBM pressure, but rank behind single-use completed leaves and `DEAD_COMPACTED` blocks in L2 eviction.
* **Three-Class Eviction Priority Order:**
  1. `DEAD_COMPACTED` (reclaim L1 immediately, skip L2 spill)
  2. `COMPLETED_SINGLE_PATH` / cold unbranched tails (evict deepest-block-first per `BlockManager.free`)
  3. `SLEEPING_BRANCH` & high-fanout shared prefixes (retain in L2 pinned DRAM; prefetch layer-pipelined to L1 on wake)
* **Offline `$0` CPU Trace Replay Benchmark (`scripts/bench_trace_eviction.py`):**
  * Replay real public coding-agent trajectories from `/Users/ashwinsreedhar/development/warmtier/data` under constrained L1 HBM + L2 Host DRAM budgets, comparing (a) HBM-only prefix LRU, (b) L1+L2 flat timestamp LRU, and (c) L1+L2 DAG-aware compaction + sleeping-branch eviction on cached-token hit rate, avoided prefill FLOPs, L2 PCIe bytes transferred, and wake TTFT estimated via the PR 2 PCIe Gen5 roofline.

---

## 4. Pre-Launch Checkpoint Protocol (Mandatory Before Any Paid GPU Pod)

No paid Runpod GPU compute may be provisioned until all items below pass `$0` local verification:

1. **`REPRODUCIBILITY_LOCK.json` & Non-Gated Public Benchmarks:**
   * All datasets and model checkpoints must be non-gated (`gated=False`, anonymous HTTP `200` verified pre-boot) and pinned by immutable Hugging Face commit SHA, file SHA-256, and deterministic row IDs (zero `.pkl` artifacts; `.safetensors` + JSON/Ed25519 `.sig.json` manifests only):
     * `nebius/SWE-agent-trajectories`: HF commit `68195a1450865274106246d0d0296a1d6807b88e` (12 parquet shards on disk in `/Users/ashwinsreedhar/development/warmtier/data/nebius/data/train-00000-of-00012.parquet` .. `train-00011-of-00012.parquet`, shard 0 LFS SHA-256 `5a395e8c7bb8ddc4b8f4d268506b3a0e2cf9b5ec3922600117322fe788067a13`).
     * `nvidia/Open-SWE-Traces`: HF commit `ff9795fd83e47a856aacbbe8c3775ba5ec3100c8` (silver-processed views/chunks/runs on disk in `/Users/ashwinsreedhar/development/warmtier/data/silver/claudecode/`).
     * Target checkpoints: `Qwen/Qwen2.5-0.5B-Instruct` (`7ae557604adf67be50417f59c2c2f167def9a775`) and `Qwen/Qwen2.5-7B-Instruct` (`a09a35458c702b33eeacc393d103063234e8bc28`).
2. **Schema & Prompt-Formatting Invariants:**
   * Verified on `nebius/SWE-agent-trajectories` Arrow schema: `trajectory` is `list<struct<cutoff_date: string, mask: bool, role: string, system_prompt: string, text: string>>`. Turn `0` (`role == "system"`) stores the system prompt in `system_prompt` while `text` is empty (`""`), whereas `role in ("user", "ai")` stores content in `text` while `system_prompt` is empty. Trace loaders must extract `turn["system_prompt"] if turn["role"] == "system" else turn["text"]` (with fallback `turn.get("text") or turn.get("system_prompt") or ""`) and assert non-empty system prompt extraction so prefix-sharing statistics are never distorted by dropped system prompts.
   * Split disjointness: group any multi-trajectory calibration vs. evaluation slices by repository / `instance_id` prefix (`0%` `instance_id` and repo overlap across calibration vs. evaluation splits).
3. **Statistical & Measurement Rigor:**
   * Report paired medians, interquartile ranges, and paired bootstrap 95% confidence intervals across identical arrival traces (fresh engine/cache state per policy, avoiding cross-run cache contamination).
   * Distinguish exact arithmetic identities (lossless FP16 L2 restore -> bit-identical KV) from finite-precision approximations (FP8 L2 KV quantization -> measure exact full-vocabulary `float64` KL divergence $D_{\text{KL}}(P_{\text{fp16}} \,\|\, P_{\text{fp8}})$ over prompt/decode logits rather than top-K lower bounds, alongside `bf16`/`fp16` batch-invariance bounds).
4. **Budget & Sibling-Pod Safety Guardrails:**
   * Shared Runpod account allocation: verified `clientBalance = \$59.67` (`currentSpendPerHr = \$0.00/hr`, `0` existing pods/endpoints/volumes), with a **hard `\$15.00` `clientBalance` reserve floor** (`\$44.67` usable compute budget).
   * Query `runpodctl user`, `runpodctl pod list`, and `runpodctl gpu list` right before provisioning; never stop, remove, or mutate any sibling-project pod or network volume.
   * Two-tier hardware allocation (`--min-cuda-version 12.8`, Secure Cloud default, provisioned only after all PR 1-4 `\$0` CPU tests and `REPRODUCIBILITY_LOCK.json` pass):
     * **Smoke tier:** `NVIDIA GeForce RTX 4090` or `NVIDIA L40S` (`\$1.09/hr`), with fallback to `NVIDIA A100-SXM4-80GB` (`\$2.19/hr`), for fast `nsys` copy-stream attribution and CUDA-graph symmetric P/D verification.
     * **Primary PCIe Gen5 tier:** `NVIDIA H100 PCIe` (80 GB) or `NVIDIA H100 NVL` (94 GB PCIe Gen5 x16, `\$3.19/hr`), with fallback to x86 `NVIDIA H100 80GB HBM3` (`\$4.39/hr`, CPU-DRAM-to-HBM over x86 PCIe Gen5 x16), for primary Gap A L2->L1 layer-pipelined KV prefetch benchmarks.
   * Attach an automated self-teardown watchdog (`runpodctl pod remove <new-pod-id>`) scoped strictly to the newly provisioned pod ID so idle, faulted, or floor-approaching runs terminate cleanly (`pod remove`, not `pod stop`, avoiding idle container-disk charges) before `clientBalance` can breach `\$15.00`.

---

## 5. Verified Empirical Results (CPU + PCIe Gen5 x16 H100)

All artifacts are sealed in `results/evolving_infra_*.json` and signed in `results/evolving_infra_manifest.sig.json` against `REPRODUCIBILITY_LOCK.json` (total Runpod GPU spend across all smoke and H100 stages: `\$1.52`, ending `clientBalance = \$58.15`, `0` active pods, `\$0.00/hr` burn).

### 5.1 PR 1 & PR 2: Nsight Systems Copy-Stream Overlap on x86 PCIe Gen5 x16 (`NVIDIA H100 80GB HBM3`, `Qwen2.5-7B` Geometry, `ctx = 16,384`)

Measured sustained pinned H2D DMA bandwidth: `54.57 - 54.84 GB/s` (matching the `55.0 GB/s` analytical PCIe Gen5 x16 roofline within `0.8%`).

| Batch Tokens | FP16 `h2d_kv_ms` (`939.52 MB`) | FP16 `h2d_exposed_stall_ms` | FP16 `h2d_overlap_pct` | FP8 `h2d_kv_ms` (`469.76 MB`) | FP8 `h2d_exposed_stall_ms` | FP8 `h2d_overlap_pct` |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `17.132 ms` | `13.682 ms` | `20.06%` | `8.624 ms` | `5.178 ms` | `39.87%` |
| `64` | `17.140 ms` | `13.663 ms` | `20.23%` | `8.631 ms` | `5.143 ms` | `40.22%` |
| `512` | `17.071 ms` | `11.228 ms` | `34.13%` | `8.582 ms` | `2.773 ms` | `67.49%` |
| `2048` | `17.076 ms` | `0.375 ms` | `97.48%` | `8.589 ms` | `0.203 ms` | `97.38%` |

### 5.2 PR 2: End-to-End `LLMEngine` L2 Wake Latency & Exact `float64` Full-Vocabulary KL (`Qwen2.5-7B-Instruct`, `paged_flash`, `block_size = 256`, Verbatim `nebius/SWE-agent-trajectories` Eval Text)

| Context (`ctx`) | Query (`q`) | `no_l2_recompute` p50 | `l2_fp16_serialized` p50 | `l2_fp16_pipelined` p50 | `l2_fp8_pipelined` p50 | FP16 Pipe vs. Recomp | FP8 Pipe vs. Recomp | FP8 vs. FP16 Mean KL (nats) | FP8 vs. FP16 Max KL (nats) | FP8 Top-1 Match |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4,096` | `64` | `107.35 ms` | `18.51 ms` | `18.36 ms` | `19.60 ms` | `5.85x` | `5.48x` | `4.42e-4` | `8.09e-3` | `100.0%` |
| `8,192` | `64` | `227.22 ms` | `27.84 ms` | `37.46 ms` | `37.30 ms` | `6.06x` | `6.09x` | `4.48e-6` | `1.42e-4` | `100.0%` |
| `16,384` | `64` | `526.65 ms` | `47.71 ms` | `45.78 ms` | `38.40 ms` | `11.50x` | `13.72x` | `5.02e-7` | `2.00e-5` | `100.0%` |
| `4,096` | `512` | `118.93 ms` | `28.15 ms` | `24.56 ms` | `26.32 ms` | `4.84x` | `4.52x` | `2.79e-4` | `7.98e-3` | `99.0%` |
| `8,192` | `512` | `244.90 ms` | `47.66 ms` | `36.01 ms` | `36.21 ms` | `6.80x` | `6.76x` | `1.64e-4` | `2.95e-2` | `100.0%` |
| `16,384` | `512` | `539.26 ms` | `64.85 ms` | `49.66 ms` | `52.56 ms` | `10.86x` | `10.26x` | `8.18e-5` | `9.84e-3` | `100.0%` |

Note on `ctx = 8,192, q = 64`: at small query budgets (`q = 64`, `~4 ms` compute), per-layer CUDA event wait overhead on `compute_stream` can exceed the hidden compute window (`37.46 ms` pipelined vs. `27.84 ms` serialized), whereas at `ctx = 16,384` (`38.40 ms` FP8 pipelined vs. `47.71 ms` FP16 serialized) and across all `q = 512` rows (`36.01 ms` vs. `47.66 ms` at `ctx = 8,192`; `49.66 ms` vs. `64.85 ms` at `ctx = 16,384`), layer-pipelined prefetch consistently outperforms serialized H2D.

### 5.3 PR 3: Symmetric P/D Loop Under VL-JEPA Selective-Decoding Bursts (`Qwen2.5-7B-Instruct`, `NVIDIA H100 80GB HBM3`)

* Workload: `16` concurrent decode sequences interleaved with `4` injected `2 x 1,024`-token prefill bursts (`--enable-cuda-graphs --enable-chunked-prefill --async-scheduling`, `9` P<->D transitions).
* Pre-burst decode p50: `6.404 ms`; burst step p50: `28.606 ms`; post-burst decode p50: `6.462 ms` (`+0.91%` delta, `99.48%` GPU `busy_pct` at `N=16`).
* `CUPTI_ACTIVITY_KIND_GRAPH_TRACE` verification (`--verify-graphs`): `ok = true`, `75/75` attributed decode steps executed via `GRAPH_TRACE`, `graph_captures = 1`, `recapture_api_calls = []`, `4/4` post-burst decode resumptions replayed existing captured graphs without teardown or address drift.

### 5.4 PR 4: Stateless DAG Compaction & Sleeping-Branch Eviction on Public Coding-Agent Traces (`\$0` CPU, Disjoint `evaluation` Split)

| Dataset | Events / Primary Rollouts | `l1_only_lru` Hit Rate | `l1_l2_flat_lru` Hit Rate (L2 Tokens) | `l1_l2_dag` Hit Rate (L2 Tokens) | Paired Delta Mean / Median | Paired Bootstrap 95% CI | Improved / Regressed | D2H Spill Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nebius/SWE-agent-trajectories` | `472` / `20` | `58.00%` | `63.32%` (`66,816`) | `66.79%` (`101,664`) | `+3.17%` / `+2.23%` | `[+1.76%, +4.58%]` | `17 / 1` | `-10.5%` (`713` dead blocks reclaimed, `3,045 MB` saved) |
| `nvidia/Open-SWE-Traces` | `450` / `20` | `11.55%` | `11.94%` (`6,800`) | `12.44%` (`15,552`) | `+0.59%` / `+0.57%` | `[+0.40%, +0.86%]` | `18 / 1` | `-0.6%` (`+128.7%` L2 hit tokens) |
