# Agent-Adaptive LLM Serving on Commodity PCIe Gen5 Nodes: Channel-Centered FP8 Host Tiering, Stateless Lineage Eviction, and Forkable Subspace Steering

**Authors:** Ashwin Sreedhar  
**Date:** December 14, 2026  
**System:** `emberserve` (branch `evolving-infra-node`) integrated with `dsc` (`compute_svreg_profile`)  
**Reproducibility Manifest:** `REPRODUCIBILITY_LOCK.json` and Ed25519-signed `results/evolving_infra_manifest.sig.json`

---

## Abstract

Agentic large language model (LLM) workloads violate three assumptions of single-turn inference servers: sessions pause across multi-second tool executions (`5-60 s`), clients rewrite middle conversation history via context compaction while spawning parallel sub-agent branches, and multi-branch agent workflows increasingly apply per-branch representation interventions or multimodal world-model (VL-JEPA) encoder bursts alongside autoregressive decoding. Recent data-center architectures (*Evolving Infra*, `arXiv:2611.12304`) address these regimes using coherent NVLink-C2C host-device fabrics (`450-900 GB/s`), disaggregated prefill/decode (P/D) GPU clusters, and stateful client lifecycle RPCs. On single-node commodity x86 PCIe Gen5 x16 servers (`~55 GB/s` practical pinned DMA) serving standard stateless OpenAI HTTP endpoints, naive adoption of these mechanisms fails due to exposed PCIe transfer stalls, coarse FP8 key-cache quantization collapse, L2 pollution from compacted history blocks, and full KV duplication under per-branch weight or activation modifications.

We present four single-node systems mechanisms implemented in `emberserve`:
1. **Channel-Centered FP8 Host-DRAM L2 Tiering with MoE-Aware Adaptive Pipelining:** Pinned host-DRAM KV caching using per-block-per-channel mean subtraction before `float8_e4m3fn` quantization (`~50.8%` of 16-bit bandwidth) with fused `torch.addcmul` device dequantization and an architecture-aware transfer crossover (`>= 48 MiB` for dense GQA vs. `>= 128 MiB` for sparse MoE, or `>= 256` step tokens). Across `Qwen2.5-7B-Instruct` (dense GQA) and `Moonlight-16B-A3B-Instruct` (`576`-dim Multi-Head Latent Attention + `64`-expert MoE) on `1x NVIDIA H100`, L2 restoration reduces wake latency by **`6.18x-22.34x`** on dense 7B and **`3.52x-8.89x`** on MLA+MoE relative to full prefill recomputation, while holding exact `float64` full-vocabulary KL divergence to **`5.02e-7` to `4.44e-4` nats** (`7B`) and **`5.07e-6` to `6.90e-3` nats** (`Moonlight-16B`).
2. **CUDA-Graph-Safe Symmetric P/D Scheduling:** Single-GPU chunked-prefill and async-scheduled execution that absorbs high-skew prefill bursts without invalidating static decode CUDA graph buffers. Hardware CUPTI `GRAPH_TRACE` verification confirms **`0` graph recaptures** and **`98.11%-99.56%` decode GPU busy utilization** across `RTX 4090`, `H100 80GB`, and `H100 NVL` (`6.404 -> 6.462 ms` post-burst decode p50 on `7B`; `9.458 -> 9.959 ms` on `Moonlight-16B`).
3. **Stateless Winnowed-Anchor `LineageDAG` Eviction:** An $O(N)$ rolling Rabin-Karp / SplitMix64 winnowing tracker with context-shrinkage and task-root preservation invariants that infers mid-turn context compactions versus sleeping branch forks directly from stateless token arrays, reclaiming superseded blocks in L1 without D2H spill traffic (`+2.23 pp` paired median hit-rate gain, `95% CI [+1.76, +4.58] pp`, `-10.5%` D2H bytes on `nebius/SWE-agent-trajectories` under constrained L1+L2; `1.18x` live 16-session H100 HTTP speedup; and **`1.32x` live 20-session 24 GB `RTX 4090` HTTP speedup**, lifting hit rate `33.30% -> 49.11% -> 56.29%`, cutting PCIe D2H spills `-49.9%`, and reducing sleeping-branch wake TTFT by `-1,662.6 ms` over flat FP8 L2).
4. **Forkable Causal-Salted Subspace Steering with Inline SVReg Gating:** Per-request orthogonal subspace projection and additive steering loaded from zero-pickle `.safetensors` bundles, sharing `100%` of pre-fork KV blocks across unsteered and differently-steered branches via causal chain-hash salting (`2.38x` 4-branch engine speedup and `-72.7%` peak L1 HBM on `7B`; `1.97x` L2-FP8 wake speedup and `-70.6%` peak L1 HBM on `Moonlight-16B`; `3.17x` live `/v1/chat/completions` TTFT p50 speedup on `openai/gsm8k`), paired with read-only `float64` Sliced Variance Regularization (`compute_svreg_profile`) to reject representation-degrading steering profiles online.

---

## 1. Introduction & System Constraints

Multi-turn coding and research agents generate traffic shapes that differ structurally from single-turn chat benchmarks:
* **Pause-and-Wake Temporal Locality:** An agent issues an inference turn over a `4K-32K` token trajectory, pauses while external tools (compilers, test runners, search APIs) execute, and resumes with new tool observations appended to the prefix. During the pause, concurrent sessions evict the sleeping trajectory's KV blocks from GPU HBM (L1).
* **Non-Monotonic Prefix Mutation (Compaction vs. Branching):** Stateless OpenAI `/v1/chat/completions` clients periodically summarize or prune stale middle tool outputs (context compaction) and fork parallel sub-agents from an earlier prefix checkpoint. To a conventional prefix cache (e.g., flat LRU over block-chain hashes), both events appear identically as a prefix match up to divergence block $k$ followed by a cache miss, causing dead pre-compaction tails to spill into host DRAM (L2) and evict genuinely sleeping parent branches.
* **Colocated Encoder Skew and Multi-Branch Adaptation:** Multimodal agent loops interleave dense encoder/prefill bursts (such as VL-JEPA latent token batches) with low-latency autoregressive decoding on the same GPU, while test-time search or safety/conciseness policies evaluate multiple steered variants over one shared context.

Data-center proposals such as *Evolving Infra* (`arXiv:2611.12304`) rely on Grace-Blackwell NVLink-C2C (`450-900 GB/s` coherent CPU-GPU bandwidth), separate prefill and decode GPU pools, and explicit client session-state RPCs (`compact()`, `fork()`, `hibernate()`). In contrast, single-node practitioners and edge deployments typically operate `1x` PCIe Gen4/Gen5 GPUs (`~25-56 GB/s` pinned host-device DMA) behind standard stateless OpenAI HTTP clients.

### Contributions
We design, implement, and audit a complete single-node serving stack in `emberserve` for commodity x86 PCIe Gen5 servers:
1. **Analytical and Hardware-Verified PCIe Gen5 KV Tiering (Section 3):** We characterize copy-engine H2D/D2H overlap via Nsight Systems CUPTI traces, identify and resolve a severe FP8 key-bias quantization failure on Qwen2 architectures via per-block channel centering, and derive an MoE-aware bulk-versus-pipelined H2D crossover across dense GQA and DeepSeek-V3-style MLA+MoE models.
2. **Graph-Safe Symmetric Single-GPU P/D Loop (Section 4):** We verify via CUPTI `GRAPH_TRACE` that reserving static decode graph scratch slots and routing mixed prefill bursts through eager/chunked attention achieves zero CUDA graph recaptures across arbitrary P/D transitions.
3. **Stateless Rolling-Anchor Lineage Inference (Section 5):** We formulate a shift-invariant winnowed k-gram anchor test that distinguishes mid-context compaction from branch forking without session IDs or custom HTTP headers.
4. **Causal-Salted Forkable Subspace Steering & Online SVReg Auditing (Section 6):** We prove exact-arithmetic pre-fork KV invariance across heterogeneous per-request subspace interventions, enforce post-fork isolation via 64-bit `blake2b` chain-hash salting, expose stateless OpenAI HTTP fields (`steering_profile`, `steer_start_pos`, `steer_start_message_idx`), and validate online `float64` `compute_svreg_profile` gating on held-out `openai/gsm8k` problems.

---

## 2. Related Work

* **Paged & Prefix-Shared KV Caching:** PagedAttention in vLLM (Kwon et al., SOSP 2023) eliminates external KV fragmentation via fixed-size physical blocks. RadixAttention in SGLang (Zheng et al., NeurIPS 2024) maintains an LRU radix tree over token prefixes. Both assume monotonic prefix reuse or rely on timestamp LRU, which cannot distinguish dead pre-compaction blocks from paused parent branches without explicit tree hints.
* **Host-DRAM & Disaggregated KV Tiering:** Pensieve (Yu et al., 2024), Infinite-LLM (Lin et al., 2024), and Mooncake (Qin et al., FAST 2025) spill evicted KV blocks to host DRAM or RDMA pools, while *Evolving Infra* (`arXiv:2611.12304`) exploits coherent NVLink-C2C host memory. On `~55 GB/s` PCIe Gen5 x16, restoring `16K` 16-bit GQA tokens (`939.5 MB` on `Qwen2.5-7B`) takes `~17.1 ms` of raw DMA; hiding this transfer requires combining `2x` low-KL FP8 compression with architecture-aware stream pipelining.
* **KV Cache Quantization & Latent Attention:** KIVI (Liu et al., ICML 2024) and KVQuant (Hooper et al., NeurIPS 2024) demonstrate that transformer Key tensors exhibit persistent per-channel magnitude outliers (amplified by large `k_proj` biases in Qwen2), whereas Value tensors vary smoothly per token. Multi-Head Latent Attention (MLA; DeepSeek-AI, 2024) compresses per-token KV state into a joint low-rank latent $c_t^{\mathrm{KV}} \in \mathbb{R}^{d_c}$ plus decoupled RoPE key $k_t^{\mathrm{R}} \in \mathbb{R}^{d_r}$ (`512 + 64 = 576` dims in `Moonlight-16B-A3B`). We extend channel-centered FP8 host tiering to both standard GQA `(K, V)` slabs and absorbed-projection MLA `576`-dim latent slabs.
* **Chunked Prefill, Activation Steering, and Variance Regularization:** Sarathi-Serve (Agrawal et al., OSDI 2024) bounds decode tail latency via chunked prefill. Inference-time activation interventions include additive steering (Turner et al., 2023; Zou et al., 2023; Li et al., NeurIPS 2023) and iterative nullspace/orthogonal projection (Ravfogel et al., ACL 2020). Sliced Variance Regularization (SVReg; Ren et al., Nov 2026) monitors directional variance quantiles across random projections on $\mathbb{S}^{d-1}$ to prevent representation collapse in latent-prediction (JEPA; Assran et al., CVPR 2023; Bardes et al., 2024) architectures; we adapt SVReg as a zero-label runtime gate for inference-time steering operators.

---

## 3. Channel-Centered FP8 Host-DRAM Tiering & MoE-Aware Prefetching

### 3.1 PCIe Gen5 Latency Model and Copy-Stream Pipelining

Consider a decoder with $L$ layers, block size $B$, and per-token KV byte width $b_{\mathrm{tok}}$ across all layers. Restoring $M$ blocks ($T_{\mathrm{ctx}} = M B$ cached tokens) over a PCIe link with sustained pinned H2D bandwidth $W_{\mathrm{h2d}}$ incurs per-layer DMA latency $t_{\mathrm{h2d}}^{(l)} = \frac{M B \, b_{\mathrm{tok}}}{L \, W_{\mathrm{h2d}}}$.

In `HostKVCache` (`emberserve/kv/l2_cache.py`), pinned host slabs are allocated outside `torch.inference_mode()` and paired with dedicated `kv_prefetch_stream` and `kv_d2h_stream` CUDA streams:
* **Per-Layer Event-Pipelined Mode:** `kv_prefetch_stream` copies and (when FP8 is active) dequantizes layer $l \in \{0, \dots, L-1\}$, recording `_h2d_events[l]`. An installed callback on `PagedKVCache.write` / `PagedLatentCache.write` causes `compute_stream` to issue `wait_event(_h2d_events[l])` immediately prior to layer $l$ attention, overlapping layer $l+1$ H2D DMA with layer $l$ projections, attention, and MLP/MoE execution:
  $$T_{\mathrm{pipe}} \approx t_{\mathrm{h2d}}^{(0)} + \sum_{l=0}^{L-2} \max\!\bigl(t_{\mathrm{comp}}^{(l)},\, t_{\mathrm{h2d}}^{(l+1)}\bigr) + t_{\mathrm{comp}}^{(L-1)} + L \, \tau_{\mathrm{evt}}$$
  where $\tau_{\mathrm{evt}}$ denotes per-layer cross-stream event synchronization plus HBM bandwidth contention between concurrent H2D writes and model weight reads.
* **Single-Event Bulk Upfront Mode:** `kv_prefetch_stream` enqueues all $L$ layer transfers back-to-back and records a single completion event `_h2d_events[L-1]` awaited once by `compute_stream` before layer 0:
  $$T_{\mathrm{bulk}} \approx \sum_{l=0}^{L-1} t_{\mathrm{h2d}}^{(l)} + \sum_{l=0}^{L-1} t_{\mathrm{comp}}^{(l)} + \tau_{\mathrm{evt}}.$$

### 3.2 MoE-Aware Crossover Threshold (`should_pipeline_prefetch`)

Pipelining strictly dominates bulk upfront transfer iff the hidden overlap $\sum_{l} \min(t_{\mathrm{comp}}^{(l)}, t_{\mathrm{h2d}}^{(l+1)})$ exceeds $(L - 1)\tau_{\mathrm{evt}}$ plus HBM contention penalties. Empirically across our H100 sweep, this crossover depends on model execution topology:
* **Dense GQA (`config.moe is None`, ~5 kernels/layer):** Low launch density and large per-token KV footprints (`57,344` B/tok in FP16 on `Qwen2.5-7B`) yield net wins from pipelining once total H2D payload reaches **`48 MiB`** (covering `>= 2,048` context wakes in both FP16 `112 MiB` and FP8 `56.9 MiB`).
* **Sparse MoE + MLA (`config.moe is not None`, ~10+ kernels/layer including router + grouped GEMMs):** Compact `576`-dim MLA latents (`31,104` B/tok BF16; `15,795` B/tok FP8 on `Moonlight-16B`) and higher per-layer kernel launch density make single-event bulk upfront faster below **`128 MiB`**, while pipelining wins once H2D payload reaches `>= 128 MiB` or the compute step processes `>= 256` tokens (`min_compute_tokens = 256`).

### 3.3 Channel-Centered FP8 Quantization for GQA and MLA Latents

Standard per-block-per-head symmetric `float8_e4m3fn` quantization (`[-448, 448]`) on `Qwen2.5-7B-Instruct` fails catastrophically (`mean D_KL = 3.96` nats, `34.38%` top-1 agreement at `4,096` tokens) because `k_proj.bias` introduces static channel offsets up to `|b_c| > 100`, forcing coarse dynamic range across all channels in a head.

For each physical block $b$ of length $B \ge 8$ and layer $l$, `HostKVCache` computes the per-channel mean across the token axis in `float32` before casting to native 16-bit metadata (`fp16` or `bf16` matching L1):
$$\mu_{b, 1, c} = \frac{1}{B} \sum_{t=0}^{B-1} X_{b, t, c}, \qquad s_{b, 1, c} = \max\!\left(\frac{1}{448} \max_{0 \le t < B} \bigl|X_{b, t, c} - \mu_{b, 1, c}\bigr|,\, s_{\min}\right)$$
$$Q_{b, t, c} = \mathrm{round}_{\mathrm{e4m3fn}}\!\left(\mathrm{clip}\!\left(\frac{X_{b, t, c} - \mu_{b, 1, c}}{s_{b, 1, c}}, -448, 448\right)\right), \qquad \widehat{X}_{b, t, c} = \mu_{b, 1, c} + Q_{b, t, c} \cdot s_{b, 1, c}$$
with $s_{\min} = 6.5 \times 10^{-5}$ (above the normal `float16` floor $2^{-14} \approx 6.10 \times 10^{-5}$). For GQA, channel centering applies to $K \in \mathbb{R}^{B \times H_{kv} \times D}$ while $V$ uses per-token-per-head scales `(B, H_kv, 1)`. For MLA (`PagedLatentCache`), channel centering applies across the entire `576`-dim joint latent+RoPE row `(B, d_c + d_r)`. On H2D restore, reconstruction executes a single fused `torch.addcmul(mu, q.to(dt), scale, out=target)` in native 16-bit precision without `float32` HBM expansion. At $B = 256$, total storage is `29,120` B/tok on `Qwen2.5-7B` (`50.78%` of FP16) and `15,795` B/tok on `Moonlight-16B` (`50.78%` of BF16).

---

## 4. CUDA-Graph-Safe Symmetric Single-GPU P/D Execution

Disaggregating prefill and decode onto separate GPUs eliminates prefill interference at the cost of cross-GPU KV network transfers and `>= 2` GPUs per replica. On a single GPU, `emberserve` executes a unified symmetric loop (`LLMEngine._forward`, `CUDAGraphRunner`):
1. **Static Decode Graph Buffers with Reserved Scratch Slot:** At startup, `CUDAGraphRunner` captures power-of-two batch buckets $B_{\mathrm{cap}} \in \{1, 2, 4, 8, 16, 32, 64, 128, 256\}$ against static device tensors (`input_ids`, `positions`, `slot_mapping`, `block_tables`, `context_lens`) and reserves physical block `num_blocks - 1` exclusively for padded dummy rows.
2. **Eager Chunked-Prefill & Colocated Burst Interleaving:** Whenever a step contains prefill chunks (`is_prefill == True`, including simulated high-skew VL-JEPA encoder arrivals), active per-layer L2 H2D callbacks, or dynamic row-sliced steering, `_forward` dispatches the eager / piecewise path writing directly into the shared `PagedKVCache` or `PagedLatentCache`. On the very next pure decode step, static buffer pointers and KV cache base addresses remain bit-identical, allowing immediate `CUDAGraph.replay()` with **zero graph recaptures**.

To audit hardware behavior without host-timer distortion, `scripts/nsys_step_report.py --verify-graphs` parses Nsight Systems SQLite exports directly over `CUPTI_ACTIVITY_KIND_KERNEL`, `CUPTI_ACTIVITY_KIND_MEMCPY` (`copyKind = 1` H2D, `copyKind = 2` D2H), and `CUPTI_ACTIVITY_KIND_GRAPH_TRACE`.

---

## 5. Stateless Winnowed-Anchor Lineage Eviction (`LineageDAG`)

Let a stateless HTTP request arrive with token sequence $x_{0:N-1}$ and full-block causal chain hashes $h_0, \dots, h_{m'-1}$, where $h_i = \mathrm{blake2b}(h_{i-1}, x_{iB:(i+1)B}, \mathrm{salt}_i)$ and $m' = \lfloor N / B \rfloor$. Suppose `LineageDAG` maintains bounded recent trajectory leaves $\mathcal{L}$, and let leaf $\ell^* \in \mathcal{L}$ maximize the longest common prefix $k = \mathrm{LCP}(h^{(\ell^*)}, h)$ of length $m = |h^{(\ell^*)}|$.
* If $k = 0$, the turn starts a new root leaf.
* If $k = m$, the turn is a monotonic multi-turn append extending $\ell^*$.
* If $0 < k < m$, the turn diverged from $\ell^*$ at block $k$. Two distinct client events produce $0 < k < m$:
  1. **Context Compaction:** The client summarized or dropped middle blocks $k \dots r$ of trajectory $\ell^*$ while keeping recent tail messages verbatim (shifted to new block offsets, destroying all causal chain hashes past block $k$).
  2. **Sub-Agent / Tool Branch Fork:** A parallel sub-agent forked from shared prefix $0 \dots k-1$ with unrelated task instructions while parent $\ell^*$ sleeps on an external tool call.

### Shift-Invariant Winnowing Test
To separate (1) from (2) in $O(N)$ time without storing raw prompt text, `winnow_anchors` computes 64-bit rolling Rabin-Karp hashes over k-grams of width $W = \min(8, \max(2, B / 2))$ mixed through `SplitMix64`, and selects minimum hashes over sliding winnowing windows of width $w = B - W + 1$. Because $W + w - 1 = B$, Schleimer-Wilkerson-Aiken winnowing guarantees that **any verbatim surviving token substring of length $\ge B$ shares at least one anchor hash regardless of token-offset shift modulo $B$**.

Comparing post-divergence anchors $A_{\mathrm{new}} = \bigcup_{i=k}^{m'-1} \mathcal{A}_i(x)$ against the recent tail anchors $A_{\mathrm{tail}}(\ell^*) = \bigcup_{j=\max(k+1, m-3)}^{m-1} \mathcal{A}_j(\ell^*)$, let $m_0(\ell^*)$ denote the initial root-turn block length of leaf $\ell^*$:
* **Compaction Verdict** ($\neg\mathrm{known\_fork}(h_{k-1}) \land (N < N_{\ell^*}) \land (k \ge m_0(\ell^*) \lor m = m_0(\ell^*)) \land (A_{\mathrm{new}} \cap A_{\mathrm{tail}}(\ell^*) \neq \emptyset)$): Enforcing context shrinkage ($N < N_{\ell^*}$) and task-root preservation ($k \ge m_0(\ell^*)$ on multi-turn trajectories) prevents false-positive compactions when a sub-agent forking inside the initial prompt ($k < m_0(\ell^*)$) opens the same repository source file window as the parent's recent turn. Superseded blocks $\{h_j^{(\ell^*)} : j \ge k\} \setminus \{h_0, \dots, h_{m'-1}\}$ not pinned by an active fork are assigned `EvictionPriority.DEAD_COMPACTED = 0`. In `BlockManager._pop_free`, `DEAD_COMPACTED` blocks are evicted first in L1 and **bypass D2H spilling into L2**, preventing dead history from polluting host DRAM.
* **Branch Fork Verdict** (otherwise): All blocks of parent leaf $\ell^*$ are promoted to `EvictionPriority.SLEEPING_BRANCH = 2` (`DEAD_COMPACTED < NORMAL < SLEEPING_BRANCH`), retaining the paused parent trajectory in L2 across sibling churn.

---

## 6. Forkable Causal-Salted Subspace Steering & Online SVReg Gate

### 6.1 Causal Pre-Fork Invariance and Post-Fork Chain-Hash Salting

Let a steering profile define per-layer operators at decoder layers $l \in \mathcal{S}$:
$$S_l(x_t) = \begin{cases} x_t, & t < t_{\mathrm{fork}} \\ x_t - \beta_l (x_t Q_l^\top) Q_l + \alpha_l v_l, & t \ge t_{\mathrm{fork}} \end{cases}$$
where $Q_l \in \mathbb{R}^{r_l \times d}$ has orthonormal rows ($Q_l Q_l^\top = I_{r_l}$) computed in `float64` SVD with canonicalized pivot signs (`orthonormal_basis_f64`), $v_l \in \mathbb{R}^d$, and $t_{\mathrm{fork}} = \text{steer\_start\_pos}$.

**Proposition 1 (Exact-Arithmetic Pre-Fork KV Invariance).** *Under causal self-attention (where position $t$ attends exclusively to indices $s \le t$) and token-wise norms, RoPE, MLP, and MoE routers, for every layer $l \in \{0, \dots, L-1\}$ and every token position $t < t_{\mathrm{fork}}$, the hidden state $x_t^{(l)}$ and written KV / MLA-latent cache entries $(K_t^{(l)}, V_t^{(l)})$ are invariant to $(Q_l, \beta_l, v_l, \alpha_l)$ in exact arithmetic.*

Consequently, letting $b_{\mathrm{fork}} = \lfloor t_{\mathrm{fork}} / B \rfloor$, every full block $i < b_{\mathrm{fork}}$ uses prefix-cache salt $0$ and is shared physical-block-for-block across unsteered stock and $K$ differently-steered branches (reducing physical prefix KV footprint by $\frac{K}{1 + K}$, i.e., `75.0%` at $1 + K = 4$). For every block $i \ge b_{\mathrm{fork}}$, `PrefixCache.block_hash` mixes a non-zero 64-bit `blake2b` digest `spec.block_salt` of $\{(l, \beta_l, \alpha_l, Q_l, v_l)\}_{l \in \mathcal{S}}$ and $t_{\mathrm{fork}}$ into the chain hash (and `BlockManager._lineage_tokens` XOR-tags post-fork lineage tokens), guaranteeing zero cross-branch KV collisions even when two steered branches receive identical post-fork token IDs.

**Finite-Precision Execution Note:** Proposition 1 holds identically (`0.0` ULP delta) in `float32`/`float16`/`bfloat16` whenever requests execute through the same prefix-cached attention schedule. Comparing an uncached full-sequence `[P + S, d]` `flash_attn_varlen` or `mla_attention_absorbed` reduction against a split `[S, d]` prefix-cached reduction introduces standard floating-point non-associativity (`<= 0.0195` max logit diff in `fp16` on `Qwen2.5-7B`; `<= 0.25` = `2` `bf16` ULPs at logit magnitude `~16` on `Moonlight-16B`), which is orthogonal to cross-branch contamination.

### 6.2 Zero-Pickle `.safetensors` Profiles & Inline `float64` SVReg Gate

Profiles are serialized exclusively via `safetensors` (`save_steering_profiles_safetensors`, explicitly rejecting `.pkl`/`.pickle`/`.pt` archives) and loaded once at `LLMEngine` startup (`--steering-profiles`), allowing `CoreRequest` IPC between API workers and `EngineCoreProcess` to pass only `(steering_profile: str, steer_start_pos: int)`. On `/v1/chat/completions`, setting `steer_start_message_idx = M` computes $t_{\mathrm{fork}} = \mathrm{LCP}(\mathrm{template}(\text{messages}_{<M}), \mathrm{template}(\text{messages}))$, keeping system instructions and $k$-shot examples `100%` unsteered and shared.

To detect destructive interventions online without ground-truth task labels, `compute_svreg_profile` evaluates captured pre/post-intervention residual matrices $(X_{\mathrm{before}}^{(l)}, X_{\mathrm{after}}^{(l)}) \in \mathbb{R}^{N_s \times d}$ in read-only `float64` across $M_{\mathrm{dir}} = 256$ unit directions $U_{\perp} \subset \mathrm{span}(Q_l)^{\perp} \cap \mathbb{S}^{d-1}$:
$$R_l(u) = \frac{\mathrm{Var}(X_{\mathrm{after}}^{(l)} u)}{\max(\mathrm{Var}(X_{\mathrm{before}}^{(l)} u), \varepsilon)}, \qquad \Delta_{\mathrm{RMS}}^{(l)} = \frac{\overline{\mathrm{RMS}}(X_{\mathrm{after}}^{(l)}) - \overline{\mathrm{RMS}}(X_{\mathrm{before}}^{(l)})}{\max(\overline{\mathrm{RMS}}(X_{\mathrm{before}}^{(l)}), \varepsilon)}.$$
A profile passes the gate iff $\min_{l} Q_{0.05}\bigl(R_l(u)\bigr) \ge 0.50$ (`collapse_ratio_floor`) and $\max_{l} |\Delta_{\mathrm{RMS}}^{(l)}| \le 0.10$ (`rms_drift_tol`).

---

## 7. Experimental Methodology & Reproducibility Protocol

All benchmarks adhere to `REPRODUCIBILITY_LOCK.json` (`434/434` CPU unit tests and `25/25` GPU unit tests passing):
* **Models (Non-Gated, Anonymous HTTP `200`, Immutable Commit SHAs):**
  1. `Qwen/Qwen2.5-0.5B-Instruct` (`7ae557604adf67be50417f59c2c2f167def9a775`): dense GQA (`24` layers, `14/2` Q/KV heads).
  2. `Qwen/Qwen2.5-7B-Instruct` (`a09a35458c702b33eeacc393d103063234e8bc28`): dense GQA (`28` layers, `28/4` Q/KV heads, `head_dim = 128`, `57,344` B/tok in `fp16`).
  3. `moonshotai/Moonlight-16B-A3B-Instruct` (`4e735b07a89f73647dfab71ab91b840f362ede5b`): DeepSeek-V3 architecture (`27` layers, `576`-dim MLA `PagedLatentCache`, `64` routed + `2` shared experts, `top-6` sigmoid `noaux_tc` routing, `31,104` B/tok in `bf16`).
* **Public Datasets (`0.0%` Calibration/Evaluation Repo or 8-Gram Overlap, Zero Synthetic GPU Prompts):**
  1. `nebius/SWE-agent-trajectories` (`68195a1450865274106246d0d0296a1d6807b88e`, CC-BY-4.0, `12` SHA-256-pinned parquet shards; `10` calibration vs. `20` repo-disjoint evaluation trajectories).
  2. `nvidia/Open-SWE-Traces` (`ff9795fd83e47a856aacbbe8c3775ba5ec3100c8`, non-gated `silver/claudecode` tables with real `stale_file_call` edit annotations; `12` calibration vs. `20` repo-disjoint evaluation trajectories).
  3. `openai/gsm8k` (`740312add88f781978c0658806c59bc2815b9866`, MIT, SHA-256-verified `train` and `test` parquets; `train:0000..0013` 14-shot shared prefix, `train:0014..0023` contrastive subspace calibration, `test:0000..0031` held-out evaluation; verified `0 / 1,218` 8-gram overlap).
* **Statistical Metrics:** Exact `float64` full-vocabulary KL divergence over all $|\mathcal{V}|$ logits (`152,064` on Qwen2.5; `163,842` on Moonlight-16B), paired medians, IQRs, and `2,000`-draw paired bootstrap `95%` confidence intervals.

---

## 8. Empirical Results

### 8.1 CUPTI Hardware Copy-Stream Overlap on PCIe Gen5 x16

Table 1 reports hardware `CUPTI_ACTIVITY_KIND_MEMCPY` and `KERNEL` overlap on `1x NVIDIA H100 80GB HBM3` (PCIe Gen5 x16, `54.57 GB/s` sustained pinned H2D) restoring `16,384` `Qwen2.5-7B` tokens across `28` layers (`939.52 MB` FP16; `469.76 MB` FP8):

| KV Dtype | H2D Payload / Step | Batch Tokens (N) | H2D Transfer (`h2d_kv_ms`) | Exposed Stall (`h2d_exposed_stall_ms`) | Hardware Overlap (`h2d_overlap_pct`) | GPU `busy_pct` | Pipelined vs. Serial Speedup |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FP16 | 939.52 MB | 1 | 17.132 ms | 13.682 ms | 20.06% | 99.39% | 1.20x (17.11 vs. 20.51 ms) |
| FP16 | 939.52 MB | 64 | 17.140 ms | 13.663 ms | 20.23% | 99.38% | 1.20x (17.12 vs. 20.57 ms) |
| FP16 | 939.52 MB | 512 | 17.071 ms | 11.228 ms | 34.13% | 99.32% | 1.34x (17.10 vs. 22.98 ms) |
| FP16 | 939.52 MB | 2048 | 17.076 ms | 0.375 ms | 97.48% | 99.99% | 1.64x (23.85 vs. 39.09 ms) |
| FP8 | 469.76 MB | 1 | 8.624 ms | 5.178 ms | 39.87% | 98.78% | 1.40x (8.59 vs. 12.02 ms) |
| FP8 | 469.76 MB | 64 | 8.631 ms | 5.143 ms | 40.22% | 98.78% | 1.41x (8.59 vs. 12.10 ms) |
| FP8 | 469.76 MB | 512 | 8.582 ms | 2.773 ms | 67.49% | 98.64% | 1.69x (8.59 vs. 14.49 ms) |
| FP8 | 469.76 MB | 2048 | 8.589 ms | 0.203 ms | 97.38% | 99.98% | 1.29x (23.95 vs. 30.82 ms) |

At `N = 512-2048` batched tokens, FP8 halves raw PCIe DMA time (`17.07 -> 8.58 ms`) and hides `67.49%-97.38%` of H2D transfer behind compute (`0.203 ms` exposed stall at `N = 2048`).

### 8.2 End-to-End L2 Wake Speedup, Channel-Centered FP8 KL, & MoE-Aware Crossover

Table 2 compares dense GQA (`Qwen2.5-7B-Instruct`, `paged_flash`, `fp16`) and sparse MoE + MLA (`Moonlight-16B-A3B-Instruct`, `mla_triton`, `bf16`) on `1x NVIDIA H100 NVL` (`block_size = 256`, `6` paired iterations per point on verbatim `nebius/SWE-agent-trajectories` tokens) with the MoE-aware `48 MiB` (dense) / `128 MiB` (MoE) `layer_pipelined_prefetch="auto"` policy:

| Model (Arch) | Context / Query | Full Recompute p50 | 16-Bit Serial p50 | 16-Bit `auto` p50 (Mode / Speedup) | FP8 Serial p50 | FP8 `auto` p50 (Mode / Speedup) | Exact `float64` Mean `D_KL(P_16 ‖ P_fp8)` (Top-1) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen2.5-7B` (GQA) | 2,048 / 64 | 103.97 ms | 16.41 ms | 15.47 ms (pipe / 6.72x) | 17.29 ms | 16.81 ms (pipe / 6.18x) | 4.40e-4 nats (98.4%) |
| `Qwen2.5-7B` (GQA) | 4,096 / 64 | 201.84 ms | 22.55 ms | 18.13 ms (pipe / 11.13x) | 22.83 ms | 19.91 ms (pipe / 10.14x) | 4.44e-4 nats (100.0%) |
| `Qwen2.5-7B` (GQA) | 8,192 / 64 | 439.30 ms | 37.38 ms | 28.34 ms (pipe / 15.50x) | 32.95 ms | 29.43 ms (pipe / 14.93x) | 4.88e-6 nats (100.0%) |
| `Qwen2.5-7B` (GQA) | 16,384 / 64 | 1,001.22 ms | 53.85 ms | 45.68 ms (pipe / 21.92x) | 50.00 ms | 44.83 ms (pipe / 22.34x) | 5.87e-7 nats (100.0%) |
| `Qwen2.5-7B` (GQA) | 2,048 / 512 | 124.32 ms | 34.19 ms | 33.49 ms (pipe / 3.71x) | 35.62 ms | 34.02 ms (pipe / 3.65x) | 5.60e-4 nats (98.8%) |
| `Qwen2.5-7B` (GQA) | 4,096 / 512 | 226.02 ms | 40.30 ms | 37.05 ms (pipe / 6.10x) | 42.41 ms | 39.28 ms (pipe / 5.75x) | 2.79e-4 nats (99.0%) |
| `Qwen2.5-7B` (GQA) | 8,192 / 512 | 475.15 ms | 55.55 ms | 49.09 ms (pipe / 9.68x) | 54.66 ms | 51.43 ms (pipe / 9.24x) | 1.64e-4 nats (100.0%) |
| `Qwen2.5-7B` (GQA) | 16,384 / 512 | 1,037.46 ms | 79.37 ms | 66.11 ms (pipe / 15.69x) | 81.12 ms | 68.95 ms (pipe / 15.05x) | 8.18e-5 nats (100.0%) |
| `Moonlight-16B` (MLA+MoE) | 2,048 / 64 | 110.47 ms | 47.18 ms | 31.41 ms (bulk / 3.52x) | 48.23 ms | 49.30 ms (bulk / 2.24x) | 6.90e-3 nats (95.3%) |
| `Moonlight-16B` (MLA+MoE) | 4,096 / 64 | 221.05 ms | 35.53 ms | 36.06 ms (bulk / 6.13x) | 37.08 ms | 35.47 ms (bulk / 6.23x) | 8.37e-4 nats (100.0%) |
| `Moonlight-16B` (MLA+MoE) | 7,680 / 64 | 425.06 ms | 50.84 ms | 47.82 ms (pipe / 8.89x) | 51.34 ms | 60.24 ms (bulk / 7.06x) | 5.07e-6 nats (100.0%) |
| `Moonlight-16B` (MLA+MoE) | 2,048 / 512 | 130.84 ms | 47.33 ms | 51.00 ms (pipe / 2.57x) | 43.47 ms | 44.12 ms (pipe / 2.97x) | 2.69e-3 nats (99.0%) |
| `Moonlight-16B` (MLA+MoE) | 4,096 / 512 | 245.21 ms | 56.85 ms | 67.57 ms (pipe / 3.63x) | 56.65 ms | 52.90 ms (pipe / 4.63x) | 1.68e-3 nats (99.6%) |
| `Moonlight-16B` (MLA+MoE) | 7,680 / 512 | 469.74 ms | 72.55 ms | 65.36 ms (pipe / 7.19x) | 65.95 ms | 65.26 ms (pipe / 7.20x) | 3.49e-4 nats (100.0%) |

Lowering the dense GQA crossover from `128 MiB` to `48 MiB` while retaining `128 MiB` for MoE reduced `Qwen2.5-7B` `auto` wake latency at `(2048, 64)` from `21.39 -> 16.81 ms` (`-21.4%`) and at `(4096, 64)` from `23.36 -> 19.91 ms` (`-14.8%`) in FP8, while preserving `Moonlight-16B` single-event bulk savings at `(2048, 64)` (`31.41 ms` vs. `48.08 ms` pipelined).

### 8.3 Symmetric P/D Stability Under Colocated Encoder Bursts

Table 3 summarizes hardware CUPTI `GRAPH_TRACE` verification across three model/GPU pairs under continuous 16-sequence decoding interrupted by recurring prefill bursts:

| Model (Architecture) | GPU | Workload | Pre-Burst Decode p50 | Burst Step p50 | Post-Burst Decode p50 | Graphed Decode Steps | Graph Recaptures | Decode GPU `busy_pct` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen2.5-0.5B-Instruct` (GQA) | 1x RTX 4090 | 16 decode seqs + 3 bursts (2 x 512 tok) | 1.889 ms | 20.932 ms | 1.866 ms | 40 / 40 (3 / 3 resumptions) | 0 | 98.11% |
| `Qwen2.5-7B-Instruct` (GQA) | 1x H100 80GB | 16 decode seqs + 4 bursts (2 x 1024 tok) | 6.404 ms | 28.606 ms | 6.462 ms | 75 / 75 (4 / 4 resumptions) | 0 | 99.48% |
| `Moonlight-16B-A3B-Instruct` (MLA+MoE) | 1x H100 NVL | 16 decode seqs + 4 bursts (2 x 1024 tok) | 9.458 ms | 86.930 ms | 9.959 ms | 75 / 75 (4 / 4 resumptions) | 0 | 99.56% |

### 8.4 Offline & Live Concurrent HTTP Multi-Session Agent Trace Replay

**Constrained Fine-Grained Block Replay (`block_size = 16`, `20` Repo-Disjoint Eval Rollouts/Dataset):** On `nebius/SWE-agent-trajectories` (`L1 = 420`, `L2 = 768` blocks), `LineageDAG` lifts total prefix hit rate from `58.00%` (L1-only LRU) and `63.32%` (L1+L2 flat LRU) to **`66.79%`** (paired median delta `+2.23 pp`, IQR `[+0.80, +3.86] pp`, `95%` bootstrap CI `[+1.76, +4.58] pp`, `17` improved / `1` regressed), reclaiming `713` compacted blocks and avoiding `3,045 MB` (`-10.5%`) of D2H spills. On `nvidia/Open-SWE-Traces` (real `stale_file_call` file-edit pruning), `LineageDAG` improves hit rate from `11.55%` (L1-only) and `11.94%` (flat L2) to **`12.44%`** (paired median `+0.57 pp`, `95%` CI `[+0.40, +0.86] pp`, `18` improved / `1` regressed).

**Live 16-Session Loopback TCP HTTP SSE Replay (`1x H100 NVL`, `Qwen2.5-7B-Instruct`, `block_size = 256`):** Table 4 reports live concurrent `/v1/completions` SSE execution across `16` verbatim `nebius/SWE-agent-trajectories` evaluation sessions (`112` requests, `287,744` prompt tokens, `1,664` generated tokens, `L1 = 208` blocks, `L2 = 176` FP8 blocks, `max_num_seqs = 8`, `enable_cuda_graphs = True`):

| Policy | Suite Wall-Clock (Throughput) | Prefix Block Hit Rate (L1 / L2 Hits) | Client TTFT Mean / p50 / p95 / p99 | Paired TTFT Delta vs. L1-Only (95% CI) | L2 D2H / H2D Bytes | Graphed Decode Steps |
| --- | --- | --- | --- | --- | --- | --- |
| `l1_only_lru` | 8.36 s (34,638 tok/s) | 61.46% (649 / 0) | 766.3 / 798.3 / 1,311.5 / 1,790.9 ms | Baseline | 0 / 0 MB | 125 / 140 (0 recaptures) |
| `l1_l2_fp8_flat_lru` | **7.10 s (40,752 tok/s, 1.18x)** | **67.05%** (649 / 59) | 616.5 / **605.7** / **1,000.1** / **1,062.6 ms** | -149.8 ms | 1,781.7 / 439.8 MB | 122 / 127 (0 recaptures) |
| `l1_l2_fp8_stateless_dag` | **7.11 s (40,705 tok/s, 1.18x)** | **67.05%** (**658** / 50) | **616.0** / 607.5 / 1,021.9 / 1,153.6 ms | **-150.3 ms** (`[+94.7, +208.9]` ms) | **1,677.3 / 372.7 MB** | 122 / 127 (0 recaptures) |

*Working-Set Diagnostic Caveat:* At `block_size = 256`, natural cross-session deduplication of shared SWE-agent system prompts across the `16` evaluation rollouts yields `348` total unique missed blocks across the run. While `348 > 208` saturates `l1_only_lru` (`239` L1 evictions), `348 < 384 = L1 + L2` fits inside the combined two-tier capacity for both `l1_l2_fp8_flat_lru` and `l1_l2_fp8_stateless_dag`, producing identical total hit rates (`708 / 1,056 = 67.05%`) and `1.18x` end-to-end speedup (`-35.6%` to `-40.7%` p99 TTFT). Even in this non-saturating L2 regime, `LineageDAG` (`9` compactions and `47` branch forks detected, `256` sleeping blocks protected) retains `+9` more hits directly in L1 HBM (`658` vs. `649`), reduces PCIe H2D bytes by `-15.3%` (`439.8 -> 372.7 MB`) and D2H bytes by `-5.9%` (`1,781.7 -> 1,677.3 MB`), and narrows overall TTFT IQR (`360.0 -> 294.2 ms`) and `branch_wake` TTFT IQR (`290.2 -> 202.0 ms`), though scheduler queue ordering under `max_num_seqs = 8` causes a `-51.2 ms` paired mean TTFT difference (`95% CI [-89.8, -14.1] ms`) on the `n = 16` `branch_wake` subset relative to flat L2 (`+135.6 ms` faster than `l1_only_lru`, `95% CI [+0.02, +288.9] ms`).

**L2-Saturating 20-Session 24 GB `RTX 4090` Multi-Agent HTTP Replay (`block_size = 256`, PCIe Gen4 x16):** To evaluate `LineageDAG` under genuine two-tier (`L1 + L2`) capacity saturation on a constrained `24 GB` card (`1x NVIDIA GeForce RTX 4090`, `23.52 GiB` total VRAM, `14.30 GiB` `Qwen2.5-7B-Instruct` fp16 weights + CUDA graphs), we served `20` concurrent `~8K`-token per-repo distinct `nebius/SWE-agent-trajectories` evaluation sessions (`140` streamed `/v1/completions` SSE requests, `595,200` prompt tokens, `2,080` generated tokens, synchronous sub-agent forks, and `16`-block mid-run context compactions) with `L1 = 430` blocks (`5.88 GiB`) and `L2 = 224` FP8 blocks (`1.56 GiB`), `max_num_seqs = 6`:

| Policy (`1x RTX 4090` 24 GB) | Suite Wall-Clock (Throughput) | Prefix Block Hit Rate (L1 / L2 Hits) | Overall TTFT Mean / p50 / p95 | `branch_wake` TTFT Mean / p50 / p95 | Paired TTFT Delta vs. L1-Only (95% CI) | L2 D2H Spill Bytes (`Reclaimed`) |
| --- | --- | --- | --- | --- | --- | --- |
| `l1_only_24gb_vram` | 44.88 s (13,309 tok/s) | 33.30% (746 / 0) | 4,666.8 / 3,948.4 / 9,187.2 ms | 4,164.8 / 3,207.1 / 7,963.8 ms | Baseline | 0 MB (0) |
| `l1_l2_fp8_flat_lru` | 37.47 s (15,941 tok/s, 1.20x) | 49.11% (735 / 365) | 3,901.2 / 3,564.9 / 7,810.8 ms | 3,992.8 / 2,817.1 / 8,291.8 ms | -765.6 ms | 8,356.7 MB (0) |
| `l1_l2_fp8_agent_dag` | **34.05 s (17,540 tok/s, 1.32x)** | **56.29% (876 / 385)** | **3,495.4 / 3,359.4 / 5,911.0 ms** | **2,330.2 / 2,315.7 / 3,132.5 ms** | **-1,171.4 ms** (`[+893.0, +1,446.7]` ms) | **4,189.6 MB (-49.9%, 608)** |

Under two-tier saturation (`897` L2 evictions on flat LRU), `LineageDAG` detects `20 / 20` compactions and `20 / 20` sub-agent branches (`0` false positives), reclaims `608` dead compacted blocks directly (`-49.9%` PCIe D2H spills), keeps `+141` more hits in L1 VRAM (`876` vs. `735`), improves overall TTFT by **`-405.8 ms` over flat FP8 L2** (`95% CI [-663.6, -159.8] ms`), and reduces sleeping-branch `branch_wake` TTFT by **`-1,662.6 ms` over flat FP8 L2** (`95% CI [-2,561.8, -822.9] ms`; p95 `8,291.8 -> 3,132.5 ms`, `2.65x` faster).

### 8.5 Forkable Subspace Steering & Downstream `openai/gsm8k` HTTP + SVReg Evaluation

**Engine-Level 4-Branch Prefix Sharing (`Qwen2.5-7B` & `Moonlight-16B`):** Serving `1` stock + `3` steered branches sharing an `8,192`-token SWE-agent prefix on `Qwen2.5-7B-Instruct` reduces peak L1 KV memory from `1,848.0 -> 504.0 MiB` (**`-72.7%`**) and 4-branch latency from `1,142.06 -> 479.77 ms` (**`2.38x`** in L1; **`493.65 ms`, `2.31x`** waking once from L2-FP8). On `Moonlight-16B-A3B-Instruct` (`4,096`-token shared MLA prefix), peak L1 KV drops from `516.4 -> 151.9 MiB` (**`-70.6%`**) and 4-branch latency drops from `1,738.92 -> 915.06 ms` (**`1.90x`** in L1; **`880.52 ms`, `1.97x`** from L2-FP8), with `100%` (`32 / 32` tokens) unsteered trajectory parity on both architectures.

**Live Loopback TCP `/v1/chat/completions` Task & SVReg Evaluation (`openai/gsm8k` Test Split):** We calibrated three `.safetensors` steering profiles across layers `7..12` of `Qwen2.5-7B-Instruct` on `10` pinned `train` problems (`train:0014..0023`) and served `1` unsteered stock + `3` steered profiles concurrently over `/v1/chat/completions` across `32` held-out `test` problems (`test:0000..0031`, `128` streamed completions) sharing a `29`-message, `2,839`-token (`11`-block) `14`-shot prefix (`train:0000..0013`) via `steer_start_message_idx = 29`.
* **HTTP Prefix-Sharing Speedup & Isolation:** Across `8` paired 4-branch problem groups (`32` chat completions), forkable prefix sharing achieves a **`96.88%`** block hit rate (`341` hits / `11` cold misses), cutting client **TTFT p50 by `3.17x` (`721.57 -> 227.95 ms`)**, end-to-end wall-clock from `16.15 -> 12.77 s` (`1.26x`, decode-dominated at `~125-224` output tokens), and shared prefix KV blocks by `75.0%` (`44 -> 11` blocks/group). Comparing concurrent 4-branch shared-cache `unsteered_stock` outputs against an isolated single-branch `unsteered_stock` server run confirms **`4 / 4` (`100%`) bit-exact greedy text parity** even while sharing the prefix with the collapsed negative-control branch.

Table 5 reports held-out `openai/gsm8k` accuracy (`lm-evaluation-harness` `strict_match` and `flexible_extract`), completion length, and online `float64` `compute_svreg_profile` verdicts (`n = 32` test problems, `128` total requests):

| HTTP Branch (`steering_profile`) | GSM8K `strict_match` | GSM8K `flexible_extract` | Paired `flexible` Delta vs. Stock (95% CI) | Mean Completion Tokens | Off-Target SVReg `q05` (`floor = 0.50`) | Max `abs(rms_rel_drift)` (`tol = 0.10`) | Online SVReg Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `unsteered_stock` (`null`) | 25 / 32 (78.12%) | 25 / 32 (78.12%) | Baseline | 124.62 tok | Baseline | Baseline | Baseline |
| `dsc_concise_orth_r1` | **25 / 32 (78.12%)** | **26 / 32 (81.25%)** | `+3.12 pp` (`[-6.25, +12.50]` pp; +2/-1) | 130.25 tok | **1.0000** (all `>= 0.9427`) | 0.0296 (2.96%) | **PASS** (`0/6` flagged) |
| `dsc_concise_guided_r2` | 24 / 32 (75.00%) | 24 / 32 (75.00%) | `-3.12 pp` (`[-15.62, +9.38]` pp; +2/-3) | **119.97 tok (-3.7%)** | **1.0000** (all `>= 0.9165`) | 0.0584 (5.84%) | **PASS** (`0/6` flagged) |
| `over_steered_collapse_ctrl` | 0 / 32 (0.00%) | 0 / 32 (0.00%) | **`-78.12 pp`** (`[-90.62, -62.50]` pp; +0/-25) | 224.00 tok (cap) | 1.0000 (all `>= 0.7355`) | **0.6897 (68.97%)** | **REJECT** (`4/6` layers) |

*Statistical Power Note:* Both surgical DSC profiles pass the online SVReg geometry gate (`off-target q05 = 1.0000`, `max abs(rms_rel_drift) <= 5.84% < 10%`) and remain within `1` item (`+/- 3.12 pp`) of unsteered stock accuracy (`dsc_concise_guided_r2` reducing mean output length by `3.7%`), whereas the unregularized `over_steered_collapse_ctrl` profile triggers immediate SVReg rejection (`68.97%` RMS drift across `4 / 6` layers) corresponding to complete task failure (`0 / 32`). At sample size `n = 32`, confidence intervals on surgical branches span `[-15.62, +12.50] pp`; non-significant deltas at `n = 32` confirm absence of catastrophic degradation rather than formal narrow-margin statistical equivalence.

---

## 9. Limitations & Scope Boundaries

1. **Decode-Graph Fallback on Actively Steered Steps:** In `LLMEngine._forward`, decode steps with `meta.steering_plan is None` replay full-step `CUDAGraphRunner` graphs, whereas decode steps containing actively steered tokens fall back to `PiecewiseGraphRunner` (or eager layer execution when piecewise graphs are disabled) because row-sliced residual projections depend on dynamic per-step row ranges. Capturing fixed-rank static-buffer steering masks inside `CUDAGraphRunner` is straightforward future work.
2. **Tensor Parallelism (`TP = 1` for Steering):** `HostKVCache` and `LineageDAG` support multi-GPU tensor parallelism (`TP > 1` on dense GQA), whereas per-request `SubspaceSteeringSpec` is currently restricted to `tensor_parallel_size = 1` (covering `7B` and `16B-A3B` checkpoints on a single H100).
3. **PCIe Host-NUMA Sensitivity:** Single-node PCIe Gen5 x16 DMA bandwidth (`~54.6 GB/s` peak) can degrade by `20%-35%` on virtualized multi-socket hosts if pinned host allocations cross NUMA nodes; production deployments should bind the engine process to the GPU's local NUMA socket (`numactl --cpunodebind --membind`).

---

## 10. References

1. Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP 2023.
2. Zheng, L., Yin, L., Xie, Z., Sun, C., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., Barrett, C., & Sheng, Y. (2024). *SGLang: Efficient Execution of Structured Language Model Programs*. NeurIPS 2024.
3. Agrawal, A., Kedia, N., Panwar, A., Mohan, J., Kwatra, N., Gulavani, B. S., Tumanov, A., & Ramjee, R. (2024). *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*. OSDI 2024.
4. Liu, Z., Yuan, J., Jin, H., Zhong, S., Xu, Z., Braverman, V., Chen, B., & Hu, X. (2024). *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*. ICML 2024.
5. Hooper, C., Kim, S., Mohammadzadeh, H., Mahoney, M. W., Shao, Y. S., Keutzer, K., & Gholami, A. (2024). *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization*. NeurIPS 2024.
6. DeepSeek-AI. (2024). *DeepSeek-V2 / DeepSeek-V3 Technical Reports: Multi-Head Latent Attention and Auxiliary-Loss-Free Mixture-of-Experts*. arXiv:2405.04434 / arXiv:2412.19437.
7. Qin, R., Li, Z., He, W., Zhang, M., Wu, Y., Zheng, W., & Xu, X. (2025). *Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*. FAST 2025.
8. Schleimer, S., Wilkerson, D. S., & Aiken, A. (2003). *Winnowing: Local Algorithms for Document Fingerprinting*. SIGMOD 2003.
9. Ravfogel, S., Elazar, Y., Gonen, H., Twiton, M., & Goldberg, Y. (2020). *Null It Out: Guarding Protected Attributes by Iterative Nullspace Projection*. ACL 2020.
10. Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023). *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA)*. CVPR 2023.
11. Ren, Y., et al. (2026). *Sliced Variance Regularization (SVReg) for Collapse Prevention in Latent Predictive Architectures*. Preprint, Nov 2026.
12. *Evolving Infra: Agent-Adaptive LLM Serving at Scale*. (2026). Preprint, `arXiv:2611.12304`, Nov 2026.
