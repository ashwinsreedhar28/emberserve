# RFC: Agent-Adaptive 24 GB / 48 GB Serverless Workers, Zero-LoRA `.safetensors` Steering, and Prefix-Sticky Load-Balancer Routing

**Status:** Empirically Verified on Runpod Secure Cloud (`1x NVIDIA GeForce RTX 4090` 24 GB PCIe Gen4 x16 & `1x NVIDIA H100 NVL` 94 GB PCIe Gen5 x16)  
**Repository / Branch:** `emberserve` (`evolving-infra-node`)  
**Scope:** Runpod Hub Worker (`worker-emberserve` with `AGENT_MODE=1`), Network-Volume `.safetensors` Steering + Fail-Closed SVReg Calibrator (`scripts/calibrate_steering_safetensors.py`), and Platform RFC for Load-Balancing Serverless (`RUNPOD_LB=1`) Prefix-Sticky Routing

---

## 1. Executive Summary & Runpod SKU Unit Economics

Multi-turn tool-using coding and research agents exhibit three traffic regimes that break single-tier GPU-VRAM LRU serving on affordable `24 GB` and `48 GB` PCIe cards (`RTX 4090`, `L4`, `RTX A5000`, `L40S`, `RTX 6000 Ada`):

1. **Multi-second tool and sub-agent sleeps:** Parent trajectories pause for `1-30 s` waiting on tests, shell execution, or child sub-agents while `15-30` sibling sessions churn through GPU VRAM.
2. **Mid-conversation context compaction:** Agent harnesses periodically summarize stale middle tool observations while keeping the initial system + task prompt and recent turns, stranding dead pre-compaction KV blocks in cache.
3. **Multi-branch behavioral variants over shared prefixes:** Agent ensembles fork multiple behavioral policies (concise, verifier, structured extraction, unsteered control) from identical system/few-shot context.

On a `24 GB NVIDIA GeForce RTX 4090` (`$0.89/hr` Secure Cloud), `Qwen/Qwen2.5-7B-Instruct` (`14.30 GiB` fp16 weights + CUDA graphs) leaves only `5.88-6.67 GiB` (`430-488` blocks at `block_size = 256`, or `110K-125K` tokens) for L1 GPU KV cache, even though Runpod `RTX 4090` containers expose `62-83 GB` of cgroup-usable host DDR5 RAM over PCIe Gen4 x16. When `20` concurrent `~8K`-token multi-turn agent sessions (`~160K` live tokens + `~60K` superseded compacted tokens) share one `24 GB` worker, single-tier `L1-only` serving hits a **24 GB VRAM cliff**: prefix cache hit rate drops to `33.3%`, forcing continuous full-prompt prefill recomputation (`9,187.2 ms` p95 TTFT).

`emberserve` eliminates this cliff on `24 GB` and `48 GB` Runpod SKUs by combining:
- **Fast cold-start Serverless runtime:** `5.6-6.7 s` local process-to-first-token boot (`17.2 s` baked-image / `32.8 s` slim-image warm-host Runpod Serverless `delayTime`, compared to `147.5 s` warm / `210.4 s` fresh on `worker-vllm v2.28.0`), matching `vLLM` saturation throughput at `7B` (`3,412` vs. `3,415 tok/s`).
- **Channel-centered FP8 (`float8_e4m3fn`) Host-DRAM L2 KV tiering (`HOST_KV_DTYPE=fp8`)** with MoE-aware adaptive layer-pipelined H2D prefetch (`48 MiB` crossover for dense GQA, `128 MiB` for sparse MoE / `256`-token decode step), halving PCIe footprint (`0.5078x` bytes of FP16) at `5.4e-7` to `4.4e-4` nats exact `float64` full-vocabulary KL divergence (`98.4%-100.0%` top-1 token agreement).
- **Stateless `LineageDAG` eviction (`ENABLE_DAG_EVICTION=1`):** Zero-header rolling winnowed 8-gram lineage tracking with context-shrinkage (`len(new) < len(old)`) and task-root preservation (`best_k >= initial_blocks`) invariants that reclaim dead compacted blocks immediately (`0` D2H PCIe spill) while protecting sleeping parent branches in Host-DRAM L2.
- **Drop-in OpenAI tool-calling (`/v1/chat/completions`):** Native `tools`, `tool_choice`, `role="tool"`, `tool_calls` streaming/non-streaming parsing (`<tool_call>` XML, `<|python_tag|>`, raw JSON), array content normalization, and `prompt_cache_key` -> `x-prompt-cache-key` header propagation.

### Table 1: Audited 20-Session Multi-Agent 24 GB VRAM-Cliff Benchmark (`1x RTX 4090`, `$0.89/hr`, `Qwen2.5-7B-Instruct`)

Measured over live loopback TCP HTTP SSE (`140` requests, `595,200` prompt tokens, `2,080` generated tokens from `20` commit-pinned `nebius/SWE-agent-trajectories@68195a14` evaluation trajectories, `0.0%` calibration repo overlap, `L1 = 430` blocks = `5.88 GiB` VRAM, `L2 = 224` FP8 blocks = `1.56 GiB` Host DRAM, `max_num_seqs = 6`, CUDA graphs enabled; `results/evolving_infra_rtx4090_24gb_vram_cliff_7b.json`):

| Policy (`1x RTX 4090`, `$0.89/hr`) | Suite Wall-Clock (Speedup) | Effective Throughput | Cost Efficiency (`Mtok / USD`) | Prefix Block Hit Rate (`L1` / `L2` Hits) | Overall TTFT Mean / p50 / p95 | `branch_wake` TTFT Mean / p50 / p95 | L2 D2H Spill Traffic (`Reclaimed`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `l1_only_24gb_vram` | 44.88 s (1.00x) | 13,308.7 tok/s | 53.83 Mtok/USD | 33.30% (746 / 0) | 4,666.8 / 3,948.4 / 9,187.2 ms | 4,164.8 / 3,207.1 / 7,963.8 ms | 0 MB (0 blk) |
| `l1_l2_fp8_flat_lru` | 37.47 s (1.20x) | 15,940.5 tok/s | 64.48 Mtok/USD | 49.11% (735 / 365) | 3,901.2 / 3,564.9 / 7,810.8 ms | 3,992.8 / 2,817.1 / 8,291.8 ms | 8,356.7 MB (0 blk) |
| **`l1_l2_fp8_agent_dag` (`AGENT_MODE=1`)** | **34.05 s (1.32x)** | **17,539.7 tok/s** | **70.95 Mtok/USD** | **56.29% (876 / 385)** | **3,495.4 / 3,359.4 / 5,911.0 ms** | **2,330.2 / 2,315.7 / 3,132.5 ms** | **4,189.6 MB (-49.9%, 608 blk)** |

- **Statistically Significant Paired TTFT Gains (`10,000`-resample paired bootstrap):**
  - `l1_l2_fp8_agent_dag` vs. `l1_only_24gb_vram`: **`-1,171.4 ms` mean TTFT across all `140` requests** (`95% CI [-1,446.7, -893.0]` ms) and **`-1,834.6 ms` on `branch_wake`** (`95% CI [-2,594.3, -1,160.9]` ms; p95 drops `7,963.8 -> 3,132.5 ms`, `2.54x` faster).
  - `l1_l2_fp8_agent_dag` vs. `l1_l2_fp8_flat_lru`: **`-405.8 ms` mean TTFT across all `140` requests** (`95% CI [-663.6, -159.8]` ms) and **`-1,662.6 ms` on `branch_wake`** (`95% CI [-2,561.8, -822.9]` ms; p95 drops `8,291.8 -> 3,132.5 ms`, `2.65x` faster), while detecting `20 / 20` compactions and `20 / 20` sub-agent branches, retaining `+141` more hits directly in GPU VRAM (`876` vs. `735`), and cutting PCIe D2H spills by `-49.9%` (`8.36 -> 4.19 GB`).
- **SKU Cost-Efficiency Comparison (`RTX 4090` vs. `H100 NVL`):** On the 16-session concurrent HTTP replay on `1x NVIDIA H100 NVL` (`94 GB`, `$3.89/hr` Secure Cloud), `emberserve` reaches `40,705 tok/s`, yielding **`37.67 Mtok/USD`**. On `1x RTX 4090` (`24 GB`, `$0.89/hr`), `AGENT_MODE=1` delivers **`70.95 Mtok/USD` (`1.88x` more effective agent tokens per dollar)** without OOMing or thrashing on 20 concurrent `8K`-token sessions.

---

## 2. Shippable-Today Runpod Hub Worker (`worker-emberserve` / `AGENT_MODE=1`)

All packaging and runtime code required to list `emberserve` as an agent-ready Serverless worker on the Runpod Hub is implemented and verified on live Runpod containers:

1. **Hub Manifests & Presets (`.runpod/hub.json`, `.runpod/tests.json`, `deploy/runpod/main.py`):**
   - `AGENT_MODE=1` enables `--enable-prefix-caching`, `--enable-dag-eviction`, `--host-kv-dtype fp8`, `--layer-pipelined-prefetch auto`, and automatic container-aware Host-DRAM L2 sizing (`HOST_KV_GB=auto`).
   - Built-in Hub presets target `24 GB` (`AMPERE_24`, `ADA_24`: `Qwen2.5-7B-Instruct`, `Qwen3-8B`), `48 GB` (`ADA_48_PRO`), and `80+ GB` (`AMPERE_80`, `HOPPER_141`: `Moonlight-16B-A3B-Instruct` MLA+MoE).
2. **Container Cgroup & `8.0 MiB` `RLIMIT_MEMLOCK` Resilience (Empirically Verified on Runpod Containers):**
   - Live inspection on Runpod Secure Cloud GPU containers (`results/evolving_infra_rtx4090_24gb_vram_cliff_7b.json`) confirmed two critical container invariants:
     - `/sys/fs/cgroup/memory.max` limits container RAM to `62.0-83.0 GB` even when `/proc/meminfo` reports `251.6-503.7 GiB` host RAM; `detect_host_ram_budget_bytes()` reads cgroup v2/v1 limits first and reserves `max(4 GiB, 30% of container limit)` for Python/model/OS overhead, sizing `3,456` FP8 blocks (`23.99 GiB` = `884,736` tokens of `7B` KV cache) safely without triggering container OOM kills.
     - Runpod containers report `RLIMIT_MEMLOCK = 8,388,608` bytes (`8.0 MiB` soft/hard `ulimit -l`). Because root GPU containers retain `CAP_IPC_LOCK` / NVIDIA driver `cudaHostAlloc` privileges, `HostKVCache` successfully allocates multi-GiB pinned slabs (`3.555 GiB` 512-block probe verified with `pin=True`). If an unprivileged container runtime ever enforces strict `RLIMIT_MEMLOCK` refusal (`cudaErrorMemoryAllocation`), `HostKVCache` catches `(RuntimeError, MemoryError, OSError)` per slab and degrades cleanly to pageable host DRAM (`pin_fallback_unpinned=True`) rather than crashing the worker at boot.
3. **Drop-In OpenAI Agent Compatibility (`emberserve/server/openai_types.py`, `emberserve/server/app.py`, `emberserve/tokenizer.py`):**
   - Verified end-to-end on `Qwen2.5-7B-Instruct` (`openai_tool_calling_live_audit` in `results/evolving_infra_rtx4090_24gb_vram_cliff_7b.json`): Turn 1 accepted `tools=[run_pytest]` + `prompt_cache_key="sess-agent-demo-4090"`, emitted structured `finish_reason="tool_calls"` (`name="run_pytest"`, `arguments='{"target": "tests/test_prefix_cache.py"}'`), echoed `x-prompt-cache-key: sess-agent-demo-4090`, and Turn 2 ingested `role="tool"` output (`"14 passed in 0.19s"`) over the cached prefix to synthesize the final answer.
4. **Single-GPU Symmetric Prefill/Decode Under Multimodal / VL-JEPA Bursts:**
   - Scheduler-driven symmetric P/D (`pd_transitions_total` exposed in `/metrics`) time-multiplexes chunked encoder/prefill bursts and CUDA-graphed decode on a single GPU with `0` graph recaptures (`15.69 ms` mean / `15.72 ms` p99 ITL across `1,408` tokens under `8 x 1,536`-token encoder bursts on `H100 NVL`; `results/evolving_infra_h100_symmetric_pd_7b.json`).

---

## 3. Zero-LoRA Network-Volume `.safetensors` Steering & Fail-Closed SVReg Gate

Runpod customers running multi-persona, verifier, or domain-calibrated agent branches currently duplicate base checkpoints or maintain fragile per-version LoRA adapters. `emberserve` introduces zero-pickle `.safetensors` activation-subspace steering (`STEERING_PROFILES=/runpod-volume/steering/profiles.safetensors`) paired with a fail-closed Slice-Variance Regularization (`SVReg`) calibration CLI (`scripts/calibrate_steering_safetensors.py`):

1. **Shared Prefix Cache + Causal Suffix Fork (`steer_start_message_idx` / `steer_start_pos`):**
   - All unsteered prefix blocks (`0 .. steer_start_pos - 1`) hash with `salt = 0` and share a single physical KV footprint across unsteered stock and `K` steered branches; post-fork blocks hash with a deterministic 64-bit `blake2b` operator salt (`0.0` cross-branch cache bleed).
   - Verified on `1x H100 NVL` over `32` held-out `openai/gsm8k` problems (`128` concurrent `/v1/chat/completions` streams across `4` branches sharing a `2,839`-token `14`-shot prefix; `results/evolving_infra_h100_http_steering_gsm8k_7b.json`): **`3.17x` client TTFT p50 speedup (`721.57 -> 227.95 ms`)**, **`96.88%` prefix block hit rate** (`-75.0%` prefix KV blocks), **`4 / 4` (`100%`) bit-exact stock isolation**, and `81.25%` (`26/32`) flexible-extract GSM8K accuracy on `dsc_concise_orth_r1` vs. `78.12%` (`25/32`) on `unsteered_stock`.
2. **Fail-Closed SVReg Calibration Pipeline (`scripts/calibrate_steering_safetensors.py`):**
   - Accepts a JSONL file of `{"positive": "...", "negative": "..."}` pairs, splits into disjoint `75%` calibration and `25%` held-out validation sets (`0` prompt overlap), extracts causal post-prefix (`max(1, LCP)`) mid-layer subspaces with `OMP_NUM_THREADS=1` container-safe `float64` SVD, and runs `compute_svreg_profile` over `256` orthogonal-complement unit directions.
   - Verified on `1x RTX 4090` (`results/evolving_infra_rtx4090_svreg_calibrator_7b.json`): surgical rank-1 calibration passed with `off_target_min_q = 0.99996` (`>= 0.50` floor) and `max_abs_rms_rel_drift = 2.05%` (`<= 10.0%` tolerance), writing a `173,424 B` (`169.4 KiB`) `.safetensors` profile (`SHA-256: 973094ae...`, `rc = 0`), whereas an over-steered rank-4 control (`alpha_rms_frac = 1.35`, `63.07%` RMS drift, which collapses GSM8K accuracy to `0/32`) was automatically blocked (`rc = 2`, `.safetensors` file suppressed).
   - Can be packaged as a one-shot Runpod Serverless Queue job writing promoted `.safetensors` files directly onto a shared Runpod Network Volume (`/runpod-volume/steering/`) consumed by live inference workers.

---

## 4. Platform RFC: Prefix-Sticky Load-Balancer Routing for Runpod Serverless (`RUNPOD_LB=1`)

### 4.1 Problem Statement
When an `AGENT_MODE=1` Runpod Load-Balancing Serverless endpoint scales beyond `1` worker (`workers >= 2`), round-robin or least-connections routing scatters consecutive turns of the same `8K-32K`-token agent session across different workers. Because each worker's `5.9 GiB` VRAM L1 and `24 GiB` Host-DRAM FP8 L2 cache are node-local, a worker miss turns a `16.8-39.3 ms` L2 wake hit (or `0 ms` L1 hit) back into a `200-3,900 ms` cold prefill recomputation and wastes `24 GiB` of duplicated KV cache per worker.

### 4.2 Proposed Edge Router Contract (Zero Breaking Changes)
`emberserve` already accepts OpenAI's standard `prompt_cache_key` field on `/v1/chat/completions` and `/v1/completions` and echoes `x-prompt-cache-key` on both JSON and SSE responses. We propose a lightweight bounded-load consistent-hashing policy in Runpod's `RUNPOD_LB=1` edge proxy for `/openai/v1/*` and `/v1/*` routes:

1. **Routing Key Extraction (in priority order):**
   - Header `x-prompt-cache-key` (zero JSON body parse required at the edge when set by SDKs or gateways).
   - Top-level JSON field `"prompt_cache_key"` (standard OpenAI parameter already supported by `emberserve`).
   - Fallback hash `blake2b_64(model || messages[0].content[:512] || messages[1].content[:512])` when `AGENT_STICKY_ROUTING=1` is enabled on the endpoint and no explicit key is supplied.
2. **Bounded-Load Rendezvous (HRW) Worker Selection Using `/metrics`:**
   - Runpod's LB health poller already pings each worker; polling `GET /metrics` every `1-2 s` reads `requests_running`, `requests_waiting`, `kv_cache_usage`, and `kv_l2_blocks_cached` (all shipped in `emberserve` `/metrics`).
   - Route key $k$ to the highest-scoring healthy worker $w_1 = \arg\max_w \text{HRW}(k, w)$ **if** `requests_running(w_1) + requests_waiting(w_1) < 1.25 * mean_load` and `< MAX_CONCURRENCY`; otherwise spill to the second rendezvous candidate $w_2$. This preserves `>90%` session locality during steady traffic while preventing hot-key head-of-line blocking during `20x` sub-agent fan-out bursts (where sub-agents sharing `messages[0..1]` naturally spread across `{w_1, w_2}`).

### 4.3 FlashBoot & Production Engineering Boundaries (Pre-GA Checklist)
To keep deployment claims calibrated, three concrete boundaries apply today:
1. **Model-family scope:** `emberserve` natively supports `6` open-weight families (`Llama`, `Qwen2/2.5`, `Qwen3`, `Qwen3-MoE`, `DeepSeek-V2/V3/Moonlight` MLA+MoE, and `Gemma3`) on single-node GPUs (`TP >= 1`). Workloads requiring unsupported architectures (`Mamba-2` hybrid SSMs, speculative MTP Eagle trees, or multi-node `EP > 8`) should continue using `worker-vllm`.
2. **Serverless FlashBoot interaction with multi-GiB `cudaHostAlloc` slabs:** While `17.2 s` baked / `32.8 s` slim cold-start `delayTime` was measured on live Runpod Serverless RTX 4090 endpoints without L2, restoring a FlashBoot container checkpoint that holds a `24 GiB` pinned `HostKVCache` slab requires an end-to-end live Serverless endpoint staging test (`LAZY_L2_ALLOC_AFTER_READY=1` allocate-on-first-spill hook if FlashBoot snapshot size increases with pre-pinned host RAM).
3. **Node-local vs. distributed L2:** `HostKVCache` tiers into single-node DDR5 over PCIe (`12.2-15.8 GB/s` on Gen4 x16, `50-56 GB/s` on Gen5 x16). Cross-worker KV sharing across separate physical hosts over Ethernet/RDMA is intentionally out of scope for the `24 GB / 48 GB` SKU tier, making Section 4.2's `x-prompt-cache-key` sticky routing the highest-ROI platform pairing.
