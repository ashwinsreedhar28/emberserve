# Technical Evaluation: Emberserve L1/L2 FP8 Host-DRAM vs. HorizonKV v0.9.0 Bounded-VRAM O_DIRECT NVMe INT8

**Status:** Empirically Audited on Runpod Secure Cloud (`1x NVIDIA A40` 44.42 GiB PCIe Gen4 x16, `CA-MTL-1`)  
**Benchmark Script:** `scripts/bench_hkv_vs_emberserve_l2.py`  
**Unit Test Suite:** `tests/test_hkv_vs_emberserve_bench.py`  
**Raw Receipt:** `results/evolving_infra_hkv_vs_emberserve_7b.json`

---

## 1. Scope, Clean-Room Provenance, and Experimental Design

This document reports a controlled, single-model head-to-head engineering evaluation between two distinct memory-hierarchy architectures for long-context multi-turn agentic inference on single-GPU Runpod containers:

1. **`emberserve_l2_fp8_host_dram` (`emberserve` `L1 HBM + L2 Channel-Centered FP8 Host-DRAM`):** Retains dense causal attention over all prefix tokens during active prefill and decode in paged GPU HBM (`block_size = 256`, `paged_triton` + `CUDAGraphRunner`), while evicting sleeping or preempted session blocks into pinned Host DRAM in channel-centered `float8_e4m3fn` (`0.5078x` bytes of FP16) with stateless `LineageDAG` compaction reclamation and layer-pipelined asynchronous H2D restoration.
2. **`horizonkv_v090_nvme_int8` (`HorizonKV v0.9.0` Sparse Active Working Set + `O_DIRECT` NVMe `INT8`):** Caps active GPU KV memory during decode to a fixed token budget (`B_act in {1024, 2048}` tokens composed of `L0` initial attention sinks, an `L1_hot` sliding window, and top-K cold blocks), streams evicted `16`-token `INT8` KV blocks to `4096`-byte sector-aligned Linux `os.O_DIRECT` local NVMe files, prunes cold blocks per layer via a GPU-resident Dual-Channel Bounding-Box (`DC-Box`) index, and executes decode attention directly over `INT8` active buffers via a Split-K CUDA kernel (`flash_decode_int8_cuda`).
3. **`full_fp16_hbm_oracle` (Ground-Truth Baseline):** Standard dense `FP16` HBM paged KV cache with zero host/NVMe eviction or quantization, serving as the exact logit and task-accuracy reference.

### 1.1 Clean-Room Audit of `ashhart/HKV v0.9.0`

All `HorizonKV` comparisons were built strictly clean-room against the pure `MIT`-licensed upstream release:

- **Repository & Tag:** `https://github.com/ashhart/HKV` at tag `v0.9.0`
- **Commit SHA (40-char):** `a27ebaed7c3be3711c8fed729c28279b835360c9` (annotated tag object `a65d9b446acf35dd4b5b0486f6279923f0d84e27`)
- **License Verified:** Pure `MIT` (`LICENSE` verified prior to import and compilation)
- **Upstream Module Audit (`v0.9.0`):**
  - `HKV v0.9.0` ships its high-level `HorizonGQACache` (`horizonkv/gqa_cache.py`) exclusively for Apple Silicon `mlx_lm` (`import mlx.core as mx`), while its PyTorch high-level cache (`horizonkv/torch_mla.py`) targets absorbed Multi-head Latent Attention (`MLA`). There is no standalone `storage.py` file in `v0.9.0`; `B = 16` cold `INT8` block persistence is embedded inside `palimpsest/mlx_x0/l4_archive.py`, `horizonkv/torch_mla.py`, and `horizonkv/radix.py`.
  - However, `HKV v0.9.0` provides four clean, standalone Linux/PyTorch/CUDA modules that compile and import without `mlx`:
    1. `horizonkv/direct_io.py`: `SECTOR_SIZE = 4096`, `DirectIOFile` (`os.O_DIRECT` + `mmap` page-aligned `os.preadv`/`os.pwritev`), `AsyncDirectPrefetcher`, and `supports_o_direct`.
    2. `horizonkv/csrc/flash_decode_int8.cu` & `horizonkv/flash_decode_cuda.py`: Native CUDA Split-K `INT8` GQA decode kernel (`hkv_splitk_flash_decode_d128_kernel` and `hkv_splitk_combine_d128_kernel` for `head_dim == 128`), compiled against `torch 2.8.0+cu128` on the benchmark pod (`hkv_native_cuda_flash_decode_int8_loaded = true`).
    3. `horizonkv/qbox.py`: IEEE-754-sound `FP32` 4-GEMM query/key hyper-rectangle upper bound (`qbox_ub_torch`), midpoint-centroid estimator (`qbox_mid_torch`), `build_query_boxes_torch`, and `pack_key_sboxes`.
  - `HorizonKVGQANVMeRunner` in `scripts/bench_hkv_vs_emberserve_l2.py` wires those exact installed `HKV v0.9.0` primitives onto `emberserve`'s `Qwen2ForCausalLM` instance so all three arms share identical in-VRAM `FP16` model weights (`0` checkpoint reload variance).

### 1.2 Hardware, Model, and Public Dataset Provenance

- **GPU & Runtime:** `1x NVIDIA A40` (`44.42 GiB` usable HBM, PCIe Gen4 x16, Runpod Secure Cloud `CA-MTL-1`, `$0.59/hr`), `PyTorch 2.8.0+cu128`, `CUDA 12.8`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`. Zero `.pkl` files and zero synthetic prompts were used on GPU.
- **Model:** `Qwen/Qwen2.5-7B-Instruct` (`FP16`, commit `a09a35458c702b33eeacc393d103063234e8bc28`, `28` layers, `n_q = 28`, `n_kv = 4`, `head_dim = 128`, `vocab_size = 152,064`, native `max_position_embeddings = 32,768`, `rope_theta = 1,000,000.0`).
- **Evaluation Contexts (`8,192`, `16,384`, `32,768`, and `65,536` tokens):**
  - Built by concatenating verbatim multi-turn coding histories from non-gated `nebius/SWE-agent-trajectories` (`commit 68195a1450865274106246d0d0296a1d6807b88e`, shard `data/train-00000-of-00012.parquet`, `SHA-256: 5a395e8c...`, `0.0%` calibration repo-owner overlap, anonymous HTTP `200`), preserving the Turn-1 `ISSUE:` statement near the root of the context.
  - Terminated by two separate downstream evaluation queries woken from the identical archived prefix per trial (`N = 3` trials per length at `8K/16K/32K`, `N = 2` trials at `64K`):
    1. Verbatim held-out math reasoning questions from `openai/gsm8k` (`commit 740312add88f781978c0658806c59bc2815b9866`, `main/test-00000-of-00001.parquet`, `SHA-256: ee7b8da9...`, `0` 8-gram calibration overlap, anonymous HTTP `200`), testing both greedy reasoning accuracy and teacher-forced `float64` full-vocabulary (`V = 152,064`) KL divergence across every suffix token (`1,474` total token positions across `8K-64K`).
    2. Early-context root retrieval queries asking for the exact Turn-1 `ISSUE:` repository/problem identifier from the start of the `SWE-agent` trajectory (`positions ~200-1,200`, strictly outside `HorizonKV`'s `16`-token `L0` sink).

---

## 2. Memory Hierarchy & VRAM Scaling (`O(N)` Tiered Dense vs. `O(1)` Working Set + `DC-Box`)

### 2.1 Byte-Level Scaling Formulas on `Qwen2.5-7B-Instruct`

For `Qwen2.5-7B-Instruct` (`L = 28` layers, `H_kv = 4`, `D = 128`):

- **Dense `FP16` HBM KV (`full_fp16_hbm_oracle` & active `emberserve` L1):**
  $$28 \times 2 \times 4 \times 128 \times 2\text{ B} = 57,344\text{ B/token} \quad (56.0\text{ KiB/token})$$
- **`emberserve` Channel-Centered `FP8 E4M3` Host-DRAM L2 (`block_size = 256`):**
  - Stores `float8_e4m3fn` K/V (`28,672 B/tok`) plus per-block channel means and `FP16` absmax scales (`0.5078x` of FP16 = `29,120 B/tok` = `28.4375 KiB/token` in pinned Host DRAM) and `0.0 MiB` of GPU HBM while a session is sleeping between agent tool turns.
  - When a session wakes for active decode, `emberserve` restores its prefix blocks into L1 GPU HBM (`56.0 KiB/token`) so `paged_triton` computes dense full-context attention.
- **`HorizonKV v0.9.0` Active Working Set + GPU `DC-Box` Index + `O_DIRECT` NVMe `INT8`:**
  - **Fixed `O(1)` GPU Active Working Set:** For `B_act = 2048` (`16` sink + `496` hot + `1536` cold tokens), resident active `INT8` K/V + `FP32` token scales (`57.75 MiB`) plus the `496`-token `FP16` hot ring (`27.13 MiB`) occupy a constant **`84.88 MiB`** independent of total context length (`42.44 MiB` at `B_act = 1024`).
  - **Linear `O(N)` GPU-Resident `DC-Box` Metadata Term:** Each `16`-token cold block per layer retains `bmin` (`INT8[4, 128]`), `bmax` (`INT8[4, 128]`), and `bscale` (`FP16[4]`) on GPU (`1,032 B/block/layer` = `28,896 B/block` across `28` layers = **`1.764 KiB/token`**, or **`3.15%` of dense FP16 KV**). This accounts for the gentle growth of `HorizonKV`'s total resident GPU memory from `99.13 MiB` at `8K` to `197.75 MiB` at `64K` (`B_act = 2048`).
  - **`4096`-Byte Sector-Aligned `O_DIRECT` NVMe Cold Files (`.blk` + `.box`):** At `HKV`'s native `B = 16` block granularity, raw payload per layer block is `16,384 B` (`INT8` K/V) + `256 B` (`FP16` scales) + `64 B` (`INT32` positions) = `16,704 B`. Aligning each individual `B = 16` block record to `SECTOR_SIZE = 4096` rounds up to `20,480 B` (`20 KiB/block/layer`, carrying `3,776 B` or `18.4%` sector-alignment padding, plus `4096`-byte aligned `.box` sidecars).

### 2.2 Measured Memory Footprint Across `8K - 64K` Contexts

| Context Tokens | System Arm | Active GPU KV VRAM (`MiB`) | Sleeping GPU KV VRAM (`MiB`) | Host DRAM KV (`MiB`) | Local NVMe Cold KV (`MiB`) | Total Peak GPU VRAM (`MiB`) | Active GPU KV Reduction vs. Dense |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **8,192** | `full_fp16_hbm_oracle` | 462.00 | 462.00 | 0.00 | 0.00 | 15,524.18 | 1.00x |
| **8,192** | `emberserve_l2_fp8_host_dram` | 462.00 | **0.00** | 227.50 | 0.00 | 15,514.64 | 1.00x (active) / inf (sleeping) |
| **8,192** | `horizonkv_v090_nvme_int8_b2048` | **99.13** | 24.78 | 0.00 | 275.73 | 15,425.34 | **4.66x** |
| **8,192** | `horizonkv_v090_nvme_int8_b1024` | **56.70** | 14.18 | 0.00 | 284.92 | 15,352.41 | **8.15x** |
| **16,384** | `full_fp16_hbm_oracle` | 910.00 | 910.00 | 0.00 | 0.00 | 15,989.60 | 1.00x |
| **16,384** | `emberserve_l2_fp8_host_dram` | 910.00 | **0.00** | 455.00 | 0.00 | 16,045.69 | 1.00x (active) / inf (sleeping) |
| **16,384** | `horizonkv_v090_nvme_int8_b2048` | **112.98** | 28.24 | 0.00 | 569.84 | 15,807.68 | **8.05x** |
| **16,384** | `horizonkv_v090_nvme_int8_b1024` | **70.54** | 17.64 | 0.00 | 579.03 | 15,749.33 | **12.90x** |
| **32,768** | `full_fp16_hbm_oracle` | 1,806.00 | 1,806.00 | 0.00 | 0.00 | 16,902.31 | 1.00x |
| **32,768** | `emberserve_l2_fp8_host_dram` | 1,806.00 | **0.00** | 910.00 | 0.00 | 17,006.64 | 1.00x (active) / inf (sleeping) |
| **32,768** | `horizonkv_v090_nvme_int8_b2048` | **141.18** | 35.29 | 0.00 | 1,158.06 | 16,556.02 | **12.79x** |
| **32,768** | `horizonkv_v090_nvme_int8_b1024` | **98.74** | 24.69 | 0.00 | 1,167.25 | 16,495.24 | **18.29x** |
| **65,536** | `full_fp16_hbm_oracle` | 3,598.00 | 3,598.00 | 0.00 | 0.00 | 18,742.52 | 1.00x |
| **65,536** | `emberserve_l2_fp8_host_dram` | 3,598.00 | **0.00** | 1,820.00 | 0.00 | 18,943.36 | 1.00x (active) / inf (sleeping) |
| **65,536** | `horizonkv_v090_nvme_int8_b2048` | **197.75** | 49.44 | 0.00 | 2,334.50 | 18,280.24 | **18.19x** |
| **65,536** | `horizonkv_v090_nvme_int8_b1024` | **155.32** | 38.83 | 0.00 | 2,343.69 | 18,214.76 | **23.17x** |

**Key Memory Findings:**
- At `65,536` tokens, `HorizonKV` cuts **active** GPU KV VRAM from `3,598.00 MiB` down to `197.75 MiB` (`18.19x` at `B_act = 2048`) and `155.32 MiB` (`23.17x` at `B_act = 1024`), while holding `0.00 MiB` in Host DRAM.
- Conversely, for **sleeping** sessions paused on tool execution, `emberserve` releases `100%` of GPU KV blocks (`0.00 MiB` sleeping GPU VRAM) at only `1,820.00 MiB` (`1.78 GiB`) of Host DRAM per `64K`-token session (`227.50 MiB` per `8K` session), fitting `13` concurrent `64K` sessions or `108` concurrent `8K` sessions inside a standard `24 GiB` Runpod container Host-DRAM L2 pool without touching NVMe.

---

## 3. Latency, `CUDAGraph` Compatibility, and Runpod Filesystem `O_DIRECT` Findings

### 3.1 Measured Prefill, Cold-Wake TTFT, Decode TPOT, and NVMe Refresh Latency

| Context Tokens | System Arm | Cold Prefill TTFT p50 (`ms`) | Cold-Wake / Hit TTFT p50 / p95 (`ms`) | Wake Speedup vs. Cold Prefill | Paired Wake Delta `HKV_b2048 - Emberserve` Mean (`95% CI`, `ms`) | Decode TPOT p50 / p95 (`ms`) | Per-Step Refresh NVMe I/O p50 / p95 (`ms`) |
| ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |
| **8,192** | `full_fp16_hbm_oracle` | 1,254.99 | 38.85 / 39.20 (L1 warm) | 32.30x | n/a | 28.71 / 29.00 | 0.00 / 0.00 |
| **8,192** | `emberserve_l2_fp8_host_dram` | 1,245.33 | **60.77 / 71.54** | **20.65x** | baseline | **28.68 / 28.81** | 0.00 / 0.00 |
| **8,192** | `horizonkv_v090_nvme_int8_b2048` | 3,236.38 | 215.54 / 540.62 | 4.39x (vs oracle) | `+222.88` (`[+143.93, +371.40]`) | 44.33 / 79.89 | 5.45 / 7.45 |
| **8,192** | `horizonkv_v090_nvme_int8_b1024` | 3,356.47 | 179.59 / 249.73 | 6.99x (vs oracle) | n/a | 40.11 / 76.07 | 3.72 / 4.27 |
| **16,384** | `full_fp16_hbm_oracle` | 2,720.46 | 41.04 / 44.51 (L1 warm) | 66.29x | n/a | 29.60 / 29.93 | 0.00 / 0.00 |
| **16,384** | `emberserve_l2_fp8_host_dram` | 2,724.30 | **77.84 / 86.77** | **34.95x** | baseline | **29.58 / 29.88** | 0.00 / 0.00 |
| **16,384** | `horizonkv_v090_nvme_int8_b2048` | 7,974.78 | 227.02 / 269.93 | 11.98x (vs oracle) | `+154.20` (`[+135.02, +176.84]`) | 45.08 / 78.07 | 5.93 / 13.73 |
| **16,384** | `horizonkv_v090_nvme_int8_b1024` | 8,315.57 | 185.32 / 198.15 | 14.68x (vs oracle) | n/a | 40.25 / 75.31 | 3.87 / 4.47 |
| **32,768** | `full_fp16_hbm_oracle` | 6,493.75 | 49.62 / 49.75 (L1 warm) | 130.86x | n/a | 31.34 / 31.53 | 0.00 / 0.00 |
| **32,768** | `emberserve_l2_fp8_host_dram` | 6,619.87 | **127.26 / 130.75** | **51.03x** | baseline | **31.51 / 31.87** | 0.00 / 0.00 |
| **32,768** | `horizonkv_v090_nvme_int8_b2048` | 18,513.41 | 267.12 / 572.90 | 24.31x (vs oracle) | `+198.97` (`[+115.79, +343.11]`) | 46.56 / 83.06 | 6.35 / 15.60 |
| **32,768** | `horizonkv_v090_nvme_int8_b1024` | 22,191.99 | 238.61 / 299.22 | 27.21x (vs oracle) | n/a | 42.42 / 82.54 | 4.31 / 7.35 |
| **65,536** | `full_fp16_hbm_oracle` | 17,311.55 | 67.55 / 67.88 (L1 warm) | 256.27x | n/a | 35.07 / 35.46 | 0.00 / 0.00 |
| **65,536** | `emberserve_l2_fp8_host_dram` | 17,453.01 | **223.51 / 227.15** | **77.45x** | baseline | **35.07 / 35.43** | 0.00 / 0.00 |
| **65,536** | `horizonkv_v090_nvme_int8_b2048` | 40,150.45 | 273.29 / 289.31 | 63.35x (vs oracle) | `+52.99` (`[+43.57, +63.29]`) | 46.24 / 83.53 | 6.06 / 7.31 |
| **65,536** | `horizonkv_v090_nvme_int8_b1024` | 45,066.08 | 220.80 / 241.54 | 78.40x (vs oracle) | n/a | 41.36 / 78.93 | 3.83 / 4.49 |

*(Note: In `emberserve_l2_fp8_host_dram`, `evict_d2h_spill_ms` on first eviction is a background asynchronous D2H quantization write when capacity pressure triggers eviction; once cached in L2 Host DRAM, subsequent wakes incur zero re-spill and zero periodic decode refresh I/O.)*

### 3.2 Cold-Prefill, Cold-Wake Crossover, and Staggered Decode Refresh Mechanics

1. **Cold-Prefill Write Amplification on NVMe (`2.3x - 3.4x` slower on `HorizonKV`):**
   - `HorizonKV`'s layerwise prefill (`3.24 s` at `8K` to `40.15 s` at `64K` for `B_act = 2048`) executes causal chunked attention one layer at a time so transient KV memory stays `O(1)` across depth, quantizes evicted tokens to `INT8` + `DC-Box` bounds on CPU/GPU, and flushes `28` `O_DIRECT` `.blk`/`.box` files with `fdatasync()`. By contrast, `emberserve` executes fused full-model prefill directly into L1 HBM (`1.25 s` at `8K` to `17.45 s` at `64K`).
2. **Cold-Wake TTFT Scaling (`O(N)` Contiguous PCIe H2D vs. `O(1)` Scatter-Gather NVMe Read):**
   - Across `8K - 64K`, `emberserve` L2 Host-DRAM wake (`60.77 -> 223.51 ms` p50) outperforms `HorizonKV` `B_act = 2048` (`215.54 -> 273.29 ms` p50) at every tested length, with paired bootstrap `95% CIs` strictly positive (`+52.99 ms` mean delta at `64K`, `+154.20` to `+222.88 ms` at `8K-32K`).
   - Notice the asymptotic scaling curve: `emberserve` wake grows linearly with restored prefix bytes (`+162.7 ms` from `8K` to `64K` across `1,820 MiB` of pinned `FP8` H2D), whereas `HorizonKV` wake grows by only `+57.8 ms` from `8K` to `64K` (`215.54 -> 273.29 ms` at `B_act = 2048`, and `179.59 -> 220.80 ms` at `B_act = 1024`, essentially tying `emberserve` at `64K` on `B_act = 1024`) because `HorizonKV` only reads `.box` metadata plus at most `96` (`B_act = 2048`) or `48` (`B_act = 1024`) `16`-token blocks per layer regardless of total history length. Extrapolating both slopes places the `B_act = 2048` cold-wake crossover at approximately `96K - 112K` tokens on local NVMe.
3. **Staggered Per-Layer Refresh During Decode (`HorizonKV` TPOT `44.3 - 46.6 ms` vs. `emberserve` `28.7 - 35.1 ms`):**
   - `HorizonKV` staggers layer refreshes using `phase = (layer_idx * 16) // 28` (`refresh_interval = 16` across `28` layers). Because `ceil(28 / 16) = 2`, **1 to 2 Transformer layers trigger a `DC-Box` scan and `O_DIRECT` NVMe `preadv` on every decode step** (`non_refresh_decode_step_wall_ms.count = 0`, `periodic_refresh_nvme_io_ms` p50 = `5.45 - 6.35 ms` at `B_act = 2048` and `3.72 - 4.31 ms` at `B_act = 1024`, plus `0.12 - 0.20 ms` pinned H2D).
   - Combined with eager per-layer Python dispatch (required because `O_DIRECT` host syscalls break full-step CUDA graph capture), `HorizonKV` steady-state p50 TPOT is `1.32x - 1.55x` slower than `emberserve` (`46.24 vs. 35.07 ms` at `64K`; `44.33 vs. 28.68 ms` at `8K`), with `p95` tail spikes of `75.3 - 83.5 ms` vs. `emberserve`'s `28.81 - 35.43 ms` (`IQR <= 0.30 ms`).

### 3.3 `torch.cuda.CUDAGraph` Capture & Stream-Overlap Audit

Direct live-pod verification (`cudagraph_compatibility_audit` and `transfer_compute_overlap_audit` in `results/evolving_infra_hkv_vs_emberserve_7b.json`) established two structural runtime properties:

- **`emberserve` L2 FP8 (`100%` Full-Model `CUDAGraph` Replay + `100%` Layer-Pipelined H2D Overlap):**
  - Because `emberserve` finishes L2->L1 `FP8` block restoration into static `PagedKVCache` HBM addresses during the wake step, `CUDAGraphRunner` verifies static cache/IO buffer addresses (`static_cache_and_io_addresses_verified = true`) and replays `100%` of subsequent decode steps with `0` graph recaptures and `0` host synchronizations.
  - On the `ctx = 16,384`, `q = 512` layer-pipelined wake probe (`455.0 MiB` pinned `FP8` H2D), standalone H2D copy took `19.524 ms` (`24.44 GB/s` effective PCIe Gen4 x16 throughput on `NVIDIA A40`) and standalone `q = 512` compute took `67.738 ms`. Executing per-layer H2D on a dedicated CUDA copy stream synchronized via per-layer `torch.cuda.Event` gates completed in `65.182 ms` total wall time (`0.0 ms` exposed H2D stall, `100.0%` transfer/compute overlap).
- **`HorizonKV v0.9.0` (Kernel-Level Graphable, Refresh-Step Non-Capturable):**
  - Capturing `flash_decode_int8_cuda` in isolation over pre-allocated fixed-capacity active buffers succeeded (`non_refresh_padded_flash_decode_int8_capturable = true`).
  - Capturing a refreshing decode step (`HorizonKVGQANVMeRunner.decode_one_token` with `DC-Box` `.cpu().tolist()`, `os.preadv` `O_DIRECT`, and dynamic H2D staging) failed stream capture (`refresh_step_cudagraph_capturable = false`, raising `AcceleratorError: CUDA error: operation failed due to a previous error during capture`). Consequently, staggered per-step layer refresh prevents whole-step CUDA graph replay unless refresh is either grouped onto every `R`-th step (leaving `R - 1` pure-GPU steps graph-replayable) or decoupled into a lookahead host background thread (`AsyncDirectPrefetcher`) writing into a shadow H2D staging buffer for step `t + 1`.
  - Our background `ThreadPoolExecutor` `O_DIRECT` overlap probe (`1,920.0 KiB` across `48` aligned `40 KiB` spans = `5.744 ms` pure `O_DIRECT` read) confirmed that asynchronous `O_DIRECT` `pread` threads run concurrently behind a `~30 - 32.5 ms` warmed batch-1 GPU decode pass (`32.515 ms` overlapped wall time, `0.0 ms` exposed NVMe stall; note that `pure_batch1_decode_compute_ms = 174.791 ms` in the raw JSON recorded the first uncached PyTorch eager kernel dispatch immediately prior to the warmed `32.515 ms` overlapped pass, and `nsys` was not pre-installed in `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`).

### 3.4 Runpod Container Filesystem & `os.O_DIRECT` Discovery

Testing `4096`-byte aligned `32 KiB` `os.O_DIRECT` write + `fdatasync` + read roundtrips (`SHA-256` verified) across Runpod Secure Cloud container mount points revealed a `8.4x - 10.4x` read latency cliff between container-local NVMe and `/workspace` Pod Volumes:

| Container Path | Mount Point | Backing Device (`/proc/mounts`) | Filesystem Type | `os.O_DIRECT` Accepted | `32 KiB` Aligned Write + Sync (`ms`) | `32 KiB` Aligned Read (`ms`) | Roundtrip `SHA-256` |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| `/tmp` | `/` | `overlay` (host local RAID NVMe) | `overlay` | `true` | 1.442 | **0.133** | `true` |
| `/var/tmp` | `/` | `overlay` (host local RAID NVMe) | `overlay` | `true` | **0.305** | **0.108** | `true` |
| `/workspace` | `/workspace` | `ca-mtl-1-vast.runpod.net:/runpodfs/podvolumes/...` | `nfs4` | `true` | 4.673 | **1.120** | `true` |

*(Note: On `EU-SE-1` Runpod Pods audited during setup, `/workspace` is mounted via MooseFS `fuse` `mfs#eu-se-1.runpod.net:9421`, whereas `/tmp` and `/var/tmp` remain backed by local NVMe `overlay`.)*

**Operational Implication:** Linux 6.x `overlayfs` forwards `os.O_DIRECT` directly to the host's underlying `xfs`/`ext4` NVMe array at `0.108 - 0.133 ms` per `32 KiB` read, whereas `/workspace` (even when provisioned via `--volume-in-gb` rather than a shared Network Volume) traverses datacenter storage fabric (`nfs4` or MooseFS `fuse`) at `1.120 ms` read and `4.673 ms` write. Placing an NVMe KV tier on `/workspace` would multiply `HorizonKV`'s `48`-span refresh latency from `~5.5 ms` to `>50 ms` per step. Any NVMe KV paging tier on Runpod must validate `/proc/mounts` at startup and bind exclusively to container-local NVMe (`/var/tmp` or `/tmp`, sized via `--container-disk-in-gb`).

---

## 4. Distribution Fidelity (`float64` Full-Vocabulary KL) & Task Accuracy Trade-Offs

### 4.1 Exact `float64` Full-Vocabulary (`V = 152,064`) KL Divergence & Task Results

All KL divergences (`KL(P_oracle || P_arm)`) were computed in `float64` over all `152,064` vocabulary logits (`log_softmax` in `float64`, zero top-K truncation) across `1,474` teacher-forced suffix token positions, with `10,000`-resample paired bootstrap `95%` confidence intervals:

| Context Tokens | Eval Positions (`N_tok` / `N_trials`) | System Arm | Mean `float64` Full-Vocab KL (`nats`) | `95%` Bootstrap CI on Mean KL (`nats`) | p50 / p95 KL (`nats`) | Top-1 Token Agreement (`%`, `95% CI`) | GSM8K Greedy Accuracy (`%`) | SWE-Agent Root `ISSUE:` Retrieval (`%`, Oracle Match) |
| ---: | ---: | --- | ---: | --- | ---: | --- | ---: | --- |
| **8,192** | 407 / 3 | `full_fp16_hbm_oracle` | 0.000000 | `[0.000000, 0.000000]` | 0.00000 / 0.00000 | 100.00% | 33.33% (1/3) | 33.33% (100.0%) |
| **8,192** | 407 / 3 | `emberserve_l2_fp8_host_dram` | **0.000901** | `[0.000527, 0.001412]` | 0.00010 / 0.00267 | **99.02%** (`[98.03, 99.75]`) | 33.33% (1/3) | 33.33% (100.0%) |
| **8,192** | 407 / 3 | `horizonkv_v090_nvme_int8_b2048` | 0.059092 | `[0.041388, 0.082433]` | 0.00713 / 0.30316 | 93.12% (`[90.42, 95.33]`) | 66.67% (2/3) | 33.33% (66.67%) |
| **8,192** | 407 / 3 | `horizonkv_v090_nvme_int8_b1024` | 0.134080 | `[0.096078, 0.179440]` | 0.00958 / 0.60360 | 90.42% (`[87.72, 93.12]`) | 33.33% (1/3) | 33.33% (33.33%) |
| **16,384** | 413 / 3 | `full_fp16_hbm_oracle` | 0.000000 | `[0.000000, 0.000000]` | 0.00000 / 0.00000 | 100.00% | 100.00% (3/3) | 33.33% (100.0%) |
| **16,384** | 413 / 3 | `emberserve_l2_fp8_host_dram` | **0.000426** | `[0.000319, 0.000547]` | 0.00005 / 0.00186 | **99.52%** (`[98.79, 100.0]`) | 100.00% (3/3) | 33.33% (100.0%) |
| **16,384** | 413 / 3 | `horizonkv_v090_nvme_int8_b2048` | 0.059563 | `[0.042220, 0.079360]` | 0.00327 / 0.29969 | 92.01% (`[89.35, 94.67]`) | 100.00% (3/3) | 33.33% (33.33%) |
| **16,384** | 413 / 3 | `horizonkv_v090_nvme_int8_b1024` | 0.149057 | `[0.088826, 0.224303]` | 0.00514 / 0.52358 | 92.74% (`[90.07, 95.16]`) | 66.67% (2/3) | 66.67% (33.33%) |
| **32,768** | 428 / 3 | `full_fp16_hbm_oracle` | 0.000000 | `[0.000000, 0.000000]` | 0.00000 / 0.00000 | 100.00% | 100.00% (3/3) | 0.00% (100.0%) |
| **32,768** | 428 / 3 | `emberserve_l2_fp8_host_dram` | **0.000691** | `[0.000402, 0.001073]` | 0.00007 / 0.00187 | **99.30%** (`[98.36, 100.0]`) | 100.00% (3/3) | 0.00% (33.33%) |
| **32,768** | 428 / 3 | `horizonkv_v090_nvme_int8_b2048` | 0.140934 | `[0.099167, 0.188257]` | 0.00941 / 0.61421 | 88.55% (`[85.51, 91.59]`) | 100.00% (3/3) | 100.00% (0.00%) |
| **32,768** | 428 / 3 | `horizonkv_v090_nvme_int8_b1024` | 0.220439 | `[0.161251, 0.287736]` | 0.01444 / 1.09115 | 87.38% (`[84.35, 90.42]`) | 100.00% (3/3) | 33.33% (0.00%) |
| **65,536** | 226 / 2 | `full_fp16_hbm_oracle` | 0.000000 | `[0.000000, 0.000000]` | 0.00000 / 0.00000 | 100.00% | 100.00% (2/2) | 50.00% (100.0%) |
| **65,536** | 226 / 2 | `emberserve_l2_fp8_host_dram` | **0.001500** | `[0.000552, 0.002911]` | 0.00012 / 0.00343 | **99.56%** (`[98.67, 100.0]`) | 100.00% (2/2) | 50.00% (50.0%) |
| **65,536** | 226 / 2 | `horizonkv_v090_nvme_int8_b2048` | 0.173351 | `[0.128945, 0.221850]` | 0.04057 / 0.79253 | 83.19% (`[78.32, 87.61]`) | 100.00% (2/2) | 0.00% (0.00%) |
| **65,536** | 226 / 2 | `horizonkv_v090_nvme_int8_b1024` | 0.252912 | `[0.183788, 0.329194]` | 0.04400 / 1.38324 | 81.42% (`[76.55, 86.28]`) | 100.00% (2/2) | 0.00% (0.00%) |

### 4.2 Analysis of Logit Divergence and Retrieval Behavior

1. **Two-Order-of-Magnitude Full-Vocabulary KL Separation (`~1e-3` vs. `~1e-1` nats):**
   - `emberserve` `L2 FP8` keeps mean exact `float64` full-vocabulary KL between `4.26e-4` and `1.50e-3` nats (`99.02% - 99.56%` top-1 token agreement) across `8K - 64K` because every prefix token participates in dense attention after channel-centered `FP8` restoration.
   - `HorizonKV v0.9.0` drops `75.0%` (`8K, B_act = 2048`) to `98.4%` (`64K, B_act = 1024`) of historical KV tokens from each attention step. Consequently, mean KL rises by `65x - 204x` relative to `emberserve` `L2 FP8`:
     - Paired `KL(HKV_b2048) - KL(Emberserve_L2_FP8)`: `+0.0582` nats at `8K` (`95% CI [+0.0406, +0.0816]`), `+0.0591` nats at `16K` (`[+0.0419, +0.0788]`), `+0.1402` nats at `32K` (`[+0.0985, +0.1870]`), and `+0.1719` nats at `64K` (`[+0.1281, +0.2197]`).
     - Top-1 greedy token agreement on `HorizonKV` declines monotonically with context length (`93.12% -> 92.01% -> 88.55% -> 83.19%` at `B_act = 2048`, and `90.42% -> 92.74% -> 87.38% -> 81.42%` at `B_act = 1024`), with `p95` token-level KL reaching `0.79 - 1.38` nats at `64K`.
   - Note on finite precision: even `emberserve` `L2 FP8` (`~1e-3` nats) is a finite-precision approximation (`float8_e4m3fn` + `FP16` reductions), not bit-identical to `FP16` HBM (`0.44% - 0.98%` top-1 argmax boundary flips on near-tied tokens), which leads to `100%` greedy trajectory match on `GSM8K` (`11 / 11` trials across `8K - 64K`) and `7 / 11` exact greedy string matches on `SWE-agent` root retrieval.
2. **Task-Level Caveats (`N = 2 - 3` Trials per Length) and `32K` vs. `64K` Retrieval Contrast:**
   - Because each context length ran `N = 3` (`8K - 32K`) or `N = 2` (`64K`) prompt trials to fit all four lengths (`8K/16K/32K/64K`) and four arms within a single `20.6`-minute GPU budget, prompt-level task percentages move in `33.33%` or `50.00%` discrete steps and do not carry high statistical power on their own; distributional claims rest primarily on the `N = 1,474` paired token-level `float64` KL evaluations above.
   - Two qualitative regimes are nonetheless informative:
     - **Local-Window Reasoning (`GSM8K`):** Because the `GSM8K` question sits at the end of the prompt inside `HorizonKV`'s `496`-token `L1_hot` window, `HorizonKV` (`B_act = 2048`) preserves `100%` (`8 / 8`) accuracy across `16K - 64K` (and at `8K` happened to solve `2 / 3` vs. `1 / 3` on dense `FP16` due to a greedy path perturbation away from distracting preceding `SWE-agent` code context, whereas `B_act = 1024` with a `240`-token hot window dropped `1 / 3` problems at `16K`).
     - **Early-Turn Root Retrieval (`SWE-agent` Turn-1 `ISSUE:`):** At `32,768` tokens (within `Qwen2.5-7B`'s native `max_position_embeddings = 32,768`), `DC-Box` hard block pruning filtered out `30K` tokens of intermediate bash/diff tool noise and retrieved the Turn-1 `ISSUE:` identifier on `3 / 3` trials (`B_act = 2048`), whereas dense `FP16` and `emberserve` `L2 FP8` suffered diffuse attention dilution (`0 / 3`). However, at `65,536` tokens (`2x` past native `32,768` without YaRN RoPE scaling), `DC-Box` axis-aligned bounding boxes over unscaled post-RoPE keys failed to retrieve the early `ISSUE:` blocks (`0 / 2` on both `HKV_b2048` and `HKV_b1024`), whereas dense `FP16` oracle and `emberserve` `L2 FP8` still recovered `1 / 2` (`50.0%`).

---

## 5. Runpod Product Guidance: When to Use L2 Host-DRAM vs. Optional L3 NVMe Paging

| Workload & Runpod SKU Tier | Recommended KV Architecture | Primary Systems Rationale |
| --- | --- | --- |
| **Runpod Serverless (`AGENT_MODE=1`)** (`24 GB RTX 4090 / L4`, `48 GB L40S / A40 / RTX 6000 Ada`, `8K - 64K` multi-turn tool/coding agents) | **`emberserve` `L1 HBM + L2 Channel-Centered FP8 Host-DRAM` + `LineageDAG`** | Serverless workers have `62 - 83 GB` of free cgroup DDR5 Host DRAM (`~885K` `7B` tokens in `FP8`), ephemeral local disk budgets, and strict TTFT/TPOT SLAs. `emberserve` wakes sleeping sessions in `60.8 - 223.5 ms` (`24.4 GB/s` PCIe H2D), runs `100%` CUDA-graphed decode (`28.7 - 35.1 ms` TPOT), and maintains `4.3e-4 - 1.5e-3` nats full-vocab KL (`>99.0%` top-1 agreement). |
| **Multi-Session Interactive / Team Pods** (`10 - 100` concurrent `8K - 32K` agent trajectories on `1x 24 GB` or `1x 48 GB` GPU Pod) | **`emberserve` `L1 HBM + L2 FP8 Host-DRAM` (with optional Dense `L3 O_DIRECT Local-NVMe` cold spill)** | Active concurrent batches (`max_num_seqs = 4 - 8`) fit comfortably in L1 HBM while dozens of paused tool-waiting sessions sleep at `0.0 MiB` GPU VRAM in Host DRAM. If total sleeping sessions exceed cgroup Host DRAM (`>64 GB`), spilling *dense* `256`-token `FP8` blocks to `/var/tmp` `O_DIRECT` local NVMe preserves `~1e-3` KL without sacrificing CUDA-graphed decode once woken. |
| **Ultra-Long `128K - 1M` Single-Session Stateful Pods** (`1x 24 GB` or `1x 48 GB` Pod where *one* active request's KV cache exceeds total GPU HBM + Host DRAM) | **Optional Sparse `HorizonKV`-Style Bounded Working Set (`L0/L1_hot + DC-Box + Local-NVMe O_DIRECT INT8`)** | At `256K - 1M` tokens, dense `7B` `FP16` KV requires `14.0 - 56.0 GiB` of HBM for a *single* active sequence (exceeding `24 GB` cards outright and saturating `48 GB` cards). Bounding active GPU KV + `DC-Box` metadata to `<2.0 GiB` (`B_act = 2048 - 4096`) enables single-GPU execution on local NVMe Pods when the user explicitly opts into sparse-attention fidelity (`~0.06 - 0.25` nats KL). |

### Engineering Prerequisites Before Shipping an Optional `L3 O_DIRECT NVMe` Tier in `emberserve`

If an optional `--l3-nvme-dir` / `--sparse-active-kv-budget` mode is added to `emberserve` for ultra-long `128K - 1M` Stateful Pods, four concrete design rules follow directly from our empirical findings:

1. **Fail-Closed Mount & `O_DIRECT` Latency Gate:** Probe `/proc/mounts` and reject `nfs`, `nfs4`, `fuse`, `fuse.mfs`, and `cifs` paths (`/workspace` and `/runpod-volume`) unless explicitly overridden; default L3 storage to `/var/tmp/emberserve_l3` on container-local NVMe `overlay`/`xfs`/`ext4` and verify `32 KiB` aligned `O_DIRECT` read `< 0.5 ms` at engine startup.
2. **Eliminate Sector-Alignment Padding (`B = 64` or Multi-Block Slabs):** At `B = 16` (`Qwen2.5-7B`), `16,704 B` raw records waste `18.4%` (`3,776 B`) per `20 KiB` `O_DIRECT` sector alignment. Grouping `B = 64` tokens (`66,816 B -> 69,632 B`, `4.0%` padding) or aligned `256`-token slabs matching `emberserve`'s `block_size = 256` (`267,264 B -> 270,336 B`, `1.1%` padding) cuts NVMe disk footprint and contiguous `preadv` syscall overhead.
3. **Preserve `CUDAGraphRunner` via Double-Buffered Async Lookahead Refresh:** Rather than refreshing `1 - 2` staggered layers synchronously inside the decode loop (which breaks `torch.cuda.CUDAGraph` capture on every step and raises p50 TPOT from `28.7 - 35.1 ms` to `44.3 - 46.6 ms`), run `R - 1` steps (`e.g., 15 / 16`) inside a static-capacity `CUDAGraph` while `AsyncDirectPrefetcher` populates a shadow pinned buffer in the background, swapping active pointers on step `R`.
4. **Require YaRN / NTK-Aware RoPE Scaling Beyond Native `max_position_embeddings`:** Do not enable `DC-Box` post-RoPE key bounding-box pruning past a checkpoint's native RoPE horizon (`32,768` on unscaled `Qwen2.5-7B`) without configuring the model's `rope_scaling` (`yarn`), preventing out-of-distribution phase rotation from degrading bounding-box selectivity at `64K+`.
