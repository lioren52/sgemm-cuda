# ⚡ CUDA SGEMM Optimization Engine

A bare-metal C++ CUDA project dedicated to pushing Single-Precision General Matrix Multiplication (SGEMM) toward the hardware limit.

Because why let PyTorch have all the fun when you can write the backend yourself?

This repository serves as a systematic teardown of low-level GPU architecture. It incrementally transforms a naive matrix multiplication algorithm into a tuned FP32 engine implementing 2D register tiling, warp-level cooperative loading, 128-bit vectorized loads (`float4`), `128×128` block tiling, and transposed shared-memory storage for bank-conflict-free reads. The latest custom kernel (**`v8.0`**) sustains **`~3.0–3.13 TFLOPs`** on a virtualized Tesla T4 — reaching **`91.7%` of cuBLAS at `4096³`** and **`90.7%` at `8192³`** without a single line of assembly or Tensor Cores.

> *For an illustrated, beginner-friendly walkthrough of the jumps from `v4` through the large-tile and transposed-`A` kernels, see [docs/v4_to_v7_deep_dive.md](docs/v4_to_v7_deep_dive.md).*

## 📊 Benchmarking & Environment

Every optimization step is isolated in its own kernel file, benchmarked over 100 iterations (median reported), and verified element-by-element against a reference matrix.

* **Test Dimensions:** `N = 256, 512, 1024, 2048, 4096, 8192` (square `N × N` FP32 GEMM)
* **Hardware Target:** NVIDIA Tesla T4 (Virtualized, `sm_75`, 40 SMs, 1590 MHz max boost)
* **Environment:** Free-tier Google Colab instance
    * *Note on Cloud Throttling:* Virtualized GPUs throttle power and clocks under sustained matrix-multiply load. In this sweep, cuBLAS peaked at **`5,974 GFLOPs`** on the shorter `N=1024` run, then throttled to **`3,307–3,631 GFLOPs`** on `N=2048–8192` (out of the T4's 8.14 TFLOPs theoretical FP32 peak). Because of that run-to-run variance, treat both **absolute GFLOPs** and **% of cuBLAS** together — against a less-throttled `~4.36 TFLOPs` cuBLAS run at `4096³`, `v8.0` achieves `~72%`.

## 🚀 The Optimization Progression (`4096 × 4096`)

| Kernel Version | File | Algorithm Strategy | Median Time (ms) | Throughput (GFLOPs) | Relative to cuBLAS | Status |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **v1.0** | `v1-naive.cu` | Naive Global Memory | `390.61` | `351.85` | `10.3%` | ✅ Verified |
| **v2.0** | `v2-tiled.cu` | Shared Memory Tiling (`16×16`) | `244.75` | `561.54` | `16.5%` | ✅ Verified |
| **v3.0** | `v3-coarsening.cu` | 1D Thread Coarsening (`1×4`) | `126.72` | `1,084.59` | `31.8%` | ✅ Verified |
| **v4.0** | `v4-coarsening_2D.cu` | 2D Thread Coarsening (`2×2`) | `93.74` | `1,466.21` | `43.0%` | ✅ Verified |
| **v5.0** | `v5-warpTiled.cu` | Warp Tiled (`64×64×32`, `4×4`/thread) | `76.42` | `1,798.49` | `52.8%` | ✅ Verified |
| **v6.0** | `v6-vectorizedLoads.cu` | Vectorized Loads (`float4` / `LDG.E.128`) | `64.62` | `2,126.79` | `62.4%` | ✅ Verified |
| **v7.0** | `v7-largeTile.cu` | Large Tile (`128×128×16`, `8×8`/thread) | `67.67` | `2,031.15` | `59.6%` | ✅ Verified |
| **v8.0** | `v8-transposedA.cu` | Large Tile + Transposed `A` in Shared Mem | **`43.95`** | **`3,126.99`** | **`91.7%`** | ✅ Verified |
| **Ref** | `cuBLAS_Ref.cu` | **NVIDIA cuBLAS** | `40.31` | `3,409.22` | `100.0%` | 🟢 Baseline |

## 🏗️ Architectural Teardown

Here is how the bottlenecks were identified and addressed at each stage:

### v1.0: Naive Global Memory
The baseline implementation. Functionally correct and naturally coalesced, but every multiply-add pays a round trip to Global Memory (VRAM).

### v2.0: Shared Memory Tiling
Introduced the on-chip shared memory scratchpad (`16×16` tiles of `A` and `B`). Blocks cooperatively load each tile once before computing, cutting VRAM traffic dramatically.

### v3.0 & v4.0: 1D & 2D Thread Coarsening
Each thread computes multiple outputs (`1×4` in `v3`, `2×2` in `v4`), reusing loaded elements of `A` and `B` across neighboring outputs. However, `v4`'s `32×32 = 1,024`-thread block hits Turing's max threads-per-SM limit (`1` block/SM), so every `__syncthreads()` stalls the entire SM at once — and its inner-product loop order re-reads `As`/`Bs` inside the `k` loop.

### v5.0: Warp Tiling & 1D Linearized Loading
Decoupled memory loading from math execution. Shrinking the block to `16×16 = 256` threads (`8` warps) allows multiple independent blocks per SM to hide barrier stalls. Loading flattens threads into a 1D bucket brigade (`tid = 0..255`), while compute switches to a 3-level hierarchy (`64×64` block → `16×32` warps → `4×4` register micro-tiles) with an outer-product loop (`k` outside, explicit `reg_A`/`reg_B` arrays).

### v6.0: 128-bit Vectorized Loads (`float4`)
Same tile, same math, same `256` threads — only the global-to-shared load loops changed to `reinterpret_cast<float4*>`, replacing four 32-bit `LDG.E.32` instructions with one 128-bit `LDG.E.128` instruction. Load loop iterations drop from `8` → `2` per matrix, cutting global-load instruction overhead by 75%.

### v7.0: Large Block Tile (`128×128×16`, `8×8` Register Tile)
Doubles `BM`/`BN` from `64` → `128` (halving global bytes loaded per output: `512 B → 256 B`, doubling arithmetic intensity vs VRAM from `16 → 32 FLOP/B`) and grows per-thread tiles from `4×4` → `8×8` (halving shared reads per FMA: `0.50 → 0.25`). `BK` is halved from `32` → `16` so shared memory stays at `16 KB`.
* **Why `v7.0` alone is slightly slower than `v6.0` at `4096³`:** `reg_C[8][8] + reg_A[8] + reg_B[8]` uses 80 array registers alone (cutting SM occupancy roughly in half), `BK=16` doubles `__syncthreads()` barriers, `Bs` reads gain a 2-way bank conflict, and `As` reads still suffer a **4-way bank conflict** (stride `8 × 16 = 128 ≡ 0 mod 32`) with non-contiguous `m = 0..7`.

### v8.0: Transposed `A` in Shared Memory (+ `pair = idx / 2` Mapping)
Identical tile, threads, registers, and global memory traffic to `v7.0` — **only the shared-memory orientation of `As` changes**, from row-major `As[row * BK + k]` to transposed `As[k * BM + row]`.
* **Zero bank conflicts on `As` reads:** `lane_row = 0..3` now hit distinct banks (`0, 8, 16, 24` + `m`) across every `k` and every warp — eliminating the 4-way serialization on reads, which happen **`16×` more often** than writes (`32,768` vs `2,048` per thread across `256` phases at `K=4096`).
* **Contiguous `As` reads (`LDS.128`-friendly):** each thread's `m = 0..7` elements now sit side by side in shared memory (with `__align__(16)`), allowing the compiler to merge scalar `LDS` loads into 128-bit `LDS.128` reads.
* **Halved transposed store conflict (`pair = idx / 2`):** remapping threads so pairs share a row across 16 rows × 2 `float4` chunks reduces the unavoidable transposed scatter-store conflict from 4-way down to **2-way** (while each pair still hits one exact 32-byte L2 sector).
* **Result:** `+54.0%` faster than `v7.0` at `4096³` (`67.67 ms → 43.95 ms`, `2,031 → 3,127 GFLOPs`) and `+45.5%` faster at `8192³` (`2,061 → 3,000 GFLOPs`).

## 📈 Scaling Across Matrix Sizes

![SGEMM Performance](sgemm_performance.png)

**Left:** median throughput (GFLOPs) as matrix size grows from `256` to `8192`. **Right:** the same medians normalized against cuBLAS at each size.

| Kernel | `N=256` | `N=512` | `N=1024` | `N=2048` | `N=4096` | `N=8192` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **cuBLAS** | `846` | `3,221` | `5,974` | `3,631` | `3,409` | `3,307` |
| **v8 Transposed A** | `284` (33.5%) | `1,796` (55.7%) | **`3,130`** (52.4%) | **`3,134`** (86.3%) | **`3,127`** (91.7%) | **`3,000`** (90.7%) |
| **v7 Large Tile** | `225` (26.5%) | `1,380` (42.8%) | `1,789` (30.0%) | `1,976` (54.4%) | `2,031` (59.6%) | `2,061` (62.3%) |
| **v6 Vectorized** | **`820`** (96.9%) | `2,198` (68.2%) | `2,356` (39.5%) | `2,120` (58.4%) | `2,127` (62.4%) | `2,064` (62.4%) |
| **v5 Warp Tiled** | `745` (88.1%) | **`2,222`** (69.0%) | `2,419` (40.5%) | `1,968` (54.2%) | `1,798` (52.8%) | `1,793` (54.2%) |
| **v4 Coarsened 2D** | `601` (71.0%) | `1,623` (50.4%) | `1,664` (27.9%) | `1,571` (43.3%) | `1,466` (43.0%) | `1,434` (43.4%) |
| **v3 Coarsened 1D** | `395` (46.7%) | `1,120` (34.8%) | `1,204` (20.2%) | `1,204` (33.2%) | `1,085` (31.8%) | `1,070` (32.4%) |
| **v2 Tiled** | `509` (60.2%) | `861` (26.7%) | `733` (12.3%) | `575` (15.9%) | `562` (16.5%) | `522` (15.8%) |
| **v1 Naive** | `348` (41.2%) | `405` (12.6%) | `454` (7.6%) | `384` (10.6%) | `352` (10.3%) | `354` (10.7%) |

Key takeaways from the full sweep:

- **Small matrices starve `128×128` tiles:** At `N=256`, `v7` and `v8` launch only `2 × 2 = 4` thread blocks on a 40-SM T4 (90% of the GPU sits idle!), so `v6` (`64×64` tile, 16 blocks) crushes them (`820` vs `284` GFLOPs). Same story at `N=512` (only `16` blocks for `v7`/`v8`).
- **Crossover at `N=1024`:** Once `v8` launches `8 × 8 = 64` blocks, all 40 SMs light up and `v8` immediately takes the lead at **`3,130 GFLOPs`** (`+32.8%` over `v6`). Note that cuBLAS hits a huge spike (`5,974 GFLOPs`) here before throttling on larger sizes, which creates the dip in `% of cuBLAS` at `N=1024`.
- **Steady-state dominance (`N=2048–8192`):** `v8` holds **`3.00–3.13 TFLOPs`** flat across a `64×` increase in total FLOPs (`86.3%`, `91.7%`, and `90.7%` of cuBLAS), while `v7` gradually catches up to `v6` (`2,061` vs `2,064 GFLOPs` at `N=8192`) once the larger tile's halved global traffic offsets its bank conflicts.

## 🛠️ Build & Execute

Compile the full benchmark suite with `nvcc` and link cuBLAS (tested with CUDA 12 & CUDA 13; `cuBLAS_Ref.cu` uses `cudaDeviceGetAttribute` for CUDA 13 compatibility):

```bash
nvcc benchmark.cu \
     src/utils.cpp \
     src/kernels/*.cu \
     -Iinclude \
     -lcublas \
     -O3 \
     -arch=sm_75 \
     --use_fast_math \
     -lineinfo \
     -o sgemm_benchmark
```

* **Running on another GPU?** Swap `-arch=sm_75` for your GPU's compute capability (e.g., `-arch=sm_89` for RTX 4060 / Ada Lovelace).
* **Tile-multiple note:** `v7` and `v8` omit per-load bounds checks for speed, so their host wrappers automatically skip dimensions that aren't exact multiples of `BM=128`, `BN=128`, and `BK=16`.

## 🔭 Future Development

The `v8.0` kernel hits `~3.13 TFLOPs` in pure scalar FP32 CUDA C++. Clear next optimizations remain:

- **Fix `Bs`'s Remaining 2-Way Read Bank Conflict** — In `v7` and `v8`, `lane_col * 8` wraps modulo 32 to `{0, 8, 16, 24}` twice. Remapping the per-lane `B` read stride removes the last shared-memory read conflict in the inner loop.
- **Double Buffering (Software Pipelining)** — Allocate `As[2][...]` and `Bs[2][...]` (`32 KB` total, still within Turing's 48 KB default) so global fetches for tile `ph + 1` overlap with computing tile `ph`. On Ampere/Ada (`sm_80+`, e.g., RTX 4060), hardware `cp.async` can bypass registers altogether.
- **Tile Size Autotuning & `BK=32` Sweep** — As the `N=256–8192` plot shows, `64×64` wins on small matrices while `128×128` dominates large ones. Dispatching tile sizes per problem shape (and testing `BK=32` to halve barriers) would match cuBLAS's heuristic selection.
- **Bounds Checking / Tail Handling** — Add predicated or padded loads so `v7`/`v8` handle arbitrary (non-multiple-of-128) matrix dimensions.
- **WMMA / Tensor Core Path (FP16 → FP32)** — A separate mixed-precision path using `nvcuda::wmma` intrinsics to unlock Tensor Core throughput well beyond the scalar FP32 ceiling.
- **Profiling Pass (`ncu` / `-Xptxas -v` / `cuobjdump -sass`)** — Measure exact register counts per thread, verify `LDG.E.128` / `LDS.128` / `STS.128` emission, and inspect real warp stall histograms.
