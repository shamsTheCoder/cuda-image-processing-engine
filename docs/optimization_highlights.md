# CUDA Optimization Highlights

This document summarizes the GPU systems engineering optimizations implemented across Phases 10 and 11, pairing each design choice with its bottleneck diagnosis, tradeoff, and honest verification status.

> **Verification Scope Note**: All 12 operations across Phases 10 and 11 are **GPU Verified on NVIDIA Tesla T4 (`sm_75`)**. Phases 10.1–10.3.4 (`ExecutionContext`, `grayscale`, `brightness-contrast`, `gaussian-blur`, `sobel`, `sharpen`) include Colab Tesla T4 benchmarks and locked-clock Nsight Compute (`ncu`) / Nsight Systems (`nsys`) traces (`results/phase10_*/`). Phases 10.4 and 11.1–11.7 (`cuda-pipeline`, `reduction`, `matmul`, `scan`, `histogram`, `convolution`, `resize`) are verified on Kaggle NVIDIA Tesla T4 (`sm_75`, CUDA `13.0.88`, `147/147` tests passed, `38/38` CLI parity checks passed, and focused benchmark CSVs under `results/kaggle_verification/benchmarks/`). Compare benchmarks strictly within the same recorded dataset/CSV.

---

## 1. Reusable CUDA Memory & Bounded Pinned Host Staging (`ExecutionContext`)
**Status**: **GPU Verified (NVIDIA Tesla T4, `sm_75`)** | [cuda_memory_management.md](cuda_memory_management.md) | [execution_context.hpp](../include/engine/execution_context.hpp)

- **Problem**: `cuda-baseline` executed per-call `cudaMalloc`/`cudaFree`, per-call stream/event setup (`184.7–215.0 ms` cold-start `cudaEventCreate` latency in `nsys`), and synchronous pageable transfers, saturating wall-clock runtime (`~82–96%` of element-wise E2E latency).
- **Approach**: `ExecutionContext` owns reusable `DeviceBuffer` instances (`d_input`, `d_output`, `d_intermediate`, `d_weights`), bounded `PinnedBuffer` host staging (`64 MiB` per buffer cap with transparent fallback to pageable memory and `--no-pinned` support), one persistent non-blocking `CudaStream`, and reusable `GpuTimer` `cudaEvent_t` pairs. High-water-mark `ensure_capacity()` grows buffers only when needed and reuses them across frames.
- **Tradeoff**: `PinnedBuffer` eliminates PCIe page-locking bounces on transfer (`1080p` grayscale H2D drops from `1.32 ms` to `0.52 ms`), but introduces host-side `std::memcpy` staging between caller `ImageBuffer` and pinned memory. At `3840x2160` (`24.88 MB` BGR input), host `memcpy` narrows end-to-end DMA savings on memory-bound ops unless callers reuse persistent buffers.
- **Measured Improvement (Tesla T4)**:
  - `13`-iteration allocation churn dropped from `26` device allocations to `2` (`39 -> 3` for intermediate-buffer passes).
  - `1920x1080` `grayscale` E2E dropped **`2.57 ms -> 1.52 ms`** (`1.70x`); `brightness-contrast` dropped **`4.24 ms -> 2.37 ms`** (`1.79x`).

---

## 2. Separable 2D Gaussian Blur (`cuda-sep`)
**Status**: **GPU Verified (NVIDIA Tesla T4, `sm_75`)** | [separable_gaussian_blur.md](separable_gaussian_blur.md) | [gaussian_blur_separable.cu](../src/cuda/kernels/gaussian_blur_separable.cu)

- **Problem**: Full 2D global convolution (`cuda-baseline` / `cuda-opt`) evaluates $K^2$ taps per pixel (`9`, `25`, `49` global reads/FMAs for $3\times 3$, $5\times 5$, $7\times 7$), hitting `~98.1%` L1/TEX cache throughput and high `lg_throttle` stalls (`71%–75%` excessive sectors at 585 MHz `ncu`).
- **Approach**: Decomposes isotropic 2D Gaussian convolution into Horizontal (`uint8_t -> float d_intermediate`) + Vertical (`float d_intermediate -> uint8_t` with single `lroundf`) passes in `32x8` full-warp row blocks on one CUDA stream (`O(K^2) -> O(2K)` taps), excluding BGRA alpha from `d_intermediate` and copying it bit-exact from `d_input`.
- **Tradeoff**: Adds `width * height * active_channels * sizeof(float)` (`24.88 MB` at 1080p BGR) intermediate DRAM read+write traffic to avoid double 8-bit quantization. For small `3x3` (`9 -> 6` taps), DRAM intermediate traffic limits E2E gains; at `5x5` and `7x7`, arithmetic & sector reductions dominate cleanly.
- **Measured Improvement (Tesla T4, `1920x1080` BGR)**:
  - `k=5`: Kernel **`2.42 ms -> 0.91 ms`** (`2.65x` vs `cuda-opt`), E2E **`4.93 ms -> 3.24 ms`**.
  - `k=7`: Kernel **`4.63 ms -> 1.34 ms`** (`3.45x` vs `cuda-opt`), E2E **`7.00 ms -> 3.68 ms`** (global load sectors dropped `49.26M -> 22.47M`; `lg_throttle` dropped `8.34x`).

---

## 3. Shared-Memory Tiled Separable Gaussian (`cuda-shared`)
**Status**: **GPU Verified (NVIDIA Tesla T4, `sm_75`)** | [shared_memory_gaussian_blur.md](shared_memory_gaussian_blur.md) | [gaussian_blur_shared.cu](../src/cuda/kernels/gaussian_blur_shared.cu)

- **Problem**: `cuda-sep` still reads each `K`-pixel 1D window directly from global memory (`96.3%–98.2%` L1/TEX utilization), issuing redundant overlapping requests across adjacent threads in a warp.
- **Approach**: Loads `(BW + 2r) x BH` (Pass 1) and `BW x (BH + 2r)` (Pass 2) tiles plus apron halos once into on-chip shared memory before an unconditional `__syncthreads()`. Pass 2 uses an interleaved odd-stride layout (`row_stride = BW * AC + 1`, `97` floats for `32x8` BGR) where `gcd(AC, 32) == 1` guarantees bijective bank indexing across all 32 shared-memory banks. `TileConfig::Auto` selects `32x8` (256 threads/block).
- **Tradeoff**: Eliminating Pass-2 planar stride scatter resolved an initial `ncu`-identified defect (`340k` shared store bank conflicts and `66 -> 56` registers/thread, crossing Turing's `64`-register occupancy cliff back to `100%` theoretical occupancy). `16x16` blocks incur warp row-straddling bank conflicts (`1.36M` load conflicts); `32x8` outperforms both `16x16` and `32x16`.
- **Measured Improvement (Tesla T4)**:
  - `1920x1080 k=7`: Kernel **`0.70 ms`** (`6.67x` vs `cuda-opt`'s `4.63 ms`, `1.93x` vs `cuda-sep`), E2E **`3.12 ms`** (`1,057x` over CPU `3,292.8 ms`). Zero vertical shared load/store bank conflicts verified in `ncu`.
  - `3840x2160 k=7`: Kernel **`1.88 ms`** vs `cuda-baseline`'s **`18.07 ms`** (`9.63x` kernel speedup; E2E `15.06 ms`, `902x` over CPU).

---

## 4. Shared-Memory Fused-Luminance Sobel (`cuda-sobel-shared`)
**Status**: **GPU Verified (NVIDIA Tesla T4, `sm_75`)** | [shared_memory_sobel.md](shared_memory_sobel.md) | [sobel_shared.cu](../src/cuda/kernels/sobel_shared.cu)

- **Problem**: Naive `sobel_baseline_kernel` (`16x16`) reads all 9 color neighbors from global memory and recomputes BT.601 luminance (`0.299R + 0.587G + 0.114B`) up to `9x` per pixel (`97.9%` L1/TEX utilization, `7.36M` global load sectors at 1080p).
- **Approach**: Cooperatively loads a `(BW + 2) x (BH + 2)` scalar apron tile into odd-stride static shared memory (`kStrideX = 35` for `32x8`, `1,400` bytes/block), converting each BGR/BGRA pixel (`uchar4` vectorized for 4-channel) to scalar luminance **once** before `__syncthreads()`. `32x8` full-warp rows coalesce 1-byte `uint8_t` output writes (`2x` fewer global store sectors than `16x16`).
- **Tradeoff**: One unconditional `__syncthreads()` and `1.40 KB` static shared memory (`0` spills) vs. 9x global & color-conversion arithmetic savings. At small 1080p `kernel_ms` (`0.19 ms`), PCIe H2D/D2H (`0.70 ms`) dominates wall-clock E2E.
- **Measured Improvement (Tesla T4)**:
  - `1920x1080`: Kernel **`0.40 ms -> 0.19 ms`** (`2.08x` vs `cuda-opt`), E2E **`2.40 ms`** (`304x` over CPU). In 585 MHz `ncu`: `0` shared load bank conflicts, DRAM reads cut `16.49 MB -> 8.98 MB`, global load sectors cut `7.36M -> 1.40M`, `lg_throttle` cut `4,084 -> 11`.
  - `3840x2160`: Kernel **`1.50 ms -> 0.74 ms`** (`2.02x` vs `cuda-opt`, `282x` CPU E2E speedup).

---

## 5. Two-Pass Fused Shared-Memory Sharpening (`cuda-sharp-opt`)
**Status**: **GPU Verified (NVIDIA Tesla T4, `sm_75`)** | [optimized_sharpening.md](optimized_sharpening.md) | [sharpen_opt.cu](../src/cuda/kernels/sharpen_opt.cu)

- **Problem**: A naive multi-pass unsharp mask (`blur_H -> blur_V -> full blurred image -> sharpen`) incurs 3 kernel launches and redundant full-frame DRAM write+read traffic (or loses accuracy if rounded to `uint8_t`), while the baseline 2D kernel performs $K^2$ uncoalesced global taps (`98.2%` L1/TEX, `50.8M` sectors at 1080p `k=7`).
- **Approach**: Fuses vertical 1D Gaussian blur with unsharp masking (`clamp(orig + amount * (orig - blurred), 0, 255)`) inside Pass 2 (`sharpen_vertical_fused_shared_kernel`), passing **unrounded `float`** horizontal results through `d_intermediate` in only **2 launches** (`6.27 us` inter-pass gap in `nsys`). Preserves `<= 1` LSB parity and bit-exact BGRA alpha via `uchar4`.
- **Tradeoff**: Reads original pixels once in Pass 1 and once in Pass 2 (`d_input`), trading modest read reuse to completely eliminate the 3rd launch and a separate full-image blurred buffer (`24.88 MB` write+read avoided at 1080p). Runtime-indexed `w_reg[7]` incurs minor L1 local frame traffic (`0` spills), remaining well under Turing's 64-register threshold (`52/56` regs, `>90%` achieved occupancy).
- **Measured Improvement (Tesla T4)**:
  - `1920x1080 k=5`: Kernel **`2.46 ms -> 0.81 ms`** (`3.05x` vs `cuda-opt`), E2E **`2.97 ms`** (`597x` over CPU).
  - `1920x1080 k=7`: Kernel **`4.68 ms -> 1.11 ms`** (`4.21x` vs `cuda-opt`), E2E **`3.25 ms`** (`1,057x` over CPU `3,432.5 ms`).
  - `3840x2160 k=7`: Kernel **`7.95 ms -> 2.45 ms`** (`3.24x` vs `cuda-opt`, `5.64x` vs `cuda-baseline`), E2E **`15.60 ms`** (`864x` over CPU).

---

## 6. Kernel Fusion (`grayscale + brightness-contrast`, `cuda-pipeline`)
**Status**: **GPU Verified (Kaggle NVIDIA Tesla T4, `sm_75`)** | [grayscale_brightness_contrast_fused.cu](../src/cuda/kernels/grayscale_brightness_contrast_fused.cu) | [bench_pipeline_t4.csv](../results/kaggle_verification/benchmarks/bench_pipeline_t4.csv)

- **Problem**: Chaining `Grayscale` followed by `BrightnessContrast` executes two global-memory passes, two kernel launches, and intermediate DRAM traffic for a tiny arithmetic workload.
- **Approach**: `cuda-pipeline` fuses BT.601 luminance conversion (`compute_bt601_luminance_device`) and linear contrast/brightness adjustment (`adjust_channel_device`) in registers inside a single launch, using packed 12-byte (`3 x uint32_t` -> `uchar4`) vectorized loads/stores for aligned BGR and `uchar4` vectorized loads/stores for BGRA while preserving sequential intermediate rounding.
- **Tradeoff**: Eliminates intermediate global round-trips and second-pass H2D/D2H orchestration while maintaining `<= 1` LSB parity (`max_diff=1` across `512x512` BGR/BGRA CLI checks). Requires 12-byte packed indexing with scalar tail handling for remainder/unaligned inputs.
- **Measured Result (Kaggle Tesla T4, 3-ch BGR, `warmup=3`, `iter=10`)**:
  - `640x480`: Kernel **`0.0411 ms -> 0.0224 ms`** (`1.83x` vs `cuda-opt`), E2E **`0.4130 ms -> 0.2469 ms`** (`1.67x` vs `cuda-opt`, `76.1x` vs `cpu` `18.8017 ms`).
  - `1920x1080`: Kernel **`0.1821 ms -> 0.0976 ms`** (`1.87x` vs `cuda-opt`), E2E **`3.9828 ms -> 2.0718 ms`** (`1.92x` vs `cuda-opt`, `62.0x` vs `cpu` `128.4076 ms`).
  - `3840x2160`: Kernel **`0.7074 ms -> 0.3502 ms`** (`2.02x` vs `cuda-opt`), E2E **`15.5449 ms -> 9.8357 ms`** (`1.58x` vs `cuda-opt`, `53.8x` vs `cpu` `529.6271 ms`).

---

## 7. Parallel Reduction (`reduce_array`)
**Status**: **GPU Verified (Kaggle NVIDIA Tesla T4, `sm_75`)** | [cuda_parallel_reduction.md](cuda_parallel_reduction.md) | [reduction.cu](../src/cuda/kernels/reduction.cu) | [bench_reduction_t4.csv](../results/kaggle_verification/benchmarks/bench_reduction_t4.csv)

- **Problem**: Sequential summation is $O(N)$ depth and stalls on `FP32` significand precision at scale; naive block trees still suffer excessive `__syncthreads()` and shared-memory transactions for the final warp.
- **Approach**: `cuda-baseline` performs a sequential-addressing shared-memory tree (`256` threads/block). `cuda-opt` uses `float4` 16-byte vectorized grid-stride register accumulation (with unaligned scalar fallback), `__shfl_down_sync(0xFFFFFFFFu, ...)` warp-shuffle reductions down to warp leaders, minimal shared `warp_sums[8]`, warp-0 final shuffle, and a hierarchical two-stage launch in `ExecutionContext`.
- **Tradeoff**: Trades two small device passes (bounded by `<= 512` blocks in Pass 1) for zero global atomics, high device bandwidth utilization, and bounded parity (`rel=5.61e-08` on `1M` floats). Because output is a single scalar (`4` bytes), PCIe H2D transfer (`5.9140 ms` at `16M` floats) and host pinned staging (`std::memcpy`) dominate single-shot end-to-end runtime on large arrays.
- **Measured Result (Kaggle Tesla T4, FP32 arrays, `warmup=3`, `iter=10`)**:
  - `262,144` floats: Kernel **`0.0421 ms -> 0.0210 ms`** (`2.00x` vs `cuda-baseline`), E2E **`0.6203 ms -> 0.2119 ms`** (`2.93x` vs `cuda-baseline`, `4.22x` vs `cpu` `0.8930 ms`).
  - `1,048,576` floats: Kernel **`0.1037 ms -> 0.0290 ms`** (`3.58x` vs `cuda-baseline`), E2E **`1.5530 ms -> 0.7817 ms`** (`1.99x` vs `cuda-baseline`, `4.44x` vs `cpu` `3.4704 ms`).
  - `16,777,216` floats (`64 MiB`): Kernel **`1.6482 ms -> 0.2519 ms`** (`6.54x` vs `cuda-baseline`), while E2E is `19.5184 ms` vs `cuda-baseline`'s `18.9607 ms` (`cpu` `57.2656 ms`) because copying `64 MiB` into `PinnedBuffer` on host adds staging overhead on top of `5.9140 ms` H2D DMA.

---

## 8. Shared-Memory Tiled Matrix Multiplication (`cuda-matmul-opt`)
**Status**: **GPU Verified (Kaggle NVIDIA Tesla T4, `sm_75`)** | [cuda_matrix_multiplication.md](cuda_matrix_multiplication.md) | [matmul_tiled.cu](../src/cuda/kernels/matmul_tiled.cu) | [bench_matmul_t4.csv](../results/kaggle_verification/benchmarks/bench_matmul_t4.csv)

- **Problem**: `matmul_baseline_kernel` (`16x16`) reloads rows of `A` and columns of `B` $N$ and $M$ times from global memory/L2 (`O(MNK)` global accesses), saturating memory bandwidth rather than FMA pipelines.
- **Approach**: `cuda-matmul-opt` partitions $K$ into `16x16` cooperative tiles (`tile_a[16][16]`, `tile_b[16][16]`) loaded into on-chip shared memory with zero-padding for arbitrary non-multiple rectangular shapes (`M x K` * `K x N`), computing inner dot products from registers/shared memory across `ceil(K / 16)` phases.
- **Tradeoff**: `cuda-matmul-opt` cuts uncached global fetches by up to `16x` (`kTileSize`) using `2 KB` shared memory and `2 * ceil(K/16)` `__syncthreads()` barriers per block (`max_abs_diff=0.0000` on CLI `--verify 256x192x128`); in practice on Tesla T4, L2 caching already satisfies part of baseline's reuse, leaving a `1.52x` kernel speedup at `512x512x512` while `ExecutionContext` reuse drives the `2.65x` E2E gain.
- **Measured Result (Kaggle Tesla T4, FP32 square matrices, `warmup=3`, `iter=10`)**:
  - `128x128x128`: Kernel **`0.0277 ms -> 0.0218 ms`**, E2E **`0.4367 ms -> 0.0833 ms`** (`81.5x` vs `cpu` `6.7904 ms`).
  - `256x256x256`: Kernel **`0.1202 ms -> 0.0847 ms`** (`1.42x`), E2E **`0.8751 ms -> 0.2250 ms`** (`237.0x` vs `cpu` `53.3363 ms`).
  - `512x512x512`: Kernel **`1.1369 ms -> 0.7503 ms`** (`1.52x` vs `cuda-baseline`), E2E **`3.4677 ms -> 1.3077 ms`** (`2.65x` vs `cuda-baseline`, `325.3x` vs `cpu` `425.4142 ms`).

---

## 9. Multi-Level Hierarchical Prefix Sum (`cuda-scan-opt`)
**Status**: **GPU Verified (Kaggle NVIDIA Tesla T4, `sm_75`)** | [cuda_parallel_prefix_sum.md](cuda_parallel_prefix_sum.md) | [scan_opt.cu](../src/cuda/kernels/scan_opt.cu) | [scan_hierarchy.cuh](../src/cuda/include/scan_hierarchy.cuh) | [bench_scan_t4.csv](../results/kaggle_verification/benchmarks/bench_scan_t4.csv)

- **Problem**: Exclusive/inclusive prefix sum has loop-carried dependencies across arbitrary `N` exceeding one thread block, requiring scalable multi-block composition without deadlock-prone inter-block spinlocks, plus `int64` intermediate tracking to catch `INT32` signed overflows safely.
- **Approach**: Both CUDA paths execute `build_scan_hierarchy_plan`: block-local scans -> hierarchical block-total scans -> uniform carry-in offset addition. `cuda-scan-opt` processes `4` `int32` elements per thread (`1024` items per `256`-thread block) using intra-warp `__shfl_up_sync` Hillis-Steele scans and an 8-element `warp_totals` shared array, accumulating in `int64` to match CPU overflow detection (`0` mismatches on CLI `--verify`).
- **Tradeoff**: Multi-kernel hierarchical scan avoids non-portable GPU spinlocks (`decoupled lookback`) and ensures deterministic behavior across arbitrarily large `N` within `ExecutionContext`, at the cost of writing/reading hierarchical block-total arrays (`O(N)` equal-sized input + output transfers dominate E2E).
- **Measured Result (Kaggle Tesla T4, `int32` arrays, `warmup=3`, `iter=10`)**:
  - `65,536`: Kernel `0.0324 ms -> 0.0283 ms`, E2E **`0.7058 ms -> 0.1552 ms`** (`4.55x` vs `cuda-scan-baseline`, `4.44x` vs `cpu` `0.6898 ms`).
  - `1,048,576`: Kernel **`0.2246 ms -> 0.1565 ms`** (`1.44x`), E2E **`6.9555 ms -> 1.7929 ms`** (`3.88x` vs `cuda-scan-baseline`, `6.42x` vs `cpu` `11.5068 ms`).
  - `16,777,216`: Kernel **`3.6005 ms -> 2.3977 ms`** (`1.50x`), E2E **`144.0163 ms -> 40.4437 ms`** (`3.56x` vs `cuda-scan-baseline`, `5.84x` vs `cpu` `236.0765 ms`, with `6.1782 ms` H2D and `5.2638 ms` D2H).

---

## 10. Parallel Histogram & Warp-Privatized Shared Memory (`cuda-histogram-opt` & `cuda-histogram-advanced`)
**Status**: **GPU Verified (Kaggle NVIDIA Tesla T4, `sm_75`)** | [cuda_parallel_histogram.md](cuda_parallel_histogram.md) | [advanced_cuda_histogram.md](advanced_cuda_histogram.md) | [histogram_opt.cu](../src/cuda/kernels/histogram_opt.cu) | [histogram_advanced.cu](../src/cuda/kernels/histogram_advanced.cu) | [bench_histogram_t4.csv](../results/kaggle_verification/benchmarks/bench_histogram_t4.csv)

- **Problem**: Direct global atomics (`cuda-histogram-baseline`) bottleneck severely on uniform/skewed/constant distributions (`100%` single-bin contention). Even single-replica shared-memory (`cuda-histogram-opt`: 1 x `256`-entry `uint64_t` per block) serializes all 8 warps on constant or skewed inputs.
- **Approach**: `cuda-histogram-advanced` allocates `8` warp-private `[8][256]` `uint32_t` shared replicas (`8 KiB/block`, bank-conflict-free `[replica][bin]` indexing) and aggregates matching lanes intra-warp via `__match_any_sync(0xFFFFFFFFu, bin)` + `__popc` + single leader update (`__ffs`), eliminating both cross-warp and intra-warp shared atomic retries on `sm_75+`. Automatic 64-bit fallback path (`<uint64_t, 4>`) activates if per-block counts could ever exceed `UINT32_MAX - 256`, and a compile-time `< 700` `__CUDA_ARCH__` guard enforces Volta+ warp-match support (`0` bin mismatches across all distributions on CLI `--verify`).
- **Tradeoff**: Uses `8 KiB` vs `2 KiB` shared memory per block and requires `sm_70+` (`__match_any_sync`). On `uniform` inputs, single-replica shared memory (`cuda-histogram-opt`) already distributes traffic cleanly across 256 bins (`0.9846 ms` vs `1.2097 ms` kernel at `16M`); on **`skewed` and `constant` distributions**, warp-privatized match aggregation removes shared atomic contention by **`28x–37x`** over `cuda-histogram-opt`.
- **Measured Result (Kaggle Tesla T4, `16,777,216` `uint8` elements, `warmup=3`, `iter=10`)**:
  - `uniform`: `baseline` `11.0735 ms` (`6.5080 ms` kern) -> `opt` `5.0598 ms` (**`0.9846 ms`** kern) | `advanced` **`4.9520 ms`** (`1.2097 ms` kern) (`cpu` `129.0577 ms`).
  - `skewed`: `baseline` `28.5502 ms` (`24.0100 ms` kern) -> `opt` `14.4115 ms` (`9.3473 ms` kern) -> `advanced` **`4.2318 ms`** (**`0.2762 ms`** kern, **`33.8x`** kernel vs `opt`, **`86.9x`** kernel vs `baseline`, **`30.8x`** E2E vs `cpu` `130.3715 ms`).
  - `constant`: `baseline` `24.8757 ms` (`20.5568 ms` kern) -> `opt` `15.2044 ms` (`9.7553 ms` kern) -> `advanced` **`5.4845 ms`** (**`0.2658 ms`** kern, **`36.7x`** kernel vs `opt`, **`77.3x`** kernel vs `baseline`, **`23.7x`** E2E vs `cpu` `129.9819 ms`).

---

## 11. General 2D Convolution & Separable Bicubic Image Resizing (Phases 11.6 & 11.7)

### General 2D Convolution (`cuda-convolution-baseline` & `cuda-convolution-shared`)
**Status**: **GPU Verified (Kaggle NVIDIA Tesla T4, `sm_75`)** | [general_cuda_convolution.md](general_cuda_convolution.md) | [convolution_shared.cu](../src/cuda/kernels/convolution_shared.cu) | [bench_convolution_t4.csv](../results/kaggle_verification/benchmarks/bench_convolution_t4.csv)

- **Approach & Tradeoffs**: Supports arbitrary odd `K_w x K_h` floating-point kernels, custom anchors, `ClampToEdge`/`Zero`/`Reflect` borders, optional BGRA alpha preservation, and reusable `ExecutionContext` device weight uploads. Unlike specialized separable Gaussian blur, non-separable 2D kernels still execute `K_w * K_h` FMAs per pixel inside static per-block shared memory bounded under Turing's `48 KiB` default cap (`69x69` 1-ch, `41x41` 3-ch, `35x35` 4-ch).
- **Measured Result (Kaggle Tesla T4, `clamp` border, 3-ch BGR, `warmup=3`, `iter=10`)**:
  - `1920x1080, 5x5`: `cuda-convolution-baseline` `5.8689 ms` E2E (`1.2227 ms` kern) -> `cuda-convolution-shared` **`3.9892 ms`** E2E (**`1.1674 ms`** kern, `485x` E2E vs `cpu` `1,935.1950 ms`).
  - `1920x1080, 7x7`: `cuda-convolution-baseline` `7.1651 ms` E2E (`2.2980 ms` kern) -> `cuda-convolution-shared` **`5.6537 ms`** E2E (**`2.1259 ms`** kern, `623.8x` E2E vs `cpu` `3,526.7776 ms`; `ExecutionContext` halved H2D/D2H from `1.47/1.44 ms` to `0.73/0.72 ms`).

### Image Resizing (`cuda-resize-baseline` & `cuda-resize-opt`)
**Status**: **GPU Verified (Kaggle NVIDIA Tesla T4, `sm_75`)** | [cuda_image_resizing.md](cuda_image_resizing.md) | [resize_opt.cu](../src/cuda/kernels/resize_opt.cu) | [bench_resize_t4.csv](../results/kaggle_verification/benchmarks/bench_resize_t4.csv)

- **Approach & Tradeoffs**: Half-pixel coordinate mapping for Nearest, Bilinear, and Catmull-Rom (`a = -0.5`) Bicubic interpolation across `1/3/4` channels with optional nearest-neighbor BGRA alpha (`--preserve-alpha`). `cuda-resize-opt` factors `4x4` Bicubic (`16` taps/pixel) into two separable `O(4 + 4)` passes through unrounded `float d_intermediate`, matching CPU within `<= 1` LSB (`0` alpha mismatches).
- **Measured Result (Kaggle Tesla T4, `1920x1080` 3-ch BGR source, `warmup=3`, `iter=10`)**:
  - Downscale `1920x1080 -> 1280x720` (`bicubic`): Kernel **`0.3537 ms -> 0.2908 ms`** (`0.1747 ms` H + `0.1164 ms` V), E2E **`3.3350 ms -> 1.9715 ms`** (`210.6x` vs `cpu` `415.2887 ms`).
  - Upscale `1920x1080 -> 2560x1440` (`bicubic`): Kernel **`1.2202 ms -> 0.7096 ms`** (`1.72x` vs `cuda-resize-baseline`; `0.2653 ms` H + `0.4449 ms` V), E2E **`7.7459 ms -> 5.3162 ms`** (`1.46x` vs `cuda-resize-baseline`, `309.2x` vs `cpu` `1,643.6164 ms`).
