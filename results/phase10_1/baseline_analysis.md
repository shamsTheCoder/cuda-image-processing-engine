# Phase 10.1: CUDA Profiling and Performance Baseline Analysis

## 1. Environment Details

### GPU Hardware (`nvidia-smi`)
- **Model**: NVIDIA Tesla T4
- **Compute Capability**: 7.5 (`sm_75`, Turing architecture)
- **Streaming Multiprocessors (SMs)**: 40 (20 TPCs)
- **Global Memory**: 15,360 MiB GDDR6
- **Max Boost SM Clock / Memory Clock**: 1,590 MHz / 5,001 MHz (585 MHz locked SM clock during Nsight Compute profiling)
- **Host Interface**: PCIe Gen3 x16

### Software Environment & Host CPU
- **Operating System**: Ubuntu 24.04.4 LTS (x86_64)
- **Host CPU**: Intel Xeon @ 2.00 GHz (2 vCPUs / 1 core with 2 threads, 32 KiB L1d, 1 MiB L2, 38.5 MiB L3)
- **NVIDIA Driver**: 580.82.07
- **CUDA Toolkit (`nvcc`)**: 13.0.88 (host compiler GNU GCC 13.3.0)
- **CMake / OpenCV**: CMake 3.31.10 / OpenCV 4.6.0 (`opencv_core`, `opencv_imgcodecs`)
- **Profiling Tools Available**:
  - `nvidia-smi` (Driver 580.82.07)
  - NVIDIA Nsight Systems (`/usr/local/bin/nsys`, version `2025.3.1.0`)
  - NVIDIA Nsight Compute (`/usr/local/cuda/bin/ncu`, version `2025.3.1.0`)

## 2. Measurement Methodology

All timing benchmarks were collected using `./build/app/benchmark_runner` with identical parameters across resolutions:

- **Inputs**: Deterministic 3-channel BGR `ImageBuffer` (`channels = 3`) at `640x480`, `1280x720`, `1920x1080`, and `3840x2160`.
- **Iterations**: 3 untimed warmup iterations (`--warmup 3`) followed by 10 measured iterations (`--iterations 10`).
- **Kernel configurations**:
  - `grayscale`: ITU-R BT.601 luminance (`3-ch BGR -> 1-ch grayscale`)
  - `brightness-contrast`: `contrast = 1.2`, `brightness = 15.0` (`3-ch BGR -> 3-ch BGR`)
  - `gaussian-blur`: `kernel_size = 5`, `sigma = 1.0` (`3-ch BGR -> 3-ch BGR`)
  - `sharpen`: unsharp mask `amount = 1.0`, `kernel_size = 5`, `sigma = 1.0` (`3-ch BGR -> 3-ch BGR`)
  - `sobel`: 3x3 gradient magnitude (`3-ch BGR -> 1-ch edge map`)
- **Metric definitions**:
  - **CPU / CUDA End-to-End Median**: Host `std::chrono::steady_clock` around `engine::process_image()`.
  - **H2D / Kernel / D2H**: Median CUDA event timings (`GpuTimer`, recorded around `cudaMemcpyHostToDevice`, kernel launch, and `cudaMemcpyDeviceToHost`, each ending with `cudaEventSynchronize`).
  - **CUDA Total**: Host `steady_clock` inside `src/cuda/cuda_ops.cu` covering `DeviceBuffer::allocate` (`cudaMalloc`), H2D, kernel, D2H, `DeviceBuffer::free` (`cudaFree`), and `GpuTimer` synchronization/cleanup. Note: does not include `query_cuda_devices` or output `ImageBuffer::create`, which are included in CUDA End-to-End.
  - **End-to-End Speedup**: `CPU End-to-End Median / CUDA End-to-End Median`.
  - **Kernel % of CUDA Total**: `100.0 * Kernel Median / CUDA Total Median`.
- **Profiler collection at `1920x1080`**:
  - **Nsight Systems (`nsys`)**: Collected across full `benchmark_runner` runs (`--warmup 3 --iterations 10`, 13 total GPU invocations) plus 1 cold-start `imgproc_cli` invocation.
  - **Nsight Compute (`ncu --set detailed`)**: Collected on single-invocation `imgproc_cli` runs at `1920x1080` (`(120, 68, 1)` grid x `(16, 16, 1)` block = 8,160 blocks, 256 threads/block, 2,088,960 threads, 51 waves/SM). Note: `ncu` locks SM clocks to 585 MHz during counter replay.

## 3. Baseline Benchmark Tables (Tesla T4)

### 3.1 Grayscale (`channels=3 -> 1`, BT.601)

| Resolution | CPU E2E Median (ms) | CUDA E2E Median (ms) | H2D (ms) | Kernel (ms) | D2H (ms) | CUDA Total (ms) | E2E Speedup | Kernel % of CUDA Total |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640x480 | 9.7121 | 0.6503 | 0.2581 | 0.0209 | 0.1031 | 0.5898 | 14.93x | 3.54% |
| 1280x720 | 28.5760 | 1.3808 | 0.5872 | 0.0350 | 0.2717 | 1.2456 | 20.69x | 2.81% |
| 1920x1080 | 63.7989 | 2.5964 | 1.2712 | 0.1044 | 0.5385 | 2.3006 | 24.57x | 4.54% |
| 3840x2160 | 331.6913 | 9.7609 | 5.3700 | 0.3886 | 1.9575 | 8.5845 | 33.98x | 4.53% |

### 3.2 Brightness and Contrast (`channels=3 -> 3`, `brightness=15.0`, `contrast=1.2`)

| Resolution | CPU E2E Median (ms) | CUDA E2E Median (ms) | H2D (ms) | Kernel (ms) | D2H (ms) | CUDA Total (ms) | E2E Speedup | Kernel % of CUDA Total |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640x480 | 23.1951 | 0.9202 | 0.2662 | 0.0349 | 0.2726 | 0.7806 | 25.21x | 4.48% |
| 1280x720 | 70.4880 | 2.1454 | 0.5896 | 0.0822 | 0.6269 | 1.7534 | 32.86x | 4.69% |
| 1920x1080 | 161.1465 | 4.2251 | 1.3046 | 0.1743 | 1.2782 | 3.3434 | 38.14x | 5.21% |
| 3840x2160 | 653.8942 | 16.2996 | 5.4162 | 0.6765 | 5.0970 | 12.6592 | 40.12x | 5.34% |

### 3.3 Gaussian Blur (`channels=3 -> 3`, `kernel_size=5`, `sigma=1.0`)

| Resolution | CPU E2E Median (ms) | CUDA E2E Median (ms) | H2D (ms) | Kernel (ms) | D2H (ms) | CUDA Total (ms) | E2E Speedup | Kernel % of CUDA Total |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640x480 | 258.3775 | 1.1875 | 0.2835 | 0.2892 | 0.2650 | 1.0370 | 217.59x | 27.89% |
| 1280x720 | 814.3349 | 3.4000 | 0.6152 | 1.0666 | 0.6599 | 2.9938 | 239.51x | 35.63% |
| 1920x1080 | 1850.2886 | 6.7634 | 1.3254 | 2.4274 | 1.3401 | 5.8777 | 273.57x | 41.30% |
| 3840x2160 | 7805.5507 | 24.9968 | 5.4600 | 9.4436 | 4.9572 | 21.4931 | 312.26x | 43.94% |

### 3.4 Sharpen (`channels=3 -> 3`, `amount=1.0`, `kernel_size=5`, `sigma=1.0`)

| Resolution | CPU E2E Median (ms) | CUDA E2E Median (ms) | H2D (ms) | Kernel (ms) | D2H (ms) | CUDA Total (ms) | E2E Speedup | Kernel % of CUDA Total |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640x480 | 264.3792 | 1.1774 | 0.2682 | 0.2938 | 0.2613 | 1.0388 | 224.55x | 28.29% |
| 1280x720 | 811.6488 | 3.5212 | 0.6182 | 1.0832 | 0.7152 | 3.0955 | 230.50x | 34.99% |
| 1920x1080 | 1903.9549 | 7.1367 | 1.3745 | 2.4676 | 1.5024 | 6.2001 | 266.78x | 39.80% |
| 3840x2160 | 7919.3416 | 25.4656 | 5.4105 | 9.5906 | 5.6052 | 21.8480 | 310.98x | 43.90% |

### 3.5 Sobel Edge Detection (`channels=3 -> 1`, fixed 3x3)

| Resolution | CPU E2E Median (ms) | CUDA E2E Median (ms) | H2D (ms) | Kernel (ms) | D2H (ms) | CUDA Total (ms) | E2E Speedup | Kernel % of CUDA Total |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640x480 | 91.7760 | 0.6840 | 0.2616 | 0.0731 | 0.1032 | 0.6302 | 134.18x | 11.60% |
| 1280x720 | 378.9656 | 1.8646 | 0.6770 | 0.1841 | 0.3077 | 1.6918 | 203.25x | 10.88% |
| 1920x1080 | 612.7768 | 2.8948 | 1.2886 | 0.4063 | 0.5157 | 2.5835 | 211.68x | 15.73% |
| 3840x2160 | 2436.3286 | 10.6254 | 5.1929 | 1.5012 | 1.8933 | 9.3930 | 229.29x | 15.98% |

## 4. Nsight Systems (`nsys`) Findings at `1920x1080`

Summary across 13 iterations (`warmup=3`, `measured=10`) at `1920x1080` (`6.221 MB` H2D input; `2.074 MB` D2H for 1-ch ops, `6.221 MB` D2H for 3-ch ops):

| Operation | Cold Init `cudaEventCreate` max (ms) | Steady `cudaMalloc` med (us) | Steady `cudaFree` med (us) | `cudaMemcpy` total over 13 runs (ms) | `nsys` GPU Kernel med (us) | GPU H2D med (ms) | GPU D2H med (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `grayscale` | 190.31 | 84.4 (x2) | 117.9 (x2) | 23.17 | 86.2 | 1.111 | 0.163 |
| `brightness-contrast` | 197.03 | 92.1 (x2) | 224.0 (x2) | 35.74 | 155.1 | 1.130 | 1.078 |
| `gaussian-blur` | 186.08 | 70.9 (x3) | 123.7 (x3) | 35.18 | 2298.5 | 0.531* | 0.980 |
| `sharpen` | 184.69 | 72.0 (x3) | 127.0 (x3) | 35.64 | 1807.1 | 0.536* | 1.026 |
| `sobel` | 214.97 | 120.1 (x2) | 132.6 (x2) | 27.23 | 292.5 | 1.180 | 1.644 / 10 = 0.164 |

*\*In `gaussian-blur` and `sharpen`, `nsys` aggregates 26 H2D copies (13 image transfers of 6.221 MB + 13 tiny weight transfers of 100 bytes), bringing the combined H2D median to ~0.53 ms while the 6.221 MB image transfers themselves take ~1.1-1.3 ms.*

**Key `nsys` observations:**
1. **Cold-start initialization**: The very first `cudaEventCreate` call absorbs 184.7 to 215.0 ms (71% to 86% of total process CUDA API time) due to lazy context setup. Warmup iterations eliminate this from steady-state benchmarks.
2. **Per-call allocation and free overhead**: Every invocation calls `cudaMalloc` and `cudaFree` 2 to 3 times (`~195 to 315 us` total host API overhead per image). At `640x480`, that allocation overhead exceeds the `grayscale`, `brightness-contrast`, and `sobel` kernel runtimes combined.
3. **PCIe pageable transfer dominance**: `6.221 MB` H2D transfers take `~1.11 to 1.18 ms` (~5.3 to 5.6 GB/s effective), and `6.221 MB` D2H transfers take `~1.0 to 1.08 ms` (~5.8 to 6.2 GB/s), well below PCIe Gen3 x16 peak (~12 to 13 GB/s with pinned memory).
4. **Synchronous barrier design**: `cudaEventSynchronize` is called 3 times per image inside `GpuTimer::elapsed_ms`, serializing H2D, kernel, and D2H and adding ~70 to 80 us of wait/sync overhead on fast kernels.

## 5. Nsight Compute (`ncu`) Hardware Kernel Findings at `1920x1080`

Collected with `ncu --set detailed` at locked base SM clock (585 MHz):

| Kernel | `ncu` Duration | SM Throughput | Mem Throughput | DRAM Throughput | L1/TEX Throughput | L1 Hit Rate | L2 Hit Rate | Regs / Thread | Achieved Occupancy | Excessive Sectors (Uncoalesced) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `grayscale_bgr_baseline_kernel` | 97.34 us | 51.93% | 50.61% | 50.61% (157.34 GB/s) | 63.63% | 57.46% | 49.81% | 16 | 79.04% | 71% (648,000 / 907,200) |
| `brightness_contrast_baseline_kernel` | 165.41 us | 65.15% | 50.06% | 50.06% (158.22 GB/s) | 74.00% | 65.30% | 69.30% | 16 | 81.52% | 75% (1,166,400 / 1,555,200) |
| `gaussian_blur_baseline_kernel` | 2.42 ms | 59.61% | 59.61% | 4.34% (13.87 GB/s) | **98.13%** | 98.38% | 98.46% | 61 | 95.57% | 74% (18,969,168 / 25,643,568) |
| `sharpen_baseline_kernel` | 2.45 ms | 59.41% | 59.41% | 4.27% (13.64 GB/s) | **98.26%** | 98.36% | 98.45% | 61 | 95.63% | 74% (19,552,368 / 26,421,168) |
| `sobel_baseline_kernel` | 395.36 us | 49.01% | 49.01% | 15.28% (48.91 GB/s) | **97.94%** | 92.55% | 63.66% | 48 | 81.67% | 78% (5,872,332 / 7,492,332) |

*(All five kernels executed 2,088,960 threads across 8,160 blocks of 256 threads with 100% theoretical occupancy, 0 bytes static/dynamic shared memory, and 100% branch efficiency / 0 divergent branches.)*

## 6. Bottleneck Analysis per Operation

1. **Grayscale**:
   - **System-level bottleneck**: Dominated by PCIe H2D/D2H transfers and per-call `cudaMalloc`/`cudaFree` (kernel is only 2.81% to 4.54% of CUDA total time).
   - **Kernel-level bottleneck**: `ncu` reports balanced ~51% SM / ~50.6% DRAM utilization with **71% uncoalesced global memory sectors** (strided 3-byte BGR loads per thread).

2. **Brightness and Contrast**:
   - **System-level bottleneck**: Dominated by bidirectional PCIe transfers (`H2D + D2H` = 77% to 80% of CUDA total at 1080p/4K) and `cudaMalloc`/`cudaFree`; kernel share is only 4.48% to 5.34%.
   - **Kernel-level bottleneck**: `ncu` reports **75% excessive sectors** from interleaved 3-byte BGR loads/stores and higher ALU pipeline utilization (60.9%) due to 3 separate float+`lroundf` evaluations per thread. Note that 3-channel brightness/contrast is embarrassingly byte-parallel and could be processed as coalesced 1D bytes (or vectorized 128-bit loads) without per-pixel `x, y` stride.

3. **Gaussian Blur (5x5)**:
   - **System-level bottleneck**: At 640x480 transfers + allocation exceed kernel time (kernel share 27.89%), whereas at 1920x1080 and 3840x2160 the kernel rises to **41.30% and 43.94%** of CUDA total time.
   - **Kernel-level bottleneck**: `ncu` proves this kernel is **L1/TEX cache bound (98.13% L1/TEX throughput, 98.38% L1 hit rate, only 4.34% DRAM bandwidth)** rather than DRAM-bandwidth bound. Every thread executes 25 inner-loop 2D taps from global memory with **74% uncoalesced sectors** and holds 61 registers/thread.

4. **Sharpen (5x5 Unsharp Mask)**:
   - **System-level bottleneck**: Mirrors Gaussian Blur: kernel share scales from 28.29% (640x480) to **43.90% (3840x2160)**.
   - **Kernel-level bottleneck**: `ncu` shows **98.26% L1/TEX cache saturation**, 4.27% DRAM throughput, 61 registers/thread, and **74% excessive sectors** due to non-separable 5x5 global-memory neighbor loops.

5. **Sobel Edge Detection (3x3)**:
   - **System-level bottleneck**: H2D transfer (`5.19 ms` at 4K) and allocation/D2H account for ~84% of CUDA total time; kernel share is 10.88% to 15.98%.
   - **Kernel-level bottleneck**: `ncu` reveals **97.94% L1/TEX cache throughput** and **78% excessive sectors** because each thread reads all 8 surrounding 3-byte BGR pixels directly from global memory and redundantly computes BT.601 luminance 8 times per output pixel instead of caching a 1-channel shared-memory tile.

## 7. Scaling Across Resolutions (640x480 to 3840x2160)

- Pixel count increases **27.0x** from `640x480` (307,200 pixels) to `3840x2160` (8,294,400 pixels).
- **CPU scaling**: Scales nearly linearly (~27x to 34x) with pixel count because execution is single-threaded (`9.71 ms -> 331.69 ms` on grayscale; `258.38 ms -> 7805.55 ms` on 5x5 Gaussian blur).
- **CUDA end-to-end scaling**: Scales slower than 27x (`0.65 ms -> 9.76 ms` = 15.0x on grayscale; `1.19 ms -> 25.00 ms` = 21.1x on Gaussian blur) because fixed host/driver overhead (`cudaMalloc`, `cudaFree`, `cudaLaunchKernel`, `cudaEventCreate`/`Destroy`, `query_cuda_devices`) amortizes as resolution grows. Consequently, End-to-End Speedup rises monotonically with resolution across all five operations (for example, Sobel climbs from `134.18x` at 640x480 to `229.29x` at 3840x2160).
- **Kernel share growth**: On 2D neighborhood kernels (`gaussian-blur`, `sharpen`), kernel share grows sharply from ~28% (480p) to ~44% (4K), making both transfer optimization and kernel optimization worthwhile.

## 8. Limitations and Hypotheses Requiring Further Profiling

- **Verified by hardware counters (`ncu --set detailed`)**: L1/TEX saturation (`~98%`) on `gaussian-blur`, `sharpen`, and `sobel`; uncoalesced global memory sectors (`71% to 78%`) across all 5 kernels; low DRAM usage (`~4.3%`) on 5x5 convolution kernels vs ~50% DRAM usage on element-wise kernels.
- **Confirmed by `nsys`**: 185 to 215 ms cold-start context initialization, `cudaMalloc`/`cudaFree` per call, synchronous `cudaEventSynchronize` barriers, and ~5.3 to 6.2 GB/s pageable PCIe transfer rates.
- **Hypotheses not yet directly measured with hardware counters**:
  - Exact per-category warp stall distribution (`stall_long_scoreboard`, `stall_short_scoreboard`, `stall_math_pipe_throttle`, `stall_wait`) requires running `ncu --set full` (`Scheduler Statistics` and `Warp State Statistics`).
  - Exact achievable H2D/D2H bandwidth with pinned host buffers and overlap efficiency with multi-stream pipelining will be measured experimentally in Phase 10.2.
- **CPU baseline caveat**: Host CPU measurements run single-threaded scalar C++ on a 2-vCPU Colab Xeon VM, so CPU vs. GPU speedups reflect unthreaded CPU execution rather than a multi-threaded AVX2/OpenMP CPU baseline.

## 9. Recommended Optimization Roadmap for Phase 10.2

Ordered by expected system-wide impact supported by Phase 10.1 measurements:

1. **Eliminate per-call `cudaMalloc`/`cudaFree` and pageable copies (`cuda-opt` device buffer reuse + pinned host staging + async streams)**: Directly targets the 56% to 97% of CUDA total wall-clock time currently spent in PCIe transfers, allocations, and synchronous event barriers across *all five* operations.
2. **Separable 2-pass + shared-memory Gaussian Blur and Sharpen**: Replaces 25 global-memory L1/TEX-bound taps/pixel (`98.1%` L1/TEX utilization, `74%` excessive sectors) with two 5-tap 1D passes (10 total taps/pixel) using shared memory tiles and constant memory weights.
3. **Shared-memory tiled Sobel (with grayscale pre-conversion or tiled luminance load)**: Eliminates 8x redundant per-pixel BT.601 conversion and `97.9%` L1/TEX saturation (`78%` excessive sectors).
4. **Coalesced / vectorized memory access for Grayscale and Brightness/Contrast**: Eliminates `71% to 75%` excessive uncoalesced sectors via aligned 32-bit/128-bit loads (`uchar4`/`uint4`) or byte-linear indexing for channel-independent brightness/contrast.
5. **Re-profile every `cuda-opt` kernel with `ncu --set full` and `nsys`** to verify reduced excessive sectors, lower L1/TEX pressure, and improved end-to-end throughput against the Phase 10.1 baseline.
