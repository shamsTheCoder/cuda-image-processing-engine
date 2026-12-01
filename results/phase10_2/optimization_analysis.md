# Phase 10.2: CUDA Memory Management Optimization Report

## 1. Overview and Scope

Phase 10.2 implements the `cuda-opt` backend using caller-owned reusable GPU buffers (`DeviceBuffer::ensure_capacity`), bounded pinned host staging (`PinnedBuffer`, capped at 64 MiB per buffer), an explicit RAII CUDA stream (`CudaStream`), and persistent CUDA timing events inside `engine::ExecutionContext`. Existing `cuda-baseline` paths, CPU implementations, and all five CUDA kernel algorithms remain unchanged.

## 2. Verification Summary

- **Local Apple M1 (`ENABLE_CUDA=OFF`)**: Built cleanly; 68 tests total, 40 passed, 0 failed, 28 CUDA tests skipped cleanly.
- **Remote NVIDIA Tesla T4 (`ENABLE_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=75`, Driver `580.82.07`, CUDA `13.0.88`)**:
  - `ctest --test-dir build --output-on-failure`: **71/71 passed, 0 failed, 0 skipped**.
  - Individual GoogleTest binaries: `test_foundation` (9/9), `test_cpu_ops` (23/23), `test_cuda_parity` (26/26), `test_benchmark` (10/10), `test_cuda_memory` (3/3), all with **0 skipped**.
  - CLI `cuda-baseline` vs. `cuda-opt` pixel parity on `sample_input.png`: **max_diff = 0** across all 5 operations (`grayscale`, `brightness-contrast`, `gaussian`, `sharpen`, `sobel`).

## 3. Steady-State Benchmarks: `cuda-baseline` vs. `cuda-opt` (Pinned) vs. `cuda-opt --no-pinned`

All runs used deterministic 3-channel BGR inputs, `--warmup 3`, `--iterations 10` on Tesla T4.

| Operation | Config | Resolution | CPU E2E (ms) | Base E2E (ms) | Opt Pinned E2E (ms) | Opt No-Pin E2E (ms) | Base H2D / Kern / D2H (ms) | Opt Pinned H2D / Kern / D2H (ms) | Opt Pin vs Base Speedup | Opt No-Pin vs Base Speedup |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: |
| `grayscale` | BT.601 | 640x480 | 9.4226 | 0.6121 | 0.2395 | 0.4652 | 0.2668 / 0.0186 / 0.0952 | 0.0819 / 0.0134 / 0.0291 | **2.56x** | 1.32x |
| `grayscale` | BT.601 | 1280x720 | 28.4862 | 1.3482 | 0.6633 | 1.0625 | 0.5967 / 0.0324 / 0.2460 | 0.2339 / 0.0280 / 0.0795 | **2.03x** | 1.27x |
| `grayscale` | BT.601 | 1920x1080 | 65.8699 | 2.5747 | 1.5181 | 2.1660 | 1.3185 / 0.1057 / 0.4795 | 0.5154 / 0.1017 / 0.1624 | **1.70x** | 1.19x |
| `grayscale` | BT.601 | 3840x2160 | 262.6437 | 9.2965 | 8.4929 | 8.2192 | 5.2525 / 0.3880 / 1.6889 | 2.0308 / 0.3807 / 0.6380 | 1.09x | **1.13x** |
| `brightness-contrast` | b=15, c=1.2 | 640x480 | 23.3730 | 0.8684 | 0.3533 | 0.7292 | 0.2654 / 0.0294 / 0.2520 | 0.0824 / 0.0253 / 0.0813 | **2.46x** | 1.19x |
| `brightness-contrast` | b=15, c=1.2 | 1280x720 | 70.1048 | 2.1377 | 1.0076 | 1.6774 | 0.5893 / 0.0818 / 0.6012 | 0.2356 / 0.0782 / 0.2180 | **2.12x** | 1.27x |
| `brightness-contrast` | b=15, c=1.2 | 1920x1080 | 157.3114 | 4.2393 | 2.3689 | 3.5747 | 1.2896 / 0.1743 / 1.2689 | 0.5223 / 0.1720 / 0.4820 | **1.79x** | 1.19x |
| `brightness-contrast` | b=15, c=1.2 | 3840x2160 | 644.1552 | 15.9514 | 13.6339 | 14.3157 | 5.3114 / 0.6778 / 4.9064 | 2.0273 / 0.6716 / 1.9000 | **1.17x** | 1.11x |
| `gaussian-blur` | k=5, s=1.0 | 640x480 | 264.4799 | 1.2838 | 0.6044 | 1.0003 | 0.2704 / 0.3751 / 0.2492 | 0.0880 / 0.2592 / 0.0792 | **2.12x** | 1.28x |
| `gaussian-blur` | k=5, s=1.0 | 1280x720 | 790.7017 | 3.3456 | 2.0303 | 2.5794 | 0.6203 / 1.0658 / 0.6100 | 0.2426 / 1.0665 / 0.2185 | **1.65x** | 1.30x |
| `gaussian-blur` | k=5, s=1.0 | 1920x1080 | 1782.2873 | 6.6932 | 4.5281 | 5.6005 | 1.3240 / 2.4270 / 1.2859 | 0.5196 / 2.4246 / 0.4831 | **1.48x** | 1.20x |
| `gaussian-blur` | k=5, s=1.0 | 3840x2160 | 7950.8006 | 24.8636 | 19.1630 | 21.9633 | 5.4308 / 9.4448 / 4.9974 | 2.1088 / 5.8440 / 1.8980 | **1.30x** | 1.13x |
| `sharpen` | a=1.0, k=5, s=1.0 | 640x480 | 397.6026 | 1.2427 | 0.6948 | 1.0190 | 0.2695 / 0.3625 / 0.2541 | 0.0875 / 0.3595 / 0.0752 | **1.79x** | 1.22x |
| `sharpen` | a=1.0, k=5, s=1.0 | 1280x720 | 792.9038 | 3.4229 | 2.0213 | 2.4682 | 0.6125 / 1.0830 / 0.5919 | 0.2483 / 1.0825 / 0.2207 | **1.69x** | 1.39x |
| `sharpen` | a=1.0, k=5, s=1.0 | 1920x1080 | 1788.4118 | 6.8030 | 4.6381 | 5.3748 | 1.3369 / 2.4677 / 1.2399 | 0.5477 / 2.4647 / 0.4806 | **1.47x** | 1.27x |
| `sharpen` | a=1.0, k=5, s=1.0 | 3840x2160 | 7831.0331 | 23.6584 | 19.2575 | 22.6972 | 5.4012 / 6.9339 / 4.9100 | 2.1010 / 5.8537 / 1.8984 | **1.23x** | 1.04x |
| `sobel` | fixed 3x3 | 640x480 | 131.7327 | 0.7189 | 0.3012 | 0.4758 | 0.2659 / 0.0727 / 0.0997 | 0.0845 / 0.0505 / 0.0339 | **2.39x** | 1.51x |
| `sobel` | fixed 3x3 | 1280x720 | 266.2949 | 1.5274 | 0.8149 | 1.1054 | 0.6038 / 0.1800 / 0.2438 | 0.2371 / 0.1796 / 0.0797 | **1.87x** | 1.38x |
| `sobel` | fixed 3x3 | 1920x1080 | 608.5408 | 2.9025 | 1.7834 | 2.4300 | 1.2764 / 0.4083 / 0.4739 | 0.5224 / 0.4022 / 0.1622 | **1.63x** | 1.19x |
| `sobel` | fixed 3x3 | 3840x2160 | 2411.3771 | 10.3002 | 9.6804 | 9.2170 | 5.1320 / 1.5026 / 1.6487 | 2.0570 / 1.4981 / 0.6396 | 1.06x | **1.12x** |

## 4. Cold-Start vs. Steady-State Comparison (`1920x1080`, fresh process)

Measured with `--warmup 0 --iterations 1` in `cold_vs_warm.log`:

- `grayscale`: `cuda-baseline = 162.62 ms`, `cuda-opt (pinned) = 167.08 ms`, `cuda-opt (--no-pinned) = 146.21 ms`
- `gaussian-blur`: `cuda-baseline = 155.01 ms`, `cuda-opt (pinned) = 152.87 ms`, `cuda-opt (--no-pinned) = 135.82 ms`
- `sobel`: `cuda-baseline = 146.20 ms`, `cuda-opt (pinned) = 126.24 ms`, `cuda-opt (--no-pinned) = 123.39 ms`

Cold single-shot runtime is dominated (~120 to 165 ms) by CUDA primary context initialization (`cudaEventCreate` / `cudaStreamCreate`) plus initial `cudaMallocHost` (1.3 to 3.7 ms per call in `nsys`), confirming that reusable contexts pay off across repeated frames rather than one-off CLI invocations.

## 5. Nsight Systems (`nsys`) Comparison (`1920x1080`, 13 runs)

- **Allocation elimination**:
  - `cudaMalloc` / `cudaFree`: `26` calls each (`39` for weighted ops) in `cuda-baseline` -> **`2` calls each** (`3` for weighted ops) in `cuda-opt` (all inside warmup / cleanup, 0 during measured iterations).
  - `cudaMallocHost` / `cudaFreeHost`: `2` calls each (`3` for weighted ops) once in `cuda-opt`, totaling `~5.06 to 8.42 ms` alloc + `~1.53 to 2.93 ms` free over the entire lifetime.
- **API & Synchronization**:
  - `cuda-baseline`: `26` `cudaEventCreate` + `26` `cudaEventDestroy` + `39` `cudaEventSynchronize` + `26` synchronous `cudaMemcpy`.
  - `cuda-opt`: `1` `cudaStreamCreate` + `1` stream sync per call (`14` total including destroy), async `cudaMemcpyAsync`.
- **PCIe DMA vs. CPU Staging Copy Tradeoff**:
  - GPU-side H2D DMA (`1080p`, 6.221 MB) dropped from `1,101 us` (`cuda-baseline`) and `1,091 us` (`cuda-opt --no-pinned`) to **`508 us`** (`cuda-opt` pinned, ~2.16x faster DMA).
  - GPU-side D2H DMA dropped from `~163 us` (1-ch) / `~978 us` (3-ch) to **`159 us`** (1-ch) / **`474 us`** (3-ch).
  - However, at 4K (`3840x2160`), copying 24.88 MB (plus 8.29 or 24.88 MB output) through pageable `std::vector<uint8_t>` into pinned staging adds host `std::memcpy` latency (~5.4 ms at 4K on the 2-vCPU Xeon VM), making `--no-pinned` slightly faster at 4K on `grayscale` (`8.22 ms` vs `8.49 ms`) and `sobel` (`9.22 ms` vs `9.68 ms`).
- **Stream Timeline & Overlap**:
  - CUPTI sqlite trace confirms H2D -> Kernel -> D2H run sequentially on the single stream (zero multi-stream overlap for single-image processing), while eliminating intermediate host sync stalls narrowed GPU pipeline gaps from `28 us` (`H2D->Kern`) and `19 to 47 us` (`Kern->D2H`) down to `9 to 16 us` and `7 to 15 us`.
