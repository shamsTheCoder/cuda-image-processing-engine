# CUDA Image Processing Engine

A C++17 and CUDA image processing and compute library focused on GPU memory-hierarchy optimization, Nsight-guided kernel tuning, and CPU-to-GPU numerical parity.

It provides a **CUDA-free public C++17 API** ([include/engine/](include/engine/)), reusable device/pinned buffer orchestration (`ExecutionContext`), baseline and optimized backends across 12 operations, GoogleTest parity suites (`147 / 147` passing on NVIDIA Tesla T4, `0` skipped), CLI parity checks (`38 / 38` passing), and CUDA Event benchmarks recorded on **NVIDIA Tesla T4 (`sm_75`)**.

---

## Key Engineering Results

- **Up to `1,057x` End-to-End Speedup on Tesla T4**: `1920x1080` 3-ch BGR `7x7` Gaussian Blur (`3,292.8 ms` CPU → `3.12 ms` `cuda-shared`) and Unsharp-Mask Sharpening (`3,432.5 ms` CPU → `3.25 ms` `cuda-sharp-opt`), measured end-to-end including PCIe H2D/D2H transfers and host staging.
- **Memory & Kernel Optimizations**:
  - `ExecutionContext` cuts repeated `cudaMalloc`/`cudaFree` churn (`26 → 2` device allocations in 13 runs) and reduces 1080p H2D DMA (`1.32 ms → 0.52 ms`) via `64 MiB`-capped `PinnedBuffer` staging and persistent `CudaStream` / `GpuTimer` events.
  - `cuda-sep` factors 2D Gaussian blur (`O(K²) → O(2K)`) using unrounded `float` `d_intermediate` buffers (`4.63 ms → 1.34 ms` kernel at 1080p `7x7`).
  - `cuda-shared` (`32x8`) uses an interleaved `gcd(channels, 32) == 1` vertical tile layout that `ncu` verified at **`0` vertical bank conflicts** (`66 → 56` registers/thread, restoring `100%` theoretical occupancy and **`6.67x`** kernel speedup vs `cuda-opt`).
  - `cuda-sobel-shared` fuses BT.601 luminance conversion inside a `(BW+2)x(BH+2)` shared apron tile (**`2.08x`** kernel speedup over `cuda-opt`; L2 load sectors reduced `7.36M → 1.40M`).
  - `cuda-sharp-opt` fuses vertical Gaussian convolution + unsharp masking in 2 passes (**`4.21x`** kernel speedup at 1080p `7x7`, `5.64x` vs `cuda-baseline` at 4K `7x7`).
- **CPU-Only Fallback**: Compiles with zero warnings under `-Wall -Wextra -Wpedantic` both with CUDA enabled (`-DENABLE_CUDA=ON`) and on CPU-only hosts such as macOS Apple Silicon (`-DENABLE_CUDA=OFF` with `BackendUnavailable` stubs).
- **Separate Kernel vs. End-to-End Accounting**: Benchmark reports isolate `h2d_ms`, `kernel_ms`, `d2h_ms`, `total_ms`, and end-to-end `median_ms` (`warmup=3`, `iterations=10`) rather than comparing kernel-only GPU timings against CPU wall time.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Core Language & Build** | C++17, CUDA C++17 (`sm_75`, `sm_80`, `sm_89`), CMake `>= 3.20` |
| **GPU Runtime Primitives** | RAII `DeviceBuffer`, `PinnedBuffer` (`64 MiB` cap), non-blocking `CudaStream`, `GpuTimer` (`cudaEvent_t`), warp shuffles (`__shfl_*_sync`), `__match_any_sync` (`sm_70+`) |
| **Image I/O** | OpenCV `core` & `imgcodecs` only (public `ImageBuffer` & API are OpenCV-free and CUDA-free) |
| **Testing & Validation** | GoogleTest `v1.15.2` + CTest (`147` tests with `ENABLE_CUDA=ON`: `147/147` passing, `0` skipped on Tesla T4; `144` tests with `ENABLE_CUDA=OFF`: `71` passing, `73` skipped via `GTEST_SKIP()`) |
| **Profiling** | NVIDIA Nsight Systems (`nsys`) & Nsight Compute (`ncu`, `585 MHz` locked SM clock traces for Phases 10.1–10.3.4) |

---

## Architecture Overview

Public headers in [include/engine/](include/engine/) expose pure C++17 interfaces with zero CUDA header leakage. Operations dispatch uniformly across CPU reference modules (`src/cpu/`), isolated baseline CUDA kernels, and `ExecutionContext`-accelerated pipelines (`src/cuda/`).

> Full system & pipeline diagrams: **[docs/architecture.md](docs/architecture.md)**

```mermaid
flowchart LR
    APP["imgproc_cli / benchmark_runner / GoogleTest"] --> API["CUDA-Free C++17 API (include/engine/)"]
    API --> CPU["CPU Reference (src/cpu/*.cpp)"]
    API --> CUDA["CUDA Dispatch (src/cuda/cuda_ops.cu)"]
    CUDA --> CTX["ExecutionContext (DeviceBuffer + Bounded PinnedBuffer + CudaStream + GpuTimer)"]
    CTX --> KERN["CUDA Kernels (Baseline, Separable, Shared Tile, Fused, Warp-Privatized)"]
```

---

## Verification Status & Supported Operations

All **12 operations** (`18` CLI backends: `cpu` + `17` CUDA backends) have been **GPU verified on NVIDIA Tesla T4 (`sm_75`)**, while CPU-only local development builds (`-DENABLE_CUDA=OFF` on macOS Apple Silicon) execute the full CPU/API/stub suite cleanly and skip CUDA tests via `GTEST_SKIP()`.

### NVIDIA GPU Verification Summary (Kaggle Tesla T4, `sm_75`)

- **Report & Full Artifacts**: [results/kaggle_verification/verification_report.md](results/kaggle_verification/verification_report.md) ([env_info.txt](results/kaggle_verification/env_info.txt), [gpu_info.txt](results/kaggle_verification/gpu_info.txt), [ctest.log](results/kaggle_verification/ctest.log), [cli_parity.log](results/kaggle_verification/cli_parity.log))
- **Verified Environment**: Kaggle Notebooks (`--accelerator NvidiaTeslaT4`), **2x NVIDIA Tesla T4** (`CC 7.5`, `40` SMs each, `15360 MiB` GDDR6), Driver `580.178.04`, CUDA Toolkit `13.0.88`, `g++ 13.3.0`, `cmake 3.31.10`, OpenCV `4.6.0`, Ubuntu `24.04.4 LTS`.
- **CMake & Build**: `cmake -S . -B build -DENABLE_CUDA=ON -DBUILD_TESTS=ON` (`architectures: 75`) and `cmake --build build -j2` succeeded with zero errors.
- **Complete CTest Suite**: **`147 / 147` passed (`0` failed, `0` skipped)** across all `11` GoogleTest binaries (`0` skipped CUDA tests; see [phase_tests_summary.json](results/kaggle_verification/phase_tests_summary.json)).
- **CLI Parity Checks**: **`38 / 38` checks passed** across Phases 10.4 and 11.1–11.7 ([cli_parity_summary.json](results/kaggle_verification/cli_parity_summary.json)).
- **Benchmark Sweeps**: Focused Tesla T4 CSVs (`warmup=3`, `iterations=10`) saved under [results/kaggle_verification/benchmarks/](results/kaggle_verification/benchmarks/).

### Operation & Backend Matrix

| Operation (`--op`) | Available Backends (`--backend`) | GPU Verified (Tesla T4) | CPU Locally Verified | Verification Source |
| :--- | :--- | :---: | :---: | :--- |
| `grayscale` | `cpu`, `cuda-baseline`, `cuda-opt` | Yes | Yes | [phase10_2](results/phase10_2/benchmark_grayscale_all_t4.csv) + [ctest.log](results/kaggle_verification/ctest.log) |
| `brightness-contrast` | `cpu`, `cuda-baseline`, `cuda-opt` | Yes | Yes | [phase10_2](results/phase10_2/benchmark_brightness_contrast_all_t4.csv) + [ctest.log](results/kaggle_verification/ctest.log) |
| `gaussian` / `gaussian-blur` | `cpu`, `cuda-baseline`, `cuda-opt`, `cuda-sep`, `cuda-shared` | Yes | Yes | [phase10_3_2](results/phase10_3_2/benchmark_gaussian_k7_t4.csv) (`ncu`/`nsys`) + [ctest.log](results/kaggle_verification/ctest.log) |
| `sobel` | `cpu`, `cuda-baseline`, `cuda-opt`, `cuda-sobel-shared` | Yes | Yes | [phase10_3_3](results/phase10_3_3/benchmark_sobel_t4.csv) (`ncu`/`nsys`) + [ctest.log](results/kaggle_verification/ctest.log) |
| `sharpen` | `cpu`, `cuda-baseline`, `cuda-opt`, `cuda-sharp-opt` | Yes | Yes | [phase10_3_4](results/phase10_3_4/benchmark_sharpen_k7_t4.csv) (`ncu`/`nsys`) + [ctest.log](results/kaggle_verification/ctest.log) |
| `grayscale-brightness-contrast` | `cpu`, `cuda-pipeline` | Yes | Yes | [bench_pipeline_t4.csv](results/kaggle_verification/benchmarks/bench_pipeline_t4.csv) + [cli_parity.log](results/kaggle_verification/cli_parity.log) |
| `reduction` | `cpu`, `cuda-baseline`, `cuda-opt` | Yes | Yes | [bench_reduction_t4.csv](results/kaggle_verification/benchmarks/bench_reduction_t4.csv) + [cli_parity.log](results/kaggle_verification/cli_parity.log) |
| `matmul` | `cpu`, `cuda-baseline`, `cuda-matmul-opt` | Yes | Yes | [bench_matmul_t4.csv](results/kaggle_verification/benchmarks/bench_matmul_t4.csv) + [cli_parity.log](results/kaggle_verification/cli_parity.log) |
| `scan` | `cpu`, `cuda-scan-baseline`, `cuda-scan-opt` | Yes | Yes | [bench_scan_t4.csv](results/kaggle_verification/benchmarks/bench_scan_t4.csv) + [cli_parity.log](results/kaggle_verification/cli_parity.log) |
| `histogram` | `cpu`, `cuda-histogram-baseline`, `cuda-histogram-opt`, `cuda-histogram-advanced` | Yes | Yes | [bench_histogram_t4.csv](results/kaggle_verification/benchmarks/bench_histogram_t4.csv) + [cli_parity.log](results/kaggle_verification/cli_parity.log) |
| `convolution` | `cpu`, `cuda-convolution-baseline`, `cuda-convolution-shared` | Yes | Yes | [bench_convolution_t4.csv](results/kaggle_verification/benchmarks/bench_convolution_t4.csv) + [cli_parity.log](results/kaggle_verification/cli_parity.log) |
| `resize` | `cpu`, `cuda-resize-baseline`, `cuda-resize-opt` | Yes | Yes | [bench_resize_t4.csv](results/kaggle_verification/benchmarks/bench_resize_t4.csv) + [cli_parity.log](results/kaggle_verification/cli_parity.log) |

### Phase Verification Coverage (Phases 1 through 11.7)

| Phase Scope | Feature / Algorithm | CUDA GPU Verification Status | Evidence |
| :--- | :--- | :--- | :--- |
| **Phases 1–3** | Core types (`ImageBuffer`), OpenCV I/O, CPU ops, `imgproc_cli` | **Verified** (`cpu` + API dispatch) | `test_foundation`, `test_cpu_ops` ([ctest.log](results/kaggle_verification/ctest.log)) |
| **Phases 4–9** | Baseline CUDA grayscale, brightness/contrast, Gaussian, sharpen, Sobel | **GPU VERIFIED** (Colab + Kaggle T4) | `test_cuda_parity` (`results/phase4`–`phase9`, [phase10_1](results/phase10_1/baseline_analysis.md)) |
| **Phase 10.1–10.2** | `nsys`/`ncu` baseline profiling; `ExecutionContext` (`DeviceBuffer`, bounded `PinnedBuffer`, `CudaStream`, `GpuTimer`) | **GPU VERIFIED** (Colab + Kaggle T4) | [phase10_2](results/phase10_2/optimization_analysis.md), `test_cuda_memory` (`3/3`) |
| **Phase 10.3.1–10.3.4** | Separable Gaussian (`cuda-sep`), shared Gaussian (`cuda-shared`), shared Sobel (`cuda-sobel-shared`), fused sharpen (`cuda-sharp-opt`) | **GPU VERIFIED** (Colab + Kaggle T4) | [phase10_3_2](results/phase10_3_2/analysis.md), [phase10_3_3](results/phase10_3_3/analysis.md), [phase10_3_4](results/phase10_3_4/analysis.md) |
| **Phase 10.4** | Kernel fusion (`grayscale-brightness-contrast` / `cuda-pipeline`) | **GPU VERIFIED** (Kaggle T4) | `CudaPipelineTest.*`, [bench_pipeline_t4.csv](results/kaggle_verification/benchmarks/bench_pipeline_t4.csv) |
| **Phase 11.1** | Parallel reduction (`cuda-baseline`, `float4` + warp-shuffle `cuda-opt`) | **GPU VERIFIED** (Kaggle T4) | `test_reduction` (`7/7`), [bench_reduction_t4.csv](results/kaggle_verification/benchmarks/bench_reduction_t4.csv) |
| **Phase 11.2** | Matrix multiplication (`cuda-baseline`, `16x16` shared-tile `cuda-matmul-opt`) | **GPU VERIFIED** (Kaggle T4) | `test_matrix` (`6/6`), [bench_matmul_t4.csv](results/kaggle_verification/benchmarks/bench_matmul_t4.csv) |
| **Phase 11.3** | Hierarchical prefix sum (`cuda-scan-baseline`, warp-shuffle `cuda-scan-opt`) | **GPU VERIFIED** (Kaggle T4) | `test_scan` (`9/9`), [bench_scan_t4.csv](results/kaggle_verification/benchmarks/bench_scan_t4.csv) |
| **Phase 11.4** | 256-bin histogram (`cuda-histogram-baseline`, shared-memory `cuda-histogram-opt`) | **GPU VERIFIED** (Kaggle T4) | `test_histogram` (`9/9`), [bench_histogram_t4.csv](results/kaggle_verification/benchmarks/bench_histogram_t4.csv) |
| **Phase 11.5** | Advanced histogram (`cuda-histogram-advanced`: `8`-replica shared + `__match_any_sync`) | **GPU VERIFIED** (Kaggle T4) | `test_histogram` (`9/9`), [bench_histogram_t4.csv](results/kaggle_verification/benchmarks/bench_histogram_t4.csv) |
| **Phase 11.6** | General 2D convolution (`cuda-convolution-baseline`, `cuda-convolution-shared`) | **GPU VERIFIED** (Kaggle T4) | `test_convolution` (`15/15`), [bench_convolution_t4.csv](results/kaggle_verification/benchmarks/bench_convolution_t4.csv) |
| **Phase 11.7** | Image resizing (`cuda-resize-baseline`, separable bicubic `cuda-resize-opt`) | **GPU VERIFIED** (Kaggle T4) | `test_resize` (`8/8`), [bench_resize_t4.csv](results/kaggle_verification/benchmarks/bench_resize_t4.csv) |

> **Historical Phase Logs vs. Current Build**: Subdirectories under `results/phase4/` through `results/phase11_7/` archive point-in-time development logs (including pre-Kaggle CPU-only runs for Phases 11.2–11.7); current build instructions and unified GPU verification live in this README, [docs/release_guide.md](docs/release_guide.md), and [results/kaggle_verification/](results/kaggle_verification/). Local CPU-only builds (`-DENABLE_CUDA=OFF`, Apple Silicon / non-NVIDIA hosts) compile cleanly with `-Wall -Wextra -Wpedantic` and validate CPU reference implementations + `BackendUnavailable` stubs (`144` tests discovered on CPU builds: `71` pass, `73` CUDA tests skip via `GTEST_SKIP()`). GPU verification requires building with `-DENABLE_CUDA=ON` on an NVIDIA GPU host.

---

## Performance Benchmarks (NVIDIA Tesla T4, `sm_75`)

All numbers below come directly from recorded Tesla T4 CSV benchmarks (`3`-channel BGR, `--warmup 3 --iterations 10`, Ubuntu `24.04.4 LTS`, CUDA `13.0.88`, Driver `580.82.07`). CPU timings are single-threaded C++17 wall-clock medians; CUDA **End-to-End** includes host staging, H2D, kernel, and D2H; CUDA **Kernel** measures isolated GPU `cudaEvent_t` execution time.

### End-to-End CPU vs. Fastest CUDA Speedup Across Resolutions

![End-to-End Speedup on NVIDIA Tesla T4](docs/images/t4_cpu_vs_cuda_e2e_speedup.svg)

### Gaussian Blur Progression (`1920x1080` BGR) & Kernel Optimizations

![Gaussian Blur Optimization Progression on Tesla T4](docs/images/t4_gaussian_optimization_progression.svg)

![Shared-Memory Sobel and Fused Sharpening on Tesla T4](docs/images/t4_sobel_and_sharpen_optimization.svg)

### End-to-End Pipeline Breakdown (`1920x1080` BGR): Transfers vs. Kernel Compute

![End-to-End Time Breakdown at 1080p on Tesla T4](docs/images/t4_e2e_time_breakdown_1080p.svg)

### Measured Tesla T4 Summary Table: Phases 10.2–10.3.4 (`1920x1080` & `3840x2160` BGR, `ms`)

| Operation & Config | Backend | `1080p` E2E (`ms`) | `1080p` Kernel (`ms`) | `1080p` CPU E2E (`ms`) | `4K` E2E (`ms`) | `4K` Kernel (`ms`) | CSV Source |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `grayscale` | `cuda-baseline` | `2.5747` | `0.1057` | `65.8699` | `9.2965` | `0.3880` | [phase10_2](results/phase10_2/benchmark_grayscale_all_t4.csv) |
| `grayscale` | **`cuda-opt`** | **`1.5181`** | **`0.1017`** | `65.8699` | **`8.4929`** | **`0.3807`** | [phase10_2](results/phase10_2/benchmark_grayscale_all_t4.csv) |
| `brightness-contrast` | `cuda-baseline` | `4.2393` | `0.1743` | `157.3114` | `15.9514` | `0.6778` | [phase10_2](results/phase10_2/benchmark_brightness_contrast_all_t4.csv) |
| `brightness-contrast` | **`cuda-opt`** | **`2.3689`** | **`0.1720`** | `157.3114` | **`13.6339`** | **`0.6716`** | [phase10_2](results/phase10_2/benchmark_brightness_contrast_all_t4.csv) |
| `gaussian-blur` (`k=7`) | `cuda-baseline` | `9.0635` | `4.6388` | `3,292.7881` | `34.1418` | `18.0744` | [phase10_3_2](results/phase10_3_2/benchmark_gaussian_k7_t4.csv) |
| `gaussian-blur` (`k=7`) | `cuda-sep` | `3.6787` | `1.3417` | `3,292.7881` | `15.4497` | `2.1921` | [phase10_3_2](results/phase10_3_2/benchmark_gaussian_k7_t4.csv) |
| `gaussian-blur` (`k=7`) | **`cuda-shared`** | **`3.1151`** | **`0.6950`** | `3,292.7881` | **`15.0593`** | **`1.8777`** | [phase10_3_2](results/phase10_3_2/benchmark_gaussian_k7_t4.csv) |
| `sobel` (`3x3`) | `cuda-baseline` | `3.2059` | `0.4148` | `729.9300` | `11.6253` | `1.5137` | [phase10_3_3](results/phase10_3_3/benchmark_sobel_t4.csv) |
| `sobel` (`3x3`) | **`cuda-sobel-shared`** | **`2.4001`** | **`0.1935`** | `729.9300` | **`10.3211`** | **`0.7431`** | [phase10_3_3](results/phase10_3_3/benchmark_sobel_t4.csv) |
| `sharpen` (`k=7`) | `cuda-baseline` | `8.9665` | `4.6759` | `3,432.5007` | `29.2833` | `13.8137` | [phase10_3_4](results/phase10_3_4/benchmark_sharpen_k7_t4.csv) |
| `sharpen` (`k=7`) | **`cuda-sharp-opt`** | **`3.2483`** | **`1.1108`** | `3,432.5007` | **`15.6012`** | **`2.4502`** | [phase10_3_4](results/phase10_3_4/benchmark_sharpen_k7_t4.csv) |

### Measured Tesla T4 Highlights: Phases 10.4 & 11.1–11.7 (Kaggle T4, `warmup=3`, `iterations=10`)

| Operation & Workload | Baseline / CPU (`median_ms` E2E / `kernel_ms`) | Optimized CUDA (`median_ms` E2E / `kernel_ms`) | CSV Source |
| :--- | :--- | :--- | :--- |
| `grayscale-brightness-contrast` (`1920x1080` BGR) | `cpu` `128.4076` \| `cuda-opt` `3.9828` / `0.1821` | **`cuda-pipeline` `2.0718` / `0.0976`** | [bench_pipeline_t4.csv](results/kaggle_verification/benchmarks/bench_pipeline_t4.csv) |
| `reduction` (`1,048,576` floats) | `cpu` `3.4704` \| `cuda-baseline` `1.5530` / `0.1037` | **`cuda-opt` `0.7817` / `0.0290`** | [bench_reduction_t4.csv](results/kaggle_verification/benchmarks/bench_reduction_t4.csv) |
| `reduction` (`16,777,216` floats) | `cpu` `57.2656` \| `cuda-baseline` `18.9607` / `1.6482` | `cuda-opt` `19.5184` / **`0.2519`** | [bench_reduction_t4.csv](results/kaggle_verification/benchmarks/bench_reduction_t4.csv) |
| `matmul` (`512x512x512` FP32) | `cpu` `425.4142` \| `cuda-baseline` `3.4677` / `1.1369` | **`cuda-matmul-opt` `1.3077` / `0.7503`** | [bench_matmul_t4.csv](results/kaggle_verification/benchmarks/bench_matmul_t4.csv) |
| `scan` (`16,777,216` int32) | `cpu` `236.0765` \| `cuda-scan-baseline` `144.0163` / `3.6005` | **`cuda-scan-opt` `40.4437` / `2.3977`** | [bench_scan_t4.csv](results/kaggle_verification/benchmarks/bench_scan_t4.csv) |
| `histogram` (`16,777,216` uint8 `skewed`) | `cpu` `130.3715` \| `baseline` `28.5502` / `24.0100` \| `opt` `14.4115` / `9.3473` | **`cuda-histogram-advanced` `4.2318` / `0.2762`** | [bench_histogram_t4.csv](results/kaggle_verification/benchmarks/bench_histogram_t4.csv) |
| `histogram` (`16,777,216` uint8 `constant`) | `cpu` `129.9819` \| `baseline` `24.8757` / `20.5568` \| `opt` `15.2044` / `9.7553` | **`cuda-histogram-advanced` `5.4845` / `0.2658`** | [bench_histogram_t4.csv](results/kaggle_verification/benchmarks/bench_histogram_t4.csv) |
| `convolution` (`1920x1080` BGR, `7x7` `clamp`) | `cpu` `3,526.7776` \| `cuda-convolution-baseline` `7.1651` / `2.2980` | **`cuda-convolution-shared` `5.6537` / `2.1259`** | [bench_convolution_t4.csv](results/kaggle_verification/benchmarks/bench_convolution_t4.csv) |
| `resize` (`1920x1080 -> 2560x1440` `bicubic`) | `cpu` `1,643.6164` \| `cuda-resize-baseline` `7.7459` / `1.2202` | **`cuda-resize-opt` `5.3162` / `0.7096`** | [bench_resize_t4.csv](results/kaggle_verification/benchmarks/bench_resize_t4.csv) |

> Note: Phase 10.2–10.3.4 CSVs (`results/phase10_*/`) were recorded on Colab Tesla T4 (`Driver 580.82.07`, `2` Xeon vCPUs) and Phase 10.4–11.7 CSVs (`results/kaggle_verification/benchmarks/`) on Kaggle Tesla T4 (`Driver 580.178.04`, `4` Xeon vCPUs); CPU single-thread and host staging timings depend on host VM topology, so comparisons should remain within each dataset.

---

## Optimization Highlights

Read the complete engineering writeup covering problem diagnosis, kernel designs, register/occupancy tradeoffs, and status in **[docs/optimization_highlights.md](docs/optimization_highlights.md)**. Key technical docs:

- [docs/cuda_memory_management.md](docs/cuda_memory_management.md) — `ExecutionContext`, `DeviceBuffer`, bounded `PinnedBuffer`, `CudaStream`, `GpuTimer`
- [docs/cuda_profiling.md](docs/cuda_profiling.md) — Tesla T4 `nsys` & locked-clock `ncu` profiling methodology
- [docs/separable_gaussian_blur.md](docs/separable_gaussian_blur.md) — Two-pass `O(2K)` separable Gaussian & unrounded `float` `d_intermediate`
- [docs/shared_memory_gaussian_blur.md](docs/shared_memory_gaussian_blur.md) — `32x8` cooperative tiles & eliminating vertical bank conflicts
- [docs/shared_memory_sobel.md](docs/shared_memory_sobel.md) — Fused BT.601 shared apron & store sector coalescing
- [docs/optimized_sharpening.md](docs/optimized_sharpening.md) — Fused Pass-2 vertical blur + unsharp masking
- [docs/cuda_parallel_reduction.md](docs/cuda_parallel_reduction.md) — `float4` vectorized grid-stride + warp-shuffle reduction
- [docs/cuda_matrix_multiplication.md](docs/cuda_matrix_multiplication.md) — Shared-memory `16x16` tiled GEMM
- [docs/cuda_parallel_prefix_sum.md](docs/cuda_parallel_prefix_sum.md) — Hierarchical warp-shuffle inclusive scan with `int64` overflow checks
- [docs/cuda_parallel_histogram.md](docs/cuda_parallel_histogram.md) & [docs/advanced_cuda_histogram.md](docs/advanced_cuda_histogram.md) — Single-replica shared histogram vs. `8`-replica warp-privatized `__match_any_sync` histogram
- [docs/general_cuda_convolution.md](docs/general_cuda_convolution.md) — Arbitrary odd 2D convolution (`ClampToEdge`/`Zero`/`Reflect`)
- [docs/cuda_image_resizing.md](docs/cuda_image_resizing.md) — Nearest, Bilinear, and 2-Pass Separable Catmull-Rom Bicubic interpolation

---

## Build, Run, and Test

See **[docs/release_guide.md](docs/release_guide.md)** for complete toolchain, CMake architecture flags, GPU requirements, and limitations.

### Build

```bash
# NVIDIA CUDA build (e.g., Tesla T4 sm_75; omit CMAKE_CUDA_ARCHITECTURES to use CMake defaults 75;80;89)
cmake -S . -B build -DENABLE_CUDA=ON -DBUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j

# CPU-only build (macOS / Apple Silicon / non-NVIDIA hosts)
cmake -S . -B build -DENABLE_CUDA=OFF -DBUILD_TESTS=ON
cmake --build build -j
```

### Run Tests

```bash
ctest --test-dir build --output-on-failure
```

### CLI Examples (`imgproc_cli`)

```bash
# Inspect compiled backends and detected CUDA GPUs
./build/app/imgproc_cli --list-backends

# Run shared-memory separable 7x7 Gaussian blur
./build/app/imgproc_cli --op gaussian --backend cuda-shared --kernel-size 7 --sigma 1.8 --tile 32x8 --input in.png --output out.png

# Run fused shared-memory unsharp-mask sharpening
./build/app/imgproc_cli --op sharpen --backend cuda-sharp-opt --kernel-size 5 --sigma 1.0 --amount 1.5 --input in.png --output sharp.png

# Run general 2D convolution or Bicubic resize (with --verify parity check against CPU)
./build/app/imgproc_cli --op convolution --backend cuda-convolution-shared --size 512x512 --conv-size 5x5 --border reflect --verify
./build/app/imgproc_cli --op resize --backend cuda-resize-opt --size 1920x1080 --dst-size 960x540 --interp bicubic --verify
```

### Benchmark Runner (`benchmark_runner`)

```bash
# Sweep 640x480 .. 3840x2160 across CPU and all available CUDA backends
./build/app/benchmark_runner --op gaussian-blur --backend all --kernel-size 7 --sigma 1.8 --warmup 3 --iterations 10 --csv gaussian_k7.csv

# Measure ExecutionContext without pinned host staging (--no-pinned)
./build/app/benchmark_runner --op grayscale --backend cuda-opt --no-pinned --warmup 3 --iterations 10
```

See [benchmarks/README.md](benchmarks/README.md) for CSV schema and timing methodology.

---

## Project Structure

```text
cuda-image-processing-engine/
├── app/                         # imgproc_cli and benchmark_runner entry points
├── benchmarks/                  # Benchmark usage and CSV timing definitions
├── docs/                        # Architecture, optimization notes, release guide, SVG charts
│   └── images/                  # Deterministic Tesla T4 SVG benchmark plots
├── include/engine/              # CUDA-free public C++17 API headers
├── python/                      # Phase 3 Colab runner notebook (baseline grayscale verification)
├── results/                     # Historical phase logs (phase4..phase11_7) + Kaggle T4 verification (kaggle_verification/)
├── src/
│   ├── common/                  # Validation, backend dispatch, image I/O, benchmark statistics
│   ├── cpu/                     # Single-thread C++17 reference implementations
│   └── cuda/
│       ├── include/             # RAII DeviceBuffer, PinnedBuffer, CudaStream, GpuTimer, helpers
│       └── kernels/             # Baseline, separable, shared-memory, fused & primitive kernels
├── tests/                       # GoogleTest suites (CPU, CUDA memory/reuse, parity, negative paths)
└── CMakeLists.txt               # Cross-platform CMake build (-DENABLE_CUDA=ON/OFF)
```

---

## GPU Hardware Requirements & Known Limitations

- **Compute Capability**: Preconfigured CMake targets `sm_75`, `sm_80`, and `sm_89` (CUDA `>= 11.8`). `cuda-histogram-advanced` relies on warp-level `__match_any_sync` and requires **Volta (`sm_70`) or newer** (enforced with a compile-time `< 700` diagnostic in [histogram_advanced.cu](src/cuda/kernels/histogram_advanced.cu)). Hardware verification in this repository has been performed on **NVIDIA Tesla T4 (`sm_75`)**; Ampere (`sm_80`) and Ada (`sm_89`) targets have not been hardware-verified in these runs.
- **4K & Large-Array Transfer Dominance**: On memory-bound element-wise operations (`grayscale`, `brightness-contrast` at `3840x2160`) and `16M`-float `reduction` (`64 MiB`), PCIe DMA and host `PinnedBuffer` `std::memcpy` staging dominate end-to-end runtime (`16M` `reduction` `cuda-opt` achieves `6.54x` kernel speedup over `cuda-baseline` [`1.6482 ms -> 0.2519 ms`], while end-to-end times remain comparable at `19.52 ms` vs. `18.96 ms`).
- **Shared-Memory Envelope in General Convolution**: `cuda-convolution-shared` uses static per-block shared memory under Turing's `48 KiB` default cap (up to `69x69` 1-ch, `41x41` 3-ch, `35x35` 4-ch; see [docs/general_cuda_convolution.md](docs/general_cuda_convolution.md)).
- **Nsight Profiling Coverage**: Detailed `nsys` and locked-clock `ncu` kernel profiles were captured for Phases 10.1–10.3.4; Kaggle verification for Phases 10.4 and 11.1–11.7 verified compilation, full GoogleTest parity (`147/147`), CLI parity (`38/38`), and CUDA Event benchmarks without `nsys`/`ncu` kernel traces.

---

## License

This project is licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 Shams Tabrez Khan`).
