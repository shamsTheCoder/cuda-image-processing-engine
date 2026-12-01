# Release, Build, and Compatibility Guide

This guide documents toolchain prerequisites, CMake configurations, GPU compute capability requirements, verification procedures, and known limitations for public release.

---

## 1. Prerequisites and Toolchain

| Dependency | Minimum / Verified Version | Notes |
| :--- | :--- | :--- |
| **C++ Compiler** | C++17 (`Clang` on macOS, `GCC 13.3.0` verified on Ubuntu `24.04.4 LTS`) | Compiled with `-Wall -Wextra -Wpedantic` (`C++17` strict, no extensions) |
| **CMake** | `>= 3.20` (`3.31.10` verified in CI/T4 env) | Out-of-source builds in `build/` |
| **OpenCV** | `4.x` (`4.6.0` verified on Ubuntu `24.04.4 LTS` via `libopencv-dev`; `core` & `imgcodecs`) | Used strictly for image loading/saving (`ImageBuffer` is OpenCV-free) |
| **GoogleTest** | `v1.15.2` (fetched automatically via `FetchContent` when `-DBUILD_TESTS=ON`) | Requires network access on initial configure if not pre-cached |
| **NVIDIA CUDA Toolkit** | Optional (`CUDA 13.0.88` + Driver `580.82.07` / `580.178.04` verified on Tesla T4; `CUDA >= 11.x` compatible) | Only needed with `-DENABLE_CUDA=ON`; disabled builds use graceful runtime stubs |
| **Profiling Tools (Optional)** | NVIDIA `nsys` / `ncu` (`2025.3.1.0` verified on Tesla T4) | See [cuda_profiling.md](cuda_profiling.md) for locked-clock `ncu` recipes |

---

## 2. Build Configurations

### A. CPU-Only Build (macOS / Apple Silicon / Non-NVIDIA Hosts)

Compiles `imgproc_engine`, `imgproc_cli`, `benchmark_runner`, and GoogleTest suites with zero CUDA toolkit dependencies (`ENGINE_HAS_CUDA=0`). Requests targeting CUDA backends cleanly return `StatusCode::BackendUnavailable`, and CUDA unit/parity tests cleanly report `GTEST_SKIP()`.

```bash
cmake -S . -B build -DENABLE_CUDA=OFF -DBUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### B. NVIDIA CUDA Build (Linux / GPU Workstation / Cloud T4/A100/Ada)

Enables `CUDA 17` (`ENGINE_HAS_CUDA=1`). By default (`CMakeLists.txt`), `CMAKE_CUDA_ARCHITECTURES` automatically selects:
- `75;80;89` when CUDA compiler `>= 11.8` (Turing, Ampere, Ada Lovelace)
- `75;80` when CUDA compiler `>= 11.0`
- `75` otherwise

Override `-DCMAKE_CUDA_ARCHITECTURES` for faster targeted builds (for example, `75` on Tesla T4 or `86` on RTX 30-series):

```bash
cmake -S . -B build \
  -DENABLE_CUDA=ON \
  -DBUILD_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j
ctest --test-dir build --output-on-failure
```

---

## 3. GPU Compute Capability Requirements

- **Verified GPU Target**: All GPU compilation, test, parity, and benchmark runs in this repository were executed on **NVIDIA Tesla T4 (`sm_75`, Turing)**. CMake defaults also include `sm_80` (Ampere) and `sm_89` (Ada Lovelace) on CUDA `>= 11.8`, which have not yet been independently hardware-verified in this verification pass.
- **Minimum recommended architecture**: **Volta (`sm_70`) or Turing (`sm_75`) and newer**.
- **Warp-level collective constraint (`__match_any_sync`)**:
  - [src/cuda/kernels/histogram_advanced.cu](../src/cuda/kernels/histogram_advanced.cu) uses `__match_any_sync(0xFFFFFFFFu, bin)` for warp-privatized aggregation and includes an explicit compile-time diagnostic (`#error`) when compiling device code for `__CUDA_ARCH__ < 700`.
  - Pre-Volta architectures (`sm_5x` / `sm_6x`) are not supported by CMake's default targets or `cuda-histogram-advanced`.
- **Default static shared memory limits**:
  - Image filters (`cuda-shared` `32x8`: up to `5.63 KB`; `cuda-sobel-shared` `32x8`: `1.40 KB`; `cuda-sharp-opt` `32x8`: up to `5.43 KB`; `cuda-histogram-advanced`: `8 KiB`) fit well within standard `48 KiB` default shared memory per block.
  - Arbitrary 2D convolution (`cuda-convolution-shared`) uses static shared memory per block bounded under `48 KiB`: verified up to `69x69` (1 channel), `41x41` (3 channels), and `35x35` (4 channels) under documented tile assumptions (opt-in dynamic shared memory > 48 KiB is not enabled; see [general_cuda_convolution.md](general_cuda_convolution.md)).

---

## 4. Verification Tiers and Reproduction

### Locally Verified on Host CPU (`-DENABLE_CUDA=OFF`)
- Clean Release/Debug build with zero warnings under `-Wall -Wextra -Wpedantic`.
- Latest full local test suite status (Phase 11.7.1, macOS M1): `144` discovered tests — `71` CPU/API/benchmark/stub tests passed, `73` CUDA tests skipped cleanly via `GTEST_SKIP()`, `0` failures.
- CLI smoke runs and CPU CSV benchmark sweeps recorded for all operations up through Phase 11.7 (`results/phase11_2` through `results/phase11_7`).

### Consolidated Verification on Kaggle NVIDIA Tesla T4 (`sm_75`, CUDA `13.0.88`, `-DENABLE_CUDA=ON`)
- **Environment**: Kaggle Notebooks (`--accelerator NvidiaTeslaT4`), **2x NVIDIA Tesla T4** (`CC 7.5`, `40` SMs each, `15360 MiB`), NVIDIA Driver `580.178.04`, CUDA `13.0.88`, `g++ 13.3.0`, `cmake 3.31.10`, OpenCV `4.6.0` (`libopencv-dev`), Ubuntu `24.04.4 LTS` ([verification_report.md](../results/kaggle_verification/verification_report.md), [env_info.txt](../results/kaggle_verification/env_info.txt), [gpu_info.txt](../results/kaggle_verification/gpu_info.txt)).
- **Build (`-j2`)**: `cmake -S . -B build -DENABLE_CUDA=ON -DBUILD_TESTS=ON` (`architectures: 75`) and `cmake --build build -j2` completed with zero errors ([cmake_configure.log](../results/kaggle_verification/cmake_configure.log), [build.log](../results/kaggle_verification/build.log)).
- **CTest & GoogleTest**: **`147 / 147` passed (`0` failed, `0` skipped, `96.03s`)** across all 11 test binaries (`0` skipped CUDA tests; see [ctest.log](../results/kaggle_verification/ctest.log) and [phase_tests_summary.json](../results/kaggle_verification/phase_tests_summary.json)).
- **CLI Parity (`38 / 38` checks passed)**: CPU vs. CUDA CLI `--verify` and image diff checks passed across Phases 10.4 and 11.1–11.7 ([cli_parity.log](../results/kaggle_verification/cli_parity.log), [cli_parity_summary.json](../results/kaggle_verification/cli_parity_summary.json)).
- **Benchmarks**: Focused Tesla T4 benchmark CSVs (`warmup=3`, `iterations=10`) saved under [results/kaggle_verification/benchmarks/](../results/kaggle_verification/benchmarks/).

### Earlier Colab Tesla T4 Profiling (`sm_75`, Phases 10.1–10.3.4)
- Detailed Nsight Compute (`ncu`, `585 MHz` locked SM clock) and Nsight Systems (`nsys`) traces plus CSV sweeps for `grayscale`, `brightness-contrast`, `gaussian-blur`, `sobel`, `sharpen`, and `ExecutionContext` reuse are preserved in `results/phase10_1/` through `results/phase10_3_4/`.

### Reproducing Verification on Other NVIDIA Architectures
When building and verifying on another GPU architecture (e.g., `sm_80` or `sm_89`):

1. Configure with `-DENABLE_CUDA=ON -DBUILD_TESTS=ON` (and optionally `-DCMAKE_CUDA_ARCHITECTURES=<cc>`).
2. Run `ctest --test-dir build --output-on-failure` and verify zero skipped/failed tests.
3. Run `./build/app/imgproc_cli --list-backends` and `./build/app/benchmark_runner --op <op> --backend all` sweeps.

---

## 5. Known Limitations

1. **Single-Threaded Context Affinity**: `ExecutionContext` is thread-safe only by isolation (one `ExecutionContext` per worker thread); sharing one instance concurrently without external locking is unsupported.
2. **Host Staging Overhead at High Resolution (`4K`) & Large Arrays**: Bounded `PinnedBuffer` (`64 MiB` cap) eliminates driver bounce overhead on PCIe DMA, but `ImageBuffer`/host `std::memcpy` staging occupies a significant share of end-to-end latency on memory-bound workloads at `3840x2160` (`cuda_memory_management.md`) and `16M`-float `reduction` (`bench_reduction_t4.csv`).
3. **Single-Stream Execution**: Pipelines reuse one stream per `ExecutionContext`; multi-stream tile pipelining / zero-copy host-pinned `ImageBuffer` ownership is outside current scope.
4. **Architecture & Profiling Coverage**: Hardware execution has been verified on **NVIDIA Tesla T4 (`sm_75`)**; Ampere (`sm_80`) / Ada (`sm_89`) targets and `nsys`/`ncu` kernel profiles for Phases 10.4 and 11.1–11.7 have not been executed in this verification run.
