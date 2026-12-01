# CUDA Parallel Histogram and Histogram Reduction (`compute_histogram`)

256-bin histogram primitive over `std::uint8_t` inputs producing exact `std::uint64_t` bin counts across a CPU reference backend, a direct global-atomic CUDA baseline backend, and a shared-memory per-block reduction CUDA backend integrated with `ExecutionContext`:

- **Public API, Distribution Generators, and Benchmarking**: [include/engine/histogram.hpp](../include/engine/histogram.hpp), [src/common/histogram.cpp](../src/common/histogram.cpp)
- **CPU Reference**: `Backend::Cpu` in [src/cpu/histogram.cpp](../src/cpu/histogram.cpp)
- **CUDA Baseline Kernel**: `Backend::CudaHistogramBaseline` in [src/cuda/kernels/histogram.cu](../src/cuda/kernels/histogram.cu)
- **CUDA Optimized Shared-Memory Kernel**: `Backend::CudaHistogramOpt` in [src/cuda/kernels/histogram_opt.cu](../src/cuda/kernels/histogram_opt.cu)
- **Host/Device Integration & CPU-Only Stubs**: [src/cuda/cuda_ops.cu](../src/cuda/cuda_ops.cu), [src/cuda/cuda_ops_stub.cpp](../src/cuda/cuda_ops_stub.cpp)

---

## 1. What a Histogram Is and Why It Matters in GPU Computing

For a byte array $x_0, x_1, \dots, x_{N-1}$ where each $x_i \in [0, 255]$, the 256-bin histogram computes:

$$H[b] = \sum_{i=0}^{N-1} [x_i = b], \quad b \in \{0, 1, \dots, 255\}$$

In GPU image processing and parallel algorithms, histograms are fundamental for contrast stretching / CLAHE, automatic thresholding (Otsu's method), CDF equalization (combined with prefix sum / scan), color quantization, and radix-sort bucket counting.

Every bin counter uses `std::uint64_t` (`unsigned long long` on CUDA device) so arrays exceeding `2^32 - 1` elements or heavily concentrated constant inputs never wrap a 32-bit counter, and `out_bins` always contains exactly `256` entries (`0` across all `256` bins when `count == 0`).

---

## 2. CPU Reference Algorithm (`Backend::Cpu`)

`engine::cpu::histogram` in [src/cpu/histogram.cpp](../src/cpu/histogram.cpp) runs a linear $O(N)$ pass:

1. **Argument validation**: Rejects `count > 0 && data == nullptr` (`InvalidArgument`) and checks 64-bit count headroom without touching `out_bins`.
2. **Fresh local accumulation**: Allocates a zero-initialized local `std::vector<std::uint64_t> bins(256, 0ULL)` and increments `bins[data[i]]` with explicit max-value guard before incrementing (`no silent counter wrap`).
3. **Alias and error safety**: Moves `out_bins = std::move(bins)` only after completion, ensuring caller output is always reset to `256` entries on success (including `count == 0`), left unmodified on failure, and safe even if `data` aliases bytes inside `out_bins`.

---

## 3. Global Atomic Baseline (`cuda-histogram-baseline`)

Implemented in [src/cuda/kernels/histogram.cu](../src/cuda/kernels/histogram.cu) and integrated through `histogram_cuda_baseline_impl` in [src/cuda/cuda_ops.cu](../src/cuda/cuda_ops.cu):

- **Execution pattern**: Zeroes `d_bins` (`256` x `unsigned long long` = `2048` bytes) with `cudaMemsetAsync` on launch and runs a 256-thread-per-block grid where each active thread executes `atomicAdd(&bins[input[i]], 1ULL)` directly against global memory.
- **Empty input handling**: `count == 0` returns immediately with `256` zeros and zero GPU timings without device allocations or kernel launches.
- **Memory model**: Allocates fresh per-call device buffers (`cudaMalloc`/`cudaFree`) and uses synchronous pageable `cudaMemcpy`.

---

## 4. Shared-Memory Optimized Implementation (`cuda-histogram-opt`)

Implemented in [src/cuda/kernels/histogram_opt.cu](../src/cuda/kernels/histogram_opt.cu) and integrated with `ExecutionContext` in [src/cuda/cuda_ops.cu](../src/cuda/cuda_ops.cu):

### Why Block Size `256` Is Used

Choosing `kOptHistogramBlockSize = 256` matches `kOptHistogramBins = 256` **1-to-1**:
- Every thread (`tid` in `[0, 255]`) initializes one shared bin (`s_hist[tid] = 0ULL;`) and merges one shared bin into global memory (`if (s_hist[tid] > 0ULL) atomicAdd(&global_bins[tid], s_hist[tid]);`) with zero extra stride loops.
- `256` threads/block yields `8` warps per block (`4` blocks/SM = `1024` threads/SM max occupancy on Tesla T4 `sm_75`) while keeping shared memory per block modest at `2048` bytes (`256 * sizeof(unsigned long long)`).
- Matches the repository's standard 1D block geometry across `reduction.cu` and `scan.cu`.

### Grid-Stride Accumulation, Barriers, and Non-Zero Global Merge

1. **Cooperative initialization**: `s_hist[tid] = 0ULL;` followed by `__syncthreads()` guarantees every block counter starts at zero before any element is read.
2. **Grid-stride loop (`grid_blocks = min(ceil(N / 256), 512)`)**: Consecutive threads read adjacent `uint8_t` bytes (unit-stride coalesced global reads) and update `__shared__ unsigned long long s_hist[bin]` with 64-bit shared-memory `atomicAdd`. Every thread executes the full loop bounds without early returns so partial final blocks still converge at the merge barrier.
3. **Barrier and non-zero merge**: After a second `__syncthreads()`, only bins with `local_count > 0ULL` issue a single `atomicAdd(&global_bins[tid], local_count)` per active bin per block.

---

## 5. Global Atomic Contention and Distribution Trade-offs

Histograms differ sharply from purely element-wise maps because global memory updates collide on data-dependent indices:

| Distribution | Baseline (`cuda-histogram-baseline`) | Shared-Memory Opt (`cuda-histogram-opt`) |
| :--- | :--- | :--- |
| **Uniform** (`256` spread bins) | `N` global atomicAdds distributed across `256` L2 lines | `N` distributed SMEM atomicAdds; at most `min(ceil(N/256), 512) * 256` global atomicAdds |
| **Skewed** (`~96.9%` in bin `42`) | Nearly all threads serialize on one global L2 cache line (`bins[42]`) | Intra-block serialization in SMEM; at most `512` total global `atomicAdd` updates on `bins[42]` |
| **Constant** (`100%` in bin `128`) | Extreme global atomic serialization (`N` serialized global `atomicAdd`s on one bin) | Empty bins (`255/256`) issue zero global atomics; still faces intra-block SMEM contention on bin `128` across `256` threads/block |

### Why Advanced Optimizations Are Deferred Here

`cuda-histogram-opt` limits each block to a single per-block shared-memory histogram before exploring warp-private replicas. For `Constant` or ultra-skewed inputs, intra-block shared atomics to one single bank (`s_hist[128]`) serialize warps relative to multi-replica warp-private schemes (`cuda-histogram-advanced`), while `Uniform` inputs benefit directly from reducing global `atomicAdd` operations per active bin to at most `<= 512` blocks (`6.61x` measured kernel speedup over `cuda-histogram-baseline` at `16M` elements on Tesla T4).

---

## 6. `ExecutionContext` Memory Reuse and Overflow/Stale-State Guarantees

- `ExecutionContext::Impl` ([src/cuda/cuda_ops.cu](../src/cuda/cuda_ops.cu)) manages reusable `d_histogram_in` (`DeviceBuffer<std::uint8_t>`) and `d_histogram_bins` (`DeviceBuffer<unsigned long long>`), freed cleanly inside `Impl::reset()`.
- Host staging reuses bounded `h_pinned_input` (`N` bytes) and `h_pinned_output` (`2048` bytes) with automatic pageable fallback when input exceeds `max_pinned_bytes_per_buffer` (`64 MiB`).
- Both `launch_histogram_baseline` and `launch_histogram_opt` clear `d_bins` on stream before counting so buffer reuse never leaks counts across consecutive calls.
- Output `out_bins` is populated only after GPU synchronization succeeds cleanly.

---

## 7. Benchmark Methodology and Local M1 CPU Verification

### Benchmark Setup
- Sizes swept: `{1024, 65536, 262144, 1048576, 4194304, 16777216}`
- Distributions swept: `Uniform` (SplitMix64-mixed byte stream across all `256` bins), `Skewed` (`~96.875%` concentrated in bin `42` + uniform tail across remaining indices), `Constant` (`100%` bin `128`)
- Throughput formula: `elements_per_sec = N / end_to_end_median_s`; `effective_gb_per_sec = (N * 1 + 256 * 8) / end_to_end_median_s / 1e9`.
- Warmup iterations (`3`) are excluded from measured statistics (`10` iterations) via `engine::run_benchmark_iterations`. Kernel-only time (`GpuTimer` on CUDA) and host wall-clock end-to-end time are tracked and reported strictly separately.

### NVIDIA Tesla T4 GPU Verification & Local Apple M1 Verification

On Kaggle NVIDIA Tesla T4 (`sm_75`, CUDA `13.0.88`, `-DENABLE_CUDA=ON`), `test_histogram` passed **`9 / 9`** tests (`0` skipped; [test_histogram.log](../results/kaggle_verification/phase_tests/test_histogram.log)), CLI `--verify` passed with `mismatches=0` across `uniform`, `skewed`, and `constant`, and benchmark CSVs (`warmup=3`, `iter=10`) are stored in [bench_histogram_t4.csv](../results/kaggle_verification/benchmarks/bench_histogram_t4.csv). Earlier local Apple M1 (`-DENABLE_CUDA=OFF`) build/test verification is preserved under [results/phase11_4/](../results/phase11_4):
- **Build ([local_m1_build.log](../results/phase11_4/local_m1_build.log))**: Clean compilation under AppleClang 21.0.0 (`-DENABLE_CUDA=OFF -DBUILD_TESTS=ON`, default CMake build type, zero errors or warnings).
- **CTest suite ([local_m1_ctest.log](../results/phase11_4/local_m1_ctest.log))**: `120` registered tests total: `61` CPU and foundation tests passed (including all `5` `CpuHistogramTest` cases and updated `EnumParsingTest` / `ProcessorDispatchTest`), `59` CUDA tests skipped cleanly via `GTEST_SKIP()` (including the `3` `CudaHistogramParityTest` cases), and `0` failed.
- **CLI verification ([local_m1_cli_smoke.log](../results/phase11_4/local_m1_cli_smoke.log))**: Verified `--list-backends`, `--op histogram --backend cpu` across `uniform`, `skewed`, `constant`, `--values 0,1,1,255 --all-bins --verify`, `--count 0 --verify`, invalid `--values`/`--distribution` errors, `cuda-histogram-baseline`/`cuda-histogram-opt` `BackendUnavailable` stubs, and prior-phase `scan`/`matmul`/`reduction` CLI checks.

### Local Apple M1 CPU Benchmark Results

Measured under default CMake build settings (`-DENABLE_CUDA=OFF -DBUILD_TESTS=ON`, no explicit `CMAKE_BUILD_TYPE`, `warmup=3`, `iterations=10`). Full output and raw CSV are in [local_m1_histogram_benchmark.log](../results/phase11_4/local_m1_histogram_benchmark.log) and [histogram_benchmarks_m1_cpu.csv](../results/phase11_4/histogram_benchmarks_m1_cpu.csv):

| Distribution | $N$ | Median (ms) | Min (ms) | Max (ms) | Avg (ms) | Throughput (Melem/s) | Effective BW (GB/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `uniform` | `1024` | `0.0075` | `0.0075` | `0.0090` | `0.0077` | `135.78` | `0.4073` |
| `uniform` | `65536` | `0.3239` | `0.2967` | `0.3467` | `0.3208` | `202.36` | `0.2087` |
| `uniform` | `262144` | `1.0881` | `1.0861` | `1.2640` | `1.1301` | `240.93` | `0.2428` |
| `uniform` | `1048576` | `4.0006` | `3.9233` | `4.0323` | `3.9936` | `262.10` | `0.2626` |
| `uniform` | `4194304` | `16.0360` | `15.8370` | `16.2631` | `16.0391` | `261.55` | `0.2617` |
| `uniform` | `16777216` | `64.1570` | `63.3406` | `64.7865` | `64.1860` | `261.50` | `0.2615` |
| `skewed` | `1024` | `0.0057` | `0.0057` | `0.0057` | `0.0057` | `179.40` | `0.5382` |
| `skewed` | `65536` | `0.2471` | `0.2455` | `0.2531` | `0.2477` | `265.24` | `0.2735` |
| `skewed` | `262144` | `0.9848` | `0.9771` | `1.0791` | `0.9948` | `266.19` | `0.2683` |
| `skewed` | `1048576` | `3.9817` | `3.9482` | `4.0907` | `4.0043` | `263.35` | `0.2639` |
| `skewed` | `4194304` | `16.0889` | `15.8586` | `16.2705` | `16.0832` | `260.70` | `0.2608` |
| `skewed` | `16777216` | `64.1116` | `63.6786` | `67.5948` | `64.4376` | `261.69` | `0.2617` |
| `constant` | `1024` | `0.0057` | `0.0057` | `0.0058` | `0.0057` | `179.37` | `0.5381` |
| `constant` | `65536` | `0.2475` | `0.2455` | `0.2648` | `0.2493` | `264.75` | `0.2730` |
| `constant` | `262144` | `1.0042` | `0.9775` | `1.0637` | `1.0092` | `261.05` | `0.2631` |
| `constant` | `1048576` | `3.9588` | `3.9225` | `4.0463` | `3.9682` | `264.87` | `0.2654` |
| `constant` | `4194304` | `16.1696` | `15.9299` | `16.2860` | `16.1669` | `259.39` | `0.2595` |
| `constant` | `16777216` | `64.4884` | `63.6614` | `65.1894` | `64.4691` | `260.16` | `0.2602` |

Kaggle NVIDIA Tesla T4 results (`16,777,216` elements, `warmup=3`, `iter=10`, [bench_histogram_t4.csv](../results/kaggle_verification/benchmarks/bench_histogram_t4.csv)):
- `uniform`: `cuda-histogram-baseline` `11.0735 ms` E2E (`6.5080 ms` kernel) vs `cuda-histogram-opt` `5.0598 ms` E2E (**`0.9846 ms`** kernel, `6.61x` kernel speedup; `cpu` `129.0577 ms`).
- `skewed`: `cuda-histogram-baseline` `28.5502 ms` E2E (`24.0100 ms` kernel) vs `cuda-histogram-opt` `14.4115 ms` E2E (`9.3473 ms` kernel; `cpu` `130.3715 ms`).
- `constant`: `cuda-histogram-baseline` `24.8757 ms` E2E (`20.5568 ms` kernel) vs `cuda-histogram-opt` `15.2044 ms` E2E (`9.7553 ms` kernel; `cpu` `129.9819 ms`).

---

## 8. CLI and Benchmark Commands

```bash
# Build CPU-only locally on Apple M1
cmake -S . -B build -DENABLE_CUDA=OFF -DBUILD_TESTS=ON
cmake --build build -j4
ctest --test-dir build --output-on-failure

# List registered backends
./build/app/imgproc_cli --list-backends

# Run deterministic CPU histogram with verification
./build/app/imgproc_cli --op histogram --backend cpu --count 1048576 --verify

# Test skewed / constant / explicit values / full 256-bin display
./build/app/imgproc_cli --op histogram --backend cpu --distribution skewed --count 65536 --verify
./build/app/imgproc_cli --op histogram --backend cpu --distribution constant --count 65536 --verify
./build/app/imgproc_cli --op histogram --backend cpu --values 0,1,1,255 --all-bins --verify

# Benchmark all 3 distributions across all 6 sizes
./build/app/benchmark_runner \
  --op histogram \
  --backend all \
  --distribution all \
  --warmup 3 \
  --iterations 10 \
  --csv results/phase11_4/histogram_benchmarks_m1_cpu.csv
```
