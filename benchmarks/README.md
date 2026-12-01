# Benchmarking Infrastructure

This document explains how benchmarking works in `cuda-image-processing-engine`, what each reported measurement covers, and how to compare CPU and CUDA grayscale execution accurately.

## Running Benchmarks

Build the project first (`-DENABLE_CUDA=OFF` on CPU-only systems such as Apple M1, or `-DENABLE_CUDA=ON` on NVIDIA CUDA systems):

```bash
cmake -S . -B build -DENABLE_CUDA=ON -DBUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j2
```

Run the standard resolution sweep (`640x480`, `1280x720`, `1920x1080`, `3840x2160`) across all available backends and export results to CSV:

```bash
./build/app/benchmark_runner \
  --op grayscale \
  --backend all \
  --warmup 3 \
  --iterations 10 \
  --csv results.csv
```

Useful options:

- `--op grayscale | brightness-contrast | gaussian-blur | sharpen | sobel | grayscale-brightness-contrast | reduction | matmul | scan | histogram | convolution | resize` - operation to benchmark
- `--backend cpu | cuda-baseline | cuda-opt | cuda-sep | cuda-shared | cuda-sobel-shared | cuda-sharp-opt | cuda-pipeline | cuda-matmul-opt | cuda-scan-baseline | cuda-scan-opt | cuda-histogram-baseline | cuda-histogram-opt | cuda-histogram-advanced | cuda-convolution-baseline | cuda-convolution-shared | cuda-resize-baseline | cuda-resize-opt | cuda | all` - backend selection (`all` runs CPU alongside every CUDA backend registered for the selected `--op`; `cuda` runs available GPU backends)
- `--warmup N` - untimed iterations executed before recording begins (default: `3`)
- `--iterations N` - measured iterations included in statistics (default: `10`)
- `--no-pinned` - disable pinned host staging in `cuda-opt` (forces pageable async transfers)
- `--brightness VAL` - brightness offset for `brightness-contrast` (default: `0.0`)
- `--contrast VAL` - contrast multiplier `>= 0` for `brightness-contrast` (default: `1.0`)
- `--kernel-size N` - Gaussian kernel size `{3, 5, 7}` for `gaussian-blur` / `sharpen` (default: `5`)
- `--sigma VAL` - Gaussian sigma `> 0` for `gaussian-blur` / `sharpen` (default: `1.0`)
- `--tile MODE` - shared-memory tile config `{auto, 16x16, 32x8, 32x16}` for `cuda-shared`, `cuda-sobel-shared`, and `cuda-sharp-opt` (default: `auto`)
- `--amount VAL` - sharpening strength `>= 0` for `sharpen` (default: `1.0`)
- `--sizes 640x480,1280x720,...` - custom comma-separated dimensions using identical deterministic BGR inputs on CPU and CUDA
- `--input path/to/image.png` - benchmark a specific image file instead of the resolution sweep
- `--csv path/to/output.csv` - export aggregated statistics as CSV

## Metrics Explained

Every benchmark run executes the same input image repeatedly across `measured_iterations` runs and reports:

- **min_ms / max_ms**: Fastest and slowest measured end-to-end execution times in milliseconds.
- **avg_ms**: Arithmetic mean of end-to-end execution times across all measured iterations.
- **median_ms**: Middle value of sorted end-to-end execution times (average of the two middle values for an even iteration count). Median is less sensitive to isolated OS scheduling spikes than the mean.
- **stddev_ms**: Sample standard deviation (`sqrt(sum((x_i - avg)^2) / (N - 1))` for `N > 1`, or `0.0` for `N = 1`), showing run-to-run variability.
- **h2d_ms**: Median CUDA event time to copy the input image from pageable host RAM to GPU global memory (`cudaMemcpyHostToDevice`). Reported as `0` for CPU runs.
- **kernel_ms**: Median CUDA event time spent executing the GPU kernel itself. Measured between `cudaEventRecord` start/stop events with `cudaEventSynchronize(stop)` so GPU execution is guaranteed complete. Reported as `0` for CPU runs.
- **d2h_ms**: Median CUDA event time to copy the output image from GPU memory back to host RAM (`cudaMemcpyDeviceToHost`). Reported as `0` for CPU runs.
- **total_ms**: For CUDA runs, median host wall-clock time covering GPU allocation (`cudaMalloc`), H2D copy, kernel launch, D2H copy, and cleanup (`cudaFree`). For CPU runs, median CPU execution time.

## Why Warm-Up Iterations Are Necessary

The very first CUDA call in a process triggers lazy CUDA context initialization, driver module loading, and memory setup, which can add tens or hundreds of milliseconds to the initial call. Similarly, CPU runs populate instruction and data caches on early iterations. Running untimed warm-up iterations first ensures the measured runs reflect steady-state performance instead of one-time startup costs.

## Kernel-Only Time vs. End-to-End Time

A common pitfall in GPU benchmarking is comparing CUDA kernel-only time (`kernel_ms`) directly against CPU wall-clock time:

- **Kernel-only time (`kernel_ms`)** measures pure compute and GPU global-memory bandwidth once data already resides on the device. It isolates how fast the kernel itself scales with image size.
- **CUDA Total time (`total_ms`)** adds `cudaMalloc`, PCIe Host-to-Device transfer (`h2d_ms`), Device-to-Host transfer (`d2h_ms`), and `cudaFree`.
- **End-to-End time (`min_ms..stddev_ms`)** wraps the full `engine::process_image()` call, including backend validation and host output buffer allocation.

For memory-light operations like grayscale conversion (`3 bytes in, 1 byte out` with minimal arithmetic per pixel), PCIe transfers and per-call `cudaMalloc`/`cudaFree` often take longer than the kernel itself at small or medium resolutions. Comparing both kernel-only time and end-to-end time exposes transfer and staging bottlenecks across both `cuda-baseline` (per-call allocation and synchronous pageable transfers) and `ExecutionContext`-backed backends (device/pinned buffer reuse on an explicit stream).

## Interpreting CPU vs. CUDA Performance

- **Use end-to-end speedup for fair CPU vs. GPU comparison**: Both `cpu` and `cuda-baseline` end-to-end timings measure full `engine::process_image()` execution (buffer allocation + processing). Dividing CPU end-to-end time by CUDA kernel-only time is intentionally avoided because GPU kernel-only time excludes PCIe transfers (`h2d_ms`, `d2h_ms`) and device memory allocation.
- Expect **kernel-only time** (`kernel_ms`) to stay small and scale cleanly across `640x480` -> `3840x2160` as more pixels occupy GPU warps.
- Expect **GPU kernel share of CUDA total** to be modest on element-wise operations because per-invocation `cudaMalloc`/`cudaFree` and pageable PCIe transfers dominate wall-clock GPU time.
- As image resolution grows toward `1920x1080` and `3840x2160`, fixed launch overhead amortizes better across the workload.
- Always compare CPU and CUDA using the exact same input dimensions, channel count, filter parameters, warm-up count, and iteration count.

## CSV Schema

Basic image-filter CSV exports (`grayscale`, `brightness-contrast`, `sharpen`, `sobel`, `grayscale-brightness-contrast`, and baseline 1-pass `gaussian-blur`) contain the 16 columns below; two-pass separable `gaussian-blur`, `resize`, `convolution`, `reduction`, `matmul`, `scan`, and `histogram` add operation-specific parameter/throughput or pass-timing columns:

`operation,backend,width,height,channels,warmup_iterations,measured_iterations,min_ms,max_ms,avg_ms,median_ms,stddev_ms,h2d_ms,kernel_ms,d2h_ms,total_ms`
