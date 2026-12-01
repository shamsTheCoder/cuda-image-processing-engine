# CUDA Profiling and Performance Analysis Guide

This guide explains how GPU performance is measured and analyzed in `cuda-image-processing-engine`, what each profiling tool reports, and how to reproduce the baseline measurements collected on the NVIDIA Tesla T4.

## 1. Why Profiling Is Necessary

Writing a working CUDA kernel is only the first step. Without profiling, it is easy to optimize the wrong part of a program. For example:

- A kernel might finish in 0.1 milliseconds, yet total execution takes 2.6 milliseconds because copying data over PCIe and allocating GPU memory take most of the time.
- A convolution kernel might have zero DRAM bottleneck yet run slowly because every thread issues uncoalesced 3-byte memory reads that saturate the L1/TEX cache.
- First-iteration measurements can be misleadingly slow if lazy CUDA driver context initialization is mixed with steady-state runs.

Profiling replaces guesswork with concrete measurements across both host orchestration and GPU hardware execution.

## 2. Core Timing Concepts

### End-to-End Latency vs. Kernel Execution Time

In `cuda-image-processing-engine`, there are three distinct timing scopes:

1. **Kernel-only time (`kernel_ms`)**: Measures how long the GPU takes to execute the kernel itself once input bytes already sit in GPU global memory. Measured with `cudaEventRecord` before and after the kernel launch, followed by `cudaEventSynchronize`.
2. **CUDA total time (`total_ms`)**: Measured on the host with `std::chrono::steady_clock` around `DeviceBuffer::allocate` (`cudaMalloc`), H2D `cudaMemcpy`, kernel execution, D2H `cudaMemcpy`, `DeviceBuffer::free` (`cudaFree`), and `GpuTimer` event creation/destruction inside `src/cuda/cuda_ops.cu`.
3. **End-to-end latency (`min_ms` .. `median_ms`)**: Measured in `src/common/benchmark.cpp` around the full `engine::process_image()` call, including input validation, CUDA device query (`query_cuda_devices`), host `ImageBuffer::create`, and all CUDA total work.

Comparing CPU end-to-end time directly against GPU kernel-only time is misleading because kernel-only time omits PCIe transfers and device allocation. Fair CPU vs. GPU comparison uses **End-to-End Speedup** (`CPU median_ms / CUDA median_ms`), while **Kernel Share** (`100 * kernel_ms / total_ms`) shows how much of GPU time is actually spent computing.

### Host-to-Device (H2D) and Device-to-Host (D2H) Transfers

Discrete GPUs such as the NVIDIA Tesla T4 communicate with host CPU RAM across the PCIe bus (PCIe Gen3 x16 on this T4 instance).

- **H2D (`h2d_ms`)**: Copies the input `ImageBuffer` from host RAM to GPU global memory (`cudaMemcpyHostToDevice`).
- **D2H (`d2h_ms`)**: Copies the processed output `ImageBuffer` from GPU memory back to host RAM (`cudaMemcpyDeviceToHost`).

Note that standard `std::vector<uint8_t>` allocations reside in **pageable** host memory. During `cudaMemcpy`, the CUDA driver must copy pageable buffers through an internal pinned staging buffer, reducing effective PCIe throughput compared to page-locked (pinned) host memory.

### Memory Allocation and Kernel Launch Overhead

- **Memory allocation overhead**: Every baseline call allocates fresh device buffers (`cudaMalloc`) and frees them (`cudaFree`) before returning. At small and medium image sizes, allocation and deallocation overhead is comparable to or larger than simple element-wise kernels.
- **Kernel launch overhead**: Launching a CUDA kernel from the CPU (`cudaLaunchKernel`) carries tens of microseconds of driver submission latency. On `grayscale` at 640x480, kernel launch and event synchronization overhead rival the kernel execution time itself.
- **Lazy CUDA initialization**: The very first CUDA runtime call in a process triggers CUDA context initialization and module loading. In our Nsight Systems runs, the first `cudaEventCreate` call absorbed roughly 175 to 215 ms of one-time initialization, which is why warmup iterations (`--warmup 3`) are required before measuring steady-state latency.

### CUDA Event Timing (`GpuTimer`)

Our `engine::cuda::GpuTimer` (`src/cuda/include/gpu_timer.cuh`) wraps `cudaEventCreate`, `cudaEventRecord`, `cudaEventSynchronize`, and `cudaEventElapsedTime`:

- CUDA events are recorded directly into the GPU command stream, so they measure GPU-side intervals accurately without host sleep/timer jitter.
- Calling `cudaEventSynchronize(stop_)` forces the CPU to wait until the GPU reaches that event. In the baseline implementation, this happens three times per `process_image()` call (after H2D, after kernel, and after D2H), acting as full synchronization barriers between stages.

## 3. Profiling Tools Overview

### `nvidia-smi` (System Management Interface)

Reports GPU hardware state, driver version, CUDA version, temperature, power draw, memory capacity, PCIe link width/generation, and running GPU processes. Use it first to confirm device health and clock/memory specifications.

### NVIDIA Nsight Systems (`nsys`)

System-wide timeline profiler that traces CPU threads, CUDA runtime/driver API calls (`cudaMalloc`, `cudaMemcpy`, `cudaLaunchKernel`, `cudaEventSynchronize`), GPU kernel durations, and PCIe memory transfers over time.

- **Best for finding**: Host-side bottlenecks, cold-start initialization, excessive synchronization, `cudaMalloc`/`cudaFree` costs, and transfer-vs-compute gaps.

### NVIDIA Nsight Compute (`ncu`)

Detailed kernel-level hardware performance profiler that replays individual kernel launches to collect SM, cache, memory, warp, and instruction counters.

- **Best for finding**: Whether a kernel is memory-bound, cache-bound, compute-bound, or latency-bound; uncoalesced memory access patterns; register pressure; and achieved occupancy.
- **Important note on clocks**: By default, `ncu` locks the GPU SM clock to a fixed base frequency (585 MHz on this T4) for deterministic hardware counter replay, so absolute kernel duration inside `ncu` is longer than normal boosted runtime execution (`kernel_ms` in `benchmark_runner`).

## 4. Key GPU Hardware Concepts

- **GPU Occupancy**: Ratio of active warps on a Streaming Multiprocessor (SM) to the maximum warps supported by that SM (32 warps/SM on Turing CC 7.5 when limited by warp/block slots at 256 threads/block). *Collected in Phase 10.1 via `ncu --set detailed`.*
  - **Theoretical occupancy** is determined statically by block size (256 threads = 8 warps), registers per thread, and shared memory per block.
  - **Achieved occupancy** is measured dynamically during execution and can be lower due to tail effects or block scheduling.
- **Memory Bandwidth and Cache Hierarchy**:
  - **DRAM throughput** measures off-chip GPU memory (GDDR6) bandwidth utilization.
  - **L1/TEX and L2 cache hit rates / throughput** show whether global memory reads reuse cached lines or hit hardware cache-pipe limits.
  - **Coalescing**: Threads in a 32-thread warp execute memory instructions together. When threads read contiguous aligned addresses, the hardware serves them in minimal 32-byte memory sectors. Strided 3-byte BGR accesses per thread cause **excessive sectors** (uncoalesced accesses). *All throughput, hit-rate, and excessive-sector metrics were collected in Phase 10.1.*
- **Warp Execution**:
  - A **warp** is a group of 32 threads executing in lockstep (SIMT).
  - **Branch efficiency**: Percentage of non-divergent branches across warp threads. Our baseline kernels achieved 100% branch efficiency (`Avg. Divergent Branches = 0`) on 1920x1080 inputs. *Collected in Phase 10.1.*
  - **Warp stall reasons and scheduler issue statistics** (conceptual in this phase): Show *why* eligible warps wait (such as long scoreboard memory dependencies, barrier waits, or math pipe busy). Collecting full warp-stall breakdowns requires `ncu --set full` (not run in Phase 10.1, where `--set detailed` was used).

## 5. Collected Metrics vs. Conceptual Metrics in Phase 10.1

To keep analysis strictly factual:

- **Actually collected on Tesla T4**:
  - Hardware specs and clock/PCIe limits via `nvidia-smi`.
  - End-to-end, H2D, kernel-only, D2H, and CUDA total timings across 4 resolutions for all 5 operations via `benchmark_runner`.
  - CUDA API call counts/durations (`cudaEventCreate`, `cudaMalloc`, `cudaFree`, `cudaMemcpy`, `cudaLaunchKernel`, `cudaEventSynchronize`), kernel sums, and memcpy sums via `nsys profile --stats=true`.
  - Kernel hardware counters (SM throughput, DRAM throughput, L1/TEX & L2 hit rates and throughput, IPC, registers/thread, theoretical and achieved occupancy, branch efficiency, and uncoalesced excessive sectors) via `ncu --set detailed`.
- **Scope note (Phase 10.1 baseline traces)**:
  - Per-reason warp stall breakdowns (`Scheduler Statistics` and `Warp State Statistics`, requiring `ncu --set full`) were not collected in Phase 10.1, where `--set detailed` was used; `lg_throttle`, `mio_throttle`, and barrier stall counts were collected later in Phases 10.3.1–10.3.4 (`results/phase10_3_*/`).
  - Asynchronous stream and pinned-memory timeline traces (`nsys`) are covered separately in [cuda_memory_management.md](cuda_memory_management.md) and `results/phase10_2/`.

## 6. Reproducible Commands (Phase 10.1 Colab Tesla T4 Record)

Commands below reflect the Phase 10.1 Colab T4 environment (`/usr/local/cuda/bin/` toolchain paths); on other hosts, invoke `nvcc`, `nsys`, and `ncu` from `PATH` and see [release_guide.md](release_guide.md) for current build targets.

### Environment Inspection

```bash
nvidia-smi
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,clocks.max.sm,clocks.max.mem,pcie.link.gen.max,pcie.link.width.max --format=csv
/usr/local/cuda/bin/nvcc --version
/usr/local/bin/nsys --version
/usr/local/cuda/bin/ncu --version
```

### Build with CUDA Enabled (sm_75 for Tesla T4)

```bash
cmake -S . -B build -DENABLE_CUDA=ON -DBUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j4
```

### Baseline Benchmarks (All 5 Operations, 4 Resolutions)

```bash
./build/app/benchmark_runner --op grayscale --backend all --warmup 3 --iterations 10 --sizes 640x480,1280x720,1920x1080,3840x2160 --csv results/phase10_1/benchmark_grayscale_t4.csv
./build/app/benchmark_runner --op brightness-contrast --backend all --warmup 3 --iterations 10 --sizes 640x480,1280x720,1920x1080,3840x2160 --brightness 15 --contrast 1.2 --csv results/phase10_1/benchmark_brightness_contrast_t4.csv
./build/app/benchmark_runner --op gaussian-blur --backend all --warmup 3 --iterations 10 --sizes 640x480,1280x720,1920x1080,3840x2160 --kernel-size 5 --sigma 1.0 --csv results/phase10_1/benchmark_gaussian_blur_t4.csv
./build/app/benchmark_runner --op sharpen --backend all --warmup 3 --iterations 10 --sizes 640x480,1280x720,1920x1080,3840x2160 --amount 1.0 --kernel-size 5 --sigma 1.0 --csv results/phase10_1/benchmark_sharpen_t4.csv
./build/app/benchmark_runner --op sobel --backend all --warmup 3 --iterations 10 --sizes 640x480,1280x720,1920x1080,3840x2160 --csv results/phase10_1/benchmark_sobel_t4.csv
```

### Nsight Systems Timeline and API Summary

```bash
# Cold-start single CLI invocation (captures lazy CUDA context initialization)
/usr/local/bin/nsys profile --stats=true -o nsys_cold_grayscale --force-overwrite=true \
  ./build/app/imgproc_cli --op grayscale --backend cuda-baseline --input input_1080p.png --output /tmp/cli_gray.png

# Steady-state 1080p benchmark run (3 warmup + 10 measured iterations)
/usr/local/bin/nsys profile --stats=true -o nsys_sobel_1080p --force-overwrite=true \
  ./build/app/benchmark_runner --op sobel --backend cuda-baseline --warmup 3 --iterations 10 --sizes 1920x1080
```

### Nsight Compute Kernel Hardware Profiling

```bash
# Collect detailed hardware counters into a .ncu-rep report file
/usr/local/cuda/bin/ncu --set detailed -o ncu_sobel_1080p -f \
  ./build/app/imgproc_cli --op sobel --backend cuda-baseline --input input_1080p.png --output /tmp/ncu_sobel.png

# Print formatted report or export raw metric CSV from the saved report
/usr/local/cuda/bin/ncu --import ncu_sobel_1080p.ncu-rep
/usr/local/cuda/bin/ncu --import ncu_sobel_1080p.ncu-rep --page raw --csv > ncu_sobel_1080p_raw.csv
```

## 7. How to Interpret a Profiling Report

1. **Start with Nsight Systems (`nsys`)** before reading kernel counters:
   - Check `cuda_api_sum`: Are `cudaMalloc`, `cudaFree`, `cudaMemcpy`, or `cudaEventSynchronize` taking more time than kernel execution? If yes, optimizing kernel math alone cannot deliver large end-to-end speedups.
   - Check `cuda_gpu_kern_sum` vs. `cuda_gpu_mem_time_sum`: Compare total GPU compute time against total PCIe H2D + D2H transfer time.
2. **Inspect Nsight Compute (`ncu`) per kernel** once the kernel itself represents a significant share of runtime:
   - Look at **GPU Speed Of Light Throughput**: Compare `Compute (SM) Throughput %`, `Memory Throughput %`, `DRAM Throughput %`, and `L1/TEX Cache Throughput %`.
   - Look at **Source Counters / Excessive Sectors**: High excessive sector percentages (for example 71% to 78% in our BGR baseline kernels) point directly to uncoalesced global memory access patterns.
   - Look at **Launch Statistics and Occupancy**: Check `Registers Per Thread` and `Achieved Occupancy %`. Low occupancy alongside high register count suggests register pressure; high L1/TEX throughput (`>90%`) with low DRAM throughput (`<15%`) indicates redundant neighborhood reads hammering the L1/TEX pipeline (a prime candidate for shared memory tiling or separable passes).
