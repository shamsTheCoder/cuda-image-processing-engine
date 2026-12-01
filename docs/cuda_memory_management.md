# CUDA Memory Management and Asynchronous Execution

This guide explains the GPU memory management architecture and asynchronous execution pipeline implemented in the `cuda-opt` backend (`src/cuda/cuda_ops.cu`, `src/cuda/include/device_buffer.cuh`, `src/cuda/include/pinned_buffer.cuh`, `src/cuda/include/cuda_stream.cuh`, and `include/engine/execution_context.hpp`).

## 1. Cost of `cudaMalloc` and `cudaFree`

In the `cuda-baseline` backend, every `process_image()` invocation calls `cudaMalloc` before processing and `cudaFree` before returning:

- `cudaMalloc` and `cudaFree` interact with the GPU memory allocator and OS/driver page tables, frequently introducing tens to hundreds of microseconds of host-side latency per call and causing implicit device synchronization when allocations/deallocations alter memory mappings.
- Phase 10.1 Nsight Systems traces on the Tesla T4 showed that for lightweight pixel kernels (such as `grayscale` and `brightness-contrast`), per-call `cudaMalloc` and `cudaFree` overhead is comparable to or larger than the GPU kernel execution time itself.

## 2. Device Buffer Reuse (`ExecutionContext` & `DeviceBuffer`)

To eliminate repeated `cudaMalloc`/`cudaFree` calls across frames or repeated calls, `ExecutionContext` holds persistent `DeviceBuffer<T>` allocations (`d_input`, `d_output`, `d_weights`):

- **High-water-mark growth**: `DeviceBuffer::ensure_capacity(required_count)` checks whether `capacity_ >= required_count`. If yes, it updates logical `count_` and returns immediately with **zero CUDA runtime calls**.
- **No unnecessary shrinking**: When processing a smaller image after a larger one, existing device capacity is preserved rather than freed and reallocated, avoiding allocation churn when image sizes vary.
- **Growth safety**: If a larger image arrives, the smaller buffer is freed cleanly before `cudaMalloc` allocates the larger size. If `cudaMalloc` fails (out of memory), `DeviceBuffer` remains in a clean empty state (`ptr_ == nullptr`, `capacity_ == 0`), the caller's `output` buffer stays unmodified, and an error `Status` is returned.

## 3. Pageable vs. Pinned Host Memory (`cudaMallocHost` / `cudaFreeHost`)

Standard C++ allocations such as `std::vector<uint8_t>` reside in **pageable** host memory (virtual memory pages that the OS can swap or move):

- **Pageable transfers**: GPU DMA engines require fixed physical addresses. When `cudaMemcpy` or `cudaMemcpyAsync` copies from pageable host memory, the CUDA driver must copy bytes through an internal pinned bounce buffer on the host, adding CPU overhead and reducing effective PCIe transfer bandwidth.
- **Pinned (page-locked) host memory**: Allocated with `cudaMallocHost` and freed with `cudaFreeHost` (wrapped by `engine::cuda::PinnedBuffer<T>`). The OS locks those virtual pages in physical RAM so the GPU DMA engine transfers directly over PCIe at higher sustained bandwidth.

### Bounded Pinned Memory and Tradeoffs

Pinning host memory is not free:

1. **System RAM pressure**: Pinned pages cannot be paged out by the OS, so unbounded pinning can starve the host operating system or fail with `cudaErrorMemoryAllocation`. `ExecutionContextOptions::max_pinned_bytes_per_buffer` bounds each pinned staging buffer (default 64 MiB). Requests exceeding this limit automatically fall back to ordinary pageable host memory without error.
2. **CPU staging copy tradeoff**: Because `ImageBuffer::data` is a normal pageable `std::vector<uint8_t>`, `cuda-opt` performs a host-to-host `std::memcpy` between `ImageBuffer` and `PinnedBuffer` on H2D/D2H. Whether staging + faster DMA beats direct pageable `cudaMemcpyAsync` depends on CPU memory bandwidth versus PCIe DMA throughput and must be benchmarked directly rather than assumed. (Use `--no-pinned` in `benchmark_runner` or `ExecutionContextOptions::enable_pinned_memory = false` to compare both paths.)
3. **Cold-start cost**: `cudaMallocHost` is significantly slower than `cudaMalloc` on first allocation. Pinned staging pays off only when an `ExecutionContext` is **reused** across multiple frames, never on a one-off single call.

## 4. Synchronous vs. Asynchronous Transfers and CUDA Streams

### Synchronous Baseline (`cuda-baseline`)

In `cuda-baseline`:
- H2D uses synchronous `cudaMemcpy`.
- Kernels launch on the default stream (`nullptr`).
- `GpuTimer` calls `cudaEventSynchronize` after H2D, after the kernel, and after D2H (3 host-blocking barriers per image), plus creates/destroys `cudaEvent_t` objects on every call.

### Asynchronous Stream Pipeline (`cuda-opt`)

In `cuda-opt`, each `ExecutionContext` owns one `CudaStream` wrapper (`cudaStreamCreate` / `cudaStreamDestroy`) and persistent timing events:

1. `cudaMemcpyAsync(..., cudaMemcpyHostToDevice, stream)` queues H2D on the context stream.
2. Any filter weights copy similarly via `cudaMemcpyAsync(..., stream)`.
3. The processing kernel launches asynchronously on the same stream: `kernel<<<grid, block, 0, stream>>>(...)`.
4. `cudaMemcpyAsync(..., cudaMemcpyDeviceToHost, stream)` queues D2H on the same stream.
5. **Single synchronization point**: Only one `cudaStreamSynchronize(stream)` occurs at the end before the host copies/returns `output`.

Because CUDA guarantees strict FIFO execution order within a single stream, H2D finishes before the kernel starts, and the kernel finishes before D2H starts, without needing intermediate CPU stalls between stages. Single-image single-stream execution removes host/driver bubbles between stages rather than overlapping independent images; multi-stream concurrent execution is only added if a measured multi-frame pipeline justifies the added memory and complexity.

## 5. Resource Ownership, Lifetime, and Thread Safety

- **No hidden global state**: The engine holds zero global mutable device/pinned buffers.
- **Explicit RAII ownership**: `ExecutionContext` owns its `CudaStream`, `DeviceBuffer`s, `PinnedBuffer`s, and `GpuTimer`s via PIMPL, freeing all resources automatically on destruction or deterministically via `ExecutionContext::reset()`.
- **Safe stream destruction**: Both `CudaStream::destroy()` and `~CudaStream()` synchronize the stream before calling `cudaStreamDestroy`, ensuring GPU work cannot outlive freed buffers.
- **Thread safety guarantee**: A single `ExecutionContext` instance is **not thread-safe** for concurrent calls without external locking. However, independent threads can safely construct and use separate `ExecutionContext` instances concurrently with zero shared mutable state.
- **Context-free fallback**: Calling the 6-argument `process_image(..., Backend::CudaOptimized)` without an `ExecutionContext` constructs a short-lived local `ExecutionContext` for that call, preserving thread safety while letting multi-frame callers pass a persistent `ExecutionContext` via the 7-argument overload.

## 6. Measured Tesla T4 Findings (Phase 10.2)

- **Device & pinned reuse (`nsys`, 13 calls at `1920x1080`)**: `cudaMalloc` / `cudaFree` dropped from `26` calls (`39` for weighted filters) in `cuda-baseline` to `2` calls (`3` for weighted filters) once during warmup/teardown in `cuda-opt`. Zero allocations occurred during steady-state measured iterations.
- **PCIe DMA vs. CPU staging tradeoff**: Pinned staging reduced GPU H2D transfer time at `1920x1080` from `~1.28 to 1.34 ms` down to `~0.52 to 0.55 ms` (~2.5x faster DMA), and improved end-to-end latency across `640x480` to `1920x1080` (`1.47x` to `2.56x` speedup over `cuda-baseline`). At `3840x2160` on single-channel output ops (`grayscale`, `sobel`), the CPU `std::memcpy` staging copy (`~5.4 ms` across 33.2 MB on the 2-vCPU Xeon host) offset much of the PCIe DMA gain (`opt_pin = 8.49 ms` vs. `opt_nopinned = 8.22 ms` on 4K `grayscale`), proving why `--no-pinned` measurement is essential.
- **Stream synchronization (`nsys` timeline)**: Replacing 3 `cudaEventSynchronize` calls per iteration with 1 `cudaStreamSynchronize` reduced inter-stage GPU gaps on `1920x1080` from `~28 us` (`H2D->Kern`) and `~19 to 47 us` (`Kern->D2H`) down to `~9 to 16 us` and `~7 to 15 us`. Because a single image executes sequentially (`H2D -> Kernel -> D2H`) on one stream, operations do not overlap in time.

