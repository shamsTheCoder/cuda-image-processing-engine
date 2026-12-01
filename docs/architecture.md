# System Architecture

The **CUDA Image Processing Engine** separates host-side orchestration and CPU reference execution from CUDA runtime/kernel code through a pure C++17 public API with no CUDA header dependencies (`include/engine/*.hpp`).

## End-to-End Component Architecture

```mermaid
flowchart TB
    subgraph Clients["Applications, Benchmarks, and Verification"]
        CLI["imgproc_cli (app/main.cpp)"]
        BENCH["benchmark_runner (app/benchmark_main.cpp)"]
        TESTS["GoogleTest CTest Suite (tests/*.cpp, tests/test_cuda_memory.cu)"]
    end

    subgraph API["Public C++17 Engine API (include/engine/*.hpp, CUDA-Free Headers)"]
        PROC["Image API: process_image() (include/engine/processor.hpp)"]
        PRIM["Algorithm & Extended APIs: reduce_array, matrix_multiply, inclusive_scan, compute_histogram, convolve_2d, resize_image"]
        TYPES["Core Types: ImageBuffer, FilterConfig, ExecutionContext, Status, GpuTimings"]
        IO["OpenCV Image I/O (src/common/image_io.cpp)"]
    end

    subgraph Dispatch["Backend Dispatch & Compile-Time Toggle (CMake ENABLE_CUDA)"]
        CPU["CPU Reference Backends (src/cpu/*.cpp)"]
        CUDA_DISP["CUDA Dispatch Layer (src/cuda/cuda_ops.cu or cuda_ops_stub.cpp)"]
        DEV_INFO["Device Query (src/cuda/cuda_device.cu or cuda_device_stub.cpp)"]
    end

    subgraph Runtime["Reusable CUDA Runtime & Memory Infrastructure (src/cuda/include/*.cuh)"]
        CTX["ExecutionContext::Impl (High-Water-Mark Buffer Reuse)"]
        DBUF["DeviceBuffer (d_input, d_output, d_intermediate, d_weights)"]
        PBUF["PinnedBuffer (64 MiB/buffer cap, pageable fallback)"]
        STREAM["CudaStream (Non-blocking per-context async stream)"]
        TIMER["GpuTimer (Persistent cudaEvent_t H2D / Kernel / D2H)"]
    end

    subgraph Kernels["CUDA Kernels (src/cuda/kernels/*.cu)"]
        K_ELEM["Element-wise & Fused: grayscale, brightness_contrast, grayscale_brightness_contrast_fused"]
        K_CONV["Separable & Shared Filters: gaussian_blur_separable/shared, sobel_shared, sharpen_opt, convolution_shared"]
        K_RESIZE["Geometric Resizing: resize, resize_opt (Nearest, Bilinear, 2-Pass Catmull-Rom Bicubic)"]
        K_PRIM["Compute Primitives: reduction, matmul_tiled, scan_opt, histogram_baseline/opt/advanced"]
    end

    subgraph Hardware["Host RAM ↔ PCIe ↔ NVIDIA GPU"]
        HOST["Host RAM (std::vector / ImageBuffer)"]
        PCIE["PCIe DMA Engine (Async H2D / D2H)"]
        VRAM["GPU Global Memory & On-Chip Shared Memory / L1 / Registers"]
    end

    CLI --> PROC
    CLI --> PRIM
    CLI --> IO
    BENCH --> PROC
    BENCH --> PRIM
    TESTS --> PROC
    TESTS --> PRIM
    TESTS --> CTX

    PROC --> CPU
    PROC --> CUDA_DISP
    PRIM --> CPU
    PRIM --> CUDA_DISP
    TYPES --> DEV_INFO

    CUDA_DISP --> CTX
    CTX --> DBUF
    CTX --> PBUF
    CTX --> STREAM
    CTX --> TIMER

    CUDA_DISP --> K_ELEM
    CUDA_DISP --> K_CONV
    CUDA_DISP --> K_RESIZE
    CUDA_DISP --> K_PRIM

    HOST -- "std::memcpy into PinnedBuffer" --> PBUF
    PBUF -- "cudaMemcpyAsync H2D" --> PCIE
    PCIE --> DBUF
    DBUF <--> VRAM
    Kernels -- "Launched on CudaStream" --> VRAM
    DBUF -- "cudaMemcpyAsync D2H" --> PCIE
    PCIE --> PBUF
    PBUF -- "std::memcpy to Output" --> HOST
```

## Host-to-Device Execution Paths: `cuda-baseline` vs. `ExecutionContext`

The library keeps both naive (`cuda-baseline`) and reusable (`cuda-opt` and specialized kernels) paths behind a single interface so each optimization can be measured end-to-end against its baseline.

```mermaid
flowchart LR
    subgraph Baseline["Baseline Path (cuda-baseline, Per-Call Synchronization)"]
        B1["Allocate Device Buffers (cudaMalloc)"] --> B2["Pageable H2D (cudaMemcpy)"]
        B2 --> B3["Launch 2D Global Kernel"]
        B3 --> B4["Pageable D2H (cudaMemcpy)"]
        B4 --> B5["Free Device Buffers (cudaFree) & Events"]
    end

    subgraph Optimized["ExecutionContext Path (cuda-opt / cuda-shared / cuda-sobel-shared / cuda-sharp-opt)"]
        O1["ensure_capacity() (High-water-mark DeviceBuffer & PinnedBuffer ≤ 64 MiB)"] --> O2["Copy Input into PinnedBuffer (or use pageable fallback)"]
        O2 --> O3["Async H2D on CudaStream (cudaMemcpyAsync)"]
        O3 --> O4["Pass 1 Kernel (Global / Shared Tile) → d_intermediate (float)"]
        O4 --> O5["Pass 2 Kernel on Same Stream (Zero CPU Sync)"]
        O5 --> O6["Async D2H on CudaStream (cudaMemcpyAsync)"]
        O6 --> O7["Single Stream Synchronize (cudaStreamSynchronize) → Output"]
    end
```

## Key Architectural Design Decisions

1. **CUDA-Free Public Headers (`include/engine/*.hpp`)**: Consumers and CPU-only builds link against standard C++17 interfaces (`ExecutionContext` uses Pimpl via `std::unique_ptr<Impl>`), enabling zero-NVIDIA-driver compilation (`-DENABLE_CUDA=OFF`) for development and CPU verification on non-NVIDIA hosts (e.g., Apple Silicon).
2. **Thread-Safe by Isolation (`ExecutionContext`)**: Each `ExecutionContext` owns its own `CudaStream`, `DeviceBuffer` instances, `PinnedBuffer` instances, and persistent `cudaEvent_t` timers with zero shared mutable global state. Multi-threaded pipelines assign one `ExecutionContext` per worker thread.
3. **High-Water-Mark Buffer Reuse**: Allocations only grow when an incoming request exceeds current capacity, eliminating repeated `cudaMalloc`/`cudaFree` and `cudaHostAlloc`/`cudaFreeHost` calls across steady-state frames (`26 -> 2` allocations across a 13-call Phase 10.2 benchmark run).
4. **Bounded Pinned Staging (`64 MiB` Default)**: `ExecutionContextOptions::max_pinned_bytes_per_buffer` caps page-locked host memory per buffer and transparently falls back to pageable `cudaMemcpyAsync` for oversized inputs or when `--no-pinned` is requested.
5. **Single-Stream Back-to-Back Multi-Pass Execution**: Two-pass algorithms (`cuda-sep`, `cuda-shared`, `cuda-sharp-opt`, multi-block `reduction`/`scan`/`histogram`, separable `cuda-resize-opt`) write unrounded `float` or hierarchical intermediates into `d_intermediate` / scratch buffers on one CUDA stream without host round-trips or intermediate 8-bit quantization.
