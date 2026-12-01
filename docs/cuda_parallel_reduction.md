# CUDA Parallel Reduction (`reduce_array`)

1D floating-point parallel reduction (sum and arithmetic mean) across a C++17 CPU reference, a shared-memory tree CUDA baseline, and a vectorized grid-stride + warp-shuffle CUDA backend (`cuda-opt`):

- **CPU reference**: `Backend::Cpu` in [src/cpu/reduction.cpp](../src/cpu/reduction.cpp)
- **CUDA baseline**: `Backend::CudaBaseline` shared-memory tree reduction in [src/cuda/kernels/reduction.cu](../src/cuda/kernels/reduction.cu)
- **CUDA optimized**: `Backend::CudaOptimized` `float4` grid-stride + warp-shuffle reduction in [src/cuda/kernels/reduction.cu](../src/cuda/kernels/reduction.cu) and `ExecutionContext` reuse in [src/cuda/cuda_ops.cu](../src/cuda/cuda_ops.cu)
- **Public API & CPU stubs**: [include/engine/reduction.hpp](../include/engine/reduction.hpp), [src/common/reduction.cpp](../src/common/reduction.cpp), and [src/cuda/cuda_ops_stub.cpp](../src/cuda/cuda_ops_stub.cpp)

---

## 1. What Parallel Reduction Is and Why It Matters

A **parallel reduction** applies an associative binary operator (here floating-point addition `+`) across an `N`-element array to produce a single summary scalar (`sum`, and derived arithmetic mean `average = sum / N`).

Instead of accumulating elements one by one in `O(N)` sequential steps, a parallel binary reduction tree pairs active elements at every level so `P` workers collapse `N` inputs in `O(N / P + log N)` parallel step depth:

```text
Sequential CPU:  (((x0 + x1) + x2) + x3) + ... + x7     -> 7 dependent steps
Parallel Tree:   (x0+x1)  (x2+x3)  (x4+x5)  (x6+x7)      -> Step 1 (4 adds in parallel)
                   \       /          \       /
                   (sum0..3)          (sum4..7)          -> Step 2 (2 adds in parallel)
                         \              /
                            Total Sum                    -> Step 3 (1 add)
```

In image processing and scientific computing pipelines, parallel reduction underpins global statistics (mean image luminance, normalization constants, histogram totals), quality metrics (MSE / PSNR error norms), and iterative solvers.

---

## 2. CPU Reference Implementation

[src/cpu/reduction.cpp](../src/cpu/reduction.cpp) implements `engine::cpu::reduce_sum_average(data, count, out_result)`:

1. **Empty & null-pointer handling**:
   - If `count == 0`, returns `Status::Ok()` with `ReductionResult{sum = 0.0, average = 0.0, count = 0}` (avoids `0.0 / 0.0` division-by-zero).
   - If `data == nullptr && count > 0`, returns `StatusCode::InvalidArgument`.
2. **Double-precision (`FP64`) accumulation**:
   - Casts each `float` element (`static_cast<double>(data[i])`) and accumulates into a `double` scalar (`sum`), then computes `average = sum / static_cast<double>(count)`.
   - Accumulating in `double` avoids `FP32` significand saturation (since consecutive `+1.0f` additions stall in `FP32` once the running total reaches `2^24 = 16,777,216`).

---

## 3. CUDA Parallel Reduction Design

### 3.1 Baseline Strategy (`Backend::CudaBaseline`)

`reduce_sum_baseline_kernel` in [src/cuda/kernels/reduction.cu](../src/cuda/kernels/reduction.cu) uses `256` threads per block (`kBaselineBlockSize = 256`) and per-invocation `DeviceBuffer<float>` allocations via `reduce_cuda_baseline_impl`:

1. **Coalesced Load + Bounds Guard**:
   Each thread calculates `global_idx = blockIdx.x * blockDim.x + threadIdx.x` and loads `sdata[tid] = (global_idx < n) ? input[global_idx] : 0.0f;` into `__shared__ float sdata[256]` (`1024` bytes/block). Out-of-bounds threads pad with `0.0f` so odd or non-block-multiple array sizes never cause invalid global reads.
2. **Shared-Memory Tree with Sequential Addressing**:
   Threads reduce inside shared memory over `stride = 128, 64, 32, 16, 8, 4, 2, 1`:
   ```cpp
   for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
       if (tid < stride) {
           sdata[tid] += sdata[tid + stride];
       }
       __syncthreads();
   }
   ```
   Using `tid < stride` (`sdata[tid] += sdata[tid + stride]`) rather than modulo interleaved indexing keeps active threads contiguous and avoids shared-memory bank conflicts (`32` banks on Turing/Ampere).
3. **Block Partial Output**:
   Thread `0` writes `block_sums[blockIdx.x] = sdata[0]`.

### 3.2 Why `__syncthreads()` Is Required

A `256`-thread block contains `256 / 32 = 8` hardware warps that are scheduled independently by SM warp schedulers. Without `__syncthreads()` after each tree step (and after the initial load into `sdata`), warp `0` could read `sdata[tid + stride]` before warp `4` finishes writing it (RAW race) or overwrite `sdata[tid]` before a sibling reads it (WAR race).

### 3.3 Multi-Stage Reduction for Arbitrary Array Sizes (`N > 256`)

Standard CUDA kernels cannot synchronize across different thread blocks within a single grid dispatch. To handle arbitrary sizes (`N` up to millions of elements), `launch_reduce_sum_baseline` ping-pongs partial block sums across two scratch device buffers (`d_scratch_a` and `d_scratch_b`) until a final stage executes with `blocks <= 1`:

```text
Input Array (N floats, d_input)
   |
   +--> [Stage 1 Kernel: ceil(N / 256) blocks] --> d_scratch_a (B1 partial sums)
           | (if B1 > 1)
           +--> [Stage 2 Kernel: ceil(B1 / 256) blocks] --> d_scratch_b (B2 partial sums)
                   | (if B2 > 1)
                   +--> ... --> [Final Stage: 1 block] --> 1 scalar float -> D2H (4 bytes)
```

- For `N = 16,777,216` (`16M` elements), baseline launches `3` stages: `65,536 -> 256 -> 1` blocks.
- For `N = 0`, no GPU allocation or kernel launch is issued (`sum = 0.0`, `average = 0.0`).
- Only a single `4`-byte `float` (`total_sum`) is copied back from device to host (`D2H`), minimizing device-to-host bandwidth.

---

## 4. Optimized CUDA Reduction (`Backend::CudaOptimized`)

`reduce_cuda_opt_impl` and `launch_reduce_sum_opt` combine four structural optimizations over the baseline:

1. **`ExecutionContext` Memory & Stream Reuse**:
   Reuses context-owned device buffers (`d_reduction_in`, `d_reduction_scratch_a`, `d_reduction_scratch_b`), bounded pinned host staging (`h_pinned_input`, `h_pinned_output` up to `64 MiB` per buffer), an explicit non-default CUDA stream, and persistent `GpuTimer` events (`cudaMemcpyAsync` with zero per-call `cudaMalloc`/`cudaFree`).
2. **Coalesced `float4` Vectorized Grid-Stride Loads**:
   Because `cudaMalloc` allocations are at least 256-byte aligned, `reduce_sum_opt_vec4_kernel` casts `input` to `const float4*` and reads `128`-bit (`16`-byte) chunks per thread in a grid-stride loop capped at `kMaxOptGridBlocks = 1024`:
   - Keeps every active thread doing useful memory work before entering the reduction tree (eliminating the baseline's 50% immediate thread idleness after load).
   - Reduces `Stage 1` output to `<= 1024` partial sums regardless of how large `N` grows (`<= 2` kernel stages total for any `N > 1`, `1` stage for `N <= 1024`).
   - Handles the trailing `0..3` tail elements cleanly (`tail_idx = (vec4_count << 2) + global_tid < n`) and provides `reduce_sum_opt_scalar_kernel` as a safe fallback for unaligned device pointers.
3. **Warp-Level Register Reduction (`__shfl_down_sync`)**:
   ```mermaid
   flowchart LR
       A["Thread local_sum in registers"] --> B["Warp Shuffle (__shfl_down_sync 16,8,4,2,1)"]
       B --> C["Lane 0 of each of 8 warps writes warp_sums[8] (32 B SMEM)"]
       C --> D["Single __syncthreads() barrier"]
       D --> E["Warp 0 shuffles warp_sums[0..7] -> block_sums[blockIdx.x]"]
   ```
   - Performs the first 5 tree reductions (`stride = 16 -> 1`) directly between thread registers within each warp using `__shfl_down_sync(0xFFFFFFFFu, val, offset)` without shared-memory reads/writes or synchronization barriers.
   - Reduces shared memory per block by **`32x`** (`__shared__ float warp_sums[8]` = `32` bytes vs `1024` bytes) and cuts block-wide barriers from **`8` `__syncthreads()` calls to `1`**.
   - Avoids early thread returns so all `32` threads in every active warp (including warp `0` in the second warp-reduction step) execute converged under full mask `0xFFFFFFFFu` on SM 7.5+ independent thread scheduling.

---

## 5. Known Limitations and Precision Tradeoffs

- **FP32 GPU Tree Associativity**: Both CUDA kernels accumulate partial sums in `float` (`FP32`) for maximum Turing/Tesla T4 memory throughput and `float4` / warp-shuffle efficiency, whereas the CPU reference accumulates in `double` (`FP64`). Floating-point addition is non-associative, so non-power-of-two fractions or large arrays with heavy positive/negative cancellation differ slightly between CPU `double`, `cuda-baseline` (`256`-wide tree), and `cuda-opt` (`float4` grid-stride + warp shuffle tree). Parity tests verify exact matches for zero/integer-scaled/binary-fraction inputs and `<= 1e-4 * max(1.0, sum_abs)` relative error for mixed fractional stress cases.
- **FP32 Integer Representation Bound**: Sums whose absolute magnitude exceeds `2^24` (`16,777,216`) lose low-order integer bits in single precision (`FP32`).
- **PCIe Bound for Host-Resident Arrays**: When reducing an array starting on CPU host RAM, `H2D` transfer (`4 * N` bytes over PCIe) dominates end-to-end latency compared to kernel execution; sustained speedups on GPU apply once data already resides on device (as in multi-stage GPU image pipelines) or after repeated context reuse eliminates `cudaMalloc` overhead.

---

## 6. Verification & Benchmark Findings

### Local Apple M1 CPU-Only Verification (`ENABLE_CUDA=OFF`)

- **Build**: `cmake -S . -B build -DENABLE_CUDA=OFF -DBUILD_TESTS=ON && cmake --build build -j4` succeeded with `0` errors and `0` warnings under `-Wall -Wextra -Wpedantic`.
- **GoogleTest (`ctest --test-dir build --output-on-failure`)**: `97` total tests (`46` passed, `51` CUDA tests skipped cleanly, `0` failed), including CPU unit tests in [test_reduction.cpp](../tests/test_reduction.cpp) (`Empty`, `1`-elem, `2`-elem, `odd` & non-block-multiple sizes `3..1025`, repeated/signed/negative/zero arrays, error handling, `262,145`-element mixed benchmark + CSV export).
- **Measured M1 CPU Benchmarks** (`./build/app/benchmark_runner --op reduction --backend all --warmup 3 --iterations 10`):

| Array Size (`N`) | Input Bytes | CPU Median (ms) | CPU Stddev (ms) | Computed Sum | Computed Average |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `65,536` | `256 KB` | `0.2949` | `0.0089` | `835560.7500` | `12.7496` |
| `262,144` | `1 MB` | `1.0781` | `0.0465` | `3342310.5000` | `12.7499` |
| `1,048,576` | `4 MB` | `3.6485` | `0.0597` | `13369337.2500` | `12.7500` |
| `4,194,304` | `16 MB` | `14.6313` | `0.1170` | `53477358.0000` | `12.7500` |
| `16,777,216` | `64 MB` | `58.4342` | `0.1771` | `213909500.2500` | `12.7500` |

### NVIDIA Tesla T4 GPU Verification (Kaggle, `sm_75`, CUDA `13.0.88`)

- **CTest & Parity**: `test_reduction` passed **`7 / 7`** tests (`0` skipped; [test_reduction.log](../results/kaggle_verification/phase_tests/test_reduction.log)). CLI `1,048,576`-float check matched CPU `13369337.25` within `1.87e-08` (`cuda-baseline`: `13369337.0`) and `5.61e-08` (`cuda-opt`: `13369338.0`).
- **Benchmarks (`warmup=3`, `iterations=10`, [bench_reduction_t4.csv](../results/kaggle_verification/benchmarks/bench_reduction_t4.csv))**:
  - `262,144` floats: `cuda-opt` kernel **`0.0210 ms`** vs `cuda-baseline` `0.0421 ms` (`2.00x` kernel); E2E **`0.2119 ms`** vs `0.6203 ms` (`cpu` `0.8930 ms`).
  - `1,048,576` floats: `cuda-opt` kernel **`0.0290 ms`** vs `cuda-baseline` `0.1037 ms` (`3.58x` kernel); E2E **`0.7817 ms`** vs `1.5530 ms` (`cpu` `3.4704 ms`).
  - `16,777,216` floats (`64 MiB`): `cuda-opt` kernel **`0.2519 ms`** vs `cuda-baseline` `1.6482 ms` (`6.54x` kernel), while E2E is `19.5184 ms` vs `18.9607 ms` (`cpu` `57.2656 ms`) because host `PinnedBuffer` staging (`std::memcpy` of `64 MiB`) + `5.9140 ms` H2D DMA dominate single-call wall time.
