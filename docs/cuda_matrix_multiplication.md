# CUDA Matrix Multiplication (`multiply_matrices`)

Row-major single-precision (`float`) matrix multiplication `C = A * B` (`M x K` by `K x N` -> `M x N`) across CPU reference, baseline global-memory CUDA, and shared-memory tiled CUDA backends:

- **Public API & Validation**: [include/engine/matrix.hpp](../include/engine/matrix.hpp), [src/common/matrix.cpp](../src/common/matrix.cpp)
- **CPU Reference**: `Backend::Cpu` in [src/cpu/matmul.cpp](../src/cpu/matmul.cpp)
- **CUDA Baseline**: `Backend::CudaBaseline` in [src/cuda/kernels/matmul.cu](../src/cuda/kernels/matmul.cu)
- **CUDA Tiled Shared Memory**: `Backend::CudaMatmulOpt` in [src/cuda/kernels/matmul_tiled.cu](../src/cuda/kernels/matmul_tiled.cu) and `ExecutionContext` host integration in [src/cuda/cuda_ops.cu](../src/cuda/cuda_ops.cu)
- **CPU-Only Stubs**: [src/cuda/cuda_ops_stub.cpp](../src/cuda/cuda_ops_stub.cpp)

---

## 1. What Matrix Multiplication Is and Why It Matters in GPU Computing

For row-major matrices `A` (`M x K`) and `B` (`K x N`), the product `C = A * B` (`M x N`) computes each output entry as an inner dot product:

`C[i][j] = sum_{t=0}^{K-1} A[i][t] * B[t][j]`

Matrix multiplication (GEMM) is one of the foundational compute kernels in GPU programming because it powers neural-network linear/convolutional layers, 2D/3D projective transformations, spectral transforms, and scientific solvers. Its arithmetic ratio grows with matrix size (`2 * M * N * K` FLOPs vs `(M*K + K*N + M*N) * 4` bytes minimum), making memory reuse the deciding factor between bandwidth-bound stalls and compute utilization.

---

## 2. CPU Reference Implementation (`Backend::Cpu`)

`engine::cpu::matmul` in [src/cpu/matmul.cpp](../src/cpu/matmul.cpp) serves as the portable correctness reference:

1. **Input validation (`validate_matmul_inputs`)**: Rejects non-positive dimensions (including empty `MatrixBuffer`s), vector length mismatches (`data.size() != rows * cols`), inner-dimension mismatches (`A.cols != B.rows`), and `size_t` allocation overflows.
2. **Cache-conscious `i-k-j` loop order**:
   ```cpp
   for (std::size_t i = 0; i < m; ++i) {
       const float* a_row = a.data.data() + i * k_dim;
       float* c_row = result.data.data() + i * n;
       for (std::size_t k = 0; k < k_dim; ++k) {
           const float a_ik = a_row[k];
           const float* b_row = b.data.data() + k * n;
           for (std::size_t j = 0; j < n; ++j) {
               c_row[j] += a_ik * b_row[j];
           }
       }
   }
   ```
   Iterating `i -> k -> j` keeps `a_ik` in a scalar register across an entire row while both `b_row[j]` and `c_row[j]` access contiguous unit-stride memory, avoiding the cache thrashing of naive `i -> j -> k` column strides on `B`. Computing into a local zero-initialized `result` also handles `C` aliasing `A` or `B` safely.

---

## 3. Baseline CUDA Kernel and Redundant Global Memory Reads

`matmul_baseline_kernel` in [src/cuda/kernels/matmul.cu](../src/cuda/kernels/matmul.cu) maps one thread inside a `16 x 16` block to one output element `(row, col)`:

- `col = blockIdx.x * blockDim.x + threadIdx.x` (coalesced warp stride across columns)
- `row = blockIdx.y * blockDim.y + threadIdx.y`
- `if (row >= m || col >= n) return;`

Each active thread loops over all `k` elements cleanly, multiplying `A[row * k + t] * B[t * n + col]` and storing `C[row * n + col]`.

### Why the Baseline Performs Redundant Global Reads

Because threads in the same `16 x 16` block do not share loaded data:
- Every row element `A[row][t]` is loaded independently by all `N` threads working along row `row` (and all `16` threads across the block's `x` dimension repeat the exact same read from global memory/L2).
- Every column element `B[t][col]` is loaded independently by all `M` threads working along column `col` (repeated `16` times within each block).
- Across the full output, the naive kernel issues `2 * M * N * K` global element reads (plus `M * N` writes) without on-chip reuse.

---

## 4. Optimized CUDA Implementation: Shared-Memory Tiling (`cuda-matmul-opt`)

`matmul_tiled_16x16_kernel` in [src/cuda/kernels/matmul_tiled.cu](../src/cuda/kernels/matmul_tiled.cu) partitions the `K` dot-product loop into tiles of width `kTileSize = 16`, backed by `ExecutionContext` reusable buffers (`d_matmul_a`, `d_matmul_b`, `d_matmul_c`), bounded pinned host staging, and async streams in [src/cuda/cuda_ops.cu](../src/cuda/cuda_ops.cu).

```mermaid
flowchart TD
    A["Thread (ty, tx) computes output (row, col), acc = 0"] --> B["Loop tile_idx = 0 .. ceil(K / 16) - 1"]
    B --> C["Load tile_a[ty][tx] from A[row][tile*16+tx] (0.0f if OOB)<br/>Load tile_b[ty][tx] from B[tile*16+ty][col] (0.0f if OOB)"]
    C --> D["First __syncthreads() (tile ready in shared memory)"]
    D --> E["Unrolled e = 0..15: acc += tile_a[ty][e] * tile_b[e][tx]"]
    E --> F["Second __syncthreads() (tile finished before next overwrite)"]
    F --> B
    B --> G["Write C[row][col] = acc if row < M and col < N"]
```

### 4.1 Cooperative Loading and Traffic Reduction

- Each `16 x 16` (`256`-thread) block allocates two on-chip shared-memory arrays: `tile_a[16][16]` (`1024` bytes) and `tile_b[16][16]` (`1024` bytes), totaling `2 KB` per block.
- All `256` threads cooperate cleanly: thread `(ty, tx)` loads one element of `A` (`row * K + tile_idx * 16 + tx`) and one element of `B` (`(tile_idx * 16 + ty) * N + col`) with contiguous unit-stride accesses across warps.
- Every value loaded into `tile_a` and `tile_b` is reused across `16` multiply-accumulate operations per block, reducing uncached global reads by up to `16x` (in practice on Tesla T4, L2 caching absorbs much of `matmul_baseline_kernel`'s reuse, yielding a measured `1.52x` kernel speedup at `512x512x512`).

### 4.2 Dual `__syncthreads()` Synchronization

1. **First `__syncthreads()`**: Ensures every thread in the `16 x 16` block (spanning `8` warps) has finished writing its assigned entries of `tile_a` and `tile_b` before any warp begins the inner `e = 0..15` dot-product loop (prevents Read-After-Write hazards).
2. **Second `__syncthreads()`**: Ensures all warps have finished reading the current `tile_a` / `tile_b` contents before the next `tile_idx` iteration overwrites shared memory (prevents Write-After-Read hazards).

### 4.3 Partial Tiles, Zero Padding, and Barrier Safety

- Unlike the baseline kernel, `matmul_tiled_16x16_kernel` **does not execute an early `return`** for `row >= M` or `col >= N`.
- Every thread in every boundary block executes the exact same `num_tiles` loop iterations and hits both `__syncthreads()` barriers, guaranteeing deadlock-free convergence for arbitrary odd/rectangular shapes (`1x1`, `15x17x13`, `17x31x19`, etc.).
- Any coordinate with `row >= M`, `a_col >= K`, `b_row >= K`, or `col >= N` stores `0.0f` directly into shared memory without touching invalid global addresses; partial tiles accumulate `0.0f * x = 0.0f` cleanly, and only threads with `row < M && col < N` write to `C`.

---

## 5. Benchmarking and Verification Limitations

`benchmark_runner --op matmul` compares `cpu`, `cuda-baseline`, and `cuda-matmul-opt` across square shapes (`64x64x64`, `128x128x128`, `256x256x256`, `512x512x512`) and rectangular shapes (`128x256x64`, `256x128x512`), excluding warmup iterations and reporting host end-to-end latency separately from CUDA H2D, kernel, D2H, and total GPU timings.

### Local Apple M1 CPU-Only Verification (`ENABLE_CUDA=OFF`)

- **Clean Build**: `cmake -S . -B build -DENABLE_CUDA=OFF -DBUILD_TESTS=ON && cmake --build build -j4` succeeded with `0` errors and `0` warnings.
- **GoogleTest (`ctest --test-dir build --output-on-failure`)**: `103` total tests (`50` passed, `53` CUDA tests skipped cleanly, `0` failed), including `CpuMatmulTest.*` (`4/4` passed) and all regression tests for image operations and Phase 11.1 reduction.
- **CLI Smoke Test**:
  ```bash
  ./build/app/imgproc_cli --op matmul --backend cpu --m 128 --k 256 --n 64 --verify
  # Host Time: 2.5466 ms | CPU Verify: max_abs_diff=0.0000 (tol=0.0256) -> PASS
  ```
- **Measured M1 CPU Benchmarks** (`./build/app/benchmark_runner --op matmul --backend all --warmup 2 --iterations 5`):

| Shape (`M x K * K x N`) | Total FLOPs (`2MKN`) | CPU Median (ms) | CPU Avg (ms) | CPU Stddev (ms) |
| --- | ---: | ---: | ---: | ---: |
| `64x64 * 64x64` | `524,288` | `0.4356` | `0.4357` | `0.0003` |
| `128x128 * 128x128` | `4,194,304` | `2.9437` | `2.9593` | `0.0834` |
| `256x256 * 256x256` | `33,554,432` | `22.2711` | `22.2739` | `0.0697` |
| `512x512 * 512x512` | `268,435,456` | `175.8637` | `181.4105` | `11.8588` |
| `128x256 * 256x64` | `4,194,304` | `3.0012` | `3.0539` | `0.1264` |
| `256x128 * 128x512` | `33,554,432` | `22.7517` | `22.8485` | `0.2622` |

*(Measured on Apple M1 with default CMake C++ flags without `-O3`; intended strictly as the local functional baseline.)*

### NVIDIA Tesla T4 GPU Verification (Kaggle, `sm_75`, CUDA `13.0.88`)

- **CTest & CLI Parity**: `test_matrix` passed **`6 / 6`** tests (`0` skipped; [test_matrix.log](../results/kaggle_verification/phase_tests/test_matrix.log)). CLI `--verify` on `256x192x128` reported `max_abs_diff=0.0000 (tol=0.0192)` for both `cuda-baseline` and `cuda-matmul-opt`.
- **Benchmarks (`warmup=3`, `iterations=10`, [bench_matmul_t4.csv](../results/kaggle_verification/benchmarks/bench_matmul_t4.csv))**:
  - `128x128x128`: `cuda-matmul-opt` **`0.0833 ms`** E2E (`0.0218 ms` kernel) vs `cuda-baseline` `0.4367 ms` (`0.0277 ms` kernel) and `cpu` `6.7904 ms`.
  - `256x256x256`: `cuda-matmul-opt` **`0.2250 ms`** E2E (`0.0847 ms` kernel) vs `cuda-baseline` `0.8751 ms` (`0.1202 ms` kernel) and `cpu` `53.3363 ms`.
  - `512x512x512`: `cuda-matmul-opt` **`1.3077 ms`** E2E (`0.7503 ms` kernel) vs `cuda-baseline` `3.4677 ms` (`1.1369 ms` kernel) and `cpu` `425.4142 ms` (`1.52x` kernel / `2.65x` E2E vs `cuda-baseline`).
