# Advanced CUDA Parallel Histogram (`cuda-histogram-advanced`)

Warp-privatized shared-memory histogram (`Backend::CudaHistogramAdvanced`, CLI `--backend cuda-histogram-advanced`) alongside `cpu`, `cuda-histogram-baseline`, and `cuda-histogram-opt`:

- **Kernel Implementation**: [src/cuda/kernels/histogram_advanced.cu](../src/cuda/kernels/histogram_advanced.cu)
- **Host / `ExecutionContext` Integration & Stubs**: [src/cuda/cuda_ops.cu](../src/cuda/cuda_ops.cu), [src/cuda/cuda_ops_stub.cpp](../src/cuda/cuda_ops_stub.cpp)
- **Public API & Benchmark Integration**: [include/engine/histogram.hpp](../include/engine/histogram.hpp), [src/common/histogram.cpp](../src/common/histogram.cpp), [tests/test_histogram.cpp](../tests/test_histogram.cpp)

---

## 1. Existing Phase 11.4 Architecture Recap

1. **`cpu`** ([src/cpu/histogram.cpp](../src/cpu/histogram.cpp)): Sequential scalar reference with exact `std::uint64_t` overflow guards and alias-safe local staging.
2. **`cuda-histogram-baseline`** ([src/cuda/kernels/histogram.cu](../src/cuda/kernels/histogram.cu)): Direct `atomicAdd(&bins[input[i]], 1ULL)` in global memory across a 256-thread grid-stride launch with per-invocation `cudaMalloc`/`cudaFree`.
3. **`cuda-histogram-opt`** ([src/cuda/kernels/histogram_opt.cu](../src/cuda/kernels/histogram_opt.cu)): Single `256`-bin shared-memory histogram (`__shared__ unsigned long long s_hist[256]`, `2048` B/block) per 256-thread block (`<= 512` blocks), merging non-zero bins into global memory via `ExecutionContext` reuse.

---

## 2. Why Single-Replica Shared-Memory Contention Occurs

While `cuda-histogram-opt` eliminates cross-block global HBM/L2 atomic traffic, all `256` threads inside a block (`8` warps) still issue `atomicAdd(&s_hist[bin], 1ULL)` into **one shared `256`-entry array**:

- Under **`Constant` inputs** (`100%` bin `128`), all `256` threads in every block collide on the exact same shared-memory word `s_hist[128]`, forcing serialized shared-memory atomic retries inside the SM.
- Under **`Skewed` inputs** (`~96.875%` bin `42`), roughly `248` of `256` threads per block contend concurrently on `s_hist[42]`.

---

## 3. Multi-Replica Shared Memory & Warp Aggregation Design

`histogram_advanced_kernel` in [src/cuda/kernels/histogram_advanced.cu](../src/cuda/kernels/histogram_advanced.cu) combines **warp-private shared-memory replicas** with **intra-warp match aggregation**:

### Shared-Memory Layout

- Block size: `256` threads (`8` warps per block of `32` lanes).
- Primary shared-memory buffer:
  ```cpp
  __shared__ unsigned int s_hist[8][256]; // 8 replicas * 256 bins * 4 B = 8192 B (8 KiB)
  ```
- Storing `[replica][bin]` rather than `[bin][replica]` keeps `tid` (`0..255`) indexing stride-1 across bins, giving **bank-conflict-free** initialization and block-level reduction across all `32` shared-memory banks.

### Warp-Level Privatization & `__match_any_sync` Aggregation

CMake targets `sm_75`, `sm_80`, and `sm_89` (Volta/Turing/Ampere/Ada), all of which natively support `__match_any_sync` and `__syncwarp`:

1. **Warp-uniform grid-stride loop**: Every warp starts at `blockIdx.x * 256 + warp_id * 32` and advances by `gridDim.x * 256` (`grid_stride`), with all 32 lanes entering and exiting the loop together (using overflow-safe termination `if (grid_stride >= n - base) break;`).
2. **Full-warp collective matching**:
   - In-bounds lanes (`idx < n`) load `uint8_t` (`0..255`); out-of-bounds tail lanes use sentinel `256u`.
   - `peers = __match_any_sync(0xFFFFFFFFu, bin)` groups all lanes inside the warp holding the same byte value under full `0xFFFFFFFFu` mask convergence (sentinel `256u` never matches valid bins `0..255`).
   - Only one unique leader per bin (`leader = __ffs(static_cast<int>(peers)) - 1`) executes the shared-memory update with weight `__popc(peers)`.
3. **Contention elimination on the 8-replica primary path**:
   - Because each warp `warp_id` (`0..7`) owns `s_hist[warp_id]` exclusively and `__match_any_sync` picks one distinct leader per unique bin within each step, no two warps touch the same replica and no two lanes write the same shared counter in a step.
   - Leaders accumulate directly via `s_hist[warp_id][bin] += weight`, followed by `__syncwarp()` across all 32 lanes before the next loop iteration.
4. **64-bit counter preservation and fallback path**:
   - On the primary `<unsigned int, 8>` path, host launch bounds verify `(count - 1u) / grid_blocks <= UINT32_MAX - 256`, guaranteeing no replica counter can ever exceed 32-bit range (up to ~`2 TiB` input arrays with `grid_blocks = 512`), before promoting to `unsigned long long` at the block merge stage.
   - If a direct launcher caller ever passes an extreme synthetic size beyond that bound, the kernel dispatches `histogram_advanced_kernel<unsigned long long, 4>` (`4 * 256 * 8 B = 8192 B`) using `atomicAdd(&s_hist[warp_id & 3][bin], weight)`, preserving full 64-bit arithmetic.

### Synchronization & Hierarchical Merge

1. **Barrier 1 (`__syncthreads()`)** ensures all `8 * 256` slots start at `0`.
2. **Accumulation loop** (`while (base < n)`) contains zero `return` statements; every thread completes cleanly, using `__syncwarp()` on the 8-replica path between iterations.
3. **Barrier 2 (`__syncthreads()`)** guarantees all warp replicas finish before any thread reads across `r = 0..kNumReplicas - 1`.
4. **Replica-to-block merge (`tid` `0..255`)**: Thread `tid` sums `s_hist[0..kNumReplicas - 1][tid]` in a 64-bit register `block_sum` with stride-1 bank-conflict-free loads.
5. **Block-to-global merge**: Non-empty bins issue at most one `atomicAdd(&global_bins[tid], block_sum)` per block (`<= 512` blocks max).

---

## 4. Resource Utilization & Tesla T4 (`sm_75`) Trade-offs

| Property | `cuda-histogram-baseline` | `cuda-histogram-opt` | `cuda-histogram-advanced` |
| :--- | :--- | :--- | :--- |
| Global memory ops | Global `atomicAdd` per element | Memset + block non-zero merge (`<= 512` blocks) | Memset + block non-zero merge (`<= 512` blocks) |
| Shared memory / block | `0` B | `2,048` B (`1 x 256 x 8 B`) | `8,192` B (`8 x 256 x 4 B`) |
| Max T4 blocks/SM (`256` th/blk) | `4` (`1,024` th/SM) | `4` (`1,024` th/SM) | `4` (`1,024` th/SM within `32 KiB` SMEM) |
| Block contention mechanism | Global L2 serialization | Intra-block shared `atomicAdd` | Warp-private replicas + `__match_any_sync` coalescing |
| Context reuse (`ExecutionContext`) | No (per-call alloc/free) | Yes (`d_histogram_in`, `d_histogram_bins`, pinned staging) | Yes (shared `ExecutionContext` orchestration) |

### Why 8 Warp-Private Replicas (`8 KiB`) Instead of More?
- Adding more than 8 replicas per 256-thread block brings no further privatization benefit because at most `8` warps exist per block (`1` replica per warp already guarantees zero inter-warp collisions).
- Conversely, using `8` *64-bit* replicas (`16 KiB` per block) would consume `64 KiB` across `4` resident blocks on Tesla T4, forcing either lower block occupancy under a `32 KiB` SMEM carveout or zero L1 cache headroom. Using `uint32_t` block-bounded counters keeps `8` replicas inside `8 KiB/block` (`32 KiB` total for `4` blocks/SM = `100%` theoretical warp occupancy).

### Measured Distribution Trade-offs (Kaggle Tesla T4, `16,777,216` `uint8` elements, `warmup=3`, `iter=10`)
- **`Constant` (`100%` bin `128`)**: Kernel drops from `20.5568 ms` (`baseline`) and `9.7553 ms` (`opt`) to **`0.2658 ms`** (`36.7x` kernel speedup over `cuda-histogram-opt`, `77.3x` over `baseline`); E2E drops to **`5.4845 ms`** (`cpu` `129.9819 ms`).
- **`Skewed` (`~96.9%` bin `42`)**: Kernel drops from `24.0100 ms` (`baseline`) and `9.3473 ms` (`opt`) to **`0.2762 ms`** (`33.8x` kernel speedup over `cuda-histogram-opt`, `86.9x` over `baseline`); E2E drops to **`4.2318 ms`** (`cpu` `130.3715 ms`).
- **`Uniform` (spread across `256` bins)**: Low contention already lets single-replica `cuda-histogram-opt` finish in `0.9846 ms` kernel (`5.0598 ms` E2E), whereas `cuda-histogram-advanced` incurs `__match_any_sync` warp-match overhead (`1.2097 ms` kernel, **`4.9520 ms`** E2E; [bench_histogram_t4.csv](../results/kaggle_verification/benchmarks/bench_histogram_t4.csv)).

---

## 5. Verification Summary (Kaggle Tesla T4 & Local Apple M1)

On Kaggle NVIDIA Tesla T4 (`sm_75`, CUDA `13.0.88`, `-DENABLE_CUDA=ON`), `histogram_advanced.cu` compiled cleanly with `nvcc`, `test_histogram` passed **`9 / 9`** tests (`0` skipped; [test_histogram.log](../results/kaggle_verification/phase_tests/test_histogram.log)), CLI `--verify` matched CPU with `0` mismatches across `uniform`, `skewed`, and `constant`, and benchmarks completed ([bench_histogram_t4.csv](../results/kaggle_verification/benchmarks/bench_histogram_t4.csv)). Earlier local Apple M1 (`-DENABLE_CUDA=OFF`) artifacts remain under [results/phase11_5/](../results/phase11_5):
- Build log: [results/phase11_5/local_m1_build.log](../results/phase11_5/local_m1_build.log)
- CTest log: [results/phase11_5/local_m1_ctest.log](../results/phase11_5/local_m1_ctest.log)
- CLI smoke log: [results/phase11_5/local_m1_cli_smoke.log](../results/phase11_5/local_m1_cli_smoke.log)
- CPU benchmark output & CSV: [results/phase11_5/local_m1_histogram_benchmark.log](../results/phase11_5/local_m1_histogram_benchmark.log), [results/phase11_5/histogram_benchmarks_m1_cpu.csv](../results/phase11_5/histogram_benchmarks_m1_cpu.csv)
- Implementation & audit summary: [results/phase11_5/implementation_summary.md](../results/phase11_5/implementation_summary.md)

---

## 6. Independent Audit Follow-Up (Phase 11.5.1 Hardening)

- **Negative-path `ExecutionContext` coverage:** Added `CudaHistogramParityTest.HandlesMovedFromAndInvalidCallsWithoutCorruptingContext` in [tests/test_histogram.cpp](../tests/test_histogram.cpp) to verify moved-from `ExecutionContext` error returns (`StatusCode::InvalidArgument`), unchanged caller output bins on failure, state preservation across invalid calls on an active `ExecutionContext`, and successful reuse on subsequent valid calls for both `cuda-histogram-opt` and `cuda-histogram-advanced`.
- **SM 70 minimum architecture guard:** Added `#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)` compile-time diagnostic in [src/cuda/kernels/histogram_advanced.cu](../src/cuda/kernels/histogram_advanced.cu) documenting the Volta+ (`sm_70+`) hardware requirement for `__match_any_sync`.
- **64-bit fallback runtime coverage limitation:** `histogram_advanced_kernel<unsigned long long, 4>` is dispatched only when `(count - 1u) / grid_blocks > UINT32_MAX - 256` (over `2.0 TiB` on the 512-block cap). Consequently, it is type-checked at `nvcc` compile time and analyzed statically, while end-to-end GPU tests on `<= 16 GiB` devices exercise `<unsigned int, 8>`.
- **Tesla T4 GPU verification**: Completed via Kaggle (`nvcc 13.0.88`, `9/9` `test_histogram` passing, CLI `--verify` `0` mismatches, and T4 distribution benchmarks in [bench_histogram_t4.csv](../results/kaggle_verification/benchmarks/bench_histogram_t4.csv)); dedicated `nsys`/`ncu` profiling counters for `cuda-histogram-advanced` remain future profiling work.
