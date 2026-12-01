# General CUDA 2D Convolution (`convolve_2d` / `--op convolution`)

Caller-configured 2D image convolution across CPU reference, baseline global-memory CUDA, and shared-memory tiled CUDA backends:

- **Public API & Benchmark Runners**: [include/engine/convolution.hpp](../include/engine/convolution.hpp), [src/common/convolution.cpp](../src/common/convolution.cpp)
- **Unified Dispatch (`Operation::Convolution`)**: [include/engine/types.hpp](../include/engine/types.hpp), [src/common/processor.cpp](../src/common/processor.cpp)
- **CPU Reference**: [src/cpu/convolution.cpp](../src/cpu/convolution.cpp)
- **CUDA Border Helper & Kernels**: [src/cuda/include/conv_border.cuh](../src/cuda/include/conv_border.cuh), [src/cuda/kernels/convolution.cu](../src/cuda/kernels/convolution.cu), [src/cuda/kernels/convolution_shared.cu](../src/cuda/kernels/convolution_shared.cu)
- **CUDA Orchestration & CPU-Only Stubs**: [src/cuda/cuda_ops.cu](../src/cuda/cuda_ops.cu), [src/cuda/cuda_ops_stub.cpp](../src/cuda/cuda_ops_stub.cpp)

---

## 1. Mathematical Definition: Convolution vs. Correlation

For an input HWC image $I$ ($W \times H \times C$ of `uint8_t`), an odd-sized floating-point kernel $K$ ($K_w \times K_h$, row-major), and an anchor $(a_x, a_y)$ (where default `-1` resolves to $((K_w - 1)/2, (K_h - 1)/2)$), **true 2D discrete convolution** ($I * K$) is defined as:

$$
(I * K)[y, x, c] = \sum_{k_y = 0}^{K_h - 1} \sum_{k_x = 0}^{K_w - 1} K[k_y, k_x] \cdot I_{\text{border}}\big[y + a_y - k_y,\; x + a_x - k_x,\; c\big]
$$

### Convolution Orientation vs. Cross-Correlation
- **Cross-correlation** ($I \star K$) samples $(y + k_y - a_y, x + k_x - a_x)$ without kernel reversal. On an impulse image ($I[y_0, x_0] = 1$, zero elsewhere), correlation produces the **flipped** kernel $K[K_h - 1 - k_y, K_w - 1 - k_x]$.
- **True convolution** ($I * K$) reflects kernel offsets around $(a_x, a_y)$ using $(x + a_x - k_x, y + a_y - k_y)$. On an impulse image with centered anchor, the output reproduces $K$ **unflipped** centered at $(x_0, y_0)$.
- For symmetric kernels (Gaussian, box), convolution and correlation are identical; for general asymmetric filters, directional derivatives, and shifted anchors (`anchor != center`), true reflection matters and is verified explicitly in [tests/test_convolution.cpp](../tests/test_convolution.cpp).

---

## 2. Border Handling, Output Rounding, and Alpha Semantics

Supported `BorderMode` options ([include/engine/types.hpp](../include/engine/types.hpp)):

| Mode | CLI Flag | Out-of-Bounds Behavior | Edge Case ($W=1$ or $H=1$) |
| :--- | :--- | :--- | :--- |
| `ClampToEdge` (default) | `clamp` | `clamp(coord, 0, dim - 1)` (OpenCV `BORDER_REPLICATE`) | Always samples `0` |
| `Zero` | `zero` | Contributes `0.0f` when `coord < 0` or `coord >= dim` | Returns `0.0f` outside `[0]` |
| `Reflect` | `reflect` | Mirror without edge duplication (OpenCV `BORDER_REFLECT_101`, folded modulo $2 \cdot (\text{dim} - 1)$) | Safely maps to `0` without division by zero |

Output conversion:
- Channel accumulation uses `float` (`32-bit`) per active channel.
- Active channels equal `3` on `4`-channel BGRA when `preserve_alpha == true` (default) so byte `3` copies `input[out_idx + 3]` unchanged; when `preserve_alpha == false`, all `4` channels are convolved.
- Sums are clamped to `[0.0f, 255.0f]` and converted using nearest-integer rounding (`std::lround` on CPU, `lroundf` on CUDA).

---

## 3. CPU Reference (`Backend::Cpu`)

`engine::cpu::convolution` ([src/cpu/convolution.cpp](../src/cpu/convolution.cpp)) validates `input.is_valid()` and `validate_convolution_kernel(config.kernel)` (positive odd dimensions, overflow-safe `width * height`, matching weight vector length, valid anchor `-1` or `[0, dim)`, finite weights), allocates an isolated destination `ImageBuffer`, computes all pixels deterministically, and moves the result into `output` only on success.

---

## 4. Baseline CUDA Kernel (`cuda-convolution-baseline`)

Implemented in [src/cuda/kernels/convolution.cu](../src/cuda/kernels/convolution.cu) and integrated through `run_weighted_baseline_kernel` in [src/cuda/cuda_ops.cu](../src/cuda/cuda_ops.cu):

- **Thread mapping:** 2D `16x16` (`256` threads) block geometry, one thread per output pixel `(x, y)` with `if (x >= width || y >= height) return;` guard.
- **Channel specialization:** Instantiated across `<1, 1>`, `<3, 3>`, `<4, 3>` (`preserve_alpha = true`), and `<4, 4>` (`preserve_alpha = false`) so accumulators `acc[AC]` remain in registers.
- **Memory model:** Allocates per-call `DeviceBuffer`s for input, output, and float kernel weights, uses default-stream copies + launch timing via `GpuTimer`. Kept unaltered as the baseline comparison target.

---

## 5. Shared-Memory Tiled CUDA Kernel (`cuda-convolution-shared`)

Implemented in [src/cuda/kernels/convolution_shared.cu](../src/cuda/kernels/convolution_shared.cu) and executed through `run_opt_pipeline` (`ExecutionContext` reusable device buffers, bounded pinned host staging, async explicit stream, and persistent timing events):

### Asymmetric Halo Geometry & Shared-Memory Layout
For a `16x16` output block starting at `(bx, by)`, odd kernel `(kw, kh)`, and resolved anchor `(anchor_x, anchor_y)`:
- Minimum sampled global coordinate is `(bx + anchor_x - (kw - 1), by + anchor_y - (kh - 1))`, requiring `halo_left = (kw - 1) - anchor_x` and `halo_top = (kh - 1) - anchor_y`.
- Maximum sampled global coordinate requires `halo_right = anchor_x` and `halo_bottom = anchor_y`.
- Shared tile size is always fixed regardless of anchor shift:
  `tile_w = 16 + kw - 1`, `tile_h = 16 + kh - 1`, with odd-padded row stride `stride_x = tile_w + ((tile_w & 1) == 0 ? 1 : 0)`.
- Dynamic shared memory (`extern __shared__ float s_mem[]`) stores:
  1. Cached kernel weights (`kw * kh` floats).
  2. Channel-planar padded tile (`AC * tile_h * stride_x` floats).

### Cooperative Loading & Synchronization
- All `256` threads of the block cooperatively loop over `s_weights` and all `tile_w * tile_h` pixels (applying `BorderMode` coordinates or `0.0f`), even when `(x, y)` lies outside partial edge tiles.
- Every thread unconditionally reaches `__syncthreads()` before any thread checks `if (x >= width || y >= height) return;` or reads `s_tile` / `s_weights`.

### Memory Usage Examples (`16x16` Block, `AC = 3` BGRA `preserve_alpha`)
- `3x3`: `(9 + 3 * 18 * 19) * 4` = `4,140 B` (`~4.0 KiB`) per block
- `5x5`: `(25 + 3 * 20 * 21) * 4` = `5,140 B` (`~5.0 KiB`) per block
- `7x7`: `(49 + 3 * 22 * 23) * 4` = `6,268 B` (`~6.1 KiB`) per block
- Host launcher `launch_convolution_shared` queries `cudaDevAttrMaxSharedMemoryPerBlock` dynamically and rejects oversized kernels cleanly with `StatusCode::InvalidArgument` directing callers to `cuda-convolution-baseline`.

---

## 6. Correctness & Numerical Tolerance

- Color channels allow `<= 1` uint8 level (`abs(cpu - gpu) <= 1`) to account for fused multiply-add (`fmaf` on CUDA) vs separate multiply-add rounding differences near `.5` boundaries.
- Alpha channel on BGRA with `preserve_alpha == true` must match byte-for-byte (`0` difference).

---

## 7. Benchmark Methodology & Verification Summary

`benchmark_runner --op convolution` compares `cpu`, `cuda-convolution-baseline`, and `cuda-convolution-shared` on identical deterministic BGR images and deterministic kernels (`3x3`, `5x5`, `7x7`, `3x5`), keeping kernel/image generation outside measured iterations, excluding warmups, and separating host wall-clock end-to-end times from CUDA event `H2D`, `Kernel`, and `D2H` intervals.

- **NVIDIA Tesla T4 Verification (Kaggle, `sm_75`, CUDA `13.0.88`, `-DENABLE_CUDA=ON`)**:
  - `test_convolution` passed **`15 / 15`** tests (`0` skipped; [test_convolution.log](../results/kaggle_verification/phase_tests/test_convolution.log)) after aligning `ReusesExecutionContextAndHandlesErrorPathsSafely` line `486` to `kMaxConvPixelDiff` (`1` LSB parity; initial failure `169` vs `170` preserved under [v1_initial_phase5_failure/](../results/kaggle_verification/v1_initial_phase5_failure)).
  - CLI `--verify` (`512x512x4` `5x5`) passed across `clamp` (`max_abs_diff=1`), `zero` (`max_abs_diff=1`), `reflect` (`max_abs_diff=0`), and `--no-preserve-alpha` (`max_abs_diff=0`, `alpha_mismatches=0`).
  - Benchmarks (`warmup=3`, `iter=10`, [bench_convolution_t4.csv](../results/kaggle_verification/benchmarks/bench_convolution_t4.csv)): at `1920x1080` `clamp`, `cuda-convolution-shared` finishes `5x5` in **`3.9892 ms`** E2E (`1.1674 ms` kernel vs baseline `5.8689 ms` / `1.2227 ms`) and `7x7` in **`5.6537 ms`** E2E (`2.1259 ms` kernel vs baseline `7.1651 ms` / `2.2980 ms`, `cpu` `3,526.7776 ms`).
- **Local Apple M1 CPU Verification (`-DENABLE_CUDA=OFF`)**: Preserved under [results/phase11_6/](../results/phase11_6).

---

## 8. Known Limitations

- Dynamic shared memory per block limits `cuda-convolution-shared` maximum kernel size to what fits within `cudaDevAttrMaxSharedMemoryPerBlock`. Under the standard default of **48 KiB per block** (Tesla T4 `sm_75` and many other devices), the calculated maximum odd kernel sizes are approximately:
  | Channels | Maximum kernel size | Shared memory used |
  | :--- | :--- | :--- |
  | 1 (grayscale) | **69×69** | ≈ 46,572 B |
  | 3 (BGR) | **41×41** | ≈ 43,024 B |
  | 4 (BGRA, `preserve_alpha=true` or false) | **35×35** | ≈ 45,700 B |

  These are **calculated limits** derived from the tile size formula (`tile_w = 16 + kw − 1`, `stride_x = tile_w + (tile_w % 2 == 0 ? 1 : 0)`, shared bytes = `(kw × kh + AC × tile_h × stride_x) × 4`) under the **48 KiB default** device limit — they are not universal hardware guarantees. Devices that support and enable the opt-in higher shared-memory carve-out (`cudaDevAttrMaxSharedMemoryPerBlockOptin`, up to 96–164 KiB on Ampere/Ada) can accommodate larger kernels; **opt-in shared memory is not currently enabled** in this implementation. Arbitrarily large odd kernels must fall back to `cpu` or `cuda-convolution-baseline`.
- Small kernels (`3x3` at `1920x1080`: `0.5440 ms` shared kernel vs `0.5081 ms` baseline kernel in [bench_convolution_t4.csv](../results/kaggle_verification/benchmarks/bench_convolution_t4.csv)) see shared-memory loading and barrier overhead rival L1/L2 global caching, whereas E2E speedup still comes from `ExecutionContext` H2D/D2H and buffer reuse (`4.1947 ms` vs `5.1198 ms`). Nsight Compute counters were not collected for general 2D convolution.
- Input kernel dimensions must be odd (`width % 2 == 1 && height % 2 == 1`).
