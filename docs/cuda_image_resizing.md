# GPU Image Resizing & Interpolation (`resize_image` / `--op resize`)

2D spatial image resizing (`(W_s, H_s) -> (W_d, H_d)`) across a C++17 CPU reference, a single-pass global-memory CUDA baseline (`cuda-resize-baseline`), and an optimized CUDA backend (`cuda-resize-opt`) using shared-memory axis coordinate/weight caching and two-pass separable FP32 bicubic filtering:

- **Public API & Benchmark Runners**: [include/engine/resize.hpp](../include/engine/resize.hpp), [src/common/resize.cpp](../src/common/resize.cpp)
- **Unified Dispatch (`Operation::Resize`)**: [include/engine/types.hpp](../include/engine/types.hpp), [src/common/processor.cpp](../src/common/processor.cpp)
- **CPU Reference**: [src/cpu/resize.cpp](../src/cpu/resize.cpp)
- **CUDA Shared Helpers & Kernels**: [src/cuda/include/resize_common.cuh](../src/cuda/include/resize_common.cuh), [src/cuda/kernels/resize.cu](../src/cuda/kernels/resize.cu), [src/cuda/kernels/resize_opt.cu](../src/cuda/kernels/resize_opt.cu)
- **CUDA Orchestration & CPU-Only Stubs**: [src/cuda/cuda_ops.cu](../src/cuda/cuda_ops.cu), [src/cuda/cuda_ops_stub.cpp](../src/cuda/cuda_ops_stub.cpp)

---

## 1. Coordinate Mapping & Boundary Handling

Given source dimensions $(W_s, H_s)$ and destination dimensions $(W_d, H_d)$:

$$\text{scale}_x = \frac{W_s}{W_d}, \qquad \text{scale}_y = \frac{H_s}{H_d}$$

Destination pixel $(x_d, y_d)$ uses **half-pixel center coordinate mapping** to align pixel centers symmetrically for both upscaling and downscaling:

$$x_s = (x_d + 0.5f) \cdot \text{scale}_x - 0.5f, \qquad y_s = (y_d + 0.5f) \cdot \text{scale}_y - 0.5f$$

When $W_d = W_s$ and $H_d = H_s$, $(x_s, y_s) = (x_d, y_d)$ identically, preserving input images without spatial shift.

All out-of-range sample indices clamp to valid image bounds `[0, dim - 1]` (`ClampToEdge`), avoiding out-of-bounds reads and handling $1 \times 1$ source or destination edges safely.

---

## 2. Interpolation Mathematics

### 2.1 Nearest Neighbor (`InterpolationMode::Nearest`)
Samples a single clamped integer source pixel:

$$n_x = \text{clamp}\big(\lfloor x_s + 0.5f \rfloor,\; 0,\; W_s - 1\big), \qquad n_y = \text{clamp}\big(\lfloor y_s + 0.5f \rfloor,\; 0,\; H_s - 1\big)$$

### 2.2 Bilinear (`InterpolationMode::Bilinear`)
Let $x_0 = \lfloor x_s \rfloor$, $f_x = x_s - x_0 \in [0, 1)$, $y_0 = \lfloor y_s \rfloor$, $f_y = y_s - y_0 \in [0, 1)$, with clamped neighbors $x_0, x_0+1$ and $y_0, y_0+1$:

$$\text{top} = (1 - f_x)\, I(y_0, x_0) + f_x\, I(y_0, x_1)$$
$$\text{bot} = (1 - f_x)\, I(y_1, x_0) + f_x\, I(y_1, x_1)$$
$$I_{\text{out}}(y_d, x_d) = \text{round}\big(\text{clamp}((1 - f_y)\,\text{top} + f_y\,\text{bot},\; 0,\; 255)\big)$$

### 2.3 Catmull-Rom / Keys Bicubic ($a = -0.5$) (`InterpolationMode::Bicubic`)
Let $x_{\text{base}} = \lfloor x_s \rfloor$, $t = x_s - x_{\text{base}} \in [0, 1)$, sampling 4 clamped offsets $x_{\text{base}} - 1 + i$ ($i \in \{0, 1, 2, 3\}$):

$$\begin{aligned}
w_0(t) &= ((-0.5\, t + 1.0)\, t - 0.5)\, t \\
w_1(t) &= (1.5\, t - 2.5)\, t^2 + 1.0 \\
w_2(t) &= ((-1.5\, t + 2.0)\, t + 0.5)\, t \\
w_3(t) &= (0.5\, t - 0.5)\, t^2
\end{aligned}$$

Notice $\sum_{i=0}^{3} w_i(t) \equiv 1$ and affine linear functions are reproduced exactly in interior regions. Negative lobes ($w_0, w_3 \le 0$) sharpen edges relative to bilinear and can produce slight undershoot/overshoot near sharp transitions, which are clamped cleanly to `[0.0f, 255.0f]` and rounded to nearest `uint8_t` (`std::lround` / `lroundf`).

---

## 3. BGRA Alpha-Handling Semantics

For `1`-channel grayscale and `3`-channel BGR images, all channels are resampled identically. For `4`-channel BGRA images, `ResizeConfig::preserve_alpha` controls channel `3` (alpha):

- **Default (`preserve_alpha == false`)**: Interpolates **all four channels** (`B, G, R, A`) using the selected `InterpolationMode` (`Nearest`, `Bilinear`, or `Bicubic`), which is the standard choice for premultiplied/continuous alpha compositing and RGBA texture/deep-learning pipelines.
- **Explicit alpha preservation (`preserve_alpha == true`, CLI `--preserve-alpha`)**: Interpolates color channels (`B, G, R`) with the requested filter while sampling channel `3` (alpha) via **nearest-neighbor** at $(n_x, n_y)$, preventing Catmull-Rom or bilinear ringing/bleeding across hard alpha transparency cutouts and keeping `d_intermediate` limited to `3` floats per pixel during separable bicubic resampling.

---

## 4. CPU Reference & Overflow Protection

`engine::cpu::resize` ([src/cpu/resize.cpp](../src/cpu/resize.cpp)) and `validate_resize_config` ([src/common/resize.cpp](../src/common/resize.cpp)):

- Validate `input.is_valid()`, positive `target_width` and `target_height`, valid `InterpolationMode`, and `size_t` / container-capacity overflow bounds for both the output image (`dst_w * dst_h * channels`) and the separable bicubic FP32 intermediate buffer (`dst_w * src_h * active_channels * sizeof(float)`).
- Catch `std::bad_alloc` if synthetic extreme dimensions exceed host memory, keeping `output` unmodified on any error.
- Accumulate into a fresh local `ImageBuffer` and commit `output = std::move(result)` only after completion, supporting in-place aliasing (`resize_image(buf, buf, ...)`).

---

## 5. CUDA Baseline (`cuda-resize-baseline`) vs. Optimized (`cuda-resize-opt`)

### 5.1 Baseline (`src/cuda/kernels/resize.cu`)
- Single-pass `16x16` block kernel mapped over `(dst_w, dst_h)`.
- Per-invocation `cudaMalloc`/`cudaFree`, synchronous pageable `cudaMemcpy`, legacy default stream.
- Computes source coordinates and interpolation weights redundantly inside every thread; `Bicubic` evaluates the full $4 \times 4 = 16$-tap global neighborhood directly per pixel.

### 5.2 Optimized (`src/cuda/kernels/resize_opt.cu`)
Integrated with `ExecutionContext` (`run_baseline_image_kernel` and `run_opt_pipeline_ex` generalized in [src/cuda/cuda_ops.cu](../src/cuda/cuda_ops.cu) for independent input and output dimensions):

1. **Asymmetric Buffer & Stream Reuse**: `d_input` (`Ws * Hs * C`), `d_output` (`Wd * Hd * C`), and `d_intermediate` (`Wd * Hs * AC` floats for bicubic) reuse high-water-mark `DeviceBuffer` allocations alongside bounded `PinnedBuffer` staging on a single explicit `CudaStream` with persistent `GpuTimer` events (`h2d`, `kernel` / `horiz` + `vert`, `d2h`).
2. **Block-Level Shared-Memory Axis LUT Precomputation (`32x8` blocks)**:
   - Because $x_s(x_d)$ depends only on $x_d$ and $y_s(y_d)$ depends only on $y_d$, thread row `ty == 0` computes horizontal indices/weights into `__shared__` (`32` entries) and column `tx == 0` computes vertical indices/weights into `__shared__` (`8` entries) before a single unconditional `__syncthreads()`.
   - Indexing `s_x[tap][tx]` (`[4][32]`) keeps warp reads stride-1 with zero shared-memory bank conflicts.
3. **Read-Only Cache & `uchar4` Vectorization**:
   - Uses `__ldg()` across pixel gathers and packed 32-bit `uchar4` loads/stores on 4-byte aligned `CH == 4` BGRA buffers.
4. **Two-Pass Separable FP32 Bicubic (`16 -> 4 + 4` taps)**:
   - **Pass 1 (`resize_bicubic_horiz_opt_kernel`)**: Resamples `(Ws, Hs) -> (Wd, Hs)` into **unclamped `float`** intermediate storage (`d_intermediate`), cutting horizontal+vertical global neighborhood reads from `16` per pixel down to `4 + 4 = 8` without intermediate `uint8_t` rounding loss.
   - **Pass 2 (`resize_bicubic_vert_opt_kernel`)**: Coalesced reads along `dst_x` over `4` intermediate rows in `d_intermediate`, accumulates via `fmaf`, clamps `[0.0f, 255.0f]`, rounds via `lroundf`, and samples nearest-neighbor alpha from `d_input` when `preserve_alpha == true`. Both passes run asynchronously back-to-back on the same `CudaStream` with zero inter-pass CPU synchronization, recording `horiz_timer` (`kernel_horizontal_ms`) and `vert_timer` (`kernel_vertical_ms`).

---

## 6. Correctness Tolerance

- **Nearest Neighbor & Constant Images**: `0` difference (`exact_match`).
- **Bilinear & Bicubic**: `<= 1` `uint8_t` intensity level (`abs(cpu - gpu) <= 1`) due to FMA (`fmaf`) / separable summation ordering near `.5` rounding boundaries.
- **BGRA with `preserve_alpha == true`**: Alpha channel must match CPU nearest-neighbor sample byte-for-byte (`0` difference).

---

## 7. Verification Summary (Kaggle NVIDIA Tesla T4 & Local Apple M1)

- **NVIDIA Tesla T4 verification (Kaggle, `sm_75`, CUDA `13.0.88`, `-DENABLE_CUDA=ON`)**:
  - `test_resize` passed **`8 / 8`** tests (`0` skipped; [test_resize.log](../results/kaggle_verification/phase_tests/test_resize.log)).
  - CLI `--verify` (`640x480 -> 960x540` plus `640x480 -> 320x240` BGRA `--preserve-alpha`) passed across `nearest` (`max_abs_diff=0`), `bilinear` (`max_abs_diff=0..1`), and `bicubic` (`max_abs_diff=1`, `alpha_mismatches=0`).
  - Benchmarks (`1920x1080` BGR source, `warmup=3`, `iter=10`, [bench_resize_t4.csv](../results/kaggle_verification/benchmarks/bench_resize_t4.csv)): for `1920x1080 -> 2560x1440` `bicubic`, `cuda-resize-opt` reduces kernel time from `1.2202 ms` (`cuda-resize-baseline`) to **`0.7096 ms`** (`0.2653 ms` horiz + `0.4449 ms` vert, `1.72x` kernel speedup) and E2E time from `7.7459 ms` to **`5.3162 ms`** (`cpu` `1,643.6164 ms`); downscaling `1920x1080 -> 1280x720` `bicubic` runs in **`1.9715 ms`** E2E (`0.2908 ms` kernel vs baseline `3.3350 ms` / `0.3537 ms`, `cpu` `415.2887 ms`).
- **Local Apple M1 CPU verification (`-DENABLE_CUDA=OFF`)**: Earlier CPU-only logs/CSVs are preserved under [results/phase11_7/](../results/phase11_7):
- **Build (`cmake -S . -B build -DENABLE_CUDA=OFF -DBUILD_TESTS=ON && cmake --build build -j4`):** Exited `0` with **`0` compiler warnings** under `-Wall -Wextra -Wpedantic` ([results/phase11_7/local_m1_build.log](../results/phase11_7/local_m1_build.log)).
- **CTest suite (`ctest --test-dir build --output-on-failure`):** Recorded at Phase 11.7 (`144` tests total — `71` passed, `73` CUDA tests skipped via `GTEST_SKIP()`, `0` failed; [results/phase11_7/local_m1_ctest.log](../results/phase11_7/local_m1_ctest.log)).
- **CLI smoke checks:** Verified `--list-backends`, `nearest`, `bilinear`, `bicubic` (`--preserve-alpha` and default), and `BackendUnavailable` stub on `cuda-resize-opt` ([results/phase11_7/local_m1_cli_smoke.log](../results/phase11_7/local_m1_cli_smoke.log)).

### Local Apple M1 CPU Benchmark Results (`--warmup 2 --iterations 5`)
Measured under default CMake build settings (`-DENABLE_CUDA=OFF`, 3-channel BGR deterministic inputs) and saved in [results/phase11_7/resize_benchmarks_m1_cpu.csv](../results/phase11_7/resize_benchmarks_m1_cpu.csv):

| Interpolation | Direction | Source → Target | Median (ms) | Min (ms) | Max (ms) | Avg (ms) | Stddev (ms) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `nearest` | Upscale | `640x480 -> 1920x1080` | `77.4314` | `76.8295` | `77.6200` | `77.3805` | `0.3224` |
| `nearest` | Upscale | `1280x720 -> 3840x2160` | `309.3960` | `308.7900` | `310.1665` | `309.4023` | `0.5424` |
| `nearest` | Downscale | `1920x1080 -> 640x480` | `11.5015` | `11.4143` | `11.6825` | `11.5229` | `0.0984` |
| `nearest` | Downscale | `3840x2160 -> 1280x720` | `34.6300` | `34.5545` | `35.2054` | `34.7435` | `0.2648` |
| `bilinear` | Upscale | `640x480 -> 1920x1080` | `178.1358` | `177.5710` | `179.0499` | `178.2543` | `0.5406` |
| `bilinear` | Upscale | `1280x720 -> 3840x2160` | `716.4796` | `713.9953` | `728.3817` | `718.1662` | `5.8528` |
| `bilinear` | Downscale | `1920x1080 -> 640x480` | `26.4800` | `26.3778` | `27.0085` | `26.5686` | `0.2522` |
| `bilinear` | Downscale | `3840x2160 -> 1280x720` | `81.2105` | `80.0146` | `116.4124` | `87.9926` | `15.9145` |
| `bicubic` | Upscale | `640x480 -> 1920x1080` | `471.9200` | `471.0610` | `472.8894` | `472.0395` | `0.7171` |
| `bicubic` | Upscale | `1280x720 -> 3840x2160` | `1892.7423` | `1885.5292` | `1904.8018` | `1893.4070` | `7.0957` |
| `bicubic` | Downscale | `1920x1080 -> 640x480` | `70.6753` | `70.1580` | `70.9585` | `70.6065` | `0.3370` |
| `bicubic` | Downscale | `3840x2160 -> 1280x720` | `211.7820` | `210.8782` | `213.4756` | `211.8227` | `1.0064` |

---

## 8. Known Limitations

1. **Downscaling alias filtering (point-sampled Catmull-Rom / Bilinear)**: Half-pixel Bilinear and Catmull-Rom Bicubic sample fixed `2x2` / `4x4` neighborhoods around $(x_s, y_s)$ without adaptive area/box pre-filtering (`INTER_AREA`) on extreme downscale factors ($> 4\times$), which is standard for separable interpolation kernels but can show aliasing on high-frequency downscales.
2. **CUDA grid height bound**: `compute_resize_grid` enforces CUDA's hardware `grid.y <= 65535` launch limit (max output height `524,280` for `32x8` blocks and `1,048,560` for `16x16` blocks).
3. **Separable bicubic intermediate footprint**: Stores `dst_w * src_h * active_channels * sizeof(float)` bytes in `ExecutionContext::Impl::d_intermediate`; extreme asymmetric upscales (e.g., wide `dst_w` on tall `src_h`) allocate proportionally more intermediate VRAM than single-pass baseline.
4. **Single-architecture verification**: CUDA tests and benchmarks were executed on NVIDIA Tesla T4 (`sm_75`); dedicated `nsys`/`ncu` traces and verification on `sm_80`/`sm_89` were not performed.
