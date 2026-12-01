# Separable Gaussian Blur Optimization (`cuda-sep`)

This document explains the mathematical basis, GPU architecture, numerical precision guarantees, and performance tradeoffs of the two-pass separable Gaussian blur backend (`Backend::CudaSeparable`, CLI flag `--backend cuda-sep`) implemented in [gaussian_blur_separable.cu](../src/cuda/kernels/gaussian_blur_separable.cu) and [cuda_ops.cu](../src/cuda/cuda_ops.cu).

## 1. Full 2D Gaussian Convolution (`cuda-baseline` / `cuda-opt`)

A standard 2D Gaussian blur of odd kernel width $K \in \{3, 5, 7\}$ (radius $r = (K - 1) / 2$) computes each output pixel as a weighted sum over a $K \times K$ window:

$$O(x, y) = \sum_{dy=-r}^{r} \sum_{dx=-r}^{r} W_{2D}(dy + r, dx + r) \cdot I(\text{clamp}(x + dx), \text{clamp}(y + dy))$$

This requires **$K^2$ multiply-adds and $K^2$ image neighborhood reads per pixel per channel** (`9` for `3x3`, `25` for `5x5`, `49` for `7x7`). Phase 10.1/10.3.1 Nsight Compute profiling showed that issuing all $K^2$ global loads per thread saturates the L1/TEX cache (`~98.1%` throughput) and stalls warps heavily on the Local/Global (`LG`) throttle queue (`lg_throttle`).

## 2. Gaussian Separability

Because the unnormalized 2D isotropic Gaussian function factors cleanly into a product of two orthogonal 1D Gaussians:

$$G_{2D}(dx, dy) = \exp\left(-\frac{dx^2 + dy^2}{2\sigma^2}\right) = \exp\left(-\frac{dx^2}{2\sigma^2}\right) \cdot \exp\left(-\frac{dy^2}{2\sigma^2}\right) = G_{1D}(dx) \cdot G_{1D}(dy)$$

the 2D convolution can be decomposed identically into two consecutive 1D convolutions using the normalized 1D weight vector `generate_gaussian_kernel_1d(kernel_size, sigma)`:

$$T(x, y) = \sum_{dx=-r}^{r} w_{1D}[dx + r] \cdot I(\text{clamp}(x + dx), y)$$

$$O(x, y) = \sum_{dy=-r}^{r} w_{1D}[dy + r] \cdot T(x, \text{clamp}(y + dy))$$

Arithmetic and tap complexity drops from **$O(K^2)$ to $O(2K)$**:
- `3x3`: $9 \rightarrow 3 + 3 = 6$ taps ($1.5\times$ reduction)
- `5x5`: $25 \rightarrow 5 + 5 = 10$ taps ($2.5\times$ reduction)
- `7x7`: $49 \rightarrow 7 + 7 = 14$ taps ($3.5\times$ reduction)

## 3. Two-Pass Execution Pipeline

Both passes execute back-to-back in the single CUDA stream owned by `ExecutionContext` with **zero host-device transfers** and **zero synchronization** between passes:

1. **Horizontal Pass (`gaussian_blur_horizontal_kernel`)**:
   - Reads `const uint8_t* d_input` with clamp-to-edge along $x$ (`dx` in `[-radius, radius]`).
   - Computes blurred color channels (`1` for grayscale, `3` for BGR/BGRA) in `float` and writes the exact unrounded `float` result into `d_intermediate`.
2. **Vertical Pass (`gaussian_blur_vertical_kernel`)**:
   - Reads `const float* d_intermediate` with clamp-to-edge along $y$ (`dy` in `[-radius, radius]`).
   - Accumulates the 1D vertical weighted sum in `float`, clamps to `[0.0f, 255.0f]`, rounds once with `lroundf`, and writes `uint8_t` to `d_output`.
   - On 4-channel BGRA inputs, copies alpha directly from `d_input[center + 3]` so alpha stays bit-exact without wasting intermediate buffer space.

## 4. Reusable Intermediate GPU Buffer

`ExecutionContext` owns a reusable `DeviceBuffer<float> d_intermediate` sized to `width * height * active_channels * sizeof(float)` (`3` active channels even for 4-channel BGRA).

- Uses high-water-mark allocation (`ensure_capacity`): larger frames grow the buffer once, while smaller subsequent frames reuse the existing allocation with zero `cudaMalloc`/`cudaFree` calls.
- Wait for completion is handled by the single end-of-pipeline `cudaStreamSynchronize` before host output copy, and `ExecutionContext::reset()` releases all device buffers deterministically.

## 5. Memory Access Behavior and Block Geometry

- Both kernels launch `32x8` blocks (256 threads/block). Unlike `16x16` blocks (where one 32-thread warp straddles two 16-pixel half-rows), a `32x8` block aligns all 32 warp threads along a single contiguous row $y$ (`x = 0..31`).
- In Nsight Compute at `1920x1080`, switching from full 2D (`k=5` / `k=7`) to `cuda-sep`:
  - Reduced global load sectors from `24.86M` to `15.99M` (`k=5`) and from `49.26M` to `22.47M` (`k=7`).
  - Reduced global store sectors on output writes by `25%` (`777,600` to `583,200`) due to full-warp row alignment.
  - Reduced `lg_throttle` warp stall samples by `6.06x` (`k=5`) and `8.34x` (`k=7`).
- Remaining overhead without shared-memory tiling (deferred to Phase 10.3.2): both passes still read overlapping 1D neighbors via L1 (`L1/TEX throughput ~97 to 98%`) and `float` intermediate traffic hits GDDR6 (`~25 to 33%` DRAM throughput) because `24.88 MB` (at 1080p BGR) exceeds T4's 4 MiB L2 cache.

## 6. Numerical Precision and Differences

- Storing Pass 1 output as **unrounded `float`** rather than quantized `uint8_t` avoids intermediate 8-bit rounding errors.
- Only floating-point summation associativity differs between full 2D summation and horizontal-then-vertical evaluation.
- Verified on Tesla T4: constant images remain bit-exact, BGRA alpha remains bit-exact, `sample_input.png` across `k=3, 5, 7` matched `cpu`, `cuda-baseline`, and `cuda-opt` with **`max_diff = 0` (`0 / 921,600` bytes)**, and randomized/Full HD inputs stay strictly within `<= 1` LSB (`kMaxPixelDiff = 1`).

## 7. Performance Tradeoffs

- **`3x3` (`9 -> 6` taps)**: Because arithmetic reduction is only `1.5x` while the `float` intermediate buffer adds 4 bytes/channel write + read traffic, kernel speedup is modest (`1.08x to 1.15x`), and end-to-end latency is nearly tied with Phase 10.2 `cuda-opt`.
- **`5x5` (`25 -> 10` taps)**: Kernel time drops **`2.07x to 2.74x`** vs. `cuda-opt` (`1.17x to 1.40x` end-to-end speedup over `cuda-opt`, `1.49x to 2.40x` over `cuda-baseline`).
- **`7x7` (`49 -> 14` taps)**: Kernel time drops **`3.17x to 3.46x`** vs. `cuda-opt` (`3.28x` vs. `cuda-opt` / `4.80x` vs. `cuda-baseline` at 4K), delivering **`1.33x to 1.98x`** end-to-end speedup over `cuda-opt` and **`1.69x to 2.76x`** over `cuda-baseline`.

## 8. CLI and Benchmark Usage

```bash
./build/app/imgproc_cli \
  --op gaussian-blur \
  --backend cuda-sep \
  --kernel-size 7 \
  --sigma 1.8 \
  --input input.png \
  --output blurred_sep.png

./build/app/benchmark_runner \
  --op gaussian-blur \
  --backend all \
  --kernel-size 5 \
  --sigma 1.4 \
  --warmup 3 \
  --iterations 10 \
  --csv results/phase10_3_1/benchmark_gaussian_k5_t4.csv
```
