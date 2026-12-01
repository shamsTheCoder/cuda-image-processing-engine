# Gaussian Blur Implementation

## What Gaussian Blur Does

Gaussian blur smooths an image by replacing each pixel with a weighted average of its local neighborhood. Pixels near the center receive the highest weight, while pixels farther away contribute progressively less, reducing high-frequency noise and fine detail without introducing ringing artifacts.

## How Convolution Works

For a square odd kernel of size $K \times K$ with radius $r = (K - 1) / 2$, each output pixel at $(x, y)$ is computed as:

$$O(x, y) = \sum_{dy=-r}^{r} \sum_{dx=-r}^{r} W(dy + r, dx + r) \cdot I(x + dx, y + dy)$$

The kernel weights $W$ are generated from the 2D Gaussian function and normalized so that their sum equals `1.0`:

$$G(dx, dy) = \exp\left(-\frac{dx^2 + dy^2}{2 \sigma^2}\right), \qquad W(dy + r, dx + r) = \frac{G(dx, dy)}{\sum_{i,j} G(i, j)}$$

Because the weights sum to `1.0`, overall image brightness stays preserved (a solid-color region stays the exact same color).

## Kernel Size and Sigma

- **Kernel size (`--kernel-size`):** Sets the spatial neighborhood width (`3`, `5`, or `7` pixels wide). Larger kernels inspect more surrounding pixels (`3x3` = 9 samples, `5x5` = 25 samples, `7x7` = 49 samples per channel per pixel), increasing both the smoothing radius and the amount of memory read work.
- **Sigma (`--sigma`):** Standard deviation ($\sigma > 0$) controlling how rapidly weights fall off from the center:
  - Small $\sigma$ (for example `0.5`) concentrates weight on the center pixel, yielding subtle smoothing.
  - Larger $\sigma$ (for example `2.0`) distributes weight more broadly across neighbors, producing stronger blur. If $\sigma$ is large relative to the kernel size, increasing `--kernel-size` avoids clipping the tails of the bell curve.

## Boundary Handling

Both CPU and CUDA use **clamp-to-edge** coordinate clamping:

- Coordinates outside `[0, width - 1]` or `[0, height - 1]` clamp to the nearest edge pixel (`std::clamp(coord, 0, max)`).
- Clamp-to-edge prevents dark vignette borders caused by zero-padding and remains safe for arbitrary dimensions, including `1x1` images and images smaller than the convolution kernel (for example, a `2x2` image convolved with a `7x7` kernel).

On 4-channel BGRA inputs, B, G, and R channels are blurred independently while the alpha channel is copied unchanged.

## CPU vs. Baseline CUDA Design

- **CPU (`src/cpu/gaussian_blur.cpp`):** Iterates sequentially over rows and columns, reading from the host `ImageBuffer` and clamping and rounding (`std::lround`) each channel in `float`.
- **CUDA Baseline (`src/cuda/kernels/gaussian_blur.cu`):** Launches a 2D grid of `16x16` thread blocks where each thread computes one output pixel. Threads read neighbor pixels and precomputed kernel weights directly from GPU global memory, matching the CPU summation order and using `lroundf` after `[0.0f, 255.0f]` clamping.
- **Intentional Baseline Scope:** Shared memory tiling, constant-memory filter storage, separable 1D-x-1D decomposition, pinned memory, and CUDA streams were deferred to separate optimization backends (`cuda-opt`, `cuda-sep`, `cuda-shared`, documented in [separable_gaussian_blur.md](separable_gaussian_blur.md) and [shared_memory_gaussian_blur.md](shared_memory_gaussian_blur.md)) so `cuda-baseline` remains unaltered for direct comparison.

## How to Run Gaussian Blur via CLI

```bash
./build/app/imgproc_cli \
  --op gaussian-blur \
  --backend cuda-baseline \
  --kernel-size 5 \
  --sigma 1.4 \
  --input input.png \
  --output blurred.png
```

## How to Benchmark Gaussian Blur

Benchmark `3x3` and `5x5` across standard resolutions (`640x480` through `3840x2160`):

```bash
./build/app/benchmark_runner \
  --op gaussian-blur \
  --backend all \
  --kernel-size 3 \
  --sigma 1.0 \
  --warmup 3 \
  --iterations 10 \
  --csv results/phase7/benchmark_gaussian_k3_t4.csv

./build/app/benchmark_runner \
  --op gaussian-blur \
  --backend all \
  --kernel-size 5 \
  --sigma 1.4 \
  --warmup 3 \
  --iterations 10 \
  --csv results/phase7/benchmark_gaussian_k5_t4.csv
```
