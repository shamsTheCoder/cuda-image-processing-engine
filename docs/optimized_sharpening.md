# Optimized CUDA Sharpening (`cuda-sharp-opt`)

Phase 10.3.4 introduces `cuda-sharp-opt` (`Backend::CudaSharpOpt`), a shared-memory separable unsharp-masking backend in `src/cuda/kernels/sharpen_opt.cu` and `src/cuda/cuda_ops.cu` (`detail::sharpen_cuda_opt_shared_impl`).

All prior implementations (`cpu`, `cuda-baseline`, `cuda-opt`, `cuda-sep`, `cuda-shared`, and `cuda-sobel-shared`) remain unmodified.

---

## 1. Existing Sharpening Audit and Mathematical Semantics

Both `src/cpu/sharpen.cpp` and `src/cuda/kernels/sharpen.cu` (`sharpen_baseline_kernel`, used by `cuda-baseline` and `cuda-opt`) share the same unsharp masking specification:

- **Formula**: `output = clamp(original + amount * (original - blurred), 0, 255)`
- **Gaussian weight precision**: `generate_gaussian_kernel_2d` accumulates `std::exp(-dist_sq / (2 * sigma^2))` in `double`, normalizes in `double`, and casts to `float`.
- **Accumulation precision**: Input `uint8_t` samples are converted to `float` and summed in `float` directly without intermediate 8-bit quantization of `blurred`.
- **Boundary handling**: Clamp-to-edge (`clamp_coord(coord, max_inclusive)`).
- **Rounding and clamping**: `sharpened` is clamped to `[0.0f, 255.0f]` and rounded once via `std::lround` / `lroundf`.
- **Supported channels and alpha handling**: `1`, `3`, and `4` channels; on 4-channel BGRA inputs, B/G/R are sharpened and alpha (`channel 3`) is copied bit-exact from input.
- **Supported parameters**: Odd Gaussian kernel size `{3, 5, 7}` (default `5`), finite `sigma > 0` (default `1.0f`), finite `sharpen_strength >= 0` (default `1.0f`).

### Bottleneck in `cuda-opt` (`sharpen_baseline_kernel`)

In Phase 10.2, `cuda-opt` eliminated per-call `cudaMalloc`/`cudaFree` and pageable transfers, but still launched `sharpen_baseline_kernel` (`16x16` block, `K x K` 2D loop in global memory). Nsight Compute profiling at `1920x1080` (`585 MHz` locked SM clock) confirms that `sharpen_baseline_kernel` saturates L1/TEX cache with uncoalesced neighbor reads:

- **L1/TEX cache throughput**: `98.17%` (`k=5`), `98.24%` (`k=7`)
- **Total theoretical L2 global sectors**: `26,421,168` (`k=5`), `50,812,704` (`k=7`) (`74%` excessive uncoalesced sectors)
- **Global load requests**: `6,674,400` (`k=5`), `12,895,200` (`k=7`)
- **LG throttle warp stalls**: `32,080` (`k=5`), `63,695` (`k=7`)
- **Locked-clock kernel duration**: `2.45 ms` (`k=5`), `4.67 ms` (`k=7`)

---

## 2. Two-Pass Separable + Fused Sharpening Architecture

### 2.1 Gaussian Separability and Pipeline Design

Because `G_2D(dx, dy) = G_1D(dx) * G_1D(dy)`, 2D Gaussian blur factors into horizontal and vertical 1D passes generated via `generate_gaussian_kernel_1d`, reducing filter taps from `K^2` (`9 / 25 / 49`) to `2K` (`6 / 10 / 14`).

Instead of a 3-pass pipeline (`Horizontal Blur -> Vertical Blur into full blurred image -> Sharpen Kernel`), `cuda-sharp-opt` executes **two fused passes** inside `ExecutionContext` (`run_gaussian_two_pass` / `run_opt_pipeline_ex`) on a single CUDA stream with zero inter-pass CPU sync:

1. **Pass 1 (`sharpen_horizontal_shared_kernel<BW, BH, CH>`)**:
   - Cooperatively loads a `(BW + 2 * radius) x BH` input slice into row-major interleaved shared memory (`row_stride` padded odd).
   - Converts `uint8_t -> float` once per loaded pixel (`uchar4` coalesced loads for `CH = 4`, contiguous `bi = tx` loads for `CH = 1, 3`).
   - Evaluates the horizontal 1D Gaussian convolution in `float` and writes unrounded active channels (`1` or `3`, excluding BGRA alpha) to reusable `ExecutionContext::d_intermediate` (`24.88 MB` at `1920x1080` BGR/BGRA).
2. **Pass 2 (`sharpen_vertical_fused_shared_kernel<BW, BH, CH>`)**:
   - Cooperatively loads a `BW x (BH + 2 * radius)` strip from `d_intermediate` into row-major interleaved shared memory (`gcd(AC, 32) == 1` keeps loads/stores conflict-free for warp-wide blocks).
   - Computes the vertical 1D Gaussian blur `blurred` in `float`.
   - Reads the corresponding original pixel directly once from `d_input` (`uchar4` coalesced read/write for `CH = 4` preserving alpha bit-exact, channel-wise reads for `CH = 1, 3`), evaluates `clamp(orig + amount * (orig - blurred), 0, 255)`, rounds via `lroundf`, and writes directly to `d_output`.

### 2.2 Intermediate Memory Traffic Savings

Fusing vertical convolution with unsharp masking eliminates a full-resolution blurred buffer allocation/write/read plus a 3rd kernel launch:

- **Eliminated full-image blur traffic**: Avoids writing and reading back a separate `1920x1080x3` buffer (`6.22 MB` read + `6.22 MB` write if `uint8_t`, or `24.88 MB` read + `24.88 MB` write if `float` to avoid double rounding) and skips BGRA alpha in `d_intermediate` (`24.88 MB` vs `33.18 MB` at 1080p).
- **2 kernel launches vs 3** (`nsys` median inter-pass H->V gap on one CUDA stream: `6.27 us` at `1080p`).

### 2.3 Mathematical Equivalence

- Because `d_intermediate` holds **unrounded `float`** horizontal sums, Pass 2 sees full floating-point blur precision before computing `amount * (orig - blurred)` and rounding once with `lroundf`.
- Only 2D-vs-separable floating-point summation associativity differs (`~O(1e-5)` ULP delta before final rounding), maintaining `max_diff <= 1` LSB across all tested randomized/synthetic/Full HD inputs (`kMaxPixelDiff = 1`), bit-exact BGRA alpha, bit-exact `amount = 0.0` identity, and `0/921,600` byte differences against `cpu`, `cuda-baseline`, and `cuda-opt` on `sample_input.png` across `k = 3, 5, 7`, `amount = 0.0, 1.5, 2.0`, and all `--tile` modes.

---

## 3. Shared-Memory Layout, Tile Selection, and Hardware Profile

`FilterConfig::sharpen_tile` supports `auto` (`32x8`), `16x16`, `32x8`, and `32x16`.

### Resources and Locked-Clock Nsight Compute Comparison (`1920x1080`, 585 MHz)

| Metric (1080p BGR, `amount = 1.5`) | `cuda-opt` (`k=5`) | `cuda-sharp-opt` `16x16` (`k=5`) | `cuda-sharp-opt` `32x8` (`k=5`) | `cuda-sharp-opt` `32x16` (`k=5`) | `cuda-opt` (`k=7`) | `cuda-sharp-opt` `32x8` (`k=7`) |
| --- | --- | --- | --- | --- | --- | --- |
| Grid Size | `8,160` (`16x16`) | `8,160` | `8,100` | `4,080` | `8,160` (`16x16`) | `8,100` |
| Duration (585 MHz) | `2.45 ms` | `1.20 ms` (`608.6 + 595.2 us`) | **`0.99 ms` (`484.3 + 504.2 us`)** | `1.12 ms` (`564.9 + 550.3 us`) | `4.67 ms` | **`1.07 ms` (`518.0 + 547.7 us`)** |
| Speedup vs `cuda-opt` (585 MHz) | `1.00x` | `2.04x` | **`2.48x`** | `2.20x` | `1.00x` | **`4.38x`** |
| Registers / Thread (H / V) | `61` | `52 / 56` | `52 / 56` | `52 / 56` | `61` | `52 / 56` |
| Dynamic Shared Mem / Blk (H / V) | `0 / 0` | `3.90 / 3.92 KB` | `3.49 / 4.66 KB` | `6.98 / 7.76 KB` | `0 / 0` | `3.68 / 5.43 KB` |
| Theoretical / Achieved Occ. | `100% / 95.7%` | `100% / 93.4% H, 90.3% V` | `100% / 93.3% H, 91.6% V` | `100% / 93.2% H, 91.6% V` | `100% / 96.6%` | `100% / 92.6% H, 90.9% V` |
| Global L2 Sectors (H + V) | `26,421,168` | `6,679,432` | `6,024,240` (**`4.39x`** drop) | `5,842,304` | `50,812,704` | `6,477,840` (**`7.84x`** drop) |
| Excessive Shared Wavefronts (H / V) | `0 / 0` | `1.43M / 1.22M` | **`0 / 0`** | **`0 / 0`** | `0 / 0` | **`0 / 0`** |
| LG Throttle Stalls (warp samples) | `32,080` | `2,539` | **`755`** (**`42.5x`** drop) | `1,369` | `63,695` | **`1,017`** (**`62.6x`** drop) |

### Why `32x8` Is Selected for `TileConfig::Auto`

1. **Zero shared-memory excessive wavefronts across `k = 3, 5, 7`**: In `16x16`, a 32-thread warp spans two block rows, causing `1,428,960` (Pass 1) + `1,216,800` (Pass 2) excessive shared wavefronts (`100%` shared-memory replay overhead). Both `32x8` and `32x16` keep each 32-thread warp on a single row (`BW = 32`), achieving **`0` excessive shared wavefronts even at `k = 3`** thanks to the row-major interleaved horizontal layout.
2. **Higher warp scheduling efficiency than `32x16`**: `32x8` runs 256-thread blocks (`3.49 KB` / `4.66 KB` shared mem vs `6.98 KB` / `7.76 KB`), halving `lg_throttle` and `mio_throttle` warp stalls (`2,374` vs `3,775` `mio_throttle` across H+V) and finishing faster on both locked-clock `ncu` (`988.5 us` vs `1,115.2 us`) and full-boost sweeps (`k=5` and `k=7`).
3. **Register usage below Turing's 64-register occupancy threshold**: Pass 1 uses `49 / 52 / 56` registers (`CH = 4 / 3 / 1`) and Pass 2 uses `56 / 56 / 64` registers (`CH = 4 / 3 / 1`) with `0` register spills, preserving `100%` theoretical occupancy (`>90%` achieved).
4. **Honest assessment of `k = 3` vs `k = 5, 7` and remaining local stack frames**:
   - At `k = 3`, a `3x3` stencil only performs `9` global taps in `cuda-opt` while two-pass separable requires writing `30.4 MB` and reading `53.9 MB` of `float` intermediate data in DRAM (`56.6%` / `50.9%` DRAM throughput), so `cuda-sharp-opt` kernel speedup is modest (`1.18x` to `1.29x`; `1.05x` to `1.10x` E2E). At `k = 5` and `k = 7`, L1/global reuse dominates and `cuda-sharp-opt` cuts kernel latency by `2.09x` to `4.21x` (up to `5.64x` vs `cuda-baseline` at 4K `k=7`).
   - Both `sharpen_opt.cu` passes currently index a local array `float w_reg[7]` by runtime `kernel_size`, resulting in a `32`-byte stack frame (`4.92M` local sectors at `k=5` cached in L1, `0` spilling requests). Storing weights in shared memory (`28` bytes) or specializing `kernel_size in {3, 5, 7}` would eliminate that L1 local traffic.

---

## 4. Measured Tesla T4 Benchmark Results (`--backend all --warmup 3 --iterations 10`)

### `k = 5, sigma = 1.0, amount = 1.0` (`benchmark_sharpen_k5_t4.csv`)

| Resolution | Backend | Median E2E (ms) | Kernel (ms) | H2D / D2H (ms) | CPU Speedup | Kernel vs `cuda-opt` |
| --- | --- | --- | --- | --- | --- | --- |
| `640x480` | `cpu` | `260.0578` | - | - | `1.00x` | - |
| `640x480` | `cuda-baseline` | `1.1316` | `0.2884` | `0.2706 / 0.2390` | `229.82x` | `1.00x` |
| `640x480` | `cuda-opt` | `0.6189` | `0.2894` | `0.0883 / 0.0769` | `420.18x` | `1.00x` |
| `640x480` | **`cuda-sharp-opt`** | **`0.4768`** | **`0.1387`** (`0.0676 + 0.0701`) | `0.0876 / 0.0804` | **`545.39x`** | **`2.09x`** |
| `1920x1080` | `cpu` | `1771.0876` | - | - | `1.00x` | - |
| `1920x1080` | `cuda-baseline` | `6.6794` | `2.4654` | `1.3115 / 1.2761` | `265.15x` | `1.00x` |
| `1920x1080` | `cuda-opt` | `4.8273` | `2.4642` | `0.5427 / 0.4852` | `366.89x` | `1.00x` |
| `1920x1080` | **`cuda-sharp-opt`** | **`2.9659`** | **`0.8092`** (`0.3938 + 0.4157`) | `0.5359 / 0.4857` | **`597.16x`** | **`3.05x`** |
| `3840x2160` | `cpu` | `7818.7302` | - | - | `1.00x` | - |
| `3840x2160` | `cuda-baseline` | `25.6661` | `7.0703` | `5.9803 / 5.5680` | `304.63x` | `1.04x` |
| `3840x2160` | `cuda-opt` | `20.2347` | `6.8009` | `2.0904 / 1.9044` | `386.40x` | `1.00x` |
| `3840x2160` | **`cuda-sharp-opt`** | **`15.6968`** | **`2.5642`** (`1.2351 + 1.3292`) | `2.0907 / 1.9075` | **`498.11x`** | **`2.65x`** |

### `k = 7, sigma = 1.6, amount = 1.0` (`benchmark_sharpen_k7_t4.csv`)

| Resolution | Backend | Median E2E (ms) | Kernel (ms) | CPU Speedup | Kernel vs `cuda-opt` |
| --- | --- | --- | --- | --- | --- |
| `640x480` | `cuda-opt` / **`cuda-sharp-opt`** | `1.0404` / **`0.5299`** | `0.7083` / **`0.1896`** | **`889.54x`** | **`3.74x`** (`1.96x` E2E) |
| `1280x720` | `cuda-opt` / **`cuda-sharp-opt`** | `3.0114` / **`1.4736`** | `2.0440` / **`0.5108`** | **`958.87x`** | **`4.00x`** (`2.04x` E2E) |
| `1920x1080` | `cuda-opt` / **`cuda-sharp-opt`** | `6.9332` / **`3.2483`** | `4.6752` / **`1.1108`** | **`1056.70x`** | **`4.21x`** (`2.13x` E2E) |
| `3840x2160` | `cuda-opt` / **`cuda-sharp-opt`** | `21.0842` / **`15.6012`** | `7.9458` / **`2.4502`** | **`863.95x`** | **`3.24x`** (`5.64x` vs base, `1.35x` E2E vs opt) |

---

## 5. CLI and Benchmark Usage

```bash
# Optimized shared-memory separable sharpening
./build/app/imgproc_cli \
  --op sharpen \
  --backend cuda-sharp-opt \
  --tile auto \
  --kernel-size 5 \
  --sigma 1.0 \
  --amount 1.5 \
  --input input.png \
  --output sharpened.png

# Benchmark CPU, cuda-baseline, cuda-opt, and cuda-sharp-opt together
./build/app/benchmark_runner \
  --op sharpen \
  --backend all \
  --kernel-size 5 \
  --sigma 1.0 \
  --amount 1.0 \
  --warmup 3 \
  --iterations 10 \
  --csv results/phase10_3_4/benchmark_sharpen_k5_t4.csv
```
