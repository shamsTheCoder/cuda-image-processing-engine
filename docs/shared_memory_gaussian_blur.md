# Shared-Memory Separable Gaussian Blur (`cuda-shared`)

This document describes the architecture, tiling strategy, bank-conflict elimination, occupancy tradeoffs, and Tesla T4 profiling results for the shared-memory separable Gaussian blur backend (`Backend::CudaShared`, CLI flag `--backend cuda-shared`), implemented in [gaussian_blur_shared.cu](../src/cuda/kernels/gaussian_blur_shared.cu) and [cuda_ops.cu](../src/cuda/cuda_ops.cu).

Previous backends (`cpu`, `cuda-baseline`, `cuda-opt`, and `cuda-sep`) remain unchanged as direct reference baselines.

## 1. Global Memory vs. Shared Memory

In the Phase 10.3.1 `cuda-sep` backend, each thread reads $K \in \{3, 5, 7\}$ neighbor elements directly from global memory (`uint8_t*` input in Pass 1, `float*` intermediate in Pass 2). Adjacent threads in a thread block share almost their entire filter window (`K - 1` overlapping neighbors per step), so every pixel is requested multiple times from the memory subsystem (`L1/TEX` cache throughput reaches `96.3% to 98.2%` on Tesla T4).

`cuda-shared` replaces those repeated per-thread global reads with **on-chip CUDA shared memory**:

- **Pass 1 (Horizontal)**: Loads an entire `(BW + 2 * radius) x BH` input tile (image block plus left/right halo) from global memory **once**, converts `uint8_t -> float` once per loaded pixel rather than $K$ times per pixel, and computes horizontal 1D convolution exclusively from shared memory.
- **Pass 2 (Vertical)**: Loads a `BW x (BH + 2 * radius)` slice of the `float` intermediate buffer (image block plus top/bottom halo) from global memory **once** into shared memory, then computes vertical 1D convolution from shared memory before rounding (`lroundf`) and writing `[0, 255]` `uint8_t` output.

Because intermediate values stay `float` across both passes and clamp-to-edge coordinates match CPU and `cuda-sep` semantics, numerical parity remains within `<= 1` LSB against 2D CPU/`cuda-baseline`/`cuda-opt` and verified bit-exact (`0` byte difference out of `2,764,800` bytes across `k=3, 5, 7`) against `cuda-sep` on `sample_input.png`.

## 2. Cooperative Tile Loading and Halo Regions

For block dimensions `(BW, BH)` and kernel radius $r = (K - 1) / 2$:

- **Horizontal shared tile**:
  - Dimensions: `tile_w = BW + 2 * radius`, height `BH`, active color channels `AC` (`1` for grayscale, `3` for BGR/BGRA; BGRA alpha bypasses shared memory and copies directly in Pass 2).
  - Row stride: `stride_x = tile_w + ((tile_w & 1) == 0 ? 1 : 0)` (padded odd) with channel-planar shared layout `s_tile[(c * BH + ty) * stride_x + px]`.
  - When a block's entire row+halo sits strictly inside `[0, width)` (`bx >= radius && bx + BW + radius <= width`), threads cooperatively load contiguous row bytes `for (int bi = tx; bi < tile_w * CH; bi += BW)` so warp memory accesses coalesce cleanly. Edge blocks fall back to per-pixel clamp-to-edge coordinate clamping.
  - Halo overhead ratio (pixels loaded / pixels output):
    - `32x8`: `(32 + 2r) / 32` -> `1.06x` (`k=3`), `1.13x` (`k=5`), `1.19x` (`k=7`).
    - `16x16`: `(16 + 2r) / 16` -> `1.13x` (`k=3`), `1.25x` (`k=5`), `1.38x` (`k=7`).
- **Vertical shared tile**:
  - Dimensions: width `BW`, height `tile_h = BH + 2 * radius`.
  - Threads loop vertically `for (int tile_y = ty; tile_y < tile_h; tile_y += BH)` clamping `sy = clamp_coord(by - radius + tile_y, height - 1)`.
  - Halo overhead ratio:
    - `32x8` (`BH = 8`): `(8 + 2r) / 8` -> `1.25x` (`k=3`), `1.50x` (`k=5`), `1.75x` (`k=7`).
    - `16x16` / `32x16` (`BH = 16`): `(16 + 2r) / 16` -> `1.13x` (`k=3`), `1.25x` (`k=5`), `1.38x` (`k=7`).

## 3. Thread Synchronization (`__syncthreads()`)

All threads in a thread block participate in cooperative loading **before** the out-of-bounds early exit (`if (x >= width || y >= height) return;`). Only after the single unconditional `__syncthreads()` barrier finishes does an out-of-bounds edge thread return. This prevents partial-tile barrier deadlocks and guarantees zero uninitialized shared-memory reads by valid edge pixels.

## 4. Shared-Memory Bank Conflicts (And How Nsight Compute Caught a Subtle Defect)

Shared memory on Turing (`sm_75`) has `32` 4-byte banks; simultaneous accesses by threads in the same warp to distinct addresses in the same bank serialize into extra replay wavefronts.

1. **Initial Vertical Layout Defect (Caught by `ncu`)**:
   An initial planar vertical shared layout `s_tile[(c * tile_h + tile_y) * (BW + 1) + px]` scattered interleaved `float` BGR channels across channel planes during cooperative load (`for fi = tx; fi < BW * 3; fi += BW`). With `tile_h = 14` (`k=7`) and `BW + 1 = 33`, plane stride `14 * 33 = 462 ≡ 14 (mod 32)` caused channels `0`, `1`, and `2` within each 32-thread warp store to overlap on shared banks. Nsight Compute reported **`243,000` (`k=3`), `291,600` (`k=5`), and `340,200` (`k=7`) shared store bank conflicts** (`2.0x` store wavefronts), plus integer divmod overhead (`/ AC`) inflated register usage to **`66` registers/thread** (`75%` theoretical occupancy limit).

2. **Bank-Conflict-Free Vertical Fix**:
   Switching the vertical shared tile to an interleaved row-major layout `s_tile[tile_y * row_stride + fi]` with `row_stride = BW * AC + ((BW * AC & 1) == 0 ? 1 : 0)` (`97` floats for `32x8` BGR):
   - **Shared stores during cooperative load**: Consecutive threads `fi = tx` write consecutive 4-byte floats (`32` adjacent banks -> **0 bank conflicts**) with zero `/ AC` integer division on interior tiles.
   - **Shared loads during vertical convolution**: For fixed channel `c` and row `base_row + dy`, thread `tx = 0..31` reads `tx * AC + c`. Because `gcd(AC, 32) == 1` for both `AC = 1` and `AC = 3`, `{tx * AC mod 32}` is a bijection across all 32 banks (**0 load bank conflicts**).
   - **Compiler register savings**: Register usage dropped from **`66 -> 56` registers/thread**, crossing Turing's `64`-register cliff (`4` blocks/SM * `256` threads = `1,024` threads/SM -> **`100%` theoretical occupancy**). Nsight Compute verified `0` load and `0` store bank conflicts on Vertical for `k = 3, 5, 7`, cutting locked-clock vertical duration (`1080p` `k=7`) from `561.76 us` down to **`490.91 us`** (`1.32x` faster than `cuda-sep`'s `647.04 us`).

3. **`16x16` vs. `32x8` Bank Behavior**:
   In `16x16` blocks, a single 32-thread warp spans **two rows** (`ty` rows of 16 threads each). Even with odd row padding, Nsight Compute measured **`1,360,800` load bank conflicts** and **`261k to 269k` store bank conflicts** in `16x16` (`k=7`) alongside uncoalesced half-warp global stores (`777,600` vs `583,200` global store sectors), making `16x16` `25%` slower than `32x8` (`1,223.68 us` vs `979.39 us` combined at 585 MHz).

4. **Remaining `3x3` Horizontal Conflict Note**:
   At `k=3` (`tile_w = 34`, `stride_x = 35`), `32x8` Horizontal planar channel scatter still generates `129,600` shared store bank conflicts (whereas `k=5` and `k=7` have `0` conflicts).

## 5. Tile Geometry and Occupancy Tradeoffs (Measured on Tesla T4)

| Config (`1080p`, `k=7`, 585 MHz `ncu`) | Threads / Blk | Shared Mem / Blk (H / V) | Regs / Thr (H / V) | Theo / Ach Occ. (H / V) | Bank Conflicts (Ld / St) | Horiz / Vert / Total (`us`) |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| `cuda-sep` (`32x8`) | 256 | `0 B` / `0 B` | 54 / 54 | `100% / 88.8%` \| `100% / 80.6%` | `0 / 0` \| `0 / 0` | `675.36 / 647.04 / 1322.40` |
| `cuda-shared` (`32x8` & `Auto`) | 256 | `3.84 KB` / `5.63 KB` | 48 / 56 | `100% / 93.0%` \| `100% / 92.7%` | `0 / 0` \| `0 / 0` | **`488.48 / 490.91 / 979.39`** |
| `cuda-shared` (`16x16`) | 256 | `4.61 KB` / `4.35 KB` | 48 / 56 | `100% / 93.0%` \| `100% / 91.8%` | `1.36M / 261k` \| `1.36M / 269k` | `616.74 / 606.94 / 1223.68` |
| `cuda-shared` (`32x16`) | 512 | `7.68 KB` / `8.70 KB` | 48 / 56 | `100% / 93.6%` \| `100% / 91.6%` | `0 / 457k` \| `0 / 0` | `572.96 / 539.46 / 1112.42` |

*(Wait: before fixing Vertical registers from `66 -> 56`, `32x16` Vert was capped at 50% theoretical occupancy = 1 block/SM (`821.89 us`). Even after dropping to 56 registers, `32x8` still beats `32x16` across all kernel sizes due to smaller shared-memory tiles, 0 Horiz bank conflicts at `k=5, 7`, lower `mio_throttle` / `barrier` stalls, and higher scheduling granularity.)*

Consequently, `GaussianTileConfig::Auto` selects **`32x8`** for both passes across `{3x3, 5x5, 7x7}`.

## 6. Why Shared Memory Helps Most at `7x7` (and Has Smaller Benefit at `3x3`)

- **Shared memory massively cuts L1TEX requests**: At `1920x1080` (`k=7`), combined global load sectors drop **`7.54x`** (`22.47M -> 2.98M`), global load requests drop **`2.13x`** (`3.63M -> 1.70M`), and `lg_throttle` warp stall samples drop **`6.3x`** (`7,322 -> 1,165`).
- **Why DRAM traffic stays flat on Vertical**: In `cuda-sep`, neighbor reuse was already served cleanly by L1 (`94.1%` hit rate) and L2 (`88.2%` hit rate). Shared memory eliminates those L1 lookup wavefronts (`L1/TEX throughput`: `98.1% -> 90.4%` H, `97.1% -> 85.8%` V), while Pass 2 still reads the `24.88 MB` `d_intermediate` array from L2/DRAM once per row-tile (~`45 MB` DRAM read including halo overlap across `32x8` rows).
- **Small `3x3` kernels (`k=3`) see limited benefit**: With only 3 taps per pass, `__syncthreads()` (`2,039` barrier stall samples across both passes) plus shared store/load transactions nearly offset the savings of avoiding 2 redundant L1 reads. Although `cuda-shared` measured `1.18x` faster kernel duration under locked `585 MHz` NCU clocks (`684 us` vs `808 us`) and `1.10x to 1.19x` faster kernel duration in multi-backend runs, end-to-end speedup at `3x3` (`1080p`: `3.15 ms -> 3.05 ms`, `1.03x`) is within run-to-run variance because PCIe DMA and host `memcpy` dominate.
- **Larger `5x5` and `7x7` kernels benefit clearly**: Kernel duration improves **`1.16x` (`5x5`)** and **`1.35x` (`7x7`)** at locked 585 MHz clocks (up to **`1.93x`** at `1080p` `k=7` under full GPU boost, **`6.67x`** over `cuda-opt` / `cuda-baseline`), bringing `7x7` kernel time down to **`0.70 ms` (`1080p`)** and **`1.88 ms` (`4K`)**, leaving host-device transfers (`~1.0 ms` at 1080p, `~3.9 ms` at 4K) and host `std::memcpy` as the dominant end-to-end bottleneck (`>77%` of 1080p and `>87%` of 4K runtime).

## 7. CLI and Benchmark Usage

```bash
# Run shared-memory separable Gaussian blur with explicit or auto tile config
./build/app/imgproc_cli \
  --op gaussian-blur \
  --backend cuda-shared \
  --tile 32x8 \
  --kernel-size 7 \
  --sigma 1.8 \
  --input input.png \
  --output blurred_shared.png

# Benchmark CPU, cuda-baseline, cuda-opt, cuda-sep, and cuda-shared together
./build/app/benchmark_runner \
  --op gaussian-blur \
  --backend all \
  --kernel-size 7 \
  --sigma 1.8 \
  --warmup 3 \
  --iterations 10 \
  --csv results/phase10_3_2/benchmark_gaussian_k7_t4.csv

# Compare specific shared-memory tile dimensions
./build/app/benchmark_runner \
  --op gaussian-blur \
  --backend cuda-shared \
  --tile 16x16 \
  --kernel-size 7 \
  --sigma 1.8 \
  --warmup 3 \
  --iterations 10
```
