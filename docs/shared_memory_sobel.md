# Shared-Memory Sobel Edge Detection (`cuda-sobel-shared`)

Phase 10.3.3 introduces a dedicated shared-memory tiled Sobel backend, `cuda-sobel-shared` (`Backend::CudaSobelShared`), designed to eliminate redundant global memory reads and repeated BT.601 luminance conversions during 3x3 Sobel gradient magnitude computation on NVIDIA GPUs.

All prior backends (`cpu`, `cuda-baseline`, `cuda-opt`, `cuda-sep`, and `cuda-shared`) remain unmodified and bit-exact with existing behavior.

---

## 1. Motivation and Baseline Bottleneck

Standard global-memory Sobel (`sobel_baseline_kernel`, used by `cuda-baseline` and `cuda-opt`) computes the horizontal and vertical 3x3 Sobel gradient magnitude independently per output pixel:

- Horizontal derivative `Gx` and vertical derivative `Gy` require a 3x3 neighborhood around each pixel `(x, y)` with clamp-to-edge border handling.
- Each thread reads all 9 neighboring pixels directly from global memory and converts each neighbor's color channels (1, 3, or 4 channels) to BT.601 grayscale luminance on the fly.
- Because adjacent threads have overlapping 3x3 windows, each interior pixel is fetched from global memory and converted to BT.601 luminance up to 9 times.

Nsight Compute profiling on `1920x1080` 3-channel BGR input (Tesla T4, SM clock locked at 585 MHz) confirms that `cuda-opt` (`16x16` block) is bottlenecked by L1/TEX instruction and data cache traffic:

- **L1/TEX cache throughput**: `97.90%` (`92.55%` hit rate)
- **Global load requests**: `1,555,200` requests generating `7,362,502` global load sectors
- **DRAM reads**: `16.49 MB` (for a `6.22 MB` 1080p BGR input)
- **Long scoreboard / LG throttle stalls**: `lg_thr = 4,084` cycles, `wait = 1,442` cycles
- **Locked-clock kernel duration**: `395.78 us`

---

## 2. Shared-Memory Kernel Architecture

Implemented in `src/cuda/kernels/sobel_shared.cu` (`sobel_shared_kernel<BW, BH, CH>` launched via `launch_sobel_shared`) and invoked through `detail::sobel_cuda_shared_impl` in `src/cuda/cuda_ops.cu`, `cuda-sobel-shared` preserves the Phase 10.2 `ExecutionContext` asynchronous pipeline (`run_opt_pipeline` with reusable `DeviceBuffer`, pinned host staging, and explicit CUDA stream) while replacing only the GPU kernel.

### 2.1 Cooperative Fused Luminance Tile Loading

1. **Tile geometry with 1-pixel apron**: Each thread block computes an output tile of `BW x BH` pixels and cooperatively loads an input luminance tile of dimensions `(BW + 2) x (BH + 2)` into shared memory.
2. **Odd stride padding (`kStrideX`)**: Rows in shared memory use an odd stride (`kStrideX = 19` for `BW = 16`, and `kStrideX = 35` for `BW = 32`) to reduce power-of-two shared-memory bank alignment.
3. **1D linear cooperative load loop**: Threads iterate linearly over `(BW + 2) * (BH + 2)` tile elements using `tid = threadIdx.y * BW + threadIdx.x` and stride `BW * BH`. Out-of-bounds coordinates use `clamp_coord` to preserve exact clamp-to-edge Sobel border semantics.
4. **Fused BT.601 conversion**: Each pixel is read from global memory **once** per block tile via `load_intensity<CH>` (using vectorized `uchar4` loads for 4-channel inputs) and converted to scalar luminance before storing into shared memory. This cuts global color reads and BT.601 luminance arithmetic by up to 9x in the interior of each tile.
5. **Unconditional synchronization**: All threads in the block execute `__syncthreads()` outside output bounds checks so edge blocks (partial tiles) never deadlock.
6. **Shared-memory Sobel stencil**: Active threads (`x < width && y < height`) read their 3x3 scalar neighborhood from shared memory with zero further global reads, evaluate `Gx` and `Gy`, compute clamped `uint8_t` gradient magnitude, and write one byte to the output buffer.

---

## 3. Tile Configurations, Bank Conflicts, and Occupancy Tradeoffs

`FilterConfig::sobel_tile` (`TileConfig`, aliased to `GaussianTileConfig`) exposes four options:

| Option | Block (`BW x BH`) | Padded Shared Tile (`tile_w x tile_h`, `stride_x`) | Static Shared Memory (`ptxas`) | Registers (`CH=4 / 3 / 1`) |
| --- | --- | --- | --- | --- |
| `16x16` | `16 x 16` (256 threads) | `18 x 18`, `stride_x = 19` | `1,368` bytes | `43 / 48 / 44` |
| `32x8` | `32 x 8` (256 threads) | `34 x 10`, `stride_x = 35` | `1,400` bytes | `43 / 48 / 44` |
| `32x16` | `32 x 16` (512 threads) | `34 x 18`, `stride_x = 35` | `2,520` bytes | `43 / 48 / 44` |
| `auto` | `32 x 8` (256 threads) | Selected default for `TileConfig::Auto` | `1,400` bytes | `43 / 48 / 44` |

All instantiations compile with `0 bytes stack frame`, `0 bytes spill stores`, `0 bytes spill loads`, and `1` barrier.

### Why `32x8` Outperforms `16x16` and `32x16`

Nsight Compute measurements on `1920x1080` BGR (585 MHz locked SM clock):

| Metric | `cuda-opt` (`16x16`) | `cuda-sobel-shared` (`16x16`) | `cuda-sobel-shared` (`32x8`) | `cuda-sobel-shared` (`32x16`) |
| --- | --- | --- | --- | --- |
| Kernel Duration (585 MHz) | `395.78 us` | `219.20 us` (`1.81x`) | **`188.77 us` (`2.10x`)** | `202.11 us` (`1.96x`) |
| SM Compute Throughput | `48.98%` | `51.75%` | **`60.48%`** | `54.80%` |
| L1/TEX Cache Throughput | `97.90%` | `85.66%` | `59.63%` | `52.50%` |
| DRAM Bytes Read | `16.49 MB` | `14.63 MB` | **`8.98 MB`** | `9.01 MB` |
| Global Load Requests | `1,555,200` | `269,280` | `267,300` | `244,800` |
| Global Load Sectors | `7,362,502` | `1,486,045` | `1,397,454` | `1,270,840` |
| Global Store Sectors | `129,600` | `129,600` | **`64,800`** | **`64,800`** |
| Shared Load Bank Conflicts | `0` | `518,400` | **`0`** | **`0`** |
| Shared Store Bank Conflicts | `0` | `81,600` | `72,900` | `65,280` |
| LG Throttle Stalls | `4,084` | `8` | `11` | `35` |
| Achieved Occupancy | `81.73%` | `91.80%` | `90.05%` | `89.68%` |

Three hardware factors explain why `32x8` is optimal on Tesla T4 (compute capability 7.5):

1. **Zero shared-memory load bank conflicts**: In `16x16`, a single 32-thread warp spans two rows (`ty = 0` and `ty = 1`), creating bank collisions across adjacent columns offset by `stride_x = 19` (`518,400` shared load bank conflicts). With `BW = 32` (`32x8` and `32x16`), each warp covers one full 32-pixel row (`tx = 0..31`), so stencil column reads hit 32 distinct banks with **`0` shared load bank conflicts**. (Remaining `72,900` shared store bank conflicts occur only once during the 1D linear cooperative load loop where `tile_w = 34` wraps rows mid-warp, leaving `31.63 / 32` active threads per warp.)
2. **2x global store sector coalescing**: Because Sobel outputs 1 byte (`uint8_t`) per pixel, a `32`-wide warp writes 32 contiguous bytes cleanly into fewer memory sectors (`64,800` global store sectors vs `129,600` for `16x16`).
3. **Lower barrier synchronization overhead than `32x16`**: `32x8` uses 256-thread blocks (`1.400 KB` static / `1.536 KB` allocated shared memory) instead of 512-thread blocks (`2.520 KB` static / `2.560 KB` allocated), reducing warp scheduling stalls (`mio_throttle = 171` vs `276`, `math_pipe_throttle = 228` vs `338`) and edge wave waste.

---

## 4. Measured NVIDIA Tesla T4 Performance

Measured via `benchmark_runner --op sobel --backend all --warmup 3 --iterations 10` on Google Colab Tesla T4 (OpenCV 4.6.0, CUDA 7.5 target):

### End-to-End and Kernel Comparison

| Resolution | Backend | End-to-End (ms) | Kernel Time (ms) | H2D / D2H (ms) | CPU Speedup | Kernel vs `cuda-opt` |
| --- | --- | --- | --- | --- | --- | --- |
| `640x480` | `cpu` | `106.2485` | `106.2485` | - | `1.00x` | - |
| `640x480` | `cuda-baseline` | `0.7105` | `0.0738` | `0.2678 / 0.1010` | `149.55x` | `0.94x` |
| `640x480` | `cuda-opt` | `0.3026` | `0.0692` | `0.0840 / 0.0324` | `351.11x` | `1.00x` |
| `640x480` | **`cuda-sobel-shared`** | **`0.2757`** | **`0.0346`** | `0.0831 / 0.0342` | **`385.34x`** | **`2.00x`** |
| `1280x720` | `cpu` | `334.6117` | `334.6117` | - | `1.00x` | - |
| `1280x720` | `cuda-baseline` | `1.6512` | `0.1821` | `0.6289 / 0.2740` | `202.65x` | `0.96x` |
| `1280x720` | `cuda-opt` | `0.9068` | `0.1757` | `0.2385 / 0.0802` | `369.02x` | `1.00x` |
| `1280x720` | **`cuda-sobel-shared`** | **`0.7719`** | **`0.0849`** | `0.2374 / 0.0811` | **`433.49x`** | **`2.07x`** |
| `1920x1080` | `cpu` | `729.9300` | `729.9300` | - | `1.00x` | - |
| `1920x1080` | `cuda-baseline` | `3.2059` | `0.4148` | `1.4446 / 0.5421` | `227.68x` | `0.97x` |
| `1920x1080` | `cuda-opt` | `2.6891` | `0.4022` | `0.5307 / 0.1653` | `271.44x` | `1.00x` |
| `1920x1080` | **`cuda-sobel-shared`** | **`2.4001`** | **`0.1935`** | `0.5265 / 0.1719` | **`304.12x`** | **`2.08x`** |
| `3840x2160` | `cpu` | `2914.4627` | `2914.4627` | - | `1.00x` | - |
| `3840x2160` | `cuda-baseline` | `11.6253` | `1.5137` | `5.8286 / 2.0536` | `250.70x` | `0.99x` |
| `3840x2160` | `cuda-opt` | `11.1170` | `1.4981` | `2.1072 / 0.6412` | `262.16x` | `1.00x` |
| `3840x2160` | **`cuda-sobel-shared`** | **`10.3211`** | **`0.7431`** | `2.1112 / 0.6399` | **`282.38x`** | **`2.02x`** |

### Key Takeaways

- **Consistent ~2x kernel speedup across all resolutions**: `cuda-sobel-shared` achieves `2.00x` (`640x480`), `2.07x` (`1280x720`), `2.08x` (`1920x1080`), and `2.02x` (`3840x2160`) GPU kernel speedup over `cuda-opt`, and `2.04x` to `2.14x` over `cuda-baseline`.
- **Nsight Systems timeline (`1920x1080`, 13 runs)**: Median GPU kernel duration drops from `395.61 us` (`sobel_baseline`) and `395.64 us` (`cuda-opt`) to **`189.92 us`** (`cuda-sobel-shared`), with only 4 `cudaMalloc` calls during warmup/setup and 0 per measured iteration.
- **End-to-end bottleneck shift**: With kernel time reduced to `0.1935 ms` at `1080p` (`8.09%` of CUDA total time) and `0.7431 ms` at `4K` (`7.21%` of CUDA total time), more than `91%` of single-operation end-to-end latency is now host `memcpy` staging plus PCIe H2D/D2H transfers rather than GPU compute.

---

## 5. Usage

### CLI (`imgproc_cli`)

```bash
# Default shared-memory Sobel (uses auto -> 32x8 tile)
./build/app/imgproc_cli --input input.png --output sobel.png --op sobel --backend cuda-sobel-shared

# Explicit tile selection
./build/app/imgproc_cli --input input.png --output sobel.png --op sobel --backend cuda-sobel-shared --tile 32x8
./build/app/imgproc_cli --input input.png --output sobel.png --op sobel --backend cuda-sobel-shared --tile 16x16
```

### Benchmark (`benchmark_runner`)

```bash
# Compare all Sobel backends across standard resolutions
./build/app/benchmark_runner --op sobel --backend all --warmup 3 --iterations 10

# Sweep tile configurations for cuda-sobel-shared
./build/app/benchmark_runner --op sobel --backend cuda-sobel-shared --tile 32x8 --warmup 3 --iterations 10
```
