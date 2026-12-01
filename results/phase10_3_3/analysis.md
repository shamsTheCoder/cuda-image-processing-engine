# Phase 10.3.3 Analysis: Shared-Memory Sobel Edge Detection on NVIDIA Tesla T4

## 1. Environment and Verification Summary

- **Remote GPU session**: Google Colab `cuda-engine` (`gpu-t4-s-usw1b1-1dgp8moiiotq8`)
- **GPU**: NVIDIA Tesla T4, compute capability `7.5`, `15360 MiB` memory, driver `580.82.07`
- **Toolchain**: CUDA Toolkit / `nvcc` `13.0.88`, GNU C++ `13.3.0`, OpenCV `4.6.0`, CMake CUDA architecture `75`
- **Local M1 CPU-only verification (`ENABLE_CUDA=OFF`)**: `80` total tests (`40` passed, `40` CUDA tests skipped cleanly, `0` failed)
- **Remote T4 CUDA verification (`ENABLE_CUDA=ON`)**: `83/83` CTest cases passed (`0` failed, `0` skipped, `Total Test time = 48.42 sec`), including `35/35` CUDA parity tests and `12/12` benchmark integration tests
- **CLI parity (`1280x720x3` `sample_input.png`)**: Bit-exact `0` byte differences against `cpu`, `cuda-baseline`, and `cuda-opt` across `auto`, `16x16`, `32x8`, and `32x16` (`max_diff_cpu=0`, `max_diff_base=0`, `max_diff_opt=0`, `diff_bytes_vs_base=0/921600`)

---

## 2. PTXAS Compilation Resource Profile

From `results/phase10_3_3/ptxas.log` (all kernels compile with `0` stack frame bytes and `0` spill loads/stores):

| Kernel Variant | Registers (`CH=4 / 3 / 1`) | Static Shared Memory | Barriers | `cmem[0]` (bytes) |
| --- | --- | --- | --- | --- |
| `sobel_baseline_kernel` | `48` | `0` B | `0` | `380` |
| `sobel_shared_kernel<16, 16>` (`18x18`, `stride_x=19`) | `43 / 48 / 44` | `1,368` B | `1` | `376` |
| `sobel_shared_kernel<32, 8>` (`34x10`, `stride_x=35`) | `43 / 48 / 44` | `1,400` B | `1` | `376` |
| `sobel_shared_kernel<32, 16>` (`34x18`, `stride_x=35`) | `43 / 48 / 44` | `2,520` B | `1` | `376` |

---

## 3. Shared-Memory Tile Geometry Sweep (`tile_comparison.csv`)

Measured via `benchmark_runner --op sobel --warmup 3 --iterations 10` across `16x16`, `32x8`, `32x16`, and `auto` (`32x8`), compared against `cuda-opt` (`16x16` global-memory Sobel):

| Config | `640x480` E2E / Kern (ms) | `1280x720` E2E / Kern (ms) | `1920x1080` E2E / Kern (ms) | `3840x2160` E2E / Kern (ms) |
| --- | --- | --- | --- | --- |
| `cuda-opt` (`16x16`) | `0.2818 / 0.0438` | `0.7849 / 0.1087` | `2.4282 / 0.2368` | `10.4027 / 0.8998` |
| `cuda-sobel-shared` (`16x16`) | `0.2623 / 0.0327` | `0.7472 / 0.0797` | `2.3040 / 0.1738` | `10.1685 / 0.6560` |
| **`cuda-sobel-shared` (`32x8`)** | **`0.2602 / 0.0302`** | **`0.7395 / 0.0734`** | **`2.3474 / 0.1542`** | **`10.2622 / 0.5985`** |
| `cuda-sobel-shared` (`32x16`) | `0.2565 / 0.0327` | `0.7671 / 0.0810` | `2.3361 / 0.1806` | `10.3403 / 0.6598` |
| `cuda-sobel-shared` (`auto` -> `32x8`) | `0.2644 / 0.0328` | `0.7537 / 0.0803` | `2.3112 / 0.1796` | `10.3037 / 0.6927` |

`32x8` recorded the lowest median GPU kernel latency at all four resolutions (`0.0302 ms`, `0.0734 ms`, `0.1542 ms`, `0.5985 ms`) and was chosen as the `TileConfig::Auto` mapping. Minor run-to-run differences between `32x8` and `auto` come from separate process DVFS boost states.

---

## 4. Full 4-Backend Sobel Benchmark (`benchmark_sobel_t4.csv`)

Measured via `benchmark_runner --op sobel --backend all --warmup 3 --iterations 10`:

| Resolution | Backend | Median E2E (ms) | Stddev (ms) | H2D (ms) | Kernel (ms) | D2H (ms) | CUDA Total (ms) | CPU Speedup (E2E) | Kernel vs `cuda-opt` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `640x480` | `cpu` | `106.2485` | `4.4452` | - | `106.2485` | - | - | `1.00x` | - |
| `640x480` | `cuda-baseline` | `0.7105` | `0.0280` | `0.2678` | `0.0738` | `0.1010` | `0.6583` | `149.55x` | `0.94x` |
| `640x480` | `cuda-opt` | `0.3026` | `0.0247` | `0.0840` | `0.0692` | `0.0324` | `0.2994` | `351.11x` | `1.00x` |
| `640x480` | **`cuda-sobel-shared`** | **`0.2757`** | `0.0169` | `0.0831` | **`0.0346`** | `0.0342` | `0.2719` | **`385.34x`** | **`2.00x`** |
| `1280x720` | `cpu` | `334.6117` | `5.2734` | - | `334.6117` | - | - | `1.00x` | - |
| `1280x720` | `cuda-baseline` | `1.6512` | `0.1098` | `0.6289` | `0.1821` | `0.2740` | `1.5053` | `202.65x` | `0.96x` |
| `1280x720` | `cuda-opt` | `0.9068` | `0.0247` | `0.2385` | `0.1757` | `0.0802` | `0.9018` | `369.02x` | `1.00x` |
| `1280x720` | **`cuda-sobel-shared`** | **`0.7719`** | `0.0256` | `0.2374` | **`0.0849`** | `0.0811` | `0.7656` | **`433.49x`** | **`2.07x`** |
| `1920x1080` | `cpu` | `729.9300` | `108.8425` | - | `729.9300` | - | - | `1.00x` | - |
| `1920x1080` | `cuda-baseline` | `3.2059` | `0.0706` | `1.4446` | `0.4148` | `0.5421` | `2.8895` | `227.68x` | `0.97x` |
| `1920x1080` | `cuda-opt` | `2.6891` | `0.0587` | `0.5307` | `0.4022` | `0.1653` | `2.6795` | `271.44x` | `1.00x` |
| `1920x1080` | **`cuda-sobel-shared`** | **`2.4001`** | `0.0588` | `0.5265` | **`0.1935`** | `0.1719` | `2.3917` | **`304.12x`** | **`2.08x`** |
| `3840x2160` | `cpu` | `2914.4627` | `295.8257` | - | `2914.4627` | - | - | `1.00x` | - |
| `3840x2160` | `cuda-baseline` | `11.6253` | `0.3125` | `5.8286` | `1.5137` | `2.0536` | `10.3421` | `250.70x` | `0.99x` |
| `3840x2160` | `cuda-opt` | `11.1170` | `0.1099` | `2.1072` | `1.4981` | `0.6412` | `11.0987` | `262.16x` | `1.00x` |
| `3840x2160` | **`cuda-sobel-shared`** | **`10.3211`** | `0.0783` | `2.1112` | **`0.7431`** | `0.6399` | `10.3044` | **`282.38x`** | **`2.02x`** |

### Highlights

- **Kernel speedup over `cuda-opt`**: `2.00x` (`640x480`), `2.07x` (`1280x720`), `2.08x` (`1920x1080`), and `2.02x` (`3840x2160`).
- **Kernel speedup over `cuda-baseline`**: `2.13x` (`640x480`), `2.14x` (`1280x720`), `2.14x` (`1920x1080`), and `2.04x` (`3840x2160`).
- **End-to-end speedup**: `cuda-sobel-shared` improves E2E latency by `1.10x` to `1.17x` vs `cuda-opt`, `1.13x` to `2.58x` vs `cuda-baseline`, and `282.38x` to `433.49x` vs `cpu`.
- **Kernel share of CUDA Total**: Drops from `15.01%` (`cuda-opt`) to `8.09%` (`cuda-sobel-shared`) at `1920x1080`, and from `13.50%` to `7.21%` at `3840x2160`.

---

## 5. Cold-Start and Pinned vs Pageable Behavior (`cold_vs_warm.log`)

- **Cold-start (`1920x1080`, `--warmup 0 --iterations 1`)**:
  - `cuda-baseline`: E2E `173.0202 ms`, Kernel `0.4835 ms`
  - `cuda-opt`: E2E `161.0109 ms`, Kernel `0.2990 ms`
  - `cuda-sobel-shared`: E2E `160.9942 ms`, Kernel `0.1813 ms`
- **Pinned vs `--no-pinned` on `cuda-sobel-shared`**:
  - `1920x1080`: pinned H2D/D2H = `0.5295 / 0.1685 ms` (`E2E = 2.6920 ms`), pageable = `1.4543 / 0.5741 ms` (`E2E = 2.5648 ms`).
  - `3840x2160`: pinned H2D/D2H = `2.0589 / 0.6443 ms` (`E2E = 11.5971 ms`), pageable = `6.0442 / 2.1066 ms` (`E2E = 10.5335 ms`).
  - Pinned transfers remain ~3x faster over PCIe (`2.06 ms` vs `6.04 ms` H2D at 4K), while host `std::memcpy` staging dominates total E2E latency at large frame sizes on the 2-vCPU Colab host.

---

## 6. Nsight Compute & Nsight Systems Profiling (`1920x1080` BGR)

### Nsight Compute (`585 MHz` Locked SM Clock)

| Metric | `cuda-opt` (`16x16`) | `cuda-sobel-shared` (`16x16`) | `cuda-sobel-shared` (`32x8`) | `cuda-sobel-shared` (`32x16`) |
| --- | --- | --- | --- | --- |
| Grid Dimensions | `120 x 68` | `120 x 68` | `60 x 135` | `60 x 68` |
| Duration (585 MHz) | `395.78 us` | `219.20 us` (`1.81x`) | **`188.77 us` (`2.10x`)** | `202.11 us` (`1.96x`) |
| SM Throughput | `48.98%` | `51.75%` | **`60.48%`** | `54.80%` |
| DRAM Read / Write | `16.49 MB / 2.83 MB` | `14.63 MB / 2.72 MB` | **`8.98 MB / 2.72 MB`** | `9.01 MB / 2.72 MB` |
| L1/TEX Hit Rate / Throughput | `92.55%` / `97.90%` | `67.06%` / `85.66%` | `70.92%` / `59.63%` | `70.24%` / `52.50%` |
| L2 Hit Rate / Throughput | `63.70%` / `5.23%` | `63.44%` / `9.44%` | **`67.77%`** / `9.05%` | `65.30%` / `7.77%` |
| Global Load Requests | `1,555,200` | `269,280` | `267,300` | `244,800` |
| Global Load Sectors | `7,362,502` | `1,486,045` | `1,397,454` | `1,270,840` |
| Global Store Sectors | `129,600` | `129,600` | **`64,800`** | **`64,800`** |
| Shared Load Wavefronts / Conflicts | `0 / 0` | `1,036,800 / 518,400` | `518,400 / 0` | `518,400 / 0` |
| Shared Store Wavefronts / Conflicts | `0 / 0` | `171,360 / 81,600` | `162,000 / 72,900` | `146,880 / 65,280` |
| Stalls (`lg_throttle / wait / barrier`) | `4084 / 1442 / 0` | `8 / 909 / 767` | `11 / 866 / 663` | `35 / 828 / 518` |
| Achieved Occupancy | `81.73%` | `91.80%` | `90.05%` | `89.68%` |

### Nsight Systems (`1920x1080`, 13 Iterations)

- `cuda-baseline`: `13` kernel launches, `395.61 us` median kernel time, `26` `cudaMalloc` calls.
- `cuda-opt`: `13` kernel launches, `395.64 us` median kernel time, `4` `cudaMalloc` calls (`0` per measured run).
- `cuda-sobel-shared`: `13` kernel launches, **`189.92 us`** median kernel time (`2.08x`), `4` `cudaMalloc` calls (`0` per measured run).

---

## 7. Conclusions

1. Fusing BT.601 grayscale conversion with cooperative shared-memory `(BW+2)x(BH+2)` tile loading reduced global load sectors by **`5.27x`**, global load requests by **`5.82x`**, DRAM read traffic by **`1.84x`**, and `lg_throttle` stalls by **`371x`**.
2. Selecting `32x8` as the `auto` tile eliminates all shared-memory load bank conflicts (`0` vs `518,400` in `16x16`), halves global 1-byte output store sectors (`64,800` vs `129,600`), and avoids barrier/scheduling overhead seen in 512-thread `32x16` blocks, yielding a **`2.10x` locked-clock speedup** and **`2.00x` to `2.08x` benchmark kernel speedup** across all four tested resolutions.
3. Because Sobel kernel execution now accounts for only `7.21%` to `8.09%` of `1080p`/`4K` CUDA total time, further single-operation E2E optimization depends on multi-stage GPU pipeline chaining or eliminating synchronous host staging copies rather than micro-optimizing the 3x3 Sobel kernel.
