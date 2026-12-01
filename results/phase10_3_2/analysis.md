# Phase 10.3.2: Shared-Memory Gaussian Blur Analysis Report

## 1. Environment & Build Verification

- **Replacement Colab Session**: Created active Tesla T4 session `cuda-engine` (`gpu-t4-s-usw1b2-hywwukhn0l7g`).
- **GPU & Toolchain (`env_info.log`)**: NVIDIA Tesla T4 (`sm_75`, CC `7.5`, `15360 MiB`), driver `580.82.07`, CUDA `13.0.88`, CMake `3.31.10`, GCC `13.3.0`, OpenCV `4.6.0`, Nsight Systems `2025.3.1.0`, Nsight Compute `2025.3.1.0`.
- **Local macOS M1 (`ENABLE_CUDA=OFF`, `-Wall -Wextra -Wpedantic`)**: Clean build with zero warnings; `ctest` passed `40/40` CPU/foundation/benchmark tests with `36` CUDA tests skipped (`76` total, `0` failed).
- **Remote Tesla T4 (`ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`)**: Clean build (`build.log`); `ctest` and direct execution of all 5 test binaries (`test_foundation` 9, `test_cpu_ops` 23, `test_cuda_parity` 32, `test_benchmark` 12, `test_cuda_memory` 3) passed **`79/79`, `0` failed, `0` skipped** (`tests.log`).
- **CLI Parity (`sample_input.png`, `1280x720x3`, `k = 3, 5, 7`, all `--tile` modes)**: `cuda-shared` matched `cpu`, `cuda-baseline`, `cuda-opt`, and `cuda-sep` with **`max_diff = 0` (`diff_bytes_vs_sep = 0 / 2,764,800`)** across every kernel size and tile configuration (`cli_parity.log`).

## 2. Iterative Hardware Optimization (Initial vs. Fixed Vertical Kernel)

Initial Nsight Compute (`ncu --set full`, `1920x1080` at locked `585 MHz` SM clock) revealed two defects in `gaussian_blur_vertical_shared_kernel`:
1. Channel-planar vertical shared layout `(c * tile_h + tile_y) * (BW + 1) + px` caused **`243,000` (`k=3`), `291,600` (`k=5`), and `340,200` (`k=7`) shared store bank conflicts** (`2.0x` store wavefronts) during contiguous `fi = tx` loading.
2. Planar index math + `/ AC` divmod consumed **`66` registers/thread**, capping Turing (`sm_75`) occupancy at **`75%` theoretical (`69.5% to 70.2%` achieved)**.

Refactoring vertical shared memory to row-major interleaved `s_tile[tile_y * row_stride + fi]` (`row_stride = BW * AC + ((BW * AC & 1) == 0 ? 1 : 0)`):
- Eliminated **100%** of vertical shared store bank conflicts (`340,200 -> 0`) while keeping loads bank-conflict-free (`gcd(AC, 32) = 1`).
- Reduced vertical register usage from **`66 -> 56` registers/thread**, raising theoretical occupancy from **`75% -> 100%`** and achieved occupancy from **`70.2% -> 92.7%`**.
- Reduced locked-clock `585 MHz` vertical duration at `1920x1080` from `435.68 -> 344.64 us` (`k=3`), `534.40 -> 452.96 us` (`k=5`), and `561.76 -> 490.91 us` (`k=7`).

## 3. Tile Configuration Comparison (`1920x1080` & `3840x2160`, `--warmup 3 --iterations 10`)

*(Steady-state per-config runs in `tile_comparison.log`/`tile_comparison.csv`; note Tesla T4 dynamically boosts SM clocks between ~585 MHz and ~1590 MHz across short standalone processes, so locked-clock 585 MHz `ncu` measurements provide the invariant architectural comparison.)*

### Steady-State Benchmark Sweep (`1920x1080`, 3-ch BGR)

| Kernel | Config | E2E Med (Stddev) ms | Total Kern Med (Stddev) ms | Horiz Kern Med (Stddev) ms | Vert Kern Med (Stddev) ms |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `3x3` | `cuda-sep` (`32x8`) | `3.0222 (0.0762)` | `0.6105 (0.0018)` | `0.3275 (0.0015)` | `0.2829 (0.0006)` |
| `3x3` | `cuda-shared (auto = 32x8)` | `3.1197 (0.3449)` | `0.5652 (0.0019)` | `0.2823 (0.0015)` | `0.2836 (0.0009)` |
| `3x3` | `cuda-shared (16x16)` | `3.0179 (0.2250)` | `0.6592 (0.0597)` | `0.3380 (0.0354)` | `0.3224 (0.0243)` |
| `3x3` | `cuda-shared (32x8)` | `3.1634 (0.0676)` | `0.6957 (0.0031)` | `0.3477 (0.0028)` | `0.3489 (0.0011)` |
| `3x3` | `cuda-shared (32x16)` | `3.1971 (0.1039)` | `0.6728 (0.0022)` | `0.3376 (0.0021)` | `0.3357 (0.0010)` |
| `5x5` | `cuda-sep` (`32x8`) | `3.0486 (0.0604)` | `0.6949 (0.0023)` | `0.3592 (0.0023)` | `0.3359 (0.0004)` |
| `5x5` | `cuda-shared (auto = 32x8)` | `3.0216 (0.0824)` | `0.6554 (0.0029)` | `0.3317 (0.0025)` | `0.3239 (0.0006)` |
| `5x5` | `cuda-shared (16x16)` | `3.1782 (0.0565)` | `0.7581 (0.0020)` | `0.3892 (0.0018)` | `0.3692 (0.0007)` |
| `5x5` | `cuda-shared (32x8)` | `3.2762 (0.0868)` | `0.7725 (0.0315)` | `0.3895 (0.0160)` | `0.3829 (0.0155)` |
| `5x5` | `cuda-shared (32x16)` | `3.4014 (0.0544)` | `0.9588 (0.0017)` | `0.4917 (0.0019)` | `0.4671 (0.0005)` |
| `7x7` | `cuda-sep` (`32x8`) | `3.4835 (0.0488)` | `1.0996 (0.0015)` | `0.5649 (0.0013)` | `0.5345 (0.0006)` |
| `7x7` | `cuda-shared (auto = 32x8)` | `3.1860 (0.0184)` | `0.8061 (0.0019)` | `0.3973 (0.0024)` | `0.4090 (0.0009)` |
| `7x7` | `cuda-shared (16x16)` | `3.3044 (0.0483)` | `0.9033 (0.0018)` | `0.4431 (0.0016)` | `0.4605 (0.0006)` |
| `7x7` | `cuda-shared (32x8)` | **`3.1334 (0.0227)`** | **`0.7563 (0.0025)`** | **`0.3706 (0.0026)`** | **`0.3850 (0.0006)`** |
| `7x7` | `cuda-shared (32x16)` | `3.1673 (0.0371)` | `0.8496 (0.0037)` | `0.4204 (0.0039)` | `0.4295 (0.0003)` |

*(At `3840x2160` `k=7`, `32x8` recorded `2.9458 ms` kernel / `16.0653 ms` E2E vs `16x16` `3.5234 ms` / `16.7626 ms` vs `32x16` `3.7014 ms` / `17.0249 ms` vs `cuda-sep` `4.3340 ms` / `17.4893 ms`.)*

### Hardware Resources & Locked-Clock NCU Tile Comparison (`k=7`, `1920x1080`, 585 MHz)

| Tile Config | Shared Mem/Blk (H / V) | Regs/Thr (H / V) | Theo / Ach Occ. (H / V) | Bank Conflicts (H / V) | Total Locked Duration (`us`) |
| :--- | :--- | :--- | :--- | :--- | ---: |
| `32x8` (winner) | `3.84 KB / 5.63 KB` | `48 / 56` | `100% / 92.97%` \| `100% / 92.73%` | `0 / 0` \| `0 / 0` | **`979.39`** (`1.35x` vs `cuda-sep`) |
| `16x16` | `4.61 KB / 4.35 KB` | `48 / 56` | `100% / 92.96%` \| `100% / 91.77%` | `1.36M ld + 261k st` \| `1.36M ld + 269k st` | `1223.68` |
| `32x16` | `7.68 KB / 8.70 KB` | `48 / 56` | `100% / 93.61%` \| `100% / 91.60%` | `457k st` \| `0 / 0` | `1112.42` |

`GaussianTileConfig::Auto` selects **`32x8`** across all kernel sizes.

## 4. Full 5-Backend Benchmarks (`--backend all --warmup 3 --iterations 10`, Tesla T4)

### Kernel `3x3` (`sigma = 1.0`, `benchmark_gaussian_k3_t4.csv`)

| Resolution | CPU E2E (ms) | Base E2E (ms) | Opt E2E (ms) | Sep E2E (ms) | Shared E2E (ms) | Base Kern | Opt Kern | Sep Kern | Shared Kern | Shared vs Sep (E2E / Kern) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `640x480` | `107.3159` | `1.0076` | `0.4828` | `0.4990` | `0.4944` | `0.1331` | `0.1310` | `0.1224` | **`0.1109`** | `1.01x / 1.10x` |
| `1280x720` | `323.5990` | `2.7778` | `1.4837` | `1.4419` | **`1.3734`** | `0.4257` | `0.4225` | `0.3800` | **`0.3206`** | `1.05x / 1.19x` |
| `1920x1080` | `744.0658` | `5.3109` | `3.2742` | `3.1533` | **`3.0472`** | `0.9546` | `0.9521` | `0.8266` | **`0.6966`** | `1.03x / 1.19x` |
| `3840x2160` | `2890.9485` | `19.5398` | `16.5005` | `16.2319` | **`15.7149`** | `3.6966` | `3.2003` | `2.8144` | **`2.4459`** | `1.03x / 1.15x` |

### Kernel `5x5` (`sigma = 1.4`, `benchmark_gaussian_k5_t4.csv`)

| Resolution | CPU E2E (ms) | Base E2E (ms) | Opt E2E (ms) | Sep E2E (ms) | Shared E2E (ms) | Base Kern | Opt Kern | Sep Kern | Shared Kern | Shared vs Sep (E2E / Kern) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `640x480` | `260.4447` | `1.3391` | `0.7449` | `0.5615` | **`0.5444`** | `0.3766` | `0.3765` | `0.1779` | **`0.1591`** | `1.03x / 1.12x` |
| `1280x720` | `780.4770` | `3.4963` | `2.1082` | `1.6151` | **`1.5670`** | `1.0667` | `1.0623` | `0.4888` | **`0.4312`** | `1.03x / 1.13x` |
| `1920x1080` | `1761.8631` | `6.7116` | `4.9313` | `3.2441` | **`3.1284`** | `2.4278` | `2.4249` | `0.9137` | **`0.8185`** | `1.04x / 1.12x` |
| `3840x2160` | `7653.2200` | `25.0583` | `18.6835` | `15.5546` | **`15.4170`** | `9.4434` | `5.4009` | `2.2431` | **`2.1443`** | `1.01x / 1.05x` |

### Kernel `7x7` (`sigma = 1.8`, `benchmark_gaussian_k7_t4.csv`)

| Resolution | CPU E2E (ms) | Base E2E (ms) | Opt E2E (ms) | Sep E2E (ms) | Shared E2E (ms) | Base Kern | Opt Kern | Sep Kern | Shared Kern | Shared vs Sep / Opt / Base (Kern) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `640x480` | `487.1832` | `1.6068` | `1.0589` | `0.5913` | **`0.5405`** | `0.7059` | `0.7038` | `0.2212` | **`0.1719`** | `1.29x / 4.09x / 4.11x` |
| `1280x720` | `1410.4006` | `4.3812` | `3.0521` | `1.6467` | **`1.5198`** | `2.0265` | `2.0280` | `0.6121` | **`0.4710`** | `1.30x / 4.31x / 4.30x` |
| `1920x1080` | `3292.7881` | `9.0635` | `7.0044` | `3.6787` | **`3.1151`** | `4.6388` | `4.6333` | `1.3417` | **`0.6950`** | `1.93x / 6.67x / 6.67x` |
| `3840x2160` | `13581.0970` | `34.1418` | `22.0289` | `15.4497` | **`15.0503`** | `18.0744` | `8.6138` | `2.1921` | **`1.8777`** | `1.17x / 4.59x / 9.63x` |

### Cold-Start vs. Pinned/Pageable (`cold_vs_warm.log`)
- **Cold first call (`1920x1080`, `--warmup 0 --iterations 1`)**: `cuda-baseline = 123.44 ms` (`k=5`) / `126.05 ms` (`k=7`); `cuda-opt = 127.55 / 136.99 ms`; `cuda-sep = 126.56 / 133.95 ms`; `cuda-shared = 132.82 / 133.94 ms` (dominated by one-time CUDA context and stream initialization).
- **Pinned vs. `--no-pinned` (`cuda-shared k=7`)**: Pinned `H2D/D2H` = `0.5270 / 0.4835 ms` (`3.1083 ms` E2E at `1080p`) vs `--no-pinned` `1.3975 / 1.4842 ms` (`4.7694 ms` E2E at `1080p`), and `2.0471 / 1.9008 ms` vs `5.2163 / 5.0882 ms` at `4K`.

## 5. Nsight Profiling Summary (`1920x1080`)

### Nsight Systems (`nsys_profiles.log`, `nsys_shared_timeline.txt`)
- Zero intermediate allocations during steady state (`cudaMalloc` = `4` calls total during context warm-up).
- Single-stream back-to-back execution with median inter-kernel GPU gap of **`6.46 us` (`k=5`)** and **`6.37 us` (`k=7`)**.

### Nsight Compute (`585 MHz` Locked SM Clock, `1920x1080`)

| Kernel (`k`) | Duration (`us`) | SM / Mem % | DRAM % (Read+Write MB) | L1 Hit % | L2 Hit % | Global Load / Store Sectors | Shared Bank Conflicts (Ld / St) | Regs | Ach. Occ. | `lg_throttle` / `barrier` Stalls |
| :--- | ---: | :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: | :--- |
| `sep` H (`k=3`) | `438.43` | `50.5%` | `43.6%` (`30.6 + 30.6`) | `88.8%` | `86.5%` | `2.33M / 2.33M` | `0 / 0` | `54` | `85.2%` | `2,815 / 0` |
| `shared` H (`k=3`) | `339.39` | `65.5%` | `40.6%` (`13.4 + 30.5`) | `79.2%` | `90.3%` | `0.90M / 2.33M` | `0 / 129.6k` | `48` | `93.2%` | `204 / 471` |
| `sep` V (`k=3`) | `369.98` | `66.1%` | `43.2%` (`42.8 + 8.3`) | `90.6%` | `79.6%` | `7.19M / 0.58M` | `0 / 0` | `54` | `81.5%` | `657 / 0` |
| `shared` V (`k=3`) | `344.64` | `60.9%` | `48.1%` (`44.2 + 8.2`) | `71.4%` | `58.4%` | `1.17M / 0.58M` | `0 / 0` | `56` | `93.3%` | `10 / 1,568` |
| `sep` H (`k=5`) | `550.11` | `60.3%` | `32.8%` (`27.1 + 30.6`) | `92.3%` | `91.0%` | `4.00M / 2.33M` | `0 / 0` | `54` | `87.5%` | `3,751 / 0` |
| `shared` H (`k=5`) | `461.70` | `79.2%` | `35.4%` (`17.8 + 34.4`) | `83.4%` | `89.5%` | `1.03M / 2.33M` | `0 / 0` | `48` | `93.2%` | `598 / 571` |
| `sep` V (`k=5`) | `506.40` | `65.8%` | `32.1%` (`43.7 + 8.3`) | `93.0%` | `85.1%` | `11.99M / 0.58M` | `0 / 0` | `54` | `79.2%` | `1,279 / 0` |
| `shared` V (`k=5`) | `452.96` | `74.9%` | `37.8%` (`45.2 + 9.3`) | `77.4%` | `68.2%` | `1.49M / 0.58M` | `0 / 0` | `56` | `92.5%` | `203 / 1,097` |
| `sep` H (`k=7`) | `675.36` | `65.6%` | `25.9%` (`25.4 + 30.6`) | `94.0%` | `93.4%` | `5.68M / 2.33M` | `0 / 0` | `54` | `88.8%` | `4,720 / 0` |
| `shared` H (`k=7`) | `488.48` | `79.5%` | `39.1%` (`16.9 + 44.1`) | `83.6%` | `91.8%` | `1.16M / 2.33M` | `0 / 0` | `48` | `93.0%` | `772 / 499` |
| `sep` V (`k=7`) | `647.04` | `68.5%` | `25.5%` (`44.3 + 8.3`) | `94.1%` | `88.2%` | `16.78M / 0.58M` | `0 / 0` | `54` | `80.6%` | `2,602 / 0` |
| `shared` V (`k=7`) | `490.91` | `75.0%` | `37.2%` (`45.1 + 13.2`) | `77.2%` | `74.4%` | `1.81M / 0.58M` | `0 / 0` | `56` | `92.7%` | `393 / 701` |

## 6. Key Conclusions

1. Shared-memory tiling cut L1TEX global load sectors by **`4.60x` (`k=3`), `6.33x` (`k=5`), and `7.54x` (`k=7`)** and reduced `lg_throttle` stalls by **`>6x`**, improving locked-clock kernel duration by **`1.18x` (`k=3`), `1.16x` (`k=5`), and `1.35x` (`k=7`)** over `cuda-sep`.
2. Kernel-only speedup at `7x7` over original `cuda-baseline`/`cuda-opt` reaches **`6.67x`** (`1080p`) and **`9.63x` / `4.59x`** (`4K`).
3. Now that `7x7` GPU kernel compute is only `0.70 ms` (`1080p`) / `1.88 ms` (`4K`), end-to-end runtime (`3.12 ms` / `15.05 ms`) is bounded primarily by PCIe transfers and pageable host `ImageBuffer` `std::memcpy` overhead (`78% to 88%` of E2E runtime).
