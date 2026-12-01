# Phase 10.3.1: Separable Gaussian Blur Analysis Report

## 1. Test & Parity Verification

- **Local M1 (`ENABLE_CUDA=OFF`)**: `cmake --build build -j4` succeeded cleanly; `ctest` passed `40/40` CPU/foundation/benchmark tests with `32` CUDA tests skipped cleanly (`72` total).
- **Tesla T4 (`ENABLE_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=75`)**: `75/75` passed, `0` failed, `0` skipped across `test_foundation` (9), `test_cpu_ops` (23), `test_cuda_parity` (29), `test_benchmark` (11), and `test_cuda_memory` (3).
- **CLI Parity (`sample_input.png`, `k=3, 5, 7`)**: `cuda-sep` matched `cpu`, `cuda-baseline`, and `cuda-opt` with **`max_diff = 0` (`diff_pixels = 0 / 921,600`)** across all three kernel sizes.

## 2. Steady-State Benchmarks (`--warmup 3 --iterations 10`, Tesla T4, 3-ch BGR)

### Kernel 3x3 (`sigma = 1.0`)

| Resolution | CPU E2E (ms) | Base E2E (ms) | Opt E2E (ms) | Sep E2E (ms) | Base Kern (ms) | Opt Kern (ms) | Sep Horiz / Vert / Total Kern (ms) | Sep vs Base (E2E / Kern) | Sep vs Opt (E2E / Kern) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| 640x480 | 105.0235 | 0.9959 | 0.4921 | 0.4943 | 0.1539 | 0.1523 | 0.0777 / 0.0635 / 0.1412 | 2.01x / 1.09x | 1.00x / 1.08x |
| 1280x720 | 315.4277 | 2.5945 | 1.3527 | 1.3109 | 0.4253 | 0.4247 | 0.2090 / 0.1719 / 0.3809 | 1.98x / 1.12x | 1.03x / 1.11x |
| 1920x1080 | 716.8329 | 5.0604 | 3.1014 | 2.9293 | 0.9545 | 0.9528 | 0.4514 / 0.3748 / 0.8259 | 1.73x / 1.16x | 1.06x / 1.15x |
| 3840x2160 | 2856.4544 | 19.1149 | 15.8705 | 15.5953 | 3.6986 | 2.8246 | 1.3505 / 1.1633 / 2.5138 | 1.23x / 1.47x | 1.02x / 1.12x |

### Kernel 5x5 (`sigma = 1.4`)

| Resolution | CPU E2E (ms) | Base E2E (ms) | Opt E2E (ms) | Sep E2E (ms) | Base Kern (ms) | Opt Kern (ms) | Sep Horiz / Vert / Total Kern (ms) | Sep vs Base (E2E / Kern) | Sep vs Opt (E2E / Kern) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| 640x480 | 397.3484 | 1.2178 | 0.7077 | 0.5156 | 0.3746 | 0.3707 | 0.0950 / 0.0841 / 0.1793 | 2.36x / 2.09x | 1.37x / 2.07x |
| 1280x720 | 792.3158 | 3.4442 | 2.0040 | 1.4372 | 1.0672 | 1.0670 | 0.2615 / 0.2329 / 0.4942 | 2.40x / 2.16x | 1.39x / 2.16x |
| 1920x1080 | 1777.4895 | 6.8659 | 4.5788 | 3.2680 | 2.4288 | 2.4240 | 0.5621 / 0.5108 / 1.0728 | 2.10x / 2.26x | 1.40x / 2.26x |
| 3840x2160 | 7758.4555 | 24.2441 | 19.0007 | 16.2762 | 7.7482 | 5.5898 | 1.0236 / 1.0137 / 2.0372 | 1.49x / 3.80x | 1.17x / 2.74x |

### Kernel 7x7 (`sigma = 1.8`)

| Resolution | CPU E2E (ms) | Base E2E (ms) | Opt E2E (ms) | Sep E2E (ms) | Base Kern (ms) | Opt Kern (ms) | Sep Horiz / Vert / Total Kern (ms) | Sep vs Base (E2E / Kern) | Sep vs Opt (E2E / Kern) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| 640x480 | 470.1124 | 1.5557 | 1.0371 | 0.5637 | 0.7031 | 0.7065 | 0.1173 / 0.1054 / 0.2228 | 2.76x / 3.16x | 1.84x / 3.17x |
| 1280x720 | 1432.2476 | 4.3007 | 2.9976 | 1.5629 | 2.0275 | 2.0271 | 0.3182 / 0.2959 / 0.6140 | 2.75x / 3.30x | 1.92x / 3.30x |
| 1920x1080 | 3207.6333 | 8.8893 | 6.7805 | 3.4239 | 4.6357 | 4.6336 | 0.6889 / 0.6515 / 1.3408 | 2.60x / 3.46x | 1.98x / 3.46x |
| 3840x2160 | 13644.6251 | 25.6508 | 20.2022 | 15.1816 | 10.3204 | 7.0580 | 1.0484 / 1.1005 / 2.1495 | 1.69x / 4.80x | 1.33x / 3.28x |

*(Transfer times at `1920x1080`: `cuda-baseline` `H2D ~1.30 to 1.35 ms`, `D2H ~1.19 to 1.30 ms`; `cuda-opt` and `cuda-sep` both achieved `H2D ~0.53 ms` and `D2H ~0.48 ms` via pinned staging. Cold first-call `1920x1080` `k=5`: `cuda-baseline = 123.58 ms`, `cuda-opt = 130.12 ms`, `cuda-sep = 126.28 ms` dominated by CUDA context init.)*

## 3. Nsight Systems and Nsight Compute Profiling Findings (`1920x1080`)

### Nsight Systems (`nsys`) Timeline (`k=5` and `k=7`, 13 calls)
- **Zero intermediate allocations**: `cudaMalloc` / `cudaFree` executed `4` times total (`d_input`, `d_output`, `d_intermediate`, `d_weights`) during warmup/reset (`0` allocations during measured iterations).
- **Zero inter-pass synchronization**: `gaussian_blur_horizontal_kernel` and `gaussian_blur_vertical_kernel` ran consecutively on stream `13` with an inter-kernel GPU gap of only **`6.75 to 7.07 us`** (`k=5`) and **`6.11 to 6.78 us`** (`k=7`).

### Nsight Compute (`ncu --set full`, `1920x1080` at locked 585 MHz SM clock)

| Kernel (`k`) | Duration | SM / Mem % | DRAM % (GB/s) | L1/TEX % (Hit %) | Global Load / Store Sectors | Excessive Sectors | Regs/Thr | Achieved Occ. | Active/Not-Pred Threads | `lg_throttle` Warps |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- | ---: |
| 2D Baseline (`k=5`) | 2.42 ms | 59.63% | 4.33% (13.84) | 98.15% (98.38%) | 24.86M / 0.78M | 74% (18.97M) | 61 | 95.63% | 32 / 30.15 | 30,855 |
| Sep Horiz (`k=5`) | 551.49 us | 60.29% | 32.95% (105.20) | 98.05% (92.22%) | 4.00M / 2.33M | 67% (4.26M) | 54 | 87.35% | 32 / 30.32 | 3,809 |
| Sep Vert (`k=5`) | 507.36 us | 65.65% | 32.06% (102.43) | 97.17% (93.04%) | 11.99M / 0.58M | 65% (8.16M) | 54 | 79.35% | 32 / 29.76 | 1,281 |
| 2D Baseline (`k=7`) | 4.63 ms | 59.87% | 2.27% (7.27) | 98.12% (98.96%) | 49.26M / 0.78M | 74% (37.14M) | 61 | 96.57% | 32 / 30.29 | 62,566 |
| Sep Horiz (`k=7`) | 675.01 us | 65.65% | 25.93% (82.88) | 98.25% (94.03%) | 5.68M / 2.33M | 68% (5.42M) | 54 | 89.00% | 32 / 30.37 | 4,890 |
| Sep Vert (`k=7`) | 647.10 us | 68.51% | 25.37% (81.16) | 97.12% (88.24%) | 16.78M / 0.58M | 65% (11.28M) | 54 | 80.65% | 32 / 29.90 | 2,608 |

## 4. Remaining Bottlenecks (Targeted for Phase 10.3.2)

1. Both separable passes still read overlapping 1D neighbor elements from global memory via L1 (`97.1% to 98.3%` L1/TEX cache throughput) rather than cooperatively caching each tile + halo once in **shared memory**.
2. Interleaved 3-byte BGR (`uint8`) and 12-byte BGR (`float`) global accesses still produce `65% to 68%` excessive uncoalesced sectors.
3. At 4K (`3840x2160`), host CPU `std::memcpy` into/out of pageable `ImageBuffer` vectors (`~5.4 ms`+) remains the dominant end-to-end bottleneck once kernel time drops to `~2.0 to 2.5 ms`.
