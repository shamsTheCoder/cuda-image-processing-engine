# Phase 10.3.4 Analysis: CUDA Sharpening Optimization (`cuda-sharp-opt`)

## 1. Environment & Build Verification

- **Google Colab Session**: `cuda-engine` (`gpu-t4-s-usw1b3-10ybjgkjqfrq7`)
- **GPU**: NVIDIA Tesla T4 (`sm_75`, compute capability `7.5`, `15360 MiB`, driver `580.82.07`)
- **Toolchain**: CUDA Toolkit / `nvcc` `13.0.88`, GNU C++ `13.3.0`, CMake `3.31.10`, OpenCV `4.6.0`, Nsight Systems `2025.3.1.0`, Nsight Compute `2025.3.1.0`
- **Local M1 CPU-Only (`ENABLE_CUDA=OFF`)**: Clean build; `ctest` reported **`84` total tests (`40` passed, `44` CUDA tests skipped cleanly, `0` failed, `2.93 sec`)**.
- **Remote Tesla T4 (`ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`)**: Clean build (`build.log`); `ctest` and direct execution of all 5 test binaries (`test_foundation` 9, `test_cpu_ops` 23, `test_cuda_parity` 38, `test_benchmark` 14, `test_cuda_memory` 3) passed **`87/87` tests (`0` failed, `0` skipped, `Total Test time = 56.75 sec`)**.
- **CLI Parity (`sample_input.png`, `480x640x3`)**: `max_diff_cpu=0`, `max_diff_base=0`, `max_diff_opt=0`, `diff_bytes_cpu=0/921600`, `diff_bytes_opt=0/921600` across `k = 3, 5, 7`, `amount = 0.0, 1.5, 2.0`, and `--tile auto|16x16|32x8|32x16` (`cli_parity.log`).

---

## 2. PTXAS Compilation Resources (`ptxas.log`)

- `sharpen_baseline_kernel`: `61` registers, `16 B` stack frame, `0` spills, `0` barriers, `396 B` `cmem[0]`.
- `sharpen_horizontal_shared_kernel<BW, BH, CH>`: `49` (`CH=4`), `52` (`CH=3`), `56` (`CH=1`) registers, `32 B` stack frame, `0` spill loads/stores, `1` barrier, `388 B` `cmem[0]`.
- `sharpen_vertical_fused_shared_kernel<BW, BH, CH>`: `56` (`CH=4`), `56` (`CH=3`), `64` (`CH=1`) registers, `32 B` stack frame, `0` spill loads/stores, `1` barrier, `400 B` `cmem[0]`.

All instantiations stay at or below Turing's 64-register limit (`100%` theoretical occupancy).

---

## 3. Tile Configuration Sweep (`tile_comparison.csv`)

Measured on Tesla T4 with `--warmup 3 --iterations 10` (`amount = 1.5`):

### `k = 5, sigma = 1.0`

| Config | `640x480` E2E / Kern (ms) | `1280x720` E2E / Kern (ms) | `1920x1080` E2E / Kern (ms) | `3840x2160` E2E / Kern (ms) |
| --- | --- | --- | --- | --- |
| `cuda-opt` (`16x16`) | `0.4813 / 0.1491` | `1.3513 / 0.4158` | `3.1006 / 0.9542` | `16.6644 / 3.6117` |
| `16x16` | `0.4319 / 0.0952` | `1.2221 / 0.2710` | `2.8686 / 0.5893` | `15.5282 / 2.3757` |
| **`32x8`** | **`0.4156 / 0.0925`** | **`1.2069 / 0.2587`** | **`2.6845 / 0.5647`** | **`15.1660 / 2.2750`** |
| `32x16` | `0.4666 / 0.1260` | `1.2849 / 0.3357` | `3.1003 / 0.7101` | `15.9945 / 2.8760` |
| `auto` (`32x8`) | `0.4942 / 0.1436` | `1.3856 / 0.3941` | `3.0151 / 0.8599` | `17.2483 / 3.3456` |

### `k = 7, sigma = 1.6` (`1920x1080` and `3840x2160`)

| Config | `1920x1080` E2E / Kern (ms) | `3840x2160` E2E / Kern (ms) |
| --- | --- | --- |
| `16x16` | `3.2907 / 1.1387` | `17.1552 / 4.1721` |
| **`32x8`** | **`3.0954 / 0.9122`** | **`16.6092 / 3.5690`** |
| `32x16` | `3.1033 / 0.9456` | `16.7967 / 3.7270` |

*Note: Tesla T4 dynamically scales SM clocks between 585 MHz and ~1590 MHz across independent short CLI/benchmark processes (`auto` vs `32x8` above). Locked-clock `585 MHz` Nsight Compute confirms `32x8` (`988.5 us`) outperforms `32x16` (`1,115.2 us`) and `16x16` (`1,203.7 us`) deterministically.*

---

## 4. Full 4-Backend Resolution Benchmarks (`benchmark_sharpen_k{3,5,7}_t4.csv`)

Measured via `benchmark_runner --op sharpen --backend all --warmup 3 --iterations 10`:

### `k = 3, sigma = 0.8, amount = 1.0`

| Resolution | `cpu` E2E | `cuda-baseline` E2E / Kern | `cuda-opt` E2E / Kern | `cuda-sharp-opt` E2E / Kern (H + V) | `cuda-sharp-opt` vs `cuda-opt` (E2E / Kern) |
| --- | --- | --- | --- | --- | --- |
| `640x480` | `107.0583` | `1.0214 / 0.1597` | `0.5047 / 0.1568` | `0.4587 / 0.1329` (`0.0653 + 0.0676`) | `1.10x / 1.18x` |
| `1280x720` | `328.1003` | `2.7082 / 0.4424` | `1.3977 / 0.4423` | `1.3095 / 0.3592` (`0.1805 + 0.1791`) | `1.07x / 1.23x` |
| `1920x1080` | `734.6307` | `5.0652 / 0.9932` | `3.0790 / 0.9927` | `2.9271 / 0.7716` (`0.3826 + 0.3888`) | `1.05x / 1.29x` |
| `3840x2160` | `3015.5317` | `19.7316 / 3.8476` | `16.6878 / 3.3301` | `15.9405 / 2.7744` (`1.3935 + 1.3811`) | `1.05x / 1.20x` |

### `k = 5, sigma = 1.0, amount = 1.0`

| Resolution | `cpu` E2E | `cuda-baseline` E2E / Kern | `cuda-opt` E2E / Kern | `cuda-sharp-opt` E2E / Kern (H + V) | `cuda-sharp-opt` vs `cuda-opt` (E2E / Kern) | CPU Speedup |
| --- | --- | --- | --- | --- | --- | --- |
| `640x480` | `260.0578` | `1.1316 / 0.2884` | `0.6189 / 0.2894` | `0.4768 / 0.1387` (`0.0676 + 0.0701`) | `1.30x / 2.09x` | `545.39x` |
| `1280x720` | `792.6923` | `3.3588 / 1.0821` | `2.0203 / 1.0820` | `1.4203 / 0.4658` (`0.2312 + 0.2349`) | `1.42x / 2.32x` | `558.10x` |
| `1920x1080` | `1771.0876` | `6.6794 / 2.4654` | `4.8273 / 2.4642` | `2.9659 / 0.8092` (`0.3938 + 0.4157`) | **`1.63x / 3.05x`** | **`597.16x`** |
| `3840x2160` | `7818.7302` | `25.6661 / 7.0703` | `20.2347 / 6.8009` | `15.6968 / 2.5642` (`1.2351 + 1.3292`) | `1.29x / 2.65x` | `498.11x` |

### `k = 7, sigma = 1.6, amount = 1.0`

| Resolution | `cpu` E2E | `cuda-baseline` E2E / Kern | `cuda-opt` E2E / Kern | `cuda-sharp-opt` E2E / Kern (H + V) | `cuda-sharp-opt` vs `cuda-opt` (E2E / Kern) | CPU Speedup |
| --- | --- | --- | --- | --- | --- | --- |
| `640x480` | `471.3772` | `1.5601 / 0.7116` | `1.0404 / 0.7083` | `0.5299 / 0.1896` (`0.0933 + 0.0959`) | `1.96x / 3.74x` | `889.54x` |
| `1280x720` | `1412.9680` | `4.6115 / 2.0467` | `3.0114 / 2.0440` | `1.4736 / 0.5108` (`0.2499 + 0.2621`) | `2.04x / 4.00x` | `958.87x` |
| `1920x1080` | `3432.5007` | `8.9665 / 4.6759` | `6.9332 / 4.6752` | `3.2483 / 1.1108` (`0.5382 + 0.5720`) | **`2.13x / 4.21x`** | **`1056.70x`** |
| `3840x2160` | `13478.6982` | `29.2833 / 13.8137` | `21.0842 / 7.9458` | `15.6012 / 2.4502` (`1.2966 + 1.1534`) | `1.35x / 3.24x` (`5.64x` vs base) | `863.95x` |

---

## 5. Amount Sweep, Cold-Start, and Pinned Memory (`benchmark_sharpen_amounts_t4.csv`, `cold_vs_warm.log`)

- **Amount invariance (`k = 5, sigma = 1.0`)**: Across `amount in {0.0, 1.0, 1.5, 2.5}`, `cuda-sharp-opt` kernel latency remains invariant (`0.5608, 0.5620, 0.5636, 0.5607 ms` at `1080p`; `2.2419, 2.2383, 2.2439, 2.2404 ms` at `4K`).
- **Cold-start (`1920x1080`, `--warmup 0 --iterations 1`, `k=5, amount=1.5`)**:
  - `cuda-baseline`: E2E `121.5441 ms`, Kernel `1.0310 ms`
  - `cuda-opt`: E2E `130.7726 ms`, Kernel `0.9618 ms`
  - `cuda-sharp-opt`: E2E `128.7711 ms`, Kernel `0.6135 ms` (`0.3503 + 0.2631`)
- **Pinned vs `--no-pinned` on `cuda-sharp-opt` (`k=5, amount=1.5`)**:
  - `1920x1080`: pinned `H2D/D2H = 0.5205 / 0.4816 ms` (`2.8012 ms` E2E) vs pageable `1.3073 / 1.2770 ms` (`4.2194 ms` E2E, `1.51x` faster pinned).
  - `3840x2160`: pinned `H2D/D2H = 2.0376 / 1.9051 ms` (`15.6826 ms` E2E) vs pageable `5.2866 / 5.1282 ms` (`17.0373 ms` E2E).

---

## 6. Nsight Systems and Nsight Compute Summary (`1920x1080` BGR)

### Nsight Systems (`nsys_profiles.log`, `nsys_sharpen_timeline.txt`, 13 Iterations)
- `cuda-baseline`: `13` kernel launches, `2454.91 us` median kernel time, `39` `cudaMalloc` calls (`3` per run, `0` `cudaMallocHost`).
- `cuda-opt`: `13` kernel launches, `2393.25 us` median kernel time, `3` `cudaMalloc` + `3` `cudaMallocHost` calls (`0` per steady-state run).
- `cuda-sharp-opt (32x8)`: `26` kernel launches (`13` H + `13` fused V), `493.27 us` H + `518.94 us` V (`6.27 us` median inter-pass gap), `4` `cudaMalloc` + `3` `cudaMallocHost` calls (`0` per steady-state run).

### Nsight Compute (`585 MHz` Locked SM Clock, `1920x1080`)

| Profile | Dur (`us`) | SM % | DRAM % (Rd + Wr MB) | L1 / L2 Hit % | Global L2 Sectors | Excess Shared Wf | `lg_throttle` / `barrier` Stalls | Regs | Ach. Occ. |
| --- | ---: | ---: | :--- | :--- | ---: | ---: | :--- | ---: | ---: |
| `cuda-opt` (`k=5`) | `2,453.66` | `59.4%` | `4.3%` (`25.8 + 7.7`) | `98.4% / 98.5%` | `26,421,168` | `0` | `32,080 / 0` | `61` | `95.7%` |
| `32x8` H (`k=5`) | `484.29` | `75.7%` | `50.4%` (`41.7 + 35.9`) | `82.9% / 78.0%` | `3,367,440` | **`0`** | `523 / 638` | `52` | `93.3%` |
| `32x8` V (`k=5`) | `504.22` | `70.5%` | `40.2%` (`55.3 + 9.4`) | `75.1% / 65.4%` | `2,656,800` | **`0`** | `232 / 909` | `56` | `91.6%` |
| `16x16` H (`k=5`) | `608.58` | `60.2%` | `42.6%` (`45.4 + 37.4`) | `80.7% / 78.5%` | `3,825,352` | `1,428,960` | `1,736 / 510` | `52` | `93.4%` |
| `16x16` V (`k=5`) | `595.17` | `58.3%` | `40.3%` (`67.1 + 9.5`) | `72.3% / 67.9%` | `2,854,080` | `1,216,800` | `803 / 1,124` | `56` | `90.3%` |
| `32x16` H (`k=5`) | `564.93` | `65.0%` | `43.9%` (`42.5 + 36.5`) | `82.3% / 78.1%` | `3,372,704` | `0` | `880 / 747` | `52` | `93.2%` |
| `32x16` V (`k=5`) | `550.27` | `63.1%` | `37.2%` (`55.9 + 9.4`) | `77.4% / 63.5%` | `2,469,600` | `0` | `489 / 1,089` | `56` | `91.6%` |
| `cuda-opt` (`k=7`) | `4,665.44` | `59.8%` | `2.3%` (`25.9 + 7.7`) | `98.9% / 99.2%` | `50,812,704` | `0` | `63,695 / 0` | `61` | `96.6%` |
| `32x8` H (`k=7`) | `518.02` | `75.0%` | `53.5%` (`41.4 + 47.2`) | `82.9% / 80.8%` | `3,497,040` | **`0`** | `707 / 631` | `52` | `92.6%` |
| `32x8` V (`k=7`) | `547.68` | `70.5%` | `39.4%` (`55.2 + 13.5`) | `74.3% / 72.3%` | `2,980,800` | **`0`** | `310 / 651` | `56` | `90.9%` |
| `32x8` H (`k=3`) | `380.03` | `58.7%` | `56.6%` (`37.8 + 30.4`) | `79.0% / 71.4%` | `3,237,840` | **`0`** | `329 / 496` | `52` | `93.4%` |
| `32x8` V (`k=3`) | `384.74` | `57.4%` | `50.9%` (`53.9 + 8.3`) | `69.8% / 55.3%` | `2,332,800` | **`0`** | `8 / 1,541` | `56` | `92.7%` |

---

## 7. Conclusions

1. Fused separable + shared-memory sharpening (`cuda-sharp-opt` with `32x8` tiles) eliminates 100% of shared-memory bank-conflict excessive wavefronts (`0` across `k=3, 5, 7`), cuts global L2 sectors by **`4.39x` (`k=5`) and `7.84x` (`k=7`)**, reduces `lg_throttle` stalls by **`42.5x` (`k=5`) and `62.6x` (`k=7`)**, and cuts locked-clock kernel duration by **`2.48x` (`k=5`) and `4.38x` (`k=7`)**.
2. Across steady-state multi-backend runs, kernel latency improves **`2.09x to 3.05x` (`k=5`)** and **`3.24x to 4.21x` (`k=7`)** over `cuda-opt` (up to `5.64x` vs `cuda-baseline` at 4K `k=7`), improving end-to-end runtime by `1.30x to 1.63x` (`k=5`) and `1.35x to 2.13x` (`k=7`), while reaching **`597.16x`** (`k=5`) and **`1,056.70x`** (`k=7`) speedup over CPU at `1920x1080`.
3. With `k=5` and `k=7` kernel shares down to `16.35%` and `15.72%` of 4K CUDA total runtime (`2.56 ms` / `2.45 ms` out of `15.68 ms` / `15.59 ms`), host staging `std::memcpy` and PCIe transfers now constitute `>83%` of single-operation end-to-end latency.
