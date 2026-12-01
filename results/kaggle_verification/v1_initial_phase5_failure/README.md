# Superseded Initial Phase 5 Kaggle Run (v1)

This directory preserves the raw logs from the initial Kaggle Tesla T4 verification run (`shamsthecoderit/cuda-engine-consolidated-verify` v1), in which CMake configure and CUDA `-j2` build succeeded and `146 / 147` tests passed (`0` skipped).

One test (`CudaConvolutionParityTest.ReusesExecutionContextAndHandlesErrorPathsSafely` in `tests/test_convolution.cpp:486`) failed due to an overly strict exact byte check (`169` GPU vs. `170` CPU, `1` LSB rounding difference) rather than `kMaxConvPixelDiff = 1`.

After updating that assertion to `kMaxConvPixelDiff` (`<= 1` LSB), this run was **superseded by the complete passing Kaggle Tesla T4 v2 verification** recorded in [verification_report.md](../verification_report.md) (`147 / 147` passed, `0` failed, `0` skipped, `38 / 38` CLI parity checks passed, and all `7` benchmark CSVs).
