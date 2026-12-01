#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "engine/execution_context.hpp"
#include "engine/processor.hpp"
#include "engine/reduction.hpp"
#include "engine/types.hpp"

namespace {

double compute_sum_abs(const std::vector<float>& values) {
    double acc = 0.0;
    for (float v : values) {
        acc += std::abs(static_cast<double>(v));
    }
    return acc;
}

void assert_reduction_matches_expected(const std::vector<float>& input,
                                       double expected_sum,
                                       double expected_avg,
                                       double fp32_tol) {
    engine::ReductionResult cpu_res;
    ASSERT_TRUE(engine::reduce_array(input, cpu_res, engine::Backend::Cpu).ok());
    EXPECT_EQ(cpu_res.count, input.size());
    EXPECT_NEAR(cpu_res.sum, expected_sum, 1e-9);
    EXPECT_NEAR(cpu_res.average, expected_avg, 1e-9);

    if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
        return;
    }

    engine::ReductionResult base_res;
    engine::GpuTimings base_timings;
    ASSERT_TRUE(
        engine::reduce_array(input, base_res, engine::Backend::CudaBaseline, &base_timings)
            .ok());
    EXPECT_EQ(base_res.count, input.size());

    engine::ExecutionContext ctx;
    engine::ReductionResult opt_res;
    engine::GpuTimings opt_timings;
    ASSERT_TRUE(
        engine::reduce_array(input, opt_res, engine::Backend::CudaOptimized, ctx, &opt_timings)
            .ok());
    EXPECT_EQ(opt_res.count, input.size());

    const double div = input.empty() ? 1.0 : static_cast<double>(input.size());
    EXPECT_NEAR(base_res.sum, cpu_res.sum, fp32_tol);
    EXPECT_NEAR(base_res.average, cpu_res.average, fp32_tol / div);
    EXPECT_NEAR(opt_res.sum, cpu_res.sum, fp32_tol);
    EXPECT_NEAR(opt_res.average, cpu_res.average, fp32_tol / div);
    EXPECT_NEAR(opt_res.sum, base_res.sum, fp32_tol);
    EXPECT_NEAR(opt_res.average, base_res.average, fp32_tol / div);

    if (!input.empty()) {
        EXPECT_GT(base_timings.kernel_ms, 0.0f);
        EXPECT_GT(opt_timings.kernel_ms, 0.0f);
    } else {
        EXPECT_FLOAT_EQ(base_timings.kernel_ms, 0.0f);
        EXPECT_FLOAT_EQ(opt_timings.kernel_ms, 0.0f);
    }
}

TEST(CpuReductionTest, HandlesEmptySingleTwoAndZeroArrays) {
    engine::ReductionResult empty_res;
    empty_res.sum = 999.0;
    empty_res.average = 999.0;
    empty_res.count = 999;
    ASSERT_TRUE(engine::reduce_array(std::vector<float>{}, empty_res, engine::Backend::Cpu).ok());
    EXPECT_DOUBLE_EQ(empty_res.sum, 0.0);
    EXPECT_DOUBLE_EQ(empty_res.average, 0.0);
    EXPECT_EQ(empty_res.count, 0u);

    assert_reduction_matches_expected({}, 0.0, 0.0, 0.0);
    assert_reduction_matches_expected({42.5f}, 42.5, 42.5, 1e-6);
    assert_reduction_matches_expected({-13.25f}, -13.25, -13.25, 1e-6);
    assert_reduction_matches_expected({0.0f}, 0.0, 0.0, 1e-6);
    assert_reduction_matches_expected({10.0f, -4.0f}, 6.0, 3.0, 1e-6);
    assert_reduction_matches_expected(std::vector<float>(1025, 0.0f), 0.0, 0.0, 1e-6);
}

TEST(CpuReductionTest, HandlesSmallOddUnalignedSignedAndRepeatedArrays) {
    // Non-block-multiple and odd sizes covering vec4 tails and small boundaries.
    for (std::size_t n : {std::size_t{3},
                          std::size_t{4},
                          std::size_t{5},
                          std::size_t{7},
                          std::size_t{17},
                          std::size_t{129},
                          std::size_t{255},
                          std::size_t{257},
                          std::size_t{511},
                          std::size_t{513},
                          std::size_t{1023},
                          std::size_t{1025}}) {
        std::vector<float> arr(n);
        double exact_sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const float val = ((i % 2u == 0u) ? 1.0f : -0.5f) *
                              static_cast<float>((i % 19u) + 1u);
            arr[i] = val;
            exact_sum += static_cast<double>(val);
        }
        assert_reduction_matches_expected(
            arr, exact_sum, exact_sum / static_cast<double>(n), 1e-4);
    }

    // Repeated exact binary-fraction values across large non-multiple size.
    const std::vector<float> repeated(100003, 0.25f);
    assert_reduction_matches_expected(repeated, 25000.75, 0.25, 1e-3);

    // Strictly negative values.
    const std::vector<float> negatives(4097, -3.5f);
    assert_reduction_matches_expected(negatives, -14339.5, -3.5, 1e-3);
}

TEST(CpuReductionTest, RejectsInvalidInputsAndUnsupportedBackends) {
    engine::ReductionResult out;
    EXPECT_EQ(engine::reduce_array(nullptr, 10, out, engine::Backend::Cpu).code,
              engine::StatusCode::InvalidArgument);

    const std::vector<float> sample = {1.0f, 2.0f, 3.0f};
    const engine::Status unsupported =
        engine::reduce_array(sample, out, engine::Backend::CudaShared);
    if (engine::is_cuda_compiled() && engine::is_backend_available(engine::Backend::CudaBaseline)) {
        EXPECT_EQ(unsupported.code, engine::StatusCode::NotImplemented);
    } else {
        EXPECT_EQ(unsupported.code, engine::StatusCode::BackendUnavailable);
    }

    engine::ImageBuffer dummy_img;
    ASSERT_TRUE(engine::ImageBuffer::create(4, 4, 3, dummy_img).ok());
    engine::ImageBuffer dummy_out;
    EXPECT_EQ(engine::process_image(
                  dummy_img, dummy_out, engine::Operation::Reduction, engine::Backend::Cpu)
                  .code,
              engine::StatusCode::NotImplemented);
}

TEST(CpuReductionTest, LargeMixedPrecisionAndBenchmarkIntegration) {
    std::vector<float> large;
    ASSERT_TRUE(engine::make_deterministic_array(262145, large).ok());

    engine::ReductionResult cpu_res;
    ASSERT_TRUE(engine::reduce_array(large, cpu_res, engine::Backend::Cpu).ok());
    EXPECT_EQ(cpu_res.count, large.size());
    EXPECT_GT(cpu_res.sum, 0.0);
    EXPECT_NEAR(cpu_res.average, cpu_res.sum / static_cast<double>(large.size()), 1e-12);

    engine::ReductionBenchmarkConfig cfg;
    cfg.backend = engine::Backend::Cpu;
    cfg.warmup_iterations = 1;
    cfg.measured_iterations = 3;

    engine::ReductionBenchmarkResult bench_res;
    ASSERT_TRUE(engine::run_reduction_benchmark(large, cfg, bench_res).ok());
    EXPECT_EQ(bench_res.element_count, large.size());
    EXPECT_DOUBLE_EQ(bench_res.sum, cpu_res.sum);
    EXPECT_DOUBLE_EQ(bench_res.average, cpu_res.average);
    EXPECT_GT(bench_res.end_to_end_stats.median_ms, 0.0);

    const std::filesystem::path tmp_csv =
        std::filesystem::temp_directory_path() / "test_reduction_benchmark.csv";
    std::filesystem::remove(tmp_csv);
    ASSERT_TRUE(engine::write_reduction_benchmarks_csv(tmp_csv.string(), {bench_res}).ok());
    std::ifstream in(tmp_csv);
    ASSERT_TRUE(in.is_open());
    std::string header;
    std::string row;
    ASSERT_TRUE(std::getline(in, header));
    ASSERT_TRUE(std::getline(in, row));
    EXPECT_EQ(header, engine::format_reduction_csv_header());
    EXPECT_EQ(row, engine::format_reduction_csv_row(bench_res));
    in.close();
    std::filesystem::remove(tmp_csv);

    std::vector<float> empty;
    EXPECT_EQ(engine::run_reduction_benchmark(empty, cfg, bench_res).code,
              engine::StatusCode::InvalidArgument);
}

TEST(CudaReductionParityTest, EmptySingleTwoAndOddSizesMatchCpuWhenAvailable) {
    if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping CUDA reduction parity.";
    }

    assert_reduction_matches_expected({}, 0.0, 0.0, 0.0);
    assert_reduction_matches_expected({123.75f}, 123.75, 123.75, 1e-5);
    assert_reduction_matches_expected({-7.25f, 15.5f}, 8.25, 4.125, 1e-5);

    for (std::size_t n : {std::size_t{255},
                          std::size_t{256},
                          std::size_t{257},
                          std::size_t{1023},
                          std::size_t{1025},
                          std::size_t{65537}}) {
        std::vector<float> values;
        ASSERT_TRUE(engine::make_deterministic_array(n, values).ok());
        // Flip every third sign to verify positive + negative accumulation.
        for (std::size_t i = 0; i < n; i += 3) {
            values[i] = -values[i];
        }
        double expected = 0.0;
        for (float v : values) {
            expected += static_cast<double>(v);
        }
        const double tol = 1e-4 * std::max(1.0, compute_sum_abs(values));
        assert_reduction_matches_expected(
            values, expected, expected / static_cast<double>(n), tol);
    }
}

TEST(CudaReductionParityTest, MultiStageLargeArraysAndPrecisionToleranceWhenAvailable) {
    if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping large multi-stage CUDA reduction test.";
    }

    // 4,194,307 elements (> 2^22 and odd) forces 3 reduction stages in CudaBaseline
    // and 2 reduction stages (vec4 grid-stride + tail + warp shuffle) in CudaOptimized.
    for (std::size_t n : {std::size_t{100003}, std::size_t{1048577}, std::size_t{4194307}}) {
        std::vector<float> values(n);
        for (std::size_t i = 0; i < n; ++i) {
            // Non-power-of-two fractional values + mixed signs to test FP32 tolerance.
            const float base = 0.1f * static_cast<float>((i * 7u + 3u) % 29u);
            values[i] = (i % 5u == 0u) ? -base : base;
        }
        double expected = 0.0;
        for (float v : values) {
            expected += static_cast<double>(v);
        }
        const double tol = 1e-4 * std::max(1.0, compute_sum_abs(values));
        assert_reduction_matches_expected(
            values, expected, expected / static_cast<double>(n), tol);
    }
}

TEST(CudaReductionParityTest, ReusesExecutionContextAcrossVariedSizesAndRunsBenchmark) {
    if (!engine::is_backend_available(engine::Backend::CudaOptimized)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping CUDA reduction memory test.";
    }

    engine::ExecutionContext ctx;
    std::vector<float> large;
    ASSERT_TRUE(engine::make_deterministic_array(1048576, large).ok());

    engine::ReductionResult cpu_large;
    ASSERT_TRUE(engine::reduce_array(large, cpu_large, engine::Backend::Cpu).ok());

    engine::ReductionResult opt_large;
    ASSERT_TRUE(engine::reduce_array(large, opt_large, engine::Backend::CudaOptimized, ctx).ok());
    const double tol_large = 1e-4 * std::max(1.0, compute_sum_abs(large));
    EXPECT_NEAR(opt_large.sum, cpu_large.sum, tol_large);

    const std::size_t allocs_after_large = ctx.device_alloc_count();
    const std::size_t pin_allocs_after_large = ctx.pinned_alloc_count();

    std::vector<float> small(257, 1.5f);
    engine::ReductionResult opt_small;
    ASSERT_TRUE(engine::reduce_array(small, opt_small, engine::Backend::CudaOptimized, ctx).ok());
    EXPECT_NEAR(opt_small.sum, 257.0 * 1.5, 1e-4);
    EXPECT_NEAR(opt_small.average, 1.5, 1e-5);
    EXPECT_EQ(ctx.device_alloc_count(), allocs_after_large);
    EXPECT_EQ(ctx.pinned_alloc_count(), pin_allocs_after_large);

    ASSERT_TRUE(ctx.reset().ok());
    EXPECT_FALSE(ctx.is_initialized());
    ASSERT_TRUE(engine::reduce_array(small, opt_small, engine::Backend::CudaOptimized, ctx).ok());
    EXPECT_TRUE(ctx.is_initialized());
    EXPECT_NEAR(opt_small.sum, 257.0 * 1.5, 1e-4);

    for (const auto backend : {engine::Backend::CudaBaseline, engine::Backend::CudaOptimized}) {
        engine::ReductionBenchmarkConfig bcfg;
        bcfg.backend = backend;
        bcfg.warmup_iterations = 2;
        bcfg.measured_iterations = 5;

        engine::ReductionBenchmarkResult bres;
        ASSERT_TRUE(engine::run_reduction_benchmark(large, bcfg, bres).ok());
        EXPECT_NEAR(bres.sum, cpu_large.sum, tol_large);
        EXPECT_GT(bres.h2d_stats.median_ms, 0.0);
        EXPECT_GT(bres.kernel_stats.median_ms, 0.0);
        EXPECT_GT(bres.d2h_stats.median_ms, 0.0);
        EXPECT_GT(bres.total_stats.median_ms, 0.0);
        EXPECT_GE(bres.end_to_end_stats.median_ms, bres.kernel_stats.median_ms);
    }
}

}  // namespace
