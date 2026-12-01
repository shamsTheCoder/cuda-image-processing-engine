#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "engine/execution_context.hpp"
#include "engine/matrix.hpp"
#include "engine/processor.hpp"
#include "engine/types.hpp"

namespace {

engine::MatrixBuffer make_matrix(int rows, int cols, std::vector<float> values) {
    engine::MatrixBuffer mat;
    mat.rows = rows;
    mat.cols = cols;
    mat.data = std::move(values);
    return mat;
}

void assert_matrix_near(const engine::MatrixBuffer& actual,
                        const engine::MatrixBuffer& expected,
                        float tol) {
    ASSERT_EQ(actual.rows, expected.rows);
    ASSERT_EQ(actual.cols, expected.cols);
    ASSERT_EQ(actual.data.size(), expected.data.size());
    for (std::size_t i = 0; i < expected.data.size(); ++i) {
        ASSERT_NEAR(actual.data[i], expected.data[i], tol)
            << "Mismatch at flat index " << i << " (rows=" << actual.rows
            << ", cols=" << actual.cols << ")";
    }
}

void assert_cuda_matmul_parity(const engine::MatrixBuffer& a,
                               const engine::MatrixBuffer& b,
                               float tol) {
    engine::MatrixBuffer cpu_out;
    ASSERT_TRUE(engine::multiply_matrices(a, b, cpu_out, engine::Backend::Cpu).ok());

    if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
        return;
    }

    engine::MatrixBuffer base_out;
    engine::GpuTimings base_timings;
    ASSERT_TRUE(
        engine::multiply_matrices(a, b, base_out, engine::Backend::CudaBaseline, &base_timings)
            .ok());
    assert_matrix_near(base_out, cpu_out, tol);
    EXPECT_GT(base_timings.h2d_ms, 0.0f);
    EXPECT_GT(base_timings.kernel_ms, 0.0f);
    EXPECT_GT(base_timings.d2h_ms, 0.0f);
    EXPECT_GT(base_timings.total_ms, 0.0f);

    engine::ExecutionContext ctx;
    engine::MatrixBuffer opt_out;
    engine::GpuTimings opt_timings;
    ASSERT_TRUE(
        engine::multiply_matrices(a, b, opt_out, engine::Backend::CudaMatmulOpt, ctx, &opt_timings)
            .ok());
    assert_matrix_near(opt_out, cpu_out, tol);
    assert_matrix_near(opt_out, base_out, tol);
    EXPECT_GT(opt_timings.h2d_ms, 0.0f);
    EXPECT_GT(opt_timings.kernel_ms, 0.0f);
    EXPECT_GT(opt_timings.d2h_ms, 0.0f);
    EXPECT_GT(opt_timings.total_ms, 0.0f);
}

TEST(CpuMatmulTest, Handles1x1And2x2ExactCases) {
    const engine::MatrixBuffer a1 = make_matrix(1, 1, {3.5f});
    const engine::MatrixBuffer b1 = make_matrix(1, 1, {-2.0f});
    engine::MatrixBuffer c1;
    ASSERT_TRUE(engine::multiply_matrices(a1, b1, c1, engine::Backend::Cpu).ok());
    ASSERT_EQ(c1.rows, 1);
    ASSERT_EQ(c1.cols, 1);
    EXPECT_FLOAT_EQ(c1.data[0], -7.0f);

    // [1 2] * [5 6] = [19 22]
    // [3 4]   [7 8]   [43 50]
    const engine::MatrixBuffer a2 = make_matrix(2, 2, {1.0f, 2.0f, 3.0f, 4.0f});
    const engine::MatrixBuffer b2 = make_matrix(2, 2, {5.0f, 6.0f, 7.0f, 8.0f});
    const engine::MatrixBuffer expected2 = make_matrix(2, 2, {19.0f, 22.0f, 43.0f, 50.0f});
    engine::MatrixBuffer c2;
    ASSERT_TRUE(engine::multiply_matrices(a2, b2, c2, engine::Backend::Cpu).ok());
    assert_matrix_near(c2, expected2, 1e-5f);
}

TEST(CpuMatmulTest, HandlesRectangularIdentityZeroNegativeAndFractionalMatrices) {
    // Rectangular (2x3) * (3x4) = (2x4) with negative and fractional values.
    const engine::MatrixBuffer rect_a =
        make_matrix(2, 3, {0.5f, -1.5f, 2.0f, -3.0f, 0.25f, 4.0f});
    const engine::MatrixBuffer rect_b = make_matrix(
        3,
        4,
        {2.0f, 0.0f, -1.0f, 1.5f, 4.0f, -2.0f, 0.5f, 1.0f, -0.5f, 3.0f, 1.5f, -2.0f});
    // Row 0: [0.5*2 - 1.5*4 + 2*(-0.5), 0 + 3 + 6, -0.5 - 0.75 + 3, 0.75 - 1.5 - 4]
    //      = [-6.0, 9.0, 1.75, -4.75]
    // Row 1: [-6 + 1 - 2, 0 - 0.5 + 12, 3 + 0.125 + 6, -4.5 + 0.25 - 8]
    //      = [-7.0, 11.5, 9.125, -12.25]
    const engine::MatrixBuffer expected_rect =
        make_matrix(2, 4, {-6.0f, 9.0f, 1.75f, -4.75f, -7.0f, 11.5f, 9.125f, -12.25f});
    engine::MatrixBuffer rect_out;
    ASSERT_TRUE(engine::multiply_matrices(rect_a, rect_b, rect_out, engine::Backend::Cpu).ok());
    assert_matrix_near(rect_out, expected_rect, 1e-5f);

    // 4x4 identity matrix preserves arbitrary 3x4 input bit-exact.
    engine::MatrixBuffer sample_3x4;
    ASSERT_TRUE(engine::make_deterministic_matrix(3, 4, sample_3x4).ok());
    const engine::MatrixBuffer eye4 = make_matrix(
        4,
        4,
        {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1});
    engine::MatrixBuffer id_out;
    ASSERT_TRUE(engine::multiply_matrices(sample_3x4, eye4, id_out, engine::Backend::Cpu).ok());
    EXPECT_EQ(id_out.data, sample_3x4.data);

    // Zero matrix annihilates input.
    engine::MatrixBuffer zeros_4x5;
    ASSERT_TRUE(engine::MatrixBuffer::create(4, 5, zeros_4x5).ok());
    engine::MatrixBuffer zero_out;
    ASSERT_TRUE(engine::multiply_matrices(sample_3x4, zeros_4x5, zero_out, engine::Backend::Cpu).ok());
    ASSERT_EQ(zero_out.rows, 3);
    ASSERT_EQ(zero_out.cols, 5);
    for (float v : zero_out.data) {
        EXPECT_FLOAT_EQ(v, 0.0f);
    }

    // Aliasing output with input leaves computation exact without self-corruption.
    engine::MatrixBuffer aliased = make_matrix(2, 2, {1.0f, 2.0f, 3.0f, 4.0f});
    const engine::MatrixBuffer b_sq = make_matrix(2, 2, {2.0f, 0.0f, 1.0f, 2.0f});
    const engine::MatrixBuffer expected_sq = make_matrix(2, 2, {4.0f, 4.0f, 10.0f, 8.0f});
    ASSERT_TRUE(engine::multiply_matrices(aliased, b_sq, aliased, engine::Backend::Cpu).ok());
    assert_matrix_near(aliased, expected_sq, 1e-5f);
}

TEST(CpuMatmulTest, HandlesOddDimensionsAndValidatesErrorsAndEmptyInputs) {
    // Odd rectangular dimensions (7x11) * (11x5) verified element-by-element against direct k-sum.
    engine::MatrixBuffer odd_a;
    engine::MatrixBuffer odd_b;
    ASSERT_TRUE(engine::make_deterministic_matrix(7, 11, odd_a, 1).ok());
    ASSERT_TRUE(engine::make_deterministic_matrix(11, 5, odd_b, 9).ok());

    engine::MatrixBuffer odd_c;
    ASSERT_TRUE(engine::multiply_matrices(odd_a, odd_b, odd_c, engine::Backend::Cpu).ok());
    ASSERT_EQ(odd_c.rows, 7);
    ASSERT_EQ(odd_c.cols, 5);
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 5; ++j) {
            double ref = 0.0;
            for (int k = 0; k < 11; ++k) {
                ref += static_cast<double>(odd_a.data[static_cast<std::size_t>(i * 11 + k)]) *
                       static_cast<double>(odd_b.data[static_cast<std::size_t>(k * 5 + j)]);
            }
            EXPECT_NEAR(odd_c.data[static_cast<std::size_t>(i * 5 + j)],
                        static_cast<float>(ref),
                        1e-4f);
        }
    }

    // Empty inputs -> InvalidArgument.
    engine::MatrixBuffer empty;
    engine::MatrixBuffer err_out;
    EXPECT_EQ(engine::multiply_matrices(empty, odd_b, err_out, engine::Backend::Cpu).code,
              engine::StatusCode::InvalidArgument);
    EXPECT_EQ(engine::multiply_matrices(odd_a, empty, err_out, engine::Backend::Cpu).code,
              engine::StatusCode::InvalidArgument);

    // Invalid (negative / zero) dimensions -> InvalidArgument.
    engine::MatrixBuffer bad_dim = make_matrix(-2, 3, {});
    EXPECT_EQ(engine::MatrixBuffer::create(0, 4, err_out).code,
              engine::StatusCode::InvalidArgument);
    EXPECT_EQ(engine::MatrixBuffer::create(4, -1, err_out).code,
              engine::StatusCode::InvalidArgument);
    EXPECT_EQ(engine::multiply_matrices(bad_dim, odd_b, err_out, engine::Backend::Cpu).code,
              engine::StatusCode::InvalidArgument);

    // Input vector size mismatch -> InvalidArgument.
    engine::MatrixBuffer mismatch_a = make_matrix(3, 4, {1.0f, 2.0f, 3.0f});
    engine::MatrixBuffer valid_4x2 = make_matrix(4, 2, std::vector<float>(8, 1.0f));
    EXPECT_EQ(engine::multiply_matrices(mismatch_a, valid_4x2, err_out, engine::Backend::Cpu).code,
              engine::StatusCode::InvalidArgument);

    // Incompatible inner K dimension -> InvalidArgument.
    engine::MatrixBuffer incompat_b = make_matrix(5, 2, std::vector<float>(10, 1.0f));
    EXPECT_EQ(engine::multiply_matrices(odd_a, incompat_b, err_out, engine::Backend::Cpu).code,
              engine::StatusCode::InvalidArgument);

    // Unsupported backend cleanly rejected.
    const engine::Status bad_backend =
        engine::multiply_matrices(odd_a, odd_b, err_out, engine::Backend::CudaShared);
    if (engine::is_cuda_compiled() && engine::is_backend_available(engine::Backend::CudaBaseline)) {
        EXPECT_EQ(bad_backend.code, engine::StatusCode::NotImplemented);
    } else {
        EXPECT_EQ(bad_backend.code, engine::StatusCode::BackendUnavailable);
    }

    // process_image rejects MatrixMultiply cleanly.
    engine::ImageBuffer dummy_img;
    ASSERT_TRUE(engine::ImageBuffer::create(4, 4, 3, dummy_img).ok());
    engine::ImageBuffer dummy_img_out;
    EXPECT_EQ(engine::process_image(
                  dummy_img, dummy_img_out, engine::Operation::MatrixMultiply, engine::Backend::Cpu)
                  .code,
              engine::StatusCode::NotImplemented);
}

TEST(CpuMatmulTest, RunsMatrixBenchmarkAndExportsCsv) {
    engine::MatrixBuffer a;
    engine::MatrixBuffer b;
    ASSERT_TRUE(engine::make_deterministic_matrix(32, 48, a, 3).ok());
    ASSERT_TRUE(engine::make_deterministic_matrix(48, 24, b, 11).ok());

    engine::MatrixBenchmarkConfig cfg;
    cfg.backend = engine::Backend::Cpu;
    cfg.warmup_iterations = 1;
    cfg.measured_iterations = 3;

    engine::MatrixBenchmarkResult res;
    ASSERT_TRUE(engine::run_matrix_benchmark(a, b, cfg, res).ok());
    EXPECT_EQ(res.m, 32);
    EXPECT_EQ(res.k, 48);
    EXPECT_EQ(res.n, 24);
    EXPECT_EQ(res.warmup_iterations, 1);
    EXPECT_EQ(res.measured_iterations, 3);
    EXPECT_GT(res.end_to_end_stats.median_ms, 0.0);
    EXPECT_GT(res.total_stats.median_ms, 0.0);

    const std::filesystem::path tmp_csv =
        std::filesystem::temp_directory_path() / "test_matrix_benchmark.csv";
    std::filesystem::remove(tmp_csv);
    ASSERT_TRUE(engine::write_matrix_benchmarks_csv(tmp_csv.string(), {res}).ok());

    std::ifstream in(tmp_csv);
    ASSERT_TRUE(in.is_open());
    std::string header;
    std::string row;
    ASSERT_TRUE(std::getline(in, header));
    ASSERT_TRUE(std::getline(in, row));
    EXPECT_EQ(header, engine::format_matrix_csv_header());
    EXPECT_EQ(row, engine::format_matrix_csv_row(res));
    in.close();
    std::filesystem::remove(tmp_csv);

    engine::MatrixBuffer empty;
    EXPECT_EQ(engine::run_matrix_benchmark(empty, b, cfg, res).code,
              engine::StatusCode::InvalidArgument);
}

TEST(CudaMatmulParityTest, MatchesCpuAcrossSquareRectangularOddZeroAndNegativeShapes) {
    if (!engine::is_backend_available(engine::Backend::CudaBaseline) ||
        !engine::is_backend_available(engine::Backend::CudaMatmulOpt)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping CUDA matmul parity tests.";
    }

    // 1x1, sub-tile, exact tile, partial tile, odd rectangular, and multi-tile shapes.
    const std::vector<engine::MatrixShape> shapes = {
        {1, 1, 1},
        {3, 5, 2},
        {15, 17, 13},
        {16, 16, 16},
        {17, 31, 19},
        {33, 65, 29},
        {64, 64, 64},
        {128, 256, 64},
        {256, 128, 512},
    };

    for (const auto& s : shapes) {
        engine::MatrixBuffer a;
        engine::MatrixBuffer b;
        ASSERT_TRUE(engine::make_deterministic_matrix(s.m, s.k, a, 7).ok());
        ASSERT_TRUE(engine::make_deterministic_matrix(s.k, s.n, b, 23).ok());

        // Tolerance scales conservatively with inner dimension K for float FMA associativity.
        const float tol = 1e-4f * static_cast<float>(std::max(1, s.k));
        assert_cuda_matmul_parity(a, b, tol);
    }

    // Fractional decimal entries (non-exact binary values) + zeros + negatives.
    engine::MatrixBuffer frac_a;
    engine::MatrixBuffer frac_b;
    ASSERT_TRUE(engine::MatrixBuffer::create(19, 37, frac_a).ok());
    ASSERT_TRUE(engine::MatrixBuffer::create(37, 23, frac_b).ok());
    for (std::size_t i = 0; i < frac_a.data.size(); ++i) {
        const float v = 0.1f * static_cast<float>(static_cast<int>(i % 15u) - 7);
        frac_a.data[i] = v;
    }
    for (std::size_t i = 0; i < frac_b.data.size(); ++i) {
        const float v = (i % 4u == 0u) ? 0.0f : 0.15f * static_cast<float>(static_cast<int>(i % 11u) - 5);
        frac_b.data[i] = v;
    }
    assert_cuda_matmul_parity(frac_a, frac_b, 1e-2f);
}

TEST(CudaMatmulParityTest, ReusesExecutionContextAndRunsBenchmarkWhenAvailable) {
    if (!engine::is_backend_available(engine::Backend::CudaMatmulOpt)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping CUDA matmul context & benchmark test.";
    }

    engine::ExecutionContext ctx;
    engine::MatrixBuffer a128;
    engine::MatrixBuffer b128;
    ASSERT_TRUE(engine::make_deterministic_matrix(128, 128, a128, 5).ok());
    ASSERT_TRUE(engine::make_deterministic_matrix(128, 128, b128, 13).ok());

    engine::MatrixBuffer cpu_128;
    ASSERT_TRUE(engine::multiply_matrices(a128, b128, cpu_128, engine::Backend::Cpu).ok());

    engine::MatrixBuffer opt_128;
    ASSERT_TRUE(
        engine::multiply_matrices(a128, b128, opt_128, engine::Backend::CudaMatmulOpt, ctx).ok());
    assert_matrix_near(opt_128, cpu_128, 1e-2f);

    const std::size_t allocs_peak = ctx.device_alloc_count();
    const std::size_t pin_peak = ctx.pinned_alloc_count();

    // Shrinking to an odd non-tile shape must reuse buffers without new allocations.
    engine::MatrixBuffer a_small;
    engine::MatrixBuffer b_small;
    ASSERT_TRUE(engine::make_deterministic_matrix(19, 35, a_small, 2).ok());
    ASSERT_TRUE(engine::make_deterministic_matrix(35, 29, b_small, 9).ok());
    engine::MatrixBuffer cpu_small;
    engine::MatrixBuffer opt_small;
    ASSERT_TRUE(engine::multiply_matrices(a_small, b_small, cpu_small, engine::Backend::Cpu).ok());
    ASSERT_TRUE(
        engine::multiply_matrices(a_small, b_small, opt_small, engine::Backend::CudaMatmulOpt, ctx)
            .ok());
    assert_matrix_near(opt_small, cpu_small, 1e-3f);
    EXPECT_EQ(ctx.device_alloc_count(), allocs_peak);
    EXPECT_EQ(ctx.pinned_alloc_count(), pin_peak);

    ASSERT_TRUE(ctx.reset().ok());
    EXPECT_FALSE(ctx.is_initialized());
    ASSERT_TRUE(
        engine::multiply_matrices(a_small, b_small, opt_small, engine::Backend::CudaMatmulOpt, ctx)
            .ok());
    EXPECT_TRUE(ctx.is_initialized());
    assert_matrix_near(opt_small, cpu_small, 1e-3f);

    for (const auto backend : {engine::Backend::CudaBaseline, engine::Backend::CudaMatmulOpt}) {
        engine::MatrixBenchmarkConfig bcfg;
        bcfg.backend = backend;
        bcfg.warmup_iterations = 2;
        bcfg.measured_iterations = 5;

        engine::MatrixBenchmarkResult bres;
        ASSERT_TRUE(engine::run_matrix_benchmark(a128, b128, bcfg, bres).ok());
        EXPECT_GT(bres.h2d_stats.median_ms, 0.0);
        EXPECT_GT(bres.kernel_stats.median_ms, 0.0);
        EXPECT_GT(bres.d2h_stats.median_ms, 0.0);
        EXPECT_GT(bres.total_stats.median_ms, 0.0);
        EXPECT_GE(bres.end_to_end_stats.median_ms, bres.kernel_stats.median_ms);
    }
}

}  // namespace
