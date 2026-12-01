#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "engine/benchmark.hpp"
#include "engine/processor.hpp"
#include "engine/types.hpp"

namespace {

TEST(BenchmarkStatsTest, ComputesStatsForOddSampleCount) {
    const std::vector<double> samples = {50.0, 10.0, 40.0, 20.0, 30.0};
    engine::TimingStats stats;
    const engine::Status status = engine::compute_timing_stats(samples, stats);

    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_DOUBLE_EQ(stats.min_ms, 10.0);
    EXPECT_DOUBLE_EQ(stats.max_ms, 50.0);
    EXPECT_DOUBLE_EQ(stats.avg_ms, 30.0);
    EXPECT_DOUBLE_EQ(stats.median_ms, 30.0);
    // Sample stddev of {10, 20, 30, 40, 50} is sqrt((400+100+0+100+400)/4) = sqrt(250)
    EXPECT_NEAR(stats.stddev_ms, std::sqrt(250.0), 1e-9);
}

TEST(BenchmarkStatsTest, ComputesMedianCorrectlyForEvenSampleCount) {
    const std::vector<double> samples = {40.0, 10.0, 20.0, 30.0};
    engine::TimingStats stats;
    const engine::Status status = engine::compute_timing_stats(samples, stats);

    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_DOUBLE_EQ(stats.min_ms, 10.0);
    EXPECT_DOUBLE_EQ(stats.max_ms, 40.0);
    EXPECT_DOUBLE_EQ(stats.avg_ms, 25.0);
    EXPECT_DOUBLE_EQ(stats.median_ms, 25.0);
    // Sample stddev of {10, 20, 30, 40} is sqrt((225+25+25+225)/3) = sqrt(500/3)
    EXPECT_NEAR(stats.stddev_ms, std::sqrt(500.0 / 3.0), 1e-9);
}

TEST(BenchmarkStatsTest, HandlesSingleSampleWithoutDivisionByZero) {
    const std::vector<double> samples = {12.5};
    engine::TimingStats stats;
    const engine::Status status = engine::compute_timing_stats(samples, stats);

    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_DOUBLE_EQ(stats.min_ms, 12.5);
    EXPECT_DOUBLE_EQ(stats.max_ms, 12.5);
    EXPECT_DOUBLE_EQ(stats.avg_ms, 12.5);
    EXPECT_DOUBLE_EQ(stats.median_ms, 12.5);
    EXPECT_DOUBLE_EQ(stats.stddev_ms, 0.0);
}

TEST(BenchmarkStatsTest, RejectsEmptySampleVector) {
    const std::vector<double> empty;
    engine::TimingStats stats;
    const engine::Status status = engine::compute_timing_stats(empty, stats);
    EXPECT_EQ(status.code, engine::StatusCode::InvalidArgument);
}

TEST(BenchmarkExecutionTest, ExcludesWarmupIterationsAndCountsMeasuredIterations) {
    int call_index = 0;
    std::vector<double> e2e_samples;
    std::vector<engine::GpuTimings> gpu_samples;

    const int warmup = 2;
    const int measured = 4;

    const engine::Status status = engine::run_benchmark_iterations(
        warmup,
        measured,
        [&](engine::GpuTimings& timings) -> engine::Status {
            ++call_index;
            if (call_index <= warmup) {
                // Deliberately slow warm-up iterations to verify exclusion.
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
                timings.kernel_ms = 999.0f;
            } else {
                timings.h2d_ms = 1.0f * static_cast<float>(call_index);
                timings.kernel_ms = 2.0f * static_cast<float>(call_index);
                timings.d2h_ms = 0.5f * static_cast<float>(call_index);
                timings.total_ms = 4.0f * static_cast<float>(call_index);
            }
            return engine::Status::Ok();
        },
        e2e_samples,
        gpu_samples);

    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(call_index, warmup + measured);
    ASSERT_EQ(e2e_samples.size(), static_cast<std::size_t>(measured));
    ASSERT_EQ(gpu_samples.size(), static_cast<std::size_t>(measured));

    for (std::size_t i = 0; i < e2e_samples.size(); ++i) {
        EXPECT_LT(e2e_samples[i], 10.0);
        EXPECT_FLOAT_EQ(gpu_samples[i].kernel_ms, 2.0f * static_cast<float>(warmup + 1 + i));
    }
}

TEST(BenchmarkExecutionTest, RejectsInvalidBenchmarkConfigs) {
    engine::ImageBuffer valid_input;
    ASSERT_TRUE(engine::make_deterministic_image(16, 16, 3, valid_input).ok());

    engine::BenchmarkResult result;

    engine::BenchmarkConfig bad_warmup;
    bad_warmup.warmup_iterations = -1;
    bad_warmup.measured_iterations = 5;
    EXPECT_EQ(engine::run_benchmark(valid_input, bad_warmup, result).code,
              engine::StatusCode::InvalidArgument);

    engine::BenchmarkConfig zero_measured;
    zero_measured.warmup_iterations = 1;
    zero_measured.measured_iterations = 0;
    EXPECT_EQ(engine::run_benchmark(valid_input, zero_measured, result).code,
              engine::StatusCode::InvalidArgument);

    engine::ImageBuffer invalid_input;
    engine::BenchmarkConfig valid_cfg;
    EXPECT_EQ(engine::run_benchmark(invalid_input, valid_cfg, result).code,
              engine::StatusCode::InvalidArgument);

#if !ENGINE_HAS_CUDA
    engine::BenchmarkConfig cuda_cfg;
    cuda_cfg.backend = engine::Backend::CudaBaseline;
    EXPECT_EQ(engine::run_benchmark(valid_input, cuda_cfg, result).code,
              engine::StatusCode::BackendUnavailable);
#endif
}

TEST(BenchmarkCsvTest, FormatsHeaderRowAndWritesValidCsvFile) {
    engine::BenchmarkResult r;
    r.op = engine::Operation::Grayscale;
    r.backend = engine::Backend::CudaBaseline;
    r.width = 640;
    r.height = 480;
    r.channels = 3;
    r.warmup_iterations = 3;
    r.measured_iterations = 10;
    r.end_to_end_stats = {0.8, 1.2, 1.0, 0.95, 0.12};
    r.h2d_stats = {0.2, 0.3, 0.25, 0.24, 0.02};
    r.kernel_stats = {0.1, 0.15, 0.12, 0.11, 0.01};
    r.d2h_stats = {0.12, 0.18, 0.15, 0.14, 0.01};
    r.total_stats = {0.6, 0.9, 0.75, 0.72, 0.08};

    const std::string header = engine::format_benchmark_csv_header();
    EXPECT_EQ(header,
              "operation,backend,width,height,channels,warmup_iterations,"
              "measured_iterations,min_ms,max_ms,avg_ms,median_ms,stddev_ms,"
              "h2d_ms,kernel_ms,d2h_ms,total_ms");

    const std::string row = engine::format_benchmark_csv_row(r);
    std::stringstream ss(row);
    std::string cell;
    std::vector<std::string> cells;
    while (std::getline(ss, cell, ',')) {
        cells.push_back(cell);
    }
    ASSERT_EQ(cells.size(), 16u);
    EXPECT_EQ(cells[0], "grayscale");
    EXPECT_EQ(cells[1], "cuda-baseline");
    EXPECT_EQ(cells[2], "640");
    EXPECT_EQ(cells[3], "480");
    EXPECT_EQ(cells[4], "3");
    EXPECT_EQ(cells[5], "3");
    EXPECT_EQ(cells[6], "10");

    const std::filesystem::path tmp_csv =
        std::filesystem::temp_directory_path() / "test_imgproc_benchmark.csv";
    std::filesystem::remove(tmp_csv);

    ASSERT_TRUE(engine::write_benchmarks_csv(tmp_csv.string(), {r}).ok());
    std::ifstream in(tmp_csv);
    ASSERT_TRUE(in.is_open());
    std::string line1;
    std::string line2;
    ASSERT_TRUE(std::getline(in, line1));
    ASSERT_TRUE(std::getline(in, line2));
    EXPECT_EQ(line1, header);
    EXPECT_EQ(line2, row);
    EXPECT_FALSE(std::getline(in, line2));
    in.close();
    std::filesystem::remove(tmp_csv);

    EXPECT_EQ(engine::write_benchmarks_csv("", {r}).code,
              engine::StatusCode::InvalidArgument);
}

TEST(BenchmarkIntegrationTest, RunsCpuGrayscaleBenchmarkEndToEnd) {
    engine::ImageBuffer img1;
    engine::ImageBuffer img2;
    ASSERT_TRUE(engine::make_deterministic_image(64, 48, 3, img1).ok());
    ASSERT_TRUE(engine::make_deterministic_image(64, 48, 3, img2).ok());
    EXPECT_EQ(img1.data, img2.data);

    engine::BenchmarkConfig cfg;
    cfg.op = engine::Operation::Grayscale;
    cfg.backend = engine::Backend::Cpu;
    cfg.warmup_iterations = 2;
    cfg.measured_iterations = 5;

    engine::BenchmarkResult res;
    ASSERT_TRUE(engine::run_benchmark(img1, cfg, res).ok());
    EXPECT_EQ(res.width, 64);
    EXPECT_EQ(res.height, 48);
    EXPECT_EQ(res.channels, 3);
    EXPECT_EQ(res.warmup_iterations, 2);
    EXPECT_EQ(res.measured_iterations, 5);
    EXPECT_GT(res.end_to_end_stats.min_ms, 0.0);
    EXPECT_GE(res.end_to_end_stats.max_ms, res.end_to_end_stats.min_ms);
    EXPECT_DOUBLE_EQ(res.h2d_stats.median_ms, 0.0);
    EXPECT_DOUBLE_EQ(res.kernel_stats.median_ms, 0.0);
    EXPECT_DOUBLE_EQ(res.d2h_stats.median_ms, 0.0);
}

TEST(BenchmarkIntegrationTest, RunsCudaBaselineBenchmarkWhenAvailable) {
    if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
        GTEST_SKIP() << "CUDA backend unavailable; skipping GPU benchmark test.";
    }

    engine::ImageBuffer img;
    ASSERT_TRUE(engine::make_deterministic_image(320, 240, 3, img).ok());

    engine::BenchmarkConfig cfg;
    cfg.op = engine::Operation::Grayscale;
    cfg.backend = engine::Backend::CudaBaseline;
    cfg.warmup_iterations = 2;
    cfg.measured_iterations = 5;

    engine::BenchmarkResult res;
    ASSERT_TRUE(engine::run_benchmark(img, cfg, res).ok());
    EXPECT_GT(res.h2d_stats.median_ms, 0.0);
    EXPECT_GT(res.kernel_stats.median_ms, 0.0);
    EXPECT_GT(res.d2h_stats.median_ms, 0.0);
    EXPECT_GT(res.total_stats.median_ms, 0.0);
    EXPECT_GE(res.end_to_end_stats.median_ms, res.kernel_stats.median_ms);
}

TEST(BenchmarkIntegrationTest, RunsCudaOptimizedBenchmarkWhenAvailable) {
    if (!engine::is_backend_available(engine::Backend::CudaOptimized)) {
        GTEST_SKIP() << "CUDA backend unavailable; skipping cuda-opt benchmark test.";
    }

    engine::ImageBuffer img;
    ASSERT_TRUE(engine::make_deterministic_image(320, 240, 3, img).ok());

    engine::BenchmarkConfig cfg;
    cfg.op = engine::Operation::Sobel;
    cfg.backend = engine::Backend::CudaOptimized;
    cfg.warmup_iterations = 2;
    cfg.measured_iterations = 5;
    cfg.enable_pinned_memory = true;

    engine::BenchmarkResult res;
    ASSERT_TRUE(engine::run_benchmark(img, cfg, res).ok());
    EXPECT_GT(res.h2d_stats.median_ms, 0.0);
    EXPECT_GT(res.kernel_stats.median_ms, 0.0);
    EXPECT_GT(res.d2h_stats.median_ms, 0.0);
    EXPECT_GT(res.total_stats.median_ms, 0.0);
    EXPECT_GE(res.end_to_end_stats.median_ms, res.kernel_stats.median_ms);
}

void assert_two_pass_gaussian_benchmark(engine::Backend backend,
                                        engine::GaussianTileConfig tile) {
    if (!engine::is_backend_available(backend)) {
        GTEST_SKIP() << "CUDA backend unavailable; skipping two-pass benchmark test.";
    }

    engine::ImageBuffer img;
    ASSERT_TRUE(engine::make_deterministic_image(320, 240, 3, img).ok());

    engine::BenchmarkConfig cfg;
    cfg.op = engine::Operation::GaussianBlur;
    cfg.backend = backend;
    cfg.warmup_iterations = 2;
    cfg.measured_iterations = 5;
    cfg.filter_config.gaussian_kernel_size = 5;
    cfg.filter_config.gaussian_sigma = 1.0f;
    cfg.filter_config.gaussian_tile = tile;

    engine::BenchmarkResult res;
    ASSERT_TRUE(engine::run_benchmark(img, cfg, res).ok());
    EXPECT_GT(res.h2d_stats.median_ms, 0.0);
    EXPECT_GT(res.kernel_horizontal_stats.median_ms, 0.0);
    EXPECT_GT(res.kernel_vertical_stats.median_ms, 0.0);
    EXPECT_NEAR(res.kernel_stats.median_ms,
                res.kernel_horizontal_stats.median_ms + res.kernel_vertical_stats.median_ms,
                0.05);
    EXPECT_GT(res.d2h_stats.median_ms, 0.0);
    EXPECT_GT(res.total_stats.median_ms, 0.0);
    EXPECT_GE(res.end_to_end_stats.median_ms, res.kernel_stats.median_ms);
}

TEST(BenchmarkIntegrationTest, RunsCudaSeparableBenchmarkWhenAvailable) {
    assert_two_pass_gaussian_benchmark(engine::Backend::CudaSeparable,
                                       engine::GaussianTileConfig::Auto);
}

TEST(BenchmarkIntegrationTest, RunsCudaSharedBenchmarkWhenAvailable) {
    for (const auto tile : {engine::GaussianTileConfig::Auto,
                            engine::GaussianTileConfig::Tile16x16,
                            engine::GaussianTileConfig::Tile32x8,
                            engine::GaussianTileConfig::Tile32x16}) {
        assert_two_pass_gaussian_benchmark(engine::Backend::CudaShared, tile);
    }
}

TEST(BenchmarkIntegrationTest, RunsCudaSobelSharedBenchmarkWhenAvailable) {
    if (!engine::is_backend_available(engine::Backend::CudaSobelShared)) {
        GTEST_SKIP() << "CUDA backend unavailable; skipping cuda-sobel-shared benchmark test.";
    }

    engine::ImageBuffer img;
    ASSERT_TRUE(engine::make_deterministic_image(320, 240, 3, img).ok());

    for (const auto tile : {engine::TileConfig::Auto,
                            engine::TileConfig::Tile16x16,
                            engine::TileConfig::Tile32x8,
                            engine::TileConfig::Tile32x16}) {
        engine::BenchmarkConfig cfg;
        cfg.op = engine::Operation::Sobel;
        cfg.backend = engine::Backend::CudaSobelShared;
        cfg.warmup_iterations = 2;
        cfg.measured_iterations = 5;
        cfg.filter_config.sobel_tile = tile;

        engine::BenchmarkResult res;
        ASSERT_TRUE(engine::run_benchmark(img, cfg, res).ok());
        EXPECT_GT(res.h2d_stats.median_ms, 0.0);
        EXPECT_GT(res.kernel_stats.median_ms, 0.0);
        EXPECT_GT(res.d2h_stats.median_ms, 0.0);
        EXPECT_GT(res.total_stats.median_ms, 0.0);
        EXPECT_GE(res.end_to_end_stats.median_ms, res.kernel_stats.median_ms);
    }
}

TEST(BenchmarkIntegrationTest, RunsCudaSharpOptBenchmarkWhenAvailable) {
    if (!engine::is_backend_available(engine::Backend::CudaSharpOpt)) {
        GTEST_SKIP() << "CUDA backend unavailable; skipping cuda-sharp-opt benchmark test.";
    }

    engine::ImageBuffer img;
    ASSERT_TRUE(engine::make_deterministic_image(320, 240, 3, img).ok());

    for (const auto tile : {engine::TileConfig::Auto,
                            engine::TileConfig::Tile16x16,
                            engine::TileConfig::Tile32x8,
                            engine::TileConfig::Tile32x16}) {
        engine::BenchmarkConfig cfg;
        cfg.op = engine::Operation::Sharpen;
        cfg.backend = engine::Backend::CudaSharpOpt;
        cfg.warmup_iterations = 2;
        cfg.measured_iterations = 5;
        cfg.filter_config.gaussian_kernel_size = 5;
        cfg.filter_config.gaussian_sigma = 1.0f;
        cfg.filter_config.sharpen_strength = 1.25f;
        cfg.filter_config.sharpen_tile = tile;

        engine::BenchmarkResult res;
        ASSERT_TRUE(engine::run_benchmark(img, cfg, res).ok());
        EXPECT_GT(res.h2d_stats.median_ms, 0.0);
        EXPECT_GT(res.kernel_horizontal_stats.median_ms, 0.0);
        EXPECT_GT(res.kernel_vertical_stats.median_ms, 0.0);
        EXPECT_NEAR(res.kernel_stats.median_ms,
                    res.kernel_horizontal_stats.median_ms + res.kernel_vertical_stats.median_ms,
                    0.05);
        EXPECT_GT(res.d2h_stats.median_ms, 0.0);
        EXPECT_GT(res.total_stats.median_ms, 0.0);
        EXPECT_GE(res.end_to_end_stats.median_ms, res.kernel_stats.median_ms);
    }
}

TEST(BenchmarkIntegrationTest, RunsCpuPipelineBenchmark) {
    engine::ImageBuffer img;
    ASSERT_TRUE(engine::make_deterministic_image(160, 120, 3, img).ok());

    engine::BenchmarkConfig cfg;
    cfg.op = engine::Operation::GrayscaleBrightnessContrast;
    cfg.backend = engine::Backend::Cpu;
    cfg.warmup_iterations = 1;
    cfg.measured_iterations = 3;
    cfg.filter_config.contrast_alpha = 1.25f;
    cfg.filter_config.brightness_beta = 15.0f;

    engine::BenchmarkResult res;
    ASSERT_TRUE(engine::run_benchmark(img, cfg, res).ok());
    EXPECT_GT(res.end_to_end_stats.median_ms, 0.0);
    EXPECT_GT(res.total_stats.median_ms, 0.0);
}

TEST(BenchmarkIntegrationTest, RunsCudaPipelineBenchmarkWhenAvailable) {
    if (!engine::is_backend_available(engine::Backend::CudaPipeline)) {
        GTEST_SKIP() << "CUDA backend unavailable; skipping cuda-pipeline benchmark test.";
    }

    engine::ImageBuffer img;
    ASSERT_TRUE(engine::make_deterministic_image(320, 240, 3, img).ok());

    for (const auto backend : {engine::Backend::CudaOptimized, engine::Backend::CudaPipeline}) {
        engine::BenchmarkConfig cfg;
        cfg.op = engine::Operation::GrayscaleBrightnessContrast;
        cfg.backend = backend;
        cfg.warmup_iterations = 2;
        cfg.measured_iterations = 5;
        cfg.filter_config.contrast_alpha = 1.25f;
        cfg.filter_config.brightness_beta = 15.0f;

        engine::BenchmarkResult res;
        ASSERT_TRUE(engine::run_benchmark(img, cfg, res).ok());
        EXPECT_GT(res.h2d_stats.median_ms, 0.0);
        EXPECT_GT(res.kernel_stats.median_ms, 0.0);
        EXPECT_GT(res.d2h_stats.median_ms, 0.0);
        EXPECT_GT(res.total_stats.median_ms, 0.0);
        EXPECT_GE(res.end_to_end_stats.median_ms, res.kernel_stats.median_ms);
    }
}

}  // namespace
