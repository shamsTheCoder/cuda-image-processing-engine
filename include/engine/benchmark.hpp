#pragma once

#include <functional>
#include <string>
#include <vector>

#include "engine/types.hpp"

namespace engine {

struct TimingStats {
    double min_ms = 0.0;
    double max_ms = 0.0;
    double avg_ms = 0.0;
    double median_ms = 0.0;
    // Sample standard deviation (denominator N - 1 for N > 1, 0.0 for N == 1).
    double stddev_ms = 0.0;
};

struct BenchmarkConfig {
    Operation op = Operation::Grayscale;
    Backend backend = Backend::Cpu;
    int warmup_iterations = 3;
    int measured_iterations = 10;
    FilterConfig filter_config{};
    bool enable_pinned_memory = true;
};

struct BenchmarkResult {
    Operation op = Operation::Grayscale;
    Backend backend = Backend::Cpu;
    int width = 0;
    int height = 0;
    int channels = 0;
    int warmup_iterations = 0;
    int measured_iterations = 0;

    // Host wall-clock timing around engine::process_image().
    TimingStats end_to_end_stats{};

    // Device-side total timing (cudaMalloc + H2D + kernel + D2H + cudaFree) for CUDA,
    // or host wall-clock timing for CPU.
    TimingStats total_stats{};

    // Detailed CUDA event timings (all zero for CPU backend).
    TimingStats h2d_stats{};
    TimingStats kernel_stats{};
    TimingStats kernel_horizontal_stats{};
    TimingStats kernel_vertical_stats{};
    TimingStats d2h_stats{};
};

// Computes summary statistics over a non-empty list of timing samples in milliseconds.
Status compute_timing_stats(const std::vector<double>& samples, TimingStats& out_stats);

// Creates a deterministic test image so CPU and CUDA benchmarks process identical pixels.
Status make_deterministic_image(int width, int height, int channels, ImageBuffer& out_image);

// Executes warmup + measured iterations of an arbitrary step callback, excluding warmup
// timings from the output vectors. Exposed for deterministic unit testing.
Status run_benchmark_iterations(int warmup_iterations,
                                int measured_iterations,
                                const std::function<Status(GpuTimings&)>& step_fn,
                                std::vector<double>& out_end_to_end_ms,
                                std::vector<GpuTimings>& out_gpu_timings);

// Benchmarks a backend operation repeatedly on a single fixed input image.
Status run_benchmark(const ImageBuffer& input,
                     const BenchmarkConfig& config,
                     BenchmarkResult& out_result);

// Formats CSV header and single result row for benchmark export.
std::string format_benchmark_csv_header();
std::string format_benchmark_csv_row(const BenchmarkResult& result);

// Writes benchmark results to a CSV file (overwriting any previous file at path).
Status write_benchmarks_csv(const std::string& path,
                            const std::vector<BenchmarkResult>& results);

}  // namespace engine
