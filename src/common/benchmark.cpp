#include "engine/benchmark.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <utility>

#include "engine/execution_context.hpp"
#include "engine/processor.hpp"

namespace engine {

namespace {

TimingStats stats_from_sorted(std::vector<double> values) {
    std::sort(values.begin(), values.end());

    const std::size_t n = values.size();
    TimingStats stats;
    stats.min_ms = values.front();
    stats.max_ms = values.back();

    const double sum = std::accumulate(values.begin(), values.end(), 0.0);
    stats.avg_ms = sum / static_cast<double>(n);

    if (n % 2 == 1) {
        stats.median_ms = values[n / 2];
    } else {
        stats.median_ms = 0.5 * (values[n / 2 - 1] + values[n / 2]);
    }

    if (n > 1) {
        double sq_diff_sum = 0.0;
        for (double v : values) {
            const double diff = v - stats.avg_ms;
            sq_diff_sum += diff * diff;
        }
        stats.stddev_ms = std::sqrt(sq_diff_sum / static_cast<double>(n - 1));
    } else {
        stats.stddev_ms = 0.0;
    }

    return stats;
}

}  // namespace

Status compute_timing_stats(const std::vector<double>& samples, TimingStats& out_stats) {
    if (samples.empty()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Cannot compute timing statistics from an empty sample list.");
    }
    out_stats = stats_from_sorted(samples);
    return Status::Ok();
}

Status make_deterministic_image(int width, int height, int channels, ImageBuffer& out_image) {
    Status status = ImageBuffer::create(width, height, channels, out_image);
    if (!status.ok()) {
        return status;
    }

    const auto w = static_cast<std::size_t>(width);
    const auto c = static_cast<std::size_t>(channels);
    for (int y = 0; y < height; ++y) {
        const auto row_offset = static_cast<std::size_t>(y) * w;
        for (int x = 0; x < width; ++x) {
            const std::size_t base = (row_offset + static_cast<std::size_t>(x)) * c;
            for (int ch = 0; ch < channels; ++ch) {
                const std::uint32_t value = static_cast<std::uint32_t>(
                    (x * (7 + ch * 6) + y * (3 + ch * 4) + ch * 53) % 256);
                out_image.data[base + static_cast<std::size_t>(ch)] =
                    static_cast<std::uint8_t>(value);
            }
        }
    }

    return Status::Ok();
}

Status run_benchmark_iterations(int warmup_iterations,
                                int measured_iterations,
                                const std::function<Status(GpuTimings&)>& step_fn,
                                std::vector<double>& out_end_to_end_ms,
                                std::vector<GpuTimings>& out_gpu_timings) {
    if (warmup_iterations < 0) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Warmup iteration count must be non-negative.");
    }
    if (measured_iterations <= 0) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Measured iteration count must be greater than zero.");
    }
    if (!step_fn) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Benchmark step callback must not be empty.");
    }

    out_end_to_end_ms.clear();
    out_gpu_timings.clear();
    out_end_to_end_ms.reserve(static_cast<std::size_t>(measured_iterations));
    out_gpu_timings.reserve(static_cast<std::size_t>(measured_iterations));

    for (int i = 0; i < warmup_iterations; ++i) {
        GpuTimings ignored{};
        const Status status = step_fn(ignored);
        if (!status.ok()) {
            return status;
        }
    }

    for (int i = 0; i < measured_iterations; ++i) {
        GpuTimings gpu_timings{};
        const auto start = std::chrono::steady_clock::now();
        const Status status = step_fn(gpu_timings);
        const auto end = std::chrono::steady_clock::now();
        if (!status.ok()) {
            return status;
        }

        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(end - start).count();
        out_end_to_end_ms.push_back(elapsed_ms);
        out_gpu_timings.push_back(gpu_timings);
    }

    return Status::Ok();
}

Status run_benchmark(const ImageBuffer& input,
                     const BenchmarkConfig& config,
                     BenchmarkResult& out_result) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }
    if (config.warmup_iterations < 0) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Warmup iteration count must be non-negative.");
    }
    if (config.measured_iterations <= 0) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Measured iteration count must be greater than zero.");
    }
    if (!is_backend_available(config.backend)) {
        return Status::Error(StatusCode::BackendUnavailable,
                             "Requested backend '" + to_string(config.backend) +
                                 "' is unavailable in this environment.");
    }

    ImageBuffer scratch_output;
    std::vector<double> e2e_samples;
    std::vector<GpuTimings> gpu_samples;

    // One caller-owned ExecutionContext is reused across warmup + measured calls so
    // cuda-opt absorbs allocation/stream setup during warmup and measures steady-state.
    ExecutionContextOptions ctx_options;
    ctx_options.enable_pinned_memory = config.enable_pinned_memory;
    ExecutionContext context(ctx_options);

    Status status = run_benchmark_iterations(
        config.warmup_iterations,
        config.measured_iterations,
        [&](GpuTimings& timings) -> Status {
            return process_image(input,
                                 scratch_output,
                                 config.op,
                                 config.backend,
                                 config.filter_config,
                                 context,
                                 &timings);
        },
        e2e_samples,
        gpu_samples);
    if (!status.ok()) {
        return status;
    }

    const std::size_t n = e2e_samples.size();
    std::vector<double> total_samples(n);
    std::vector<double> h2d_samples(n);
    std::vector<double> kernel_samples(n);
    std::vector<double> horiz_samples(n);
    std::vector<double> vert_samples(n);
    std::vector<double> d2h_samples(n);

    const bool is_cpu = (config.backend == Backend::Cpu);
    for (std::size_t i = 0; i < n; ++i) {
        total_samples[i] = is_cpu ? e2e_samples[i] : static_cast<double>(gpu_samples[i].total_ms);
        h2d_samples[i] = is_cpu ? 0.0 : static_cast<double>(gpu_samples[i].h2d_ms);
        kernel_samples[i] = is_cpu ? 0.0 : static_cast<double>(gpu_samples[i].kernel_ms);
        horiz_samples[i] =
            is_cpu ? 0.0 : static_cast<double>(gpu_samples[i].kernel_horizontal_ms);
        vert_samples[i] = is_cpu ? 0.0 : static_cast<double>(gpu_samples[i].kernel_vertical_ms);
        d2h_samples[i] = is_cpu ? 0.0 : static_cast<double>(gpu_samples[i].d2h_ms);
    }

    BenchmarkResult result;
    result.op = config.op;
    result.backend = config.backend;
    result.width = input.width;
    result.height = input.height;
    result.channels = input.channels;
    result.warmup_iterations = config.warmup_iterations;
    result.measured_iterations = config.measured_iterations;

    status = compute_timing_stats(e2e_samples, result.end_to_end_stats);
    if (!status.ok()) {
        return status;
    }
    status = compute_timing_stats(total_samples, result.total_stats);
    if (!status.ok()) {
        return status;
    }
    status = compute_timing_stats(h2d_samples, result.h2d_stats);
    if (!status.ok()) {
        return status;
    }
    status = compute_timing_stats(kernel_samples, result.kernel_stats);
    if (!status.ok()) {
        return status;
    }
    status = compute_timing_stats(horiz_samples, result.kernel_horizontal_stats);
    if (!status.ok()) {
        return status;
    }
    status = compute_timing_stats(vert_samples, result.kernel_vertical_stats);
    if (!status.ok()) {
        return status;
    }
    status = compute_timing_stats(d2h_samples, result.d2h_stats);
    if (!status.ok()) {
        return status;
    }

    out_result = std::move(result);
    return Status::Ok();
}

std::string format_benchmark_csv_header() {
    return "operation,backend,width,height,channels,warmup_iterations,"
           "measured_iterations,min_ms,max_ms,avg_ms,median_ms,stddev_ms,"
           "h2d_ms,kernel_ms,d2h_ms,total_ms";
}

std::string format_benchmark_csv_row(const BenchmarkResult& result) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6)
        << to_string(result.op) << ","
        << to_string(result.backend) << ","
        << result.width << ","
        << result.height << ","
        << result.channels << ","
        << result.warmup_iterations << ","
        << result.measured_iterations << ","
        << result.end_to_end_stats.min_ms << ","
        << result.end_to_end_stats.max_ms << ","
        << result.end_to_end_stats.avg_ms << ","
        << result.end_to_end_stats.median_ms << ","
        << result.end_to_end_stats.stddev_ms << ","
        << result.h2d_stats.median_ms << ","
        << result.kernel_stats.median_ms << ","
        << result.d2h_stats.median_ms << ","
        << result.total_stats.median_ms;
    return oss.str();
}

Status write_benchmarks_csv(const std::string& path,
                            const std::vector<BenchmarkResult>& results) {
    if (path.empty()) {
        return Status::Error(StatusCode::InvalidArgument, "CSV output path is empty.");
    }

    std::ofstream file(path, std::ios::out | std::ios::trunc);
    if (!file.is_open()) {
        return Status::Error(StatusCode::IoError,
                             "Failed to open CSV file for writing: " + path);
    }

    file << format_benchmark_csv_header() << "\n";
    for (const auto& r : results) {
        file << format_benchmark_csv_row(r) << "\n";
    }

    if (!file.good()) {
        return Status::Error(StatusCode::IoError,
                             "Failed while writing benchmark CSV data to: " + path);
    }

    return Status::Ok();
}

}  // namespace engine
