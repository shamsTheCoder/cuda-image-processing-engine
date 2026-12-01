#include "engine/histogram.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "common/cuda_ops_internal.hpp"
#include "engine/cpu_ops.hpp"
#include "engine/processor.hpp"

namespace engine {

namespace {

// Deterministic SplitMix64 mixer to generate balanced, repeatable byte values
// across all 256 histogram bins without stateful RNG side effects.
std::uint8_t mix_index_to_byte(std::size_t idx) noexcept {
    std::uint64_t x = static_cast<std::uint64_t>(idx) + 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x ^= (x >> 31);
    return static_cast<std::uint8_t>((x >> 24) & 0xFFu);
}

}  // namespace

std::string to_string(HistogramDistribution dist) {
    switch (dist) {
        case HistogramDistribution::Uniform:
            return "uniform";
        case HistogramDistribution::Skewed:
            return "skewed";
        case HistogramDistribution::Constant:
            return "constant";
    }
    return "unknown";
}

std::optional<HistogramDistribution> parse_histogram_distribution(const std::string& text) {
    if (text == "uniform" || text == "random") {
        return HistogramDistribution::Uniform;
    }
    if (text == "skewed" || text == "skew") {
        return HistogramDistribution::Skewed;
    }
    if (text == "constant" || text == "const") {
        return HistogramDistribution::Constant;
    }
    return std::nullopt;
}

Status compute_histogram(const std::uint8_t* data,
                         std::size_t count,
                         std::vector<std::uint64_t>& out_bins,
                         Backend backend,
                         GpuTimings* out_timings) {
    ExecutionContext local_context;
    return compute_histogram(data, count, out_bins, backend, local_context, out_timings);
}

Status compute_histogram(const std::vector<std::uint8_t>& input,
                         std::vector<std::uint64_t>& out_bins,
                         Backend backend,
                         GpuTimings* out_timings) {
    return compute_histogram(input.data(), input.size(), out_bins, backend, out_timings);
}

Status compute_histogram(const std::vector<std::uint8_t>& input,
                         std::vector<std::uint64_t>& out_bins,
                         Backend backend,
                         ExecutionContext& context,
                         GpuTimings* out_timings) {
    return compute_histogram(
        input.data(), input.size(), out_bins, backend, context, out_timings);
}

Status compute_histogram(const std::uint8_t* data,
                         std::size_t count,
                         std::vector<std::uint64_t>& out_bins,
                         Backend backend,
                         ExecutionContext& context,
                         GpuTimings* out_timings) {
    if (count > 0 && data == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input array pointer must not be null when count > 0.");
    }

    if (out_timings != nullptr) {
        *out_timings = GpuTimings{};
    }

    if (backend != Backend::Cpu) {
        std::vector<DeviceInfo> devices;
        const Status cuda_status = query_cuda_devices(devices);
        if (!cuda_status.ok()) {
            return cuda_status;
        }
        if (devices.empty()) {
            return Status::Error(StatusCode::BackendUnavailable,
                                 "No CUDA-capable GPU devices were detected.");
        }
    }

    if (backend == Backend::Cpu) {
        return cpu::histogram(data, count, out_bins);
    }
    if (backend == Backend::CudaHistogramBaseline) {
        return detail::histogram_cuda_baseline_impl(data, count, out_bins, out_timings);
    }
    if (backend == Backend::CudaHistogramOpt) {
        return detail::histogram_cuda_opt_impl(
            data, count, out_bins, context, out_timings);
    }
    if (backend == Backend::CudaHistogramAdvanced) {
        return detail::histogram_cuda_advanced_impl(
            data, count, out_bins, context, out_timings);
    }

    return Status::Error(
        StatusCode::NotImplemented,
        "256-bin histogram supports only 'cpu', 'cuda-histogram-baseline', "
        "'cuda-histogram-opt', and 'cuda-histogram-advanced' backends (requested '" +
            to_string(backend) + "').");
}

Status make_deterministic_histogram_input(std::size_t count,
                                          std::vector<std::uint8_t>& out_data,
                                          HistogramDistribution distribution) {
    out_data.resize(count);
    if (distribution == HistogramDistribution::Constant) {
        std::fill(out_data.begin(), out_data.end(), static_cast<std::uint8_t>(128u));
        return Status::Ok();
    }

    if (distribution == HistogramDistribution::Skewed) {
        // Concentrate ~96.875% of samples in bin 42 to maximize atomic contention
        // while still populating remaining bins deterministically.
        for (std::size_t i = 0; i < count; ++i) {
            if ((i & 31u) != 0u) {
                out_data[i] = static_cast<std::uint8_t>(42u);
            } else {
                out_data[i] = mix_index_to_byte(i >> 5);
            }
        }
        return Status::Ok();
    }

    for (std::size_t i = 0; i < count; ++i) {
        out_data[i] = mix_index_to_byte(i);
    }
    return Status::Ok();
}

Status run_histogram_benchmark(const std::vector<std::uint8_t>& input,
                               const HistogramBenchmarkConfig& config,
                               HistogramBenchmarkResult& out_result) {
    if (input.empty()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input array must not be empty for histogram benchmarking.");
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
    if (config.backend != Backend::Cpu &&
        config.backend != Backend::CudaHistogramBaseline &&
        config.backend != Backend::CudaHistogramOpt &&
        config.backend != Backend::CudaHistogramAdvanced) {
        return Status::Error(
            StatusCode::NotImplemented,
            "Histogram benchmarking supports only 'cpu', 'cuda-histogram-baseline', "
            "'cuda-histogram-opt', and 'cuda-histogram-advanced'.");
    }

    ExecutionContextOptions ctx_options;
    ctx_options.enable_pinned_memory = config.enable_pinned_memory;
    ExecutionContext context(ctx_options);

    std::vector<std::uint64_t> scratch_bins;
    std::vector<double> e2e_samples;
    std::vector<GpuTimings> gpu_samples;

    Status status = run_benchmark_iterations(
        config.warmup_iterations,
        config.measured_iterations,
        [&](GpuTimings& timings) -> Status {
            return compute_histogram(
                input, scratch_bins, config.backend, context, &timings);
        },
        e2e_samples,
        gpu_samples);
    if (!status.ok()) {
        return status;
    }

    const std::size_t n_samples = e2e_samples.size();
    std::vector<double> total_samples(n_samples);
    std::vector<double> h2d_samples(n_samples);
    std::vector<double> kernel_samples(n_samples);
    std::vector<double> d2h_samples(n_samples);

    const bool is_cpu = (config.backend == Backend::Cpu);
    for (std::size_t i = 0; i < n_samples; ++i) {
        total_samples[i] =
            is_cpu ? e2e_samples[i] : static_cast<double>(gpu_samples[i].total_ms);
        h2d_samples[i] = is_cpu ? 0.0 : static_cast<double>(gpu_samples[i].h2d_ms);
        kernel_samples[i] = is_cpu ? 0.0 : static_cast<double>(gpu_samples[i].kernel_ms);
        d2h_samples[i] = is_cpu ? 0.0 : static_cast<double>(gpu_samples[i].d2h_ms);
    }

    HistogramBenchmarkResult result;
    result.backend = config.backend;
    result.distribution = config.distribution;
    result.element_count = input.size();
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
    status = compute_timing_stats(d2h_samples, result.d2h_stats);
    if (!status.ok()) {
        return status;
    }

    if (result.end_to_end_stats.median_ms > 0.0) {
        const double sec = result.end_to_end_stats.median_ms * 1e-3;
        result.elements_per_sec = static_cast<double>(input.size()) / sec;
        const double total_bytes =
            static_cast<double>(input.size()) * sizeof(std::uint8_t) +
            static_cast<double>(kHistogramBins * sizeof(std::uint64_t));
        result.effective_gb_per_sec = (total_bytes / sec) / 1e9;
    }

    out_result = std::move(result);
    return Status::Ok();
}

std::string format_histogram_csv_header() {
    return "operation,backend,distribution,element_count,warmup_iterations,"
           "measured_iterations,min_ms,max_ms,avg_ms,median_ms,stddev_ms,"
           "h2d_ms,kernel_ms,d2h_ms,total_ms,elements_per_sec,effective_gb_per_sec";
}

std::string format_histogram_csv_row(const HistogramBenchmarkResult& result) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6)
        << to_string(Operation::Histogram) << ","
        << to_string(result.backend) << ","
        << to_string(result.distribution) << ","
        << result.element_count << ","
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
        << result.total_stats.median_ms << ","
        << result.elements_per_sec << ","
        << result.effective_gb_per_sec;
    return oss.str();
}

Status write_histogram_benchmarks_csv(
    const std::string& path,
    const std::vector<HistogramBenchmarkResult>& results) {
    if (path.empty()) {
        return Status::Error(StatusCode::InvalidArgument, "CSV output path is empty.");
    }

    std::ofstream file(path, std::ios::out | std::ios::trunc);
    if (!file.is_open()) {
        return Status::Error(StatusCode::IoError,
                             "Failed to open CSV file for writing: " + path);
    }

    file << format_histogram_csv_header() << "\n";
    for (const auto& r : results) {
        file << format_histogram_csv_row(r) << "\n";
    }

    if (!file.good()) {
        return Status::Error(StatusCode::IoError,
                             "Failed while writing histogram benchmark CSV data to: " + path);
    }

    return Status::Ok();
}

}  // namespace engine
