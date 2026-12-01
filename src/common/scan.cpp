#include "engine/scan.hpp"

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>
#include <vector>

#include "common/cuda_ops_internal.hpp"
#include "engine/cpu_ops.hpp"
#include "engine/processor.hpp"

namespace engine {

Status inclusive_scan(const std::int32_t* data,
                      std::size_t count,
                      std::vector<std::int32_t>& output,
                      Backend backend,
                      GpuTimings* out_timings) {
    ExecutionContext local_context;
    return inclusive_scan(data, count, output, backend, local_context, out_timings);
}

Status inclusive_scan(const std::vector<std::int32_t>& input,
                      std::vector<std::int32_t>& output,
                      Backend backend,
                      GpuTimings* out_timings) {
    return inclusive_scan(input.data(), input.size(), output, backend, out_timings);
}

Status inclusive_scan(const std::vector<std::int32_t>& input,
                      std::vector<std::int32_t>& output,
                      Backend backend,
                      ExecutionContext& context,
                      GpuTimings* out_timings) {
    return inclusive_scan(
        input.data(), input.size(), output, backend, context, out_timings);
}

Status inclusive_scan(const std::int32_t* data,
                      std::size_t count,
                      std::vector<std::int32_t>& output,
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
        return cpu::inclusive_scan(data, count, output);
    }
    if (backend == Backend::CudaScanBaseline) {
        return detail::scan_cuda_baseline_impl(data, count, output, out_timings);
    }
    if (backend == Backend::CudaScanOpt) {
        return detail::scan_cuda_opt_impl(data, count, output, context, out_timings);
    }

    return Status::Error(
        StatusCode::NotImplemented,
        "Inclusive prefix sum supports only 'cpu', 'cuda-scan-baseline', and "
        "'cuda-scan-opt' backends (requested '" +
            to_string(backend) + "').");
}

Status make_deterministic_scan_input(std::size_t count,
                                     std::vector<std::int32_t>& out_data) {
    out_data.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        // Cyclic values in [-4, +7] (mean +1.5) keep 16M-element prefix sums near
        // 25M, safely inside int32_t while exercising zeros and negative steps.
        out_data[i] = static_cast<std::int32_t>((i * 7u + 3u) % 12u) - 4;
    }
    return Status::Ok();
}

Status run_scan_benchmark(const std::vector<std::int32_t>& input,
                          const ScanBenchmarkConfig& config,
                          ScanBenchmarkResult& out_result) {
    if (input.empty()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input array must not be empty for scan benchmarking.");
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
    if (config.backend != Backend::Cpu && config.backend != Backend::CudaScanBaseline &&
        config.backend != Backend::CudaScanOpt) {
        return Status::Error(
            StatusCode::NotImplemented,
            "Scan benchmarking supports only 'cpu', 'cuda-scan-baseline', and "
            "'cuda-scan-opt'.");
    }

    ExecutionContextOptions ctx_options;
    ctx_options.enable_pinned_memory = config.enable_pinned_memory;
    ExecutionContext context(ctx_options);

    std::vector<std::int32_t> scratch_output;
    std::vector<double> e2e_samples;
    std::vector<GpuTimings> gpu_samples;

    Status status = run_benchmark_iterations(
        config.warmup_iterations,
        config.measured_iterations,
        [&](GpuTimings& timings) -> Status {
            return inclusive_scan(
                input, scratch_output, config.backend, context, &timings);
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

    ScanBenchmarkResult result;
    result.backend = config.backend;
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
            static_cast<double>(input.size()) * 2.0 * sizeof(std::int32_t);
        result.effective_gb_per_sec = (total_bytes / sec) / 1e9;
    }

    out_result = std::move(result);
    return Status::Ok();
}

std::string format_scan_csv_header() {
    return "operation,backend,element_count,warmup_iterations,measured_iterations,"
           "min_ms,max_ms,avg_ms,median_ms,stddev_ms,h2d_ms,kernel_ms,d2h_ms,"
           "total_ms,elements_per_sec,effective_gb_per_sec";
}

std::string format_scan_csv_row(const ScanBenchmarkResult& result) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6)
        << to_string(Operation::Scan) << ","
        << to_string(result.backend) << ","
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

Status write_scan_benchmarks_csv(const std::string& path,
                                 const std::vector<ScanBenchmarkResult>& results) {
    if (path.empty()) {
        return Status::Error(StatusCode::InvalidArgument, "CSV output path is empty.");
    }

    std::ofstream file(path, std::ios::out | std::ios::trunc);
    if (!file.is_open()) {
        return Status::Error(StatusCode::IoError,
                             "Failed to open CSV file for writing: " + path);
    }

    file << format_scan_csv_header() << "\n";
    for (const auto& r : results) {
        file << format_scan_csv_row(r) << "\n";
    }

    if (!file.good()) {
        return Status::Error(StatusCode::IoError,
                             "Failed while writing scan benchmark CSV data to: " + path);
    }

    return Status::Ok();
}

}  // namespace engine
