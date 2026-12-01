#include "engine/reduction.hpp"

#include <chrono>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <utility>
#include <vector>

#include "common/cuda_ops_internal.hpp"
#include "engine/cpu_ops.hpp"
#include "engine/processor.hpp"

namespace engine {

Status reduce_array(const float* data,
                    std::size_t count,
                    ReductionResult& out_result,
                    Backend backend,
                    GpuTimings* out_timings) {
    ExecutionContext local_context;
    return reduce_array(data, count, out_result, backend, local_context, out_timings);
}

Status reduce_array(const std::vector<float>& input,
                    ReductionResult& out_result,
                    Backend backend,
                    GpuTimings* out_timings) {
    return reduce_array(input.data(), input.size(), out_result, backend, out_timings);
}

Status reduce_array(const std::vector<float>& input,
                    ReductionResult& out_result,
                    Backend backend,
                    ExecutionContext& context,
                    GpuTimings* out_timings) {
    return reduce_array(
        input.data(), input.size(), out_result, backend, context, out_timings);
}

Status reduce_array(const float* data,
                    std::size_t count,
                    ReductionResult& out_result,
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
        return cpu::reduce_sum_average(data, count, out_result);
    }

    if (backend == Backend::CudaBaseline) {
        return detail::reduce_cuda_baseline_impl(data, count, out_result, out_timings);
    }

    if (backend == Backend::CudaOptimized) {
        return detail::reduce_cuda_opt_impl(
            data, count, out_result, context, out_timings);
    }

    return Status::Error(
        StatusCode::NotImplemented,
        "Parallel reduction is only supported on 'cpu', 'cuda-baseline', and 'cuda-opt' "
        "backends (requested '" +
            to_string(backend) + "').");
}

Status make_deterministic_array(std::size_t count, std::vector<float>& out_data) {
    out_data.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        // Cyclic fractional pattern over [0.25, ~25.5] keeps deterministic values
        // well-scaled for both CPU FP64 and GPU FP32 reductions.
        const std::size_t bucket = (i * 17u + 13u) % 101u;
        out_data[i] = 0.25f * static_cast<float>(bucket + 1u);
    }
    return Status::Ok();
}

Status run_reduction_benchmark(const std::vector<float>& input,
                               const ReductionBenchmarkConfig& config,
                               ReductionBenchmarkResult& out_result) {
    if (input.empty()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input array must not be empty for reduction benchmarking.");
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
    if (config.backend != Backend::Cpu && config.backend != Backend::CudaBaseline &&
        config.backend != Backend::CudaOptimized) {
        return Status::Error(
            StatusCode::NotImplemented,
            "Reduction benchmarking is only supported on 'cpu', 'cuda-baseline', and "
            "'cuda-opt'.");
    }

    ExecutionContextOptions ctx_options;
    ctx_options.enable_pinned_memory = config.enable_pinned_memory;
    ExecutionContext context(ctx_options);

    ReductionResult latest_reduction{};
    std::vector<double> e2e_samples;
    std::vector<GpuTimings> gpu_samples;

    Status status = run_benchmark_iterations(
        config.warmup_iterations,
        config.measured_iterations,
        [&](GpuTimings& timings) -> Status {
            return reduce_array(
                input, latest_reduction, config.backend, context, &timings);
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
    std::vector<double> d2h_samples(n);

    const bool is_cpu = (config.backend == Backend::Cpu);
    for (std::size_t i = 0; i < n; ++i) {
        total_samples[i] =
            is_cpu ? e2e_samples[i] : static_cast<double>(gpu_samples[i].total_ms);
        h2d_samples[i] = is_cpu ? 0.0 : static_cast<double>(gpu_samples[i].h2d_ms);
        kernel_samples[i] = is_cpu ? 0.0 : static_cast<double>(gpu_samples[i].kernel_ms);
        d2h_samples[i] = is_cpu ? 0.0 : static_cast<double>(gpu_samples[i].d2h_ms);
    }

    ReductionBenchmarkResult result;
    result.backend = config.backend;
    result.element_count = input.size();
    result.warmup_iterations = config.warmup_iterations;
    result.measured_iterations = config.measured_iterations;
    result.sum = latest_reduction.sum;
    result.average = latest_reduction.average;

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

    out_result = std::move(result);
    return Status::Ok();
}

std::string format_reduction_csv_header() {
    return "operation,backend,element_count,warmup_iterations,measured_iterations,"
           "min_ms,max_ms,avg_ms,median_ms,stddev_ms,h2d_ms,kernel_ms,d2h_ms,"
           "total_ms,sum,average";
}

std::string format_reduction_csv_row(const ReductionBenchmarkResult& result) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6)
        << to_string(Operation::Reduction) << ","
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
        << result.sum << ","
        << result.average;
    return oss.str();
}

Status write_reduction_benchmarks_csv(
    const std::string& path,
    const std::vector<ReductionBenchmarkResult>& results) {
    if (path.empty()) {
        return Status::Error(StatusCode::InvalidArgument, "CSV output path is empty.");
    }

    std::ofstream file(path, std::ios::out | std::ios::trunc);
    if (!file.is_open()) {
        return Status::Error(StatusCode::IoError,
                             "Failed to open CSV file for writing: " + path);
    }

    file << format_reduction_csv_header() << "\n";
    for (const auto& r : results) {
        file << format_reduction_csv_row(r) << "\n";
    }

    if (!file.good()) {
        return Status::Error(StatusCode::IoError,
                             "Failed while writing reduction CSV data to: " + path);
    }

    return Status::Ok();
}

}  // namespace engine
