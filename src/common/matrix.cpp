#include "engine/matrix.hpp"

#include <cstddef>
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

Status validate_matmul_inputs(const MatrixBuffer& a, const MatrixBuffer& b) {
    if (a.rows <= 0 || a.cols <= 0) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input matrix A dimensions must be positive.");
    }
    if (b.rows <= 0 || b.cols <= 0) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input matrix B dimensions must be positive.");
    }
    if (!a.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input matrix A buffer size does not match rows * cols.");
    }
    if (!b.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input matrix B buffer size does not match rows * cols.");
    }
    if (a.cols != b.rows) {
        return Status::Error(
            StatusCode::InvalidArgument,
            "Incompatible matrix dimensions: A has K=" + std::to_string(a.cols) +
                " columns while B has K=" + std::to_string(b.rows) + " rows.");
    }

    const std::size_t max_size = std::numeric_limits<std::size_t>::max();
    const auto m = static_cast<std::size_t>(a.rows);
    const auto n = static_cast<std::size_t>(b.cols);
    if (m > max_size / n || (m * n) > max_size / sizeof(float)) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Output matrix C byte size overflows std::size_t.");
    }
    return Status::Ok();
}

Status multiply_matrices(const MatrixBuffer& a,
                         const MatrixBuffer& b,
                         MatrixBuffer& c,
                         Backend backend,
                         GpuTimings* out_timings) {
    ExecutionContext local_context;
    return multiply_matrices(a, b, c, backend, local_context, out_timings);
}

Status multiply_matrices(const MatrixBuffer& a,
                         const MatrixBuffer& b,
                         MatrixBuffer& c,
                         Backend backend,
                         ExecutionContext& context,
                         GpuTimings* out_timings) {
    const Status validation = validate_matmul_inputs(a, b);
    if (!validation.ok()) {
        return validation;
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
        return cpu::matmul(a, b, c);
    }
    if (backend == Backend::CudaBaseline) {
        return detail::matmul_cuda_baseline_impl(a, b, c, out_timings);
    }
    if (backend == Backend::CudaMatmulOpt) {
        return detail::matmul_cuda_opt_impl(a, b, c, context, out_timings);
    }

    return Status::Error(
        StatusCode::NotImplemented,
        "Matrix multiplication supports only 'cpu', 'cuda-baseline', and "
        "'cuda-matmul-opt' backends (requested '" +
            to_string(backend) + "').");
}

Status make_deterministic_matrix(int rows,
                                 int cols,
                                 MatrixBuffer& out_matrix,
                                 std::uint32_t seed_offset) {
    const Status create_status = MatrixBuffer::create(rows, cols, out_matrix);
    if (!create_status.ok()) {
        return create_status;
    }

    const auto r = static_cast<std::size_t>(rows);
    const auto c = static_cast<std::size_t>(cols);
    for (std::size_t i = 0; i < r; ++i) {
        for (std::size_t j = 0; j < c; ++j) {
            // Exact binary multiples of 1/8 centered over [-1.0, +1.0] ensure signed,
            // zero, and fractional values remain well-scaled for square and rectangular
            // benchmarks without runaway cancellation or overflow.
            const std::size_t idx = i * c + j + static_cast<std::size_t>(seed_offset);
            const int centered = static_cast<int>((idx * 13u + i * 7u + j * 5u) % 17u) - 8;
            out_matrix.data[i * c + j] = 0.125f * static_cast<float>(centered);
        }
    }
    return Status::Ok();
}

Status run_matrix_benchmark(const MatrixBuffer& a,
                            const MatrixBuffer& b,
                            const MatrixBenchmarkConfig& config,
                            MatrixBenchmarkResult& out_result) {
    const Status validation = validate_matmul_inputs(a, b);
    if (!validation.ok()) {
        return validation;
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
        config.backend != Backend::CudaMatmulOpt) {
        return Status::Error(
            StatusCode::NotImplemented,
            "Matrix benchmarking supports only 'cpu', 'cuda-baseline', and "
            "'cuda-matmul-opt'.");
    }

    ExecutionContextOptions ctx_options;
    ctx_options.enable_pinned_memory = config.enable_pinned_memory;
    ExecutionContext context(ctx_options);

    MatrixBuffer scratch_output;
    std::vector<double> e2e_samples;
    std::vector<GpuTimings> gpu_samples;

    Status status = run_benchmark_iterations(
        config.warmup_iterations,
        config.measured_iterations,
        [&](GpuTimings& timings) -> Status {
            return multiply_matrices(
                a, b, scratch_output, config.backend, context, &timings);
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

    MatrixBenchmarkResult result;
    result.backend = config.backend;
    result.m = a.rows;
    result.k = a.cols;
    result.n = b.cols;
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

    out_result = std::move(result);
    return Status::Ok();
}

std::string format_matrix_csv_header() {
    return "operation,backend,m,k,n,warmup_iterations,measured_iterations,"
           "min_ms,max_ms,avg_ms,median_ms,stddev_ms,h2d_ms,kernel_ms,d2h_ms,total_ms";
}

std::string format_matrix_csv_row(const MatrixBenchmarkResult& result) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6)
        << to_string(Operation::MatrixMultiply) << ","
        << to_string(result.backend) << ","
        << result.m << ","
        << result.k << ","
        << result.n << ","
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

Status write_matrix_benchmarks_csv(const std::string& path,
                                   const std::vector<MatrixBenchmarkResult>& results) {
    if (path.empty()) {
        return Status::Error(StatusCode::InvalidArgument, "CSV output path is empty.");
    }

    std::ofstream file(path, std::ios::out | std::ios::trunc);
    if (!file.is_open()) {
        return Status::Error(StatusCode::IoError,
                             "Failed to open CSV file for writing: " + path);
    }

    file << format_matrix_csv_header() << "\n";
    for (const auto& r : results) {
        file << format_matrix_csv_row(r) << "\n";
    }

    if (!file.good()) {
        return Status::Error(StatusCode::IoError,
                             "Failed while writing matrix benchmark CSV data to: " + path);
    }

    return Status::Ok();
}

}  // namespace engine
