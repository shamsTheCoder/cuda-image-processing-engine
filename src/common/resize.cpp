#include "engine/resize.hpp"

#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "common/cuda_ops_internal.hpp"
#include "engine/cpu_ops.hpp"
#include "engine/processor.hpp"

namespace engine {

std::string to_string(InterpolationMode mode) {
    switch (mode) {
        case InterpolationMode::Nearest:
            return "nearest";
        case InterpolationMode::Bilinear:
            return "bilinear";
        case InterpolationMode::Bicubic:
            return "bicubic";
    }
    return "unknown";
}

std::optional<InterpolationMode> parse_interpolation_mode(const std::string& text) {
    if (text == "nearest" || text == "nn") {
        return InterpolationMode::Nearest;
    }
    if (text == "bilinear" || text == "linear") {
        return InterpolationMode::Bilinear;
    }
    if (text == "bicubic" || text == "cubic") {
        return InterpolationMode::Bicubic;
    }
    return std::nullopt;
}

Status validate_resize_config(const ImageBuffer& input, const ResizeConfig& config) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }
    if (config.target_width <= 0 || config.target_height <= 0) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Resize target dimensions must be positive.");
    }
    if (config.interpolation != InterpolationMode::Nearest &&
        config.interpolation != InterpolationMode::Bilinear &&
        config.interpolation != InterpolationMode::Bicubic) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Unsupported resize interpolation mode.");
    }

    const std::size_t max_vec_bytes = std::vector<std::uint8_t>{}.max_size();
    const auto dw = static_cast<std::size_t>(config.target_width);
    const auto dh = static_cast<std::size_t>(config.target_height);
    const auto c = static_cast<std::size_t>(input.channels);
    if (dw > max_vec_bytes / dh || (dw * dh) > max_vec_bytes / c) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Resize output byte size overflows container capacity.");
    }

    // Separable bicubic stages an intermediate FP32 image of size (dst_w * src_h * ac).
    if (config.interpolation == InterpolationMode::Bicubic) {
        const std::size_t max_size = std::numeric_limits<std::size_t>::max();
        const auto sh = static_cast<std::size_t>(input.height);
        const std::size_t ac =
            (input.channels == 4 && config.preserve_alpha) ? 3u : c;
        if (dw > max_size / sh || (dw * sh) > max_size / ac ||
            (dw * sh * ac) > max_size / sizeof(float)) {
            return Status::Error(StatusCode::InvalidArgument,
                                 "Resize separable intermediate buffer size overflows std::size_t.");
        }
    }

    return Status::Ok();
}

Status resize_image(const ImageBuffer& input,
                    ImageBuffer& output,
                    const ResizeConfig& config,
                    Backend backend,
                    GpuTimings* out_timings) {
    ExecutionContext local_context;
    return resize_image(input, output, config, backend, local_context, out_timings);
}

Status resize_image(const ImageBuffer& input,
                    ImageBuffer& output,
                    const ResizeConfig& config,
                    Backend backend,
                    ExecutionContext& context,
                    GpuTimings* out_timings) {
    const Status valid = validate_resize_config(input, config);
    if (!valid.ok()) {
        return valid;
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
        return cpu::resize(input, output, config);
    }
    if (backend == Backend::CudaResizeBaseline) {
        return detail::resize_cuda_baseline_impl(input, output, config, out_timings);
    }
    if (backend == Backend::CudaResizeOpt) {
        return detail::resize_cuda_opt_impl(input, output, config, context, out_timings);
    }

    return Status::Error(
        StatusCode::NotImplemented,
        "Image resize supports only 'cpu', 'cuda-resize-baseline', and "
        "'cuda-resize-opt' backends (requested '" +
            to_string(backend) + "').");
}

Status run_resize_benchmark(const ImageBuffer& input,
                            const ResizeBenchmarkConfig& config,
                            ResizeBenchmarkResult& out_result) {
    const Status valid = validate_resize_config(input, config.resize);
    if (!valid.ok()) {
        return valid;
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
        config.backend != Backend::CudaResizeBaseline &&
        config.backend != Backend::CudaResizeOpt) {
        return Status::Error(
            StatusCode::NotImplemented,
            "Resize benchmarking supports only 'cpu', 'cuda-resize-baseline', "
            "and 'cuda-resize-opt'.");
    }

    ExecutionContextOptions ctx_options;
    ctx_options.enable_pinned_memory = config.enable_pinned_memory;
    ExecutionContext context(ctx_options);

    ImageBuffer scratch_output;
    std::vector<double> e2e_samples;
    std::vector<GpuTimings> gpu_samples;

    Status status = run_benchmark_iterations(
        config.warmup_iterations,
        config.measured_iterations,
        [&](GpuTimings& timings) -> Status {
            return resize_image(
                input, scratch_output, config.resize, config.backend, context, &timings);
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
        total_samples[i] =
            is_cpu ? e2e_samples[i] : static_cast<double>(gpu_samples[i].total_ms);
        h2d_samples[i] = is_cpu ? 0.0 : static_cast<double>(gpu_samples[i].h2d_ms);
        kernel_samples[i] = is_cpu ? 0.0 : static_cast<double>(gpu_samples[i].kernel_ms);
        horiz_samples[i] =
            is_cpu ? 0.0 : static_cast<double>(gpu_samples[i].kernel_horizontal_ms);
        vert_samples[i] =
            is_cpu ? 0.0 : static_cast<double>(gpu_samples[i].kernel_vertical_ms);
        d2h_samples[i] = is_cpu ? 0.0 : static_cast<double>(gpu_samples[i].d2h_ms);
    }

    ResizeBenchmarkResult result;
    result.backend = config.backend;
    result.interpolation = config.resize.interpolation;
    result.src_width = input.width;
    result.src_height = input.height;
    result.dst_width = config.resize.target_width;
    result.dst_height = config.resize.target_height;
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

std::string format_resize_csv_header() {
    return "operation,backend,interpolation,src_width,src_height,dst_width,dst_height,channels,"
           "warmup_iterations,measured_iterations,min_ms,max_ms,avg_ms,median_ms,stddev_ms,"
           "h2d_ms,kernel_ms,kernel_horiz_ms,kernel_vert_ms,d2h_ms,total_ms";
}

std::string format_resize_csv_row(const ResizeBenchmarkResult& result) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6)
        << to_string(Operation::Resize) << ","
        << to_string(result.backend) << ","
        << to_string(result.interpolation) << ","
        << result.src_width << ","
        << result.src_height << ","
        << result.dst_width << ","
        << result.dst_height << ","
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
        << result.kernel_horizontal_stats.median_ms << ","
        << result.kernel_vertical_stats.median_ms << ","
        << result.d2h_stats.median_ms << ","
        << result.total_stats.median_ms;
    return oss.str();
}

Status write_resize_benchmarks_csv(const std::string& path,
                                   const std::vector<ResizeBenchmarkResult>& results) {
    if (path.empty()) {
        return Status::Error(StatusCode::InvalidArgument, "CSV output path is empty.");
    }

    std::ofstream file(path, std::ios::out | std::ios::trunc);
    if (!file.is_open()) {
        return Status::Error(StatusCode::IoError,
                             "Failed to open CSV file for writing: " + path);
    }

    file << format_resize_csv_header() << "\n";
    for (const auto& r : results) {
        file << format_resize_csv_row(r) << "\n";
    }

    if (!file.good()) {
        return Status::Error(StatusCode::IoError,
                             "Failed while writing resize benchmark CSV data to: " + path);
    }

    return Status::Ok();
}

}  // namespace engine
