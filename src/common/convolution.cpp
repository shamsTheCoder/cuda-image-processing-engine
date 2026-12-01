#include "engine/convolution.hpp"

#include <cmath>
#include <cstddef>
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

std::string to_string(BorderMode mode) {
    switch (mode) {
        case BorderMode::ClampToEdge:
            return "clamp";
        case BorderMode::Zero:
            return "zero";
        case BorderMode::Reflect:
            return "reflect";
    }
    return "unknown";
}

std::optional<BorderMode> parse_border_mode(const std::string& text) {
    if (text == "clamp" || text == "clamp-to-edge" || text == "replicate") {
        return BorderMode::ClampToEdge;
    }
    if (text == "zero" || text == "constant") {
        return BorderMode::Zero;
    }
    if (text == "reflect" || text == "reflect101") {
        return BorderMode::Reflect;
    }
    return std::nullopt;
}

Status validate_convolution_kernel(const ConvolutionKernel& kernel) {
    if (kernel.width <= 0 || kernel.height <= 0) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Convolution kernel dimensions must be positive.");
    }
    if ((kernel.width % 2) == 0 || (kernel.height % 2) == 0) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Convolution kernel width and height must be odd.");
    }
    const std::size_t kw = static_cast<std::size_t>(kernel.width);
    const std::size_t kh = static_cast<std::size_t>(kernel.height);
    if (kw > std::numeric_limits<std::size_t>::max() / kh) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Convolution kernel dimensions overflow std::size_t.");
    }
    const std::size_t expected_weights = kw * kh;
    if (kernel.weights.size() != expected_weights) {
        return Status::Error(
            StatusCode::InvalidArgument,
            "Convolution kernel weight vector size must equal width * height (" +
                std::to_string(expected_weights) + ").");
    }
    if (kernel.anchor_x < -1 || kernel.anchor_x >= kernel.width) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Convolution kernel anchor_x must be -1 or in [0, width).");
    }
    if (kernel.anchor_y < -1 || kernel.anchor_y >= kernel.height) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Convolution kernel anchor_y must be -1 or in [0, height).");
    }
    for (const float w : kernel.weights) {
        if (!std::isfinite(w)) {
            return Status::Error(StatusCode::InvalidArgument,
                                 "All convolution kernel weights must be finite floats.");
        }
    }
    return Status::Ok();
}

Status make_identity_kernel(int width, int height, ConvolutionKernel& out_kernel) {
    ConvolutionKernel k;
    k.width = width;
    k.height = height;
    k.anchor_x = -1;
    k.anchor_y = -1;
    if (width <= 0 || height <= 0 || (width % 2) == 0 || (height % 2) == 0) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Identity kernel dimensions must be positive odd integers.");
    }
    const std::size_t kw = static_cast<std::size_t>(width);
    const std::size_t kh = static_cast<std::size_t>(height);
    if (kw > std::numeric_limits<std::size_t>::max() / kh) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Convolution kernel dimensions overflow std::size_t.");
    }
    k.weights.assign(kw * kh, 0.0f);
    k.weights[static_cast<std::size_t>(k.resolved_anchor_y()) * kw +
              static_cast<std::size_t>(k.resolved_anchor_x())] = 1.0f;
    out_kernel = std::move(k);
    return Status::Ok();
}

Status make_box_kernel(int width, int height, ConvolutionKernel& out_kernel) {
    ConvolutionKernel k;
    k.width = width;
    k.height = height;
    k.anchor_x = -1;
    k.anchor_y = -1;
    if (width <= 0 || height <= 0 || (width % 2) == 0 || (height % 2) == 0) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Box kernel dimensions must be positive odd integers.");
    }
    const std::size_t kw = static_cast<std::size_t>(width);
    const std::size_t kh = static_cast<std::size_t>(height);
    if (kw > std::numeric_limits<std::size_t>::max() / kh) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Convolution kernel dimensions overflow std::size_t.");
    }
    const std::size_t n = kw * kh;
    k.weights.assign(n, static_cast<float>(1.0 / static_cast<double>(n)));
    out_kernel = std::move(k);
    return Status::Ok();
}

Status make_sharpen_kernel(ConvolutionKernel& out_kernel) {
    ConvolutionKernel k;
    k.width = 3;
    k.height = 3;
    k.anchor_x = -1;
    k.anchor_y = -1;
    k.weights = {
        0.0f,  -1.0f, 0.0f,
        -1.0f,  5.0f, -1.0f,
        0.0f,  -1.0f, 0.0f,
    };
    out_kernel = std::move(k);
    return Status::Ok();
}

Status make_deterministic_convolution_kernel(int width,
                                             int height,
                                             ConvolutionKernel& out_kernel) {
    ConvolutionKernel k;
    k.width = width;
    k.height = height;
    k.anchor_x = -1;
    k.anchor_y = -1;
    if (width <= 0 || height <= 0 || (width % 2) == 0 || (height % 2) == 0) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Convolution kernel dimensions must be positive odd integers.");
    }
    const std::size_t kw = static_cast<std::size_t>(width);
    const std::size_t kh = static_cast<std::size_t>(height);
    if (kw > std::numeric_limits<std::size_t>::max() / kh) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Convolution kernel dimensions overflow std::size_t.");
    }

    const int rx = (width - 1) / 2;
    const int ry = (height - 1) / 2;
    std::vector<double> raw(kw * kh, 0.0);
    double sum = 0.0;
    for (int ky = 0; ky < height; ++ky) {
        for (int kx = 0; kx < width; ++kx) {
            const int dist = std::abs(kx - rx) + std::abs(ky - ry);
            // Normalized positive weighted pattern keeping sums bounded for uint8 output.
            const double w = 1.0 / static_cast<double>(1 + dist);
            raw[static_cast<std::size_t>(ky) * kw + static_cast<std::size_t>(kx)] = w;
            sum += w;
        }
    }
    k.weights.resize(kw * kh);
    for (std::size_t i = 0; i < kw * kh; ++i) {
        k.weights[i] = static_cast<float>(raw[i] / sum);
    }
    out_kernel = std::move(k);
    return Status::Ok();
}

Status convolve_2d(const ImageBuffer& input,
                   ImageBuffer& output,
                   const ConvolutionConfig& config,
                   Backend backend,
                   GpuTimings* out_timings) {
    ExecutionContext local_context;
    return convolve_2d(input, output, config, backend, local_context, out_timings);
}

Status convolve_2d(const ImageBuffer& input,
                   ImageBuffer& output,
                   const ConvolutionConfig& config,
                   Backend backend,
                   ExecutionContext& context,
                   GpuTimings* out_timings) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }
    const Status kernel_status = validate_convolution_kernel(config.kernel);
    if (!kernel_status.ok()) {
        return kernel_status;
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
        return cpu::convolution(input, output, config);
    }
    if (backend == Backend::CudaConvolutionBaseline) {
        return detail::convolution_cuda_baseline_impl(input, output, config, out_timings);
    }
    if (backend == Backend::CudaConvolutionShared) {
        return detail::convolution_cuda_shared_impl(
            input, output, config, context, out_timings);
    }

    return Status::Error(
        StatusCode::NotImplemented,
        "2D convolution supports only 'cpu', 'cuda-convolution-baseline', and "
        "'cuda-convolution-shared' backends (requested '" +
            to_string(backend) + "').");
}

Status run_convolution_benchmark(const ImageBuffer& input,
                                 const ConvolutionBenchmarkConfig& config,
                                 ConvolutionBenchmarkResult& out_result) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }
    const Status kernel_status = validate_convolution_kernel(config.convolution.kernel);
    if (!kernel_status.ok()) {
        return kernel_status;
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
        config.backend != Backend::CudaConvolutionBaseline &&
        config.backend != Backend::CudaConvolutionShared) {
        return Status::Error(
            StatusCode::NotImplemented,
            "Convolution benchmarking supports only 'cpu', 'cuda-convolution-baseline', "
            "and 'cuda-convolution-shared'.");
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
            return convolve_2d(
                input, scratch_output, config.convolution, config.backend, context, &timings);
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

    ConvolutionBenchmarkResult result;
    result.backend = config.backend;
    result.border_mode = config.convolution.border_mode;
    result.width = input.width;
    result.height = input.height;
    result.channels = input.channels;
    result.kernel_width = config.convolution.kernel.width;
    result.kernel_height = config.convolution.kernel.height;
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

std::string format_convolution_csv_header() {
    return "operation,backend,border_mode,width,height,channels,kernel_width,kernel_height,"
           "warmup_iterations,measured_iterations,min_ms,max_ms,avg_ms,median_ms,stddev_ms,"
           "h2d_ms,kernel_ms,d2h_ms,total_ms";
}

std::string format_convolution_csv_row(const ConvolutionBenchmarkResult& result) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6)
        << to_string(Operation::Convolution) << ","
        << to_string(result.backend) << ","
        << to_string(result.border_mode) << ","
        << result.width << ","
        << result.height << ","
        << result.channels << ","
        << result.kernel_width << ","
        << result.kernel_height << ","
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

Status write_convolution_benchmarks_csv(
    const std::string& path,
    const std::vector<ConvolutionBenchmarkResult>& results) {
    if (path.empty()) {
        return Status::Error(StatusCode::InvalidArgument, "CSV output path is empty.");
    }

    std::ofstream file(path, std::ios::out | std::ios::trunc);
    if (!file.is_open()) {
        return Status::Error(StatusCode::IoError,
                             "Failed to open CSV file for writing: " + path);
    }

    file << format_convolution_csv_header() << "\n";
    for (const auto& r : results) {
        file << format_convolution_csv_row(r) << "\n";
    }

    if (!file.good()) {
        return Status::Error(StatusCode::IoError,
                             "Failed while writing convolution benchmark CSV data to: " + path);
    }

    return Status::Ok();
}

}  // namespace engine
