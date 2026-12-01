#include "engine/processor.hpp"

#include "common/cuda_device_internal.hpp"
#include "common/cuda_ops_internal.hpp"
#include "engine/convolution.hpp"
#include "engine/cpu_ops.hpp"
#include "engine/resize.hpp"

namespace engine {

std::string to_string(Backend backend) {
    switch (backend) {
        case Backend::Cpu:
            return "cpu";
        case Backend::CudaBaseline:
            return "cuda-baseline";
        case Backend::CudaOptimized:
            return "cuda-opt";
        case Backend::CudaSeparable:
            return "cuda-sep";
        case Backend::CudaShared:
            return "cuda-shared";
        case Backend::CudaSobelShared:
            return "cuda-sobel-shared";
        case Backend::CudaSharpOpt:
            return "cuda-sharp-opt";
        case Backend::CudaPipeline:
            return "cuda-pipeline";
        case Backend::CudaMatmulOpt:
            return "cuda-matmul-opt";
        case Backend::CudaScanBaseline:
            return "cuda-scan-baseline";
        case Backend::CudaScanOpt:
            return "cuda-scan-opt";
        case Backend::CudaHistogramBaseline:
            return "cuda-histogram-baseline";
        case Backend::CudaHistogramOpt:
            return "cuda-histogram-opt";
        case Backend::CudaHistogramAdvanced:
            return "cuda-histogram-advanced";
        case Backend::CudaConvolutionBaseline:
            return "cuda-convolution-baseline";
        case Backend::CudaConvolutionShared:
            return "cuda-convolution-shared";
        case Backend::CudaResizeBaseline:
            return "cuda-resize-baseline";
        case Backend::CudaResizeOpt:
            return "cuda-resize-opt";
    }
    return "unknown";
}

std::string to_string(GaussianTileConfig tile) {
    switch (tile) {
        case GaussianTileConfig::Auto:
            return "auto";
        case GaussianTileConfig::Tile16x16:
            return "16x16";
        case GaussianTileConfig::Tile32x8:
            return "32x8";
        case GaussianTileConfig::Tile32x16:
            return "32x16";
    }
    return "unknown";
}

std::string to_string(Operation op) {
    switch (op) {
        case Operation::Grayscale:
            return "grayscale";
        case Operation::GaussianBlur:
            return "gaussian";
        case Operation::Sharpen:
            return "sharpen";
        case Operation::Sobel:
            return "sobel";
        case Operation::BrightnessContrast:
            return "brightness-contrast";
        case Operation::GrayscaleBrightnessContrast:
            return "grayscale-brightness-contrast";
        case Operation::Reduction:
            return "reduction";
        case Operation::MatrixMultiply:
            return "matmul";
        case Operation::Scan:
            return "scan";
        case Operation::Histogram:
            return "histogram";
        case Operation::Convolution:
            return "convolution";
        case Operation::Resize:
            return "resize";
    }
    return "unknown";
}

std::string to_string(StatusCode code) {
    switch (code) {
        case StatusCode::Ok:
            return "Ok";
        case StatusCode::InvalidArgument:
            return "InvalidArgument";
        case StatusCode::BackendUnavailable:
            return "BackendUnavailable";
        case StatusCode::CudaRuntimeError:
            return "CudaRuntimeError";
        case StatusCode::NotImplemented:
            return "NotImplemented";
        case StatusCode::IoError:
            return "IoError";
    }
    return "Unknown";
}

std::optional<Backend> parse_backend(const std::string& text) {
    if (text == "cpu") {
        return Backend::Cpu;
    }
    if (text == "cuda-baseline") {
        return Backend::CudaBaseline;
    }
    if (text == "cuda-opt" || text == "cuda-optimized") {
        return Backend::CudaOptimized;
    }
    if (text == "cuda-sep" || text == "cuda-separable" || text == "cuda-opt-sep") {
        return Backend::CudaSeparable;
    }
    if (text == "cuda-shared" || text == "cuda-opt-shared") {
        return Backend::CudaShared;
    }
    if (text == "cuda-sobel-shared") {
        return Backend::CudaSobelShared;
    }
    if (text == "cuda-sharp-opt" || text == "cuda-sharpen-opt") {
        return Backend::CudaSharpOpt;
    }
    if (text == "cuda-pipeline" || text == "cuda-fused") {
        return Backend::CudaPipeline;
    }
    if (text == "cuda-matmul-opt" || text == "cuda-matmul-tiled") {
        return Backend::CudaMatmulOpt;
    }
    if (text == "cuda-scan-baseline") {
        return Backend::CudaScanBaseline;
    }
    if (text == "cuda-scan-opt" || text == "cuda-scan-optimized") {
        return Backend::CudaScanOpt;
    }
    if (text == "cuda-histogram-baseline") {
        return Backend::CudaHistogramBaseline;
    }
    if (text == "cuda-histogram-opt" || text == "cuda-histogram-optimized" ||
        text == "cuda-histogram-shared") {
        return Backend::CudaHistogramOpt;
    }
    if (text == "cuda-histogram-advanced" || text == "cuda-histogram-adv") {
        return Backend::CudaHistogramAdvanced;
    }
    if (text == "cuda-convolution-baseline" || text == "cuda-conv-baseline") {
        return Backend::CudaConvolutionBaseline;
    }
    if (text == "cuda-convolution-shared" || text == "cuda-conv-shared" ||
        text == "cuda-convolution-opt") {
        return Backend::CudaConvolutionShared;
    }
    if (text == "cuda-resize-baseline") {
        return Backend::CudaResizeBaseline;
    }
    if (text == "cuda-resize-opt" || text == "cuda-resize-optimized") {
        return Backend::CudaResizeOpt;
    }
    return std::nullopt;
}

std::optional<GaussianTileConfig> parse_gaussian_tile(const std::string& text) {
    if (text == "auto") {
        return GaussianTileConfig::Auto;
    }
    if (text == "16x16") {
        return GaussianTileConfig::Tile16x16;
    }
    if (text == "32x8") {
        return GaussianTileConfig::Tile32x8;
    }
    if (text == "32x16") {
        return GaussianTileConfig::Tile32x16;
    }
    return std::nullopt;
}

std::optional<Operation> parse_operation(const std::string& text) {
    if (text == "grayscale") {
        return Operation::Grayscale;
    }
    if (text == "gaussian" || text == "gaussian-blur") {
        return Operation::GaussianBlur;
    }
    if (text == "sharpen") {
        return Operation::Sharpen;
    }
    if (text == "sobel") {
        return Operation::Sobel;
    }
    if (text == "brightness-contrast") {
        return Operation::BrightnessContrast;
    }
    if (text == "grayscale-brightness-contrast" ||
        text == "grayscale+brightness-contrast" ||
        text == "gray-brightness-contrast" ||
        text == "gray-bc") {
        return Operation::GrayscaleBrightnessContrast;
    }
    if (text == "reduction" || text == "reduce" || text == "parallel-reduction") {
        return Operation::Reduction;
    }
    if (text == "matmul" || text == "matrix-multiply" || text == "matrix-multiplication" ||
        text == "gemm") {
        return Operation::MatrixMultiply;
    }
    if (text == "scan" || text == "prefix-sum" || text == "inclusive-scan") {
        return Operation::Scan;
    }
    if (text == "histogram" || text == "hist") {
        return Operation::Histogram;
    }
    if (text == "convolution" || text == "conv" || text == "conv2d") {
        return Operation::Convolution;
    }
    if (text == "resize" || text == "scale") {
        return Operation::Resize;
    }
    return std::nullopt;
}

bool is_cuda_compiled() noexcept {
    return detail::is_cuda_compiled_impl();
}

Status query_cuda_devices(std::vector<DeviceInfo>& out_devices) {
    return detail::query_cuda_devices_impl(out_devices);
}

bool is_backend_available(Backend backend) {
    if (backend == Backend::Cpu) {
        return true;
    }
    std::vector<DeviceInfo> devices;
    const Status status = query_cuda_devices(devices);
    return status.ok() && !devices.empty();
}

Status process_image(const ImageBuffer& input,
                     ImageBuffer& output,
                     Operation op,
                     Backend backend,
                     const FilterConfig& config,
                     GpuTimings* out_timings) {
    ExecutionContext local_context;
    return process_image(input, output, op, backend, config, local_context, out_timings);
}

Status process_image(const ImageBuffer& input,
                     ImageBuffer& output,
                     Operation op,
                     Backend backend,
                     const FilterConfig& config,
                     ExecutionContext& context,
                     GpuTimings* out_timings) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }

    if (out_timings != nullptr) {
        *out_timings = GpuTimings{};
    }

    if (op == Operation::Reduction) {
        return Status::Error(
            StatusCode::NotImplemented,
            "Operation 'reduction' operates on 1D float arrays via engine::reduce_array().");
    }
    if (op == Operation::MatrixMultiply) {
        return Status::Error(
            StatusCode::NotImplemented,
            "Operation 'matmul' operates on float matrices via engine::multiply_matrices().");
    }
    if (op == Operation::Scan) {
        return Status::Error(
            StatusCode::NotImplemented,
            "Operation 'scan' operates on 1D int32 arrays via engine::inclusive_scan().");
    }
    if (op == Operation::Histogram) {
        return Status::Error(
            StatusCode::NotImplemented,
            "Operation 'histogram' operates on 1D uint8 arrays via engine::compute_histogram().");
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
        if (op == Operation::Grayscale) {
            return cpu::grayscale(input, output);
        }
        if (op == Operation::BrightnessContrast) {
            return cpu::brightness_contrast(input, output, config);
        }
        if (op == Operation::GaussianBlur) {
            return cpu::gaussian_blur(input, output, config);
        }
        if (op == Operation::Sharpen) {
            return cpu::sharpen(input, output, config);
        }
        if (op == Operation::Sobel) {
            return cpu::sobel(input, output);
        }
        if (op == Operation::GrayscaleBrightnessContrast) {
            return cpu::grayscale_brightness_contrast(input, output, config);
        }
        if (op == Operation::Convolution) {
            ConvolutionConfig conv;
            conv.kernel.width = config.conv_kernel_width;
            conv.kernel.height = config.conv_kernel_height;
            conv.kernel.anchor_x = config.conv_anchor_x;
            conv.kernel.anchor_y = config.conv_anchor_y;
            conv.kernel.weights = config.conv_kernel;
            conv.border_mode = config.conv_border_mode;
            conv.preserve_alpha = config.conv_preserve_alpha;
            return cpu::convolution(input, output, conv);
        }
        if (op == Operation::Resize) {
            ResizeConfig resize_cfg;
            resize_cfg.target_width = config.resize_width;
            resize_cfg.target_height = config.resize_height;
            resize_cfg.interpolation = config.resize_interpolation;
            resize_cfg.preserve_alpha = config.resize_preserve_alpha;
            return cpu::resize(input, output, resize_cfg);
        }
        return Status::Error(
            StatusCode::NotImplemented,
            "Operation '" + to_string(op) + "' on backend '" + to_string(backend) +
                "' is not implemented yet.");
    }

    if (backend == Backend::CudaBaseline) {
        if (op == Operation::Grayscale) {
            return detail::grayscale_cuda_baseline_impl(input, output, out_timings);
        }
        if (op == Operation::BrightnessContrast) {
            return detail::brightness_contrast_cuda_baseline_impl(
                input, output, config, out_timings);
        }
        if (op == Operation::GaussianBlur) {
            return detail::gaussian_blur_cuda_baseline_impl(
                input, output, config, out_timings);
        }
        if (op == Operation::Sharpen) {
            return detail::sharpen_cuda_baseline_impl(
                input, output, config, out_timings);
        }
        if (op == Operation::Sobel) {
            return detail::sobel_cuda_baseline_impl(input, output, out_timings);
        }
        if (op == Operation::GrayscaleBrightnessContrast) {
            return detail::grayscale_brightness_contrast_cuda_baseline_impl(
                input, output, config, out_timings);
        }
        return Status::Error(
            StatusCode::NotImplemented,
            "Operation '" + to_string(op) + "' on backend '" + to_string(backend) +
                "' is not implemented yet.");
    }

    if (backend == Backend::CudaOptimized) {
        if (op == Operation::Grayscale) {
            return detail::grayscale_cuda_opt_impl(input, output, context, out_timings);
        }
        if (op == Operation::BrightnessContrast) {
            return detail::brightness_contrast_cuda_opt_impl(
                input, output, config, context, out_timings);
        }
        if (op == Operation::GaussianBlur) {
            return detail::gaussian_blur_cuda_opt_impl(
                input, output, config, context, out_timings);
        }
        if (op == Operation::Sharpen) {
            return detail::sharpen_cuda_opt_impl(
                input, output, config, context, out_timings);
        }
        if (op == Operation::Sobel) {
            return detail::sobel_cuda_opt_impl(input, output, context, out_timings);
        }
        if (op == Operation::GrayscaleBrightnessContrast) {
            return detail::grayscale_brightness_contrast_cuda_opt_impl(
                input, output, config, context, out_timings);
        }
    }

    if (backend == Backend::CudaSeparable) {
        if (op == Operation::GaussianBlur) {
            return detail::gaussian_blur_cuda_separable_impl(
                input, output, config, context, out_timings);
        }
        return Status::Error(
            StatusCode::NotImplemented,
            "Operation '" + to_string(op) + "' on backend '" + to_string(backend) +
                "' is not implemented (only gaussian-blur supports separable pass decomposition).");
    }

    if (backend == Backend::CudaShared) {
        if (op == Operation::GaussianBlur) {
            return detail::gaussian_blur_cuda_shared_impl(
                input, output, config, context, out_timings);
        }
        return Status::Error(
            StatusCode::NotImplemented,
            "Operation '" + to_string(op) + "' on backend '" + to_string(backend) +
                "' is not implemented (only gaussian-blur supports shared-memory separable tiles).");
    }

    if (backend == Backend::CudaSobelShared) {
        if (op == Operation::Sobel) {
            return detail::sobel_cuda_shared_impl(
                input, output, config, context, out_timings);
        }
        return Status::Error(
            StatusCode::NotImplemented,
            "Operation '" + to_string(op) + "' on backend '" + to_string(backend) +
                "' is not implemented (only sobel supports shared-memory Sobel tiles).");
    }

    if (backend == Backend::CudaSharpOpt) {
        if (op == Operation::Sharpen) {
            return detail::sharpen_cuda_opt_shared_impl(
                input, output, config, context, out_timings);
        }
        return Status::Error(
            StatusCode::NotImplemented,
            "Operation '" + to_string(op) + "' on backend '" + to_string(backend) +
                "' is not implemented (only sharpen supports optimized fused separable sharpening).");
    }

    if (backend == Backend::CudaPipeline) {
        if (op == Operation::GrayscaleBrightnessContrast) {
            return detail::grayscale_brightness_contrast_cuda_pipeline_impl(
                input, output, config, context, out_timings);
        }
        return Status::Error(
            StatusCode::NotImplemented,
            "Operation '" + to_string(op) + "' on backend '" + to_string(backend) +
                "' is not implemented (only grayscale-brightness-contrast supports pipeline fusion).");
    }

    if (backend == Backend::CudaMatmulOpt) {
        return Status::Error(
            StatusCode::NotImplemented,
            "Operation '" + to_string(op) + "' on backend '" + to_string(backend) +
                "' is not implemented (cuda-matmul-opt supports matrix multiplication via engine::multiply_matrices()).");
    }

    if (backend == Backend::CudaScanBaseline || backend == Backend::CudaScanOpt) {
        return Status::Error(
            StatusCode::NotImplemented,
            "Operation '" + to_string(op) + "' on backend '" + to_string(backend) +
                "' is not implemented (" + to_string(backend) +
                " supports inclusive prefix sum via engine::inclusive_scan()).");
    }

    if (backend == Backend::CudaHistogramBaseline || backend == Backend::CudaHistogramOpt ||
        backend == Backend::CudaHistogramAdvanced) {
        return Status::Error(
            StatusCode::NotImplemented,
            "Operation '" + to_string(op) + "' on backend '" + to_string(backend) +
                "' is not implemented (" + to_string(backend) +
                " supports 256-bin histogram via engine::compute_histogram()).");
    }

    if (backend == Backend::CudaConvolutionBaseline ||
        backend == Backend::CudaConvolutionShared) {
        if (op == Operation::Convolution) {
            ConvolutionConfig conv;
            conv.kernel.width = config.conv_kernel_width;
            conv.kernel.height = config.conv_kernel_height;
            conv.kernel.anchor_x = config.conv_anchor_x;
            conv.kernel.anchor_y = config.conv_anchor_y;
            conv.kernel.weights = config.conv_kernel;
            conv.border_mode = config.conv_border_mode;
            conv.preserve_alpha = config.conv_preserve_alpha;
            if (backend == Backend::CudaConvolutionBaseline) {
                return detail::convolution_cuda_baseline_impl(input, output, conv, out_timings);
            }
            return detail::convolution_cuda_shared_impl(
                input, output, conv, context, out_timings);
        }
        return Status::Error(
            StatusCode::NotImplemented,
            "Operation '" + to_string(op) + "' on backend '" + to_string(backend) +
                "' is not implemented (only 2D convolution supports convolution backends).");
    }

    if (backend == Backend::CudaResizeBaseline || backend == Backend::CudaResizeOpt) {
        if (op == Operation::Resize) {
            ResizeConfig resize_cfg;
            resize_cfg.target_width = config.resize_width;
            resize_cfg.target_height = config.resize_height;
            resize_cfg.interpolation = config.resize_interpolation;
            resize_cfg.preserve_alpha = config.resize_preserve_alpha;
            if (backend == Backend::CudaResizeBaseline) {
                return detail::resize_cuda_baseline_impl(input, output, resize_cfg, out_timings);
            }
            return detail::resize_cuda_opt_impl(
                input, output, resize_cfg, context, out_timings);
        }
        return Status::Error(
            StatusCode::NotImplemented,
            "Operation '" + to_string(op) + "' on backend '" + to_string(backend) +
                "' is not implemented (only resize supports resize backends).");
    }

    (void)output;
    return Status::Error(
        StatusCode::NotImplemented,
        "Operation '" + to_string(op) + "' on backend '" + to_string(backend) +
            "' is not implemented yet.");
}

}  // namespace engine
