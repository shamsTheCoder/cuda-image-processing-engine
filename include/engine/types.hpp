#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace engine {

enum class Backend {
    Cpu,
    CudaBaseline,
    CudaOptimized,
    CudaSeparable,
    CudaShared,
    CudaSobelShared,
    CudaSharpOpt,
    CudaPipeline,
    CudaMatmulOpt,
    CudaScanBaseline,
    CudaScanOpt,
    CudaHistogramBaseline,
    CudaHistogramOpt,
    CudaHistogramAdvanced,
    CudaConvolutionBaseline,
    CudaConvolutionShared,
    CudaResizeBaseline,
    CudaResizeOpt,
};

enum class BorderMode {
    ClampToEdge,
    Zero,
    Reflect,
};

enum class InterpolationMode {
    Nearest,
    Bilinear,
    Bicubic,
};

enum class GaussianTileConfig {
    Auto,
    Tile16x16,
    Tile32x8,
    Tile32x16,
};

using TileConfig = GaussianTileConfig;

enum class Operation {
    Grayscale,
    GaussianBlur,
    Sharpen,
    Sobel,
    BrightnessContrast,
    GrayscaleBrightnessContrast,
    Reduction,
    MatrixMultiply,
    Scan,
    Histogram,
    Convolution,
    Resize,
};

enum class StatusCode {
    Ok = 0,
    InvalidArgument,
    BackendUnavailable,
    CudaRuntimeError,
    NotImplemented,
    IoError,
};

struct Status {
    StatusCode code = StatusCode::Ok;
    std::string message;

    bool ok() const noexcept { return code == StatusCode::Ok; }

    static Status Ok() { return Status{StatusCode::Ok, ""}; }

    static Status Error(StatusCode code, std::string message) {
        return Status{code, std::move(message)};
    }
};

struct DeviceInfo {
    int index = -1;
    std::string name;
    std::size_t total_global_mem_bytes = 0;
    int compute_major = 0;
    int compute_minor = 0;
    int multi_processor_count = 0;
};

// Contiguous row-major HWC uint8 image buffer (no CUDA header dependencies).
struct ImageBuffer {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::vector<std::uint8_t> data;

    bool empty() const noexcept { return data.empty() || width <= 0 || height <= 0; }

    std::size_t pixel_count() const noexcept {
        if (width <= 0 || height <= 0) {
            return 0;
        }
        return static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    }

    std::size_t byte_size() const noexcept {
        if (channels <= 0) {
            return 0;
        }
        return pixel_count() * static_cast<std::size_t>(channels);
    }

    bool is_valid() const noexcept {
        if (width <= 0 || height <= 0) {
            return false;
        }
        if (channels != 1 && channels != 3 && channels != 4) {
            return false;
        }
        const std::size_t max_size = std::numeric_limits<std::size_t>::max();
        const auto w = static_cast<std::size_t>(width);
        const auto h = static_cast<std::size_t>(height);
        const auto c = static_cast<std::size_t>(channels);
        if (w > max_size / h) {
            return false;
        }
        const std::size_t pixels = w * h;
        if (pixels > max_size / c) {
            return false;
        }
        return data.size() == pixels * c;
    }

    static Status create(int width, int height, int channels, ImageBuffer& out) {
        if (width <= 0 || height <= 0) {
            return Status::Error(StatusCode::InvalidArgument,
                                 "Image dimensions must be positive.");
        }
        if (channels != 1 && channels != 3 && channels != 4) {
            return Status::Error(StatusCode::InvalidArgument,
                                 "Supported channel counts are 1, 3, and 4.");
        }
        const std::size_t max_size = std::numeric_limits<std::size_t>::max();
        const auto w = static_cast<std::size_t>(width);
        const auto h = static_cast<std::size_t>(height);
        const auto c = static_cast<std::size_t>(channels);
        if (w > max_size / h || (w * h) > max_size / c) {
            return Status::Error(StatusCode::InvalidArgument,
                                 "Image byte size overflows std::size_t.");
        }
        out.width = width;
        out.height = height;
        out.channels = channels;
        out.data.assign(w * h * c, 0);
        return Status::Ok();
    }
};

struct FilterConfig {
    int gaussian_kernel_size = 5;
    float gaussian_sigma = 1.0f;
    GaussianTileConfig gaussian_tile = GaussianTileConfig::Auto;
    TileConfig sobel_tile = TileConfig::Auto;
    TileConfig sharpen_tile = TileConfig::Auto;
    float sharpen_strength = 1.0f;
    float contrast_alpha = 1.0f;
    float brightness_beta = 0.0f;

    // General 2D convolution parameters (used when Operation::Convolution is dispatched).
    int conv_kernel_width = 3;
    int conv_kernel_height = 3;
    int conv_anchor_x = -1;
    int conv_anchor_y = -1;
    BorderMode conv_border_mode = BorderMode::ClampToEdge;
    bool conv_preserve_alpha = true;
    std::vector<float> conv_kernel;

    // Image resize parameters (used when Operation::Resize is dispatched).
    int resize_width = 0;
    int resize_height = 0;
    InterpolationMode resize_interpolation = InterpolationMode::Bilinear;
    bool resize_preserve_alpha = false;
};

struct GpuTimings {
    float h2d_ms = 0.0f;
    float kernel_ms = 0.0f;
    float kernel_horizontal_ms = 0.0f;
    float kernel_vertical_ms = 0.0f;
    float d2h_ms = 0.0f;
    float total_ms = 0.0f;
};

std::string to_string(Backend backend);
std::string to_string(Operation op);
std::string to_string(StatusCode code);
std::string to_string(GaussianTileConfig tile);

std::optional<Backend> parse_backend(const std::string& text);
std::optional<Operation> parse_operation(const std::string& text);
std::optional<GaussianTileConfig> parse_gaussian_tile(const std::string& text);

}  // namespace engine
