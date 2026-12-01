#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "engine/benchmark.hpp"
#include "engine/execution_context.hpp"
#include "engine/types.hpp"

namespace engine {

// Caller-supplied 2D floating-point convolution kernel stored row-major.
// width and height must be positive odd integers.
// anchor_x == -1 resolves to center (width - 1) / 2; anchor_y == -1 resolves
// to center (height - 1) / 2. Explicit anchors must satisfy 0 <= anchor < dim.
struct ConvolutionKernel {
    int width = 3;
    int height = 3;
    int anchor_x = -1;
    int anchor_y = -1;
    std::vector<float> weights;

    int resolved_anchor_x() const noexcept {
        return (anchor_x == -1) ? (width - 1) / 2 : anchor_x;
    }

    int resolved_anchor_y() const noexcept {
        return (anchor_y == -1) ? (height - 1) / 2 : anchor_y;
    }
};

struct ConvolutionConfig {
    ConvolutionKernel kernel;
    BorderMode border_mode = BorderMode::ClampToEdge;
    bool preserve_alpha = true;
};

struct ConvolutionBenchmarkConfig {
    Backend backend = Backend::Cpu;
    ConvolutionConfig convolution{};
    int warmup_iterations = 3;
    int measured_iterations = 10;
    bool enable_pinned_memory = true;
};

struct ConvolutionBenchmarkResult {
    Backend backend = Backend::Cpu;
    BorderMode border_mode = BorderMode::ClampToEdge;
    int width = 0;
    int height = 0;
    int channels = 0;
    int kernel_width = 0;
    int kernel_height = 0;
    int warmup_iterations = 0;
    int measured_iterations = 0;

    TimingStats end_to_end_stats{};
    TimingStats total_stats{};
    TimingStats h2d_stats{};
    TimingStats kernel_stats{};
    TimingStats d2h_stats{};
};

std::string to_string(BorderMode mode);
std::optional<BorderMode> parse_border_mode(const std::string& text);

// Validates kernel dimensions (positive, odd), overflow-safe element count,
// anchor bounds, and finite floating-point weights.
Status validate_convolution_kernel(const ConvolutionKernel& kernel);

// Kernel builders for standard tests, CLI defaults, and deterministic benchmarks.
Status make_identity_kernel(int width, int height, ConvolutionKernel& out_kernel);
Status make_box_kernel(int width, int height, ConvolutionKernel& out_kernel);
Status make_sharpen_kernel(ConvolutionKernel& out_kernel);
Status make_deterministic_convolution_kernel(int width,
                                             int height,
                                             ConvolutionKernel& out_kernel);

// Applies true 2D discrete convolution:
//   (I * K)[y, x] = sum_{ky=0..kh-1} sum_{kx=0..kw-1}
//       K[ky, kx] * I_border[y + anchor_y - ky, x + anchor_x - kx]
// Produces same dimensions, channel count, and uint8 output with float
// accumulation, [0, 255] clamping, round-to-nearest integer conversion, and
// exact BGRA alpha preservation when config.preserve_alpha is true.
// Supports Backend::Cpu, Backend::CudaConvolutionBaseline, and
// Backend::CudaConvolutionShared.
Status convolve_2d(const ImageBuffer& input,
                   ImageBuffer& output,
                   const ConvolutionConfig& config,
                   Backend backend = Backend::Cpu,
                   GpuTimings* out_timings = nullptr);

Status convolve_2d(const ImageBuffer& input,
                   ImageBuffer& output,
                   const ConvolutionConfig& config,
                   Backend backend,
                   ExecutionContext& context,
                   GpuTimings* out_timings = nullptr);

Status run_convolution_benchmark(const ImageBuffer& input,
                                 const ConvolutionBenchmarkConfig& config,
                                 ConvolutionBenchmarkResult& out_result);

std::string format_convolution_csv_header();
std::string format_convolution_csv_row(const ConvolutionBenchmarkResult& result);
Status write_convolution_benchmarks_csv(
    const std::string& path,
    const std::vector<ConvolutionBenchmarkResult>& results);

}  // namespace engine
