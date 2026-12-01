#pragma once

#include <optional>
#include <string>
#include <vector>

#include "engine/benchmark.hpp"
#include "engine/execution_context.hpp"
#include "engine/types.hpp"

namespace engine {

// Configuration for 2D spatial image resizing.
// target_width and target_height must be positive integers.
// Half-pixel center coordinate mapping aligns source and destination pixel centers:
//   src = (dst + 0.5f) * (src_dim / dst_dim) - 0.5f
// with clamp-to-edge boundaries.
// On 4-channel BGRA images:
// - preserve_alpha == false (default): interpolates all four channels uniformly.
// - preserve_alpha == true: interpolates B, G, R and samples alpha via nearest-neighbor.
struct ResizeConfig {
    int target_width = 0;
    int target_height = 0;
    InterpolationMode interpolation = InterpolationMode::Bilinear;
    bool preserve_alpha = false;
};

struct ResizeBenchmarkConfig {
    Backend backend = Backend::Cpu;
    ResizeConfig resize{};
    int warmup_iterations = 3;
    int measured_iterations = 10;
    bool enable_pinned_memory = true;
};

struct ResizeBenchmarkResult {
    Backend backend = Backend::Cpu;
    InterpolationMode interpolation = InterpolationMode::Bilinear;
    int src_width = 0;
    int src_height = 0;
    int dst_width = 0;
    int dst_height = 0;
    int channels = 0;
    int warmup_iterations = 0;
    int measured_iterations = 0;

    TimingStats end_to_end_stats{};
    TimingStats total_stats{};
    TimingStats h2d_stats{};
    TimingStats kernel_stats{};
    TimingStats kernel_horizontal_stats{};
    TimingStats kernel_vertical_stats{};
    TimingStats d2h_stats{};
};

std::string to_string(InterpolationMode mode);
std::optional<InterpolationMode> parse_interpolation_mode(const std::string& text);

// Validates target dimensions, overflow-safe output byte size (and intermediate
// FP32 buffer size for separable bicubic), and supported interpolation mode.
Status validate_resize_config(const ImageBuffer& input, const ResizeConfig& config);

// Resizes an HWC uint8 image using Nearest, Bilinear, or Catmull-Rom Bicubic (a = -0.5)
// interpolation. Supports Backend::Cpu, Backend::CudaResizeBaseline, and
// Backend::CudaResizeOpt.
Status resize_image(const ImageBuffer& input,
                    ImageBuffer& output,
                    const ResizeConfig& config,
                    Backend backend = Backend::Cpu,
                    GpuTimings* out_timings = nullptr);

Status resize_image(const ImageBuffer& input,
                    ImageBuffer& output,
                    const ResizeConfig& config,
                    Backend backend,
                    ExecutionContext& context,
                    GpuTimings* out_timings = nullptr);

Status run_resize_benchmark(const ImageBuffer& input,
                            const ResizeBenchmarkConfig& config,
                            ResizeBenchmarkResult& out_result);

std::string format_resize_csv_header();
std::string format_resize_csv_row(const ResizeBenchmarkResult& result);
Status write_resize_benchmarks_csv(const std::string& path,
                                   const std::vector<ResizeBenchmarkResult>& results);

}  // namespace engine
