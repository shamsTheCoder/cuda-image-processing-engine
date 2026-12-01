#pragma once

#include "engine/types.hpp"

namespace engine {
struct ConvolutionConfig;
struct MatrixBuffer;
struct ReductionResult;
struct ResizeConfig;
}  // namespace engine

namespace engine::cpu {

// Converts a BGR/BGRA image to grayscale using ITU-R BT.601 luminance.
// Single-channel inputs pass through unchanged, 3-channel BGR inputs produce a
// 1-channel image, and 4-channel BGRA inputs produce a 4-channel grayscale
// image with the original alpha channel preserved.
Status grayscale(const ImageBuffer& input, ImageBuffer& output);

// Adjusts brightness and contrast using:
//   output = clamp((input - 128) * contrast + 128 + brightness, 0, 255)
// Supports 1-channel, 3-channel BGR, and 4-channel BGRA (preserving alpha).
// Requires finite non-negative contrast_alpha and finite brightness_beta.
Status brightness_contrast(const ImageBuffer& input,
                           ImageBuffer& output,
                           const FilterConfig& config);

// Applies 2D Gaussian blur using clamp-to-edge boundaries and normalized Gaussian
// weights. Supports 1-channel, 3-channel BGR, and 4-channel BGRA (preserving alpha).
Status gaussian_blur(const ImageBuffer& input,
                     ImageBuffer& output,
                     const FilterConfig& config);

// Sharpens an image using unsharp masking:
//   output = clamp(original + amount * (original - blurred), 0, 255)
// Supports 1-channel, 3-channel BGR, and 4-channel BGRA (preserving alpha).
Status sharpen(const ImageBuffer& input,
               ImageBuffer& output,
               const FilterConfig& config);

// Computes 3x3 Sobel edge magnitude with clamp-to-edge boundaries.
// Supports 1-channel, 3-channel BGR, and 4-channel BGRA (converted to BT.601
// luminance while ignoring alpha). Always outputs a 1-channel edge map.
Status sobel(const ImageBuffer& input, ImageBuffer& output);

// Executes sequential grayscale conversion (BT.601) followed by brightness and
// contrast adjustment as the CPU reference pipeline.
Status grayscale_brightness_contrast(const ImageBuffer& input,
                                     ImageBuffer& output,
                                     const FilterConfig& config);

// Computes sum and arithmetic average over count floating-point elements in
// double precision as the CPU reference reduction.
Status reduce_sum_average(const float* data,
                          std::size_t count,
                          ReductionResult& out_result);

// Computes row-major matrix multiplication output = a * b on CPU.
Status matmul(const MatrixBuffer& a, const MatrixBuffer& b, MatrixBuffer& output);

// Computes inclusive prefix sum of count int32_t elements with signed overflow
// detection using 64-bit internal accumulation.
Status inclusive_scan(const std::int32_t* data,
                      std::size_t count,
                      std::vector<std::int32_t>& output);

// Computes a 256-bin histogram of count uint8_t elements into 256 uint64_t bins.
Status histogram(const std::uint8_t* data,
                 std::size_t count,
                 std::vector<std::uint64_t>& out_bins);

// Computes true 2D discrete convolution of an HWC uint8_t image with an
// arbitrary odd rectangular floating-point kernel, configurable anchor, and border mode.
Status convolution(const ImageBuffer& input,
                   ImageBuffer& output,
                   const ConvolutionConfig& config);

// Resizes an HWC uint8_t image using Nearest, Bilinear, or Catmull-Rom Bicubic
// (a = -0.5) interpolation with half-pixel center mapping and clamp-to-edge bounds.
Status resize(const ImageBuffer& input,
              ImageBuffer& output,
              const ResizeConfig& config);

}  // namespace engine::cpu
