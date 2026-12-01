#pragma once

#include "engine/convolution.hpp"
#include "engine/execution_context.hpp"
#include "engine/histogram.hpp"
#include "engine/matrix.hpp"
#include "engine/reduction.hpp"
#include "engine/resize.hpp"
#include "engine/scan.hpp"
#include "engine/types.hpp"

namespace engine::detail {

// Implemented by src/cuda/cuda_ops.cu (ENABLE_CUDA=ON)
// or src/cuda/cuda_ops_stub.cpp (ENABLE_CUDA=OFF).
Status grayscale_cuda_baseline_impl(const ImageBuffer& input,
                                    ImageBuffer& output,
                                    GpuTimings* out_timings);

Status brightness_contrast_cuda_baseline_impl(const ImageBuffer& input,
                                              ImageBuffer& output,
                                              const FilterConfig& config,
                                              GpuTimings* out_timings);

Status gaussian_blur_cuda_baseline_impl(const ImageBuffer& input,
                                        ImageBuffer& output,
                                        const FilterConfig& config,
                                        GpuTimings* out_timings);

Status sharpen_cuda_baseline_impl(const ImageBuffer& input,
                                  ImageBuffer& output,
                                  const FilterConfig& config,
                                  GpuTimings* out_timings);

Status sobel_cuda_baseline_impl(const ImageBuffer& input,
                                ImageBuffer& output,
                                GpuTimings* out_timings);

Status grayscale_cuda_opt_impl(const ImageBuffer& input,
                               ImageBuffer& output,
                               ExecutionContext& context,
                               GpuTimings* out_timings);

Status brightness_contrast_cuda_opt_impl(const ImageBuffer& input,
                                         ImageBuffer& output,
                                         const FilterConfig& config,
                                         ExecutionContext& context,
                                         GpuTimings* out_timings);

Status gaussian_blur_cuda_opt_impl(const ImageBuffer& input,
                                     ImageBuffer& output,
                                     const FilterConfig& config,
                                     ExecutionContext& context,
                                     GpuTimings* out_timings);

Status sharpen_cuda_opt_impl(const ImageBuffer& input,
                               ImageBuffer& output,
                               const FilterConfig& config,
                               ExecutionContext& context,
                               GpuTimings* out_timings);

Status sobel_cuda_opt_impl(const ImageBuffer& input,
                           ImageBuffer& output,
                           ExecutionContext& context,
                           GpuTimings* out_timings);

Status gaussian_blur_cuda_separable_impl(const ImageBuffer& input,
                                           ImageBuffer& output,
                                           const FilterConfig& config,
                                           ExecutionContext& context,
                                           GpuTimings* out_timings);

Status gaussian_blur_cuda_shared_impl(const ImageBuffer& input,
                                        ImageBuffer& output,
                                        const FilterConfig& config,
                                        ExecutionContext& context,
                                        GpuTimings* out_timings);

Status sobel_cuda_shared_impl(const ImageBuffer& input,
                              ImageBuffer& output,
                              const FilterConfig& config,
                              ExecutionContext& context,
                              GpuTimings* out_timings);

Status sharpen_cuda_opt_shared_impl(const ImageBuffer& input,
                                    ImageBuffer& output,
                                    const FilterConfig& config,
                                    ExecutionContext& context,
                                    GpuTimings* out_timings);

Status grayscale_brightness_contrast_cuda_baseline_impl(const ImageBuffer& input,
                                                        ImageBuffer& output,
                                                        const FilterConfig& config,
                                                        GpuTimings* out_timings);

Status grayscale_brightness_contrast_cuda_opt_impl(const ImageBuffer& input,
                                                   ImageBuffer& output,
                                                   const FilterConfig& config,
                                                   ExecutionContext& context,
                                                   GpuTimings* out_timings);

Status grayscale_brightness_contrast_cuda_pipeline_impl(const ImageBuffer& input,
                                                        ImageBuffer& output,
                                                        const FilterConfig& config,
                                                        ExecutionContext& context,
                                                        GpuTimings* out_timings);

Status reduce_cuda_baseline_impl(const float* data,
                                 std::size_t count,
                                 ReductionResult& out_result,
                                 GpuTimings* out_timings);

Status reduce_cuda_opt_impl(const float* data,
                            std::size_t count,
                            ReductionResult& out_result,
                            ExecutionContext& context,
                            GpuTimings* out_timings);

Status matmul_cuda_baseline_impl(const MatrixBuffer& a,
                                 const MatrixBuffer& b,
                                 MatrixBuffer& c,
                                 GpuTimings* out_timings);

Status matmul_cuda_opt_impl(const MatrixBuffer& a,
                            const MatrixBuffer& b,
                            MatrixBuffer& c,
                            ExecutionContext& context,
                            GpuTimings* out_timings);

Status scan_cuda_baseline_impl(const std::int32_t* input,
                               std::size_t count,
                               std::vector<std::int32_t>& output,
                               GpuTimings* out_timings);

Status scan_cuda_opt_impl(const std::int32_t* input,
                          std::size_t count,
                          std::vector<std::int32_t>& output,
                          ExecutionContext& context,
                          GpuTimings* out_timings);

Status histogram_cuda_baseline_impl(const std::uint8_t* data,
                                    std::size_t count,
                                    std::vector<std::uint64_t>& out_bins,
                                    GpuTimings* out_timings);

Status histogram_cuda_opt_impl(const std::uint8_t* data,
                               std::size_t count,
                               std::vector<std::uint64_t>& out_bins,
                               ExecutionContext& context,
                               GpuTimings* out_timings);

Status histogram_cuda_advanced_impl(const std::uint8_t* data,
                                    std::size_t count,
                                    std::vector<std::uint64_t>& out_bins,
                                    ExecutionContext& context,
                                    GpuTimings* out_timings);

Status convolution_cuda_baseline_impl(const ImageBuffer& input,
                                      ImageBuffer& output,
                                      const ConvolutionConfig& config,
                                      GpuTimings* out_timings);

Status convolution_cuda_shared_impl(const ImageBuffer& input,
                                    ImageBuffer& output,
                                    const ConvolutionConfig& config,
                                    ExecutionContext& context,
                                    GpuTimings* out_timings);

Status resize_cuda_baseline_impl(const ImageBuffer& input,
                                 ImageBuffer& output,
                                 const ResizeConfig& config,
                                 GpuTimings* out_timings);

Status resize_cuda_opt_impl(const ImageBuffer& input,
                            ImageBuffer& output,
                            const ResizeConfig& config,
                            ExecutionContext& context,
                            GpuTimings* out_timings);

}  // namespace engine::detail
