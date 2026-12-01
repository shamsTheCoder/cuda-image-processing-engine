#include "common/cuda_ops_internal.hpp"

#include <memory>

namespace engine {

struct ExecutionContext::Impl {};

ExecutionContext::ExecutionContext(ExecutionContextOptions options)
    : options_(options), impl_(std::make_unique<Impl>()) {}

ExecutionContext::~ExecutionContext() = default;
ExecutionContext::ExecutionContext(ExecutionContext&&) noexcept = default;
ExecutionContext& ExecutionContext::operator=(ExecutionContext&&) noexcept = default;

const ExecutionContextOptions& ExecutionContext::options() const noexcept {
    return options_;
}

Status ExecutionContext::reset() {
    return Status::Ok();
}

bool ExecutionContext::is_initialized() const noexcept {
    return false;
}

std::size_t ExecutionContext::device_input_capacity_bytes() const noexcept {
    return 0;
}

std::size_t ExecutionContext::device_output_capacity_bytes() const noexcept {
    return 0;
}

std::size_t ExecutionContext::device_intermediate_capacity_bytes() const noexcept {
    return 0;
}

std::size_t ExecutionContext::device_weights_capacity_bytes() const noexcept {
    return 0;
}

std::size_t ExecutionContext::pinned_input_capacity_bytes() const noexcept {
    return 0;
}

std::size_t ExecutionContext::pinned_output_capacity_bytes() const noexcept {
    return 0;
}

std::size_t ExecutionContext::device_alloc_count() const noexcept {
    return 0;
}

std::size_t ExecutionContext::pinned_alloc_count() const noexcept {
    return 0;
}

std::size_t ExecutionContext::stream_create_count() const noexcept {
    return 0;
}

bool ExecutionContext::last_used_pinned_input() const noexcept {
    return false;
}

bool ExecutionContext::last_used_pinned_output() const noexcept {
    return false;
}

}  // namespace engine

namespace engine::detail {

namespace {

Status cuda_disabled_error() {
    return Status::Error(
        StatusCode::BackendUnavailable,
        "CUDA backend is disabled in this build (ENABLE_CUDA=OFF). "
        "Compile on an NVIDIA CUDA environment with -DENABLE_CUDA=ON.");
}

}  // namespace

Status grayscale_cuda_baseline_impl(const ImageBuffer& /*input*/,
                                    ImageBuffer& /*output*/,
                                    GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status brightness_contrast_cuda_baseline_impl(const ImageBuffer& /*input*/,
                                              ImageBuffer& /*output*/,
                                              const FilterConfig& /*config*/,
                                              GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status gaussian_blur_cuda_baseline_impl(const ImageBuffer& /*input*/,
                                        ImageBuffer& /*output*/,
                                        const FilterConfig& /*config*/,
                                        GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status sharpen_cuda_baseline_impl(const ImageBuffer& /*input*/,
                                  ImageBuffer& /*output*/,
                                  const FilterConfig& /*config*/,
                                  GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status sobel_cuda_baseline_impl(const ImageBuffer& /*input*/,
                                ImageBuffer& /*output*/,
                                GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status grayscale_cuda_opt_impl(const ImageBuffer& /*input*/,
                               ImageBuffer& /*output*/,
                               ExecutionContext& /*context*/,
                               GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status brightness_contrast_cuda_opt_impl(const ImageBuffer& /*input*/,
                                         ImageBuffer& /*output*/,
                                         const FilterConfig& /*config*/,
                                         ExecutionContext& /*context*/,
                                         GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status gaussian_blur_cuda_opt_impl(const ImageBuffer& /*input*/,
                                     ImageBuffer& /*output*/,
                                     const FilterConfig& /*config*/,
                                     ExecutionContext& /*context*/,
                                     GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status sharpen_cuda_opt_impl(const ImageBuffer& /*input*/,
                               ImageBuffer& /*output*/,
                               const FilterConfig& /*config*/,
                               ExecutionContext& /*context*/,
                               GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status sobel_cuda_opt_impl(const ImageBuffer& /*input*/,
                           ImageBuffer& /*output*/,
                           ExecutionContext& /*context*/,
                           GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status gaussian_blur_cuda_separable_impl(const ImageBuffer& /*input*/,
                                           ImageBuffer& /*output*/,
                                           const FilterConfig& /*config*/,
                                           ExecutionContext& /*context*/,
                                           GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status gaussian_blur_cuda_shared_impl(const ImageBuffer& /*input*/,
                                        ImageBuffer& /*output*/,
                                        const FilterConfig& /*config*/,
                                        ExecutionContext& /*context*/,
                                        GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status sobel_cuda_shared_impl(const ImageBuffer& /*input*/,
                              ImageBuffer& /*output*/,
                              const FilterConfig& /*config*/,
                              ExecutionContext& /*context*/,
                              GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status sharpen_cuda_opt_shared_impl(const ImageBuffer& /*input*/,
                                    ImageBuffer& /*output*/,
                                    const FilterConfig& /*config*/,
                                    ExecutionContext& /*context*/,
                                    GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status grayscale_brightness_contrast_cuda_baseline_impl(const ImageBuffer& /*input*/,
                                                        ImageBuffer& /*output*/,
                                                        const FilterConfig& /*config*/,
                                                        GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status grayscale_brightness_contrast_cuda_opt_impl(const ImageBuffer& /*input*/,
                                                   ImageBuffer& /*output*/,
                                                   const FilterConfig& /*config*/,
                                                   ExecutionContext& /*context*/,
                                                   GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status grayscale_brightness_contrast_cuda_pipeline_impl(const ImageBuffer& /*input*/,
                                                        ImageBuffer& /*output*/,
                                                        const FilterConfig& /*config*/,
                                                        ExecutionContext& /*context*/,
                                                        GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status reduce_cuda_baseline_impl(const float* /*data*/,
                                 std::size_t /*count*/,
                                 ReductionResult& /*out_result*/,
                                 GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status reduce_cuda_opt_impl(const float* /*data*/,
                            std::size_t /*count*/,
                            ReductionResult& /*out_result*/,
                            ExecutionContext& /*context*/,
                            GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status matmul_cuda_baseline_impl(const MatrixBuffer& /*a*/,
                                 const MatrixBuffer& /*b*/,
                                 MatrixBuffer& /*c*/,
                                 GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status matmul_cuda_opt_impl(const MatrixBuffer& /*a*/,
                            const MatrixBuffer& /*b*/,
                            MatrixBuffer& /*c*/,
                            ExecutionContext& /*context*/,
                            GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status scan_cuda_baseline_impl(const std::int32_t* /*input*/,
                               std::size_t /*count*/,
                               std::vector<std::int32_t>& /*output*/,
                               GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status scan_cuda_opt_impl(const std::int32_t* /*input*/,
                          std::size_t /*count*/,
                          std::vector<std::int32_t>& /*output*/,
                          ExecutionContext& /*context*/,
                          GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status histogram_cuda_baseline_impl(const std::uint8_t* /*data*/,
                                    std::size_t /*count*/,
                                    std::vector<std::uint64_t>& /*out_bins*/,
                                    GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status histogram_cuda_opt_impl(const std::uint8_t* /*data*/,
                               std::size_t /*count*/,
                               std::vector<std::uint64_t>& /*out_bins*/,
                               ExecutionContext& /*context*/,
                               GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status histogram_cuda_advanced_impl(const std::uint8_t* /*data*/,
                                    std::size_t /*count*/,
                                    std::vector<std::uint64_t>& /*out_bins*/,
                                    ExecutionContext& /*context*/,
                                    GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status convolution_cuda_baseline_impl(const ImageBuffer& /*input*/,
                                      ImageBuffer& /*output*/,
                                      const ConvolutionConfig& /*config*/,
                                      GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status convolution_cuda_shared_impl(const ImageBuffer& /*input*/,
                                    ImageBuffer& /*output*/,
                                    const ConvolutionConfig& /*config*/,
                                    ExecutionContext& /*context*/,
                                    GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status resize_cuda_baseline_impl(const ImageBuffer& /*input*/,
                                 ImageBuffer& /*output*/,
                                 const ResizeConfig& /*config*/,
                                 GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

Status resize_cuda_opt_impl(const ImageBuffer& /*input*/,
                            ImageBuffer& /*output*/,
                            const ResizeConfig& /*config*/,
                            ExecutionContext& /*context*/,
                            GpuTimings* /*out_timings*/) {
    return cuda_disabled_error();
}

}  // namespace engine::detail
