#include "common/cuda_ops_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "cuda/include/cuda_check.cuh"
#include "cuda/include/cuda_stream.cuh"
#include "cuda/include/device_buffer.cuh"
#include "cuda/include/gpu_timer.cuh"
#include "cuda/include/pinned_buffer.cuh"
#include "engine/convolution.hpp"
#include "engine/filter_kernels.hpp"
#include "engine/resize.hpp"

namespace engine::cuda {

Status launch_grayscale_bgr_baseline(const std::uint8_t* d_input,
                                     std::uint8_t* d_output,
                                     int width,
                                     int height,
                                     cudaStream_t stream = nullptr);

Status launch_brightness_contrast_baseline(const std::uint8_t* d_input,
                                           std::uint8_t* d_output,
                                           int width,
                                           int height,
                                           int channels,
                                           float contrast,
                                           float brightness,
                                           cudaStream_t stream = nullptr);

Status launch_gaussian_blur_baseline(const std::uint8_t* d_input,
                                     std::uint8_t* d_output,
                                     const float* d_weights,
                                     int width,
                                     int height,
                                     int channels,
                                     int kernel_size,
                                     cudaStream_t stream = nullptr);

Status launch_sharpen_baseline(const std::uint8_t* d_input,
                               std::uint8_t* d_output,
                               const float* d_weights,
                               int width,
                               int height,
                               int channels,
                               int kernel_size,
                               float amount,
                               cudaStream_t stream = nullptr);

Status launch_sobel_baseline(const std::uint8_t* d_input,
                             std::uint8_t* d_output,
                             int width,
                             int height,
                             int channels,
                             cudaStream_t stream = nullptr);

Status launch_gaussian_blur_horizontal(const std::uint8_t* d_input,
                                       float* d_intermediate,
                                       const float* d_weights_1d,
                                       int width,
                                       int height,
                                       int channels,
                                       int kernel_size,
                                       cudaStream_t stream = nullptr);

Status launch_gaussian_blur_vertical(const float* d_intermediate,
                                     const std::uint8_t* d_input,
                                     std::uint8_t* d_output,
                                     const float* d_weights_1d,
                                     int width,
                                     int height,
                                     int channels,
                                     int kernel_size,
                                     cudaStream_t stream = nullptr);

Status launch_gaussian_blur_horizontal_shared(const std::uint8_t* d_input,
                                              float* d_intermediate,
                                              const float* d_weights_1d,
                                              int width,
                                              int height,
                                              int channels,
                                              int kernel_size,
                                              GaussianTileConfig tile_config,
                                              cudaStream_t stream = nullptr);

Status launch_gaussian_blur_vertical_shared(const float* d_intermediate,
                                            const std::uint8_t* d_input,
                                            std::uint8_t* d_output,
                                            const float* d_weights_1d,
                                            int width,
                                            int height,
                                            int channels,
                                            int kernel_size,
                                            GaussianTileConfig tile_config,
                                            cudaStream_t stream = nullptr);

Status launch_sobel_shared(const std::uint8_t* d_input,
                           std::uint8_t* d_output,
                           int width,
                           int height,
                           int channels,
                           TileConfig tile_config,
                           cudaStream_t stream = nullptr);

Status launch_sharpen_horizontal_shared(const std::uint8_t* d_input,
                                        float* d_intermediate,
                                        const float* d_weights_1d,
                                        int width,
                                        int height,
                                        int channels,
                                        int kernel_size,
                                        TileConfig tile_config,
                                        cudaStream_t stream = nullptr);

Status launch_sharpen_vertical_fused_shared(const float* d_intermediate,
                                            const std::uint8_t* d_input,
                                            std::uint8_t* d_output,
                                            const float* d_weights_1d,
                                            int width,
                                            int height,
                                            int channels,
                                            int kernel_size,
                                            float amount,
                                            TileConfig tile_config,
                                            cudaStream_t stream = nullptr);

Status launch_grayscale_brightness_contrast_fused(const std::uint8_t* d_input,
                                                  std::uint8_t* d_output,
                                                  int width,
                                                  int height,
                                                  int channels,
                                                  float contrast,
                                                  float brightness,
                                                  cudaStream_t stream = nullptr);

std::size_t reduction_baseline_stage1_blocks(std::size_t count);
std::size_t reduction_opt_stage1_blocks(std::size_t count);

Status launch_reduce_sum_baseline(const float* d_input,
                                  float* d_scratch_a,
                                  float* d_scratch_b,
                                  std::size_t count,
                                  const float** out_device_result,
                                  cudaStream_t stream = nullptr);

Status launch_reduce_sum_opt(const float* d_input,
                             float* d_scratch_a,
                             float* d_scratch_b,
                             std::size_t count,
                             const float** out_device_result,
                             cudaStream_t stream = nullptr);

Status launch_matmul_baseline(const float* d_a,
                              const float* d_b,
                              float* d_c,
                              int m,
                              int k,
                              int n,
                              cudaStream_t stream = nullptr);

Status launch_matmul_tiled(const float* d_a,
                           const float* d_b,
                           float* d_c,
                           int m,
                           int k,
                           int n,
                           cudaStream_t stream = nullptr);

std::size_t scan_baseline_scratch64_required(std::size_t count);

Status launch_inclusive_scan_baseline(const std::int32_t* d_input,
                                      long long* d_local64,
                                      long long* d_scratch64,
                                      std::int32_t* d_output,
                                      int* d_overflow_flag,
                                      std::size_t count,
                                      cudaStream_t stream = nullptr);

std::size_t scan_opt_scratch64_required(std::size_t count);

Status launch_inclusive_scan_opt(const std::int32_t* d_input,
                                 long long* d_local64,
                                 long long* d_scratch64,
                                 std::int32_t* d_output,
                                 int* d_overflow_flag,
                                 std::size_t count,
                                 cudaStream_t stream = nullptr);

Status launch_histogram_baseline(const std::uint8_t* d_input,
                                 unsigned long long* d_bins,
                                 std::size_t count,
                                 cudaStream_t stream = nullptr);

Status launch_histogram_opt(const std::uint8_t* d_input,
                            unsigned long long* d_bins,
                            std::size_t count,
                            cudaStream_t stream = nullptr);

Status launch_histogram_advanced(const std::uint8_t* d_input,
                                 unsigned long long* d_bins,
                                 std::size_t count,
                                 cudaStream_t stream = nullptr);

Status launch_convolution_baseline(const std::uint8_t* d_input,
                                   std::uint8_t* d_output,
                                   const float* d_weights,
                                   int width,
                                   int height,
                                   int channels,
                                   int kernel_width,
                                   int kernel_height,
                                   int anchor_x,
                                   int anchor_y,
                                   BorderMode border_mode,
                                   bool preserve_alpha,
                                   cudaStream_t stream = nullptr);

Status launch_convolution_shared(const std::uint8_t* d_input,
                                 std::uint8_t* d_output,
                                 const float* d_weights,
                                 int width,
                                 int height,
                                 int channels,
                                 int kernel_width,
                                 int kernel_height,
                                 int anchor_x,
                                 int anchor_y,
                                 BorderMode border_mode,
                                 bool preserve_alpha,
                                 cudaStream_t stream = nullptr);

Status launch_resize_baseline(const std::uint8_t* d_input,
                              std::uint8_t* d_output,
                              int src_w,
                              int src_h,
                              int dst_w,
                              int dst_h,
                              int channels,
                              InterpolationMode mode,
                              bool preserve_alpha,
                              cudaStream_t stream = nullptr);

Status launch_resize_opt_single_pass(const std::uint8_t* d_input,
                                     std::uint8_t* d_output,
                                     int src_w,
                                     int src_h,
                                     int dst_w,
                                     int dst_h,
                                     int channels,
                                     InterpolationMode mode,
                                     bool preserve_alpha,
                                     cudaStream_t stream = nullptr);

Status launch_resize_bicubic_horiz_opt(const std::uint8_t* d_input,
                                       float* d_intermediate,
                                       int src_w,
                                       int src_h,
                                       int dst_w,
                                       int channels,
                                       bool preserve_alpha,
                                       cudaStream_t stream = nullptr);

Status launch_resize_bicubic_vert_opt(const float* d_intermediate,
                                      const std::uint8_t* d_input,
                                      std::uint8_t* d_output,
                                      int src_w,
                                      int src_h,
                                      int dst_w,
                                      int dst_h,
                                      int channels,
                                      bool preserve_alpha,
                                      cudaStream_t stream = nullptr);

}  // namespace engine::cuda

namespace engine {

struct ExecutionContext::Impl {
    cuda::CudaStream stream;
    cuda::DeviceBuffer<std::uint8_t> d_input;
    cuda::DeviceBuffer<std::uint8_t> d_output;
    cuda::DeviceBuffer<float> d_intermediate;
    cuda::DeviceBuffer<float> d_weights;
    cuda::DeviceBuffer<float> d_reduction_in;
    cuda::DeviceBuffer<float> d_reduction_scratch_a;
    cuda::DeviceBuffer<float> d_reduction_scratch_b;
    cuda::DeviceBuffer<float> d_matmul_a;
    cuda::DeviceBuffer<float> d_matmul_b;
    cuda::DeviceBuffer<float> d_matmul_c;
    cuda::DeviceBuffer<std::int32_t> d_scan_in;
    cuda::DeviceBuffer<std::int32_t> d_scan_out;
    cuda::DeviceBuffer<long long> d_scan_local64;
    cuda::DeviceBuffer<long long> d_scan_scratch64;
    cuda::DeviceBuffer<int> d_scan_overflow;
    cuda::DeviceBuffer<std::uint8_t> d_histogram_in;
    cuda::DeviceBuffer<unsigned long long> d_histogram_bins;
    cuda::PinnedBuffer<std::uint8_t> h_pinned_input;
    cuda::PinnedBuffer<std::uint8_t> h_pinned_output;
    cuda::PinnedBuffer<float> h_pinned_weights;
    cuda::GpuTimer h2d_timer;
    cuda::GpuTimer kernel_timer;
    cuda::GpuTimer horiz_timer;
    cuda::GpuTimer vert_timer;
    cuda::GpuTimer d2h_timer;
    bool timers_initialized = false;
    std::size_t device_alloc_count = 0;
    std::size_t pinned_alloc_count = 0;
    std::size_t stream_create_count = 0;
    bool last_used_pinned_input = false;
    bool last_used_pinned_output = false;

    Status ensure_stream_and_timers(bool need_timers) {
        if (!stream.valid()) {
            const Status s = stream.init();
            if (!s.ok()) {
                return s;
            }
            ++stream_create_count;
        }
        if (need_timers && !timers_initialized) {
            cuda::GpuTimer* timers[] = {
                &h2d_timer, &kernel_timer, &horiz_timer, &vert_timer, &d2h_timer};
            for (std::size_t i = 0; i < 5; ++i) {
                const Status s = timers[i]->init();
                if (!s.ok()) {
                    for (std::size_t j = 0; j < i; ++j) {
                        (void)timers[j]->destroy();
                    }
                    return s;
                }
            }
            timers_initialized = true;
        }
        return Status::Ok();
    }

    Status reset() {
        Status first_err = Status::Ok();
        auto record_err = [&](Status s) {
            if (!s.ok() && first_err.ok()) {
                first_err = std::move(s);
            }
        };

        // Synchronize and destroy stream before freeing any buffers it might access.
        record_err(stream.destroy());
        record_err(h2d_timer.destroy());
        record_err(kernel_timer.destroy());
        record_err(horiz_timer.destroy());
        record_err(vert_timer.destroy());
        record_err(d2h_timer.destroy());
        timers_initialized = false;

        record_err(d_histogram_bins.free());
        record_err(d_histogram_in.free());
        record_err(d_scan_overflow.free());
        record_err(d_scan_scratch64.free());
        record_err(d_scan_local64.free());
        record_err(d_scan_out.free());
        record_err(d_scan_in.free());
        record_err(d_matmul_c.free());
        record_err(d_matmul_b.free());
        record_err(d_matmul_a.free());
        record_err(d_reduction_scratch_b.free());
        record_err(d_reduction_scratch_a.free());
        record_err(d_reduction_in.free());
        record_err(d_weights.free());
        record_err(d_intermediate.free());
        record_err(d_output.free());
        record_err(d_input.free());
        record_err(h_pinned_weights.free());
        record_err(h_pinned_output.free());
        record_err(h_pinned_input.free());
        last_used_pinned_input = false;
        last_used_pinned_output = false;
        return first_err;
    }
};

ExecutionContext::ExecutionContext(ExecutionContextOptions options)
    : options_(options), impl_(std::make_unique<Impl>()) {}

ExecutionContext::~ExecutionContext() = default;
ExecutionContext::ExecutionContext(ExecutionContext&&) noexcept = default;
ExecutionContext& ExecutionContext::operator=(ExecutionContext&&) noexcept = default;

const ExecutionContextOptions& ExecutionContext::options() const noexcept {
    return options_;
}

Status ExecutionContext::reset() {
    if (!impl_) {
        impl_ = std::make_unique<Impl>();
        return Status::Ok();
    }
    return impl_->reset();
}

bool ExecutionContext::is_initialized() const noexcept {
    return impl_ && impl_->stream.valid();
}

std::size_t ExecutionContext::device_input_capacity_bytes() const noexcept {
    return impl_ ? impl_->d_input.capacity_bytes() : 0;
}

std::size_t ExecutionContext::device_output_capacity_bytes() const noexcept {
    return impl_ ? impl_->d_output.capacity_bytes() : 0;
}

std::size_t ExecutionContext::device_intermediate_capacity_bytes() const noexcept {
    return impl_ ? impl_->d_intermediate.capacity_bytes() : 0;
}

std::size_t ExecutionContext::device_weights_capacity_bytes() const noexcept {
    return impl_ ? impl_->d_weights.capacity_bytes() : 0;
}

std::size_t ExecutionContext::pinned_input_capacity_bytes() const noexcept {
    return impl_ ? impl_->h_pinned_input.capacity_bytes() : 0;
}

std::size_t ExecutionContext::pinned_output_capacity_bytes() const noexcept {
    return impl_ ? impl_->h_pinned_output.capacity_bytes() : 0;
}

std::size_t ExecutionContext::device_alloc_count() const noexcept {
    return impl_ ? impl_->device_alloc_count : 0;
}

std::size_t ExecutionContext::pinned_alloc_count() const noexcept {
    return impl_ ? impl_->pinned_alloc_count : 0;
}

std::size_t ExecutionContext::stream_create_count() const noexcept {
    return impl_ ? impl_->stream_create_count : 0;
}

bool ExecutionContext::last_used_pinned_input() const noexcept {
    return impl_ && impl_->last_used_pinned_input;
}

bool ExecutionContext::last_used_pinned_output() const noexcept {
    return impl_ && impl_->last_used_pinned_output;
}

}  // namespace engine

namespace engine::detail {

namespace {

Status compute_output_byte_size(int width,
                                int height,
                                int output_channels,
                                std::size_t& out_bytes) {
    if (width <= 0 || height <= 0) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Image dimensions must be positive.");
    }
    if (output_channels != 1 && output_channels != 3 && output_channels != 4) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Supported channel counts are 1, 3, and 4.");
    }
    const std::size_t max_size = std::numeric_limits<std::size_t>::max();
    const auto w = static_cast<std::size_t>(width);
    const auto h = static_cast<std::size_t>(height);
    const auto c = static_cast<std::size_t>(output_channels);
    if (w > max_size / h || (w * h) > max_size / c) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Image byte size overflows std::size_t.");
    }
    out_bytes = w * h * c;
    return Status::Ok();
}

template <typename KernelLauncher>
Status run_baseline_image_kernel(const ImageBuffer& input,
                                 int output_width,
                                 int output_height,
                                 int output_channels,
                                 ImageBuffer& output,
                                 GpuTimings* out_timings,
                                 KernelLauncher&& launch_fn) {
    ImageBuffer result;
    Status status = ImageBuffer::create(output_width, output_height, output_channels, result);
    if (!status.ok()) {
        return status;
    }

    cuda::GpuTimer timer;
    status = timer.init();
    if (!status.ok()) {
        return status;
    }

    const auto total_start = std::chrono::steady_clock::now();

    cuda::DeviceBuffer<std::uint8_t> d_input;
    cuda::DeviceBuffer<std::uint8_t> d_output;

    status = d_input.allocate(input.byte_size());
    if (!status.ok()) {
        return status;
    }
    status = d_output.allocate(result.byte_size());
    if (!status.ok()) {
        return status;
    }

    float h2d_ms = 0.0f;
    float kernel_ms = 0.0f;
    float d2h_ms = 0.0f;

    // 1. Host-to-device transfer
    status = timer.start();
    if (!status.ok()) {
        return status;
    }
    status = d_input.copy_from_host(input.data.data(), input.byte_size());
    if (!status.ok()) {
        return status;
    }
    status = timer.stop();
    if (!status.ok()) {
        return status;
    }
    status = timer.elapsed_ms(h2d_ms);
    if (!status.ok()) {
        return status;
    }

    // 2. Kernel execution
    status = timer.start();
    if (!status.ok()) {
        return status;
    }
    status = launch_fn(d_input.data(), d_output.data());
    if (!status.ok()) {
        return status;
    }
    status = timer.stop();
    if (!status.ok()) {
        return status;
    }
    status = timer.elapsed_ms(kernel_ms);
    if (!status.ok()) {
        return status;
    }

    // 3. Device-to-host transfer
    status = timer.start();
    if (!status.ok()) {
        return status;
    }
    status = d_output.copy_to_host(result.data.data(), result.byte_size());
    if (!status.ok()) {
        return status;
    }
    status = timer.stop();
    if (!status.ok()) {
        return status;
    }
    status = timer.elapsed_ms(d2h_ms);
    if (!status.ok()) {
        return status;
    }

    // Check explicit cleanup errors before finalizing timings.
    status = d_output.free();
    if (!status.ok()) {
        return status;
    }
    status = d_input.free();
    if (!status.ok()) {
        return status;
    }
    status = timer.destroy();
    if (!status.ok()) {
        return status;
    }

    const auto total_end = std::chrono::steady_clock::now();
    const float total_ms =
        std::chrono::duration<float, std::milli>(total_end - total_start).count();

    if (out_timings != nullptr) {
        out_timings->h2d_ms = h2d_ms;
        out_timings->kernel_ms = kernel_ms;
        out_timings->d2h_ms = d2h_ms;
        out_timings->total_ms = total_ms;
    }

    output = std::move(result);
    return Status::Ok();
}

template <typename KernelLauncher>
Status run_baseline_image_kernel(const ImageBuffer& input,
                                 int output_channels,
                                 ImageBuffer& output,
                                 GpuTimings* out_timings,
                                 KernelLauncher&& launch_fn) {
    return run_baseline_image_kernel(input,
                                     input.width,
                                     input.height,
                                     output_channels,
                                     output,
                                     out_timings,
                                     std::forward<KernelLauncher>(launch_fn));
}

template <typename KernelLauncher>
Status run_weighted_baseline_kernel(const ImageBuffer& input,
                                    const std::vector<float>& weights,
                                    ImageBuffer& output,
                                    GpuTimings* out_timings,
                                    KernelLauncher&& launch_fn) {
    ImageBuffer result;
    Status status = ImageBuffer::create(input.width, input.height, input.channels, result);
    if (!status.ok()) {
        return status;
    }

    cuda::GpuTimer timer;
    status = timer.init();
    if (!status.ok()) {
        return status;
    }

    const auto total_start = std::chrono::steady_clock::now();

    cuda::DeviceBuffer<std::uint8_t> d_input;
    cuda::DeviceBuffer<std::uint8_t> d_output;
    cuda::DeviceBuffer<float> d_weights;

    status = d_input.allocate(input.byte_size());
    if (!status.ok()) {
        return status;
    }
    status = d_output.allocate(result.byte_size());
    if (!status.ok()) {
        return status;
    }
    status = d_weights.allocate(weights.size());
    if (!status.ok()) {
        return status;
    }

    float h2d_ms = 0.0f;
    float kernel_ms = 0.0f;
    float d2h_ms = 0.0f;

    // 1. Host-to-device transfers (image pixels + convolution kernel weights)
    status = timer.start();
    if (!status.ok()) {
        return status;
    }
    status = d_input.copy_from_host(input.data.data(), input.byte_size());
    if (!status.ok()) {
        return status;
    }
    status = d_weights.copy_from_host(weights.data(), weights.size());
    if (!status.ok()) {
        return status;
    }
    status = timer.stop();
    if (!status.ok()) {
        return status;
    }
    status = timer.elapsed_ms(h2d_ms);
    if (!status.ok()) {
        return status;
    }

    // 2. Kernel execution
    status = timer.start();
    if (!status.ok()) {
        return status;
    }
    status = launch_fn(d_input.data(), d_output.data(), d_weights.data());
    if (!status.ok()) {
        return status;
    }
    status = timer.stop();
    if (!status.ok()) {
        return status;
    }
    status = timer.elapsed_ms(kernel_ms);
    if (!status.ok()) {
        return status;
    }

    // 3. Device-to-host transfer
    status = timer.start();
    if (!status.ok()) {
        return status;
    }
    status = d_output.copy_to_host(result.data.data(), result.byte_size());
    if (!status.ok()) {
        return status;
    }
    status = timer.stop();
    if (!status.ok()) {
        return status;
    }
    status = timer.elapsed_ms(d2h_ms);
    if (!status.ok()) {
        return status;
    }

    status = d_weights.free();
    if (!status.ok()) {
        return status;
    }
    status = d_output.free();
    if (!status.ok()) {
        return status;
    }
    status = d_input.free();
    if (!status.ok()) {
        return status;
    }
    status = timer.destroy();
    if (!status.ok()) {
        return status;
    }

    const auto total_end = std::chrono::steady_clock::now();
    const float total_ms =
        std::chrono::duration<float, std::milli>(total_end - total_start).count();

    if (out_timings != nullptr) {
        out_timings->h2d_ms = h2d_ms;
        out_timings->kernel_ms = kernel_ms;
        out_timings->d2h_ms = d2h_ms;
        out_timings->total_ms = total_ms;
    }

    output = std::move(result);
    return Status::Ok();
}

// Unified execution pipeline for cuda-opt and cuda-sep:
// reuses context-owned device buffers (including optional float intermediate buffer),
// bounded pinned host staging buffers, explicit CUDA stream, and persistent events
// with zero inter-pass syncs and a single end-of-pipeline synchronization point.
template <typename Pass1Launcher, typename Pass2Launcher>
Status run_opt_pipeline_ex(ExecutionContext& context,
                           const ImageBuffer& input,
                           int output_width,
                           int output_height,
                           int output_channels,
                           const std::vector<float>* weights,
                           std::size_t intermediate_floats,
                           ImageBuffer& output,
                           GpuTimings* out_timings,
                           Pass1Launcher&& pass1_fn,
                           Pass2Launcher&& pass2_fn) {
    if (context.impl() == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "ExecutionContext has been moved-from or is null.");
    }
    std::size_t out_bytes = 0;
    Status status = compute_output_byte_size(output_width, output_height, output_channels, out_bytes);
    if (!status.ok()) {
        return status;
    }

    ExecutionContext::Impl& impl = *context.impl();
    const ExecutionContextOptions& opts = context.options();
    const bool record_timings = (out_timings != nullptr);
    const bool two_pass = (intermediate_floats > 0);

    const auto total_start = std::chrono::steady_clock::now();

    status = impl.ensure_stream_and_timers(record_timings);
    if (!status.ok()) {
        return status;
    }

    bool reallocated = false;
    status = impl.d_input.ensure_capacity(input.byte_size(), &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.device_alloc_count;
    }

    status = impl.d_output.ensure_capacity(out_bytes, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.device_alloc_count;
    }

    if (two_pass) {
        status = impl.d_intermediate.ensure_capacity(intermediate_floats, &reallocated);
        if (!status.ok()) {
            return status;
        }
        if (reallocated) {
            ++impl.device_alloc_count;
        }
    }

    const bool has_weights = (weights != nullptr && !weights->empty());
    if (has_weights) {
        status = impl.d_weights.ensure_capacity(weights->size(), &reallocated);
        if (!status.ok()) {
            return status;
        }
        if (reallocated) {
            ++impl.device_alloc_count;
        }
    }

    const std::size_t max_pinned =
        opts.enable_pinned_memory ? opts.max_pinned_bytes_per_buffer : 0;

    bool use_pinned_in = false;
    status = impl.h_pinned_input.ensure_capacity(
        input.byte_size(), max_pinned, use_pinned_in, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.pinned_alloc_count;
    }

    bool use_pinned_out = false;
    status = impl.h_pinned_output.ensure_capacity(
        out_bytes, max_pinned, use_pinned_out, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.pinned_alloc_count;
    }

    bool use_pinned_weights = false;
    if (has_weights) {
        status = impl.h_pinned_weights.ensure_capacity(
            weights->size(), max_pinned, use_pinned_weights, &reallocated);
        if (!status.ok()) {
            return status;
        }
        if (reallocated) {
            ++impl.pinned_alloc_count;
        }
    }

    impl.last_used_pinned_input = use_pinned_in;
    impl.last_used_pinned_output = use_pinned_out;

    const std::uint8_t* h2d_src = input.data.data();
    if (use_pinned_in) {
        std::memcpy(impl.h_pinned_input.data(), input.data.data(), input.byte_size());
        h2d_src = impl.h_pinned_input.data();
    }

    const float* weights_src = has_weights ? weights->data() : nullptr;
    if (has_weights && use_pinned_weights) {
        std::memcpy(impl.h_pinned_weights.data(),
                    weights->data(),
                    weights->size() * sizeof(float));
        weights_src = impl.h_pinned_weights.data();
    }

    // When D2H goes directly to pageable memory (pinned bypassed or > max_pinned),
    // write into a temporary buffer first so caller output stays untouched on error.
    ImageBuffer pageable_result;
    std::uint8_t* d2h_dst = nullptr;
    if (use_pinned_out) {
        d2h_dst = impl.h_pinned_output.data();
    } else {
        status = ImageBuffer::create(output_width, output_height, output_channels, pageable_result);
        if (!status.ok()) {
            return status;
        }
        d2h_dst = pageable_result.data.data();
    }

    const cudaStream_t stream = impl.stream.get();
    auto abort_and_sync = [&](const Status& err) -> Status {
        // Ensure any previously enqueued async H2D/D2H transfers finish before
        // returning control and allowing caller buffers to go out of scope.
        (void)impl.stream.synchronize();
        return err;
    };

    // Enqueue H2D -> Kernel pass(es) -> D2H onto one explicit stream without intermediate syncs.
    if (record_timings) {
        status = impl.h2d_timer.start(stream);
        if (!status.ok()) {
            return status;
        }
    }
    status = impl.d_input.copy_from_host_async(h2d_src, input.byte_size(), stream);
    if (!status.ok()) {
        return abort_and_sync(status);
    }
    if (has_weights) {
        status = impl.d_weights.copy_from_host_async(weights_src, weights->size(), stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
    }
    if (record_timings) {
        status = impl.h2d_timer.stop(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
    }

    float* d_inter = two_pass ? impl.d_intermediate.data() : nullptr;
    const float* d_w = has_weights ? impl.d_weights.data() : nullptr;

    if (two_pass) {
        if (record_timings) {
            status = impl.horiz_timer.start(stream);
            if (!status.ok()) {
                return abort_and_sync(status);
            }
        }
        status = pass1_fn(impl.d_input.data(), impl.d_output.data(), d_w, d_inter, stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
        if (record_timings) {
            status = impl.horiz_timer.stop(stream);
            if (!status.ok()) {
                return abort_and_sync(status);
            }
            status = impl.vert_timer.start(stream);
            if (!status.ok()) {
                return abort_and_sync(status);
            }
        }
        status = pass2_fn(impl.d_input.data(), impl.d_output.data(), d_w, d_inter, stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
        if (record_timings) {
            status = impl.vert_timer.stop(stream);
            if (!status.ok()) {
                return abort_and_sync(status);
            }
        }
    } else {
        if (record_timings) {
            status = impl.kernel_timer.start(stream);
            if (!status.ok()) {
                return abort_and_sync(status);
            }
        }
        status = pass1_fn(impl.d_input.data(), impl.d_output.data(), d_w, nullptr, stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
        if (record_timings) {
            status = impl.kernel_timer.stop(stream);
            if (!status.ok()) {
                return abort_and_sync(status);
            }
        }
    }

    if (record_timings) {
        status = impl.d2h_timer.start(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
    }

    status = impl.d_output.copy_to_host_async(d2h_dst, out_bytes, stream);
    if (!status.ok()) {
        return abort_and_sync(status);
    }

    if (record_timings) {
        status = impl.d2h_timer.stop(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
    }

    // Single synchronization point before host reads D2H data or touches output.
    status = impl.stream.synchronize();
    if (!status.ok()) {
        return status;
    }

    float h2d_ms = 0.0f;
    float kernel_ms = 0.0f;
    float horiz_ms = 0.0f;
    float vert_ms = 0.0f;
    float d2h_ms = 0.0f;
    if (record_timings) {
        status = impl.h2d_timer.elapsed_ms(h2d_ms);
        if (!status.ok()) {
            return status;
        }
        if (two_pass) {
            status = impl.horiz_timer.elapsed_ms(horiz_ms);
            if (!status.ok()) {
                return status;
            }
            status = impl.vert_timer.elapsed_ms(vert_ms);
            if (!status.ok()) {
                return status;
            }
            kernel_ms = horiz_ms + vert_ms;
        } else {
            status = impl.kernel_timer.elapsed_ms(kernel_ms);
            if (!status.ok()) {
                return status;
            }
        }
        status = impl.d2h_timer.elapsed_ms(d2h_ms);
        if (!status.ok()) {
            return status;
        }
    }

    if (use_pinned_out) {
        output.width = output_width;
        output.height = output_height;
        output.channels = output_channels;
        if (output.data.size() != out_bytes) {
            output.data.resize(out_bytes);
        }
        std::memcpy(output.data.data(), impl.h_pinned_output.data(), out_bytes);
    } else {
        output = std::move(pageable_result);
    }

    const auto total_end = std::chrono::steady_clock::now();
    const float total_ms =
        std::chrono::duration<float, std::milli>(total_end - total_start).count();

    if (out_timings != nullptr) {
        out_timings->h2d_ms = h2d_ms;
        out_timings->kernel_ms = kernel_ms;
        out_timings->kernel_horizontal_ms = horiz_ms;
        out_timings->kernel_vertical_ms = vert_ms;
        out_timings->d2h_ms = d2h_ms;
        out_timings->total_ms = total_ms;
    }

    return Status::Ok();
}

template <typename Pass1Launcher, typename Pass2Launcher>
Status run_opt_pipeline_ex(ExecutionContext& context,
                           const ImageBuffer& input,
                           int output_channels,
                           const std::vector<float>* weights,
                           std::size_t intermediate_floats,
                           ImageBuffer& output,
                           GpuTimings* out_timings,
                           Pass1Launcher&& pass1_fn,
                           Pass2Launcher&& pass2_fn) {
    return run_opt_pipeline_ex(context,
                               input,
                               input.width,
                               input.height,
                               output_channels,
                               weights,
                               intermediate_floats,
                               output,
                               out_timings,
                               std::forward<Pass1Launcher>(pass1_fn),
                               std::forward<Pass2Launcher>(pass2_fn));
}

template <typename KernelLauncher>
Status run_opt_pipeline(ExecutionContext& context,
                        const ImageBuffer& input,
                        int output_channels,
                        const std::vector<float>* weights,
                        ImageBuffer& output,
                        GpuTimings* out_timings,
                        KernelLauncher&& launch_fn) {
    return run_opt_pipeline_ex(
        context,
        input,
        output_channels,
        weights,
        0,
        output,
        out_timings,
        [&](const std::uint8_t* d_in,
            std::uint8_t* d_out,
            const float* d_w,
            float* /*d_inter*/,
            cudaStream_t stream) -> Status { return launch_fn(d_in, d_out, d_w, stream); },
        [](const std::uint8_t* /*d_in*/,
           std::uint8_t* /*d_out*/,
           const float* /*d_w*/,
           float* /*d_inter*/,
           cudaStream_t /*stream*/) -> Status { return Status::Ok(); });
}

}  // namespace

Status grayscale_cuda_baseline_impl(const ImageBuffer& input,
                                    ImageBuffer& output,
                                    GpuTimings* out_timings) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }

    if (input.channels != 3) {
        return Status::Error(
            StatusCode::NotImplemented,
            "CUDA baseline grayscale currently supports 3-channel BGR images only.");
    }

    return run_baseline_image_kernel(
        input,
        1,
        output,
        out_timings,
        [&](const std::uint8_t* d_in, std::uint8_t* d_out) -> Status {
            return cuda::launch_grayscale_bgr_baseline(d_in, d_out, input.width, input.height);
        });
}

Status brightness_contrast_cuda_baseline_impl(const ImageBuffer& input,
                                              ImageBuffer& output,
                                              const FilterConfig& config,
                                              GpuTimings* out_timings) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }
    if (!std::isfinite(config.contrast_alpha) || config.contrast_alpha < 0.0f) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Contrast must be a finite, non-negative value.");
    }
    if (!std::isfinite(config.brightness_beta)) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Brightness must be a finite value.");
    }

    return run_baseline_image_kernel(
        input,
        input.channels,
        output,
        out_timings,
        [&](const std::uint8_t* d_in, std::uint8_t* d_out) -> Status {
            return cuda::launch_brightness_contrast_baseline(d_in,
                                                             d_out,
                                                             input.width,
                                                             input.height,
                                                             input.channels,
                                                             config.contrast_alpha,
                                                             config.brightness_beta);
        });
}

Status gaussian_blur_cuda_baseline_impl(const ImageBuffer& input,
                                        ImageBuffer& output,
                                        const FilterConfig& config,
                                        GpuTimings* out_timings) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }

    std::vector<float> weights;
    const Status status = generate_gaussian_kernel_2d(
        config.gaussian_kernel_size, config.gaussian_sigma, weights);
    if (!status.ok()) {
        return status;
    }

    return run_weighted_baseline_kernel(
        input,
        weights,
        output,
        out_timings,
        [&](const std::uint8_t* d_in,
            std::uint8_t* d_out,
            const float* d_weights) -> Status {
            return cuda::launch_gaussian_blur_baseline(d_in,
                                                       d_out,
                                                       d_weights,
                                                       input.width,
                                                       input.height,
                                                       input.channels,
                                                       config.gaussian_kernel_size);
        });
}

Status sharpen_cuda_baseline_impl(const ImageBuffer& input,
                                  ImageBuffer& output,
                                  const FilterConfig& config,
                                  GpuTimings* out_timings) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }
    if (!std::isfinite(config.sharpen_strength) || config.sharpen_strength < 0.0f) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Sharpen amount must be a finite, non-negative value.");
    }

    std::vector<float> weights;
    const Status status = generate_gaussian_kernel_2d(
        config.gaussian_kernel_size, config.gaussian_sigma, weights);
    if (!status.ok()) {
        return status;
    }

    return run_weighted_baseline_kernel(
        input,
        weights,
        output,
        out_timings,
        [&](const std::uint8_t* d_in,
            std::uint8_t* d_out,
            const float* d_weights) -> Status {
            return cuda::launch_sharpen_baseline(d_in,
                                                 d_out,
                                                 d_weights,
                                                 input.width,
                                                 input.height,
                                                 input.channels,
                                                 config.gaussian_kernel_size,
                                                 config.sharpen_strength);
        });
}

Status sobel_cuda_baseline_impl(const ImageBuffer& input,
                                ImageBuffer& output,
                                GpuTimings* out_timings) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }

    return run_baseline_image_kernel(
        input,
        1,
        output,
        out_timings,
        [&](const std::uint8_t* d_in, std::uint8_t* d_out) -> Status {
            return cuda::launch_sobel_baseline(
                d_in, d_out, input.width, input.height, input.channels);
        });
}

Status grayscale_cuda_opt_impl(const ImageBuffer& input,
                               ImageBuffer& output,
                               ExecutionContext& context,
                               GpuTimings* out_timings) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }
    if (input.channels != 3) {
        return Status::Error(
            StatusCode::NotImplemented,
            "CUDA optimized grayscale currently supports 3-channel BGR images only.");
    }

    return run_opt_pipeline(
        context,
        input,
        1,
        nullptr,
        output,
        out_timings,
        [&](const std::uint8_t* d_in,
            std::uint8_t* d_out,
            const float* /*d_weights*/,
            cudaStream_t stream) -> Status {
            return cuda::launch_grayscale_bgr_baseline(
                d_in, d_out, input.width, input.height, stream);
        });
}

Status brightness_contrast_cuda_opt_impl(const ImageBuffer& input,
                                         ImageBuffer& output,
                                         const FilterConfig& config,
                                         ExecutionContext& context,
                                         GpuTimings* out_timings) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }
    if (!std::isfinite(config.contrast_alpha) || config.contrast_alpha < 0.0f) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Contrast must be a finite, non-negative value.");
    }
    if (!std::isfinite(config.brightness_beta)) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Brightness must be a finite value.");
    }

    return run_opt_pipeline(
        context,
        input,
        input.channels,
        nullptr,
        output,
        out_timings,
        [&](const std::uint8_t* d_in,
            std::uint8_t* d_out,
            const float* /*d_weights*/,
            cudaStream_t stream) -> Status {
            return cuda::launch_brightness_contrast_baseline(d_in,
                                                             d_out,
                                                             input.width,
                                                             input.height,
                                                             input.channels,
                                                             config.contrast_alpha,
                                                             config.brightness_beta,
                                                             stream);
        });
}

Status gaussian_blur_cuda_opt_impl(const ImageBuffer& input,
                                     ImageBuffer& output,
                                     const FilterConfig& config,
                                     ExecutionContext& context,
                                     GpuTimings* out_timings) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }

    std::vector<float> weights;
    const Status status = generate_gaussian_kernel_2d(
        config.gaussian_kernel_size, config.gaussian_sigma, weights);
    if (!status.ok()) {
        return status;
    }

    return run_opt_pipeline(
        context,
        input,
        input.channels,
        &weights,
        output,
        out_timings,
        [&](const std::uint8_t* d_in,
            std::uint8_t* d_out,
            const float* d_weights,
            cudaStream_t stream) -> Status {
            return cuda::launch_gaussian_blur_baseline(d_in,
                                                       d_out,
                                                       d_weights,
                                                       input.width,
                                                       input.height,
                                                       input.channels,
                                                       config.gaussian_kernel_size,
                                                       stream);
        });
}

Status sharpen_cuda_opt_impl(const ImageBuffer& input,
                               ImageBuffer& output,
                               const FilterConfig& config,
                               ExecutionContext& context,
                               GpuTimings* out_timings) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }
    if (!std::isfinite(config.sharpen_strength) || config.sharpen_strength < 0.0f) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Sharpen amount must be a finite, non-negative value.");
    }

    std::vector<float> weights;
    const Status status = generate_gaussian_kernel_2d(
        config.gaussian_kernel_size, config.gaussian_sigma, weights);
    if (!status.ok()) {
        return status;
    }

    return run_opt_pipeline(
        context,
        input,
        input.channels,
        &weights,
        output,
        out_timings,
        [&](const std::uint8_t* d_in,
            std::uint8_t* d_out,
            const float* d_weights,
            cudaStream_t stream) -> Status {
            return cuda::launch_sharpen_baseline(d_in,
                                                 d_out,
                                                 d_weights,
                                                 input.width,
                                                 input.height,
                                                 input.channels,
                                                 config.gaussian_kernel_size,
                                                 config.sharpen_strength,
                                                 stream);
        });
}

Status sobel_cuda_opt_impl(const ImageBuffer& input,
                           ImageBuffer& output,
                           ExecutionContext& context,
                           GpuTimings* out_timings) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }

    return run_opt_pipeline(
        context,
        input,
        1,
        nullptr,
        output,
        out_timings,
        [&](const std::uint8_t* d_in,
            std::uint8_t* d_out,
            const float* /*d_weights*/,
            cudaStream_t stream) -> Status {
            return cuda::launch_sobel_baseline(
                d_in, d_out, input.width, input.height, input.channels, stream);
        });
}

namespace {

template <typename HorizLauncher, typename VertLauncher>
Status run_gaussian_two_pass(const ImageBuffer& input,
                             ImageBuffer& output,
                             const FilterConfig& config,
                             ExecutionContext& context,
                             GpuTimings* out_timings,
                             HorizLauncher&& horiz_launcher,
                             VertLauncher&& vert_launcher) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }

    std::vector<float> weights_1d;
    const Status status = generate_gaussian_kernel_1d(
        config.gaussian_kernel_size, config.gaussian_sigma, weights_1d);
    if (!status.ok()) {
        return status;
    }

    const std::size_t active_channels =
        static_cast<std::size_t>(input.channels == 4 ? 3 : input.channels);
    const std::size_t intermediate_floats = input.pixel_count() * active_channels;

    return run_opt_pipeline_ex(
        context,
        input,
        input.channels,
        &weights_1d,
        intermediate_floats,
        output,
        out_timings,
        [&](const std::uint8_t* d_in,
            std::uint8_t* /*d_out*/,
            const float* d_w,
            float* d_inter,
            cudaStream_t stream) -> Status {
            return horiz_launcher(d_in, d_inter, d_w, stream);
        },
        [&](const std::uint8_t* d_in,
            std::uint8_t* d_out,
            const float* d_w,
            float* d_inter,
            cudaStream_t stream) -> Status {
            return vert_launcher(d_inter, d_in, d_out, d_w, stream);
        });
}

}  // namespace

Status gaussian_blur_cuda_separable_impl(const ImageBuffer& input,
                                           ImageBuffer& output,
                                           const FilterConfig& config,
                                           ExecutionContext& context,
                                           GpuTimings* out_timings) {
    return run_gaussian_two_pass(
        input,
        output,
        config,
        context,
        out_timings,
        [&](const std::uint8_t* d_in,
            float* d_inter,
            const float* d_w,
            cudaStream_t stream) -> Status {
            return cuda::launch_gaussian_blur_horizontal(d_in,
                                                         d_inter,
                                                         d_w,
                                                         input.width,
                                                         input.height,
                                                         input.channels,
                                                         config.gaussian_kernel_size,
                                                         stream);
        },
        [&](const float* d_inter,
            const std::uint8_t* d_in,
            std::uint8_t* d_out,
            const float* d_w,
            cudaStream_t stream) -> Status {
            return cuda::launch_gaussian_blur_vertical(d_inter,
                                                       d_in,
                                                       d_out,
                                                       d_w,
                                                       input.width,
                                                       input.height,
                                                       input.channels,
                                                       config.gaussian_kernel_size,
                                                       stream);
        });
}

Status gaussian_blur_cuda_shared_impl(const ImageBuffer& input,
                                        ImageBuffer& output,
                                        const FilterConfig& config,
                                        ExecutionContext& context,
                                        GpuTimings* out_timings) {
    return run_gaussian_two_pass(
        input,
        output,
        config,
        context,
        out_timings,
        [&](const std::uint8_t* d_in,
            float* d_inter,
            const float* d_w,
            cudaStream_t stream) -> Status {
            return cuda::launch_gaussian_blur_horizontal_shared(d_in,
                                                                d_inter,
                                                                d_w,
                                                                input.width,
                                                                input.height,
                                                                input.channels,
                                                                config.gaussian_kernel_size,
                                                                config.gaussian_tile,
                                                                stream);
        },
        [&](const float* d_inter,
            const std::uint8_t* d_in,
            std::uint8_t* d_out,
            const float* d_w,
            cudaStream_t stream) -> Status {
            return cuda::launch_gaussian_blur_vertical_shared(d_inter,
                                                              d_in,
                                                              d_out,
                                                              d_w,
                                                              input.width,
                                                              input.height,
                                                              input.channels,
                                                              config.gaussian_kernel_size,
                                                              config.gaussian_tile,
                                                              stream);
        });
}

Status sobel_cuda_shared_impl(const ImageBuffer& input,
                              ImageBuffer& output,
                              const FilterConfig& config,
                              ExecutionContext& context,
                              GpuTimings* out_timings) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }

    return run_opt_pipeline(
        context,
        input,
        1,
        nullptr,
        output,
        out_timings,
        [&](const std::uint8_t* d_in,
            std::uint8_t* d_out,
            const float* /*d_weights*/,
            cudaStream_t stream) -> Status {
            return cuda::launch_sobel_shared(d_in,
                                             d_out,
                                             input.width,
                                             input.height,
                                             input.channels,
                                             config.sobel_tile,
                                             stream);
        });
}

Status sharpen_cuda_opt_shared_impl(const ImageBuffer& input,
                                    ImageBuffer& output,
                                    const FilterConfig& config,
                                    ExecutionContext& context,
                                    GpuTimings* out_timings) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }
    if (!std::isfinite(config.sharpen_strength) || config.sharpen_strength < 0.0f) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Sharpen amount must be a finite, non-negative value.");
    }

    return run_gaussian_two_pass(
        input,
        output,
        config,
        context,
        out_timings,
        [&](const std::uint8_t* d_in,
            float* d_inter,
            const float* d_w,
            cudaStream_t stream) -> Status {
            return cuda::launch_sharpen_horizontal_shared(d_in,
                                                          d_inter,
                                                          d_w,
                                                          input.width,
                                                          input.height,
                                                          input.channels,
                                                          config.gaussian_kernel_size,
                                                          config.sharpen_tile,
                                                          stream);
        },
        [&](const float* d_inter,
            const std::uint8_t* d_in,
            std::uint8_t* d_out,
            const float* d_w,
            cudaStream_t stream) -> Status {
            return cuda::launch_sharpen_vertical_fused_shared(d_inter,
                                                              d_in,
                                                              d_out,
                                                              d_w,
                                                              input.width,
                                                              input.height,
                                                              input.channels,
                                                              config.gaussian_kernel_size,
                                                              config.sharpen_strength,
                                                              config.sharpen_tile,
                                                              stream);
        });
}

namespace {

Status validate_brightness_contrast_config(const FilterConfig& config) {
    if (!std::isfinite(config.contrast_alpha) || config.contrast_alpha < 0.0f) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Contrast must be a finite, non-negative value.");
    }
    if (!std::isfinite(config.brightness_beta)) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Brightness must be a finite value.");
    }
    return Status::Ok();
}

template <typename Stage1Fn, typename Stage2Fn>
Status run_sequential_gray_bc_pipeline(const ImageBuffer& input,
                                       const FilterConfig& config,
                                       ImageBuffer& output,
                                       GpuTimings* out_timings,
                                       Stage1Fn&& stage1_fn,
                                       Stage2Fn&& stage2_fn) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }
    const Status param_status = validate_brightness_contrast_config(config);
    if (!param_status.ok()) {
        return param_status;
    }

    const auto total_start = std::chrono::steady_clock::now();
    ImageBuffer intermediate_gray;
    GpuTimings stage1_timings{};
    GpuTimings stage2_timings{};

    Status status = stage1_fn(
        input, intermediate_gray, out_timings != nullptr ? &stage1_timings : nullptr);
    if (!status.ok()) {
        return status;
    }

    status = stage2_fn(intermediate_gray,
                       output,
                       config,
                       out_timings != nullptr ? &stage2_timings : nullptr);
    if (!status.ok()) {
        return status;
    }

    const auto total_end = std::chrono::steady_clock::now();
    const float total_ms =
        std::chrono::duration<float, std::milli>(total_end - total_start).count();

    if (out_timings != nullptr) {
        out_timings->h2d_ms = stage1_timings.h2d_ms + stage2_timings.h2d_ms;
        out_timings->kernel_ms = stage1_timings.kernel_ms + stage2_timings.kernel_ms;
        out_timings->kernel_horizontal_ms = 0.0f;
        out_timings->kernel_vertical_ms = 0.0f;
        out_timings->d2h_ms = stage1_timings.d2h_ms + stage2_timings.d2h_ms;
        out_timings->total_ms = total_ms;
    }
    return Status::Ok();
}

}  // namespace

Status grayscale_brightness_contrast_cuda_baseline_impl(const ImageBuffer& input,
                                                        ImageBuffer& output,
                                                        const FilterConfig& config,
                                                        GpuTimings* out_timings) {
    return run_sequential_gray_bc_pipeline(
        input,
        config,
        output,
        out_timings,
        [](const ImageBuffer& src, ImageBuffer& mid, GpuTimings* timings) {
            return grayscale_cuda_baseline_impl(src, mid, timings);
        },
        [](const ImageBuffer& mid,
           ImageBuffer& dst,
           const FilterConfig& cfg,
           GpuTimings* timings) {
            return brightness_contrast_cuda_baseline_impl(mid, dst, cfg, timings);
        });
}

Status grayscale_brightness_contrast_cuda_opt_impl(const ImageBuffer& input,
                                                   ImageBuffer& output,
                                                   const FilterConfig& config,
                                                   ExecutionContext& context,
                                                   GpuTimings* out_timings) {
    return run_sequential_gray_bc_pipeline(
        input,
        config,
        output,
        out_timings,
        [&](const ImageBuffer& src, ImageBuffer& mid, GpuTimings* timings) {
            return grayscale_cuda_opt_impl(src, mid, context, timings);
        },
        [&](const ImageBuffer& mid,
            ImageBuffer& dst,
            const FilterConfig& cfg,
            GpuTimings* timings) {
            return brightness_contrast_cuda_opt_impl(mid, dst, cfg, context, timings);
        });
}

Status grayscale_brightness_contrast_cuda_pipeline_impl(const ImageBuffer& input,
                                                        ImageBuffer& output,
                                                        const FilterConfig& config,
                                                        ExecutionContext& context,
                                                        GpuTimings* out_timings) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }
    const Status param_status = validate_brightness_contrast_config(config);
    if (!param_status.ok()) {
        return param_status;
    }

    const int output_channels = (input.channels == 4) ? 4 : 1;
    return run_opt_pipeline(
        context,
        input,
        output_channels,
        nullptr,
        output,
        out_timings,
        [&](const std::uint8_t* d_in,
            std::uint8_t* d_out,
            const float* /*d_weights*/,
            cudaStream_t stream) -> Status {
            return cuda::launch_grayscale_brightness_contrast_fused(
                d_in,
                d_out,
                input.width,
                input.height,
                input.channels,
                config.contrast_alpha,
                config.brightness_beta,
                stream);
        });
}

Status reduce_cuda_baseline_impl(const float* data,
                                 std::size_t count,
                                 ReductionResult& out_result,
                                 GpuTimings* out_timings) {
    if (count == 0) {
        out_result = ReductionResult{0.0, 0.0, 0};
        if (out_timings != nullptr) {
            *out_timings = GpuTimings{};
        }
        return Status::Ok();
    }
    if (data == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input array pointer must not be null when count > 0.");
    }
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Reduction array byte size overflows std::size_t.");
    }

    cuda::GpuTimer timer;
    Status status = timer.init();
    if (!status.ok()) {
        return status;
    }

    const auto total_start = std::chrono::steady_clock::now();

    const std::size_t stage1_blocks = cuda::reduction_baseline_stage1_blocks(count);
    const std::size_t stage2_blocks =
        (stage1_blocks > 1) ? cuda::reduction_baseline_stage1_blocks(stage1_blocks) : 0;

    cuda::DeviceBuffer<float> d_input;
    cuda::DeviceBuffer<float> d_scratch_a;
    cuda::DeviceBuffer<float> d_scratch_b;

    status = d_input.allocate(count);
    if (!status.ok()) {
        return status;
    }
    status = d_scratch_a.allocate(stage1_blocks);
    if (!status.ok()) {
        return status;
    }
    if (stage2_blocks > 0) {
        status = d_scratch_b.allocate(stage2_blocks);
        if (!status.ok()) {
            return status;
        }
    }

    float h2d_ms = 0.0f;
    float kernel_ms = 0.0f;
    float d2h_ms = 0.0f;

    status = timer.start();
    if (!status.ok()) {
        return status;
    }
    status = d_input.copy_from_host(data, count);
    if (!status.ok()) {
        return status;
    }
    status = timer.stop();
    if (!status.ok()) {
        return status;
    }
    status = timer.elapsed_ms(h2d_ms);
    if (!status.ok()) {
        return status;
    }

    const float* d_result_ptr = nullptr;
    status = timer.start();
    if (!status.ok()) {
        return status;
    }
    status = cuda::launch_reduce_sum_baseline(
        d_input.data(), d_scratch_a.data(), d_scratch_b.data(), count, &d_result_ptr);
    if (!status.ok()) {
        return status;
    }
    status = timer.stop();
    if (!status.ok()) {
        return status;
    }
    status = timer.elapsed_ms(kernel_ms);
    if (!status.ok()) {
        return status;
    }

    float total_sum = 0.0f;
    status = timer.start();
    if (!status.ok()) {
        return status;
    }
    CUDA_RETURN_IF_ERROR(
        cudaMemcpy(&total_sum, d_result_ptr, sizeof(float), cudaMemcpyDeviceToHost));
    status = timer.stop();
    if (!status.ok()) {
        return status;
    }
    status = timer.elapsed_ms(d2h_ms);
    if (!status.ok()) {
        return status;
    }

    status = d_scratch_b.free();
    if (!status.ok()) {
        return status;
    }
    status = d_scratch_a.free();
    if (!status.ok()) {
        return status;
    }
    status = d_input.free();
    if (!status.ok()) {
        return status;
    }

    const auto total_end = std::chrono::steady_clock::now();
    const float total_ms =
        std::chrono::duration<float, std::milli>(total_end - total_start).count();

    if (out_timings != nullptr) {
        out_timings->h2d_ms = h2d_ms;
        out_timings->kernel_ms = kernel_ms;
        out_timings->kernel_horizontal_ms = 0.0f;
        out_timings->kernel_vertical_ms = 0.0f;
        out_timings->d2h_ms = d2h_ms;
        out_timings->total_ms = total_ms;
    }

    out_result.sum = static_cast<double>(total_sum);
    out_result.average = out_result.sum / static_cast<double>(count);
    out_result.count = count;
    return Status::Ok();
}

Status reduce_cuda_opt_impl(const float* data,
                            std::size_t count,
                            ReductionResult& out_result,
                            ExecutionContext& context,
                            GpuTimings* out_timings) {
    if (count == 0) {
        out_result = ReductionResult{0.0, 0.0, 0};
        if (out_timings != nullptr) {
            *out_timings = GpuTimings{};
        }
        return Status::Ok();
    }
    if (data == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input array pointer must not be null when count > 0.");
    }
    if (context.impl() == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "ExecutionContext has been moved-from or is null.");
    }
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Reduction array byte size overflows std::size_t.");
    }

    ExecutionContext::Impl& impl = *context.impl();
    const ExecutionContextOptions& opts = context.options();
    const bool record_timings = (out_timings != nullptr);
    const std::size_t input_bytes = count * sizeof(float);

    const auto total_start = std::chrono::steady_clock::now();

    Status status = impl.ensure_stream_and_timers(record_timings);
    if (!status.ok()) {
        return status;
    }

    const std::size_t stage1_blocks = cuda::reduction_opt_stage1_blocks(count);
    const std::size_t stage2_blocks =
        (stage1_blocks > 1) ? cuda::reduction_opt_stage1_blocks(stage1_blocks) : 0;

    bool reallocated = false;
    status = impl.d_reduction_in.ensure_capacity(count, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.device_alloc_count;
    }

    status = impl.d_reduction_scratch_a.ensure_capacity(stage1_blocks, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.device_alloc_count;
    }

    if (stage2_blocks > 0) {
        status = impl.d_reduction_scratch_b.ensure_capacity(stage2_blocks, &reallocated);
        if (!status.ok()) {
            return status;
        }
        if (reallocated) {
            ++impl.device_alloc_count;
        }
    }

    const std::size_t max_pinned =
        opts.enable_pinned_memory ? opts.max_pinned_bytes_per_buffer : 0;

    bool use_pinned_in = false;
    status = impl.h_pinned_input.ensure_capacity(
        input_bytes, max_pinned, use_pinned_in, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.pinned_alloc_count;
    }

    bool use_pinned_out = false;
    status = impl.h_pinned_output.ensure_capacity(
        sizeof(float), max_pinned, use_pinned_out, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.pinned_alloc_count;
    }

    impl.last_used_pinned_input = use_pinned_in;
    impl.last_used_pinned_output = use_pinned_out;

    const void* h2d_src = data;
    if (use_pinned_in) {
        std::memcpy(impl.h_pinned_input.data(), data, input_bytes);
        h2d_src = impl.h_pinned_input.data();
    }

    float pageable_sum = 0.0f;
    void* d2h_dst =
        use_pinned_out ? static_cast<void*>(impl.h_pinned_output.data()) : &pageable_sum;

    const cudaStream_t stream = impl.stream.get();
    auto abort_and_sync = [&](const Status& err) -> Status {
        (void)impl.stream.synchronize();
        return err;
    };

    if (record_timings) {
        status = impl.h2d_timer.start(stream);
        if (!status.ok()) {
            return status;
        }
    }
    const cudaError_t h2d_err = cudaMemcpyAsync(
        impl.d_reduction_in.data(), h2d_src, input_bytes, cudaMemcpyHostToDevice, stream);
    if (h2d_err != cudaSuccess) {
        return abort_and_sync(cuda::make_cuda_error(
            h2d_err, "cudaMemcpyAsync H2D reduction", __FILE__, __LINE__));
    }
    if (record_timings) {
        status = impl.h2d_timer.stop(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
        status = impl.kernel_timer.start(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
    }

    const float* d_result_ptr = nullptr;
    status = cuda::launch_reduce_sum_opt(impl.d_reduction_in.data(),
                                         impl.d_reduction_scratch_a.data(),
                                         impl.d_reduction_scratch_b.data(),
                                         count,
                                         &d_result_ptr,
                                         stream);
    if (!status.ok()) {
        return abort_and_sync(status);
    }

    if (record_timings) {
        status = impl.kernel_timer.stop(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
        status = impl.d2h_timer.start(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
    }

    const cudaError_t d2h_err = cudaMemcpyAsync(
        d2h_dst, d_result_ptr, sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (d2h_err != cudaSuccess) {
        return abort_and_sync(cuda::make_cuda_error(
            d2h_err, "cudaMemcpyAsync D2H reduction", __FILE__, __LINE__));
    }

    if (record_timings) {
        status = impl.d2h_timer.stop(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
    }

    status = impl.stream.synchronize();
    if (!status.ok()) {
        return status;
    }

    float h2d_ms = 0.0f;
    float kernel_ms = 0.0f;
    float d2h_ms = 0.0f;
    if (record_timings) {
        status = impl.h2d_timer.elapsed_ms(h2d_ms);
        if (!status.ok()) {
            return status;
        }
        status = impl.kernel_timer.elapsed_ms(kernel_ms);
        if (!status.ok()) {
            return status;
        }
        status = impl.d2h_timer.elapsed_ms(d2h_ms);
        if (!status.ok()) {
            return status;
        }
    }

    float total_sum = 0.0f;
    std::memcpy(&total_sum, d2h_dst, sizeof(float));

    const auto total_end = std::chrono::steady_clock::now();
    const float total_ms =
        std::chrono::duration<float, std::milli>(total_end - total_start).count();

    if (out_timings != nullptr) {
        out_timings->h2d_ms = h2d_ms;
        out_timings->kernel_ms = kernel_ms;
        out_timings->kernel_horizontal_ms = 0.0f;
        out_timings->kernel_vertical_ms = 0.0f;
        out_timings->d2h_ms = d2h_ms;
        out_timings->total_ms = total_ms;
    }

    out_result.sum = static_cast<double>(total_sum);
    out_result.average = out_result.sum / static_cast<double>(count);
    out_result.count = count;
    return Status::Ok();
}

Status matmul_cuda_baseline_impl(const MatrixBuffer& a,
                                 const MatrixBuffer& b,
                                 MatrixBuffer& c,
                                 GpuTimings* out_timings) {
    Status status = validate_matmul_inputs(a, b);
    if (!status.ok()) {
        return status;
    }

    MatrixBuffer result;
    status = MatrixBuffer::create(a.rows, b.cols, result);
    if (!status.ok()) {
        return status;
    }

    cuda::GpuTimer timer;
    status = timer.init();
    if (!status.ok()) {
        return status;
    }

    const auto total_start = std::chrono::steady_clock::now();

    cuda::DeviceBuffer<float> d_a;
    cuda::DeviceBuffer<float> d_b;
    cuda::DeviceBuffer<float> d_c;

    status = d_a.allocate(a.element_count());
    if (!status.ok()) {
        return status;
    }
    status = d_b.allocate(b.element_count());
    if (!status.ok()) {
        return status;
    }
    status = d_c.allocate(result.element_count());
    if (!status.ok()) {
        return status;
    }

    float h2d_ms = 0.0f;
    float kernel_ms = 0.0f;
    float d2h_ms = 0.0f;

    status = timer.start();
    if (!status.ok()) {
        return status;
    }
    status = d_a.copy_from_host(a.data.data(), a.element_count());
    if (!status.ok()) {
        return status;
    }
    status = d_b.copy_from_host(b.data.data(), b.element_count());
    if (!status.ok()) {
        return status;
    }
    status = timer.stop();
    if (!status.ok()) {
        return status;
    }
    status = timer.elapsed_ms(h2d_ms);
    if (!status.ok()) {
        return status;
    }

    status = timer.start();
    if (!status.ok()) {
        return status;
    }
    status = cuda::launch_matmul_baseline(
        d_a.data(), d_b.data(), d_c.data(), a.rows, a.cols, b.cols);
    if (!status.ok()) {
        return status;
    }
    status = timer.stop();
    if (!status.ok()) {
        return status;
    }
    status = timer.elapsed_ms(kernel_ms);
    if (!status.ok()) {
        return status;
    }

    status = timer.start();
    if (!status.ok()) {
        return status;
    }
    status = d_c.copy_to_host(result.data.data(), result.element_count());
    if (!status.ok()) {
        return status;
    }
    status = timer.stop();
    if (!status.ok()) {
        return status;
    }
    status = timer.elapsed_ms(d2h_ms);
    if (!status.ok()) {
        return status;
    }

    status = d_c.free();
    if (!status.ok()) {
        return status;
    }
    status = d_b.free();
    if (!status.ok()) {
        return status;
    }
    status = d_a.free();
    if (!status.ok()) {
        return status;
    }

    const auto total_end = std::chrono::steady_clock::now();
    const float total_ms =
        std::chrono::duration<float, std::milli>(total_end - total_start).count();

    if (out_timings != nullptr) {
        out_timings->h2d_ms = h2d_ms;
        out_timings->kernel_ms = kernel_ms;
        out_timings->kernel_horizontal_ms = 0.0f;
        out_timings->kernel_vertical_ms = 0.0f;
        out_timings->d2h_ms = d2h_ms;
        out_timings->total_ms = total_ms;
    }

    c = std::move(result);
    return Status::Ok();
}

Status matmul_cuda_opt_impl(const MatrixBuffer& a,
                            const MatrixBuffer& b,
                            MatrixBuffer& c,
                            ExecutionContext& context,
                            GpuTimings* out_timings) {
    Status status = validate_matmul_inputs(a, b);
    if (!status.ok()) {
        return status;
    }
    if (context.impl() == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "ExecutionContext has been moved-from or is null.");
    }

    ExecutionContext::Impl& impl = *context.impl();
    const ExecutionContextOptions& opts = context.options();
    const bool record_timings = (out_timings != nullptr);

    const std::size_t elems_a = a.element_count();
    const std::size_t elems_b = b.element_count();
    const std::size_t elems_c =
        static_cast<std::size_t>(a.rows) * static_cast<std::size_t>(b.cols);
    const std::size_t bytes_a = a.byte_size();
    const std::size_t bytes_b = b.byte_size();
    const std::size_t bytes_c = elems_c * sizeof(float);

    const auto total_start = std::chrono::steady_clock::now();

    status = impl.ensure_stream_and_timers(record_timings);
    if (!status.ok()) {
        return status;
    }

    bool reallocated = false;
    status = impl.d_matmul_a.ensure_capacity(elems_a, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.device_alloc_count;
    }

    status = impl.d_matmul_b.ensure_capacity(elems_b, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.device_alloc_count;
    }

    status = impl.d_matmul_c.ensure_capacity(elems_c, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.device_alloc_count;
    }

    const std::size_t max_pinned =
        opts.enable_pinned_memory ? opts.max_pinned_bytes_per_buffer : 0;

    bool use_pinned_in = false;
    const std::size_t max_size = std::numeric_limits<std::size_t>::max();
    if (max_pinned > 0 && bytes_a <= max_size - bytes_b) {
        const std::size_t total_in_bytes = bytes_a + bytes_b;
        status = impl.h_pinned_input.ensure_capacity(
            total_in_bytes, max_pinned, use_pinned_in, &reallocated);
        if (!status.ok()) {
            return status;
        }
        if (reallocated) {
            ++impl.pinned_alloc_count;
        }
    }

    bool use_pinned_out = false;
    status = impl.h_pinned_output.ensure_capacity(
        bytes_c, max_pinned, use_pinned_out, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.pinned_alloc_count;
    }

    impl.last_used_pinned_input = use_pinned_in;
    impl.last_used_pinned_output = use_pinned_out;

    const void* h2d_src_a = a.data.data();
    const void* h2d_src_b = b.data.data();
    if (use_pinned_in) {
        std::memcpy(impl.h_pinned_input.data(), a.data.data(), bytes_a);
        std::memcpy(impl.h_pinned_input.data() + bytes_a, b.data.data(), bytes_b);
        h2d_src_a = impl.h_pinned_input.data();
        h2d_src_b = impl.h_pinned_input.data() + bytes_a;
    }

    MatrixBuffer pageable_result;
    void* d2h_dst = nullptr;
    if (use_pinned_out) {
        d2h_dst = impl.h_pinned_output.data();
    } else {
        status = MatrixBuffer::create(a.rows, b.cols, pageable_result);
        if (!status.ok()) {
            return status;
        }
        d2h_dst = pageable_result.data.data();
    }

    const cudaStream_t stream = impl.stream.get();
    auto abort_and_sync = [&](const Status& err) -> Status {
        (void)impl.stream.synchronize();
        return err;
    };

    if (record_timings) {
        status = impl.h2d_timer.start(stream);
        if (!status.ok()) {
            return status;
        }
    }
    cudaError_t cuda_err = cudaMemcpyAsync(
        impl.d_matmul_a.data(), h2d_src_a, bytes_a, cudaMemcpyHostToDevice, stream);
    if (cuda_err != cudaSuccess) {
        return abort_and_sync(cuda::make_cuda_error(
            cuda_err, "cudaMemcpyAsync H2D matmul A", __FILE__, __LINE__));
    }
    cuda_err = cudaMemcpyAsync(
        impl.d_matmul_b.data(), h2d_src_b, bytes_b, cudaMemcpyHostToDevice, stream);
    if (cuda_err != cudaSuccess) {
        return abort_and_sync(cuda::make_cuda_error(
            cuda_err, "cudaMemcpyAsync H2D matmul B", __FILE__, __LINE__));
    }
    if (record_timings) {
        status = impl.h2d_timer.stop(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
        status = impl.kernel_timer.start(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
    }

    status = cuda::launch_matmul_tiled(impl.d_matmul_a.data(),
                                       impl.d_matmul_b.data(),
                                       impl.d_matmul_c.data(),
                                       a.rows,
                                       a.cols,
                                       b.cols,
                                       stream);
    if (!status.ok()) {
        return abort_and_sync(status);
    }

    if (record_timings) {
        status = impl.kernel_timer.stop(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
        status = impl.d2h_timer.start(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
    }

    cuda_err = cudaMemcpyAsync(
        d2h_dst, impl.d_matmul_c.data(), bytes_c, cudaMemcpyDeviceToHost, stream);
    if (cuda_err != cudaSuccess) {
        return abort_and_sync(cuda::make_cuda_error(
            cuda_err, "cudaMemcpyAsync D2H matmul C", __FILE__, __LINE__));
    }
    if (record_timings) {
        status = impl.d2h_timer.stop(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
    }

    status = impl.stream.synchronize();
    if (!status.ok()) {
        return status;
    }

    float h2d_ms = 0.0f;
    float kernel_ms = 0.0f;
    float d2h_ms = 0.0f;
    if (record_timings) {
        status = impl.h2d_timer.elapsed_ms(h2d_ms);
        if (!status.ok()) {
            return status;
        }
        status = impl.kernel_timer.elapsed_ms(kernel_ms);
        if (!status.ok()) {
            return status;
        }
        status = impl.d2h_timer.elapsed_ms(d2h_ms);
        if (!status.ok()) {
            return status;
        }
    }

    if (use_pinned_out) {
        c.rows = a.rows;
        c.cols = b.cols;
        if (c.data.size() != elems_c) {
            c.data.resize(elems_c);
        }
        std::memcpy(c.data.data(), impl.h_pinned_output.data(), bytes_c);
    } else {
        c = std::move(pageable_result);
    }

    const auto total_end = std::chrono::steady_clock::now();
    const float total_ms =
        std::chrono::duration<float, std::milli>(total_end - total_start).count();

    if (out_timings != nullptr) {
        out_timings->h2d_ms = h2d_ms;
        out_timings->kernel_ms = kernel_ms;
        out_timings->kernel_horizontal_ms = 0.0f;
        out_timings->kernel_vertical_ms = 0.0f;
        out_timings->d2h_ms = d2h_ms;
        out_timings->total_ms = total_ms;
    }

    return Status::Ok();
}

Status scan_cuda_baseline_impl(const std::int32_t* input,
                               std::size_t count,
                               std::vector<std::int32_t>& output,
                               GpuTimings* out_timings) {
    if (count > 0 && input == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input array pointer must not be null when count > 0.");
    }
    if (count == 0) {
        output.clear();
        if (out_timings != nullptr) {
            *out_timings = GpuTimings{};
        }
        return Status::Ok();
    }

    const std::size_t scratch64_elems =
        std::max<std::size_t>(1, cuda::scan_baseline_scratch64_required(count));

    cuda::GpuTimer timer;
    Status status = timer.init();
    if (!status.ok()) {
        return status;
    }

    const auto total_start = std::chrono::steady_clock::now();

    cuda::DeviceBuffer<std::int32_t> d_in;
    cuda::DeviceBuffer<long long> d_local64;
    cuda::DeviceBuffer<long long> d_scratch64;
    cuda::DeviceBuffer<std::int32_t> d_out;
    cuda::DeviceBuffer<int> d_overflow;

    status = d_in.allocate(count);
    if (!status.ok()) {
        return status;
    }
    status = d_local64.allocate(count);
    if (!status.ok()) {
        return status;
    }
    status = d_scratch64.allocate(scratch64_elems);
    if (!status.ok()) {
        return status;
    }
    status = d_out.allocate(count);
    if (!status.ok()) {
        return status;
    }
    status = d_overflow.allocate(1);
    if (!status.ok()) {
        return status;
    }

    cudaError_t cuda_err = cudaMemset(d_overflow.data(), 0, sizeof(int));
    if (cuda_err != cudaSuccess) {
        return cuda::make_cuda_error(
            cuda_err, "cudaMemset scan baseline overflow flag", __FILE__, __LINE__);
    }

    float h2d_ms = 0.0f;
    float kernel_ms = 0.0f;
    float d2h_ms = 0.0f;

    status = timer.start();
    if (!status.ok()) {
        return status;
    }
    status = d_in.copy_from_host(input, count);
    if (!status.ok()) {
        return status;
    }
    status = timer.stop();
    if (!status.ok()) {
        return status;
    }
    status = timer.elapsed_ms(h2d_ms);
    if (!status.ok()) {
        return status;
    }

    status = timer.start();
    if (!status.ok()) {
        return status;
    }
    status = cuda::launch_inclusive_scan_baseline(d_in.data(),
                                                  d_local64.data(),
                                                  d_scratch64.data(),
                                                  d_out.data(),
                                                  d_overflow.data(),
                                                  count);
    if (!status.ok()) {
        return status;
    }
    status = timer.stop();
    if (!status.ok()) {
        return status;
    }
    status = timer.elapsed_ms(kernel_ms);
    if (!status.ok()) {
        return status;
    }

    std::vector<std::int32_t> result(count);
    int overflow_flag = 0;

    status = timer.start();
    if (!status.ok()) {
        return status;
    }
    status = d_out.copy_to_host(result.data(), count);
    if (!status.ok()) {
        return status;
    }
    status = d_overflow.copy_to_host(&overflow_flag, 1);
    if (!status.ok()) {
        return status;
    }
    status = timer.stop();
    if (!status.ok()) {
        return status;
    }
    status = timer.elapsed_ms(d2h_ms);
    if (!status.ok()) {
        return status;
    }

    status = d_overflow.free();
    if (!status.ok()) {
        return status;
    }
    status = d_out.free();
    if (!status.ok()) {
        return status;
    }
    status = d_scratch64.free();
    if (!status.ok()) {
        return status;
    }
    status = d_local64.free();
    if (!status.ok()) {
        return status;
    }
    status = d_in.free();
    if (!status.ok()) {
        return status;
    }

    if (overflow_flag != 0) {
        return Status::Error(
            StatusCode::InvalidArgument,
            "Inclusive prefix sum overflowed signed 32-bit integer range [INT32_MIN, INT32_MAX].");
    }

    const auto total_end = std::chrono::steady_clock::now();
    const float total_ms =
        std::chrono::duration<float, std::milli>(total_end - total_start).count();

    if (out_timings != nullptr) {
        out_timings->h2d_ms = h2d_ms;
        out_timings->kernel_ms = kernel_ms;
        out_timings->kernel_horizontal_ms = 0.0f;
        out_timings->kernel_vertical_ms = 0.0f;
        out_timings->d2h_ms = d2h_ms;
        out_timings->total_ms = total_ms;
    }

    output = std::move(result);
    return Status::Ok();
}

Status scan_cuda_opt_impl(const std::int32_t* input,
                          std::size_t count,
                          std::vector<std::int32_t>& output,
                          ExecutionContext& context,
                          GpuTimings* out_timings) {
    if (count > 0 && input == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input array pointer must not be null when count > 0.");
    }
    if (count == 0) {
        output.clear();
        if (out_timings != nullptr) {
            *out_timings = GpuTimings{};
        }
        return Status::Ok();
    }
    if (context.impl() == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "ExecutionContext has been moved-from or is null.");
    }
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(std::int32_t)) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input array byte size exceeds addressable limits.");
    }

    ExecutionContext::Impl& impl = *context.impl();
    const ExecutionContextOptions& opts = context.options();
    const bool record_timings = (out_timings != nullptr);

    const std::size_t io_bytes = count * sizeof(std::int32_t);
    const std::size_t scratch64_elems =
        std::max<std::size_t>(1, cuda::scan_opt_scratch64_required(count));

    const auto total_start = std::chrono::steady_clock::now();

    Status status = impl.ensure_stream_and_timers(record_timings);
    if (!status.ok()) {
        return status;
    }

    bool reallocated = false;
    status = impl.d_scan_in.ensure_capacity(count, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.device_alloc_count;
    }

    status = impl.d_scan_out.ensure_capacity(count, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.device_alloc_count;
    }

    status = impl.d_scan_local64.ensure_capacity(count, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.device_alloc_count;
    }

    status = impl.d_scan_scratch64.ensure_capacity(scratch64_elems, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.device_alloc_count;
    }

    status = impl.d_scan_overflow.ensure_capacity(1, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.device_alloc_count;
    }

    const std::size_t max_pinned =
        opts.enable_pinned_memory ? opts.max_pinned_bytes_per_buffer : 0;

    bool use_pinned_in = false;
    status = impl.h_pinned_input.ensure_capacity(
        io_bytes, max_pinned, use_pinned_in, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.pinned_alloc_count;
    }

    bool use_pinned_out = false;
    status = impl.h_pinned_output.ensure_capacity(
        io_bytes, max_pinned, use_pinned_out, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.pinned_alloc_count;
    }

    impl.last_used_pinned_input = use_pinned_in;
    impl.last_used_pinned_output = use_pinned_out;

    const void* h2d_src = input;
    if (use_pinned_in) {
        std::memcpy(impl.h_pinned_input.data(), input, io_bytes);
        h2d_src = impl.h_pinned_input.data();
    }

    std::vector<std::int32_t> pageable_result;
    void* d2h_dst = nullptr;
    if (use_pinned_out) {
        d2h_dst = impl.h_pinned_output.data();
    } else {
        pageable_result.resize(count);
        d2h_dst = pageable_result.data();
    }

    const cudaStream_t stream = impl.stream.get();
    auto abort_and_sync = [&](const Status& err) -> Status {
        (void)impl.stream.synchronize();
        return err;
    };

    // Always reset device overflow state before scan kernels execute on this stream.
    cudaError_t cuda_err = cudaMemsetAsync(
        impl.d_scan_overflow.data(), 0, sizeof(int), stream);
    if (cuda_err != cudaSuccess) {
        return abort_and_sync(cuda::make_cuda_error(
            cuda_err, "cudaMemsetAsync scan opt overflow flag", __FILE__, __LINE__));
    }

    if (record_timings) {
        status = impl.h2d_timer.start(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
    }
    cuda_err = cudaMemcpyAsync(
        impl.d_scan_in.data(), h2d_src, io_bytes, cudaMemcpyHostToDevice, stream);
    if (cuda_err != cudaSuccess) {
        return abort_and_sync(cuda::make_cuda_error(
            cuda_err, "cudaMemcpyAsync H2D scan input", __FILE__, __LINE__));
    }
    if (record_timings) {
        status = impl.h2d_timer.stop(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
        status = impl.kernel_timer.start(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
    }

    status = cuda::launch_inclusive_scan_opt(impl.d_scan_in.data(),
                                             impl.d_scan_local64.data(),
                                             impl.d_scan_scratch64.data(),
                                             impl.d_scan_out.data(),
                                             impl.d_scan_overflow.data(),
                                             count,
                                             stream);
    if (!status.ok()) {
        return abort_and_sync(status);
    }

    if (record_timings) {
        status = impl.kernel_timer.stop(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
        status = impl.d2h_timer.start(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
    }

    cuda_err = cudaMemcpyAsync(
        d2h_dst, impl.d_scan_out.data(), io_bytes, cudaMemcpyDeviceToHost, stream);
    if (cuda_err != cudaSuccess) {
        return abort_and_sync(cuda::make_cuda_error(
            cuda_err, "cudaMemcpyAsync D2H scan output", __FILE__, __LINE__));
    }
    int overflow_flag = 0;
    cuda_err = cudaMemcpyAsync(&overflow_flag,
                               impl.d_scan_overflow.data(),
                               sizeof(int),
                               cudaMemcpyDeviceToHost,
                               stream);
    if (cuda_err != cudaSuccess) {
        return abort_and_sync(cuda::make_cuda_error(
            cuda_err, "cudaMemcpyAsync D2H scan overflow flag", __FILE__, __LINE__));
    }
    if (record_timings) {
        status = impl.d2h_timer.stop(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
    }

    status = impl.stream.synchronize();
    if (!status.ok()) {
        return status;
    }

    if (overflow_flag != 0) {
        return Status::Error(
            StatusCode::InvalidArgument,
            "Inclusive prefix sum overflowed signed 32-bit integer range [INT32_MIN, INT32_MAX].");
    }

    float h2d_ms = 0.0f;
    float kernel_ms = 0.0f;
    float d2h_ms = 0.0f;
    if (record_timings) {
        status = impl.h2d_timer.elapsed_ms(h2d_ms);
        if (!status.ok()) {
            return status;
        }
        status = impl.kernel_timer.elapsed_ms(kernel_ms);
        if (!status.ok()) {
            return status;
        }
        status = impl.d2h_timer.elapsed_ms(d2h_ms);
        if (!status.ok()) {
            return status;
        }
    }

    if (use_pinned_out) {
        output.resize(count);
        std::memcpy(output.data(), impl.h_pinned_output.data(), io_bytes);
    } else {
        output = std::move(pageable_result);
    }

    const auto total_end = std::chrono::steady_clock::now();
    const float total_ms =
        std::chrono::duration<float, std::milli>(total_end - total_start).count();

    if (out_timings != nullptr) {
        out_timings->h2d_ms = h2d_ms;
        out_timings->kernel_ms = kernel_ms;
        out_timings->kernel_horizontal_ms = 0.0f;
        out_timings->kernel_vertical_ms = 0.0f;
        out_timings->d2h_ms = d2h_ms;
        out_timings->total_ms = total_ms;
    }

    return Status::Ok();
}

Status histogram_cuda_baseline_impl(const std::uint8_t* data,
                                    std::size_t count,
                                    std::vector<std::uint64_t>& out_bins,
                                    GpuTimings* out_timings) {
    static_assert(sizeof(unsigned long long) == sizeof(std::uint64_t),
                  "CUDA 64-bit histogram counters require 64-bit unsigned long long.");

    if (count > 0 && data == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input array pointer must not be null when count > 0.");
    }
    if (count == 0) {
        out_bins.assign(kHistogramBins, 0ULL);
        if (out_timings != nullptr) {
            *out_timings = GpuTimings{};
        }
        return Status::Ok();
    }

    cuda::GpuTimer timer;
    Status status = timer.init();
    if (!status.ok()) {
        return status;
    }

    const auto total_start = std::chrono::steady_clock::now();

    cuda::DeviceBuffer<std::uint8_t> d_in;
    cuda::DeviceBuffer<unsigned long long> d_bins;

    status = d_in.allocate(count);
    if (!status.ok()) {
        return status;
    }
    status = d_bins.allocate(kHistogramBins);
    if (!status.ok()) {
        return status;
    }

    float h2d_ms = 0.0f;
    float kernel_ms = 0.0f;
    float d2h_ms = 0.0f;

    status = timer.start();
    if (!status.ok()) {
        return status;
    }
    status = d_in.copy_from_host(data, count);
    if (!status.ok()) {
        return status;
    }
    status = timer.stop();
    if (!status.ok()) {
        return status;
    }
    status = timer.elapsed_ms(h2d_ms);
    if (!status.ok()) {
        return status;
    }

    status = timer.start();
    if (!status.ok()) {
        return status;
    }
    status = cuda::launch_histogram_baseline(d_in.data(), d_bins.data(), count);
    if (!status.ok()) {
        return status;
    }
    status = timer.stop();
    if (!status.ok()) {
        return status;
    }
    status = timer.elapsed_ms(kernel_ms);
    if (!status.ok()) {
        return status;
    }

    std::vector<unsigned long long> raw_bins(kHistogramBins, 0ULL);
    status = timer.start();
    if (!status.ok()) {
        return status;
    }
    status = d_bins.copy_to_host(raw_bins.data(), kHistogramBins);
    if (!status.ok()) {
        return status;
    }
    status = timer.stop();
    if (!status.ok()) {
        return status;
    }
    status = timer.elapsed_ms(d2h_ms);
    if (!status.ok()) {
        return status;
    }

    status = d_bins.free();
    if (!status.ok()) {
        return status;
    }
    status = d_in.free();
    if (!status.ok()) {
        return status;
    }

    std::vector<std::uint64_t> result(kHistogramBins, 0ULL);
    for (std::size_t i = 0; i < kHistogramBins; ++i) {
        result[i] = static_cast<std::uint64_t>(raw_bins[i]);
    }

    const auto total_end = std::chrono::steady_clock::now();
    const float total_ms =
        std::chrono::duration<float, std::milli>(total_end - total_start).count();

    if (out_timings != nullptr) {
        out_timings->h2d_ms = h2d_ms;
        out_timings->kernel_ms = kernel_ms;
        out_timings->kernel_horizontal_ms = 0.0f;
        out_timings->kernel_vertical_ms = 0.0f;
        out_timings->d2h_ms = d2h_ms;
        out_timings->total_ms = total_ms;
    }

    out_bins = std::move(result);
    return Status::Ok();
}

using HistogramKernelLaunchFn = Status (*)(const std::uint8_t*,
                                           unsigned long long*,
                                           std::size_t,
                                           cudaStream_t);

Status histogram_cuda_with_context_impl(const std::uint8_t* data,
                                        std::size_t count,
                                        std::vector<std::uint64_t>& out_bins,
                                        ExecutionContext& context,
                                        GpuTimings* out_timings,
                                        HistogramKernelLaunchFn launch_fn) {
    static_assert(sizeof(unsigned long long) == sizeof(std::uint64_t),
                  "CUDA 64-bit histogram counters require 64-bit unsigned long long.");

    if (count > 0 && data == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input array pointer must not be null when count > 0.");
    }
    if (count == 0) {
        out_bins.assign(kHistogramBins, 0ULL);
        if (out_timings != nullptr) {
            *out_timings = GpuTimings{};
        }
        return Status::Ok();
    }
    if (context.impl() == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "ExecutionContext has been moved-from or is null.");
    }

    ExecutionContext::Impl& impl = *context.impl();
    const ExecutionContextOptions& opts = context.options();
    const bool record_timings = (out_timings != nullptr);
    const std::size_t out_bytes = kHistogramBins * sizeof(unsigned long long);

    const auto total_start = std::chrono::steady_clock::now();

    Status status = impl.ensure_stream_and_timers(record_timings);
    if (!status.ok()) {
        return status;
    }

    bool reallocated = false;
    status = impl.d_histogram_in.ensure_capacity(count, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.device_alloc_count;
    }

    status = impl.d_histogram_bins.ensure_capacity(kHistogramBins, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.device_alloc_count;
    }

    const std::size_t max_pinned =
        opts.enable_pinned_memory ? opts.max_pinned_bytes_per_buffer : 0;

    bool use_pinned_in = false;
    status = impl.h_pinned_input.ensure_capacity(
        count, max_pinned, use_pinned_in, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.pinned_alloc_count;
    }

    bool use_pinned_out = false;
    status = impl.h_pinned_output.ensure_capacity(
        out_bytes, max_pinned, use_pinned_out, &reallocated);
    if (!status.ok()) {
        return status;
    }
    if (reallocated) {
        ++impl.pinned_alloc_count;
    }

    impl.last_used_pinned_input = use_pinned_in;
    impl.last_used_pinned_output = use_pinned_out;

    const void* h2d_src = data;
    if (use_pinned_in) {
        std::memcpy(impl.h_pinned_input.data(), data, count);
        h2d_src = impl.h_pinned_input.data();
    }

    std::vector<unsigned long long> pageable_raw;
    void* d2h_dst = nullptr;
    if (use_pinned_out) {
        d2h_dst = impl.h_pinned_output.data();
    } else {
        pageable_raw.assign(kHistogramBins, 0ULL);
        d2h_dst = pageable_raw.data();
    }

    const cudaStream_t stream = impl.stream.get();
    auto abort_and_sync = [&](const Status& err) -> Status {
        (void)impl.stream.synchronize();
        return err;
    };

    if (record_timings) {
        status = impl.h2d_timer.start(stream);
        if (!status.ok()) {
            return status;
        }
    }
    cudaError_t cuda_err = cudaMemcpyAsync(
        impl.d_histogram_in.data(), h2d_src, count, cudaMemcpyHostToDevice, stream);
    if (cuda_err != cudaSuccess) {
        return abort_and_sync(cuda::make_cuda_error(
            cuda_err, "cudaMemcpyAsync H2D histogram input", __FILE__, __LINE__));
    }
    if (record_timings) {
        status = impl.h2d_timer.stop(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
        status = impl.kernel_timer.start(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
    }

    status = launch_fn(
        impl.d_histogram_in.data(), impl.d_histogram_bins.data(), count, stream);
    if (!status.ok()) {
        return abort_and_sync(status);
    }

    if (record_timings) {
        status = impl.kernel_timer.stop(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
        status = impl.d2h_timer.start(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
    }

    cuda_err = cudaMemcpyAsync(
        d2h_dst, impl.d_histogram_bins.data(), out_bytes, cudaMemcpyDeviceToHost, stream);
    if (cuda_err != cudaSuccess) {
        return abort_and_sync(cuda::make_cuda_error(
            cuda_err, "cudaMemcpyAsync D2H histogram output", __FILE__, __LINE__));
    }
    if (record_timings) {
        status = impl.d2h_timer.stop(stream);
        if (!status.ok()) {
            return abort_and_sync(status);
        }
    }

    status = impl.stream.synchronize();
    if (!status.ok()) {
        return status;
    }

    float h2d_ms = 0.0f;
    float kernel_ms = 0.0f;
    float d2h_ms = 0.0f;
    if (record_timings) {
        status = impl.h2d_timer.elapsed_ms(h2d_ms);
        if (!status.ok()) {
            return status;
        }
        status = impl.kernel_timer.elapsed_ms(kernel_ms);
        if (!status.ok()) {
            return status;
        }
        status = impl.d2h_timer.elapsed_ms(d2h_ms);
        if (!status.ok()) {
            return status;
        }
    }

    if (use_pinned_out) {
        pageable_raw.resize(kHistogramBins);
        std::memcpy(pageable_raw.data(), impl.h_pinned_output.data(), out_bytes);
    }
    std::vector<std::uint64_t> result(kHistogramBins, 0ULL);
    for (std::size_t i = 0; i < kHistogramBins; ++i) {
        result[i] = static_cast<std::uint64_t>(pageable_raw[i]);
    }

    const auto total_end = std::chrono::steady_clock::now();
    const float total_ms =
        std::chrono::duration<float, std::milli>(total_end - total_start).count();

    if (out_timings != nullptr) {
        out_timings->h2d_ms = h2d_ms;
        out_timings->kernel_ms = kernel_ms;
        out_timings->kernel_horizontal_ms = 0.0f;
        out_timings->kernel_vertical_ms = 0.0f;
        out_timings->d2h_ms = d2h_ms;
        out_timings->total_ms = total_ms;
    }

    out_bins = std::move(result);
    return Status::Ok();
}

Status histogram_cuda_opt_impl(const std::uint8_t* data,
                               std::size_t count,
                               std::vector<std::uint64_t>& out_bins,
                               ExecutionContext& context,
                               GpuTimings* out_timings) {
    return histogram_cuda_with_context_impl(
        data, count, out_bins, context, out_timings, cuda::launch_histogram_opt);
}

Status histogram_cuda_advanced_impl(const std::uint8_t* data,
                                    std::size_t count,
                                    std::vector<std::uint64_t>& out_bins,
                                    ExecutionContext& context,
                                    GpuTimings* out_timings) {
    return histogram_cuda_with_context_impl(
        data, count, out_bins, context, out_timings, cuda::launch_histogram_advanced);
}

Status convolution_cuda_baseline_impl(const ImageBuffer& input,
                                      ImageBuffer& output,
                                      const ConvolutionConfig& config,
                                      GpuTimings* out_timings) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }
    const Status kernel_status = validate_convolution_kernel(config.kernel);
    if (!kernel_status.ok()) {
        return kernel_status;
    }

    const int anchor_x = config.kernel.resolved_anchor_x();
    const int anchor_y = config.kernel.resolved_anchor_y();
    return run_weighted_baseline_kernel(
        input,
        config.kernel.weights,
        output,
        out_timings,
        [&](const std::uint8_t* d_in,
            std::uint8_t* d_out,
            const float* d_weights) -> Status {
            return cuda::launch_convolution_baseline(d_in,
                                                     d_out,
                                                     d_weights,
                                                     input.width,
                                                     input.height,
                                                     input.channels,
                                                     config.kernel.width,
                                                     config.kernel.height,
                                                     anchor_x,
                                                     anchor_y,
                                                     config.border_mode,
                                                     config.preserve_alpha);
        });
}

Status convolution_cuda_shared_impl(const ImageBuffer& input,
                                    ImageBuffer& output,
                                    const ConvolutionConfig& config,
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

    const int anchor_x = config.kernel.resolved_anchor_x();
    const int anchor_y = config.kernel.resolved_anchor_y();
    return run_opt_pipeline(
        context,
        input,
        input.channels,
        &config.kernel.weights,
        output,
        out_timings,
        [&](const std::uint8_t* d_in,
            std::uint8_t* d_out,
            const float* d_weights,
            cudaStream_t stream) -> Status {
            return cuda::launch_convolution_shared(d_in,
                                                   d_out,
                                                   d_weights,
                                                   input.width,
                                                   input.height,
                                                   input.channels,
                                                   config.kernel.width,
                                                   config.kernel.height,
                                                   anchor_x,
                                                   anchor_y,
                                                   config.border_mode,
                                                   config.preserve_alpha,
                                                   stream);
        });
}

Status resize_cuda_baseline_impl(const ImageBuffer& input,
                                 ImageBuffer& output,
                                 const ResizeConfig& config,
                                 GpuTimings* out_timings) {
    const Status valid = validate_resize_config(input, config);
    if (!valid.ok()) {
        return valid;
    }

    return run_baseline_image_kernel(
        input,
        config.target_width,
        config.target_height,
        input.channels,
        output,
        out_timings,
        [&](const std::uint8_t* d_in, std::uint8_t* d_out) -> Status {
            return cuda::launch_resize_baseline(d_in,
                                                d_out,
                                                input.width,
                                                input.height,
                                                config.target_width,
                                                config.target_height,
                                                input.channels,
                                                config.interpolation,
                                                config.preserve_alpha);
        });
}

Status resize_cuda_opt_impl(const ImageBuffer& input,
                            ImageBuffer& output,
                            const ResizeConfig& config,
                            ExecutionContext& context,
                            GpuTimings* out_timings) {
    const Status valid = validate_resize_config(input, config);
    if (!valid.ok()) {
        return valid;
    }

    std::size_t intermediate_floats = 0;
    if (config.interpolation == InterpolationMode::Bicubic) {
        const std::size_t ac =
            (input.channels == 4 && config.preserve_alpha)
                ? 3u
                : static_cast<std::size_t>(input.channels);
        intermediate_floats = static_cast<std::size_t>(config.target_width) *
                              static_cast<std::size_t>(input.height) * ac;
    }

    return run_opt_pipeline_ex(
        context,
        input,
        config.target_width,
        config.target_height,
        input.channels,
        nullptr,
        intermediate_floats,
        output,
        out_timings,
        [&](const std::uint8_t* d_in,
            std::uint8_t* d_out,
            const float* /*d_w*/,
            float* d_inter,
            cudaStream_t stream) -> Status {
            if (config.interpolation == InterpolationMode::Bicubic) {
                return cuda::launch_resize_bicubic_horiz_opt(d_in,
                                                             d_inter,
                                                             input.width,
                                                             input.height,
                                                             config.target_width,
                                                             input.channels,
                                                             config.preserve_alpha,
                                                             stream);
            }
            return cuda::launch_resize_opt_single_pass(d_in,
                                                       d_out,
                                                       input.width,
                                                       input.height,
                                                       config.target_width,
                                                       config.target_height,
                                                       input.channels,
                                                       config.interpolation,
                                                       config.preserve_alpha,
                                                       stream);
        },
        [&](const std::uint8_t* d_in,
            std::uint8_t* d_out,
            const float* /*d_w*/,
            float* d_inter,
            cudaStream_t stream) -> Status {
            if (config.interpolation != InterpolationMode::Bicubic) {
                return Status::Ok();
            }
            return cuda::launch_resize_bicubic_vert_opt(d_inter,
                                                        d_in,
                                                        d_out,
                                                        input.width,
                                                        input.height,
                                                        config.target_width,
                                                        config.target_height,
                                                        input.channels,
                                                        config.preserve_alpha,
                                                        stream);
        });
}

}  // namespace engine::detail
