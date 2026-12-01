#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "cuda/include/cuda_check.cuh"
#include "engine/types.hpp"

namespace engine::cuda {

namespace {

__device__ inline int clamp_coord(int val, int max_inclusive) {
    return val < 0 ? 0 : (val > max_inclusive ? max_inclusive : val);
}

// Pass 1: horizontal 1D Gaussian convolution from uint8 input to unclamped float
// intermediate buffer (only active channels: 1 for grayscale, 3 for BGR/BGRA).
__global__ void gaussian_blur_horizontal_kernel(const std::uint8_t* __restrict__ input,
                                                float* __restrict__ intermediate,
                                                const float* __restrict__ weights,
                                                int width,
                                                int height,
                                                int channels,
                                                int kernel_size) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);

    if (x >= width || y >= height) {
        return;
    }

    const int radius = (kernel_size - 1) / 2;
    const int active_channels = (channels == 4) ? 3 : channels;
    const std::size_t row_base =
        static_cast<std::size_t>(y) * static_cast<std::size_t>(width);

    float acc[3] = {0.0f, 0.0f, 0.0f};
    for (int dx = -radius; dx <= radius; ++dx) {
        const int sx = clamp_coord(x + dx, width - 1);
        const float w = weights[dx + radius];
        const std::size_t sample_idx =
            (row_base + static_cast<std::size_t>(sx)) * static_cast<std::size_t>(channels);

        for (int c = 0; c < active_channels; ++c) {
            acc[c] += static_cast<float>(input[sample_idx + c]) * w;
        }
    }

    const std::size_t inter_idx =
        (row_base + static_cast<std::size_t>(x)) * static_cast<std::size_t>(active_channels);
    for (int c = 0; c < active_channels; ++c) {
        intermediate[inter_idx + c] = acc[c];
    }
}

// Pass 2: vertical 1D Gaussian convolution from float intermediate buffer to uint8
// output, with clamp-to-edge boundaries and bit-exact alpha preservation for BGRA.
__global__ void gaussian_blur_vertical_kernel(const float* __restrict__ intermediate,
                                              const std::uint8_t* __restrict__ input,
                                              std::uint8_t* __restrict__ output,
                                              const float* __restrict__ weights,
                                              int width,
                                              int height,
                                              int channels,
                                              int kernel_size) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);

    if (x >= width || y >= height) {
        return;
    }

    const int radius = (kernel_size - 1) / 2;
    const int active_channels = (channels == 4) ? 3 : channels;

    float acc[3] = {0.0f, 0.0f, 0.0f};
    for (int dy = -radius; dy <= radius; ++dy) {
        const int sy = clamp_coord(y + dy, height - 1);
        const float w = weights[dy + radius];
        const std::size_t inter_idx =
            (static_cast<std::size_t>(sy) * static_cast<std::size_t>(width) +
             static_cast<std::size_t>(x)) *
            static_cast<std::size_t>(active_channels);

        for (int c = 0; c < active_channels; ++c) {
            acc[c] += intermediate[inter_idx + c] * w;
        }
    }

    const std::size_t out_idx =
        (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
         static_cast<std::size_t>(x)) *
        static_cast<std::size_t>(channels);

    for (int c = 0; c < active_channels; ++c) {
        const float clamped = acc[c] < 0.0f ? 0.0f : (acc[c] > 255.0f ? 255.0f : acc[c]);
        output[out_idx + c] = static_cast<std::uint8_t>(lroundf(clamped));
    }
    if (channels == 4) {
        output[out_idx + 3] = input[out_idx + 3];
    }
}

Status validate_separable_launch(const void* ptr1,
                                 const void* ptr2,
                                 const void* weights,
                                 int width,
                                 int height,
                                 int channels,
                                 int kernel_size) {
    if (ptr1 == nullptr || ptr2 == nullptr || weights == nullptr || width <= 0 || height <= 0 ||
        (channels != 1 && channels != 3 && channels != 4) ||
        (kernel_size != 3 && kernel_size != 5 && kernel_size != 7)) {
        return Status::Error(
            StatusCode::InvalidArgument,
            "Invalid device pointers, dimensions, or kernel size for CUDA separable Gaussian blur.");
    }
    return Status::Ok();
}

}  // namespace

Status launch_gaussian_blur_horizontal(const std::uint8_t* d_input,
                                       float* d_intermediate,
                                       const float* d_weights_1d,
                                       int width,
                                       int height,
                                       int channels,
                                       int kernel_size,
                                       cudaStream_t stream = nullptr) {
    const Status valid = validate_separable_launch(
        d_input, d_intermediate, d_weights_1d, width, height, channels, kernel_size);
    if (!valid.ok()) {
        return valid;
    }

    // 32x8 = 256 threads keeps each 32-thread warp aligned on one contiguous image row.
    constexpr int kBlockWidth = 32;
    constexpr int kBlockHeight = 8;
    const dim3 block(kBlockWidth, kBlockHeight);
    const dim3 grid((width + kBlockWidth - 1) / kBlockWidth,
                    (height + kBlockHeight - 1) / kBlockHeight);

    gaussian_blur_horizontal_kernel<<<grid, block, 0, stream>>>(
        d_input, d_intermediate, d_weights_1d, width, height, channels, kernel_size);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::Ok();
}

Status launch_gaussian_blur_vertical(const float* d_intermediate,
                                     const std::uint8_t* d_input,
                                     std::uint8_t* d_output,
                                     const float* d_weights_1d,
                                     int width,
                                     int height,
                                     int channels,
                                     int kernel_size,
                                     cudaStream_t stream = nullptr) {
    const Status valid = validate_separable_launch(
        d_intermediate, d_output, d_weights_1d, width, height, channels, kernel_size);
    if (!valid.ok()) {
        return valid;
    }
    if (channels == 4 && d_input == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input pointer is required for BGRA alpha preservation.");
    }

    constexpr int kBlockWidth = 32;
    constexpr int kBlockHeight = 8;
    const dim3 block(kBlockWidth, kBlockHeight);
    const dim3 grid((width + kBlockWidth - 1) / kBlockWidth,
                    (height + kBlockHeight - 1) / kBlockHeight);

    gaussian_blur_vertical_kernel<<<grid, block, 0, stream>>>(
        d_intermediate, d_input, d_output, d_weights_1d, width, height, channels, kernel_size);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::Ok();
}

}  // namespace engine::cuda
