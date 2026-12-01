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

// Baseline 2D convolution kernel: each thread computes one output pixel by reading
// neighbors and Gaussian weights directly from global memory with clamp-to-edge bounds.
__global__ void gaussian_blur_baseline_kernel(const std::uint8_t* __restrict__ input,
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
        const int k_row = (dy + radius) * kernel_size;
        const std::size_t row_base =
            static_cast<std::size_t>(sy) * static_cast<std::size_t>(width);

        for (int dx = -radius; dx <= radius; ++dx) {
            const int sx = clamp_coord(x + dx, width - 1);
            const float w = weights[k_row + (dx + radius)];
            const std::size_t sample_idx =
                (row_base + static_cast<std::size_t>(sx)) *
                static_cast<std::size_t>(channels);

            for (int c = 0; c < active_channels; ++c) {
                acc[c] += static_cast<float>(input[sample_idx + c]) * w;
            }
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

}  // namespace

Status launch_gaussian_blur_baseline(const std::uint8_t* d_input,
                                     std::uint8_t* d_output,
                                     const float* d_weights,
                                     int width,
                                     int height,
                                     int channels,
                                     int kernel_size,
                                     cudaStream_t stream = nullptr) {
    if (d_input == nullptr || d_output == nullptr || d_weights == nullptr ||
        width <= 0 || height <= 0 ||
        (channels != 1 && channels != 3 && channels != 4) ||
        (kernel_size != 3 && kernel_size != 5 && kernel_size != 7)) {
        return Status::Error(
            StatusCode::InvalidArgument,
            "Invalid device pointers, dimensions, or kernel size for CUDA Gaussian blur.");
    }

    constexpr int kBlockWidth = 16;
    constexpr int kBlockHeight = 16;
    const dim3 block(kBlockWidth, kBlockHeight);
    const dim3 grid((width + kBlockWidth - 1) / kBlockWidth,
                    (height + kBlockHeight - 1) / kBlockHeight);

    gaussian_blur_baseline_kernel<<<grid, block, 0, stream>>>(
        d_input, d_output, d_weights, width, height, channels, kernel_size);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::Ok();
}

}  // namespace engine::cuda
