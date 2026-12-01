#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "cuda/include/cuda_check.cuh"
#include "engine/types.hpp"

namespace engine::cuda {

namespace {

__device__ inline std::uint8_t adjust_channel_device(std::uint8_t value,
                                                     float contrast,
                                                     float brightness) {
    const float adjusted =
        (static_cast<float>(value) - 128.0f) * contrast + 128.0f + brightness;
    const float clamped = adjusted < 0.0f ? 0.0f : (adjusted > 255.0f ? 255.0f : adjusted);
    return static_cast<std::uint8_t>(lroundf(clamped));
}

// Each thread adjusts one pixel (1, 3, or 4 channels), preserving alpha for BGRA.
__global__ void brightness_contrast_baseline_kernel(
    const std::uint8_t* __restrict__ input,
    std::uint8_t* __restrict__ output,
    int width,
    int height,
    int channels,
    float contrast,
    float brightness) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);

    if (x >= width || y >= height) {
        return;
    }

    const std::size_t pixel_idx =
        static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
        static_cast<std::size_t>(x);
    const std::size_t base_idx = pixel_idx * static_cast<std::size_t>(channels);

    if (channels == 1) {
        output[base_idx] = adjust_channel_device(input[base_idx], contrast, brightness);
    } else if (channels == 3) {
        output[base_idx] = adjust_channel_device(input[base_idx], contrast, brightness);
        output[base_idx + 1] =
            adjust_channel_device(input[base_idx + 1], contrast, brightness);
        output[base_idx + 2] =
            adjust_channel_device(input[base_idx + 2], contrast, brightness);
    } else if (channels == 4) {
        output[base_idx] = adjust_channel_device(input[base_idx], contrast, brightness);
        output[base_idx + 1] =
            adjust_channel_device(input[base_idx + 1], contrast, brightness);
        output[base_idx + 2] =
            adjust_channel_device(input[base_idx + 2], contrast, brightness);
        output[base_idx + 3] = input[base_idx + 3];
    }
}

}  // namespace

Status launch_brightness_contrast_baseline(const std::uint8_t* d_input,
                                           std::uint8_t* d_output,
                                           int width,
                                           int height,
                                           int channels,
                                           float contrast,
                                           float brightness,
                                           cudaStream_t stream = nullptr) {
    if (d_input == nullptr || d_output == nullptr || width <= 0 || height <= 0 ||
        (channels != 1 && channels != 3 && channels != 4)) {
        return Status::Error(
            StatusCode::InvalidArgument,
            "Invalid device pointers, dimensions, or channels for CUDA brightness/contrast.");
    }

    constexpr int kBlockWidth = 16;
    constexpr int kBlockHeight = 16;
    const dim3 block(kBlockWidth, kBlockHeight);
    const dim3 grid((width + kBlockWidth - 1) / kBlockWidth,
                    (height + kBlockHeight - 1) / kBlockHeight);

    brightness_contrast_baseline_kernel<<<grid, block, 0, stream>>>(
        d_input, d_output, width, height, channels, contrast, brightness);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::Ok();
}

}  // namespace engine::cuda
