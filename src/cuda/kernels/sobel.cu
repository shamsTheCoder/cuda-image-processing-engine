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

__device__ inline float sample_intensity_clamped(const std::uint8_t* __restrict__ input,
                                                 int x,
                                                 int y,
                                                 int width,
                                                 int height,
                                                 int channels) {
    const int sx = clamp_coord(x, width - 1);
    const int sy = clamp_coord(y, height - 1);
    const std::size_t pixel_idx =
        static_cast<std::size_t>(sy) * static_cast<std::size_t>(width) +
        static_cast<std::size_t>(sx);

    if (channels == 1) {
        return static_cast<float>(input[pixel_idx]);
    }

    const std::size_t idx = pixel_idx * static_cast<std::size_t>(channels);
    const float blue = static_cast<float>(input[idx]);
    const float green = static_cast<float>(input[idx + 1]);
    const float red = static_cast<float>(input[idx + 2]);
    return 0.299f * red + 0.587f * green + 0.114f * blue;
}

// Baseline 3x3 Sobel edge detection kernel: each thread converts its 3x3 neighborhood
// to BT.601 grayscale intensity in global memory and computes sqrt(Gx^2 + Gy^2).
__global__ void sobel_baseline_kernel(const std::uint8_t* __restrict__ input,
                                      std::uint8_t* __restrict__ output,
                                      int width,
                                      int height,
                                      int channels) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);

    if (x >= width || y >= height) {
        return;
    }

    const float p00 = sample_intensity_clamped(input, x - 1, y - 1, width, height, channels);
    const float p01 = sample_intensity_clamped(input, x, y - 1, width, height, channels);
    const float p02 = sample_intensity_clamped(input, x + 1, y - 1, width, height, channels);
    const float p10 = sample_intensity_clamped(input, x - 1, y, width, height, channels);
    const float p12 = sample_intensity_clamped(input, x + 1, y, width, height, channels);
    const float p20 = sample_intensity_clamped(input, x - 1, y + 1, width, height, channels);
    const float p21 = sample_intensity_clamped(input, x, y + 1, width, height, channels);
    const float p22 = sample_intensity_clamped(input, x + 1, y + 1, width, height, channels);

    const float gx = -p00 + p02 - 2.0f * p10 + 2.0f * p12 - p20 + p22;
    const float gy = -p00 - 2.0f * p01 - p02 + p20 + 2.0f * p21 + p22;

    const float magnitude = sqrtf(gx * gx + gy * gy);
    const float clamped = magnitude < 0.0f ? 0.0f : (magnitude > 255.0f ? 255.0f : magnitude);
    const std::size_t out_idx =
        static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
        static_cast<std::size_t>(x);
    output[out_idx] = static_cast<std::uint8_t>(lroundf(clamped));
}

}  // namespace

Status launch_sobel_baseline(const std::uint8_t* d_input,
                             std::uint8_t* d_output,
                             int width,
                             int height,
                             int channels,
                             cudaStream_t stream = nullptr) {
    if (d_input == nullptr || d_output == nullptr || width <= 0 || height <= 0 ||
        (channels != 1 && channels != 3 && channels != 4)) {
        return Status::Error(
            StatusCode::InvalidArgument,
            "Invalid device pointers, dimensions, or channel count for CUDA Sobel.");
    }

    constexpr int kBlockWidth = 16;
    constexpr int kBlockHeight = 16;
    const dim3 block(kBlockWidth, kBlockHeight);
    const dim3 grid((width + kBlockWidth - 1) / kBlockWidth,
                    (height + kBlockHeight - 1) / kBlockHeight);

    sobel_baseline_kernel<<<grid, block, 0, stream>>>(d_input, d_output, width, height, channels);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::Ok();
}

}  // namespace engine::cuda
