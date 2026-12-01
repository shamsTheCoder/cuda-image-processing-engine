#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "cuda/include/cuda_check.cuh"
#include "engine/types.hpp"

namespace engine::cuda {

namespace {

// Each thread converts one 3-channel BGR pixel into one grayscale pixel.
__global__ void grayscale_bgr_baseline_kernel(const std::uint8_t* __restrict__ input,
                                              std::uint8_t* __restrict__ output,
                                              int width,
                                              int height) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);

    // Guard against threads in the edge blocks that fall outside odd image sizes.
    if (x >= width || y >= height) {
        return;
    }

    const std::size_t pixel_idx =
        static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
        static_cast<std::size_t>(x);
    const std::size_t src_idx = pixel_idx * 3;

    const float blue = static_cast<float>(input[src_idx]);
    const float green = static_cast<float>(input[src_idx + 1]);
    const float red = static_cast<float>(input[src_idx + 2]);

    const float luminance = 0.299f * red + 0.587f * green + 0.114f * blue;
    const long rounded = lroundf(luminance);
    const long clamped = rounded < 0L ? 0L : (rounded > 255L ? 255L : rounded);

    output[pixel_idx] = static_cast<std::uint8_t>(clamped);
}

}  // namespace

Status launch_grayscale_bgr_baseline(const std::uint8_t* d_input,
                                     std::uint8_t* d_output,
                                     int width,
                                     int height,
                                     cudaStream_t stream = nullptr) {
    if (d_input == nullptr || d_output == nullptr || width <= 0 || height <= 0) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Invalid device pointers or dimensions for CUDA grayscale.");
    }

    // 16x16 = 256 threads per block gives a balanced 2D tile for baseline coverage.
    constexpr int kBlockWidth = 16;
    constexpr int kBlockHeight = 16;
    const dim3 block(kBlockWidth, kBlockHeight);
    const dim3 grid((width + kBlockWidth - 1) / kBlockWidth,
                    (height + kBlockHeight - 1) / kBlockHeight);

    grayscale_bgr_baseline_kernel<<<grid, block, 0, stream>>>(d_input, d_output, width, height);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::Ok();
}

}  // namespace engine::cuda
