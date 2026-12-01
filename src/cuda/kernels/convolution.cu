#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "cuda/include/conv_border.cuh"
#include "cuda/include/cuda_check.cuh"
#include "engine/types.hpp"

namespace engine::cuda {

namespace {

// Baseline global-memory 2D convolution kernel: one thread computes one output pixel.
// Implements true discrete convolution by sampling (x + anchor_x - kx, y + anchor_y - ky).
template <int CH, int AC>
__global__ void convolution_baseline_kernel(const std::uint8_t* __restrict__ input,
                                            std::uint8_t* __restrict__ output,
                                            const float* __restrict__ weights,
                                            int width,
                                            int height,
                                            int kernel_width,
                                            int kernel_height,
                                            int anchor_x,
                                            int anchor_y,
                                            int border_mode_code) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);

    if (x >= width || y >= height) {
        return;
    }

    float acc[AC];
#pragma unroll
    for (int c = 0; c < AC; ++c) {
        acc[c] = 0.0f;
    }

    for (int ky = 0; ky < kernel_height; ++ky) {
        const int gy = y + anchor_y - ky;
        const int k_row = ky * kernel_width;
        for (int kx = 0; kx < kernel_width; ++kx) {
            const int gx = x + anchor_x - kx;
            int sx = 0;
            int sy = 0;
            if (!conv_resolve_sample_coords(
                    gx, gy, width, height, border_mode_code, sx, sy)) {
                continue;
            }
            const float w = weights[k_row + kx];
            const std::size_t sample_idx =
                (static_cast<std::size_t>(sy) * static_cast<std::size_t>(width) +
                 static_cast<std::size_t>(sx)) *
                static_cast<std::size_t>(CH);
#pragma unroll
            for (int c = 0; c < AC; ++c) {
                acc[c] +=
                    static_cast<float>(input[sample_idx + static_cast<std::size_t>(c)]) * w;
            }
        }
    }

    const std::size_t out_idx =
        (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
         static_cast<std::size_t>(x)) *
        static_cast<std::size_t>(CH);
#pragma unroll
    for (int c = 0; c < AC; ++c) {
        const float clamped = acc[c] < 0.0f ? 0.0f : (acc[c] > 255.0f ? 255.0f : acc[c]);
        output[out_idx + static_cast<std::size_t>(c)] =
            static_cast<std::uint8_t>(lroundf(clamped));
    }
    if constexpr (CH == 4 && AC == 3) {
        output[out_idx + 3] = input[out_idx + 3];
    }
}

}  // namespace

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
                                   cudaStream_t stream = nullptr) {
    const Status valid = validate_convolution_launch_args(d_input,
                                                          d_output,
                                                          d_weights,
                                                          width,
                                                          height,
                                                          channels,
                                                          kernel_width,
                                                          kernel_height,
                                                          anchor_x,
                                                          anchor_y);
    if (!valid.ok()) {
        return valid;
    }

    constexpr int kBlockWidth = 16;
    constexpr int kBlockHeight = 16;
    const dim3 block(kBlockWidth, kBlockHeight);
    const dim3 grid((width + kBlockWidth - 1) / kBlockWidth,
                    (height + kBlockHeight - 1) / kBlockHeight);
    const int border_code = border_mode_to_code(border_mode);

    if (channels == 1) {
        convolution_baseline_kernel<1, 1><<<grid, block, 0, stream>>>(
            d_input, d_output, d_weights, width, height, kernel_width, kernel_height,
            anchor_x, anchor_y, border_code);
    } else if (channels == 3) {
        convolution_baseline_kernel<3, 3><<<grid, block, 0, stream>>>(
            d_input, d_output, d_weights, width, height, kernel_width, kernel_height,
            anchor_x, anchor_y, border_code);
    } else if (preserve_alpha) {
        convolution_baseline_kernel<4, 3><<<grid, block, 0, stream>>>(
            d_input, d_output, d_weights, width, height, kernel_width, kernel_height,
            anchor_x, anchor_y, border_code);
    } else {
        convolution_baseline_kernel<4, 4><<<grid, block, 0, stream>>>(
            d_input, d_output, d_weights, width, height, kernel_width, kernel_height,
            anchor_x, anchor_y, border_code);
    }

    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::Ok();
}

}  // namespace engine::cuda
