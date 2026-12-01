#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include "cuda/include/conv_border.cuh"
#include "cuda/include/cuda_check.cuh"
#include "engine/types.hpp"

namespace engine::cuda {

namespace {

constexpr int kConvTileW = 16;
constexpr int kConvTileH = 16;

// Shared-memory tiled 2D convolution kernel.
// Dynamic shared memory layout (floats):
//   [0 .. kw*kh - 1]                              : cached kernel weights
//   [kw*kh .. kw*kh + AC * tile_h * stride_x - 1] : channel-planar padded input tile+halo
// For true 2D convolution centered at (anchor_x, anchor_y), sampling (x + anchor_x - kx,
// y + anchor_y - ky) requires left halo = (kw - 1) - anchor_x, right halo = anchor_x,
// top halo = (kh - 1) - anchor_y, bottom halo = anchor_y.
// Total shared tile dimensions are therefore fixed as (BW + kw - 1) x (BH + kh - 1).
// All 256 block threads cooperate in loading before __syncthreads(); edge bounds
// return only after synchronization completes cleanly.
template <int CH, int AC>
__global__ void convolution_shared_kernel(const std::uint8_t* __restrict__ input,
                                          std::uint8_t* __restrict__ output,
                                          const float* __restrict__ weights,
                                          int width,
                                          int height,
                                          int kernel_width,
                                          int kernel_height,
                                          int anchor_x,
                                          int anchor_y,
                                          int border_mode_code) {
    extern __shared__ float s_mem[];

    const int kernel_count = kernel_width * kernel_height;
    float* s_weights = s_mem;
    float* s_tile = s_mem + kernel_count;

    const int tile_w = kConvTileW + kernel_width - 1;
    const int tile_h = kConvTileH + kernel_height - 1;
    const int stride_x = tile_w + ((tile_w & 1) == 0 ? 1 : 0);

    const int halo_left = (kernel_width - 1) - anchor_x;
    const int halo_top = (kernel_height - 1) - anchor_y;

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int bx = static_cast<int>(blockIdx.x) * kConvTileW;
    const int by = static_cast<int>(blockIdx.y) * kConvTileH;
    const int tid = ty * kConvTileW + tx;
    constexpr int kNumThreads = kConvTileW * kConvTileH;

    for (int i = tid; i < kernel_count; i += kNumThreads) {
        s_weights[i] = weights[i];
    }

    const int total_tile_pixels = tile_w * tile_h;
    for (int idx = tid; idx < total_tile_pixels; idx += kNumThreads) {
        const int tile_y = idx / tile_w;
        const int tile_x = idx - tile_y * tile_w;
        const int gy = by - halo_top + tile_y;
        const int gx = bx - halo_left + tile_x;

        int sx = 0;
        int sy = 0;
        const bool in_bounds =
            conv_resolve_sample_coords(gx, gy, width, height, border_mode_code, sx, sy);

        if (in_bounds) {
            const std::size_t sample_idx =
                (static_cast<std::size_t>(sy) * static_cast<std::size_t>(width) +
                 static_cast<std::size_t>(sx)) *
                static_cast<std::size_t>(CH);
#pragma unroll
            for (int c = 0; c < AC; ++c) {
                s_tile[(c * tile_h + tile_y) * stride_x + tile_x] =
                    static_cast<float>(input[sample_idx + static_cast<std::size_t>(c)]);
            }
        } else {
#pragma unroll
            for (int c = 0; c < AC; ++c) {
                s_tile[(c * tile_h + tile_y) * stride_x + tile_x] = 0.0f;
            }
        }
    }

    __syncthreads();

    const int x = bx + tx;
    const int y = by + ty;
    if (x >= width || y >= height) {
        return;
    }

    float acc[AC];
#pragma unroll
    for (int c = 0; c < AC; ++c) {
        acc[c] = 0.0f;
    }

    const int sy_base = ty + (kernel_height - 1);
    const int sx_base = tx + (kernel_width - 1);

    for (int ky = 0; ky < kernel_height; ++ky) {
        const int tile_y = sy_base - ky;
        const int k_row = ky * kernel_width;
        const int row_offset = tile_y * stride_x;
        for (int kx = 0; kx < kernel_width; ++kx) {
            const float w = s_weights[k_row + kx];
            const int tile_x = sx_base - kx;
#pragma unroll
            for (int c = 0; c < AC; ++c) {
                acc[c] += s_tile[c * (tile_h * stride_x) + row_offset + tile_x] * w;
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

Status compute_shared_memory_bytes(int active_channels,
                                   int kernel_width,
                                   int kernel_height,
                                   std::size_t& out_shared_bytes) {
    const std::size_t kw = static_cast<std::size_t>(kernel_width);
    const std::size_t kh = static_cast<std::size_t>(kernel_height);
    const std::size_t ac = static_cast<std::size_t>(active_channels);
    const std::size_t max_sz = std::numeric_limits<std::size_t>::max();

    if (kw > max_sz / kh) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Convolution kernel size overflows std::size_t.");
    }
    const std::size_t kernel_count = kw * kh;
    const std::size_t tile_w = static_cast<std::size_t>(kConvTileW) + kw - 1u;
    const std::size_t tile_h = static_cast<std::size_t>(kConvTileH) + kh - 1u;
    const std::size_t stride_x = tile_w + ((tile_w & 1u) == 0u ? 1u : 0u);

    if (tile_h > max_sz / stride_x) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Shared tile dimensions overflow std::size_t.");
    }
    const std::size_t plane_floats = tile_h * stride_x;
    if (ac > max_sz / plane_floats) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Shared tile planar size overflows std::size_t.");
    }
    const std::size_t tile_floats = ac * plane_floats;
    if (kernel_count > max_sz - tile_floats) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Total shared memory float count overflows std::size_t.");
    }
    const std::size_t total_floats = kernel_count + tile_floats;
    if (total_floats > max_sz / sizeof(float)) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Total shared memory byte size overflows std::size_t.");
    }
    out_shared_bytes = total_floats * sizeof(float);
    return Status::Ok();
}

}  // namespace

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

    const int active_channels = (channels == 4 && preserve_alpha) ? 3 : channels;
    std::size_t shared_bytes = 0;
    const Status smem_status = compute_shared_memory_bytes(
        active_channels, kernel_width, kernel_height, shared_bytes);
    if (!smem_status.ok()) {
        return smem_status;
    }

    int device_id = 0;
    CUDA_RETURN_IF_ERROR(cudaGetDevice(&device_id));
    int max_shared_bytes = 0;
    CUDA_RETURN_IF_ERROR(cudaDeviceGetAttribute(
        &max_shared_bytes, cudaDevAttrMaxSharedMemoryPerBlock, device_id));
    if (shared_bytes > static_cast<std::size_t>(max_shared_bytes)) {
        return Status::Error(
            StatusCode::InvalidArgument,
            "Shared-memory convolution tile requires " + std::to_string(shared_bytes) +
                " B shared memory per block, exceeding device block limit (" +
                std::to_string(max_shared_bytes) +
                " B); use cuda-convolution-baseline for oversized kernels.");
    }

    const dim3 block(kConvTileW, kConvTileH);
    const dim3 grid((width + kConvTileW - 1) / kConvTileW,
                    (height + kConvTileH - 1) / kConvTileH);
    const int border_code = border_mode_to_code(border_mode);

    if (channels == 1) {
        convolution_shared_kernel<1, 1><<<grid, block, shared_bytes, stream>>>(
            d_input, d_output, d_weights, width, height, kernel_width, kernel_height,
            anchor_x, anchor_y, border_code);
    } else if (channels == 3) {
        convolution_shared_kernel<3, 3><<<grid, block, shared_bytes, stream>>>(
            d_input, d_output, d_weights, width, height, kernel_width, kernel_height,
            anchor_x, anchor_y, border_code);
    } else if (preserve_alpha) {
        convolution_shared_kernel<4, 3><<<grid, block, shared_bytes, stream>>>(
            d_input, d_output, d_weights, width, height, kernel_width, kernel_height,
            anchor_x, anchor_y, border_code);
    } else {
        convolution_shared_kernel<4, 4><<<grid, block, shared_bytes, stream>>>(
            d_input, d_output, d_weights, width, height, kernel_width, kernel_height,
            anchor_x, anchor_y, border_code);
    }

    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::Ok();
}

}  // namespace engine::cuda
