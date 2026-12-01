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

template <int CH>
__device__ inline float load_intensity(const std::uint8_t* __restrict__ input,
                                       std::size_t pixel_idx) {
    if constexpr (CH == 1) {
        return static_cast<float>(input[pixel_idx]);
    } else if constexpr (CH == 4) {
        // Device buffers come from cudaMalloc (256-byte aligned), so 4-byte pixel loads are aligned.
        const uchar4 px = reinterpret_cast<const uchar4*>(input)[pixel_idx];
        return 0.299f * static_cast<float>(px.z) +
               0.587f * static_cast<float>(px.y) +
               0.114f * static_cast<float>(px.x);
    } else {
        const std::size_t idx = pixel_idx * 3U;
        const float blue = static_cast<float>(input[idx]);
        const float green = static_cast<float>(input[idx + 1]);
        const float red = static_cast<float>(input[idx + 2]);
        return 0.299f * red + 0.587f * green + 0.114f * blue;
    }
}

// Shared-memory 3x3 Sobel kernel with fused BT.601 luminance conversion.
// Each block cooperatively loads a (BW + 2) x (BH + 2) scalar luminance tile
// using clamp-to-edge coordinates so each pixel's luminance is converted once
// per tile load instead of 8 times per thread from global memory.
template <int BW, int BH, int CH>
__global__ void sobel_shared_kernel(const std::uint8_t* __restrict__ input,
                                    std::uint8_t* __restrict__ output,
                                    int width,
                                    int height) {
    constexpr int kRadius = 1;
    constexpr int kTileW = BW + 2 * kRadius;
    constexpr int kTileH = BH + 2 * kRadius;
    constexpr int kStrideX = kTileW + ((kTileW & 1) == 0 ? 1 : 0);
    constexpr int kTotalTilePixels = kTileW * kTileH;
    constexpr int kNumThreads = BW * BH;

    __shared__ float s_tile[kTileH * kStrideX];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int bx = static_cast<int>(blockIdx.x) * BW;
    const int by = static_cast<int>(blockIdx.y) * BH;
    const int tid = ty * BW + tx;

    for (int idx = tid; idx < kTotalTilePixels; idx += kNumThreads) {
        const int tile_y = idx / kTileW;
        const int tile_x = idx - tile_y * kTileW;
        const int sx = clamp_coord(bx - kRadius + tile_x, width - 1);
        const int sy = clamp_coord(by - kRadius + tile_y, height - 1);
        const std::size_t pixel_idx =
            static_cast<std::size_t>(sy) * static_cast<std::size_t>(width) +
            static_cast<std::size_t>(sx);
        s_tile[tile_y * kStrideX + tile_x] = load_intensity<CH>(input, pixel_idx);
    }

    __syncthreads();

    const int x = bx + tx;
    const int y = by + ty;
    if (x >= width || y >= height) {
        return;
    }

    const int row0 = ty * kStrideX + tx;
    const int row1 = row0 + kStrideX;
    const int row2 = row1 + kStrideX;

    const float p00 = s_tile[row0];
    const float p01 = s_tile[row0 + 1];
    const float p02 = s_tile[row0 + 2];
    const float p10 = s_tile[row1];
    const float p12 = s_tile[row1 + 2];
    const float p20 = s_tile[row2];
    const float p21 = s_tile[row2 + 1];
    const float p22 = s_tile[row2 + 2];

    const float gx = -p00 + p02 - 2.0f * p10 + 2.0f * p12 - p20 + p22;
    const float gy = -p00 - 2.0f * p01 - p02 + p20 + 2.0f * p21 + p22;

    const float magnitude = sqrtf(gx * gx + gy * gy);
    const float clamped = magnitude < 0.0f ? 0.0f : (magnitude > 255.0f ? 255.0f : magnitude);
    const std::size_t out_idx =
        static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
        static_cast<std::size_t>(x);
    output[out_idx] = static_cast<std::uint8_t>(lroundf(clamped));
}

template <int BW, int BH>
Status dispatch_sobel_for_channels(const std::uint8_t* d_input,
                                   std::uint8_t* d_output,
                                   int width,
                                   int height,
                                   int channels,
                                   cudaStream_t stream) {
    const dim3 block(BW, BH);
    const dim3 grid((width + BW - 1) / BW, (height + BH - 1) / BH);

    if (channels == 1) {
        sobel_shared_kernel<BW, BH, 1><<<grid, block, 0, stream>>>(
            d_input, d_output, width, height);
    } else if (channels == 3) {
        sobel_shared_kernel<BW, BH, 3><<<grid, block, 0, stream>>>(
            d_input, d_output, width, height);
    } else {
        sobel_shared_kernel<BW, BH, 4><<<grid, block, 0, stream>>>(
            d_input, d_output, width, height);
    }
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::Ok();
}

void resolve_sobel_tile_dims(TileConfig tile_config, int& out_bw, int& out_bh) {
    switch (tile_config) {
        case TileConfig::Tile16x16:
            out_bw = 16;
            out_bh = 16;
            return;
        case TileConfig::Tile32x8:
            out_bw = 32;
            out_bh = 8;
            return;
        case TileConfig::Tile32x16:
            out_bw = 32;
            out_bh = 16;
            return;
        case TileConfig::Auto:
            // Default to 32x8 for warp-wide row coalescing and zero compute bank conflicts;
            // verified across 16x16, 32x8, and 32x16 on Tesla T4.
            out_bw = 32;
            out_bh = 8;
            return;
    }
    out_bw = 32;
    out_bh = 8;
}

}  // namespace

Status launch_sobel_shared(const std::uint8_t* d_input,
                           std::uint8_t* d_output,
                           int width,
                           int height,
                           int channels,
                           TileConfig tile_config,
                           cudaStream_t stream = nullptr) {
    if (d_input == nullptr || d_output == nullptr || width <= 0 || height <= 0 ||
        (channels != 1 && channels != 3 && channels != 4)) {
        return Status::Error(
            StatusCode::InvalidArgument,
            "Invalid device pointers, dimensions, or channel count for CUDA shared Sobel.");
    }

    int bw = 32;
    int bh = 8;
    resolve_sobel_tile_dims(tile_config, bw, bh);
    if (bw == 16 && bh == 16) {
        return dispatch_sobel_for_channels<16, 16>(
            d_input, d_output, width, height, channels, stream);
    }
    if (bw == 32 && bh == 16) {
        return dispatch_sobel_for_channels<32, 16>(
            d_input, d_output, width, height, channels, stream);
    }
    return dispatch_sobel_for_channels<32, 8>(
        d_input, d_output, width, height, channels, stream);
}

}  // namespace engine::cuda
