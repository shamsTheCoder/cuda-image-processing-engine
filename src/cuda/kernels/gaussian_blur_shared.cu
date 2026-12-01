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

// Pass 1 (Horizontal) with cooperative shared-memory tiling.
// Shared memory uses channel-planar float layout s_tile[c][ty][col] with padded
// stride_x (always odd) so consecutive row reads have zero bank conflicts and
// uint8->float conversion happens once per loaded pixel rather than K times.
template <int BW, int BH, int CH>
__global__ void gaussian_blur_horizontal_shared_kernel(
    const std::uint8_t* __restrict__ input,
    float* __restrict__ intermediate,
    const float* __restrict__ weights,
    int width,
    int height,
    int kernel_size) {
    extern __shared__ float s_tile[];

    constexpr int AC = (CH == 4) ? 3 : CH;
    const int radius = (kernel_size - 1) / 2;
    const int tile_w = BW + 2 * radius;
    const int stride_x = tile_w + ((tile_w & 1) == 0 ? 1 : 0);

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int bx = static_cast<int>(blockIdx.x) * BW;
    const int by = static_cast<int>(blockIdx.y) * BH;
    const int x = bx + tx;
    const int y = by + ty;

    const int sy = clamp_coord(y, height - 1);
    const int total_row_bytes = tile_w * CH;
    const bool row_contiguous = (bx >= radius) && (bx + BW + radius <= width);

    // Every thread in row ty participates in cooperative loading so partial edge
    // tiles never skip __syncthreads(). Interior blocks issue contiguous byte
    // loads per warp across the entire row+halo slice.
    if (row_contiguous) {
        const std::size_t row_byte_base =
            (static_cast<std::size_t>(sy) * static_cast<std::size_t>(width) +
             static_cast<std::size_t>(bx - radius)) *
            static_cast<std::size_t>(CH);
        for (int bi = tx; bi < total_row_bytes; bi += BW) {
            const int px = bi / CH;
            const int c = bi - px * CH;
            const float val = static_cast<float>(input[row_byte_base + bi]);
            if constexpr (CH == 4) {
                if (c < 3) {
                    s_tile[(c * BH + ty) * stride_x + px] = val;
                }
            } else {
                s_tile[(c * BH + ty) * stride_x + px] = val;
            }
        }
    } else {
        const std::size_t row_pixel_base =
            static_cast<std::size_t>(sy) * static_cast<std::size_t>(width);
        for (int bi = tx; bi < total_row_bytes; bi += BW) {
            const int px = bi / CH;
            const int c = bi - px * CH;
            if constexpr (CH == 4) {
                if (c >= 3) {
                    continue;
                }
            }
            const int sx = clamp_coord(bx - radius + px, width - 1);
            const std::size_t sample_idx =
                (row_pixel_base + static_cast<std::size_t>(sx)) *
                static_cast<std::size_t>(CH);
            s_tile[(c * BH + ty) * stride_x + px] =
                static_cast<float>(input[sample_idx + c]);
        }
    }

    __syncthreads();

    if (x >= width || y >= height) {
        return;
    }

    float w_reg[7];
    for (int k = 0; k < kernel_size; ++k) {
        w_reg[k] = weights[k];
    }

    float acc[3] = {0.0f, 0.0f, 0.0f};
    const int base_col = tx + radius;
    for (int c = 0; c < AC; ++c) {
        const float* row_ptr = &s_tile[(c * BH + ty) * stride_x];
        float sum = 0.0f;
        for (int dx = -radius; dx <= radius; ++dx) {
            sum += row_ptr[base_col + dx] * w_reg[dx + radius];
        }
        acc[c] = sum;
    }

    const std::size_t inter_idx =
        (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
         static_cast<std::size_t>(x)) *
        static_cast<std::size_t>(AC);
    for (int c = 0; c < AC; ++c) {
        intermediate[inter_idx + c] = acc[c];
    }
}

// Pass 2 (Vertical) with cooperative shared-memory tiling.
// Uses row-major interleaved shared layout s_tile[tile_y][col_float] with odd
// row_stride so contiguous warp stores have zero bank conflicts and stride-AC
// reads (gcd(AC, 32) == 1 for AC in {1, 3}) remain conflict-free.
template <int BW, int BH, int CH>
__global__ void gaussian_blur_vertical_shared_kernel(
    const float* __restrict__ intermediate,
    const std::uint8_t* __restrict__ input,
    std::uint8_t* __restrict__ output,
    const float* __restrict__ weights,
    int width,
    int height,
    int kernel_size) {
    extern __shared__ float s_tile[];

    constexpr int AC = (CH == 4) ? 3 : CH;
    const int radius = (kernel_size - 1) / 2;
    const int tile_h = BH + 2 * radius;
    const int total_row_floats = BW * AC;
    const int row_stride = total_row_floats + ((total_row_floats & 1) == 0 ? 1 : 0);

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int bx = static_cast<int>(blockIdx.x) * BW;
    const int by = static_cast<int>(blockIdx.y) * BH;
    const int x = bx + tx;
    const int y = by + ty;

    const bool col_contiguous = (bx + BW <= width);

    for (int tile_y = ty; tile_y < tile_h; tile_y += BH) {
        const int sy = clamp_coord(by - radius + tile_y, height - 1);
        float* shmem_row = &s_tile[tile_y * row_stride];
        if (col_contiguous) {
            const std::size_t inter_row_base =
                (static_cast<std::size_t>(sy) * static_cast<std::size_t>(width) +
                 static_cast<std::size_t>(bx)) *
                static_cast<std::size_t>(AC);
            for (int fi = tx; fi < total_row_floats; fi += BW) {
                shmem_row[fi] = intermediate[inter_row_base + fi];
            }
        } else {
            const std::size_t inter_pixel_row =
                static_cast<std::size_t>(sy) * static_cast<std::size_t>(width);
            for (int fi = tx; fi < total_row_floats; fi += BW) {
                const int px = fi / AC;
                const int c = fi - px * AC;
                const int sx = clamp_coord(bx + px, width - 1);
                const std::size_t idx =
                    (inter_pixel_row + static_cast<std::size_t>(sx)) *
                    static_cast<std::size_t>(AC);
                shmem_row[fi] = intermediate[idx + c];
            }
        }
    }

    __syncthreads();

    if (x >= width || y >= height) {
        return;
    }

    float w_reg[7];
    for (int k = 0; k < kernel_size; ++k) {
        w_reg[k] = weights[k];
    }

    const int base_row = ty + radius;
    const std::size_t out_idx =
        (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
         static_cast<std::size_t>(x)) *
        static_cast<std::size_t>(CH);

    for (int c = 0; c < AC; ++c) {
        const int col_offset = tx * AC + c;
        float sum = 0.0f;
        for (int dy = -radius; dy <= radius; ++dy) {
            sum += s_tile[(base_row + dy) * row_stride + col_offset] *
                   w_reg[dy + radius];
        }
        const float clamped = sum < 0.0f ? 0.0f : (sum > 255.0f ? 255.0f : sum);
        output[out_idx + c] = static_cast<std::uint8_t>(lroundf(clamped));
    }
    if constexpr (CH == 4) {
        output[out_idx + 3] = input[out_idx + 3];
    }
}

void resolve_tile_dims(GaussianTileConfig tile_config,
                       int& out_bw,
                       int& out_bh) {
    switch (tile_config) {
        case GaussianTileConfig::Tile16x16:
            out_bw = 16;
            out_bh = 16;
            return;
        case GaussianTileConfig::Tile32x8:
            out_bw = 32;
            out_bh = 8;
            return;
        case GaussianTileConfig::Tile32x16:
            out_bw = 32;
            out_bh = 16;
            return;
        case GaussianTileConfig::Auto:
            // Measured best configuration across 3x3, 5x5, and 7x7 on Tesla T4.
            out_bw = 32;
            out_bh = 8;
            return;
    }
    out_bw = 32;
    out_bh = 8;
}

Status validate_shared_launch(const void* ptr1,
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
            "Invalid device pointers, dimensions, or kernel size for CUDA shared Gaussian blur.");
    }
    return Status::Ok();
}

template <int BW, int BH, int CH>
void dispatch_horiz(const std::uint8_t* d_input,
                    float* d_intermediate,
                    const float* d_weights_1d,
                    int width,
                    int height,
                    int kernel_size,
                    cudaStream_t stream) {
    constexpr int AC = (CH == 4) ? 3 : CH;
    const int radius = (kernel_size - 1) / 2;
    const int tile_w = BW + 2 * radius;
    const int stride_x = tile_w + ((tile_w & 1) == 0 ? 1 : 0);
    const std::size_t shmem_bytes =
        static_cast<std::size_t>(AC) * static_cast<std::size_t>(BH) *
        static_cast<std::size_t>(stride_x) * sizeof(float);

    const dim3 block(BW, BH);
    const dim3 grid((width + BW - 1) / BW, (height + BH - 1) / BH);
    gaussian_blur_horizontal_shared_kernel<BW, BH, CH>
        <<<grid, block, shmem_bytes, stream>>>(
            d_input, d_intermediate, d_weights_1d, width, height, kernel_size);
}

template <int BW, int BH, int CH>
void dispatch_vert(const float* d_intermediate,
                   const std::uint8_t* d_input,
                   std::uint8_t* d_output,
                   const float* d_weights_1d,
                   int width,
                   int height,
                   int kernel_size,
                   cudaStream_t stream) {
    constexpr int AC = (CH == 4) ? 3 : CH;
    const int radius = (kernel_size - 1) / 2;
    const int tile_h = BH + 2 * radius;
    const int total_row_floats = BW * AC;
    const int row_stride = total_row_floats + ((total_row_floats & 1) == 0 ? 1 : 0);
    const std::size_t shmem_bytes =
        static_cast<std::size_t>(tile_h) *
        static_cast<std::size_t>(row_stride) * sizeof(float);

    const dim3 block(BW, BH);
    const dim3 grid((width + BW - 1) / BW, (height + BH - 1) / BH);
    gaussian_blur_vertical_shared_kernel<BW, BH, CH>
        <<<grid, block, shmem_bytes, stream>>>(
            d_intermediate, d_input, d_output, d_weights_1d, width, height, kernel_size);
}

template <int BW, int BH>
Status launch_horiz_for_channels(const std::uint8_t* d_input,
                                 float* d_intermediate,
                                 const float* d_weights_1d,
                                 int width,
                                 int height,
                                 int channels,
                                 int kernel_size,
                                 cudaStream_t stream) {
    if (channels == 1) {
        dispatch_horiz<BW, BH, 1>(
            d_input, d_intermediate, d_weights_1d, width, height, kernel_size, stream);
    } else if (channels == 3) {
        dispatch_horiz<BW, BH, 3>(
            d_input, d_intermediate, d_weights_1d, width, height, kernel_size, stream);
    } else {
        dispatch_horiz<BW, BH, 4>(
            d_input, d_intermediate, d_weights_1d, width, height, kernel_size, stream);
    }
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::Ok();
}

template <int BW, int BH>
Status launch_vert_for_channels(const float* d_intermediate,
                                const std::uint8_t* d_input,
                                std::uint8_t* d_output,
                                const float* d_weights_1d,
                                int width,
                                int height,
                                int channels,
                                int kernel_size,
                                cudaStream_t stream) {
    if (channels == 1) {
        dispatch_vert<BW, BH, 1>(
            d_intermediate, d_input, d_output, d_weights_1d, width, height, kernel_size, stream);
    } else if (channels == 3) {
        dispatch_vert<BW, BH, 3>(
            d_intermediate, d_input, d_output, d_weights_1d, width, height, kernel_size, stream);
    } else {
        dispatch_vert<BW, BH, 4>(
            d_intermediate, d_input, d_output, d_weights_1d, width, height, kernel_size, stream);
    }
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::Ok();
}

}  // namespace

Status launch_gaussian_blur_horizontal_shared(const std::uint8_t* d_input,
                                              float* d_intermediate,
                                              const float* d_weights_1d,
                                              int width,
                                              int height,
                                              int channels,
                                              int kernel_size,
                                              GaussianTileConfig tile_config,
                                              cudaStream_t stream = nullptr) {
    const Status valid = validate_shared_launch(
        d_input, d_intermediate, d_weights_1d, width, height, channels, kernel_size);
    if (!valid.ok()) {
        return valid;
    }

    int bw = 32;
    int bh = 8;
    resolve_tile_dims(tile_config, bw, bh);
    if (bw == 16 && bh == 16) {
        return launch_horiz_for_channels<16, 16>(
            d_input, d_intermediate, d_weights_1d, width, height, channels, kernel_size, stream);
    }
    if (bw == 32 && bh == 16) {
        return launch_horiz_for_channels<32, 16>(
            d_input, d_intermediate, d_weights_1d, width, height, channels, kernel_size, stream);
    }
    return launch_horiz_for_channels<32, 8>(
        d_input, d_intermediate, d_weights_1d, width, height, channels, kernel_size, stream);
}

Status launch_gaussian_blur_vertical_shared(const float* d_intermediate,
                                            const std::uint8_t* d_input,
                                            std::uint8_t* d_output,
                                            const float* d_weights_1d,
                                            int width,
                                            int height,
                                            int channels,
                                            int kernel_size,
                                            GaussianTileConfig tile_config,
                                            cudaStream_t stream = nullptr) {
    const Status valid = validate_shared_launch(
        d_intermediate, d_output, d_weights_1d, width, height, channels, kernel_size);
    if (!valid.ok()) {
        return valid;
    }
    if (channels == 4 && d_input == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input pointer is required for BGRA alpha preservation.");
    }

    int bw = 32;
    int bh = 8;
    resolve_tile_dims(tile_config, bw, bh);
    if (bw == 32 && bh == 8) {
        return launch_vert_for_channels<32, 8>(
            d_intermediate, d_input, d_output, d_weights_1d, width, height, channels, kernel_size, stream);
    }
    if (bw == 32 && bh == 16) {
        return launch_vert_for_channels<32, 16>(
            d_intermediate, d_input, d_output, d_weights_1d, width, height, channels, kernel_size, stream);
    }
    return launch_vert_for_channels<16, 16>(
        d_intermediate, d_input, d_output, d_weights_1d, width, height, channels, kernel_size, stream);
}

}  // namespace engine::cuda
