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

// Pass 1 (Horizontal 1D Gaussian): cooperatively loads a (BW + 2 * radius) x BH input
// slice into row-major interleaved shared memory with odd row stride padding, converts
// uint8 inputs to float once per loaded pixel, and writes unclamped active-channel floats
// to d_intermediate (alpha excluded for BGRA).
template <int BW, int BH, int CH>
__global__ void sharpen_horizontal_shared_kernel(const std::uint8_t* __restrict__ input,
                                                 float* __restrict__ intermediate,
                                                 const float* __restrict__ weights,
                                                 int width,
                                                 int height,
                                                 int kernel_size) {
    extern __shared__ float s_tile[];

    constexpr int AC = (CH == 4) ? 3 : CH;
    const int radius = (kernel_size - 1) / 2;
    const int tile_w = BW + 2 * radius;
    const int total_row_floats = tile_w * AC;
    const int row_stride = total_row_floats + ((total_row_floats & 1) == 0 ? 1 : 0);

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int bx = static_cast<int>(blockIdx.x) * BW;
    const int by = static_cast<int>(blockIdx.y) * BH;
    const int x = bx + tx;
    const int y = by + ty;

    const int sy = clamp_coord(y, height - 1);
    float* shmem_row = &s_tile[ty * row_stride];
    const bool row_contiguous = (bx >= radius) && (bx + BW + radius <= width);

    // Every thread in the block participates in cooperative loading before __syncthreads()
    // so partial edge tiles synchronize unconditionally without deadlocks.
    if constexpr (CH == 4) {
        const auto* input4 = reinterpret_cast<const uchar4*>(input);
        const std::size_t row_pixel_base =
            static_cast<std::size_t>(sy) * static_cast<std::size_t>(width);
        if (row_contiguous) {
            const std::size_t base_px = row_pixel_base + static_cast<std::size_t>(bx - radius);
            for (int px = tx; px < tile_w; px += BW) {
                const uchar4 p = input4[base_px + static_cast<std::size_t>(px)];
                const int dst = px * 3;
                shmem_row[dst] = static_cast<float>(p.x);
                shmem_row[dst + 1] = static_cast<float>(p.y);
                shmem_row[dst + 2] = static_cast<float>(p.z);
            }
        } else {
            for (int px = tx; px < tile_w; px += BW) {
                const int sx = clamp_coord(bx - radius + px, width - 1);
                const uchar4 p = input4[row_pixel_base + static_cast<std::size_t>(sx)];
                const int dst = px * 3;
                shmem_row[dst] = static_cast<float>(p.x);
                shmem_row[dst + 1] = static_cast<float>(p.y);
                shmem_row[dst + 2] = static_cast<float>(p.z);
            }
        }
    } else {
        if (row_contiguous) {
            const std::size_t row_byte_base =
                (static_cast<std::size_t>(sy) * static_cast<std::size_t>(width) +
                 static_cast<std::size_t>(bx - radius)) *
                static_cast<std::size_t>(CH);
            for (int bi = tx; bi < total_row_floats; bi += BW) {
                shmem_row[bi] = static_cast<float>(input[row_byte_base + bi]);
            }
        } else {
            const std::size_t row_pixel_base =
                static_cast<std::size_t>(sy) * static_cast<std::size_t>(width);
            for (int bi = tx; bi < total_row_floats; bi += BW) {
                const int px = bi / CH;
                const int c = bi - px * CH;
                const int sx = clamp_coord(bx - radius + px, width - 1);
                const std::size_t sample_idx =
                    (row_pixel_base + static_cast<std::size_t>(sx)) *
                    static_cast<std::size_t>(CH);
                shmem_row[bi] = static_cast<float>(input[sample_idx + c]);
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

    const int base_col = (tx + radius) * AC;
    const std::size_t inter_idx =
        (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
         static_cast<std::size_t>(x)) *
        static_cast<std::size_t>(AC);

    // Compute each active channel cleanly in registers; gcd(AC, 32) == 1 keeps shared
    // loads conflict-free for full 32-thread warps across all supported kernel sizes.
    for (int c = 0; c < AC; ++c) {
        float sum = 0.0f;
        const int col_offset = base_col + c;
        for (int dx = -radius; dx <= radius; ++dx) {
            sum += shmem_row[col_offset + dx * AC] * w_reg[dx + radius];
        }
        intermediate[inter_idx + c] = sum;
    }
}

// Pass 2 (Vertical 1D Gaussian fused with unsharp masking): cooperatively loads a
// BW x (BH + 2 * radius) vertical slice from the float intermediate buffer, completes
// vertical filtering per channel, reads the original pixel once from d_input, computes
// clamp(orig + amount * (orig - blurred), 0, 255), rounds via lroundf, and writes directly
// to d_output without materializing an intermediate full blurred image.
template <int BW, int BH, int CH>
__global__ void sharpen_vertical_fused_shared_kernel(
    const float* __restrict__ intermediate,
    const std::uint8_t* __restrict__ input,
    std::uint8_t* __restrict__ output,
    const float* __restrict__ weights,
    int width,
    int height,
    int kernel_size,
    float amount) {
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
    const std::size_t pixel_idx =
        static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
        static_cast<std::size_t>(x);

    auto finish_sharpen = [&](float orig, float blurred) -> std::uint8_t {
        const float sharpened = orig + amount * (orig - blurred);
        const float clamped =
            sharpened < 0.0f ? 0.0f : (sharpened > 255.0f ? 255.0f : sharpened);
        return static_cast<std::uint8_t>(lroundf(clamped));
    };

    if constexpr (CH == 4) {
        const uchar4 orig_px = reinterpret_cast<const uchar4*>(input)[pixel_idx];
        const float orig_vals[3] = {
            static_cast<float>(orig_px.x),
            static_cast<float>(orig_px.y),
            static_cast<float>(orig_px.z),
        };
        std::uint8_t out_vals[3];
        for (int c = 0; c < 3; ++c) {
            const int col_offset = tx * 3 + c;
            float blurred = 0.0f;
            for (int dy = -radius; dy <= radius; ++dy) {
                blurred += s_tile[(base_row + dy) * row_stride + col_offset] *
                           w_reg[dy + radius];
            }
            out_vals[c] = finish_sharpen(orig_vals[c], blurred);
        }
        const uchar4 out_px{out_vals[0], out_vals[1], out_vals[2], orig_px.w};
        reinterpret_cast<uchar4*>(output)[pixel_idx] = out_px;
    } else {
        const std::size_t io_idx = pixel_idx * static_cast<std::size_t>(CH);
        for (int c = 0; c < AC; ++c) {
            const int col_offset = tx * AC + c;
            float blurred = 0.0f;
            for (int dy = -radius; dy <= radius; ++dy) {
                blurred += s_tile[(base_row + dy) * row_stride + col_offset] *
                           w_reg[dy + radius];
            }
            const float orig = static_cast<float>(input[io_idx + c]);
            output[io_idx + c] = finish_sharpen(orig, blurred);
        }
    }
}

void resolve_sharpen_tile_dims(TileConfig tile_config, int& out_bw, int& out_bh) {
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
            // Default to warp-width-aligned 32x8 block; verified across tile sweeps on T4.
            out_bw = 32;
            out_bh = 8;
            return;
    }
    out_bw = 32;
    out_bh = 8;
}

Status validate_sharpen_shared_launch(const void* ptr1,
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
            "Invalid device pointers, dimensions, or kernel size for CUDA shared sharpen.");
    }
    return Status::Ok();
}

template <int BW, int BH, int CH>
void dispatch_sharpen_horiz(const std::uint8_t* d_input,
                            float* d_intermediate,
                            const float* d_weights_1d,
                            int width,
                            int height,
                            int kernel_size,
                            cudaStream_t stream) {
    constexpr int AC = (CH == 4) ? 3 : CH;
    const int radius = (kernel_size - 1) / 2;
    const int tile_w = BW + 2 * radius;
    const int total_row_floats = tile_w * AC;
    const int row_stride = total_row_floats + ((total_row_floats & 1) == 0 ? 1 : 0);
    const std::size_t shmem_bytes =
        static_cast<std::size_t>(BH) * static_cast<std::size_t>(row_stride) * sizeof(float);

    const dim3 block(BW, BH);
    const dim3 grid((width + BW - 1) / BW, (height + BH - 1) / BH);
    sharpen_horizontal_shared_kernel<BW, BH, CH>
        <<<grid, block, shmem_bytes, stream>>>(
            d_input, d_intermediate, d_weights_1d, width, height, kernel_size);
}

template <int BW, int BH, int CH>
void dispatch_sharpen_vert(const float* d_intermediate,
                           const std::uint8_t* d_input,
                           std::uint8_t* d_output,
                           const float* d_weights_1d,
                           int width,
                           int height,
                           int kernel_size,
                           float amount,
                           cudaStream_t stream) {
    constexpr int AC = (CH == 4) ? 3 : CH;
    const int radius = (kernel_size - 1) / 2;
    const int tile_h = BH + 2 * radius;
    const int total_row_floats = BW * AC;
    const int row_stride = total_row_floats + ((total_row_floats & 1) == 0 ? 1 : 0);
    const std::size_t shmem_bytes =
        static_cast<std::size_t>(tile_h) * static_cast<std::size_t>(row_stride) * sizeof(float);

    const dim3 block(BW, BH);
    const dim3 grid((width + BW - 1) / BW, (height + BH - 1) / BH);
    sharpen_vertical_fused_shared_kernel<BW, BH, CH>
        <<<grid, block, shmem_bytes, stream>>>(
            d_intermediate, d_input, d_output, d_weights_1d, width, height, kernel_size, amount);
}

template <int BW, int BH>
Status launch_sharpen_horiz_for_channels(const std::uint8_t* d_input,
                                         float* d_intermediate,
                                         const float* d_weights_1d,
                                         int width,
                                         int height,
                                         int channels,
                                         int kernel_size,
                                         cudaStream_t stream) {
    if (channels == 1) {
        dispatch_sharpen_horiz<BW, BH, 1>(
            d_input, d_intermediate, d_weights_1d, width, height, kernel_size, stream);
    } else if (channels == 3) {
        dispatch_sharpen_horiz<BW, BH, 3>(
            d_input, d_intermediate, d_weights_1d, width, height, kernel_size, stream);
    } else {
        dispatch_sharpen_horiz<BW, BH, 4>(
            d_input, d_intermediate, d_weights_1d, width, height, kernel_size, stream);
    }
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::Ok();
}

template <int BW, int BH>
Status launch_sharpen_vert_for_channels(const float* d_intermediate,
                                        const std::uint8_t* d_input,
                                        std::uint8_t* d_output,
                                        const float* d_weights_1d,
                                        int width,
                                        int height,
                                        int channels,
                                        int kernel_size,
                                        float amount,
                                        cudaStream_t stream) {
    if (channels == 1) {
        dispatch_sharpen_vert<BW, BH, 1>(
            d_intermediate, d_input, d_output, d_weights_1d, width, height, kernel_size, amount, stream);
    } else if (channels == 3) {
        dispatch_sharpen_vert<BW, BH, 3>(
            d_intermediate, d_input, d_output, d_weights_1d, width, height, kernel_size, amount, stream);
    } else {
        dispatch_sharpen_vert<BW, BH, 4>(
            d_intermediate, d_input, d_output, d_weights_1d, width, height, kernel_size, amount, stream);
    }
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::Ok();
}

}  // namespace

Status launch_sharpen_horizontal_shared(const std::uint8_t* d_input,
                                        float* d_intermediate,
                                        const float* d_weights_1d,
                                        int width,
                                        int height,
                                        int channels,
                                        int kernel_size,
                                        TileConfig tile_config,
                                        cudaStream_t stream = nullptr) {
    const Status valid = validate_sharpen_shared_launch(
        d_input, d_intermediate, d_weights_1d, width, height, channels, kernel_size);
    if (!valid.ok()) {
        return valid;
    }

    int bw = 32;
    int bh = 8;
    resolve_sharpen_tile_dims(tile_config, bw, bh);
    if (bw == 16 && bh == 16) {
        return launch_sharpen_horiz_for_channels<16, 16>(
            d_input, d_intermediate, d_weights_1d, width, height, channels, kernel_size, stream);
    }
    if (bw == 32 && bh == 16) {
        return launch_sharpen_horiz_for_channels<32, 16>(
            d_input, d_intermediate, d_weights_1d, width, height, channels, kernel_size, stream);
    }
    return launch_sharpen_horiz_for_channels<32, 8>(
        d_input, d_intermediate, d_weights_1d, width, height, channels, kernel_size, stream);
}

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
                                            cudaStream_t stream = nullptr) {
    const Status valid = validate_sharpen_shared_launch(
        d_intermediate, d_output, d_weights_1d, width, height, channels, kernel_size);
    if (!valid.ok()) {
        return valid;
    }
    if (d_input == nullptr || !std::isfinite(amount) || amount < 0.0f) {
        return Status::Error(
            StatusCode::InvalidArgument,
            "Input pointer and finite non-negative amount are required for fused sharpen.");
    }

    int bw = 32;
    int bh = 8;
    resolve_sharpen_tile_dims(tile_config, bw, bh);
    if (bw == 16 && bh == 16) {
        return launch_sharpen_vert_for_channels<16, 16>(
            d_intermediate, d_input, d_output, d_weights_1d, width, height, channels, kernel_size, amount, stream);
    }
    if (bw == 32 && bh == 16) {
        return launch_sharpen_vert_for_channels<32, 16>(
            d_intermediate, d_input, d_output, d_weights_1d, width, height, channels, kernel_size, amount, stream);
    }
    return launch_sharpen_vert_for_channels<32, 8>(
        d_intermediate, d_input, d_output, d_weights_1d, width, height, channels, kernel_size, amount, stream);
}

}  // namespace engine::cuda
