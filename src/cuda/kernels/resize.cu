#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "cuda/include/cuda_check.cuh"
#include "cuda/include/resize_common.cuh"
#include "engine/types.hpp"

namespace engine::cuda {

namespace {

template <int CH>
__global__ void resize_nearest_baseline_kernel(const std::uint8_t* __restrict__ input,
                                               std::uint8_t* __restrict__ output,
                                               int src_w,
                                               int src_h,
                                               int dst_w,
                                               int dst_h,
                                               float scale_x,
                                               float scale_y) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= dst_w || y >= dst_h) {
        return;
    }

    const int sx = resize_nearest_index(resize_map_half_pixel(x, scale_x), src_w);
    const int sy = resize_nearest_index(resize_map_half_pixel(y, scale_y), src_h);

    const std::size_t s_idx =
        (static_cast<std::size_t>(sy) * static_cast<std::size_t>(src_w) +
         static_cast<std::size_t>(sx)) *
        static_cast<std::size_t>(CH);
    const std::size_t d_idx =
        (static_cast<std::size_t>(y) * static_cast<std::size_t>(dst_w) +
         static_cast<std::size_t>(x)) *
        static_cast<std::size_t>(CH);

#pragma unroll
    for (int c = 0; c < CH; ++c) {
        output[d_idx + static_cast<std::size_t>(c)] =
            input[s_idx + static_cast<std::size_t>(c)];
    }
}

template <int CH, int AC>
__global__ void resize_bilinear_baseline_kernel(const std::uint8_t* __restrict__ input,
                                                std::uint8_t* __restrict__ output,
                                                int src_w,
                                                int src_h,
                                                int dst_w,
                                                int dst_h,
                                                float scale_x,
                                                float scale_y) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= dst_w || y >= dst_h) {
        return;
    }

    const float src_x = resize_map_half_pixel(x, scale_x);
    const float src_y = resize_map_half_pixel(y, scale_y);

    const float x_floor = floorf(src_x);
    const float y_floor = floorf(src_y);
    const int x0_raw = static_cast<int>(x_floor);
    const int y0_raw = static_cast<int>(y_floor);
    const float fx = src_x - x_floor;
    const float fy = src_y - y_floor;

    const int x0 = resize_clamp_coord(x0_raw, src_w - 1);
    const int x1 = resize_clamp_coord(x0_raw + 1, src_w - 1);
    const int y0 = resize_clamp_coord(y0_raw, src_h - 1);
    const int y1 = resize_clamp_coord(y0_raw + 1, src_h - 1);

    const std::size_t row0 = static_cast<std::size_t>(y0) * static_cast<std::size_t>(src_w);
    const std::size_t row1 = static_cast<std::size_t>(y1) * static_cast<std::size_t>(src_w);
    const std::size_t i00 = (row0 + static_cast<std::size_t>(x0)) * static_cast<std::size_t>(CH);
    const std::size_t i10 = (row0 + static_cast<std::size_t>(x1)) * static_cast<std::size_t>(CH);
    const std::size_t i01 = (row1 + static_cast<std::size_t>(x0)) * static_cast<std::size_t>(CH);
    const std::size_t i11 = (row1 + static_cast<std::size_t>(x1)) * static_cast<std::size_t>(CH);

    const std::size_t d_idx =
        (static_cast<std::size_t>(y) * static_cast<std::size_t>(dst_w) +
         static_cast<std::size_t>(x)) *
        static_cast<std::size_t>(CH);

#pragma unroll
    for (int c = 0; c < AC; ++c) {
        const std::size_t cs = static_cast<std::size_t>(c);
        const float p00 = static_cast<float>(input[i00 + cs]);
        const float p10 = static_cast<float>(input[i10 + cs]);
        const float p01 = static_cast<float>(input[i01 + cs]);
        const float p11 = static_cast<float>(input[i11 + cs]);
        const float top = (1.0f - fx) * p00 + fx * p10;
        const float bot = (1.0f - fx) * p01 + fx * p11;
        const float val = (1.0f - fy) * top + fy * bot;
        output[d_idx + cs] = resize_clamp_round_u8(val);
    }

    if constexpr (CH == 4 && AC == 3) {
        const int nx = resize_nearest_index(src_x, src_w);
        const int ny = resize_nearest_index(src_y, src_h);
        const std::size_t na_idx =
            (static_cast<std::size_t>(ny) * static_cast<std::size_t>(src_w) +
             static_cast<std::size_t>(nx)) *
            4u;
        output[d_idx + 3] = input[na_idx + 3];
    }
}

template <int CH, int AC>
__global__ void resize_bicubic_baseline_kernel(const std::uint8_t* __restrict__ input,
                                               std::uint8_t* __restrict__ output,
                                               int src_w,
                                               int src_h,
                                               int dst_w,
                                               int dst_h,
                                               float scale_x,
                                               float scale_y) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= dst_w || y >= dst_h) {
        return;
    }

    const float src_x = resize_map_half_pixel(x, scale_x);
    const float src_y = resize_map_half_pixel(y, scale_y);

    const float x_floor = floorf(src_x);
    const float y_floor = floorf(src_y);
    const int x_base = static_cast<int>(x_floor);
    const int y_base = static_cast<int>(y_floor);
    const float tx = src_x - x_floor;
    const float ty = src_y - y_floor;

    float wx[4];
    float wy[4];
    resize_cubic_weights(tx, wx);
    resize_cubic_weights(ty, wy);

    int sx[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sx[i] = resize_clamp_coord(x_base - 1 + i, src_w - 1);
    }

    float acc[AC];
#pragma unroll
    for (int c = 0; c < AC; ++c) {
        acc[c] = 0.0f;
    }

    for (int j = 0; j < 4; ++j) {
        const int sy = resize_clamp_coord(y_base - 1 + j, src_h - 1);
        const std::size_t row_base =
            static_cast<std::size_t>(sy) * static_cast<std::size_t>(src_w);
        float row_sum[AC];
#pragma unroll
        for (int c = 0; c < AC; ++c) {
            row_sum[c] = 0.0f;
        }
        for (int i = 0; i < 4; ++i) {
            const std::size_t s_idx =
                (row_base + static_cast<std::size_t>(sx[i])) * static_cast<std::size_t>(CH);
#pragma unroll
            for (int c = 0; c < AC; ++c) {
                row_sum[c] +=
                    static_cast<float>(input[s_idx + static_cast<std::size_t>(c)]) * wx[i];
            }
        }
#pragma unroll
        for (int c = 0; c < AC; ++c) {
            acc[c] += row_sum[c] * wy[j];
        }
    }

    const std::size_t d_idx =
        (static_cast<std::size_t>(y) * static_cast<std::size_t>(dst_w) +
         static_cast<std::size_t>(x)) *
        static_cast<std::size_t>(CH);

#pragma unroll
    for (int c = 0; c < AC; ++c) {
        output[d_idx + static_cast<std::size_t>(c)] = resize_clamp_round_u8(acc[c]);
    }

    if constexpr (CH == 4 && AC == 3) {
        const int nx = resize_nearest_index(src_x, src_w);
        const int ny = resize_nearest_index(src_y, src_h);
        const std::size_t na_idx =
            (static_cast<std::size_t>(ny) * static_cast<std::size_t>(src_w) +
             static_cast<std::size_t>(nx)) *
            4u;
        output[d_idx + 3] = input[na_idx + 3];
    }
}

}  // namespace

Status launch_resize_baseline(const std::uint8_t* d_input,
                              std::uint8_t* d_output,
                              int src_w,
                              int src_h,
                              int dst_w,
                              int dst_h,
                              int channels,
                              InterpolationMode mode,
                              bool preserve_alpha,
                              cudaStream_t stream = nullptr) {
    const Status valid = validate_resize_launch_args(
        d_input, d_output, src_w, src_h, dst_w, dst_h, channels, mode);
    if (!valid.ok()) {
        return valid;
    }

    constexpr int kBlockW = 16;
    constexpr int kBlockH = 16;
    const dim3 block(kBlockW, kBlockH);
    dim3 grid;
    const Status grid_status = compute_resize_grid(dst_w, dst_h, kBlockW, kBlockH, grid);
    if (!grid_status.ok()) {
        return grid_status;
    }

    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);

    if (mode == InterpolationMode::Nearest) {
        if (channels == 1) {
            resize_nearest_baseline_kernel<1><<<grid, block, 0, stream>>>(
                d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        } else if (channels == 3) {
            resize_nearest_baseline_kernel<3><<<grid, block, 0, stream>>>(
                d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        } else {
            resize_nearest_baseline_kernel<4><<<grid, block, 0, stream>>>(
                d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        }
    } else if (mode == InterpolationMode::Bilinear) {
        if (channels == 1) {
            resize_bilinear_baseline_kernel<1, 1><<<grid, block, 0, stream>>>(
                d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        } else if (channels == 3) {
            resize_bilinear_baseline_kernel<3, 3><<<grid, block, 0, stream>>>(
                d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        } else if (preserve_alpha) {
            resize_bilinear_baseline_kernel<4, 3><<<grid, block, 0, stream>>>(
                d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        } else {
            resize_bilinear_baseline_kernel<4, 4><<<grid, block, 0, stream>>>(
                d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        }
    } else {
        if (channels == 1) {
            resize_bicubic_baseline_kernel<1, 1><<<grid, block, 0, stream>>>(
                d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        } else if (channels == 3) {
            resize_bicubic_baseline_kernel<3, 3><<<grid, block, 0, stream>>>(
                d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        } else if (preserve_alpha) {
            resize_bicubic_baseline_kernel<4, 3><<<grid, block, 0, stream>>>(
                d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        } else {
            resize_bicubic_baseline_kernel<4, 4><<<grid, block, 0, stream>>>(
                d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        }
    }

    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::Ok();
}

}  // namespace engine::cuda
