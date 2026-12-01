#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "cuda/include/cuda_check.cuh"
#include "cuda/include/resize_common.cuh"
#include "engine/types.hpp"

namespace engine::cuda {

namespace {

constexpr int kOptResizeBlockW = 32;
constexpr int kOptResizeBlockH = 8;

template <int CH, bool VECTORIZED4>
__global__ void resize_nearest_opt_kernel(const std::uint8_t* __restrict__ input,
                                          std::uint8_t* __restrict__ output,
                                          int src_w,
                                          int src_h,
                                          int dst_w,
                                          int dst_h,
                                          float scale_x,
                                          float scale_y) {
    __shared__ int s_sx[kOptResizeBlockW];
    __shared__ int s_sy[kOptResizeBlockH];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int dst_x = static_cast<int>(blockIdx.x) * kOptResizeBlockW + tx;
    const int dst_y = static_cast<int>(blockIdx.y) * kOptResizeBlockH + ty;

    if (ty == 0 && dst_x < dst_w) {
        s_sx[tx] = resize_nearest_index(resize_map_half_pixel(dst_x, scale_x), src_w);
    }
    if (tx == 0 && dst_y < dst_h) {
        s_sy[ty] = resize_nearest_index(resize_map_half_pixel(dst_y, scale_y), src_h);
    }
    __syncthreads();

    if (dst_x >= dst_w || dst_y >= dst_h) {
        return;
    }

    const std::size_t s_px =
        static_cast<std::size_t>(s_sy[ty]) * static_cast<std::size_t>(src_w) +
        static_cast<std::size_t>(s_sx[tx]);
    const std::size_t d_px =
        static_cast<std::size_t>(dst_y) * static_cast<std::size_t>(dst_w) +
        static_cast<std::size_t>(dst_x);

    if constexpr (CH == 4 && VECTORIZED4) {
        reinterpret_cast<uchar4*>(output)[d_px] =
            __ldg(reinterpret_cast<const uchar4*>(input) + s_px);
    } else {
        const std::size_t s_idx = s_px * static_cast<std::size_t>(CH);
        const std::size_t d_idx = d_px * static_cast<std::size_t>(CH);
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            output[d_idx + static_cast<std::size_t>(c)] =
                __ldg(input + s_idx + static_cast<std::size_t>(c));
        }
    }
}

template <int CH, int AC, bool VECTORIZED4>
__global__ void resize_bilinear_opt_kernel(const std::uint8_t* __restrict__ input,
                                           std::uint8_t* __restrict__ output,
                                           int src_w,
                                           int src_h,
                                           int dst_w,
                                           int dst_h,
                                           float scale_x,
                                           float scale_y) {
    __shared__ int s_x0[kOptResizeBlockW];
    __shared__ int s_x1[kOptResizeBlockW];
    __shared__ float s_fx[kOptResizeBlockW];
    __shared__ int s_y0[kOptResizeBlockH];
    __shared__ int s_y1[kOptResizeBlockH];
    __shared__ float s_fy[kOptResizeBlockH];
    __shared__ int s_nx[kOptResizeBlockW];
    __shared__ int s_ny[kOptResizeBlockH];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int dst_x = static_cast<int>(blockIdx.x) * kOptResizeBlockW + tx;
    const int dst_y = static_cast<int>(blockIdx.y) * kOptResizeBlockH + ty;

    if (ty == 0 && dst_x < dst_w) {
        const float sx = resize_map_half_pixel(dst_x, scale_x);
        const float xf = floorf(sx);
        const int x0_raw = static_cast<int>(xf);
        s_x0[tx] = resize_clamp_coord(x0_raw, src_w - 1);
        s_x1[tx] = resize_clamp_coord(x0_raw + 1, src_w - 1);
        s_fx[tx] = sx - xf;
        if constexpr (CH == 4 && AC == 3) {
            s_nx[tx] = resize_nearest_index(sx, src_w);
        }
    }
    if (tx == 0 && dst_y < dst_h) {
        const float sy = resize_map_half_pixel(dst_y, scale_y);
        const float yf = floorf(sy);
        const int y0_raw = static_cast<int>(yf);
        s_y0[ty] = resize_clamp_coord(y0_raw, src_h - 1);
        s_y1[ty] = resize_clamp_coord(y0_raw + 1, src_h - 1);
        s_fy[ty] = sy - yf;
        if constexpr (CH == 4 && AC == 3) {
            s_ny[ty] = resize_nearest_index(sy, src_h);
        }
    }
    __syncthreads();

    if (dst_x >= dst_w || dst_y >= dst_h) {
        return;
    }

    const int x0 = s_x0[tx];
    const int x1 = s_x1[tx];
    const float fx = s_fx[tx];
    const int y0 = s_y0[ty];
    const int y1 = s_y1[ty];
    const float fy = s_fy[ty];

    const std::size_t row0_px = static_cast<std::size_t>(y0) * static_cast<std::size_t>(src_w);
    const std::size_t row1_px = static_cast<std::size_t>(y1) * static_cast<std::size_t>(src_w);
    const std::size_t d_px =
        static_cast<std::size_t>(dst_y) * static_cast<std::size_t>(dst_w) +
        static_cast<std::size_t>(dst_x);

    if constexpr (CH == 4 && VECTORIZED4) {
        const auto* __restrict__ in4 = reinterpret_cast<const uchar4*>(input);
        const uchar4 p00 = __ldg(in4 + row0_px + static_cast<std::size_t>(x0));
        const uchar4 p10 = __ldg(in4 + row0_px + static_cast<std::size_t>(x1));
        const uchar4 p01 = __ldg(in4 + row1_px + static_cast<std::size_t>(x0));
        const uchar4 p11 = __ldg(in4 + row1_px + static_cast<std::size_t>(x1));

        const float omx = 1.0f - fx;
        const float omy = 1.0f - fy;
        auto interp_comp = [&](std::uint8_t a,
                               std::uint8_t b,
                               std::uint8_t c,
                               std::uint8_t d) -> std::uint8_t {
            const float top = fmaf(fx, static_cast<float>(b), omx * static_cast<float>(a));
            const float bot = fmaf(fx, static_cast<float>(d), omx * static_cast<float>(c));
            return resize_clamp_round_u8(fmaf(fy, bot, omy * top));
        };

        const std::uint8_t out_b = interp_comp(p00.x, p10.x, p01.x, p11.x);
        const std::uint8_t out_g = interp_comp(p00.y, p10.y, p01.y, p11.y);
        const std::uint8_t out_r = interp_comp(p00.z, p10.z, p01.z, p11.z);
        std::uint8_t out_a;
        if constexpr (AC == 4) {
            out_a = interp_comp(p00.w, p10.w, p01.w, p11.w);
        } else {
            const std::size_t na_px =
                static_cast<std::size_t>(s_ny[ty]) * static_cast<std::size_t>(src_w) +
                static_cast<std::size_t>(s_nx[tx]);
            out_a = __ldg(in4 + na_px).w;
        }
        reinterpret_cast<uchar4*>(output)[d_px] = make_uchar4(out_b, out_g, out_r, out_a);
    } else {
        const std::size_t i00 =
            (row0_px + static_cast<std::size_t>(x0)) * static_cast<std::size_t>(CH);
        const std::size_t i10 =
            (row0_px + static_cast<std::size_t>(x1)) * static_cast<std::size_t>(CH);
        const std::size_t i01 =
            (row1_px + static_cast<std::size_t>(x0)) * static_cast<std::size_t>(CH);
        const std::size_t i11 =
            (row1_px + static_cast<std::size_t>(x1)) * static_cast<std::size_t>(CH);
        const std::size_t d_idx = d_px * static_cast<std::size_t>(CH);

        const float omx = 1.0f - fx;
        const float omy = 1.0f - fy;

#pragma unroll
        for (int c = 0; c < AC; ++c) {
            const std::size_t cs = static_cast<std::size_t>(c);
            const float p00 = static_cast<float>(__ldg(input + i00 + cs));
            const float p10 = static_cast<float>(__ldg(input + i10 + cs));
            const float p01 = static_cast<float>(__ldg(input + i01 + cs));
            const float p11 = static_cast<float>(__ldg(input + i11 + cs));
            const float top = fmaf(fx, p10, omx * p00);
            const float bot = fmaf(fx, p11, omx * p01);
            output[d_idx + cs] = resize_clamp_round_u8(fmaf(fy, bot, omy * top));
        }

        if constexpr (CH == 4 && AC == 3) {
            const std::size_t na_idx =
                (static_cast<std::size_t>(s_ny[ty]) * static_cast<std::size_t>(src_w) +
                 static_cast<std::size_t>(s_nx[tx])) *
                4u;
            output[d_idx + 3] = __ldg(input + na_idx + 3);
        }
    }
}

// Separable Bicubic Pass 1 (Horizontal):
// Resamples rows from src_w -> dst_w across src_h rows into unclamped FP32
// intermediate storage (dst_w * src_h * AC floats) to prevent intermediate
// uint8 quantization error.
template <int CH, int AC, bool VECTORIZED4>
__global__ void resize_bicubic_horiz_opt_kernel(const std::uint8_t* __restrict__ input,
                                                float* __restrict__ intermediate,
                                                int src_w,
                                                int src_h,
                                                int dst_w,
                                                float scale_x) {
    __shared__ int s_x[4][kOptResizeBlockW];
    __shared__ float s_wx[4][kOptResizeBlockW];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int dst_x = static_cast<int>(blockIdx.x) * kOptResizeBlockW + tx;
    const int src_y = static_cast<int>(blockIdx.y) * kOptResizeBlockH + ty;

    if (ty == 0 && dst_x < dst_w) {
        const float sx = resize_map_half_pixel(dst_x, scale_x);
        const float x_floor = floorf(sx);
        const int x_base = static_cast<int>(x_floor);
        float w[4];
        resize_cubic_weights(sx - x_floor, w);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_x[i][tx] = resize_clamp_coord(x_base - 1 + i, src_w - 1);
            s_wx[i][tx] = w[i];
        }
    }
    __syncthreads();

    if (dst_x >= dst_w || src_y >= src_h) {
        return;
    }

    const std::size_t row_px =
        static_cast<std::size_t>(src_y) * static_cast<std::size_t>(src_w);
    float acc[AC];
#pragma unroll
    for (int c = 0; c < AC; ++c) {
        acc[c] = 0.0f;
    }

    if constexpr (CH == 4 && VECTORIZED4) {
        const auto* __restrict__ in4 = reinterpret_cast<const uchar4*>(input);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uchar4 px = __ldg(in4 + row_px + static_cast<std::size_t>(s_x[i][tx]));
            const float w = s_wx[i][tx];
            acc[0] = fmaf(static_cast<float>(px.x), w, acc[0]);
            acc[1] = fmaf(static_cast<float>(px.y), w, acc[1]);
            acc[2] = fmaf(static_cast<float>(px.z), w, acc[2]);
            if constexpr (AC == 4) {
                acc[3] = fmaf(static_cast<float>(px.w), w, acc[3]);
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const std::size_t s_idx =
                (row_px + static_cast<std::size_t>(s_x[i][tx])) *
                static_cast<std::size_t>(CH);
            const float w = s_wx[i][tx];
#pragma unroll
            for (int c = 0; c < AC; ++c) {
                acc[c] = fmaf(static_cast<float>(__ldg(input + s_idx + static_cast<std::size_t>(c))),
                              w,
                              acc[c]);
            }
        }
    }

    const std::size_t inter_idx =
        (static_cast<std::size_t>(src_y) * static_cast<std::size_t>(dst_w) +
         static_cast<std::size_t>(dst_x)) *
        static_cast<std::size_t>(AC);
#pragma unroll
    for (int c = 0; c < AC; ++c) {
        intermediate[inter_idx + static_cast<std::size_t>(c)] = acc[c];
    }
}

// Separable Bicubic Pass 2 (Vertical):
// Resamples columns from src_h -> dst_h across dst_w columns from unclamped FP32
// intermediate storage into uint8 output. Coalesced along dst_x.
template <int CH, int AC, bool VECTORIZED4>
__global__ void resize_bicubic_vert_opt_kernel(const float* __restrict__ intermediate,
                                               const std::uint8_t* __restrict__ input,
                                               std::uint8_t* __restrict__ output,
                                               int src_w,
                                               int src_h,
                                               int dst_w,
                                               int dst_h,
                                               float scale_x,
                                               float scale_y) {
    __shared__ int s_y[4][kOptResizeBlockH];
    __shared__ float s_wy[4][kOptResizeBlockH];
    __shared__ int s_nx[kOptResizeBlockW];
    __shared__ int s_ny[kOptResizeBlockH];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int dst_x = static_cast<int>(blockIdx.x) * kOptResizeBlockW + tx;
    const int dst_y = static_cast<int>(blockIdx.y) * kOptResizeBlockH + ty;

    if (tx == 0 && dst_y < dst_h) {
        const float sy = resize_map_half_pixel(dst_y, scale_y);
        const float y_floor = floorf(sy);
        const int y_base = static_cast<int>(y_floor);
        float w[4];
        resize_cubic_weights(sy - y_floor, w);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s_y[j][ty] = resize_clamp_coord(y_base - 1 + j, src_h - 1);
            s_wy[j][ty] = w[j];
        }
        if constexpr (CH == 4 && AC == 3) {
            s_ny[ty] = resize_nearest_index(sy, src_h);
        }
    }
    if constexpr (CH == 4 && AC == 3) {
        if (ty == 0 && dst_x < dst_w) {
            s_nx[tx] = resize_nearest_index(resize_map_half_pixel(dst_x, scale_x), src_w);
        }
    }
    __syncthreads();

    if (dst_x >= dst_w || dst_y >= dst_h) {
        return;
    }

    float acc[AC];
#pragma unroll
    for (int c = 0; c < AC; ++c) {
        acc[c] = 0.0f;
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const std::size_t inter_idx =
            (static_cast<std::size_t>(s_y[j][ty]) * static_cast<std::size_t>(dst_w) +
             static_cast<std::size_t>(dst_x)) *
            static_cast<std::size_t>(AC);
        const float w = s_wy[j][ty];
#pragma unroll
        for (int c = 0; c < AC; ++c) {
            acc[c] = fmaf(__ldg(intermediate + inter_idx + static_cast<std::size_t>(c)), w, acc[c]);
        }
    }

    const std::size_t d_px =
        static_cast<std::size_t>(dst_y) * static_cast<std::size_t>(dst_w) +
        static_cast<std::size_t>(dst_x);

    if constexpr (CH == 4 && VECTORIZED4) {
        const std::uint8_t out_b = resize_clamp_round_u8(acc[0]);
        const std::uint8_t out_g = resize_clamp_round_u8(acc[1]);
        const std::uint8_t out_r = resize_clamp_round_u8(acc[2]);
        std::uint8_t out_a;
        if constexpr (AC == 4) {
            out_a = resize_clamp_round_u8(acc[3]);
        } else {
            const std::size_t na_px =
                static_cast<std::size_t>(s_ny[ty]) * static_cast<std::size_t>(src_w) +
                static_cast<std::size_t>(s_nx[tx]);
            out_a = __ldg(reinterpret_cast<const uchar4*>(input) + na_px).w;
        }
        reinterpret_cast<uchar4*>(output)[d_px] = make_uchar4(out_b, out_g, out_r, out_a);
    } else {
        const std::size_t d_idx = d_px * static_cast<std::size_t>(CH);
#pragma unroll
        for (int c = 0; c < AC; ++c) {
            output[d_idx + static_cast<std::size_t>(c)] = resize_clamp_round_u8(acc[c]);
        }
        if constexpr (CH == 4 && AC == 3) {
            const std::size_t na_idx =
                (static_cast<std::size_t>(s_ny[ty]) * static_cast<std::size_t>(src_w) +
                 static_cast<std::size_t>(s_nx[tx])) *
                4u;
            output[d_idx + 3] = __ldg(input + na_idx + 3);
        }
    }
}

}  // namespace

Status launch_resize_opt_single_pass(const std::uint8_t* d_input,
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
    if (mode != InterpolationMode::Nearest && mode != InterpolationMode::Bilinear) {
        return Status::Error(StatusCode::InvalidArgument,
                             "launch_resize_opt_single_pass supports Nearest and Bilinear only.");
    }

    const dim3 block(kOptResizeBlockW, kOptResizeBlockH);
    dim3 grid;
    const Status grid_status =
        compute_resize_grid(dst_w, dst_h, kOptResizeBlockW, kOptResizeBlockH, grid);
    if (!grid_status.ok()) {
        return grid_status;
    }

    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
    const bool vec4 =
        (channels == 4) && resize_is_four_byte_aligned(d_input) &&
        resize_is_four_byte_aligned(d_output);

    if (mode == InterpolationMode::Nearest) {
        if (channels == 1) {
            resize_nearest_opt_kernel<1, false><<<grid, block, 0, stream>>>(
                d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        } else if (channels == 3) {
            resize_nearest_opt_kernel<3, false><<<grid, block, 0, stream>>>(
                d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        } else if (vec4) {
            resize_nearest_opt_kernel<4, true><<<grid, block, 0, stream>>>(
                d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        } else {
            resize_nearest_opt_kernel<4, false><<<grid, block, 0, stream>>>(
                d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        }
    } else {
        if (channels == 1) {
            resize_bilinear_opt_kernel<1, 1, false><<<grid, block, 0, stream>>>(
                d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        } else if (channels == 3) {
            resize_bilinear_opt_kernel<3, 3, false><<<grid, block, 0, stream>>>(
                d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        } else if (preserve_alpha) {
            if (vec4) {
                resize_bilinear_opt_kernel<4, 3, true><<<grid, block, 0, stream>>>(
                    d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
            } else {
                resize_bilinear_opt_kernel<4, 3, false><<<grid, block, 0, stream>>>(
                    d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
            }
        } else {
            if (vec4) {
                resize_bilinear_opt_kernel<4, 4, true><<<grid, block, 0, stream>>>(
                    d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
            } else {
                resize_bilinear_opt_kernel<4, 4, false><<<grid, block, 0, stream>>>(
                    d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
            }
        }
    }

    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::Ok();
}

Status launch_resize_bicubic_horiz_opt(const std::uint8_t* d_input,
                                       float* d_intermediate,
                                       int src_w,
                                       int src_h,
                                       int dst_w,
                                       int channels,
                                       bool preserve_alpha,
                                       cudaStream_t stream = nullptr) {
    if (d_input == nullptr || d_intermediate == nullptr || src_w <= 0 || src_h <= 0 ||
        dst_w <= 0 || (channels != 1 && channels != 3 && channels != 4)) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Invalid arguments for CUDA bicubic horizontal resize pass.");
    }
    const std::size_t max_size = std::numeric_limits<std::size_t>::max();
    const auto dw = static_cast<std::size_t>(dst_w);
    const auto sh = static_cast<std::size_t>(src_h);
    const std::size_t ac = (channels == 4 && preserve_alpha) ? 3u : static_cast<std::size_t>(channels);
    if (dw > max_size / sh || (dw * sh) > max_size / ac ||
        (dw * sh * ac) > max_size / sizeof(float)) {
        return Status::Error(StatusCode::InvalidArgument,
                             "CUDA bicubic intermediate buffer size overflows std::size_t.");
    }

    const dim3 block(kOptResizeBlockW, kOptResizeBlockH);
    dim3 grid;
    const Status grid_status =
        compute_resize_grid(dst_w, src_h, kOptResizeBlockW, kOptResizeBlockH, grid);
    if (!grid_status.ok()) {
        return grid_status;
    }

    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const bool vec4 = (channels == 4) && resize_is_four_byte_aligned(d_input);

    if (channels == 1) {
        resize_bicubic_horiz_opt_kernel<1, 1, false><<<grid, block, 0, stream>>>(
            d_input, d_intermediate, src_w, src_h, dst_w, scale_x);
    } else if (channels == 3) {
        resize_bicubic_horiz_opt_kernel<3, 3, false><<<grid, block, 0, stream>>>(
            d_input, d_intermediate, src_w, src_h, dst_w, scale_x);
    } else if (preserve_alpha) {
        if (vec4) {
            resize_bicubic_horiz_opt_kernel<4, 3, true><<<grid, block, 0, stream>>>(
                d_input, d_intermediate, src_w, src_h, dst_w, scale_x);
        } else {
            resize_bicubic_horiz_opt_kernel<4, 3, false><<<grid, block, 0, stream>>>(
                d_input, d_intermediate, src_w, src_h, dst_w, scale_x);
        }
    } else {
        if (vec4) {
            resize_bicubic_horiz_opt_kernel<4, 4, true><<<grid, block, 0, stream>>>(
                d_input, d_intermediate, src_w, src_h, dst_w, scale_x);
        } else {
            resize_bicubic_horiz_opt_kernel<4, 4, false><<<grid, block, 0, stream>>>(
                d_input, d_intermediate, src_w, src_h, dst_w, scale_x);
        }
    }

    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::Ok();
}

Status launch_resize_bicubic_vert_opt(const float* d_intermediate,
                                      const std::uint8_t* d_input,
                                      std::uint8_t* d_output,
                                      int src_w,
                                      int src_h,
                                      int dst_w,
                                      int dst_h,
                                      int channels,
                                      bool preserve_alpha,
                                      cudaStream_t stream = nullptr) {
    if (d_intermediate == nullptr || d_output == nullptr ||
        (channels == 4 && preserve_alpha && d_input == nullptr)) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Invalid null pointer for CUDA bicubic vertical resize pass.");
    }
    const Status valid = validate_resize_launch_args(
        d_intermediate, d_output, src_w, src_h, dst_w, dst_h, channels, InterpolationMode::Bicubic);
    if (!valid.ok()) {
        return valid;
    }

    const dim3 block(kOptResizeBlockW, kOptResizeBlockH);
    dim3 grid;
    const Status grid_status =
        compute_resize_grid(dst_w, dst_h, kOptResizeBlockW, kOptResizeBlockH, grid);
    if (!grid_status.ok()) {
        return grid_status;
    }

    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
    const bool vec4 =
        (channels == 4) && resize_is_four_byte_aligned(d_output) &&
        (!preserve_alpha || resize_is_four_byte_aligned(d_input));

    if (channels == 1) {
        resize_bicubic_vert_opt_kernel<1, 1, false><<<grid, block, 0, stream>>>(
            d_intermediate, d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
    } else if (channels == 3) {
        resize_bicubic_vert_opt_kernel<3, 3, false><<<grid, block, 0, stream>>>(
            d_intermediate, d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
    } else if (preserve_alpha) {
        if (vec4) {
            resize_bicubic_vert_opt_kernel<4, 3, true><<<grid, block, 0, stream>>>(
                d_intermediate, d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        } else {
            resize_bicubic_vert_opt_kernel<4, 3, false><<<grid, block, 0, stream>>>(
                d_intermediate, d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        }
    } else {
        if (vec4) {
            resize_bicubic_vert_opt_kernel<4, 4, true><<<grid, block, 0, stream>>>(
                d_intermediate, d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        } else {
            resize_bicubic_vert_opt_kernel<4, 4, false><<<grid, block, 0, stream>>>(
                d_intermediate, d_input, d_output, src_w, src_h, dst_w, dst_h, scale_x, scale_y);
        }
    }

    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::Ok();
}

}  // namespace engine::cuda
