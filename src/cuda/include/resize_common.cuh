#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "engine/types.hpp"

namespace engine::cuda {

__device__ __host__ inline int resize_clamp_coord(int val, int max_inclusive) noexcept {
    return val < 0 ? 0 : (val > max_inclusive ? max_inclusive : val);
}

__device__ __host__ inline float resize_map_half_pixel(int dst_coord, float scale) noexcept {
    return (static_cast<float>(dst_coord) + 0.5f) * scale - 0.5f;
}

__device__ inline int resize_nearest_index(float src_coord, int src_dim) noexcept {
    return resize_clamp_coord(static_cast<int>(floorf(src_coord + 0.5f)), src_dim - 1);
}

// Keys / Catmull-Rom cubic interpolation weights (a = -0.5) for t in [0, 1).
__device__ inline void resize_cubic_weights(float t, float out_w[4]) noexcept {
    const float t2 = t * t;
    out_w[0] = ((-0.5f * t + 1.0f) * t - 0.5f) * t;
    out_w[1] = (1.5f * t - 2.5f) * t2 + 1.0f;
    out_w[2] = ((-1.5f * t + 2.0f) * t + 0.5f) * t;
    out_w[3] = (0.5f * t - 0.5f) * t2;
}

__device__ inline std::uint8_t resize_clamp_round_u8(float value) noexcept {
    const float clamped = value < 0.0f ? 0.0f : (value > 255.0f ? 255.0f : value);
    return static_cast<std::uint8_t>(lroundf(clamped));
}

inline bool resize_is_four_byte_aligned(const void* ptr) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) & static_cast<std::uintptr_t>(3u)) == 0u;
}

inline Status compute_resize_grid(int width,
                                  int height,
                                  int block_w,
                                  int block_h,
                                  dim3& out_grid) {
    if (width <= 0 || height <= 0 || block_w <= 0 || block_h <= 0) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Resize grid dimensions and block sizes must be positive.");
    }
    const std::size_t gx =
        (static_cast<std::size_t>(width) + static_cast<std::size_t>(block_w) - 1u) /
        static_cast<std::size_t>(block_w);
    const std::size_t gy =
        (static_cast<std::size_t>(height) + static_cast<std::size_t>(block_h) - 1u) /
        static_cast<std::size_t>(block_h);
    if (gx > 2147483647u || gy > 65535u) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Resize CUDA grid dimensions exceed hardware launch limits.");
    }
    out_grid = dim3(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy));
    return Status::Ok();
}

inline Status validate_resize_launch_args(const void* d_input,
                                          const void* d_output,
                                          int src_w,
                                          int src_h,
                                          int dst_w,
                                          int dst_h,
                                          int channels,
                                          InterpolationMode mode) {
    if (d_input == nullptr || d_output == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Invalid null device buffer pointer for CUDA resize.");
    }
    if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Resize source and destination dimensions must be positive.");
    }
    if (channels != 1 && channels != 3 && channels != 4) {
        return Status::Error(StatusCode::InvalidArgument,
                             "CUDA resize supports only 1, 3, and 4 channels.");
    }
    if (mode != InterpolationMode::Nearest && mode != InterpolationMode::Bilinear &&
        mode != InterpolationMode::Bicubic) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Unsupported resize interpolation mode.");
    }
    const std::size_t max_size = std::numeric_limits<std::size_t>::max();
    const auto sw = static_cast<std::size_t>(src_w);
    const auto sh = static_cast<std::size_t>(src_h);
    const auto dw = static_cast<std::size_t>(dst_w);
    const auto dh = static_cast<std::size_t>(dst_h);
    const auto ch = static_cast<std::size_t>(channels);
    if (sw > max_size / sh || (sw * sh) > max_size / ch ||
        dw > max_size / dh || (dw * dh) > max_size / ch) {
        return Status::Error(StatusCode::InvalidArgument,
                             "CUDA resize buffer dimensions overflow std::size_t.");
    }
    return Status::Ok();
}

}  // namespace engine::cuda
