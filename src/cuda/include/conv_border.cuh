#pragma once

#include <cuda_runtime.h>

#include "engine/types.hpp"

namespace engine::cuda {

__device__ inline int conv_clamp_coord(int val, int max_inclusive) {
    return val < 0 ? 0 : (val > max_inclusive ? max_inclusive : val);
}

__device__ inline int conv_reflect101_coord(int val, int max_inclusive) {
    if (max_inclusive <= 0) {
        return 0;
    }
    const int period = 2 * max_inclusive;
    int m = val % period;
    if (m < 0) {
        m += period;
    }
    return m <= max_inclusive ? m : (period - m);
}

__device__ inline bool conv_resolve_sample_coords(int gx,
                                                  int gy,
                                                  int width,
                                                  int height,
                                                  int border_mode_code,
                                                  int& out_sx,
                                                  int& out_sy) {
    // 0: ClampToEdge, 1: Zero, 2: Reflect
    if (border_mode_code == 1) {
        if (gx < 0 || gx >= width || gy < 0 || gy >= height) {
            return false;
        }
        out_sx = gx;
        out_sy = gy;
        return true;
    }
    if (border_mode_code == 2) {
        out_sx = conv_reflect101_coord(gx, width - 1);
        out_sy = conv_reflect101_coord(gy, height - 1);
        return true;
    }
    out_sx = conv_clamp_coord(gx, width - 1);
    out_sy = conv_clamp_coord(gy, height - 1);
    return true;
}

inline int border_mode_to_code(BorderMode mode) noexcept {
    switch (mode) {
        case BorderMode::ClampToEdge:
            return 0;
        case BorderMode::Zero:
            return 1;
        case BorderMode::Reflect:
            return 2;
    }
    return 0;
}

inline Status validate_convolution_launch_args(const std::uint8_t* d_input,
                                               std::uint8_t* d_output,
                                               const float* d_weights,
                                               int width,
                                               int height,
                                               int channels,
                                               int kernel_width,
                                               int kernel_height,
                                               int anchor_x,
                                               int anchor_y) {
    if (d_input == nullptr || d_output == nullptr || d_weights == nullptr ||
        width <= 0 || height <= 0 ||
        (channels != 1 && channels != 3 && channels != 4) ||
        kernel_width <= 0 || kernel_height <= 0 ||
        (kernel_width % 2) == 0 || (kernel_height % 2) == 0 ||
        anchor_x < 0 || anchor_x >= kernel_width ||
        anchor_y < 0 || anchor_y >= kernel_height) {
        return Status::Error(
            StatusCode::InvalidArgument,
            "Invalid device pointers, image geometry, or convolution kernel parameters.");
    }
    return Status::Ok();
}

}  // namespace engine::cuda
