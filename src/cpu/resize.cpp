#include "engine/cpu_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>
#include <utility>

#include "engine/resize.hpp"

namespace engine::cpu {

namespace {

int clamp_coord(int val, int max_inclusive) noexcept {
    return val < 0 ? 0 : (val > max_inclusive ? max_inclusive : val);
}

float map_half_pixel(int dst_coord, float scale) noexcept {
    return (static_cast<float>(dst_coord) + 0.5f) * scale - 0.5f;
}

int nearest_index(float src_coord, int src_dim) noexcept {
    return clamp_coord(static_cast<int>(std::floor(src_coord + 0.5f)), src_dim - 1);
}

// Keys / Catmull-Rom cubic interpolation weights (a = -0.5) for t in [0, 1).
// Sample offsets relative to floor(src_coord) are [-1, 0, +1, +2].
void cubic_weights_catmull_rom(float t, float out_w[4]) noexcept {
    const float t2 = t * t;
    out_w[0] = ((-0.5f * t + 1.0f) * t - 0.5f) * t;
    out_w[1] = ((1.5f * t - 2.5f) * t2) + 1.0f;
    out_w[2] = ((-1.5f * t + 2.0f) * t + 0.5f) * t;
    out_w[3] = (0.5f * t - 0.5f) * t2;
}

std::uint8_t clamp_round_u8(float value) noexcept {
    const float clamped = std::clamp(value, 0.0f, 255.0f);
    return static_cast<std::uint8_t>(std::lround(clamped));
}

}  // namespace

Status resize(const ImageBuffer& input,
              ImageBuffer& output,
              const ResizeConfig& config) {
    const Status valid = validate_resize_config(input, config);
    if (!valid.ok()) {
        return valid;
    }

    ImageBuffer result;
    Status out_status;
    try {
        out_status = ImageBuffer::create(
            config.target_width, config.target_height, input.channels, result);
    } catch (const std::bad_alloc&) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Resize output allocation exceeds available host memory.");
    }
    if (!out_status.ok()) {
        return out_status;
    }

    const int src_w = input.width;
    const int src_h = input.height;
    const int dst_w = config.target_width;
    const int dst_h = config.target_height;
    const int channels = input.channels;
    const int active_channels =
        (channels == 4 && config.preserve_alpha) ? 3 : channels;

    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);

    const std::size_t src_w_sz = static_cast<std::size_t>(src_w);
    const std::size_t dst_w_sz = static_cast<std::size_t>(dst_w);
    const std::size_t ch_sz = static_cast<std::size_t>(channels);

    for (int y = 0; y < dst_h; ++y) {
        const float src_y = map_half_pixel(y, scale_y);
        const int ny = nearest_index(src_y, src_h);

        if (config.interpolation == InterpolationMode::Nearest) {
            const std::size_t src_row = static_cast<std::size_t>(ny) * src_w_sz;
            const std::size_t dst_row = static_cast<std::size_t>(y) * dst_w_sz;
            for (int x = 0; x < dst_w; ++x) {
                const int nx = nearest_index(map_half_pixel(x, scale_x), src_w);
                const std::size_t s_idx = (src_row + static_cast<std::size_t>(nx)) * ch_sz;
                const std::size_t d_idx = (dst_row + static_cast<std::size_t>(x)) * ch_sz;
                for (int c = 0; c < channels; ++c) {
                    result.data[d_idx + static_cast<std::size_t>(c)] =
                        input.data[s_idx + static_cast<std::size_t>(c)];
                }
            }
            continue;
        }

        if (config.interpolation == InterpolationMode::Bilinear) {
            const float y0_floor = std::floor(src_y);
            const int y0_raw = static_cast<int>(y0_floor);
            const float fy = src_y - y0_floor;
            const int y0 = clamp_coord(y0_raw, src_h - 1);
            const int y1 = clamp_coord(y0_raw + 1, src_h - 1);
            const std::size_t row0 = static_cast<std::size_t>(y0) * src_w_sz;
            const std::size_t row1 = static_cast<std::size_t>(y1) * src_w_sz;
            const std::size_t ny_row = static_cast<std::size_t>(ny) * src_w_sz;
            const std::size_t dst_row = static_cast<std::size_t>(y) * dst_w_sz;

            for (int x = 0; x < dst_w; ++x) {
                const float src_x = map_half_pixel(x, scale_x);
                const float x0_floor = std::floor(src_x);
                const int x0_raw = static_cast<int>(x0_floor);
                const float fx = src_x - x0_floor;
                const int x0 = clamp_coord(x0_raw, src_w - 1);
                const int x1 = clamp_coord(x0_raw + 1, src_w - 1);

                const std::size_t i00 = (row0 + static_cast<std::size_t>(x0)) * ch_sz;
                const std::size_t i10 = (row0 + static_cast<std::size_t>(x1)) * ch_sz;
                const std::size_t i01 = (row1 + static_cast<std::size_t>(x0)) * ch_sz;
                const std::size_t i11 = (row1 + static_cast<std::size_t>(x1)) * ch_sz;
                const std::size_t d_idx = (dst_row + static_cast<std::size_t>(x)) * ch_sz;

                for (int c = 0; c < active_channels; ++c) {
                    const std::size_t cs = static_cast<std::size_t>(c);
                    const float p00 = static_cast<float>(input.data[i00 + cs]);
                    const float p10 = static_cast<float>(input.data[i10 + cs]);
                    const float p01 = static_cast<float>(input.data[i01 + cs]);
                    const float p11 = static_cast<float>(input.data[i11 + cs]);
                    const float top = (1.0f - fx) * p00 + fx * p10;
                    const float bot = (1.0f - fx) * p01 + fx * p11;
                    const float val = (1.0f - fy) * top + fy * bot;
                    result.data[d_idx + cs] = clamp_round_u8(val);
                }
                if (channels == 4 && config.preserve_alpha) {
                    const int nx = nearest_index(src_x, src_w);
                    const std::size_t na_idx = (ny_row + static_cast<std::size_t>(nx)) * ch_sz;
                    result.data[d_idx + 3] = input.data[na_idx + 3];
                }
            }
            continue;
        }

        // Bicubic (Catmull-Rom / Keys cubic with a = -0.5).
        const float y_floor = std::floor(src_y);
        const int y_base = static_cast<int>(y_floor);
        const float ty = src_y - y_floor;
        float wy[4];
        cubic_weights_catmull_rom(ty, wy);
        int sy[4];
        for (int j = 0; j < 4; ++j) {
            sy[j] = clamp_coord(y_base - 1 + j, src_h - 1);
        }

        const std::size_t ny_row = static_cast<std::size_t>(ny) * src_w_sz;
        const std::size_t dst_row = static_cast<std::size_t>(y) * dst_w_sz;

        for (int x = 0; x < dst_w; ++x) {
            const float src_x = map_half_pixel(x, scale_x);
            const float x_floor = std::floor(src_x);
            const int x_base = static_cast<int>(x_floor);
            const float tx = src_x - x_floor;
            float wx[4];
            cubic_weights_catmull_rom(tx, wx);
            int sx[4];
            for (int i = 0; i < 4; ++i) {
                sx[i] = clamp_coord(x_base - 1 + i, src_w - 1);
            }

            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int j = 0; j < 4; ++j) {
                const std::size_t row_base = static_cast<std::size_t>(sy[j]) * src_w_sz;
                float row_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int i = 0; i < 4; ++i) {
                    const std::size_t s_idx =
                        (row_base + static_cast<std::size_t>(sx[i])) * ch_sz;
                    for (int c = 0; c < active_channels; ++c) {
                        row_sum[c] +=
                            static_cast<float>(input.data[s_idx + static_cast<std::size_t>(c)]) *
                            wx[i];
                    }
                }
                for (int c = 0; c < active_channels; ++c) {
                    acc[c] += row_sum[c] * wy[j];
                }
            }

            const std::size_t d_idx = (dst_row + static_cast<std::size_t>(x)) * ch_sz;
            for (int c = 0; c < active_channels; ++c) {
                result.data[d_idx + static_cast<std::size_t>(c)] = clamp_round_u8(acc[c]);
            }
            if (channels == 4 && config.preserve_alpha) {
                const int nx = nearest_index(src_x, src_w);
                const std::size_t na_idx = (ny_row + static_cast<std::size_t>(nx)) * ch_sz;
                result.data[d_idx + 3] = input.data[na_idx + 3];
            }
        }
    }

    output = std::move(result);
    return Status::Ok();
}

}  // namespace engine::cpu
