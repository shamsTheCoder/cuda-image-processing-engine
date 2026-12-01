#include "engine/cpu_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "engine/convolution.hpp"

namespace engine::cpu {

namespace {

int clamp_coord(int val, int max_inclusive) noexcept {
    return val < 0 ? 0 : (val > max_inclusive ? max_inclusive : val);
}

int reflect101_coord(int val, int max_inclusive) noexcept {
    if (max_inclusive <= 0) {
        return 0;
    }
    const int period = 2 * max_inclusive;
    int m = val % period;
    if (m < 0) {
        m += period;
    }
    return (m <= max_inclusive) ? m : (period - m);
}

bool resolve_sample_coords(int gx,
                           int gy,
                           int width,
                           int height,
                           BorderMode border_mode,
                           int& out_sx,
                           int& out_sy) noexcept {
    switch (border_mode) {
        case BorderMode::ClampToEdge:
            out_sx = clamp_coord(gx, width - 1);
            out_sy = clamp_coord(gy, height - 1);
            return true;
        case BorderMode::Zero:
            if (gx < 0 || gx >= width || gy < 0 || gy >= height) {
                return false;
            }
            out_sx = gx;
            out_sy = gy;
            return true;
        case BorderMode::Reflect:
            out_sx = reflect101_coord(gx, width - 1);
            out_sy = reflect101_coord(gy, height - 1);
            return true;
    }
    out_sx = clamp_coord(gx, width - 1);
    out_sy = clamp_coord(gy, height - 1);
    return true;
}

}  // namespace

Status convolution(const ImageBuffer& input,
                   ImageBuffer& output,
                   const ConvolutionConfig& config) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }

    const Status kernel_status = validate_convolution_kernel(config.kernel);
    if (!kernel_status.ok()) {
        return kernel_status;
    }

    ImageBuffer result;
    const Status out_status =
        ImageBuffer::create(input.width, input.height, input.channels, result);
    if (!out_status.ok()) {
        return out_status;
    }

    const int width = input.width;
    const int height = input.height;
    const int channels = input.channels;
    const int kw = config.kernel.width;
    const int kh = config.kernel.height;
    const int anchor_x = config.kernel.resolved_anchor_x();
    const int anchor_y = config.kernel.resolved_anchor_y();
    const int active_channels =
        (channels == 4 && config.preserve_alpha) ? 3 : channels;

    const float* weights = config.kernel.weights.data();

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            // True 2D convolution reflects kernel around (anchor_x, anchor_y):
            // sample at (x + anchor_x - kx, y + anchor_y - ky).
            for (int ky = 0; ky < kh; ++ky) {
                const int gy = y + anchor_y - ky;
                const int k_row = ky * kw;
                for (int kx = 0; kx < kw; ++kx) {
                    const int gx = x + anchor_x - kx;
                    int sx = 0;
                    int sy = 0;
                    if (!resolve_sample_coords(
                            gx, gy, width, height, config.border_mode, sx, sy)) {
                        continue;
                    }
                    const float w =
                        weights[static_cast<std::size_t>(k_row + kx)];
                    const std::size_t sample_idx =
                        (static_cast<std::size_t>(sy) * static_cast<std::size_t>(width) +
                         static_cast<std::size_t>(sx)) *
                        static_cast<std::size_t>(channels);
                    for (int c = 0; c < active_channels; ++c) {
                        acc[c] +=
                            static_cast<float>(
                                input.data[sample_idx + static_cast<std::size_t>(c)]) *
                            w;
                    }
                }
            }

            const std::size_t out_idx =
                (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                 static_cast<std::size_t>(x)) *
                static_cast<std::size_t>(channels);
            for (int c = 0; c < active_channels; ++c) {
                const float clamped = std::clamp(acc[c], 0.0f, 255.0f);
                result.data[out_idx + static_cast<std::size_t>(c)] =
                    static_cast<std::uint8_t>(std::lround(clamped));
            }
            if (channels == 4 && config.preserve_alpha) {
                result.data[out_idx + 3] = input.data[out_idx + 3];
            }
        }
    }

    output = std::move(result);
    return Status::Ok();
}

}  // namespace engine::cpu
