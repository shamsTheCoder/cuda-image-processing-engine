#include "engine/cpu_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "engine/filter_kernels.hpp"

namespace engine::cpu {

Status sharpen(const ImageBuffer& input,
               ImageBuffer& output,
               const FilterConfig& config) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }
    if (!std::isfinite(config.sharpen_strength) || config.sharpen_strength < 0.0f) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Sharpen amount must be a finite, non-negative value.");
    }

    std::vector<float> weights;
    Status status = generate_gaussian_kernel_2d(
        config.gaussian_kernel_size, config.gaussian_sigma, weights);
    if (!status.ok()) {
        return status;
    }

    ImageBuffer result;
    status = ImageBuffer::create(input.width, input.height, input.channels, result);
    if (!status.ok()) {
        return status;
    }

    const int width = input.width;
    const int height = input.height;
    const int channels = input.channels;
    const int kernel_size = config.gaussian_kernel_size;
    const int radius = (kernel_size - 1) / 2;
    const int active_channels = (channels == 4) ? 3 : channels;
    const float amount = config.sharpen_strength;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float blurred[3] = {0.0f, 0.0f, 0.0f};

            // Compute unrounded float blur with clamp-to-edge coordinates to avoid
            // intermediate uint8 quantization loss before scaling by amount.
            for (int dy = -radius; dy <= radius; ++dy) {
                const int sy = std::clamp(y + dy, 0, height - 1);
                const int k_row = (dy + radius) * kernel_size;
                const std::size_t row_base =
                    static_cast<std::size_t>(sy) * static_cast<std::size_t>(width);

                for (int dx = -radius; dx <= radius; ++dx) {
                    const int sx = std::clamp(x + dx, 0, width - 1);
                    const float w =
                        weights[static_cast<std::size_t>(k_row + (dx + radius))];
                    const std::size_t sample_idx =
                        (row_base + static_cast<std::size_t>(sx)) *
                        static_cast<std::size_t>(channels);

                    for (int c = 0; c < active_channels; ++c) {
                        blurred[c] +=
                            static_cast<float>(
                                input.data[sample_idx + static_cast<std::size_t>(c)]) *
                            w;
                    }
                }
            }

            const std::size_t center_idx =
                (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                 static_cast<std::size_t>(x)) *
                static_cast<std::size_t>(channels);

            for (int c = 0; c < active_channels; ++c) {
                const float orig =
                    static_cast<float>(input.data[center_idx + static_cast<std::size_t>(c)]);
                const float sharpened = orig + amount * (orig - blurred[c]);
                const float clamped = std::clamp(sharpened, 0.0f, 255.0f);
                result.data[center_idx + static_cast<std::size_t>(c)] =
                    static_cast<std::uint8_t>(std::lround(clamped));
            }
            if (channels == 4) {
                result.data[center_idx + 3] = input.data[center_idx + 3];
            }
        }
    }

    output = std::move(result);
    return Status::Ok();
}

}  // namespace engine::cpu
