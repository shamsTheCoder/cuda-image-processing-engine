#include "engine/cpu_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "engine/filter_kernels.hpp"

namespace engine::cpu {

Status gaussian_blur(const ImageBuffer& input,
                     ImageBuffer& output,
                     const FilterConfig& config) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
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

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float acc[3] = {0.0f, 0.0f, 0.0f};

            // Use clamp-to-edge coordinates so boundary pixels and images smaller
            // than the kernel stay in-bounds without dark zero-padding borders.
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
                        acc[c] += static_cast<float>(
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
            if (channels == 4) {
                result.data[out_idx + 3] = input.data[out_idx + 3];
            }
        }
    }

    output = std::move(result);
    return Status::Ok();
}

}  // namespace engine::cpu
