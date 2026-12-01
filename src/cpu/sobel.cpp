#include "engine/cpu_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace engine::cpu {

namespace {

inline float sample_intensity_clamped(const ImageBuffer& input, int x, int y) {
    const int sx = std::clamp(x, 0, input.width - 1);
    const int sy = std::clamp(y, 0, input.height - 1);
    const std::size_t pixel_idx =
        static_cast<std::size_t>(sy) * static_cast<std::size_t>(input.width) +
        static_cast<std::size_t>(sx);

    if (input.channels == 1) {
        return static_cast<float>(input.data[pixel_idx]);
    }

    const std::size_t idx = pixel_idx * static_cast<std::size_t>(input.channels);
    const float blue = static_cast<float>(input.data[idx]);
    const float green = static_cast<float>(input.data[idx + 1]);
    const float red = static_cast<float>(input.data[idx + 2]);
    return 0.299f * red + 0.587f * green + 0.114f * blue;
}

}  // namespace

Status sobel(const ImageBuffer& input, ImageBuffer& output) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }

    ImageBuffer result;
    const Status status = ImageBuffer::create(input.width, input.height, 1, result);
    if (!status.ok()) {
        return status;
    }

    const int width = input.width;
    const int height = input.height;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const float p00 = sample_intensity_clamped(input, x - 1, y - 1);
            const float p01 = sample_intensity_clamped(input, x, y - 1);
            const float p02 = sample_intensity_clamped(input, x + 1, y - 1);
            const float p10 = sample_intensity_clamped(input, x - 1, y);
            const float p12 = sample_intensity_clamped(input, x + 1, y);
            const float p20 = sample_intensity_clamped(input, x - 1, y + 1);
            const float p21 = sample_intensity_clamped(input, x, y + 1);
            const float p22 = sample_intensity_clamped(input, x + 1, y + 1);

            const float gx = -p00 + p02 - 2.0f * p10 + 2.0f * p12 - p20 + p22;
            const float gy = -p00 - 2.0f * p01 - p02 + p20 + 2.0f * p21 + p22;

            const float magnitude = std::sqrt(gx * gx + gy * gy);
            const float clamped = std::clamp(magnitude, 0.0f, 255.0f);
            const std::size_t out_idx =
                static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(x);
            result.data[out_idx] = static_cast<std::uint8_t>(std::lround(clamped));
        }
    }

    output = std::move(result);
    return Status::Ok();
}

}  // namespace engine::cpu
