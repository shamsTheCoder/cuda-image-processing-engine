#include "engine/cpu_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace engine::cpu {

namespace {

inline std::uint8_t adjust_channel(std::uint8_t value,
                                   float contrast,
                                   float brightness) {
    // Shift around mid-gray (128) so contrast scales intensity spread evenly
    // before adding the brightness offset. Clamp in float before rounding to
    // keep extreme parameters safe from long overflow.
    const float adjusted =
        (static_cast<float>(value) - 128.0f) * contrast + 128.0f + brightness;
    const float clamped = std::clamp(adjusted, 0.0f, 255.0f);
    return static_cast<std::uint8_t>(std::lround(clamped));
}

}  // namespace

Status brightness_contrast(const ImageBuffer& input,
                           ImageBuffer& output,
                           const FilterConfig& config) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }
    if (!std::isfinite(config.contrast_alpha) || config.contrast_alpha < 0.0f) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Contrast must be a finite, non-negative value.");
    }
    if (!std::isfinite(config.brightness_beta)) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Brightness must be a finite value.");
    }

    ImageBuffer result;
    Status status = ImageBuffer::create(input.width, input.height, input.channels, result);
    if (!status.ok()) {
        return status;
    }

    const float contrast = config.contrast_alpha;
    const float brightness = config.brightness_beta;
    const std::size_t pixels = input.pixel_count();

    if (input.channels == 1) {
        for (std::size_t i = 0; i < pixels; ++i) {
            result.data[i] = adjust_channel(input.data[i], contrast, brightness);
        }
    } else if (input.channels == 3) {
        for (std::size_t i = 0; i < pixels; ++i) {
            const std::size_t idx = i * 3;
            result.data[idx] = adjust_channel(input.data[idx], contrast, brightness);
            result.data[idx + 1] = adjust_channel(input.data[idx + 1], contrast, brightness);
            result.data[idx + 2] = adjust_channel(input.data[idx + 2], contrast, brightness);
        }
    } else if (input.channels == 4) {
        for (std::size_t i = 0; i < pixels; ++i) {
            const std::size_t idx = i * 4;
            result.data[idx] = adjust_channel(input.data[idx], contrast, brightness);
            result.data[idx + 1] = adjust_channel(input.data[idx + 1], contrast, brightness);
            result.data[idx + 2] = adjust_channel(input.data[idx + 2], contrast, brightness);
            result.data[idx + 3] = input.data[idx + 3];  // Preserve alpha channel
        }
    } else {
        return Status::Error(StatusCode::InvalidArgument,
                             "Unsupported channel count for brightness and contrast.");
    }

    output = std::move(result);
    return Status::Ok();
}

}  // namespace engine::cpu
