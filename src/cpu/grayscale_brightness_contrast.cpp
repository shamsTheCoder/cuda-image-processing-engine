#include "engine/cpu_ops.hpp"

#include <cmath>

namespace engine::cpu {

Status grayscale_brightness_contrast(const ImageBuffer& input,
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

    ImageBuffer grayscale_mid;
    const Status gray_status = grayscale(input, grayscale_mid);
    if (!gray_status.ok()) {
        return gray_status;
    }

    return brightness_contrast(grayscale_mid, output, config);
}

}  // namespace engine::cpu
