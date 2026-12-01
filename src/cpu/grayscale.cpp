#include "engine/cpu_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace engine::cpu {

namespace {

inline std::uint8_t compute_bt601_luminance(std::uint8_t blue,
                                            std::uint8_t green,
                                            std::uint8_t red) {
    // OpenCV stores color pixels in BGR order. ITU-R BT.601 weights reflect human
    // sensitivity to each primary color (green highest, blue lowest).
    const float luminance = 0.299f * static_cast<float>(red) +
                            0.587f * static_cast<float>(green) +
                            0.114f * static_cast<float>(blue);
    const long rounded = std::lround(luminance);
    return static_cast<std::uint8_t>(std::clamp(rounded, 0L, 255L));
}

}  // namespace

Status grayscale(const ImageBuffer& input, ImageBuffer& output) {
    if (!input.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input ImageBuffer is invalid or empty.");
    }

    if (input.channels == 1) {
        ImageBuffer result;
        Status status = ImageBuffer::create(input.width, input.height, 1, result);
        if (!status.ok()) {
            return status;
        }
        result.data = input.data;
        output = std::move(result);
        return Status::Ok();
    }

    const std::size_t pixels = input.pixel_count();

    if (input.channels == 3) {
        ImageBuffer result;
        Status status = ImageBuffer::create(input.width, input.height, 1, result);
        if (!status.ok()) {
            return status;
        }

        for (std::size_t i = 0; i < pixels; ++i) {
            const std::size_t src_idx = i * 3;
            result.data[i] = compute_bt601_luminance(
                input.data[src_idx], input.data[src_idx + 1], input.data[src_idx + 2]);
        }

        output = std::move(result);
        return Status::Ok();
    }

    if (input.channels == 4) {
        ImageBuffer result;
        Status status = ImageBuffer::create(input.width, input.height, 4, result);
        if (!status.ok()) {
            return status;
        }

        for (std::size_t i = 0; i < pixels; ++i) {
            const std::size_t idx = i * 4;
            const std::uint8_t y = compute_bt601_luminance(
                input.data[idx], input.data[idx + 1], input.data[idx + 2]);
            result.data[idx] = y;
            result.data[idx + 1] = y;
            result.data[idx + 2] = y;
            result.data[idx + 3] = input.data[idx + 3];
        }

        output = std::move(result);
        return Status::Ok();
    }

    return Status::Error(StatusCode::InvalidArgument,
                         "Unsupported channel count for grayscale conversion.");
}

}  // namespace engine::cpu
