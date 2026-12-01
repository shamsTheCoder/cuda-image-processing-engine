#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "cuda/include/cuda_check.cuh"
#include "engine/types.hpp"

namespace engine::cuda {

namespace {

// Preserves exact sequential BT.601 luminance rounding before adjustment so the
// fused kernel reproduces sequential Grayscale -> BrightnessContrast semantics.
__device__ inline std::uint8_t compute_bt601_luminance_device(std::uint8_t blue,
                                                              std::uint8_t green,
                                                              std::uint8_t red) {
    const float luminance = 0.299f * static_cast<float>(red) +
                            0.587f * static_cast<float>(green) +
                            0.114f * static_cast<float>(blue);
    const long rounded = lroundf(luminance);
    const long clamped = rounded < 0L ? 0L : (rounded > 255L ? 255L : rounded);
    return static_cast<std::uint8_t>(clamped);
}

__device__ inline std::uint8_t adjust_channel_device(std::uint8_t value,
                                                     float contrast,
                                                     float brightness) {
    const float adjusted =
        (static_cast<float>(value) - 128.0f) * contrast + 128.0f + brightness;
    const float clamped = adjusted < 0.0f ? 0.0f : (adjusted > 255.0f ? 255.0f : adjusted);
    return static_cast<std::uint8_t>(lroundf(clamped));
}

__device__ inline std::uint8_t fused_bgr_pixel_device(std::uint8_t blue,
                                                      std::uint8_t green,
                                                      std::uint8_t red,
                                                      float contrast,
                                                      float brightness) {
    const std::uint8_t gray = compute_bt601_luminance_device(blue, green, red);
    return adjust_channel_device(gray, contrast, brightness);
}

// Processes 4 packed BGR pixels (12 bytes = 3 uint32_t words) per thread into
// 1 uchar4 (4-byte coalesced store) when device pointers are 4-byte aligned.
__global__ void grayscale_brightness_contrast_bgr_vec4_kernel(
    const std::uint8_t* __restrict__ input,
    std::uint8_t* __restrict__ output,
    std::size_t vec_count,
    std::size_t total_pixels,
    float contrast,
    float brightness) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);

    if (gid < vec_count) {
        const auto* __restrict__ in32 = reinterpret_cast<const std::uint32_t*>(input);
        const std::size_t word_base = gid * 3;
        const std::uint32_t w0 = in32[word_base];
        const std::uint32_t w1 = in32[word_base + 1];
        const std::uint32_t w2 = in32[word_base + 2];

        const std::uint8_t out0 = fused_bgr_pixel_device(
            static_cast<std::uint8_t>(w0 & 0xFFu),
            static_cast<std::uint8_t>((w0 >> 8) & 0xFFu),
            static_cast<std::uint8_t>((w0 >> 16) & 0xFFu),
            contrast,
            brightness);
        const std::uint8_t out1 = fused_bgr_pixel_device(
            static_cast<std::uint8_t>((w0 >> 24) & 0xFFu),
            static_cast<std::uint8_t>(w1 & 0xFFu),
            static_cast<std::uint8_t>((w1 >> 8) & 0xFFu),
            contrast,
            brightness);
        const std::uint8_t out2 = fused_bgr_pixel_device(
            static_cast<std::uint8_t>((w1 >> 16) & 0xFFu),
            static_cast<std::uint8_t>((w1 >> 24) & 0xFFu),
            static_cast<std::uint8_t>(w2 & 0xFFu),
            contrast,
            brightness);
        const std::uint8_t out3 = fused_bgr_pixel_device(
            static_cast<std::uint8_t>((w2 >> 8) & 0xFFu),
            static_cast<std::uint8_t>((w2 >> 16) & 0xFFu),
            static_cast<std::uint8_t>((w2 >> 24) & 0xFFu),
            contrast,
            brightness);

        reinterpret_cast<uchar4*>(output)[gid] = make_uchar4(out0, out1, out2, out3);
        return;
    }

    const std::size_t tail_pixel = vec_count * 4 + (gid - vec_count);
    if (tail_pixel < total_pixels) {
        const std::size_t src_idx = tail_pixel * 3;
        output[tail_pixel] = fused_bgr_pixel_device(
            input[src_idx], input[src_idx + 1], input[src_idx + 2], contrast, brightness);
    }
}

// Coalesced uchar4 BGRA kernel preserving the original alpha channel byte.
__global__ void grayscale_brightness_contrast_bgra_vec4_kernel(
    const std::uint8_t* __restrict__ input,
    std::uint8_t* __restrict__ output,
    std::size_t total_pixels,
    float contrast,
    float brightness) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (gid >= total_pixels) {
        return;
    }

    const uchar4 bgra = reinterpret_cast<const uchar4*>(input)[gid];
    const std::uint8_t adjusted =
        fused_bgr_pixel_device(bgra.x, bgra.y, bgra.z, contrast, brightness);
    reinterpret_cast<uchar4*>(output)[gid] =
        make_uchar4(adjusted, adjusted, adjusted, bgra.w);
}

// Processes 4 single-channel pixels per thread via uchar4 when aligned.
__global__ void grayscale_brightness_contrast_gray_vec4_kernel(
    const std::uint8_t* __restrict__ input,
    std::uint8_t* __restrict__ output,
    std::size_t vec_count,
    std::size_t total_pixels,
    float contrast,
    float brightness) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);

    if (gid < vec_count) {
        const uchar4 px = reinterpret_cast<const uchar4*>(input)[gid];
        reinterpret_cast<uchar4*>(output)[gid] = make_uchar4(
            adjust_channel_device(px.x, contrast, brightness),
            adjust_channel_device(px.y, contrast, brightness),
            adjust_channel_device(px.z, contrast, brightness),
            adjust_channel_device(px.w, contrast, brightness));
        return;
    }

    const std::size_t tail_pixel = vec_count * 4 + (gid - vec_count);
    if (tail_pixel < total_pixels) {
        output[tail_pixel] =
            adjust_channel_device(input[tail_pixel], contrast, brightness);
    }
}

__global__ void grayscale_brightness_contrast_scalar_kernel(
    const std::uint8_t* __restrict__ input,
    std::uint8_t* __restrict__ output,
    std::size_t total_pixels,
    int channels,
    float contrast,
    float brightness) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (gid >= total_pixels) {
        return;
    }

    if (channels == 1) {
        output[gid] = adjust_channel_device(input[gid], contrast, brightness);
    } else if (channels == 3) {
        const std::size_t src_idx = gid * 3;
        output[gid] = fused_bgr_pixel_device(
            input[src_idx], input[src_idx + 1], input[src_idx + 2], contrast, brightness);
    } else if (channels == 4) {
        const std::size_t idx = gid * 4;
        const std::uint8_t adjusted = fused_bgr_pixel_device(
            input[idx], input[idx + 1], input[idx + 2], contrast, brightness);
        output[idx] = adjusted;
        output[idx + 1] = adjusted;
        output[idx + 2] = adjusted;
        output[idx + 3] = input[idx + 3];
    }
}

inline bool is_four_byte_aligned(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & static_cast<std::uintptr_t>(3u)) == 0u;
}

}  // namespace

Status launch_grayscale_brightness_contrast_fused(const std::uint8_t* d_input,
                                                  std::uint8_t* d_output,
                                                  int width,
                                                  int height,
                                                  int channels,
                                                  float contrast,
                                                  float brightness,
                                                  cudaStream_t stream = nullptr) {
    if (d_input == nullptr || d_output == nullptr || width <= 0 || height <= 0 ||
        (channels != 1 && channels != 3 && channels != 4)) {
        return Status::Error(
            StatusCode::InvalidArgument,
            "Invalid device pointers, dimensions, or channels for fused CUDA pipeline.");
    }
    if (!std::isfinite(contrast) || contrast < 0.0f) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Contrast must be a finite, non-negative value.");
    }
    if (!std::isfinite(brightness)) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Brightness must be a finite value.");
    }

    constexpr std::size_t kBlockSize = 256;
    const std::size_t total_pixels =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    const bool aligned = is_four_byte_aligned(d_input) && is_four_byte_aligned(d_output);

    if (aligned && channels == 3) {
        const std::size_t vec_count = total_pixels / 4;
        const std::size_t remainder = total_pixels - vec_count * 4;
        const std::size_t work_items = vec_count + remainder;
        const std::size_t blocks = (work_items + kBlockSize - 1) / kBlockSize;
        grayscale_brightness_contrast_bgr_vec4_kernel<<<
            static_cast<unsigned int>(blocks), static_cast<unsigned int>(kBlockSize), 0, stream>>>(
            d_input, d_output, vec_count, total_pixels, contrast, brightness);
    } else if (aligned && channels == 4) {
        const std::size_t blocks = (total_pixels + kBlockSize - 1) / kBlockSize;
        grayscale_brightness_contrast_bgra_vec4_kernel<<<
            static_cast<unsigned int>(blocks), static_cast<unsigned int>(kBlockSize), 0, stream>>>(
            d_input, d_output, total_pixels, contrast, brightness);
    } else if (aligned && channels == 1) {
        const std::size_t vec_count = total_pixels / 4;
        const std::size_t remainder = total_pixels - vec_count * 4;
        const std::size_t work_items = vec_count + remainder;
        const std::size_t blocks = (work_items + kBlockSize - 1) / kBlockSize;
        grayscale_brightness_contrast_gray_vec4_kernel<<<
            static_cast<unsigned int>(blocks), static_cast<unsigned int>(kBlockSize), 0, stream>>>(
            d_input, d_output, vec_count, total_pixels, contrast, brightness);
    } else {
        const std::size_t blocks = (total_pixels + kBlockSize - 1) / kBlockSize;
        grayscale_brightness_contrast_scalar_kernel<<<
            static_cast<unsigned int>(blocks), static_cast<unsigned int>(kBlockSize), 0, stream>>>(
            d_input, d_output, total_pixels, channels, contrast, brightness);
    }

    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::Ok();
}

}  // namespace engine::cuda
