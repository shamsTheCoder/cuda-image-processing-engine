#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <thread>
#include <vector>

#include "engine/benchmark.hpp"
#include "engine/execution_context.hpp"
#include "engine/processor.hpp"
#include "engine/types.hpp"

namespace {

constexpr int kMaxPixelDiff = 1;

engine::ImageBuffer make_pattern_bgr(int width, int height) {
    engine::ImageBuffer buf;
    const engine::Status status = engine::ImageBuffer::create(width, height, 3, buf);
    EXPECT_TRUE(status.ok()) << status.message;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t idx =
                (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                 static_cast<std::size_t>(x)) *
                3;
            buf.data[idx] = static_cast<std::uint8_t>((x * 7 + y * 3) % 256);
            buf.data[idx + 1] = static_cast<std::uint8_t>((x * 13 + y * 5) % 256);
            buf.data[idx + 2] = static_cast<std::uint8_t>((x * 19 + y * 11) % 256);
        }
    }
    return buf;
}

void assert_cpu_cuda_grayscale_parity(const engine::ImageBuffer& input) {
    if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping parity check.";
    }

    engine::ImageBuffer cpu_output;
    const engine::Status cpu_status = engine::process_image(
        input, cpu_output, engine::Operation::Grayscale, engine::Backend::Cpu);
    ASSERT_TRUE(cpu_status.ok()) << cpu_status.message;

    engine::ImageBuffer gpu_output;
    engine::GpuTimings timings;
    const engine::Status gpu_status = engine::process_image(
        input, gpu_output, engine::Operation::Grayscale, engine::Backend::CudaBaseline,
        engine::FilterConfig{}, &timings);
    ASSERT_TRUE(gpu_status.ok()) << gpu_status.message;

    EXPECT_EQ(gpu_output.width, cpu_output.width);
    EXPECT_EQ(gpu_output.height, cpu_output.height);
    EXPECT_EQ(gpu_output.channels, cpu_output.channels);
    ASSERT_EQ(gpu_output.data.size(), cpu_output.data.size());

    for (std::size_t i = 0; i < cpu_output.data.size(); ++i) {
        const int diff = std::abs(static_cast<int>(cpu_output.data[i]) -
                                  static_cast<int>(gpu_output.data[i]));
        ASSERT_LE(diff, kMaxPixelDiff)
            << "Mismatch at pixel index " << i
            << ": cpu=" << static_cast<int>(cpu_output.data[i])
            << ", gpu=" << static_cast<int>(gpu_output.data[i]);
    }
}

TEST(CudaGrayscaleParityTest, PrimaryColorsMatchCpu) {
    // 5x1 image containing Red, Green, Blue, Black, and White in BGR order.
    engine::ImageBuffer input;
    ASSERT_TRUE(engine::ImageBuffer::create(5, 1, 3, input).ok());
    const std::uint8_t bgr_pixels[15] = {
        0, 0, 255,      // Red
        0, 255, 0,      // Green
        255, 0, 0,      // Blue
        0, 0, 0,        // Black
        255, 255, 255   // White
    };
    input.data.assign(bgr_pixels, bgr_pixels + 15);

    assert_cpu_cuda_grayscale_parity(input);
}

TEST(CudaGrayscaleParityTest, SinglePixel1x1MatchesCpu) {
    engine::ImageBuffer input;
    ASSERT_TRUE(engine::ImageBuffer::create(1, 1, 3, input).ok());
    input.data = {50, 100, 200};

    assert_cpu_cuda_grayscale_parity(input);
}

TEST(CudaGrayscaleParityTest, OddDimensionsMatchCpu) {
    assert_cpu_cuda_grayscale_parity(make_pattern_bgr(17, 13));
    assert_cpu_cuda_grayscale_parity(make_pattern_bgr(333, 257));
}

TEST(CudaGrayscaleParityTest, LargerImageMatchesCpu) {
    assert_cpu_cuda_grayscale_parity(make_pattern_bgr(1920, 1080));
}

TEST(CudaGrayscaleParityTest, TimingMetricsArePopulated) {
    if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping timing check.";
    }

    const engine::ImageBuffer input = make_pattern_bgr(640, 480);
    engine::ImageBuffer output;
    engine::GpuTimings timings;

    const engine::Status status = engine::process_image(
        input, output, engine::Operation::Grayscale, engine::Backend::CudaBaseline,
        engine::FilterConfig{}, &timings);

    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_GE(timings.h2d_ms, 0.0f);
    EXPECT_GE(timings.kernel_ms, 0.0f);
    EXPECT_GE(timings.d2h_ms, 0.0f);
    EXPECT_GT(timings.total_ms, 0.0f);
}

TEST(CudaGrayscaleParityTest, RejectsUnsupportedChannelsAndInvalidInputCleanly) {
    if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping error check.";
    }

    engine::ImageBuffer empty_input;
    engine::ImageBuffer output;
    EXPECT_EQ(engine::process_image(empty_input, output, engine::Operation::Grayscale,
                                    engine::Backend::CudaBaseline)
                  .code,
              engine::StatusCode::InvalidArgument);

    engine::ImageBuffer single_channel;
    ASSERT_TRUE(engine::ImageBuffer::create(8, 8, 1, single_channel).ok());
    EXPECT_EQ(engine::process_image(single_channel, output, engine::Operation::Grayscale,
                                    engine::Backend::CudaBaseline)
                  .code,
              engine::StatusCode::NotImplemented);
}

void assert_cpu_cuda_brightness_contrast_parity(const engine::ImageBuffer& input,
                                                const engine::FilterConfig& config) {
    if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping parity check.";
    }

    engine::ImageBuffer cpu_output;
    const engine::Status cpu_status = engine::process_image(
        input, cpu_output, engine::Operation::BrightnessContrast, engine::Backend::Cpu, config);
    ASSERT_TRUE(cpu_status.ok()) << cpu_status.message;

    engine::ImageBuffer gpu_output;
    engine::GpuTimings timings;
    const engine::Status gpu_status =
        engine::process_image(input,
                              gpu_output,
                              engine::Operation::BrightnessContrast,
                              engine::Backend::CudaBaseline,
                              config,
                              &timings);
    ASSERT_TRUE(gpu_status.ok()) << gpu_status.message;

    EXPECT_EQ(gpu_output.width, cpu_output.width);
    EXPECT_EQ(gpu_output.height, cpu_output.height);
    EXPECT_EQ(gpu_output.channels, cpu_output.channels);
    ASSERT_EQ(gpu_output.data.size(), cpu_output.data.size());

    // Allow 1 LSB tolerance for possible FMA vs unfused float rounding on .5 midpoints;
    // alpha bytes on 4-channel inputs must match bit-for-bit.
    for (std::size_t i = 0; i < cpu_output.data.size(); ++i) {
        const int diff = std::abs(static_cast<int>(cpu_output.data[i]) -
                                  static_cast<int>(gpu_output.data[i]));
        if (input.channels == 4 && (i % 4 == 3)) {
            ASSERT_EQ(diff, 0) << "Alpha channel modified at byte index " << i;
        } else {
            ASSERT_LE(diff, kMaxPixelDiff)
                << "Mismatch at byte index " << i
                << ": cpu=" << static_cast<int>(cpu_output.data[i])
                << ", gpu=" << static_cast<int>(gpu_output.data[i]);
        }
    }
}

TEST(CudaBrightnessContrastParityTest, IdentityAndExtremeClampingMatchCpu) {
    engine::ImageBuffer input;
    ASSERT_TRUE(engine::ImageBuffer::create(6, 1, 3, input).ok());
    input.data = {
        0, 0, 0,
        255, 255, 255,
        128, 64, 192,
        10, 245, 127,
        50, 100, 150,
        200, 220, 240
    };

    engine::FilterConfig identity;
    identity.contrast_alpha = 1.0f;
    identity.brightness_beta = 0.0f;
    assert_cpu_cuda_brightness_contrast_parity(input, identity);

    engine::FilterConfig bright_boost;
    bright_boost.contrast_alpha = 1.4f;
    bright_boost.brightness_beta = 45.0f;
    assert_cpu_cuda_brightness_contrast_parity(input, bright_boost);

    engine::FilterConfig dark_low_contrast;
    dark_low_contrast.contrast_alpha = 0.5f;
    dark_low_contrast.brightness_beta = -75.0f;
    assert_cpu_cuda_brightness_contrast_parity(input, dark_low_contrast);
}

TEST(CudaBrightnessContrastParityTest, SinglePixel1x1MatchesCpu) {
    engine::ImageBuffer input;
    ASSERT_TRUE(engine::ImageBuffer::create(1, 1, 3, input).ok());
    input.data = {35, 140, 225};

    engine::FilterConfig cfg;
    cfg.contrast_alpha = 1.25f;
    cfg.brightness_beta = -15.0f;
    assert_cpu_cuda_brightness_contrast_parity(input, cfg);
}

TEST(CudaBrightnessContrastParityTest, OddDimensionsAndMultiChannelMatchCpu) {
    engine::FilterConfig cfg;
    cfg.contrast_alpha = 1.35f;
    cfg.brightness_beta = 22.0f;

    engine::ImageBuffer odd_bgr = make_pattern_bgr(333, 257);
    assert_cpu_cuda_brightness_contrast_parity(odd_bgr, cfg);

    engine::ImageBuffer gray_1ch;
    ASSERT_TRUE(engine::make_deterministic_image(19, 17, 1, gray_1ch).ok());
    assert_cpu_cuda_brightness_contrast_parity(gray_1ch, cfg);

    engine::ImageBuffer bgra_4ch;
    ASSERT_TRUE(engine::make_deterministic_image(23, 19, 4, bgra_4ch).ok());
    assert_cpu_cuda_brightness_contrast_parity(bgra_4ch, cfg);
}

TEST(CudaBrightnessContrastParityTest, FullHdMatchesCpuAndPopulatesTimings) {
    if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping Full HD check.";
    }

    engine::FilterConfig cfg;
    cfg.contrast_alpha = 1.25f;
    cfg.brightness_beta = 20.0f;
    const engine::ImageBuffer input = make_pattern_bgr(1920, 1080);
    assert_cpu_cuda_brightness_contrast_parity(input, cfg);

    engine::ImageBuffer output;
    engine::GpuTimings timings;
    ASSERT_TRUE(engine::process_image(input,
                                      output,
                                      engine::Operation::BrightnessContrast,
                                      engine::Backend::CudaBaseline,
                                      cfg,
                                      &timings)
                    .ok());
    EXPECT_GT(timings.h2d_ms, 0.0f);
    EXPECT_GT(timings.kernel_ms, 0.0f);
    EXPECT_GT(timings.d2h_ms, 0.0f);
    EXPECT_GT(timings.total_ms, 0.0f);
}

TEST(CudaBrightnessContrastParityTest, RejectsInvalidParamsAndInputsCleanly) {
    if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping error check.";
    }

    engine::ImageBuffer valid = make_pattern_bgr(8, 8);
    engine::ImageBuffer output;

    engine::FilterConfig bad_contrast;
    bad_contrast.contrast_alpha = -1.0f;
    EXPECT_EQ(engine::process_image(valid,
                                    output,
                                    engine::Operation::BrightnessContrast,
                                    engine::Backend::CudaBaseline,
                                    bad_contrast)
                  .code,
              engine::StatusCode::InvalidArgument);

    engine::FilterConfig nan_brightness;
    nan_brightness.brightness_beta = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(engine::process_image(valid,
                                    output,
                                    engine::Operation::BrightnessContrast,
                                    engine::Backend::CudaBaseline,
                                    nan_brightness)
                  .code,
              engine::StatusCode::InvalidArgument);

    engine::ImageBuffer empty_input;
    EXPECT_EQ(engine::process_image(empty_input,
                                    output,
                                    engine::Operation::BrightnessContrast,
                                    engine::Backend::CudaBaseline)
                  .code,
              engine::StatusCode::InvalidArgument);
}

void assert_cpu_cuda_gaussian_parity(const engine::ImageBuffer& input,
                                     const engine::FilterConfig& config) {
    if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping parity check.";
    }

    engine::ImageBuffer cpu_output;
    const engine::Status cpu_status = engine::process_image(
        input, cpu_output, engine::Operation::GaussianBlur, engine::Backend::Cpu, config);
    ASSERT_TRUE(cpu_status.ok()) << cpu_status.message;

    engine::ImageBuffer gpu_output;
    engine::GpuTimings timings;
    const engine::Status gpu_status = engine::process_image(input,
                                                            gpu_output,
                                                            engine::Operation::GaussianBlur,
                                                            engine::Backend::CudaBaseline,
                                                            config,
                                                            &timings);
    ASSERT_TRUE(gpu_status.ok()) << gpu_status.message;

    EXPECT_EQ(gpu_output.width, cpu_output.width);
    EXPECT_EQ(gpu_output.height, cpu_output.height);
    EXPECT_EQ(gpu_output.channels, cpu_output.channels);
    ASSERT_EQ(gpu_output.data.size(), cpu_output.data.size());

    // Both CPU and GPU use identical summation order, so differences are at most
    // 1 LSB due to hardware FMA contraction vs. unfused float multiply-add near .5.
    // BGRA alpha bytes are copied directly and must match bit-for-bit.
    for (std::size_t i = 0; i < cpu_output.data.size(); ++i) {
        const int diff = std::abs(static_cast<int>(cpu_output.data[i]) -
                                  static_cast<int>(gpu_output.data[i]));
        if (input.channels == 4 && (i % 4 == 3)) {
            ASSERT_EQ(diff, 0) << "Alpha channel modified at byte index " << i;
        } else {
            ASSERT_LE(diff, kMaxPixelDiff)
                << "Mismatch at byte index " << i
                << ": cpu=" << static_cast<int>(cpu_output.data[i])
                << ", gpu=" << static_cast<int>(gpu_output.data[i]);
        }
    }
}

TEST(CudaGaussianBlurParityTest, ThreeFiveAndSevenKernelsMatchCpu) {
    const engine::ImageBuffer bgr = make_pattern_bgr(65, 49);
    for (int k : {3, 5, 7}) {
        for (float sigma : {0.75f, 1.5f}) {
            engine::FilterConfig cfg;
            cfg.gaussian_kernel_size = k;
            cfg.gaussian_sigma = sigma;
            assert_cpu_cuda_gaussian_parity(bgr, cfg);
        }
    }
}

TEST(CudaGaussianBlurParityTest, SinglePixelSmallerThanKernelAndMultiChannelMatchCpu) {
    engine::FilterConfig cfg7;
    cfg7.gaussian_kernel_size = 7;
    cfg7.gaussian_sigma = 1.2f;

    engine::ImageBuffer single;
    ASSERT_TRUE(engine::ImageBuffer::create(1, 1, 3, single).ok());
    single.data = {25, 130, 240};
    assert_cpu_cuda_gaussian_parity(single, cfg7);

    engine::ImageBuffer tiny;
    ASSERT_TRUE(engine::make_deterministic_image(2, 3, 3, tiny).ok());
    assert_cpu_cuda_gaussian_parity(tiny, cfg7);

    engine::ImageBuffer gray_1ch;
    ASSERT_TRUE(engine::make_deterministic_image(37, 29, 1, gray_1ch).ok());
    assert_cpu_cuda_gaussian_parity(gray_1ch, cfg7);

    engine::ImageBuffer bgra_4ch;
    ASSERT_TRUE(engine::make_deterministic_image(41, 31, 4, bgra_4ch).ok());
    assert_cpu_cuda_gaussian_parity(bgra_4ch, cfg7);
}

TEST(CudaGaussianBlurParityTest, FullHdMatchesCpuAndPopulatesTimings) {
    if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping Full HD check.";
    }

    engine::FilterConfig cfg5;
    cfg5.gaussian_kernel_size = 5;
    cfg5.gaussian_sigma = 1.4f;
    const engine::ImageBuffer input = make_pattern_bgr(1920, 1080);
    assert_cpu_cuda_gaussian_parity(input, cfg5);

    engine::ImageBuffer output;
    engine::GpuTimings timings;
    ASSERT_TRUE(engine::process_image(input,
                                      output,
                                      engine::Operation::GaussianBlur,
                                      engine::Backend::CudaBaseline,
                                      cfg5,
                                      &timings)
                    .ok());
    EXPECT_GT(timings.h2d_ms, 0.0f);
    EXPECT_GT(timings.kernel_ms, 0.0f);
    EXPECT_GT(timings.d2h_ms, 0.0f);
    EXPECT_GT(timings.total_ms, 0.0f);
}

TEST(CudaGaussianBlurParityTest, RejectsInvalidParamsCleanly) {
    if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping error check.";
    }

    engine::ImageBuffer valid = make_pattern_bgr(8, 8);
    engine::ImageBuffer output;

    engine::FilterConfig bad_k;
    bad_k.gaussian_kernel_size = 4;
    EXPECT_EQ(engine::process_image(valid,
                                    output,
                                    engine::Operation::GaussianBlur,
                                    engine::Backend::CudaBaseline,
                                    bad_k)
                  .code,
              engine::StatusCode::InvalidArgument);

    engine::FilterConfig bad_sigma;
    bad_sigma.gaussian_kernel_size = 3;
    bad_sigma.gaussian_sigma = 0.0f;
    EXPECT_EQ(engine::process_image(valid,
                                    output,
                                    engine::Operation::GaussianBlur,
                                    engine::Backend::CudaBaseline,
                                    bad_sigma)
                  .code,
              engine::StatusCode::InvalidArgument);
}

void assert_cpu_cuda_sharpen_parity(const engine::ImageBuffer& input,
                                    const engine::FilterConfig& config) {
    if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping parity check.";
    }

    engine::ImageBuffer cpu_output;
    const engine::Status cpu_status = engine::process_image(
        input, cpu_output, engine::Operation::Sharpen, engine::Backend::Cpu, config);
    ASSERT_TRUE(cpu_status.ok()) << cpu_status.message;

    engine::ImageBuffer gpu_output;
    engine::GpuTimings timings;
    const engine::Status gpu_status = engine::process_image(input,
                                                            gpu_output,
                                                            engine::Operation::Sharpen,
                                                            engine::Backend::CudaBaseline,
                                                            config,
                                                            &timings);
    ASSERT_TRUE(gpu_status.ok()) << gpu_status.message;

    EXPECT_EQ(gpu_output.width, cpu_output.width);
    EXPECT_EQ(gpu_output.height, cpu_output.height);
    EXPECT_EQ(gpu_output.channels, cpu_output.channels);
    ASSERT_EQ(gpu_output.data.size(), cpu_output.data.size());

    // Both CPU and GPU perform identical float blur + unsharp mask math, with up to
    // 1 LSB allowed for FMA vs. unfused float rounding near .5 boundaries;
    // BGRA alpha bytes must match bit-for-bit.
    for (std::size_t i = 0; i < cpu_output.data.size(); ++i) {
        const int diff = std::abs(static_cast<int>(cpu_output.data[i]) -
                                  static_cast<int>(gpu_output.data[i]));
        if (input.channels == 4 && (i % 4 == 3)) {
            ASSERT_EQ(diff, 0) << "Alpha channel modified at byte index " << i;
        } else {
            ASSERT_LE(diff, kMaxPixelDiff)
                << "Mismatch at byte index " << i
                << ": cpu=" << static_cast<int>(cpu_output.data[i])
                << ", gpu=" << static_cast<int>(gpu_output.data[i]);
        }
    }
}

TEST(CudaSharpenParityTest, ZeroDefaultAndStrongerAmountsMatchCpu) {
    const engine::ImageBuffer bgr = make_pattern_bgr(65, 49);
    for (float amount : {0.0f, 1.0f, 2.25f}) {
        engine::FilterConfig cfg;
        cfg.gaussian_kernel_size = 5;
        cfg.gaussian_sigma = 1.0f;
        cfg.sharpen_strength = amount;
        assert_cpu_cuda_sharpen_parity(bgr, cfg);
    }
}

TEST(CudaSharpenParityTest, ConstantSinglePixelOddAndMultiChannelMatchCpu) {
    engine::FilterConfig cfg;
    cfg.gaussian_kernel_size = 5;
    cfg.gaussian_sigma = 1.2f;
    cfg.sharpen_strength = 1.5f;

    engine::ImageBuffer single;
    ASSERT_TRUE(engine::ImageBuffer::create(1, 1, 3, single).ok());
    single.data = {40, 120, 210};
    assert_cpu_cuda_sharpen_parity(single, cfg);

    engine::ImageBuffer constant;
    ASSERT_TRUE(engine::ImageBuffer::create(13, 11, 3, constant).ok());
    std::fill(constant.data.begin(), constant.data.end(), static_cast<std::uint8_t>(111));
    assert_cpu_cuda_sharpen_parity(constant, cfg);

    engine::ImageBuffer gray_1ch;
    ASSERT_TRUE(engine::make_deterministic_image(37, 29, 1, gray_1ch).ok());
    assert_cpu_cuda_sharpen_parity(gray_1ch, cfg);

    engine::ImageBuffer bgra_4ch;
    ASSERT_TRUE(engine::make_deterministic_image(41, 31, 4, bgra_4ch).ok());
    assert_cpu_cuda_sharpen_parity(bgra_4ch, cfg);
}

TEST(CudaSharpenParityTest, FullHdMatchesCpuAndPopulatesTimings) {
    if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping Full HD check.";
    }

    engine::FilterConfig cfg;
    cfg.gaussian_kernel_size = 5;
    cfg.gaussian_sigma = 1.0f;
    cfg.sharpen_strength = 1.0f;
    const engine::ImageBuffer input = make_pattern_bgr(1920, 1080);
    assert_cpu_cuda_sharpen_parity(input, cfg);

    engine::ImageBuffer output;
    engine::GpuTimings timings;
    ASSERT_TRUE(engine::process_image(input,
                                      output,
                                      engine::Operation::Sharpen,
                                      engine::Backend::CudaBaseline,
                                      cfg,
                                      &timings)
                    .ok());
    EXPECT_GT(timings.h2d_ms, 0.0f);
    EXPECT_GT(timings.kernel_ms, 0.0f);
    EXPECT_GT(timings.d2h_ms, 0.0f);
    EXPECT_GT(timings.total_ms, 0.0f);
}

TEST(CudaSharpenParityTest, RejectsInvalidParamsCleanly) {
    if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping error check.";
    }

    engine::ImageBuffer valid = make_pattern_bgr(8, 8);
    engine::ImageBuffer output;

    engine::FilterConfig bad_amount;
    bad_amount.sharpen_strength = -1.0f;
    EXPECT_EQ(engine::process_image(valid,
                                    output,
                                    engine::Operation::Sharpen,
                                    engine::Backend::CudaBaseline,
                                    bad_amount)
                  .code,
              engine::StatusCode::InvalidArgument);

    engine::FilterConfig bad_kernel;
    bad_kernel.gaussian_kernel_size = 2;
    EXPECT_EQ(engine::process_image(valid,
                                    output,
                                    engine::Operation::Sharpen,
                                    engine::Backend::CudaBaseline,
                                    bad_kernel)
                  .code,
              engine::StatusCode::InvalidArgument);
}

void assert_cpu_cuda_sobel_parity(const engine::ImageBuffer& input) {
    if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping parity check.";
    }

    engine::ImageBuffer cpu_output;
    const engine::Status cpu_status =
        engine::process_image(input, cpu_output, engine::Operation::Sobel, engine::Backend::Cpu);
    ASSERT_TRUE(cpu_status.ok()) << cpu_status.message;

    engine::ImageBuffer gpu_output;
    engine::GpuTimings timings;
    const engine::Status gpu_status = engine::process_image(input,
                                                            gpu_output,
                                                            engine::Operation::Sobel,
                                                            engine::Backend::CudaBaseline,
                                                            engine::FilterConfig{},
                                                            &timings);
    ASSERT_TRUE(gpu_status.ok()) << gpu_status.message;

    EXPECT_EQ(gpu_output.width, cpu_output.width);
    EXPECT_EQ(gpu_output.height, cpu_output.height);
    EXPECT_EQ(cpu_output.channels, 1);
    EXPECT_EQ(gpu_output.channels, 1);
    ASSERT_EQ(gpu_output.data.size(), cpu_output.data.size());

    for (std::size_t i = 0; i < cpu_output.data.size(); ++i) {
        const int diff = std::abs(static_cast<int>(cpu_output.data[i]) -
                                  static_cast<int>(gpu_output.data[i]));
        ASSERT_LE(diff, kMaxPixelDiff)
            << "Mismatch at pixel index " << i
            << ": cpu=" << static_cast<int>(cpu_output.data[i])
            << ", gpu=" << static_cast<int>(gpu_output.data[i]);
    }
}

TEST(CudaSobelParityTest, GrayscaleBgrAndBgraMatchCpu) {
    engine::ImageBuffer gray_1ch;
    ASSERT_TRUE(engine::make_deterministic_image(67, 53, 1, gray_1ch).ok());
    assert_cpu_cuda_sobel_parity(gray_1ch);

    const engine::ImageBuffer bgr_3ch = make_pattern_bgr(65, 49);
    assert_cpu_cuda_sobel_parity(bgr_3ch);

    engine::ImageBuffer bgra_4ch;
    ASSERT_TRUE(engine::make_deterministic_image(41, 31, 4, bgra_4ch).ok());
    assert_cpu_cuda_sobel_parity(bgra_4ch);
}

TEST(CudaSobelParityTest, ConstantSinglePixelAndDegenerateDimensionsMatchCpu) {
    engine::ImageBuffer single;
    ASSERT_TRUE(engine::ImageBuffer::create(1, 1, 3, single).ok());
    single.data = {40, 120, 210};
    assert_cpu_cuda_sobel_parity(single);

    const engine::ImageBuffer strip_h = make_pattern_bgr(19, 1);
    assert_cpu_cuda_sobel_parity(strip_h);

    const engine::ImageBuffer strip_v = make_pattern_bgr(1, 17);
    assert_cpu_cuda_sobel_parity(strip_v);

    engine::ImageBuffer constant;
    ASSERT_TRUE(engine::ImageBuffer::create(13, 11, 3, constant).ok());
    std::fill(constant.data.begin(), constant.data.end(), static_cast<std::uint8_t>(95));
    assert_cpu_cuda_sobel_parity(constant);
}

TEST(CudaSobelParityTest, FullHdMatchesCpuAndPopulatesTimings) {
    if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping Full HD check.";
    }

    const engine::ImageBuffer input = make_pattern_bgr(1920, 1080);
    assert_cpu_cuda_sobel_parity(input);

    engine::ImageBuffer output;
    engine::GpuTimings timings;
    ASSERT_TRUE(engine::process_image(input,
                                      output,
                                      engine::Operation::Sobel,
                                      engine::Backend::CudaBaseline,
                                      engine::FilterConfig{},
                                      &timings)
                    .ok());
    EXPECT_EQ(output.channels, 1);
    EXPECT_GT(timings.h2d_ms, 0.0f);
    EXPECT_GT(timings.kernel_ms, 0.0f);
    EXPECT_GT(timings.d2h_ms, 0.0f);
    EXPECT_GT(timings.total_ms, 0.0f);
}

TEST(CudaSobelParityTest, RejectsInvalidInputsCleanly) {
    if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping error check.";
    }

    engine::ImageBuffer empty;
    engine::ImageBuffer output;
    EXPECT_EQ(engine::process_image(empty,
                                    output,
                                    engine::Operation::Sobel,
                                    engine::Backend::CudaBaseline)
                  .code,
              engine::StatusCode::InvalidArgument);
}

void assert_opt_matches_baseline(const engine::ImageBuffer& input,
                                 engine::Operation op,
                                 const engine::FilterConfig& config,
                                 engine::ExecutionContext& ctx,
                                 engine::ImageBuffer& opt_output) {
    engine::ImageBuffer base_output;
    ASSERT_TRUE(
        engine::process_image(input, base_output, op, engine::Backend::CudaBaseline, config).ok());

    engine::GpuTimings opt_timings;
    ASSERT_TRUE(engine::process_image(
                    input, opt_output, op, engine::Backend::CudaOptimized, config, ctx, &opt_timings)
                    .ok());

    EXPECT_EQ(opt_output.width, base_output.width);
    EXPECT_EQ(opt_output.height, base_output.height);
    EXPECT_EQ(opt_output.channels, base_output.channels);
    EXPECT_EQ(opt_output.data, base_output.data);
    EXPECT_GT(opt_timings.h2d_ms, 0.0f);
    EXPECT_GT(opt_timings.kernel_ms, 0.0f);
    EXPECT_GT(opt_timings.d2h_ms, 0.0f);
    EXPECT_GT(opt_timings.total_ms, 0.0f);
}

TEST(CudaOptMemoryTest, ReusesBuffersAcrossRepeatedGrowAndShrinkCallsWithExactParity) {
    if (!engine::is_backend_available(engine::Backend::CudaOptimized)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping cuda-opt test.";
    }

    engine::ExecutionContext ctx;
    engine::ImageBuffer output;
    engine::FilterConfig cfg;
    cfg.brightness_beta = 12.0f;
    cfg.contrast_alpha = 1.15f;
    cfg.gaussian_kernel_size = 5;
    cfg.gaussian_sigma = 1.1f;
    cfg.sharpen_strength = 1.25f;

    // 1. Initial medium image allocates stream + device/pinned buffers once.
    engine::ImageBuffer med;
    ASSERT_TRUE(engine::make_deterministic_image(128, 96, 3, med).ok());
    assert_opt_matches_baseline(med, engine::Operation::Grayscale, cfg, ctx, output);
    EXPECT_TRUE(ctx.is_initialized());
    EXPECT_TRUE(ctx.last_used_pinned_input());
    EXPECT_TRUE(ctx.last_used_pinned_output());
    const std::size_t initial_dev_allocs = ctx.device_alloc_count();
    const std::size_t initial_pin_allocs = ctx.pinned_alloc_count();
    const std::size_t initial_streams = ctx.stream_create_count();
    EXPECT_EQ(initial_streams, 1u);

    // 2. Repeated calls of the same size and smaller size perform zero reallocations.
    assert_opt_matches_baseline(med, engine::Operation::Grayscale, cfg, ctx, output);
    EXPECT_EQ(ctx.device_alloc_count(), initial_dev_allocs);
    EXPECT_EQ(ctx.pinned_alloc_count(), initial_pin_allocs);
    EXPECT_EQ(ctx.stream_create_count(), 1u);

    // 3. Growing to a larger 4-channel Full HD-quarter image grows capacities monotonically.
    engine::ImageBuffer large;
    ASSERT_TRUE(engine::make_deterministic_image(640, 480, 4, large).ok());
    assert_opt_matches_baseline(large, engine::Operation::BrightnessContrast, cfg, ctx, output);
    EXPECT_GT(ctx.device_alloc_count(), initial_dev_allocs);
    EXPECT_GT(ctx.pinned_alloc_count(), initial_pin_allocs);
    const std::size_t peak_dev_in = ctx.device_input_capacity_bytes();
    const std::size_t peak_dev_out = ctx.device_output_capacity_bytes();
    const std::size_t peak_pin_in = ctx.pinned_input_capacity_bytes();
    const std::size_t peak_pin_out = ctx.pinned_output_capacity_bytes();
    const std::size_t peak_dev_allocs = ctx.device_alloc_count();
    const std::size_t peak_pin_allocs = ctx.pinned_alloc_count();

    // 4. Shrinking dimensions and varying channel counts reuses peak capacities (no shrink/realloc)
    // and leaves zero stale pixels in the reused output buffer.
    engine::ImageBuffer small_1ch;
    ASSERT_TRUE(engine::make_deterministic_image(37, 29, 1, small_1ch).ok());
    assert_opt_matches_baseline(small_1ch, engine::Operation::GaussianBlur, cfg, ctx, output);

    engine::ImageBuffer tiny_zero;
    ASSERT_TRUE(engine::ImageBuffer::create(19, 15, 3, tiny_zero).ok());
    assert_opt_matches_baseline(tiny_zero, engine::Operation::Sobel, cfg, ctx, output);
    for (std::uint8_t px : output.data) {
        EXPECT_EQ(px, 0);
    }

    assert_opt_matches_baseline(med, engine::Operation::Sharpen, cfg, ctx, output);

    EXPECT_EQ(ctx.device_input_capacity_bytes(), peak_dev_in);
    EXPECT_EQ(ctx.device_output_capacity_bytes(), peak_dev_out);
    EXPECT_EQ(ctx.pinned_input_capacity_bytes(), peak_pin_in);
    EXPECT_EQ(ctx.pinned_output_capacity_bytes(), peak_pin_out);
    // Only d_weights / h_pinned_weights may allocate on first weighted call;
    // input/output buffers themselves did not reallocate on shrink.
    EXPECT_GE(ctx.device_alloc_count(), peak_dev_allocs);
    EXPECT_LE(ctx.device_alloc_count(), peak_dev_allocs + 1);
    EXPECT_LE(ctx.pinned_alloc_count(), peak_pin_allocs + 1);

    // Subsequent Sobel + BrightnessContrast reuse even weight buffers with zero new allocs.
    const std::size_t stable_dev_allocs = ctx.device_alloc_count();
    const std::size_t stable_pin_allocs = ctx.pinned_alloc_count();
    assert_opt_matches_baseline(small_1ch, engine::Operation::Sobel, cfg, ctx, output);
    assert_opt_matches_baseline(large, engine::Operation::Sharpen, cfg, ctx, output);
    assert_opt_matches_baseline(med, engine::Operation::GaussianBlur, cfg, ctx, output);
    EXPECT_EQ(ctx.device_alloc_count(), stable_dev_allocs);
    EXPECT_EQ(ctx.pinned_alloc_count(), stable_pin_allocs);
}

TEST(CudaOptMemoryTest, AlternatesAllOperationsAndMatchesFullHdBaseline) {
    if (!engine::is_backend_available(engine::Backend::CudaOptimized)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping parity test.";
    }

    engine::ExecutionContext ctx;
    const engine::ImageBuffer full_hd = make_pattern_bgr(1920, 1080);
    engine::ImageBuffer output;

    engine::FilterConfig cfg;
    cfg.brightness_beta = -10.0f;
    cfg.contrast_alpha = 1.25f;
    cfg.gaussian_kernel_size = 5;
    cfg.gaussian_sigma = 1.0f;
    cfg.sharpen_strength = 1.5f;

    for (engine::Operation op : {
             engine::Operation::Grayscale,
             engine::Operation::BrightnessContrast,
             engine::Operation::GaussianBlur,
             engine::Operation::Sharpen,
             engine::Operation::Sobel,
             engine::Operation::Grayscale,
         }) {
        assert_opt_matches_baseline(full_hd, op, cfg, ctx, output);
    }

    // Reset releases all resources cleanly and subsequent work re-initializes safely.
    ASSERT_TRUE(ctx.reset().ok());
    EXPECT_FALSE(ctx.is_initialized());
    EXPECT_EQ(ctx.device_input_capacity_bytes(), 0u);
    EXPECT_EQ(ctx.device_output_capacity_bytes(), 0u);
    EXPECT_EQ(ctx.device_weights_capacity_bytes(), 0u);
    EXPECT_EQ(ctx.pinned_input_capacity_bytes(), 0u);
    EXPECT_EQ(ctx.pinned_output_capacity_bytes(), 0u);

    assert_opt_matches_baseline(make_pattern_bgr(64, 48), engine::Operation::Sobel, cfg, ctx, output);
    EXPECT_TRUE(ctx.is_initialized());
}

TEST(CudaOptMemoryTest, RespectsBoundedPinnedLimitAndPageableFallbackAndSupportsIndependentThreadContexts) {
    if (!engine::is_backend_available(engine::Backend::CudaOptimized)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping pinned bound test.";
    }

    // Cap pinned staging to 1024 bytes so 64x64 BGR (12288 bytes) falls back cleanly
    // to pageable host memory while still reusing device buffers and CUDA stream.
    engine::ExecutionContextOptions bounded_opts;
    bounded_opts.max_pinned_bytes_per_buffer = 1024;
    bounded_opts.enable_pinned_memory = true;
    engine::ExecutionContext bounded_ctx(bounded_opts);

    const engine::ImageBuffer img = make_pattern_bgr(64, 64);
    engine::ImageBuffer output;
    engine::FilterConfig cfg;
    assert_opt_matches_baseline(img, engine::Operation::Sobel, cfg, bounded_ctx, output);
    EXPECT_FALSE(bounded_ctx.last_used_pinned_input());
    EXPECT_FALSE(bounded_ctx.last_used_pinned_output());
    EXPECT_EQ(bounded_ctx.pinned_input_capacity_bytes(), 0u);
    EXPECT_EQ(bounded_ctx.pinned_output_capacity_bytes(), 0u);
    EXPECT_GT(bounded_ctx.device_input_capacity_bytes(), 0u);

    // Moved-from ExecutionContext rejects calls cleanly instead of crashing.
    engine::ExecutionContext moved_target = std::move(bounded_ctx);
    EXPECT_EQ(engine::process_image(img,
                                    output,
                                    engine::Operation::Sobel,
                                    engine::Backend::CudaOptimized,
                                    cfg,
                                    bounded_ctx)
                  .code,
              engine::StatusCode::InvalidArgument);
    assert_opt_matches_baseline(img, engine::Operation::Grayscale, cfg, moved_target, output);

    // Separate ExecutionContext instances across threads run independently with zero shared state.
    engine::Status t1_status = engine::Status::Ok();
    engine::Status t2_status = engine::Status::Ok();
    engine::ImageBuffer out1;
    engine::ImageBuffer out2;
    engine::ImageBuffer expected_gray;
    engine::ImageBuffer expected_sobel;
    ASSERT_TRUE(engine::process_image(
                    img, expected_gray, engine::Operation::Grayscale, engine::Backend::CudaBaseline)
                    .ok());
    ASSERT_TRUE(engine::process_image(
                    img, expected_sobel, engine::Operation::Sobel, engine::Backend::CudaBaseline)
                    .ok());

    std::thread t1([&]() {
        engine::ExecutionContext c1;
        for (int i = 0; i < 5; ++i) {
            t1_status = engine::process_image(
                img, out1, engine::Operation::Grayscale, engine::Backend::CudaOptimized, cfg, c1);
            if (!t1_status.ok()) {
                return;
            }
        }
    });
    std::thread t2([&]() {
        engine::ExecutionContext c2;
        for (int i = 0; i < 5; ++i) {
            t2_status = engine::process_image(
                img, out2, engine::Operation::Sobel, engine::Backend::CudaOptimized, cfg, c2);
            if (!t2_status.ok()) {
                return;
            }
        }
    });
    t1.join();
    t2.join();

    ASSERT_TRUE(t1_status.ok()) << t1_status.message;
    ASSERT_TRUE(t2_status.ok()) << t2_status.message;
    EXPECT_EQ(out1.data, expected_gray.data);
    EXPECT_EQ(out2.data, expected_sobel.data);
}

void assert_two_pass_gaussian_parity(engine::Backend target_backend,
                                      const engine::ImageBuffer& input,
                                      const engine::FilterConfig& config,
                                      engine::ExecutionContext& ctx,
                                      engine::ImageBuffer& target_output,
                                      bool compare_against_sep) {
    if (!engine::is_backend_available(target_backend)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping two-pass test.";
    }

    engine::ImageBuffer cpu_output;
    engine::ImageBuffer base_output;
    engine::ImageBuffer opt_output;
    engine::ImageBuffer sep_output;
    ASSERT_TRUE(engine::process_image(
                    input, cpu_output, engine::Operation::GaussianBlur, engine::Backend::Cpu, config)
                    .ok());
    ASSERT_TRUE(engine::process_image(input,
                                      base_output,
                                      engine::Operation::GaussianBlur,
                                      engine::Backend::CudaBaseline,
                                      config)
                    .ok());
    ASSERT_TRUE(engine::process_image(input,
                                      opt_output,
                                      engine::Operation::GaussianBlur,
                                      engine::Backend::CudaOptimized,
                                      config,
                                      ctx)
                    .ok());
    if (compare_against_sep) {
        ASSERT_TRUE(engine::process_image(input,
                                          sep_output,
                                          engine::Operation::GaussianBlur,
                                          engine::Backend::CudaSeparable,
                                          config,
                                          ctx)
                        .ok());
    }

    engine::GpuTimings timings;
    ASSERT_TRUE(engine::process_image(input,
                                      target_output,
                                      engine::Operation::GaussianBlur,
                                      target_backend,
                                      config,
                                      ctx,
                                      &timings)
                    .ok());

    EXPECT_EQ(target_output.width, input.width);
    EXPECT_EQ(target_output.height, input.height);
    EXPECT_EQ(target_output.channels, input.channels);
    ASSERT_EQ(target_output.data.size(), cpu_output.data.size());

    EXPECT_GT(timings.h2d_ms, 0.0f);
    EXPECT_GT(timings.kernel_horizontal_ms, 0.0f);
    EXPECT_GT(timings.kernel_vertical_ms, 0.0f);
    EXPECT_NEAR(timings.kernel_ms,
                timings.kernel_horizontal_ms + timings.kernel_vertical_ms,
                1e-4f);
    EXPECT_GT(timings.d2h_ms, 0.0f);
    EXPECT_GT(timings.total_ms, 0.0f);

    for (std::size_t i = 0; i < target_output.data.size(); ++i) {
        const int diff_cpu = std::abs(static_cast<int>(target_output.data[i]) -
                                      static_cast<int>(cpu_output.data[i]));
        const int diff_base = std::abs(static_cast<int>(target_output.data[i]) -
                                       static_cast<int>(base_output.data[i]));
        const int diff_opt = std::abs(static_cast<int>(target_output.data[i]) -
                                      static_cast<int>(opt_output.data[i]));
        if (input.channels == 4 && (i % 4 == 3)) {
            ASSERT_EQ(target_output.data[i], input.data[i])
                << "Alpha channel modified at byte index " << i;
        } else {
            ASSERT_LE(diff_cpu, kMaxPixelDiff) << "CPU parity mismatch at byte " << i;
            ASSERT_LE(diff_base, kMaxPixelDiff) << "Baseline parity mismatch at byte " << i;
            ASSERT_LE(diff_opt, kMaxPixelDiff) << "cuda-opt parity mismatch at byte " << i;
            if (compare_against_sep) {
                const int diff_sep = std::abs(static_cast<int>(target_output.data[i]) -
                                              static_cast<int>(sep_output.data[i]));
                ASSERT_LE(diff_sep, kMaxPixelDiff) << "cuda-sep parity mismatch at byte " << i;
            }
        }
    }
}

void assert_separable_gaussian_parity(const engine::ImageBuffer& input,
                                      const engine::FilterConfig& config,
                                      engine::ExecutionContext& ctx,
                                      engine::ImageBuffer& sep_output) {
    assert_two_pass_gaussian_parity(
        engine::Backend::CudaSeparable, input, config, ctx, sep_output, false);
}

void assert_shared_gaussian_parity(const engine::ImageBuffer& input,
                                   const engine::FilterConfig& config,
                                   engine::ExecutionContext& ctx,
                                   engine::ImageBuffer& shared_output) {
    assert_two_pass_gaussian_parity(
        engine::Backend::CudaShared, input, config, ctx, shared_output, true);
}

TEST(CudaSeparableGaussianTest, MatchesCpuBaselineAndOptAcrossKernelSizesAndSigmas) {
    const engine::ImageBuffer bgr = make_pattern_bgr(65, 49);
    engine::ExecutionContext ctx;
    engine::ImageBuffer sep_output;

    for (int k : {3, 5, 7}) {
        for (float sigma : {0.5f, 1.0f, 2.0f}) {
            engine::FilterConfig cfg;
            cfg.gaussian_kernel_size = k;
            cfg.gaussian_sigma = sigma;
            assert_separable_gaussian_parity(bgr, cfg, ctx, sep_output);
        }
    }
}

TEST(CudaSeparableGaussianTest, HandlesAllChannelsSmallOddBoundaryAndConstantImages) {
    if (!engine::is_backend_available(engine::Backend::CudaSeparable)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping separable test.";
    }

    engine::ExecutionContext ctx;
    engine::ImageBuffer sep_output;
    engine::FilterConfig cfg7;
    cfg7.gaussian_kernel_size = 7;
    cfg7.gaussian_sigma = 1.4f;

    // 1x1, 2x2 (smaller than 7x7 kernel), 1x17, 19x1, odd 1-ch and 4-ch BGRA.
    engine::ImageBuffer single;
    ASSERT_TRUE(engine::ImageBuffer::create(1, 1, 3, single).ok());
    single.data = {42, 128, 215};
    assert_separable_gaussian_parity(single, cfg7, ctx, sep_output);
    EXPECT_EQ(sep_output.data, single.data);

    engine::ImageBuffer tiny_2x2;
    ASSERT_TRUE(engine::make_deterministic_image(2, 2, 3, tiny_2x2).ok());
    assert_separable_gaussian_parity(tiny_2x2, cfg7, ctx, sep_output);

    engine::ImageBuffer strip_h;
    ASSERT_TRUE(engine::make_deterministic_image(19, 1, 3, strip_h).ok());
    assert_separable_gaussian_parity(strip_h, cfg7, ctx, sep_output);

    engine::ImageBuffer strip_v;
    ASSERT_TRUE(engine::make_deterministic_image(1, 17, 3, strip_v).ok());
    assert_separable_gaussian_parity(strip_v, cfg7, ctx, sep_output);

    engine::ImageBuffer gray_1ch;
    ASSERT_TRUE(engine::make_deterministic_image(37, 29, 1, gray_1ch).ok());
    assert_separable_gaussian_parity(gray_1ch, cfg7, ctx, sep_output);

    engine::ImageBuffer bgra_4ch;
    ASSERT_TRUE(engine::make_deterministic_image(41, 31, 4, bgra_4ch).ok());
    assert_separable_gaussian_parity(bgra_4ch, cfg7, ctx, sep_output);

    // Constant BGR image must remain bit-for-bit constant.
    engine::ImageBuffer solid;
    ASSERT_TRUE(engine::ImageBuffer::create(17, 13, 3, solid).ok());
    for (std::size_t i = 0; i < solid.pixel_count(); ++i) {
        solid.data[i * 3] = 33;
        solid.data[i * 3 + 1] = 144;
        solid.data[i * 3 + 2] = 222;
    }
    assert_separable_gaussian_parity(solid, cfg7, ctx, sep_output);
    EXPECT_EQ(sep_output.data, solid.data);

    // Boundary step edge image (sharp border pixels).
    engine::ImageBuffer border;
    ASSERT_TRUE(engine::ImageBuffer::create(11, 9, 1, border).ok());
    for (int y = 0; y < 9; ++y) {
        for (int x = 0; x < 11; ++x) {
            border.data[static_cast<std::size_t>(y * 11 + x)] =
                (x == 0 || x == 10 || y == 0 || y == 8) ? 240 : 20;
        }
    }
    assert_separable_gaussian_parity(border, cfg7, ctx, sep_output);
}

TEST(CudaSeparableGaussianTest, ReusesIntermediateBufferOnRepeatedAndVariedSizesAndMatchesFullHd) {
    if (!engine::is_backend_available(engine::Backend::CudaSeparable)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping separable test.";
    }

    engine::ExecutionContext ctx;
    engine::ImageBuffer sep_output;
    engine::FilterConfig cfg5;
    cfg5.gaussian_kernel_size = 5;
    cfg5.gaussian_sigma = 1.0f;

    const engine::ImageBuffer full_hd = make_pattern_bgr(1920, 1080);
    assert_separable_gaussian_parity(full_hd, cfg5, ctx, sep_output);

    const std::size_t expected_inter_bytes = 1920ULL * 1080ULL * 3ULL * sizeof(float);
    EXPECT_EQ(ctx.device_intermediate_capacity_bytes(), expected_inter_bytes);

    const std::size_t allocs_after_fullhd = ctx.device_alloc_count();
    const std::size_t pin_allocs_after_fullhd = ctx.pinned_alloc_count();

    // Repeated call + smaller 4-ch BGRA image must reuse intermediate buffer with zero new allocs.
    ASSERT_TRUE(engine::process_image(
                    full_hd, sep_output, engine::Operation::GaussianBlur, engine::Backend::CudaSeparable, cfg5, ctx)
                    .ok());
    engine::ImageBuffer small_bgra;
    ASSERT_TRUE(engine::make_deterministic_image(64, 48, 4, small_bgra).ok());
    ASSERT_TRUE(engine::process_image(
                    small_bgra, sep_output, engine::Operation::GaussianBlur, engine::Backend::CudaSeparable, cfg5, ctx)
                    .ok());

    EXPECT_EQ(ctx.device_intermediate_capacity_bytes(), expected_inter_bytes);
    EXPECT_EQ(ctx.device_alloc_count(), allocs_after_fullhd);
    EXPECT_EQ(ctx.pinned_alloc_count(), pin_allocs_after_fullhd);

    // Deterministic reset releases the intermediate buffer back to 0.
    ASSERT_TRUE(ctx.reset().ok());
    EXPECT_EQ(ctx.device_intermediate_capacity_bytes(), 0u);
    EXPECT_FALSE(ctx.is_initialized());

    // Invalid params reject cleanly.
    engine::FilterConfig bad_k;
    bad_k.gaussian_kernel_size = 9;
    EXPECT_EQ(engine::process_image(
                  small_bgra, sep_output, engine::Operation::GaussianBlur, engine::Backend::CudaSeparable, bad_k, ctx)
                  .code,
              engine::StatusCode::InvalidArgument);
}

TEST(CudaSharedGaussianTest, MatchesAllBackendsAcrossKernelsSigmasAndTileConfigs) {
    if (!engine::is_backend_available(engine::Backend::CudaShared)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping shared test.";
    }

    const engine::ImageBuffer bgr = make_pattern_bgr(65, 49);
    engine::ExecutionContext ctx;
    engine::ImageBuffer shared_output;

    for (const auto tile : {engine::GaussianTileConfig::Auto,
                            engine::GaussianTileConfig::Tile16x16,
                            engine::GaussianTileConfig::Tile32x8,
                            engine::GaussianTileConfig::Tile32x16}) {
        for (int k : {3, 5, 7}) {
            for (float sigma : {0.5f, 1.0f, 2.0f}) {
                engine::FilterConfig cfg;
                cfg.gaussian_kernel_size = k;
                cfg.gaussian_sigma = sigma;
                cfg.gaussian_tile = tile;
                assert_shared_gaussian_parity(bgr, cfg, ctx, shared_output);
            }
        }
    }
}

TEST(CudaSharedGaussianTest, HandlesAllChannelsTinyOddPartialTilesConstantAndBorderImages) {
    if (!engine::is_backend_available(engine::Backend::CudaShared)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping shared test.";
    }

    engine::ExecutionContext ctx;
    engine::ImageBuffer shared_output;

    for (const auto tile : {engine::GaussianTileConfig::Auto,
                            engine::GaussianTileConfig::Tile16x16,
                            engine::GaussianTileConfig::Tile32x8,
                            engine::GaussianTileConfig::Tile32x16}) {
        engine::FilterConfig cfg7;
        cfg7.gaussian_kernel_size = 7;
        cfg7.gaussian_sigma = 1.4f;
        cfg7.gaussian_tile = tile;

        engine::ImageBuffer single;
        ASSERT_TRUE(engine::ImageBuffer::create(1, 1, 3, single).ok());
        single.data = {42, 128, 215};
        assert_shared_gaussian_parity(single, cfg7, ctx, shared_output);
        EXPECT_EQ(shared_output.data, single.data);

        for (const auto& [w, h] : std::vector<std::pair<int, int>>{
                 {2, 2}, {19, 1}, {1, 17}, {17, 17}, {33, 17}, {47, 35}}) {
            for (int ch : {1, 3, 4}) {
                engine::ImageBuffer img;
                ASSERT_TRUE(engine::make_deterministic_image(w, h, ch, img).ok());
                assert_shared_gaussian_parity(img, cfg7, ctx, shared_output);
            }
        }

        engine::ImageBuffer solid;
        ASSERT_TRUE(engine::ImageBuffer::create(37, 29, 3, solid).ok());
        for (std::size_t i = 0; i < solid.pixel_count(); ++i) {
            solid.data[i * 3] = 33;
            solid.data[i * 3 + 1] = 144;
            solid.data[i * 3 + 2] = 222;
        }
        assert_shared_gaussian_parity(solid, cfg7, ctx, shared_output);
        EXPECT_EQ(shared_output.data, solid.data);

        engine::ImageBuffer border;
        ASSERT_TRUE(engine::ImageBuffer::create(19, 15, 1, border).ok());
        for (int y = 0; y < 15; ++y) {
            for (int x = 0; x < 19; ++x) {
                border.data[static_cast<std::size_t>(y * 19 + x)] =
                    (x == 0 || x == 18 || y == 0 || y == 14) ? 240 : 20;
            }
        }
        assert_shared_gaussian_parity(border, cfg7, ctx, shared_output);
    }
}

TEST(CudaSharedGaussianTest, ReusesIntermediateBufferAndMatchesFullHdAcrossTiles) {
    if (!engine::is_backend_available(engine::Backend::CudaShared)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping shared test.";
    }

    engine::ExecutionContext ctx;
    engine::ImageBuffer shared_output;
    const engine::ImageBuffer full_hd = make_pattern_bgr(1920, 1080);

    for (const auto tile : {engine::GaussianTileConfig::Auto,
                            engine::GaussianTileConfig::Tile16x16,
                            engine::GaussianTileConfig::Tile32x8,
                            engine::GaussianTileConfig::Tile32x16}) {
        engine::FilterConfig cfg5;
        cfg5.gaussian_kernel_size = 5;
        cfg5.gaussian_sigma = 1.0f;
        cfg5.gaussian_tile = tile;
        assert_shared_gaussian_parity(full_hd, cfg5, ctx, shared_output);
    }

    const std::size_t expected_inter_bytes = 1920ULL * 1080ULL * 3ULL * sizeof(float);
    EXPECT_EQ(ctx.device_intermediate_capacity_bytes(), expected_inter_bytes);

    const std::size_t allocs_after_fullhd = ctx.device_alloc_count();
    const std::size_t pin_allocs_after_fullhd = ctx.pinned_alloc_count();

    engine::FilterConfig cfg5;
    cfg5.gaussian_kernel_size = 5;
    cfg5.gaussian_sigma = 1.0f;
    ASSERT_TRUE(engine::process_image(
                    full_hd, shared_output, engine::Operation::GaussianBlur, engine::Backend::CudaShared, cfg5, ctx)
                    .ok());

    engine::ImageBuffer small_bgra;
    ASSERT_TRUE(engine::make_deterministic_image(64, 48, 4, small_bgra).ok());
    ASSERT_TRUE(engine::process_image(
                    small_bgra, shared_output, engine::Operation::GaussianBlur, engine::Backend::CudaShared, cfg5, ctx)
                    .ok());

    EXPECT_EQ(ctx.device_intermediate_capacity_bytes(), expected_inter_bytes);
    EXPECT_EQ(ctx.device_alloc_count(), allocs_after_fullhd);
    EXPECT_EQ(ctx.pinned_alloc_count(), pin_allocs_after_fullhd);

    ASSERT_TRUE(ctx.reset().ok());
    EXPECT_EQ(ctx.device_intermediate_capacity_bytes(), 0u);
    EXPECT_FALSE(ctx.is_initialized());

    engine::FilterConfig bad_k;
    bad_k.gaussian_kernel_size = 9;
    EXPECT_EQ(engine::process_image(
                  small_bgra, shared_output, engine::Operation::GaussianBlur, engine::Backend::CudaShared, bad_k, ctx)
                  .code,
              engine::StatusCode::InvalidArgument);
}

void assert_shared_sobel_parity(const engine::ImageBuffer& input,
                                engine::TileConfig tile,
                                engine::ExecutionContext& ctx,
                                engine::ImageBuffer& shared_output) {
    if (!engine::is_backend_available(engine::Backend::CudaSobelShared)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping shared Sobel test.";
    }

    engine::FilterConfig cfg;
    cfg.sobel_tile = tile;

    engine::ImageBuffer cpu_output;
    engine::ImageBuffer base_output;
    engine::ImageBuffer opt_output;
    ASSERT_TRUE(engine::process_image(
                    input, cpu_output, engine::Operation::Sobel, engine::Backend::Cpu, cfg)
                    .ok());
    ASSERT_TRUE(engine::process_image(
                    input, base_output, engine::Operation::Sobel, engine::Backend::CudaBaseline, cfg)
                    .ok());
    ASSERT_TRUE(engine::process_image(
                    input, opt_output, engine::Operation::Sobel, engine::Backend::CudaOptimized, cfg, ctx)
                    .ok());

    engine::GpuTimings timings;
    ASSERT_TRUE(engine::process_image(input,
                                      shared_output,
                                      engine::Operation::Sobel,
                                      engine::Backend::CudaSobelShared,
                                      cfg,
                                      ctx,
                                      &timings)
                    .ok());

    EXPECT_EQ(shared_output.width, input.width);
    EXPECT_EQ(shared_output.height, input.height);
    EXPECT_EQ(shared_output.channels, 1);
    ASSERT_EQ(shared_output.data.size(), cpu_output.data.size());

    EXPECT_GT(timings.h2d_ms, 0.0f);
    EXPECT_GT(timings.kernel_ms, 0.0f);
    EXPECT_GT(timings.d2h_ms, 0.0f);
    EXPECT_GT(timings.total_ms, 0.0f);

    for (std::size_t i = 0; i < shared_output.data.size(); ++i) {
        const int diff_cpu = std::abs(static_cast<int>(shared_output.data[i]) -
                                      static_cast<int>(cpu_output.data[i]));
        const int diff_base = std::abs(static_cast<int>(shared_output.data[i]) -
                                       static_cast<int>(base_output.data[i]));
        const int diff_opt = std::abs(static_cast<int>(shared_output.data[i]) -
                                      static_cast<int>(opt_output.data[i]));
        ASSERT_LE(diff_cpu, kMaxPixelDiff) << "CPU Sobel parity mismatch at pixel " << i;
        ASSERT_LE(diff_base, kMaxPixelDiff) << "Baseline Sobel parity mismatch at pixel " << i;
        ASSERT_LE(diff_opt, kMaxPixelDiff) << "cuda-opt Sobel parity mismatch at pixel " << i;
    }
}

TEST(CudaSobelSharedTest, MatchesCpuBaselineAndOptAcrossChannelsOddTinyAndPartialTiles) {
    if (!engine::is_backend_available(engine::Backend::CudaSobelShared)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping shared Sobel test.";
    }

    engine::ExecutionContext ctx;
    engine::ImageBuffer output;

    for (const auto tile : {engine::TileConfig::Auto,
                            engine::TileConfig::Tile16x16,
                            engine::TileConfig::Tile32x8,
                            engine::TileConfig::Tile32x16}) {
        engine::ImageBuffer single;
        ASSERT_TRUE(engine::ImageBuffer::create(1, 1, 3, single).ok());
        single.data = {40, 120, 210};
        assert_shared_sobel_parity(single, tile, ctx, output);
        EXPECT_EQ(output.data[0], 0u);

        for (const auto& [w, h] : std::vector<std::pair<int, int>>{
                 {2, 2}, {19, 1}, {1, 17}, {17, 17}, {33, 17}, {47, 35}, {65, 49}, {67, 53}}) {
            for (int ch : {1, 3, 4}) {
                engine::ImageBuffer img;
                ASSERT_TRUE(engine::make_deterministic_image(w, h, ch, img).ok());
                assert_shared_sobel_parity(img, tile, ctx, output);
            }
        }
    }
}

TEST(CudaSobelSharedTest, HandlesEdgesBoundariesConstantAndContrastPatternsAcrossTiles) {
    if (!engine::is_backend_available(engine::Backend::CudaSobelShared)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping shared Sobel test.";
    }

    engine::ExecutionContext ctx;
    engine::ImageBuffer output;

    // 1. Constant BGR (all zeros expected)
    engine::ImageBuffer constant;
    ASSERT_TRUE(engine::ImageBuffer::create(37, 29, 3, constant).ok());
    for (std::size_t i = 0; i < constant.pixel_count(); ++i) {
        constant.data[i * 3] = 45;
        constant.data[i * 3 + 1] = 135;
        constant.data[i * 3 + 2] = 210;
    }

    // 2. Horizontal edge (top half dark, bottom half bright)
    engine::ImageBuffer horiz_edge;
    ASSERT_TRUE(engine::ImageBuffer::create(39, 25, 1, horiz_edge).ok());
    for (int y = 0; y < 25; ++y) {
        for (int x = 0; x < 39; ++x) {
            horiz_edge.data[static_cast<std::size_t>(y * 39 + x)] = (y < 12) ? 20 : 220;
        }
    }

    // 3. Vertical edge (left half dark, right half bright)
    engine::ImageBuffer vert_edge;
    ASSERT_TRUE(engine::ImageBuffer::create(39, 25, 3, vert_edge).ok());
    for (int y = 0; y < 25; ++y) {
        for (int x = 0; x < 39; ++x) {
            const std::uint8_t v = (x < 19) ? 15 : 235;
            const std::size_t idx = static_cast<std::size_t>(y * 39 + x) * 3U;
            vert_edge.data[idx] = v;
            vert_edge.data[idx + 1] = v;
            vert_edge.data[idx + 2] = v;
        }
    }

    // 4. Diagonal edge + boundary frame + high-contrast checkerboard
    engine::ImageBuffer diag_edge;
    ASSERT_TRUE(engine::ImageBuffer::create(41, 31, 4, diag_edge).ok());
    engine::ImageBuffer checkerboard;
    ASSERT_TRUE(engine::ImageBuffer::create(35, 27, 3, checkerboard).ok());
    for (int y = 0; y < 31; ++y) {
        for (int x = 0; x < 41; ++x) {
            const bool border = (x == 0 || x == 40 || y == 0 || y == 30);
            const std::uint8_t v = border ? 250 : ((x > y) ? 200 : 30);
            const std::size_t idx = static_cast<std::size_t>(y * 41 + x) * 4U;
            diag_edge.data[idx] = v;
            diag_edge.data[idx + 1] = v / 2;
            diag_edge.data[idx + 2] = 255 - v;
            diag_edge.data[idx + 3] = static_cast<std::uint8_t>((x * 13 + y * 7) % 256);
        }
    }
    for (int y = 0; y < 27; ++y) {
        for (int x = 0; x < 35; ++x) {
            const std::uint8_t v = ((x + y) % 2 == 0) ? 0 : 255;
            const std::size_t idx = static_cast<std::size_t>(y * 35 + x) * 3U;
            checkerboard.data[idx] = v;
            checkerboard.data[idx + 1] = v;
            checkerboard.data[idx + 2] = v;
        }
    }

    for (const auto tile : {engine::TileConfig::Auto,
                            engine::TileConfig::Tile16x16,
                            engine::TileConfig::Tile32x8,
                            engine::TileConfig::Tile32x16}) {
        assert_shared_sobel_parity(constant, tile, ctx, output);
        EXPECT_TRUE(std::all_of(output.data.begin(), output.data.end(), [](std::uint8_t p) {
            return p == 0u;
        }));
        assert_shared_sobel_parity(horiz_edge, tile, ctx, output);
        assert_shared_sobel_parity(vert_edge, tile, ctx, output);
        assert_shared_sobel_parity(diag_edge, tile, ctx, output);
        assert_shared_sobel_parity(checkerboard, tile, ctx, output);
    }
}

TEST(CudaSobelSharedTest, ReusesBuffersAndMatchesFullHdAcrossTiles) {
    if (!engine::is_backend_available(engine::Backend::CudaSobelShared)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping shared Sobel test.";
    }

    engine::ExecutionContext ctx;
    engine::ImageBuffer output;
    const engine::ImageBuffer full_hd = make_pattern_bgr(1920, 1080);

    for (const auto tile : {engine::TileConfig::Auto,
                            engine::TileConfig::Tile16x16,
                            engine::TileConfig::Tile32x8,
                            engine::TileConfig::Tile32x16}) {
        assert_shared_sobel_parity(full_hd, tile, ctx, output);
    }

    EXPECT_EQ(ctx.device_intermediate_capacity_bytes(), 0u);
    const std::size_t allocs_after_fullhd = ctx.device_alloc_count();
    const std::size_t pin_allocs_after_fullhd = ctx.pinned_alloc_count();

    engine::FilterConfig cfg;
    ASSERT_TRUE(engine::process_image(
                    full_hd, output, engine::Operation::Sobel, engine::Backend::CudaSobelShared, cfg, ctx)
                    .ok());

    engine::ImageBuffer small_bgra;
    ASSERT_TRUE(engine::make_deterministic_image(64, 48, 4, small_bgra).ok());
    ASSERT_TRUE(engine::process_image(
                    small_bgra, output, engine::Operation::Sobel, engine::Backend::CudaSobelShared, cfg, ctx)
                    .ok());

    EXPECT_EQ(ctx.device_alloc_count(), allocs_after_fullhd);
    EXPECT_EQ(ctx.pinned_alloc_count(), pin_allocs_after_fullhd);

    ASSERT_TRUE(ctx.reset().ok());
    EXPECT_FALSE(ctx.is_initialized());

    engine::ImageBuffer empty;
    EXPECT_EQ(engine::process_image(
                  empty, output, engine::Operation::Sobel, engine::Backend::CudaSobelShared, cfg, ctx)
                  .code,
              engine::StatusCode::InvalidArgument);
}

void assert_sharp_opt_parity(const engine::ImageBuffer& input,
                             const engine::FilterConfig& config,
                             engine::ExecutionContext& ctx,
                             engine::ImageBuffer& sharp_output) {
    if (!engine::is_backend_available(engine::Backend::CudaSharpOpt)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping cuda-sharp-opt test.";
    }

    engine::ImageBuffer cpu_output;
    engine::ImageBuffer base_output;
    engine::ImageBuffer opt_output;
    ASSERT_TRUE(engine::process_image(
                    input, cpu_output, engine::Operation::Sharpen, engine::Backend::Cpu, config)
                    .ok());
    ASSERT_TRUE(engine::process_image(
                    input, base_output, engine::Operation::Sharpen, engine::Backend::CudaBaseline, config)
                    .ok());
    ASSERT_TRUE(engine::process_image(
                    input, opt_output, engine::Operation::Sharpen, engine::Backend::CudaOptimized, config, ctx)
                    .ok());

    engine::GpuTimings timings;
    ASSERT_TRUE(engine::process_image(input,
                                      sharp_output,
                                      engine::Operation::Sharpen,
                                      engine::Backend::CudaSharpOpt,
                                      config,
                                      ctx,
                                      &timings)
                    .ok());

    EXPECT_EQ(sharp_output.width, input.width);
    EXPECT_EQ(sharp_output.height, input.height);
    EXPECT_EQ(sharp_output.channels, input.channels);
    ASSERT_EQ(sharp_output.data.size(), cpu_output.data.size());

    EXPECT_GT(timings.h2d_ms, 0.0f);
    EXPECT_GT(timings.kernel_horizontal_ms, 0.0f);
    EXPECT_GT(timings.kernel_vertical_ms, 0.0f);
    EXPECT_NEAR(timings.kernel_ms,
                timings.kernel_horizontal_ms + timings.kernel_vertical_ms,
                1e-4f);
    EXPECT_GT(timings.d2h_ms, 0.0f);
    EXPECT_GT(timings.total_ms, 0.0f);

    for (std::size_t i = 0; i < sharp_output.data.size(); ++i) {
        const int diff_cpu = std::abs(static_cast<int>(sharp_output.data[i]) -
                                      static_cast<int>(cpu_output.data[i]));
        const int diff_base = std::abs(static_cast<int>(sharp_output.data[i]) -
                                       static_cast<int>(base_output.data[i]));
        const int diff_opt = std::abs(static_cast<int>(sharp_output.data[i]) -
                                      static_cast<int>(opt_output.data[i]));
        if (input.channels == 4 && (i % 4 == 3)) {
            ASSERT_EQ(sharp_output.data[i], input.data[i])
                << "Alpha channel modified at byte index " << i;
        } else {
            ASSERT_LE(diff_cpu, kMaxPixelDiff) << "CPU sharpen parity mismatch at byte " << i;
            ASSERT_LE(diff_base, kMaxPixelDiff) << "Baseline sharpen parity mismatch at byte " << i;
            ASSERT_LE(diff_opt, kMaxPixelDiff) << "cuda-opt sharpen parity mismatch at byte " << i;
        }
    }
}

TEST(CudaSharpOptTest, MatchesCpuBaselineAndOptAcrossKernelsSigmasAmountsAndTiles) {
    if (!engine::is_backend_available(engine::Backend::CudaSharpOpt)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping cuda-sharp-opt test.";
    }

    const engine::ImageBuffer bgr = make_pattern_bgr(65, 49);
    engine::ExecutionContext ctx;
    engine::ImageBuffer sharp_output;

    for (const auto tile : {engine::TileConfig::Auto,
                            engine::TileConfig::Tile16x16,
                            engine::TileConfig::Tile32x8,
                            engine::TileConfig::Tile32x16}) {
        for (int k : {3, 5, 7}) {
            for (float sigma : {0.6f, 1.0f, 1.8f}) {
                for (float amount : {0.0f, 1.0f, 1.75f}) {
                    engine::FilterConfig cfg;
                    cfg.gaussian_kernel_size = k;
                    cfg.gaussian_sigma = sigma;
                    cfg.sharpen_strength = amount;
                    cfg.sharpen_tile = tile;
                    assert_sharp_opt_parity(bgr, cfg, ctx, sharp_output);
                    if (amount == 0.0f) {
                        EXPECT_EQ(sharp_output.data, bgr.data);
                    }
                }
            }
        }
    }
}

TEST(CudaSharpOptTest, HandlesAllChannelsTinyOddPartialTilesConstantAndBorderImages) {
    if (!engine::is_backend_available(engine::Backend::CudaSharpOpt)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping cuda-sharp-opt test.";
    }

    engine::ExecutionContext ctx;
    engine::ImageBuffer sharp_output;

    for (const auto tile : {engine::TileConfig::Auto,
                            engine::TileConfig::Tile16x16,
                            engine::TileConfig::Tile32x8,
                            engine::TileConfig::Tile32x16}) {
        engine::FilterConfig cfg7;
        cfg7.gaussian_kernel_size = 7;
        cfg7.gaussian_sigma = 1.4f;
        cfg7.sharpen_strength = 1.5f;
        cfg7.sharpen_tile = tile;

        engine::ImageBuffer single;
        ASSERT_TRUE(engine::ImageBuffer::create(1, 1, 3, single).ok());
        single.data = {40, 120, 210};
        assert_sharp_opt_parity(single, cfg7, ctx, sharp_output);
        EXPECT_EQ(sharp_output.data, single.data);

        for (const auto& [w, h] : std::vector<std::pair<int, int>>{
                 {2, 2}, {19, 1}, {1, 17}, {17, 17}, {33, 17}, {47, 35}, {67, 53}}) {
            for (int ch : {1, 3, 4}) {
                engine::ImageBuffer img;
                ASSERT_TRUE(engine::make_deterministic_image(w, h, ch, img).ok());
                assert_sharp_opt_parity(img, cfg7, ctx, sharp_output);
            }
        }

        engine::ImageBuffer solid;
        ASSERT_TRUE(engine::ImageBuffer::create(37, 29, 3, solid).ok());
        for (std::size_t i = 0; i < solid.pixel_count(); ++i) {
            solid.data[i * 3] = 45;
            solid.data[i * 3 + 1] = 135;
            solid.data[i * 3 + 2] = 210;
        }
        assert_sharp_opt_parity(solid, cfg7, ctx, sharp_output);
        EXPECT_EQ(sharp_output.data, solid.data);

        engine::ImageBuffer border;
        ASSERT_TRUE(engine::ImageBuffer::create(19, 15, 1, border).ok());
        for (int y = 0; y < 15; ++y) {
            for (int x = 0; x < 19; ++x) {
                border.data[static_cast<std::size_t>(y * 19 + x)] =
                    (x == 0 || x == 18 || y == 0 || y == 14) ? 240 : 20;
            }
        }
        assert_sharp_opt_parity(border, cfg7, ctx, sharp_output);

        engine::ImageBuffer checkerboard;
        ASSERT_TRUE(engine::ImageBuffer::create(35, 27, 3, checkerboard).ok());
        for (int y = 0; y < 27; ++y) {
            for (int x = 0; x < 35; ++x) {
                const std::uint8_t v = ((x + y) % 2 == 0) ? 0 : 255;
                const std::size_t idx = static_cast<std::size_t>(y * 35 + x) * 3U;
                checkerboard.data[idx] = v;
                checkerboard.data[idx + 1] = v;
                checkerboard.data[idx + 2] = v;
            }
        }
        assert_sharp_opt_parity(checkerboard, cfg7, ctx, sharp_output);
    }
}

TEST(CudaSharpOptTest, ReusesBuffersAndMatchesFullHdAcrossTiles) {
    if (!engine::is_backend_available(engine::Backend::CudaSharpOpt)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping cuda-sharp-opt test.";
    }

    engine::ExecutionContext ctx;
    engine::ImageBuffer sharp_output;
    const engine::ImageBuffer full_hd = make_pattern_bgr(1920, 1080);

    for (const auto tile : {engine::TileConfig::Auto,
                            engine::TileConfig::Tile16x16,
                            engine::TileConfig::Tile32x8,
                            engine::TileConfig::Tile32x16}) {
        engine::FilterConfig cfg5;
        cfg5.gaussian_kernel_size = 5;
        cfg5.gaussian_sigma = 1.0f;
        cfg5.sharpen_strength = 1.25f;
        cfg5.sharpen_tile = tile;
        assert_sharp_opt_parity(full_hd, cfg5, ctx, sharp_output);
    }

    const std::size_t expected_inter_bytes = 1920ULL * 1080ULL * 3ULL * sizeof(float);
    EXPECT_EQ(ctx.device_intermediate_capacity_bytes(), expected_inter_bytes);

    const std::size_t allocs_after_fullhd = ctx.device_alloc_count();
    const std::size_t pin_allocs_after_fullhd = ctx.pinned_alloc_count();

    engine::FilterConfig cfg5;
    cfg5.gaussian_kernel_size = 5;
    cfg5.gaussian_sigma = 1.0f;
    cfg5.sharpen_strength = 1.25f;
    ASSERT_TRUE(engine::process_image(
                    full_hd, sharp_output, engine::Operation::Sharpen, engine::Backend::CudaSharpOpt, cfg5, ctx)
                    .ok());

    engine::ImageBuffer small_bgra;
    ASSERT_TRUE(engine::make_deterministic_image(64, 48, 4, small_bgra).ok());
    ASSERT_TRUE(engine::process_image(
                    small_bgra, sharp_output, engine::Operation::Sharpen, engine::Backend::CudaSharpOpt, cfg5, ctx)
                    .ok());

    EXPECT_EQ(ctx.device_intermediate_capacity_bytes(), expected_inter_bytes);
    EXPECT_EQ(ctx.device_alloc_count(), allocs_after_fullhd);
    EXPECT_EQ(ctx.pinned_alloc_count(), pin_allocs_after_fullhd);

    ASSERT_TRUE(ctx.reset().ok());
    EXPECT_EQ(ctx.device_intermediate_capacity_bytes(), 0u);
    EXPECT_FALSE(ctx.is_initialized());

    engine::FilterConfig bad_amount;
    bad_amount.sharpen_strength = -0.25f;
    EXPECT_EQ(engine::process_image(
                  small_bgra, sharp_output, engine::Operation::Sharpen, engine::Backend::CudaSharpOpt, bad_amount, ctx)
                  .code,
              engine::StatusCode::InvalidArgument);

    engine::FilterConfig bad_k;
    bad_k.gaussian_kernel_size = 9;
    EXPECT_EQ(engine::process_image(
                  small_bgra, sharp_output, engine::Operation::Sharpen, engine::Backend::CudaSharpOpt, bad_k, ctx)
                  .code,
              engine::StatusCode::InvalidArgument);

    engine::ImageBuffer empty;
    EXPECT_EQ(engine::process_image(
                  empty, sharp_output, engine::Operation::Sharpen, engine::Backend::CudaSharpOpt, cfg5, ctx)
                  .code,
              engine::StatusCode::InvalidArgument);
}

TEST(CudaPipelineTest, MatchesSequentialCpuAndCudaAcrossConfigsAndDimensions) {
    if (!engine::is_backend_available(engine::Backend::CudaPipeline)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping cuda-pipeline test.";
    }

    // Verify intermediate BT.601 quantization is preserved inside the fused kernel:
    // BGR=(100, 200, 62) -> gray=147 -> (147 - 128)*5 + 128 = 223 (vs 225 if unrounded).
    engine::ImageBuffer quant_in;
    ASSERT_TRUE(engine::ImageBuffer::create(1, 1, 3, quant_in).ok());
    quant_in.data = {100, 200, 62};
    engine::FilterConfig quant_cfg;
    quant_cfg.contrast_alpha = 5.0f;
    quant_cfg.brightness_beta = 0.0f;

    engine::ExecutionContext ctx;
    engine::ImageBuffer quant_out;
    ASSERT_TRUE(engine::process_image(quant_in,
                                      quant_out,
                                      engine::Operation::GrayscaleBrightnessContrast,
                                      engine::Backend::CudaPipeline,
                                      quant_cfg,
                                      ctx)
                    .ok());
    ASSERT_EQ(quant_out.channels, 1);
    EXPECT_EQ(quant_out.data[0], 223);

    auto make_pipeline_cfg = [](float alpha, float beta) {
        engine::FilterConfig c;
        c.gaussian_kernel_size = 5;
        c.gaussian_sigma = 1.0f;
        c.contrast_alpha = alpha;
        c.brightness_beta = beta;
        return c;
    };
    const std::vector<engine::FilterConfig> configs = {
        make_pipeline_cfg(1.0f, 0.0f),
        make_pipeline_cfg(0.5f, -35.0f),
        make_pipeline_cfg(1.5f, 25.0f),
        make_pipeline_cfg(0.0f, 300.0f),
        make_pipeline_cfg(0.0f, -300.0f),
    };

    struct Dim {
        int w;
        int h;
    };
    const std::vector<Dim> dims = {
        {1, 1},
        {2, 1},
        {3, 1},
        {4, 1},
        {5, 1},
        {7, 1},
        {5, 3},
        {65, 63},
        {640, 480},
    };

    for (const auto& dim : dims) {
        const engine::ImageBuffer input = make_pattern_bgr(dim.w, dim.h);
        for (const auto& cfg : configs) {
            engine::ImageBuffer cpu_seq_mid;
            engine::ImageBuffer cpu_seq_out;
            ASSERT_TRUE(
                engine::process_image(input, cpu_seq_mid, engine::Operation::Grayscale, engine::Backend::Cpu)
                    .ok());
            ASSERT_TRUE(engine::process_image(
                            cpu_seq_mid, cpu_seq_out, engine::Operation::BrightnessContrast, engine::Backend::Cpu, cfg)
                            .ok());

            engine::ImageBuffer opt_seq_out;
            ASSERT_TRUE(engine::process_image(input,
                                              opt_seq_out,
                                              engine::Operation::GrayscaleBrightnessContrast,
                                              engine::Backend::CudaOptimized,
                                              cfg,
                                              ctx)
                            .ok());

            engine::ImageBuffer base_seq_out;
            ASSERT_TRUE(engine::process_image(input,
                                              base_seq_out,
                                              engine::Operation::GrayscaleBrightnessContrast,
                                              engine::Backend::CudaBaseline,
                                              cfg)
                            .ok());

            engine::ImageBuffer pipeline_out;
            engine::GpuTimings timings;
            ASSERT_TRUE(engine::process_image(input,
                                              pipeline_out,
                                              engine::Operation::GrayscaleBrightnessContrast,
                                              engine::Backend::CudaPipeline,
                                              cfg,
                                              ctx,
                                              &timings)
                            .ok());

            EXPECT_EQ(pipeline_out.width, cpu_seq_out.width);
            EXPECT_EQ(pipeline_out.height, cpu_seq_out.height);
            EXPECT_EQ(pipeline_out.channels, cpu_seq_out.channels);
            EXPECT_EQ(pipeline_out.data, opt_seq_out.data);
            EXPECT_EQ(pipeline_out.data, base_seq_out.data);

            const int max_cpu_tol =
                std::max(kMaxPixelDiff, static_cast<int>(std::ceil(cfg.contrast_alpha)));
            ASSERT_EQ(pipeline_out.data.size(), cpu_seq_out.data.size());
            for (std::size_t i = 0; i < cpu_seq_out.data.size(); ++i) {
                const int diff = std::abs(static_cast<int>(cpu_seq_out.data[i]) -
                                          static_cast<int>(pipeline_out.data[i]));
                ASSERT_LE(diff, max_cpu_tol)
                    << "Mismatch at index " << i << " for " << dim.w << "x" << dim.h
                    << " contrast=" << cfg.contrast_alpha << " brightness=" << cfg.brightness_beta;
            }
        }
    }
}

TEST(CudaPipelineTest, SupportsBgraAndGrayscalePreservingAlphaAndEdgeDims) {
    if (!engine::is_backend_available(engine::Backend::CudaPipeline)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping cuda-pipeline test.";
    }

    engine::ExecutionContext ctx;
    engine::FilterConfig cfg;
    cfg.contrast_alpha = 1.25f;
    cfg.brightness_beta = 15.0f;

    for (const int channels : {1, 4}) {
        for (const auto& dims : std::vector<std::pair<int, int>>{
                 {1, 1}, {2, 1}, {3, 1}, {5, 3}, {127, 65}, {640, 480}}) {
            engine::ImageBuffer input;
            ASSERT_TRUE(engine::ImageBuffer::create(dims.first, dims.second, channels, input).ok());
            for (std::size_t i = 0; i < input.data.size(); ++i) {
                input.data[i] = static_cast<std::uint8_t>((i * 41 + 17) % 256);
            }

            engine::ImageBuffer cpu_out;
            ASSERT_TRUE(engine::process_image(input,
                                              cpu_out,
                                              engine::Operation::GrayscaleBrightnessContrast,
                                              engine::Backend::Cpu,
                                              cfg)
                            .ok());

            engine::ImageBuffer pipeline_out;
            ASSERT_TRUE(engine::process_image(input,
                                              pipeline_out,
                                              engine::Operation::GrayscaleBrightnessContrast,
                                              engine::Backend::CudaPipeline,
                                              cfg,
                                              ctx)
                            .ok());

            ASSERT_EQ(pipeline_out.width, cpu_out.width);
            ASSERT_EQ(pipeline_out.height, cpu_out.height);
            ASSERT_EQ(pipeline_out.channels, cpu_out.channels);
            ASSERT_EQ(pipeline_out.data.size(), cpu_out.data.size());

            const int tol = (channels == 1) ? 0 : 2;
            for (std::size_t i = 0; i < cpu_out.data.size(); ++i) {
                const int diff = std::abs(static_cast<int>(cpu_out.data[i]) -
                                          static_cast<int>(pipeline_out.data[i]));
                ASSERT_LE(diff, tol);
                if (channels == 4 && (i % 4 == 3)) {
                    EXPECT_EQ(pipeline_out.data[i], input.data[i]);
                }
            }
        }
    }
}

TEST(CudaPipelineTest, ReusesBuffersWithoutIntermediateAllocAndHandlesResetAndErrors) {
    if (!engine::is_backend_available(engine::Backend::CudaPipeline)) {
        GTEST_SKIP() << "CUDA backend unavailable in this environment; skipping cuda-pipeline test.";
    }

    engine::ExecutionContext ctx;
    engine::FilterConfig cfg;
    cfg.contrast_alpha = 1.25f;
    cfg.brightness_beta = 15.0f;

    const engine::ImageBuffer full_hd = make_pattern_bgr(1920, 1080);
    engine::ImageBuffer pipeline_out;
    engine::GpuTimings timings;
    ASSERT_TRUE(engine::process_image(full_hd,
                                      pipeline_out,
                                      engine::Operation::GrayscaleBrightnessContrast,
                                      engine::Backend::CudaPipeline,
                                      cfg,
                                      ctx,
                                      &timings)
                    .ok());

    EXPECT_EQ(ctx.device_intermediate_capacity_bytes(), 0u);
    EXPECT_GT(timings.h2d_ms, 0.0f);
    EXPECT_GT(timings.kernel_ms, 0.0f);
    EXPECT_FLOAT_EQ(timings.kernel_horizontal_ms, 0.0f);
    EXPECT_FLOAT_EQ(timings.kernel_vertical_ms, 0.0f);
    EXPECT_GT(timings.d2h_ms, 0.0f);
    EXPECT_GT(timings.total_ms, 0.0f);

    engine::ImageBuffer cpu_seq_out;
    ASSERT_TRUE(engine::process_image(full_hd,
                                      cpu_seq_out,
                                      engine::Operation::GrayscaleBrightnessContrast,
                                      engine::Backend::Cpu,
                                      cfg)
                    .ok());
    ASSERT_EQ(pipeline_out.data.size(), cpu_seq_out.data.size());
    for (std::size_t i = 0; i < cpu_seq_out.data.size(); ++i) {
        ASSERT_LE(std::abs(static_cast<int>(cpu_seq_out.data[i]) -
                           static_cast<int>(pipeline_out.data[i])),
                  2);
    }

    const std::size_t allocs_after_fullhd = ctx.device_alloc_count();
    const std::size_t pin_allocs_after_fullhd = ctx.pinned_alloc_count();

    const engine::ImageBuffer small_bgr = make_pattern_bgr(64, 48);
    ASSERT_TRUE(engine::process_image(small_bgr,
                                      pipeline_out,
                                      engine::Operation::GrayscaleBrightnessContrast,
                                      engine::Backend::CudaPipeline,
                                      cfg,
                                      ctx)
                    .ok());
    EXPECT_EQ(ctx.device_intermediate_capacity_bytes(), 0u);
    EXPECT_EQ(ctx.device_alloc_count(), allocs_after_fullhd);
    EXPECT_EQ(ctx.pinned_alloc_count(), pin_allocs_after_fullhd);

    ASSERT_TRUE(ctx.reset().ok());
    EXPECT_FALSE(ctx.is_initialized());

    ASSERT_TRUE(engine::process_image(small_bgr,
                                      pipeline_out,
                                      engine::Operation::GrayscaleBrightnessContrast,
                                      engine::Backend::CudaPipeline,
                                      cfg,
                                      ctx)
                    .ok());

    engine::FilterConfig bad_contrast;
    bad_contrast.contrast_alpha = -0.5f;
    EXPECT_EQ(engine::process_image(small_bgr,
                                    pipeline_out,
                                    engine::Operation::GrayscaleBrightnessContrast,
                                    engine::Backend::CudaPipeline,
                                    bad_contrast,
                                    ctx)
                  .code,
              engine::StatusCode::InvalidArgument);

    engine::FilterConfig inf_brightness;
    inf_brightness.brightness_beta = std::numeric_limits<float>::infinity();
    EXPECT_EQ(engine::process_image(small_bgr,
                                    pipeline_out,
                                    engine::Operation::GrayscaleBrightnessContrast,
                                    engine::Backend::CudaPipeline,
                                    inf_brightness,
                                    ctx)
                  .code,
              engine::StatusCode::InvalidArgument);

    engine::ImageBuffer empty;
    EXPECT_EQ(engine::process_image(empty,
                                    pipeline_out,
                                    engine::Operation::GrayscaleBrightnessContrast,
                                    engine::Backend::CudaPipeline,
                                    cfg,
                                    ctx)
                  .code,
              engine::StatusCode::InvalidArgument);
}

}  // namespace
