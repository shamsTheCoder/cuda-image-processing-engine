#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>

#include "engine/cpu_ops.hpp"
#include "engine/filter_kernels.hpp"
#include "engine/processor.hpp"
#include "engine/types.hpp"

namespace {

engine::ImageBuffer make_solid_bgr(int width,
                                   int height,
                                   std::uint8_t b,
                                   std::uint8_t g,
                                   std::uint8_t r) {
    engine::ImageBuffer buf;
    const engine::Status status = engine::ImageBuffer::create(width, height, 3, buf);
    EXPECT_TRUE(status.ok()) << status.message;
    for (std::size_t i = 0; i < buf.pixel_count(); ++i) {
        const std::size_t idx = i * 3;
        buf.data[idx] = b;
        buf.data[idx + 1] = g;
        buf.data[idx + 2] = r;
    }
    return buf;
}

TEST(CpuGrayscaleTest, ConvertsPurePrimaryColorsWithBt601BgrOrder) {
    // Pure Red in BGR: (B=0, G=0, R=255) -> round(0.299 * 255) = 76
    const engine::ImageBuffer red = make_solid_bgr(2, 2, 0, 0, 255);
    engine::ImageBuffer red_gray;
    ASSERT_TRUE(engine::cpu::grayscale(red, red_gray).ok());
    ASSERT_EQ(red_gray.channels, 1);
    for (std::uint8_t pixel : red_gray.data) {
        EXPECT_EQ(pixel, 76);
    }

    // Pure Green in BGR: (B=0, G=255, R=0) -> round(0.587 * 255) = 150
    const engine::ImageBuffer green = make_solid_bgr(2, 2, 0, 255, 0);
    engine::ImageBuffer green_gray;
    ASSERT_TRUE(engine::cpu::grayscale(green, green_gray).ok());
    ASSERT_EQ(green_gray.channels, 1);
    for (std::uint8_t pixel : green_gray.data) {
        EXPECT_EQ(pixel, 150);
    }

    // Pure Blue in BGR: (B=255, G=0, R=0) -> round(0.114 * 255) = 29
    const engine::ImageBuffer blue = make_solid_bgr(2, 2, 255, 0, 0);
    engine::ImageBuffer blue_gray;
    ASSERT_TRUE(engine::cpu::grayscale(blue, blue_gray).ok());
    ASSERT_EQ(blue_gray.channels, 1);
    for (std::uint8_t pixel : blue_gray.data) {
        EXPECT_EQ(pixel, 29);
    }

    // Black and White extremes
    const engine::ImageBuffer black = make_solid_bgr(2, 2, 0, 0, 0);
    engine::ImageBuffer black_gray;
    ASSERT_TRUE(engine::cpu::grayscale(black, black_gray).ok());
    EXPECT_EQ(black_gray.data[0], 0);

    const engine::ImageBuffer white = make_solid_bgr(2, 2, 255, 255, 255);
    engine::ImageBuffer white_gray;
    ASSERT_TRUE(engine::cpu::grayscale(white, white_gray).ok());
    EXPECT_EQ(white_gray.data[0], 255);
}

TEST(CpuGrayscaleTest, HandlesSinglePixelImage) {
    // BGR = (50, 100, 200) -> 0.114*50 + 0.587*100 + 0.299*200 = 5.7 + 58.7 + 59.8 = 124.2 -> 124
    const engine::ImageBuffer input = make_solid_bgr(1, 1, 50, 100, 200);
    engine::ImageBuffer output;

    const engine::Status status = engine::process_image(
        input, output, engine::Operation::Grayscale, engine::Backend::Cpu);

    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(output.width, 1);
    EXPECT_EQ(output.height, 1);
    EXPECT_EQ(output.channels, 1);
    ASSERT_EQ(output.data.size(), 1u);
    EXPECT_EQ(output.data[0], 124);
}

TEST(CpuGrayscaleTest, HandlesOddDimensionsWithVaryingPixels) {
    const int width = 17;
    const int height = 13;
    engine::ImageBuffer input;
    ASSERT_TRUE(engine::ImageBuffer::create(width, height, 3, input).ok());

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t idx = (static_cast<std::size_t>(y) * width + x) * 3;
            input.data[idx] = static_cast<std::uint8_t>((x * 15) % 256);
            input.data[idx + 1] = static_cast<std::uint8_t>((y * 19) % 256);
            input.data[idx + 2] = static_cast<std::uint8_t>(((x + y) * 11) % 256);
        }
    }

    engine::ImageBuffer output;
    ASSERT_TRUE(engine::cpu::grayscale(input, output).ok());
    EXPECT_EQ(output.width, width);
    EXPECT_EQ(output.height, height);
    EXPECT_EQ(output.channels, 1);
    EXPECT_EQ(output.data.size(), static_cast<std::size_t>(width * height));

    // Spot-check pixel (x=5, y=7): B=75, G=133, R=132 -> 0.114*75 + 0.587*133 + 0.299*132 = 126.089 -> 126
    EXPECT_EQ(output.data[7 * width + 5], 126);
}

TEST(CpuGrayscaleTest, PassesThroughSingleChannelImageUnchanged) {
    engine::ImageBuffer input;
    ASSERT_TRUE(engine::ImageBuffer::create(5, 3, 1, input).ok());
    for (std::size_t i = 0; i < input.data.size(); ++i) {
        input.data[i] = static_cast<std::uint8_t>((i * 17) % 256);
    }

    engine::ImageBuffer output;
    ASSERT_TRUE(engine::cpu::grayscale(input, output).ok());
    EXPECT_EQ(output.width, input.width);
    EXPECT_EQ(output.height, input.height);
    EXPECT_EQ(output.channels, 1);
    EXPECT_EQ(output.data, input.data);
}

TEST(CpuGrayscaleTest, PreservesAlphaChannelOnFourChannelInput) {
    engine::ImageBuffer input;
    ASSERT_TRUE(engine::ImageBuffer::create(3, 2, 4, input).ok());

    // Pixel 0: Pure Red, alpha 42 -> Y = 76, alpha = 42
    input.data[0] = 0;
    input.data[1] = 0;
    input.data[2] = 255;
    input.data[3] = 42;

    // Pixel 1: Pure Green, alpha 200 -> Y = 150, alpha = 200
    input.data[4] = 0;
    input.data[5] = 255;
    input.data[6] = 0;
    input.data[7] = 200;

    // Pixel 2: Pure Blue, alpha 0 -> Y = 29, alpha = 0
    input.data[8] = 255;
    input.data[9] = 0;
    input.data[10] = 0;
    input.data[11] = 0;

    engine::ImageBuffer output;
    ASSERT_TRUE(engine::cpu::grayscale(input, output).ok());
    EXPECT_EQ(output.width, 3);
    EXPECT_EQ(output.height, 2);
    EXPECT_EQ(output.channels, 4);
    ASSERT_EQ(output.data.size(), 24u);

    EXPECT_EQ(output.data[0], 76);
    EXPECT_EQ(output.data[1], 76);
    EXPECT_EQ(output.data[2], 76);
    EXPECT_EQ(output.data[3], 42);

    EXPECT_EQ(output.data[4], 150);
    EXPECT_EQ(output.data[5], 150);
    EXPECT_EQ(output.data[6], 150);
    EXPECT_EQ(output.data[7], 200);

    EXPECT_EQ(output.data[8], 29);
    EXPECT_EQ(output.data[9], 29);
    EXPECT_EQ(output.data[10], 29);
    EXPECT_EQ(output.data[11], 0);
}

TEST(CpuGrayscaleTest, RejectsInvalidInputsCleanly) {
    engine::ImageBuffer empty_buf;
    engine::ImageBuffer output;
    EXPECT_EQ(engine::cpu::grayscale(empty_buf, output).code,
              engine::StatusCode::InvalidArgument);

    engine::ImageBuffer corrupted;
    ASSERT_TRUE(engine::ImageBuffer::create(4, 4, 3, corrupted).ok());
    corrupted.data.pop_back();
    EXPECT_EQ(engine::cpu::grayscale(corrupted, output).code,
              engine::StatusCode::InvalidArgument);

    engine::ImageBuffer bad_channels;
    bad_channels.width = 2;
    bad_channels.height = 2;
    bad_channels.channels = 2;
    bad_channels.data.assign(8, 0);
    EXPECT_EQ(engine::cpu::grayscale(bad_channels, output).code,
              engine::StatusCode::InvalidArgument);
}

TEST(CpuBrightnessContrastTest, IdentityWithZeroBrightnessAndNeutralContrast) {
    engine::ImageBuffer input;
    ASSERT_TRUE(engine::ImageBuffer::create(4, 3, 3, input).ok());
    for (std::size_t i = 0; i < input.data.size(); ++i) {
        input.data[i] = static_cast<std::uint8_t>((i * 23) % 256);
    }

    engine::FilterConfig cfg;
    cfg.contrast_alpha = 1.0f;
    cfg.brightness_beta = 0.0f;

    engine::ImageBuffer output;
    ASSERT_TRUE(engine::process_image(
                    input, output, engine::Operation::BrightnessContrast, engine::Backend::Cpu, cfg)
                    .ok());
    EXPECT_EQ(output.width, input.width);
    EXPECT_EQ(output.height, input.height);
    EXPECT_EQ(output.channels, input.channels);
    EXPECT_EQ(output.data, input.data);
}

TEST(CpuBrightnessContrastTest, AppliesPositiveAndNegativeBrightnessAndClamps) {
    // 1x4 BGR pixels covering extremes and mid-tones: 0, 128, 220, 255
    engine::ImageBuffer input;
    ASSERT_TRUE(engine::ImageBuffer::create(4, 1, 3, input).ok());
    input.data = {
        0, 10, 20,       // pixel 0
        128, 128, 128,   // pixel 1
        220, 230, 240,   // pixel 2
        255, 255, 255    // pixel 3
    };

    engine::FilterConfig bright_cfg;
    bright_cfg.contrast_alpha = 1.0f;
    bright_cfg.brightness_beta = 40.0f;

    engine::ImageBuffer bright_out;
    ASSERT_TRUE(engine::cpu::brightness_contrast(input, bright_out, bright_cfg).ok());
    EXPECT_EQ(bright_out.data,
              (std::vector<std::uint8_t>{40, 50, 60, 168, 168, 168, 255, 255, 255, 255, 255, 255}));

    engine::FilterConfig dark_cfg;
    dark_cfg.contrast_alpha = 1.0f;
    dark_cfg.brightness_beta = -50.0f;

    engine::ImageBuffer dark_out;
    ASSERT_TRUE(engine::cpu::brightness_contrast(input, dark_out, dark_cfg).ok());
    EXPECT_EQ(dark_out.data,
              (std::vector<std::uint8_t>{0, 0, 0, 78, 78, 78, 170, 180, 190, 205, 205, 205}));
}

TEST(CpuBrightnessContrastTest, AppliesIncreasedAndReducedContrast) {
    // (108 - 128) * 1.5 + 128 = 98, (148 - 128) * 1.5 + 128 = 158
    // Extreme values (0 -> -20*1.5+128 -> clamp 0) and (255 -> 127*1.5+128 -> clamp 255)
    engine::ImageBuffer input;
    ASSERT_TRUE(engine::ImageBuffer::create(4, 1, 1, input).ok());
    input.data = {0, 108, 148, 255};

    engine::FilterConfig high_contrast;
    high_contrast.contrast_alpha = 1.5f;
    high_contrast.brightness_beta = 0.0f;

    engine::ImageBuffer high_out;
    ASSERT_TRUE(engine::cpu::brightness_contrast(input, high_out, high_contrast).ok());
    EXPECT_EQ(high_out.data, (std::vector<std::uint8_t>{0, 98, 158, 255}));

    // Contrast 0.5 around 128: 0 -> 64, 108 -> 118, 148 -> 138, 255 -> 191.5 -> 192
    engine::FilterConfig low_contrast;
    low_contrast.contrast_alpha = 0.5f;
    low_contrast.brightness_beta = 0.0f;

    engine::ImageBuffer low_out;
    ASSERT_TRUE(engine::cpu::brightness_contrast(input, low_out, low_contrast).ok());
    EXPECT_EQ(low_out.data, (std::vector<std::uint8_t>{64, 118, 138, 192}));

    // Zero contrast maps every pixel to clamp(128 + brightness)
    engine::FilterConfig flat_contrast;
    flat_contrast.contrast_alpha = 0.0f;
    flat_contrast.brightness_beta = -28.0f;

    engine::ImageBuffer flat_out;
    ASSERT_TRUE(engine::cpu::brightness_contrast(input, flat_out, flat_contrast).ok());
    EXPECT_EQ(flat_out.data, (std::vector<std::uint8_t>{100, 100, 100, 100}));
}

TEST(CpuBrightnessContrastTest, PreservesAlphaAndHandlesSingleAndOddImages) {
    engine::ImageBuffer single = make_solid_bgr(1, 1, 100, 128, 200);
    engine::FilterConfig cfg;
    cfg.contrast_alpha = 1.2f;
    cfg.brightness_beta = 10.0f;

    engine::ImageBuffer single_out;
    ASSERT_TRUE(engine::cpu::brightness_contrast(single, single_out, cfg).ok());
    // B: (100-128)*1.2 + 138 = 104.4 -> 104
    // G: (128-128)*1.2 + 138 = 138
    // R: (200-128)*1.2 + 138 = 224.4 -> 224
    EXPECT_EQ(single_out.data, (std::vector<std::uint8_t>{104, 138, 224}));

    // 4-channel BGRA odd dimensions (3x5) with alpha preserved
    engine::ImageBuffer bgra;
    ASSERT_TRUE(engine::ImageBuffer::create(3, 5, 4, bgra).ok());
    for (std::size_t i = 0; i < bgra.pixel_count(); ++i) {
        const std::size_t idx = i * 4;
        bgra.data[idx] = 128;
        bgra.data[idx + 1] = 150;
        bgra.data[idx + 2] = 250;
        bgra.data[idx + 3] = static_cast<std::uint8_t>((i * 19 + 7) % 256);
    }

    engine::ImageBuffer bgra_out;
    ASSERT_TRUE(engine::cpu::brightness_contrast(bgra, bgra_out, cfg).ok());
    ASSERT_EQ(bgra_out.channels, 4);
    for (std::size_t i = 0; i < bgra.pixel_count(); ++i) {
        const std::size_t idx = i * 4;
        EXPECT_EQ(bgra_out.data[idx], 138);
        EXPECT_EQ(bgra_out.data[idx + 1], 164);
        EXPECT_EQ(bgra_out.data[idx + 2], 255);
        EXPECT_EQ(bgra_out.data[idx + 3], bgra.data[idx + 3]);
    }
}

TEST(CpuBrightnessContrastTest, RejectsInvalidInputsAndParameters) {
    engine::ImageBuffer valid = make_solid_bgr(4, 4, 10, 20, 30);
    engine::ImageBuffer output;

    engine::FilterConfig neg_contrast;
    neg_contrast.contrast_alpha = -0.5f;
    EXPECT_EQ(engine::cpu::brightness_contrast(valid, output, neg_contrast).code,
              engine::StatusCode::InvalidArgument);

    engine::FilterConfig nan_contrast;
    nan_contrast.contrast_alpha = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(engine::cpu::brightness_contrast(valid, output, nan_contrast).code,
              engine::StatusCode::InvalidArgument);

    engine::FilterConfig inf_brightness;
    inf_brightness.brightness_beta = std::numeric_limits<float>::infinity();
    EXPECT_EQ(engine::cpu::brightness_contrast(valid, output, inf_brightness).code,
              engine::StatusCode::InvalidArgument);

    engine::ImageBuffer empty;
    EXPECT_EQ(engine::cpu::brightness_contrast(empty, output, engine::FilterConfig{}).code,
              engine::StatusCode::InvalidArgument);

    engine::ImageBuffer bad_channels;
    bad_channels.width = 2;
    bad_channels.height = 2;
    bad_channels.channels = 2;
    bad_channels.data.assign(8, 0);
    EXPECT_EQ(engine::cpu::brightness_contrast(bad_channels, output, engine::FilterConfig{}).code,
              engine::StatusCode::InvalidArgument);
}

TEST(CpuGaussianBlurTest, GeneratesNormalizedWeightsForSupportedKernelSizes) {
    for (int k : {3, 5, 7}) {
        for (float sigma : {0.5f, 1.0f, 2.5f}) {
            std::vector<float> weights;
            ASSERT_TRUE(engine::generate_gaussian_kernel_2d(k, sigma, weights).ok());
            ASSERT_EQ(weights.size(), static_cast<std::size_t>(k * k));

            const double sum = std::accumulate(weights.begin(), weights.end(), 0.0);
            EXPECT_NEAR(sum, 1.0, 1e-5);

            // Center weight must be the strict maximum of the symmetric kernel.
            const std::size_t center = static_cast<std::size_t>((k * k) / 2);
            EXPECT_GE(weights[center], weights[0]);
            EXPECT_FLOAT_EQ(weights[0], weights.back());

            // 1D separable weights must normalize to 1.0, be symmetric, and
            // match the 2D outer product W2D(dy, dx) = w1d[dy] * w1d[dx].
            std::vector<float> weights_1d;
            ASSERT_TRUE(engine::generate_gaussian_kernel_1d(k, sigma, weights_1d).ok());
            ASSERT_EQ(weights_1d.size(), static_cast<std::size_t>(k));
            const double sum_1d = std::accumulate(weights_1d.begin(), weights_1d.end(), 0.0);
            EXPECT_NEAR(sum_1d, 1.0, 1e-5);
            EXPECT_FLOAT_EQ(weights_1d.front(), weights_1d.back());
            EXPECT_GE(weights_1d[static_cast<std::size_t>(k / 2)], weights_1d[0]);
            for (int r = 0; r < k; ++r) {
                for (int c = 0; c < k; ++c) {
                    const float outer =
                        weights_1d[static_cast<std::size_t>(r)] *
                        weights_1d[static_cast<std::size_t>(c)];
                    EXPECT_NEAR(
                        outer, weights[static_cast<std::size_t>(r * k + c)], 1e-6f);
                }
            }
        }
    }

    std::vector<float> bad_weights;
    EXPECT_EQ(engine::generate_gaussian_kernel_1d(4, 1.0f, bad_weights).code,
              engine::StatusCode::InvalidArgument);
    EXPECT_EQ(engine::generate_gaussian_kernel_1d(3, 0.0f, bad_weights).code,
              engine::StatusCode::InvalidArgument);
}

TEST(CpuGaussianBlurTest, BlursImpulseWithThreeFiveAndSevenKernelsAndSigmaVariations) {
    // 7x7 single-channel image with bright impulse 255 at center (3, 3)
    engine::ImageBuffer input;
    ASSERT_TRUE(engine::ImageBuffer::create(7, 7, 1, input).ok());
    const std::vector<std::uint8_t> original_snapshot = input.data;
    input.data[3 * 7 + 3] = 255;
    const std::vector<std::uint8_t> impulse_snapshot = input.data;

    for (int k : {3, 5, 7}) {
        engine::FilterConfig cfg;
        cfg.gaussian_kernel_size = k;
        cfg.gaussian_sigma = 1.0f;

        engine::ImageBuffer out;
        ASSERT_TRUE(engine::cpu::gaussian_blur(input, out, cfg).ok());
        EXPECT_EQ(input.data, impulse_snapshot);  // Input buffer must stay untouched

        // Center pixel stays brightest; direct neighbor dims as distance increases
        EXPECT_GT(out.data[3 * 7 + 3], out.data[3 * 7 + 4]);
        EXPECT_GT(out.data[3 * 7 + 3], 0);
        EXPECT_LT(out.data[3 * 7 + 3], 255);
    }

    // Larger sigma spreads energy outward: center intensity drops, neighbor rises
    engine::FilterConfig small_sigma;
    small_sigma.gaussian_kernel_size = 5;
    small_sigma.gaussian_sigma = 0.6f;

    engine::FilterConfig large_sigma;
    large_sigma.gaussian_kernel_size = 5;
    large_sigma.gaussian_sigma = 2.0f;

    engine::ImageBuffer sharp_blur;
    engine::ImageBuffer wide_blur;
    ASSERT_TRUE(engine::cpu::gaussian_blur(input, sharp_blur, small_sigma).ok());
    ASSERT_TRUE(engine::cpu::gaussian_blur(input, wide_blur, large_sigma).ok());

    EXPECT_GT(sharp_blur.data[3 * 7 + 3], wide_blur.data[3 * 7 + 3]);
    EXPECT_LT(sharp_blur.data[3 * 7 + 5], wide_blur.data[3 * 7 + 5]);
    (void)original_snapshot;
}

TEST(CpuGaussianBlurTest, HandlesSinglePixelSmallerThanKernelOddDimsAndBoundaries) {
    // 1x1 constant pixel stays unchanged under clamp-to-edge boundaries
    const engine::ImageBuffer single = make_solid_bgr(1, 1, 42, 128, 210);
    engine::FilterConfig cfg7;
    cfg7.gaussian_kernel_size = 7;
    cfg7.gaussian_sigma = 1.5f;

    engine::ImageBuffer single_out;
    ASSERT_TRUE(engine::cpu::gaussian_blur(single, single_out, cfg7).ok());
    EXPECT_EQ(single_out.data, single.data);

    // 2x2 image smaller than a 7x7 kernel should execute safely without OOB reads
    engine::ImageBuffer tiny;
    ASSERT_TRUE(engine::ImageBuffer::create(2, 2, 3, tiny).ok());
    tiny.data = {
        0, 100, 200,
        100, 100, 100,
        50, 100, 150,
        200, 100, 0
    };
    engine::ImageBuffer tiny_out;
    ASSERT_TRUE(engine::cpu::gaussian_blur(tiny, tiny_out, cfg7).ok());
    // Green channel is uniformly 100 everywhere, so blurred G must remain 100
    for (std::size_t i = 0; i < tiny_out.pixel_count(); ++i) {
        EXPECT_EQ(tiny_out.data[i * 3 + 1], 100);
    }

    // Odd-dimension uniform image boundary check (11x9)
    const engine::ImageBuffer uniform_odd = make_solid_bgr(11, 9, 77, 155, 222);
    engine::FilterConfig cfg5;
    cfg5.gaussian_kernel_size = 5;
    cfg5.gaussian_sigma = 1.2f;
    engine::ImageBuffer uniform_out;
    ASSERT_TRUE(engine::cpu::gaussian_blur(uniform_odd, uniform_out, cfg5).ok());
    EXPECT_EQ(uniform_out.data, uniform_odd.data);
}

TEST(CpuGaussianBlurTest, SupportsBgrAndPreservesAlphaOnBgra) {
    engine::ImageBuffer bgra;
    ASSERT_TRUE(engine::ImageBuffer::create(7, 5, 4, bgra).ok());
    for (std::size_t i = 0; i < bgra.pixel_count(); ++i) {
        const std::size_t idx = i * 4;
        bgra.data[idx] = static_cast<std::uint8_t>((i * 29) % 256);
        bgra.data[idx + 1] = static_cast<std::uint8_t>((i * 47 + 10) % 256);
        bgra.data[idx + 2] = static_cast<std::uint8_t>((i * 71 + 20) % 256);
        bgra.data[idx + 3] = static_cast<std::uint8_t>((i * 13 + 5) % 256);
    }

    engine::FilterConfig cfg;
    cfg.gaussian_kernel_size = 3;
    cfg.gaussian_sigma = 1.0f;

    engine::ImageBuffer out;
    ASSERT_TRUE(engine::process_image(
                    bgra, out, engine::Operation::GaussianBlur, engine::Backend::Cpu, cfg)
                    .ok());
    ASSERT_EQ(out.channels, 4);
    for (std::size_t i = 0; i < bgra.pixel_count(); ++i) {
        EXPECT_EQ(out.data[i * 4 + 3], bgra.data[i * 4 + 3]);
    }
}

TEST(CpuGaussianBlurTest, RejectsInvalidKernelSizesSigmaAndInputs) {
    engine::ImageBuffer valid = make_solid_bgr(5, 5, 10, 20, 30);
    engine::ImageBuffer out;

    for (int bad_k : {-3, 0, 1, 2, 4, 6, 9}) {
        engine::FilterConfig cfg;
        cfg.gaussian_kernel_size = bad_k;
        cfg.gaussian_sigma = 1.0f;
        EXPECT_EQ(engine::cpu::gaussian_blur(valid, out, cfg).code,
                  engine::StatusCode::InvalidArgument)
            << "Failed for kernel_size=" << bad_k;
    }

    for (float bad_sigma : {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity()}) {
        engine::FilterConfig cfg;
        cfg.gaussian_kernel_size = 3;
        cfg.gaussian_sigma = bad_sigma;
        EXPECT_EQ(engine::cpu::gaussian_blur(valid, out, cfg).code,
                  engine::StatusCode::InvalidArgument);
    }

    engine::ImageBuffer empty;
    EXPECT_EQ(engine::cpu::gaussian_blur(empty, out, engine::FilterConfig{}).code,
              engine::StatusCode::InvalidArgument);
}

TEST(CpuSharpenTest, ZeroAmountLeavesImageUnchangedAndPreservesInputImmutability) {
    engine::ImageBuffer input;
    ASSERT_TRUE(engine::ImageBuffer::create(11, 9, 3, input).ok());
    for (std::size_t i = 0; i < input.data.size(); ++i) {
        input.data[i] = static_cast<std::uint8_t>((i * 31) % 256);
    }
    const std::vector<std::uint8_t> snapshot = input.data;

    engine::FilterConfig cfg;
    cfg.sharpen_strength = 0.0f;
    cfg.gaussian_kernel_size = 5;
    cfg.gaussian_sigma = 1.0f;

    engine::ImageBuffer out;
    ASSERT_TRUE(engine::cpu::sharpen(input, out, cfg).ok());
    EXPECT_EQ(input.data, snapshot);
    EXPECT_EQ(out.data, input.data);
}

TEST(CpuSharpenTest, ConstantSinglePixelAndOddDimensionsStayConsistent) {
    engine::FilterConfig cfg;
    cfg.sharpen_strength = 1.5f;
    cfg.gaussian_kernel_size = 5;
    cfg.gaussian_sigma = 1.2f;

    // Constant BGR image should be invariant under unsharp masking
    const engine::ImageBuffer constant = make_solid_bgr(9, 7, 45, 130, 215);
    engine::ImageBuffer constant_out;
    ASSERT_TRUE(engine::cpu::sharpen(constant, constant_out, cfg).ok());
    EXPECT_EQ(constant_out.data, constant.data);

    // 1x1 image should stay exact under clamp-to-edge boundaries
    const engine::ImageBuffer single = make_solid_bgr(1, 1, 10, 128, 250);
    engine::ImageBuffer single_out;
    ASSERT_TRUE(engine::cpu::sharpen(single, single_out, cfg).ok());
    EXPECT_EQ(single_out.data, single.data);
}

TEST(CpuSharpenTest, DefaultAndStrongerAmountsAmplifyEdgesAndClamp) {
    // Vertical step edge: left half = 80, right half = 180
    engine::ImageBuffer edge;
    ASSERT_TRUE(engine::ImageBuffer::create(7, 5, 1, edge).ok());
    for (int y = 0; y < 5; ++y) {
        for (int x = 0; x < 7; ++x) {
            edge.data[static_cast<std::size_t>(y * 7 + x)] = (x < 3) ? 80 : 180;
        }
    }

    engine::FilterConfig mild_cfg;
    mild_cfg.sharpen_strength = 1.0f;
    mild_cfg.gaussian_kernel_size = 3;
    mild_cfg.gaussian_sigma = 1.0f;

    engine::FilterConfig strong_cfg = mild_cfg;
    strong_cfg.sharpen_strength = 2.5f;

    engine::ImageBuffer mild_out;
    engine::ImageBuffer strong_out;
    ASSERT_TRUE(engine::process_image(
                    edge, mild_out, engine::Operation::Sharpen, engine::Backend::Cpu, mild_cfg)
                    .ok());
    ASSERT_TRUE(engine::process_image(
                    edge, strong_out, engine::Operation::Sharpen, engine::Backend::Cpu, strong_cfg)
                    .ok());

    // Bright edge pixel (x=3, y=2) gets boosted above 180; stronger amount boosts further
    const std::size_t bright_edge = 2 * 7 + 3;
    const std::size_t dark_edge = 2 * 7 + 2;
    EXPECT_GT(mild_out.data[bright_edge], 180);
    EXPECT_GT(strong_out.data[bright_edge], mild_out.data[bright_edge]);

    // Dark edge pixel (x=2, y=2) gets pushed below 80; stronger amount pushes lower
    EXPECT_LT(mild_out.data[dark_edge], 80);
    EXPECT_LT(strong_out.data[dark_edge], mild_out.data[dark_edge]);
}

TEST(CpuSharpenTest, PreservesAlphaOnFourChannelBgraAndRejectsInvalidParams) {
    engine::ImageBuffer bgra;
    ASSERT_TRUE(engine::ImageBuffer::create(7, 5, 4, bgra).ok());
    for (std::size_t i = 0; i < bgra.pixel_count(); ++i) {
        const std::size_t idx = i * 4;
        bgra.data[idx] = static_cast<std::uint8_t>((i * 23) % 256);
        bgra.data[idx + 1] = static_cast<std::uint8_t>((i * 41) % 256);
        bgra.data[idx + 2] = static_cast<std::uint8_t>((i * 67) % 256);
        bgra.data[idx + 3] = static_cast<std::uint8_t>((i * 19 + 3) % 256);
    }

    engine::FilterConfig cfg;
    cfg.sharpen_strength = 1.25f;

    engine::ImageBuffer out;
    ASSERT_TRUE(engine::cpu::sharpen(bgra, out, cfg).ok());
    ASSERT_EQ(out.channels, 4);
    for (std::size_t i = 0; i < bgra.pixel_count(); ++i) {
        EXPECT_EQ(out.data[i * 4 + 3], bgra.data[i * 4 + 3]);
    }

    // Invalid amount (< 0, NaN, Inf), invalid kernel size, empty image
    engine::FilterConfig neg_amt;
    neg_amt.sharpen_strength = -0.5f;
    EXPECT_EQ(engine::cpu::sharpen(bgra, out, neg_amt).code, engine::StatusCode::InvalidArgument);

    engine::FilterConfig nan_amt;
    nan_amt.sharpen_strength = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(engine::cpu::sharpen(bgra, out, nan_amt).code, engine::StatusCode::InvalidArgument);

    engine::FilterConfig bad_kernel;
    bad_kernel.gaussian_kernel_size = 4;
    EXPECT_EQ(engine::cpu::sharpen(bgra, out, bad_kernel).code,
              engine::StatusCode::InvalidArgument);

    engine::ImageBuffer empty;
    EXPECT_EQ(engine::cpu::sharpen(empty, out, cfg).code, engine::StatusCode::InvalidArgument);
}

TEST(CpuSobelTest, ConstantAndSinglePixelImagesProduceZeros) {
    // Constant 1-channel, 3-channel BGR, and 4-channel BGRA images have zero gradient.
    engine::ImageBuffer const_1ch;
    ASSERT_TRUE(engine::ImageBuffer::create(7, 5, 1, const_1ch).ok());
    std::fill(const_1ch.data.begin(), const_1ch.data.end(), static_cast<std::uint8_t>(120));

    engine::ImageBuffer out_1ch;
    ASSERT_TRUE(engine::cpu::sobel(const_1ch, out_1ch).ok());
    EXPECT_EQ(out_1ch.width, 7);
    EXPECT_EQ(out_1ch.height, 5);
    EXPECT_EQ(out_1ch.channels, 1);
    for (std::uint8_t v : out_1ch.data) {
        EXPECT_EQ(v, 0);
    }

    const engine::ImageBuffer const_bgr = make_solid_bgr(9, 7, 45, 130, 215);
    engine::ImageBuffer out_bgr;
    ASSERT_TRUE(engine::cpu::sobel(const_bgr, out_bgr).ok());
    EXPECT_EQ(out_bgr.channels, 1);
    for (std::uint8_t v : out_bgr.data) {
        EXPECT_EQ(v, 0);
    }

    engine::ImageBuffer const_bgra;
    ASSERT_TRUE(engine::ImageBuffer::create(6, 5, 4, const_bgra).ok());
    for (std::size_t i = 0; i < const_bgra.pixel_count(); ++i) {
        const_bgra.data[i * 4] = 30;
        const_bgra.data[i * 4 + 1] = 90;
        const_bgra.data[i * 4 + 2] = 170;
        const_bgra.data[i * 4 + 3] = static_cast<std::uint8_t>((i * 37) % 256);
    }
    engine::ImageBuffer out_bgra;
    ASSERT_TRUE(engine::cpu::sobel(const_bgra, out_bgra).ok());
    EXPECT_EQ(out_bgra.channels, 1);
    for (std::uint8_t v : out_bgra.data) {
        EXPECT_EQ(v, 0);
    }

    // 1x1 image stays well-defined under clamp-to-edge boundaries.
    const engine::ImageBuffer single = make_solid_bgr(1, 1, 10, 128, 250);
    engine::ImageBuffer single_out;
    ASSERT_TRUE(engine::cpu::sobel(single, single_out).ok());
    ASSERT_EQ(single_out.data.size(), 1u);
    EXPECT_EQ(single_out.data[0], 0);
}

TEST(CpuSobelTest, DetectsVerticalHorizontalAndDiagonalEdgesWithClamping) {
    // Vertical step edge: left columns = 0, right columns = 20 -> at x=1 and x=2, Gx=80, Gy=0.
    engine::ImageBuffer v_edge;
    ASSERT_TRUE(engine::ImageBuffer::create(5, 5, 1, v_edge).ok());
    for (int y = 0; y < 5; ++y) {
        for (int x = 0; x < 5; ++x) {
            v_edge.data[static_cast<std::size_t>(y * 5 + x)] = (x >= 2) ? 20 : 0;
        }
    }
    engine::ImageBuffer v_out;
    ASSERT_TRUE(engine::process_image(
                    v_edge, v_out, engine::Operation::Sobel, engine::Backend::Cpu)
                    .ok());
    EXPECT_EQ(v_out.data[2 * 5 + 0], 0);
    EXPECT_EQ(v_out.data[2 * 5 + 1], 80);
    EXPECT_EQ(v_out.data[2 * 5 + 2], 80);
    EXPECT_EQ(v_out.data[2 * 5 + 4], 0);

    // Horizontal step edge: top rows = 0, bottom rows = 20 -> at y=1 and y=2, Gy=80, Gx=0.
    engine::ImageBuffer h_edge;
    ASSERT_TRUE(engine::ImageBuffer::create(5, 5, 1, h_edge).ok());
    for (int y = 0; y < 5; ++y) {
        for (int x = 0; x < 5; ++x) {
            h_edge.data[static_cast<std::size_t>(y * 5 + x)] = (y >= 2) ? 20 : 0;
        }
    }
    engine::ImageBuffer h_out;
    ASSERT_TRUE(engine::cpu::sobel(h_edge, h_out).ok());
    EXPECT_EQ(h_out.data[0 * 5 + 2], 0);
    EXPECT_EQ(h_out.data[1 * 5 + 2], 80);
    EXPECT_EQ(h_out.data[2 * 5 + 2], 80);
    EXPECT_EQ(h_out.data[4 * 5 + 2], 0);

    // Strong vertical step (0 vs 255) saturates magnitude cleanly at 255.
    engine::ImageBuffer strong_edge;
    ASSERT_TRUE(engine::ImageBuffer::create(5, 5, 1, strong_edge).ok());
    for (int y = 0; y < 5; ++y) {
        for (int x = 0; x < 5; ++x) {
            strong_edge.data[static_cast<std::size_t>(y * 5 + x)] = (x >= 2) ? 255 : 0;
        }
    }
    engine::ImageBuffer strong_out;
    ASSERT_TRUE(engine::cpu::sobel(strong_edge, strong_out).ok());
    EXPECT_EQ(strong_out.data[2 * 5 + 1], 255);
    EXPECT_EQ(strong_out.data[2 * 5 + 2], 255);

    // Diagonal step edge (y >= x -> 30, else 0): at (2, 2), Gx = -90, Gy = 90 -> round(90*sqrt(2)) = 127.
    engine::ImageBuffer diag;
    ASSERT_TRUE(engine::ImageBuffer::create(6, 6, 1, diag).ok());
    for (int y = 0; y < 6; ++y) {
        for (int x = 0; x < 6; ++x) {
            diag.data[static_cast<std::size_t>(y * 6 + x)] = (y >= x) ? 30 : 0;
        }
    }
    engine::ImageBuffer diag_out;
    ASSERT_TRUE(engine::cpu::sobel(diag, diag_out).ok());
    EXPECT_EQ(diag_out.data[2 * 6 + 2], 127);
}

TEST(CpuSobelTest, SupportsBgrBgraDegenerateStripsAndPreservesInput) {
    // 3-ch BGR vs 4-ch BGRA with varying alpha should yield identical 1-channel Sobel outputs.
    engine::ImageBuffer bgr;
    engine::ImageBuffer bgra;
    ASSERT_TRUE(engine::ImageBuffer::create(5, 5, 3, bgr).ok());
    ASSERT_TRUE(engine::ImageBuffer::create(5, 5, 4, bgra).ok());
    for (int y = 0; y < 5; ++y) {
        for (int x = 0; x < 5; ++x) {
            const std::size_t idx3 = static_cast<std::size_t>((y * 5 + x) * 3);
            const std::size_t idx4 = static_cast<std::size_t>((y * 5 + x) * 4);
            const std::uint8_t g = (x >= 2) ? 20 : 0;
            bgr.data[idx3] = 0;
            bgr.data[idx3 + 1] = g;
            bgr.data[idx3 + 2] = 0;

            bgra.data[idx4] = 0;
            bgra.data[idx4 + 1] = g;
            bgra.data[idx4 + 2] = 0;
            bgra.data[idx4 + 3] = static_cast<std::uint8_t>((x * 53 + y * 29) % 256);
        }
    }
    const std::vector<std::uint8_t> bgr_snapshot = bgr.data;

    engine::ImageBuffer out_bgr;
    engine::ImageBuffer out_bgra;
    ASSERT_TRUE(engine::cpu::sobel(bgr, out_bgr).ok());
    ASSERT_TRUE(engine::cpu::sobel(bgra, out_bgra).ok());
    EXPECT_EQ(bgr.data, bgr_snapshot);
    EXPECT_EQ(out_bgr.channels, 1);
    EXPECT_EQ(out_bgra.channels, 1);
    EXPECT_EQ(out_bgr.data, out_bgra.data);
    // BT.601 green = 0.587 * 20 = 11.74; vertical edge gradient = 4 * 11.74 = 46.96 -> 47.
    EXPECT_EQ(out_bgr.data[2 * 5 + 1], 47);

    // 1x5 and 5x1 degenerate dimensions must succeed cleanly with clamp-to-edge bounds.
    engine::ImageBuffer strip_h;
    ASSERT_TRUE(engine::ImageBuffer::create(5, 1, 1, strip_h).ok());
    strip_h.data = {0, 0, 20, 20, 20};
    engine::ImageBuffer strip_h_out;
    ASSERT_TRUE(engine::cpu::sobel(strip_h, strip_h_out).ok());
    EXPECT_EQ(strip_h_out.data[1], 80);

    engine::ImageBuffer strip_v;
    ASSERT_TRUE(engine::ImageBuffer::create(1, 5, 1, strip_v).ok());
    strip_v.data = {0, 0, 20, 20, 20};
    engine::ImageBuffer strip_v_out;
    ASSERT_TRUE(engine::cpu::sobel(strip_v, strip_v_out).ok());
    EXPECT_EQ(strip_v_out.data[1], 80);

    engine::ImageBuffer empty;
    engine::ImageBuffer err_out;
    EXPECT_EQ(engine::cpu::sobel(empty, err_out).code, engine::StatusCode::InvalidArgument);
}

TEST(CpuPipelineTest, GrayscaleBrightnessContrastMatchesSequentialAndPreservesQuantization) {
    // 1. Quantitative check that intermediate BT.601 rounding is preserved:
    //    BGR=(100, 200, 62) -> Y=147.338 -> gray=147 -> (147 - 128)*5 + 128 = 223.
    //    Without intermediate rounding, (147.338 - 128)*5 + 128 = 224.69 -> 225.
    engine::ImageBuffer quant_in;
    ASSERT_TRUE(engine::ImageBuffer::create(1, 1, 3, quant_in).ok());
    quant_in.data = {100, 200, 62};
    engine::FilterConfig quant_cfg;
    quant_cfg.contrast_alpha = 5.0f;
    quant_cfg.brightness_beta = 0.0f;

    engine::ImageBuffer quant_out;
    ASSERT_TRUE(engine::process_image(quant_in,
                                      quant_out,
                                      engine::Operation::GrayscaleBrightnessContrast,
                                      engine::Backend::Cpu,
                                      quant_cfg)
                    .ok());
    ASSERT_EQ(quant_out.channels, 1);
    EXPECT_EQ(quant_out.data[0], 223);

    // 2. Compare CPU pipeline against sequential Grayscale -> BrightnessContrast
    //    across 1-ch, 3-ch BGR, and 4-ch BGRA inputs with odd dims.
    engine::FilterConfig cfg;
    cfg.contrast_alpha = 1.4f;
    cfg.brightness_beta = -12.5f;

    for (int channels : {1, 3, 4}) {
        engine::ImageBuffer input;
        ASSERT_TRUE(engine::ImageBuffer::create(5, 3, channels, input).ok());
        for (std::size_t i = 0; i < input.data.size(); ++i) {
            input.data[i] = static_cast<std::uint8_t>((i * 37 + 19) % 256);
        }

        engine::ImageBuffer seq_mid;
        engine::ImageBuffer seq_out;
        ASSERT_TRUE(
            engine::process_image(input, seq_mid, engine::Operation::Grayscale, engine::Backend::Cpu)
                .ok());
        ASSERT_TRUE(engine::process_image(
                        seq_mid, seq_out, engine::Operation::BrightnessContrast, engine::Backend::Cpu, cfg)
                        .ok());

        engine::ImageBuffer pipeline_out;
        ASSERT_TRUE(engine::process_image(input,
                                          pipeline_out,
                                          engine::Operation::GrayscaleBrightnessContrast,
                                          engine::Backend::Cpu,
                                          cfg)
                        .ok());

        EXPECT_EQ(pipeline_out.width, seq_out.width);
        EXPECT_EQ(pipeline_out.height, seq_out.height);
        EXPECT_EQ(pipeline_out.channels, seq_out.channels);
        EXPECT_EQ(pipeline_out.data, seq_out.data);
    }

    // 3. Invalid parameter / input validation.
    engine::ImageBuffer out_err;
    engine::FilterConfig bad_contrast;
    bad_contrast.contrast_alpha = -1.0f;
    EXPECT_EQ(engine::cpu::grayscale_brightness_contrast(quant_in, out_err, bad_contrast).code,
              engine::StatusCode::InvalidArgument);

    engine::FilterConfig nan_brightness;
    nan_brightness.brightness_beta = std::numeric_limits<float>::infinity();
    EXPECT_EQ(engine::cpu::grayscale_brightness_contrast(quant_in, out_err, nan_brightness).code,
              engine::StatusCode::InvalidArgument);

    engine::ImageBuffer empty;
    EXPECT_EQ(engine::cpu::grayscale_brightness_contrast(empty, out_err, cfg).code,
              engine::StatusCode::InvalidArgument);
}

}  // namespace
