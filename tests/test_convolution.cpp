#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "engine/benchmark.hpp"
#include "engine/convolution.hpp"
#include "engine/execution_context.hpp"
#include "engine/processor.hpp"
#include "engine/types.hpp"

namespace {

constexpr int kMaxConvPixelDiff = 1;

engine::ImageBuffer make_pattern_image(int width, int height, int channels) {
    engine::ImageBuffer buf;
    EXPECT_TRUE(engine::ImageBuffer::create(width, height, channels, buf).ok());
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t base =
                (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                 static_cast<std::size_t>(x)) *
                static_cast<std::size_t>(channels);
            for (int c = 0; c < channels; ++c) {
                const int val = (x * (11 + c * 5) + y * (7 + c * 3) + c * 41) % 256;
                buf.data[base + static_cast<std::size_t>(c)] = static_cast<std::uint8_t>(val);
            }
        }
    }
    return buf;
}

engine::ImageBuffer make_constant_image(int width,
                                        int height,
                                        int channels,
                                        std::uint8_t value,
                                        std::uint8_t alpha = 213) {
    engine::ImageBuffer buf;
    EXPECT_TRUE(engine::ImageBuffer::create(width, height, channels, buf).ok());
    for (int i = 0; i < width * height; ++i) {
        const std::size_t base = static_cast<std::size_t>(i) * static_cast<std::size_t>(channels);
        for (int c = 0; c < channels; ++c) {
            buf.data[base + static_cast<std::size_t>(c)] =
                (channels == 4 && c == 3) ? alpha : value;
        }
    }
    return buf;
}

void assert_cuda_convolution_parity(const engine::ImageBuffer& input,
                                    const engine::ConvolutionConfig& config) {
    engine::ImageBuffer cpu_out;
    const engine::Status cpu_st =
        engine::convolve_2d(input, cpu_out, config, engine::Backend::Cpu);
    ASSERT_TRUE(cpu_st.ok()) << cpu_st.message;
    ASSERT_EQ(cpu_out.width, input.width);
    ASSERT_EQ(cpu_out.height, input.height);
    ASSERT_EQ(cpu_out.channels, input.channels);

    if (!engine::is_backend_available(engine::Backend::CudaConvolutionBaseline) ||
        !engine::is_backend_available(engine::Backend::CudaConvolutionShared)) {
        return;
    }

    for (const auto backend : {engine::Backend::CudaConvolutionBaseline,
                               engine::Backend::CudaConvolutionShared}) {
        engine::ExecutionContext ctx;
        engine::ImageBuffer gpu_out;
        engine::GpuTimings timings;
        const engine::Status gpu_st =
            engine::convolve_2d(input, gpu_out, config, backend, ctx, &timings);
        ASSERT_TRUE(gpu_st.ok()) << gpu_st.message;
        ASSERT_EQ(gpu_out.width, cpu_out.width);
        ASSERT_EQ(gpu_out.height, cpu_out.height);
        ASSERT_EQ(gpu_out.channels, cpu_out.channels);
        ASSERT_EQ(gpu_out.data.size(), cpu_out.data.size());
        EXPECT_GT(timings.h2d_ms, 0.0f);
        EXPECT_GT(timings.kernel_ms, 0.0f);
        EXPECT_GT(timings.d2h_ms, 0.0f);
        EXPECT_GT(timings.total_ms, 0.0f);

        for (std::size_t i = 0; i < cpu_out.data.size(); ++i) {
            const int diff = std::abs(static_cast<int>(cpu_out.data[i]) -
                                      static_cast<int>(gpu_out.data[i]));
            ASSERT_LE(diff, kMaxConvPixelDiff)
                << "Backend=" << engine::to_string(backend)
                << " K=" << config.kernel.width << "x" << config.kernel.height
                << " Border=" << engine::to_string(config.border_mode)
                << " idx=" << i;
            if (input.channels == 4 && config.preserve_alpha && (i % 4u) == 3u) {
                ASSERT_EQ(gpu_out.data[i], input.data[i])
                    << "Alpha channel must remain exact at byte " << i;
            }
        }
    }
}

TEST(CpuConvolutionTest, VerifiesTrueConvolutionOrientationAndCustomAnchors) {
    // 7x7 impulse at (3, 3) with value 100 checks true discrete convolution orientation
    // (impulse response matches kernel unflipped) rather than cross-correlation.
    engine::ImageBuffer impulse;
    ASSERT_TRUE(engine::ImageBuffer::create(7, 7, 1, impulse).ok());
    impulse.data[3 * 7 + 3] = 100;

    engine::ConvolutionConfig conv;
    conv.border_mode = engine::BorderMode::Zero;
    conv.kernel.width = 3;
    conv.kernel.height = 3;
    conv.kernel.weights = {
        0.01f, 0.02f, 0.03f,
        0.04f, 0.05f, 0.06f,
        0.07f, 0.08f, 0.09f,
    };

    engine::ImageBuffer out;
    ASSERT_TRUE(engine::convolve_2d(impulse, out, conv, engine::Backend::Cpu).ok());
    for (int ky = 0; ky < 3; ++ky) {
        for (int kx = 0; kx < 3; ++kx) {
            const int oy = 3 + ky - 1;
            const int ox = 3 + kx - 1;
            const std::uint8_t expected = static_cast<std::uint8_t>((ky * 3 + kx + 1));
            EXPECT_EQ(out.data[static_cast<std::size_t>(oy) * 7u + static_cast<std::size_t>(ox)],
                      expected)
                << "True convolution mismatch at (" << ox << ", " << oy << ")";
        }
    }

    // Non-center anchor (0, 0) with K[2, 2] = 1.0 shifts impulse from (2, 2) to (4, 4).
    engine::ImageBuffer shift_in;
    ASSERT_TRUE(engine::ImageBuffer::create(7, 7, 1, shift_in).ok());
    shift_in.data[2 * 7 + 2] = 77;
    engine::ConvolutionConfig shift_cfg;
    shift_cfg.border_mode = engine::BorderMode::Zero;
    shift_cfg.kernel.width = 3;
    shift_cfg.kernel.height = 3;
    shift_cfg.kernel.anchor_x = 0;
    shift_cfg.kernel.anchor_y = 0;
    shift_cfg.kernel.weights.assign(9, 0.0f);
    shift_cfg.kernel.weights[8] = 1.0f;

    ASSERT_TRUE(engine::convolve_2d(shift_in, out, shift_cfg, engine::Backend::Cpu).ok());
    EXPECT_EQ(out.data[4 * 7 + 4], 77);
    EXPECT_EQ(out.data[2 * 7 + 2], 0);
}

TEST(CpuConvolutionTest, HandlesIdentityBoxSharpenConstantAndAlphaModes) {
    for (const int ch : {1, 3, 4}) {
        const engine::ImageBuffer pattern = make_pattern_image(15, 11, ch);

        // Identity preserves all bytes cleanly.
        engine::ConvolutionConfig id_cfg;
        ASSERT_TRUE(engine::make_identity_kernel(3, 5, id_cfg.kernel).ok());
        engine::ImageBuffer id_out;
        ASSERT_TRUE(engine::convolve_2d(pattern, id_out, id_cfg, engine::Backend::Cpu).ok());
        EXPECT_EQ(id_out.data, pattern.data);

        // Constant image under normalized 5x3 box filter stays constant under Clamp/Reflect.
        const engine::ImageBuffer solid = make_constant_image(13, 9, ch, 140, 211);
        engine::ConvolutionConfig box_cfg;
        ASSERT_TRUE(engine::make_box_kernel(5, 3, box_cfg.kernel).ok());
        for (const auto border : {engine::BorderMode::ClampToEdge, engine::BorderMode::Reflect}) {
            box_cfg.border_mode = border;
            engine::ImageBuffer solid_out;
            ASSERT_TRUE(engine::convolve_2d(solid, solid_out, box_cfg, engine::Backend::Cpu).ok());
            EXPECT_EQ(solid_out.data, solid.data);
        }
    }

    // Sharpen-style kernel + clamping [0, 255] + alpha preservation toggle on BGRA.
    engine::ImageBuffer bgra = make_pattern_image(9, 7, 4);
    engine::ConvolutionConfig sharp_cfg;
    ASSERT_TRUE(engine::make_sharpen_kernel(sharp_cfg.kernel).ok());
    sharp_cfg.preserve_alpha = true;
    engine::ImageBuffer out_keep;
    ASSERT_TRUE(engine::convolve_2d(bgra, out_keep, sharp_cfg, engine::Backend::Cpu).ok());
    for (std::size_t i = 0; i < bgra.pixel_count(); ++i) {
        EXPECT_EQ(out_keep.data[i * 4 + 3], bgra.data[i * 4 + 3]);
    }

    // Verify preserve_alpha = false actually filters alpha channel too.
    engine::ImageBuffer alpha_grad;
    ASSERT_TRUE(engine::ImageBuffer::create(3, 1, 4, alpha_grad).ok());
    alpha_grad.data = {10, 10, 10, 0, 10, 10, 10, 90, 10, 10, 10, 0};
    engine::ConvolutionConfig box_alpha;
    ASSERT_TRUE(engine::make_box_kernel(3, 1, box_alpha.kernel).ok());
    box_alpha.border_mode = engine::BorderMode::Zero;
    box_alpha.preserve_alpha = false;
    engine::ImageBuffer alpha_out;
    ASSERT_TRUE(engine::convolve_2d(alpha_grad, alpha_out, box_alpha, engine::Backend::Cpu).ok());
    // Center pixel alpha = (0 + 90 + 0) / 3 = 30.
    EXPECT_EQ(alpha_out.data[1 * 4 + 3], 30);
}

TEST(CpuConvolutionTest, HandlesAllBorderModesTinyAndRectangularKernels) {
    // 3x1 input [10, 20, 40] convolved with 3x1 kernel [1, 0, 0] (samples gx = x + 1).
    engine::ImageBuffer row;
    ASSERT_TRUE(engine::ImageBuffer::create(3, 1, 1, row).ok());
    row.data = {10, 20, 40};

    engine::ConvolutionConfig cfg;
    cfg.kernel.width = 3;
    cfg.kernel.height = 1;
    cfg.kernel.weights = {1.0f, 0.0f, 0.0f};  // kx=0 => gx = x + 1 - 0 = x + 1

    engine::ImageBuffer out;
    cfg.border_mode = engine::BorderMode::ClampToEdge;
    ASSERT_TRUE(engine::convolve_2d(row, out, cfg, engine::Backend::Cpu).ok());
    EXPECT_EQ(out.data, (std::vector<std::uint8_t>{20, 40, 40}));

    cfg.border_mode = engine::BorderMode::Zero;
    ASSERT_TRUE(engine::convolve_2d(row, out, cfg, engine::Backend::Cpu).ok());
    EXPECT_EQ(out.data, (std::vector<std::uint8_t>{20, 40, 0}));

    cfg.border_mode = engine::BorderMode::Reflect;
    ASSERT_TRUE(engine::convolve_2d(row, out, cfg, engine::Backend::Cpu).ok());
    // At x=2, gx=3 reflects around max=2 to index 1 => value 20.
    EXPECT_EQ(out.data, (std::vector<std::uint8_t>{20, 40, 20}));

    // Tiny 1x1 and 3x2 images smaller than 5x5 kernel must not crash or divide by zero in Reflect.
    const engine::ImageBuffer tiny1 = make_constant_image(1, 1, 3, 95);
    const engine::ImageBuffer tiny2 = make_pattern_image(3, 2, 4);
    engine::ConvolutionConfig box5;
    ASSERT_TRUE(engine::make_box_kernel(5, 5, box5.kernel).ok());
    for (const auto border :
         {engine::BorderMode::ClampToEdge, engine::BorderMode::Zero, engine::BorderMode::Reflect}) {
        box5.border_mode = border;
        ASSERT_TRUE(engine::convolve_2d(tiny1, out, box5, engine::Backend::Cpu).ok());
        if (border != engine::BorderMode::Zero) {
            EXPECT_EQ(out.data, tiny1.data);
        } else {
            EXPECT_EQ(out.data, (std::vector<std::uint8_t>{4, 4, 4}));  // round(95/25) = 4
        }
        ASSERT_TRUE(engine::convolve_2d(tiny2, out, box5, engine::Backend::Cpu).ok());
        EXPECT_EQ(out.width, 3);
        EXPECT_EQ(out.height, 2);
        EXPECT_EQ(out.channels, 4);
    }
}

TEST(CpuConvolutionTest, RejectsInvalidKernelsAnchorsInputsWithoutMutatingOutput) {
    engine::ImageBuffer valid = make_pattern_image(8, 8, 3);
    engine::ImageBuffer sentinel;
    ASSERT_TRUE(engine::ImageBuffer::create(2, 2, 1, sentinel).ok());
    sentinel.data = {9, 8, 7, 6};
    engine::ImageBuffer out = sentinel;

    engine::ConvolutionConfig cfg;
    ASSERT_TRUE(engine::make_identity_kernel(3, 3, cfg.kernel).ok());

    // Empty / invalid image input.
    engine::ImageBuffer empty_img;
    EXPECT_EQ(engine::convolve_2d(empty_img, out, cfg, engine::Backend::Cpu).code,
              engine::StatusCode::InvalidArgument);
    EXPECT_EQ(out.data, sentinel.data);

    // Zero or negative kernel dims.
    engine::ConvolutionConfig bad = cfg;
    bad.kernel.width = 0;
    EXPECT_EQ(engine::convolve_2d(valid, out, bad, engine::Backend::Cpu).code,
              engine::StatusCode::InvalidArgument);
    EXPECT_EQ(out.data, sentinel.data);

    // Even width / even height rejected.
    bad = cfg;
    bad.kernel.width = 4;
    bad.kernel.weights.assign(12, 1.0f);
    EXPECT_EQ(engine::convolve_2d(valid, out, bad, engine::Backend::Cpu).code,
              engine::StatusCode::InvalidArgument);
    bad = cfg;
    bad.kernel.height = 2;
    bad.kernel.weights.assign(6, 1.0f);
    EXPECT_EQ(engine::convolve_2d(valid, out, bad, engine::Backend::Cpu).code,
              engine::StatusCode::InvalidArgument);

    // Empty / mismatched weight vector size rejected.
    bad = cfg;
    bad.kernel.weights.clear();
    EXPECT_EQ(engine::convolve_2d(valid, out, bad, engine::Backend::Cpu).code,
              engine::StatusCode::InvalidArgument);
    bad.kernel.weights.assign(8, 1.0f);
    EXPECT_EQ(engine::convolve_2d(valid, out, bad, engine::Backend::Cpu).code,
              engine::StatusCode::InvalidArgument);

    // Invalid anchor coordinates rejected.
    bad = cfg;
    bad.kernel.anchor_x = -2;
    EXPECT_EQ(engine::convolve_2d(valid, out, bad, engine::Backend::Cpu).code,
              engine::StatusCode::InvalidArgument);
    bad = cfg;
    bad.kernel.anchor_x = 3;
    EXPECT_EQ(engine::convolve_2d(valid, out, bad, engine::Backend::Cpu).code,
              engine::StatusCode::InvalidArgument);
    bad = cfg;
    bad.kernel.anchor_y = 3;
    EXPECT_EQ(engine::convolve_2d(valid, out, bad, engine::Backend::Cpu).code,
              engine::StatusCode::InvalidArgument);

    // Non-finite weights (NaN, +Inf, -Inf) rejected.
    for (const float non_finite : {std::numeric_limits<float>::quiet_NaN(),
                                   std::numeric_limits<float>::infinity(),
                                   -std::numeric_limits<float>::infinity()}) {
        bad = cfg;
        bad.kernel.weights[4] = non_finite;
        EXPECT_EQ(engine::convolve_2d(valid, out, bad, engine::Backend::Cpu).code,
                  engine::StatusCode::InvalidArgument);
        EXPECT_EQ(out.data, sentinel.data);
    }

    // Unsupported image backend rejected cleanly.
    const engine::Status wrong_backend =
        engine::convolve_2d(valid, out, cfg, engine::Backend::CudaSobelShared);
    if (engine::is_backend_available(engine::Backend::CudaSobelShared)) {
        EXPECT_EQ(wrong_backend.code, engine::StatusCode::NotImplemented);
    } else {
        EXPECT_EQ(wrong_backend.code, engine::StatusCode::BackendUnavailable);
    }
    EXPECT_EQ(out.data, sentinel.data);

#if !ENGINE_HAS_CUDA
    for (const auto cuda_backend : {engine::Backend::CudaConvolutionBaseline,
                                    engine::Backend::CudaConvolutionShared}) {
        out = sentinel;
        EXPECT_EQ(engine::convolve_2d(valid, out, cfg, cuda_backend).code,
                  engine::StatusCode::BackendUnavailable);
        EXPECT_EQ(out.data, sentinel.data);
    }
#endif
}

TEST(CpuConvolutionTest, SupportsProcessImageBenchmarkAndCsvExport) {
    EXPECT_EQ(engine::parse_border_mode("clamp"), engine::BorderMode::ClampToEdge);
    EXPECT_EQ(engine::parse_border_mode("zero"), engine::BorderMode::Zero);
    EXPECT_EQ(engine::parse_border_mode("reflect"), engine::BorderMode::Reflect);
    EXPECT_FALSE(engine::parse_border_mode("wrap").has_value());
    EXPECT_EQ(engine::to_string(engine::BorderMode::ClampToEdge), "clamp");
    EXPECT_EQ(engine::to_string(engine::BorderMode::Zero), "zero");
    EXPECT_EQ(engine::to_string(engine::BorderMode::Reflect), "reflect");

    const engine::ImageBuffer input = make_pattern_image(48, 32, 3);
    engine::ConvolutionKernel rect_k;
    ASSERT_TRUE(engine::make_deterministic_convolution_kernel(3, 5, rect_k).ok());

    engine::ConvolutionConfig conv_cfg;
    conv_cfg.kernel = rect_k;
    conv_cfg.border_mode = engine::BorderMode::Reflect;

    engine::FilterConfig filter_cfg;
    filter_cfg.conv_kernel_width = 3;
    filter_cfg.conv_kernel_height = 5;
    filter_cfg.conv_border_mode = engine::BorderMode::Reflect;
    filter_cfg.conv_kernel = rect_k.weights;

    engine::ImageBuffer direct_out;
    engine::ImageBuffer proc_out;
    ASSERT_TRUE(engine::convolve_2d(input, direct_out, conv_cfg, engine::Backend::Cpu).ok());
    ASSERT_TRUE(engine::process_image(
                    input, proc_out, engine::Operation::Convolution, engine::Backend::Cpu, filter_cfg)
                    .ok());
    EXPECT_EQ(proc_out.data, direct_out.data);

    engine::ConvolutionBenchmarkConfig bcfg;
    bcfg.backend = engine::Backend::Cpu;
    bcfg.convolution = conv_cfg;
    bcfg.warmup_iterations = 1;
    bcfg.measured_iterations = 3;

    engine::ConvolutionBenchmarkResult bres;
    ASSERT_TRUE(engine::run_convolution_benchmark(input, bcfg, bres).ok());
    EXPECT_EQ(bres.backend, engine::Backend::Cpu);
    EXPECT_EQ(bres.kernel_width, 3);
    EXPECT_EQ(bres.kernel_height, 5);
    EXPECT_GT(bres.end_to_end_stats.median_ms, 0.0);

    const std::filesystem::path tmp_csv =
        std::filesystem::temp_directory_path() / "test_convolution_benchmark.csv";
    std::filesystem::remove(tmp_csv);
    ASSERT_TRUE(engine::write_convolution_benchmarks_csv(tmp_csv.string(), {bres}).ok());

    std::ifstream in(tmp_csv);
    ASSERT_TRUE(in.is_open());
    std::string header;
    std::string row;
    ASSERT_TRUE(std::getline(in, header));
    ASSERT_TRUE(std::getline(in, row));
    EXPECT_EQ(header, engine::format_convolution_csv_header());
    EXPECT_EQ(row, engine::format_convolution_csv_row(bres));
    in.close();
    std::filesystem::remove(tmp_csv);
}

TEST(CudaConvolutionParityTest, MatchesCpuAcrossChannelsKernelsBordersAndPartialBlocks) {
    if (!engine::is_backend_available(engine::Backend::CudaConvolutionBaseline) ||
        !engine::is_backend_available(engine::Backend::CudaConvolutionShared)) {
        GTEST_SKIP()
            << "CUDA backend unavailable in this environment; skipping CUDA convolution parity tests.";
    }

    // 1. Impulse + asymmetric kernel + custom anchor parity (true convolution orientation).
    engine::ImageBuffer impulse;
    ASSERT_TRUE(engine::ImageBuffer::create(19, 17, 3, impulse).ok());
    impulse.data[(8 * 19 + 9) * 3 + 0] = 200;
    impulse.data[(8 * 19 + 9) * 3 + 1] = 100;
    impulse.data[(8 * 19 + 9) * 3 + 2] = 50;

    engine::ConvolutionConfig asym;
    asym.kernel.width = 3;
    asym.kernel.height = 5;
    asym.kernel.anchor_x = 0;
    asym.kernel.anchor_y = 1;
    asym.kernel.weights = {
        0.01f, 0.02f, 0.03f,
        0.04f, 0.05f, 0.06f,
        0.07f, 0.08f, 0.09f,
        0.10f, 0.11f, 0.12f,
        0.05f, 0.06f, 0.07f,
    };
    for (const auto border :
         {engine::BorderMode::ClampToEdge, engine::BorderMode::Zero, engine::BorderMode::Reflect}) {
        asym.border_mode = border;
        assert_cuda_convolution_parity(impulse, asym);
    }

    // 2. Channels (1, 3, 4), tiny/odd/partial-block/640x480 images, kernel sizes (3x3, 5x5, 7x7, 5x3).
    const std::vector<std::pair<int, int>> sizes = {
        {1, 1}, {3, 2}, {15, 17}, {33, 19}, {100, 77}, {640, 480}};
    const std::vector<std::pair<int, int>> ksizes = {{3, 3}, {5, 5}, {7, 7}, {5, 3}};

    for (const int ch : {1, 3, 4}) {
        for (const auto& ksz : ksizes) {
            engine::ConvolutionConfig cfg;
            ASSERT_TRUE(engine::make_deterministic_convolution_kernel(
                            ksz.first, ksz.second, cfg.kernel)
                            .ok());
            cfg.border_mode = engine::BorderMode::ClampToEdge;
            cfg.preserve_alpha = true;
            assert_cuda_convolution_parity(make_pattern_image(33, 19, ch), cfg);
        }
        assert_cuda_convolution_parity(make_constant_image(17, 13, ch, 128), asym);
    }

    engine::ConvolutionConfig sharp_cfg;
    ASSERT_TRUE(engine::make_sharpen_kernel(sharp_cfg.kernel).ok());
    for (const auto& sz : sizes) {
        assert_cuda_convolution_parity(make_pattern_image(sz.first, sz.second, 3), sharp_cfg);
    }

    // Check BGRA alpha modification when preserve_alpha == false.
    engine::ConvolutionConfig box_no_alpha;
    ASSERT_TRUE(engine::make_box_kernel(3, 3, box_no_alpha.kernel).ok());
    box_no_alpha.preserve_alpha = false;
    assert_cuda_convolution_parity(make_pattern_image(19, 17, 4), box_no_alpha);
}

TEST(CudaConvolutionParityTest, ReusesExecutionContextAndHandlesErrorPathsSafely) {
    if (!engine::is_backend_available(engine::Backend::CudaConvolutionBaseline) ||
        !engine::is_backend_available(engine::Backend::CudaConvolutionShared)) {
        GTEST_SKIP()
            << "CUDA backend unavailable in this environment; skipping CUDA convolution context reuse tests.";
    }

    engine::ExecutionContext ctx;
    engine::ConvolutionConfig cfg3;
    ASSERT_TRUE(engine::make_deterministic_convolution_kernel(3, 3, cfg3.kernel).ok());
    engine::ConvolutionConfig cfg5;
    ASSERT_TRUE(engine::make_deterministic_convolution_kernel(5, 5, cfg5.kernel).ok());
    engine::ConvolutionConfig cfg_rect;
    ASSERT_TRUE(engine::make_deterministic_convolution_kernel(3, 5, cfg_rect.kernel).ok());
    cfg_rect.border_mode = engine::BorderMode::Reflect;

    const engine::ImageBuffer img1 = make_pattern_image(128, 96, 3);
    const engine::ImageBuffer img2 = make_pattern_image(33, 19, 3);
    const engine::ImageBuffer img3 = make_pattern_image(256, 192, 4);

    engine::ImageBuffer out;
    engine::ImageBuffer ref;
    ASSERT_TRUE(
        engine::convolve_2d(img1, out, cfg3, engine::Backend::CudaConvolutionShared, ctx).ok());
    ASSERT_TRUE(engine::convolve_2d(img1, ref, cfg3, engine::Backend::Cpu).ok());
    ASSERT_EQ(out.data.size(), ref.data.size());
    for (std::size_t i = 0; i < ref.data.size(); ++i) {
        EXPECT_LE(std::abs(static_cast<int>(out.data[i]) - static_cast<int>(ref.data[i])),
                  kMaxConvPixelDiff);
    }
    const std::size_t initial_allocs = ctx.device_alloc_count();
    EXPECT_GT(initial_allocs, 0u);

    // Shrink + same weight size reuses buffers with zero new allocations.
    ASSERT_TRUE(
        engine::convolve_2d(img2, out, cfg3, engine::Backend::CudaConvolutionShared, ctx).ok());
    EXPECT_EQ(ctx.device_alloc_count(), initial_allocs);

    // Grow image + kernel (5x5) + 4-ch preserves alpha and handles growth cleanly.
    ASSERT_TRUE(
        engine::convolve_2d(img3, out, cfg5, engine::Backend::CudaConvolutionShared, ctx).ok());
    ASSERT_TRUE(engine::convolve_2d(img3, ref, cfg5, engine::Backend::Cpu).ok());
    for (std::size_t i = 0; i < ref.data.size(); ++i) {
        EXPECT_LE(std::abs(static_cast<int>(out.data[i]) - static_cast<int>(ref.data[i])),
                  kMaxConvPixelDiff);
        if ((i % 4u) == 3u) {
            EXPECT_EQ(out.data[i], img3.data[i]);
        }
    }
    EXPECT_GT(ctx.device_alloc_count(), initial_allocs);

    // Reset + re-run + moved-from + invalid call preservation.
    ASSERT_TRUE(ctx.reset().ok());
    EXPECT_FALSE(ctx.is_initialized());
    ASSERT_TRUE(
        engine::convolve_2d(img2, out, cfg_rect, engine::Backend::CudaConvolutionShared, ctx).ok());
    EXPECT_TRUE(ctx.is_initialized());

    const engine::ImageBuffer sentinel = make_constant_image(2, 2, 1, 42);
    out = sentinel;
    engine::ConvolutionConfig bad_cfg = cfg3;
    bad_cfg.kernel.weights.clear();
    EXPECT_EQ(
        engine::convolve_2d(img2, out, bad_cfg, engine::Backend::CudaConvolutionShared, ctx).code,
        engine::StatusCode::InvalidArgument);
    EXPECT_EQ(out.data, sentinel.data);
    EXPECT_TRUE(ctx.is_initialized());

    engine::ExecutionContext moved_target = std::move(ctx);
    out = sentinel;
    EXPECT_EQ(
        engine::convolve_2d(img2, out, cfg3, engine::Backend::CudaConvolutionShared, ctx).code,
        engine::StatusCode::InvalidArgument);
    EXPECT_EQ(out.data, sentinel.data);
    ASSERT_TRUE(engine::convolve_2d(
                    img2, out, cfg3, engine::Backend::CudaConvolutionShared, moved_target)
                    .ok());

    // Bounded pinned fallback + disabled pinned memory path.
    engine::ExecutionContextOptions pageable_opts;
    pageable_opts.enable_pinned_memory = false;
    engine::ExecutionContext pageable_ctx(pageable_opts);
    ASSERT_TRUE(
        engine::convolve_2d(img1, out, cfg3, engine::Backend::CudaConvolutionShared, pageable_ctx)
            .ok());
    EXPECT_FALSE(pageable_ctx.last_used_pinned_input());
    EXPECT_FALSE(pageable_ctx.last_used_pinned_output());
}

TEST(CudaConvolutionParityTest, RunsBenchmarksAcrossKernelsAndPinnedModesWhenAvailable) {
    if (!engine::is_backend_available(engine::Backend::CudaConvolutionBaseline) ||
        !engine::is_backend_available(engine::Backend::CudaConvolutionShared)) {
        GTEST_SKIP()
            << "CUDA backend unavailable in this environment; skipping CUDA convolution benchmark tests.";
    }

    const engine::ImageBuffer img = make_pattern_image(320, 240, 3);
    for (const auto& ksz : {std::pair<int, int>{3, 3},
                            std::pair<int, int>{5, 5},
                            std::pair<int, int>{7, 7},
                            std::pair<int, int>{3, 5}}) {
        engine::ConvolutionKernel k;
        ASSERT_TRUE(engine::make_deterministic_convolution_kernel(ksz.first, ksz.second, k).ok());
        for (const bool pinned : {true, false}) {
            for (const auto backend : {engine::Backend::CudaConvolutionBaseline,
                                       engine::Backend::CudaConvolutionShared}) {
                engine::ConvolutionBenchmarkConfig cfg;
                cfg.backend = backend;
                cfg.convolution.kernel = k;
                cfg.warmup_iterations = 1;
                cfg.measured_iterations = 3;
                cfg.enable_pinned_memory = pinned;

                engine::ConvolutionBenchmarkResult res;
                ASSERT_TRUE(engine::run_convolution_benchmark(img, cfg, res).ok());
                EXPECT_GT(res.kernel_stats.median_ms, 0.0);
                EXPECT_GT(res.end_to_end_stats.median_ms, 0.0);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 11.6 Hardening: Targeted new CUDA parity tests.
// All tests in this suite skip cleanly under ENABLE_CUDA=OFF via the
// is_backend_available guard inherited from assert_cuda_convolution_parity.
// ---------------------------------------------------------------------------

TEST(CudaConvolutionParityTest, NonZeroBorderPatternWithZeroAndReflectBorders) {
    // Verifies that non-zero, non-constant pixels at image edges produce
    // correct results for Zero and Reflect border modes on the GPU.
    // Uses a 33x19 pattern so boundaries span partial 16x16 CUDA blocks.
    if (!engine::is_backend_available(engine::Backend::CudaConvolutionBaseline) ||
        !engine::is_backend_available(engine::Backend::CudaConvolutionShared)) {
        GTEST_SKIP()
            << "CUDA backend unavailable; skipping non-zero border pattern parity test.";
    }

    const engine::ImageBuffer input = make_pattern_image(33, 19, 3);
    engine::ConvolutionConfig cfg;
    ASSERT_TRUE(engine::make_deterministic_convolution_kernel(3, 3, cfg.kernel).ok());

    for (const auto border :
         {engine::BorderMode::Zero, engine::BorderMode::Reflect}) {
        cfg.border_mode = border;
        assert_cuda_convolution_parity(input, cfg);
    }
}

TEST(CudaConvolutionParityTest, MultiBlockNonCenteredAsymmetricKernel) {
    // Verifies that a non-centered 3x5 asymmetric kernel with negative/positive
    // weights produces correct GPU results across multiple 16x16 block boundaries.
    // Input is 65x49, spanning a 5x4 grid of CUDA blocks.
    if (!engine::is_backend_available(engine::Backend::CudaConvolutionBaseline) ||
        !engine::is_backend_available(engine::Backend::CudaConvolutionShared)) {
        GTEST_SKIP()
            << "CUDA backend unavailable; skipping multi-block asymmetric kernel parity test.";
    }

    const engine::ImageBuffer input = make_pattern_image(65, 49, 3);
    engine::ConvolutionConfig cfg;
    cfg.kernel.width = 3;
    cfg.kernel.height = 5;
    cfg.kernel.anchor_x = 0;
    cfg.kernel.anchor_y = 1;
    cfg.kernel.weights = {
        -0.5f,  0.0f,  0.5f,
        -1.0f,  0.0f,  1.0f,
        -0.5f,  0.0f,  0.5f,
        -0.25f, 0.0f,  0.25f,
         0.1f,  0.0f, -0.1f,
    };

    for (const auto border :
         {engine::BorderMode::ClampToEdge,
          engine::BorderMode::Zero,
          engine::BorderMode::Reflect}) {
        cfg.border_mode = border;
        assert_cuda_convolution_parity(input, cfg);
    }
}

TEST(CudaConvolutionParityTest, LargeKernelFifteenByFifteenParity) {
    // Verifies CPU/GPU parity for a 15x15 deterministic kernel on a 96x64
    // pattern image that spans many 16x16 blocks in both dimensions.
    if (!engine::is_backend_available(engine::Backend::CudaConvolutionBaseline) ||
        !engine::is_backend_available(engine::Backend::CudaConvolutionShared)) {
        GTEST_SKIP()
            << "CUDA backend unavailable; skipping 15x15 kernel parity test.";
    }

    const engine::ImageBuffer input = make_pattern_image(96, 64, 3);
    engine::ConvolutionConfig cfg;
    ASSERT_TRUE(engine::make_deterministic_convolution_kernel(15, 15, cfg.kernel).ok());
    cfg.border_mode = engine::BorderMode::ClampToEdge;
    assert_cuda_convolution_parity(input, cfg);
}

TEST(CudaConvolutionParityTest, TinyImagesWithAllBorderModes) {
    // Verifies that 1x1 and 3x1 images do not crash or produce incorrect
    // results on the GPU under all three border modes.  These exercise the
    // Reflect folding edge-case (dim-1 == 0) and Zero out-of-bounds paths on
    // very small images.
    if (!engine::is_backend_available(engine::Backend::CudaConvolutionBaseline) ||
        !engine::is_backend_available(engine::Backend::CudaConvolutionShared)) {
        GTEST_SKIP()
            << "CUDA backend unavailable; skipping tiny image border parity test.";
    }

    engine::ConvolutionConfig box_cfg;
    ASSERT_TRUE(engine::make_box_kernel(3, 3, box_cfg.kernel).ok());

    const engine::ImageBuffer img1x1 = make_constant_image(1, 1, 3, 95);
    const engine::ImageBuffer img3x1 = make_pattern_image(3, 1, 1);

    for (const auto border :
         {engine::BorderMode::ClampToEdge,
          engine::BorderMode::Zero,
          engine::BorderMode::Reflect}) {
        box_cfg.border_mode = border;
        assert_cuda_convolution_parity(img1x1, box_cfg);
        engine::ConvolutionConfig row_cfg;
        ASSERT_TRUE(engine::make_box_kernel(3, 1, row_cfg.kernel).ok());
        row_cfg.border_mode = border;
        assert_cuda_convolution_parity(img3x1, row_cfg);
    }
}

TEST(CudaConvolutionParityTest, BgraReflectBorderPreserveAlphaModes) {
    // Verifies CPU/GPU parity on a 4-channel (BGRA) image with Reflect border
    // for both preserve_alpha=true and preserve_alpha=false paths.
    if (!engine::is_backend_available(engine::Backend::CudaConvolutionBaseline) ||
        !engine::is_backend_available(engine::Backend::CudaConvolutionShared)) {
        GTEST_SKIP()
            << "CUDA backend unavailable; skipping BGRA Reflect border parity test.";
    }

    const engine::ImageBuffer input = make_pattern_image(33, 19, 4);
    engine::ConvolutionConfig cfg;
    ASSERT_TRUE(engine::make_deterministic_convolution_kernel(3, 3, cfg.kernel).ok());
    cfg.border_mode = engine::BorderMode::Reflect;

    cfg.preserve_alpha = true;
    assert_cuda_convolution_parity(input, cfg);

    cfg.preserve_alpha = false;
    assert_cuda_convolution_parity(input, cfg);
}

TEST(CudaConvolutionParityTest, OversizedSharedMemoryRejectionAndContextRecovery) {
    // Attempts a 63x63 convolution on a 3-channel image via
    // cuda-convolution-shared.  On devices with the standard 48 KiB default
    // shared memory limit this exceeds the tile budget and must return
    // InvalidArgument; the ExecutionContext must remain usable afterwards.
    // On devices with enough shared memory the call may succeed, in which case
    // the test verifies CPU/GPU parity instead.
    if (!engine::is_backend_available(engine::Backend::CudaConvolutionShared)) {
        GTEST_SKIP()
            << "CUDA backend unavailable; skipping oversized SMEM rejection test.";
    }

    const engine::ImageBuffer input = make_pattern_image(32, 32, 3);
    engine::ConvolutionConfig cfg63;
    ASSERT_TRUE(engine::make_deterministic_convolution_kernel(63, 63, cfg63.kernel).ok());
    cfg63.border_mode = engine::BorderMode::ClampToEdge;

    engine::ExecutionContext ctx;
    engine::ImageBuffer out;

    // Keep a copy of the sentinel output data to check it is not corrupted.
    const engine::ImageBuffer sentinel = make_constant_image(2, 2, 1, 42);
    out = sentinel;

    const engine::Status st =
        engine::convolve_2d(input, out, cfg63, engine::Backend::CudaConvolutionShared, ctx);

    if (st.code == engine::StatusCode::InvalidArgument) {
        // Shared memory was rejected: output must be untouched.
        EXPECT_EQ(out.data, sentinel.data)
            << "Output must remain unchanged when SMEM allocation is rejected";
        // Context must still be usable for a valid subsequent call.
        engine::ConvolutionConfig cfg3;
        ASSERT_TRUE(engine::make_deterministic_convolution_kernel(3, 3, cfg3.kernel).ok());
        cfg3.border_mode = engine::BorderMode::ClampToEdge;
        const engine::Status recovery_st =
            engine::convolve_2d(input, out, cfg3, engine::Backend::CudaConvolutionShared, ctx);
        ASSERT_TRUE(recovery_st.ok())
            << "ExecutionContext must recover after SMEM rejection: " << recovery_st.message;
        engine::ImageBuffer ref;
        ASSERT_TRUE(engine::convolve_2d(input, ref, cfg3, engine::Backend::Cpu).ok());
        ASSERT_EQ(out.data.size(), ref.data.size());
        for (std::size_t i = 0; i < ref.data.size(); ++i) {
            EXPECT_LE(std::abs(static_cast<int>(out.data[i]) - static_cast<int>(ref.data[i])),
                      kMaxConvPixelDiff);
        }
    } else {
        // Device has sufficient shared memory: verify CPU/GPU parity instead.
        ASSERT_TRUE(st.ok()) << "Unexpected error from cuda-convolution-shared: " << st.message;
        engine::ImageBuffer ref;
        ASSERT_TRUE(engine::convolve_2d(input, ref, cfg63, engine::Backend::Cpu).ok());
        ASSERT_EQ(out.data.size(), ref.data.size());
        for (std::size_t i = 0; i < ref.data.size(); ++i) {
            EXPECT_LE(std::abs(static_cast<int>(out.data[i]) - static_cast<int>(ref.data[i])),
                      kMaxConvPixelDiff);
        }
    }
}

TEST(CudaConvolutionParityTest, ProcessImageCudaConvolutionParity) {
    // Verifies that engine::process_image dispatched with Operation::Convolution
    // and Backend::CudaConvolutionShared produces results matching the CPU path.
    if (!engine::is_backend_available(engine::Backend::CudaConvolutionShared)) {
        GTEST_SKIP()
            << "CUDA backend unavailable; skipping process_image CUDA convolution parity test.";
    }

    const engine::ImageBuffer input = make_pattern_image(33, 19, 3);

    engine::ConvolutionKernel k;
    ASSERT_TRUE(engine::make_deterministic_convolution_kernel(3, 3, k).ok());

    engine::FilterConfig filter_cfg;
    filter_cfg.conv_kernel_width = 3;
    filter_cfg.conv_kernel_height = 3;
    filter_cfg.conv_border_mode = engine::BorderMode::ClampToEdge;
    filter_cfg.conv_kernel = k.weights;

    engine::ImageBuffer cpu_out;
    ASSERT_TRUE(engine::process_image(
                    input, cpu_out,
                    engine::Operation::Convolution,
                    engine::Backend::Cpu,
                    filter_cfg)
                    .ok());

    engine::ImageBuffer cuda_out;
    ASSERT_TRUE(engine::process_image(
                    input, cuda_out,
                    engine::Operation::Convolution,
                    engine::Backend::CudaConvolutionShared,
                    filter_cfg)
                    .ok());

    ASSERT_EQ(cuda_out.data.size(), cpu_out.data.size());
    for (std::size_t i = 0; i < cpu_out.data.size(); ++i) {
        EXPECT_LE(std::abs(static_cast<int>(cuda_out.data[i]) - static_cast<int>(cpu_out.data[i])),
                  kMaxConvPixelDiff)
            << "process_image CUDA/CPU mismatch at byte " << i;
    }
}

}  // namespace
