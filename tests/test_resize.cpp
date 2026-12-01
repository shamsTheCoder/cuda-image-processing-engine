#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "engine/benchmark.hpp"
#include "engine/execution_context.hpp"
#include "engine/processor.hpp"
#include "engine/resize.hpp"
#include "engine/types.hpp"

namespace {

constexpr int kMaxResizePixelDiff = 1;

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
                const int val = (x * (13 + c * 7) + y * (9 + c * 5) + c * 37) % 256;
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

void assert_resize_matches_cpu(const engine::ImageBuffer& input,
                               const engine::ResizeConfig& config,
                               const engine::ImageBuffer& actual,
                               const std::string& label) {
    engine::ImageBuffer cpu_out;
    const engine::Status cpu_st =
        engine::resize_image(input, cpu_out, config, engine::Backend::Cpu);
    ASSERT_TRUE(cpu_st.ok()) << cpu_st.message;
    ASSERT_EQ(actual.width, cpu_out.width) << label;
    ASSERT_EQ(actual.height, cpu_out.height) << label;
    ASSERT_EQ(actual.channels, cpu_out.channels) << label;
    ASSERT_EQ(actual.data.size(), cpu_out.data.size()) << label;

    const int tol =
        (config.interpolation == engine::InterpolationMode::Nearest) ? 0 : kMaxResizePixelDiff;
    for (std::size_t i = 0; i < cpu_out.data.size(); ++i) {
        const int diff = std::abs(static_cast<int>(cpu_out.data[i]) -
                                  static_cast<int>(actual.data[i]));
        ASSERT_LE(diff, tol)
            << label << " Mode=" << engine::to_string(config.interpolation)
            << " Src=" << input.width << "x" << input.height << "x" << input.channels
            << " Dst=" << config.target_width << "x" << config.target_height
            << " idx=" << i;
        if (input.channels == 4 && config.preserve_alpha && (i % 4u) == 3u) {
            ASSERT_EQ(actual.data[i], cpu_out.data[i])
                << label << ": nearest-neighbor alpha must match CPU exactly at byte " << i;
        }
    }
}

void assert_cuda_resize_parity(const engine::ImageBuffer& input,
                               const engine::ResizeConfig& config) {
    if (!engine::is_backend_available(engine::Backend::CudaResizeBaseline) ||
        !engine::is_backend_available(engine::Backend::CudaResizeOpt)) {
        return;
    }

    for (const auto backend :
         {engine::Backend::CudaResizeBaseline, engine::Backend::CudaResizeOpt}) {
        engine::ExecutionContext ctx;
        engine::ImageBuffer gpu_out;
        engine::GpuTimings timings;
        const engine::Status gpu_st =
            engine::resize_image(input, gpu_out, config, backend, ctx, &timings);
        ASSERT_TRUE(gpu_st.ok()) << gpu_st.message;
        EXPECT_GT(timings.h2d_ms, 0.0f);
        EXPECT_GT(timings.kernel_ms, 0.0f);
        EXPECT_GT(timings.d2h_ms, 0.0f);
        EXPECT_GT(timings.total_ms, 0.0f);
        if (backend == engine::Backend::CudaResizeOpt &&
            config.interpolation == engine::InterpolationMode::Bicubic) {
            EXPECT_GT(timings.kernel_horizontal_ms, 0.0f);
            EXPECT_GT(timings.kernel_vertical_ms, 0.0f);
        }

        assert_resize_matches_cpu(
            input, config, gpu_out, "Backend=" + engine::to_string(backend));
    }
}

TEST(CpuResizeTest, IdentityResizingPreservesPixelsAcrossAllModesAndChannels) {
    for (const int ch : {1, 3, 4}) {
        const engine::ImageBuffer input = make_pattern_image(17, 13, ch);
        for (const auto mode : {engine::InterpolationMode::Nearest,
                                engine::InterpolationMode::Bilinear,
                                engine::InterpolationMode::Bicubic}) {
            for (const bool preserve_alpha : {false, true}) {
                engine::ResizeConfig cfg;
                cfg.target_width = input.width;
                cfg.target_height = input.height;
                cfg.interpolation = mode;
                cfg.preserve_alpha = preserve_alpha;

                engine::ImageBuffer out;
                ASSERT_TRUE(engine::resize_image(input, out, cfg, engine::Backend::Cpu).ok());
                EXPECT_EQ(out.width, input.width);
                EXPECT_EQ(out.height, input.height);
                EXPECT_EQ(out.channels, input.channels);
                EXPECT_EQ(out.data, input.data);
            }
        }
    }
}

TEST(CpuResizeTest, VerifiesAnalyticalNearestBilinearAndBicubicCases) {
    // 1. Nearest 2x2 -> 4x4 with half-pixel center mapping.
    {
        engine::ImageBuffer src;
        ASSERT_TRUE(engine::ImageBuffer::create(2, 2, 1, src).ok());
        src.data = {10, 20, 30, 40};

        engine::ResizeConfig cfg{4, 4, engine::InterpolationMode::Nearest, false};
        engine::ImageBuffer out;
        ASSERT_TRUE(engine::resize_image(src, out, cfg, engine::Backend::Cpu).ok());
        EXPECT_EQ(out.data,
                  (std::vector<std::uint8_t>{
                      10, 10, 20, 20,
                      10, 10, 20, 20,
                      30, 30, 40, 40,
                      30, 30, 40, 40,
                  }));
    }

    // 2. Bilinear 2x2 -> 4x4 analytical check (verified corner & fractional taps).
    {
        engine::ImageBuffer src;
        ASSERT_TRUE(engine::ImageBuffer::create(2, 2, 1, src).ok());
        src.data = {0, 100, 200, 100};

        engine::ResizeConfig cfg{4, 4, engine::InterpolationMode::Bilinear, false};
        engine::ImageBuffer out;
        ASSERT_TRUE(engine::resize_image(src, out, cfg, engine::Backend::Cpu).ok());
        EXPECT_EQ(out.data[0 * 4 + 0], 0);
        EXPECT_EQ(out.data[0 * 4 + 3], 100);
        EXPECT_EQ(out.data[3 * 4 + 0], 200);
        EXPECT_EQ(out.data[3 * 4 + 3], 100);
        EXPECT_EQ(out.data[1 * 4 + 0], 50);
        EXPECT_EQ(out.data[1 * 4 + 1], 63);
        EXPECT_EQ(out.data[1 * 4 + 2], 88);
        EXPECT_EQ(out.data[1 * 4 + 3], 100);
    }

    // 3. Bicubic (Catmull-Rom a = -0.5) 4x1 -> 8x1 analytical step overshoot clamping + interior tap.
    {
        engine::ImageBuffer step;
        ASSERT_TRUE(engine::ImageBuffer::create(4, 1, 1, step).ok());
        step.data = {0, 0, 255, 255};

        engine::ResizeConfig cfg{8, 1, engine::InterpolationMode::Bicubic, false};
        engine::ImageBuffer out;
        ASSERT_TRUE(engine::resize_image(step, out, cfg, engine::Backend::Cpu).ok());
        // Undershoot at dst_x=1 (src_x=0.25) clamps to 0; overshoot at dst_x=6 (src_x=2.75) clamps to 255.
        EXPECT_EQ(out.data[1], 0);
        EXPECT_EQ(out.data[6], 255);
        // Interior dst_x=4 (src_x=1.75) evaluates analytically to round(203.203125) = 203.
        EXPECT_EQ(out.data[4], 203);
    }
}

TEST(CpuResizeTest, PreservesConstantsLinearRampsTinyImagesAndAlphaModes) {
    // 1. Constant-image invariance across all modes, channels, upscaling, downscaling, and 1x1.
    for (const int ch : {1, 3, 4}) {
        const engine::ImageBuffer solid = make_constant_image(15, 11, ch, 137, 211);
        const engine::ImageBuffer tiny1x1 = make_constant_image(1, 1, ch, 93, 200);
        for (const auto mode : {engine::InterpolationMode::Nearest,
                                engine::InterpolationMode::Bilinear,
                                engine::InterpolationMode::Bicubic}) {
            for (const auto& target :
                 {std::pair<int, int>{31, 23}, std::pair<int, int>{5, 3}, std::pair<int, int>{1, 1}}) {
                engine::ResizeConfig cfg{target.first, target.second, mode, false};
                engine::ImageBuffer out_solid;
                ASSERT_TRUE(engine::resize_image(solid, out_solid, cfg, engine::Backend::Cpu).ok());
                EXPECT_EQ(out_solid.data,
                          make_constant_image(target.first, target.second, ch, 137, 211).data);

                engine::ImageBuffer out_tiny;
                ASSERT_TRUE(engine::resize_image(tiny1x1, out_tiny, cfg, engine::Backend::Cpu).ok());
                EXPECT_EQ(out_tiny.data,
                          make_constant_image(target.first, target.second, ch, 93, 200).data);
            }
        }
    }

    // 2. Linear ramp preservation on interior pixels for Bilinear and Bicubic.
    engine::ImageBuffer ramp;
    ASSERT_TRUE(engine::ImageBuffer::create(16, 12, 1, ramp).ok());
    for (int y = 0; y < 12; ++y) {
        for (int x = 0; x < 16; ++x) {
            ramp.data[static_cast<std::size_t>(y) * 16u + static_cast<std::size_t>(x)] =
                static_cast<std::uint8_t>(10 + 4 * x + 6 * y);
        }
    }
    for (const auto mode :
         {engine::InterpolationMode::Bilinear, engine::InterpolationMode::Bicubic}) {
        engine::ResizeConfig cfg{32, 24, mode, false};
        engine::ImageBuffer out;
        ASSERT_TRUE(engine::resize_image(ramp, out, cfg, engine::Backend::Cpu).ok());
        const float scale_x = 16.0f / 32.0f;
        const float scale_y = 12.0f / 24.0f;
        // Interior region away from clamped outer edges must reproduce affine plane exactly.
        for (int y = 4; y < 20; ++y) {
            const float sy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
            for (int x = 4; x < 28; ++x) {
                const float sx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
                const int expected = static_cast<int>(std::lround(10.0f + 4.0f * sx + 6.0f * sy));
                const int actual =
                    static_cast<int>(out.data[static_cast<std::size_t>(y) * 32u +
                                              static_cast<std::size_t>(x)]);
                EXPECT_LE(std::abs(actual - expected), 1)
                    << "Linear ramp mismatch at (" << x << ", " << y << ")";
            }
        }
    }

    // 3. BGRA alpha handling: default interpolates all 4 channels; preserve_alpha uses nearest-neighbor for alpha.
    engine::ImageBuffer bgra;
    ASSERT_TRUE(engine::ImageBuffer::create(2, 1, 4, bgra).ok());
    bgra.data = {
        0, 10, 20, 0,
        100, 110, 120, 200,
    };
    engine::ImageBuffer alpha_interp;
    engine::ResizeConfig cfg_interp{4, 1, engine::InterpolationMode::Bilinear, false};
    ASSERT_TRUE(engine::resize_image(bgra, alpha_interp, cfg_interp, engine::Backend::Cpu).ok());
    // dst_x=1 maps to src_x=0.25 -> alpha = round(0.75*0 + 0.25*200) = 50.
    EXPECT_EQ(alpha_interp.data[1 * 4 + 3], 50);

    engine::ImageBuffer alpha_pres;
    engine::ResizeConfig cfg_pres{4, 1, engine::InterpolationMode::Bilinear, true};
    ASSERT_TRUE(engine::resize_image(bgra, alpha_pres, cfg_pres, engine::Backend::Cpu).ok());
    // Color channel B still interpolated to 25, while alpha at dst_x=1 (src_x=0.25 -> nearest 0) stays 0.
    EXPECT_EQ(alpha_pres.data[1 * 4 + 0], 25);
    EXPECT_EQ(alpha_pres.data[1 * 4 + 3], 0);
    EXPECT_EQ(alpha_pres.data[2 * 4 + 3], 200);
}

TEST(CpuResizeTest, HandlesAliasingMixedAspectUpscaleDownscaleAndRejectsInvalidInputs) {
    // Input/output aliasing (in-place resize).
    engine::ImageBuffer aliased = make_pattern_image(19, 13, 3);
    engine::ImageBuffer expected;
    engine::ResizeConfig up_cfg{29, 7, engine::InterpolationMode::Bicubic, false};
    ASSERT_TRUE(engine::resize_image(aliased, expected, up_cfg, engine::Backend::Cpu).ok());
    ASSERT_TRUE(engine::resize_image(aliased, aliased, up_cfg, engine::Backend::Cpu).ok());
    EXPECT_EQ(aliased.width, 29);
    EXPECT_EQ(aliased.height, 7);
    EXPECT_EQ(aliased.data, expected.data);

    // Invalid inputs leave caller output untouched.
    const engine::ImageBuffer valid = make_pattern_image(8, 8, 3);
    engine::ImageBuffer sentinel;
    ASSERT_TRUE(engine::ImageBuffer::create(2, 2, 1, sentinel).ok());
    sentinel.data = {9, 8, 7, 6};
    engine::ImageBuffer out = sentinel;

    engine::ImageBuffer empty_img;
    EXPECT_EQ(engine::resize_image(empty_img, out, up_cfg, engine::Backend::Cpu).code,
              engine::StatusCode::InvalidArgument);
    EXPECT_EQ(out.data, sentinel.data);

    for (const auto bad_dims : {std::pair<int, int>{0, 10},
                                std::pair<int, int>{10, 0},
                                std::pair<int, int>{-4, 10},
                                std::pair<int, int>{10, -1}}) {
        engine::ResizeConfig bad{bad_dims.first, bad_dims.second, engine::InterpolationMode::Bilinear, false};
        EXPECT_EQ(engine::resize_image(valid, out, bad, engine::Backend::Cpu).code,
                  engine::StatusCode::InvalidArgument);
        EXPECT_EQ(out.data, sentinel.data);
    }

    // Overflowing target dimensions rejected cleanly.
    const int big_dim = std::numeric_limits<int>::max();
    engine::ResizeConfig overflow_cfg{big_dim, big_dim, engine::InterpolationMode::Bicubic, false};
    EXPECT_EQ(engine::resize_image(valid, out, overflow_cfg, engine::Backend::Cpu).code,
              engine::StatusCode::InvalidArgument);
    EXPECT_EQ(out.data, sentinel.data);

    // Invalid InterpolationMode cast rejected cleanly.
    engine::ResizeConfig bad_mode{16, 16, static_cast<engine::InterpolationMode>(99), false};
    EXPECT_EQ(engine::resize_image(valid, out, bad_mode, engine::Backend::Cpu).code,
              engine::StatusCode::InvalidArgument);
    EXPECT_EQ(out.data, sentinel.data);

    // Mismatched backend rejected cleanly.
    const engine::Status wrong_backend =
        engine::resize_image(valid, out, up_cfg, engine::Backend::CudaConvolutionShared);
    if (engine::is_backend_available(engine::Backend::CudaConvolutionShared)) {
        EXPECT_EQ(wrong_backend.code, engine::StatusCode::NotImplemented);
    } else {
        EXPECT_EQ(wrong_backend.code, engine::StatusCode::BackendUnavailable);
    }
    EXPECT_EQ(out.data, sentinel.data);

#if !ENGINE_HAS_CUDA
    for (const auto cuda_backend :
         {engine::Backend::CudaResizeBaseline, engine::Backend::CudaResizeOpt}) {
        out = sentinel;
        EXPECT_EQ(engine::resize_image(valid, out, up_cfg, cuda_backend).code,
                  engine::StatusCode::BackendUnavailable);
        EXPECT_EQ(out.data, sentinel.data);
    }
#endif
}

TEST(CpuResizeTest, SupportsProcessImageBenchmarkAndCsvExport) {
    EXPECT_EQ(engine::parse_interpolation_mode("nearest"), engine::InterpolationMode::Nearest);
    EXPECT_EQ(engine::parse_interpolation_mode("nn"), engine::InterpolationMode::Nearest);
    EXPECT_EQ(engine::parse_interpolation_mode("bilinear"), engine::InterpolationMode::Bilinear);
    EXPECT_EQ(engine::parse_interpolation_mode("bicubic"), engine::InterpolationMode::Bicubic);
    EXPECT_FALSE(engine::parse_interpolation_mode("lanczos").has_value());
    EXPECT_EQ(engine::to_string(engine::InterpolationMode::Nearest), "nearest");
    EXPECT_EQ(engine::to_string(engine::InterpolationMode::Bilinear), "bilinear");
    EXPECT_EQ(engine::to_string(engine::InterpolationMode::Bicubic), "bicubic");

    const engine::ImageBuffer input = make_pattern_image(48, 32, 3);
    engine::ResizeConfig resize_cfg{96, 64, engine::InterpolationMode::Bicubic, false};

    engine::FilterConfig filter_cfg;
    filter_cfg.resize_width = 96;
    filter_cfg.resize_height = 64;
    filter_cfg.resize_interpolation = engine::InterpolationMode::Bicubic;
    filter_cfg.resize_preserve_alpha = false;

    engine::ImageBuffer direct_out;
    engine::ImageBuffer proc_out;
    ASSERT_TRUE(engine::resize_image(input, direct_out, resize_cfg, engine::Backend::Cpu).ok());
    ASSERT_TRUE(engine::process_image(
                    input, proc_out, engine::Operation::Resize, engine::Backend::Cpu, filter_cfg)
                    .ok());
    EXPECT_EQ(proc_out.data, direct_out.data);

    // Also verify CPU process_image BGRA preserve_alpha = true matches direct resize_image.
    const engine::ImageBuffer bgra_in = make_pattern_image(33, 19, 4);
    engine::ResizeConfig bgra_rcfg{57, 29, engine::InterpolationMode::Bilinear, true};
    engine::FilterConfig bgra_fcfg;
    bgra_fcfg.resize_width = 57;
    bgra_fcfg.resize_height = 29;
    bgra_fcfg.resize_interpolation = engine::InterpolationMode::Bilinear;
    bgra_fcfg.resize_preserve_alpha = true;
    engine::ImageBuffer bgra_direct;
    engine::ImageBuffer bgra_proc;
    ASSERT_TRUE(engine::resize_image(bgra_in, bgra_direct, bgra_rcfg, engine::Backend::Cpu).ok());
    ASSERT_TRUE(engine::process_image(
                    bgra_in, bgra_proc, engine::Operation::Resize, engine::Backend::Cpu, bgra_fcfg)
                    .ok());
    EXPECT_EQ(bgra_proc.data, bgra_direct.data);

    engine::ResizeBenchmarkConfig bcfg;
    bcfg.backend = engine::Backend::Cpu;
    bcfg.resize = resize_cfg;
    bcfg.warmup_iterations = 1;
    bcfg.measured_iterations = 3;

    engine::ResizeBenchmarkResult bres;
    ASSERT_TRUE(engine::run_resize_benchmark(input, bcfg, bres).ok());
    EXPECT_EQ(bres.backend, engine::Backend::Cpu);
    EXPECT_EQ(bres.interpolation, engine::InterpolationMode::Bicubic);
    EXPECT_EQ(bres.src_width, 48);
    EXPECT_EQ(bres.src_height, 32);
    EXPECT_EQ(bres.dst_width, 96);
    EXPECT_EQ(bres.dst_height, 64);
    EXPECT_GT(bres.end_to_end_stats.median_ms, 0.0);

    const std::filesystem::path tmp_csv =
        std::filesystem::temp_directory_path() / "test_resize_benchmark.csv";
    std::filesystem::remove(tmp_csv);
    ASSERT_TRUE(engine::write_resize_benchmarks_csv(tmp_csv.string(), {bres}).ok());

    std::ifstream in(tmp_csv);
    ASSERT_TRUE(in.is_open());
    std::string header;
    std::string row;
    ASSERT_TRUE(std::getline(in, header));
    ASSERT_TRUE(std::getline(in, row));
    EXPECT_EQ(header, engine::format_resize_csv_header());
    EXPECT_EQ(row, engine::format_resize_csv_row(bres));
    in.close();
    std::filesystem::remove(tmp_csv);
}

TEST(CudaResizeParityTest, MatchesCpuAcrossModesChannelsScalingDirectionsAndEdgeSizes) {
    if (!engine::is_backend_available(engine::Backend::CudaResizeBaseline) ||
        !engine::is_backend_available(engine::Backend::CudaResizeOpt)) {
        GTEST_SKIP()
            << "CUDA backend unavailable in this environment; skipping CUDA resize parity tests.";
    }

    const std::vector<std::pair<std::pair<int, int>, std::pair<int, int>>> cases = {
        {{1, 1}, {1, 1}},
        {{1, 1}, {9, 7}},
        {{9, 7}, {1, 1}},
        {{17, 13}, {17, 13}},
        {{33, 19}, {97, 53}},
        {{97, 53}, {33, 19}},
        {{65, 33}, {29, 71}},
        {{320, 240}, {640, 480}},
    };

    for (const int ch : {1, 3, 4}) {
        for (const auto mode : {engine::InterpolationMode::Nearest,
                                engine::InterpolationMode::Bilinear,
                                engine::InterpolationMode::Bicubic}) {
            for (const auto& c : cases) {
                const engine::ImageBuffer input =
                    make_pattern_image(c.first.first, c.first.second, ch);
                engine::ResizeConfig cfg{c.second.first, c.second.second, mode, false};
                assert_cuda_resize_parity(input, cfg);

                if (ch == 4) {
                    cfg.preserve_alpha = true;
                    assert_cuda_resize_parity(input, cfg);
                }
            }
            // Constant image invariance check on GPU.
            const engine::ImageBuffer solid = make_constant_image(15, 11, ch, 142, 199);
            assert_cuda_resize_parity(solid, engine::ResizeConfig{41, 29, mode, false});
        }
    }

    // Verify process_image dispatch parity for Operation::Resize across both CUDA backends
    // including 4-channel BGRA with resize_preserve_alpha = true.
    const engine::ImageBuffer proc_in = make_pattern_image(49, 31, 3);
    engine::FilterConfig fcfg;
    fcfg.resize_width = 73;
    fcfg.resize_height = 41;
    fcfg.resize_interpolation = engine::InterpolationMode::Bicubic;
    engine::ImageBuffer cpu_proc;
    ASSERT_TRUE(engine::process_image(
                    proc_in, cpu_proc, engine::Operation::Resize, engine::Backend::Cpu, fcfg)
                    .ok());
    for (const auto backend :
         {engine::Backend::CudaResizeBaseline, engine::Backend::CudaResizeOpt}) {
        engine::ImageBuffer gpu_proc;
        ASSERT_TRUE(engine::process_image(
                        proc_in, gpu_proc, engine::Operation::Resize, backend, fcfg)
                        .ok());
        ASSERT_EQ(gpu_proc.width, cpu_proc.width);
        ASSERT_EQ(gpu_proc.height, cpu_proc.height);
        ASSERT_EQ(gpu_proc.channels, cpu_proc.channels);
        ASSERT_EQ(gpu_proc.data.size(), cpu_proc.data.size());
        for (std::size_t i = 0; i < cpu_proc.data.size(); ++i) {
            EXPECT_LE(
                std::abs(static_cast<int>(cpu_proc.data[i]) - static_cast<int>(gpu_proc.data[i])),
                kMaxResizePixelDiff);
        }
    }

    const engine::ImageBuffer bgra_proc_in = make_pattern_image(37, 23, 4);
    for (const auto mode : {engine::InterpolationMode::Nearest,
                            engine::InterpolationMode::Bilinear,
                            engine::InterpolationMode::Bicubic}) {
        engine::FilterConfig bgra_fcfg;
        bgra_fcfg.resize_width = 61;
        bgra_fcfg.resize_height = 35;
        bgra_fcfg.resize_interpolation = mode;
        bgra_fcfg.resize_preserve_alpha = true;

        engine::ResizeConfig bgra_rcfg{61, 35, mode, true};
        engine::ImageBuffer cpu_bgra_proc;
        ASSERT_TRUE(engine::process_image(
                        bgra_proc_in, cpu_bgra_proc, engine::Operation::Resize, engine::Backend::Cpu,
                        bgra_fcfg)
                        .ok());

        for (const auto backend :
             {engine::Backend::CudaResizeBaseline, engine::Backend::CudaResizeOpt}) {
            engine::ImageBuffer gpu_bgra_proc;
            ASSERT_TRUE(engine::process_image(
                            bgra_proc_in, gpu_bgra_proc, engine::Operation::Resize, backend,
                            bgra_fcfg)
                            .ok());
            assert_resize_matches_cpu(
                bgra_proc_in,
                bgra_rcfg,
                gpu_bgra_proc,
                "process_image BGRA preserve_alpha (" + engine::to_string(backend) + ")");
            ASSERT_EQ(gpu_bgra_proc.data.size(), cpu_bgra_proc.data.size());
            for (std::size_t i = 0; i < cpu_bgra_proc.data.size(); ++i) {
                if ((i % 4u) == 3u) {
                    ASSERT_EQ(gpu_bgra_proc.data[i], cpu_bgra_proc.data[i]);
                }
            }
        }
    }
}

TEST(CudaResizeParityTest, ReusesExecutionContextAndHandlesErrorPathsSafely) {
    if (!engine::is_backend_available(engine::Backend::CudaResizeBaseline) ||
        !engine::is_backend_available(engine::Backend::CudaResizeOpt)) {
        GTEST_SKIP()
            << "CUDA backend unavailable in this environment; skipping CUDA resize context reuse tests.";
    }

    engine::ExecutionContext ctx;
    const engine::ImageBuffer img1 = make_pattern_image(128, 96, 3);
    const engine::ImageBuffer img2 = make_pattern_image(33, 19, 3);
    const engine::ImageBuffer img3 = make_pattern_image(256, 192, 4);

    engine::ImageBuffer out;
    engine::ImageBuffer ref;

    // 1. Initial Bicubic upscale allocates input, output, intermediate.
    const engine::ResizeConfig cfg_bicubic_up{192, 144, engine::InterpolationMode::Bicubic, false};
    ASSERT_TRUE(
        engine::resize_image(img1, out, cfg_bicubic_up, engine::Backend::CudaResizeOpt, ctx).ok());
    ASSERT_TRUE(
        engine::resize_image(img1, ref, cfg_bicubic_up, engine::Backend::Cpu).ok());
    ASSERT_EQ(out.data.size(), ref.data.size());
    for (std::size_t i = 0; i < ref.data.size(); ++i) {
        EXPECT_LE(std::abs(static_cast<int>(out.data[i]) - static_cast<int>(ref.data[i])),
                  kMaxResizePixelDiff);
    }
    const std::size_t initial_allocs = ctx.device_alloc_count();
    EXPECT_GT(initial_allocs, 0u);
    EXPECT_GT(ctx.device_intermediate_capacity_bytes(), 0u);

    // 2. Shrinking both input and output reuses all buffers with zero new device allocations.
    const engine::ResizeConfig cfg_shrink{24, 16, engine::InterpolationMode::Bicubic, false};
    ASSERT_TRUE(
        engine::resize_image(img2, out, cfg_shrink, engine::Backend::CudaResizeOpt, ctx).ok());
    EXPECT_EQ(ctx.device_alloc_count(), initial_allocs);

    // 3. Growing to 4-ch larger target triggers clean reallocation and preserves alpha when asked.
    const engine::ResizeConfig cfg_grow{320, 240, engine::InterpolationMode::Bilinear, true};
    ASSERT_TRUE(
        engine::resize_image(img3, out, cfg_grow, engine::Backend::CudaResizeOpt, ctx).ok());
    EXPECT_GT(ctx.device_alloc_count(), initial_allocs);
    assert_resize_matches_cpu(img3, cfg_grow, out, "ExecutionContext cfg_grow");

    // 4. Reset, invalid call recovery, and moved-from rejection.
    ASSERT_TRUE(ctx.reset().ok());
    EXPECT_FALSE(ctx.is_initialized());
    ASSERT_TRUE(
        engine::resize_image(img2, out, cfg_shrink, engine::Backend::CudaResizeOpt, ctx).ok());
    EXPECT_TRUE(ctx.is_initialized());
    assert_resize_matches_cpu(img2, cfg_shrink, out, "ExecutionContext post-reset");

    const engine::ImageBuffer sentinel = make_constant_image(2, 2, 1, 42);
    out = sentinel;
    const engine::ResizeConfig bad_cfg{0, 16, engine::InterpolationMode::Bilinear, false};
    EXPECT_EQ(
        engine::resize_image(img2, out, bad_cfg, engine::Backend::CudaResizeOpt, ctx).code,
        engine::StatusCode::InvalidArgument);
    EXPECT_EQ(out.data, sentinel.data);
    EXPECT_TRUE(ctx.is_initialized());

    // Context still executes valid resize cleanly after invalid call.
    ASSERT_TRUE(
        engine::resize_image(img2, out, cfg_shrink, engine::Backend::CudaResizeOpt, ctx).ok());
    assert_resize_matches_cpu(img2, cfg_shrink, out, "ExecutionContext post-error recovery");

    engine::ExecutionContext moved_target = std::move(ctx);
    out = sentinel;
    EXPECT_EQ(
        engine::resize_image(img2, out, cfg_shrink, engine::Backend::CudaResizeOpt, ctx).code,
        engine::StatusCode::InvalidArgument);
    EXPECT_EQ(out.data, sentinel.data);
    ASSERT_TRUE(engine::resize_image(
                    img2, out, cfg_shrink, engine::Backend::CudaResizeOpt, moved_target)
                    .ok());
    assert_resize_matches_cpu(img2, cfg_shrink, out, "ExecutionContext moved_target");

    // 5. Disabled pinned memory (pageable async staging) path.
    engine::ExecutionContextOptions pageable_opts;
    pageable_opts.enable_pinned_memory = false;
    engine::ExecutionContext pageable_ctx(pageable_opts);
    ASSERT_TRUE(engine::resize_image(
                    img1, out, cfg_bicubic_up, engine::Backend::CudaResizeOpt, pageable_ctx)
                    .ok());
    EXPECT_FALSE(pageable_ctx.last_used_pinned_input());
    EXPECT_FALSE(pageable_ctx.last_used_pinned_output());
    assert_resize_matches_cpu(img1, cfg_bicubic_up, out, "ExecutionContext pageable_ctx");
}

TEST(CudaResizeParityTest, RunsBenchmarksAcrossModesAndPinnedSettingsWhenAvailable) {
    if (!engine::is_backend_available(engine::Backend::CudaResizeBaseline) ||
        !engine::is_backend_available(engine::Backend::CudaResizeOpt)) {
        GTEST_SKIP()
            << "CUDA backend unavailable in this environment; skipping CUDA resize benchmark tests.";
    }

    const engine::ImageBuffer img = make_pattern_image(320, 240, 3);
    for (const auto mode : {engine::InterpolationMode::Nearest,
                            engine::InterpolationMode::Bilinear,
                            engine::InterpolationMode::Bicubic}) {
        for (const bool pinned : {true, false}) {
            for (const auto backend :
                 {engine::Backend::CudaResizeBaseline, engine::Backend::CudaResizeOpt}) {
                engine::ResizeBenchmarkConfig cfg;
                cfg.backend = backend;
                cfg.resize = engine::ResizeConfig{640, 480, mode, false};
                cfg.warmup_iterations = 1;
                cfg.measured_iterations = 3;
                cfg.enable_pinned_memory = pinned;

                engine::ResizeBenchmarkResult res;
                ASSERT_TRUE(engine::run_resize_benchmark(img, cfg, res).ok());
                EXPECT_GT(res.kernel_stats.median_ms, 0.0);
                EXPECT_GT(res.end_to_end_stats.median_ms, 0.0);
                if (backend == engine::Backend::CudaResizeOpt &&
                    mode == engine::InterpolationMode::Bicubic) {
                    EXPECT_GT(res.kernel_horizontal_stats.median_ms, 0.0);
                    EXPECT_GT(res.kernel_vertical_stats.median_ms, 0.0);
                }
            }
        }
    }
}

}  // namespace
