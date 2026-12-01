#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <vector>

#include <opencv2/core/mat.hpp>

#include "engine/convolution.hpp"
#include "engine/image_io.hpp"
#include "engine/processor.hpp"
#include "engine/resize.hpp"
#include "engine/types.hpp"

namespace {

TEST(ImageBufferTest, CreatesValidBufferAndComputesSizes) {
    engine::ImageBuffer buf;
    const engine::Status status = engine::ImageBuffer::create(17, 11, 3, buf);

    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_FALSE(buf.empty());
    EXPECT_TRUE(buf.is_valid());
    EXPECT_EQ(buf.pixel_count(), 187u);
    EXPECT_EQ(buf.byte_size(), 561u);
}

TEST(ImageBufferTest, RejectsInvalidDimensionsAndChannels) {
    engine::ImageBuffer buf;
    EXPECT_EQ(engine::ImageBuffer::create(0, 10, 3, buf).code,
              engine::StatusCode::InvalidArgument);
    EXPECT_EQ(engine::ImageBuffer::create(10, -1, 3, buf).code,
              engine::StatusCode::InvalidArgument);
    EXPECT_EQ(engine::ImageBuffer::create(10, 10, 2, buf).code,
              engine::StatusCode::InvalidArgument);
}

TEST(ImageBufferTest, DetectsDataSizeMismatch) {
    engine::ImageBuffer buf;
    ASSERT_TRUE(engine::ImageBuffer::create(4, 4, 3, buf).ok());
    buf.data.pop_back();
    EXPECT_FALSE(buf.is_valid());
}

TEST(ImageIoTest, ConvertsNonContinuousOpenCvRoiCorrectly) {
    cv::Mat full(8, 8, CV_8UC3, cv::Scalar(10, 20, 30));
    cv::Mat roi = full(cv::Rect(1, 2, 4, 3));  // Non-continuous sub-matrix
    ASSERT_FALSE(roi.isContinuous());

    // Mark a distinctive pixel inside the ROI
    roi.at<cv::Vec3b>(1, 2) = cv::Vec3b(101, 152, 203);

    engine::ImageBuffer buf;
    ASSERT_TRUE(engine::mat_to_image_buffer(roi, buf).ok());
    EXPECT_EQ(buf.width, 4);
    EXPECT_EQ(buf.height, 3);
    EXPECT_EQ(buf.channels, 3);

    cv::Mat round_trip;
    ASSERT_TRUE(engine::image_buffer_to_mat(buf, round_trip).ok());
    EXPECT_EQ(round_trip.at<cv::Vec3b>(1, 2), cv::Vec3b(101, 152, 203));
}

TEST(ImageIoTest, RejectsUnsupportedMatDepth) {
    cv::Mat float_mat(4, 4, CV_32FC3, cv::Scalar(0.5f, 0.5f, 0.5f));
    engine::ImageBuffer buf;
    const engine::Status status = engine::mat_to_image_buffer(float_mat, buf);
    EXPECT_EQ(status.code, engine::StatusCode::InvalidArgument);
}

TEST(ImageIoTest, SavesAndLoadsPngRoundTrip) {
    engine::ImageBuffer src;
    ASSERT_TRUE(engine::ImageBuffer::create(6, 5, 3, src).ok());
    for (std::size_t i = 0; i < src.data.size(); ++i) {
        src.data[i] = static_cast<std::uint8_t>((i * 13) % 256);
    }

    const auto tmp_path =
        std::filesystem::temp_directory_path() / "cuda_imgproc_phase1_test.png";

    ASSERT_TRUE(engine::save_image(tmp_path.string(), src).ok());

    engine::ImageBuffer loaded;
    ASSERT_TRUE(engine::load_image(tmp_path.string(), loaded).ok());
    std::filesystem::remove(tmp_path);

    EXPECT_EQ(loaded.width, src.width);
    EXPECT_EQ(loaded.height, src.height);
    EXPECT_EQ(loaded.channels, src.channels);
    EXPECT_EQ(loaded.data, src.data);
}

TEST(BackendDetectionTest, CpuIsAlwaysAvailableAndCudaMatchesBuildConfig) {
    EXPECT_TRUE(engine::is_backend_available(engine::Backend::Cpu));

    std::vector<engine::DeviceInfo> devices;
    const engine::Status status = engine::query_cuda_devices(devices);

#if ENGINE_HAS_CUDA
    EXPECT_TRUE(engine::is_cuda_compiled());
    if (status.ok()) {
        EXPECT_FALSE(devices.empty());
        EXPECT_TRUE(engine::is_backend_available(engine::Backend::CudaBaseline));
    } else {
        EXPECT_TRUE(devices.empty());
        EXPECT_FALSE(engine::is_backend_available(engine::Backend::CudaBaseline));
    }
#else
    EXPECT_FALSE(engine::is_cuda_compiled());
    EXPECT_EQ(status.code, engine::StatusCode::BackendUnavailable);
    EXPECT_TRUE(devices.empty());
    EXPECT_FALSE(engine::is_backend_available(engine::Backend::CudaBaseline));
    EXPECT_FALSE(engine::is_backend_available(engine::Backend::CudaOptimized));
#endif
}

TEST(ProcessorDispatchTest, ValidatesInputsAndHandlesUnimplementedOpsCleanly) {
    engine::ImageBuffer empty_input;
    engine::ImageBuffer output;
    EXPECT_EQ(engine::process_image(empty_input, output, engine::Operation::Grayscale,
                                    engine::Backend::Cpu)
                  .code,
              engine::StatusCode::InvalidArgument);

    engine::ImageBuffer valid_input;
    ASSERT_TRUE(engine::ImageBuffer::create(4, 4, 3, valid_input).ok());

    const engine::Status cpu_grayscale = engine::process_image(
        valid_input, output, engine::Operation::Grayscale, engine::Backend::Cpu);
    EXPECT_TRUE(cpu_grayscale.ok()) << cpu_grayscale.message;

    const engine::Status cpu_sobel = engine::process_image(
        valid_input, output, engine::Operation::Sobel, engine::Backend::Cpu);
    EXPECT_TRUE(cpu_sobel.ok()) << cpu_sobel.message;
    EXPECT_EQ(output.channels, 1);

    engine::ImageBuffer gray_input;
    ASSERT_TRUE(engine::ImageBuffer::create(4, 4, 1, gray_input).ok());

    const engine::Status opt_status = engine::process_image(
        gray_input, output, engine::Operation::Grayscale, engine::Backend::CudaOptimized);
    if (engine::is_backend_available(engine::Backend::CudaOptimized)) {
        EXPECT_EQ(opt_status.code, engine::StatusCode::NotImplemented);
        const engine::Status opt_bgr_status = engine::process_image(
            valid_input, output, engine::Operation::Grayscale, engine::Backend::CudaOptimized);
        EXPECT_TRUE(opt_bgr_status.ok()) << opt_bgr_status.message;
        EXPECT_EQ(output.channels, 1);
    } else {
        EXPECT_EQ(opt_status.code, engine::StatusCode::BackendUnavailable);
    }

    const engine::Status sep_unsupported = engine::process_image(
        valid_input, output, engine::Operation::Sobel, engine::Backend::CudaSeparable);
    if (engine::is_backend_available(engine::Backend::CudaSeparable)) {
        EXPECT_EQ(sep_unsupported.code, engine::StatusCode::NotImplemented);
        const engine::Status sep_blur = engine::process_image(
            valid_input, output, engine::Operation::GaussianBlur, engine::Backend::CudaSeparable);
        EXPECT_TRUE(sep_blur.ok()) << sep_blur.message;
        EXPECT_EQ(output.channels, 3);
    } else {
        EXPECT_EQ(sep_unsupported.code, engine::StatusCode::BackendUnavailable);
    }

    const engine::Status shared_unsupported = engine::process_image(
        valid_input, output, engine::Operation::Sobel, engine::Backend::CudaShared);
    if (engine::is_backend_available(engine::Backend::CudaShared)) {
        EXPECT_EQ(shared_unsupported.code, engine::StatusCode::NotImplemented);
        const engine::Status shared_blur = engine::process_image(
            valid_input, output, engine::Operation::GaussianBlur, engine::Backend::CudaShared);
        EXPECT_TRUE(shared_blur.ok()) << shared_blur.message;
        EXPECT_EQ(output.channels, 3);
    } else {
        EXPECT_EQ(shared_unsupported.code, engine::StatusCode::BackendUnavailable);
    }

    const engine::Status sobel_shared_unsupported = engine::process_image(
        valid_input, output, engine::Operation::GaussianBlur, engine::Backend::CudaSobelShared);
    if (engine::is_backend_available(engine::Backend::CudaSobelShared)) {
        EXPECT_EQ(sobel_shared_unsupported.code, engine::StatusCode::NotImplemented);
        const engine::Status sobel_shared_ok = engine::process_image(
            valid_input, output, engine::Operation::Sobel, engine::Backend::CudaSobelShared);
        EXPECT_TRUE(sobel_shared_ok.ok()) << sobel_shared_ok.message;
        EXPECT_EQ(output.channels, 1);
    } else {
        EXPECT_EQ(sobel_shared_unsupported.code, engine::StatusCode::BackendUnavailable);
    }

    const engine::Status sharp_opt_unsupported = engine::process_image(
        valid_input, output, engine::Operation::GaussianBlur, engine::Backend::CudaSharpOpt);
    if (engine::is_backend_available(engine::Backend::CudaSharpOpt)) {
        EXPECT_EQ(sharp_opt_unsupported.code, engine::StatusCode::NotImplemented);
        const engine::Status sharp_opt_ok = engine::process_image(
            valid_input, output, engine::Operation::Sharpen, engine::Backend::CudaSharpOpt);
        EXPECT_TRUE(sharp_opt_ok.ok()) << sharp_opt_ok.message;
        EXPECT_EQ(output.channels, 3);
    } else {
        EXPECT_EQ(sharp_opt_unsupported.code, engine::StatusCode::BackendUnavailable);
    }

    const engine::Status pipeline_unsupported = engine::process_image(
        valid_input, output, engine::Operation::GaussianBlur, engine::Backend::CudaPipeline);
    if (engine::is_backend_available(engine::Backend::CudaPipeline)) {
        EXPECT_EQ(pipeline_unsupported.code, engine::StatusCode::NotImplemented);
        const engine::Status pipeline_ok = engine::process_image(
            valid_input,
            output,
            engine::Operation::GrayscaleBrightnessContrast,
            engine::Backend::CudaPipeline);
        EXPECT_TRUE(pipeline_ok.ok()) << pipeline_ok.message;
        EXPECT_EQ(output.channels, 1);
    } else {
        EXPECT_EQ(pipeline_unsupported.code, engine::StatusCode::BackendUnavailable);
    }

    const engine::Status hist_op_status = engine::process_image(
        valid_input, output, engine::Operation::Histogram, engine::Backend::CudaHistogramAdvanced);
    EXPECT_EQ(hist_op_status.code, engine::StatusCode::NotImplemented);

    for (const auto hist_backend : {engine::Backend::CudaHistogramBaseline,
                                    engine::Backend::CudaHistogramOpt,
                                    engine::Backend::CudaHistogramAdvanced}) {
        const engine::Status mismatch_status = engine::process_image(
            valid_input, output, engine::Operation::Grayscale, hist_backend);
        if (engine::is_backend_available(hist_backend)) {
            EXPECT_EQ(mismatch_status.code, engine::StatusCode::NotImplemented);
        } else {
            EXPECT_EQ(mismatch_status.code, engine::StatusCode::BackendUnavailable);
        }
    }

    for (const auto conv_backend : {engine::Backend::CudaConvolutionBaseline,
                                    engine::Backend::CudaConvolutionShared}) {
        const engine::Status conv_mismatch = engine::process_image(
            valid_input, output, engine::Operation::Grayscale, conv_backend);
        if (engine::is_backend_available(conv_backend)) {
            EXPECT_EQ(conv_mismatch.code, engine::StatusCode::NotImplemented);
        } else {
            EXPECT_EQ(conv_mismatch.code, engine::StatusCode::BackendUnavailable);
        }
    }

    engine::ConvolutionKernel conv_k;
    ASSERT_TRUE(engine::make_identity_kernel(3, 3, conv_k).ok());
    engine::FilterConfig conv_cfg;
    conv_cfg.conv_kernel_width = 3;
    conv_cfg.conv_kernel_height = 3;
    conv_cfg.conv_kernel = conv_k.weights;
    const engine::Status conv_cpu_ok = engine::process_image(
        valid_input, output, engine::Operation::Convolution, engine::Backend::Cpu, conv_cfg);
    EXPECT_TRUE(conv_cpu_ok.ok()) << conv_cpu_ok.message;
    EXPECT_EQ(output.data, valid_input.data);

    for (const auto resize_backend :
         {engine::Backend::CudaResizeBaseline, engine::Backend::CudaResizeOpt}) {
        const engine::Status resize_mismatch = engine::process_image(
            valid_input, output, engine::Operation::Grayscale, resize_backend);
        if (engine::is_backend_available(resize_backend)) {
            EXPECT_EQ(resize_mismatch.code, engine::StatusCode::NotImplemented);
        } else {
            EXPECT_EQ(resize_mismatch.code, engine::StatusCode::BackendUnavailable);
        }
    }

    engine::FilterConfig resize_cfg;
    resize_cfg.resize_width = 8;
    resize_cfg.resize_height = 6;
    resize_cfg.resize_interpolation = engine::InterpolationMode::Bilinear;
    const engine::Status resize_cpu_ok = engine::process_image(
        valid_input, output, engine::Operation::Resize, engine::Backend::Cpu, resize_cfg);
    EXPECT_TRUE(resize_cpu_ok.ok()) << resize_cpu_ok.message;
    EXPECT_EQ(output.width, 8);
    EXPECT_EQ(output.height, 6);
    EXPECT_EQ(output.channels, 3);

#if !ENGINE_HAS_CUDA
    const engine::Status cuda_status = engine::process_image(
        valid_input, output, engine::Operation::Grayscale, engine::Backend::CudaBaseline);
    EXPECT_EQ(cuda_status.code, engine::StatusCode::BackendUnavailable);
    const engine::Status cuda_scan_status = engine::process_image(
        valid_input, output, engine::Operation::Scan, engine::Backend::CudaScanOpt);
    EXPECT_EQ(cuda_scan_status.code, engine::StatusCode::NotImplemented);
    const engine::Status cuda_hist_status = engine::process_image(
        valid_input, output, engine::Operation::Histogram, engine::Backend::CudaHistogramOpt);
    EXPECT_EQ(cuda_hist_status.code, engine::StatusCode::NotImplemented);
#endif
}

TEST(EnumParsingTest, ParsesValidStringsAndRejectsUnknown) {
    EXPECT_EQ(engine::parse_backend("cpu"), engine::Backend::Cpu);
    EXPECT_EQ(engine::parse_backend("cuda-baseline"), engine::Backend::CudaBaseline);
    EXPECT_EQ(engine::parse_backend("cuda-opt"), engine::Backend::CudaOptimized);
    EXPECT_EQ(engine::parse_backend("cuda-sep"), engine::Backend::CudaSeparable);
    EXPECT_EQ(engine::parse_backend("cuda-separable"), engine::Backend::CudaSeparable);
    EXPECT_EQ(engine::parse_backend("cuda-shared"), engine::Backend::CudaShared);
    EXPECT_EQ(engine::parse_backend("cuda-opt-shared"), engine::Backend::CudaShared);
    EXPECT_EQ(engine::to_string(engine::Backend::CudaShared), "cuda-shared");
    EXPECT_EQ(engine::parse_backend("cuda-sobel-shared"), engine::Backend::CudaSobelShared);
    EXPECT_EQ(engine::to_string(engine::Backend::CudaSobelShared), "cuda-sobel-shared");
    EXPECT_EQ(engine::parse_backend("cuda-sharp-opt"), engine::Backend::CudaSharpOpt);
    EXPECT_EQ(engine::parse_backend("cuda-sharpen-opt"), engine::Backend::CudaSharpOpt);
    EXPECT_EQ(engine::to_string(engine::Backend::CudaSharpOpt), "cuda-sharp-opt");
    EXPECT_EQ(engine::parse_backend("cuda-pipeline"), engine::Backend::CudaPipeline);
    EXPECT_EQ(engine::parse_backend("cuda-fused"), engine::Backend::CudaPipeline);
    EXPECT_EQ(engine::to_string(engine::Backend::CudaPipeline), "cuda-pipeline");
    EXPECT_EQ(engine::parse_backend("cuda-matmul-opt"), engine::Backend::CudaMatmulOpt);
    EXPECT_EQ(engine::parse_backend("cuda-matmul-tiled"), engine::Backend::CudaMatmulOpt);
    EXPECT_EQ(engine::to_string(engine::Backend::CudaMatmulOpt), "cuda-matmul-opt");
    EXPECT_EQ(engine::parse_backend("cuda-scan-baseline"), engine::Backend::CudaScanBaseline);
    EXPECT_EQ(engine::to_string(engine::Backend::CudaScanBaseline), "cuda-scan-baseline");
    EXPECT_EQ(engine::parse_backend("cuda-scan-opt"), engine::Backend::CudaScanOpt);
    EXPECT_EQ(engine::parse_backend("cuda-scan-optimized"), engine::Backend::CudaScanOpt);
    EXPECT_EQ(engine::to_string(engine::Backend::CudaScanOpt), "cuda-scan-opt");
    EXPECT_EQ(engine::parse_backend("cuda-histogram-baseline"),
              engine::Backend::CudaHistogramBaseline);
    EXPECT_EQ(engine::to_string(engine::Backend::CudaHistogramBaseline),
              "cuda-histogram-baseline");
    EXPECT_EQ(engine::parse_backend("cuda-histogram-opt"), engine::Backend::CudaHistogramOpt);
    EXPECT_EQ(engine::parse_backend("cuda-histogram-optimized"),
              engine::Backend::CudaHistogramOpt);
    EXPECT_EQ(engine::parse_backend("cuda-histogram-shared"), engine::Backend::CudaHistogramOpt);
    EXPECT_EQ(engine::to_string(engine::Backend::CudaHistogramOpt), "cuda-histogram-opt");
    EXPECT_EQ(engine::parse_backend("cuda-histogram-advanced"),
              engine::Backend::CudaHistogramAdvanced);
    EXPECT_EQ(engine::parse_backend("cuda-histogram-adv"),
              engine::Backend::CudaHistogramAdvanced);
    EXPECT_EQ(engine::to_string(engine::Backend::CudaHistogramAdvanced),
              "cuda-histogram-advanced");
    EXPECT_EQ(engine::parse_backend("cuda-convolution-baseline"),
              engine::Backend::CudaConvolutionBaseline);
    EXPECT_EQ(engine::to_string(engine::Backend::CudaConvolutionBaseline),
              "cuda-convolution-baseline");
    EXPECT_EQ(engine::parse_backend("cuda-convolution-shared"),
              engine::Backend::CudaConvolutionShared);
    EXPECT_EQ(engine::parse_backend("cuda-conv-shared"),
              engine::Backend::CudaConvolutionShared);
    EXPECT_EQ(engine::to_string(engine::Backend::CudaConvolutionShared),
              "cuda-convolution-shared");
    EXPECT_FALSE(engine::parse_backend("metal").has_value());

    EXPECT_EQ(engine::parse_gaussian_tile("auto"), engine::GaussianTileConfig::Auto);
    EXPECT_EQ(engine::parse_gaussian_tile("16x16"), engine::GaussianTileConfig::Tile16x16);
    EXPECT_EQ(engine::parse_gaussian_tile("32x8"), engine::GaussianTileConfig::Tile32x8);
    EXPECT_EQ(engine::parse_gaussian_tile("32x16"), engine::GaussianTileConfig::Tile32x16);
    EXPECT_EQ(engine::to_string(engine::GaussianTileConfig::Auto), "auto");
    EXPECT_EQ(engine::to_string(engine::GaussianTileConfig::Tile16x16), "16x16");
    EXPECT_EQ(engine::to_string(engine::GaussianTileConfig::Tile32x8), "32x8");
    EXPECT_EQ(engine::to_string(engine::GaussianTileConfig::Tile32x16), "32x16");
    EXPECT_FALSE(engine::parse_gaussian_tile("64x4").has_value());

    EXPECT_EQ(engine::parse_operation("grayscale"), engine::Operation::Grayscale);
    EXPECT_EQ(engine::parse_operation("sobel"), engine::Operation::Sobel);
    EXPECT_EQ(engine::parse_operation("grayscale-brightness-contrast"),
              engine::Operation::GrayscaleBrightnessContrast);
    EXPECT_EQ(engine::parse_operation("grayscale+brightness-contrast"),
              engine::Operation::GrayscaleBrightnessContrast);
    EXPECT_EQ(engine::parse_operation("gray-bc"),
              engine::Operation::GrayscaleBrightnessContrast);
    EXPECT_EQ(engine::to_string(engine::Operation::GrayscaleBrightnessContrast),
              "grayscale-brightness-contrast");
    EXPECT_EQ(engine::parse_operation("reduction"), engine::Operation::Reduction);
    EXPECT_EQ(engine::parse_operation("reduce"), engine::Operation::Reduction);
    EXPECT_EQ(engine::parse_operation("parallel-reduction"), engine::Operation::Reduction);
    EXPECT_EQ(engine::to_string(engine::Operation::Reduction), "reduction");
    EXPECT_EQ(engine::parse_operation("matmul"), engine::Operation::MatrixMultiply);
    EXPECT_EQ(engine::parse_operation("matrix-multiply"), engine::Operation::MatrixMultiply);
    EXPECT_EQ(engine::parse_operation("gemm"), engine::Operation::MatrixMultiply);
    EXPECT_EQ(engine::to_string(engine::Operation::MatrixMultiply), "matmul");
    EXPECT_EQ(engine::parse_operation("scan"), engine::Operation::Scan);
    EXPECT_EQ(engine::parse_operation("prefix-sum"), engine::Operation::Scan);
    EXPECT_EQ(engine::parse_operation("inclusive-scan"), engine::Operation::Scan);
    EXPECT_EQ(engine::to_string(engine::Operation::Scan), "scan");
    EXPECT_EQ(engine::parse_operation("histogram"), engine::Operation::Histogram);
    EXPECT_EQ(engine::parse_operation("hist"), engine::Operation::Histogram);
    EXPECT_EQ(engine::to_string(engine::Operation::Histogram), "histogram");
    EXPECT_EQ(engine::parse_operation("convolution"), engine::Operation::Convolution);
    EXPECT_EQ(engine::parse_operation("conv"), engine::Operation::Convolution);
    EXPECT_EQ(engine::parse_operation("conv2d"), engine::Operation::Convolution);
    EXPECT_EQ(engine::to_string(engine::Operation::Convolution), "convolution");
    EXPECT_EQ(engine::parse_backend("cuda-resize-baseline"),
              engine::Backend::CudaResizeBaseline);
    EXPECT_EQ(engine::to_string(engine::Backend::CudaResizeBaseline),
              "cuda-resize-baseline");
    EXPECT_EQ(engine::parse_backend("cuda-resize-opt"), engine::Backend::CudaResizeOpt);
    EXPECT_EQ(engine::parse_backend("cuda-resize-optimized"), engine::Backend::CudaResizeOpt);
    EXPECT_EQ(engine::to_string(engine::Backend::CudaResizeOpt), "cuda-resize-opt");
    EXPECT_EQ(engine::parse_operation("resize"), engine::Operation::Resize);
    EXPECT_EQ(engine::parse_operation("scale"), engine::Operation::Resize);
    EXPECT_EQ(engine::to_string(engine::Operation::Resize), "resize");
    EXPECT_FALSE(engine::parse_operation("sepia").has_value());
}

}  // namespace
