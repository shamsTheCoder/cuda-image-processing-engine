#include "engine/image_io.hpp"

#include <cstring>

#include <opencv2/imgcodecs.hpp>

namespace engine {

Status mat_to_image_buffer(const cv::Mat& mat, ImageBuffer& out_image) {
    if (mat.empty()) {
        return Status::Error(StatusCode::InvalidArgument, "Input cv::Mat is empty.");
    }
    if (mat.depth() != CV_8U) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Only 8-bit unsigned (CV_8U) images are supported.");
    }
    const int channels = mat.channels();
    if (channels != 1 && channels != 3 && channels != 4) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Only 1, 3, or 4 channel images are supported.");
    }

    const cv::Mat contiguous = mat.isContinuous() ? mat : mat.clone();
    Status status = ImageBuffer::create(contiguous.cols, contiguous.rows, channels, out_image);
    if (!status.ok()) {
        return status;
    }

    std::memcpy(out_image.data.data(), contiguous.data, out_image.byte_size());
    return Status::Ok();
}

Status image_buffer_to_mat(const ImageBuffer& image, cv::Mat& out_mat) {
    if (!image.is_valid()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "ImageBuffer is invalid or has mismatched byte size.");
    }

    const int cv_type = CV_8UC(image.channels);
    out_mat.create(image.height, image.width, cv_type);
    std::memcpy(out_mat.data, image.data.data(), image.byte_size());
    return Status::Ok();
}

Status load_image(const std::string& path, ImageBuffer& out_image) {
    if (path.empty()) {
        return Status::Error(StatusCode::InvalidArgument, "Input image path is empty.");
    }

    const cv::Mat mat = cv::imread(path, cv::IMREAD_UNCHANGED);
    if (mat.empty()) {
        return Status::Error(StatusCode::IoError,
                             "Failed to load image from path: " + path);
    }

    return mat_to_image_buffer(mat, out_image);
}

Status save_image(const std::string& path, const ImageBuffer& image) {
    if (path.empty()) {
        return Status::Error(StatusCode::InvalidArgument, "Output image path is empty.");
    }

    cv::Mat mat;
    Status status = image_buffer_to_mat(image, mat);
    if (!status.ok()) {
        return status;
    }

    if (!cv::imwrite(path, mat)) {
        return Status::Error(StatusCode::IoError,
                             "Failed to write image to path: " + path);
    }

    return Status::Ok();
}

}  // namespace engine
