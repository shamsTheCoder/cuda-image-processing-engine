#pragma once

#include <string>

#include <opencv2/core/mat.hpp>

#include "engine/types.hpp"

namespace engine {

// Loads an image from disk into an 8-bit contiguous ImageBuffer (1, 3, or 4 channels).
Status load_image(const std::string& path, ImageBuffer& out_image);

// Saves an ImageBuffer to disk using OpenCV imgcodecs.
Status save_image(const std::string& path, const ImageBuffer& image);

// Converts an 8-bit cv::Mat (CV_8UC1/3/4) into a contiguous ImageBuffer.
Status mat_to_image_buffer(const cv::Mat& mat, ImageBuffer& out_image);

// Wraps/copies an ImageBuffer into a cv::Mat of matching dimensions and channels.
Status image_buffer_to_mat(const ImageBuffer& image, cv::Mat& out_mat);

}  // namespace engine
