#pragma once

#include <vector>

#include "engine/types.hpp"

namespace engine {

// Validates Gaussian blur kernel parameters.
// Supported kernel sizes are odd integers 3, 5, and 7; sigma must be finite and > 0.
Status validate_gaussian_params(int kernel_size, float sigma);

// Generates a normalized row-major 2D Gaussian convolution kernel of size
// (kernel_size * kernel_size) whose weights sum to approximately 1.0.
Status generate_gaussian_kernel_2d(int kernel_size,
                                   float sigma,
                                   std::vector<float>& out_weights);

// Generates a normalized 1D Gaussian kernel of length kernel_size for
// separable horizontal + vertical convolution passes.
Status generate_gaussian_kernel_1d(int kernel_size,
                                   float sigma,
                                   std::vector<float>& out_weights);

}  // namespace engine
