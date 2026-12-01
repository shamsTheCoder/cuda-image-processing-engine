#include "engine/filter_kernels.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

namespace engine {

Status validate_gaussian_params(int kernel_size, float sigma) {
    if (kernel_size != 3 && kernel_size != 5 && kernel_size != 7) {
        return Status::Error(
            StatusCode::InvalidArgument,
            "Gaussian kernel size must be an odd integer in {3, 5, 7}.");
    }
    if (!std::isfinite(sigma) || sigma <= 0.0f) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Gaussian sigma must be a finite value greater than zero.");
    }
    return Status::Ok();
}

Status generate_gaussian_kernel_2d(int kernel_size,
                                   float sigma,
                                   std::vector<float>& out_weights) {
    const Status valid = validate_gaussian_params(kernel_size, sigma);
    if (!valid.ok()) {
        return valid;
    }

    const int radius = (kernel_size - 1) / 2;
    const double two_sigma_sq =
        2.0 * static_cast<double>(sigma) * static_cast<double>(sigma);

    std::vector<double> raw(static_cast<std::size_t>(kernel_size) *
                            static_cast<std::size_t>(kernel_size));
    double sum = 0.0;

    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            const double dist_sq = static_cast<double>(dx * dx + dy * dy);
            const double val = std::exp(-dist_sq / two_sigma_sq);
            const std::size_t idx =
                static_cast<std::size_t>(dy + radius) * static_cast<std::size_t>(kernel_size) +
                static_cast<std::size_t>(dx + radius);
            raw[idx] = val;
            sum += val;
        }
    }

    out_weights.resize(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        out_weights[i] = static_cast<float>(raw[i] / sum);
    }

    return Status::Ok();
}

Status generate_gaussian_kernel_1d(int kernel_size,
                                   float sigma,
                                   std::vector<float>& out_weights) {
    const Status valid = validate_gaussian_params(kernel_size, sigma);
    if (!valid.ok()) {
        return valid;
    }

    const int radius = (kernel_size - 1) / 2;
    const double two_sigma_sq =
        2.0 * static_cast<double>(sigma) * static_cast<double>(sigma);

    std::vector<double> raw(static_cast<std::size_t>(kernel_size));
    double sum = 0.0;

    for (int d = -radius; d <= radius; ++d) {
        const double val = std::exp(-static_cast<double>(d * d) / two_sigma_sq);
        raw[static_cast<std::size_t>(d + radius)] = val;
        sum += val;
    }

    out_weights.resize(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        out_weights[i] = static_cast<float>(raw[i] / sum);
    }

    return Status::Ok();
}

}  // namespace engine
