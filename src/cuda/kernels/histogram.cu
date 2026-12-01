#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "cuda/include/cuda_check.cuh"
#include "engine/types.hpp"

namespace engine::cuda {

namespace {

constexpr int kBaselineHistogramBlockSize = 256;
constexpr std::size_t kBaselineHistogramBins = 256;
constexpr std::size_t kMaxBaselineGridBlocks = 262144;

// Baseline global-memory histogram kernel using direct 64-bit atomic additions.
__global__ void histogram_baseline_kernel(const std::uint8_t* __restrict__ input,
                                          unsigned long long* __restrict__ bins,
                                          std::size_t n) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t grid_stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);

    for (std::size_t i = gid; i < n; i += grid_stride) {
        atomicAdd(&bins[input[i]], 1ULL);
    }
}

}  // namespace

Status launch_histogram_baseline(const std::uint8_t* d_input,
                                 unsigned long long* d_bins,
                                 std::size_t count,
                                 cudaStream_t stream = nullptr) {
    if (d_bins == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Invalid histogram output device pointer.");
    }

    CUDA_RETURN_IF_ERROR(cudaMemsetAsync(
        d_bins, 0, kBaselineHistogramBins * sizeof(unsigned long long), stream));

    if (count == 0) {
        return Status::Ok();
    }
    if (d_input == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Invalid histogram input device pointer when count > 0.");
    }

    const std::size_t raw_blocks =
        (count + static_cast<std::size_t>(kBaselineHistogramBlockSize) - 1u) /
        static_cast<std::size_t>(kBaselineHistogramBlockSize);
    const std::size_t grid_blocks = std::min(raw_blocks, kMaxBaselineGridBlocks);

    histogram_baseline_kernel<<<static_cast<unsigned int>(grid_blocks),
                                static_cast<unsigned int>(kBaselineHistogramBlockSize),
                                0,
                                stream>>>(d_input, d_bins, count);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    return Status::Ok();
}

}  // namespace engine::cuda
