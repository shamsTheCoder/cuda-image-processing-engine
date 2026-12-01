#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "cuda/include/cuda_check.cuh"
#include "engine/types.hpp"

namespace engine::cuda {

namespace {

// 256 threads per block matches the 256 histogram bins 1-to-1 so cooperative
// shared-memory initialization and global bin merging need no extra loops.
constexpr int kOptHistogramBlockSize = 256;
constexpr int kOptHistogramBins = 256;
constexpr std::size_t kMaxOptHistogramGridBlocks = 512;

__global__ void histogram_opt_shared_kernel(const std::uint8_t* __restrict__ input,
                                            unsigned long long* __restrict__ global_bins,
                                            std::size_t n) {
    __shared__ unsigned long long s_hist[kOptHistogramBins];

    const int tid = static_cast<int>(threadIdx.x);
    s_hist[tid] = 0ULL;
    __syncthreads();

    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(tid);
    const std::size_t grid_stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);

    // Every thread executes all loop bounds and reaches the final barrier cleanly.
    for (std::size_t i = gid; i < n; i += grid_stride) {
        const unsigned int bin = static_cast<unsigned int>(input[i]);
        atomicAdd(&s_hist[bin], 1ULL);
    }
    __syncthreads();

    const unsigned long long local_count = s_hist[tid];
    if (local_count > 0ULL) {
        atomicAdd(&global_bins[tid], local_count);
    }
}

}  // namespace

Status launch_histogram_opt(const std::uint8_t* d_input,
                            unsigned long long* d_bins,
                            std::size_t count,
                            cudaStream_t stream = nullptr) {
    if (d_bins == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Invalid histogram output device pointer.");
    }

    CUDA_RETURN_IF_ERROR(cudaMemsetAsync(
        d_bins,
        0,
        static_cast<std::size_t>(kOptHistogramBins) * sizeof(unsigned long long),
        stream));

    if (count == 0) {
        return Status::Ok();
    }
    if (d_input == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Invalid histogram input device pointer when count > 0.");
    }

    const std::size_t raw_blocks =
        (count + static_cast<std::size_t>(kOptHistogramBlockSize) - 1u) /
        static_cast<std::size_t>(kOptHistogramBlockSize);
    const std::size_t grid_blocks = std::min(raw_blocks, kMaxOptHistogramGridBlocks);

    histogram_opt_shared_kernel<<<static_cast<unsigned int>(grid_blocks),
                                  static_cast<unsigned int>(kOptHistogramBlockSize),
                                  0,
                                  stream>>>(d_input, d_bins, count);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    return Status::Ok();
}

}  // namespace engine::cuda
