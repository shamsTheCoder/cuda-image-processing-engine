#include <cuda_runtime.h>

#include <cstddef>

#include "cuda/include/cuda_check.cuh"
#include "engine/types.hpp"

namespace engine::cuda {

namespace {

constexpr int kMatmulBlockDim = 16;

// Baseline row-major GEMM: C(M x N) = A(M x K) * B(K x N).
// Each thread computes one output element by reading row `row` of A and
// column `col` of B directly from global memory.
__global__ void matmul_baseline_kernel(const float* __restrict__ a,
                                       const float* __restrict__ b,
                                       float* __restrict__ c,
                                       int m,
                                       int k,
                                       int n) {
    const int col = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) +
                    static_cast<int>(threadIdx.y);

    if (row >= m || col >= n) {
        return;
    }

    const std::size_t k_dim = static_cast<std::size_t>(k);
    const std::size_t n_dim = static_cast<std::size_t>(n);
    const std::size_t a_row_offset = static_cast<std::size_t>(row) * k_dim;

    float sum = 0.0f;
    for (int t = 0; t < k; ++t) {
        sum += a[a_row_offset + static_cast<std::size_t>(t)] *
               b[static_cast<std::size_t>(t) * n_dim + static_cast<std::size_t>(col)];
    }

    c[static_cast<std::size_t>(row) * n_dim + static_cast<std::size_t>(col)] = sum;
}

}  // namespace

Status launch_matmul_baseline(const float* d_a,
                              const float* d_b,
                              float* d_c,
                              int m,
                              int k,
                              int n,
                              cudaStream_t stream = nullptr) {
    if (d_a == nullptr || d_b == nullptr || d_c == nullptr || m <= 0 || k <= 0 || n <= 0) {
        return Status::Error(
            StatusCode::InvalidArgument,
            "Invalid device pointers or dimensions for baseline CUDA matrix multiplication.");
    }

    const dim3 block(kMatmulBlockDim, kMatmulBlockDim);
    const dim3 grid((n + kMatmulBlockDim - 1) / kMatmulBlockDim,
                    (m + kMatmulBlockDim - 1) / kMatmulBlockDim);

    matmul_baseline_kernel<<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, k, n);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::Ok();
}

}  // namespace engine::cuda
