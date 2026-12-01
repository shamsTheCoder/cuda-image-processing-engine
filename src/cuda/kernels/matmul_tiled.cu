#include <cuda_runtime.h>

#include <cstddef>

#include "cuda/include/cuda_check.cuh"
#include "engine/types.hpp"

namespace engine::cuda {

namespace {

constexpr int kTileSize = 16;

// Shared-memory 16x16 tiled matrix multiplication:
// Loads kTileSize x kTileSize blocks of A and B cooperatively into fast on-chip
// shared memory with zero-padding for partial boundary tiles, keeping all threads
// synchronized around shared-memory writes and reuses.
__global__ void matmul_tiled_16x16_kernel(const float* __restrict__ a,
                                          const float* __restrict__ b,
                                          float* __restrict__ c,
                                          int m,
                                          int k,
                                          int n) {
    __shared__ float tile_a[kTileSize][kTileSize];
    __shared__ float tile_b[kTileSize][kTileSize];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int col = static_cast<int>(blockIdx.x) * kTileSize + tx;
    const int row = static_cast<int>(blockIdx.y) * kTileSize + ty;

    const std::size_t k_dim = static_cast<std::size_t>(k);
    const std::size_t n_dim = static_cast<std::size_t>(n);

    float acc = 0.0f;
    const int num_tiles = (k + kTileSize - 1) / kTileSize;

    for (int tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
        const int a_col = tile_idx * kTileSize + tx;
        if (row < m && a_col < k) {
            tile_a[ty][tx] =
                a[static_cast<std::size_t>(row) * k_dim + static_cast<std::size_t>(a_col)];
        } else {
            tile_a[ty][tx] = 0.0f;
        }

        const int b_row = tile_idx * kTileSize + ty;
        if (b_row < k && col < n) {
            tile_b[ty][tx] =
                b[static_cast<std::size_t>(b_row) * n_dim + static_cast<std::size_t>(col)];
        } else {
            tile_b[ty][tx] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int e = 0; e < kTileSize; ++e) {
            acc += tile_a[ty][e] * tile_b[e][tx];
        }

        __syncthreads();
    }

    if (row < m && col < n) {
        c[static_cast<std::size_t>(row) * n_dim + static_cast<std::size_t>(col)] = acc;
    }
}

}  // namespace

Status launch_matmul_tiled(const float* d_a,
                           const float* d_b,
                           float* d_c,
                           int m,
                           int k,
                           int n,
                           cudaStream_t stream = nullptr) {
    if (d_a == nullptr || d_b == nullptr || d_c == nullptr || m <= 0 || k <= 0 || n <= 0) {
        return Status::Error(
            StatusCode::InvalidArgument,
            "Invalid device pointers or dimensions for tiled CUDA matrix multiplication.");
    }

    const dim3 block(kTileSize, kTileSize);
    const dim3 grid((n + kTileSize - 1) / kTileSize,
                    (m + kTileSize - 1) / kTileSize);

    matmul_tiled_16x16_kernel<<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, k, n);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::Ok();
}

}  // namespace engine::cuda
