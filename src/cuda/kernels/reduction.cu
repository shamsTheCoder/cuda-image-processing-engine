#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "cuda/include/cuda_check.cuh"
#include "engine/types.hpp"

namespace engine::cuda {

namespace {

constexpr int kBaselineBlockSize = 256;
constexpr int kOptBlockSize = 256;
constexpr int kWarpSize = 32;
constexpr int kOptWarpsPerBlock = kOptBlockSize / kWarpSize;
constexpr std::size_t kMaxOptGridBlocks = 1024;

// Baseline tree reduction in shared memory: one element loaded per thread,
// sequential addressing to avoid bank conflicts, and explicit __syncthreads()
// across every tree level down to stride == 1.
__global__ void reduce_sum_baseline_kernel(const float* __restrict__ input,
                                           float* __restrict__ block_sums,
                                           std::size_t n) {
    __shared__ float sdata[kBaselineBlockSize];

    const unsigned int tid = threadIdx.x;
    const std::size_t global_idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(tid);

    sdata[tid] = (global_idx < n) ? input[global_idx] : 0.0f;
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_sums[blockIdx.x] = sdata[0];
    }
}

__device__ inline float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ inline void block_reduce_write(float local_sum, float* __restrict__ block_sums) {
    __shared__ float warp_sums[kOptWarpsPerBlock];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWarpSize - 1);
    const int warp_id = tid >> 5;

    const float warp_val = warp_reduce_sum(local_sum);
    if (lane == 0) {
        warp_sums[warp_id] = warp_val;
    }
    __syncthreads();

    // Only warp 0 participates in combining the 8 per-warp partial sums.
    // All 32 lanes of warp 0 remain converged under the full 0xFFFFFFFFu mask.
    if (warp_id == 0) {
        float final_val = (tid < kOptWarpsPerBlock) ? warp_sums[tid] : 0.0f;
        final_val = warp_reduce_sum(final_val);
        if (tid == 0) {
            block_sums[blockIdx.x] = final_val;
        }
    }
}

// Optimized reduction for 16-byte aligned pointers: vectorized float4 grid-stride
// accumulation in registers followed by warp-shuffle block reduction.
__global__ void reduce_sum_opt_vec4_kernel(const float* __restrict__ input,
                                           float* __restrict__ block_sums,
                                           std::size_t n) {
    const std::size_t vec4_count = n >> 2;
    const std::size_t global_tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t grid_stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);

    const float4* __restrict__ in4 = reinterpret_cast<const float4*>(input);
    float local_sum = 0.0f;
    for (std::size_t i = global_tid; i < vec4_count; i += grid_stride) {
        const float4 v = in4[i];
        local_sum += (v.x + v.y) + (v.z + v.w);
    }

    const std::size_t tail_idx = (vec4_count << 2) + global_tid;
    if (tail_idx < n) {
        local_sum += input[tail_idx];
    }

    block_reduce_write(local_sum, block_sums);
}

// Scalar grid-stride fallback used when input is not 16-byte aligned.
__global__ void reduce_sum_opt_scalar_kernel(const float* __restrict__ input,
                                             float* __restrict__ block_sums,
                                             std::size_t n) {
    const std::size_t global_tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t grid_stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);

    float local_sum = 0.0f;
    for (std::size_t i = global_tid; i < n; i += grid_stride) {
        local_sum += input[i];
    }

    block_reduce_write(local_sum, block_sums);
}

inline bool is_sixteen_byte_aligned(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & static_cast<std::uintptr_t>(15u)) == 0u;
}

}  // namespace

std::size_t reduction_baseline_stage1_blocks(std::size_t count) {
    if (count == 0) {
        return 0;
    }
    return (count + static_cast<std::size_t>(kBaselineBlockSize) - 1u) /
           static_cast<std::size_t>(kBaselineBlockSize);
}

std::size_t reduction_opt_stage1_blocks(std::size_t count) {
    if (count == 0) {
        return 0;
    }
    const std::size_t vec4_count = count >> 2;
    const std::size_t work_items = (vec4_count > 0) ? vec4_count : count;
    const std::size_t blocks =
        (work_items + static_cast<std::size_t>(kOptBlockSize) - 1u) /
        static_cast<std::size_t>(kOptBlockSize);
    return std::min(blocks, kMaxOptGridBlocks);
}

Status launch_reduce_sum_baseline(const float* d_input,
                                  float* d_scratch_a,
                                  float* d_scratch_b,
                                  std::size_t count,
                                  const float** out_device_result,
                                  cudaStream_t stream = nullptr) {
    if (d_input == nullptr || d_scratch_a == nullptr || count == 0 ||
        out_device_result == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Invalid device pointers or count for baseline CUDA reduction.");
    }
    if (reduction_baseline_stage1_blocks(count) > 1 && d_scratch_b == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Second scratch buffer required for multi-stage baseline reduction.");
    }

    std::size_t current_n = count;
    const float* current_in = d_input;
    float* buffers[2] = {d_scratch_a, d_scratch_b};
    int stage = 0;

    while (true) {
        const std::size_t blocks = reduction_baseline_stage1_blocks(current_n);
        float* current_out = buffers[stage & 1];
        reduce_sum_baseline_kernel<<<static_cast<unsigned int>(blocks),
                                     static_cast<unsigned int>(kBaselineBlockSize),
                                     0,
                                     stream>>>(current_in, current_out, current_n);
        CUDA_RETURN_IF_ERROR(cudaGetLastError());

        if (blocks <= 1) {
            *out_device_result = current_out;
            return Status::Ok();
        }

        current_in = current_out;
        current_n = blocks;
        ++stage;
    }
}

Status launch_reduce_sum_opt(const float* d_input,
                             float* d_scratch_a,
                             float* d_scratch_b,
                             std::size_t count,
                             const float** out_device_result,
                             cudaStream_t stream = nullptr) {
    if (d_input == nullptr || d_scratch_a == nullptr || count == 0 ||
        out_device_result == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Invalid device pointers or count for optimized CUDA reduction.");
    }
    if (reduction_opt_stage1_blocks(count) > 1 && d_scratch_b == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Second scratch buffer required for multi-stage optimized reduction.");
    }

    std::size_t current_n = count;
    const float* current_in = d_input;
    float* buffers[2] = {d_scratch_a, d_scratch_b};
    int stage = 0;

    while (true) {
        const std::size_t blocks = reduction_opt_stage1_blocks(current_n);
        float* current_out = buffers[stage & 1];
        if (is_sixteen_byte_aligned(current_in)) {
            reduce_sum_opt_vec4_kernel<<<static_cast<unsigned int>(blocks),
                                         static_cast<unsigned int>(kOptBlockSize),
                                         0,
                                         stream>>>(current_in, current_out, current_n);
        } else {
            reduce_sum_opt_scalar_kernel<<<static_cast<unsigned int>(blocks),
                                           static_cast<unsigned int>(kOptBlockSize),
                                           0,
                                           stream>>>(current_in, current_out, current_n);
        }
        CUDA_RETURN_IF_ERROR(cudaGetLastError());

        if (blocks <= 1) {
            *out_device_result = current_out;
            return Status::Ok();
        }

        current_in = current_out;
        current_n = blocks;
        ++stage;
    }
}

}  // namespace engine::cuda
