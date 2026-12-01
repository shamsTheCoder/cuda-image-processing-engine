#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "cuda/include/cuda_check.cuh"
#include "cuda/include/scan_hierarchy.cuh"
#include "engine/types.hpp"

namespace engine::cuda {

namespace {

constexpr int kBaselineScanBlockSize = 256;
constexpr long long kMinInt32 = -2147483648LL;
constexpr long long kMaxInt32 = 2147483647LL;

// Stage 1 / Stage 2 shared-memory Hillis-Steele inclusive scan kernel.
// Template handles both Level 0 (int32_t input -> long long local64) and
// higher hierarchy levels (long long block totals -> long long scanned totals).
template <typename InputT>
__global__ void scan_baseline_block_kernel(const InputT* __restrict__ input,
                                           long long* __restrict__ local_out,
                                           long long* __restrict__ block_totals,
                                           std::size_t n) {
    __shared__ long long sdata[kBaselineScanBlockSize];

    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(tid);

    sdata[tid] = (gid < n) ? static_cast<long long>(input[gid]) : 0LL;
    __syncthreads();

    for (int offset = 1; offset < kBaselineScanBlockSize; offset <<= 1) {
        const long long shifted = (tid >= offset) ? sdata[tid - offset] : 0LL;
        __syncthreads();
        sdata[tid] += shifted;
        __syncthreads();
    }

    if (gid < n) {
        local_out[gid] = sdata[tid];
    }
    if (tid == kBaselineScanBlockSize - 1) {
        block_totals[blockIdx.x] = sdata[tid];
    }
}

__global__ void scan_add_offsets64_kernel(const long long* __restrict__ block_offsets,
                                          long long* __restrict__ data,
                                          std::size_t n) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (gid >= n || blockIdx.x == 0) {
        return;
    }
    data[gid] += block_offsets[blockIdx.x - 1];
}

__global__ void scan_baseline_add_and_narrow_kernel(
    const long long* __restrict__ local_in,
    const long long* __restrict__ block_offsets,
    std::int32_t* __restrict__ output,
    int* __restrict__ overflow_flag,
    std::size_t n) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (gid >= n) {
        return;
    }

    const long long offset =
        (blockIdx.x == 0 || block_offsets == nullptr) ? 0LL : block_offsets[blockIdx.x - 1];
    const long long sum = local_in[gid] + offset;
    if (sum < kMinInt32 || sum > kMaxInt32) {
        atomicExch(overflow_flag, 1);
        output[gid] = 0;
    } else {
        output[gid] = static_cast<std::int32_t>(sum);
    }
}

}  // namespace

std::size_t scan_baseline_scratch64_required(std::size_t count) {
    return build_scan_hierarchy_plan(count, kBaselineScanBlockSize).total_scratch64_elems;
}

Status launch_inclusive_scan_baseline(const std::int32_t* d_input,
                                      long long* d_local64,
                                      long long* d_scratch64,
                                      std::int32_t* d_output,
                                      int* d_overflow_flag,
                                      std::size_t count,
                                      cudaStream_t stream = nullptr) {
    if (count == 0) {
        return Status::Ok();
    }
    if (d_input == nullptr || d_local64 == nullptr || d_scratch64 == nullptr ||
        d_output == nullptr || d_overflow_flag == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Invalid device pointers for baseline CUDA scan.");
    }

    const ScanHierarchyPlan plan =
        build_scan_hierarchy_plan(count, kBaselineScanBlockSize);

    // Stage 1 + 2 up-sweep: block-local scans producing per-block totals.
    for (std::size_t lvl = 0; lvl < plan.levels.size(); ++lvl) {
        const ScanLevelPlan& cur = plan.levels[lvl];
        if (lvl == 0) {
            scan_baseline_block_kernel<std::int32_t><<<
                static_cast<unsigned int>(cur.block_count),
                static_cast<unsigned int>(kBaselineScanBlockSize),
                0,
                stream>>>(d_input, d_local64, d_scratch64 + cur.totals_offset, cur.element_count);
        } else {
            const ScanLevelPlan& prev = plan.levels[lvl - 1];
            scan_baseline_block_kernel<long long><<<
                static_cast<unsigned int>(cur.block_count),
                static_cast<unsigned int>(kBaselineScanBlockSize),
                0,
                stream>>>(d_scratch64 + prev.totals_offset,
                          d_scratch64 + cur.local_offset,
                          d_scratch64 + cur.totals_offset,
                          cur.element_count);
        }
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }

    // Stage 2 down-sweep: propagate scanned offsets into intermediate levels.
    for (std::size_t idx = plan.levels.size(); idx > 2; --idx) {
        const std::size_t lvl = idx - 2;  // Levels size-2 down to 1.
        const ScanLevelPlan& cur = plan.levels[lvl];
        const ScanLevelPlan& child = plan.levels[lvl + 1];
        scan_add_offsets64_kernel<<<
            static_cast<unsigned int>(cur.block_count),
            static_cast<unsigned int>(kBaselineScanBlockSize),
            0,
            stream>>>(d_scratch64 + child.local_offset,
                      d_scratch64 + cur.local_offset,
                      cur.element_count);
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }

    // Stage 3: add block offsets to level 0, check int32_t bounds, write output.
    const long long* d_lvl0_offsets =
        (plan.levels.size() > 1) ? (d_scratch64 + plan.levels[1].local_offset) : nullptr;
    scan_baseline_add_and_narrow_kernel<<<
        static_cast<unsigned int>(plan.levels[0].block_count),
        static_cast<unsigned int>(kBaselineScanBlockSize),
        0,
        stream>>>(d_local64, d_lvl0_offsets, d_output, d_overflow_flag, count);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    return Status::Ok();
}

}  // namespace engine::cuda
