#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "cuda/include/cuda_check.cuh"
#include "cuda/include/scan_hierarchy.cuh"
#include "engine/types.hpp"

namespace engine::cuda {

namespace {

constexpr int kOptScanThreads = 256;
constexpr int kOptWarpSize = 32;
constexpr int kOptWarpsPerBlock = kOptScanThreads / kOptWarpSize;  // 8
constexpr int kOptScanItemsPerBlock = kOptScanThreads * 4;         // 1024
constexpr long long kMinInt32 = -2147483648LL;
constexpr long long kMaxInt32 = 2147483647LL;

__device__ inline long long warp_inclusive_scan(long long val, int lane) {
    #pragma unroll
    for (int offset = 1; offset < kOptWarpSize; offset <<= 1) {
        const long long neighbor = __shfl_up_sync(0xFFFFFFFFu, val, offset);
        if (lane >= offset) {
            val += neighbor;
        }
    }
    return val;
}

__device__ inline long long block_scan_prefix_and_total(long long thread_sum,
                                                        long long& out_block_total) {
    __shared__ long long warp_totals[kOptWarpsPerBlock];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kOptWarpSize - 1);
    const int warp_id = tid >> 5;

    const long long warp_inclusive = warp_inclusive_scan(thread_sum, lane);
    if (lane == kOptWarpSize - 1) {
        warp_totals[warp_id] = warp_inclusive;
    }
    __syncthreads();

    if (warp_id == 0) {
        const long long w_in = (tid < kOptWarpsPerBlock) ? warp_totals[tid] : 0LL;
        const long long w_scan = warp_inclusive_scan(w_in, lane);
        if (tid < kOptWarpsPerBlock) {
            warp_totals[tid] = w_scan;
        }
    }
    __syncthreads();

    out_block_total = warp_totals[kOptWarpsPerBlock - 1];
    const long long warp_offset = (warp_id == 0) ? 0LL : warp_totals[warp_id - 1];
    return warp_offset + (warp_inclusive - thread_sum);
}

// Level 0 hierarchical scan: 256 threads x 4 elements/thread = 1024 elements/block.
// Uses vectorized 128-bit int4 global reads/writes when aligned inside bounds.
__global__ void scan_opt_level0_kernel(const std::int32_t* __restrict__ input,
                                       long long* __restrict__ local_out,
                                       long long* __restrict__ block_totals,
                                       std::size_t n,
                                       bool aligned_vec4) {
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t elem_base =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kOptScanItemsPerBlock) +
        static_cast<std::size_t>(tid) * 4u;

    long long x0 = 0;
    long long x1 = 0;
    long long x2 = 0;
    long long x3 = 0;
    if (aligned_vec4 && elem_base + 3u < n) {
        const int4 vec = reinterpret_cast<const int4*>(input)[elem_base >> 2];
        x0 = vec.x;
        x1 = vec.y;
        x2 = vec.z;
        x3 = vec.w;
    } else {
        if (elem_base < n) {
            x0 = input[elem_base];
        }
        if (elem_base + 1u < n) {
            x1 = input[elem_base + 1u];
        }
        if (elem_base + 2u < n) {
            x2 = input[elem_base + 2u];
        }
        if (elem_base + 3u < n) {
            x3 = input[elem_base + 3u];
        }
    }

    const long long p0 = x0;
    const long long p1 = p0 + x1;
    const long long p2 = p1 + x2;
    const long long p3 = p2 + x3;

    long long block_total = 0;
    const long long excl_offset = block_scan_prefix_and_total(p3, block_total);

    if (elem_base < n) {
        local_out[elem_base] = excl_offset + p0;
    }
    if (elem_base + 1u < n) {
        local_out[elem_base + 1u] = excl_offset + p1;
    }
    if (elem_base + 2u < n) {
        local_out[elem_base + 2u] = excl_offset + p2;
    }
    if (elem_base + 3u < n) {
        local_out[elem_base + 3u] = excl_offset + p3;
    }

    if (tid == kOptScanThreads - 1) {
        block_totals[blockIdx.x] = block_total;
    }
}

// Higher-level block-total scan (4 long long elements per thread -> 1024 items/block).
__global__ void scan_opt_totals_kernel(const long long* __restrict__ input,
                                       long long* __restrict__ local_out,
                                       long long* __restrict__ block_totals,
                                       std::size_t n) {
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t elem_base =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kOptScanItemsPerBlock) +
        static_cast<std::size_t>(tid) * 4u;

    const long long x0 = (elem_base < n) ? input[elem_base] : 0LL;
    const long long x1 = (elem_base + 1u < n) ? input[elem_base + 1u] : 0LL;
    const long long x2 = (elem_base + 2u < n) ? input[elem_base + 2u] : 0LL;
    const long long x3 = (elem_base + 3u < n) ? input[elem_base + 3u] : 0LL;

    const long long p0 = x0;
    const long long p1 = p0 + x1;
    const long long p2 = p1 + x2;
    const long long p3 = p2 + x3;

    long long block_total = 0;
    const long long excl_offset = block_scan_prefix_and_total(p3, block_total);

    if (elem_base < n) {
        local_out[elem_base] = excl_offset + p0;
    }
    if (elem_base + 1u < n) {
        local_out[elem_base + 1u] = excl_offset + p1;
    }
    if (elem_base + 2u < n) {
        local_out[elem_base + 2u] = excl_offset + p2;
    }
    if (elem_base + 3u < n) {
        local_out[elem_base + 3u] = excl_offset + p3;
    }

    if (tid == kOptScanThreads - 1) {
        block_totals[blockIdx.x] = block_total;
    }
}

__global__ void scan_opt_add_offsets64_kernel(const long long* __restrict__ block_offsets,
                                              long long* __restrict__ data,
                                              std::size_t n) {
    if (blockIdx.x == 0) {
        return;
    }
    const std::size_t elem_base =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kOptScanItemsPerBlock) +
        static_cast<std::size_t>(threadIdx.x) * 4u;
    const long long offset = block_offsets[blockIdx.x - 1];

    if (elem_base < n) {
        data[elem_base] += offset;
    }
    if (elem_base + 1u < n) {
        data[elem_base + 1u] += offset;
    }
    if (elem_base + 2u < n) {
        data[elem_base + 2u] += offset;
    }
    if (elem_base + 3u < n) {
        data[elem_base + 3u] += offset;
    }
}

__device__ inline std::int32_t check_and_narrow(long long value, int* overflow_flag) {
    if (value < kMinInt32 || value > kMaxInt32) {
        atomicExch(overflow_flag, 1);
        return 0;
    }
    return static_cast<std::int32_t>(value);
}

__global__ void scan_opt_add_and_narrow_kernel(const long long* __restrict__ local_in,
                                               const long long* __restrict__ block_offsets,
                                               std::int32_t* __restrict__ output,
                                               int* __restrict__ overflow_flag,
                                               std::size_t n,
                                               bool out_aligned_vec4) {
    const std::size_t elem_base =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kOptScanItemsPerBlock) +
        static_cast<std::size_t>(threadIdx.x) * 4u;
    const long long offset =
        (blockIdx.x == 0 || block_offsets == nullptr) ? 0LL : block_offsets[blockIdx.x - 1];

    if (out_aligned_vec4 && elem_base + 3u < n) {
        const std::int32_t y0 = check_and_narrow(local_in[elem_base] + offset, overflow_flag);
        const std::int32_t y1 =
            check_and_narrow(local_in[elem_base + 1u] + offset, overflow_flag);
        const std::int32_t y2 =
            check_and_narrow(local_in[elem_base + 2u] + offset, overflow_flag);
        const std::int32_t y3 =
            check_and_narrow(local_in[elem_base + 3u] + offset, overflow_flag);
        reinterpret_cast<int4*>(output)[elem_base >> 2] = make_int4(y0, y1, y2, y3);
        return;
    }

    if (elem_base < n) {
        output[elem_base] = check_and_narrow(local_in[elem_base] + offset, overflow_flag);
    }
    if (elem_base + 1u < n) {
        output[elem_base + 1u] =
            check_and_narrow(local_in[elem_base + 1u] + offset, overflow_flag);
    }
    if (elem_base + 2u < n) {
        output[elem_base + 2u] =
            check_and_narrow(local_in[elem_base + 2u] + offset, overflow_flag);
    }
    if (elem_base + 3u < n) {
        output[elem_base + 3u] =
            check_and_narrow(local_in[elem_base + 3u] + offset, overflow_flag);
    }
}

inline bool is_sixteen_byte_aligned(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & static_cast<std::uintptr_t>(15u)) == 0u;
}

}  // namespace

std::size_t scan_opt_scratch64_required(std::size_t count) {
    return build_scan_hierarchy_plan(count, kOptScanItemsPerBlock).total_scratch64_elems;
}

Status launch_inclusive_scan_opt(const std::int32_t* d_input,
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
                             "Invalid device pointers for hierarchical optimized CUDA scan.");
    }

    const ScanHierarchyPlan plan = build_scan_hierarchy_plan(count, kOptScanItemsPerBlock);
    const bool in_aligned = is_sixteen_byte_aligned(d_input);
    const bool out_aligned = is_sixteen_byte_aligned(d_output);

    // Stage 1 + Stage 2 up-sweep: warp-shuffle block-local scans + block totals.
    for (std::size_t lvl = 0; lvl < plan.levels.size(); ++lvl) {
        const ScanLevelPlan& cur = plan.levels[lvl];
        if (lvl == 0) {
            scan_opt_level0_kernel<<<static_cast<unsigned int>(cur.block_count),
                                     static_cast<unsigned int>(kOptScanThreads),
                                     0,
                                     stream>>>(d_input,
                                               d_local64,
                                               d_scratch64 + cur.totals_offset,
                                               cur.element_count,
                                               in_aligned);
        } else {
            const ScanLevelPlan& prev = plan.levels[lvl - 1];
            scan_opt_totals_kernel<<<static_cast<unsigned int>(cur.block_count),
                                     static_cast<unsigned int>(kOptScanThreads),
                                     0,
                                     stream>>>(d_scratch64 + prev.totals_offset,
                                               d_scratch64 + cur.local_offset,
                                               d_scratch64 + cur.totals_offset,
                                               cur.element_count);
        }
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }

    // Stage 2 down-sweep: add parent offsets into lower block-total levels.
    for (std::size_t idx = plan.levels.size(); idx > 2; --idx) {
        const std::size_t lvl = idx - 2;
        const ScanLevelPlan& cur = plan.levels[lvl];
        const ScanLevelPlan& child = plan.levels[lvl + 1];
        scan_opt_add_offsets64_kernel<<<static_cast<unsigned int>(cur.block_count),
                                        static_cast<unsigned int>(kOptScanThreads),
                                        0,
                                        stream>>>(d_scratch64 + child.local_offset,
                                                  d_scratch64 + cur.local_offset,
                                                  cur.element_count);
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }

    // Stage 3: add block offsets to level 0, verify int32_t bounds, write output.
    const long long* d_lvl0_offsets =
        (plan.levels.size() > 1) ? (d_scratch64 + plan.levels[1].local_offset) : nullptr;
    scan_opt_add_and_narrow_kernel<<<static_cast<unsigned int>(plan.levels[0].block_count),
                                     static_cast<unsigned int>(kOptScanThreads),
                                     0,
                                     stream>>>(
        d_local64, d_lvl0_offsets, d_output, d_overflow_flag, count, out_aligned);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    return Status::Ok();
}

}  // namespace engine::cuda
