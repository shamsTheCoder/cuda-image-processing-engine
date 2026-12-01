#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "cuda/include/cuda_check.cuh"
#include "engine/types.hpp"

namespace engine::cuda {

namespace {

// 256 threads per block = 8 warps per block matching 256 histogram bins 1-to-1
// for cooperative initialization and global bin merging.
// Primary path assigns one 256-bin uint32 replica per warp:
//   8 * 256 * 4 B = 8192 B (8 KiB) shared memory per block.
// On Tesla T4 (sm_75), 4 concurrent 256-thread blocks/SM (1024 threads/SM = 100%
// theoretical warp occupancy) consume 32 KiB shared memory total, fitting within the
// default 32 KiB shared-memory carveout without sacrificing L1 cache headroom.
// Combined with __match_any_sync warp aggregation, threads in the same warp holding
// identical bytes coalesce in registers into one weighted update per distinct bin,
// eliminating both inter-warp shared contention and intra-warp serialization on skewed
// and constant distributions.
// Fallback path uses 4 uint64 replicas (4 * 256 * 8 B = 8192 B) with shared 64-bit
// atomicAdd if a direct caller ever supplies an input exceeding uint32 block bounds.
constexpr int kAdvHistogramBlockSize = 256;
constexpr int kAdvHistogramBins = 256;
constexpr int kAdvHistogramWarpSize = 32;
constexpr int kAdvHistogramWarpsPerBlock = kAdvHistogramBlockSize / kAdvHistogramWarpSize;
constexpr std::size_t kMaxAdvHistogramGridBlocks = 512;

template <typename CounterT, int kNumReplicas>
__global__ void histogram_advanced_kernel(const std::uint8_t* __restrict__ input,
                                          unsigned long long* __restrict__ global_bins,
                                          std::size_t n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
#error "cuda-histogram-advanced requires CUDA compute capability >= 7.0 (sm_70+) for __match_any_sync."
#endif
    static_assert(kAdvHistogramWarpsPerBlock == 8,
                  "Advanced histogram expects 8 warps (256 threads) per block.");
    static_assert(kNumReplicas == 8 || kNumReplicas == 4,
                  "Supported replica counts are 8 (warp-private) and 4 (64-bit fallback).");

    // Layout [replica][bin] keeps threadIdx.x stride-1 access across 256 bins free
    // of bank conflicts during both zero-initialization and replica-to-block merging.
    __shared__ CounterT s_hist[kNumReplicas][kAdvHistogramBins];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

#pragma unroll
    for (int r = 0; r < kNumReplicas; ++r) {
        s_hist[r][tid] = static_cast<CounterT>(0);
    }
    __syncthreads();

    const std::size_t first_warp_base =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(warp_id) * static_cast<std::size_t>(kAdvHistogramWarpSize);
    const std::size_t grid_stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);

    // Loop condition uses warp-uniform quantities (blockIdx.x, warp_id, grid_stride, n),
    // ensuring all 32 lanes of a warp enter and exit every iteration in lockstep.
    std::size_t base = first_warp_base;
    while (base < n) {
        const std::size_t idx = base + static_cast<std::size_t>(lane_id);
        const bool valid = (idx < n);

        // Sentinel 256 lies strictly outside uint8 [0..255], so all 32 lanes execute
        // __match_any_sync at full 0xFFFFFFFFu convergence while invalid lanes never
        // match any valid bin.
        const unsigned int bin =
            valid ? static_cast<unsigned int>(input[idx]) : static_cast<unsigned int>(kAdvHistogramBins);
        const unsigned peers = __match_any_sync(0xFFFFFFFFu, bin);

        if (valid) {
            const int leader = __ffs(static_cast<int>(peers)) - 1;
            if (lane_id == leader) {
                const CounterT weight = static_cast<CounterT>(__popc(peers));
                if constexpr (kNumReplicas == 8) {
                    // 1:1 warp-to-replica ownership plus unique per-bin leader ensures
                    // at most one lane accesses s_hist[warp_id][bin] per iteration.
                    s_hist[warp_id][bin] += weight;
                } else {
                    const int replica = warp_id & 3;
                    atomicAdd(&s_hist[replica][bin], weight);
                }
            }
        }

        if constexpr (kNumReplicas == 8) {
            // Reconverge all lanes of this warp before the next iteration writes s_hist[warp_id].
            __syncwarp();
        }

        if (grid_stride >= n - base) {
            break;
        }
        base += grid_stride;
    }

    __syncthreads();

    // Merge all private replicas into a 64-bit block-level bin sum in register before
    // emitting at most one global atomic addition per non-empty bin per block.
    unsigned long long block_sum = 0ULL;
#pragma unroll
    for (int r = 0; r < kNumReplicas; ++r) {
        block_sum += static_cast<unsigned long long>(s_hist[r][tid]);
    }
    if (block_sum > 0ULL) {
        atomicAdd(&global_bins[tid], block_sum);
    }
}

}  // namespace

Status launch_histogram_advanced(const std::uint8_t* d_input,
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
        static_cast<std::size_t>(kAdvHistogramBins) * sizeof(unsigned long long),
        stream));

    if (count == 0) {
        return Status::Ok();
    }
    if (d_input == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Invalid histogram input device pointer when count > 0.");
    }

    const std::size_t raw_blocks =
        (count - 1u) / static_cast<std::size_t>(kAdvHistogramBlockSize) + 1u;
    const std::size_t grid_blocks = std::min(raw_blocks, kMaxAdvHistogramGridBlocks);

    // Guarantee each block processes <= UINT32_MAX elements on the primary uint32 replica path.
    const std::size_t max_quotient_per_block = (count - 1u) / grid_blocks;
    const std::size_t safe_u32_quotient_limit =
        static_cast<std::size_t>(std::numeric_limits<unsigned int>::max()) -
        static_cast<std::size_t>(kAdvHistogramBlockSize);

    if (max_quotient_per_block <= safe_u32_quotient_limit) {
        histogram_advanced_kernel<unsigned int, 8>
            <<<static_cast<unsigned int>(grid_blocks),
               static_cast<unsigned int>(kAdvHistogramBlockSize),
               0,
               stream>>>(d_input, d_bins, count);
    } else {
        histogram_advanced_kernel<unsigned long long, 4>
            <<<static_cast<unsigned int>(grid_blocks),
               static_cast<unsigned int>(kAdvHistogramBlockSize),
               0,
               stream>>>(d_input, d_bins, count);
    }
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    return Status::Ok();
}

}  // namespace engine::cuda
