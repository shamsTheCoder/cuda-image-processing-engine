#pragma once

#include <cuda_runtime.h>

#include <cstdio>

#include "cuda/include/cuda_check.cuh"
#include "engine/types.hpp"

namespace engine::cuda {

// RAII wrapper around a pair of CUDA events for measuring GPU execution intervals.
class GpuTimer {
public:
    GpuTimer() = default;

    ~GpuTimer() { destroy_noexcept(); }

    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    Status init() {
        Status destroy_status = destroy();
        if (!destroy_status.ok()) {
            return destroy_status;
        }
        CUDA_RETURN_IF_ERROR(cudaEventCreate(&start_));
        const cudaError_t stop_err = cudaEventCreate(&stop_);
        if (stop_err != cudaSuccess) {
            const cudaError_t cleanup_err = cudaEventDestroy(start_);
            if (cleanup_err != cudaSuccess) {
                std::fprintf(stderr, "cudaEventDestroy cleanup failed: %s\n",
                             cudaGetErrorString(cleanup_err));
            }
            start_ = nullptr;
            return make_cuda_error(stop_err, "cudaEventCreate(&stop_)", __FILE__, __LINE__);
        }
        initialized_ = true;
        return Status::Ok();
    }

    Status start(cudaStream_t stream = nullptr) {
        if (!initialized_) {
            return Status::Error(StatusCode::CudaRuntimeError,
                                 "GpuTimer::start called before init().");
        }
        CUDA_RETURN_IF_ERROR(cudaEventRecord(start_, stream));
        return Status::Ok();
    }

    Status stop(cudaStream_t stream = nullptr) {
        if (!initialized_) {
            return Status::Error(StatusCode::CudaRuntimeError,
                                 "GpuTimer::stop called before init().");
        }
        CUDA_RETURN_IF_ERROR(cudaEventRecord(stop_, stream));
        return Status::Ok();
    }

    Status elapsed_ms(float& out_ms) const {
        if (!initialized_) {
            return Status::Error(StatusCode::CudaRuntimeError,
                                 "GpuTimer::elapsed_ms called before init().");
        }
        CUDA_RETURN_IF_ERROR(cudaEventSynchronize(stop_));
        CUDA_RETURN_IF_ERROR(cudaEventElapsedTime(&out_ms, start_, stop_));
        return Status::Ok();
    }

    Status destroy() {
        if (!initialized_) {
            return Status::Ok();
        }
        initialized_ = false;
        CUDA_RETURN_IF_ERROR(cudaEventDestroy(start_));
        start_ = nullptr;
        CUDA_RETURN_IF_ERROR(cudaEventDestroy(stop_));
        stop_ = nullptr;
        return Status::Ok();
    }

private:
    void destroy_noexcept() noexcept {
        if (!initialized_) {
            return;
        }
        initialized_ = false;
        if (start_ != nullptr) {
            const cudaError_t err = cudaEventDestroy(start_);
            if (err != cudaSuccess) {
                std::fprintf(stderr, "cudaEventDestroy(start_) failed: %s\n",
                             cudaGetErrorString(err));
            }
            start_ = nullptr;
        }
        if (stop_ != nullptr) {
            const cudaError_t err = cudaEventDestroy(stop_);
            if (err != cudaSuccess) {
                std::fprintf(stderr, "cudaEventDestroy(stop_) failed: %s\n",
                             cudaGetErrorString(err));
            }
            stop_ = nullptr;
        }
    }

    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_ = nullptr;
    bool initialized_ = false;
};

}  // namespace engine::cuda
