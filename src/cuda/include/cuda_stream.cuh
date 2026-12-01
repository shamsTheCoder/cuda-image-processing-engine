#pragma once

#include <cuda_runtime.h>

#include <cstdio>

#include "cuda/include/cuda_check.cuh"
#include "engine/types.hpp"

namespace engine::cuda {

// RAII wrapper owning a single CUDA stream with deterministic synchronization
// prior to destruction so async GPU work cannot outlive owned buffers.
class CudaStream {
public:
    CudaStream() = default;
    ~CudaStream() { destroy_noexcept(); }

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    CudaStream(CudaStream&& other) noexcept : stream_(other.stream_) {
        other.stream_ = nullptr;
    }

    CudaStream& operator=(CudaStream&& other) noexcept {
        if (this != &other) {
            destroy_noexcept();
            stream_ = other.stream_;
            other.stream_ = nullptr;
        }
        return *this;
    }

    Status init() {
        if (stream_ != nullptr) {
            return Status::Ok();
        }
        CUDA_RETURN_IF_ERROR(cudaStreamCreate(&stream_));
        return Status::Ok();
    }

    Status synchronize() const {
        if (stream_ == nullptr) {
            return Status::Error(StatusCode::CudaRuntimeError,
                                 "CudaStream::synchronize called before init().");
        }
        CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream_));
        return Status::Ok();
    }

    Status destroy() {
        if (stream_ == nullptr) {
            return Status::Ok();
        }
        cudaStream_t to_destroy = stream_;
        stream_ = nullptr;
        const cudaError_t sync_err = cudaStreamSynchronize(to_destroy);
        const cudaError_t destroy_err = cudaStreamDestroy(to_destroy);
        if (sync_err != cudaSuccess) {
            return make_cuda_error(sync_err, "cudaStreamSynchronize", __FILE__, __LINE__);
        }
        if (destroy_err != cudaSuccess) {
            return make_cuda_error(destroy_err, "cudaStreamDestroy", __FILE__, __LINE__);
        }
        return Status::Ok();
    }

    cudaStream_t get() const noexcept { return stream_; }
    bool valid() const noexcept { return stream_ != nullptr; }

private:
    void destroy_noexcept() noexcept {
        if (stream_ != nullptr) {
            const cudaError_t sync_err = cudaStreamSynchronize(stream_);
            if (sync_err != cudaSuccess) {
                std::fprintf(stderr, "cudaStreamSynchronize failed in ~CudaStream: %s\n",
                             cudaGetErrorString(sync_err));
            }
            const cudaError_t destroy_err = cudaStreamDestroy(stream_);
            if (destroy_err != cudaSuccess) {
                std::fprintf(stderr, "cudaStreamDestroy failed in ~CudaStream: %s\n",
                             cudaGetErrorString(destroy_err));
            }
            stream_ = nullptr;
        }
    }

    cudaStream_t stream_ = nullptr;
};

}  // namespace engine::cuda
