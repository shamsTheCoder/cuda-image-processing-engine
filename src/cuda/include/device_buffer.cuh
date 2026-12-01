#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <limits>
#include <utility>

#include "cuda/include/cuda_check.cuh"
#include "engine/types.hpp"

namespace engine::cuda {

// RAII wrapper around a typed GPU global-memory allocation with optional
// high-water-mark capacity reuse across repeated invocations.
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    ~DeviceBuffer() { release_noexcept(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(other.ptr_), count_(other.count_), capacity_(other.capacity_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
        other.capacity_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            release_noexcept();
            ptr_ = other.ptr_;
            count_ = other.count_;
            capacity_ = other.capacity_;
            other.ptr_ = nullptr;
            other.count_ = 0;
            other.capacity_ = 0;
        }
        return *this;
    }

    Status allocate(std::size_t count) {
        Status free_status = free();
        if (!free_status.ok()) {
            return free_status;
        }
        if (count == 0) {
            return Status::Error(StatusCode::InvalidArgument,
                                 "DeviceBuffer allocation count must be positive.");
        }
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            return Status::Error(StatusCode::InvalidArgument,
                                 "DeviceBuffer byte size overflows std::size_t.");
        }
        const std::size_t bytes = count * sizeof(T);
        T* raw_ptr = nullptr;
        CUDA_RETURN_IF_ERROR(cudaMalloc(reinterpret_cast<void**>(&raw_ptr), bytes));
        ptr_ = raw_ptr;
        count_ = count;
        capacity_ = count;
        return Status::Ok();
    }

    // Reuses the existing GPU allocation whenever capacity >= required_count,
    // avoiding shrink/reallocation churn across smaller images and growing only
    // when a larger capacity is required.
    Status ensure_capacity(std::size_t required_count, bool* out_reallocated = nullptr) {
        if (out_reallocated != nullptr) {
            *out_reallocated = false;
        }
        if (required_count == 0) {
            return Status::Error(StatusCode::InvalidArgument,
                                 "DeviceBuffer required count must be positive.");
        }
        if (ptr_ != nullptr && capacity_ >= required_count) {
            count_ = required_count;
            return Status::Ok();
        }
        const Status alloc_status = allocate(required_count);
        if (!alloc_status.ok()) {
            return alloc_status;
        }
        if (out_reallocated != nullptr) {
            *out_reallocated = true;
        }
        return Status::Ok();
    }

    Status copy_from_host(const T* host_src, std::size_t count) {
        if (host_src == nullptr || count > count_) {
            return Status::Error(StatusCode::InvalidArgument,
                                 "Invalid host source pointer or size exceeds DeviceBuffer.");
        }
        CUDA_RETURN_IF_ERROR(
            cudaMemcpy(ptr_, host_src, count * sizeof(T), cudaMemcpyHostToDevice));
        return Status::Ok();
    }

    Status copy_to_host(T* host_dst, std::size_t count) const {
        if (host_dst == nullptr || count > count_) {
            return Status::Error(StatusCode::InvalidArgument,
                                 "Invalid host destination pointer or size exceeds DeviceBuffer.");
        }
        CUDA_RETURN_IF_ERROR(
            cudaMemcpy(host_dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
        return Status::Ok();
    }

    Status copy_from_host_async(const T* host_src, std::size_t count, cudaStream_t stream) {
        if (host_src == nullptr || count > count_) {
            return Status::Error(StatusCode::InvalidArgument,
                                 "Invalid host source pointer or size exceeds DeviceBuffer.");
        }
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            ptr_, host_src, count * sizeof(T), cudaMemcpyHostToDevice, stream));
        return Status::Ok();
    }

    Status copy_to_host_async(T* host_dst, std::size_t count, cudaStream_t stream) const {
        if (host_dst == nullptr || count > count_) {
            return Status::Error(StatusCode::InvalidArgument,
                                 "Invalid host destination pointer or size exceeds DeviceBuffer.");
        }
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            host_dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
        return Status::Ok();
    }

    Status free() {
        if (ptr_ == nullptr) {
            count_ = 0;
            capacity_ = 0;
            return Status::Ok();
        }
        T* to_free = ptr_;
        ptr_ = nullptr;
        count_ = 0;
        capacity_ = 0;
        CUDA_RETURN_IF_ERROR(cudaFree(to_free));
        return Status::Ok();
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    std::size_t size() const noexcept { return count_; }
    std::size_t byte_size() const noexcept { return count_ * sizeof(T); }
    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t capacity_bytes() const noexcept { return capacity_ * sizeof(T); }
    bool empty() const noexcept { return ptr_ == nullptr || count_ == 0; }

private:
    void release_noexcept() noexcept {
        if (ptr_ != nullptr) {
            const cudaError_t err = cudaFree(ptr_);
            if (err != cudaSuccess) {
                std::fprintf(stderr, "cudaFree failed in ~DeviceBuffer: %s\n",
                             cudaGetErrorString(err));
            }
            ptr_ = nullptr;
            count_ = 0;
            capacity_ = 0;
        }
    }

    T* ptr_ = nullptr;
    std::size_t count_ = 0;
    std::size_t capacity_ = 0;
};

}  // namespace engine::cuda
