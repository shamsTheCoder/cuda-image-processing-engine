#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <limits>

#include "cuda/include/cuda_check.cuh"
#include "engine/types.hpp"

namespace engine::cuda {

// RAII wrapper around page-locked (pinned) host memory allocated with
// cudaMallocHost and freed with cudaFreeHost. Supports high-water-mark
// capacity reuse bounded by a caller-specified maximum byte limit.
template <typename T>
class PinnedBuffer {
public:
    PinnedBuffer() = default;

    ~PinnedBuffer() { release_noexcept(); }

    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    PinnedBuffer(PinnedBuffer&& other) noexcept
        : ptr_(other.ptr_), count_(other.count_), capacity_(other.capacity_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
        other.capacity_ = 0;
    }

    PinnedBuffer& operator=(PinnedBuffer&& other) noexcept {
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
                                 "PinnedBuffer allocation count must be positive.");
        }
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            return Status::Error(StatusCode::InvalidArgument,
                                 "PinnedBuffer byte size overflows std::size_t.");
        }
        const std::size_t bytes = count * sizeof(T);
        T* raw_ptr = nullptr;
        CUDA_RETURN_IF_ERROR(cudaMallocHost(reinterpret_cast<void**>(&raw_ptr), bytes));
        ptr_ = raw_ptr;
        count_ = count;
        capacity_ = count;
        return Status::Ok();
    }

    // Reuses the existing pinned allocation if capacity >= required_count, or grows
    // up to max_pinned_bytes. When required_count * sizeof(T) exceeds max_pinned_bytes,
    // sets out_active = false without error so callers can fall back cleanly to pageable
    // host memory instead of pinning unbounded host RAM.
    Status ensure_capacity(std::size_t required_count,
                           std::size_t max_pinned_bytes,
                           bool& out_active,
                           bool* out_reallocated = nullptr) {
        if (out_reallocated != nullptr) {
            *out_reallocated = false;
        }
        if (required_count == 0) {
            return Status::Error(StatusCode::InvalidArgument,
                                 "PinnedBuffer required count must be positive.");
        }
        if (required_count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            out_active = false;
            return Status::Ok();
        }
        const std::size_t required_bytes = required_count * sizeof(T);
        if (max_pinned_bytes == 0 || required_bytes > max_pinned_bytes) {
            count_ = 0;
            out_active = false;
            return Status::Ok();
        }
        if (ptr_ != nullptr && capacity_ >= required_count) {
            count_ = required_count;
            out_active = true;
            return Status::Ok();
        }

        const Status alloc_status = allocate(required_count);
        if (!alloc_status.ok()) {
            out_active = false;
            return alloc_status;
        }
        if (out_reallocated != nullptr) {
            *out_reallocated = true;
        }
        out_active = true;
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
        CUDA_RETURN_IF_ERROR(cudaFreeHost(to_free));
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
            const cudaError_t err = cudaFreeHost(ptr_);
            if (err != cudaSuccess) {
                std::fprintf(stderr, "cudaFreeHost failed in ~PinnedBuffer: %s\n",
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
