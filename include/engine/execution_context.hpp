#pragma once

#include <cstddef>
#include <memory>

#include "engine/types.hpp"

namespace engine {

struct ExecutionContextOptions {
    // Maximum host staging bytes pinned per buffer (input or output).
    // Requests exceeding this limit fall back to pageable host memory to avoid
    // unbounded page-locked memory usage. Default: 64 MiB.
    std::size_t max_pinned_bytes_per_buffer = 64ULL * 1024ULL * 1024ULL;
    bool enable_pinned_memory = true;
};

// Owns reusable GPU buffers, bounded pinned host staging buffers, a single
// explicit CUDA stream, and persistent timing events across repeated calls.
//
// Thread safety: An ExecutionContext instance is NOT safe for concurrent use
// by multiple threads without external synchronization. Each worker thread
// should own a separate ExecutionContext; no mutable global state is shared.
class ExecutionContext {
public:
    explicit ExecutionContext(ExecutionContextOptions options = {});
    ~ExecutionContext();

    ExecutionContext(const ExecutionContext&) = delete;
    ExecutionContext& operator=(const ExecutionContext&) = delete;
    ExecutionContext(ExecutionContext&&) noexcept;
    ExecutionContext& operator=(ExecutionContext&&) noexcept;

    const ExecutionContextOptions& options() const noexcept;

    // Deterministically synchronizes and frees all GPU buffers, pinned host
    // staging memory, timing events, and the CUDA stream owned by this context.
    Status reset();

    bool is_initialized() const noexcept;
    std::size_t device_input_capacity_bytes() const noexcept;
    std::size_t device_output_capacity_bytes() const noexcept;
    std::size_t device_intermediate_capacity_bytes() const noexcept;
    std::size_t device_weights_capacity_bytes() const noexcept;
    std::size_t pinned_input_capacity_bytes() const noexcept;
    std::size_t pinned_output_capacity_bytes() const noexcept;
    std::size_t device_alloc_count() const noexcept;
    std::size_t pinned_alloc_count() const noexcept;
    std::size_t stream_create_count() const noexcept;
    bool last_used_pinned_input() const noexcept;
    bool last_used_pinned_output() const noexcept;

    struct Impl;
    Impl* impl() noexcept { return impl_.get(); }
    const Impl* impl() const noexcept { return impl_.get(); }

private:
    ExecutionContextOptions options_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine
