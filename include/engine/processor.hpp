#pragma once

#include <vector>

#include "engine/execution_context.hpp"
#include "engine/types.hpp"

namespace engine {

// Returns true if the binary was compiled with ENABLE_CUDA=ON.
bool is_cuda_compiled() noexcept;

// Queries available NVIDIA CUDA devices without crashing if none are present.
Status query_cuda_devices(std::vector<DeviceInfo>& out_devices);

// Returns true if the requested backend can execute in the current environment.
bool is_backend_available(Backend backend);

// Dispatches an image processing operation to the chosen backend.
// When out_timings is non-null and a CUDA backend runs, breakdown timings
// (H2D, kernel, D2H, total) are recorded into *out_timings.
Status process_image(const ImageBuffer& input,
                     ImageBuffer& output,
                     Operation op,
                     Backend backend,
                     const FilterConfig& config = {},
                     GpuTimings* out_timings = nullptr);

// Dispatches an image processing operation using a caller-owned reusable
// ExecutionContext (used by cuda-opt for device/pinned buffer reuse and stream
// execution). Ignored cleanly by CPU and cuda-baseline backends.
Status process_image(const ImageBuffer& input,
                     ImageBuffer& output,
                     Operation op,
                     Backend backend,
                     const FilterConfig& config,
                     ExecutionContext& context,
                     GpuTimings* out_timings = nullptr);

}  // namespace engine
