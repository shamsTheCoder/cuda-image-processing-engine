#pragma once

#include <vector>

#include "engine/types.hpp"

namespace engine::detail {

// Implemented by either src/cuda/cuda_device.cu (ENABLE_CUDA=ON)
// or src/cuda/cuda_device_stub.cpp (ENABLE_CUDA=OFF).
bool is_cuda_compiled_impl() noexcept;
Status query_cuda_devices_impl(std::vector<DeviceInfo>& out_devices);

}  // namespace engine::detail
