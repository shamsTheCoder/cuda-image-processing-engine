#include "common/cuda_device_internal.hpp"

namespace engine::detail {

bool is_cuda_compiled_impl() noexcept {
    return false;
}

Status query_cuda_devices_impl(std::vector<DeviceInfo>& out_devices) {
    out_devices.clear();
    return Status::Error(
        StatusCode::BackendUnavailable,
        "CUDA backend is disabled in this build (ENABLE_CUDA=OFF). "
        "Compile on an NVIDIA CUDA environment with -DENABLE_CUDA=ON.");
}

}  // namespace engine::detail
