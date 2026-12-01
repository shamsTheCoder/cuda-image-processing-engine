#include "common/cuda_device_internal.hpp"

#include <cuda_runtime.h>

#include <string>

namespace engine::detail {

bool is_cuda_compiled_impl() noexcept {
    return true;
}

Status query_cuda_devices_impl(std::vector<DeviceInfo>& out_devices) {
    out_devices.clear();

    int device_count = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&device_count);
    if (count_err != cudaSuccess) {
        const StatusCode code = (count_err == cudaErrorNoDevice ||
                                 count_err == cudaErrorInsufficientDriver)
                                    ? StatusCode::BackendUnavailable
                                    : StatusCode::CudaRuntimeError;
        return Status::Error(
            code,
            std::string("CUDA device query failed: ") + cudaGetErrorString(count_err));
    }

    if (device_count <= 0) {
        return Status::Error(StatusCode::BackendUnavailable,
                             "No CUDA-capable devices detected.");
    }

    for (int i = 0; i < device_count; ++i) {
        cudaDeviceProp prop{};
        const cudaError_t prop_err = cudaGetDeviceProperties(&prop, i);
        if (prop_err != cudaSuccess) {
            return Status::Error(
                StatusCode::CudaRuntimeError,
                std::string("Failed to query properties for CUDA device ") +
                    std::to_string(i) + ": " + cudaGetErrorString(prop_err));
        }

        DeviceInfo info;
        info.index = i;
        info.name = prop.name;
        info.total_global_mem_bytes = prop.totalGlobalMem;
        info.compute_major = prop.major;
        info.compute_minor = prop.minor;
        info.multi_processor_count = prop.multiProcessorCount;
        out_devices.push_back(std::move(info));
    }

    return Status::Ok();
}

}  // namespace engine::detail
