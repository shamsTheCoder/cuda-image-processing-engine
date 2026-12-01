#pragma once

#include <cuda_runtime.h>

#include <string>

#include "engine/types.hpp"

namespace engine::cuda {

inline Status make_cuda_error(cudaError_t err,
                              const char* expr,
                              const char* file,
                              int line) {
    // Clear the runtime last-error slot once captured so recoverable allocation
    // or argument errors do not leak into subsequent CUDA calls.
    (void)cudaGetLastError();
    return Status::Error(
        StatusCode::CudaRuntimeError,
        std::string("CUDA error at ") + file + ":" + std::to_string(line) +
            " in '" + expr + "': " + cudaGetErrorString(err));
}

}  // namespace engine::cuda

// Evaluates a CUDA runtime expression and returns Status on failure.
#define CUDA_RETURN_IF_ERROR(expr)                                          \
    do {                                                                    \
        const cudaError_t cuda_err__ = (expr);                              \
        if (cuda_err__ != cudaSuccess) {                                    \
            return ::engine::cuda::make_cuda_error(                         \
                cuda_err__, #expr, __FILE__, __LINE__);                     \
        }                                                                   \
    } while (0)
