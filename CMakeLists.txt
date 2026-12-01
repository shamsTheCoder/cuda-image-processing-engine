cmake_minimum_required(VERSION 3.20)

project(cuda_image_processing_engine
    VERSION 0.1.0
    DESCRIPTION "Modular CPU and CUDA C++ Image Processing Engine"
    LANGUAGES CXX
)

# ---------------------------------------------------------------------------
# Build Options
# ---------------------------------------------------------------------------
option(ENABLE_CUDA "Enable NVIDIA CUDA GPU backend (disable on macOS/M1)" OFF)
option(BUILD_TESTS "Build unit and parity tests" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------
# Dependencies: OpenCV (minimal: core + imgcodecs only)
# ---------------------------------------------------------------------------
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs)
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV modules: ${OpenCV_LIBS}")

# ---------------------------------------------------------------------------
# Core Engine Library
# ---------------------------------------------------------------------------
set(ENGINE_SOURCES
    src/common/benchmark.cpp
    src/common/convolution.cpp
    src/common/filter_kernels.cpp
    src/common/histogram.cpp
    src/common/image_io.cpp
    src/common/matrix.cpp
    src/common/processor.cpp
    src/common/reduction.cpp
    src/common/resize.cpp
    src/common/scan.cpp
    src/cpu/brightness_contrast.cpp
    src/cpu/convolution.cpp
    src/cpu/gaussian_blur.cpp
    src/cpu/grayscale.cpp
    src/cpu/grayscale_brightness_contrast.cpp
    src/cpu/histogram.cpp
    src/cpu/matmul.cpp
    src/cpu/reduction.cpp
    src/cpu/resize.cpp
    src/cpu/scan.cpp
    src/cpu/sharpen.cpp
    src/cpu/sobel.cpp
)

if(ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)

    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "11.8")
            set(CMAKE_CUDA_ARCHITECTURES "75;80;89")
        elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "11.0")
            set(CMAKE_CUDA_ARCHITECTURES "75;80")
        else()
            set(CMAKE_CUDA_ARCHITECTURES "75")
        endif()
    endif()

    list(APPEND ENGINE_SOURCES
        src/cuda/cuda_device.cu
        src/cuda/cuda_ops.cu
        src/cuda/kernels/brightness_contrast.cu
        src/cuda/kernels/convolution.cu
        src/cuda/kernels/convolution_shared.cu
        src/cuda/kernels/gaussian_blur.cu
        src/cuda/kernels/gaussian_blur_separable.cu
        src/cuda/kernels/gaussian_blur_shared.cu
        src/cuda/kernels/grayscale.cu
        src/cuda/kernels/grayscale_brightness_contrast_fused.cu
        src/cuda/kernels/histogram.cu
        src/cuda/kernels/histogram_advanced.cu
        src/cuda/kernels/histogram_opt.cu
        src/cuda/kernels/matmul.cu
        src/cuda/kernels/matmul_tiled.cu
        src/cuda/kernels/reduction.cu
        src/cuda/kernels/resize.cu
        src/cuda/kernels/resize_opt.cu
        src/cuda/kernels/scan.cu
        src/cuda/kernels/scan_opt.cu
        src/cuda/kernels/sharpen.cu
        src/cuda/kernels/sharpen_opt.cu
        src/cuda/kernels/sobel.cu
        src/cuda/kernels/sobel_shared.cu
    )
    message(STATUS "CUDA backend: ENABLED (architectures: ${CMAKE_CUDA_ARCHITECTURES})")
else()
    list(APPEND ENGINE_SOURCES
        src/cuda/cuda_device_stub.cpp
        src/cuda/cuda_ops_stub.cpp
    )
    message(STATUS "CUDA backend: DISABLED (using CPU-only + graceful CUDA stub)")
endif()

add_library(imgproc_engine STATIC ${ENGINE_SOURCES})

target_include_directories(imgproc_engine
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_include_directories(imgproc_engine SYSTEM
    PUBLIC
        ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(imgproc_engine
    PUBLIC
        ${OpenCV_LIBS}
)

if(ENABLE_CUDA)
    target_compile_definitions(imgproc_engine PUBLIC ENGINE_HAS_CUDA=1)
    target_link_libraries(imgproc_engine PUBLIC CUDA::cudart)
else()
    target_compile_definitions(imgproc_engine PUBLIC ENGINE_HAS_CUDA=0)
endif()

target_compile_options(imgproc_engine
    PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
)

# ---------------------------------------------------------------------------
# CLI Executable
# ---------------------------------------------------------------------------
add_executable(imgproc_cli app/main.cpp)

set_target_properties(imgproc_cli PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/app"
)

target_link_libraries(imgproc_cli PRIVATE imgproc_engine)
target_compile_options(imgproc_cli PRIVATE -Wall -Wextra -Wpedantic)

# ---------------------------------------------------------------------------
# Benchmark Executable
# ---------------------------------------------------------------------------
add_executable(benchmark_runner app/benchmark_main.cpp)

set_target_properties(benchmark_runner PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/app"
)

target_link_libraries(benchmark_runner PRIVATE imgproc_engine)
target_compile_options(benchmark_runner PRIVATE -Wall -Wextra -Wpedantic)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
