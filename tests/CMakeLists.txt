include(FetchContent)

# Pinned GoogleTest release for deterministic builds across macOS and Colab
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2
    GIT_SHALLOW TRUE
)

set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

include(GoogleTest)

add_executable(test_foundation
    test_foundation.cpp
)

target_link_libraries(test_foundation
    PRIVATE
        imgproc_engine
        GTest::gtest_main
)

target_compile_options(test_foundation PRIVATE -Wall -Wextra -Wpedantic)

gtest_discover_tests(test_foundation
    DISCOVERY_TIMEOUT 30
)

add_executable(test_cpu_ops
    test_cpu_ops.cpp
)

target_link_libraries(test_cpu_ops
    PRIVATE
        imgproc_engine
        GTest::gtest_main
)

target_compile_options(test_cpu_ops PRIVATE -Wall -Wextra -Wpedantic)

gtest_discover_tests(test_cpu_ops
    DISCOVERY_TIMEOUT 30
)

add_executable(test_cuda_parity
    test_cuda_parity.cpp
)

target_link_libraries(test_cuda_parity
    PRIVATE
        imgproc_engine
        GTest::gtest_main
)

target_compile_options(test_cuda_parity PRIVATE -Wall -Wextra -Wpedantic)

gtest_discover_tests(test_cuda_parity
    DISCOVERY_TIMEOUT 30
)

add_executable(test_benchmark
    test_benchmark.cpp
)

target_link_libraries(test_benchmark
    PRIVATE
        imgproc_engine
        GTest::gtest_main
)

target_compile_options(test_benchmark PRIVATE -Wall -Wextra -Wpedantic)

gtest_discover_tests(test_benchmark
    DISCOVERY_TIMEOUT 30
)

add_executable(test_reduction
    test_reduction.cpp
)

target_link_libraries(test_reduction
    PRIVATE
        imgproc_engine
        GTest::gtest_main
)

target_compile_options(test_reduction PRIVATE -Wall -Wextra -Wpedantic)

gtest_discover_tests(test_reduction
    DISCOVERY_TIMEOUT 30
)

add_executable(test_matrix
    test_matrix.cpp
)

target_link_libraries(test_matrix
    PRIVATE
        imgproc_engine
        GTest::gtest_main
)

target_compile_options(test_matrix PRIVATE -Wall -Wextra -Wpedantic)

gtest_discover_tests(test_matrix
    DISCOVERY_TIMEOUT 30
)

add_executable(test_scan
    test_scan.cpp
)

target_link_libraries(test_scan
    PRIVATE
        imgproc_engine
        GTest::gtest_main
)

target_compile_options(test_scan PRIVATE -Wall -Wextra -Wpedantic)

gtest_discover_tests(test_scan
    DISCOVERY_TIMEOUT 30
)

add_executable(test_histogram
    test_histogram.cpp
)

target_link_libraries(test_histogram
    PRIVATE
        imgproc_engine
        GTest::gtest_main
)

target_compile_options(test_histogram PRIVATE -Wall -Wextra -Wpedantic)

gtest_discover_tests(test_histogram
    DISCOVERY_TIMEOUT 30
)

add_executable(test_convolution
    test_convolution.cpp
)

target_link_libraries(test_convolution
    PRIVATE
        imgproc_engine
        GTest::gtest_main
)

target_compile_options(test_convolution PRIVATE -Wall -Wextra -Wpedantic)

gtest_discover_tests(test_convolution
    DISCOVERY_TIMEOUT 30
)

add_executable(test_resize
    test_resize.cpp
)

target_link_libraries(test_resize
    PRIVATE
        imgproc_engine
        GTest::gtest_main
)

target_compile_options(test_resize PRIVATE -Wall -Wextra -Wpedantic)

gtest_discover_tests(test_resize
    DISCOVERY_TIMEOUT 30
)

if(ENABLE_CUDA)
    add_executable(test_cuda_memory
        test_cuda_memory.cu
    )

    target_include_directories(test_cuda_memory
        PRIVATE
            ${CMAKE_SOURCE_DIR}/src
    )

    target_link_libraries(test_cuda_memory
        PRIVATE
            imgproc_engine
            GTest::gtest_main
    )

    gtest_discover_tests(test_cuda_memory
        DISCOVERY_TIMEOUT 30
    )
endif()
