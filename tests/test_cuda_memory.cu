#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>

#include "cuda/include/cuda_stream.cuh"
#include "cuda/include/device_buffer.cuh"
#include "cuda/include/pinned_buffer.cuh"

namespace {

TEST(CudaMemoryWrapperTest, DeviceBufferReusesCapacityAndHandlesOomSafely) {
    engine::cuda::DeviceBuffer<std::uint8_t> buf;
    bool reallocated = false;

    ASSERT_TRUE(buf.ensure_capacity(1024, &reallocated).ok());
    EXPECT_TRUE(reallocated);
    EXPECT_EQ(buf.size(), 1024u);
    EXPECT_EQ(buf.capacity(), 1024u);
    const std::uint8_t* first_ptr = buf.data();

    // Shrinking request must reuse the same allocation without reallocating.
    ASSERT_TRUE(buf.ensure_capacity(256, &reallocated).ok());
    EXPECT_FALSE(reallocated);
    EXPECT_EQ(buf.size(), 256u);
    EXPECT_EQ(buf.capacity(), 1024u);
    EXPECT_EQ(buf.data(), first_ptr);

    // Growing request reallocates to new capacity.
    ASSERT_TRUE(buf.ensure_capacity(4096, &reallocated).ok());
    EXPECT_TRUE(reallocated);
    EXPECT_EQ(buf.capacity(), 4096u);

    // Unreasonably huge allocation (4 TiB) must fail cleanly without leaking or crashing.
    const engine::Status oom_status = buf.ensure_capacity(1ULL << 42, &reallocated);
    EXPECT_EQ(oom_status.code, engine::StatusCode::CudaRuntimeError);
    EXPECT_FALSE(reallocated);
    EXPECT_EQ(buf.data(), nullptr);
    EXPECT_EQ(buf.capacity(), 0u);

    // Buffer remains usable after an allocation failure.
    ASSERT_TRUE(buf.ensure_capacity(512, &reallocated).ok());
    EXPECT_TRUE(reallocated);
    EXPECT_NE(buf.data(), nullptr);
    ASSERT_TRUE(buf.free().ok());
}

TEST(CudaMemoryWrapperTest, PinnedBufferEnforcesCapReusesCapacityAndCleansUp) {
    engine::cuda::PinnedBuffer<std::uint8_t> pinned;
    constexpr std::size_t kCapBytes = 4096;
    bool active = false;
    bool reallocated = false;

    ASSERT_TRUE(pinned.ensure_capacity(1024, kCapBytes, active, &reallocated).ok());
    EXPECT_TRUE(active);
    EXPECT_TRUE(reallocated);
    EXPECT_EQ(pinned.capacity(), 1024u);
    const std::uint8_t* ptr1 = pinned.data();

    // Smaller request reuses existing pinned host buffer.
    ASSERT_TRUE(pinned.ensure_capacity(512, kCapBytes, active, &reallocated).ok());
    EXPECT_TRUE(active);
    EXPECT_FALSE(reallocated);
    EXPECT_EQ(pinned.data(), ptr1);
    EXPECT_EQ(pinned.capacity(), 1024u);

    // Request above max_pinned_bytes bypasses pinning cleanly without error.
    ASSERT_TRUE(pinned.ensure_capacity(8192, kCapBytes, active, &reallocated).ok());
    EXPECT_FALSE(active);
    EXPECT_FALSE(reallocated);
    EXPECT_EQ(pinned.size(), 0u);
    EXPECT_EQ(pinned.capacity(), 1024u);

    ASSERT_TRUE(pinned.free().ok());
    EXPECT_EQ(pinned.data(), nullptr);
    EXPECT_EQ(pinned.capacity(), 0u);
}

TEST(CudaMemoryWrapperTest, CudaStreamInitializesSynchronizesAndDestroysSafely) {
    engine::cuda::CudaStream stream;
    EXPECT_FALSE(stream.valid());
    EXPECT_EQ(stream.synchronize().code, engine::StatusCode::CudaRuntimeError);

    ASSERT_TRUE(stream.init().ok());
    EXPECT_TRUE(stream.valid());
    ASSERT_TRUE(stream.synchronize().ok());
    ASSERT_TRUE(stream.destroy().ok());
    EXPECT_FALSE(stream.valid());
}

}  // namespace
