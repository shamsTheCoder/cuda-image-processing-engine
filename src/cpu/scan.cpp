#include "engine/cpu_ops.hpp"
#include "engine/scan.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace engine::cpu {

Status inclusive_scan(const std::int32_t* data,
                      std::size_t count,
                      std::vector<std::int32_t>& output) {
    if (count == 0) {
        output.clear();
        return Status::Ok();
    }
    if (data == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input array pointer must not be null when count > 0.");
    }

    std::vector<std::int32_t> result(count);
    std::int64_t running = 0;
    constexpr std::int64_t kMinInt32 =
        static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::min());
    constexpr std::int64_t kMaxInt32 =
        static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max());

    for (std::size_t i = 0; i < count; ++i) {
        const std::int64_t val = static_cast<std::int64_t>(data[i]);
        // Guard against int64_t overflow as well on extreme theoretical inputs.
        if ((val > 0 && running > std::numeric_limits<std::int64_t>::max() - val) ||
            (val < 0 && running < std::numeric_limits<std::int64_t>::min() - val)) {
            return Status::Error(StatusCode::InvalidArgument,
                                 "Integer overflow detected during inclusive prefix sum.");
        }
        running += val;
        if (running < kMinInt32 || running > kMaxInt32) {
            return Status::Error(
                StatusCode::InvalidArgument,
                "Integer overflow detected during inclusive prefix sum at index " +
                    std::to_string(i) + " (exceeds int32_t range).");
        }
        result[i] = static_cast<std::int32_t>(running);
    }

    // Move only after every element succeeds so errors or aliasing leave output clean.
    output = std::move(result);
    return Status::Ok();
}

}  // namespace engine::cpu
