#include "engine/cpu_ops.hpp"
#include "engine/reduction.hpp"

#include <cstddef>

namespace engine::cpu {

Status reduce_sum_average(const float* data,
                          std::size_t count,
                          ReductionResult& out_result) {
    if (count == 0) {
        out_result = ReductionResult{0.0, 0.0, 0};
        return Status::Ok();
    }
    if (data == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input array pointer must not be null when count > 0.");
    }

    // Accumulate in double precision on the CPU reference path so large arrays
    // do not suffer premature FP32 significand saturation during sequential sums.
    double sum = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        sum += static_cast<double>(data[i]);
    }

    out_result.sum = sum;
    out_result.average = sum / static_cast<double>(count);
    out_result.count = count;
    return Status::Ok();
}

}  // namespace engine::cpu
