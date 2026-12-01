#include "engine/cpu_ops.hpp"
#include "engine/histogram.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace engine::cpu {

Status histogram(const std::uint8_t* data,
                 std::size_t count,
                 std::vector<std::uint64_t>& out_bins) {
    if (count > 0 && data == nullptr) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input array pointer must not be null when count > 0.");
    }
    if (count > std::numeric_limits<std::uint64_t>::max()) {
        return Status::Error(StatusCode::InvalidArgument,
                             "Input element count exceeds 64-bit histogram counter range.");
    }

    // Build into a fresh 256-bin vector so caller output is never mutated on error
    // or corrupted if data aliases memory inside out_bins.
    std::vector<std::uint64_t> bins(kHistogramBins, 0ULL);
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint8_t val = data[i];
        if (bins[val] == std::numeric_limits<std::uint64_t>::max()) {
            return Status::Error(StatusCode::InvalidArgument,
                                 "Histogram counter overflowed uint64_t.");
        }
        ++bins[val];
    }

    out_bins = std::move(bins);
    return Status::Ok();
}

}  // namespace engine::cpu
