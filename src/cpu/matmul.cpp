#include "engine/cpu_ops.hpp"
#include "engine/matrix.hpp"

#include <cstddef>
#include <utility>

namespace engine::cpu {

Status matmul(const MatrixBuffer& a, const MatrixBuffer& b, MatrixBuffer& output) {
    const Status validation = validate_matmul_inputs(a, b);
    if (!validation.ok()) {
        return validation;
    }

    MatrixBuffer result;
    const Status create_status = MatrixBuffer::create(a.rows, b.cols, result);
    if (!create_status.ok()) {
        return create_status;
    }

    const auto m = static_cast<std::size_t>(a.rows);
    const auto k_dim = static_cast<std::size_t>(a.cols);
    const auto n = static_cast<std::size_t>(b.cols);

    // Use i-k-j loop ordering so inner iterations stride sequentially over rows
    // of both B and C while keeping A[i][k] in a register across the N dimension.
    for (std::size_t i = 0; i < m; ++i) {
        const float* a_row = a.data.data() + i * k_dim;
        float* c_row = result.data.data() + i * n;
        for (std::size_t k = 0; k < k_dim; ++k) {
            const float a_ik = a_row[k];
            const float* b_row = b.data.data() + k * n;
            for (std::size_t j = 0; j < n; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }

    output = std::move(result);
    return Status::Ok();
}

}  // namespace engine::cpu
