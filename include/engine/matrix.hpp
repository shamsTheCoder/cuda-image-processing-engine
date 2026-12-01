#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "engine/benchmark.hpp"
#include "engine/execution_context.hpp"
#include "engine/types.hpp"

namespace engine {

// Contiguous row-major 2D float matrix buffer.
struct MatrixBuffer {
    int rows = 0;
    int cols = 0;
    std::vector<float> data;

    bool empty() const noexcept { return data.empty() || rows <= 0 || cols <= 0; }

    std::size_t element_count() const noexcept {
        if (rows <= 0 || cols <= 0) {
            return 0;
        }
        return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    }

    std::size_t byte_size() const noexcept { return element_count() * sizeof(float); }

    bool is_valid() const noexcept {
        if (rows <= 0 || cols <= 0) {
            return false;
        }
        const std::size_t max_size = std::numeric_limits<std::size_t>::max();
        const auto r = static_cast<std::size_t>(rows);
        const auto c = static_cast<std::size_t>(cols);
        if (r > max_size / c) {
            return false;
        }
        const std::size_t elems = r * c;
        if (elems > max_size / sizeof(float)) {
            return false;
        }
        return data.size() == elems;
    }

    static Status create(int rows, int cols, MatrixBuffer& out) {
        if (rows <= 0 || cols <= 0) {
            return Status::Error(StatusCode::InvalidArgument,
                                 "Matrix dimensions must be positive.");
        }
        const std::size_t max_size = std::numeric_limits<std::size_t>::max();
        const auto r = static_cast<std::size_t>(rows);
        const auto c = static_cast<std::size_t>(cols);
        if (r > max_size / c || (r * c) > max_size / sizeof(float)) {
            return Status::Error(StatusCode::InvalidArgument,
                                 "Matrix byte size overflows std::size_t.");
        }
        out.rows = rows;
        out.cols = cols;
        out.data.assign(r * c, 0.0f);
        return Status::Ok();
    }
};

struct MatrixShape {
    int m = 0;
    int k = 0;
    int n = 0;
};

struct MatrixBenchmarkConfig {
    Backend backend = Backend::Cpu;
    int warmup_iterations = 2;
    int measured_iterations = 5;
    bool enable_pinned_memory = true;
};

struct MatrixBenchmarkResult {
    Backend backend = Backend::Cpu;
    int m = 0;
    int k = 0;
    int n = 0;
    int warmup_iterations = 0;
    int measured_iterations = 0;

    TimingStats end_to_end_stats{};
    TimingStats total_stats{};
    TimingStats h2d_stats{};
    TimingStats kernel_stats{};
    TimingStats d2h_stats{};
};

// Validates matrix A (M x K) and B (K x N) for C = A * B multiplication and
// checks output M x N allocation size for overflow.
Status validate_matmul_inputs(const MatrixBuffer& a, const MatrixBuffer& b);

// Computes row-major matrix multiplication C = A * B on the selected backend.
// Supports Backend::Cpu, Backend::CudaBaseline, and Backend::CudaMatmulOpt.
Status multiply_matrices(const MatrixBuffer& a,
                         const MatrixBuffer& b,
                         MatrixBuffer& c,
                         Backend backend = Backend::Cpu,
                         GpuTimings* out_timings = nullptr);

// Overload accepting caller-owned ExecutionContext for buffer and stream reuse
// on Backend::CudaMatmulOpt.
Status multiply_matrices(const MatrixBuffer& a,
                         const MatrixBuffer& b,
                         MatrixBuffer& c,
                         Backend backend,
                         ExecutionContext& context,
                         GpuTimings* out_timings = nullptr);

// Populates a deterministic row-major float matrix for testing and benchmarks.
Status make_deterministic_matrix(int rows,
                                 int cols,
                                 MatrixBuffer& out_matrix,
                                 std::uint32_t seed_offset = 0);

Status run_matrix_benchmark(const MatrixBuffer& a,
                            const MatrixBuffer& b,
                            const MatrixBenchmarkConfig& config,
                            MatrixBenchmarkResult& out_result);

std::string format_matrix_csv_header();
std::string format_matrix_csv_row(const MatrixBenchmarkResult& result);
Status write_matrix_benchmarks_csv(const std::string& path,
                                   const std::vector<MatrixBenchmarkResult>& results);

}  // namespace engine
