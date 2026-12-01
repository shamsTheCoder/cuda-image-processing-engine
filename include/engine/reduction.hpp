#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "engine/benchmark.hpp"
#include "engine/execution_context.hpp"
#include "engine/types.hpp"

namespace engine {

struct ReductionResult {
    double sum = 0.0;
    double average = 0.0;
    std::size_t count = 0;
};

struct ReductionBenchmarkConfig {
    Backend backend = Backend::Cpu;
    int warmup_iterations = 3;
    int measured_iterations = 10;
    bool enable_pinned_memory = true;
};

struct ReductionBenchmarkResult {
    Backend backend = Backend::Cpu;
    std::size_t element_count = 0;
    int warmup_iterations = 0;
    int measured_iterations = 0;
    double sum = 0.0;
    double average = 0.0;

    TimingStats end_to_end_stats{};
    TimingStats total_stats{};
    TimingStats h2d_stats{};
    TimingStats kernel_stats{};
    TimingStats d2h_stats{};
};

// Computes sum and arithmetic mean of an array of floats on the selected backend.
// Empty inputs (count == 0) succeed with sum=0.0, average=0.0, count=0.
// Supports Backend::Cpu, Backend::CudaBaseline (shared-memory tree reduction),
// and Backend::CudaOptimized (warp-shuffle + vectorized grid-stride reduction).
Status reduce_array(const float* data,
                    std::size_t count,
                    ReductionResult& out_result,
                    Backend backend = Backend::Cpu,
                    GpuTimings* out_timings = nullptr);

Status reduce_array(const std::vector<float>& input,
                    ReductionResult& out_result,
                    Backend backend = Backend::Cpu,
                    GpuTimings* out_timings = nullptr);

// Overload accepting a caller-owned ExecutionContext for buffer and stream reuse
// across repeated Backend::CudaOptimized calls.
Status reduce_array(const float* data,
                    std::size_t count,
                    ReductionResult& out_result,
                    Backend backend,
                    ExecutionContext& context,
                    GpuTimings* out_timings = nullptr);

Status reduce_array(const std::vector<float>& input,
                    ReductionResult& out_result,
                    Backend backend,
                    ExecutionContext& context,
                    GpuTimings* out_timings = nullptr);

// Generates a deterministic floating-point test array for CPU vs CUDA parity
// and reproducible benchmarking.
Status make_deterministic_array(std::size_t count, std::vector<float>& out_data);

// Benchmarks array reduction over warmup + measured iterations, excluding warmup
// samples from summary statistics and reusing an ExecutionContext across iterations.
Status run_reduction_benchmark(const std::vector<float>& input,
                               const ReductionBenchmarkConfig& config,
                               ReductionBenchmarkResult& out_result);

std::string format_reduction_csv_header();
std::string format_reduction_csv_row(const ReductionBenchmarkResult& result);
Status write_reduction_benchmarks_csv(
    const std::string& path,
    const std::vector<ReductionBenchmarkResult>& results);

}  // namespace engine
