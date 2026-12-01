#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "engine/benchmark.hpp"
#include "engine/execution_context.hpp"
#include "engine/types.hpp"

namespace engine {

struct ScanBenchmarkConfig {
    Backend backend = Backend::Cpu;
    int warmup_iterations = 3;
    int measured_iterations = 10;
    bool enable_pinned_memory = true;
};

struct ScanBenchmarkResult {
    Backend backend = Backend::Cpu;
    std::size_t element_count = 0;
    int warmup_iterations = 0;
    int measured_iterations = 0;
    double elements_per_sec = 0.0;
    double effective_gb_per_sec = 0.0;

    TimingStats end_to_end_stats{};
    TimingStats total_stats{};
    TimingStats h2d_stats{};
    TimingStats kernel_stats{};
    TimingStats d2h_stats{};
};

// Computes inclusive prefix sum of int32_t elements:
//   output[0] = input[0], output[i] = output[i - 1] + input[i].
// Empty inputs (count == 0) succeed cleanly with an empty output.
// Detects signed 32-bit overflow cleanly using 64-bit internal accumulation
// and returns StatusCode::InvalidArgument without mutating output if any
// true prefix sum falls outside [INT32_MIN, INT32_MAX].
// Supports Backend::Cpu, Backend::CudaScanBaseline, and Backend::CudaScanOpt.
Status inclusive_scan(const std::int32_t* data,
                      std::size_t count,
                      std::vector<std::int32_t>& output,
                      Backend backend = Backend::Cpu,
                      GpuTimings* out_timings = nullptr);

Status inclusive_scan(const std::vector<std::int32_t>& input,
                      std::vector<std::int32_t>& output,
                      Backend backend = Backend::Cpu,
                      GpuTimings* out_timings = nullptr);

// Overload accepting caller-owned ExecutionContext for buffer and stream reuse
// on Backend::CudaScanOpt.
Status inclusive_scan(const std::int32_t* data,
                      std::size_t count,
                      std::vector<std::int32_t>& output,
                      Backend backend,
                      ExecutionContext& context,
                      GpuTimings* out_timings = nullptr);

Status inclusive_scan(const std::vector<std::int32_t>& input,
                      std::vector<std::int32_t>& output,
                      Backend backend,
                      ExecutionContext& context,
                      GpuTimings* out_timings = nullptr);

// Populates a deterministic mixed-sign int32_t array safe against overflow
// across all benchmark sizes up to 16,777,216 elements.
Status make_deterministic_scan_input(std::size_t count,
                                     std::vector<std::int32_t>& out_data);

Status run_scan_benchmark(const std::vector<std::int32_t>& input,
                          const ScanBenchmarkConfig& config,
                          ScanBenchmarkResult& out_result);

std::string format_scan_csv_header();
std::string format_scan_csv_row(const ScanBenchmarkResult& result);
Status write_scan_benchmarks_csv(const std::string& path,
                                 const std::vector<ScanBenchmarkResult>& results);

}  // namespace engine
