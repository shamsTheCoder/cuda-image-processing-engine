#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "engine/benchmark.hpp"
#include "engine/execution_context.hpp"
#include "engine/types.hpp"

namespace engine {

inline constexpr std::size_t kHistogramBins = 256;

enum class HistogramDistribution {
    Uniform,
    Skewed,
    Constant,
};

struct HistogramBenchmarkConfig {
    Backend backend = Backend::Cpu;
    int warmup_iterations = 3;
    int measured_iterations = 10;
    bool enable_pinned_memory = true;
    HistogramDistribution distribution = HistogramDistribution::Uniform;
};

struct HistogramBenchmarkResult {
    Backend backend = Backend::Cpu;
    HistogramDistribution distribution = HistogramDistribution::Uniform;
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

std::string to_string(HistogramDistribution dist);
std::optional<HistogramDistribution> parse_histogram_distribution(const std::string& text);

// Computes a 256-bin histogram of uint8_t elements:
//   out_bins[b] = count of indices i in [0, count) with data[i] == b.
// Output always contains exactly 256 uint64_t entries (all 0 when count == 0).
// On invalid input or backend error, out_bins is left unmodified.
// Supports Backend::Cpu, Backend::CudaHistogramBaseline, Backend::CudaHistogramOpt,
// and Backend::CudaHistogramAdvanced.
Status compute_histogram(const std::uint8_t* data,
                         std::size_t count,
                         std::vector<std::uint64_t>& out_bins,
                         Backend backend = Backend::Cpu,
                         GpuTimings* out_timings = nullptr);

Status compute_histogram(const std::vector<std::uint8_t>& input,
                         std::vector<std::uint64_t>& out_bins,
                         Backend backend = Backend::Cpu,
                         GpuTimings* out_timings = nullptr);

// Overload accepting caller-owned ExecutionContext for buffer and stream reuse
// on Backend::CudaHistogramOpt and Backend::CudaHistogramAdvanced.
Status compute_histogram(const std::uint8_t* data,
                         std::size_t count,
                         std::vector<std::uint64_t>& out_bins,
                         Backend backend,
                         ExecutionContext& context,
                         GpuTimings* out_timings = nullptr);

Status compute_histogram(const std::vector<std::uint8_t>& input,
                         std::vector<std::uint64_t>& out_bins,
                         Backend backend,
                         ExecutionContext& context,
                         GpuTimings* out_timings = nullptr);

// Populates a deterministic uint8_t test array following the requested distribution.
Status make_deterministic_histogram_input(
    std::size_t count,
    std::vector<std::uint8_t>& out_data,
    HistogramDistribution distribution = HistogramDistribution::Uniform);

Status run_histogram_benchmark(const std::vector<std::uint8_t>& input,
                               const HistogramBenchmarkConfig& config,
                               HistogramBenchmarkResult& out_result);

std::string format_histogram_csv_header();
std::string format_histogram_csv_row(const HistogramBenchmarkResult& result);
Status write_histogram_benchmarks_csv(
    const std::string& path,
    const std::vector<HistogramBenchmarkResult>& results);

}  // namespace engine
