#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#include "engine/execution_context.hpp"
#include "engine/histogram.hpp"
#include "engine/processor.hpp"
#include "engine/types.hpp"

namespace {

std::vector<std::uint64_t> reference_cpu_histogram(const std::vector<std::uint8_t>& input) {
    std::vector<std::uint64_t> bins(engine::kHistogramBins, 0ULL);
    for (const std::uint8_t val : input) {
        ++bins[val];
    }
    return bins;
}

void assert_cuda_histogram_parity(const std::vector<std::uint8_t>& input) {
    const std::vector<std::uint64_t> expected = reference_cpu_histogram(input);

    std::vector<std::uint64_t> cpu_bins = {99ULL, 100ULL};
    const engine::Status cpu_status =
        engine::compute_histogram(input, cpu_bins, engine::Backend::Cpu);
    ASSERT_TRUE(cpu_status.ok()) << cpu_status.message;
    ASSERT_EQ(cpu_bins.size(), engine::kHistogramBins);
    EXPECT_EQ(cpu_bins, expected);

    if (!engine::is_backend_available(engine::Backend::CudaHistogramBaseline)) {
        return;
    }

    std::vector<std::uint64_t> base_bins = {77ULL, 88ULL};
    engine::GpuTimings base_timings;
    const engine::Status base_status = engine::compute_histogram(
        input, base_bins, engine::Backend::CudaHistogramBaseline, &base_timings);
    ASSERT_TRUE(base_status.ok()) << base_status.message;
    ASSERT_EQ(base_bins.size(), engine::kHistogramBins);
    EXPECT_EQ(base_bins, cpu_bins) << "Baseline mismatch for count=" << input.size();
    if (!input.empty()) {
        EXPECT_GT(base_timings.h2d_ms, 0.0f);
        EXPECT_GT(base_timings.kernel_ms, 0.0f);
        EXPECT_GT(base_timings.d2h_ms, 0.0f);
        EXPECT_GT(base_timings.total_ms, 0.0f);
    } else {
        EXPECT_FLOAT_EQ(base_timings.kernel_ms, 0.0f);
    }

    for (const auto cuda_backend : {engine::Backend::CudaHistogramOpt,
                                    engine::Backend::CudaHistogramAdvanced}) {
        engine::ExecutionContext ctx;
        std::vector<std::uint64_t> ctx_bins = {55ULL};
        engine::GpuTimings ctx_timings;
        const engine::Status ctx_status = engine::compute_histogram(
            input, ctx_bins, cuda_backend, ctx, &ctx_timings);
        ASSERT_TRUE(ctx_status.ok()) << ctx_status.message;
        ASSERT_EQ(ctx_bins.size(), engine::kHistogramBins);
        EXPECT_EQ(ctx_bins, cpu_bins)
            << "Mismatch on backend=" << engine::to_string(cuda_backend)
            << " for count=" << input.size();
        EXPECT_EQ(ctx_bins, base_bins);
        if (!input.empty()) {
            EXPECT_GT(ctx_timings.h2d_ms, 0.0f);
            EXPECT_GT(ctx_timings.kernel_ms, 0.0f);
            EXPECT_GT(ctx_timings.d2h_ms, 0.0f);
            EXPECT_GT(ctx_timings.total_ms, 0.0f);
        } else {
            EXPECT_FLOAT_EQ(ctx_timings.kernel_ms, 0.0f);
        }
    }
}

TEST(CpuHistogramTest, HandlesEmptyAndSingleElementAndResetsOutputTo256Bins) {
    std::vector<std::uint64_t> bins = {11ULL, 22ULL, 33ULL};
    const engine::Status empty_vec_status =
        engine::compute_histogram(std::vector<std::uint8_t>{}, bins, engine::Backend::Cpu);
    ASSERT_TRUE(empty_vec_status.ok()) << empty_vec_status.message;
    ASSERT_EQ(bins.size(), engine::kHistogramBins);
    for (std::size_t b = 0; b < engine::kHistogramBins; ++b) {
        EXPECT_EQ(bins[b], 0ULL);
    }

    bins = {7ULL};
    const engine::Status empty_ptr_status =
        engine::compute_histogram(nullptr, 0, bins, engine::Backend::Cpu);
    ASSERT_TRUE(empty_ptr_status.ok()) << empty_ptr_status.message;
    ASSERT_EQ(bins.size(), engine::kHistogramBins);
    EXPECT_EQ(std::accumulate(bins.begin(), bins.end(), std::uint64_t{0}), 0ULL);

    for (const std::uint8_t val : {std::uint8_t{0}, std::uint8_t{42}, std::uint8_t{255}}) {
        bins = {999ULL};
        ASSERT_TRUE(
            engine::compute_histogram(std::vector<std::uint8_t>{val}, bins, engine::Backend::Cpu)
                .ok());
        ASSERT_EQ(bins.size(), engine::kHistogramBins);
        EXPECT_EQ(bins[val], 1ULL);
        EXPECT_EQ(std::accumulate(bins.begin(), bins.end(), std::uint64_t{0}), 1ULL);
    }
}

TEST(CpuHistogramTest, CoversAll256ValuesRepeatedConstantUniformAndSkewedDistributions) {
    // All 256 byte values appearing once and three times cleanly.
    std::vector<std::uint8_t> all_once(256);
    std::iota(all_once.begin(), all_once.end(), std::uint8_t{0});
    std::vector<std::uint64_t> bins;
    ASSERT_TRUE(engine::compute_histogram(all_once, bins, engine::Backend::Cpu).ok());
    ASSERT_EQ(bins.size(), engine::kHistogramBins);
    for (std::size_t b = 0; b < engine::kHistogramBins; ++b) {
        EXPECT_EQ(bins[b], 1ULL);
    }

    std::vector<std::uint8_t> repeated;
    repeated.reserve(768);
    for (int r = 0; r < 3; ++r) {
        repeated.insert(repeated.end(), all_once.begin(), all_once.end());
    }
    ASSERT_TRUE(engine::compute_histogram(repeated, bins, engine::Backend::Cpu).ok());
    for (std::size_t b = 0; b < engine::kHistogramBins; ++b) {
        EXPECT_EQ(bins[b], 3ULL);
    }

    // Constant distribution puts 100% of counts in bin 128.
    std::vector<std::uint8_t> constant_data;
    ASSERT_TRUE(engine::make_deterministic_histogram_input(
                    4099, constant_data, engine::HistogramDistribution::Constant)
                    .ok());
    ASSERT_TRUE(engine::compute_histogram(constant_data, bins, engine::Backend::Cpu).ok());
    EXPECT_EQ(bins[128], 4099ULL);
    EXPECT_EQ(std::accumulate(bins.begin(), bins.end(), std::uint64_t{0}), 4099ULL);

    // Skewed distribution concentrates >95% of counts into bin 42.
    std::vector<std::uint8_t> skewed_data;
    ASSERT_TRUE(engine::make_deterministic_histogram_input(
                    65536, skewed_data, engine::HistogramDistribution::Skewed)
                    .ok());
    ASSERT_TRUE(engine::compute_histogram(skewed_data, bins, engine::Backend::Cpu).ok());
    EXPECT_EQ(std::accumulate(bins.begin(), bins.end(), std::uint64_t{0}), 65536ULL);
    EXPECT_GT(bins[42], 62000ULL);

    // Uniform deterministic distribution populates all 256 bins balanced cleanly.
    std::vector<std::uint8_t> uniform_data;
    ASSERT_TRUE(engine::make_deterministic_histogram_input(
                    65536, uniform_data, engine::HistogramDistribution::Uniform)
                    .ok());
    ASSERT_TRUE(engine::compute_histogram(uniform_data, bins, engine::Backend::Cpu).ok());
    EXPECT_EQ(std::accumulate(bins.begin(), bins.end(), std::uint64_t{0}), 65536ULL);
    for (std::size_t b = 0; b < engine::kHistogramBins; ++b) {
        EXPECT_GT(bins[b], 150ULL);
    }
}

TEST(CpuHistogramTest, HandlesPartialBlockAndLargeSizesMatchingReference) {
    const std::vector<std::size_t> counts = {
        3, 17, 255, 256, 257, 1023, 1024, 1025, 65536, 65537, 262144, 1048576};
    for (const std::size_t n : counts) {
        std::vector<std::uint8_t> input;
        ASSERT_TRUE(engine::make_deterministic_histogram_input(
                        n, input, engine::HistogramDistribution::Uniform)
                        .ok());
        std::vector<std::uint64_t> bins;
        ASSERT_TRUE(engine::compute_histogram(input, bins, engine::Backend::Cpu).ok());
        EXPECT_EQ(bins, reference_cpu_histogram(input)) << "Mismatch at n=" << n;
        EXPECT_EQ(std::accumulate(bins.begin(), bins.end(), std::uint64_t{0}), n);
    }
}

TEST(CpuHistogramTest, SupportsByteAliasingAndRejectsInvalidInputsAndStubBackends) {
    const std::vector<std::uint64_t> kSentinel = {12ULL, 34ULL, 56ULL};
    std::vector<std::uint64_t> bins = kSentinel;

    EXPECT_EQ(engine::compute_histogram(nullptr, 10, bins, engine::Backend::Cpu).code,
              engine::StatusCode::InvalidArgument);
    EXPECT_EQ(bins, kSentinel);

    // Input pointing directly into out_bins buffer memory must not corrupt reads.
    std::vector<std::uint64_t> alias_bins(32, 0x0102030405060708ULL);
    const std::uint8_t* raw_bytes = reinterpret_cast<const std::uint8_t*>(alias_bins.data());
    const std::size_t byte_len = alias_bins.size() * sizeof(std::uint64_t);
    const std::vector<std::uint8_t> snapshot(raw_bytes, raw_bytes + byte_len);
    const std::vector<std::uint64_t> expected = reference_cpu_histogram(snapshot);
    ASSERT_TRUE(engine::compute_histogram(raw_bytes, byte_len, alias_bins, engine::Backend::Cpu)
                    .ok());
    EXPECT_EQ(alias_bins, expected);

    // Unsupported image/matrix backends reject cleanly.
    const std::vector<std::uint8_t> sample = {1, 2, 3, 2};
    bins = kSentinel;
    const engine::Status wrong_backend =
        engine::compute_histogram(sample, bins, engine::Backend::CudaMatmulOpt);
    if (engine::is_backend_available(engine::Backend::CudaMatmulOpt)) {
        EXPECT_EQ(wrong_backend.code, engine::StatusCode::NotImplemented);
    } else {
        EXPECT_EQ(wrong_backend.code, engine::StatusCode::BackendUnavailable);
    }
    EXPECT_EQ(bins, kSentinel);

#if !ENGINE_HAS_CUDA
    for (const auto cuda_backend : {engine::Backend::CudaHistogramBaseline,
                                    engine::Backend::CudaHistogramOpt,
                                    engine::Backend::CudaHistogramAdvanced}) {
        bins = kSentinel;
        EXPECT_EQ(engine::compute_histogram(sample, bins, cuda_backend).code,
                  engine::StatusCode::BackendUnavailable);
        EXPECT_EQ(bins, kSentinel);
    }
#endif
}

TEST(CpuHistogramTest, DistributionParsingBenchmarkAndCsvWorkProperly) {
    EXPECT_EQ(engine::parse_histogram_distribution("uniform"),
              engine::HistogramDistribution::Uniform);
    EXPECT_EQ(engine::parse_histogram_distribution("random"),
              engine::HistogramDistribution::Uniform);
    EXPECT_EQ(engine::parse_histogram_distribution("skewed"),
              engine::HistogramDistribution::Skewed);
    EXPECT_EQ(engine::parse_histogram_distribution("skew"),
              engine::HistogramDistribution::Skewed);
    EXPECT_EQ(engine::parse_histogram_distribution("constant"),
              engine::HistogramDistribution::Constant);
    EXPECT_EQ(engine::parse_histogram_distribution("const"),
              engine::HistogramDistribution::Constant);
    EXPECT_FALSE(engine::parse_histogram_distribution("gaussian").has_value());
    EXPECT_EQ(engine::to_string(engine::HistogramDistribution::Uniform), "uniform");
    EXPECT_EQ(engine::to_string(engine::HistogramDistribution::Skewed), "skewed");
    EXPECT_EQ(engine::to_string(engine::HistogramDistribution::Constant), "constant");

    std::vector<engine::HistogramBenchmarkResult> results;
    for (const auto dist : {engine::HistogramDistribution::Uniform,
                            engine::HistogramDistribution::Skewed,
                            engine::HistogramDistribution::Constant}) {
        std::vector<std::uint8_t> input;
        ASSERT_TRUE(engine::make_deterministic_histogram_input(8192, input, dist).ok());

        engine::HistogramBenchmarkConfig cfg;
        cfg.backend = engine::Backend::Cpu;
        cfg.warmup_iterations = 1;
        cfg.measured_iterations = 3;
        cfg.distribution = dist;

        engine::HistogramBenchmarkResult res;
        ASSERT_TRUE(engine::run_histogram_benchmark(input, cfg, res).ok());
        EXPECT_EQ(res.backend, engine::Backend::Cpu);
        EXPECT_EQ(res.distribution, dist);
        EXPECT_EQ(res.element_count, 8192u);
        EXPECT_GT(res.elements_per_sec, 0.0);
        EXPECT_GT(res.effective_gb_per_sec, 0.0);
        EXPECT_GT(res.end_to_end_stats.median_ms, 0.0);
        results.push_back(res);
    }

    const std::filesystem::path tmp_csv =
        std::filesystem::temp_directory_path() / "test_histogram_benchmark.csv";
    std::filesystem::remove(tmp_csv);
    ASSERT_TRUE(engine::write_histogram_benchmarks_csv(tmp_csv.string(), results).ok());

    std::ifstream in(tmp_csv);
    ASSERT_TRUE(in.is_open());
    std::string header;
    ASSERT_TRUE(std::getline(in, header));
    EXPECT_EQ(header, engine::format_histogram_csv_header());
    for (const auto& expected_res : results) {
        std::string row;
        ASSERT_TRUE(std::getline(in, row));
        EXPECT_EQ(row, engine::format_histogram_csv_row(expected_res));
    }
    in.close();
    std::filesystem::remove(tmp_csv);

    engine::HistogramBenchmarkConfig bad_cfg;
    engine::HistogramBenchmarkResult dummy;
    EXPECT_EQ(engine::run_histogram_benchmark({}, bad_cfg, dummy).code,
              engine::StatusCode::InvalidArgument);
    bad_cfg.warmup_iterations = -1;
    std::vector<std::uint8_t> one = {1};
    EXPECT_EQ(engine::run_histogram_benchmark(one, bad_cfg, dummy).code,
              engine::StatusCode::InvalidArgument);
    bad_cfg.warmup_iterations = 0;
    bad_cfg.measured_iterations = 0;
    EXPECT_EQ(engine::run_histogram_benchmark(one, bad_cfg, dummy).code,
              engine::StatusCode::InvalidArgument);
}

TEST(CudaHistogramParityTest, MatchesCpuAcrossEdgeSizesAndAllDistributions) {
    if (!engine::is_backend_available(engine::Backend::CudaHistogramBaseline) ||
        !engine::is_backend_available(engine::Backend::CudaHistogramOpt) ||
        !engine::is_backend_available(engine::Backend::CudaHistogramAdvanced)) {
        GTEST_SKIP()
            << "CUDA backend unavailable in this environment; skipping CUDA histogram parity tests.";
    }

    assert_cuda_histogram_parity({});
    assert_cuda_histogram_parity({0});
    assert_cuda_histogram_parity({255});

    std::vector<std::uint8_t> all_256(256);
    std::iota(all_256.begin(), all_256.end(), std::uint8_t{0});
    assert_cuda_histogram_parity(all_256);

    const std::vector<std::size_t> counts = {
        1,
        3,
        17,
        255,
        256,
        257,
        1023,
        1024,
        1025,
        65536,
        65537,
        262144,
        1048576,
        1048579,
        4194304,
        16777216};
    for (const auto dist : {engine::HistogramDistribution::Uniform,
                            engine::HistogramDistribution::Skewed,
                            engine::HistogramDistribution::Constant}) {
        for (const std::size_t n : counts) {
            std::vector<std::uint8_t> input;
            ASSERT_TRUE(engine::make_deterministic_histogram_input(n, input, dist).ok());
            assert_cuda_histogram_parity(input);
        }
    }
}

TEST(CudaHistogramParityTest, ReusesExecutionContextAcrossGrowShrinkConsecutiveAndResetCalls) {
    if (!engine::is_backend_available(engine::Backend::CudaHistogramBaseline) ||
        !engine::is_backend_available(engine::Backend::CudaHistogramOpt) ||
        !engine::is_backend_available(engine::Backend::CudaHistogramAdvanced)) {
        GTEST_SKIP()
            << "CUDA backend unavailable in this environment; skipping CUDA histogram context reuse tests.";
    }

    for (const auto backend : {engine::Backend::CudaHistogramOpt,
                               engine::Backend::CudaHistogramAdvanced}) {
        engine::ExecutionContext ctx;
        std::vector<std::uint64_t> bins;

        // Step 1: Constant 4096.
        std::vector<std::uint8_t> const_data;
        ASSERT_TRUE(engine::make_deterministic_histogram_input(
                        4096, const_data, engine::HistogramDistribution::Constant)
                        .ok());
        ASSERT_TRUE(engine::compute_histogram(const_data, bins, backend, ctx).ok());
        EXPECT_EQ(bins, reference_cpu_histogram(const_data));
        const std::size_t allocs_initial = ctx.device_alloc_count();
        const std::size_t pinned_initial = ctx.pinned_alloc_count();
        EXPECT_GT(allocs_initial, 0u);
        EXPECT_TRUE(ctx.last_used_pinned_input());
        EXPECT_TRUE(ctx.last_used_pinned_output());

        // Step 2: Consecutive call on smaller Uniform 513 (shrink reuse, zero new allocs).
        std::vector<std::uint8_t> uniform_small;
        ASSERT_TRUE(engine::make_deterministic_histogram_input(
                        513, uniform_small, engine::HistogramDistribution::Uniform)
                        .ok());
        ASSERT_TRUE(engine::compute_histogram(uniform_small, bins, backend, ctx).ok());
        EXPECT_EQ(bins, reference_cpu_histogram(uniform_small));
        EXPECT_EQ(bins[128], reference_cpu_histogram(uniform_small)[128]);
        EXPECT_EQ(ctx.device_alloc_count(), allocs_initial);
        EXPECT_EQ(ctx.pinned_alloc_count(), pinned_initial);

        // Step 3: Live grow on Skewed 8193 (> 4096) grows input capacity cleanly without stale bins.
        std::vector<std::uint8_t> skewed_large;
        ASSERT_TRUE(engine::make_deterministic_histogram_input(
                        8193, skewed_large, engine::HistogramDistribution::Skewed)
                        .ok());
        ASSERT_TRUE(engine::compute_histogram(skewed_large, bins, backend, ctx).ok());
        EXPECT_EQ(bins, reference_cpu_histogram(skewed_large));
        const std::size_t allocs_after_grow = ctx.device_alloc_count();
        EXPECT_GT(allocs_after_grow, allocs_initial);

        // Step 4: Shrink reuse again (257) reuses grown buffers cleanly.
        std::vector<std::uint8_t> small_const(257, std::uint8_t{77});
        ASSERT_TRUE(engine::compute_histogram(small_const, bins, backend, ctx).ok());
        EXPECT_EQ(bins, reference_cpu_histogram(small_const));
        EXPECT_EQ(ctx.device_alloc_count(), allocs_after_grow);

        // Step 5: Empty input clears counters cleanly to 256 zeros.
        ASSERT_TRUE(
            engine::compute_histogram(std::vector<std::uint8_t>{}, bins, backend, ctx).ok());
        ASSERT_EQ(bins.size(), engine::kHistogramBins);
        EXPECT_EQ(std::accumulate(bins.begin(), bins.end(), std::uint64_t{0}), 0ULL);

        // Step 6: Reset frees buffers and remains reusable.
        ASSERT_TRUE(ctx.reset().ok());
        EXPECT_FALSE(ctx.is_initialized());
        ASSERT_TRUE(engine::compute_histogram(const_data, bins, backend, ctx).ok());
        EXPECT_TRUE(ctx.is_initialized());
        EXPECT_EQ(bins, reference_cpu_histogram(const_data));
        EXPECT_GT(ctx.device_alloc_count(), allocs_after_grow);

        // Step 7: Bounded pinned limit triggers safe pageable fallback without error.
        engine::ExecutionContextOptions bounded_opts;
        bounded_opts.enable_pinned_memory = true;
        bounded_opts.max_pinned_bytes_per_buffer = 1024;
        engine::ExecutionContext bounded_ctx(bounded_opts);
        ASSERT_TRUE(engine::compute_histogram(uniform_small, bins, backend, bounded_ctx).ok());
        EXPECT_EQ(bins, reference_cpu_histogram(uniform_small));
        EXPECT_TRUE(bounded_ctx.last_used_pinned_input());
        ASSERT_TRUE(engine::compute_histogram(const_data, bins, backend, bounded_ctx).ok());
        EXPECT_EQ(bins, reference_cpu_histogram(const_data));
        EXPECT_FALSE(bounded_ctx.last_used_pinned_input());

        // Step 8: Fully disabled pinned memory executes pageable async path cleanly.
        engine::ExecutionContextOptions pageable_opts;
        pageable_opts.enable_pinned_memory = false;
        engine::ExecutionContext pageable_ctx(pageable_opts);
        ASSERT_TRUE(engine::compute_histogram(skewed_large, bins, backend, pageable_ctx).ok());
        EXPECT_EQ(bins, reference_cpu_histogram(skewed_large));
        EXPECT_FALSE(pageable_ctx.last_used_pinned_input());
        EXPECT_FALSE(pageable_ctx.last_used_pinned_output());
    }
}

TEST(CudaHistogramParityTest, RejectsInvalidInputWithoutMutatingOutputAndRunsBenchmarks) {
    if (!engine::is_backend_available(engine::Backend::CudaHistogramBaseline) ||
        !engine::is_backend_available(engine::Backend::CudaHistogramOpt) ||
        !engine::is_backend_available(engine::Backend::CudaHistogramAdvanced)) {
        GTEST_SKIP()
            << "CUDA backend unavailable in this environment; skipping CUDA histogram error & benchmark tests.";
    }

    const std::vector<std::uint64_t> kSentinel = {123ULL, 456ULL};
    for (const auto backend : {engine::Backend::CudaHistogramBaseline,
                               engine::Backend::CudaHistogramOpt,
                               engine::Backend::CudaHistogramAdvanced}) {
        std::vector<std::uint64_t> bins = kSentinel;
        EXPECT_EQ(engine::compute_histogram(nullptr, 16, bins, backend).code,
                  engine::StatusCode::InvalidArgument);
        EXPECT_EQ(bins, kSentinel);

        // Input aliasing caller out_bins must not corrupt D2H output on CUDA backends.
        std::vector<std::uint64_t> alias_bins(32, 0x0102030405060708ULL);
        const std::uint8_t* raw_bytes =
            reinterpret_cast<const std::uint8_t*>(alias_bins.data());
        const std::size_t byte_len = alias_bins.size() * sizeof(std::uint64_t);
        const std::vector<std::uint8_t> snapshot(raw_bytes, raw_bytes + byte_len);
        ASSERT_TRUE(engine::compute_histogram(raw_bytes, byte_len, alias_bins, backend).ok());
        EXPECT_EQ(alias_bins, reference_cpu_histogram(snapshot));
    }

    for (const auto dist : {engine::HistogramDistribution::Uniform,
                            engine::HistogramDistribution::Skewed,
                            engine::HistogramDistribution::Constant}) {
        std::vector<std::uint8_t> bench_input;
        ASSERT_TRUE(engine::make_deterministic_histogram_input(65536, bench_input, dist).ok());
        for (const bool pinned : {true, false}) {
            for (const auto backend : {engine::Backend::CudaHistogramBaseline,
                                       engine::Backend::CudaHistogramOpt,
                                       engine::Backend::CudaHistogramAdvanced}) {
                engine::HistogramBenchmarkConfig cfg;
                cfg.backend = backend;
                cfg.warmup_iterations = 1;
                cfg.measured_iterations = 3;
                cfg.enable_pinned_memory = pinned;
                cfg.distribution = dist;

                engine::HistogramBenchmarkResult res;
                ASSERT_TRUE(engine::run_histogram_benchmark(bench_input, cfg, res).ok());
                EXPECT_GT(res.elements_per_sec, 0.0);
                EXPECT_GT(res.effective_gb_per_sec, 0.0);
                EXPECT_GT(res.kernel_stats.median_ms, 0.0);
            }
        }
    }
}

TEST(CudaHistogramParityTest, HandlesMovedFromAndInvalidCallsWithoutCorruptingContext) {
    if (!engine::is_backend_available(engine::Backend::CudaHistogramOpt) ||
        !engine::is_backend_available(engine::Backend::CudaHistogramAdvanced)) {
        GTEST_SKIP()
            << "CUDA backend unavailable in this environment; skipping CUDA histogram negative context tests.";
    }

    const std::vector<std::uint64_t> kSentinel = {321ULL, 654ULL, 987ULL};
    std::vector<std::uint8_t> initial_valid;
    ASSERT_TRUE(engine::make_deterministic_histogram_input(
                    513, initial_valid, engine::HistogramDistribution::Uniform)
                    .ok());
    std::vector<std::uint8_t> followup_valid;
    ASSERT_TRUE(engine::make_deterministic_histogram_input(
                    257, followup_valid, engine::HistogramDistribution::Skewed)
                    .ok());

    for (const auto backend :
         {engine::Backend::CudaHistogramOpt, engine::Backend::CudaHistogramAdvanced}) {
        engine::ExecutionContext ctx;
        std::vector<std::uint64_t> bins;
        ASSERT_TRUE(engine::compute_histogram(initial_valid, bins, backend, ctx).ok());
        EXPECT_EQ(bins, reference_cpu_histogram(initial_valid));
        EXPECT_TRUE(ctx.is_initialized());

        const std::size_t allocs_before = ctx.device_alloc_count();
        const std::size_t pinned_before = ctx.pinned_alloc_count();
        const std::size_t streams_before = ctx.stream_create_count();

        // Invalid call on active ExecutionContext fails without mutating output or context state.
        bins = kSentinel;
        EXPECT_EQ(engine::compute_histogram(nullptr, 16, bins, backend, ctx).code,
                  engine::StatusCode::InvalidArgument);
        EXPECT_EQ(bins, kSentinel);
        EXPECT_TRUE(ctx.is_initialized());
        EXPECT_EQ(ctx.device_alloc_count(), allocs_before);
        EXPECT_EQ(ctx.pinned_alloc_count(), pinned_before);
        EXPECT_EQ(ctx.stream_create_count(), streams_before);

        // Same ExecutionContext remains healthy and reuses allocations for subsequent valid calls.
        ASSERT_TRUE(engine::compute_histogram(followup_valid, bins, backend, ctx).ok());
        EXPECT_EQ(bins, reference_cpu_histogram(followup_valid));
        EXPECT_EQ(ctx.device_alloc_count(), allocs_before);
        EXPECT_EQ(ctx.pinned_alloc_count(), pinned_before);

        // Moved-from ExecutionContext rejects non-empty histogram calls without mutating output.
        engine::ExecutionContext moved_target = std::move(ctx);
        bins = kSentinel;
        EXPECT_EQ(engine::compute_histogram(followup_valid, bins, backend, ctx).code,
                  engine::StatusCode::InvalidArgument);
        EXPECT_EQ(bins, kSentinel);
        EXPECT_FALSE(ctx.is_initialized());

        // Destination context retains ownership cleanly.
        ASSERT_TRUE(
            engine::compute_histogram(initial_valid, bins, backend, moved_target).ok());
        EXPECT_EQ(bins, reference_cpu_histogram(initial_valid));
    }
}

}  // namespace
