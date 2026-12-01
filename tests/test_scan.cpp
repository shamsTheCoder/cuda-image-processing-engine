#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "engine/execution_context.hpp"
#include "engine/processor.hpp"
#include "engine/scan.hpp"
#include "engine/types.hpp"

namespace {

std::vector<std::int32_t> reference_cpu_scan(const std::vector<std::int32_t>& input) {
    std::vector<std::int32_t> out(input.size());
    std::int64_t running = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        running += static_cast<std::int64_t>(input[i]);
        out[i] = static_cast<std::int32_t>(running);
    }
    return out;
}

void assert_cuda_scan_parity(const std::vector<std::int32_t>& input) {
    std::vector<std::int32_t> cpu_out;
    const engine::Status cpu_status =
        engine::inclusive_scan(input, cpu_out, engine::Backend::Cpu);
    ASSERT_TRUE(cpu_status.ok()) << cpu_status.message;

    if (!engine::is_backend_available(engine::Backend::CudaScanBaseline)) {
        return;
    }

    std::vector<std::int32_t> base_out;
    engine::GpuTimings base_timings;
    const engine::Status base_status = engine::inclusive_scan(
        input, base_out, engine::Backend::CudaScanBaseline, &base_timings);
    ASSERT_TRUE(base_status.ok()) << base_status.message;
    EXPECT_EQ(base_out, cpu_out) << "Baseline mismatch for count=" << input.size();
    if (!input.empty()) {
        EXPECT_GT(base_timings.h2d_ms, 0.0f);
        EXPECT_GT(base_timings.kernel_ms, 0.0f);
        EXPECT_GT(base_timings.d2h_ms, 0.0f);
        EXPECT_GT(base_timings.total_ms, 0.0f);
    }

    engine::ExecutionContext ctx;
    std::vector<std::int32_t> opt_out;
    engine::GpuTimings opt_timings;
    const engine::Status opt_status = engine::inclusive_scan(
        input, opt_out, engine::Backend::CudaScanOpt, ctx, &opt_timings);
    ASSERT_TRUE(opt_status.ok()) << opt_status.message;
    EXPECT_EQ(opt_out, cpu_out) << "Optimized scan mismatch for count=" << input.size();
    EXPECT_EQ(opt_out, base_out);
    if (!input.empty()) {
        EXPECT_GT(opt_timings.h2d_ms, 0.0f);
        EXPECT_GT(opt_timings.kernel_ms, 0.0f);
        EXPECT_GT(opt_timings.d2h_ms, 0.0f);
        EXPECT_GT(opt_timings.total_ms, 0.0f);
    }
}

TEST(CpuScanTest, HandlesEmptyAndSingleAndTwoElementArrays) {
    std::vector<std::int32_t> output = {99, 100};
    const engine::Status empty_vec_status =
        engine::inclusive_scan(std::vector<std::int32_t>{}, output, engine::Backend::Cpu);
    ASSERT_TRUE(empty_vec_status.ok()) << empty_vec_status.message;
    EXPECT_TRUE(output.empty());

    output = {7};
    const engine::Status empty_ptr_status =
        engine::inclusive_scan(nullptr, 0, output, engine::Backend::Cpu);
    ASSERT_TRUE(empty_ptr_status.ok()) << empty_ptr_status.message;
    EXPECT_TRUE(output.empty());

    const std::int32_t kMin = std::numeric_limits<std::int32_t>::min();
    const std::int32_t kMax = std::numeric_limits<std::int32_t>::max();
    const std::vector<std::vector<std::int32_t>> small_cases = {
        {0},
        {42},
        {-7},
        {kMax},
        {kMin},
        {3, 5},
        {kMax, -kMax},
        {kMin, kMax},
    };
    for (const auto& input : small_cases) {
        ASSERT_TRUE(engine::inclusive_scan(input, output, engine::Backend::Cpu).ok());
        EXPECT_EQ(output, reference_cpu_scan(input));
    }
}

TEST(CpuScanTest, MatchesKnownExamplesZerosPositiveNegativeAndMixedArrays) {
    std::vector<std::int32_t> output;

    const std::vector<std::int32_t> canonical = {1, 2, 3, 4, 5};
    ASSERT_TRUE(engine::inclusive_scan(canonical, output, engine::Backend::Cpu).ok());
    EXPECT_EQ(output, (std::vector<std::int32_t>{1, 3, 6, 10, 15}));

    const std::vector<std::int32_t> zeros(37, 0);
    ASSERT_TRUE(engine::inclusive_scan(zeros, output, engine::Backend::Cpu).ok());
    EXPECT_EQ(output, zeros);

    const std::vector<std::int32_t> negatives = {-1, -2, -3, -4, -5};
    ASSERT_TRUE(engine::inclusive_scan(negatives, output, engine::Backend::Cpu).ok());
    EXPECT_EQ(output, (std::vector<std::int32_t>{-1, -3, -6, -10, -15}));

    const std::vector<std::int32_t> mixed = {5, -5, 10, -3, -7, 0, 4};
    ASSERT_TRUE(engine::inclusive_scan(mixed, output, engine::Backend::Cpu).ok());
    EXPECT_EQ(output, (std::vector<std::int32_t>{5, 0, 10, 7, 0, 0, 4}));
}

TEST(CpuScanTest, HandlesOddBlockBoundaryAndMultiThousandLengths) {
    const std::vector<std::size_t> lengths = {
        3, 4, 7, 15, 16, 17, 255, 256, 257, 1023, 1024, 1025, 65537};

    for (const std::size_t n : lengths) {
        std::vector<std::int32_t> input;
        ASSERT_TRUE(engine::make_deterministic_scan_input(n, input).ok());
        std::vector<std::int32_t> output;
        ASSERT_TRUE(engine::inclusive_scan(input, output, engine::Backend::Cpu).ok());
        EXPECT_EQ(output, reference_cpu_scan(input)) << "Mismatch for n=" << n;
    }
}

TEST(CpuScanTest, DetectsOverflowWithoutSignedUbOrMutatingOutput) {
    const std::int32_t kMin = std::numeric_limits<std::int32_t>::min();
    const std::int32_t kMax = std::numeric_limits<std::int32_t>::max();
    const std::vector<std::int32_t> kSentinel = {11, 22, 33};

    // Positive overflow at final step.
    std::vector<std::int32_t> out = kSentinel;
    engine::Status status = engine::inclusive_scan(
        std::vector<std::int32_t>{kMax, 1}, out, engine::Backend::Cpu);
    EXPECT_EQ(status.code, engine::StatusCode::InvalidArgument);
    EXPECT_EQ(out, kSentinel);

    // Negative overflow at final step.
    out = kSentinel;
    status = engine::inclusive_scan(
        std::vector<std::int32_t>{kMin, -1}, out, engine::Backend::Cpu);
    EXPECT_EQ(status.code, engine::StatusCode::InvalidArgument);
    EXPECT_EQ(out, kSentinel);

    // Intermediate prefix overflows int32_t even though total sum fits cleanly.
    out = kSentinel;
    status = engine::inclusive_scan(
        std::vector<std::int32_t>{2000000000, 1000000000, -1500000000},
        out,
        engine::Backend::Cpu);
    EXPECT_EQ(status.code, engine::StatusCode::InvalidArgument);
    EXPECT_EQ(out, kSentinel);

    // Alternating +/-2e9 never overflows int32_t at any prefix.
    std::vector<std::int32_t> valid_out;
    status = engine::inclusive_scan(
        std::vector<std::int32_t>{2000000000, -2000000000, 1},
        valid_out,
        engine::Backend::Cpu);
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(valid_out, (std::vector<std::int32_t>{2000000000, 0, 1}));
}

TEST(CpuScanTest, SupportsInPlaceAliasingAndValidatesArguments) {
    std::vector<std::int32_t> buf = {1, 2, 3, 4, 5, -2, 8};
    const std::vector<std::int32_t> expected = reference_cpu_scan(buf);
    ASSERT_TRUE(engine::inclusive_scan(buf, buf, engine::Backend::Cpu).ok());
    EXPECT_EQ(buf, expected);

    std::vector<std::int32_t> output;
    EXPECT_EQ(engine::inclusive_scan(nullptr, 5, output, engine::Backend::Cpu).code,
              engine::StatusCode::InvalidArgument);

    const engine::Status wrong_backend =
        engine::inclusive_scan(buf, output, engine::Backend::CudaMatmulOpt);
    if (engine::is_backend_available(engine::Backend::CudaMatmulOpt)) {
        EXPECT_EQ(wrong_backend.code, engine::StatusCode::NotImplemented);
    } else {
        EXPECT_EQ(wrong_backend.code, engine::StatusCode::BackendUnavailable);
    }

#if !ENGINE_HAS_CUDA
    EXPECT_EQ(engine::inclusive_scan(buf, output, engine::Backend::CudaScanBaseline).code,
              engine::StatusCode::BackendUnavailable);
    EXPECT_EQ(engine::inclusive_scan(buf, output, engine::Backend::CudaScanOpt).code,
              engine::StatusCode::BackendUnavailable);
#endif
}

TEST(CpuScanTest, BenchmarkAndCsvExportWorkAndRejectInvalidInputs) {
    std::vector<std::int32_t> input;
    ASSERT_TRUE(engine::make_deterministic_scan_input(4096, input).ok());

    engine::ScanBenchmarkConfig cfg;
    cfg.backend = engine::Backend::Cpu;
    cfg.warmup_iterations = 1;
    cfg.measured_iterations = 3;

    engine::ScanBenchmarkResult res;
    ASSERT_TRUE(engine::run_scan_benchmark(input, cfg, res).ok());
    EXPECT_EQ(res.backend, engine::Backend::Cpu);
    EXPECT_EQ(res.element_count, 4096u);
    EXPECT_EQ(res.warmup_iterations, 1);
    EXPECT_EQ(res.measured_iterations, 3);
    EXPECT_GT(res.elements_per_sec, 0.0);
    EXPECT_GT(res.effective_gb_per_sec, 0.0);
    EXPECT_GT(res.end_to_end_stats.median_ms, 0.0);
    EXPECT_GT(res.total_stats.median_ms, 0.0);

    const std::filesystem::path tmp_csv =
        std::filesystem::temp_directory_path() / "test_scan_benchmark.csv";
    std::filesystem::remove(tmp_csv);
    ASSERT_TRUE(engine::write_scan_benchmarks_csv(tmp_csv.string(), {res}).ok());

    std::ifstream in(tmp_csv);
    ASSERT_TRUE(in.is_open());
    std::string header;
    std::string row;
    ASSERT_TRUE(std::getline(in, header));
    ASSERT_TRUE(std::getline(in, row));
    EXPECT_EQ(header, engine::format_scan_csv_header());
    EXPECT_EQ(row, engine::format_scan_csv_row(res));
    in.close();
    std::filesystem::remove(tmp_csv);

    EXPECT_EQ(engine::run_scan_benchmark({}, cfg, res).code,
              engine::StatusCode::InvalidArgument);

    cfg.warmup_iterations = -1;
    EXPECT_EQ(engine::run_scan_benchmark(input, cfg, res).code,
              engine::StatusCode::InvalidArgument);

    cfg.warmup_iterations = 1;
    cfg.measured_iterations = 0;
    EXPECT_EQ(engine::run_scan_benchmark(input, cfg, res).code,
              engine::StatusCode::InvalidArgument);
}

TEST(CudaScanParityTest, MatchesCpuAcrossSmallBoundaryNonPowerOfTwoAndLargeSizes) {
    if (!engine::is_backend_available(engine::Backend::CudaScanBaseline) ||
        !engine::is_backend_available(engine::Backend::CudaScanOpt)) {
        GTEST_SKIP()
            << "CUDA backend unavailable in this environment; skipping CUDA scan parity tests.";
    }

    assert_cuda_scan_parity({});
    assert_cuda_scan_parity({1, 2, 3, 4, 5});

    const std::vector<std::size_t> counts = {
        1, 2, 3, 4, 7, 15, 16, 17, 255, 256, 257, 512, 1023, 1024, 1025, 65536, 65537, 262144, 1048579};
    for (const std::size_t n : counts) {
        std::vector<std::int32_t> input;
        ASSERT_TRUE(engine::make_deterministic_scan_input(n, input).ok());
        assert_cuda_scan_parity(input);
    }
}

TEST(CudaScanParityTest, HandlesLocalBlockOverflowGlobalOverflowAndContextReuse) {
    if (!engine::is_backend_available(engine::Backend::CudaScanBaseline) ||
        !engine::is_backend_available(engine::Backend::CudaScanOpt)) {
        GTEST_SKIP()
            << "CUDA backend unavailable in this environment; skipping CUDA overflow & context reuse tests.";
    }

    // Local prefix inside a later block exceeds int32_t (> 2.14e9), while prior negative
    // prefix offsets keep the global inclusive sum valid within [INT32_MIN, INT32_MAX].
    std::vector<std::int32_t> local_overflow_ok(1030, 0);
    local_overflow_ok[0] = -2000000000;
    local_overflow_ok[1024] = 2000000000;
    local_overflow_ok[1025] = 1000000000;
    local_overflow_ok[1026] = -1500000000;
    assert_cuda_scan_parity(local_overflow_ok);

    // True global intermediate overflow across multiple blocks.
    std::vector<std::int32_t> global_overflow(2050, 0);
    global_overflow[1024] = 2000000000;
    global_overflow[1025] = 1000000000;
    global_overflow[1026] = -1500000000;

    const std::vector<std::int32_t> sentinel = {123, 456};
    std::vector<std::int32_t> out = sentinel;
    EXPECT_EQ(engine::inclusive_scan(global_overflow, out, engine::Backend::CudaScanBaseline).code,
              engine::StatusCode::InvalidArgument);
    EXPECT_EQ(out, sentinel);

    // Reuse the same ExecutionContext across valid -> overflow -> valid (shrink/grow) -> reset.
    engine::ExecutionContext ctx;
    std::vector<std::int32_t> small_valid;
    ASSERT_TRUE(engine::make_deterministic_scan_input(4096, small_valid).ok());
    ASSERT_TRUE(engine::inclusive_scan(small_valid, out, engine::Backend::CudaScanOpt, ctx).ok());
    EXPECT_EQ(out, reference_cpu_scan(small_valid));

    const std::size_t allocs_after_first = ctx.device_alloc_count();
    const std::size_t pinned_after_first = ctx.pinned_alloc_count();
    EXPECT_GT(allocs_after_first, 0u);

    // Overflow must fail cleanly without leaving dirty state or mutating out.
    const std::vector<std::int32_t> expected_before_overflow = out;
    const engine::Status overflow_status =
        engine::inclusive_scan(global_overflow, out, engine::Backend::CudaScanOpt, ctx);
    EXPECT_EQ(overflow_status.code, engine::StatusCode::InvalidArgument);
    EXPECT_EQ(out, expected_before_overflow);

    // Subsequent valid scan on same ExecutionContext must succeed without extra allocations.
    std::vector<std::int32_t> smaller_valid;
    ASSERT_TRUE(engine::make_deterministic_scan_input(513, smaller_valid).ok());
    ASSERT_TRUE(
        engine::inclusive_scan(smaller_valid, out, engine::Backend::CudaScanOpt, ctx).ok());
    EXPECT_EQ(out, reference_cpu_scan(smaller_valid));
    EXPECT_EQ(ctx.device_alloc_count(), allocs_after_first);
    EXPECT_EQ(ctx.pinned_alloc_count(), pinned_after_first);

    // Empty scan on reused context clears output cleanly.
    ASSERT_TRUE(engine::inclusive_scan(
                    std::vector<std::int32_t>{}, out, engine::Backend::CudaScanOpt, ctx)
                    .ok());
    EXPECT_TRUE(out.empty());

    // Reset releases buffers cleanly and context remains reusable.
    ASSERT_TRUE(ctx.reset().ok());
    EXPECT_FALSE(ctx.is_initialized());
    ASSERT_TRUE(engine::inclusive_scan(small_valid, out, engine::Backend::CudaScanOpt, ctx).ok());
    EXPECT_TRUE(ctx.is_initialized());
    EXPECT_EQ(out, reference_cpu_scan(small_valid));
    EXPECT_GT(ctx.device_alloc_count(), allocs_after_first);
}

TEST(CudaScanParityTest, SupportsAliasingUnalignedPointersAndBenchmarkModes) {
    if (!engine::is_backend_available(engine::Backend::CudaScanBaseline) ||
        !engine::is_backend_available(engine::Backend::CudaScanOpt)) {
        GTEST_SKIP()
            << "CUDA backend unavailable in this environment; skipping CUDA scan aliasing & benchmark tests.";
    }

    // In-place aliasing for both CUDA backends.
    std::vector<std::int32_t> aliased_base;
    ASSERT_TRUE(engine::make_deterministic_scan_input(4099, aliased_base).ok());
    const std::vector<std::int32_t> expected = reference_cpu_scan(aliased_base);
    std::vector<std::int32_t> aliased_opt = aliased_base;

    ASSERT_TRUE(
        engine::inclusive_scan(aliased_base, aliased_base, engine::Backend::CudaScanBaseline).ok());
    EXPECT_EQ(aliased_base, expected);

    ASSERT_TRUE(
        engine::inclusive_scan(aliased_opt, aliased_opt, engine::Backend::CudaScanOpt).ok());
    EXPECT_EQ(aliased_opt, expected);

    // Unaligned pointer slice (+1 element offset) exercises scalar fallback path.
    std::vector<std::int32_t> padded;
    ASSERT_TRUE(engine::make_deterministic_scan_input(2052, padded).ok());
    const std::vector<std::int32_t> sub_copy(padded.begin() + 1, padded.end());
    std::vector<std::int32_t> sub_out;
    engine::ExecutionContext ctx;
    ASSERT_TRUE(engine::inclusive_scan(
                    padded.data() + 1, sub_copy.size(), sub_out, engine::Backend::CudaScanOpt, ctx)
                    .ok());
    EXPECT_EQ(sub_out, reference_cpu_scan(sub_copy));

    // Benchmark runner with pinned enabled and disabled.
    std::vector<std::int32_t> bench_input;
    ASSERT_TRUE(engine::make_deterministic_scan_input(65536, bench_input).ok());
    for (const bool pinned : {true, false}) {
        for (const auto backend :
             {engine::Backend::CudaScanBaseline, engine::Backend::CudaScanOpt}) {
            engine::ScanBenchmarkConfig cfg;
            cfg.backend = backend;
            cfg.warmup_iterations = 1;
            cfg.measured_iterations = 3;
            cfg.enable_pinned_memory = pinned;

            engine::ScanBenchmarkResult res;
            ASSERT_TRUE(engine::run_scan_benchmark(bench_input, cfg, res).ok());
            EXPECT_GT(res.elements_per_sec, 0.0);
            EXPECT_GT(res.effective_gb_per_sec, 0.0);
            EXPECT_GT(res.kernel_stats.median_ms, 0.0);
        }
    }
}

}  // namespace
