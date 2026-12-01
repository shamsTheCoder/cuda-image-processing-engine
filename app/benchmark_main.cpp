#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "engine/benchmark.hpp"
#include "engine/convolution.hpp"
#include "engine/histogram.hpp"
#include "engine/image_io.hpp"
#include "engine/matrix.hpp"
#include "engine/processor.hpp"
#include "engine/reduction.hpp"
#include "engine/resize.hpp"
#include "engine/scan.hpp"
#include "engine/types.hpp"

namespace {

struct ImageSize {
    int width = 0;
    int height = 0;
};

void print_usage(const char* prog_name) {
    std::cout
        << "CUDA Image Processing Engine Benchmark Runner\n\n"
        << "Usage:\n"
        << "  " << prog_name << " [options]\n\n"
        << "Options:\n"
        << "  --op <name>          Operation to benchmark (default: grayscale; supports 'reduction', 'matmul', 'scan', 'histogram', 'convolution', 'resize')\n"
        << "  --backend <name>     Backend: cpu | cuda-baseline | cuda-opt | cuda-sep | cuda-shared |\n"
        << "                       cuda-sobel-shared | cuda-sharp-opt | cuda-pipeline | cuda-matmul-opt |\n"
        << "                       cuda-scan-baseline | cuda-scan-opt | cuda-histogram-baseline |\n"
        << "                       cuda-histogram-opt | cuda-histogram-advanced |\n"
        << "                       cuda-convolution-baseline | cuda-convolution-shared |\n"
        << "                       cuda-resize-baseline | cuda-resize-opt | cuda | all (default: all)\n"
        << "  --warmup <N>         Warm-up iterations per run (default: 3)\n"
        << "  --iterations <N>     Measured iterations per run (default: 10)\n"
        << "  --no-pinned          Disable pinned host staging in ExecutionContext-based CUDA backends (measure pageable async)\n"
        << "  --brightness <val>   Brightness offset for brightness-contrast (default: 0.0)\n"
        << "  --contrast <val>     Contrast multiplier for brightness-contrast (default: 1.0)\n"
        << "  --kernel-size <int>  Gaussian kernel size {3, 5, 7} (default: 5)\n"
        << "  --sigma <val>        Gaussian sigma > 0 (default: 1.0)\n"
        << "  --tile <mode>        Shared-memory tile: auto | 16x16 | 32x8 | 32x16 (default: auto)\n"
        << "  --amount <val>       Sharpening strength >= 0 for sharpen (default: 1.0)\n"
        << "  --input <path>       Optional image path (skips standard resolution sweep)\n"
        << "  --sizes <list>       Comma-separated WxH list\n"
        << "                       (default: 640x480,1280x720,1920x1080,3840x2160)\n"
        << "  --counts <list>      Comma-separated element counts for reduction, scan, or histogram\n"
        << "                       (reduction default: 65536,262144,1048576,4194304,16777216;\n"
        << "                        scan/histogram default: 1024,65536,262144,1048576,4194304,16777216)\n"
        << "  --distribution <d>   Histogram distribution: uniform | skewed | constant | all (default: all)\n"
        << "  --conv-kernels <l>   Comma-separated WxH odd kernels for --op convolution\n"
        << "                       (default: 3x3,5x5,7x7,3x5)\n"
        << "  --border <mode>      Convolution border mode: clamp | zero | reflect (default: clamp)\n"
        << "  --interp <mode>      Resize interpolation mode: nearest | bilinear | bicubic | all (default: all)\n"
        << "  --src-size <WxH>     Source size for custom --op resize sweep\n"
        << "  --dst-sizes <list>   Comma-separated target WxH list for --op resize\n"
        << "  --preserve-alpha     Use nearest-neighbor alpha on 4-ch BGRA for --op resize\n"
        << "  --shapes <list>      Comma-separated MxKxN list for --op matmul\n"
        << "                       (default: 64x64x64,128x128x128,256x256x256,512x512x512,128x256x64,256x128x512)\n"
        << "  --csv <path>         Optional CSV output file path\n"
        << "  -h, --help           Show this help message\n";
}

bool parse_float_arg(const std::string& text, float& out_value) {
    if (text.empty()) {
        return false;
    }
    char* end = nullptr;
    const float value = std::strtof(text.c_str(), &end);
    if (*end != '\0' || !std::isfinite(value)) {
        return false;
    }
    out_value = value;
    return true;
}

bool parse_non_negative_int(const std::string& text, int& out_value) {
    if (text.empty()) {
        return false;
    }
    char* end = nullptr;
    const long val = std::strtol(text.c_str(), &end, 10);
    if (*end != '\0' || val < 0 || val > 1000000L) {
        return false;
    }
    out_value = static_cast<int>(val);
    return true;
}

bool parse_sizes_list(const std::string& text, std::vector<ImageSize>& out_sizes) {
    out_sizes.clear();
    std::stringstream ss(text);
    std::string token;
    while (std::getline(ss, token, ',')) {
        const std::size_t x_pos = token.find('x');
        if (x_pos == std::string::npos) {
            return false;
        }
        int w = 0;
        int h = 0;
        if (!parse_non_negative_int(token.substr(0, x_pos), w) ||
            !parse_non_negative_int(token.substr(x_pos + 1), h) || w <= 0 || h <= 0) {
            return false;
        }
        out_sizes.push_back(ImageSize{w, h});
    }
    return !out_sizes.empty();
}

void print_result_block(const engine::BenchmarkResult& r) {
    const std::string res_label = std::to_string(r.width) + "x" + std::to_string(r.height) +
                                  "x" + std::to_string(r.channels);
    std::cout << std::fixed << std::setprecision(4)
              << "[" << engine::to_string(r.op) << " | " << engine::to_string(r.backend)
              << " | " << res_label << "] "
              << "(warmup=" << r.warmup_iterations
              << ", iters=" << r.measured_iterations << ")\n"
              << "  End-to-End (ms): min=" << r.end_to_end_stats.min_ms
              << ", max=" << r.end_to_end_stats.max_ms
              << ", avg=" << r.end_to_end_stats.avg_ms
              << ", median=" << r.end_to_end_stats.median_ms
              << ", stddev=" << r.end_to_end_stats.stddev_ms << "\n";

    if (r.backend == engine::Backend::Cpu) {
        std::cout << "  CPU Execution (ms): median=" << r.total_stats.median_ms
                  << ", avg=" << r.total_stats.avg_ms << "\n";
    } else {
        std::cout << "  CUDA Breakdown (median ms): H2D=" << r.h2d_stats.median_ms
                  << ", Kernel=" << r.kernel_stats.median_ms
                  << ", D2H=" << r.d2h_stats.median_ms
                  << ", CUDA Total=" << r.total_stats.median_ms << "\n"
                  << "  Kernel-Only (ms): min=" << r.kernel_stats.min_ms
                  << ", max=" << r.kernel_stats.max_ms
                  << ", avg=" << r.kernel_stats.avg_ms
                  << ", median=" << r.kernel_stats.median_ms
                  << ", stddev=" << r.kernel_stats.stddev_ms << "\n";
        if (r.kernel_horizontal_stats.median_ms > 0.0 ||
            r.kernel_vertical_stats.median_ms > 0.0) {
            std::cout << "  Separable Passes (ms): Horizontal median="
                      << r.kernel_horizontal_stats.median_ms
                      << " (stddev=" << r.kernel_horizontal_stats.stddev_ms
                      << "), Vertical median=" << r.kernel_vertical_stats.median_ms
                      << " (stddev=" << r.kernel_vertical_stats.stddev_ms << ")\n";
        }
    }
}

void print_comparison_summary(const std::vector<engine::BenchmarkResult>& size_results) {
    auto find_backend = [&](engine::Backend b) -> const engine::BenchmarkResult* {
        for (const auto& r : size_results) {
            if (r.backend == b) {
                return &r;
            }
        }
        return nullptr;
    };

    const auto* cpu_res = find_backend(engine::Backend::Cpu);
    const auto* base_res = find_backend(engine::Backend::CudaBaseline);
    const auto* opt_res = find_backend(engine::Backend::CudaOptimized);
    const auto* sep_res = find_backend(engine::Backend::CudaSeparable);
    const auto* shared_res = find_backend(engine::Backend::CudaShared);
    const auto* sobel_shared_res = find_backend(engine::Backend::CudaSobelShared);
    const auto* sharp_opt_res = find_backend(engine::Backend::CudaSharpOpt);
    const auto* pipeline_res = find_backend(engine::Backend::CudaPipeline);

    auto print_cpu_vs_gpu = [&](const engine::BenchmarkResult* gpu_res) {
        if (cpu_res == nullptr || gpu_res == nullptr ||
            cpu_res->end_to_end_stats.median_ms <= 0.0 ||
            gpu_res->end_to_end_stats.median_ms <= 0.0 ||
            gpu_res->total_stats.median_ms <= 0.0) {
            return;
        }
        const double e2e_speedup =
            cpu_res->end_to_end_stats.median_ms / gpu_res->end_to_end_stats.median_ms;
        const double kernel_share_pct =
            100.0 * (gpu_res->kernel_stats.median_ms / gpu_res->total_stats.median_ms);
        std::cout << std::fixed << std::setprecision(2)
                  << "  Comparison (" << gpu_res->width << "x" << gpu_res->height << ", "
                  << engine::to_string(gpu_res->backend)
                  << "): CPU/GPU E2E Speedup=" << e2e_speedup << "x, "
                  << "Kernel Share=" << kernel_share_pct << "%\n";
    };

    auto print_gpu_vs_gpu = [](const engine::BenchmarkResult* lhs,
                               const engine::BenchmarkResult* rhs,
                               bool include_kernel) {
        if (lhs == nullptr || rhs == nullptr ||
            lhs->end_to_end_stats.median_ms <= 0.0 || lhs->total_stats.median_ms <= 0.0) {
            return;
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "  " << engine::to_string(lhs->backend) << " vs "
                  << engine::to_string(rhs->backend) << " (" << rhs->width << "x" << rhs->height
                  << "): E2E=" << (rhs->end_to_end_stats.median_ms / lhs->end_to_end_stats.median_ms)
                  << "x, CUDA Total=" << (rhs->total_stats.median_ms / lhs->total_stats.median_ms)
                  << "x";
        if (include_kernel && lhs->kernel_stats.median_ms > 0.0 &&
            rhs->kernel_stats.median_ms > 0.0) {
            std::cout << ", Kernel="
                      << (rhs->kernel_stats.median_ms / lhs->kernel_stats.median_ms) << "x";
        }
        std::cout << "\n";
    };

    print_cpu_vs_gpu(base_res);
    print_cpu_vs_gpu(opt_res);
    print_cpu_vs_gpu(sep_res);
    print_cpu_vs_gpu(shared_res);
    print_cpu_vs_gpu(sobel_shared_res);
    print_cpu_vs_gpu(sharp_opt_res);
    print_cpu_vs_gpu(pipeline_res);

    print_gpu_vs_gpu(opt_res, base_res, false);
    print_gpu_vs_gpu(sep_res, base_res, true);
    print_gpu_vs_gpu(sep_res, opt_res, true);
    print_gpu_vs_gpu(shared_res, base_res, true);
    print_gpu_vs_gpu(shared_res, opt_res, true);
    print_gpu_vs_gpu(shared_res, sep_res, true);
    print_gpu_vs_gpu(sobel_shared_res, base_res, true);
    print_gpu_vs_gpu(sobel_shared_res, opt_res, true);
    print_gpu_vs_gpu(sharp_opt_res, base_res, true);
    print_gpu_vs_gpu(sharp_opt_res, opt_res, true);
    print_gpu_vs_gpu(pipeline_res, base_res, true);
    print_gpu_vs_gpu(pipeline_res, opt_res, true);
}

bool parse_counts_list(const std::string& text, std::vector<std::size_t>& out_counts) {
    out_counts.clear();
    if (text.empty() || text.back() == ',') {
        return false;
    }
    std::stringstream ss(text);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (token.empty() || token[0] == '-') {
            return false;
        }
        char* end = nullptr;
        errno = 0;
        const unsigned long long val = std::strtoull(token.c_str(), &end, 10);
        if (errno == ERANGE || *end != '\0' || val == 0ULL) {
            return false;
        }
        out_counts.push_back(static_cast<std::size_t>(val));
    }
    return !out_counts.empty();
}

void print_reduction_result_block(const engine::ReductionBenchmarkResult& r) {
    std::cout << std::fixed << std::setprecision(4)
              << "[reduction | " << engine::to_string(r.backend)
              << " | N=" << r.element_count << "] "
              << "(warmup=" << r.warmup_iterations
              << ", iters=" << r.measured_iterations << ")\n"
              << "  Output: sum=" << r.sum << ", average=" << r.average << "\n"
              << "  End-to-End (ms): min=" << r.end_to_end_stats.min_ms
              << ", max=" << r.end_to_end_stats.max_ms
              << ", avg=" << r.end_to_end_stats.avg_ms
              << ", median=" << r.end_to_end_stats.median_ms
              << ", stddev=" << r.end_to_end_stats.stddev_ms << "\n";

    if (r.backend == engine::Backend::Cpu) {
        std::cout << "  CPU Execution (ms): median=" << r.total_stats.median_ms
                  << ", avg=" << r.total_stats.avg_ms << "\n";
    } else {
        std::cout << "  CUDA Breakdown (median ms): H2D=" << r.h2d_stats.median_ms
                  << ", Kernel=" << r.kernel_stats.median_ms
                  << ", D2H=" << r.d2h_stats.median_ms
                  << ", CUDA Total=" << r.total_stats.median_ms << "\n"
                  << "  Kernel-Only (ms): min=" << r.kernel_stats.min_ms
                  << ", max=" << r.kernel_stats.max_ms
                  << ", avg=" << r.kernel_stats.avg_ms
                  << ", median=" << r.kernel_stats.median_ms
                  << ", stddev=" << r.kernel_stats.stddev_ms << "\n";
    }
}

void print_reduction_comparison(const std::vector<engine::ReductionBenchmarkResult>& results) {
    auto find_backend = [&](engine::Backend b) -> const engine::ReductionBenchmarkResult* {
        for (const auto& r : results) {
            if (r.backend == b) {
                return &r;
            }
        }
        return nullptr;
    };

    const auto* cpu_res = find_backend(engine::Backend::Cpu);
    const auto* base_res = find_backend(engine::Backend::CudaBaseline);
    const auto* opt_res = find_backend(engine::Backend::CudaOptimized);

    for (const auto* gpu_res : {base_res, opt_res}) {
        if (cpu_res != nullptr && gpu_res != nullptr &&
            cpu_res->end_to_end_stats.median_ms > 0.0 &&
            gpu_res->end_to_end_stats.median_ms > 0.0) {
            std::cout << std::fixed << std::setprecision(2)
                      << "  Comparison (N=" << gpu_res->element_count << ", "
                      << engine::to_string(gpu_res->backend) << "): CPU/GPU E2E Speedup="
                      << (cpu_res->end_to_end_stats.median_ms /
                          gpu_res->end_to_end_stats.median_ms)
                      << "x\n";
        }
    }

    if (base_res != nullptr && opt_res != nullptr &&
        opt_res->end_to_end_stats.median_ms > 0.0 && opt_res->total_stats.median_ms > 0.0 &&
        opt_res->kernel_stats.median_ms > 0.0 && base_res->kernel_stats.median_ms > 0.0) {
        std::cout << std::fixed << std::setprecision(2)
                  << "  cuda-opt vs cuda-baseline (N=" << opt_res->element_count << "): E2E="
                  << (base_res->end_to_end_stats.median_ms /
                      opt_res->end_to_end_stats.median_ms)
                  << "x, CUDA Total="
                  << (base_res->total_stats.median_ms / opt_res->total_stats.median_ms)
                  << "x, Kernel="
                  << (base_res->kernel_stats.median_ms / opt_res->kernel_stats.median_ms)
                  << "x\n";
    }
}

int resolve_backend_list(const std::string& backend_arg,
                         const std::vector<engine::Backend>& cuda_backends,
                         std::vector<engine::Backend>& out_backends) {
    out_backends.clear();
    if (backend_arg == "all") {
        out_backends.push_back(engine::Backend::Cpu);
        if (!cuda_backends.empty() && engine::is_backend_available(cuda_backends.front())) {
            out_backends.insert(out_backends.end(), cuda_backends.begin(), cuda_backends.end());
        } else {
            std::cout << "Note: CUDA backends unavailable here; running CPU only.\n\n";
        }
        return 0;
    }
    if (backend_arg == "cuda") {
        if (cuda_backends.empty() || !engine::is_backend_available(cuda_backends.front())) {
            std::cerr << "Error: CUDA backends are unavailable in this environment.\n";
            return 1;
        }
        out_backends.insert(out_backends.end(), cuda_backends.begin(), cuda_backends.end());
        return 0;
    }

    const auto parsed = engine::parse_backend(backend_arg);
    if (!parsed.has_value()) {
        std::cerr << "Error: Invalid --backend '" << backend_arg << "'\n";
        return 1;
    }
    if (!engine::is_backend_available(*parsed)) {
        std::cerr << "Error: Backend '" << engine::to_string(*parsed)
                  << "' is unavailable in this environment.\n";
        return 1;
    }
    out_backends.push_back(*parsed);
    return 0;
}

int resolve_compute_backends(const std::string& backend_arg,
                             engine::Backend base_backend,
                             engine::Backend opt_backend,
                             std::vector<engine::Backend>& out_backends) {
    return resolve_backend_list(backend_arg, {base_backend, opt_backend}, out_backends);
}

int run_reduction_suite(const std::string& backend_arg,
                        const std::vector<std::size_t>& counts,
                        int warmup,
                        int iterations,
                        bool enable_pinned,
                        const std::string& csv_path) {
    std::vector<engine::Backend> backends;
    if (resolve_compute_backends(backend_arg,
                                 engine::Backend::CudaBaseline,
                                 engine::Backend::CudaOptimized,
                                 backends) != 0) {
        return 1;
    }

    std::vector<engine::ReductionBenchmarkResult> all_results;
    for (const std::size_t count : counts) {
        std::vector<float> arr;
        const engine::Status gen_status = engine::make_deterministic_array(count, arr);
        if (!gen_status.ok()) {
            std::cerr << "Error [" << engine::to_string(gen_status.code)
                      << "]: " << gen_status.message << "\n";
            return 1;
        }

        std::vector<engine::ReductionBenchmarkResult> count_results;
        for (const auto backend : backends) {
            engine::ReductionBenchmarkConfig cfg;
            cfg.backend = backend;
            cfg.warmup_iterations = warmup;
            cfg.measured_iterations = iterations;
            cfg.enable_pinned_memory = enable_pinned;

            engine::ReductionBenchmarkResult res;
            const engine::Status status = engine::run_reduction_benchmark(arr, cfg, res);
            if (!status.ok()) {
                std::cerr << "Error [" << engine::to_string(status.code)
                          << "]: " << status.message << "\n";
                return 1;
            }
            print_reduction_result_block(res);
            count_results.push_back(res);
            all_results.push_back(std::move(res));
        }

        print_reduction_comparison(count_results);
        std::cout << "\n";
    }

    if (!csv_path.empty()) {
        const engine::Status csv_status =
            engine::write_reduction_benchmarks_csv(csv_path, all_results);
        if (!csv_status.ok()) {
            std::cerr << "Error [" << engine::to_string(csv_status.code)
                      << "]: " << csv_status.message << "\n";
            return 1;
        }
        std::cout << "Exported " << all_results.size() << " reduction benchmark row(s) to "
                  << csv_path << "\n";
    }
    return 0;
}

bool parse_matrix_shapes_list(const std::string& text,
                              std::vector<engine::MatrixShape>& out_shapes) {
    out_shapes.clear();
    if (text.empty() || text.back() == ',') {
        return false;
    }
    std::stringstream ss(text);
    std::string token;
    while (std::getline(ss, token, ',')) {
        const std::size_t x1 = token.find('x');
        if (x1 == std::string::npos) {
            return false;
        }
        const std::size_t x2 = token.find('x', x1 + 1);
        if (x2 == std::string::npos || token.find('x', x2 + 1) != std::string::npos) {
            return false;
        }
        int m = 0;
        int k = 0;
        int n = 0;
        if (!parse_non_negative_int(token.substr(0, x1), m) ||
            !parse_non_negative_int(token.substr(x1 + 1, x2 - x1 - 1), k) ||
            !parse_non_negative_int(token.substr(x2 + 1), n) || m <= 0 || k <= 0 || n <= 0) {
            return false;
        }
        out_shapes.push_back(engine::MatrixShape{m, k, n});
    }
    return !out_shapes.empty();
}

void print_matrix_result_block(const engine::MatrixBenchmarkResult& r) {
    const std::string shape_label =
        std::to_string(r.m) + "x" + std::to_string(r.k) + " * " + std::to_string(r.k) + "x" +
        std::to_string(r.n);
    std::cout << std::fixed << std::setprecision(4)
              << "[matmul | " << engine::to_string(r.backend) << " | " << shape_label << "] "
              << "(warmup=" << r.warmup_iterations << ", iters=" << r.measured_iterations << ")\n"
              << "  End-to-End (ms): min=" << r.end_to_end_stats.min_ms
              << ", max=" << r.end_to_end_stats.max_ms
              << ", avg=" << r.end_to_end_stats.avg_ms
              << ", median=" << r.end_to_end_stats.median_ms
              << ", stddev=" << r.end_to_end_stats.stddev_ms << "\n";

    if (r.backend == engine::Backend::Cpu) {
        std::cout << "  CPU Execution (ms): median=" << r.total_stats.median_ms
                  << ", avg=" << r.total_stats.avg_ms << "\n";
    } else {
        std::cout << "  CUDA Breakdown (median ms): H2D=" << r.h2d_stats.median_ms
                  << ", Kernel=" << r.kernel_stats.median_ms
                  << ", D2H=" << r.d2h_stats.median_ms
                  << ", CUDA Total=" << r.total_stats.median_ms << "\n"
                  << "  Kernel-Only (ms): min=" << r.kernel_stats.min_ms
                  << ", max=" << r.kernel_stats.max_ms
                  << ", avg=" << r.kernel_stats.avg_ms
                  << ", median=" << r.kernel_stats.median_ms
                  << ", stddev=" << r.kernel_stats.stddev_ms << "\n";
    }
}

void print_matrix_comparison(const std::vector<engine::MatrixBenchmarkResult>& results) {
    auto find_backend = [&](engine::Backend b) -> const engine::MatrixBenchmarkResult* {
        for (const auto& r : results) {
            if (r.backend == b) {
                return &r;
            }
        }
        return nullptr;
    };

    const auto* cpu_res = find_backend(engine::Backend::Cpu);
    const auto* base_res = find_backend(engine::Backend::CudaBaseline);
    const auto* opt_res = find_backend(engine::Backend::CudaMatmulOpt);

    for (const auto* gpu_res : {base_res, opt_res}) {
        if (cpu_res != nullptr && gpu_res != nullptr &&
            cpu_res->end_to_end_stats.median_ms > 0.0 &&
            gpu_res->end_to_end_stats.median_ms > 0.0) {
            std::cout << std::fixed << std::setprecision(2)
                      << "  Comparison (" << gpu_res->m << "x" << gpu_res->k << "x"
                      << gpu_res->n << ", " << engine::to_string(gpu_res->backend)
                      << "): CPU/GPU E2E Speedup="
                      << (cpu_res->end_to_end_stats.median_ms /
                          gpu_res->end_to_end_stats.median_ms)
                      << "x\n";
        }
    }

    if (base_res != nullptr && opt_res != nullptr &&
        opt_res->end_to_end_stats.median_ms > 0.0 && opt_res->total_stats.median_ms > 0.0 &&
        opt_res->kernel_stats.median_ms > 0.0 && base_res->kernel_stats.median_ms > 0.0) {
        std::cout << std::fixed << std::setprecision(2)
                  << "  cuda-matmul-opt vs cuda-baseline (" << opt_res->m << "x" << opt_res->k
                  << "x" << opt_res->n << "): E2E="
                  << (base_res->end_to_end_stats.median_ms /
                      opt_res->end_to_end_stats.median_ms)
                  << "x, CUDA Total="
                  << (base_res->total_stats.median_ms / opt_res->total_stats.median_ms)
                  << "x, Kernel="
                  << (base_res->kernel_stats.median_ms / opt_res->kernel_stats.median_ms)
                  << "x\n";
    }
}

int run_matrix_suite(const std::string& backend_arg,
                     const std::vector<engine::MatrixShape>& shapes,
                     int warmup,
                     int iterations,
                     bool enable_pinned,
                     const std::string& csv_path) {
    std::vector<engine::Backend> backends;
    if (resolve_compute_backends(backend_arg,
                                 engine::Backend::CudaBaseline,
                                 engine::Backend::CudaMatmulOpt,
                                 backends) != 0) {
        return 1;
    }

    std::vector<engine::MatrixBenchmarkResult> all_results;
    for (const auto& s : shapes) {
        engine::MatrixBuffer a;
        engine::MatrixBuffer b;
        engine::Status status = engine::make_deterministic_matrix(s.m, s.k, a, 7);
        if (!status.ok()) {
            std::cerr << "Error [" << engine::to_string(status.code) << "]: " << status.message
                      << "\n";
            return 1;
        }
        status = engine::make_deterministic_matrix(s.k, s.n, b, 23);
        if (!status.ok()) {
            std::cerr << "Error [" << engine::to_string(status.code) << "]: " << status.message
                      << "\n";
            return 1;
        }

        std::vector<engine::MatrixBenchmarkResult> shape_results;
        for (const auto backend : backends) {
            engine::MatrixBenchmarkConfig cfg;
            cfg.backend = backend;
            cfg.warmup_iterations = warmup;
            cfg.measured_iterations = iterations;
            cfg.enable_pinned_memory = enable_pinned;

            engine::MatrixBenchmarkResult res;
            status = engine::run_matrix_benchmark(a, b, cfg, res);
            if (!status.ok()) {
                std::cerr << "Error [" << engine::to_string(status.code)
                          << "]: " << status.message << "\n";
                return 1;
            }
            print_matrix_result_block(res);
            shape_results.push_back(res);
            all_results.push_back(std::move(res));
        }

        print_matrix_comparison(shape_results);
        std::cout << "\n";
    }

    if (!csv_path.empty()) {
        const engine::Status csv_status =
            engine::write_matrix_benchmarks_csv(csv_path, all_results);
        if (!csv_status.ok()) {
            std::cerr << "Error [" << engine::to_string(csv_status.code)
                      << "]: " << csv_status.message << "\n";
            return 1;
        }
        std::cout << "Exported " << all_results.size() << " matrix benchmark row(s) to "
                  << csv_path << "\n";
    }
    return 0;
}

void print_scan_result_block(const engine::ScanBenchmarkResult& r) {
    const double m_elems_per_sec = r.elements_per_sec / 1e6;
    std::cout << std::fixed << std::setprecision(4)
              << "[scan | " << engine::to_string(r.backend)
              << " | N=" << r.element_count << "] "
              << "(warmup=" << r.warmup_iterations
              << ", iters=" << r.measured_iterations << ")\n"
              << "  Throughput: " << std::setprecision(2) << m_elems_per_sec
              << " Melem/s, Effective Bandwidth=" << std::setprecision(4)
              << r.effective_gb_per_sec << " GB/s\n"
              << "  End-to-End (ms): min=" << r.end_to_end_stats.min_ms
              << ", max=" << r.end_to_end_stats.max_ms
              << ", avg=" << r.end_to_end_stats.avg_ms
              << ", median=" << r.end_to_end_stats.median_ms
              << ", stddev=" << r.end_to_end_stats.stddev_ms << "\n";

    if (r.backend == engine::Backend::Cpu) {
        std::cout << "  CPU Execution (ms): median=" << r.total_stats.median_ms
                  << ", avg=" << r.total_stats.avg_ms << "\n";
    } else {
        std::cout << "  CUDA Breakdown (median ms): H2D=" << r.h2d_stats.median_ms
                  << ", Kernel=" << r.kernel_stats.median_ms
                  << ", D2H=" << r.d2h_stats.median_ms
                  << ", CUDA Total=" << r.total_stats.median_ms << "\n"
                  << "  Kernel-Only (ms): min=" << r.kernel_stats.min_ms
                  << ", max=" << r.kernel_stats.max_ms
                  << ", avg=" << r.kernel_stats.avg_ms
                  << ", median=" << r.kernel_stats.median_ms
                  << ", stddev=" << r.kernel_stats.stddev_ms << "\n";
    }
}

void print_scan_comparison(const std::vector<engine::ScanBenchmarkResult>& results) {
    auto find_backend = [&](engine::Backend b) -> const engine::ScanBenchmarkResult* {
        for (const auto& r : results) {
            if (r.backend == b) {
                return &r;
            }
        }
        return nullptr;
    };

    const auto* cpu_res = find_backend(engine::Backend::Cpu);
    const auto* base_res = find_backend(engine::Backend::CudaScanBaseline);
    const auto* opt_res = find_backend(engine::Backend::CudaScanOpt);

    for (const auto* gpu_res : {base_res, opt_res}) {
        if (cpu_res != nullptr && gpu_res != nullptr &&
            cpu_res->end_to_end_stats.median_ms > 0.0 &&
            gpu_res->end_to_end_stats.median_ms > 0.0) {
            std::cout << std::fixed << std::setprecision(2)
                      << "  Comparison (N=" << gpu_res->element_count << ", "
                      << engine::to_string(gpu_res->backend) << "): CPU/GPU E2E Speedup="
                      << (cpu_res->end_to_end_stats.median_ms /
                          gpu_res->end_to_end_stats.median_ms)
                      << "x\n";
        }
    }

    if (base_res != nullptr && opt_res != nullptr &&
        opt_res->end_to_end_stats.median_ms > 0.0 && opt_res->total_stats.median_ms > 0.0 &&
        opt_res->kernel_stats.median_ms > 0.0 && base_res->kernel_stats.median_ms > 0.0) {
        std::cout << std::fixed << std::setprecision(2)
                  << "  cuda-scan-opt vs cuda-scan-baseline (N=" << opt_res->element_count
                  << "): E2E="
                  << (base_res->end_to_end_stats.median_ms /
                      opt_res->end_to_end_stats.median_ms)
                  << "x, CUDA Total="
                  << (base_res->total_stats.median_ms / opt_res->total_stats.median_ms)
                  << "x, Kernel="
                  << (base_res->kernel_stats.median_ms / opt_res->kernel_stats.median_ms)
                  << "x\n";
    }
}

int run_scan_suite(const std::string& backend_arg,
                   const std::vector<std::size_t>& counts,
                   int warmup,
                   int iterations,
                   bool enable_pinned,
                   const std::string& csv_path) {
    std::vector<engine::Backend> backends;
    if (resolve_compute_backends(backend_arg,
                                 engine::Backend::CudaScanBaseline,
                                 engine::Backend::CudaScanOpt,
                                 backends) != 0) {
        return 1;
    }

    std::vector<engine::ScanBenchmarkResult> all_results;
    for (const std::size_t count : counts) {
        std::vector<std::int32_t> arr;
        const engine::Status gen_status = engine::make_deterministic_scan_input(count, arr);
        if (!gen_status.ok()) {
            std::cerr << "Error [" << engine::to_string(gen_status.code)
                      << "]: " << gen_status.message << "\n";
            return 1;
        }

        std::vector<engine::ScanBenchmarkResult> count_results;
        for (const auto backend : backends) {
            engine::ScanBenchmarkConfig cfg;
            cfg.backend = backend;
            cfg.warmup_iterations = warmup;
            cfg.measured_iterations = iterations;
            cfg.enable_pinned_memory = enable_pinned;

            engine::ScanBenchmarkResult res;
            const engine::Status status = engine::run_scan_benchmark(arr, cfg, res);
            if (!status.ok()) {
                std::cerr << "Error [" << engine::to_string(status.code)
                          << "]: " << status.message << "\n";
                return 1;
            }
            print_scan_result_block(res);
            count_results.push_back(res);
            all_results.push_back(std::move(res));
        }

        print_scan_comparison(count_results);
        std::cout << "\n";
    }

    if (!csv_path.empty()) {
        const engine::Status csv_status =
            engine::write_scan_benchmarks_csv(csv_path, all_results);
        if (!csv_status.ok()) {
            std::cerr << "Error [" << engine::to_string(csv_status.code)
                      << "]: " << csv_status.message << "\n";
            return 1;
        }
        std::cout << "Exported " << all_results.size() << " scan benchmark row(s) to "
                  << csv_path << "\n";
    }
    return 0;
}

void print_histogram_result_block(const engine::HistogramBenchmarkResult& r) {
    const double m_elems_per_sec = r.elements_per_sec / 1e6;
    std::cout << std::fixed << std::setprecision(4)
              << "[histogram | " << engine::to_string(r.backend)
              << " | " << engine::to_string(r.distribution)
              << " | N=" << r.element_count << "] "
              << "(warmup=" << r.warmup_iterations
              << ", iters=" << r.measured_iterations << ")\n"
              << "  Throughput: " << std::setprecision(2) << m_elems_per_sec
              << " Melem/s, Effective Bandwidth=" << std::setprecision(4)
              << r.effective_gb_per_sec << " GB/s\n"
              << "  End-to-End (ms): min=" << r.end_to_end_stats.min_ms
              << ", max=" << r.end_to_end_stats.max_ms
              << ", avg=" << r.end_to_end_stats.avg_ms
              << ", median=" << r.end_to_end_stats.median_ms
              << ", stddev=" << r.end_to_end_stats.stddev_ms << "\n";

    if (r.backend == engine::Backend::Cpu) {
        std::cout << "  CPU Execution (ms): median=" << r.total_stats.median_ms
                  << ", avg=" << r.total_stats.avg_ms << "\n";
    } else {
        std::cout << "  CUDA Breakdown (median ms): H2D=" << r.h2d_stats.median_ms
                  << ", Kernel=" << r.kernel_stats.median_ms
                  << ", D2H=" << r.d2h_stats.median_ms
                  << ", CUDA Total=" << r.total_stats.median_ms << "\n"
                  << "  Kernel-Only (ms): min=" << r.kernel_stats.min_ms
                  << ", max=" << r.kernel_stats.max_ms
                  << ", avg=" << r.kernel_stats.avg_ms
                  << ", median=" << r.kernel_stats.median_ms
                  << ", stddev=" << r.kernel_stats.stddev_ms << "\n";
    }
}

void print_histogram_comparison(const std::vector<engine::HistogramBenchmarkResult>& results) {
    auto find_backend = [&](engine::Backend b) -> const engine::HistogramBenchmarkResult* {
        for (const auto& r : results) {
            if (r.backend == b) {
                return &r;
            }
        }
        return nullptr;
    };

    const auto* cpu_res = find_backend(engine::Backend::Cpu);
    const auto* base_res = find_backend(engine::Backend::CudaHistogramBaseline);
    const auto* opt_res = find_backend(engine::Backend::CudaHistogramOpt);
    const auto* adv_res = find_backend(engine::Backend::CudaHistogramAdvanced);

    for (const auto* gpu_res : {base_res, opt_res, adv_res}) {
        if (cpu_res != nullptr && gpu_res != nullptr &&
            cpu_res->end_to_end_stats.median_ms > 0.0 &&
            gpu_res->end_to_end_stats.median_ms > 0.0) {
            std::cout << std::fixed << std::setprecision(2)
                      << "  Comparison (" << engine::to_string(gpu_res->distribution)
                      << ", N=" << gpu_res->element_count << ", "
                      << engine::to_string(gpu_res->backend) << "): CPU/GPU E2E Speedup="
                      << (cpu_res->end_to_end_stats.median_ms /
                          gpu_res->end_to_end_stats.median_ms)
                      << "x\n";
        }
    }

    auto print_pair = [](const engine::HistogramBenchmarkResult* fast,
                         const engine::HistogramBenchmarkResult* ref) {
        if (fast == nullptr || ref == nullptr ||
            fast->end_to_end_stats.median_ms <= 0.0 ||
            fast->total_stats.median_ms <= 0.0 ||
            fast->kernel_stats.median_ms <= 0.0 ||
            ref->kernel_stats.median_ms <= 0.0) {
            return;
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "  " << engine::to_string(fast->backend) << " vs "
                  << engine::to_string(ref->backend) << " ("
                  << engine::to_string(fast->distribution)
                  << ", N=" << fast->element_count << "): E2E="
                  << (ref->end_to_end_stats.median_ms / fast->end_to_end_stats.median_ms)
                  << "x, CUDA Total="
                  << (ref->total_stats.median_ms / fast->total_stats.median_ms)
                  << "x, Kernel="
                  << (ref->kernel_stats.median_ms / fast->kernel_stats.median_ms)
                  << "x\n";
    };

    print_pair(opt_res, base_res);
    print_pair(adv_res, base_res);
    print_pair(adv_res, opt_res);
}

int run_histogram_suite(const std::string& backend_arg,
                        const std::string& distribution_arg,
                        const std::vector<std::size_t>& counts,
                        int warmup,
                        int iterations,
                        bool enable_pinned,
                        const std::string& csv_path) {
    std::vector<engine::Backend> backends;
    if (resolve_backend_list(backend_arg,
                             {
                                 engine::Backend::CudaHistogramBaseline,
                                 engine::Backend::CudaHistogramOpt,
                                 engine::Backend::CudaHistogramAdvanced,
                             },
                             backends) != 0) {
        return 1;
    }

    std::vector<engine::HistogramDistribution> distributions;
    if (distribution_arg == "all") {
        distributions = {
            engine::HistogramDistribution::Uniform,
            engine::HistogramDistribution::Skewed,
            engine::HistogramDistribution::Constant,
        };
    } else {
        const auto parsed = engine::parse_histogram_distribution(distribution_arg);
        if (!parsed.has_value()) {
            std::cerr << "Error: Invalid --distribution '" << distribution_arg
                      << "' (expected uniform, skewed, constant, or all).\n";
            return 1;
        }
        distributions.push_back(*parsed);
    }

    std::vector<engine::HistogramBenchmarkResult> all_results;
    for (const auto dist : distributions) {
        for (const std::size_t count : counts) {
            std::vector<std::uint8_t> arr;
            const engine::Status gen_status =
                engine::make_deterministic_histogram_input(count, arr, dist);
            if (!gen_status.ok()) {
                std::cerr << "Error [" << engine::to_string(gen_status.code)
                          << "]: " << gen_status.message << "\n";
                return 1;
            }

            std::vector<engine::HistogramBenchmarkResult> dist_count_results;
            for (const auto backend : backends) {
                engine::HistogramBenchmarkConfig cfg;
                cfg.backend = backend;
                cfg.warmup_iterations = warmup;
                cfg.measured_iterations = iterations;
                cfg.enable_pinned_memory = enable_pinned;
                cfg.distribution = dist;

                engine::HistogramBenchmarkResult res;
                const engine::Status status =
                    engine::run_histogram_benchmark(arr, cfg, res);
                if (!status.ok()) {
                    std::cerr << "Error [" << engine::to_string(status.code)
                              << "]: " << status.message << "\n";
                    return 1;
                }
                print_histogram_result_block(res);
                dist_count_results.push_back(res);
                all_results.push_back(std::move(res));
            }

            print_histogram_comparison(dist_count_results);
            std::cout << "\n";
        }
    }

    if (!csv_path.empty()) {
        const engine::Status csv_status =
            engine::write_histogram_benchmarks_csv(csv_path, all_results);
        if (!csv_status.ok()) {
            std::cerr << "Error [" << engine::to_string(csv_status.code)
                      << "]: " << csv_status.message << "\n";
            return 1;
        }
        std::cout << "Exported " << all_results.size() << " histogram benchmark row(s) to "
                  << csv_path << "\n";
    }
    return 0;
}

void print_convolution_result_block(const engine::ConvolutionBenchmarkResult& r) {
    const std::string res_label = std::to_string(r.width) + "x" + std::to_string(r.height) +
                                  "x" + std::to_string(r.channels);
    const std::string kern_label =
        std::to_string(r.kernel_width) + "x" + std::to_string(r.kernel_height);
    std::cout << std::fixed << std::setprecision(4)
              << "[convolution | " << engine::to_string(r.backend)
              << " | " << res_label << " | K=" << kern_label
              << " | border=" << engine::to_string(r.border_mode) << "] "
              << "(warmup=" << r.warmup_iterations
              << ", iters=" << r.measured_iterations << ")\n"
              << "  End-to-End (ms): min=" << r.end_to_end_stats.min_ms
              << ", max=" << r.end_to_end_stats.max_ms
              << ", avg=" << r.end_to_end_stats.avg_ms
              << ", median=" << r.end_to_end_stats.median_ms
              << ", stddev=" << r.end_to_end_stats.stddev_ms << "\n";

    if (r.backend == engine::Backend::Cpu) {
        std::cout << "  CPU Execution (ms): median=" << r.total_stats.median_ms
                  << ", avg=" << r.total_stats.avg_ms << "\n";
    } else {
        std::cout << "  CUDA Breakdown (median ms): H2D=" << r.h2d_stats.median_ms
                  << ", Kernel=" << r.kernel_stats.median_ms
                  << ", D2H=" << r.d2h_stats.median_ms
                  << ", CUDA Total=" << r.total_stats.median_ms << "\n"
                  << "  Kernel-Only (ms): min=" << r.kernel_stats.min_ms
                  << ", max=" << r.kernel_stats.max_ms
                  << ", avg=" << r.kernel_stats.avg_ms
                  << ", median=" << r.kernel_stats.median_ms
                  << ", stddev=" << r.kernel_stats.stddev_ms << "\n";
    }
}

void print_convolution_comparison(
    const std::vector<engine::ConvolutionBenchmarkResult>& results) {
    auto find_backend = [&](engine::Backend b) -> const engine::ConvolutionBenchmarkResult* {
        for (const auto& r : results) {
            if (r.backend == b) {
                return &r;
            }
        }
        return nullptr;
    };

    const auto* cpu_res = find_backend(engine::Backend::Cpu);
    const auto* base_res = find_backend(engine::Backend::CudaConvolutionBaseline);
    const auto* shared_res = find_backend(engine::Backend::CudaConvolutionShared);

    for (const auto* gpu_res : {base_res, shared_res}) {
        if (cpu_res != nullptr && gpu_res != nullptr &&
            cpu_res->end_to_end_stats.median_ms > 0.0 &&
            gpu_res->end_to_end_stats.median_ms > 0.0) {
            std::cout << std::fixed << std::setprecision(2)
                      << "  Comparison (" << gpu_res->width << "x" << gpu_res->height
                      << ", K=" << gpu_res->kernel_width << "x" << gpu_res->kernel_height
                      << ", " << engine::to_string(gpu_res->backend)
                      << "): CPU/GPU E2E Speedup="
                      << (cpu_res->end_to_end_stats.median_ms /
                          gpu_res->end_to_end_stats.median_ms)
                      << "x\n";
        }
    }

    if (base_res != nullptr && shared_res != nullptr &&
        shared_res->end_to_end_stats.median_ms > 0.0 &&
        shared_res->total_stats.median_ms > 0.0 &&
        shared_res->kernel_stats.median_ms > 0.0 &&
        base_res->kernel_stats.median_ms > 0.0) {
        std::cout << std::fixed << std::setprecision(2)
                  << "  cuda-convolution-shared vs cuda-convolution-baseline ("
                  << shared_res->width << "x" << shared_res->height
                  << ", K=" << shared_res->kernel_width << "x" << shared_res->kernel_height
                  << "): E2E="
                  << (base_res->end_to_end_stats.median_ms /
                      shared_res->end_to_end_stats.median_ms)
                  << "x, CUDA Total="
                  << (base_res->total_stats.median_ms / shared_res->total_stats.median_ms)
                  << "x, Kernel="
                  << (base_res->kernel_stats.median_ms / shared_res->kernel_stats.median_ms)
                  << "x\n";
    }
}

int run_convolution_suite(const std::string& backend_arg,
                          const std::vector<ImageSize>& image_sizes,
                          const std::vector<ImageSize>& kernel_sizes,
                          engine::BorderMode border_mode,
                          const std::string& input_path,
                          int warmup,
                          int iterations,
                          bool enable_pinned,
                          const std::string& csv_path) {
    std::vector<engine::Backend> backends;
    if (resolve_compute_backends(backend_arg,
                                 engine::Backend::CudaConvolutionBaseline,
                                 engine::Backend::CudaConvolutionShared,
                                 backends) != 0) {
        return 1;
    }

    std::vector<engine::ImageBuffer> inputs;
    if (!input_path.empty()) {
        engine::ImageBuffer img;
        const engine::Status load_status = engine::load_image(input_path, img);
        if (!load_status.ok()) {
            std::cerr << "Error [" << engine::to_string(load_status.code)
                      << "]: " << load_status.message << "\n";
            return 1;
        }
        inputs.push_back(std::move(img));
    } else {
        for (const auto& sz : image_sizes) {
            engine::ImageBuffer img;
            const engine::Status gen_status =
                engine::make_deterministic_image(sz.width, sz.height, 3, img);
            if (!gen_status.ok()) {
                std::cerr << "Error [" << engine::to_string(gen_status.code)
                          << "]: " << gen_status.message << "\n";
                return 1;
            }
            inputs.push_back(std::move(img));
        }
    }

    std::vector<engine::ConvolutionBenchmarkResult> all_results;
    for (const auto& ksz : kernel_sizes) {
        engine::ConvolutionKernel kernel;
        const engine::Status k_status =
            engine::make_deterministic_convolution_kernel(ksz.width, ksz.height, kernel);
        if (!k_status.ok()) {
            std::cerr << "Error [" << engine::to_string(k_status.code)
                      << "]: " << k_status.message << "\n";
            return 1;
        }

        for (const auto& input : inputs) {
            std::vector<engine::ConvolutionBenchmarkResult> case_results;
            for (const auto backend : backends) {
                engine::ConvolutionBenchmarkConfig cfg;
                cfg.backend = backend;
                cfg.convolution.kernel = kernel;
                cfg.convolution.border_mode = border_mode;
                cfg.convolution.preserve_alpha = true;
                cfg.warmup_iterations = warmup;
                cfg.measured_iterations = iterations;
                cfg.enable_pinned_memory = enable_pinned;

                engine::ConvolutionBenchmarkResult res;
                const engine::Status status =
                    engine::run_convolution_benchmark(input, cfg, res);
                if (!status.ok()) {
                    std::cerr << "Error [" << engine::to_string(status.code)
                              << "]: " << status.message << "\n";
                    return 1;
                }
                print_convolution_result_block(res);
                case_results.push_back(res);
                all_results.push_back(std::move(res));
            }
            print_convolution_comparison(case_results);
            std::cout << "\n";
        }
    }

    if (!csv_path.empty()) {
        const engine::Status csv_status =
            engine::write_convolution_benchmarks_csv(csv_path, all_results);
        if (!csv_status.ok()) {
            std::cerr << "Error [" << engine::to_string(csv_status.code)
                      << "]: " << csv_status.message << "\n";
            return 1;
        }
        std::cout << "Exported " << all_results.size()
                  << " convolution benchmark row(s) to " << csv_path << "\n";
    }
    return 0;
}

struct ResizePair {
    ImageSize src;
    ImageSize dst;
};

void print_resize_result_block(const engine::ResizeBenchmarkResult& r) {
    const std::string src_label = std::to_string(r.src_width) + "x" +
                                  std::to_string(r.src_height) + "x" +
                                  std::to_string(r.channels);
    const std::string dst_label = std::to_string(r.dst_width) + "x" +
                                  std::to_string(r.dst_height) + "x" +
                                  std::to_string(r.channels);
    std::cout << std::fixed << std::setprecision(4)
              << "[resize | " << engine::to_string(r.backend)
              << " | " << engine::to_string(r.interpolation)
              << " | " << src_label << " -> " << dst_label << "] "
              << "(warmup=" << r.warmup_iterations
              << ", iters=" << r.measured_iterations << ")\n"
              << "  End-to-End (ms): min=" << r.end_to_end_stats.min_ms
              << ", max=" << r.end_to_end_stats.max_ms
              << ", avg=" << r.end_to_end_stats.avg_ms
              << ", median=" << r.end_to_end_stats.median_ms
              << ", stddev=" << r.end_to_end_stats.stddev_ms << "\n";

    if (r.backend == engine::Backend::Cpu) {
        std::cout << "  CPU Execution (ms): median=" << r.total_stats.median_ms
                  << ", avg=" << r.total_stats.avg_ms << "\n";
    } else {
        std::cout << "  CUDA Breakdown (median ms): H2D=" << r.h2d_stats.median_ms
                  << ", Kernel=" << r.kernel_stats.median_ms
                  << ", D2H=" << r.d2h_stats.median_ms
                  << ", CUDA Total=" << r.total_stats.median_ms << "\n"
                  << "  Kernel-Only (ms): min=" << r.kernel_stats.min_ms
                  << ", max=" << r.kernel_stats.max_ms
                  << ", avg=" << r.kernel_stats.avg_ms
                  << ", median=" << r.kernel_stats.median_ms
                  << ", stddev=" << r.kernel_stats.stddev_ms << "\n";
        if (r.kernel_horizontal_stats.median_ms > 0.0 ||
            r.kernel_vertical_stats.median_ms > 0.0) {
            std::cout << "  Separable Passes (ms): Horizontal median="
                      << r.kernel_horizontal_stats.median_ms
                      << ", Vertical median=" << r.kernel_vertical_stats.median_ms << "\n";
        }
    }
}

void print_resize_comparison(const std::vector<engine::ResizeBenchmarkResult>& results) {
    auto find_backend = [&](engine::Backend b) -> const engine::ResizeBenchmarkResult* {
        for (const auto& r : results) {
            if (r.backend == b) {
                return &r;
            }
        }
        return nullptr;
    };

    const auto* cpu_res = find_backend(engine::Backend::Cpu);
    const auto* base_res = find_backend(engine::Backend::CudaResizeBaseline);
    const auto* opt_res = find_backend(engine::Backend::CudaResizeOpt);

    for (const auto* gpu_res : {base_res, opt_res}) {
        if (cpu_res != nullptr && gpu_res != nullptr &&
            cpu_res->end_to_end_stats.median_ms > 0.0 &&
            gpu_res->end_to_end_stats.median_ms > 0.0) {
            std::cout << std::fixed << std::setprecision(2)
                      << "  Comparison (" << engine::to_string(gpu_res->interpolation) << ", "
                      << gpu_res->src_width << "x" << gpu_res->src_height << "->"
                      << gpu_res->dst_width << "x" << gpu_res->dst_height << ", "
                      << engine::to_string(gpu_res->backend)
                      << "): CPU/GPU E2E Speedup="
                      << (cpu_res->end_to_end_stats.median_ms /
                          gpu_res->end_to_end_stats.median_ms)
                      << "x\n";
        }
    }

    if (base_res != nullptr && opt_res != nullptr &&
        opt_res->end_to_end_stats.median_ms > 0.0 &&
        opt_res->total_stats.median_ms > 0.0 &&
        opt_res->kernel_stats.median_ms > 0.0 &&
        base_res->kernel_stats.median_ms > 0.0) {
        std::cout << std::fixed << std::setprecision(2)
                  << "  cuda-resize-opt vs cuda-resize-baseline ("
                  << engine::to_string(opt_res->interpolation) << ", "
                  << opt_res->src_width << "x" << opt_res->src_height << "->"
                  << opt_res->dst_width << "x" << opt_res->dst_height << "): E2E="
                  << (base_res->end_to_end_stats.median_ms /
                      opt_res->end_to_end_stats.median_ms)
                  << "x, CUDA Total="
                  << (base_res->total_stats.median_ms / opt_res->total_stats.median_ms)
                  << "x, Kernel="
                  << (base_res->kernel_stats.median_ms / opt_res->kernel_stats.median_ms)
                  << "x\n";
    }
}

int run_resize_suite(const std::string& backend_arg,
                     const std::string& interp_arg,
                     bool has_custom_src,
                     ImageSize custom_src,
                     bool has_custom_dsts,
                     const std::vector<ImageSize>& custom_dsts,
                     bool preserve_alpha,
                     const std::string& input_path,
                     int warmup,
                     int iterations,
                     bool enable_pinned,
                     const std::string& csv_path) {
    std::vector<engine::Backend> backends;
    if (resolve_compute_backends(backend_arg,
                                 engine::Backend::CudaResizeBaseline,
                                 engine::Backend::CudaResizeOpt,
                                 backends) != 0) {
        return 1;
    }

    std::vector<engine::InterpolationMode> modes;
    if (interp_arg == "all") {
        modes = {
            engine::InterpolationMode::Nearest,
            engine::InterpolationMode::Bilinear,
            engine::InterpolationMode::Bicubic,
        };
    } else {
        const auto parsed = engine::parse_interpolation_mode(interp_arg);
        if (!parsed.has_value()) {
            std::cerr << "Error: Invalid --interp '" << interp_arg
                      << "' (expected nearest, bilinear, bicubic, or all).\n";
            return 1;
        }
        modes.push_back(*parsed);
    }

    std::vector<ResizePair> pairs;
    engine::ImageBuffer loaded_input;
    const bool use_loaded = !input_path.empty();
    if (use_loaded) {
        const engine::Status load_st = engine::load_image(input_path, loaded_input);
        if (!load_st.ok()) {
            std::cerr << "Error [" << engine::to_string(load_st.code)
                      << "]: " << load_st.message << "\n";
            return 1;
        }
        const std::vector<ImageSize> targets =
            has_custom_dsts ? custom_dsts
                            : std::vector<ImageSize>{{640, 480}, {1920, 1080}, {3840, 2160}};
        for (const auto& d : targets) {
            pairs.push_back(ResizePair{{loaded_input.width, loaded_input.height}, d});
        }
    } else if (has_custom_src || has_custom_dsts) {
        const ImageSize src = has_custom_src ? custom_src : ImageSize{1280, 720};
        const std::vector<ImageSize> targets =
            has_custom_dsts ? custom_dsts
                            : std::vector<ImageSize>{{640, 480}, {1920, 1080}, {3840, 2160}};
        for (const auto& d : targets) {
            pairs.push_back(ResizePair{src, d});
        }
    } else {
        pairs = {
            // Upscaling
            {{640, 480}, {1920, 1080}},
            {{1280, 720}, {3840, 2160}},
            // Downscaling
            {{1920, 1080}, {640, 480}},
            {{3840, 2160}, {1280, 720}},
        };
    }

    std::vector<engine::ResizeBenchmarkResult> all_results;
    for (const auto mode : modes) {
        for (const auto& pair : pairs) {
            engine::ImageBuffer synth;
            const engine::ImageBuffer& input_ref = use_loaded ? loaded_input : synth;
            if (!use_loaded) {
                const engine::Status gen_st = engine::make_deterministic_image(
                    pair.src.width, pair.src.height, 3, synth);
                if (!gen_st.ok()) {
                    std::cerr << "Error [" << engine::to_string(gen_st.code)
                              << "]: " << gen_st.message << "\n";
                    return 1;
                }
            }

            std::vector<engine::ResizeBenchmarkResult> pair_results;
            for (const auto backend : backends) {
                engine::ResizeBenchmarkConfig cfg;
                cfg.backend = backend;
                cfg.resize.target_width = pair.dst.width;
                cfg.resize.target_height = pair.dst.height;
                cfg.resize.interpolation = mode;
                cfg.resize.preserve_alpha = preserve_alpha;
                cfg.warmup_iterations = warmup;
                cfg.measured_iterations = iterations;
                cfg.enable_pinned_memory = enable_pinned;

                engine::ResizeBenchmarkResult res;
                const engine::Status status =
                    engine::run_resize_benchmark(input_ref, cfg, res);
                if (!status.ok()) {
                    std::cerr << "Error [" << engine::to_string(status.code)
                              << "]: " << status.message << "\n";
                    return 1;
                }
                print_resize_result_block(res);
                pair_results.push_back(res);
                all_results.push_back(std::move(res));
            }
            print_resize_comparison(pair_results);
            std::cout << "\n";
        }
    }

    if (!csv_path.empty()) {
        const engine::Status csv_status =
            engine::write_resize_benchmarks_csv(csv_path, all_results);
        if (!csv_status.ok()) {
            std::cerr << "Error [" << engine::to_string(csv_status.code)
                      << "]: " << csv_status.message << "\n";
            return 1;
        }
        std::cout << "Exported " << all_results.size() << " resize benchmark row(s) to "
                  << csv_path << "\n";
    }
    return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
    std::string op_str = "grayscale";
    std::string backend_arg = "all";
    std::string histogram_dist_arg = "all";
    std::string resize_interp_arg = "all";
    std::string input_path;
    std::string csv_path;
    int warmup = 3;
    int iterations = 10;
    bool enable_pinned = true;
    engine::FilterConfig filter_config{};
    ImageSize resize_src_size{};
    bool has_resize_src_size = false;
    std::vector<ImageSize> resize_dst_sizes;
    bool has_resize_dst_sizes = false;
    bool resize_preserve_alpha = false;
    std::vector<ImageSize> sizes = {
        {640, 480},
        {1280, 720},
        {1920, 1080},
        {3840, 2160},
    };
    bool has_custom_sizes = false;
    std::vector<ImageSize> conv_kernels = {
        {3, 3},
        {5, 5},
        {7, 7},
        {3, 5},
    };
    engine::BorderMode conv_border = engine::BorderMode::ClampToEdge;
    std::vector<std::size_t> reduction_counts = {
        65536, 262144, 1048576, 4194304, 16777216,
    };
    std::vector<std::size_t> scan_counts = {
        1024, 65536, 262144, 1048576, 4194304, 16777216,
    };
    std::vector<std::size_t> histogram_counts = {
        1024, 65536, 262144, 1048576, 4194304, 16777216,
    };
    std::vector<engine::MatrixShape> matrix_shapes = {
        {64, 64, 64},
        {128, 128, 128},
        {256, 256, 256},
        {512, 512, 512},
        {128, 256, 64},
        {256, 128, 512},
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        }
        if (arg == "--no-pinned") {
            enable_pinned = false;
            continue;
        }

        auto require_value = [&](const std::string& flag, std::string& dest) -> bool {
            if (i + 1 >= argc) {
                std::cerr << "Error: Missing value for " << flag << "\n";
                return false;
            }
            dest = argv[++i];
            return true;
        };

        std::string val;
        if (arg == "--op") {
            if (!require_value(arg, op_str)) {
                return 1;
            }
        } else if (arg == "--backend") {
            if (!require_value(arg, backend_arg)) {
                return 1;
            }
        } else if (arg == "--warmup") {
            if (!require_value(arg, val) || !parse_non_negative_int(val, warmup)) {
                std::cerr << "Error: Invalid --warmup value.\n";
                return 1;
            }
        } else if (arg == "--iterations") {
            if (!require_value(arg, val) || !parse_non_negative_int(val, iterations) ||
                iterations <= 0) {
                std::cerr << "Error: Invalid --iterations value (must be > 0).\n";
                return 1;
            }
        } else if (arg == "--brightness") {
            if (!require_value(arg, val) ||
                !parse_float_arg(val, filter_config.brightness_beta)) {
                std::cerr << "Error: Invalid --brightness value.\n";
                return 1;
            }
        } else if (arg == "--contrast") {
            if (!require_value(arg, val) ||
                !parse_float_arg(val, filter_config.contrast_alpha)) {
                std::cerr << "Error: Invalid --contrast value.\n";
                return 1;
            }
        } else if (arg == "--kernel-size") {
            if (!require_value(arg, val) ||
                !parse_non_negative_int(val, filter_config.gaussian_kernel_size)) {
                std::cerr << "Error: Invalid --kernel-size value.\n";
                return 1;
            }
        } else if (arg == "--sigma") {
            if (!require_value(arg, val) ||
                !parse_float_arg(val, filter_config.gaussian_sigma)) {
                std::cerr << "Error: Invalid --sigma value.\n";
                return 1;
            }
        } else if (arg == "--tile") {
            if (!require_value(arg, val)) {
                return 1;
            }
            const auto tile = engine::parse_gaussian_tile(val);
            if (!tile.has_value()) {
                std::cerr << "Error: Invalid --tile value '" << val << "'\n";
                return 1;
            }
            filter_config.gaussian_tile = *tile;
            filter_config.sobel_tile = *tile;
            filter_config.sharpen_tile = *tile;
        } else if (arg == "--amount") {
            if (!require_value(arg, val) ||
                !parse_float_arg(val, filter_config.sharpen_strength)) {
                std::cerr << "Error: Invalid --amount value.\n";
                return 1;
            }
        } else if (arg == "--input") {
            if (!require_value(arg, input_path)) {
                return 1;
            }
        } else if (arg == "--sizes") {
            if (!require_value(arg, val) || !parse_sizes_list(val, sizes)) {
                std::cerr << "Error: Invalid --sizes list (expected WxH,WxH).\n";
                return 1;
            }
            has_custom_sizes = true;
        } else if (arg == "--conv-kernels") {
            if (!require_value(arg, val) || !parse_sizes_list(val, conv_kernels)) {
                std::cerr << "Error: Invalid --conv-kernels list (expected KWxKH,KWxKH,...).\n";
                return 1;
            }
        } else if (arg == "--border") {
            if (!require_value(arg, val)) {
                return 1;
            }
            const auto parsed_border = engine::parse_border_mode(val);
            if (!parsed_border.has_value()) {
                std::cerr << "Error: Invalid --border '" << val
                          << "' (expected clamp, zero, or reflect).\n";
                return 1;
            }
            conv_border = *parsed_border;
        } else if (arg == "--interp") {
            if (!require_value(arg, resize_interp_arg)) {
                return 1;
            }
        } else if (arg == "--src-size") {
            std::vector<ImageSize> tmp;
            if (!require_value(arg, val) || !parse_sizes_list(val, tmp) || tmp.size() != 1u) {
                std::cerr << "Error: Invalid --src-size (expected single WxH).\n";
                return 1;
            }
            resize_src_size = tmp.front();
            has_resize_src_size = true;
        } else if (arg == "--dst-sizes") {
            if (!require_value(arg, val) || !parse_sizes_list(val, resize_dst_sizes)) {
                std::cerr << "Error: Invalid --dst-sizes list (expected WxH,WxH,...).\n";
                return 1;
            }
            has_resize_dst_sizes = true;
        } else if (arg == "--preserve-alpha") {
            resize_preserve_alpha = true;
        } else if (arg == "--counts") {
            if (!require_value(arg, val) || !parse_counts_list(val, reduction_counts)) {
                std::cerr << "Error: Invalid --counts list (expected N1,N2,...).\n";
                return 1;
            }
            scan_counts = reduction_counts;
            histogram_counts = reduction_counts;
        } else if (arg == "--distribution") {
            if (!require_value(arg, histogram_dist_arg)) {
                return 1;
            }
        } else if (arg == "--shapes") {
            if (!require_value(arg, val) || !parse_matrix_shapes_list(val, matrix_shapes)) {
                std::cerr << "Error: Invalid --shapes list (expected MxKxN,MxKxN,...).\n";
                return 1;
            }
        } else if (arg == "--csv") {
            if (!require_value(arg, csv_path)) {
                return 1;
            }
        } else {
            std::cerr << "Error: Unknown argument '" << arg << "'\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    const auto op = engine::parse_operation(op_str);
    if (!op.has_value()) {
        std::cerr << "Error: Invalid --op '" << op_str << "'\n";
        return 1;
    }

    if (*op == engine::Operation::Reduction) {
        return run_reduction_suite(
            backend_arg, reduction_counts, warmup, iterations, enable_pinned, csv_path);
    }
    if (*op == engine::Operation::MatrixMultiply) {
        return run_matrix_suite(
            backend_arg, matrix_shapes, warmup, iterations, enable_pinned, csv_path);
    }
    if (*op == engine::Operation::Scan) {
        return run_scan_suite(
            backend_arg, scan_counts, warmup, iterations, enable_pinned, csv_path);
    }
    if (*op == engine::Operation::Histogram) {
        return run_histogram_suite(backend_arg,
                                   histogram_dist_arg,
                                   histogram_counts,
                                   warmup,
                                   iterations,
                                   enable_pinned,
                                   csv_path);
    }
    if (*op == engine::Operation::Convolution) {
        const std::vector<ImageSize> conv_sizes =
            has_custom_sizes ? sizes
                             : std::vector<ImageSize>{{320, 240}, {1920, 1080}, {3840, 2160}};
        return run_convolution_suite(backend_arg,
                                     conv_sizes,
                                     conv_kernels,
                                     conv_border,
                                     input_path,
                                     warmup,
                                     iterations,
                                     enable_pinned,
                                     csv_path);
    }
    if (*op == engine::Operation::Resize) {
        if (has_custom_sizes) {
            std::cerr << "Error: --sizes is not supported with --op resize; "
                         "use --src-size <WxH> and --dst-sizes <WxH,...> instead.\n";
            return 1;
        }
        return run_resize_suite(backend_arg,
                                resize_interp_arg,
                                has_resize_src_size,
                                resize_src_size,
                                has_resize_dst_sizes,
                                resize_dst_sizes,
                                resize_preserve_alpha,
                                input_path,
                                warmup,
                                iterations,
                                enable_pinned,
                                csv_path);
    }

    std::vector<engine::Backend> backends;
    auto append_cuda_backends = [&]() {
        backends.push_back(engine::Backend::CudaBaseline);
        backends.push_back(engine::Backend::CudaOptimized);
        if (*op == engine::Operation::GaussianBlur) {
            backends.push_back(engine::Backend::CudaSeparable);
            backends.push_back(engine::Backend::CudaShared);
        } else if (*op == engine::Operation::Sobel) {
            backends.push_back(engine::Backend::CudaSobelShared);
        } else if (*op == engine::Operation::Sharpen) {
            backends.push_back(engine::Backend::CudaSharpOpt);
        } else if (*op == engine::Operation::GrayscaleBrightnessContrast) {
            backends.push_back(engine::Backend::CudaPipeline);
        }
    };

    if (backend_arg == "all") {
        backends.push_back(engine::Backend::Cpu);
        if (engine::is_backend_available(engine::Backend::CudaBaseline)) {
            append_cuda_backends();
        } else {
            std::cout << "Note: CUDA backends unavailable here; running CPU only.\n\n";
        }
    } else if (backend_arg == "cuda") {
        if (!engine::is_backend_available(engine::Backend::CudaBaseline)) {
            std::cerr << "Error: CUDA backends are unavailable in this environment.\n";
            return 1;
        }
        append_cuda_backends();
    } else {
        const auto parsed_backend = engine::parse_backend(backend_arg);
        if (!parsed_backend.has_value()) {
            std::cerr << "Error: Invalid --backend '" << backend_arg << "'\n";
            return 1;
        }
        if (!engine::is_backend_available(*parsed_backend)) {
            std::cerr << "Error: Backend '" << engine::to_string(*parsed_backend)
                      << "' is unavailable in this environment.\n";
            return 1;
        }
        backends.push_back(*parsed_backend);
    }

    std::vector<engine::ImageBuffer> inputs;
    if (!input_path.empty()) {
        engine::ImageBuffer img;
        const engine::Status load_status = engine::load_image(input_path, img);
        if (!load_status.ok()) {
            std::cerr << "Error [" << engine::to_string(load_status.code)
                      << "]: " << load_status.message << "\n";
            return 1;
        }
        inputs.push_back(std::move(img));
    } else {
        for (const auto& sz : sizes) {
            engine::ImageBuffer img;
            const engine::Status gen_status =
                engine::make_deterministic_image(sz.width, sz.height, 3, img);
            if (!gen_status.ok()) {
                std::cerr << "Error [" << engine::to_string(gen_status.code)
                          << "]: " << gen_status.message << "\n";
                return 1;
            }
            inputs.push_back(std::move(img));
        }
    }

    std::vector<engine::BenchmarkResult> all_results;
    for (const auto& input : inputs) {
        std::vector<engine::BenchmarkResult> size_results;
        for (const auto backend : backends) {
            engine::BenchmarkConfig cfg;
            cfg.op = *op;
            cfg.backend = backend;
            cfg.warmup_iterations = warmup;
            cfg.measured_iterations = iterations;
            cfg.filter_config = filter_config;
            cfg.enable_pinned_memory = enable_pinned;

            engine::BenchmarkResult res;
            const engine::Status status = engine::run_benchmark(input, cfg, res);
            if (!status.ok()) {
                std::cerr << "Error [" << engine::to_string(status.code)
                          << "]: " << status.message << "\n";
                return 1;
            }

            print_result_block(res);
            size_results.push_back(res);
            all_results.push_back(std::move(res));
        }

        print_comparison_summary(size_results);
        std::cout << "\n";
    }

    if (!csv_path.empty()) {
        const engine::Status csv_status = engine::write_benchmarks_csv(csv_path, all_results);
        if (!csv_status.ok()) {
            std::cerr << "Error [" << engine::to_string(csv_status.code)
                      << "]: " << csv_status.message << "\n";
            return 1;
        }
        std::cout << "Exported " << all_results.size() << " benchmark row(s) to " << csv_path
                  << "\n";
    }

    return 0;
}
