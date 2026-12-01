#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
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

void print_usage(const char* prog_name) {
    std::cout
        << "CUDA Image Processing Engine CLI\n\n"
        << "Usage:\n"
        << "  " << prog_name << " --list-backends\n"
        << "  " << prog_name
        << " --op <operation> --backend <backend> --input <path> --output <path> [options]\n"
        << "  " << prog_name
        << " --op reduction --backend <cpu|cuda-baseline|cuda-opt> [--count <N> | --values <csv>]\n"
        << "  " << prog_name
        << " --op matmul --backend <cpu|cuda-baseline|cuda-matmul-opt> --m <M> --k <K> --n <N> [--verify]\n"
        << "  " << prog_name
        << " --op scan --backend <cpu|cuda-scan-baseline|cuda-scan-opt> [--count <N> | --values <csv>] [--verify]\n"
        << "  " << prog_name
        << " --op histogram --backend <cpu|cuda-histogram-baseline|cuda-histogram-opt|cuda-histogram-advanced> [--count <N> | --values <csv>] [--distribution <uniform|skewed|constant>] [--all-bins] [--verify]\n"
        << "  " << prog_name
        << " --op convolution --backend <cpu|cuda-convolution-baseline|cuda-convolution-shared> [--input <path> --output <path> | --size <WxH> --channels <C>] [--conv-size <WxH>] [--conv-weights <csv>] [--anchor <x,y>] [--border <clamp|zero|reflect>] [--no-preserve-alpha] [--verify]\n"
        << "  " << prog_name
        << " --op resize --backend <cpu|cuda-resize-baseline|cuda-resize-opt> [--input <path> --output <path> | --size <WxH> --channels <C>] --dst-size <WxH> [--interp <nearest|bilinear|bicubic>] [--preserve-alpha] [--verify]\n\n"
        << "Options:\n"
        << "  --list-backends       Show available processing backends and detected CUDA GPUs\n"
        << "  --op <name>           Operation: grayscale | gaussian | sharpen | sobel | brightness-contrast |\n"
        << "                                   grayscale-brightness-contrast | reduction | matmul | scan | histogram | convolution | resize\n"
        << "  --backend <name>      Backend: cpu | cuda-baseline | cuda-opt | cuda-sep | cuda-shared |\n"
        << "                                   cuda-sobel-shared | cuda-sharp-opt | cuda-pipeline |\n"
        << "                                   cuda-matmul-opt | cuda-scan-baseline | cuda-scan-opt |\n"
        << "                                   cuda-histogram-baseline | cuda-histogram-opt |\n"
        << "                                   cuda-histogram-advanced | cuda-convolution-baseline |\n"
        << "                                   cuda-convolution-shared | cuda-resize-baseline |\n"
        << "                                   cuda-resize-opt (default: cpu)\n"
        << "  --input <path>        Input image file path\n"
        << "  --output <path>       Output image file path\n"
        << "  --count <N>           Array size for reduction/histogram (default: 1048576) or scan (default: 1024)\n"
        << "  --values <csv>        Comma-separated float (reduction), int32 (scan), or uint8 [0..255] (histogram) values\n"
        << "  --distribution <mode> Input distribution for deterministic histogram: uniform | skewed | constant (default: uniform)\n"
        << "  --all-bins            Print all 256 bins for --op histogram (default: compact summary)\n"
        << "  --m <int>             Rows of matrix A / C for matmul (default: 128)\n"
        << "  --k <int>             Shared inner dimension of A and B for matmul (default: 128)\n"
        << "  --n <int>             Columns of matrix B / C for matmul (default: 128)\n"
        << "  --verify              Verify matmul, scan, histogram, or convolution output against CPU reference\n"
        << "  --size <WxH>          Synthetic image dimensions for --op convolution without --input (default: 128x128)\n"
        << "  --channels <1|3|4>    Channel count for synthetic --op convolution (default: 3)\n"
        << "  --conv-size <WxH>     Odd kernel dimensions for --op convolution (default: 3x3)\n"
        << "  --conv-weights <csv>  Row-major floats for --op convolution (default: normalized deterministic kernel)\n"
        << "  --anchor <x,y>        Convolution anchor or -1,-1 for center (default: -1,-1)\n"
        << "  --border <mode>       Border mode for convolution: clamp | zero | reflect (default: clamp)\n"
        << "  --no-preserve-alpha   Convolve alpha channel on 4-channel BGRA instead of copying it unchanged\n"
        << "  --dst-size <WxH>      Target output dimensions for --op resize\n"
        << "  --interp <mode>       Interpolation mode for --op resize: nearest | bilinear | bicubic (default: bilinear)\n"
        << "  --preserve-alpha      Sample BGRA alpha via nearest-neighbor during --op resize (default: interpolate all 4 channels)\n"
        << "  --brightness <float>  Brightness offset for brightness-contrast (default: 0.0)\n"
        << "  --contrast <float>    Contrast multiplier >= 0 for brightness-contrast (default: 1.0)\n"
        << "  --kernel-size <int>   Odd kernel size {3, 5, 7} for gaussian/sharpen (default: 5)\n"
        << "  --sigma <float>       Positive standard deviation for gaussian/sharpen (default: 1.0)\n"
        << "  --tile <mode>         Shared-memory tile: auto | 16x16 | 32x8 | 32x16 (default: auto)\n"
        << "  --amount <float>      Sharpening strength >= 0 for sharpen (default: 1.0)\n"
        << "  -h, --help            Show this help message\n";
}

bool parse_int_arg(const std::string& text, int& out_value) {
    if (text.empty()) {
        return false;
    }
    char* end = nullptr;
    const long value = std::strtol(text.c_str(), &end, 10);
    if (*end != '\0' || value < -1000000L || value > 1000000L) {
        return false;
    }
    out_value = static_cast<int>(value);
    return true;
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

int handle_list_backends() {
    std::cout << "Available Backends:\n"
              << "  - cpu           : available\n"
              << "  - cuda-baseline : "
              << (engine::is_backend_available(engine::Backend::CudaBaseline) ? "available"
                                                                             : "unavailable")
              << "\n"
              << "  - cuda-opt      : "
              << (engine::is_backend_available(engine::Backend::CudaOptimized) ? "available"
                                                                              : "unavailable")
              << "\n"
              << "  - cuda-sep      : "
              << (engine::is_backend_available(engine::Backend::CudaSeparable) ? "available"
                                                                              : "unavailable")
              << "\n"
              << "  - cuda-shared       : "
              << (engine::is_backend_available(engine::Backend::CudaShared) ? "available"
                                                                           : "unavailable")
              << "\n"
              << "  - cuda-sobel-shared : "
              << (engine::is_backend_available(engine::Backend::CudaSobelShared) ? "available"
                                                                                : "unavailable")
              << "\n"
              << "  - cuda-sharp-opt    : "
              << (engine::is_backend_available(engine::Backend::CudaSharpOpt) ? "available"
                                                                              : "unavailable")
              << "\n"
              << "  - cuda-pipeline     : "
              << (engine::is_backend_available(engine::Backend::CudaPipeline) ? "available"
                                                                              : "unavailable")
              << "\n"
              << "  - cuda-matmul-opt    : "
              << (engine::is_backend_available(engine::Backend::CudaMatmulOpt) ? "available"
                                                                               : "unavailable")
              << "\n"
              << "  - cuda-scan-baseline : "
              << (engine::is_backend_available(engine::Backend::CudaScanBaseline) ? "available"
                                                                                  : "unavailable")
              << "\n"
              << "  - cuda-scan-opt           : "
              << (engine::is_backend_available(engine::Backend::CudaScanOpt) ? "available"
                                                                             : "unavailable")
              << "\n"
              << "  - cuda-histogram-baseline : "
              << (engine::is_backend_available(engine::Backend::CudaHistogramBaseline) ? "available"
                                                                                       : "unavailable")
              << "\n"
              << "  - cuda-histogram-opt      : "
              << (engine::is_backend_available(engine::Backend::CudaHistogramOpt) ? "available"
                                                                                  : "unavailable")
              << "\n"
              << "  - cuda-histogram-advanced : "
              << (engine::is_backend_available(engine::Backend::CudaHistogramAdvanced)
                      ? "available"
                      : "unavailable")
              << "\n"
              << "  - cuda-convolution-baseline : "
              << (engine::is_backend_available(engine::Backend::CudaConvolutionBaseline)
                      ? "available"
                      : "unavailable")
              << "\n"
              << "  - cuda-convolution-shared   : "
              << (engine::is_backend_available(engine::Backend::CudaConvolutionShared)
                      ? "available"
                      : "unavailable")
              << "\n"
              << "  - cuda-resize-baseline      : "
              << (engine::is_backend_available(engine::Backend::CudaResizeBaseline)
                      ? "available"
                      : "unavailable")
              << "\n"
              << "  - cuda-resize-opt           : "
              << (engine::is_backend_available(engine::Backend::CudaResizeOpt)
                      ? "available"
                      : "unavailable")
              << "\n\n";

    std::cout << "CUDA Support Compiled: " << (engine::is_cuda_compiled() ? "yes" : "no") << "\n";

    std::vector<engine::DeviceInfo> devices;
    const engine::Status status = engine::query_cuda_devices(devices);
    if (!status.ok()) {
        std::cout << "CUDA Device Status   : [" << engine::to_string(status.code) << "] "
                  << status.message << "\n";
        return 0;
    }

    std::cout << "Detected CUDA Devices (" << devices.size() << "):\n";
    for (const auto& dev : devices) {
        const double mem_gb =
            static_cast<double>(dev.total_global_mem_bytes) / (1024.0 * 1024.0 * 1024.0);
        std::cout << "  [" << dev.index << "] " << dev.name << " | CC " << dev.compute_major
                  << "." << dev.compute_minor << " | SMs: " << dev.multi_processor_count
                  << " | VRAM: " << mem_gb << " GiB\n";
    }
    return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    bool list_backends = false;
    std::string op_str;
    std::string backend_str = "cpu";
    std::string input_path;
    std::string output_path;
    std::size_t reduction_count = 1048576;
    std::size_t scan_count = 1024;
    std::size_t histogram_count = 1048576;
    std::string values_csv;
    bool has_values_arg = false;
    engine::HistogramDistribution histogram_dist = engine::HistogramDistribution::Uniform;
    bool show_all_bins = false;
    int synth_width = 128;
    int synth_height = 128;
    int synth_channels = 3;
    std::string conv_weights_csv;
    bool has_conv_weights = false;
    int matmul_m = 128;
    int matmul_k = 128;
    int matmul_n = 128;
    bool verify_output = false;
    engine::FilterConfig config{};

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        }
        if (arg == "--list-backends") {
            list_backends = true;
            continue;
        }
        if (arg == "--verify") {
            verify_output = true;
            continue;
        }
        if (arg == "--all-bins") {
            show_all_bins = true;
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

        std::string float_val;
        if (arg == "--op") {
            if (!require_value(arg, op_str)) {
                return 1;
            }
        } else if (arg == "--backend") {
            if (!require_value(arg, backend_str)) {
                return 1;
            }
        } else if (arg == "--input") {
            if (!require_value(arg, input_path)) {
                return 1;
            }
        } else if (arg == "--output") {
            if (!require_value(arg, output_path)) {
                return 1;
            }
        } else if (arg == "--brightness") {
            if (!require_value(arg, float_val) ||
                !parse_float_arg(float_val, config.brightness_beta)) {
                std::cerr << "Error: Invalid --brightness value.\n";
                return 1;
            }
        } else if (arg == "--contrast") {
            if (!require_value(arg, float_val) ||
                !parse_float_arg(float_val, config.contrast_alpha)) {
                std::cerr << "Error: Invalid --contrast value.\n";
                return 1;
            }
        } else if (arg == "--kernel-size") {
            if (!require_value(arg, float_val) ||
                !parse_int_arg(float_val, config.gaussian_kernel_size)) {
                std::cerr << "Error: Invalid --kernel-size value.\n";
                return 1;
            }
        } else if (arg == "--sigma") {
            if (!require_value(arg, float_val) ||
                !parse_float_arg(float_val, config.gaussian_sigma)) {
                std::cerr << "Error: Invalid --sigma value.\n";
                return 1;
            }
        } else if (arg == "--tile") {
            if (!require_value(arg, float_val)) {
                return 1;
            }
            const auto tile = engine::parse_gaussian_tile(float_val);
            if (!tile.has_value()) {
                std::cerr << "Error: Invalid --tile value '" << float_val << "'\n";
                return 1;
            }
            config.gaussian_tile = *tile;
            config.sobel_tile = *tile;
            config.sharpen_tile = *tile;
        } else if (arg == "--amount") {
            if (!require_value(arg, float_val) ||
                !parse_float_arg(float_val, config.sharpen_strength)) {
                std::cerr << "Error: Invalid --amount value.\n";
                return 1;
            }
        } else if (arg == "--count") {
            std::string count_str;
            if (!require_value(arg, count_str) || count_str.empty() || count_str[0] == '-') {
                std::cerr << "Error: Invalid --count value.\n";
                return 1;
            }
            char* end = nullptr;
            errno = 0;
            const unsigned long long parsed = std::strtoull(count_str.c_str(), &end, 10);
            if (errno == ERANGE || *end != '\0') {
                std::cerr << "Error: Invalid --count value.\n";
                return 1;
            }
            reduction_count = static_cast<std::size_t>(parsed);
            scan_count = static_cast<std::size_t>(parsed);
            histogram_count = static_cast<std::size_t>(parsed);
        } else if (arg == "--values") {
            if (!require_value(arg, values_csv)) {
                std::cerr << "Error: Invalid --values argument.\n";
                return 1;
            }
            has_values_arg = true;
        } else if (arg == "--distribution") {
            std::string dist_str;
            if (!require_value(arg, dist_str)) {
                return 1;
            }
            const auto dist = engine::parse_histogram_distribution(dist_str);
            if (!dist.has_value()) {
                std::cerr << "Error: Invalid --distribution value '" << dist_str
                          << "' (expected uniform, skewed, or constant).\n";
                return 1;
            }
            histogram_dist = *dist;
        } else if (arg == "--size") {
            std::string sz_str;
            if (!require_value(arg, sz_str)) {
                return 1;
            }
            const std::size_t x_pos = sz_str.find('x');
            if (x_pos == std::string::npos ||
                !parse_int_arg(sz_str.substr(0, x_pos), synth_width) ||
                !parse_int_arg(sz_str.substr(x_pos + 1), synth_height) ||
                synth_width <= 0 || synth_height <= 0) {
                std::cerr << "Error: Invalid --size value (expected WxH).\n";
                return 1;
            }
        } else if (arg == "--channels") {
            if (!require_value(arg, float_val) || !parse_int_arg(float_val, synth_channels) ||
                (synth_channels != 1 && synth_channels != 3 && synth_channels != 4)) {
                std::cerr << "Error: Invalid --channels value (expected 1, 3, or 4).\n";
                return 1;
            }
        } else if (arg == "--conv-size") {
            std::string ks_str;
            if (!require_value(arg, ks_str)) {
                return 1;
            }
            const std::size_t x_pos = ks_str.find('x');
            if (x_pos == std::string::npos ||
                !parse_int_arg(ks_str.substr(0, x_pos), config.conv_kernel_width) ||
                !parse_int_arg(ks_str.substr(x_pos + 1), config.conv_kernel_height) ||
                config.conv_kernel_width <= 0 || config.conv_kernel_height <= 0 ||
                (config.conv_kernel_width % 2) == 0 || (config.conv_kernel_height % 2) == 0) {
                std::cerr << "Error: Invalid --conv-size (expected odd positive WxH).\n";
                return 1;
            }
        } else if (arg == "--conv-weights") {
            if (!require_value(arg, conv_weights_csv)) {
                std::cerr << "Error: Invalid --conv-weights argument.\n";
                return 1;
            }
            has_conv_weights = true;
        } else if (arg == "--anchor") {
            std::string a_str;
            if (!require_value(arg, a_str)) {
                return 1;
            }
            const std::size_t c_pos = a_str.find(',');
            if (c_pos == std::string::npos ||
                !parse_int_arg(a_str.substr(0, c_pos), config.conv_anchor_x) ||
                !parse_int_arg(a_str.substr(c_pos + 1), config.conv_anchor_y)) {
                std::cerr << "Error: Invalid --anchor (expected x,y).\n";
                return 1;
            }
        } else if (arg == "--border") {
            std::string b_str;
            if (!require_value(arg, b_str)) {
                return 1;
            }
            const auto b_mode = engine::parse_border_mode(b_str);
            if (!b_mode.has_value()) {
                std::cerr << "Error: Invalid --border '" << b_str
                          << "' (expected clamp, zero, or reflect).\n";
                return 1;
            }
            config.conv_border_mode = *b_mode;
        } else if (arg == "--no-preserve-alpha") {
            config.conv_preserve_alpha = false;
            config.resize_preserve_alpha = false;
        } else if (arg == "--preserve-alpha") {
            config.resize_preserve_alpha = true;
        } else if (arg == "--dst-size") {
            std::string dst_str;
            if (!require_value(arg, dst_str)) {
                return 1;
            }
            const std::size_t x_pos = dst_str.find('x');
            if (x_pos == std::string::npos ||
                !parse_int_arg(dst_str.substr(0, x_pos), config.resize_width) ||
                !parse_int_arg(dst_str.substr(x_pos + 1), config.resize_height) ||
                config.resize_width <= 0 || config.resize_height <= 0) {
                std::cerr << "Error: Invalid --dst-size value (expected positive WxH).\n";
                return 1;
            }
        } else if (arg == "--interp") {
            std::string interp_str;
            if (!require_value(arg, interp_str)) {
                return 1;
            }
            const auto interp = engine::parse_interpolation_mode(interp_str);
            if (!interp.has_value()) {
                std::cerr << "Error: Invalid --interp '" << interp_str
                          << "' (expected nearest, bilinear, or bicubic).\n";
                return 1;
            }
            config.resize_interpolation = *interp;
        } else if (arg == "--m") {
            if (!require_value(arg, float_val) || !parse_int_arg(float_val, matmul_m) ||
                matmul_m <= 0) {
                std::cerr << "Error: Invalid --m value (must be positive integer).\n";
                return 1;
            }
        } else if (arg == "--k") {
            if (!require_value(arg, float_val) || !parse_int_arg(float_val, matmul_k) ||
                matmul_k <= 0) {
                std::cerr << "Error: Invalid --k value (must be positive integer).\n";
                return 1;
            }
        } else if (arg == "--n") {
            if (!require_value(arg, float_val) || !parse_int_arg(float_val, matmul_n) ||
                matmul_n <= 0) {
                std::cerr << "Error: Invalid --n value (must be positive integer).\n";
                return 1;
            }
        } else {
            std::cerr << "Error: Unknown argument '" << arg << "'\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (list_backends) {
        return handle_list_backends();
    }

    const auto op = engine::parse_operation(op_str);
    if (!op.has_value()) {
        std::cerr << "Error: Invalid or missing --op '" << op_str << "'\n";
        return 1;
    }

    const auto backend = engine::parse_backend(backend_str);
    if (!backend.has_value()) {
        std::cerr << "Error: Invalid --backend '" << backend_str << "'\n";
        return 1;
    }

    if (*op == engine::Operation::MatrixMultiply) {
        engine::MatrixBuffer a;
        engine::MatrixBuffer b;
        engine::Status status = engine::make_deterministic_matrix(matmul_m, matmul_k, a, 7);
        if (!status.ok()) {
            std::cerr << "Error [" << engine::to_string(status.code) << "]: " << status.message
                      << "\n";
            return 1;
        }
        status = engine::make_deterministic_matrix(matmul_k, matmul_n, b, 23);
        if (!status.ok()) {
            std::cerr << "Error [" << engine::to_string(status.code) << "]: " << status.message
                      << "\n";
            return 1;
        }

        engine::MatrixBuffer c;
        engine::GpuTimings mm_timings;
        const auto start = std::chrono::steady_clock::now();
        status = engine::multiply_matrices(a, b, c, *backend, &mm_timings);
        const auto end = std::chrono::steady_clock::now();
        if (!status.ok()) {
            std::cerr << "Error [" << engine::to_string(status.code) << "]: " << status.message
                      << "\n";
            return 1;
        }
        const double host_ms =
            std::chrono::duration<double, std::milli>(end - start).count();

        std::cout << std::fixed << std::setprecision(4)
                  << "Matrix Multiplication Result (" << engine::to_string(*backend) << "):\n"
                  << "  Shape     : " << matmul_m << "x" << matmul_k << " * " << matmul_k
                  << "x" << matmul_n << " -> " << c.rows << "x" << c.cols << "\n"
                  << "  C[0][0]   : " << c.data.front() << "\n"
                  << "  C[last]   : " << c.data.back() << "\n"
                  << "  Host Time : " << host_ms << " ms\n";
        if (*backend != engine::Backend::Cpu) {
            std::cout << "GPU Timings (ms): H2D=" << mm_timings.h2d_ms
                      << ", Kernel=" << mm_timings.kernel_ms
                      << ", D2H=" << mm_timings.d2h_ms
                      << ", Total=" << mm_timings.total_ms << "\n";
        }
        if (verify_output) {
            engine::MatrixBuffer ref;
            status = engine::multiply_matrices(a, b, ref, engine::Backend::Cpu);
            if (!status.ok()) {
                std::cerr << "Error [" << engine::to_string(status.code)
                          << "]: " << status.message << "\n";
                return 1;
            }
            double max_diff = 0.0;
            for (std::size_t i = 0; i < ref.data.size(); ++i) {
                const double d = std::abs(static_cast<double>(ref.data[i]) -
                                          static_cast<double>(c.data[i]));
                if (d > max_diff) {
                    max_diff = d;
                }
            }
            const double tol = 1e-4 * static_cast<double>(std::max(1, matmul_k));
            std::cout << "  CPU Verify: max_abs_diff=" << max_diff << " (tol=" << tol << ") -> "
                      << (max_diff <= tol ? "PASS" : "FAIL") << "\n";
            if (max_diff > tol) {
                return 1;
            }
        }
        return 0;
    }

    if (*op == engine::Operation::Reduction) {
        std::vector<float> values;
        if (has_values_arg) {
            if (!values_csv.empty()) {
                if (values_csv.back() == ',') {
                    std::cerr << "Error: Invalid trailing comma in --values.\n";
                    return 1;
                }
                std::stringstream ss(values_csv);
                std::string item;
                while (std::getline(ss, item, ',')) {
                    float parsed_val = 0.0f;
                    if (!parse_float_arg(item, parsed_val)) {
                        std::cerr << "Error: Invalid float in --values: '" << item << "'\n";
                        return 1;
                    }
                    values.push_back(parsed_val);
                }
            }
        } else {
            const engine::Status gen_status =
                engine::make_deterministic_array(reduction_count, values);
            if (!gen_status.ok()) {
                std::cerr << "Error [" << engine::to_string(gen_status.code)
                          << "]: " << gen_status.message << "\n";
                return 1;
            }
        }

        engine::ReductionResult red_result;
        engine::GpuTimings red_timings;
        const engine::Status red_status =
            engine::reduce_array(values, red_result, *backend, &red_timings);
        if (!red_status.ok()) {
            std::cerr << "Error [" << engine::to_string(red_status.code)
                      << "]: " << red_status.message << "\n";
            return 1;
        }

        std::cout << std::fixed << std::setprecision(4)
                  << "Parallel Reduction Result (" << engine::to_string(*backend) << "):\n"
                  << "  Count  : " << red_result.count << "\n"
                  << "  Sum    : " << red_result.sum << "\n"
                  << "  Average: " << red_result.average << "\n";
        if (*backend != engine::Backend::Cpu) {
            std::cout << "GPU Timings (ms): H2D=" << red_timings.h2d_ms
                      << ", Kernel=" << red_timings.kernel_ms
                      << ", D2H=" << red_timings.d2h_ms
                      << ", Total=" << red_timings.total_ms << "\n";
        }
        return 0;
    }

    if (*op == engine::Operation::Scan) {
        std::vector<std::int32_t> values;
        if (has_values_arg) {
            if (!values_csv.empty()) {
                if (values_csv.back() == ',') {
                    std::cerr << "Error: Invalid trailing comma in --values.\n";
                    return 1;
                }
                std::stringstream ss(values_csv);
                std::string item;
                while (std::getline(ss, item, ',')) {
                    if (item.empty()) {
                        std::cerr << "Error: Empty value in --values.\n";
                        return 1;
                    }
                    char* end = nullptr;
                    errno = 0;
                    const long long parsed = std::strtoll(item.c_str(), &end, 10);
                    if (errno == ERANGE || *end != '\0' ||
                        parsed < static_cast<long long>(std::numeric_limits<std::int32_t>::min()) ||
                        parsed > static_cast<long long>(std::numeric_limits<std::int32_t>::max())) {
                        std::cerr << "Error: Invalid int32 value in --values: '" << item << "'\n";
                        return 1;
                    }
                    values.push_back(static_cast<std::int32_t>(parsed));
                }
            }
        } else {
            const engine::Status gen_status =
                engine::make_deterministic_scan_input(scan_count, values);
            if (!gen_status.ok()) {
                std::cerr << "Error [" << engine::to_string(gen_status.code)
                          << "]: " << gen_status.message << "\n";
                return 1;
            }
        }

        std::vector<std::int32_t> scan_output;
        engine::GpuTimings scan_timings;
        const auto start = std::chrono::steady_clock::now();
        const engine::Status scan_status =
            engine::inclusive_scan(values, scan_output, *backend, &scan_timings);
        const auto end = std::chrono::steady_clock::now();
        if (!scan_status.ok()) {
            std::cerr << "Error [" << engine::to_string(scan_status.code)
                      << "]: " << scan_status.message << "\n";
            return 1;
        }
        const double host_ms =
            std::chrono::duration<double, std::milli>(end - start).count();

        std::cout << std::fixed << std::setprecision(4)
                  << "Inclusive Prefix Sum Result (" << engine::to_string(*backend) << "):\n"
                  << "  Count     : " << scan_output.size() << "\n";
        if (!scan_output.empty()) {
            std::cout << "  Out[0]    : " << scan_output.front() << "\n"
                      << "  Out[last] : " << scan_output.back() << "\n";
        }
        std::cout << "  Host Time : " << host_ms << " ms\n";
        if (*backend != engine::Backend::Cpu) {
            std::cout << "GPU Timings (ms): H2D=" << scan_timings.h2d_ms
                      << ", Kernel=" << scan_timings.kernel_ms
                      << ", D2H=" << scan_timings.d2h_ms
                      << ", Total=" << scan_timings.total_ms << "\n";
        }
        if (verify_output) {
            std::vector<std::int32_t> ref;
            const engine::Status ref_status =
                engine::inclusive_scan(values, ref, engine::Backend::Cpu);
            if (!ref_status.ok()) {
                std::cerr << "Error [" << engine::to_string(ref_status.code)
                          << "]: " << ref_status.message << "\n";
                return 1;
            }
            std::size_t mismatches = 0;
            if (ref.size() != scan_output.size()) {
                mismatches = std::max(ref.size(), scan_output.size());
            } else {
                for (std::size_t i = 0; i < ref.size(); ++i) {
                    if (ref[i] != scan_output[i]) {
                        ++mismatches;
                    }
                }
            }
            std::cout << "  CPU Verify: exact_match=" << (mismatches == 0 ? "true" : "false")
                      << " (mismatches=" << mismatches << ") -> "
                      << (mismatches == 0 ? "PASS" : "FAIL") << "\n";
            if (mismatches != 0) {
                return 1;
            }
        }
        return 0;
    }

    if (*op == engine::Operation::Histogram) {
        std::vector<std::uint8_t> values;
        if (has_values_arg) {
            if (!values_csv.empty()) {
                if (values_csv.back() == ',') {
                    std::cerr << "Error: Invalid trailing comma in --values.\n";
                    return 1;
                }
                std::stringstream ss(values_csv);
                std::string item;
                while (std::getline(ss, item, ',')) {
                    if (item.empty()) {
                        std::cerr << "Error: Empty value in --values.\n";
                        return 1;
                    }
                    char* end = nullptr;
                    errno = 0;
                    const long long parsed = std::strtoll(item.c_str(), &end, 10);
                    if (errno == ERANGE || *end != '\0' || parsed < 0 || parsed > 255) {
                        std::cerr << "Error: Invalid uint8 value in --values (expected 0..255): '"
                                  << item << "'\n";
                        return 1;
                    }
                    values.push_back(static_cast<std::uint8_t>(parsed));
                }
            }
        } else {
            const engine::Status gen_status = engine::make_deterministic_histogram_input(
                histogram_count, values, histogram_dist);
            if (!gen_status.ok()) {
                std::cerr << "Error [" << engine::to_string(gen_status.code)
                          << "]: " << gen_status.message << "\n";
                return 1;
            }
        }

        std::vector<std::uint64_t> bins;
        engine::GpuTimings hist_timings;
        const auto start = std::chrono::steady_clock::now();
        const engine::Status hist_status =
            engine::compute_histogram(values, bins, *backend, &hist_timings);
        const auto end = std::chrono::steady_clock::now();
        if (!hist_status.ok()) {
            std::cerr << "Error [" << engine::to_string(hist_status.code)
                      << "]: " << hist_status.message << "\n";
            return 1;
        }
        const double host_ms =
            std::chrono::duration<double, std::milli>(end - start).count();

        std::size_t non_zero_bins = 0;
        std::uint64_t total_counted = 0;
        std::size_t peak_bin = 0;
        std::uint64_t peak_count = 0;
        for (std::size_t b = 0; b < bins.size(); ++b) {
            total_counted += bins[b];
            if (bins[b] > 0ULL) {
                ++non_zero_bins;
            }
            if (bins[b] > peak_count) {
                peak_count = bins[b];
                peak_bin = b;
            }
        }

        std::cout << std::fixed << std::setprecision(4)
                  << "256-Bin Histogram Result (" << engine::to_string(*backend) << "):\n"
                  << "  Distribution  : "
                  << (has_values_arg ? "explicit" : engine::to_string(histogram_dist)) << "\n"
                  << "  Input Count   : " << values.size() << "\n"
                  << "  Output Bins   : " << bins.size() << "\n"
                  << "  Sum of Bins   : " << total_counted << "\n"
                  << "  Non-Zero Bins : " << non_zero_bins << "\n"
                  << "  Peak Bin      : " << peak_bin << " (count=" << peak_count << ")\n"
                  << "  Host Time     : " << host_ms << " ms\n";
        if (*backend != engine::Backend::Cpu) {
            std::cout << "GPU Timings (ms): H2D=" << hist_timings.h2d_ms
                      << ", Kernel=" << hist_timings.kernel_ms
                      << ", D2H=" << hist_timings.d2h_ms
                      << ", Total=" << hist_timings.total_ms << "\n";
        }
        if (show_all_bins) {
            std::cout << "  All 256 Bins  :\n";
            for (std::size_t b = 0; b < bins.size(); ++b) {
                if (b % 8u == 0u) {
                    std::cout << "   ";
                }
                std::cout << " [" << std::setw(3) << b << "]=" << bins[b];
                if (b % 8u == 7u || b + 1u == bins.size()) {
                    std::cout << "\n";
                }
            }
        } else if (non_zero_bins > 0) {
            std::cout << "  Sample Bins   :";
            std::size_t printed = 0;
            for (std::size_t b = 0; b < bins.size(); ++b) {
                if (bins[b] > 0ULL) {
                    std::cout << " [" << b << "]=" << bins[b];
                    ++printed;
                    if (printed >= 16u && non_zero_bins > 16u) {
                        std::cout << " ... (" << (non_zero_bins - printed)
                                  << " more non-zero bins; pass --all-bins to view all 256)";
                        break;
                    }
                }
            }
            std::cout << "\n";
        }
        if (verify_output) {
            std::vector<std::uint64_t> ref;
            const engine::Status ref_status =
                engine::compute_histogram(values, ref, engine::Backend::Cpu);
            if (!ref_status.ok()) {
                std::cerr << "Error [" << engine::to_string(ref_status.code)
                          << "]: " << ref_status.message << "\n";
                return 1;
            }
            std::size_t mismatches = 0;
            if (ref.size() != bins.size()) {
                mismatches = std::max(ref.size(), bins.size());
            } else {
                for (std::size_t b = 0; b < ref.size(); ++b) {
                    if (ref[b] != bins[b]) {
                        ++mismatches;
                    }
                }
            }
            std::cout << "  CPU Verify    : exact_match=" << (mismatches == 0 ? "true" : "false")
                      << " (mismatches=" << mismatches << ") -> "
                      << (mismatches == 0 ? "PASS" : "FAIL") << "\n";
            if (mismatches != 0) {
                return 1;
            }
        }
        return 0;
    }

    if (*op == engine::Operation::Convolution) {
        engine::ConvolutionConfig conv;
        conv.border_mode = config.conv_border_mode;
        conv.preserve_alpha = config.conv_preserve_alpha;
        conv.kernel.width = config.conv_kernel_width;
        conv.kernel.height = config.conv_kernel_height;
        conv.kernel.anchor_x = config.conv_anchor_x;
        conv.kernel.anchor_y = config.conv_anchor_y;

        if (has_conv_weights) {
            if (conv_weights_csv.empty() || conv_weights_csv.back() == ',') {
                std::cerr << "Error: Invalid --conv-weights CSV list.\n";
                return 1;
            }
            std::stringstream ss(conv_weights_csv);
            std::string item;
            while (std::getline(ss, item, ',')) {
                float parsed_val = 0.0f;
                if (!parse_float_arg(item, parsed_val)) {
                    std::cerr << "Error: Invalid float in --conv-weights: '" << item << "'\n";
                    return 1;
                }
                conv.kernel.weights.push_back(parsed_val);
            }
        } else {
            engine::ConvolutionKernel det_k;
            const engine::Status kgen = engine::make_deterministic_convolution_kernel(
                config.conv_kernel_width, config.conv_kernel_height, det_k);
            if (!kgen.ok()) {
                std::cerr << "Error [" << engine::to_string(kgen.code) << "]: " << kgen.message
                          << "\n";
                return 1;
            }
            conv.kernel.weights = std::move(det_k.weights);
        }

        const engine::Status kval = engine::validate_convolution_kernel(conv.kernel);
        if (!kval.ok()) {
            std::cerr << "Error [" << engine::to_string(kval.code) << "]: " << kval.message
                      << "\n";
            return 1;
        }

        engine::ImageBuffer input;
        if (!input_path.empty()) {
            const engine::Status load_st = engine::load_image(input_path, input);
            if (!load_st.ok()) {
                std::cerr << "Error [" << engine::to_string(load_st.code)
                          << "]: " << load_st.message << "\n";
                return 1;
            }
        } else {
            const engine::Status gen_st = engine::make_deterministic_image(
                synth_width, synth_height, synth_channels, input);
            if (!gen_st.ok()) {
                std::cerr << "Error [" << engine::to_string(gen_st.code)
                          << "]: " << gen_st.message << "\n";
                return 1;
            }
        }

        engine::ImageBuffer output;
        engine::GpuTimings conv_timings;
        const auto start = std::chrono::steady_clock::now();
        const engine::Status conv_st =
            engine::convolve_2d(input, output, conv, *backend, &conv_timings);
        const auto end = std::chrono::steady_clock::now();
        if (!conv_st.ok()) {
            std::cerr << "Error [" << engine::to_string(conv_st.code)
                      << "]: " << conv_st.message << "\n";
            return 1;
        }
        const double host_ms =
            std::chrono::duration<double, std::milli>(end - start).count();

        std::cout << std::fixed << std::setprecision(4)
                  << "2D Convolution Result (" << engine::to_string(*backend) << "):\n"
                  << "  Image         : " << input.width << "x" << input.height << "x"
                  << input.channels << "\n"
                  << "  Kernel        : " << conv.kernel.width << "x" << conv.kernel.height
                  << " anchor=(" << conv.kernel.resolved_anchor_x() << ","
                  << conv.kernel.resolved_anchor_y() << ")\n"
                  << "  Border        : " << engine::to_string(conv.border_mode) << "\n"
                  << "  PreserveAlpha : " << (conv.preserve_alpha ? "true" : "false") << "\n"
                  << "  Out[0]        : " << static_cast<int>(output.data.front()) << "\n"
                  << "  Out[last]     : " << static_cast<int>(output.data.back()) << "\n"
                  << "  Host Time     : " << host_ms << " ms\n";
        if (*backend != engine::Backend::Cpu) {
            std::cout << "GPU Timings (ms): H2D=" << conv_timings.h2d_ms
                      << ", Kernel=" << conv_timings.kernel_ms
                      << ", D2H=" << conv_timings.d2h_ms
                      << ", Total=" << conv_timings.total_ms << "\n";
        }
        if (verify_output) {
            engine::ImageBuffer ref;
            const engine::Status ref_st =
                engine::convolve_2d(input, ref, conv, engine::Backend::Cpu);
            if (!ref_st.ok()) {
                std::cerr << "Error [" << engine::to_string(ref_st.code)
                          << "]: " << ref_st.message << "\n";
                return 1;
            }
            int max_diff = 0;
            std::size_t alpha_mismatches = 0;
            for (std::size_t idx = 0; idx < ref.data.size(); ++idx) {
                const int d = std::abs(static_cast<int>(ref.data[idx]) -
                                       static_cast<int>(output.data[idx]));
                if (d > max_diff) {
                    max_diff = d;
                }
                if (input.channels == 4 && conv.preserve_alpha && (idx % 4u) == 3u &&
                    d != 0) {
                    ++alpha_mismatches;
                }
            }
            const bool pass = (max_diff <= 1) && (alpha_mismatches == 0);
            std::cout << "  CPU Verify    : max_abs_diff=" << max_diff
                      << " (tol=1, alpha_mismatches=" << alpha_mismatches << ") -> "
                      << (pass ? "PASS" : "FAIL") << "\n";
            if (!pass) {
                return 1;
            }
        }
        if (!output_path.empty()) {
            const engine::Status save_st = engine::save_image(output_path, output);
            if (!save_st.ok()) {
                std::cerr << "Error [" << engine::to_string(save_st.code)
                          << "]: " << save_st.message << "\n";
                return 1;
            }
        }
        return 0;
    }

    if (*op == engine::Operation::Resize) {
        if (config.resize_width <= 0 || config.resize_height <= 0) {
            std::cerr << "Error: --dst-size <WxH> is required for --op resize.\n";
            return 1;
        }

        engine::ImageBuffer input;
        if (!input_path.empty()) {
            const engine::Status load_st = engine::load_image(input_path, input);
            if (!load_st.ok()) {
                std::cerr << "Error [" << engine::to_string(load_st.code)
                          << "]: " << load_st.message << "\n";
                return 1;
            }
        } else {
            const engine::Status gen_st = engine::make_deterministic_image(
                synth_width, synth_height, synth_channels, input);
            if (!gen_st.ok()) {
                std::cerr << "Error [" << engine::to_string(gen_st.code)
                          << "]: " << gen_st.message << "\n";
                return 1;
            }
        }

        engine::ResizeConfig rcfg;
        rcfg.target_width = config.resize_width;
        rcfg.target_height = config.resize_height;
        rcfg.interpolation = config.resize_interpolation;
        rcfg.preserve_alpha = config.resize_preserve_alpha;

        engine::ImageBuffer output;
        engine::GpuTimings resize_timings;
        const auto start = std::chrono::steady_clock::now();
        const engine::Status resize_st =
            engine::resize_image(input, output, rcfg, *backend, &resize_timings);
        const auto end = std::chrono::steady_clock::now();
        if (!resize_st.ok()) {
            std::cerr << "Error [" << engine::to_string(resize_st.code)
                      << "]: " << resize_st.message << "\n";
            return 1;
        }
        const double host_ms =
            std::chrono::duration<double, std::milli>(end - start).count();

        std::cout << std::fixed << std::setprecision(4)
                  << "Image Resize Result (" << engine::to_string(*backend) << "):\n"
                  << "  Source        : " << input.width << "x" << input.height << "x"
                  << input.channels << "\n"
                  << "  Target        : " << output.width << "x" << output.height << "x"
                  << output.channels << "\n"
                  << "  Interpolation : " << engine::to_string(rcfg.interpolation) << "\n"
                  << "  PreserveAlpha : " << (rcfg.preserve_alpha ? "true" : "false") << "\n"
                  << "  Out[0]        : " << static_cast<int>(output.data.front()) << "\n"
                  << "  Out[last]     : " << static_cast<int>(output.data.back()) << "\n"
                  << "  Host Time     : " << host_ms << " ms\n";
        if (*backend != engine::Backend::Cpu) {
            std::cout << "GPU Timings (ms): H2D=" << resize_timings.h2d_ms
                      << ", Kernel=" << resize_timings.kernel_ms;
            if (resize_timings.kernel_horizontal_ms > 0.0f ||
                resize_timings.kernel_vertical_ms > 0.0f) {
                std::cout << " (Horiz=" << resize_timings.kernel_horizontal_ms
                          << ", Vert=" << resize_timings.kernel_vertical_ms << ")";
            }
            std::cout << ", D2H=" << resize_timings.d2h_ms
                      << ", Total=" << resize_timings.total_ms << "\n";
        }
        if (verify_output) {
            engine::ImageBuffer ref;
            const engine::Status ref_st =
                engine::resize_image(input, ref, rcfg, engine::Backend::Cpu);
            if (!ref_st.ok()) {
                std::cerr << "Error [" << engine::to_string(ref_st.code)
                          << "]: " << ref_st.message << "\n";
                return 1;
            }
            int max_diff = 0;
            std::size_t alpha_mismatches = 0;
            for (std::size_t idx = 0; idx < ref.data.size(); ++idx) {
                const int d = std::abs(static_cast<int>(ref.data[idx]) -
                                       static_cast<int>(output.data[idx]));
                if (d > max_diff) {
                    max_diff = d;
                }
                if (input.channels == 4 && rcfg.preserve_alpha && (idx % 4u) == 3u &&
                    d != 0) {
                    ++alpha_mismatches;
                }
            }
            const int tol = (rcfg.interpolation == engine::InterpolationMode::Nearest) ? 0 : 1;
            const bool pass = (max_diff <= tol) && (alpha_mismatches == 0);
            std::cout << "  CPU Verify    : max_abs_diff=" << max_diff
                      << " (tol=" << tol << ", alpha_mismatches=" << alpha_mismatches << ") -> "
                      << (pass ? "PASS" : "FAIL") << "\n";
            if (!pass) {
                return 1;
            }
        }
        if (!output_path.empty()) {
            const engine::Status save_st = engine::save_image(output_path, output);
            if (!save_st.ok()) {
                std::cerr << "Error [" << engine::to_string(save_st.code)
                          << "]: " << save_st.message << "\n";
                return 1;
            }
        }
        return 0;
    }

    if (input_path.empty() || output_path.empty()) {
        std::cerr << "Error: Both --input and --output are required.\n";
        return 1;
    }

    engine::ImageBuffer input;
    engine::Status status = engine::load_image(input_path, input);
    if (!status.ok()) {
        std::cerr << "Error [" << engine::to_string(status.code) << "]: " << status.message
                  << "\n";
        return 1;
    }

    engine::ImageBuffer output;
    engine::GpuTimings timings;
    status = engine::process_image(input, output, *op, *backend, config, &timings);
    if (!status.ok()) {
        std::cerr << "Error [" << engine::to_string(status.code) << "]: " << status.message
                  << "\n";
        return 1;
    }

    if (*backend != engine::Backend::Cpu) {
        std::cout << "GPU Timings (ms): H2D=" << timings.h2d_ms
                  << ", Kernel=" << timings.kernel_ms;
        if (timings.kernel_horizontal_ms > 0.0f || timings.kernel_vertical_ms > 0.0f) {
            std::cout << " (Horiz=" << timings.kernel_horizontal_ms
                      << ", Vert=" << timings.kernel_vertical_ms << ")";
        }
        std::cout << ", D2H=" << timings.d2h_ms
                  << ", Total=" << timings.total_ms << "\n";
    }

    status = engine::save_image(output_path, output);
    if (!status.ok()) {
        std::cerr << "Error [" << engine::to_string(status.code) << "]: " << status.message
                  << "\n";
        return 1;
    }

    return 0;
}
