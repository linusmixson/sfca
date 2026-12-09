// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#include "ca/cpu_engine.hpp"
#include "ca/engine.hpp"
#include "ca/grid.hpp"
#include "ca/hashlife.hpp"
#include "ca/hybrid_engine.hpp"
#include "ca/metal_engine.hpp"
#include "ca/multistate.hpp"
#include "ca/rule.hpp"
#include "ca/synth.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ca;

namespace {

// Apple M5 Pro measured hardware roofline constants
constexpr double GPU_PRIV_BW_GBS       = 247.0;  // GB/s
constexpr double GPU_SHARED_BW_GBS     = 216.1;  // GB/s
constexpr double CPU_DRAM_BW_GBS       = 239.0;  // GB/s
constexpr double GPU_ALU_TBITOPS       = 110.0;  // T bit-ops/s (3,422 G u32-ops/s)
constexpr double CPU_NEON_TBITOPS      = 24.94;  // T bit-ops/s (18 cores)
constexpr double CPU_SME2_TBITOPS      = 6.48;   // T bit-ops/s (3 SME2 units)
constexpr double BINARY_GPU_DRAM_GCELL = GPU_PRIV_BW_GBS / 0.25;  // 988 Gcells/s (1b read + 1b write)
constexpr double BINARY_CPU_DRAM_GCELL = CPU_DRAM_BW_GBS / 0.25;  // 956 Gcells/s
constexpr double BYTE_GPU_DRAM_GCELL   = GPU_PRIV_BW_GBS / 2.0;   // 123.5 Gcells/s (1B read + 1B write)
constexpr double BYTE_CPU_DRAM_GCELL   = CPU_DRAM_BW_GBS / 2.0;   // 119.5 Gcells/s

const char* GOSPER_GLIDER_GUN_RLE =
    "24bo11b$22bobo11b$12b2o6b2o12b2o$11bo3bo4b2o12b2o$2o8bo5bo3b2o14b$"
    "2o8bo3bob2o4bobo11b$10bo5bo7bo11b$11bo3bo20b$12b2o!";

const char* RPENTOMINO_RLE = "b2o$2o$bo!";

uint64_t bench_splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::array<uint64_t, 8> bench_random_table512(uint64_t seed, int force_bit0 = -1) {
    std::array<uint64_t, 8> tbl{};
    uint64_t s = seed;
    for (int i = 0; i < 8; ++i) tbl[i] = bench_splitmix64(s);
    if (force_bit0 == 0) tbl[0] &= ~1ULL;
    else if (force_bit0 == 1) tbl[0] |= 1ULL;
    return tbl;
}

const char* input_kind_name(CircuitInputKind k) {
    switch (k) {
        case CircuitInputKind::Constant:           return "Constant";
        case CircuitInputKind::OuterTotalisticCSA: return "OuterTotalisticCSA (5 vars)";
        case CircuitInputKind::TotalisticCSA:      return "TotalisticCSA (4 vars)";
        case CircuitInputKind::VnOuterCount:       return "VnOuterCount (4 vars)";
        case CircuitInputKind::VnTotalCount:       return "VnTotalCount (3 vars)";
        case CircuitInputKind::VnDirect5:          return "VnDirect5 (5 vars)";
        case CircuitInputKind::MooreDirect9:       return "MooreDirect9 (9 vars)";
    }
    return "Unknown";
}

// Estimate total bit-ops per cell including neighbor horizontal/vertical reduction overhead
double estimate_total_bit_ops(const SynthesizedCircuit& c) {
    double overhead = 0.0;
    switch (c.input_kind) {
        case CircuitInputKind::Constant:           overhead = 1.0; break;
        case CircuitInputKind::OuterTotalisticCSA: overhead = 14.0; break; // horiz CSA + vert CSA + shifts
        case CircuitInputKind::TotalisticCSA:      overhead = 14.0; break;
        case CircuitInputKind::VnOuterCount:       overhead = 8.0; break;
        case CircuitInputKind::VnTotalCount:       overhead = 9.0; break;
        case CircuitInputKind::VnDirect5:          overhead = 4.0; break;
        case CircuitInputKind::MooreDirect9:       overhead = 6.0; break;
    }
    return std::max(1.0, overhead + static_cast<double>(c.estimated_cost));
}

Backend parse_cli_backend(const std::string& raw) {
    std::string s = raw;
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s == "auto")                           return Backend::Auto;
    if (s == "ref" || s == "scalar")           return Backend::CpuScalarRef;
    if (s == "neon" || s == "cpu-neon")        return Backend::CpuNeon;
    if (s == "sme2" || s == "cpu-sme2")        return Backend::CpuSme2;
    if (s == "metal" || s == "metal-auto")     return Backend::MetalAuto;
    if (s == "metal-1" || s == "metal-single") return Backend::MetalSingleStep;
    if (s == "metal-reg")                      return Backend::MetalRegWave;
    if (s == "metal-tg")                       return Backend::MetalTgWave;
    if (s == "hybrid")                         return Backend::HybridCpuGpu;
    if (s == "hashlife" || s == "hl")          return Backend::HashLife;
    return parse_backend(raw);
}

void print_usage() {
    std::cout <<
R"(sfca — Super-Fast Universal 2D Cellular Automata Engine (Apple M5 Pro)

Usage:
  sfca info
      Display Apple M5 Pro hardware specs & measured capabilities.

  sfca inspect <rule> [--verbose]
      Parse any Wolfram 2D rule, show classification, 512-bit hex, and
      synthesized ARM64 & Metal GPU circuit op counts.

  sfca run --rule <spec> --width W --height H --steps S [options]
      Options:
        --backend <name>     auto|neon|sme2|metal|metal-1|metal-reg|metal-tg|hybrid|hashlife|ref
        --boundary <mode>    toroidal|zero  (default: toroidal)
        --seed <N>           RNG seed       (default: 42)
        --density <D>        Initial fill density in [0,1] (default: 0.35)
        --k <K>              Number of states (default: from rule, or 2)
        --sparse             Enable sparse dead-tile skip on Metal GPU
        --threads <T>        CPU thread count (0 = auto)
        --temporal-k <TK>    Override temporal tiling depth K (0 = auto)
        --gpu-frac <F>       Override hybrid GPU share in (0,1) (0 = auto)
        --no-jit             Disable dynamic native CPU JIT compiler
        --rle <pattern>      Stamp Golly RLE at center instead of random fill
        --ascii              Print top-left 64x24 ASCII preview after run

  sfca bench [--quick|--full]
      Run comprehensive Roofline benchmark suite across GoL, HighLife, Seeds,
      vn-ot:942, vn-general, random 512-bit MooreGeneral, multi-state k=3,
      and HashLife (10^6 - 10^9 steps).
)";
}

int cmd_info() {
    std::cout << "================================================================\n";
    std::cout << "  sfca — Hardware & Roofline Capabilities\n";
    std::cout << "================================================================\n";
    std::cout << hardware_info_string() << "\n";
    std::cout << "Metal GPU: " << (metal_is_available() ? metal_device_info() : "Unavailable") << "\n\n";
    std::cout << "Measured Apple M5 Pro Roofline Profile:\n";
    std::cout << "  CPU Architecture : 18 cores (6 Super [128KB L1D/16MB L2] + 12 Perf [64KB L1D/8MB L2])\n";
    std::cout << "  CPU DRAM BW      : " << std::fixed << std::setprecision(1) << CPU_DRAM_BW_GBS
              << " GB/s  -> Binary 1-step ceiling: " << BINARY_CPU_DRAM_GCELL << " Gcells/s\n";
    std::cout << "  CPU NEON Peak    : " << CPU_NEON_TBITOPS << " T bit-ops/s (EOR3/BSL/BCAX across 18 cores)\n";
    std::cout << "  CPU SME2 Peak    : " << CPU_SME2_TBITOPS << " T bit-ops/s (3x 512-bit Streaming SVE units)\n";
    std::cout << "  GPU Architecture : 20-core Apple M5 Pro Metal GPU (32KB TG SRAM, 32-wide SIMD)\n";
    std::cout << "  GPU Private BW   : " << GPU_PRIV_BW_GBS
              << " GB/s  -> Binary 1-step ceiling: " << BINARY_GPU_DRAM_GCELL << " Gcells/s\n";
    std::cout << "  GPU Shared BW    : " << GPU_SHARED_BW_GBS << " GB/s (zero-copy unified memory)\n";
    std::cout << "  GPU Bitwise ALU  : " << GPU_ALU_TBITOPS << " T bit-ops/s (3,422 G u32-ops/s, 1,719 G shuffles/s)\n";
    std::cout << "  Multi-state (1B) : GPU 1-step ceiling " << BYTE_GPU_DRAM_GCELL
              << " Gcells/s | CPU " << BYTE_CPU_DRAM_GCELL << " Gcells/s\n";
    return 0;
}

int cmd_inspect(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: sfca inspect <rule> [--verbose]\n";
        return 1;
    }
    std::string spec;
    bool verbose = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--verbose" || a == "-v") verbose = true;
        else if (spec.empty()) spec = a;
    }
    if (spec.empty()) {
        std::cerr << "Missing rule specification.\n";
        return 1;
    }

    Rule rule = Rule::parse(spec);
    std::cout << "Rule Spec      : " << rule.spec << "\n";
    std::cout << "States (k)     : " << rule.num_states << "\n";
    std::cout << "Rule Class     : " << rule_class_name(rule.rule_class) << "\n";
    std::cout << "Canonical      : " << rule.canonical << "\n";
    std::cout << "Hash64         : 0x" << std::hex << std::setfill('0') << std::setw(16)
              << rule.hash64() << std::dec << "\n";

    if (rule.num_states == 2) {
        std::cout << "512-bit Table  : " << rule.table_hex() << "\n";
        std::cout << "Rule(all-0)    : " << int(rule.eval_binary(0))
                  << (rule.eval_binary(0) ? " (strobing B0 background)" : " (quiescent)") << "\n";

        SynthesizedCircuit arm = synthesize_rule(rule, TargetArch::ARM64);
        verify_circuit_512(rule, arm);
        SynthesizedCircuit gpu = synthesize_rule(rule, TargetArch::MetalGPU);
        verify_circuit_512(rule, gpu);

        std::cout << "\nSynthesized ARM64 Circuit (verified 512/512):\n";
        std::cout << "  Input Kind   : " << input_kind_name(arm.input_kind) << "\n";
        std::cout << "  Strategy     : " << arm.strategy_name << "\n";
        std::cout << "  Op Count     : " << arm.op_count << " (est. cost=" << arm.estimated_cost << ")\n";
        if (verbose) {
            std::cout << "  --- NEON Body ---\n" << arm.emit_c_neon_body() << "\n";
        }

        std::cout << "\nSynthesized Metal GPU Circuit (verified 512/512):\n";
        std::cout << "  Input Kind   : " << input_kind_name(gpu.input_kind) << "\n";
        std::cout << "  Strategy     : " << gpu.strategy_name << "\n";
        std::cout << "  Op Count     : " << gpu.op_count << " (est. cost=" << gpu.estimated_cost << ")\n";
        if (verbose) {
            std::cout << "  --- MSL Body (uint) ---\n" << gpu.emit_msl_body("uint") << "\n";
        }
    } else {
        std::cout << "Max Sum        : " << rule.max_weighted_sum << "\n";
        std::cout << "Weight Matrix  :\n";
        for (int r = 0; r < 3; ++r) {
            std::cout << "  [ " << rule.weights[r][0] << ", " << rule.weights[r][1]
                      << ", " << rule.weights[r][2] << " ]\n";
        }
        std::cout << "LUT (" << rule.multistate_lut.size() << " entries): ";
        for (size_t i = 0; i < std::min<size_t>(rule.multistate_lut.size(), 40); ++i) {
            std::cout << int(rule.multistate_lut[i]) << (i + 1 < rule.multistate_lut.size() ? " " : "");
        }
        if (rule.multistate_lut.size() > 40) std::cout << "...";
        std::cout << "\n";
    }
    return 0;
}

int cmd_run(int argc, char** argv) {
    std::string rule_spec = "224";
    uint32_t width = 1024;
    uint32_t height = 1024;
    uint64_t steps = 100;
    uint64_t seed = 42;
    double density = 0.35;
    uint32_t k_override = 0;
    std::string rle_pattern;
    bool show_ascii = false;
    EngineConfig cfg;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + flag);
            return argv[++i];
        };
        if (a == "--rule" || a == "-r")       rule_spec = need_val(a);
        else if (a == "--width" || a == "-w") width = static_cast<uint32_t>(std::stoul(need_val(a)));
        else if (a == "--height" || a == "-h")height = static_cast<uint32_t>(std::stoul(need_val(a)));
        else if (a == "--steps" || a == "-s") steps = std::stoull(need_val(a));
        else if (a == "--backend" || a == "-b") cfg.backend = parse_cli_backend(need_val(a));
        else if (a == "--boundary") {
            std::string b = need_val(a);
            for (char& ch : b) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (b == "toroidal" || b == "wrap") cfg.boundary = BoundaryMode::Toroidal;
            else if (b == "zero" || b == "dead") cfg.boundary = BoundaryMode::Zero;
            else throw std::invalid_argument("Unknown boundary mode: " + b);
        }
        else if (a == "--seed")       seed = std::stoull(need_val(a));
        else if (a == "--density")    density = std::stod(need_val(a));
        else if (a == "--k")          k_override = static_cast<uint32_t>(std::stoul(need_val(a)));
        else if (a == "--sparse")     cfg.enable_sparse_skip = true;
        else if (a == "--threads")    cfg.cpu_threads = std::stoi(need_val(a));
        else if (a == "--temporal-k") cfg.temporal_k = std::stoi(need_val(a));
        else if (a == "--gpu-frac")   cfg.hybrid_gpu_frac = std::stod(need_val(a));
        else if (a == "--no-jit")     cfg.enable_jit = false;
        else if (a == "--rle")        rle_pattern = need_val(a);
        else if (a == "--ascii")      show_ascii = true;
        else throw std::invalid_argument("Unknown option: " + a);
    }

    // If --k > 2 is specified and rule_spec is a bare integer, wrap as Wolfram totalistic tuple
    if (k_override > 2 && !rule_spec.empty() && rule_spec.front() != '{') {
        rule_spec = "{" + rule_spec + ", {" + std::to_string(k_override) + ", 1}, {1, 1}}";
    }

    Rule rule = Rule::parse(rule_spec);

    if (rule.num_states > 2) {
        ByteGrid grid(width, height, rule.num_states);
        grid.randomize(seed);
        RunStats st = run_multistate(rule, grid, steps, cfg);
        std::cout << "Rule       : " << rule.canonical << " (k=" << rule.num_states << ")\n";
        std::cout << "Backend    : " << backend_name(st.backend_used)
                  << (st.kernel_detail.empty() ? "" : " [" + st.kernel_detail + "]") << "\n";
        std::cout << "Grid       : " << width << "x" << height << " | Steps: " << steps
                  << " | Boundary: " << (cfg.boundary == BoundaryMode::Toroidal ? "Toroidal" : "Zero") << "\n";
        std::cout << "Elapsed    : " << std::fixed << std::setprecision(4) << (st.elapsed_sec * 1e3) << " ms\n";
        std::cout << "Throughput : " << std::fixed << std::setprecision(2) << st.gcells_per_sec << " Gcells/s\n";
        std::cout << "State Hash : 0x" << std::hex << std::setfill('0') << std::setw(16)
                  << grid.hash64() << std::dec << "\n";
        return 0;
    }

    BitGrid grid(width, height);
    if (!rle_pattern.empty()) {
        grid.stamp_rle(rle_pattern, static_cast<int32_t>(width / 2), static_cast<int32_t>(height / 2));
    } else {
        grid.randomize(seed, density);
    }
    uint64_t pop_init = grid.popcount();

    RunStats st = run_binary(rule, grid, steps, cfg);
    uint64_t pop_final = grid.popcount();

    std::cout << "Rule       : " << rule.canonical << "\n";
    std::cout << "Backend    : " << backend_name(st.backend_used)
              << (st.kernel_detail.empty() ? "" : " [" + st.kernel_detail + "]") << "\n";
    std::cout << "Grid       : " << width << "x" << height << " | Steps: " << steps
              << " | Boundary: " << (cfg.boundary == BoundaryMode::Toroidal ? "Toroidal" : "Zero") << "\n";
    std::cout << "Population : " << pop_init << " -> " << pop_final << "\n";
    std::cout << "Elapsed    : " << std::fixed << std::setprecision(4) << (st.elapsed_sec * 1e3) << " ms\n";
    std::cout << "Throughput : " << std::fixed << std::setprecision(2) << st.gcells_per_sec << " Gcells/s";
    if (st.gcells_per_sec >= 1000.0) {
        std::cout << " (" << std::setprecision(3) << (st.gcells_per_sec / 1000.0) << " Tcells/s)";
    }
    std::cout << "\n";
    std::cout << "State Hash : 0x" << std::hex << std::setfill('0') << std::setw(16)
              << grid.hash64() << std::dec << "\n";

    if (show_ascii) {
        std::cout << "\n" << grid.to_ascii(0, 0, std::min<uint32_t>(width, 64), std::min<uint32_t>(height, 24));
    }
    return 0;
}

struct BenchRow {
    std::string rule_name;
    std::string backend_str;
    uint32_t w;
    uint32_t h;
    uint64_t steps;
    double elapsed_ms;
    double gcells;
    double pct_dram;
    double pct_alu;
    std::string detail;
};

int cmd_bench(int argc, char** argv) {
    bool quick = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--quick" || a == "-q") quick = true;
        else if (a == "--full" || a == "-f") quick = false;
    }

    const int n_timed_runs = quick ? 1 : 3;

    std::cout << "========================================================================================================\n";
    std::cout << "  sfca — Apple M5 Pro Roofline Benchmark Suite (" << (quick ? "QUICK" : "FULL, median of 3") << ")\n";
    std::cout << "========================================================================================================\n";
    std::cout << hardware_info_string() << "\n\n";

    // Fixed reproducible random 512-bit MooreGeneral rule (bit 0 = 0 -> quiescent background)
    std::array<uint64_t, 8> rand_tbl = {
        0x3A91C4E78B2D5F06ULL, 0xD24F80A19C6E3175ULL,
        0x71E592C04B83AF1DULL, 0x9F02D6B4E817C53AULL,
        0x4C8A1F3962D0E7B2ULL, 0xB537E904A1C86D2FULL,
        0x68D40B27F9351E8CULL, 0xE17C3A5804B296D4ULL
    };

    // ------------------------------------------------------------------------
    // 0. Circuit Synthesizer Benchmark (25 Random 512-bit MooreGeneral rules)
    // ------------------------------------------------------------------------
    {
        constexpr int kNumRandRules = 25;
        uint32_t arm_min = ~0U, arm_max = 0, gpu_min = ~0U, gpu_max = 0;
        double arm_sum = 0.0, gpu_sum = 0.0;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kNumRandRules; ++i) {
            Rule r = Rule::from_table512(bench_random_table512(0xCAFEBABE0000ULL + static_cast<uint64_t>(i)));
            SynthesizedCircuit ca_arm = synthesize_rule(r, TargetArch::ARM64);
            verify_circuit_512(r, ca_arm);
            SynthesizedCircuit ca_gpu = synthesize_rule(r, TargetArch::MetalGPU);
            verify_circuit_512(r, ca_gpu);
            arm_min = std::min(arm_min, ca_arm.op_count);
            arm_max = std::max(arm_max, ca_arm.op_count);
            arm_sum += ca_arm.op_count;
            gpu_min = std::min(gpu_min, ca_gpu.op_count);
            gpu_max = std::max(gpu_max, ca_gpu.op_count);
            gpu_sum += ca_gpu.op_count;
        }
        double synth_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "--- Circuit Synthesizer (25 Random 512-bit MooreGeneral Rules, 512/512 Verified) ---\n";
        std::cout << std::fixed << std::setprecision(2)
                  << "  ARM64    ops: avg=" << (arm_sum / kNumRandRules)
                  << "  (min=" << arm_min << ", max=" << arm_max << ")\n"
                  << "  MetalGPU ops: avg=" << (gpu_sum / kNumRandRules)
                  << "  (min=" << gpu_min << ", max=" << gpu_max << ")\n"
                  << "  Synth time  : " << synth_ms << " ms total ("
                  << (synth_ms / (2.0 * kNumRandRules)) << " ms/circuit)\n\n";
    }

    // ------------------------------------------------------------------------
    // 1. Binary CA Roofline Benchmarks
    // ------------------------------------------------------------------------
    struct BinaryBenchSpec {
        std::string name;
        Rule rule;
        uint32_t w, h;
        uint64_t steps;
        std::vector<Backend> backends;
    };

    const uint32_t fast_dim   = quick ? 4096 : 8192;
    const uint64_t fast_steps = quick ? 64   : 256;
    const uint32_t gen_dim    = quick ? 2048 : 8192;
    const uint64_t gen_steps  = quick ? 32   : 128;

    const std::vector<Backend> fast_backends = {
        Backend::CpuNeon, Backend::MetalTgWave, Backend::MetalAuto, Backend::HybridCpuGpu
    };
    const std::vector<Backend> fast_with_sme2 = {
        Backend::CpuNeon, Backend::CpuSme2, Backend::MetalTgWave, Backend::MetalAuto, Backend::HybridCpuGpu
    };
    const std::vector<Backend> gpu_hyb_backends = {
        Backend::MetalTgWave, Backend::MetalAuto, Backend::HybridCpuGpu
    };
    const std::vector<Backend> rand512_backends = {
        Backend::CpuNeon, Backend::MetalSingleStep, Backend::MetalAuto, Backend::HybridCpuGpu
    };

    std::vector<BinaryBenchSpec> specs;
    if (!quick) {
        specs.push_back({"GoL (224) 16K",   Rule::parse("224"),           16384, 16384, 256, fast_with_sme2});
    }
    specs.push_back({"GoL (224) 8K",        Rule::parse("224"),           fast_dim, fast_dim, fast_steps, fast_backends});
    specs.push_back({"HighLife 8K",         Rule::parse("highlife"),      fast_dim, fast_dim, fast_steps, fast_backends});
    specs.push_back({"Seeds (B2/S) 8K",     Rule::parse("seeds"),         fast_dim, fast_dim, fast_steps, fast_backends});
    specs.push_back({"vn-ot:942 8K",        Rule::parse("vn-ot:942"),     fast_dim, fast_dim, fast_steps, fast_with_sme2});
    if (!quick) {
        specs.push_back({"vn-ot:942 16K",   Rule::parse("vn-ot:942"),     16384, 16384, 256, gpu_hyb_backends});
    }
    specs.push_back({"vn-general 8K",       Rule::parse("vn:0xA5C37E19"), fast_dim, fast_dim, fast_steps, fast_backends});
    specs.push_back({"Rand 512-bit 8K",     Rule::from_table512(rand_tbl),gen_dim,  gen_dim,  gen_steps,  rand512_backends});

    std::vector<BenchRow> all_rows;

    for (const auto& sp : specs) {
        SynthesizedCircuit c_arm = synthesize_rule(sp.rule, TargetArch::ARM64);
        SynthesizedCircuit c_gpu = synthesize_rule(sp.rule, TargetArch::MetalGPU);
        double arm_ops = estimate_total_bit_ops(c_arm);
        double gpu_ops = estimate_total_bit_ops(c_gpu);

        std::cout << "--- " << sp.name << " [" << rule_class_name(sp.rule.rule_class)
                  << " | ARM64 ops=" << c_arm.op_count << ", GPU ops=" << c_gpu.op_count
                  << " | " << sp.w << "x" << sp.h << " x " << sp.steps << " steps] ---\n";
        std::cout << std::left
                  << std::setw(18) << "Backend"
                  << std::right
                  << std::setw(11) << "Time(ms)"
                  << std::setw(12) << "Gcells/s"
                  << std::setw(11) << "Tcells/s"
                  << std::setw(13) << "%1-StepDRAM"
                  << std::setw(12) << "%ALU Peak"
                  << "  Detail\n";

        BitGrid base(sp.w, sp.h);
        base.randomize(12345, 0.35);

        for (Backend b : sp.backends) {
            bool is_gpu = (b == Backend::MetalSingleStep || b == Backend::MetalRegWave ||
                           b == Backend::MetalTgWave || b == Backend::MetalAuto ||
                           b == Backend::HybridCpuGpu);
            if (is_gpu && !metal_is_available()) continue;

            EngineConfig cfg;
            cfg.backend = b;
            cfg.boundary = BoundaryMode::Toroidal;
            cfg.enable_jit = true;

            // Warmup at actual grid dimensions until clocks are boosted (>=25ms, up to 4 iters)
            {
                auto wt0 = std::chrono::steady_clock::now();
                for (int w = 0; w < 4; ++w) {
                    BitGrid warm = base;
                    run_binary(sp.rule, warm, std::min<uint64_t>(sp.steps, 64), cfg);
                    double welapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - wt0).count();
                    if (welapsed >= 0.025) break;
                }
            }

            // Median of n_timed_runs steady-state iterations
            std::vector<RunStats> runs;
            runs.reserve(n_timed_runs);
            for (int r = 0; r < n_timed_runs; ++r) {
                BitGrid g = base;
                runs.push_back(run_binary(sp.rule, g, sp.steps, cfg));
            }
            std::sort(runs.begin(), runs.end(),
                      [](const RunStats& a, const RunStats& b) { return a.gcells_per_sec < b.gcells_per_sec; });
            const RunStats& st = runs[runs.size() / 2];

            double dram_ceil = (b == Backend::CpuNeon || b == Backend::CpuSme2)
                                   ? BINARY_CPU_DRAM_GCELL
                                   : BINARY_GPU_DRAM_GCELL;
            double alu_ceil_gcells = 1.0;
            if (b == Backend::CpuNeon)      alu_ceil_gcells = (CPU_NEON_TBITOPS * 1000.0) / arm_ops;
            else if (b == Backend::CpuSme2) alu_ceil_gcells = (CPU_SME2_TBITOPS * 1000.0) / arm_ops;
            else if (b == Backend::HybridCpuGpu)
                alu_ceil_gcells = (GPU_ALU_TBITOPS * 1000.0) / gpu_ops + (CPU_NEON_TBITOPS * 1000.0) / arm_ops;
            else                            alu_ceil_gcells = (GPU_ALU_TBITOPS * 1000.0) / gpu_ops;

            double pct_dram = 100.0 * st.gcells_per_sec / dram_ceil;
            double pct_alu  = 100.0 * st.gcells_per_sec / alu_ceil_gcells;

            std::cout << std::left << std::setw(18) << backend_name(b)
                      << std::right << std::fixed
                      << std::setw(11) << std::setprecision(2) << (st.elapsed_sec * 1e3)
                      << std::setw(12) << std::setprecision(1) << st.gcells_per_sec
                      << std::setw(11) << std::setprecision(3) << (st.gcells_per_sec / 1000.0)
                      << std::setw(12) << std::setprecision(1) << pct_dram << "%"
                      << std::setw(11) << std::setprecision(1) << pct_alu << "%"
                      << "  " << st.kernel_detail << "\n";

            all_rows.push_back({sp.name, backend_name(b), sp.w, sp.h, sp.steps,
                                st.elapsed_sec * 1e3, st.gcells_per_sec, pct_dram, pct_alu, st.kernel_detail});
        }
        std::cout << "\n";
    }

    // ------------------------------------------------------------------------
    // 2. Multi-State Benchmarks (k=3 unit, k=4 unit, k=3 weighted 3x3 Tor/Zero)
    // ------------------------------------------------------------------------
    {
        struct MsBenchSpec {
            std::string name;
            Rule rule;
            BoundaryMode boundary;
        };
        std::vector<MsBenchSpec> ms_specs = {
            {"Multi-State k=3 Unit Toroidal {1599,{3,1},{1,1}}",
             Rule::parse("{1599, {3, 1}, {1, 1}}"), BoundaryMode::Toroidal},
            {"Multi-State k=4 Unit Toroidal",
             Rule::parse("{123456789012345, {4, 1}, {1, 1}}"), BoundaryMode::Toroidal},
            {"Multi-State k=3 Weighted 3x3 Toroidal",
             Rule::parse("{9876543210, {3, {{1,1,1},{1,2,1},{1,1,1}}}}"), BoundaryMode::Toroidal},
            {"Multi-State k=3 Weighted 3x3 Zero",
             Rule::parse("{9876543210, {3, {{1,1,1},{1,2,1},{1,1,1}}}}"), BoundaryMode::Zero},
        };
        uint32_t mdim   = quick ? 2048 : 4096;
        uint64_t msteps = quick ? 16   : 32;

        for (const auto& ms : ms_specs) {
            std::cout << "--- " << ms.name << " [" << mdim << "x" << mdim
                      << " x " << msteps << " steps] ---\n";
            std::cout << std::left
                      << std::setw(18) << "Backend"
                      << std::right
                      << std::setw(11) << "Time(ms)"
                      << std::setw(12) << "Gcells/s"
                      << std::setw(13) << "%1-StepDRAM"
                      << "  Detail\n";

            ByteGrid base(mdim, mdim, ms.rule.num_states);
            base.randomize(777);

            // CPU NEON multi-state (median of n_timed_runs)
            {
                ByteGrid warm = base;
                multistate_run_cpu(ms.rule, warm, std::min<uint64_t>(msteps, 8), ms.boundary);
                std::vector<RunStats> runs;
                runs.reserve(n_timed_runs);
                for (int r = 0; r < n_timed_runs; ++r) {
                    ByteGrid g = base;
                    runs.push_back(multistate_run_cpu(ms.rule, g, msteps, ms.boundary));
                }
                std::sort(runs.begin(), runs.end(),
                          [](const RunStats& a, const RunStats& b) { return a.gcells_per_sec < b.gcells_per_sec; });
                const RunStats& st = runs[runs.size() / 2];
                double pct_dram = 100.0 * st.gcells_per_sec / BYTE_CPU_DRAM_GCELL;
                std::cout << std::left << std::setw(18) << "MultiState-CPU"
                          << std::right << std::fixed
                          << std::setw(11) << std::setprecision(2) << (st.elapsed_sec * 1e3)
                          << std::setw(12) << std::setprecision(2) << st.gcells_per_sec
                          << std::setw(12) << std::setprecision(1) << pct_dram << "%"
                          << "  " << st.kernel_detail << "\n";
            }

            // Metal GPU multi-state (median of n_timed_runs)
            if (metal_is_available()) {
                auto wt0 = std::chrono::steady_clock::now();
                for (int w = 0; w < 4; ++w) {
                    ByteGrid warm = base;
                    multistate_run_metal(ms.rule, warm, std::min<uint64_t>(msteps, 8), ms.boundary);
                    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - wt0).count() >= 0.025) break;
                }
                std::vector<RunStats> runs;
                runs.reserve(n_timed_runs);
                for (int r = 0; r < n_timed_runs; ++r) {
                    ByteGrid g = base;
                    runs.push_back(multistate_run_metal(ms.rule, g, msteps, ms.boundary));
                }
                std::sort(runs.begin(), runs.end(),
                          [](const RunStats& a, const RunStats& b) { return a.gcells_per_sec < b.gcells_per_sec; });
                const RunStats& st = runs[runs.size() / 2];
                double pct_dram = 100.0 * st.gcells_per_sec / BYTE_GPU_DRAM_GCELL;
                std::cout << std::left << std::setw(18) << "MultiState-Metal"
                          << std::right << std::fixed
                          << std::setw(11) << std::setprecision(2) << (st.elapsed_sec * 1e3)
                          << std::setw(12) << std::setprecision(2) << st.gcells_per_sec
                          << std::setw(12) << std::setprecision(1) << pct_dram << "%"
                          << "  " << st.kernel_detail << "\n";
            }
            std::cout << "\n";
        }
    }

    // ------------------------------------------------------------------------
    // 3. HashLife Exponential & Chaotic Benchmarks (median of n_timed_runs)
    // ------------------------------------------------------------------------
    {
        std::cout << "--- Universal 8x8-Leaf HashLife (Exponential & Chaotic, median of " << n_timed_runs << ") ---\n";
        std::cout << std::left
                  << std::setw(28) << "Pattern / Rule"
                  << std::right
                  << std::setw(14) << "Steps"
                  << std::setw(11) << "Time(ms)"
                  << std::setw(22) << "Population"
                  << std::setw(8)  << "Level"
                  << std::setw(10) << "Nodes"
                  << std::setw(12) << "CacheHits\n";

        auto bench_hl = [&](const std::string& label, const Rule& rule, const BitGrid& grid, uint64_t st) {
            // 1 warmup run (ensures JIT / allocator caches are warm)
            {
                HashLifeEngine hl(rule);
                hl.load_from_grid(grid);
                hl.advance(st);
            }
            struct HlSample {
                double ms;
                uint64_t pop;
                uint32_t level;
                size_t nodes;
                size_t hits;
            };
            std::vector<HlSample> samples;
            samples.reserve(n_timed_runs);
            for (int r = 0; r < n_timed_runs; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                HashLifeEngine hl(rule);
                hl.load_from_grid(grid);
                hl.advance(st);
                uint64_t pop = hl.population();
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                samples.push_back({ms, pop, hl.root_level(), hl.node_count(), hl.cache_hits()});
            }
            std::sort(samples.begin(), samples.end(),
                      [](const HlSample& a, const HlSample& b) { return a.ms < b.ms; });
            const auto& med = samples[samples.size() / 2];
            std::cout << std::left << std::setw(28) << label
                      << std::right
                      << std::setw(14) << st
                      << std::setw(11) << std::fixed << std::setprecision(2) << med.ms
                      << std::setw(22) << med.pop
                      << std::setw(8)  << med.level
                      << std::setw(10) << med.nodes
                      << std::setw(12) << med.hits << "\n";
        };

        Rule gol = Rule::parse("224");
        BitGrid gun(256, 256);
        gun.stamp_rle(GOSPER_GLIDER_GUN_RLE, 64, 64);

        std::vector<uint64_t> gun_steps = quick
            ? std::vector<uint64_t>{1000000ULL, 100000000ULL}
            : std::vector<uint64_t>{1000000ULL, 10000000ULL, 100000000ULL, 1000000000ULL};
        for (uint64_t st : gun_steps) {
            bench_hl("Gosper Glider Gun (GoL)", gol, gun, st);
        }

        Rule vn942 = Rule::parse("vn-ot:942");
        BitGrid seed1(64, 64);
        seed1.set(32, 32, 1);
        std::vector<uint64_t> vn_steps = quick
            ? std::vector<uint64_t>{1000000ULL}
            : std::vector<uint64_t>{1000000ULL, 10000000ULL, 100000000ULL};
        for (uint64_t st : vn_steps) {
            bench_hl("Single-Cell (vn-ot:942)", vn942, seed1, st);
        }

        // Chaotic R-pentomino (GoL, 1,103 gens -> stabilizes at pop=116)
        BitGrid rpent(64, 64);
        rpent.stamp_rle(RPENTOMINO_RLE, 30, 30);
        bench_hl("R-pentomino (GoL chaotic)", gol, rpent, 1103ULL);

        // Chaotic Rand512 (128x128 x 64 gens)
        Rule rand512 = Rule::from_table512(rand_tbl);
        BitGrid soup128(128, 128);
        soup128.randomize(424242, 0.35);
        bench_hl("Chaotic Rand512 (128x128)", rand512, soup128, 64ULL);

        std::cout << "\n";
    }

    // Peak summary
    if (!all_rows.empty()) {
        auto best = std::max_element(all_rows.begin(), all_rows.end(),
                                     [](const BenchRow& a, const BenchRow& b) { return a.gcells < b.gcells; });
        std::cout << "========================================================================================================\n";
        std::cout << "  PEAK RECORDED: " << best->rule_name << " on " << best->backend_str << " -> "
                  << std::fixed << std::setprecision(1) << best->gcells << " Gcells/s ("
                  << std::setprecision(3) << (best->gcells / 1000.0) << " Tcells/s, "
                  << std::setprecision(1) << best->pct_dram << "% of 1-step DRAM roofline)\n";
        std::cout << "========================================================================================================\n";
    }

    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            print_usage();
            return 0;
        }
        std::string cmd = argv[1];
        if (cmd == "--help" || cmd == "-h" || cmd == "help") {
            print_usage();
            return 0;
        }
        if (cmd == "info")    return cmd_info();
        if (cmd == "inspect") return cmd_inspect(argc, argv);
        if (cmd == "run")     return cmd_run(argc, argv);
        if (cmd == "bench")   return cmd_bench(argc, argv);

        std::cerr << "Unknown subcommand: " << cmd << "\n";
        print_usage();
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
