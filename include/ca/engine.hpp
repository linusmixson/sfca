// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#pragma once

#include "ca/grid.hpp"
#include "ca/rule.hpp"

#include <cstdint>
#include <string>

namespace ca {

enum class Backend {
    Auto,
    CpuScalarRef,     // Bit-exact scalar reference (for testing)
    CpuNeon,          // 18-core NEON (EOR3/BSL/BCAX) + temporal wavefront + JIT
    CpuSme2,          // SME2 512-bit Streaming SVE + temporal wavefront + JIT
    MetalSingleStep,  // Apple M5 Pro GPU 1-step bit-parallel (DRAM-roofline)
    MetalRegWave,     // Apple M5 Pro GPU SIMDgroup register-wavefront temporal tiling
    MetalTgWave,      // Apple M5 Pro GPU Threadgroup seam-shared deep temporal tiling (512x256)
    MetalAuto,        // Auto-select best Metal GPU strategy for (rule, grid, steps)
    HybridCpuGpu,     // Simultaneous 18-core CPU + 20-core GPU on unified memory
    HashLife          // Universal 8x8-leaf bit-parallel HashLife (exponential speedup on structured/sparse)
};

const char* backend_name(Backend b);
Backend parse_backend(const std::string& name);

struct RunStats {
    Backend backend_used = Backend::Auto;
    std::string kernel_detail;
    uint64_t steps = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    double elapsed_sec = 0.0;
    double gcells_per_sec = 0.0;
};

struct EngineConfig {
    Backend backend = Backend::Auto;
    BoundaryMode boundary = BoundaryMode::Toroidal;
    int cpu_threads = 0;       // 0 = auto (all 18 cores)
    int temporal_k = 0;        // 0 = auto-tuned temporal tile depth
    double hybrid_gpu_frac = 0.0; // 0.0 = auto-calibrated GPU share
    bool enable_jit = true;
    bool enable_sparse_skip = false;
};

// High-level unified binary CA execution
RunStats run_binary(const Rule& rule, BitGrid& grid, uint64_t steps, const EngineConfig& cfg = {});

// High-level unified multi-state (k > 2) CA execution
RunStats run_multistate(const Rule& rule, ByteGrid& grid, uint64_t steps, const EngineConfig& cfg = {});

// Hardware info summary
std::string hardware_info_string();

} // namespace ca
