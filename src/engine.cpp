// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#include "ca/engine.hpp"
#include "ca/cpu_engine.hpp"
#include "ca/hashlife.hpp"
#include "ca/hybrid_engine.hpp"
#include "ca/metal_engine.hpp"
#include "ca/multistate.hpp"
#include "ca/synth.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

#ifdef __APPLE__
#include <sys/sysctl.h>
#include <sys/types.h>
#endif

namespace ca {

namespace {

std::string normalize_name(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        if (std::isspace(static_cast<unsigned char>(c)) || c == '-' || c == '_') continue;
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

#ifdef __APPLE__
std::string sysctl_str(const char* name) {
    size_t len = 0;
    if (sysctlbyname(name, nullptr, &len, nullptr, 0) != 0 || len == 0) return "";
    std::string buf(len, '\0');
    if (sysctlbyname(name, buf.data(), &len, nullptr, 0) != 0) return "";
    while (!buf.empty() && buf.back() == '\0') buf.pop_back();
    return buf;
}

uint64_t sysctl_u64(const char* name) {
    uint64_t val = 0;
    size_t len = sizeof(val);
    if (sysctlbyname(name, &val, &len, nullptr, 0) == 0) {
        if (len == 4) {
            uint32_t v32 = 0;
            size_t l32 = sizeof(v32);
            if (sysctlbyname(name, &v32, &l32, nullptr, 0) == 0) return v32;
        }
        return val;
    }
    uint32_t v32 = 0;
    size_t l32 = sizeof(v32);
    if (sysctlbyname(name, &v32, &l32, nullptr, 0) == 0) return v32;
    return 0;
}
#endif

bool is_heavy_moore_general(const Rule& rule) {
    if (rule.rule_class != RuleClass::MooreGeneral) return false;
    static std::mutex mu;
    static std::unordered_map<uint64_t, bool> cache;
    const uint64_t h = rule.hash64();
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = cache.find(h);
        if (it != cache.end()) return it->second;
    }
    bool heavy = synthesize_rule(rule, TargetArch::MetalGPU).op_count > 32;
    {
        std::lock_guard<std::mutex> lk(mu);
        cache.emplace(h, heavy);
    }
    return heavy;
}

} // namespace

const char* backend_name(Backend b) {
    switch (b) {
        case Backend::Auto:            return "auto";
        case Backend::CpuScalarRef:    return "ref";
        case Backend::CpuNeon:         return "neon";
        case Backend::CpuSme2:         return "sme2";
        case Backend::MetalSingleStep: return "metal-1";
        case Backend::MetalRegWave:    return "metal-reg";
        case Backend::MetalTgWave:     return "metal-tg";
        case Backend::MetalAuto:       return "metal";
        case Backend::HybridCpuGpu:    return "hybrid";
        case Backend::HashLife:        return "hashlife";
    }
    return "unknown";
}

Backend parse_backend(const std::string& name) {
    std::string k = normalize_name(name);
    if (k.empty() || k == "auto") return Backend::Auto;
    if (k == "ref" || k == "scalar" || k == "cpuref" || k == "cpuscalarref" || k == "reference")
        return Backend::CpuScalarRef;
    if (k == "neon" || k == "cpu" || k == "cpuneon")
        return Backend::CpuNeon;
    if (k == "sme2" || k == "sme" || k == "cpusme2" || k == "cpusme")
        return Backend::CpuSme2;
    if (k == "metal1" || k == "metalsingle" || k == "metalsinglestep" || k == "single")
        return Backend::MetalSingleStep;
    if (k == "metalreg" || k == "metalregwave" || k == "regwave" || k == "reg")
        return Backend::MetalRegWave;
    if (k == "metaltg" || k == "metaltgwave" || k == "tgwave" || k == "tg")
        return Backend::MetalTgWave;
    if (k == "metal" || k == "gpu" || k == "metalauto")
        return Backend::MetalAuto;
    if (k == "hybrid" || k == "hybridcpugpu" || k == "cpugpu")
        return Backend::HybridCpuGpu;
    if (k == "hashlife" || k == "hl")
        return Backend::HashLife;
    throw std::invalid_argument("Unknown backend name: " + name);
}

std::string hardware_info_string() {
    std::ostringstream oss;
#ifdef __APPLE__
    std::string cpu_brand = sysctl_str("machdep.cpu.brand_string");
    uint64_t ncpu = sysctl_u64("hw.ncpu");
    uint64_t p0_cores = sysctl_u64("hw.perflevel0.physicalcpu");
    uint64_t p1_cores = sysctl_u64("hw.perflevel1.physicalcpu");
    std::string p0_name = sysctl_str("hw.perflevel0.name");
    std::string p1_name = sysctl_str("hw.perflevel1.name");
    uint64_t mem_bytes = sysctl_u64("hw.memsize");
    uint64_t has_sha3 = sysctl_u64("hw.optional.arm.FEAT_SHA3");
    uint64_t has_sme2 = sysctl_u64("hw.optional.arm.FEAT_SME2");
    uint64_t l1d_p0 = sysctl_u64("hw.perflevel0.l1dcachesize");
    uint64_t l2_p0 = sysctl_u64("hw.perflevel0.l2cachesize");
    uint64_t l1d_p1 = sysctl_u64("hw.perflevel1.l1dcachesize");
    uint64_t l2_p1 = sysctl_u64("hw.perflevel1.l2cachesize");

    oss << "CPU: " << (cpu_brand.empty() ? "Apple Silicon" : cpu_brand)
        << " (" << ncpu << " cores";
    if (p0_cores > 0 && p1_cores > 0) {
        oss << ": " << p0_cores << " " << (p0_name.empty() ? "P0" : p0_name)
            << " + " << p1_cores << " " << (p1_name.empty() ? "P1" : p1_name);
    }
    oss << ")\n";
    if (l1d_p0 > 0) {
        oss << "CPU Caches: "
            << (p0_name.empty() ? "Cluster0" : p0_name)
            << " L1D=" << (l1d_p0 / 1024) << "KB L2=" << (l2_p0 / (1024 * 1024)) << "MB";
        if (l1d_p1 > 0) {
            oss << " | " << (p1_name.empty() ? "Cluster1" : p1_name)
                << " L1D=" << (l1d_p1 / 1024) << "KB L2=" << (l2_p1 / (1024 * 1024)) << "MB";
        }
        oss << "\n";
    }
    oss << "ISA Features: ARM64 NEON"
        << (has_sha3 ? " + SHA3(EOR3/BCAX/BSL)" : "")
        << (has_sme2 ? " + SME2(512-bit Streaming SVE)" : "") << "\n";
    oss << "Unified Memory: " << std::fixed << std::setprecision(1)
        << (static_cast<double>(mem_bytes) / (1024.0 * 1024.0 * 1024.0)) << " GB\n";
#else
    oss << "CPU: Unknown non-Apple host\n";
#endif
    if (metal_is_available()) {
        oss << "GPU: " << metal_device_info() << "\n";
    } else {
        oss << "GPU: Metal unavailable\n";
    }
    return oss.str();
}

RunStats run_binary(const Rule& rule, BitGrid& grid, uint64_t steps, const EngineConfig& cfg) {
    if (rule.num_states != 2) {
        throw std::invalid_argument("run_binary requires a 2-state binary rule; use run_multistate for k > 2");
    }

    if (steps == 0 || grid.width() == 0 || grid.height() == 0) {
        RunStats st;
        st.backend_used = cfg.backend;
        st.kernel_detail = "noop";
        st.steps = steps;
        st.width = grid.width();
        st.height = grid.height();
        return st;
    }

    Backend chosen = cfg.backend;
    if (chosen == Backend::Auto) {
        const uint64_t cells = static_cast<uint64_t>(grid.width()) * static_cast<uint64_t>(grid.height());
        const uint64_t cell_steps = cells * steps;
        const bool is_trivial = (rule.rule_class == RuleClass::Constant0 ||
                                 rule.rule_class == RuleClass::Constant1 ||
                                 rule.rule_class == RuleClass::Identity);

        if (!metal_is_available()) {
            chosen = Backend::CpuNeon;
        } else if (cells < 65536ULL || cell_steps < 1000000ULL) {
            // Small grids / low work: 18-core CPU NEON avoids Metal command-buffer launch latency
            chosen = Backend::CpuNeon;
        } else if (cfg.hybrid_gpu_frac > 0.0 && cells >= (4096ULL * 4096ULL) && steps >= 64ULL) {
            chosen = Backend::HybridCpuGpu;
        } else if (rule.rule_class == RuleClass::MooreGeneral &&
                   cells >= (8192ULL * 8192ULL) && steps >= 64ULL &&
                   is_heavy_moore_general(rule)) {
            // Heavy 512-bit MooreGeneral on >= 8K: Hybrid beats GPU-only by +17-35%
            chosen = Backend::HybridCpuGpu;
        } else if (!is_trivial && cells >= (8192ULL * 8192ULL) && steps >= 128ULL) {
            // Fast Moore & VN rules on >= 8K x >= 128: Hybrid beats Metal-only by +14-25%
            chosen = Backend::HybridCpuGpu;
        } else {
            // Medium grids / low step counts: MetalAuto wins without host-GPU split overhead
            chosen = Backend::MetalAuto;
        }
    }

    switch (chosen) {
        case Backend::CpuScalarRef:
            return cpu_run_reference(rule, grid, steps, cfg.boundary);
        case Backend::CpuNeon:
            return cpu_run_neon(rule, grid, steps, cfg.boundary, cfg.cpu_threads, cfg.temporal_k, cfg.enable_jit);
        case Backend::CpuSme2:
            return cpu_run_sme2(rule, grid, steps, cfg.boundary, cfg.cpu_threads, cfg.temporal_k, cfg.enable_jit);
        case Backend::MetalSingleStep:
        case Backend::MetalRegWave:
        case Backend::MetalTgWave:
        case Backend::MetalAuto:
            return metal_run(rule, grid, steps, chosen, cfg.boundary, cfg.temporal_k, cfg.enable_sparse_skip);
        case Backend::HybridCpuGpu:
            return hybrid_run(rule, grid, steps, cfg.boundary, cfg.cpu_threads, cfg.temporal_k, cfg.hybrid_gpu_frac);
        case Backend::HashLife:
            return hashlife_run(rule, grid, steps);
        case Backend::Auto:
            return cpu_run_neon(rule, grid, steps, cfg.boundary, cfg.cpu_threads, cfg.temporal_k, cfg.enable_jit);
    }
    throw std::invalid_argument("Unsupported backend");
}

RunStats run_multistate(const Rule& rule, ByteGrid& grid, uint64_t steps, const EngineConfig& cfg) {
    if (steps == 0 || grid.width() == 0 || grid.height() == 0) {
        RunStats st;
        st.backend_used = cfg.backend;
        st.kernel_detail = "noop";
        st.steps = steps;
        st.width = grid.width();
        st.height = grid.height();
        return st;
    }

    Backend chosen = cfg.backend;
    if (chosen == Backend::Auto) {
        const uint64_t cells = static_cast<uint64_t>(grid.width()) * static_cast<uint64_t>(grid.height());
        if (metal_is_available() && cells >= 65536ULL) {
            chosen = Backend::MetalAuto;
        } else {
            chosen = Backend::CpuNeon;
        }
    }

    if (chosen == Backend::CpuScalarRef) {
        auto t0 = std::chrono::steady_clock::now();
        ByteGrid tmp(grid.width(), grid.height(), grid.num_states());
        for (uint64_t s = 0; s < steps; ++s) {
            multistate_step_reference(rule, grid, tmp, cfg.boundary);
            grid.swap(tmp);
        }
        auto t1 = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(t1 - t0).count();
        RunStats st;
        st.backend_used = Backend::CpuScalarRef;
        st.kernel_detail = "multistate_scalar_ref";
        st.steps = steps;
        st.width = grid.width();
        st.height = grid.height();
        st.elapsed_sec = elapsed;
        st.gcells_per_sec = (elapsed > 0.0)
            ? (static_cast<double>(grid.width()) * static_cast<double>(grid.height()) * static_cast<double>(steps) / (elapsed * 1e9))
            : 0.0;
        return st;
    }

    if (chosen == Backend::MetalAuto || chosen == Backend::MetalSingleStep ||
        chosen == Backend::MetalRegWave || chosen == Backend::MetalTgWave ||
        chosen == Backend::HybridCpuGpu) {
        return multistate_run_metal(rule, grid, steps, cfg.boundary);
    }

    return multistate_run_cpu(rule, grid, steps, cfg.boundary, cfg.cpu_threads);
}

bool is_heavy_moore_general(const Rule& rule) {
    if (rule.rule_class != RuleClass::MooreGeneral) return false;
    static std::mutex mu;
    static std::unordered_map<uint64_t, bool> cache;
    const uint64_t h = rule.hash64();
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = cache.find(h);
        if (it != cache.end()) return it->second;
    }
    bool heavy = synthesize_rule(rule, TargetArch::MetalGPU).op_count > 32;
    {
        std::lock_guard<std::mutex> lk(mu);
        cache.emplace(h, heavy);
    }
    return heavy;
}

} // namespace ca
