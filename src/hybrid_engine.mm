// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#include "ca/hybrid_engine.hpp"
#include "ca/cpu_engine.hpp"
#include "ca/metal_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <unordered_map>

namespace ca {

// Internal Metal hybrid helpers defined in src/metal_engine.mm (zero header ABI changes)
void* metal_hybrid_session_begin(const BitGrid& a, const BitGrid& b);
void metal_hybrid_session_end(void* sess_ptr);
void metal_warmup_strip_k(const Rule& rule, const BitGrid& src, uint32_t k, BoundaryMode boundary);
void* metal_launch_strip_k_session(void* sess_ptr, bool swap_ab,
                                   const Rule& rule, const BitGrid& src, BitGrid& dst,
                                   int32_t row_start, int32_t row_end, uint32_t k,
                                   BoundaryMode boundary);
double metal_wait_async_timed(void* handle);

namespace {
// Persistent pre-faulted scratch pool eliminates repeated OS mmap/page-fault tax (~1.3ms/8MB)
// across hybrid_run invocations (matching MetalContext's persistent Private buffer pool).
struct HybridScratchPool {
    std::mutex mutex;
    BitGrid scratch;

    void ensure(uint32_t W, uint32_t H) {
        if (scratch.width() != W || scratch.height() != H) {
            scratch.resize(W, H);
            scratch.clear();
        }
    }
};

HybridScratchPool& get_hybrid_pool() {
    static HybridScratchPool pool;
    return pool;
}

// Persistent closed-loop GPU/CPU throughput ratio cache (keyed by rule class + size bucket)
// so even single-chunk K_sync=256 runs land within <2% of zero-idle balance!
struct HybridCalCache {
    std::mutex mutex;
    std::unordered_map<uint64_t, double> frac_map;

    static uint64_t make_key(const Rule& rule, uint32_t H) {
        uint64_t size_bucket = (H >= 12000u) ? 2ULL : ((H >= 6000u) ? 1ULL : 0ULL);
        uint64_t k = (uint64_t(rule.rule_class) << 40) | size_bucket;
        if (rule.rule_class == RuleClass::MooreGeneral ||
            rule.rule_class == RuleClass::VnGeneral) {
            k |= (rule.hash64() & 0xFFFFFF00ULL);
        }
        return k;
    }

    double lookup(const Rule& rule, uint32_t H, double fallback) {
        std::lock_guard<std::mutex> lk(mutex);
        auto it = frac_map.find(make_key(rule, H));
        return (it != frac_map.end()) ? it->second : fallback;
    }

    void update(const Rule& rule, uint32_t H, double measured) {
        std::lock_guard<std::mutex> lk(mutex);
        uint64_t key = make_key(rule, H);
        auto it = frac_map.find(key);
        if (it == frac_map.end()) {
            frac_map.emplace(key, measured);
        } else {
            it->second = std::clamp(0.35 * it->second + 0.65 * measured, 0.40, 0.90);
        }
    }
};

HybridCalCache& get_cal_cache() {
    static HybridCalCache cache;
    return cache;
}

struct SessionGuard {
    void* ptr = nullptr;
    ~SessionGuard() {
        if (ptr) metal_hybrid_session_end(ptr);
    }
};

} // namespace

RunStats hybrid_run(const Rule& rule, BitGrid& grid, uint64_t steps,
                    BoundaryMode boundary, int cpu_threads,
                    int temporal_k, double gpu_frac) {
    RunStats stats{};
    stats.backend_used = Backend::HybridCpuGpu;
    stats.steps = steps;
    stats.width = grid.width();
    stats.height = grid.height();

    const uint32_t W = grid.width();
    const uint32_t H = grid.height();

    if (steps == 0 || W == 0 || H == 0) {
        stats.kernel_detail = "noop";
        return stats;
    }

    if (!metal_is_available()) {
        RunStats s = cpu_run_neon(rule, grid, steps, boundary, cpu_threads, temporal_k, true);
        s.backend_used = Backend::HybridCpuGpu;
        s.kernel_detail = "fallback_cpu(" + s.kernel_detail + ")";
        return s;
    }

    if (H < 2u) {
        RunStats s = metal_run(rule, grid, steps, Backend::MetalAuto, boundary, temporal_k, false);
        s.backend_used = Backend::HybridCpuGpu;
        s.kernel_detail = "fallback_gpu(" + s.kernel_detail + ")";
        return s;
    }

    // Determine temporal sync chunk size K_sync:
    //   - K_sync = 256 on 16K x 256+ fast rules -> 1 SINGLE host-GPU sync for all 256 steps!
    //   - K_sync = 128 on 8K x 128+             -> 1-2 syncs with tiny halo (<1.6% on 8K)!
    uint32_t K = 1u;
    if (W >= 64u && H >= 32u) {
        uint32_t default_k;
        if (rule.rule_class != RuleClass::MooreGeneral && W >= 2048u && H >= 8192u && steps >= 256u) {
            default_k = 256u;
        } else if (W >= 2048u && H >= 4096u && steps >= 128u) {
            default_k = 128u;
        } else if (W >= 512u && H >= 512u && steps >= 64u) {
            default_k = 64u;
        } else if (W >= 256u && H >= 256u && steps >= 32u) {
            default_k = 32u;
        } else {
            default_k = 16u;
        }
        uint32_t want_k = (temporal_k > 0) ? uint32_t(std::clamp(temporal_k, 1, 256)) : default_k;
        uint32_t max_h_k = std::max<uint32_t>(1u, H / 4u);
        K = uint32_t(std::min<uint64_t>(steps, std::min(want_k, max_h_k)));
    }

    const bool auto_cal = (gpu_frac <= 0.0 || gpu_frac >= 1.0);
    double init_frac = (rule.rule_class == RuleClass::MooreGeneral) ? 0.72
                     : (rule.rule_class == RuleClass::VnOuterTotalistic ||
                        rule.rule_class == RuleClass::VnTotalistic ||
                        rule.rule_class == RuleClass::VnGeneral) ? ((H >= 12000u) ? 0.77 : 0.79)
                                                                 : ((H >= 12000u) ? 0.73 : 0.74);
    double frac = auto_cal ? get_cal_cache().lookup(rule, H, init_frac) : gpu_frac;

    auto compute_gpu_rows = [&](double f) -> uint32_t {
        uint32_t sr = static_cast<uint32_t>(f * double(H) + 0.5);
        if (H >= 256u) {
            sr = (sr + 8u) & ~15u;
        }
        return std::clamp<uint32_t>(sr, 1u, H - 1u);
    };

    uint32_t gpu_rows = compute_gpu_rows(frac);

    auto& pool = get_hybrid_pool();
    std::lock_guard<std::mutex> pool_lk(pool.mutex);
    pool.ensure(W, H);
    BitGrid& scratch = pool.scratch;
    BitGrid* cur = &grid;
    BitGrid* nxt = &scratch;

    // Pre-compile BOTH Metal pipeline AND CPU NEON JIT before timing/calibration
    // so one-time compilation NEVER skews throughput or load-balance calibration!
    metal_warmup_strip_k(rule, grid, K, boundary);
    cpu_run_strip_k(rule, grid, scratch, 0u, 1u, 1u, boundary, cpu_threads, true);

    SessionGuard sess{metal_hybrid_session_begin(grid, scratch)};

    auto t_start = std::chrono::steady_clock::now();

    uint64_t done = 0;
    while (done < steps) {
        uint32_t chunk = static_cast<uint32_t>(std::min<uint64_t>(K, steps - done));
        bool swap_ab = (cur != &grid);
        uint32_t cpu_rows = H - gpu_rows;

        // For Toroidal multi-wave chunks, place CPU strictly in the interior [chunk, chunk + cpu_rows)
        // and GPU on the contiguous wrapped complement [chunk + cpu_rows, H + chunk) so NEITHER
        // CPU NOR GPU splits across the 0/H wrap seam!
        uint32_t cpu_start = gpu_rows;
        uint32_t cpu_end   = H;
        int32_t  gpu_start = 0;
        int32_t  gpu_end   = static_cast<int32_t>(gpu_rows);
        if (boundary == BoundaryMode::Toroidal && chunk > 32u && (cpu_rows + 2u * chunk <= H)) {
            cpu_start = chunk;
            cpu_end   = chunk + cpu_rows;
            gpu_start = static_cast<int32_t>(cpu_end);
            gpu_end   = static_cast<int32_t>(H + cpu_start);
        }

        auto tc0 = std::chrono::steady_clock::now();
        void* gpu_handle = metal_launch_strip_k_session(sess.ptr, swap_ab, rule, *cur, *nxt,
                                                        gpu_start, gpu_end, chunk, boundary);
        auto tc1 = std::chrono::steady_clock::now();

        // Delegate directly to cpu_run_strip_k, which internally sub-chunks k into L1D/L2-resident
        // compact shrinking-halo strip waves (95%+ of standalone CPU speed, zero full-grid scratch!).
        cpu_run_strip_k(rule, *cur, *nxt, cpu_start, cpu_end, chunk, boundary, cpu_threads, true);
        auto tc2 = std::chrono::steady_clock::now();

        double t_gpu_hw = metal_wait_async_timed(gpu_handle);
        auto tc3 = std::chrono::steady_clock::now();

        std::swap(cur, nxt);
        done += chunk;

        // Closed-loop hardware-timed load-balancing:
        // Uses exact Metal hardware timestamps so we know BOTH rates even when GPU finishes before CPU!
        if (auto_cal && chunk == K && K >= 16u && H >= 128u) {
            double t_cpu = std::chrono::duration<double>(tc2 - tc1).count();
            double t_gpu = (t_gpu_hw > 1e-7) ? t_gpu_hw : std::chrono::duration<double>(tc3 - tc0).count();
            if (t_cpu > 1e-6 && t_gpu > 1e-6) {
                double rate_gpu = double(gpu_rows) / t_gpu;
                double rate_cpu = double(cpu_rows) / t_cpu;
                double target = std::clamp(rate_gpu / (rate_gpu + rate_cpu), 0.40, 0.90);
                get_cal_cache().update(rule, H, target);
                frac = std::clamp(0.30 * frac + 0.70 * target, 0.40, 0.90);
                gpu_rows = compute_gpu_rows(frac);
            }
        }
    }

    if (cur != &grid) {
        grid.swap(scratch);
    }

    auto t_end = std::chrono::steady_clock::now();
    stats.elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();
    double total_cell_steps = double(W) * double(H) * double(steps);
    stats.gcells_per_sec = (stats.elapsed_sec > 0.0) ? (total_cell_steps / (stats.elapsed_sec * 1e9)) : 0.0;

    std::ostringstream det;
    det << "Hybrid(K=" << K
        << ",gpu=" << std::fixed << std::setprecision(1) << (100.0 * double(gpu_rows) / double(H)) << "%"
        << ",split=" << gpu_rows << "/" << H << ")";
    stats.kernel_detail = det.str();

    return stats;
}

} // namespace ca
