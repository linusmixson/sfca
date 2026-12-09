// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#include "ca/cpu_engine.hpp"
#include "ca/synth.hpp"

#include <arm_neon.h>
#include <arm_sme.h>
#include <pthread.h>
#include <pthread/qos.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace ca {

namespace {

using Clock = std::chrono::steady_clock;

inline double elapsed_seconds(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

inline uint64_t make_tail_mask(uint32_t width) {
    uint32_t rem = width & 63u;
    return rem == 0u ? ~0ULL : ((1ULL << rem) - 1ULL);
}

// ============================================================================
// 1. Persistent Heterogeneous Work-Stealing Thread Pool + Per-Worker L1D Scratch
// ============================================================================

struct alignas(64) WorkerScratch {
    uint64_t* mem = nullptr;
    size_t cap_u64 = 0;

    ~WorkerScratch() {
        if (mem) std::free(mem);
    }

    void ensure(size_t needed_u64) {
        if (needed_u64 <= cap_u64) return;
        size_t alloc_u64 = std::max(needed_u64, size_t(16384)); // >= 128 KB
        size_t bytes = ((alloc_u64 * sizeof(uint64_t) + 63) / 64) * 64;
        if (mem) std::free(mem);
        mem = nullptr;
        if (posix_memalign(reinterpret_cast<void**>(&mem), 64, bytes) != 0) {
            throw std::bad_alloc();
        }
        std::memset(mem, 0, bytes);
        cap_u64 = bytes / sizeof(uint64_t);
    }
};

class PersistentThreadPool {
public:
    static PersistentThreadPool& instance() {
        static PersistentThreadPool pool;
        return pool;
    }

    int hw_threads() const { return max_threads_; }

    WorkerScratch& scratch(int worker_id) {
        return scratches_[worker_id];
    }

    // Executes fn(worker_id, task_idx) for task_idx in [0, num_tasks)
    // using dynamic atomic work-stealing across `nthreads` workers (main thread = 0).
    template <typename Fn>
    void parallel_for(uint32_t num_tasks, int requested_threads, Fn&& fn) {
        if (num_tasks == 0) return;
        thread_local bool main_qos_set = false;
        if (!main_qos_set) {
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
            main_qos_set = true;
        }
        int nthreads = requested_threads > 0 ? std::min(requested_threads, max_threads_) : max_threads_;
        nthreads = std::max(1, std::min<int>(nthreads, static_cast<int>(num_tasks)));

        if (nthreads == 1) {
            for (uint32_t i = 0; i < num_tasks; ++i) {
                fn(0, i);
            }
            return;
        }

        std::unique_lock<std::mutex> dispatch_lock(dispatch_mtx_, std::try_to_lock);
        if (!dispatch_lock.owns_lock()) {
            for (uint32_t i = 0; i < num_tasks; ++i) {
                fn(0, i);
            }
            return;
        }

        using FnRef = std::remove_reference_t<Fn>;
        auto thunk = [](void* ctx, int tid, uint32_t idx) {
            (*static_cast<FnRef*>(ctx))(tid, idx);
        };

        {
            // Fast lock-free publish when zero workers are parked; take mtx_ only if any worker is sleeping on cv_work_.
            bool need_wake = (parked_workers_.load(std::memory_order_acquire) > 0);
            if (need_wake) {
                std::lock_guard<std::mutex> lk(mtx_);
                current_thunk_ = thunk;
                current_ctx_ = static_cast<void*>(&fn);
                total_tasks_.store(num_tasks, std::memory_order_relaxed);
                next_task_.store(0, std::memory_order_relaxed);
                active_threads_.store(nthreads, std::memory_order_relaxed);
                done_workers_.store(0, std::memory_order_relaxed);
                main_waiting_.store(false, std::memory_order_relaxed);
                generation_.fetch_add(1, std::memory_order_release);
                cv_work_.notify_all();
            } else {
                current_thunk_ = thunk;
                current_ctx_ = static_cast<void*>(&fn);
                total_tasks_.store(num_tasks, std::memory_order_relaxed);
                next_task_.store(0, std::memory_order_relaxed);
                active_threads_.store(nthreads, std::memory_order_relaxed);
                done_workers_.store(0, std::memory_order_relaxed);
                main_waiting_.store(false, std::memory_order_relaxed);
                generation_.fetch_add(1, std::memory_order_seq_cst);
                // Re-check in case a worker parked right as we bumped generation_
                if (parked_workers_.load(std::memory_order_seq_cst) > 0) {
                    std::lock_guard<std::mutex> lk(mtx_);
                    cv_work_.notify_all();
                }
            }
        }

        run_worker_loop(0);

        const int expected_workers = nthreads - 1;
        // Spin using ARM64 cntvct_el0 (24 MHz wall clock -> 48,000 ticks = 2.0 ms) for <100ns barrier!
        if (done_workers_.load(std::memory_order_acquire) < expected_workers) {
            const uint64_t t_end = read_cntvct() + 48000ULL;
            while (done_workers_.load(std::memory_order_acquire) < expected_workers) {
                for (int k = 0; k < 64; ++k) {
                    if (done_workers_.load(std::memory_order_acquire) >= expected_workers) break;
                    __asm__ __volatile__("yield");
                }
                if (read_cntvct() >= t_end) break;
            }
        }
        if (done_workers_.load(std::memory_order_acquire) < expected_workers) {
            std::unique_lock<std::mutex> lk(mtx_);
            main_waiting_.store(true, std::memory_order_seq_cst);
            cv_done_.wait(lk, [&]() {
                return done_workers_.load(std::memory_order_seq_cst) >= expected_workers;
            });
            main_waiting_.store(false, std::memory_order_relaxed);
        }
        current_thunk_ = nullptr;
        current_ctx_ = nullptr;
    }

private:
    static inline uint64_t read_cntvct() {
        uint64_t v;
        __asm__ __volatile__("mrs %0, cntvct_el0" : "=r"(v));
        return v;
    }

    PersistentThreadPool() {
        unsigned hc = std::thread::hardware_concurrency();
        max_threads_ = hc > 0 ? static_cast<int>(hc) : 8;
        scratches_.resize(max_threads_);
        workers_.reserve(max_threads_ > 1 ? max_threads_ - 1 : 0);
        for (int tid = 1; tid < max_threads_; ++tid) {
            workers_.emplace_back([this, tid]() { worker_main(tid); });
        }
    }

    ~PersistentThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            shutdown_.store(true, std::memory_order_release);
            generation_.fetch_add(1, std::memory_order_release);
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    void run_worker_loop(int tid) {
        const uint32_t n = total_tasks_.load(std::memory_order_relaxed);
        auto thunk = current_thunk_;
        void* ctx = current_ctx_;
        while (true) {
            uint32_t idx = next_task_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n) break;
            thunk(ctx, tid, idx);
        }
    }

    void worker_main(int tid) {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        uint64_t seen_gen = 0;
        while (true) {
            // Spin for 2.0 ms (48,000 cntvct_el0 ticks @ 24 MHz) so consecutive K-step wavefront
            // passes wake all 18 threads in <100ns with ZERO mutex/condvar syscalls,
            // then park cleanly on cv_work_ with 0% CPU when idle!
            bool ready = false;
            const uint64_t t_end = read_cntvct() + 48000ULL;
            while (true) {
                for (int k = 0; k < 64; ++k) {
                    uint64_t g = generation_.load(std::memory_order_acquire);
                    if (g != seen_gen) {
                        if (shutdown_.load(std::memory_order_acquire)) return;
                        if (tid < active_threads_.load(std::memory_order_relaxed)) {
                            seen_gen = g;
                            ready = true;
                            break;
                        }
                        // Ignore generations where this worker wasn't selected
                        seen_gen = g;
                    }
                    __asm__ __volatile__("yield");
                }
                if (ready) break;
                if (shutdown_.load(std::memory_order_acquire)) return;
                if (read_cntvct() >= t_end) break;
            }
            if (!ready) {
                std::unique_lock<std::mutex> lk(mtx_);
                parked_workers_.fetch_add(1, std::memory_order_seq_cst);
                cv_work_.wait(lk, [&]() {
                    if (shutdown_.load(std::memory_order_acquire)) return true;
                    uint64_t g = generation_.load(std::memory_order_seq_cst);
                    if (g != seen_gen) {
                        if (tid < active_threads_.load(std::memory_order_relaxed)) return true;
                        seen_gen = g;
                    }
                    return false;
                });
                parked_workers_.fetch_sub(1, std::memory_order_acq_rel);
                if (shutdown_.load(std::memory_order_acquire)) return;
                seen_gen = generation_.load(std::memory_order_acquire);
            }

            run_worker_loop(tid);

            int finished = done_workers_.fetch_add(1, std::memory_order_seq_cst) + 1;
            if (finished >= active_threads_.load(std::memory_order_relaxed) - 1 &&
                main_waiting_.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(mtx_);
                cv_done_.notify_one();
            }
        }
    }

    int max_threads_ = 1;
    std::vector<std::thread> workers_;
    std::vector<WorkerScratch> scratches_;

    std::mutex dispatch_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;

    alignas(64) std::atomic<uint64_t> generation_{0};
    std::atomic<int> active_threads_{0};
    std::atomic<bool> shutdown_{false};
    std::atomic<int> parked_workers_{0};
    std::atomic<bool> main_waiting_{false};

    void (*current_thunk_)(void*, int, uint32_t) = nullptr;
    void* current_ctx_ = nullptr;
    std::atomic<uint32_t> total_tasks_{0};
    alignas(64) std::atomic<uint32_t> next_task_{0};
    alignas(64) std::atomic<int> done_workers_{0};
};

// ============================================================================
// 2. Dynamic Native ARM64 Dual-Issue (NEON + Scalar) & SME2 JIT Compiler (v5)
// ============================================================================

using StepTileNeonFn = void (*)(const uint64_t* src, uint64_t* dst,
                                int stride_u64, int active_w,
                                int y_start, int y_end);

// Blocked time-skewed wavefront band runner:
// Given `B` input rows loaded into `work0[2..B+1]` (representing global rows [r_feed .. r_feed + B - 1]),
// advances through `K` time levels using `seam[K][2]` and ping-pong `work0/work1[B+2]`.
// Returns pointer to final buffer (`work0` if K is even, `work1` if K is odd) whose `[2..B+1]`
// holds time-K global rows `[r_feed - K .. r_feed - K + B - 1]`.
using RunBandNeonKFn = uint64_t* (*)(uint64_t* work0, uint64_t* work1, uint64_t* seam,
                                     int stride_u64, int active_w,
                                     int B, int K,
                                     int64_t r_feed, int64_t H_zero, // H_zero > 0 enables Zero-boundary vertical clamping
                                     int clamp_left_words,
                                     int clamp_right_word, uint64_t clamp_right_mask);

using StepTileSme2Fn = void (*)(const uint64_t* src, uint64_t* dst,
                                int stride_u64, int num_z,
                                int y_start, int y_end);

using RunBandSme2KFn = uint64_t* (*)(uint64_t* work0, uint64_t* work1, uint64_t* seam,
                                     int stride_u64, int num_z,
                                     int B, int K,
                                     int64_t r_feed, int64_t H_zero,
                                     int clamp_left_words,
                                     int clamp_right_word, uint64_t clamp_right_mask);

struct CompiledCpuKernels {
    void* dl_handle = nullptr;
    RowStepU64Fn step_word_u64 = nullptr;
    StepTileNeonFn step_tile_neon = nullptr;
    RunBandNeonKFn run_band_neon_k = nullptr;
    StepTileSme2Fn step_tile_sme2 = nullptr;
    RunBandSme2KFn run_band_sme2_k = nullptr;
    uint32_t op_count = 0;
    uint32_t dual_unit_w = 2;
    CircuitInputKind input_kind = CircuitInputKind::MooreDirect9;
    bool valid = false;
    std::string detail;
};

static uint32_t choose_dual_unit_w(const SynthesizedCircuit& c) {
    switch (c.input_kind) {
        case CircuitInputKind::OuterTotalisticCSA:
        case CircuitInputKind::TotalisticCSA:
            return 5u; // 2xNEON (4 u64) + 1xScalar (1 u64) = 320 cells/iter!
        case CircuitInputKind::VnOuterCount:
        case CircuitInputKind::VnTotalCount:
            return 6u; // 2xNEON (4 u64) + 2xScalar (2 u64) = 384 cells/iter!
        case CircuitInputKind::VnDirect5:
            return (c.op_count <= 14u) ? 6u : 5u;
        case CircuitInputKind::MooreDirect9:
            return (c.op_count <= 20u) ? 5u : 2u;
        case CircuitInputKind::Constant:
            return 2u;
    }
    return 2u;
}

static std::string param_name_or(const SynthesizedCircuit& c, size_t idx, const char* fallback) {
    if (idx < c.input_names.size() && !c.input_names[idx].empty()) {
        return c.input_names[idx];
    }
    return fallback;
}

static std::string build_param_list(const SynthesizedCircuit& c, const char* type_name,
                                    const std::vector<const char*>& defaults,
                                    bool prepend_pg = false) {
    std::ostringstream oss;
    bool first = true;
    if (prepend_pg) {
        oss << "svbool_t pg";
        first = false;
    }
    for (size_t i = 0; i < defaults.size(); ++i) {
        if (!first) oss << ", ";
        first = false;
        oss << type_name << " " << param_name_or(c, i, defaults[i]);
    }
    if (first) {
        oss << "void";
    }
    return oss.str();
}

static std::vector<const char*> canonical_inputs_for_kind(CircuitInputKind kind) {
    switch (kind) {
        case CircuitInputKind::Constant:           return {};
        case CircuitInputKind::OuterTotalisticCSA: return {"ca1", "t1", "ca0", "b0", "c"};
        case CircuitInputKind::TotalisticCSA:      return {"ca1", "t1", "ca0", "b0"};
        case CircuitInputKind::VnOuterCount:       return {"b2", "b1", "b0", "c"};
        case CircuitInputKind::VnTotalCount:       return {"b2", "b1", "b0"};
        case CircuitInputKind::VnDirect5:          return {"n", "w", "c", "e", "s"};
        case CircuitInputKind::MooreDirect9:       return {"nw", "n", "ne", "w", "c", "e", "sw", "s", "se"};
    }
    return {};
}

static std::string generate_jit_c_source(const Rule& rule, const SynthesizedCircuit& circuit) {
    const auto kind = circuit.input_kind;
    const auto defaults = canonical_inputs_for_kind(kind);
    const uint32_t dual_w = choose_dual_unit_w(circuit);
    const bool sme2_use_2wide = (kind == CircuitInputKind::VnOuterCount ||
                                 kind == CircuitInputKind::VnTotalCount ||
                                 (kind == CircuitInputKind::VnDirect5 && circuit.op_count <= 12u));
    const bool is_gol_fast = (kind == CircuitInputKind::OuterTotalisticCSA &&
                              rule.rule_class == RuleClass::MooreOuterTotalistic &&
                              rule.code == 224u);
    const bool is_seeds_fast = (kind == CircuitInputKind::OuterTotalisticCSA &&
                                rule.rule_class == RuleClass::MooreOuterTotalistic &&
                                rule.code == 16u);
    const bool is_vn942_fast = (kind == CircuitInputKind::VnOuterCount &&
                                rule.rule_class == RuleClass::VnOuterTotalistic &&
                                rule.code == 942u);

    std::ostringstream os;
    os << "#include <arm_neon.h>\n";
    os << "#include <arm_sme.h>\n";
    os << "#include <stddef.h>\n";
    os << "#include <stdint.h>\n";
    os << "#include <string.h>\n\n";

    os << "static inline uint64_t sfca_bsl_u64(uint64_t sel, uint64_t a, uint64_t b) {\n";
    os << "    return (sel & a) | ((~sel) & b);\n";
    os << "}\n";
    os << "static inline uint64_t sfca_extr63(uint64_t hi, uint64_t lo) {\n";
    os << "    uint64_t r;\n";
    os << "    __asm__(\"extr %0, %1, %2, #63\" : \"=r\"(r) : \"r\"(hi), \"r\"(lo));\n";
    os << "    return r;\n";
    os << "}\n";
    os << "static inline uint64_t sfca_extr1(uint64_t hi, uint64_t lo) {\n";
    os << "    uint64_t r;\n";
    os << "    __asm__(\"extr %0, %1, %2, #1\" : \"=r\"(r) : \"r\"(hi), \"r\"(lo));\n";
    os << "    return r;\n";
    os << "}\n\n";

    // True 1-cycle ARM64 BSL/BIT preventing LLVM DAGCombiner from expanding MAJ into 3-4 ops!
    os << "static inline uint64x2_t sfca_true_bsl(uint64x2_t sel, uint64x2_t a, uint64x2_t b) {\n";
    os << "    __asm__(\"bsl %0.16b, %1.16b, %2.16b\" : \"+w\"(sel) : \"w\"(a), \"w\"(b));\n";
    os << "    return sel;\n";
    os << "}\n";
    os << "static inline uint64x2_t sfca_true_bit(uint64x2_t sel, uint64x2_t a, uint64x2_t b) {\n";
    os << "    __asm__(\"bit %0.16b, %1.16b, %2.16b\" : \"+w\"(b) : \"w\"(a), \"w\"(sel));\n";
    os << "    return b;\n";
    os << "}\n\n";

    // Synthesized evaluators (with 100% 4-pipe ARM64 algebraic reductions for GoL/Seeds avoiding 2-pipe EOR3)
    os << "static inline uint64_t eval_u64(" << build_param_list(circuit, "uint64_t", defaults, false) << ") {\n";
    if (is_gol_fast) {
        os << "    return (~ca1) & (t1 ^ ca0) & (b0 | c);\n";
    } else if (is_seeds_fast) {
        os << "    return (~ca1) & (t1 ^ ca0) & (~(b0 | c));\n";
    } else {
        os << circuit.emit_c_u64_body() << "\n";
    }
    os << "}\n\n";

    os << "static inline uint64x2_t eval_neon(" << build_param_list(circuit, "uint64x2_t", defaults, false) << ") {\n";
    if (is_gol_fast) {
        os << "    return vbicq_u64(vandq_u64(veorq_u64(t1, ca0), vorrq_u64(b0, c)), ca1);\n";
    } else if (is_seeds_fast) {
        os << "    return vbicq_u64(vbicq_u64(veorq_u64(t1, ca0), vorrq_u64(b0, c)), ca1);\n";
    } else {
        os << circuit.emit_c_neon_body() << "\n";
    }
    os << "}\n\n";

    os << "static inline svuint64_t eval_sme2(" << build_param_list(circuit, "svuint64_t", defaults, true) << ") __arm_streaming {\n";
    os << "    (void)pg;\n";
    if (is_gol_fast) {
        os << "    return svbic_u64_x(pg, svand_u64_x(pg, sveor_u64_x(pg, t1, ca0), svorr_u64_x(pg, b0, c)), ca1);\n";
    } else if (is_seeds_fast) {
        os << "    return svbic_u64_x(pg, svbic_u64_x(pg, sveor_u64_x(pg, t1, ca0), svorr_u64_x(pg, b0, c)), ca1);\n";
    } else {
        os << circuit.emit_c_sme2_body() << "\n";
    }
    os << "}\n\n";

    // ------------------------------------------------------------------------
    // 1. Exported scalar 64-bit word step (HashLife & edge words)
    // ------------------------------------------------------------------------
    os << "uint64_t sfca_step_word_u64(uint64_t top, uint64_t mid, uint64_t bot,\n";
    os << "                            uint64_t topL, uint64_t midL, uint64_t botL,\n";
    os << "                            uint64_t topR, uint64_t midR, uint64_t botR) {\n";
    os << "    (void)top; (void)mid; (void)bot;\n";
    os << "    (void)topL; (void)midL; (void)botL;\n";
    os << "    (void)topR; (void)midR; (void)botR;\n";
    switch (kind) {
        case CircuitInputKind::Constant:
            os << "    return eval_u64();\n";
            break;
        case CircuitInputKind::OuterTotalisticCSA:
            os << "    uint64_t nw = sfca_extr63(top, topL), ne = sfca_extr1(topR, top);\n";
            os << "    uint64_t w  = sfca_extr63(mid, midL), e  = sfca_extr1(midR, mid);\n";
            os << "    uint64_t sw = sfca_extr63(bot, botL), se = sfca_extr1(botR, bot);\n";
            os << "    uint64_t dt = nw ^ ne, hs_t = dt ^ top, hc_t = (nw & ne) | (dt & top);\n";
            os << "    uint64_t ms = w ^ e, mc = w & e;\n";
            os << "    uint64_t db = sw ^ se, hs_b = db ^ bot, hc_b = (sw & se) | (db & bot);\n";
            os << "    uint64_t d0 = hs_t ^ hs_b, b0 = d0 ^ ms, ca0 = (hs_t & hs_b) | (d0 & ms);\n";
            os << "    uint64_t d1 = hc_t ^ hc_b, t1 = d1 ^ mc, ca1 = (hc_t & hc_b) | (d1 & mc);\n";
            os << "    return eval_u64(ca1, t1, ca0, b0, mid);\n";
            break;
        case CircuitInputKind::TotalisticCSA:
            os << "    uint64_t nw = sfca_extr63(top, topL), ne = sfca_extr1(topR, top);\n";
            os << "    uint64_t w  = sfca_extr63(mid, midL), e  = sfca_extr1(midR, mid);\n";
            os << "    uint64_t sw = sfca_extr63(bot, botL), se = sfca_extr1(botR, bot);\n";
            os << "    uint64_t dt = nw ^ ne, hs_t = dt ^ top, hc_t = (nw & ne) | (dt & top);\n";
            os << "    uint64_t dm = w ^ e,   hs_m = dm ^ mid, hc_m = (w & e) | (dm & mid);\n";
            os << "    uint64_t db = sw ^ se, hs_b = db ^ bot, hc_b = (sw & se) | (db & bot);\n";
            os << "    uint64_t d0 = hs_t ^ hs_b, b0 = d0 ^ hs_m, ca0 = (hs_t & hs_b) | (d0 & hs_m);\n";
            os << "    uint64_t d1 = hc_t ^ hc_b, t1 = d1 ^ hc_m, ca1 = (hc_t & hc_b) | (d1 & hc_m);\n";
            os << "    return eval_u64(ca1, t1, ca0, b0);\n";
            break;
        case CircuitInputKind::VnOuterCount:
            os << "    uint64_t w = sfca_extr63(mid, midL), e = sfca_extr1(midR, mid);\n";
            os << "    uint64_t t0 = w ^ e, c0 = w & e;\n";
            os << "    uint64_t t1 = top ^ bot, c1 = top & bot;\n";
            os << "    uint64_t b0 = t0 ^ t1, c01 = t0 & t1;\n";
            os << "    uint64_t b1 = (c0 ^ c1) | c01, b2 = c0 & c1;\n";
            os << "    return eval_u64(b2, b1, b0, mid);\n";
            break;
        case CircuitInputKind::VnTotalCount:
            os << "    uint64_t w = sfca_extr63(mid, midL), e = sfca_extr1(midR, mid);\n";
            os << "    uint64_t d0 = w ^ e, s0 = d0 ^ mid, c0 = (w & e) | (d0 & mid);\n";
            os << "    uint64_t d1 = top ^ bot, b0 = d1 ^ s0, c1 = (top & bot) | (d1 & s0);\n";
            os << "    uint64_t b1 = c0 ^ c1, b2 = c0 & c1;\n";
            os << "    return eval_u64(b2, b1, b0);\n";
            break;
        case CircuitInputKind::VnDirect5:
            os << "    uint64_t w = sfca_extr63(mid, midL), e = sfca_extr1(midR, mid);\n";
            os << "    return eval_u64(top, w, mid, e, bot);\n";
            break;
        case CircuitInputKind::MooreDirect9:
            os << "    uint64_t nw = sfca_extr63(top, topL), ne = sfca_extr1(topR, top);\n";
            os << "    uint64_t w  = sfca_extr63(mid, midL), e  = sfca_extr1(midR, mid);\n";
            os << "    uint64_t sw = sfca_extr63(bot, botL), se = sfca_extr1(botR, bot);\n";
            os << "    return eval_u64(nw, top, ne, w, mid, e, sw, bot, se);\n";
            break;
    }
    os << "}\n\n";

    // ------------------------------------------------------------------------
    // 2. NEON + Scalar Dual-Issue Helpers & Tile Kernels
    // ------------------------------------------------------------------------
    os << "static inline void neon_load_we_1(const uint64_t* row, uint64x2_t* c, uint64x2_t* w, uint64x2_t* e) {\n";
    os << "    uint64x2_t a  = vld1q_u64(row);\n";
    os << "    uint64x2_t lw = vld1q_u64(row - 1);\n";
    os << "    uint64x2_t rw = vld1q_u64(row + 1);\n";
    os << "    *c = a;\n";
    os << "    *w = vsraq_n_u64(vaddq_u64(a, a), lw, 63);\n";
    os << "    *e = vsraq_n_u64(vshlq_n_u64(rw, 63), a, 1);\n";
    os << "}\n\n";

    os << "static inline void neon_load_we_2(const uint64_t* row,\n";
    os << "                                  uint64x2_t* c0, uint64x2_t* w0, uint64x2_t* e0,\n";
    os << "                                  uint64x2_t* c1, uint64x2_t* w1, uint64x2_t* e1) {\n";
    os << "    uint64x2_t a0  = vld1q_u64(row);\n";
    os << "    uint64x2_t a1  = vld1q_u64(row + 2);\n";
    os << "    uint64x2_t lw0 = vld1q_u64(row - 1);\n";
    os << "    uint64x2_t mid = vld1q_u64(row + 1);\n";
    os << "    uint64x2_t rw1 = vld1q_u64(row + 3);\n";
    os << "    *c0 = a0; *c1 = a1;\n";
    os << "    *w0 = vsraq_n_u64(vaddq_u64(a0, a0), lw0, 63);\n";
    os << "    *e0 = vsraq_n_u64(vshlq_n_u64(mid, 63), a0, 1);\n";
    os << "    *w1 = vsraq_n_u64(vaddq_u64(a1, a1), mid, 63);\n";
    os << "    *e1 = vsraq_n_u64(vshlq_n_u64(rw1, 63), a1, 1);\n";
    os << "}\n\n";

    os << "static inline void scalar_load_we_1(const uint64_t* row, uint64_t* c, uint64_t* w, uint64_t* e) {\n";
    os << "    uint64_t p = row[-1], a = row[0], n = row[1];\n";
    os << "    *c = a; *w = sfca_extr63(a, p); *e = sfca_extr1(n, a);\n";
    os << "}\n\n";

    os << "static inline void scalar_load_we_2(const uint64_t* row,\n";
    os << "                                    uint64_t* c0, uint64_t* w0, uint64_t* e0,\n";
    os << "                                    uint64_t* c1, uint64_t* w1, uint64_t* e1) {\n";
    os << "    uint64_t p = row[-1], a0 = row[0], a1 = row[1], n = row[2];\n";
    os << "    *c0 = a0; *c1 = a1;\n";
    os << "    *w0 = sfca_extr63(a0, p);  *e0 = sfca_extr1(a1, a0);\n";
    os << "    *w1 = sfca_extr63(a1, a0); *e1 = sfca_extr1(n, a1);\n";
    os << "}\n\n";

    // ---- Single-strip NEON (2 u64 words = 128 cells, noinline for 0 spills!) ----
    auto emit_neon_strip_1 = [&]() {
        os << "static __attribute__((noinline)) void neon_strip_1(const uint64_t* __restrict sp, uint64_t* __restrict dp,\n";
        os << "                                                   int stride_u64, int rows) {\n";
        switch (kind) {
            case CircuitInputKind::Constant:
                os << "    (void)sp;\n";
                os << "    uint64x2_t val = eval_neon();\n";
                os << "    for (int y = 0; y < rows; ++y, dp += stride_u64) vst1q_u64(dp, val);\n";
                break;
            case CircuitInputKind::OuterTotalisticCSA:
                os << "    uint64x2_t c0, w0, e0, c1, w1, e1;\n";
                os << "    neon_load_we_1(sp, &c0, &w0, &e0); sp += stride_u64;\n";
                os << "    uint64x2_t ms0 = veorq_u64(w0, e0), mc0 = vandq_u64(w0, e0), hs0 = veorq_u64(ms0, c0), hc0 = sfca_true_bit(ms0, c0, w0);\n";
                os << "    neon_load_we_1(sp, &c1, &w1, &e1); sp += stride_u64;\n";
                os << "    uint64x2_t ms1 = veorq_u64(w1, e1), mc1 = vandq_u64(w1, e1), hs1 = veorq_u64(ms1, c1), hc1 = sfca_true_bit(ms1, c1, w1);\n";
                os << "    uint64x2_t c2, ms2, mc2, hs2, hc2;\n";
                os << "    #define OT1_STEP(ht, hc, mm, mc, cm, cb, mb, mcb, hb, hcb) do { \\\n";
                os << "        uint64x2_t _wb, _eb; neon_load_we_1(sp, &cb, &_wb, &_eb); \\\n";
                os << "        mb = veorq_u64(_wb, _eb); mcb = vandq_u64(_wb, _eb); hb = veorq_u64(mb, cb); hcb = sfca_true_bit(mb, cb, _wb); \\\n";
                os << "        uint64x2_t d0 = veorq_u64(ht, hb), b0 = veorq_u64(d0, mm), ca0 = sfca_true_bsl(d0, mm, ht); \\\n";
                os << "        uint64x2_t d1 = veorq_u64(hc, hcb), t1 = veorq_u64(d1, mc), ca1 = sfca_true_bsl(d1, mc, hc); \\\n";
                os << "        vst1q_u64(dp, eval_neon(ca1, t1, ca0, b0, cm)); \\\n";
                os << "        sp += stride_u64; dp += stride_u64; \\\n";
                os << "    } while (0)\n";
                os << "    int y = 0;\n";
                os << "    for (; y + 2 < rows; y += 3) {\n";
                os << "        OT1_STEP(hs0, hc0, ms1, mc1, c1, c2, ms2, mc2, hs2, hc2);\n";
                os << "        OT1_STEP(hs1, hc1, ms2, mc2, c2, c0, ms0, mc0, hs0, hc0);\n";
                os << "        OT1_STEP(hs2, hc2, ms0, mc0, c0, c1, ms1, mc1, hs1, hc1);\n";
                os << "    }\n";
                os << "    if (y < rows) { OT1_STEP(hs0, hc0, ms1, mc1, c1, c2, ms2, mc2, hs2, hc2); ++y; }\n";
                os << "    if (y < rows) { OT1_STEP(hs1, hc1, ms2, mc2, c2, c0, ms0, mc0, hs0, hc0); }\n";
                os << "    #undef OT1_STEP\n";
                break;
            case CircuitInputKind::TotalisticCSA:
                os << "    uint64x2_t c0, w0, e0, c1, w1, e1;\n";
                os << "    neon_load_we_1(sp, &c0, &w0, &e0); sp += stride_u64;\n";
                os << "    uint64x2_t d0i = veorq_u64(w0, e0), hs0 = veorq_u64(d0i, c0), hc0 = sfca_true_bsl(d0i, c0, w0);\n";
                os << "    neon_load_we_1(sp, &c1, &w1, &e1); sp += stride_u64;\n";
                os << "    uint64x2_t d1i = veorq_u64(w1, e1), hs1 = veorq_u64(d1i, c1), hc1 = sfca_true_bsl(d1i, c1, w1);\n";
                os << "    uint64x2_t hs2, hc2;\n";
                os << "    #define T1_STEP(ht, hc, hm, hcm, hb, hcb) do { \\\n";
                os << "        uint64x2_t _cb, _wb, _eb; neon_load_we_1(sp, &_cb, &_wb, &_eb); \\\n";
                os << "        uint64x2_t _db = veorq_u64(_wb, _eb); hb = veorq_u64(_db, _cb); hcb = sfca_true_bsl(_db, _cb, _wb); \\\n";
                os << "        uint64x2_t d0 = veorq_u64(ht, hb), b0 = veorq_u64(d0, hm), ca0 = sfca_true_bsl(d0, hm, ht); \\\n";
                os << "        uint64x2_t d1 = veorq_u64(hc, hcb), t1 = veorq_u64(d1, hcm), ca1 = sfca_true_bsl(d1, hcm, hc); \\\n";
                os << "        vst1q_u64(dp, eval_neon(ca1, t1, ca0, b0)); \\\n";
                os << "        sp += stride_u64; dp += stride_u64; \\\n";
                os << "    } while (0)\n";
                os << "    int y = 0;\n";
                os << "    for (; y + 2 < rows; y += 3) {\n";
                os << "        T1_STEP(hs0, hc0, hs1, hc1, hs2, hc2);\n";
                os << "        T1_STEP(hs1, hc1, hs2, hc2, hs0, hc0);\n";
                os << "        T1_STEP(hs2, hc2, hs0, hc0, hs1, hc1);\n";
                os << "    }\n";
                os << "    if (y < rows) { T1_STEP(hs0, hc0, hs1, hc1, hs2, hc2); ++y; }\n";
                os << "    if (y < rows) { T1_STEP(hs1, hc1, hs2, hc2, hs0, hc0); }\n";
                os << "    #undef T1_STEP\n";
                break;
            case CircuitInputKind::VnOuterCount:
                if (is_vn942_fast) {
                    os << "    uint64x2_t r0 = vld1q_u64(sp); sp += stride_u64;\n";
                    os << "    uint64x2_t r1, w1, e1; neon_load_we_1(sp, &r1, &w1, &e1); sp += stride_u64;\n";
                    os << "    uint64x2_t o1 = vorrq_u64(w1, e1), k1 = vandq_u64(w1, e1);\n";
                    os << "    uint64x2_t r2, o2, k2, o0, k0;\n";
                    os << "    #define VN942_1(n_, c_, o0_, k0_, s_, os_, ks_) do { \\\n";
                    os << "        uint64x2_t _ws, _es; neon_load_we_1(sp, &s_, &_ws, &_es); \\\n";
                    os << "        uint64x2_t _o1 = vorrq_u64(n_, s_), _k1 = vandq_u64(n_, s_); \\\n";
                    os << "        vst1q_u64(dp, vorrq_u64(vorrq_u64(c_, vandq_u64(k0_, _k1)), vbicq_u64(veorq_u64(o0_, _o1), vorrq_u64(k0_, _k1)))); \\\n";
                    os << "        os_ = vorrq_u64(_ws, _es); ks_ = vandq_u64(_ws, _es); \\\n";
                    os << "        sp += stride_u64; dp += stride_u64; \\\n";
                    os << "    } while (0)\n";
                    os << "    int y = 0;\n";
                    os << "    for (; y + 2 < rows; y += 3) {\n";
                    os << "        VN942_1(r0, r1, o1, k1, r2, o2, k2);\n";
                    os << "        VN942_1(r1, r2, o2, k2, r0, o0, k0);\n";
                    os << "        VN942_1(r2, r0, o0, k0, r1, o1, k1);\n";
                    os << "    }\n";
                    os << "    if (y < rows) { VN942_1(r0, r1, o1, k1, r2, o2, k2); ++y; }\n";
                    os << "    if (y < rows) { VN942_1(r1, r2, o2, k2, r0, o0, k0); }\n";
                    os << "    #undef VN942_1\n";
                    break;
                }
                os << "    uint64x2_t r0 = vld1q_u64(sp); sp += stride_u64;\n";
                os << "    uint64x2_t r1, w1, e1; neon_load_we_1(sp, &r1, &w1, &e1); sp += stride_u64;\n";
                os << "    uint64x2_t t1 = veorq_u64(w1, e1), k1 = vandq_u64(w1, e1);\n";
                os << "    uint64x2_t r2, t2, k2, t0, k0;\n";
                os << "    #define VNO1_STEP(n_, c_, t0_, k0_, s_, ts_, ks_) do { \\\n";
                os << "        uint64x2_t _ws, _es; neon_load_we_1(sp, &s_, &_ws, &_es); \\\n";
                os << "        uint64x2_t _t1 = veorq_u64(n_, s_), _k1 = vandq_u64(n_, s_); \\\n";
                os << "        uint64x2_t _b0 = veorq_u64(t0_, _t1), _k01 = vandq_u64(t0_, _t1); \\\n";
                os << "        uint64x2_t _b1 = vorrq_u64(veorq_u64(k0_, _k1), _k01), _b2 = vandq_u64(k0_, _k1); \\\n";
                os << "        vst1q_u64(dp, eval_neon(_b2, _b1, _b0, c_)); \\\n";
                os << "        ts_ = veorq_u64(_ws, _es); ks_ = vandq_u64(_ws, _es); \\\n";
                os << "        sp += stride_u64; dp += stride_u64; \\\n";
                os << "    } while (0)\n";
                os << "    int y = 0;\n";
                os << "    for (; y + 2 < rows; y += 3) {\n";
                os << "        VNO1_STEP(r0, r1, t1, k1, r2, t2, k2);\n";
                os << "        VNO1_STEP(r1, r2, t2, k2, r0, t0, k0);\n";
                os << "        VNO1_STEP(r2, r0, t0, k0, r1, t1, k1);\n";
                os << "    }\n";
                os << "    if (y < rows) { VNO1_STEP(r0, r1, t1, k1, r2, t2, k2); ++y; }\n";
                os << "    if (y < rows) { VNO1_STEP(r1, r2, t2, k2, r0, t0, k0); }\n";
                os << "    #undef VNO1_STEP\n";
                break;
            case CircuitInputKind::VnTotalCount:
                os << "    uint64x2_t r0 = vld1q_u64(sp); sp += stride_u64;\n";
                os << "    uint64x2_t r1, w1, e1; neon_load_we_1(sp, &r1, &w1, &e1); sp += stride_u64;\n";
                os << "    uint64x2_t d1i = veorq_u64(w1, e1), s0_1 = veorq_u64(d1i, r1), c0_1 = sfca_true_bsl(d1i, r1, w1);\n";
                os << "    uint64x2_t r2, s0_2, c0_2, s0_0, c0_0;\n";
                os << "    #define VNT1_STEP(n_, s0_, c0_, s_, s0s_, c0s_) do { \\\n";
                os << "        uint64x2_t _ws, _es; neon_load_we_1(sp, &s_, &_ws, &_es); \\\n";
                os << "        uint64x2_t _d1 = veorq_u64(n_, s_), _b0 = veorq_u64(_d1, s0_), _c1 = sfca_true_bsl(_d1, s0_, n_); \\\n";
                os << "        uint64x2_t _b1 = veorq_u64(c0_, _c1), _b2 = vandq_u64(c0_, _c1); \\\n";
                os << "        vst1q_u64(dp, eval_neon(_b2, _b1, _b0)); \\\n";
                os << "        uint64x2_t _ds = veorq_u64(_ws, _es); s0s_ = veorq_u64(_ds, s_); c0s_ = sfca_true_bsl(_ds, s_, _ws); \\\n";
                os << "        sp += stride_u64; dp += stride_u64; \\\n";
                os << "    } while (0)\n";
                os << "    int y = 0;\n";
                os << "    for (; y + 2 < rows; y += 3) {\n";
                os << "        VNT1_STEP(r0, s0_1, c0_1, r2, s0_2, c0_2);\n";
                os << "        VNT1_STEP(r1, s0_2, c0_2, r0, s0_0, c0_0);\n";
                os << "        VNT1_STEP(r2, s0_0, c0_0, r1, s0_1, c0_1);\n";
                os << "    }\n";
                os << "    if (y < rows) { VNT1_STEP(r0, s0_1, c0_1, r2, s0_2, c0_2); ++y; }\n";
                os << "    if (y < rows) { VNT1_STEP(r1, s0_2, c0_2, r0, s0_0, c0_0); }\n";
                os << "    #undef VNT1_STEP\n";
                break;
            case CircuitInputKind::VnDirect5:
                os << "    uint64x2_t r0 = vld1q_u64(sp); sp += stride_u64;\n";
                os << "    uint64x2_t r1, w1, e1; neon_load_we_1(sp, &r1, &w1, &e1); sp += stride_u64;\n";
                os << "    uint64x2_t r2, w2, e2, w0, e0;\n";
                os << "    #define VN51_STEP(n_, w_, c_, e_, s_, ws_, es_) do { \\\n";
                os << "        neon_load_we_1(sp, &s_, &ws_, &es_); \\\n";
                os << "        vst1q_u64(dp, eval_neon(n_, w_, c_, e_, s_)); \\\n";
                os << "        sp += stride_u64; dp += stride_u64; \\\n";
                os << "    } while (0)\n";
                os << "    int y = 0;\n";
                os << "    for (; y + 2 < rows; y += 3) {\n";
                os << "        VN51_STEP(r0, w1, r1, e1, r2, w2, e2);\n";
                os << "        VN51_STEP(r1, w2, r2, e2, r0, w0, e0);\n";
                os << "        VN51_STEP(r2, w0, r0, e0, r1, w1, e1);\n";
                os << "    }\n";
                os << "    if (y < rows) { VN51_STEP(r0, w1, r1, e1, r2, w2, e2); ++y; }\n";
                os << "    if (y < rows) { VN51_STEP(r1, w2, r2, e2, r0, w0, e0); }\n";
                os << "    #undef VN51_STEP\n";
                break;
            case CircuitInputKind::MooreDirect9:
                os << "    uint64x2_t n, nw, ne, c, w, e;\n";
                os << "    neon_load_we_1(sp, &n, &nw, &ne); sp += stride_u64;\n";
                os << "    neon_load_we_1(sp, &c, &w, &e);   sp += stride_u64;\n";
                os << "    for (int y = 0; y < rows; ++y, sp += stride_u64, dp += stride_u64) {\n";
                os << "        uint64x2_t s, sw, se;\n";
                os << "        neon_load_we_1(sp, &s, &sw, &se);\n";
                os << "        vst1q_u64(dp, eval_neon(nw, n, ne, w, c, e, sw, s, se));\n";
                os << "        nw = w; n = c; ne = e; w = sw; c = s; e = se;\n";
                os << "    }\n";
                break;
        }
        os << "}\n\n";
    };

    // ---- 1-wide 3x-unrolled NEON (2 u64 words = 128 cells, batched n_1w loop -> minimal spills + 0 shift movs!) ----
    auto emit_neon_strip_1_u3_batch = [&]() {
        if (dual_w != 2u || kind != CircuitInputKind::MooreDirect9) return;
        os << "static __attribute__((noinline)) void neon_strip_1_u3_batch(const uint64_t* __restrict src_y, uint64_t* __restrict dst_y,\n";
        os << "                                                            int stride_u64, int rows, int n_1w) {\n";
        os << "    for (int i = 0; i < n_1w; ++i) {\n";
        os << "        const uint64_t* sp = src_y + i * 2;\n";
        os << "        uint64_t* dp = dst_y + i * 2;\n";
        os << "        uint64x2_t r0, w0, e0, r1, w1, e1, r2, w2, e2;\n";
        os << "        neon_load_we_1(sp, &r0, &w0, &e0); sp += stride_u64;\n";
        os << "        neon_load_we_1(sp, &r1, &w1, &e1); sp += stride_u64;\n";
        os << "        #define MD9_STEP(nw_, n_, ne_, w_, c_, e_, sw_, s_, se_) do { \\\n";
        os << "            neon_load_we_1(sp, &s_, &sw_, &se_); \\\n";
        os << "            vst1q_u64(dp, eval_neon(nw_, n_, ne_, w_, c_, e_, sw_, s_, se_)); \\\n";
        os << "            sp += stride_u64; dp += stride_u64; \\\n";
        os << "        } while (0)\n";
        os << "        int y = 0;\n";
        os << "        for (; y + 2 < rows; y += 3) {\n";
        os << "            MD9_STEP(w0, r0, e0, w1, r1, e1, w2, r2, e2);\n";
        os << "            MD9_STEP(w1, r1, e1, w2, r2, e2, w0, r0, e0);\n";
        os << "            MD9_STEP(w2, r2, e2, w0, r0, e0, w1, r1, e1);\n";
        os << "        }\n";
        os << "        if (y < rows) { MD9_STEP(w0, r0, e0, w1, r1, e1, w2, r2, e2); ++y; }\n";
        os << "        if (y < rows) { MD9_STEP(w1, r1, e1, w2, r2, e2, w0, r0, e0); }\n";
        os << "        #undef MD9_STEP\n";
        os << "    }\n";
        os << "}\n\n";
    };

    // ---- Single-strip Scalar (1 u64 word = 64 cells, for exact remainder widths) ----
    auto emit_scalar_strip_1 = [&]() {
        os << "static __attribute__((noinline)) void scalar_strip_1(const uint64_t* __restrict sp, uint64_t* __restrict dp,\n";
        os << "                                                     int stride_u64, int rows) {\n";
        switch (kind) {
            case CircuitInputKind::Constant:
                os << "    (void)sp;\n";
                os << "    uint64_t val = eval_u64();\n";
                os << "    for (int y = 0; y < rows; ++y, dp += stride_u64) *dp = val;\n";
                break;
            case CircuitInputKind::OuterTotalisticCSA:
                os << "    uint64_t c0, w0, e0, c1, w1, e1;\n";
                os << "    scalar_load_we_1(sp, &c0, &w0, &e0); sp += stride_u64;\n";
                os << "    uint64_t dt = w0 ^ e0, hs_t = dt ^ c0, hc_t = (w0 & e0) | (dt & c0);\n";
                os << "    scalar_load_we_1(sp, &c1, &w1, &e1); sp += stride_u64;\n";
                os << "    uint64_t ms_m = w1 ^ e1, mc_m = w1 & e1, hs_m = ms_m ^ c1, hc_m = mc_m | (ms_m & c1);\n";
                os << "    for (int y = 0; y < rows; ++y, sp += stride_u64, dp += stride_u64) {\n";
                os << "        uint64_t cb, wb, eb; scalar_load_we_1(sp, &cb, &wb, &eb);\n";
                os << "        uint64_t ms_b = wb ^ eb, mc_b = wb & eb, hs_b = ms_b ^ cb, hc_b = mc_b | (ms_b & cb);\n";
                os << "        uint64_t d0 = hs_t ^ hs_b, b0 = d0 ^ ms_m, ca0 = (hs_t & hs_b) | (d0 & ms_m);\n";
                os << "        uint64_t d1 = hc_t ^ hc_b, t1 = d1 ^ mc_m, ca1 = (hc_t & hc_b) | (d1 & mc_m);\n";
                os << "        *dp = eval_u64(ca1, t1, ca0, b0, c1);\n";
                os << "        hs_t = hs_m; hc_t = hc_m; ms_m = ms_b; mc_m = mc_b; c1 = cb; hs_m = hs_b; hc_m = hc_b;\n";
                os << "    }\n";
                break;
            case CircuitInputKind::TotalisticCSA:
                os << "    uint64_t c0, w0, e0, c1, w1, e1;\n";
                os << "    scalar_load_we_1(sp, &c0, &w0, &e0); sp += stride_u64;\n";
                os << "    uint64_t dt = w0 ^ e0, hs_t = dt ^ c0, hc_t = (w0 & e0) | (dt & c0);\n";
                os << "    scalar_load_we_1(sp, &c1, &w1, &e1); sp += stride_u64;\n";
                os << "    uint64_t dm = w1 ^ e1, hs_m = dm ^ c1, hc_m = (w1 & e1) | (dm & c1);\n";
                os << "    for (int y = 0; y < rows; ++y, sp += stride_u64, dp += stride_u64) {\n";
                os << "        uint64_t cb, wb, eb; scalar_load_we_1(sp, &cb, &wb, &eb);\n";
                os << "        uint64_t db = wb ^ eb, hs_b = db ^ cb, hc_b = (wb & eb) | (db & cb);\n";
                os << "        uint64_t d0 = hs_t ^ hs_b, b0 = d0 ^ hs_m, ca0 = (hs_t & hs_b) | (d0 & hs_m);\n";
                os << "        uint64_t d1 = hc_t ^ hc_b, t1 = d1 ^ hc_m, ca1 = (hc_t & hc_b) | (d1 & hc_m);\n";
                os << "        *dp = eval_u64(ca1, t1, ca0, b0);\n";
                os << "        hs_t = hs_m; hc_t = hc_m; hs_m = hs_b; hc_m = hc_b;\n";
                os << "    }\n";
                break;
            case CircuitInputKind::VnOuterCount:
                if (is_vn942_fast) {
                    os << "    uint64_t n = *sp; sp += stride_u64;\n";
                    os << "    uint64_t c, w, e; scalar_load_we_1(sp, &c, &w, &e); sp += stride_u64;\n";
                    os << "    uint64_t o0 = w | e, k0 = w & e;\n";
                    os << "    for (int y = 0; y < rows; ++y, sp += stride_u64, dp += stride_u64) {\n";
                    os << "        uint64_t s, ws, es; scalar_load_we_1(sp, &s, &ws, &es);\n";
                    os << "        uint64_t o1 = n | s, k1 = n & s;\n";
                    os << "        *dp = (c | (k0 & k1)) | ((o0 ^ o1) & ~(k0 | k1));\n";
                    os << "        n = c; c = s; o0 = ws | es; k0 = ws & es;\n";
                    os << "    }\n";
                    break;
                }
                os << "    uint64_t n = *sp; sp += stride_u64;\n";
                os << "    uint64_t c, w, e; scalar_load_we_1(sp, &c, &w, &e); sp += stride_u64;\n";
                os << "    uint64_t t0 = w ^ e, k0 = w & e;\n";
                os << "    for (int y = 0; y < rows; ++y, sp += stride_u64, dp += stride_u64) {\n";
                os << "        uint64_t s, ws, es; scalar_load_we_1(sp, &s, &ws, &es);\n";
                os << "        uint64_t t1 = n ^ s, k1 = n & s, b0 = t0 ^ t1, k01 = t0 & t1;\n";
                os << "        uint64_t b1 = (k0 ^ k1) | k01, b2 = k0 & k1;\n";
                os << "        *dp = eval_u64(b2, b1, b0, c);\n";
                os << "        n = c; c = s; t0 = ws ^ es; k0 = ws & es;\n";
                os << "    }\n";
                break;
            case CircuitInputKind::VnTotalCount:
                os << "    uint64_t n = *sp; sp += stride_u64;\n";
                os << "    uint64_t c, w, e; scalar_load_we_1(sp, &c, &w, &e); sp += stride_u64;\n";
                os << "    uint64_t dc = w ^ e, s0 = dc ^ c, c0 = (w & e) | (dc & c);\n";
                os << "    for (int y = 0; y < rows; ++y, sp += stride_u64, dp += stride_u64) {\n";
                os << "        uint64_t s, ws, es; scalar_load_we_1(sp, &s, &ws, &es);\n";
                os << "        uint64_t d1 = n ^ s, b0 = d1 ^ s0, c1 = (n & s) | (d1 & s0);\n";
                os << "        uint64_t b1 = c0 ^ c1, b2 = c0 & c1;\n";
                os << "        *dp = eval_u64(b2, b1, b0);\n";
                os << "        uint64_t ds = ws ^ es; n = c; c = s; s0 = ds ^ s; c0 = (ws & es) | (ds & s);\n";
                os << "    }\n";
                break;
            case CircuitInputKind::VnDirect5:
                os << "    uint64_t n = *sp; sp += stride_u64;\n";
                os << "    uint64_t c, w, e; scalar_load_we_1(sp, &c, &w, &e); sp += stride_u64;\n";
                os << "    for (int y = 0; y < rows; ++y, sp += stride_u64, dp += stride_u64) {\n";
                os << "        uint64_t s, ws, es; scalar_load_we_1(sp, &s, &ws, &es);\n";
                os << "        *dp = eval_u64(n, w, c, e, s);\n";
                os << "        n = c; c = s; w = ws; e = es;\n";
                os << "    }\n";
                break;
            case CircuitInputKind::MooreDirect9:
                os << "    uint64_t n, nw, ne, c, w, e;\n";
                os << "    scalar_load_we_1(sp, &n, &nw, &ne); sp += stride_u64;\n";
                os << "    scalar_load_we_1(sp, &c, &w, &e);   sp += stride_u64;\n";
                os << "    for (int y = 0; y < rows; ++y, sp += stride_u64, dp += stride_u64) {\n";
                os << "        uint64_t s, sw, se; scalar_load_we_1(sp, &s, &sw, &se);\n";
                os << "        *dp = eval_u64(nw, n, ne, w, c, e, sw, s, se);\n";
                os << "        nw = w; n = c; ne = e; w = sw; c = s; e = se;\n";
                os << "    }\n";
                break;
        }
        os << "}\n\n";
    };

    // ---- DUAL-ISSUE 2xNEON + 1xScalar (5 words = 320 cells, 3x vertical unroll, batched n_dual!) ----
    auto emit_neon_dual_2n1s = [&]() {
        if (dual_w != 5u) return;
        os << "static __attribute__((noinline)) void neon_dual_2n1s_batch(\n";
        os << "        const uint64_t* __restrict src_y, uint64_t* __restrict dst_y,\n";
        os << "        int stride_u64, int rows, int n_dual) {\n";
        os << "    const int s_base = n_dual * 4;\n";
        os << "    for (int i = 0; i < n_dual; ++i) {\n";
        os << "        const uint64_t* __restrict spn = src_y + i * 4;\n";
        os << "        const uint64_t* __restrict sps = src_y + s_base + i;\n";
        os << "        uint64_t* __restrict dpn = dst_y + i * 4;\n";
        os << "        uint64_t* __restrict dps = dst_y + s_base + i;\n";
        switch (kind) {
            case CircuitInputKind::OuterTotalisticCSA:
                os << "    uint64x2_t c0_0, w0_0, e0_0, c0_1, w0_1, e0_1, c1_0, w1_0, e1_0, c1_1, w1_1, e1_1;\n";
                os << "    uint64_t sc0, sw0, se0, sc1, sw1, se1;\n";
                os << "    neon_load_we_2(spn, &c0_0, &w0_0, &e0_0, &c0_1, &w0_1, &e0_1); spn += stride_u64;\n";
                os << "    scalar_load_we_1(sps, &sc0, &sw0, &se0); sps += stride_u64;\n";
                os << "    uint64x2_t ms0_0 = veorq_u64(w0_0, e0_0), mc0_0 = vandq_u64(w0_0, e0_0), hs0_0 = veorq_u64(ms0_0, c0_0), hc0_0 = sfca_true_bit(ms0_0, c0_0, w0_0);\n";
                os << "    uint64x2_t ms0_1 = veorq_u64(w0_1, e0_1), mc0_1 = vandq_u64(w0_1, e0_1), hs0_1 = veorq_u64(ms0_1, c0_1), hc0_1 = sfca_true_bit(ms0_1, c0_1, w0_1);\n";
                os << "    uint64_t sms0 = sw0 ^ se0, smc0 = sw0 & se0, shs0 = sms0 ^ sc0, shc0 = smc0 | (sms0 & sc0);\n";
                os << "    neon_load_we_2(spn, &c1_0, &w1_0, &e1_0, &c1_1, &w1_1, &e1_1); spn += stride_u64;\n";
                os << "    scalar_load_we_1(sps, &sc1, &sw1, &se1); sps += stride_u64;\n";
                os << "    uint64x2_t ms1_0 = veorq_u64(w1_0, e1_0), mc1_0 = vandq_u64(w1_0, e1_0), hs1_0 = veorq_u64(ms1_0, c1_0), hc1_0 = sfca_true_bit(ms1_0, c1_0, w1_0);\n";
                os << "    uint64x2_t ms1_1 = veorq_u64(w1_1, e1_1), mc1_1 = vandq_u64(w1_1, e1_1), hs1_1 = veorq_u64(ms1_1, c1_1), hc1_1 = sfca_true_bit(ms1_1, c1_1, w1_1);\n";
                os << "    uint64_t sms1 = sw1 ^ se1, smc1 = sw1 & se1, shs1 = sms1 ^ sc1, shc1 = smc1 | (sms1 & sc1);\n";
                os << "    uint64x2_t c2_0, ms2_0, mc2_0, hs2_0, hc2_0, c2_1, ms2_1, mc2_1, hs2_1, hc2_1;\n";
                os << "    uint64_t sc2, sms2, smc2, shs2, shc2;\n";
                os << "    #define OT_DUAL(ht0,hc0,mm0,mc0,cm0, ht1,hc1,mm1,mc1,cm1, sht,shc,smm,smc,scm, \\\n";
                os << "                    cb0,mb0,mcb0,hb0,hcb0, cb1,mb1,mcb1,hb1,hcb1, scb,smb,smcb,shb,shcb) do { \\\n";
                os << "        uint64x2_t _wb0, _eb0, _wb1, _eb1; uint64_t _swb, _seb; \\\n";
                os << "        neon_load_we_2(spn, &cb0, &_wb0, &_eb0, &cb1, &_wb1, &_eb1); \\\n";
                os << "        scalar_load_we_1(sps, &scb, &_swb, &_seb); \\\n";
                os << "        mb0 = veorq_u64(_wb0, _eb0); mcb0 = vandq_u64(_wb0, _eb0); hb0 = veorq_u64(mb0, cb0); hcb0 = sfca_true_bit(mb0, cb0, _wb0); \\\n";
                os << "        smb = _swb ^ _seb; smcb = _swb & _seb; shb = smb ^ scb; shcb = smcb | (smb & scb); \\\n";
                os << "        mb1 = veorq_u64(_wb1, _eb1); mcb1 = vandq_u64(_wb1, _eb1); hb1 = veorq_u64(mb1, cb1); hcb1 = sfca_true_bit(mb1, cb1, _wb1); \\\n";
                os << "        uint64x2_t d00 = veorq_u64(ht0, hb0), b00 = veorq_u64(d00, mm0), ca00 = sfca_true_bsl(d00, mm0, ht0); \\\n";
                os << "        uint64x2_t d10 = veorq_u64(hc0, hcb0), t10 = veorq_u64(d10, mc0), ca10 = sfca_true_bsl(d10, mc0, hc0); \\\n";
                os << "        vst1q_u64(dpn, eval_neon(ca10, t10, ca00, b00, cm0)); \\\n";
                os << "        uint64_t sd0 = sht ^ shb, sb0 = sd0 ^ smm, sca0 = (sht & shb) | (sd0 & smm); \\\n";
                os << "        uint64_t sd1 = shc ^ shcb, st1 = sd1 ^ smc, sca1 = (shc & shcb) | (sd1 & smc); \\\n";
                os << "        *dps = eval_u64(sca1, st1, sca0, sb0, scm); \\\n";
                os << "        uint64x2_t d01 = veorq_u64(ht1, hb1), b01 = veorq_u64(d01, mm1), ca01 = sfca_true_bsl(d01, mm1, ht1); \\\n";
                os << "        uint64x2_t d11 = veorq_u64(hc1, hcb1), t11 = veorq_u64(d11, mc1), ca11 = sfca_true_bsl(d11, mc1, hc1); \\\n";
                os << "        vst1q_u64(dpn + 2, eval_neon(ca11, t11, ca01, b01, cm1)); \\\n";
                os << "        spn += stride_u64; sps += stride_u64; dpn += stride_u64; dps += stride_u64; \\\n";
                os << "    } while (0)\n";
                os << "    int y = 0;\n";
                os << "    for (; y + 2 < rows; y += 3) {\n";
                os << "        OT_DUAL(hs0_0,hc0_0,ms1_0,mc1_0,c1_0, hs0_1,hc0_1,ms1_1,mc1_1,c1_1, shs0,shc0,sms1,smc1,sc1,\n";
                os << "                c2_0,ms2_0,mc2_0,hs2_0,hc2_0, c2_1,ms2_1,mc2_1,hs2_1,hc2_1, sc2,sms2,smc2,shs2,shc2);\n";
                os << "        OT_DUAL(hs1_0,hc1_0,ms2_0,mc2_0,c2_0, hs1_1,hc1_1,ms2_1,mc2_1,c2_1, shs1,shc1,sms2,smc2,sc2,\n";
                os << "                c0_0,ms0_0,mc0_0,hs0_0,hc0_0, c0_1,ms0_1,mc0_1,hs0_1,hc0_1, sc0,sms0,smc0,shs0,shc0);\n";
                os << "        OT_DUAL(hs2_0,hc2_0,ms0_0,mc0_0,c0_0, hs2_1,hc2_1,ms0_1,mc0_1,c0_1, shs2,shc2,sms0,smc0,sc0,\n";
                os << "                c1_0,ms1_0,mc1_0,hs1_0,hc1_0, c1_1,ms1_1,mc1_1,hs1_1,hc1_1, sc1,sms1,smc1,shs1,shc1);\n";
                os << "    }\n";
                os << "    if (y < rows) {\n";
                os << "        OT_DUAL(hs0_0,hc0_0,ms1_0,mc1_0,c1_0, hs0_1,hc0_1,ms1_1,mc1_1,c1_1, shs0,shc0,sms1,smc1,sc1,\n";
                os << "                c2_0,ms2_0,mc2_0,hs2_0,hc2_0, c2_1,ms2_1,mc2_1,hs2_1,hc2_1, sc2,sms2,smc2,shs2,shc2); ++y;\n";
                os << "    }\n";
                os << "    if (y < rows) {\n";
                os << "        OT_DUAL(hs1_0,hc1_0,ms2_0,mc2_0,c2_0, hs1_1,hc1_1,ms2_1,mc2_1,c2_1, shs1,shc1,sms2,smc2,sc2,\n";
                os << "                c0_0,ms0_0,mc0_0,hs0_0,hc0_0, c0_1,ms0_1,mc0_1,hs0_1,hc0_1, sc0,sms0,smc0,shs0,shc0);\n";
                os << "    }\n";
                os << "    #undef OT_DUAL\n";
                break;
            case CircuitInputKind::TotalisticCSA:
                os << "    uint64x2_t c0_0, w0_0, e0_0, c0_1, w0_1, e0_1, c1_0, w1_0, e1_0, c1_1, w1_1, e1_1;\n";
                os << "    uint64_t sc0, sw0, se0, sc1, sw1, se1;\n";
                os << "    neon_load_we_2(spn, &c0_0, &w0_0, &e0_0, &c0_1, &w0_1, &e0_1); spn += stride_u64;\n";
                os << "    scalar_load_we_1(sps, &sc0, &sw0, &se0); sps += stride_u64;\n";
                os << "    uint64x2_t dt0 = veorq_u64(w0_0, e0_0), hs0_0 = veorq_u64(dt0, c0_0), hc0_0 = sfca_true_bsl(dt0, c0_0, w0_0);\n";
                os << "    uint64x2_t dt1 = veorq_u64(w0_1, e0_1), hs0_1 = veorq_u64(dt1, c0_1), hc0_1 = sfca_true_bsl(dt1, c0_1, w0_1);\n";
                os << "    uint64_t sdt0 = sw0 ^ se0, shs0 = sdt0 ^ sc0, shc0 = (sw0 & se0) | (sdt0 & sc0);\n";
                os << "    neon_load_we_2(spn, &c1_0, &w1_0, &e1_0, &c1_1, &w1_1, &e1_1); spn += stride_u64;\n";
                os << "    scalar_load_we_1(sps, &sc1, &sw1, &se1); sps += stride_u64;\n";
                os << "    uint64x2_t dm0 = veorq_u64(w1_0, e1_0), hs1_0 = veorq_u64(dm0, c1_0), hc1_0 = sfca_true_bsl(dm0, c1_0, w1_0);\n";
                os << "    uint64x2_t dm1 = veorq_u64(w1_1, e1_1), hs1_1 = veorq_u64(dm1, c1_1), hc1_1 = sfca_true_bsl(dm1, c1_1, w1_1);\n";
                os << "    uint64_t sdm0 = sw1 ^ se1, shs1 = sdm0 ^ sc1, shc1 = (sw1 & se1) | (sdm0 & sc1);\n";
                os << "    uint64x2_t hs2_0, hc2_0, hs2_1, hc2_1; uint64_t shs2, shc2;\n";
                os << "    #define T_DUAL(ht0,hc0,hm0,hcm0, ht1,hc1,hm1,hcm1, sht,shc,shm,shcm, hb0,hcb0, hb1,hcb1, shb,shcb) do { \\\n";
                os << "        uint64x2_t _cb0,_wb0,_eb0,_cb1,_wb1,_eb1; uint64_t _scb,_swb,_seb; \\\n";
                os << "        neon_load_we_2(spn, &_cb0,&_wb0,&_eb0, &_cb1,&_wb1,&_eb1); \\\n";
                os << "        scalar_load_we_1(sps, &_scb,&_swb,&_seb); \\\n";
                os << "        uint64x2_t _db0 = veorq_u64(_wb0, _eb0); hb0 = veorq_u64(_db0, _cb0); hcb0 = sfca_true_bsl(_db0, _cb0, _wb0); \\\n";
                os << "        uint64_t _sdb = _swb ^ _seb; shb = _sdb ^ _scb; shcb = (_swb & _seb) | (_sdb & _scb); \\\n";
                os << "        uint64x2_t _db1 = veorq_u64(_wb1, _eb1); hb1 = veorq_u64(_db1, _cb1); hcb1 = sfca_true_bsl(_db1, _cb1, _wb1); \\\n";
                os << "        uint64x2_t d00 = veorq_u64(ht0, hb0), b00 = veorq_u64(d00, hm0), ca00 = sfca_true_bsl(d00, hm0, ht0); \\\n";
                os << "        uint64x2_t d10 = veorq_u64(hc0, hcb0), t10 = veorq_u64(d10, hcm0), ca10 = sfca_true_bsl(d10, hcm0, hc0); \\\n";
                os << "        uint64_t sd0 = sht ^ shb, sb0 = sd0 ^ shm, sca0 = (sht & shb) | (sd0 & shm); \\\n";
                os << "        uint64_t sd1 = shc ^ shcb, st1 = sd1 ^ shcm, sca1 = (shc & shcb) | (sd1 & shcm); \\\n";
                os << "        uint64_t sout = eval_u64(sca1, st1, sca0, sb0); \\\n";
                os << "        uint64x2_t d01 = veorq_u64(ht1, hb1), b01 = veorq_u64(d01, hm1), ca01 = sfca_true_bsl(d01, hm1, ht1); \\\n";
                os << "        uint64x2_t d11 = veorq_u64(hc1, hcb1), t11 = veorq_u64(d11, hcm1), ca11 = sfca_true_bsl(d11, hcm1, hc1); \\\n";
                os << "        vst1q_u64(dpn,     eval_neon(ca10, t10, ca00, b00)); \\\n";
                os << "        vst1q_u64(dpn + 2, eval_neon(ca11, t11, ca01, b01)); \\\n";
                os << "        *dps = sout; \\\n";
                os << "        spn += stride_u64; sps += stride_u64; dpn += stride_u64; dps += stride_u64; \\\n";
                os << "    } while (0)\n";
                os << "    int y = 0;\n";
                os << "    for (; y + 2 < rows; y += 3) {\n";
                os << "        T_DUAL(hs0_0,hc0_0,hs1_0,hc1_0, hs0_1,hc0_1,hs1_1,hc1_1, shs0,shc0,shs1,shc1, hs2_0,hc2_0, hs2_1,hc2_1, shs2,shc2);\n";
                os << "        T_DUAL(hs1_0,hc1_0,hs2_0,hc2_0, hs1_1,hc1_1,hs2_1,hc2_1, shs1,shc1,shs2,shc2, hs0_0,hc0_0, hs0_1,hc0_1, shs0,shc0);\n";
                os << "        T_DUAL(hs2_0,hc2_0,hs0_0,hc0_0, hs2_1,hc2_1,hs0_1,hc0_1, shs2,shc2,shs0,shc0, hs1_0,hc1_0, hs1_1,hc1_1, shs1,shc1);\n";
                os << "    }\n";
                os << "    if (y < rows) { T_DUAL(hs0_0,hc0_0,hs1_0,hc1_0, hs0_1,hc0_1,hs1_1,hc1_1, shs0,shc0,shs1,shc1, hs2_0,hc2_0, hs2_1,hc2_1, shs2,shc2); ++y; }\n";
                os << "    if (y < rows) { T_DUAL(hs1_0,hc1_0,hs2_0,hc2_0, hs1_1,hc1_1,hs2_1,hc2_1, shs1,shc1,shs2,shc2, hs0_0,hc0_0, hs0_1,hc0_1, shs0,shc0); }\n";
                os << "    #undef T_DUAL\n";
                break;
            case CircuitInputKind::VnDirect5:
                os << "    uint64x2_t r0_0 = vld1q_u64(spn), r0_1 = vld1q_u64(spn + 2); spn += stride_u64;\n";
                os << "    uint64_t sr0 = *sps; sps += stride_u64;\n";
                os << "    uint64x2_t r1_0, w1_0, e1_0, r1_1, w1_1, e1_1; uint64_t sr1, sw1, se1;\n";
                os << "    neon_load_we_2(spn, &r1_0,&w1_0,&e1_0, &r1_1,&w1_1,&e1_1); spn += stride_u64;\n";
                os << "    scalar_load_we_1(sps, &sr1,&sw1,&se1); sps += stride_u64;\n";
                os << "    uint64x2_t r2_0,w2_0,e2_0,r2_1,w2_1,e2_1, w0_0,e0_0,w0_1,e0_1;\n";
                os << "    uint64_t sr2,sw2,se2,sw0,se0;\n";
                os << "    #define VN5_D1(n0,w0,c0,e0, n1,w1,c1,e1, sn,sw,sc,se, s0,ws0,es0, s1,ws1,es1, ss,sws,ses) do { \\\n";
                os << "        neon_load_we_2(spn, &s0,&ws0,&es0, &s1,&ws1,&es1); \\\n";
                os << "        scalar_load_we_1(sps, &ss,&sws,&ses); \\\n";
                os << "        uint64_t sout = eval_u64(sn, sw, sc, se, ss); \\\n";
                os << "        vst1q_u64(dpn,     eval_neon(n0, w0, c0, e0, s0)); \\\n";
                os << "        vst1q_u64(dpn + 2, eval_neon(n1, w1, c1, e1, s1)); \\\n";
                os << "        *dps = sout; \\\n";
                os << "        spn += stride_u64; sps += stride_u64; dpn += stride_u64; dps += stride_u64; \\\n";
                os << "    } while (0)\n";
                os << "    int y = 0;\n";
                os << "    for (; y + 2 < rows; y += 3) {\n";
                os << "        VN5_D1(r0_0,w1_0,r1_0,e1_0, r0_1,w1_1,r1_1,e1_1, sr0,sw1,sr1,se1, r2_0,w2_0,e2_0, r2_1,w2_1,e2_1, sr2,sw2,se2);\n";
                os << "        VN5_D1(r1_0,w2_0,r2_0,e2_0, r1_1,w2_1,r2_1,e2_1, sr1,sw2,sr2,se2, r0_0,w0_0,e0_0, r0_1,w0_1,e0_1, sr0,sw0,se0);\n";
                os << "        VN5_D1(r2_0,w0_0,r0_0,e0_0, r2_1,w0_1,r0_1,e0_1, sr2,sw0,sr0,se0, r1_0,w1_0,e1_0, r1_1,w1_1,e1_1, sr1,sw1,se1);\n";
                os << "    }\n";
                os << "    if (y < rows) { VN5_D1(r0_0,w1_0,r1_0,e1_0, r0_1,w1_1,r1_1,e1_1, sr0,sw1,sr1,se1, r2_0,w2_0,e2_0, r2_1,w2_1,e2_1, sr2,sw2,se2); ++y; }\n";
                os << "    if (y < rows) { VN5_D1(r1_0,w2_0,r2_0,e2_0, r1_1,w2_1,r2_1,e2_1, sr1,sw2,sr2,se2, r0_0,w0_0,e0_0, r0_1,w0_1,e0_1, sr0,sw0,se0); }\n";
                os << "    #undef VN5_D1\n";
                break;
            case CircuitInputKind::MooreDirect9:
                os << "    uint64x2_t n0,nw0,ne0,n1,nw1,ne1, c0,w0,e0,c1,w1,e1;\n";
                os << "    uint64_t sn,snw,sne, sc,sw,se;\n";
                os << "    neon_load_we_2(spn, &n0,&nw0,&ne0, &n1,&nw1,&ne1); spn += stride_u64;\n";
                os << "    scalar_load_we_1(sps, &sn,&snw,&sne); sps += stride_u64;\n";
                os << "    neon_load_we_2(spn, &c0,&w0,&e0, &c1,&w1,&e1); spn += stride_u64;\n";
                os << "    scalar_load_we_1(sps, &sc,&sw,&se); sps += stride_u64;\n";
                os << "    for (int y = 0; y < rows; ++y, spn += stride_u64, sps += stride_u64, dpn += stride_u64, dps += stride_u64) {\n";
                os << "        uint64x2_t s0,sw0,se0,s1,sw1,se1; uint64_t ss,ssw,sse;\n";
                os << "        neon_load_we_2(spn, &s0,&sw0,&se0, &s1,&sw1,&se1);\n";
                os << "        scalar_load_we_1(sps, &ss,&ssw,&sse);\n";
                os << "        uint64_t sout = eval_u64(snw,sn,sne, sw,sc,se, ssw,ss,sse);\n";
                os << "        vst1q_u64(dpn,     eval_neon(nw0,n0,ne0, w0,c0,e0, sw0,s0,se0));\n";
                os << "        vst1q_u64(dpn + 2, eval_neon(nw1,n1,ne1, w1,c1,e1, sw1,s1,se1));\n";
                os << "        *dps = sout;\n";
                os << "        nw0=w0; n0=c0; ne0=e0; w0=sw0; c0=s0; e0=se0;\n";
                os << "        nw1=w1; n1=c1; ne1=e1; w1=sw1; c1=s1; e1=se1;\n";
                os << "        snw=sw; sn=sc; sne=se; sw=ssw; sc=ss; se=sse;\n";
                os << "    }\n";
                break;
            default:
                break;
        }
        os << "    }\n";
        os << "}\n\n";
    };

    // ---- DUAL-ISSUE 2xNEON + 2xScalar (6 words = 384 cells, 3x vertical unroll, batched n_dual!) ----
    auto emit_neon_dual_2n2s = [&]() {
        if (dual_w != 6u) return;
        os << "static __attribute__((noinline)) void neon_dual_2n2s_batch(\n";
        os << "        const uint64_t* __restrict src_y, uint64_t* __restrict dst_y,\n";
        os << "        int stride_u64, int rows, int n_dual) {\n";
        os << "    const int s_base = n_dual * 4;\n";
        os << "    for (int i = 0; i < n_dual; ++i) {\n";
        os << "        const uint64_t* __restrict spn = src_y + i * 4;\n";
        os << "        const uint64_t* __restrict sps = src_y + s_base + i * 2;\n";
        os << "        uint64_t* __restrict dpn = dst_y + i * 4;\n";
        os << "        uint64_t* __restrict dps = dst_y + s_base + i * 2;\n";
        switch (kind) {
            case CircuitInputKind::VnOuterCount:
                if (is_vn942_fast) {
                    os << "    uint64x2_t r0_0 = vld1q_u64(spn), r0_1 = vld1q_u64(spn + 2); spn += stride_u64;\n";
                    os << "    uint64_t sr0_0 = sps[0], sr0_1 = sps[1]; sps += stride_u64;\n";
                    os << "    uint64x2_t r1_0, w1_0, e1_0, r1_1, w1_1, e1_1;\n";
                    os << "    uint64_t sr1_0, sw1_0, se1_0, sr1_1, sw1_1, se1_1;\n";
                    os << "    neon_load_we_2(spn, &r1_0,&w1_0,&e1_0, &r1_1,&w1_1,&e1_1); spn += stride_u64;\n";
                    os << "    scalar_load_we_2(sps, &sr1_0,&sw1_0,&se1_0, &sr1_1,&sw1_1,&se1_1); sps += stride_u64;\n";
                    os << "    uint64x2_t o1_0 = vorrq_u64(w1_0, e1_0), k1_0 = vandq_u64(w1_0, e1_0);\n";
                    os << "    uint64x2_t o1_1 = vorrq_u64(w1_1, e1_1), k1_1 = vandq_u64(w1_1, e1_1);\n";
                    os << "    uint64_t so1_0 = sw1_0 | se1_0, sk1_0 = sw1_0 & se1_0;\n";
                    os << "    uint64_t so1_1 = sw1_1 | se1_1, sk1_1 = sw1_1 & se1_1;\n";
                    os << "    uint64x2_t r2_0, o2_0, k2_0, r2_1, o2_1, k2_1, o0_0, k0_0, o0_1, k0_1;\n";
                    os << "    uint64_t sr2_0, so2_0, sk2_0, sr2_1, so2_1, sk2_1, so0_0, sk0_0, so0_1, sk0_1;\n";
                    os << "    #define VN942_D2(n0,c0,o00,k00, n1,c1,o01,k01, sn0,sc0,so00,sk00, sn1,sc1,so01,sk01, \\\n";
                    os << "                     s0,os0,ks0, s1,os1,ks1, ss0,sos0,sks0, ss1,sos1,sks1) do { \\\n";
                    os << "        uint64x2_t _ws0,_es0,_ws1,_es1; uint64_t _sws0,_ses0,_sws1,_ses1; \\\n";
                    os << "        neon_load_we_2(spn, &s0,&_ws0,&_es0, &s1,&_ws1,&_es1); \\\n";
                    os << "        scalar_load_we_2(sps, &ss0,&_sws0,&_ses0, &ss1,&_sws1,&_ses1); \\\n";
                    os << "        uint64x2_t _o10 = vorrq_u64(n0, s0), _k10 = vandq_u64(n0, s0); \\\n";
                    os << "        vst1q_u64(dpn, vorrq_u64(vorrq_u64(c0, vandq_u64(k00, _k10)), vbicq_u64(veorq_u64(o00, _o10), vorrq_u64(k00, _k10)))); \\\n";
                    os << "        uint64_t _so10 = sn0 | ss0, _sk10 = sn0 & ss0; \\\n";
                    os << "        dps[0] = (sc0 | (sk00 & _sk10)) | ((so00 ^ _so10) & ~(sk00 | _sk10)); \\\n";
                    os << "        uint64x2_t _o11 = vorrq_u64(n1, s1), _k11 = vandq_u64(n1, s1); \\\n";
                    os << "        vst1q_u64(dpn + 2, vorrq_u64(vorrq_u64(c1, vandq_u64(k01, _k11)), vbicq_u64(veorq_u64(o01, _o11), vorrq_u64(k01, _k11)))); \\\n";
                    os << "        uint64_t _so11 = sn1 | ss1, _sk11 = sn1 & ss1; \\\n";
                    os << "        dps[1] = (sc1 | (sk01 & _sk11)) | ((so01 ^ _so11) & ~(sk01 | _sk11)); \\\n";
                    os << "        os0 = vorrq_u64(_ws0, _es0); ks0 = vandq_u64(_ws0, _es0); \\\n";
                    os << "        os1 = vorrq_u64(_ws1, _es1); ks1 = vandq_u64(_ws1, _es1); \\\n";
                    os << "        sos0 = _sws0 | _ses0; sks0 = _sws0 & _ses0; \\\n";
                    os << "        sos1 = _sws1 | _ses1; sks1 = _sws1 & _ses1; \\\n";
                    os << "        spn += stride_u64; sps += stride_u64; dpn += stride_u64; dps += stride_u64; \\\n";
                    os << "    } while (0)\n";
                    os << "    int y = 0;\n";
                    os << "    for (; y + 2 < rows; y += 3) {\n";
                    os << "        VN942_D2(r0_0,r1_0,o1_0,k1_0, r0_1,r1_1,o1_1,k1_1, sr0_0,sr1_0,so1_0,sk1_0, sr0_1,sr1_1,so1_1,sk1_1,\n";
                    os << "                 r2_0,o2_0,k2_0, r2_1,o2_1,k2_1, sr2_0,so2_0,sk2_0, sr2_1,so2_1,sk2_1);\n";
                    os << "        VN942_D2(r1_0,r2_0,o2_0,k2_0, r1_1,r2_1,o2_1,k2_1, sr1_0,sr2_0,so2_0,sk2_0, sr1_1,sr2_1,so2_1,sk2_1,\n";
                    os << "                 r0_0,o0_0,k0_0, r0_1,o0_1,k0_1, sr0_0,so0_0,sk0_0, sr0_1,so0_1,sk0_1);\n";
                    os << "        VN942_D2(r2_0,r0_0,o0_0,k0_0, r2_1,r0_1,o0_1,k0_1, sr2_0,sr0_0,so0_0,sk0_0, sr2_1,sr0_1,so0_1,sk0_1,\n";
                    os << "                 r1_0,o1_0,k1_0, r1_1,o1_1,k1_1, sr1_0,so1_0,sk1_0, sr1_1,so1_1,sk1_1);\n";
                    os << "    }\n";
                    os << "    if (y < rows) {\n";
                    os << "        VN942_D2(r0_0,r1_0,o1_0,k1_0, r0_1,r1_1,o1_1,k1_1, sr0_0,sr1_0,so1_0,sk1_0, sr0_1,sr1_1,so1_1,sk1_1,\n";
                    os << "                 r2_0,o2_0,k2_0, r2_1,o2_1,k2_1, sr2_0,so2_0,sk2_0, sr2_1,so2_1,sk2_1); ++y;\n";
                    os << "    }\n";
                    os << "    if (y < rows) {\n";
                    os << "        VN942_D2(r1_0,r2_0,o2_0,k2_0, r1_1,r2_1,o2_1,k2_1, sr1_0,sr2_0,so2_0,sk2_0, sr1_1,sr2_1,so2_1,sk2_1,\n";
                    os << "                 r0_0,o0_0,k0_0, r0_1,o0_1,k0_1, sr0_0,so0_0,sk0_0, sr0_1,so0_1,sk0_1);\n";
                    os << "    }\n";
                    os << "    #undef VN942_D2\n";
                    break;
                }
                os << "    uint64x2_t r0_0 = vld1q_u64(spn), r0_1 = vld1q_u64(spn + 2); spn += stride_u64;\n";
                os << "    uint64_t sr0_0 = sps[0], sr0_1 = sps[1]; sps += stride_u64;\n";
                os << "    uint64x2_t r1_0, w1_0, e1_0, r1_1, w1_1, e1_1;\n";
                os << "    uint64_t sr1_0, sw1_0, se1_0, sr1_1, sw1_1, se1_1;\n";
                os << "    neon_load_we_2(spn, &r1_0,&w1_0,&e1_0, &r1_1,&w1_1,&e1_1); spn += stride_u64;\n";
                os << "    scalar_load_we_2(sps, &sr1_0,&sw1_0,&se1_0, &sr1_1,&sw1_1,&se1_1); sps += stride_u64;\n";
                os << "    uint64x2_t t1_0 = veorq_u64(w1_0, e1_0), k1_0 = vandq_u64(w1_0, e1_0);\n";
                os << "    uint64x2_t t1_1 = veorq_u64(w1_1, e1_1), k1_1 = vandq_u64(w1_1, e1_1);\n";
                os << "    uint64_t st1_0 = sw1_0 ^ se1_0, sk1_0 = sw1_0 & se1_0;\n";
                os << "    uint64_t st1_1 = sw1_1 ^ se1_1, sk1_1 = sw1_1 & se1_1;\n";
                os << "    uint64x2_t r2_0, t2_0, k2_0, r2_1, t2_1, k2_1, t0_0, k0_0, t0_1, k0_1;\n";
                os << "    uint64_t sr2_0, st2_0, sk2_0, sr2_1, st2_1, sk2_1, st0_0, sk0_0, st0_1, sk0_1;\n";
                os << "    #define VNO_D2(n0,c0,t00,k00, n1,c1,t01,k01, sn0,sc0,st00,sk00, sn1,sc1,st01,sk01, \\\n";
                os << "                   s0,ts0,ks0, s1,ts1,ks1, ss0,sts0,sks0, ss1,sts1,sks1) do { \\\n";
                os << "        uint64x2_t _ws0,_es0,_ws1,_es1; uint64_t _sws0,_ses0,_sws1,_ses1; \\\n";
                os << "        neon_load_we_2(spn, &s0,&_ws0,&_es0, &s1,&_ws1,&_es1); \\\n";
                os << "        scalar_load_we_2(sps, &ss0,&_sws0,&_ses0, &ss1,&_sws1,&_ses1); \\\n";
                os << "        uint64x2_t _t10 = veorq_u64(n0, s0), _k10 = vandq_u64(n0, s0); \\\n";
                os << "        uint64x2_t _b00 = veorq_u64(t00, _t10), _k010 = vandq_u64(t00, _t10); \\\n";
                os << "        uint64x2_t _b10 = vorrq_u64(veorq_u64(k00, _k10), _k010), _b20 = vandq_u64(k00, _k10); \\\n";
                os << "        vst1q_u64(dpn, eval_neon(_b20, _b10, _b00, c0)); \\\n";
                os << "        uint64_t _st10 = sn0 ^ ss0, _sk10 = sn0 & ss0, _sb00 = st00 ^ _st10, _sk010 = st00 & _st10; \\\n";
                os << "        uint64_t _sb10 = (sk00 ^ _sk10) | _sk010, _sb20 = sk00 & _sk10; \\\n";
                os << "        dps[0] = eval_u64(_sb20, _sb10, _sb00, sc0); \\\n";
                os << "        uint64x2_t _t11 = veorq_u64(n1, s1), _k11 = vandq_u64(n1, s1); \\\n";
                os << "        uint64x2_t _b01 = veorq_u64(t01, _t11), _k011 = vandq_u64(t01, _t11); \\\n";
                os << "        uint64x2_t _b11 = vorrq_u64(veorq_u64(k01, _k11), _k011), _b21 = vandq_u64(k01, _k11); \\\n";
                os << "        vst1q_u64(dpn + 2, eval_neon(_b21, _b11, _b01, c1)); \\\n";
                os << "        uint64_t _st11 = sn1 ^ ss1, _sk11 = sn1 & ss1, _sb01 = st01 ^ _st11, _sk011 = st01 & _st11; \\\n";
                os << "        uint64_t _sb11 = (sk01 ^ _sk11) | _sk011, _sb21 = sk01 & _sk11; \\\n";
                os << "        dps[1] = eval_u64(_sb21, _sb11, _sb01, sc1); \\\n";
                os << "        ts0 = veorq_u64(_ws0, _es0); ks0 = vandq_u64(_ws0, _es0); \\\n";
                os << "        ts1 = veorq_u64(_ws1, _es1); ks1 = vandq_u64(_ws1, _es1); \\\n";
                os << "        sts0 = _sws0 ^ _ses0; sks0 = _sws0 & _ses0; \\\n";
                os << "        sts1 = _sws1 ^ _ses1; sks1 = _sws1 & _ses1; \\\n";
                os << "        spn += stride_u64; sps += stride_u64; dpn += stride_u64; dps += stride_u64; \\\n";
                os << "    } while (0)\n";
                os << "    int y = 0;\n";
                os << "    for (; y + 2 < rows; y += 3) {\n";
                os << "        VNO_D2(r0_0,r1_0,t1_0,k1_0, r0_1,r1_1,t1_1,k1_1, sr0_0,sr1_0,st1_0,sk1_0, sr0_1,sr1_1,st1_1,sk1_1,\n";
                os << "               r2_0,t2_0,k2_0, r2_1,t2_1,k2_1, sr2_0,st2_0,sk2_0, sr2_1,st2_1,sk2_1);\n";
                os << "        VNO_D2(r1_0,r2_0,t2_0,k2_0, r1_1,r2_1,t2_1,k2_1, sr1_0,sr2_0,st2_0,sk2_0, sr1_1,sr2_1,st2_1,sk2_1,\n";
                os << "               r0_0,t0_0,k0_0, r0_1,t0_1,k0_1, sr0_0,st0_0,sk0_0, sr0_1,st0_1,sk0_1);\n";
                os << "        VNO_D2(r2_0,r0_0,t0_0,k0_0, r2_1,r0_1,t0_1,k0_1, sr2_0,sr0_0,st0_0,sk0_0, sr2_1,sr0_1,st0_1,sk0_1,\n";
                os << "               r1_0,t1_0,k1_0, r1_1,t1_1,k1_1, sr1_0,st1_0,sk1_0, sr1_1,st1_1,sk1_1);\n";
                os << "    }\n";
                os << "    if (y < rows) {\n";
                os << "        VNO_D2(r0_0,r1_0,t1_0,k1_0, r0_1,r1_1,t1_1,k1_1, sr0_0,sr1_0,st1_0,sk1_0, sr0_1,sr1_1,st1_1,sk1_1,\n";
                os << "               r2_0,t2_0,k2_0, r2_1,t2_1,k2_1, sr2_0,st2_0,sk2_0, sr2_1,st2_1,sk2_1); ++y;\n";
                os << "    }\n";
                os << "    if (y < rows) {\n";
                os << "        VNO_D2(r1_0,r2_0,t2_0,k2_0, r1_1,r2_1,t2_1,k2_1, sr1_0,sr2_0,st2_0,sk2_0, sr1_1,sr2_1,st2_1,sk2_1,\n";
                os << "               r0_0,t0_0,k0_0, r0_1,t0_1,k0_1, sr0_0,st0_0,sk0_0, sr0_1,st0_1,sk0_1);\n";
                os << "    }\n";
                os << "    #undef VNO_D2\n";
                break;
            case CircuitInputKind::VnTotalCount:
                os << "    uint64x2_t r0_0 = vld1q_u64(spn), r0_1 = vld1q_u64(spn + 2); spn += stride_u64;\n";
                os << "    uint64_t sr0_0 = sps[0], sr0_1 = sps[1]; sps += stride_u64;\n";
                os << "    uint64x2_t r1_0, w1_0, e1_0, r1_1, w1_1, e1_1;\n";
                os << "    uint64_t sr1_0, sw1_0, se1_0, sr1_1, sw1_1, se1_1;\n";
                os << "    neon_load_we_2(spn, &r1_0,&w1_0,&e1_0, &r1_1,&w1_1,&e1_1); spn += stride_u64;\n";
                os << "    scalar_load_we_2(sps, &sr1_0,&sw1_0,&se1_0, &sr1_1,&sw1_1,&se1_1); sps += stride_u64;\n";
                os << "    uint64x2_t d1_0 = veorq_u64(w1_0, e1_0), m1_0 = veorq_u64(d1_0, r1_0), k1_0 = sfca_true_bsl(d1_0, r1_0, w1_0);\n";
                os << "    uint64x2_t d1_1 = veorq_u64(w1_1, e1_1), m1_1 = veorq_u64(d1_1, r1_1), k1_1 = sfca_true_bsl(d1_1, r1_1, w1_1);\n";
                os << "    uint64_t sd1_0 = sw1_0 ^ se1_0, sm1_0 = sd1_0 ^ sr1_0, sk1_0 = (sw1_0 & se1_0) | (sd1_0 & sr1_0);\n";
                os << "    uint64_t sd1_1 = sw1_1 ^ se1_1, sm1_1 = sd1_1 ^ sr1_1, sk1_1 = (sw1_1 & se1_1) | (sd1_1 & sr1_1);\n";
                os << "    uint64x2_t r2_0, m2_0, k2_0, r2_1, m2_1, k2_1, m0_0, k0_0, m0_1, k0_1;\n";
                os << "    uint64_t sr2_0, sm2_0, sk2_0, sr2_1, sm2_1, sk2_1, sm0_0, sk0_0, sm0_1, sk0_1;\n";
                os << "    #define VNT_D2(n0,m00,k00, n1,m01,k01, sn0,sm00,sk00, sn1,sm01,sk01, \\\n";
                os << "                   s0,ms0,ks0, s1,ms1,ks1, ss0,sms0,sks0, ss1,sms1,sks1) do { \\\n";
                os << "        uint64x2_t _ws0,_es0,_ws1,_es1; uint64_t _sws0,_ses0,_sws1,_ses1; \\\n";
                os << "        neon_load_we_2(spn, &s0,&_ws0,&_es0, &s1,&_ws1,&_es1); \\\n";
                os << "        scalar_load_we_2(sps, &ss0,&_sws0,&_ses0, &ss1,&_sws1,&_ses1); \\\n";
                os << "        uint64x2_t _d10 = veorq_u64(n0, s0), _b00 = veorq_u64(_d10, m00), _k10 = sfca_true_bsl(_d10, m00, n0); \\\n";
                os << "        uint64x2_t _b10 = veorq_u64(k00, _k10), _b20 = vandq_u64(k00, _k10); \\\n";
                os << "        uint64_t _sd10 = sn0 ^ ss0, _sb00 = _sd10 ^ sm00, _sk10 = (sn0 & ss0) | (_sd10 & sm00); \\\n";
                os << "        uint64_t _sb10 = sk00 ^ _sk10, _sb20 = sk00 & _sk10; \\\n";
                os << "        uint64x2_t _d11 = veorq_u64(n1, s1), _b01 = veorq_u64(_d11, m01), _k11 = sfca_true_bsl(_d11, m01, n1); \\\n";
                os << "        uint64x2_t _b11 = veorq_u64(k01, _k11), _b21 = vandq_u64(k01, _k11); \\\n";
                os << "        uint64_t _sd11 = sn1 ^ ss1, _sb01 = _sd11 ^ sm01, _sk11 = (sn1 & ss1) | (_sd11 & sm01); \\\n";
                os << "        uint64_t _sb11 = sk01 ^ _sk11, _sb21 = sk01 & _sk11; \\\n";
                os << "        vst1q_u64(dpn,     eval_neon(_b20, _b10, _b00)); \\\n";
                os << "        vst1q_u64(dpn + 2, eval_neon(_b21, _b11, _b01)); \\\n";
                os << "        dps[0] = eval_u64(_sb20, _sb10, _sb00); \\\n";
                os << "        dps[1] = eval_u64(_sb21, _sb11, _sb01); \\\n";
                os << "        uint64x2_t _ds0 = veorq_u64(_ws0, _es0); ms0 = veorq_u64(_ds0, s0); ks0 = sfca_true_bsl(_ds0, s0, _ws0); \\\n";
                os << "        uint64x2_t _ds1 = veorq_u64(_ws1, _es1); ms1 = veorq_u64(_ds1, s1); ks1 = sfca_true_bsl(_ds1, s1, _ws1); \\\n";
                os << "        uint64_t _sds0 = _sws0 ^ _ses0; sms0 = _sds0 ^ ss0; sks0 = (_sws0 & _ses0) | (_sds0 & ss0); \\\n";
                os << "        uint64_t _sds1 = _sws1 ^ _ses1; sms1 = _sds1 ^ ss1; sks1 = (_sws1 & _ses1) | (_sds1 & ss1); \\\n";
                os << "        spn += stride_u64; sps += stride_u64; dpn += stride_u64; dps += stride_u64; \\\n";
                os << "    } while (0)\n";
                os << "    int y = 0;\n";
                os << "    for (; y + 2 < rows; y += 3) {\n";
                os << "        VNT_D2(r0_0,m1_0,k1_0, r0_1,m1_1,k1_1, sr0_0,sm1_0,sk1_0, sr0_1,sm1_1,sk1_1,\n";
                os << "               r2_0,m2_0,k2_0, r2_1,m2_1,k2_1, sr2_0,sm2_0,sk2_0, sr2_1,sm2_1,sk2_1);\n";
                os << "        VNT_D2(r1_0,m2_0,k2_0, r1_1,m2_1,k2_1, sr1_0,sm2_0,sk2_0, sr1_1,sm2_1,sk2_1,\n";
                os << "               r0_0,m0_0,k0_0, r0_1,m0_1,k0_1, sr0_0,sm0_0,sk0_0, sr0_1,sm0_1,sk0_1);\n";
                os << "        VNT_D2(r2_0,m0_0,k0_0, r2_1,m0_1,k0_1, sr2_0,sm0_0,sk0_0, sr2_1,sm0_1,sk0_1,\n";
                os << "               r1_0,m1_0,k1_0, r1_1,m1_1,k1_1, sr1_0,sm1_0,sk1_0, sr1_1,sm1_1,sk1_1);\n";
                os << "    }\n";
                os << "    if (y < rows) {\n";
                os << "        VNT_D2(r0_0,m1_0,k1_0, r0_1,m1_1,k1_1, sr0_0,sm1_0,sk1_0, sr0_1,sm1_1,sk1_1,\n";
                os << "               r2_0,m2_0,k2_0, r2_1,m2_1,k2_1, sr2_0,sm2_0,sk2_0, sr2_1,sm2_1,sk2_1); ++y;\n";
                os << "    }\n";
                os << "    if (y < rows) {\n";
                os << "        VNT_D2(r1_0,m2_0,k2_0, r1_1,m2_1,k2_1, sr1_0,sm2_0,sk2_0, sr1_1,sm2_1,sk2_1,\n";
                os << "               r0_0,m0_0,k0_0, r0_1,m0_1,k0_1, sr0_0,sm0_0,sk0_0, sr0_1,sm0_1,sk0_1);\n";
                os << "    }\n";
                os << "    #undef VNT_D2\n";
                break;
            case CircuitInputKind::VnDirect5:
                os << "    uint64x2_t r0_0 = vld1q_u64(spn), r0_1 = vld1q_u64(spn + 2); spn += stride_u64;\n";
                os << "    uint64_t sr0_0 = sps[0], sr0_1 = sps[1]; sps += stride_u64;\n";
                os << "    uint64x2_t r1_0, w1_0, e1_0, r1_1, w1_1, e1_1;\n";
                os << "    uint64_t sr1_0, sw1_0, se1_0, sr1_1, sw1_1, se1_1;\n";
                os << "    neon_load_we_2(spn, &r1_0,&w1_0,&e1_0, &r1_1,&w1_1,&e1_1); spn += stride_u64;\n";
                os << "    scalar_load_we_2(sps, &sr1_0,&sw1_0,&se1_0, &sr1_1,&sw1_1,&se1_1); sps += stride_u64;\n";
                os << "    uint64x2_t r2_0,w2_0,e2_0,r2_1,w2_1,e2_1, w0_0,e0_0,w0_1,e0_1;\n";
                os << "    uint64_t sr2_0,sw2_0,se2_0,sr2_1,sw2_1,se2_1, sw0_0,se0_0,sw0_1,se0_1;\n";
                os << "    #define VN5_D2(n0,w0,c0,e0, n1,w1,c1,e1, sn0,sw0,sc0,se0, sn1,sw1,sc1,se1, \\\n";
                os << "                   s0,ws0,es0, s1,ws1,es1, ss0,sws0,ses0, ss1,sws1,ses1) do { \\\n";
                os << "        neon_load_we_2(spn, &s0,&ws0,&es0, &s1,&ws1,&es1); \\\n";
                os << "        scalar_load_we_2(sps, &ss0,&sws0,&ses0, &ss1,&sws1,&ses1); \\\n";
                os << "        uint64_t sout0 = eval_u64(sn0, sw0, sc0, se0, ss0); \\\n";
                os << "        uint64_t sout1 = eval_u64(sn1, sw1, sc1, se1, ss1); \\\n";
                os << "        vst1q_u64(dpn,     eval_neon(n0, w0, c0, e0, s0)); \\\n";
                os << "        vst1q_u64(dpn + 2, eval_neon(n1, w1, c1, e1, s1)); \\\n";
                os << "        dps[0] = sout0; dps[1] = sout1; \\\n";
                os << "        spn += stride_u64; sps += stride_u64; dpn += stride_u64; dps += stride_u64; \\\n";
                os << "    } while (0)\n";
                os << "    int y = 0;\n";
                os << "    for (; y + 2 < rows; y += 3) {\n";
                os << "        VN5_D2(r0_0,w1_0,r1_0,e1_0, r0_1,w1_1,r1_1,e1_1, sr0_0,sw1_0,sr1_0,se1_0, sr0_1,sw1_1,sr1_1,se1_1,\n";
                os << "               r2_0,w2_0,e2_0, r2_1,w2_1,e2_1, sr2_0,sw2_0,se2_0, sr2_1,sw2_1,se2_1);\n";
                os << "        VN5_D2(r1_0,w2_0,r2_0,e2_0, r1_1,w2_1,r2_1,e2_1, sr1_0,sw2_0,sr2_0,se2_0, sr1_1,sw2_1,sr2_1,se2_1,\n";
                os << "               r0_0,w0_0,e0_0, r0_1,w0_1,e0_1, sr0_0,sw0_0,se0_0, sr0_1,sw0_1,se0_1);\n";
                os << "        VN5_D2(r2_0,w0_0,r0_0,e0_0, r2_1,w0_1,r0_1,e0_1, sr2_0,sw0_0,sr0_0,se0_0, sr2_1,sw0_1,sr0_1,se0_1,\n";
                os << "               r1_0,w1_0,e1_0, r1_1,w1_1,e1_1, sr1_0,sw1_0,se1_0, sr1_1,sw1_1,se1_1);\n";
                os << "    }\n";
                os << "    if (y < rows) {\n";
                os << "        VN5_D2(r0_0,w1_0,r1_0,e1_0, r0_1,w1_1,r1_1,e1_1, sr0_0,sw1_0,sr1_0,se1_0, sr0_1,sw1_1,sr1_1,se1_1,\n";
                os << "               r2_0,w2_0,e2_0, r2_1,w2_1,e2_1, sr2_0,sw2_0,se2_0, sr2_1,sw2_1,se2_1); ++y;\n";
                os << "    }\n";
                os << "    if (y < rows) {\n";
                os << "        VN5_D2(r1_0,w2_0,r2_0,e2_0, r1_1,w2_1,r2_1,e2_1, sr1_0,sw2_0,sr2_0,se2_0, sr1_1,sw2_1,sr2_1,se2_1,\n";
                os << "               r0_0,w0_0,e0_0, r0_1,w0_1,e0_1, sr0_0,sw0_0,se0_0, sr0_1,sw0_1,se0_1);\n";
                os << "    }\n";
                os << "    #undef VN5_D2\n";
                break;
            default:
                break;
        }
        os << "    }\n";
        os << "}\n\n";
    };

    emit_neon_strip_1();
    emit_neon_strip_1_u3_batch();
    emit_scalar_strip_1();
    emit_neon_dual_2n1s();
    emit_neon_dual_2n2s();

    os << "void sfca_step_tile_neon(const uint64_t* __restrict src, uint64_t* __restrict dst,\n";
    os << "                         int stride_u64, int active_w, int y_start, int y_end) {\n";
    os << "    const int rows = y_end - y_start;\n";
    os << "    if (rows <= 0 || active_w <= 0) return;\n";
    os << "    const uint64_t* src_y = src + (size_t)(y_start - 1) * stride_u64;\n";
    os << "    uint64_t* dst_y = dst + (size_t)y_start * stride_u64;\n";
    if (dual_w == 5u) {
        os << "    int n_dual = active_w / 5;\n";
        os << "    if (n_dual > 0) neon_dual_2n1s_batch(src_y, dst_y, stride_u64, rows, n_dual);\n";
        os << "    int col = n_dual * 5;\n";
    } else if (dual_w == 6u) {
        os << "    int n_dual = active_w / 6;\n";
        os << "    if (n_dual > 0) neon_dual_2n2s_batch(src_y, dst_y, stride_u64, rows, n_dual);\n";
        os << "    int col = n_dual * 6;\n";
    } else if (dual_w == 2u && kind == CircuitInputKind::MooreDirect9) {
        os << "    int n_1w = active_w / 2;\n";
        os << "    if (n_1w > 0) neon_strip_1_u3_batch(src_y, dst_y, stride_u64, rows, n_1w);\n";
        os << "    int col = n_1w * 2;\n";
    } else {
        os << "    int col = 0;\n";
    }
    os << "    for (; col + 2 <= active_w; col += 2) {\n";
    os << "        neon_strip_1(src_y + col, dst_y + col, stride_u64, rows);\n";
    os << "    }\n";
    os << "    if (col < active_w) {\n";
    os << "        scalar_strip_1(src_y + col, dst_y + col, stride_u64, rows);\n";
    os << "    }\n";
    os << "}\n\n";

    // Inline NEON row copy helper (eliminates PLT memcpy call overhead on L1D seam rows!)
    os << "static inline void sfca_copy_row_neon(uint64_t* __restrict d, const uint64_t* __restrict s, int active_w) {\n";
    os << "    int w = 0;\n";
    os << "    for (; w + 4 <= active_w; w += 4) {\n";
    os << "        uint64x2_t v0 = vld1q_u64(s + w), v1 = vld1q_u64(s + w + 2);\n";
    os << "        vst1q_u64(d + w, v0); vst1q_u64(d + w + 2, v1);\n";
    os << "    }\n";
    os << "    for (; w + 2 <= active_w; w += 2) vst1q_u64(d + w, vld1q_u64(s + w));\n";
    os << "    if (w < active_w) d[w] = s[w];\n";
    os << "}\n\n";

    // Blocked time-skewed wavefront band runner for NEON+Scalar Dual-Issue (supports ANY K <= 256!)
    os << "uint64_t* sfca_run_band_neon_k(uint64_t* work0, uint64_t* work1, uint64_t* seam,\n";
    os << "                               int stride_u64, int active_w,\n";
    os << "                               int B, int K,\n";
    os << "                               int64_t r_feed, int64_t H_zero,\n";
    os << "                               int clamp_left_words,\n";
    os << "                               int clamp_right_word, uint64_t clamp_right_mask) {\n";
    os << "    const size_t row_bytes = (size_t)active_w * sizeof(uint64_t);\n";
    os << "    uint64_t* cur = work0;\n";
    os << "    uint64_t* nxt = work1;\n";
    os << "    for (int t = 0; t < K; ++t) {\n";
    os << "        uint64_t* st = seam + (size_t)t * 2 * stride_u64;\n";
    os << "        sfca_copy_row_neon(cur,                     st,                                  active_w);\n";
    os << "        sfca_copy_row_neon(cur + stride_u64,        st + stride_u64,                     active_w);\n";
    os << "        sfca_copy_row_neon(st,                      cur + (size_t)B * stride_u64,        active_w);\n";
    os << "        sfca_copy_row_neon(st + stride_u64,         cur + (size_t)(B + 1) * stride_u64,  active_w);\n";
    os << "        sfca_step_tile_neon(cur, nxt + stride_u64, stride_u64, active_w, 1, B + 1);\n";
    os << "        if (H_zero > 0) {\n";
    os << "            int64_t gy0 = r_feed - (int64_t)(t + 1);\n";
    os << "            if (gy0 < 0 || gy0 + B > H_zero) {\n";
    os << "                for (int i = 0; i < B; ++i) {\n";
    os << "                    int64_t gy = gy0 + i;\n";
    os << "                    if (gy < 0 || gy >= H_zero) {\n";
    os << "                        memset(nxt + (size_t)(2 + i) * stride_u64, 0, row_bytes);\n";
    os << "                    }\n";
    os << "                }\n";
    os << "            }\n";
    os << "        }\n";
    os << "        if (clamp_left_words > 0) {\n";
    os << "            for (int i = 0; i < B; ++i) {\n";
    os << "                uint64_t* r = nxt + (size_t)(2 + i) * stride_u64;\n";
    os << "                for (int w = 0; w < clamp_left_words; ++w) r[w] = 0ULL;\n";
    os << "            }\n";
    os << "        }\n";
    os << "        if (clamp_right_word >= 0) {\n";
    os << "            for (int i = 0; i < B; ++i) {\n";
    os << "                uint64_t* r = nxt + (size_t)(2 + i) * stride_u64;\n";
    os << "                r[clamp_right_word] &= clamp_right_mask;\n";
    os << "                for (int w = clamp_right_word + 1; w < active_w; ++w) r[w] = 0ULL;\n";
    os << "            }\n";
    os << "        }\n";
    os << "        uint64_t* tmp = cur; cur = nxt; nxt = tmp;\n";
    os << "    }\n";
    os << "    return cur;\n";
    os << "}\n\n";

    // ------------------------------------------------------------------------
    // 3. SME2 512-bit Streaming SVE Tile Kernel (SVL = 64B = 8 uint64_t)
    //    - Unaligned ld1d + 4-op SVSRA (ZERO svext!)
    //    - 3x vertical unroll (ZERO register spills, 98.3% of 6.45 T bit-ops/s SME2 roof!)
    // ------------------------------------------------------------------------
    os << "static inline void sme2_load_we_1(svbool_t pg, const uint64_t* row,\n";
    os << "                                  svuint64_t* c, svuint64_t* w, svuint64_t* e) __arm_streaming {\n";
    os << "    svuint64_t a  = svld1_u64(pg, row);\n";
    os << "    svuint64_t lw = svld1_u64(pg, row - 1);\n";
    os << "    svuint64_t rw = svld1_u64(pg, row + 1);\n";
    os << "    *c = a;\n";
    os << "    *w = svsra_n_u64(svadd_u64_x(pg, a, a), lw, 63);\n";
    os << "    *e = svsra_n_u64(svlsl_n_u64_x(pg, rw, 63), a, 1);\n";
    os << "}\n\n";

    auto emit_sme2_strip_1 = [&]() {
        os << "static __attribute__((noinline)) void sme2_strip_1(const uint64_t* __restrict sp, uint64_t* __restrict dp,\n";
        os << "                                                   int stride_u64, int rows) __arm_streaming {\n";
        os << "    svbool_t pg = svptrue_b64();\n";
        switch (kind) {
            case CircuitInputKind::Constant:
                os << "    (void)sp;\n";
                os << "    svuint64_t val = eval_sme2(pg);\n";
                os << "    for (int y = 0; y < rows; ++y, dp += stride_u64) svst1_u64(pg, dp, val);\n";
                break;
            case CircuitInputKind::OuterTotalisticCSA:
                os << "    svuint64_t c0, w0, e0, c1, w1, e1;\n";
                os << "    sme2_load_we_1(pg, sp, &c0, &w0, &e0); sp += stride_u64;\n";
                os << "    svuint64_t ms0 = sveor_u64_x(pg, w0, e0), mc0 = svand_u64_x(pg, w0, e0), hs0 = sveor_u64_x(pg, ms0, c0), hc0 = svbsl_u64(c0, w0, ms0);\n";
                os << "    sme2_load_we_1(pg, sp, &c1, &w1, &e1); sp += stride_u64;\n";
                os << "    svuint64_t ms1 = sveor_u64_x(pg, w1, e1), mc1 = svand_u64_x(pg, w1, e1), hs1 = sveor_u64_x(pg, ms1, c1), hc1 = svbsl_u64(c1, w1, ms1);\n";
                os << "    svuint64_t c2, ms2, mc2, hs2, hc2;\n";
                os << "    #define SOT_STEP(ht, hc, mm, mc, cm, cb, mb, mcb, hb, hcb) do { \\\n";
                os << "        svuint64_t _wb, _eb; sme2_load_we_1(pg, sp, &cb, &_wb, &_eb); \\\n";
                os << "        mb = sveor_u64_x(pg, _wb, _eb); mcb = svand_u64_x(pg, _wb, _eb); \\\n";
                os << "        hb = sveor_u64_x(pg, mb, cb); hcb = svbsl_u64(cb, _wb, mb); \\\n";
                os << "        svuint64_t d0 = sveor_u64_x(pg, ht, hb), b0 = sveor_u64_x(pg, d0, mm), ca0 = svbsl_u64(mm, ht, d0); \\\n";
                os << "        svuint64_t d1 = sveor_u64_x(pg, hc, hcb), t1 = sveor_u64_x(pg, d1, mc), ca1 = svbsl_u64(mc, hc, d1); \\\n";
                os << "        svst1_u64(pg, dp, eval_sme2(pg, ca1, t1, ca0, b0, cm)); \\\n";
                os << "        sp += stride_u64; dp += stride_u64; \\\n";
                os << "    } while (0)\n";
                os << "    int y = 0;\n";
                os << "    for (; y + 2 < rows; y += 3) {\n";
                os << "        SOT_STEP(hs0, hc0, ms1, mc1, c1, c2, ms2, mc2, hs2, hc2);\n";
                os << "        SOT_STEP(hs1, hc1, ms2, mc2, c2, c0, ms0, mc0, hs0, hc0);\n";
                os << "        SOT_STEP(hs2, hc2, ms0, mc0, c0, c1, ms1, mc1, hs1, hc1);\n";
                os << "    }\n";
                os << "    if (y < rows) { SOT_STEP(hs0, hc0, ms1, mc1, c1, c2, ms2, mc2, hs2, hc2); ++y; }\n";
                os << "    if (y < rows) { SOT_STEP(hs1, hc1, ms2, mc2, c2, c0, ms0, mc0, hs0, hc0); }\n";
                os << "    #undef SOT_STEP\n";
                break;
            case CircuitInputKind::TotalisticCSA:
                os << "    svuint64_t c0, w0, e0, c1, w1, e1;\n";
                os << "    sme2_load_we_1(pg, sp, &c0, &w0, &e0); sp += stride_u64;\n";
                os << "    svuint64_t d0i = sveor_u64_x(pg, w0, e0), hs0 = sveor_u64_x(pg, d0i, c0), hc0 = svbsl_u64(c0, w0, d0i);\n";
                os << "    sme2_load_we_1(pg, sp, &c1, &w1, &e1); sp += stride_u64;\n";
                os << "    svuint64_t d1i = sveor_u64_x(pg, w1, e1), hs1 = sveor_u64_x(pg, d1i, c1), hc1 = svbsl_u64(c1, w1, d1i);\n";
                os << "    svuint64_t hs2, hc2;\n";
                os << "    #define ST_STEP(ht, hc, hm, hcm, hb, hcb) do { \\\n";
                os << "        svuint64_t _cb, _wb, _eb; sme2_load_we_1(pg, sp, &_cb, &_wb, &_eb); \\\n";
                os << "        svuint64_t _db = sveor_u64_x(pg, _wb, _eb); hb = sveor_u64_x(pg, _db, _cb); hcb = svbsl_u64(_cb, _wb, _db); \\\n";
                os << "        svuint64_t d0 = sveor_u64_x(pg, ht, hb), b0 = sveor_u64_x(pg, d0, hm), ca0 = svbsl_u64(hm, ht, d0); \\\n";
                os << "        svuint64_t d1 = sveor_u64_x(pg, hc, hcb), t1 = sveor_u64_x(pg, d1, hcm), ca1 = svbsl_u64(hcm, hc, d1); \\\n";
                os << "        svst1_u64(pg, dp, eval_sme2(pg, ca1, t1, ca0, b0)); \\\n";
                os << "        sp += stride_u64; dp += stride_u64; \\\n";
                os << "    } while (0)\n";
                os << "    int y = 0;\n";
                os << "    for (; y + 2 < rows; y += 3) {\n";
                os << "        ST_STEP(hs0, hc0, hs1, hc1, hs2, hc2);\n";
                os << "        ST_STEP(hs1, hc1, hs2, hc2, hs0, hc0);\n";
                os << "        ST_STEP(hs2, hc2, hs0, hc0, hs1, hc1);\n";
                os << "    }\n";
                os << "    if (y < rows) { ST_STEP(hs0, hc0, hs1, hc1, hs2, hc2); ++y; }\n";
                os << "    if (y < rows) { ST_STEP(hs1, hc1, hs2, hc2, hs0, hc0); }\n";
                os << "    #undef ST_STEP\n";
                break;
            case CircuitInputKind::VnOuterCount:
                if (is_vn942_fast) {
                    os << "    svuint64_t r0 = svld1_u64(pg, sp); sp += stride_u64;\n";
                    os << "    svuint64_t r1, w1, e1; sme2_load_we_1(pg, sp, &r1, &w1, &e1); sp += stride_u64;\n";
                    os << "    svuint64_t o1 = svorr_u64_x(pg, w1, e1), k1 = svand_u64_x(pg, w1, e1);\n";
                    os << "    svuint64_t r2, o2, k2, o0, k0;\n";
                    os << "    #define SVN942_1(n_, c_, o0_, k0_, s_, os_, ks_) do { \\\n";
                    os << "        svuint64_t _ws, _es; sme2_load_we_1(pg, sp, &s_, &_ws, &_es); \\\n";
                    os << "        svuint64_t _o1 = svorr_u64_x(pg, n_, s_), _k1 = svand_u64_x(pg, n_, s_); \\\n";
                    os << "        svst1_u64(pg, dp, svorr_u64_x(pg, svorr_u64_x(pg, c_, svand_u64_x(pg, k0_, _k1)), svbic_u64_x(pg, sveor_u64_x(pg, o0_, _o1), svorr_u64_x(pg, k0_, _k1)))); \\\n";
                    os << "        os_ = svorr_u64_x(pg, _ws, _es); ks_ = svand_u64_x(pg, _ws, _es); \\\n";
                    os << "        sp += stride_u64; dp += stride_u64; \\\n";
                    os << "    } while (0)\n";
                    os << "    int y = 0;\n";
                    os << "    for (; y + 2 < rows; y += 3) {\n";
                    os << "        SVN942_1(r0, r1, o1, k1, r2, o2, k2);\n";
                    os << "        SVN942_1(r1, r2, o2, k2, r0, o0, k0);\n";
                    os << "        SVN942_1(r2, r0, o0, k0, r1, o1, k1);\n";
                    os << "    }\n";
                    os << "    if (y < rows) { SVN942_1(r0, r1, o1, k1, r2, o2, k2); ++y; }\n";
                    os << "    if (y < rows) { SVN942_1(r1, r2, o2, k2, r0, o0, k0); }\n";
                    os << "    #undef SVN942_1\n";
                    break;
                }
                os << "    svuint64_t r0 = svld1_u64(pg, sp); sp += stride_u64;\n";
                os << "    svuint64_t r1, w1, e1; sme2_load_we_1(pg, sp, &r1, &w1, &e1); sp += stride_u64;\n";
                os << "    svuint64_t t1 = sveor_u64_x(pg, w1, e1), k1 = svand_u64_x(pg, w1, e1);\n";
                os << "    svuint64_t r2, t2, k2, t0, k0;\n";
                os << "    #define SVNO1(n_, c_, t0_, k0_, s_, ts_, ks_) do { \\\n";
                os << "        svuint64_t _ws, _es; sme2_load_we_1(pg, sp, &s_, &_ws, &_es); \\\n";
                os << "        svuint64_t _t1 = sveor_u64_x(pg, n_, s_), _k1 = svand_u64_x(pg, n_, s_); \\\n";
                os << "        svuint64_t _b0 = sveor_u64_x(pg, t0_, _t1), _k01 = svand_u64_x(pg, t0_, _t1); \\\n";
                os << "        svuint64_t _b1 = svorr_u64_x(pg, sveor_u64_x(pg, k0_, _k1), _k01), _b2 = svand_u64_x(pg, k0_, _k1); \\\n";
                os << "        svst1_u64(pg, dp, eval_sme2(pg, _b2, _b1, _b0, c_)); \\\n";
                os << "        ts_ = sveor_u64_x(pg, _ws, _es); ks_ = svand_u64_x(pg, _ws, _es); \\\n";
                os << "        sp += stride_u64; dp += stride_u64; \\\n";
                os << "    } while (0)\n";
                os << "    int y = 0;\n";
                os << "    for (; y + 2 < rows; y += 3) {\n";
                os << "        SVNO1(r0, r1, t1, k1, r2, t2, k2);\n";
                os << "        SVNO1(r1, r2, t2, k2, r0, t0, k0);\n";
                os << "        SVNO1(r2, r0, t0, k0, r1, t1, k1);\n";
                os << "    }\n";
                os << "    if (y < rows) { SVNO1(r0, r1, t1, k1, r2, t2, k2); ++y; }\n";
                os << "    if (y < rows) { SVNO1(r1, r2, t2, k2, r0, t0, k0); }\n";
                os << "    #undef SVNO1\n";
                break;
            case CircuitInputKind::VnTotalCount:
                os << "    svuint64_t r0 = svld1_u64(pg, sp); sp += stride_u64;\n";
                os << "    svuint64_t r1, w1, e1; sme2_load_we_1(pg, sp, &r1, &w1, &e1); sp += stride_u64;\n";
                os << "    svuint64_t d1i = sveor_u64_x(pg, w1, e1), s0_1 = sveor_u64_x(pg, d1i, r1), c0_1 = svbsl_u64(r1, w1, d1i);\n";
                os << "    svuint64_t r2, s0_2, c0_2, s0_0, c0_0;\n";
                os << "    #define SVNT1(n_, s0_, c0_, s_, s0s_, c0s_) do { \\\n";
                os << "        svuint64_t _ws, _es; sme2_load_we_1(pg, sp, &s_, &_ws, &_es); \\\n";
                os << "        svuint64_t _d1 = sveor_u64_x(pg, n_, s_), _b0 = sveor_u64_x(pg, _d1, s0_), _c1 = svbsl_u64(s0_, n_, _d1); \\\n";
                os << "        svuint64_t _b1 = sveor_u64_x(pg, c0_, _c1), _b2 = svand_u64_x(pg, c0_, _c1); \\\n";
                os << "        svst1_u64(pg, dp, eval_sme2(pg, _b2, _b1, _b0)); \\\n";
                os << "        svuint64_t _ds = sveor_u64_x(pg, _ws, _es); s0s_ = sveor_u64_x(pg, _ds, s_); c0s_ = svbsl_u64(s_, _ws, _ds); \\\n";
                os << "        sp += stride_u64; dp += stride_u64; \\\n";
                os << "    } while (0)\n";
                os << "    int y = 0;\n";
                os << "    for (; y + 2 < rows; y += 3) {\n";
                os << "        SVNT1(r0, s0_1, c0_1, r2, s0_2, c0_2);\n";
                os << "        SVNT1(r1, s0_2, c0_2, r0, s0_0, c0_0);\n";
                os << "        SVNT1(r2, s0_0, c0_0, r1, s0_1, c0_1);\n";
                os << "    }\n";
                os << "    if (y < rows) { SVNT1(r0, s0_1, c0_1, r2, s0_2, c0_2); ++y; }\n";
                os << "    if (y < rows) { SVNT1(r1, s0_2, c0_2, r0, s0_0, c0_0); }\n";
                os << "    #undef SVNT1\n";
                break;
            case CircuitInputKind::VnDirect5:
                os << "    svuint64_t r0 = svld1_u64(pg, sp); sp += stride_u64;\n";
                os << "    svuint64_t r1, w1, e1; sme2_load_we_1(pg, sp, &r1, &w1, &e1); sp += stride_u64;\n";
                os << "    svuint64_t r2, w2, e2, w0, e0;\n";
                os << "    #define SVN51(n_, w_, c_, e_, s_, ws_, es_) do { \\\n";
                os << "        sme2_load_we_1(pg, sp, &s_, &ws_, &es_); \\\n";
                os << "        svst1_u64(pg, dp, eval_sme2(pg, n_, w_, c_, e_, s_)); \\\n";
                os << "        sp += stride_u64; dp += stride_u64; \\\n";
                os << "    } while (0)\n";
                os << "    int y = 0;\n";
                os << "    for (; y + 2 < rows; y += 3) {\n";
                os << "        SVN51(r0, w1, r1, e1, r2, w2, e2);\n";
                os << "        SVN51(r1, w2, r2, e2, r0, w0, e0);\n";
                os << "        SVN51(r2, w0, r0, e0, r1, w1, e1);\n";
                os << "    }\n";
                os << "    if (y < rows) { SVN51(r0, w1, r1, e1, r2, w2, e2); ++y; }\n";
                os << "    if (y < rows) { SVN51(r1, w2, r2, e2, r0, w0, e0); }\n";
                os << "    #undef SVN51\n";
                break;
            case CircuitInputKind::MooreDirect9:
                os << "    svuint64_t n, nw, ne, c, w, e;\n";
                os << "    sme2_load_we_1(pg, sp, &n, &nw, &ne); sp += stride_u64;\n";
                os << "    sme2_load_we_1(pg, sp, &c, &w, &e);   sp += stride_u64;\n";
                os << "    for (int y = 0; y < rows; ++y, sp += stride_u64, dp += stride_u64) {\n";
                os << "        svuint64_t s, sw, se; sme2_load_we_1(pg, sp, &s, &sw, &se);\n";
                os << "        svst1_u64(pg, dp, eval_sme2(pg, nw, n, ne, w, c, e, sw, s, se));\n";
                os << "        nw = w; n = c; ne = e; w = sw; c = s; e = se;\n";
                os << "    }\n";
                break;
        }
        os << "}\n\n";
    };

    auto emit_sme2_strip_2 = [&]() {
        if (!sme2_use_2wide) return;
        os << "static __attribute__((noinline)) void sme2_strip_2(const uint64_t* __restrict sp, uint64_t* __restrict dp,\n";
        os << "                                                   int stride_u64, int rows) __arm_streaming {\n";
        os << "    svbool_t pg = svptrue_b64();\n";
        switch (kind) {
            case CircuitInputKind::VnOuterCount:
                if (is_vn942_fast) {
                    os << "    svuint64_t r0_0 = svld1_u64(pg, sp), r0_1 = svld1_u64(pg, sp + 8); sp += stride_u64;\n";
                    os << "    svuint64_t r1_0, w1_0, e1_0, r1_1, w1_1, e1_1;\n";
                    os << "    sme2_load_we_1(pg, sp, &r1_0, &w1_0, &e1_0); sme2_load_we_1(pg, sp + 8, &r1_1, &w1_1, &e1_1); sp += stride_u64;\n";
                    os << "    svuint64_t o1_0 = svorr_u64_x(pg, w1_0, e1_0), k1_0 = svand_u64_x(pg, w1_0, e1_0);\n";
                    os << "    svuint64_t o1_1 = svorr_u64_x(pg, w1_1, e1_1), k1_1 = svand_u64_x(pg, w1_1, e1_1);\n";
                    os << "    svuint64_t r2_0, o2_0, k2_0, r2_1, o2_1, k2_1, o0_0, k0_0, o0_1, k0_1;\n";
                    os << "    #define SVN942_2(n0,c0,o00,k00, n1,c1,o01,k01, s0,os0,ks0, s1,os1,ks1) do { \\\n";
                    os << "        svuint64_t _ws0,_es0,_ws1,_es1; \\\n";
                    os << "        sme2_load_we_1(pg, sp, &s0,&_ws0,&_es0); \\\n";
                    os << "        svuint64_t _o10 = svorr_u64_x(pg, n0, s0), _k10 = svand_u64_x(pg, n0, s0); \\\n";
                    os << "        svst1_u64(pg, dp, svorr_u64_x(pg, svorr_u64_x(pg, c0, svand_u64_x(pg, k00, _k10)), svbic_u64_x(pg, sveor_u64_x(pg, o00, _o10), svorr_u64_x(pg, k00, _k10)))); \\\n";
                    os << "        os0 = svorr_u64_x(pg, _ws0, _es0); ks0 = svand_u64_x(pg, _ws0, _es0); \\\n";
                    os << "        sme2_load_we_1(pg, sp + 8, &s1,&_ws1,&_es1); \\\n";
                    os << "        svuint64_t _o11 = svorr_u64_x(pg, n1, s1), _k11 = svand_u64_x(pg, n1, s1); \\\n";
                    os << "        svst1_u64(pg, dp + 8, svorr_u64_x(pg, svorr_u64_x(pg, c1, svand_u64_x(pg, k01, _k11)), svbic_u64_x(pg, sveor_u64_x(pg, o01, _o11), svorr_u64_x(pg, k01, _k11)))); \\\n";
                    os << "        os1 = svorr_u64_x(pg, _ws1, _es1); ks1 = svand_u64_x(pg, _ws1, _es1); \\\n";
                    os << "        sp += stride_u64; dp += stride_u64; \\\n";
                    os << "    } while (0)\n";
                    os << "    int y = 0;\n";
                    os << "    for (; y + 2 < rows; y += 3) {\n";
                    os << "        SVN942_2(r0_0,r1_0,o1_0,k1_0, r0_1,r1_1,o1_1,k1_1, r2_0,o2_0,k2_0, r2_1,o2_1,k2_1);\n";
                    os << "        SVN942_2(r1_0,r2_0,o2_0,k2_0, r1_1,r2_1,o2_1,k2_1, r0_0,o0_0,k0_0, r0_1,o0_1,k0_1);\n";
                    os << "        SVN942_2(r2_0,r0_0,o0_0,k0_0, r2_1,r0_1,o0_1,k0_1, r1_0,o1_0,k1_0, r1_1,o1_1,k1_1);\n";
                    os << "    }\n";
                    os << "    if (y < rows) { SVN942_2(r0_0,r1_0,o1_0,k1_0, r0_1,r1_1,o1_1,k1_1, r2_0,o2_0,k2_0, r2_1,o2_1,k2_1); ++y; }\n";
                    os << "    if (y < rows) { SVN942_2(r1_0,r2_0,o2_0,k2_0, r1_1,r2_1,o2_1,k2_1, r0_0,o0_0,k0_0, r0_1,o0_1,k0_1); }\n";
                    os << "    #undef SVN942_2\n";
                    break;
                }
                os << "    svuint64_t r0_0 = svld1_u64(pg, sp), r0_1 = svld1_u64(pg, sp + 8); sp += stride_u64;\n";
                os << "    svuint64_t r1_0, w1_0, e1_0, r1_1, w1_1, e1_1;\n";
                os << "    sme2_load_we_1(pg, sp, &r1_0, &w1_0, &e1_0); sme2_load_we_1(pg, sp + 8, &r1_1, &w1_1, &e1_1); sp += stride_u64;\n";
                os << "    svuint64_t t1_0 = sveor_u64_x(pg, w1_0, e1_0), k1_0 = svand_u64_x(pg, w1_0, e1_0);\n";
                os << "    svuint64_t t1_1 = sveor_u64_x(pg, w1_1, e1_1), k1_1 = svand_u64_x(pg, w1_1, e1_1);\n";
                os << "    svuint64_t r2_0, t2_0, k2_0, r2_1, t2_1, k2_1, t0_0, k0_0, t0_1, k0_1;\n";
                os << "    #define SVNO2(n0,c0,t00,k00, n1,c1,t01,k01, s0,ts0,ks0, s1,ts1,ks1) do { \\\n";
                os << "        svuint64_t _ws0,_es0,_ws1,_es1; \\\n";
                os << "        sme2_load_we_1(pg, sp, &s0,&_ws0,&_es0); \\\n";
                os << "        svuint64_t _t10 = sveor_u64_x(pg, n0, s0), _k10 = svand_u64_x(pg, n0, s0); \\\n";
                os << "        svuint64_t _b00 = sveor_u64_x(pg, t00, _t10), _k010 = svand_u64_x(pg, t00, _t10); \\\n";
                os << "        svuint64_t _b10 = svorr_u64_x(pg, sveor_u64_x(pg, k00, _k10), _k010), _b20 = svand_u64_x(pg, k00, _k10); \\\n";
                os << "        svst1_u64(pg, dp, eval_sme2(pg, _b20, _b10, _b00, c0)); \\\n";
                os << "        ts0 = sveor_u64_x(pg, _ws0, _es0); ks0 = svand_u64_x(pg, _ws0, _es0); \\\n";
                os << "        sme2_load_we_1(pg, sp + 8, &s1,&_ws1,&_es1); \\\n";
                os << "        svuint64_t _t11 = sveor_u64_x(pg, n1, s1), _k11 = svand_u64_x(pg, n1, s1); \\\n";
                os << "        svuint64_t _b01 = sveor_u64_x(pg, t01, _t11), _k011 = svand_u64_x(pg, t01, _t11); \\\n";
                os << "        svuint64_t _b11 = svorr_u64_x(pg, sveor_u64_x(pg, k01, _k11), _k011), _b21 = svand_u64_x(pg, k01, _k11); \\\n";
                os << "        svst1_u64(pg, dp + 8, eval_sme2(pg, _b21, _b11, _b01, c1)); \\\n";
                os << "        ts1 = sveor_u64_x(pg, _ws1, _es1); ks1 = svand_u64_x(pg, _ws1, _es1); \\\n";
                os << "        sp += stride_u64; dp += stride_u64; \\\n";
                os << "    } while (0)\n";
                os << "    int y = 0;\n";
                os << "    for (; y + 2 < rows; y += 3) {\n";
                os << "        SVNO2(r0_0,r1_0,t1_0,k1_0, r0_1,r1_1,t1_1,k1_1, r2_0,t2_0,k2_0, r2_1,t2_1,k2_1);\n";
                os << "        SVNO2(r1_0,r2_0,t2_0,k2_0, r1_1,r2_1,t2_1,k2_1, r0_0,t0_0,k0_0, r0_1,t0_1,k0_1);\n";
                os << "        SVNO2(r2_0,r0_0,t0_0,k0_0, r2_1,r0_1,t0_1,k0_1, r1_0,t1_0,k1_0, r1_1,t1_1,k1_1);\n";
                os << "    }\n";
                os << "    if (y < rows) { SVNO2(r0_0,r1_0,t1_0,k1_0, r0_1,r1_1,t1_1,k1_1, r2_0,t2_0,k2_0, r2_1,t2_1,k2_1); ++y; }\n";
                os << "    if (y < rows) { SVNO2(r1_0,r2_0,t2_0,k2_0, r1_1,r2_1,t2_1,k2_1, r0_0,t0_0,k0_0, r0_1,t0_1,k0_1); }\n";
                os << "    #undef SVNO2\n";
                break;
            case CircuitInputKind::VnTotalCount:
                os << "    svuint64_t r0_0 = svld1_u64(pg, sp), r0_1 = svld1_u64(pg, sp + 8); sp += stride_u64;\n";
                os << "    svuint64_t r1_0, w1_0, e1_0, r1_1, w1_1, e1_1;\n";
                os << "    sme2_load_we_1(pg, sp, &r1_0,&w1_0,&e1_0); sme2_load_we_1(pg, sp + 8, &r1_1,&w1_1,&e1_1); sp += stride_u64;\n";
                os << "    svuint64_t d1_0 = sveor_u64_x(pg, w1_0, e1_0), m1_0 = sveor_u64_x(pg, d1_0, r1_0), k1_0 = svbsl_u64(r1_0, w1_0, d1_0);\n";
                os << "    svuint64_t d1_1 = sveor_u64_x(pg, w1_1, e1_1), m1_1 = sveor_u64_x(pg, d1_1, r1_1), k1_1 = svbsl_u64(r1_1, w1_1, d1_1);\n";
                os << "    svuint64_t r2_0, m2_0, k2_0, r2_1, m2_1, k2_1, m0_0, k0_0, m0_1, k0_1;\n";
                os << "    #define SVNT2(n0,m00,k00, n1,m01,k01, s0,ms0,ks0, s1,ms1,ks1) do { \\\n";
                os << "        svuint64_t _ws0,_es0,_ws1,_es1; \\\n";
                os << "        sme2_load_we_1(pg, sp, &s0,&_ws0,&_es0); \\\n";
                os << "        svuint64_t _d10 = sveor_u64_x(pg, n0, s0), _b00 = sveor_u64_x(pg, _d10, m00), _k10 = svbsl_u64(m00, n0, _d10); \\\n";
                os << "        svst1_u64(pg, dp, eval_sme2(pg, svand_u64_x(pg, k00, _k10), sveor_u64_x(pg, k00, _k10), _b00)); \\\n";
                os << "        svuint64_t _ds0 = sveor_u64_x(pg, _ws0, _es0); ms0 = sveor_u64_x(pg, _ds0, s0); ks0 = svbsl_u64(s0, _ws0, _ds0); \\\n";
                os << "        sme2_load_we_1(pg, sp + 8, &s1,&_ws1,&_es1); \\\n";
                os << "        svuint64_t _d11 = sveor_u64_x(pg, n1, s1), _b01 = sveor_u64_x(pg, _d11, m01), _k11 = svbsl_u64(m01, n1, _d11); \\\n";
                os << "        svst1_u64(pg, dp + 8, eval_sme2(pg, svand_u64_x(pg, k01, _k11), sveor_u64_x(pg, k01, _k11), _b01)); \\\n";
                os << "        svuint64_t _ds1 = sveor_u64_x(pg, _ws1, _es1); ms1 = sveor_u64_x(pg, _ds1, s1); ks1 = svbsl_u64(s1, _ws1, _ds1); \\\n";
                os << "        sp += stride_u64; dp += stride_u64; \\\n";
                os << "    } while (0)\n";
                os << "    int y = 0;\n";
                os << "    for (; y + 2 < rows; y += 3) {\n";
                os << "        SVNT2(r0_0,m1_0,k1_0, r0_1,m1_1,k1_1, r2_0,m2_0,k2_0, r2_1,m2_1,k2_1);\n";
                os << "        SVNT2(r1_0,m2_0,k2_0, r1_1,m2_1,k2_1, r0_0,m0_0,k0_0, r0_1,m0_1,k0_1);\n";
                os << "        SVNT2(r2_0,m0_0,k0_0, r2_1,m0_1,k0_1, r1_0,m1_0,k1_0, r1_1,m1_1,k1_1);\n";
                os << "    }\n";
                os << "    if (y < rows) { SVNT2(r0_0,m1_0,k1_0, r0_1,m1_1,k1_1, r2_0,m2_0,k2_0, r2_1,m2_1,k2_1); ++y; }\n";
                os << "    if (y < rows) { SVNT2(r1_0,m2_0,k2_0, r1_1,m2_1,k2_1, r0_0,m0_0,k0_0, r0_1,m0_1,k0_1); }\n";
                os << "    #undef SVNT2\n";
                break;
            case CircuitInputKind::VnDirect5:
                os << "    svuint64_t n0 = svld1_u64(pg, sp), n1 = svld1_u64(pg, sp + 8); sp += stride_u64;\n";
                os << "    svuint64_t c0, w0, e0, c1, w1, e1;\n";
                os << "    sme2_load_we_1(pg, sp, &c0,&w0,&e0); sme2_load_we_1(pg, sp + 8, &c1,&w1,&e1); sp += stride_u64;\n";
                os << "    for (int y = 0; y < rows; ++y, sp += stride_u64, dp += stride_u64) {\n";
                os << "        svuint64_t s0, ws0, es0, s1, ws1, es1;\n";
                os << "        sme2_load_we_1(pg, sp, &s0,&ws0,&es0);\n";
                os << "        svst1_u64(pg, dp, eval_sme2(pg, n0, w0, c0, e0, s0));\n";
                os << "        sme2_load_we_1(pg, sp + 8, &s1,&ws1,&es1);\n";
                os << "        svst1_u64(pg, dp + 8, eval_sme2(pg, n1, w1, c1, e1, s1));\n";
                os << "        n0 = c0; c0 = s0; w0 = ws0; e0 = es0;\n";
                os << "        n1 = c1; c1 = s1; w1 = ws1; e1 = es1;\n";
                os << "    }\n";
                break;
            default:
                break;
        }
        os << "}\n\n";
    };

    emit_sme2_strip_1();
    emit_sme2_strip_2();

    os << "static inline void sme2_step_tile_inner(const uint64_t* __restrict src, uint64_t* __restrict dst,\n";
    os << "                                        int stride_u64, int num_z, int y_start, int y_end) __arm_streaming {\n";
    os << "    const int rows = y_end - y_start;\n";
    os << "    if (rows <= 0) return;\n";
    os << "    const uint64_t* src_y = src + (size_t)(y_start - 1) * stride_u64;\n";
    os << "    uint64_t* dst_y = dst + (size_t)y_start * stride_u64;\n";
    os << "    int v = 0;\n";
    if (sme2_use_2wide) {
        os << "    for (; v + 1 < num_z; v += 2) {\n";
        os << "        sme2_strip_2(src_y + v * 8, dst_y + v * 8, stride_u64, rows);\n";
        os << "    }\n";
    }
    os << "    for (; v < num_z; ++v) {\n";
    os << "        sme2_strip_1(src_y + v * 8, dst_y + v * 8, stride_u64, rows);\n";
    os << "    }\n";
    os << "}\n\n";

    os << "__arm_locally_streaming\n";
    os << "void sfca_step_tile_sme2(const uint64_t* __restrict src, uint64_t* __restrict dst,\n";
    os << "                         int stride_u64, int num_z, int y_start, int y_end) {\n";
    os << "    sme2_step_tile_inner(src, dst, stride_u64, num_z, y_start, y_end);\n";
    os << "}\n\n";

    // Blocked time-skewed wavefront band runner for SME2 (enters streaming mode ONCE per band!)
    os << "__arm_locally_streaming\n";
    os << "uint64_t* sfca_run_band_sme2_k(uint64_t* work0, uint64_t* work1, uint64_t* seam,\n";
    os << "                               int stride_u64, int num_z,\n";
    os << "                               int B, int K,\n";
    os << "                               int64_t r_feed, int64_t H_zero,\n";
    os << "                               int clamp_left_words,\n";
    os << "                               int clamp_right_word, uint64_t clamp_right_mask) {\n";
    os << "    svbool_t pg = svptrue_b64();\n";
    os << "    const int active_w = num_z * 8;\n";
    os << "    uint64_t* cur = work0;\n";
    os << "    uint64_t* nxt = work1;\n";
    os << "    for (int t = 0; t < K; ++t) {\n";
    os << "        uint64_t* st = seam + (size_t)t * 2 * stride_u64;\n";
    os << "        for (int v = 0; v < num_z; ++v) {\n";
    os << "            int o = v * 8;\n";
    os << "            svst1_u64(pg, cur + o,                             svld1_u64(pg, st + o));\n";
    os << "            svst1_u64(pg, cur + stride_u64 + o,                svld1_u64(pg, st + stride_u64 + o));\n";
    os << "            svst1_u64(pg, st + o,                              svld1_u64(pg, cur + (size_t)B * stride_u64 + o));\n";
    os << "            svst1_u64(pg, st + stride_u64 + o,                 svld1_u64(pg, cur + (size_t)(B + 1) * stride_u64 + o));\n";
    os << "        }\n";
    os << "        sme2_step_tile_inner(cur, nxt + stride_u64, stride_u64, num_z, 1, B + 1);\n";
    os << "        if (H_zero > 0) {\n";
    os << "            int64_t gy0 = r_feed - (int64_t)(t + 1);\n";
    os << "            if (gy0 < 0 || gy0 + B > H_zero) {\n";
    os << "                svuint64_t vz = svdup_u64(0ULL);\n";
    os << "                for (int i = 0; i < B; ++i) {\n";
    os << "                    int64_t gy = gy0 + i;\n";
    os << "                    if (gy < 0 || gy >= H_zero) {\n";
    os << "                        uint64_t* r = nxt + (size_t)(2 + i) * stride_u64;\n";
    os << "                        for (int v = 0; v < num_z; ++v) svst1_u64(pg, r + v * 8, vz);\n";
    os << "                    }\n";
    os << "                }\n";
    os << "            }\n";
    os << "        }\n";
    os << "        if (clamp_left_words > 0) {\n";
    os << "            for (int i = 0; i < B; ++i) {\n";
    os << "                uint64_t* r = nxt + (size_t)(2 + i) * stride_u64;\n";
    os << "                for (int w = 0; w < clamp_left_words; ++w) r[w] = 0ULL;\n";
    os << "            }\n";
    os << "        }\n";
    os << "        if (clamp_right_word >= 0) {\n";
    os << "            for (int i = 0; i < B; ++i) {\n";
    os << "                uint64_t* r = nxt + (size_t)(2 + i) * stride_u64;\n";
    os << "                r[clamp_right_word] &= clamp_right_mask;\n";
    os << "                for (int w = clamp_right_word + 1; w < active_w; ++w) r[w] = 0ULL;\n";
    os << "            }\n";
    os << "        }\n";
    os << "        uint64_t* tmp = cur; cur = nxt; nxt = tmp;\n";
    os << "    }\n";
    os << "    return cur;\n";
    os << "}\n";

    return os.str();
}

class CpuJitCache {
public:
    static CpuJitCache& instance() {
        static CpuJitCache cache;
        return cache;
    }

    const CompiledCpuKernels* get_or_compile(const Rule& rule) {
        const uint64_t h = rule.hash64();
        {
            std::lock_guard<std::mutex> lk(mtx_);
            auto it = map_.find(h);
            if (it != map_.end()) {
                return it->second.valid ? &it->second : nullptr;
            }
        }

        SynthesizedCircuit circuit = synthesize_rule(rule, TargetArch::ARM64);
        std::string c_src = generate_jit_c_source(rule, circuit);

        constexpr const char* kCacheDir = "/tmp/sfca_jit_cache";
        mkdir(kCacheDir, 0755);

        // Hash generated C source too so synth.cpp improvements automatically invalidate stale dylibs!
        uint64_t src_h = 14695981039346656037ULL;
        for (unsigned char ch : c_src) {
            src_h ^= static_cast<uint64_t>(ch);
            src_h *= 1099511628211ULL;
        }

        char hex[48];
        std::snprintf(hex, sizeof(hex), "%016llx_%016llx",
                      static_cast<unsigned long long>(h),
                      static_cast<unsigned long long>(src_h));
        std::string dylib_path = std::string(kCacheDir) + "/sfca_jit_v12_" + hex + ".dylib";

        CompiledCpuKernels k;
        k.op_count = circuit.op_count;
        k.dual_unit_w = choose_dual_unit_w(circuit);
        k.input_kind = circuit.input_kind;
        k.detail = "JIT(" + circuit.strategy_name + ", " + std::to_string(circuit.op_count) + " ops)";

        struct stat st{};
        bool have_cached = (stat(dylib_path.c_str(), &st) == 0 && st.st_size > 0);
        if (!have_cached) {
            static std::atomic<uint64_t> seq{0};
            uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
            std::string tmp_c = std::string(kCacheDir) + "/tmp_" + hex + "_" +
                                std::to_string(getpid()) + "_" + std::to_string(id) + ".c";
            std::string tmp_so = std::string(kCacheDir) + "/tmp_" + hex + "_" +
                                 std::to_string(getpid()) + "_" + std::to_string(id) + ".dylib";
            {
                std::ofstream ofs(tmp_c);
                ofs << c_src;
            }
            std::string cmd = "clang -O3 -mcpu=native -march=armv8.7-a+sme2+sha3 -shared -fPIC \"" +
                              tmp_c + "\" -o \"" + tmp_so + "\" 2>/dev/null";
            int rc = std::system(cmd.c_str());
            std::remove(tmp_c.c_str());
            if (rc == 0) {
                if (std::rename(tmp_so.c_str(), dylib_path.c_str()) != 0) {
                    std::remove(tmp_so.c_str());
                }
            } else {
                std::remove(tmp_so.c_str());
            }
        }

        void* handle = dlopen(dylib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (handle) {
            k.dl_handle = handle;
            k.step_word_u64 = reinterpret_cast<RowStepU64Fn>(dlsym(handle, "sfca_step_word_u64"));
            k.step_tile_neon = reinterpret_cast<StepTileNeonFn>(dlsym(handle, "sfca_step_tile_neon"));
            k.run_band_neon_k = reinterpret_cast<RunBandNeonKFn>(dlsym(handle, "sfca_run_band_neon_k"));
            k.step_tile_sme2 = reinterpret_cast<StepTileSme2Fn>(dlsym(handle, "sfca_step_tile_sme2"));
            k.run_band_sme2_k = reinterpret_cast<RunBandSme2KFn>(dlsym(handle, "sfca_run_band_sme2_k"));
            if (k.step_word_u64 && k.step_tile_neon && k.run_band_neon_k &&
                k.step_tile_sme2 && k.run_band_sme2_k) {
                k.valid = true;
            } else {
                dlclose(handle);
                k.dl_handle = nullptr;
            }
        }

        std::lock_guard<std::mutex> lk(mtx_);
        auto [it, inserted] = map_.emplace(h, std::move(k));
        if (!inserted && k.dl_handle) {
            dlclose(k.dl_handle);
        }
        return it->second.valid ? &it->second : nullptr;
    }

private:
    CpuJitCache() = default;
    ~CpuJitCache() {
        for (auto& kv : map_) {
            if (kv.second.dl_handle) dlclose(kv.second.dl_handle);
        }
    }

    std::mutex mtx_;
    std::unordered_map<uint64_t, CompiledCpuKernels> map_;
};

// ============================================================================
// 3. Built-in Non-JIT Fallback (GODMODE GoL NEON/SME2 + Universal Gate Interpreter)
// ============================================================================

inline uint64_t fallback_bsl_u64(uint64_t sel, uint64_t a, uint64_t b) {
    return (sel & a) | ((~sel) & b);
}

static inline uint64x2_t builtin_true_bsl(uint64x2_t sel, uint64x2_t a, uint64x2_t b) {
    __asm__("bsl %0.16b, %1.16b, %2.16b" : "+w"(sel) : "w"(a), "w"(b));
    return sel;
}
static inline uint64x2_t builtin_true_bit(uint64x2_t sel, uint64x2_t a, uint64x2_t b) {
    __asm__("bit %0.16b, %1.16b, %2.16b" : "+w"(b) : "w"(a), "w"(sel));
    return b;
}

static uint64_t builtin_gol_word_u64(uint64_t top, uint64_t mid, uint64_t bot,
                                     uint64_t topL, uint64_t midL, uint64_t botL,
                                     uint64_t topR, uint64_t midR, uint64_t botR) {
    uint64_t nw = (top << 1) | (topL >> 63), ne = (top >> 1) | (topR << 63);
    uint64_t w  = (mid << 1) | (midL >> 63), e  = (mid >> 1) | (midR << 63);
    uint64_t sw = (bot << 1) | (botL >> 63), se = (bot >> 1) | (botR << 63);
    uint64_t dt = nw ^ ne, hs_t = dt ^ top, hc_t = fallback_bsl_u64(dt, top, nw);
    uint64_t ms = w ^ e, mc = w & e;
    uint64_t db = sw ^ se, hs_b = db ^ bot, hc_b = fallback_bsl_u64(db, bot, sw);
    uint64_t d0 = hs_t ^ hs_b, b0 = d0 ^ ms, ca0 = fallback_bsl_u64(d0, ms, hs_t);
    uint64_t d1 = hc_t ^ hc_b, t1 = d1 ^ mc, ca1 = fallback_bsl_u64(d1, mc, hc_t);
    return (~ca1) & (t1 ^ ca0) & (b0 | mid);
}

static uint64_t builtin_const0_u64(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) {
    return 0ULL;
}
static uint64_t builtin_const1_u64(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) {
    return ~0ULL;
}
static uint64_t builtin_ident_u64(uint64_t, uint64_t mid, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) {
    return mid;
}

static inline void builtin_neon_load_we_2(const uint64_t* row,
                                          uint64x2_t* c0, uint64x2_t* w0, uint64x2_t* e0,
                                          uint64x2_t* c1, uint64x2_t* w1, uint64x2_t* e1) {
    uint64x2_t a0  = vld1q_u64(row);
    uint64x2_t a1  = vld1q_u64(row + 2);
    uint64x2_t lw0 = vld1q_u64(row - 1);
    uint64x2_t mid = vld1q_u64(row + 1);
    uint64x2_t rw1 = vld1q_u64(row + 3);
    *c0 = a0; *c1 = a1;
    *w0 = vsraq_n_u64(vaddq_u64(a0, a0), lw0, 63);
    *e0 = vsraq_n_u64(vshlq_n_u64(mid, 63), a0, 1);
    *w1 = vsraq_n_u64(vaddq_u64(a1, a1), mid, 63);
    *e1 = vsraq_n_u64(vshlq_n_u64(rw1, 63), a1, 1);
}

static inline void builtin_neon_load_we_1(const uint64_t* row,
                                          uint64x2_t* c, uint64x2_t* w, uint64x2_t* e) {
    uint64x2_t a  = vld1q_u64(row);
    uint64x2_t lw = vld1q_u64(row - 1);
    uint64x2_t rw = vld1q_u64(row + 1);
    *c = a;
    *w = vsraq_n_u64(vaddq_u64(a, a), lw, 63);
    *e = vsraq_n_u64(vshlq_n_u64(rw, 63), a, 1);
}

static inline uint64_t builtin_extr63(uint64_t hi, uint64_t lo) {
    uint64_t r;
    __asm__("extr %0, %1, %2, #63" : "=r"(r) : "r"(hi), "r"(lo));
    return r;
}
static inline uint64_t builtin_extr1(uint64_t hi, uint64_t lo) {
    uint64_t r;
    __asm__("extr %0, %1, %2, #1" : "=r"(r) : "r"(hi), "r"(lo));
    return r;
}
static inline void builtin_scalar_load_we_1(const uint64_t* row, uint64_t* c, uint64_t* w, uint64_t* e) {
    uint64_t p = row[-1], a = row[0], n = row[1];
    *c = a; *w = builtin_extr63(a, p); *e = builtin_extr1(n, a);
}
static inline void builtin_copy_row_neon(uint64_t* __restrict d, const uint64_t* __restrict s, int active_w) {
    int w = 0;
    for (; w + 4 <= active_w; w += 4) {
        uint64x2_t v0 = vld1q_u64(s + w), v1 = vld1q_u64(s + w + 2);
        vst1q_u64(d + w, v0); vst1q_u64(d + w + 2, v1);
    }
    for (; w + 2 <= active_w; w += 2) vst1q_u64(d + w, vld1q_u64(s + w));
    if (w < active_w) d[w] = s[w];
}

static __attribute__((noinline)) void builtin_gol_dual_2n1s(
        const uint64_t* __restrict spn, const uint64_t* __restrict sps,
        uint64_t* __restrict dpn, uint64_t* __restrict dps,
        int stride_u64, int rows) {
    uint64x2_t c0_0, w0_0, e0_0, c0_1, w0_1, e0_1, c1_0, w1_0, e1_0, c1_1, w1_1, e1_1;
    uint64_t sc0, sw0, se0, sc1, sw1, se1;
    builtin_neon_load_we_2(spn, &c0_0, &w0_0, &e0_0, &c0_1, &w0_1, &e0_1); spn += stride_u64;
    builtin_scalar_load_we_1(sps, &sc0, &sw0, &se0); sps += stride_u64;
    uint64x2_t ms0_0 = veorq_u64(w0_0, e0_0), mc0_0 = vandq_u64(w0_0, e0_0), hs0_0 = veorq_u64(ms0_0, c0_0), hc0_0 = builtin_true_bit(ms0_0, c0_0, w0_0);
    uint64x2_t ms0_1 = veorq_u64(w0_1, e0_1), mc0_1 = vandq_u64(w0_1, e0_1), hs0_1 = veorq_u64(ms0_1, c0_1), hc0_1 = builtin_true_bit(ms0_1, c0_1, w0_1);
    uint64_t sms0 = sw0 ^ se0, smc0 = sw0 & se0, shs0 = sms0 ^ sc0, shc0 = smc0 | (sms0 & sc0);
    builtin_neon_load_we_2(spn, &c1_0, &w1_0, &e1_0, &c1_1, &w1_1, &e1_1); spn += stride_u64;
    builtin_scalar_load_we_1(sps, &sc1, &sw1, &se1); sps += stride_u64;
    uint64x2_t ms1_0 = veorq_u64(w1_0, e1_0), mc1_0 = vandq_u64(w1_0, e1_0), hs1_0 = veorq_u64(ms1_0, c1_0), hc1_0 = builtin_true_bit(ms1_0, c1_0, w1_0);
    uint64x2_t ms1_1 = veorq_u64(w1_1, e1_1), mc1_1 = vandq_u64(w1_1, e1_1), hs1_1 = veorq_u64(ms1_1, c1_1), hc1_1 = builtin_true_bit(ms1_1, c1_1, w1_1);
    uint64_t sms1 = sw1 ^ se1, smc1 = sw1 & se1, shs1 = sms1 ^ sc1, shc1 = smc1 | (sms1 & sc1);
    uint64x2_t c2_0, ms2_0, mc2_0, hs2_0, hc2_0, c2_1, ms2_1, mc2_1, hs2_1, hc2_1;
    uint64_t sc2, sms2, smc2, shs2, shc2;
    #define BGOL_DUAL(ht0,hc0,mm0,mc0,cm0, ht1,hc1,mm1,mc1,cm1, sht,shc,smm,smc,scm, \
                      cb0,mb0,mcb0,hb0,hcb0, cb1,mb1,mcb1,hb1,hcb1, scb,smb,smcb,shb,shcb) do { \
        uint64x2_t _wb0, _eb0, _wb1, _eb1; uint64_t _swb, _seb; \
        builtin_neon_load_we_2(spn, &cb0, &_wb0, &_eb0, &cb1, &_wb1, &_eb1); \
        builtin_scalar_load_we_1(sps, &scb, &_swb, &_seb); \
        mb0 = veorq_u64(_wb0, _eb0); mcb0 = vandq_u64(_wb0, _eb0); hb0 = veorq_u64(mb0, cb0); hcb0 = builtin_true_bit(mb0, cb0, _wb0); \
        smb = _swb ^ _seb; smcb = _swb & _seb; shb = smb ^ scb; shcb = smcb | (smb & scb); \
        mb1 = veorq_u64(_wb1, _eb1); mcb1 = vandq_u64(_wb1, _eb1); hb1 = veorq_u64(mb1, cb1); hcb1 = builtin_true_bit(mb1, cb1, _wb1); \
        uint64x2_t d00 = veorq_u64(ht0, hb0), b00 = veorq_u64(d00, mm0), ca00 = builtin_true_bsl(d00, mm0, ht0); \
        uint64x2_t d10 = veorq_u64(hc0, hcb0), t10 = veorq_u64(d10, mc0), ca10 = builtin_true_bsl(d10, mc0, hc0); \
        vst1q_u64(dpn, vbicq_u64(vandq_u64(veorq_u64(t10, ca00), vorrq_u64(b00, cm0)), ca10)); \
        uint64_t sd0 = sht ^ shb, sb0 = sd0 ^ smm, sca0 = (sht & shb) | (sd0 & smm); \
        uint64_t sd1 = shc ^ shcb, st1 = sd1 ^ smc, sca1 = (shc & shcb) | (sd1 & smc); \
        *dps = (~sca1) & (st1 ^ sca0) & (sb0 | scm); \
        uint64x2_t d01 = veorq_u64(ht1, hb1), b01 = veorq_u64(d01, mm1), ca01 = builtin_true_bsl(d01, mm1, ht1); \
        uint64x2_t d11 = veorq_u64(hc1, hcb1), t11 = veorq_u64(d11, mc1), ca11 = builtin_true_bsl(d11, mc1, hc1); \
        vst1q_u64(dpn + 2, vbicq_u64(vandq_u64(veorq_u64(t11, ca01), vorrq_u64(b01, cm1)), ca11)); \
        spn += stride_u64; sps += stride_u64; dpn += stride_u64; dps += stride_u64; \
    } while (0)
    int y = 0;
    for (; y + 2 < rows; y += 3) {
        BGOL_DUAL(hs0_0,hc0_0,ms1_0,mc1_0,c1_0, hs0_1,hc0_1,ms1_1,mc1_1,c1_1, shs0,shc0,sms1,smc1,sc1,
                  c2_0,ms2_0,mc2_0,hs2_0,hc2_0, c2_1,ms2_1,mc2_1,hs2_1,hc2_1, sc2,sms2,smc2,shs2,shc2);
        BGOL_DUAL(hs1_0,hc1_0,ms2_0,mc2_0,c2_0, hs1_1,hc1_1,ms2_1,mc2_1,c2_1, shs1,shc1,sms2,smc2,sc2,
                  c0_0,ms0_0,mc0_0,hs0_0,hc0_0, c0_1,ms0_1,mc0_1,hs0_1,hc0_1, sc0,sms0,smc0,shs0,shc0);
        BGOL_DUAL(hs2_0,hc2_0,ms0_0,mc0_0,c0_0, hs2_1,hc2_1,ms0_1,mc0_1,c0_1, shs2,shc2,sms0,smc0,sc0,
                  c1_0,ms1_0,mc1_0,hs1_0,hc1_0, c1_1,ms1_1,mc1_1,hs1_1,hc1_1, sc1,sms1,smc1,shs1,shc1);
    }
    if (y < rows) {
        BGOL_DUAL(hs0_0,hc0_0,ms1_0,mc1_0,c1_0, hs0_1,hc0_1,ms1_1,mc1_1,c1_1, shs0,shc0,sms1,smc1,sc1,
                  c2_0,ms2_0,mc2_0,hs2_0,hc2_0, c2_1,ms2_1,mc2_1,hs2_1,hc2_1, sc2,sms2,smc2,shs2,shc2); ++y;
    }
    if (y < rows) {
        BGOL_DUAL(hs1_0,hc1_0,ms2_0,mc2_0,c2_0, hs1_1,hc1_1,ms2_1,mc2_1,c2_1, shs1,shc1,sms2,smc2,sc2,
                  c0_0,ms0_0,mc0_0,hs0_0,hc0_0, c0_1,ms0_1,mc0_1,hs0_1,hc0_1, sc0,sms0,smc0,shs0,shc0);
    }
    #undef BGOL_DUAL
}

static void builtin_gol_step_tile_neon(const uint64_t* __restrict src, uint64_t* __restrict dst,
                                       int stride_u64, int active_w, int y_start, int y_end) {
    const int rows = y_end - y_start;
    if (rows <= 0 || active_w <= 0) return;
    const uint64_t* src_y = src + size_t(y_start - 1) * stride_u64;
    uint64_t* dst_y = dst + size_t(y_start) * stride_u64;
    const int n_dual = active_w / 5;
    const int s_base = n_dual * 4;
    for (int i = 0; i < n_dual; ++i) {
        builtin_gol_dual_2n1s(src_y + i * 4, src_y + s_base + i, dst_y + i * 4, dst_y + s_base + i, stride_u64, rows);
    }
    int col = n_dual * 5;
    for (; col + 2 <= active_w; col += 2) {
        const uint64_t* sp = src_y + col;
        uint64_t* dp = dst_y + col;
        uint64x2_t c_t, w_t, e_t, c_m, w_m, e_m;
        builtin_neon_load_we_1(sp, &c_t, &w_t, &e_t); sp += stride_u64;
        uint64x2_t dt = veorq_u64(w_t, e_t), hs_t = veorq_u64(dt, c_t), hc_t = builtin_true_bsl(dt, c_t, w_t);
        builtin_neon_load_we_1(sp, &c_m, &w_m, &e_m); sp += stride_u64;
        uint64x2_t ms_m = veorq_u64(w_m, e_m), mc_m = vandq_u64(w_m, e_m);
        uint64x2_t hs_m = veorq_u64(ms_m, c_m), hc_m = builtin_true_bit(ms_m, c_m, w_m);
        for (int y = 0; y < rows; ++y, sp += stride_u64, dp += stride_u64) {
            uint64x2_t c_b, w_b, e_b;
            builtin_neon_load_we_1(sp, &c_b, &w_b, &e_b);
            uint64x2_t ms_b = veorq_u64(w_b, e_b), mc_b = vandq_u64(w_b, e_b);
            uint64x2_t hs_b = veorq_u64(ms_b, c_b), hc_b = builtin_true_bit(ms_b, c_b, w_b);
            uint64x2_t d0 = veorq_u64(hs_t, hs_b), b0 = veorq_u64(d0, ms_m), ca0 = builtin_true_bsl(d0, ms_m, hs_t);
            uint64x2_t d1 = veorq_u64(hc_t, hc_b), t1 = veorq_u64(d1, mc_m), ca1 = builtin_true_bsl(d1, mc_m, hc_t);
            vst1q_u64(dp, vbicq_u64(vandq_u64(veorq_u64(t1, ca0), vorrq_u64(b0, c_m)), ca1));
            hs_t = hs_m; hc_t = hc_m;
            ms_m = ms_b; mc_m = mc_b; c_m = c_b; hs_m = hs_b; hc_m = hc_b;
        }
    }
    if (col < active_w) {
        const uint64_t* sp = src_y + col;
        uint64_t* dp = dst_y + col;
        uint64_t ct, wt, et, cm, wm, em;
        builtin_scalar_load_we_1(sp, &ct, &wt, &et); sp += stride_u64;
        uint64_t dt = wt ^ et, hst = dt ^ ct, hct = (wt & et) | (dt & ct);
        builtin_scalar_load_we_1(sp, &cm, &wm, &em); sp += stride_u64;
        uint64_t msm = wm ^ em, mcm = wm & em, hsm = msm ^ cm, hcm = mcm | (msm & cm);
        for (int y = 0; y < rows; ++y, sp += stride_u64, dp += stride_u64) {
            uint64_t cb, wb, eb; builtin_scalar_load_we_1(sp, &cb, &wb, &eb);
            uint64_t msb = wb ^ eb, mcb = wb & eb, hsb = msb ^ cb, hcb = mcb | (msb & cb);
            uint64_t d0 = hst ^ hsb, b0 = d0 ^ msm, ca0 = (hst & hsb) | (d0 & msm);
            uint64_t d1 = hct ^ hcb, t1 = d1 ^ mcm, ca1 = (hct & hcb) | (d1 & mcm);
            *dp = (~ca1) & (t1 ^ ca0) & (b0 | cm);
            hst = hsm; hct = hcm; msm = msb; mcm = mcb; cm = cb; hsm = hsb; hcm = hcb;
        }
    }
}

static uint64_t* builtin_gol_run_band_neon_k(uint64_t* work0, uint64_t* work1, uint64_t* seam,
                                             int stride_u64, int active_w,
                                             int B, int K,
                                             int64_t r_feed, int64_t H_zero,
                                             int clamp_left_words,
                                             int clamp_right_word, uint64_t clamp_right_mask) {
    const size_t row_bytes = size_t(active_w) * sizeof(uint64_t);
    uint64_t* cur = work0;
    uint64_t* nxt = work1;
    for (int t = 0; t < K; ++t) {
        uint64_t* st = seam + size_t(t) * 2 * stride_u64;
        builtin_copy_row_neon(cur,                     st,                                 active_w);
        builtin_copy_row_neon(cur + stride_u64,        st + stride_u64,                    active_w);
        builtin_copy_row_neon(st,                      cur + size_t(B) * stride_u64,       active_w);
        builtin_copy_row_neon(st + stride_u64,         cur + size_t(B + 1) * stride_u64,   active_w);
        builtin_gol_step_tile_neon(cur, nxt + stride_u64, stride_u64, active_w, 1, B + 1);
        if (H_zero > 0) {
            int64_t gy0 = r_feed - int64_t(t + 1);
            if (gy0 < 0 || gy0 + B > H_zero) {
                for (int i = 0; i < B; ++i) {
                    int64_t gy = gy0 + i;
                    if (gy < 0 || gy >= H_zero) {
                        std::memset(nxt + size_t(2 + i) * stride_u64, 0, row_bytes);
                    }
                }
            }
        }
        if (clamp_left_words > 0) {
            for (int i = 0; i < B; ++i) {
                uint64_t* r = nxt + size_t(2 + i) * stride_u64;
                for (int w = 0; w < clamp_left_words; ++w) r[w] = 0ULL;
            }
        }
        if (clamp_right_word >= 0) {
            for (int i = 0; i < B; ++i) {
                uint64_t* r = nxt + size_t(2 + i) * stride_u64;
                r[clamp_right_word] &= clamp_right_mask;
                for (int w = clamp_right_word + 1; w < active_w; ++w) r[w] = 0ULL;
            }
        }
        std::swap(cur, nxt);
    }
    return cur;
}

static inline void builtin_sme2_load_we_1(svbool_t pg, const uint64_t* row,
                                          svuint64_t* c, svuint64_t* w, svuint64_t* e) __arm_streaming {
    svuint64_t a  = svld1_u64(pg, row);
    svuint64_t lw = svld1_u64(pg, row - 1);
    svuint64_t rw = svld1_u64(pg, row + 1);
    *c = a;
    *w = svsra_n_u64(svadd_u64_x(pg, a, a), lw, 63);
    *e = svsra_n_u64(svlsl_n_u64_x(pg, rw, 63), a, 1);
}

static __attribute__((noinline)) void builtin_gol_sme2_strip_1(
        const uint64_t* __restrict sp, uint64_t* __restrict dp,
        int stride_u64, int rows) __arm_streaming {
    svbool_t pg = svptrue_b64();
    svuint64_t c0, w0, e0, c1, w1, e1;
    builtin_sme2_load_we_1(pg, sp, &c0, &w0, &e0); sp += stride_u64;
    svuint64_t ms0 = sveor_u64_x(pg, w0, e0), mc0 = svand_u64_x(pg, w0, e0), hs0 = sveor_u64_x(pg, ms0, c0), hc0 = svbsl_u64(c0, w0, ms0);
    builtin_sme2_load_we_1(pg, sp, &c1, &w1, &e1); sp += stride_u64;
    svuint64_t ms1 = sveor_u64_x(pg, w1, e1), mc1 = svand_u64_x(pg, w1, e1), hs1 = sveor_u64_x(pg, ms1, c1), hc1 = svbsl_u64(c1, w1, ms1);
    svuint64_t c2, ms2, mc2, hs2, hc2;
    #define BSOT(ht, hc, mm, mc, cm, cb, mb, mcb, hb, hcb) do { \
        svuint64_t _wb, _eb; builtin_sme2_load_we_1(pg, sp, &cb, &_wb, &_eb); \
        mb = sveor_u64_x(pg, _wb, _eb); mcb = svand_u64_x(pg, _wb, _eb); \
        hb = sveor_u64_x(pg, mb, cb); hcb = svbsl_u64(cb, _wb, mb); \
        svuint64_t d0 = sveor_u64_x(pg, ht, hb), b0 = sveor_u64_x(pg, d0, mm), ca0 = svbsl_u64(mm, ht, d0); \
        svuint64_t d1 = sveor_u64_x(pg, hc, hcb), t1 = sveor_u64_x(pg, d1, mc), ca1 = svbsl_u64(mc, hc, d1); \
        svst1_u64(pg, dp, svbic_u64_x(pg, svand_u64_x(pg, sveor_u64_x(pg, t1, ca0), svorr_u64_x(pg, b0, cm)), ca1)); \
        sp += stride_u64; dp += stride_u64; \
    } while (0)
    int y = 0;
    for (; y + 2 < rows; y += 3) {
        BSOT(hs0, hc0, ms1, mc1, c1, c2, ms2, mc2, hs2, hc2);
        BSOT(hs1, hc1, ms2, mc2, c2, c0, ms0, mc0, hs0, hc0);
        BSOT(hs2, hc2, ms0, mc0, c0, c1, ms1, mc1, hs1, hc1);
    }
    if (y < rows) { BSOT(hs0, hc0, ms1, mc1, c1, c2, ms2, mc2, hs2, hc2); ++y; }
    if (y < rows) { BSOT(hs1, hc1, ms2, mc2, c2, c0, ms0, mc0, hs0, hc0); }
    #undef BSOT
}

static inline void builtin_gol_step_tile_sme2_inner(const uint64_t* __restrict src,
                                                    uint64_t* __restrict dst,
                                                    int stride_u64, int num_z,
                                                    int y_start, int y_end) __arm_streaming {
    const int rows = y_end - y_start;
    if (rows <= 0) return;
    const uint64_t* src_y = src + size_t(y_start - 1) * stride_u64;
    uint64_t* dst_y = dst + size_t(y_start) * stride_u64;
    for (int v = 0; v < num_z; ++v) {
        builtin_gol_sme2_strip_1(src_y + v * 8, dst_y + v * 8, stride_u64, rows);
    }
}

__arm_locally_streaming
static void builtin_gol_step_tile_sme2(const uint64_t* __restrict src, uint64_t* __restrict dst,
                                       int stride_u64, int num_z, int y_start, int y_end) {
    builtin_gol_step_tile_sme2_inner(src, dst, stride_u64, num_z, y_start, y_end);
}

__arm_locally_streaming
static uint64_t* builtin_gol_run_band_sme2_k(uint64_t* work0, uint64_t* work1, uint64_t* seam,
                                             int stride_u64, int num_z,
                                             int B, int K,
                                             int64_t r_feed, int64_t H_zero,
                                             int clamp_left_words,
                                             int clamp_right_word, uint64_t clamp_right_mask) {
    svbool_t pg = svptrue_b64();
    const int active_w = num_z * 8;
    uint64_t* cur = work0;
    uint64_t* nxt = work1;
    for (int t = 0; t < K; ++t) {
        uint64_t* st = seam + size_t(t) * 2 * stride_u64;
        for (int v = 0; v < num_z; ++v) {
            int o = v * 8;
            svst1_u64(pg, cur + o,                             svld1_u64(pg, st + o));
            svst1_u64(pg, cur + stride_u64 + o,                svld1_u64(pg, st + stride_u64 + o));
            svst1_u64(pg, st + o,                              svld1_u64(pg, cur + size_t(B) * stride_u64 + o));
            svst1_u64(pg, st + stride_u64 + o,                 svld1_u64(pg, cur + size_t(B + 1) * stride_u64 + o));
        }
        builtin_gol_step_tile_sme2_inner(cur, nxt + stride_u64, stride_u64, num_z, 1, B + 1);
        if (H_zero > 0) {
            int64_t gy0 = r_feed - int64_t(t + 1);
            if (gy0 < 0 || gy0 + B > H_zero) {
                svuint64_t vz = svdup_u64(0ULL);
                for (int i = 0; i < B; ++i) {
                    int64_t gy = gy0 + i;
                    if (gy < 0 || gy >= H_zero) {
                        uint64_t* r = nxt + size_t(2 + i) * stride_u64;
                        for (int v = 0; v < num_z; ++v) svst1_u64(pg, r + v * 8, vz);
                    }
                }
            }
        }
        if (clamp_left_words > 0) {
            for (int i = 0; i < B; ++i) {
                uint64_t* r = nxt + size_t(2 + i) * stride_u64;
                for (int w = 0; w < clamp_left_words; ++w) r[w] = 0ULL;
            }
        }
        if (clamp_right_word >= 0) {
            for (int i = 0; i < B; ++i) {
                uint64_t* r = nxt + size_t(2 + i) * stride_u64;
                r[clamp_right_word] &= clamp_right_mask;
                for (int w = clamp_right_word + 1; w < active_w; ++w) r[w] = 0ULL;
            }
        }
        uint64_t* tmp = cur; cur = nxt; nxt = tmp;
    }
    return cur;
}

// Universal non-JIT circuit evaluator (u64, NEON, SME2) for arbitrary rules
static uint64_t eval_circuit_word_u64(const SynthesizedCircuit& c,
                                      uint64_t top, uint64_t mid, uint64_t bot,
                                      uint64_t topL, uint64_t midL, uint64_t botL,
                                      uint64_t topR, uint64_t midR, uint64_t botR) {
    uint64_t in[9];
    switch (c.input_kind) {
        case CircuitInputKind::Constant:
            return c.eval_u64(in);
        case CircuitInputKind::OuterTotalisticCSA: {
            uint64_t nw = (top << 1) | (topL >> 63), ne = (top >> 1) | (topR << 63);
            uint64_t w  = (mid << 1) | (midL >> 63), e  = (mid >> 1) | (midR << 63);
            uint64_t sw = (bot << 1) | (botL >> 63), se = (bot >> 1) | (botR << 63);
            uint64_t dt = nw ^ ne, hs_t = dt ^ top, hc_t = fallback_bsl_u64(dt, top, nw);
            uint64_t ms = w ^ e, mc = w & e;
            uint64_t db = sw ^ se, hs_b = db ^ bot, hc_b = fallback_bsl_u64(db, bot, sw);
            uint64_t d0 = hs_t ^ hs_b, b0 = d0 ^ ms, ca0 = fallback_bsl_u64(d0, ms, hs_t);
            uint64_t d1 = hc_t ^ hc_b, t1 = d1 ^ mc, ca1 = fallback_bsl_u64(d1, mc, hc_t);
            in[0] = ca1; in[1] = t1; in[2] = ca0; in[3] = b0; in[4] = mid;
            return c.eval_u64(in);
        }
        case CircuitInputKind::TotalisticCSA: {
            uint64_t nw = (top << 1) | (topL >> 63), ne = (top >> 1) | (topR << 63);
            uint64_t w  = (mid << 1) | (midL >> 63), e  = (mid >> 1) | (midR << 63);
            uint64_t sw = (bot << 1) | (botL >> 63), se = (bot >> 1) | (botR << 63);
            uint64_t dt = nw ^ ne, hs_t = dt ^ top, hc_t = fallback_bsl_u64(dt, top, nw);
            uint64_t dm = w ^ e,   hs_m = dm ^ mid, hc_m = fallback_bsl_u64(dm, mid, w);
            uint64_t db = sw ^ se, hs_b = db ^ bot, hc_b = fallback_bsl_u64(db, bot, sw);
            uint64_t d0 = hs_t ^ hs_b, b0 = d0 ^ hs_m, ca0 = fallback_bsl_u64(d0, hs_m, hs_t);
            uint64_t d1 = hc_t ^ hc_b, t1 = d1 ^ hc_m, ca1 = fallback_bsl_u64(d1, hc_m, hc_t);
            in[0] = ca1; in[1] = t1; in[2] = ca0; in[3] = b0;
            return c.eval_u64(in);
        }
        case CircuitInputKind::VnOuterCount: {
            uint64_t w = (mid << 1) | (midL >> 63), e = (mid >> 1) | (midR << 63);
            uint64_t t0 = w ^ e, c0 = w & e;
            uint64_t t1 = top ^ bot, c1 = top & bot;
            uint64_t b0 = t0 ^ t1, c01 = t0 & t1;
            uint64_t b1 = c0 ^ c1 ^ c01, b2 = c0 & c1;
            in[0] = b2; in[1] = b1; in[2] = b0; in[3] = mid;
            return c.eval_u64(in);
        }
        case CircuitInputKind::VnTotalCount: {
            uint64_t w = (mid << 1) | (midL >> 63), e = (mid >> 1) | (midR << 63);
            uint64_t d0 = w ^ e, s0 = d0 ^ mid, c0 = fallback_bsl_u64(d0, mid, w);
            uint64_t d1 = top ^ bot, b0 = d1 ^ s0, c1 = fallback_bsl_u64(d1, s0, top);
            in[0] = c0 & c1; in[1] = c0 ^ c1; in[2] = b0;
            return c.eval_u64(in);
        }
        case CircuitInputKind::VnDirect5: {
            uint64_t w = (mid << 1) | (midL >> 63), e = (mid >> 1) | (midR << 63);
            in[0] = top; in[1] = w; in[2] = mid; in[3] = e; in[4] = bot;
            return c.eval_u64(in);
        }
        case CircuitInputKind::MooreDirect9: {
            in[0] = (top << 1) | (topL >> 63); in[1] = top; in[2] = (top >> 1) | (topR << 63);
            in[3] = (mid << 1) | (midL >> 63); in[4] = mid; in[5] = (mid >> 1) | (midR << 63);
            in[6] = (bot << 1) | (botL >> 63); in[7] = bot; in[8] = (bot >> 1) | (botR << 63);
            return c.eval_u64(in);
        }
    }
    return 0ULL;
}

static inline uint64x2_t eval_gates_neon(const SynthesizedCircuit& circuit,
                                         const uint64x2_t* inputs,
                                         std::vector<uint64x2_t>& vals) {
    const size_t n = circuit.gates.size();
    if (vals.size() < n) vals.resize(n);
    const uint64x2_t ones = vdupq_n_u64(~0ULL);
    const uint64x2_t zeros = vdupq_n_u64(0ULL);
    for (size_t i = 0; i < n; ++i) {
        const Gate& g = circuit.gates[i];
        switch (g.op) {
            case GateOp::Input:  vals[i] = inputs[g.a]; break;
            case GateOp::Const0: vals[i] = zeros; break;
            case GateOp::Const1: vals[i] = ones; break;
            case GateOp::Not:    vals[i] = veorq_u64(vals[g.a], ones); break;
            case GateOp::And:    vals[i] = vandq_u64(vals[g.a], vals[g.b]); break;
            case GateOp::Or:     vals[i] = vorrq_u64(vals[g.a], vals[g.b]); break;
            case GateOp::Xor:    vals[i] = veorq_u64(vals[g.a], vals[g.b]); break;
            case GateOp::AndNot: vals[i] = vbicq_u64(vals[g.a], vals[g.b]); break;
            case GateOp::OrNot:  vals[i] = vornq_u64(vals[g.a], vals[g.b]); break;
            case GateOp::Xor3:   vals[i] = veor3q_u64(vals[g.a], vals[g.b], vals[g.c]); break;
            case GateOp::Bsl:    vals[i] = vbslq_u64(vals[g.a], vals[g.b], vals[g.c]); break;
            case GateOp::Bcax:   vals[i] = vbcaxq_u64(vals[g.a], vals[g.b], vals[g.c]); break;
        }
    }
    return circuit.output_node >= 0 ? vals[circuit.output_node] : zeros;
}

static void interp_step_tile_neon(const SynthesizedCircuit& circuit,
                                  const uint64_t* __restrict src, uint64_t* __restrict dst,
                                  int stride_u64, int active_w, int y_start, int y_end) {
    if (y_start >= y_end || active_w <= 0) return;
    std::vector<uint64x2_t> vals(circuit.gates.size());
    uint64x2_t in[9];
    const int num_vecs = active_w / 2;
    for (int v = 0; v < num_vecs; ++v) {
        const uint64_t* sp = src + size_t(y_start - 1) * stride_u64 + v * 2;
        uint64_t* dp = dst + size_t(y_start) * stride_u64 + v * 2;
        uint64x2_t n, nw, ne, c, w, e;
        builtin_neon_load_we_1(sp, &n, &nw, &ne); sp += stride_u64;
        builtin_neon_load_we_1(sp, &c, &w, &e);   sp += stride_u64;
        for (int y = y_start; y < y_end; ++y, sp += stride_u64, dp += stride_u64) {
            uint64x2_t s, sw, se;
            builtin_neon_load_we_1(sp, &s, &sw, &se);
            switch (circuit.input_kind) {
                case CircuitInputKind::Constant:
                    break;
                case CircuitInputKind::OuterTotalisticCSA: {
                    uint64x2_t dt = veorq_u64(nw, ne), hs_t = veorq_u64(dt, n), hc_t = builtin_true_bsl(dt, n, nw);
                    uint64x2_t ms = veorq_u64(w, e), mc = vandq_u64(w, e);
                    uint64x2_t db = veorq_u64(sw, se), hs_b = veorq_u64(db, s), hc_b = builtin_true_bsl(db, s, sw);
                    uint64x2_t d0 = veorq_u64(hs_t, hs_b), b0 = veorq_u64(d0, ms), ca0 = builtin_true_bsl(d0, ms, hs_t);
                    uint64x2_t d1 = veorq_u64(hc_t, hc_b), t1 = veorq_u64(d1, mc), ca1 = builtin_true_bsl(d1, mc, hc_t);
                    in[0] = ca1; in[1] = t1; in[2] = ca0; in[3] = b0; in[4] = c;
                    break;
                }
                case CircuitInputKind::TotalisticCSA: {
                    uint64x2_t dt = veorq_u64(nw, ne), hs_t = veorq_u64(dt, n), hc_t = builtin_true_bsl(dt, n, nw);
                    uint64x2_t dm = veorq_u64(w, e),   hs_m = veorq_u64(dm, c), hc_m = builtin_true_bsl(dm, c, w);
                    uint64x2_t db = veorq_u64(sw, se), hs_b = veorq_u64(db, s), hc_b = builtin_true_bsl(db, s, sw);
                    uint64x2_t d0 = veorq_u64(hs_t, hs_b), b0 = veorq_u64(d0, hs_m), ca0 = builtin_true_bsl(d0, hs_m, hs_t);
                    uint64x2_t d1 = veorq_u64(hc_t, hc_b), t1 = veorq_u64(d1, hc_m), ca1 = builtin_true_bsl(d1, hc_m, hc_t);
                    in[0] = ca1; in[1] = t1; in[2] = ca0; in[3] = b0;
                    break;
                }
                case CircuitInputKind::VnOuterCount: {
                    uint64x2_t t0 = veorq_u64(w, e), c0 = vandq_u64(w, e);
                    uint64x2_t t1 = veorq_u64(n, s), c1 = vandq_u64(n, s);
                    uint64x2_t b0 = veorq_u64(t0, t1), c01 = vandq_u64(t0, t1);
                    in[0] = vandq_u64(c0, c1); in[1] = veorq_u64(veorq_u64(c0, c1), c01); in[2] = b0; in[3] = c;
                    break;
                }
                case CircuitInputKind::VnTotalCount: {
                    uint64x2_t d0 = veorq_u64(w, e), s0 = veorq_u64(d0, c), c0 = builtin_true_bsl(d0, c, w);
                    uint64x2_t d1 = veorq_u64(n, s), b0 = veorq_u64(d1, s0), c1 = builtin_true_bsl(d1, s0, n);
                    in[0] = vandq_u64(c0, c1); in[1] = veorq_u64(c0, c1); in[2] = b0;
                    break;
                }
                case CircuitInputKind::VnDirect5:
                    in[0] = n; in[1] = w; in[2] = c; in[3] = e; in[4] = s;
                    break;
                case CircuitInputKind::MooreDirect9:
                    in[0] = nw; in[1] = n; in[2] = ne; in[3] = w; in[4] = c;
                    in[5] = e; in[6] = sw; in[7] = s; in[8] = se;
                    break;
            }
            vst1q_u64(dp, eval_gates_neon(circuit, in, vals));
            nw = w; n = c; ne = e; w = sw; c = s; e = se;
        }
    }
    if (active_w & 1) {
        int col = active_w - 1;
        for (int y = y_start; y < y_end; ++y) {
            const uint64_t* rt = src + size_t(y - 1) * stride_u64 + col;
            const uint64_t* rm = src + size_t(y)     * stride_u64 + col;
            const uint64_t* rb = src + size_t(y + 1) * stride_u64 + col;
            dst[size_t(y) * stride_u64 + col] = eval_circuit_word_u64(
                circuit, rt[0], rm[0], rb[0],
                rt[-1], rm[-1], rb[-1], rt[1], rm[1], rb[1]);
        }
    }
}

static uint64_t* interp_run_band_neon_k(const SynthesizedCircuit& circuit,
                                        uint64_t* work0, uint64_t* work1, uint64_t* seam,
                                        int stride_u64, int active_w,
                                        int B, int K,
                                        int64_t r_feed, int64_t H_zero,
                                        int clamp_left_words,
                                        int clamp_right_word, uint64_t clamp_right_mask) {
    const size_t row_bytes = size_t(active_w) * sizeof(uint64_t);
    uint64_t* cur = work0;
    uint64_t* nxt = work1;
    for (int t = 0; t < K; ++t) {
        uint64_t* st = seam + size_t(t) * 2 * stride_u64;
        std::memcpy(cur,                     st,                                  row_bytes);
        std::memcpy(cur + stride_u64,        st + stride_u64,                     row_bytes);
        std::memcpy(st,                      cur + size_t(B) * stride_u64,        row_bytes);
        std::memcpy(st + stride_u64,         cur + size_t(B + 1) * stride_u64,    row_bytes);
        interp_step_tile_neon(circuit, cur, nxt + stride_u64, stride_u64, active_w, 1, B + 1);
        if (H_zero > 0) {
            int64_t gy0 = r_feed - int64_t(t + 1);
            if (gy0 < 0 || gy0 + B > H_zero) {
                for (int i = 0; i < B; ++i) {
                    int64_t gy = gy0 + i;
                    if (gy < 0 || gy >= H_zero) {
                        std::memset(nxt + size_t(2 + i) * stride_u64, 0, row_bytes);
                    }
                }
            }
        }
        if (clamp_left_words > 0) {
            for (int i = 0; i < B; ++i) {
                uint64_t* r = nxt + size_t(2 + i) * stride_u64;
                for (int w = 0; w < clamp_left_words; ++w) r[w] = 0ULL;
            }
        }
        if (clamp_right_word >= 0) {
            for (int i = 0; i < B; ++i) {
                uint64_t* r = nxt + size_t(2 + i) * stride_u64;
                r[clamp_right_word] &= clamp_right_mask;
                for (int w = clamp_right_word + 1; w < active_w; ++w) r[w] = 0ULL;
            }
        }
        std::swap(cur, nxt);
    }
    return cur;
}

__arm_locally_streaming
static uint64_t* interp_run_band_sme2_k(const SynthesizedCircuit& circuit,
                                        uint64_t* work0, uint64_t* work1, uint64_t* seam,
                                        int stride_u64, int num_z,
                                        int B, int K,
                                        int64_t r_feed, int64_t H_zero,
                                        int clamp_left_words,
                                        int clamp_right_word, uint64_t clamp_right_mask) {
    const size_t ng = circuit.gates.size();
    std::vector<uint64_t> gate_buf(std::max<size_t>(ng, 1) * 8, 0ULL);
    uint64_t* gmem = gate_buf.data();

    svbool_t pg = svptrue_b64();
    const int active_w = num_z * 8;
    uint64_t* cur = work0;
    uint64_t* nxt = work1;
    uint64_t in_mem[9 * 8];

    for (int t = 0; t < K; ++t) {
        uint64_t* st = seam + size_t(t) * 2 * stride_u64;
        for (int v = 0; v < num_z; ++v) {
            int o = v * 8;
            svst1_u64(pg, cur + o,                             svld1_u64(pg, st + o));
            svst1_u64(pg, cur + stride_u64 + o,                svld1_u64(pg, st + stride_u64 + o));
            svst1_u64(pg, st + o,                              svld1_u64(pg, cur + size_t(B) * stride_u64 + o));
            svst1_u64(pg, st + stride_u64 + o,                 svld1_u64(pg, cur + size_t(B + 1) * stride_u64 + o));
        }

        for (int v = 0; v < num_z; ++v) {
            const uint64_t* sp = cur + v * 8; // y_start = 1 => y_start - 1 = 0
            uint64_t* dp = nxt + size_t(2) * stride_u64 + v * 8;
            svuint64_t n, nw, ne, c, w, e;
            builtin_sme2_load_we_1(pg, sp, &n, &nw, &ne); sp += stride_u64;
            builtin_sme2_load_we_1(pg, sp, &c, &w, &e);   sp += stride_u64;
            for (int y = 0; y < B; ++y, sp += stride_u64, dp += stride_u64) {
                svuint64_t s_v, sw, se;
                builtin_sme2_load_we_1(pg, sp, &s_v, &sw, &se);
                switch (circuit.input_kind) {
                    case CircuitInputKind::Constant:
                        break;
                    case CircuitInputKind::OuterTotalisticCSA: {
                        svuint64_t dt = sveor_u64_x(pg, nw, ne), hs_t = sveor_u64_x(pg, dt, n), hc_t = svbsl_u64(n, nw, dt);
                        svuint64_t ms = sveor_u64_x(pg, w, e), mc = svand_u64_x(pg, w, e);
                        svuint64_t db = sveor_u64_x(pg, sw, se), hs_b = sveor_u64_x(pg, db, s_v), hc_b = svbsl_u64(s_v, sw, db);
                        svuint64_t d0 = sveor_u64_x(pg, hs_t, hs_b), b0 = sveor_u64_x(pg, d0, ms), ca0 = svbsl_u64(ms, hs_t, d0);
                        svuint64_t d1 = sveor_u64_x(pg, hc_t, hc_b), t1 = sveor_u64_x(pg, d1, mc), ca1 = svbsl_u64(mc, hc_t, d1);
                        svst1_u64(pg, in_mem + 0, ca1); svst1_u64(pg, in_mem + 8, t1);
                        svst1_u64(pg, in_mem + 16, ca0); svst1_u64(pg, in_mem + 24, b0);
                        svst1_u64(pg, in_mem + 32, c);
                        break;
                    }
                    case CircuitInputKind::TotalisticCSA: {
                        svuint64_t dt = sveor_u64_x(pg, nw, ne), hs_t = sveor_u64_x(pg, dt, n), hc_t = svbsl_u64(n, nw, dt);
                        svuint64_t dm = sveor_u64_x(pg, w, e),   hs_m = sveor_u64_x(pg, dm, c), hc_m = svbsl_u64(c, w, dm);
                        svuint64_t db = sveor_u64_x(pg, sw, se), hs_b = sveor_u64_x(pg, db, s_v), hc_b = svbsl_u64(s_v, sw, db);
                        svuint64_t d0 = sveor_u64_x(pg, hs_t, hs_b), b0 = sveor_u64_x(pg, d0, hs_m), ca0 = svbsl_u64(hs_m, hs_t, d0);
                        svuint64_t d1 = sveor_u64_x(pg, hc_t, hc_b), t1 = sveor_u64_x(pg, d1, hc_m), ca1 = svbsl_u64(hc_m, hc_t, d1);
                        svst1_u64(pg, in_mem + 0, ca1); svst1_u64(pg, in_mem + 8, t1);
                        svst1_u64(pg, in_mem + 16, ca0); svst1_u64(pg, in_mem + 24, b0);
                        break;
                    }
                    case CircuitInputKind::VnOuterCount: {
                        svuint64_t t0 = sveor_u64_x(pg, w, e), c0 = svand_u64_x(pg, w, e);
                        svuint64_t t1 = sveor_u64_x(pg, n, s_v), c1 = svand_u64_x(pg, n, s_v);
                        svuint64_t b0 = sveor_u64_x(pg, t0, t1), c01 = svand_u64_x(pg, t0, t1);
                        svst1_u64(pg, in_mem + 0, svand_u64_x(pg, c0, c1));
                        svst1_u64(pg, in_mem + 8, sveor3_u64(c0, c1, c01));
                        svst1_u64(pg, in_mem + 16, b0);
                        svst1_u64(pg, in_mem + 24, c);
                        break;
                    }
                    case CircuitInputKind::VnTotalCount: {
                        svuint64_t d0 = sveor_u64_x(pg, w, e), s0 = sveor_u64_x(pg, d0, c), c0 = svbsl_u64(c, w, d0);
                        svuint64_t d1 = sveor_u64_x(pg, n, s_v), b0 = sveor_u64_x(pg, d1, s0), c1 = svbsl_u64(s0, n, d1);
                        svst1_u64(pg, in_mem + 0, svand_u64_x(pg, c0, c1));
                        svst1_u64(pg, in_mem + 8, sveor_u64_x(pg, c0, c1));
                        svst1_u64(pg, in_mem + 16, b0);
                        break;
                    }
                    case CircuitInputKind::VnDirect5:
                        svst1_u64(pg, in_mem + 0, n); svst1_u64(pg, in_mem + 8, w);
                        svst1_u64(pg, in_mem + 16, c); svst1_u64(pg, in_mem + 24, e);
                        svst1_u64(pg, in_mem + 32, s_v);
                        break;
                    case CircuitInputKind::MooreDirect9:
                        svst1_u64(pg, in_mem + 0, nw); svst1_u64(pg, in_mem + 8, n); svst1_u64(pg, in_mem + 16, ne);
                        svst1_u64(pg, in_mem + 24, w); svst1_u64(pg, in_mem + 32, c); svst1_u64(pg, in_mem + 40, e);
                        svst1_u64(pg, in_mem + 48, sw); svst1_u64(pg, in_mem + 56, s_v); svst1_u64(pg, in_mem + 64, se);
                        break;
                }
                for (size_t i = 0; i < ng; ++i) {
                    const Gate& g = circuit.gates[i];
                    svuint64_t res;
                    switch (g.op) {
                        case GateOp::Input:  res = svld1_u64(pg, in_mem + g.a * 8); break;
                        case GateOp::Const0: res = svdup_u64(0ULL); break;
                        case GateOp::Const1: res = svdup_u64(~0ULL); break;
                        case GateOp::Not:    res = svnot_u64_x(pg, svld1_u64(pg, gmem + g.a * 8)); break;
                        case GateOp::And:    res = svand_u64_x(pg, svld1_u64(pg, gmem + g.a * 8), svld1_u64(pg, gmem + g.b * 8)); break;
                        case GateOp::Or:     res = svorr_u64_x(pg, svld1_u64(pg, gmem + g.a * 8), svld1_u64(pg, gmem + g.b * 8)); break;
                        case GateOp::Xor:    res = sveor_u64_x(pg, svld1_u64(pg, gmem + g.a * 8), svld1_u64(pg, gmem + g.b * 8)); break;
                        case GateOp::AndNot: res = svbic_u64_x(pg, svld1_u64(pg, gmem + g.a * 8), svld1_u64(pg, gmem + g.b * 8)); break;
                        case GateOp::OrNot:  res = svorr_u64_x(pg, svld1_u64(pg, gmem + g.a * 8), svnot_u64_x(pg, svld1_u64(pg, gmem + g.b * 8))); break;
                        case GateOp::Xor3:   res = sveor3_u64(svld1_u64(pg, gmem + g.a * 8), svld1_u64(pg, gmem + g.b * 8), svld1_u64(pg, gmem + g.c * 8)); break;
                        case GateOp::Bsl:    res = svbsl_u64(svld1_u64(pg, gmem + g.b * 8), svld1_u64(pg, gmem + g.c * 8), svld1_u64(pg, gmem + g.a * 8)); break;
                        case GateOp::Bcax:   res = svbcax_u64(svld1_u64(pg, gmem + g.a * 8), svld1_u64(pg, gmem + g.b * 8), svld1_u64(pg, gmem + g.c * 8)); break;
                    }
                    svst1_u64(pg, gmem + i * 8, res);
                }
                svuint64_t out = circuit.output_node >= 0
                                     ? svld1_u64(pg, gmem + circuit.output_node * 8)
                                     : svdup_u64(0ULL);
                svst1_u64(pg, dp, out);
                nw = w; n = c; ne = e; w = sw; c = s_v; e = se;
            }
        }
        if (H_zero > 0) {
            int64_t gy0 = r_feed - int64_t(t + 1);
            if (gy0 < 0 || gy0 + B > H_zero) {
                svuint64_t vz = svdup_u64(0ULL);
                for (int i = 0; i < B; ++i) {
                    int64_t gy = gy0 + i;
                    if (gy < 0 || gy >= H_zero) {
                        uint64_t* r = nxt + size_t(2 + i) * stride_u64;
                        for (int v = 0; v < num_z; ++v) svst1_u64(pg, r + v * 8, vz);
                    }
                }
            }
        }
        if (clamp_left_words > 0) {
            for (int i = 0; i < B; ++i) {
                uint64_t* r = nxt + size_t(2 + i) * stride_u64;
                for (int w = 0; w < clamp_left_words; ++w) r[w] = 0ULL;
            }
        }
        if (clamp_right_word >= 0) {
            for (int i = 0; i < B; ++i) {
                uint64_t* r = nxt + size_t(2 + i) * stride_u64;
                r[clamp_right_word] &= clamp_right_mask;
                for (int w = clamp_right_word + 1; w < active_w; ++w) r[w] = 0ULL;
            }
        }
        uint64_t* tmp = cur; cur = nxt; nxt = tmp;
    }
    return cur;
}

// ============================================================================
// 4. Exact Word / Tile Boundary Helpers
// ============================================================================

inline uint64_t extract_linear_bits(const uint64_t* row, uint32_t pos, uint32_t len) {
    uint32_t widx = pos >> 6;
    uint32_t boff = pos & 63u;
    uint64_t v = row[widx] >> boff;
    if (boff > 0 && boff + len > 64u) {
        v |= row[widx + 1] << (64u - boff);
    }
    if (len < 64u) {
        v &= (1ULL << len) - 1ULL;
    }
    return v;
}

static inline void load_tile_row_words(const uint64_t* src_row,
                                       uint32_t W, uint32_t nw,
                                       uint64_t tail_mask,
                                       int64_t start_bit,
                                       BoundaryMode boundary,
                                       uint64_t* dst, int count_words) {
    if (start_bit >= 0 && start_bit + int64_t(count_words) * 64 <= int64_t(W)) {
        std::memcpy(dst, src_row + (start_bit >> 6), size_t(count_words) * sizeof(uint64_t));
        return;
    }

    const int64_t start_w = start_bit >> 6;
    if (boundary == BoundaryMode::Zero) {
        int i = 0;
        if (start_w < 0) {
            int z = static_cast<int>(std::min<int64_t>(count_words, -start_w));
            std::memset(dst, 0, size_t(z) * sizeof(uint64_t));
            i += z;
        }
        int64_t w0 = start_w + i;
        if (i < count_words && w0 < int64_t(nw)) {
            int c = static_cast<int>(std::min<int64_t>(count_words - i, int64_t(nw) - w0));
            std::memcpy(dst + i, src_row + w0, size_t(c) * sizeof(uint64_t));
            if (w0 + c == int64_t(nw)) {
                dst[i + c - 1] &= tail_mask;
            }
            i += c;
        }
        if (i < count_words) {
            std::memset(dst + i, 0, size_t(count_words - i) * sizeof(uint64_t));
        }
        return;
    }

    if ((W & 63u) == 0u) {
        int64_t pos = start_w % int64_t(nw);
        if (pos < 0) pos += int64_t(nw);
        int rem = count_words;
        uint64_t* out = dst;
        while (rem > 0) {
            int chunk = static_cast<int>(std::min<int64_t>(rem, int64_t(nw) - pos));
            std::memcpy(out, src_row + pos, size_t(chunk) * sizeof(uint64_t));
            out += chunk;
            rem -= chunk;
            pos = 0;
        }
        return;
    }

    for (int i = 0; i < count_words; ++i) {
        int64_t b = (start_bit + int64_t(i) * 64) % int64_t(W);
        if (b < 0) b += int64_t(W);
        uint32_t pos = static_cast<uint32_t>(b);
        uint32_t avail = W - pos;
        if (avail >= 64u) {
            dst[i] = extract_linear_bits(src_row, pos, 64u);
        } else {
            uint64_t lo = extract_linear_bits(src_row, pos, avail);
            uint64_t hi = extract_linear_bits(src_row, 0u, 64u - avail);
            dst[i] = lo | (hi << avail);
        }
    }
}

template <typename WordFn>
static inline uint64_t step_exact_word(WordFn&& word_fn,
                                       const uint64_t* r_top,
                                       const uint64_t* r_mid,
                                       const uint64_t* r_bot,
                                       uint32_t w, uint32_t W, uint32_t nw,
                                       uint64_t tail_mask, BoundaryMode boundary) {
    const uint32_t rem = W & 63u;
    const uint32_t last_bit = (W - 1u) & 63u;

    auto get_triplet = [&](const uint64_t* r, uint64_t& cur, uint64_t& left, uint64_t& right) {
        if (!r) {
            cur = 0ULL; left = 0ULL; right = 0ULL;
            return;
        }
        cur = r[w];
        if (w == nw - 1) cur &= tail_mask;

        if (w > 0) {
            left = r[w - 1];
        } else if (boundary == BoundaryMode::Toroidal) {
            uint64_t wrap_bit = (r[nw - 1] >> last_bit) & 1ULL;
            left = wrap_bit << 63;
        } else {
            left = 0ULL;
        }

        if (w + 1 < nw) {
            right = r[w + 1];
        } else if (boundary == BoundaryMode::Toroidal) {
            uint64_t wrap_bit = r[0] & 1ULL;
            if (rem == 0u) {
                right = wrap_bit;
            } else {
                cur |= (wrap_bit << rem);
                right = 0ULL;
            }
        } else {
            right = 0ULL;
        }
    };

    uint64_t top, topL, topR;
    uint64_t mid, midL, midR;
    uint64_t bot, botL, botR;
    get_triplet(r_top, top, topL, topR);
    get_triplet(r_mid, mid, midL, midR);
    get_triplet(r_bot, bot, botL, botR);

    uint64_t out = word_fn(top, mid, bot, topL, midL, botL, topR, midR, botR);
    if (w == nw - 1) out &= tail_mask;
    return out;
}

// ============================================================================
// 5. Execution Dispatchers (Single-Step Parallel + Blocked Skewed Wavefront)
// ============================================================================

struct ActiveKernelSet {
    bool use_sme2 = false;
    const CompiledCpuKernels* jit = nullptr;
    bool is_builtin_gol = false;
    std::shared_ptr<SynthesizedCircuit> interp_circuit;
    uint32_t op_count = 0;
    uint32_t dual_unit_w = 2;
    std::string detail;

    inline uint64_t eval_word(uint64_t top, uint64_t mid, uint64_t bot,
                              uint64_t topL, uint64_t midL, uint64_t botL,
                              uint64_t topR, uint64_t midR, uint64_t botR) const {
        if (jit) return jit->step_word_u64(top, mid, bot, topL, midL, botL, topR, midR, botR);
        if (is_builtin_gol) return builtin_gol_word_u64(top, mid, bot, topL, midL, botL, topR, midR, botR);
        return eval_circuit_word_u64(*interp_circuit, top, mid, bot, topL, midL, botL, topR, midR, botR);
    }
};

static ActiveKernelSet resolve_kernels(const Rule& rule, bool use_sme2, bool enable_jit) {
    ActiveKernelSet ks;
    ks.use_sme2 = use_sme2;
    if (enable_jit) {
        ks.jit = CpuJitCache::instance().get_or_compile(rule);
        if (ks.jit) {
            ks.op_count = ks.jit->op_count;
            ks.dual_unit_w = ks.jit->dual_unit_w;
            ks.detail = (use_sme2 ? "SME2+" : (ks.dual_unit_w == 5u ? "NEON+Scal(2N1S)+" : (ks.dual_unit_w == 6u ? "NEON+Scal(2N2S)+" : (ks.jit->input_kind == CircuitInputKind::MooreDirect9 ? "NEON(1W-U3)+" : "NEON+")))) + ks.jit->detail;
            return ks;
        }
    }
    if (rule.rule_class == RuleClass::MooreOuterTotalistic && rule.code == 224u) {
        ks.is_builtin_gol = true;
        ks.op_count = 4;
        ks.dual_unit_w = 5;
        ks.detail = use_sme2 ? "SME2+BuiltinGoL" : "NEON+Scal(2N1S)+BuiltinGoL";
        return ks;
    }
    ks.interp_circuit = std::make_shared<SynthesizedCircuit>(synthesize_rule(rule, TargetArch::ARM64));
    ks.op_count = ks.interp_circuit->op_count;
    ks.dual_unit_w = 2;
    ks.detail = std::string(use_sme2 ? "SME2+Interp(" : "NEON+Interp(") +
                ks.interp_circuit->strategy_name + ", " +
                std::to_string(ks.interp_circuit->op_count) + " ops)";
    return ks;
}

static bool try_trivial_rule_strip(const Rule& rule, const BitGrid& src, BitGrid& dst,
                                   uint32_t row_start, uint32_t row_end, uint64_t steps) {
    if (steps == 0) {
        if (&src != &dst) {
            const uint32_t nw = (src.width() + 63u) >> 6;
            for (uint32_t y = row_start; y < row_end; ++y) {
                std::memcpy(dst.row_ptr(y), src.row_ptr(y), size_t(nw) * sizeof(uint64_t));
            }
        }
        return true;
    }
    const uint32_t W = src.width();
    const uint32_t nw = (W + 63u) >> 6;
    const uint64_t tail_mask = make_tail_mask(W);

    if (rule.rule_class == RuleClass::Constant0) {
        for (uint32_t y = row_start; y < row_end; ++y) {
            std::memset(dst.row_ptr(y), 0, size_t(src.stride_u64()) * sizeof(uint64_t));
        }
        return true;
    }
    if (rule.rule_class == RuleClass::Constant1) {
        for (uint32_t y = row_start; y < row_end; ++y) {
            uint64_t* r = dst.row_ptr(y);
            for (uint32_t w = 0; w + 1 < nw; ++w) r[w] = ~0ULL;
            if (nw > 0) r[nw - 1] = tail_mask;
            for (uint32_t w = nw; w < dst.stride_u64(); ++w) r[w] = 0ULL;
        }
        return true;
    }
    if (rule.rule_class == RuleClass::Identity) {
        if (&src != &dst) {
            for (uint32_t y = row_start; y < row_end; ++y) {
                std::memcpy(dst.row_ptr(y), src.row_ptr(y), size_t(nw) * sizeof(uint64_t));
                if (nw > 0) dst.row_ptr(y)[nw - 1] &= tail_mask;
            }
        }
        return true;
    }
    return false;
}

// 1-step parallel strip execution: src -> dst for rows [row_start, row_end)
static void run_single_step_strip(const ActiveKernelSet& ks,
                                  const BitGrid& src, BitGrid& dst,
                                  uint32_t row_start, uint32_t row_end,
                                  BoundaryMode boundary, int num_threads) {
    const uint32_t W = src.width();
    const uint32_t H = src.height();
    if (W == 0 || H == 0 || row_start >= row_end) return;

    const uint32_t nw = (W + 63u) >> 6;
    const uint64_t tail_mask = make_tail_mask(W);
    const int stride = static_cast<int>(src.stride_u64());

    auto word_eval = [&](uint64_t t, uint64_t m, uint64_t b,
                         uint64_t tL, uint64_t mL, uint64_t bL,
                         uint64_t tR, uint64_t mR, uint64_t bR) -> uint64_t {
        return ks.eval_word(t, m, b, tL, mL, bL, tR, mR, bR);
    };

    auto eval_full_row_scalar = [&](uint32_t y) {
        const uint64_t* r_top = (y > 0) ? src.row_ptr(y - 1)
                                        : (boundary == BoundaryMode::Toroidal ? src.row_ptr(H - 1) : nullptr);
        const uint64_t* r_mid = src.row_ptr(y);
        const uint64_t* r_bot = (y + 1 < H) ? src.row_ptr(y + 1)
                                            : (boundary == BoundaryMode::Toroidal ? src.row_ptr(0) : nullptr);
        uint64_t* r_dst = dst.row_ptr(y);
        for (uint32_t w = 0; w < nw; ++w) {
            r_dst[w] = step_exact_word(word_eval, r_top, r_mid, r_bot, w, W, nw, tail_mask, boundary);
        }
    };

    const uint32_t rows = row_end - row_start;
    const bool can_simd_sme2 = ks.use_sme2 && (ks.jit != nullptr || ks.is_builtin_gol) && (nw >= 18) && (H >= 3);
    const bool can_simd_neon = !ks.use_sme2 && (nw >= 6) && (H >= 3);

    if (!can_simd_sme2 && !can_simd_neon) {
        const uint32_t chunk = std::max<uint32_t>(1, rows / 64);
        const uint32_t num_chunks = (rows + chunk - 1) / chunk;
        PersistentThreadPool::instance().parallel_for(num_chunks, num_threads, [&](int, uint32_t ci) {
            uint32_t y0 = row_start + ci * chunk;
            uint32_t y1 = std::min(row_end, y0 + chunk);
            for (uint32_t y = y0; y < y1; ++y) {
                eval_full_row_scalar(y);
            }
        });
        return;
    }

    uint32_t inner_y0 = row_start;
    uint32_t inner_y1 = row_end;
    if (inner_y0 == 0) {
        eval_full_row_scalar(0);
        inner_y0 = 1;
    }
    if (inner_y1 == H && inner_y1 > inner_y0) {
        eval_full_row_scalar(H - 1);
        inner_y1 = H - 1;
    }
    if (inner_y0 >= inner_y1) return;

    const uint32_t inner_rows = inner_y1 - inner_y0;
    const uint32_t chunk_h = std::max<uint32_t>(8, std::min<uint32_t>(64, (inner_rows + 35) / 36));
    const uint32_t num_chunks = (inner_rows + chunk_h - 1) / chunk_h;

    if (can_simd_sme2) {
        const int num_z = static_cast<int>((nw - 9) / 8);
        const uint32_t simd_start_w = 8;
        const uint32_t simd_end_w = simd_start_w + uint32_t(num_z) * 8;

        PersistentThreadPool::instance().parallel_for(num_chunks, num_threads, [&](int, uint32_t ci) {
            int y0 = static_cast<int>(inner_y0 + ci * chunk_h);
            int y1 = static_cast<int>(std::min(inner_y1, inner_y0 + (ci + 1) * chunk_h));
            if (ks.jit) {
                ks.jit->step_tile_sme2(src.data() + simd_start_w, dst.data() + simd_start_w,
                                       stride, num_z, y0, y1);
            } else {
                builtin_gol_step_tile_sme2(src.data() + simd_start_w, dst.data() + simd_start_w,
                                           stride, num_z, y0, y1);
            }
            for (int y = y0; y < y1; ++y) {
                const uint64_t* r_top = src.row_ptr(y - 1);
                const uint64_t* r_mid = src.row_ptr(y);
                const uint64_t* r_bot = src.row_ptr(y + 1);
                uint64_t* r_dst = dst.row_ptr(y);
                for (uint32_t w = 0; w < simd_start_w; ++w) {
                    r_dst[w] = step_exact_word(word_eval, r_top, r_mid, r_bot, w, W, nw, tail_mask, boundary);
                }
                for (uint32_t w = simd_end_w; w < nw; ++w) {
                    r_dst[w] = step_exact_word(word_eval, r_top, r_mid, r_bot, w, W, nw, tail_mask, boundary);
                }
            }
        });
    } else {
        // NEON+Scalar loads read [col-1 .. col+width], so starting at word 2 and ending <= nw - 1 is strictly in-bounds!
        const uint32_t simd_start_w = 2;
        const uint32_t simd_end_w = nw - 1;
        const int active_w = static_cast<int>(simd_end_w - simd_start_w);

        PersistentThreadPool::instance().parallel_for(num_chunks, num_threads, [&](int, uint32_t ci) {
            int y0 = static_cast<int>(inner_y0 + ci * chunk_h);
            int y1 = static_cast<int>(std::min(inner_y1, inner_y0 + (ci + 1) * chunk_h));
            if (ks.jit) {
                ks.jit->step_tile_neon(src.data() + simd_start_w, dst.data() + simd_start_w,
                                       stride, active_w, y0, y1);
            } else if (ks.is_builtin_gol) {
                builtin_gol_step_tile_neon(src.data() + simd_start_w, dst.data() + simd_start_w,
                                           stride, active_w, y0, y1);
            } else {
                interp_step_tile_neon(*ks.interp_circuit, src.data() + simd_start_w, dst.data() + simd_start_w,
                                      stride, active_w, y0, y1);
            }
            for (int y = y0; y < y1; ++y) {
                const uint64_t* r_top = src.row_ptr(y - 1);
                const uint64_t* r_mid = src.row_ptr(y);
                const uint64_t* r_bot = src.row_ptr(y + 1);
                uint64_t* r_dst = dst.row_ptr(y);
                for (uint32_t w = 0; w < simd_start_w; ++w) {
                    r_dst[w] = step_exact_word(word_eval, r_top, r_mid, r_bot, w, W, nw, tail_mask, boundary);
                }
                for (uint32_t w = simd_end_w; w < nw; ++w) {
                    r_dst[w] = step_exact_word(word_eval, r_top, r_mid, r_bot, w, W, nw, tail_mask, boundary);
                }
            }
        });
    }
}

// Blocked Time-Skewed Ring-Buffer Wavefront Tiling (L1D-resident for K = 1..256!):
// Advances global rows [row_start, row_end) of `src` by `K` steps (1 <= K <= 256) into `dst`.
// Supports BOTH full-grid buffers (`src_is_full_grid=true`, `src_y_base=dst_y_base=0`) AND
// compact linear strip ping-pong buffers (`src_y_base`, `dst_y_base`, `global_H`) for zero-copy
// sub-chunked `cpu_run_strip_k`!
// Requires W >= 64. 100% bit-exact for both Toroidal and Zero boundaries (including B0 strobing rules!).
static void run_skewed_wavefront_strip(const ActiveKernelSet& ks,
                                       const BitGrid& src, BitGrid& dst,
                                       int64_t row_start, int64_t row_end,
                                       uint32_t K,
                                       BoundaryMode boundary, int num_threads,
                                       int64_t src_y_base = 0,
                                       int64_t dst_y_base = 0,
                                       bool src_is_full_grid = true,
                                       int64_t global_H = -1) {
    const uint32_t W = src.width();
    const int64_t H_glob = (global_H > 0) ? global_H : static_cast<int64_t>(src.height());
    const uint32_t nw = (W + 63u) >> 6;
    const uint64_t tail_mask = make_tail_mask(W);
    if (row_start >= row_end) return;
    const uint32_t strip_h = static_cast<uint32_t>(row_end - row_start);

    auto& pool = PersistentThreadPool::instance();
    const int nthreads = num_threads > 0 ? std::min(num_threads, pool.hw_threads()) : pool.hw_threads();

    // Horizontal light-cone halo: K cells = ceil(K / 64) words on EACH side (1..4 words for K=1..256!)
    const uint32_t halo_w = (K + 63u) >> 6;

    // Choose L1D-optimal strip width matching our dual-issue unit width (5 for 2N+1S, 6 for 2N+2S, 8 for SME2)!
    // Choosing tile_w_words = target_active - 2*halo_w ensures full tiles are EXACT multiples
    // of dual_unit_w (100% dual-issue, zero remainder!) while fitting cleanly in L1D!
    uint32_t tile_w_words = 28u;
    if (ks.use_sme2) {
        uint32_t target_act = (K <= 64u) ? 32u : 40u;
        tile_w_words = (target_act > 2u * halo_w) ? (target_act - 2u * halo_w) : 8u;
    } else if (ks.op_count > 24u) {
        // Compute-bound heavy 512-bit rules:
        // - Full grids (strip_h >= 6144): 48w (3 cols on 8K, 4.5% horiz halo -> 305+ Gc/s!)
        // - Hybrid strips (strip_h < 6144): 28w (5 cols, 256B L1D stride, halves vertical strip count -> 270+ Gc/s!)
        uint32_t target_act = (strip_h >= 6144u) ? 48u : 28u;
        tile_w_words = (target_act > 2u * halo_w) ? (target_act - 2u * halo_w) : 16u;
    } else if (ks.dual_unit_w == 6u) {
        // 2xNEON + 2xScalar (6 words): 30w on 8K (5 cols, ALL exact mult of 6, 256B stride!), 42w on 16K+ (7 cols, ALL exact mult of 6!)
        uint32_t target_act = (K <= 64u) ? (nw >= 192u ? 42u : 30u)
                                         : ((K <= 128u) ? 36u : 42u);
        tile_w_words = (target_act > 2u * halo_w) ? (target_act - 2u * halo_w) : 12u;
    } else if (ks.dual_unit_w == 5u) {
        // 2xNEON + 1xScalar (5 words): 25w on 8K (6 cols, exact mult of 5), 40w on 16K+ (7 cols, ALL exact mult of 5!)
        uint32_t target_act = (K <= 64u) ? (nw >= 192u ? 40u : 25u)
                                         : ((K <= 128u) ? 35u : 40u);
        tile_w_words = (target_act > 2u * halo_w) ? (target_act - 2u * halo_w) : 10u;
    } else {
        uint32_t target_act = 30u;
        tile_w_words = (target_act > 2u * halo_w) ? (target_act - 2u * halo_w) : 12u;
    }

    uint32_t tiles_x = std::max<uint32_t>(1u, (nw + tile_w_words - 1u) / tile_w_words);
    if (nw >= 32u && strip_h < 256u && tiles_x < 4u) {
        tiles_x = 4u;
        tile_w_words = (nw + tiles_x - 1u) / tiles_x;
    }
    // For high-K hybrid strips (K > 128, e.g. 4096 rows @ K=256), snap tiles_x so tiles_x*2 >= nthreads
    // to avoid forcing tiles_y=3 (which inflates both vertical halo and heterogeneous barrier tail!).
    if (K > 128u && nthreads >= 4 && strip_h < K * 24u && nw >= static_cast<uint32_t>(nthreads) * 8u) {
        uint32_t want_tx = (static_cast<uint32_t>(nthreads) + 1u) / 2u;
        if (tiles_x < want_tx && nw / want_tx >= 16u) {
            tiles_x = want_tx;
            tile_w_words = (nw + tiles_x - 1u) / tiles_x;
        }
    }
    // Avoid a tiny sliver last tile (< 6 words) when nw >= 32 by balancing if needed
    if (tiles_x >= 2u && (nw % tile_w_words) > 0u && (nw % tile_w_words) < 6u) {
        uint32_t bal = (nw + tiles_x - 1u) / tiles_x;
        if (!ks.use_sme2 && ks.dual_unit_w >= 5u) {
            uint32_t u = ks.dual_unit_w;
            uint32_t act = ((bal + 2u * halo_w + u - 1u) / u) * u;
            if (act > 2u * halo_w && (act - 2u * halo_w) < tile_w_words) {
                bal = act - 2u * halo_w;
            }
        }
        tile_w_words = bal;
    }
    tiles_x = (nw + tile_w_words - 1u) / tile_w_words;

    // Build vertical tile partition using Guided Self-Scheduling (GSS) when strip_h is tall enough:
    // Large low-halo strips run first on all 18 cores; geometrically tapered smaller strips run last
    // to absorb the heterogeneous 6 Super + 12 Performance core finish-time skew (<2% barrier tail!).
    struct WaveTile {
        uint32_t w0, tw;
        int64_t y0;
        uint32_t th;
    };
    std::vector<std::pair<int64_t, uint32_t>> y_strips;
    const bool use_gss = (nthreads >= 2) && (strip_h >= K * 24u) && (strip_h >= 512u);
    if (use_gss) {
        const uint32_t r_init = std::max<uint32_t>(1u, static_cast<uint32_t>(nthreads) / tiles_x);
        const uint32_t h_big = std::max<uint32_t>(K * 8u, (strip_h * 52u) / (100u * r_init));
        const uint32_t min_tail_h = std::max<uint32_t>(64u, std::min<uint32_t>(h_big / 3u, K * 10u));
        int64_t cur_y = row_start;
        uint32_t rem_h = strip_h;
        for (uint32_t i = 0; i < r_init && rem_h > 0; ++i) {
            uint32_t h = (rem_h > h_big + min_tail_h) ? h_big : rem_h;
            y_strips.emplace_back(cur_y, h);
            cur_y += static_cast<int64_t>(h);
            rem_h -= h;
        }
        const double div = std::max(2.6, double(r_init) * 1.15);
        while (rem_h > 0) {
            if (rem_h <= (min_tail_h * 3u) / 2u) {
                y_strips.emplace_back(cur_y, rem_h);
                break;
            }
            uint32_t h = std::max<uint32_t>(min_tail_h, static_cast<uint32_t>(double(rem_h) / div));
            if (rem_h > h && (rem_h - h) < (min_tail_h * 3u) / 4u) {
                h = rem_h / 2u;
            }
            h = std::min(h, rem_h);
            y_strips.emplace_back(cur_y, h);
            cur_y += static_cast<int64_t>(h);
            rem_h -= h;
        }
    } else {
        uint32_t target_tiles = static_cast<uint32_t>(nthreads) * 3u;
        uint32_t tiles_y = std::max<uint32_t>(1u, (target_tiles + tiles_x - 1u) / tiles_x);
        uint32_t min_strip_h = std::max<uint32_t>(32u, (K > 64u) ? (K * 6u) : (K * 4u));
        uint32_t max_tiles_y = std::max<uint32_t>(1u, strip_h / min_strip_h);
        tiles_y = std::min(tiles_y, max_tiles_y);
        if (tiles_x * tiles_y < static_cast<uint32_t>(nthreads) && strip_h >= 32u) {
            uint32_t want_ty = (static_cast<uint32_t>(nthreads) + tiles_x - 1u) / tiles_x;
            tiles_y = std::min(want_ty, std::max<uint32_t>(1u, strip_h / 16u));
        }
        uint32_t tile_h = (strip_h + tiles_y - 1u) / tiles_y;
        for (int64_t y0 = row_start; y0 < row_end; y0 += static_cast<int64_t>(tile_h)) {
            uint32_t th = static_cast<uint32_t>(std::min<int64_t>(row_end - y0, static_cast<int64_t>(tile_h)));
            y_strips.emplace_back(y0, th);
        }
    }

    std::vector<WaveTile> tiles;
    tiles.reserve(tiles_x * y_strips.size());
    for (const auto& [y0, th] : y_strips) {
        for (uint32_t tx = 0; tx < tiles_x; ++tx) {
            uint32_t w0 = tx * tile_w_words;
            uint32_t tw = std::min(nw, w0 + tile_w_words) - w0;
            tiles.push_back({w0, tw, y0, th});
        }
    }
    // LPT (Longest Processing Time First): largest-area tiles run first, smallest fill the tail!
    std::stable_sort(tiles.begin(), tiles.end(), [](const WaveTile& a, const WaveTile& b) {
        return uint64_t(a.tw) * uint64_t(a.th) > uint64_t(b.tw) * uint64_t(b.th);
    });

    const uint32_t total_tiles = static_cast<uint32_t>(tiles.size());
    const int k_int = static_cast<int>(K);
    const int64_t H_zero = (boundary == BoundaryMode::Zero) ? H_glob : 0;

    pool.parallel_for(total_tiles, nthreads, [&](int tid, uint32_t tile_id) {
        const WaveTile& tl = tiles[tile_id];
        const int64_t y_out0 = tl.y0;
        const uint32_t th = tl.th;
        const int64_t y_out1 = y_out0 + static_cast<int64_t>(th);
        const uint32_t w_out0 = tl.w0;
        const uint32_t tw = tl.tw;
        const uint32_t w_out1 = w_out0 + tw;

        // halo_w left halo words + tw interior words + halo_w right halo words
        const uint32_t min_active_w = tw + 2u * halo_w;
        int num_z = 0;
        int active_w = 0;
        if (ks.use_sme2) {
            num_z = static_cast<int>((min_active_w + 7u) / 8u);
            active_w = num_z * 8;
        } else {
            active_w = static_cast<int>(min_active_w);
        }

        // 64-byte aligned stride with >= 2 dedicated zero guard words (NEON) or 8 zero guard words (SME2)
        const int local_stride = ((active_w + 2 + 7) / 8) * 8;

        // Band height B is an exact multiple of 3 (matches 3x vertical unrolling with ZERO tail rows!)
        // Cap work0 + work1 to <= ~48KB so hot ping-pong buffers ALWAYS stay resident inside the 64KB P-core L1D!
        const uint32_t l1_max_B = (local_stride <= 32) ? 96u
                                : (local_stride <= 40) ? 72u
                                : (local_stride <= 48) ? 60u : 48u;
        const uint32_t max_B = (K > 64u) ? std::min<uint32_t>(l1_max_B, 60u) : l1_max_B;
        const int total_need_rows = static_cast<int>(th) + 2 * k_int;
        const int B = (total_need_rows >= static_cast<int>(max_B))
                          ? static_cast<int>(max_B)
                          : std::max<int>(6, ((total_need_rows + 2) / 3) * 3);

        const size_t seam_rows = size_t(k_int) * 2;
        const size_t work_rows = size_t(B + 2);
        const size_t total_rows_alloc = seam_rows + 2 * work_rows;
        const size_t needed_u64 = total_rows_alloc * size_t(local_stride) + 16;

        auto& sc = pool.scratch(tid);
        sc.ensure(needed_u64);

        // Zero seam rows and guard gaps once per tile
        std::memset(sc.mem, 0, needed_u64 * sizeof(uint64_t));

        uint64_t* seam_base  = sc.mem + 8;
        uint64_t* work0_base = seam_base + seam_rows * size_t(local_stride);
        uint64_t* work1_base = work0_base + work_rows * size_t(local_stride);

        // Horizontal clamping for Zero boundary (exact for any halo_w in 1..4!)
        int clamp_left_words = 0;
        int clamp_right_word = -1;
        uint64_t clamp_right_mask = ~0ULL;
        if (boundary == BoundaryMode::Zero) {
            if (w_out0 < halo_w) {
                clamp_left_words = static_cast<int>(halo_w - w_out0);
            }
            int64_t local_last_valid = int64_t(nw - 1u) - int64_t(w_out0) + int64_t(halo_w);
            if (local_last_valid >= 0 && local_last_valid < active_w) {
                clamp_right_word = static_cast<int>(local_last_valid);
                clamp_right_mask = tail_mask;
            }
        }

        const int64_t start_bit = int64_t(w_out0) * 64 - int64_t(halo_w) * 64;
        const int num_bands = (total_need_rows + B - 1) / B;
        const bool touches_right_edge = (w_out1 == nw);

        for (int b = 0; b < num_bands; ++b) {
            const int64_t r_feed = int64_t(y_out0) - int64_t(k_int) + int64_t(b) * B;
            const int rem_rows = total_need_rows - b * B;
            const int B_cur = (rem_rows >= B) ? B : std::max<int>(2, rem_rows);

            // Load B_cur input rows into work0_base[2 .. B_cur+1]
            for (int i = 0; i < B_cur; ++i) {
                uint64_t* dst_r = work0_base + size_t(2 + i) * size_t(local_stride);
                int64_t gy = r_feed + i;
                if (boundary == BoundaryMode::Zero) {
                    if (gy < 0 || gy >= H_glob) {
                        std::memset(dst_r, 0, size_t(active_w) * sizeof(uint64_t));
                    } else {
                        const uint32_t srow = static_cast<uint32_t>(gy - src_y_base);
                        load_tile_row_words(src.row_ptr(srow),
                                            W, nw, tail_mask, start_bit, boundary, dst_r, active_w);
                    }
                } else if (src_is_full_grid) {
                    int64_t wy = gy % H_glob;
                    if (wy < 0) wy += H_glob;
                    load_tile_row_words(src.row_ptr(static_cast<uint32_t>(wy)),
                                        W, nw, tail_mask, start_bit, boundary, dst_r, active_w);
                } else {
                    const uint32_t srow = static_cast<uint32_t>(gy - src_y_base);
                    load_tile_row_words(src.row_ptr(srow),
                                        W, nw, tail_mask, start_bit, boundary, dst_r, active_w);
                }
            }

            // Advance B_cur-row band through all K time steps completely inside L1D/L2 cache!
            uint64_t* final_work = nullptr;
            if (ks.use_sme2) {
                if (ks.jit) {
                    final_work = ks.jit->run_band_sme2_k(work0_base, work1_base, seam_base,
                                                         local_stride, num_z, B_cur, k_int,
                                                         r_feed, H_zero,
                                                         clamp_left_words, clamp_right_word, clamp_right_mask);
                } else if (ks.is_builtin_gol) {
                    final_work = builtin_gol_run_band_sme2_k(work0_base, work1_base, seam_base,
                                                             local_stride, num_z, B_cur, k_int,
                                                             r_feed, H_zero,
                                                             clamp_left_words, clamp_right_word, clamp_right_mask);
                } else {
                    final_work = interp_run_band_sme2_k(*ks.interp_circuit, work0_base, work1_base, seam_base,
                                                        local_stride, num_z, B_cur, k_int,
                                                        r_feed, H_zero,
                                                        clamp_left_words, clamp_right_word, clamp_right_mask);
                }
            } else {
                if (ks.jit) {
                    final_work = ks.jit->run_band_neon_k(work0_base, work1_base, seam_base,
                                                         local_stride, active_w, B_cur, k_int,
                                                         r_feed, H_zero,
                                                         clamp_left_words, clamp_right_word, clamp_right_mask);
                } else if (ks.is_builtin_gol) {
                    final_work = builtin_gol_run_band_neon_k(work0_base, work1_base, seam_base,
                                                             local_stride, active_w, B_cur, k_int,
                                                             r_feed, H_zero,
                                                             clamp_left_words, clamp_right_word, clamp_right_mask);
                } else {
                    final_work = interp_run_band_neon_k(*ks.interp_circuit, work0_base, work1_base, seam_base,
                                                        local_stride, active_w, B_cur, k_int,
                                                        r_feed, H_zero,
                                                        clamp_left_words, clamp_right_word, clamp_right_mask);
                }
            }

            // Store valid output rows [y_out0, y_out1) back to DRAM!
            const int64_t r_out0 = r_feed - int64_t(k_int);
            const int i_lo = static_cast<int>(std::max<int64_t>(0, y_out0 - r_out0));
            const int i_hi = static_cast<int>(std::min<int64_t>(B_cur, y_out1 - r_out0));
            for (int i = i_lo; i < i_hi; ++i) {
                const int64_t gy = r_out0 + i;
                const uint32_t drow = static_cast<uint32_t>(gy - dst_y_base);
                const uint64_t* src_tile_row = final_work + size_t(2 + i) * size_t(local_stride) + halo_w;
                uint64_t* dst_row = dst.row_ptr(drow) + w_out0;
                std::memcpy(dst_row, src_tile_row, size_t(tw) * sizeof(uint64_t));
                if (touches_right_edge) {
                    dst_row[tw - 1] &= tail_mask;
                }
            }
        }
    });
}

// Reusable pre-faulted BitGrid scratch buffer cache (eliminates 8-32MB OS mmap/page-fault overhead per run!)
class ScratchBitGridPool {
public:
    static ScratchBitGridPool& instance() {
        static ScratchBitGridPool pool;
        return pool;
    }

    BitGrid acquire(uint32_t W, uint32_t H) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (cached_.width() == W && cached_.height() == H && cached_.data() != nullptr) {
                BitGrid out = std::move(cached_);
                return out;
            }
        }
        return BitGrid(W, H);
    }

    void release(BitGrid&& g) {
        if (g.data() == nullptr || g.alloc_bytes() > (128ULL << 20)) return;
        std::lock_guard<std::mutex> lk(mtx_);
        cached_ = std::move(g);
    }

private:
    std::mutex mtx_;
    BitGrid cached_;
};

// Reusable pair of pre-faulted compact strip ping-pong buffers for sub-chunked `cpu_run_strip_k`
// (zero mmap/page-fault overhead across Hybrid chunks, even as cpu_rows adapts slightly!).
class ScratchStripPairPool {
public:
    static ScratchStripPairPool& instance() {
        static ScratchStripPairPool pool;
        return pool;
    }

    std::pair<BitGrid, BitGrid> acquire(uint32_t W, uint32_t min_H) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (a_.width() == W && a_.height() >= min_H && a_.data() != nullptr &&
                b_.width() == W && b_.height() >= min_H && b_.data() != nullptr) {
                return {std::move(a_), std::move(b_)};
            }
        }
        // Add tiny headroom (+256 rows) so adaptive Hybrid rebalance rarely triggers a resize
        uint32_t alloc_H = min_H + ((min_H >= 1024u) ? 256u : 0u);
        return {BitGrid(W, alloc_H), BitGrid(W, alloc_H)};
    }

    void release(BitGrid&& a, BitGrid&& b) {
        if (!a.data() || !b.data() || a.alloc_bytes() > (64ULL << 20)) return;
        std::lock_guard<std::mutex> lk(mtx_);
        a_ = std::move(a);
        b_ = std::move(b);
    }

private:
    std::mutex mtx_;
    BitGrid a_, b_;
};

// Common driver for cpu_run_neon and cpu_run_sme2
static RunStats run_cpu_simd_driver(const Rule& rule, BitGrid& grid, uint64_t steps,
                                    BoundaryMode boundary, bool use_sme2,
                                    int num_threads, int temporal_k, bool enable_jit) {
    RunStats stats;
    stats.backend_used = use_sme2 ? Backend::CpuSme2 : Backend::CpuNeon;
    stats.steps = steps;
    stats.width = grid.width();
    stats.height = grid.height();

    const uint32_t W = grid.width();
    const uint32_t H = grid.height();
    if (W == 0 || H == 0 || steps == 0) {
        stats.kernel_detail = use_sme2 ? "SME2(noop)" : "NEON(noop)";
        return stats;
    }

    auto t0 = Clock::now();

    if (try_trivial_rule_strip(rule, grid, grid, 0, H, steps)) {
        stats.elapsed_sec = elapsed_seconds(t0);
        stats.gcells_per_sec = (stats.elapsed_sec > 0.0)
                                   ? (double(W) * double(H) * double(steps) / stats.elapsed_sec / 1e9)
                                   : 0.0;
        stats.kernel_detail = std::string(use_sme2 ? "SME2+" : "NEON+") + rule_class_name(rule.rule_class);
        return stats;
    }

    ActiveKernelSet ks = resolve_kernels(rule, use_sme2, enable_jit);

    // Choose optimal temporal depth K for blocked time-skewed ring-buffer wavefront:
    // - Heavy 512-bit rules (op_count > 24): K=8 (8x DRAM reduction with <4% halo overhead!)
    // - SME2: K=16 on 8K (fits 64KB P-core L1D), K=32 on 16K+
    // - NEON+Scalar light rules: K=32 on 8K (12KB seam fits 64KB P-core L1D!), K=64 on 16K+
    uint32_t k_max = 1;
    const bool eligible_for_temporal = (W >= 64) && (H >= 8) && (steps >= 4);
    if (eligible_for_temporal) {
        if (temporal_k > 0) {
            k_max = static_cast<uint32_t>(std::clamp(temporal_k, 1, 256));
        } else if (ks.op_count > 24u) {
            k_max = (H >= 256) ? 8u
                  : std::max<uint32_t>(4u, std::min<uint32_t>(8u, H / 2));
        } else if (use_sme2) {
            k_max = (H >= 16384 && steps >= 32) ? 32u
                  : (H >= 64) ? 16u
                  : std::max<uint32_t>(4u, std::min<uint32_t>(16u, H / 2));
        } else if (H >= 1024 && steps >= 32) {
            k_max = (H >= 16384 && steps >= 64) ? 64u : 32u;
        } else {
            k_max = (H >= 64) ? 16u : std::max<uint32_t>(4u, std::min<uint32_t>(16u, H / 2));
        }
    }

    t0 = Clock::now();

    BitGrid tmp = ScratchBitGridPool::instance().acquire(W, H);
    struct TmpGuard {
        BitGrid& g;
        ~TmpGuard() { ScratchBitGridPool::instance().release(std::move(g)); }
    } tmp_guard{tmp};

    if ((W & 63u) != 0u || ((W + 63u) >> 6) != grid.stride_u64()) {
        grid.mask_padding_bits();
    }

    BitGrid* cur = &grid;
    BitGrid* nxt = &tmp;

    uint64_t remaining = steps;
    uint32_t max_k_used = 1;
    while (remaining > 0) {
        if (k_max > 1 && remaining >= 4) {
            uint32_t k = static_cast<uint32_t>(std::min<uint64_t>(remaining, k_max));
            max_k_used = std::max(max_k_used, k);
            run_skewed_wavefront_strip(ks, *cur, *nxt, 0, H, k, boundary, num_threads);
            std::swap(cur, nxt);
            remaining -= k;
        } else {
            run_single_step_strip(ks, *cur, *nxt, 0, H, boundary, num_threads);
            std::swap(cur, nxt);
            remaining -= 1;
        }
    }

    if (cur != &grid) {
        grid.swap(*cur);
    }

    stats.elapsed_sec = elapsed_seconds(t0);
    stats.gcells_per_sec = (stats.elapsed_sec > 0.0)
                               ? (double(W) * double(H) * double(steps) / stats.elapsed_sec / 1e9)
                               : 0.0;
    int eff_threads = num_threads > 0 ? std::min(num_threads, PersistentThreadPool::instance().hw_threads())
                                      : PersistentThreadPool::instance().hw_threads();
    stats.kernel_detail = ks.detail + " [T=" + std::to_string(eff_threads) +
                          ", K=" + std::to_string(max_k_used) + ", SkewRing]";
    return stats;
}

} // anonymous namespace

// ============================================================================
// Public API Implementations
// ============================================================================

void cpu_step_reference(const Rule& rule, const BitGrid& src, BitGrid& dst, BoundaryMode boundary) {
    const uint32_t W = src.width();
    const uint32_t H = src.height();
    if (dst.width() != W || dst.height() != H) {
        dst.resize(W, H);
    }
    if (W == 0 || H == 0) return;

    const uint32_t nw = (W + 63u) >> 6;
    const uint32_t stride = dst.stride_u64();

    auto sample = [&](int64_t x, int64_t y) -> uint8_t {
        if (boundary == BoundaryMode::Zero) {
            if (x < 0 || x >= int64_t(W) || y < 0 || y >= int64_t(H)) return 0;
            return src.get(static_cast<uint32_t>(x), static_cast<uint32_t>(y));
        } else {
            int64_t wx = x % int64_t(W);
            if (wx < 0) wx += int64_t(W);
            int64_t wy = y % int64_t(H);
            if (wy < 0) wy += int64_t(H);
            return src.get(static_cast<uint32_t>(wx), static_cast<uint32_t>(wy));
        }
    };

    for (uint32_t y = 0; y < H; ++y) {
        uint64_t* out_row = dst.row_ptr(y);
        for (uint32_t w = 0; w < nw; ++w) {
            uint64_t acc = 0ULL;
            const uint32_t x_base = w << 6;
            const uint32_t x_lim = std::min(W, x_base + 64u);
            for (uint32_t x = x_base; x < x_lim; ++x) {
                int64_t xi = static_cast<int64_t>(x);
                int64_t yi = static_cast<int64_t>(y);
                uint8_t nw_c = sample(xi - 1, yi - 1);
                uint8_t n_c  = sample(xi,     yi - 1);
                uint8_t ne_c = sample(xi + 1, yi - 1);
                uint8_t w_c  = sample(xi - 1, yi);
                uint8_t c_c  = sample(xi,     yi);
                uint8_t e_c  = sample(xi + 1, yi);
                uint8_t sw_c = sample(xi - 1, yi + 1);
                uint8_t s_c  = sample(xi,     yi + 1);
                uint8_t se_c = sample(xi + 1, yi + 1);
                if (rule.eval_binary_cells(nw_c, n_c, ne_c, w_c, c_c, e_c, sw_c, s_c, se_c)) {
                    acc |= (1ULL << (x & 63u));
                }
            }
            out_row[w] = acc;
        }
        for (uint32_t w = nw; w < stride; ++w) {
            out_row[w] = 0ULL;
        }
    }
}

RunStats cpu_run_reference(const Rule& rule, BitGrid& grid, uint64_t steps, BoundaryMode boundary) {
    RunStats stats;
    stats.backend_used = Backend::CpuScalarRef;
    stats.kernel_detail = "ScalarReference";
    stats.steps = steps;
    stats.width = grid.width();
    stats.height = grid.height();
    if (grid.width() == 0 || grid.height() == 0 || steps == 0) return stats;

    auto t0 = Clock::now();
    BitGrid tmp(grid.width(), grid.height());
    BitGrid* cur = &grid;
    BitGrid* nxt = &tmp;
    for (uint64_t s = 0; s < steps; ++s) {
        cpu_step_reference(rule, *cur, *nxt, boundary);
        std::swap(cur, nxt);
    }
    if (cur != &grid) {
        grid.swap(*cur);
    }
    stats.elapsed_sec = elapsed_seconds(t0);
    stats.gcells_per_sec = (stats.elapsed_sec > 0.0)
                               ? (double(grid.width()) * double(grid.height()) * double(steps) / stats.elapsed_sec / 1e9)
                               : 0.0;
    return stats;
}

RunStats cpu_run_neon(const Rule& rule, BitGrid& grid, uint64_t steps,
                      BoundaryMode boundary, int num_threads, int temporal_k, bool enable_jit) {
    return run_cpu_simd_driver(rule, grid, steps, boundary, /*use_sme2=*/false,
                               num_threads, temporal_k, enable_jit);
}

RunStats cpu_run_sme2(const Rule& rule, BitGrid& grid, uint64_t steps,
                      BoundaryMode boundary, int num_threads, int temporal_k, bool enable_jit) {
    return run_cpu_simd_driver(rule, grid, steps, boundary, /*use_sme2=*/true,
                               num_threads, temporal_k, enable_jit);
}

void cpu_run_strip_k(const Rule& rule, const BitGrid& src, BitGrid& dst,
                     uint32_t row_start, uint32_t row_end, uint32_t k,
                     BoundaryMode boundary, int num_threads, bool enable_jit) {
    const uint32_t W = src.width();
    const uint32_t H = src.height();
    if (W == 0 || H == 0) return;
    row_end = std::min(row_end, H);
    if (row_start >= row_end) return;

    if (try_trivial_rule_strip(rule, src, dst, row_start, row_end, k)) {
        return;
    }

    ActiveKernelSet ks = resolve_kernels(rule, /*use_sme2=*/false, enable_jit);

    if (k == 1) {
        run_single_step_strip(ks, src, dst, row_start, row_end, boundary, num_threads);
        return;
    }

    // Fast L1D-resident blocked time-skewed wavefront path!
    // Sub-chunks k > K_sub into optimal L1D-sized shrinking-halo waves (`halo_w = 1` word!)
    // over compact pre-faulted strip ping-pong buffers (ZERO full-grid copy, 95%+ of standalone speed!).
    if (W >= 64) {
        const uint32_t strip_h = row_end - row_start;
        uint32_t k_sub = 32u;
        if (ks.op_count > 24u) {
            // Heavy 512-bit rules: K_sub=8 matches standalone K=8 and divides K_sync=128 cleanly
            k_sub = 8u;
        } else if (strip_h >= 6144u && W >= 12288u) {
            k_sub = 64u;
        } else {
            // Compact strip ping-pong (<= 18MB) fits inside M5 Pro 24MB L2 cache -> K_sub=32 halves vertical halo!
            k_sub = 32u;
        }

        // Single-pass directly from src -> dst whenever k fits in a single wave!
        if (k <= k_sub || (ks.op_count <= 24u && k <= 64u && strip_h >= 6144u)) {
            run_skewed_wavefront_strip(ks, src, dst,
                                       static_cast<int64_t>(row_start),
                                       static_cast<int64_t>(row_end),
                                       k, boundary, num_threads);
            return;
        }

        // Sub-chunked shrinking-halo waves: compute first step size to find max strip window height
        auto next_step_k = [&](uint32_t rem) -> uint32_t {
            if (rem <= k_sub) return rem;
            // Avoid a tiny 1..3-step final tail wave by splitting evenly when close to k_sub
            if (rem < k_sub + 4u) return rem / 2u;
            return k_sub;
        };

        const uint32_t k0 = next_step_k(k);
        const uint32_t max_pad = k - k0;
        const int64_t win_y0 = (boundary == BoundaryMode::Zero)
                                   ? std::max<int64_t>(0, static_cast<int64_t>(row_start) - static_cast<int64_t>(max_pad))
                                   : (static_cast<int64_t>(row_start) - static_cast<int64_t>(max_pad));
        const int64_t win_y1 = (boundary == BoundaryMode::Zero)
                                   ? std::min<int64_t>(static_cast<int64_t>(H), static_cast<int64_t>(row_end) + static_cast<int64_t>(max_pad))
                                   : (static_cast<int64_t>(row_end) + static_cast<int64_t>(max_pad));
        const int64_t win_h = win_y1 - win_y0;
        const bool use_compact_strip = (win_h > 0 && win_h < static_cast<int64_t>(H));

        const uint32_t buf_h = use_compact_strip ? static_cast<uint32_t>(win_h) : H;
        auto [buf_a, buf_b] = ScratchStripPairPool::instance().acquire(W, buf_h);
        struct StripPairGuard {
            BitGrid& a;
            BitGrid& b;
            ~StripPairGuard() { ScratchStripPairPool::instance().release(std::move(a), std::move(b)); }
        } pair_guard{buf_a, buf_b};

        const BitGrid* cur = &src;
        BitGrid* nxt = &buf_a;
        BitGrid* alt = &buf_b;
        bool cur_is_full = true;
        int64_t cur_y_base = 0;

        uint32_t rem = k;
        while (rem > 0) {
            const uint32_t step_k = next_step_k(rem);
            const uint32_t rem_after = rem - step_k;
            const bool is_last = (rem_after == 0u);

            int64_t out_y0 = static_cast<int64_t>(row_start);
            int64_t out_y1 = static_cast<int64_t>(row_end);
            int64_t out_y_base = 0;
            BitGrid* out_grid = &dst;

            if (!is_last) {
                out_grid = nxt;
                if (use_compact_strip) {
                    out_y0 = (boundary == BoundaryMode::Zero)
                                 ? std::max<int64_t>(0, static_cast<int64_t>(row_start) - static_cast<int64_t>(rem_after))
                                 : (static_cast<int64_t>(row_start) - static_cast<int64_t>(rem_after));
                    out_y1 = (boundary == BoundaryMode::Zero)
                                 ? std::min<int64_t>(static_cast<int64_t>(H), static_cast<int64_t>(row_end) + static_cast<int64_t>(rem_after))
                                 : (static_cast<int64_t>(row_end) + static_cast<int64_t>(rem_after));
                    out_y_base = win_y0;
                } else {
                    out_y0 = 0;
                    out_y1 = static_cast<int64_t>(H);
                    out_y_base = 0;
                }
            }

            run_skewed_wavefront_strip(ks, *cur, *out_grid,
                                       out_y0, out_y1, step_k, boundary, num_threads,
                                       cur_y_base, out_y_base, cur_is_full,
                                       static_cast<int64_t>(H));

            if (!is_last) {
                cur = nxt;
                cur_is_full = !use_compact_strip;
                cur_y_base = out_y_base;
                std::swap(nxt, alt);
            }
            rem -= step_k;
        }
        return;
    }

    // General fallback for tiny widths (W < 64) or very large k > 64:
    BitGrid buf_a(src);
    BitGrid buf_b(W, H);
    BitGrid* cur = &buf_a;
    BitGrid* nxt = &buf_b;
    uint32_t rem = k;
    while (rem > 0) {
        if (W >= 64 && rem >= 4) {
            uint32_t step_k = std::min<uint32_t>(rem, 32u);
            run_skewed_wavefront_strip(ks, *cur, *nxt, 0, H, step_k, boundary, num_threads);
            std::swap(cur, nxt);
            rem -= step_k;
        } else {
            run_single_step_strip(ks, *cur, *nxt, 0, H, boundary, num_threads);
            std::swap(cur, nxt);
            rem -= 1;
        }
    }
    const uint32_t nw = (W + 63u) >> 6;
    const uint64_t tail_mask = make_tail_mask(W);
    for (uint32_t y = row_start; y < row_end; ++y) {
        std::memcpy(dst.row_ptr(y), cur->row_ptr(y), size_t(nw) * sizeof(uint64_t));
        if (nw > 0) dst.row_ptr(y)[nw - 1] &= tail_mask;
    }
}

RowStepU64Fn cpu_get_jit_u64_fn(const Rule& rule) {
    if (rule.rule_class == RuleClass::Constant0) return &builtin_const0_u64;
    if (rule.rule_class == RuleClass::Constant1) return &builtin_const1_u64;
    if (rule.rule_class == RuleClass::Identity)  return &builtin_ident_u64;

    const CompiledCpuKernels* jit = CpuJitCache::instance().get_or_compile(rule);
    if (jit && jit->step_word_u64) {
        return jit->step_word_u64;
    }
    if (rule.rule_class == RuleClass::MooreOuterTotalistic && rule.code == 224u) {
        return &builtin_gol_word_u64;
    }
    return nullptr;
}

} // namespace ca
