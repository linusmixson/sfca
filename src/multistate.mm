// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ca/multistate.hpp"
#include "ca/metal_engine.hpp"

#include <arm_neon.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if __has_feature(objc_arc)
#define CA_MS_RETAIN(x) (x)
#define CA_MS_RELEASE(x) ((void)(x))
#else
#define CA_MS_RETAIN(x) ([(x) retain])
#define CA_MS_RELEASE(x) ([(x) release])
#endif

namespace ca {

// ============================================================================
// 1. Exact Scalar Reference for Multi-State k > 2 Weighted 3x3 Wolfram Rules
// ============================================================================
void multistate_step_reference(const Rule& rule, const ByteGrid& src, ByteGrid& dst, BoundaryMode boundary) {
    const uint32_t W = src.width();
    const uint32_t H = src.height();
    if (W == 0 || H == 0) return;

    const bool toroidal = (boundary == BoundaryMode::Toroidal);
    for (uint32_t y = 0; y < H; ++y) {
        const uint8_t* r_mid = src.row_ptr(y);
        const uint8_t* r_top = nullptr;
        const uint8_t* r_bot = nullptr;
        if (toroidal) {
            r_top = src.row_ptr(y == 0 ? H - 1 : y - 1);
            r_bot = src.row_ptr(y + 1 == H ? 0 : y + 1);
        } else {
            r_top = (y > 0) ? src.row_ptr(y - 1) : nullptr;
            r_bot = (y + 1 < H) ? src.row_ptr(y + 1) : nullptr;
        }
        uint8_t* out = dst.row_ptr(y);

        for (uint32_t x = 0; x < W; ++x) {
            uint8_t nw = 0, n = 0, ne = 0;
            uint8_t w  = 0, c = r_mid[x], e  = 0;
            uint8_t sw = 0, s = 0, se = 0;

            if (toroidal) {
                uint32_t xm = (x == 0) ? (W - 1) : (x - 1);
                uint32_t xp = (x + 1 == W) ? 0 : (x + 1);
                nw = r_top[xm]; n = r_top[x]; ne = r_top[xp];
                w  = r_mid[xm];               e  = r_mid[xp];
                sw = r_bot[xm]; s = r_bot[x]; se = r_bot[xp];
            } else {
                bool has_l = (x > 0);
                bool has_r = (x + 1 < W);
                if (r_top) {
                    nw = has_l ? r_top[x - 1] : 0;
                    n  = r_top[x];
                    ne = has_r ? r_top[x + 1] : 0;
                }
                w = has_l ? r_mid[x - 1] : 0;
                e = has_r ? r_mid[x + 1] : 0;
                if (r_bot) {
                    sw = has_l ? r_bot[x - 1] : 0;
                    s  = r_bot[x];
                    se = has_r ? r_bot[x + 1] : 0;
                }
            }
            out[x] = rule.eval_multistate(nw, n, ne, w, c, e, sw, s, se);
        }
    }
}

// ============================================================================
// 2. High-Speed 18-Core QoS Work-Stealing + L1D Wavefront ARM64 NEON Engine
// ============================================================================
namespace {

int detect_cpu_cores() {
    int ncpu = 0;
    size_t sz = sizeof(ncpu);
    if (sysctlbyname("hw.ncpu", &ncpu, &sz, nullptr, 0) == 0 && ncpu > 0) {
        return ncpu;
    }
    unsigned hc = std::thread::hardware_concurrency();
    return hc > 0 ? int(hc) : 8;
}

static inline uint64_t ms_read_cntvct() {
    uint64_t v;
    asm volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
}

struct alignas(64) MsWorkerScratch {
    uint8_t* mem = nullptr;
    size_t cap_bytes = 0;

    ~MsWorkerScratch() {
        if (mem) std::free(mem);
    }

    uint8_t* ensure(size_t needed) {
        if (needed <= cap_bytes && mem) return mem;
        size_t alloc_sz = std::max<size_t>((needed + 4095) & ~size_t(4095), 65536);
        if (mem) std::free(mem);
        mem = nullptr;
        if (posix_memalign(reinterpret_cast<void**>(&mem), 64, alloc_sz) != 0) {
            throw std::bad_alloc();
        }
        std::memset(mem, 0, alloc_sz);
        cap_bytes = alloc_sz;
        return mem;
    }
};

class MsThreadPool {
public:
    static MsThreadPool& instance() {
        static MsThreadPool pool;
        return pool;
    }

    int hw_threads() const { return max_threads_; }

    MsWorkerScratch& scratch(int tid) { return scratches_[tid]; }

    template <typename Fn>
    void parallel_for(uint32_t num_tasks, int requested_threads, Fn&& fn, bool park_after = false) {
        if (num_tasks == 0) return;
        int nthreads = requested_threads > 0 ? std::min(requested_threads, max_threads_) : max_threads_;
        nthreads = std::max(1, std::min<int>(nthreads, static_cast<int>(num_tasks)));

        if (nthreads == 1) {
            for (uint32_t i = 0; i < num_tasks; ++i) fn(0, i);
            return;
        }

        std::unique_lock<std::mutex> dlk(dispatch_mtx_, std::try_to_lock);
        if (!dlk.owns_lock()) {
            for (uint32_t i = 0; i < num_tasks; ++i) fn(0, i);
            return;
        }

        auto trampoline = [](void* ctx, int tid, uint32_t idx) {
            (*static_cast<std::remove_reference_t<Fn>*>(ctx))(tid, idx);
        };
        current_fn_ = trampoline;
        current_ctx_ = const_cast<void*>(static_cast<const void*>(&fn));
        total_tasks_.store(num_tasks, std::memory_order_relaxed);
        next_task_.store(0, std::memory_order_relaxed);
        active_threads_.store(nthreads, std::memory_order_relaxed);
        done_workers_.store(0, std::memory_order_relaxed);
        main_waiting_.store(false, std::memory_order_relaxed);
        park_after_.store(park_after, std::memory_order_relaxed);
        generation_.fetch_add(1, std::memory_order_release);

        if (parked_workers_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mtx_);
            cv_work_.notify_all();
        }

        run_loop(0);

        const int expected = nthreads - 1;
        if (done_workers_.load(std::memory_order_acquire) < expected) {
            const uint64_t t_end = ms_read_cntvct() + 24000ULL; // 1.0 ms spin wait for stragglers
            while (done_workers_.load(std::memory_order_acquire) < expected) {
                for (int k = 0; k < 64; ++k) {
                    if (done_workers_.load(std::memory_order_acquire) >= expected) break;
                    asm volatile("yield" ::: "memory");
                }
                if (done_workers_.load(std::memory_order_acquire) >= expected) break;
                if (ms_read_cntvct() >= t_end) break;
            }
            if (done_workers_.load(std::memory_order_acquire) < expected) {
                std::unique_lock<std::mutex> lk(mtx_);
                main_waiting_.store(true, std::memory_order_seq_cst);
                cv_done_.wait(lk, [&]() {
                    return done_workers_.load(std::memory_order_acquire) >= expected;
                });
                main_waiting_.store(false, std::memory_order_relaxed);
            }
        }
        current_fn_ = nullptr;
        current_ctx_ = nullptr;
    }

private:
    MsThreadPool() {
        max_threads_ = detect_cpu_cores();
        scratches_.resize(max_threads_);
        workers_.resize(max_threads_ > 1 ? max_threads_ - 1 : 0);
        worker_args_.resize(max_threads_ > 1 ? max_threads_ - 1 : 0);

        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);

        for (int tid = 1; tid < max_threads_; ++tid) {
            worker_args_[tid - 1] = {this, tid};
            pthread_create(&workers_[tid - 1], &attr, &MsThreadPool::worker_trampoline, &worker_args_[tid - 1]);
        }
        pthread_attr_destroy(&attr);
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    }

    ~MsThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            shutdown_.store(true, std::memory_order_release);
            generation_.fetch_add(1, std::memory_order_release);
        }
        cv_work_.notify_all();
        for (auto& pt : workers_) {
            pthread_join(pt, nullptr);
        }
    }

    struct WorkerArg {
        MsThreadPool* self;
        int tid;
    };

    static void* worker_trampoline(void* p) {
        auto* a = static_cast<WorkerArg*>(p);
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        a->self->worker_main(a->tid);
        return nullptr;
    }

    void run_loop(int tid) {
        const uint32_t n = total_tasks_.load(std::memory_order_relaxed);
        auto fn = current_fn_;
        void* ctx = current_ctx_;
        while (true) {
            uint32_t idx = next_task_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n) break;
            fn(ctx, tid, idx);
        }
    }

    void worker_main(int tid) {
        uint64_t seen_gen = 0;
        while (true) {
            // Spin for 6.0 ms (144,000 cntvct_el0 ticks @ 24 MHz) so consecutive K-step passes,
            // live frame ticks, and benchmark iterations wake all 18 threads in <100ns with ZERO
            // futex syscalls, then park cleanly on cv_work_ with 0% CPU when idle!
            // When park_after_ is set (e.g. right before Metal GPU dispatch), park immediately so
            // spinning CPU cores never compete for SoC power with the GPU.
            bool ready = false;
            if (!park_after_.load(std::memory_order_relaxed)) {
                const uint64_t t_end = ms_read_cntvct() + 144000ULL;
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
                            seen_gen = g;
                        }
                        asm volatile("yield" ::: "memory");
                    }
                    if (ready) break;
                    if (shutdown_.load(std::memory_order_acquire)) return;
                    if (park_after_.load(std::memory_order_relaxed)) break;
                    if (ms_read_cntvct() >= t_end) break;
                }
            }
            if (!ready) {
                std::unique_lock<std::mutex> lk(mtx_);
                parked_workers_.fetch_add(1, std::memory_order_seq_cst);
                cv_work_.wait(lk, [&]() {
                    if (shutdown_.load(std::memory_order_acquire)) return true;
                    uint64_t cg = generation_.load(std::memory_order_seq_cst);
                    if (cg != seen_gen) {
                        if (tid < active_threads_.load(std::memory_order_relaxed)) return true;
                        seen_gen = cg;
                    }
                    return false;
                });
                parked_workers_.fetch_sub(1, std::memory_order_acq_rel);
                if (shutdown_.load(std::memory_order_acquire)) return;
                seen_gen = generation_.load(std::memory_order_acquire);
            }
            run_loop(tid);
            int finished = done_workers_.fetch_add(1, std::memory_order_seq_cst) + 1;
            if (finished >= active_threads_.load(std::memory_order_relaxed) - 1 &&
                main_waiting_.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(mtx_);
                cv_done_.notify_one();
            }
        }
    }

    int max_threads_ = 1;
    std::vector<pthread_t> workers_;
    std::vector<WorkerArg> worker_args_;
    std::vector<MsWorkerScratch> scratches_;

    std::mutex dispatch_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    alignas(64) std::atomic<uint64_t> generation_{0};
    std::atomic<int> active_threads_{0};
    std::atomic<bool> shutdown_{false};
    std::atomic<int> parked_workers_{0};
    std::atomic<bool> main_waiting_{false};
    std::atomic<bool> park_after_{false};
    void (*current_fn_)(void*, int, uint32_t) = nullptr;
    void* current_ctx_ = nullptr;
    std::atomic<uint32_t> total_tasks_{0};
    alignas(64) std::atomic<uint32_t> next_task_{0};
    alignas(64) std::atomic<int> done_workers_{0};
};

// Fast NEON LUT lookup structures (16, 32, 48, 64, 128, or 256 entries)
struct NeonLut256 {
    uint8x16_t t1{};
    uint8x16x2_t t2{};
    uint8x16x3_t t3{};
    uint8x16x4_t t4_0{};
    uint8x16x4_t t4_1{};
    uint8x16x4_t t4_2{};
    uint8x16x4_t t4_3{};
    uint8_t scalar[256]{};
    int mode = 0; // 1=16, 2=32, 3=48, 4=64, 5=128, 6=256

    void init(const std::vector<uint8_t>& lut) {
        std::memset(scalar, 0, sizeof(scalar));
        size_t sz = std::min<size_t>(lut.size(), 256);
        if (sz > 0) std::memcpy(scalar, lut.data(), sz);
        t1 = vld1q_u8(scalar);
        t2.val[0] = vld1q_u8(scalar + 0);
        t2.val[1] = vld1q_u8(scalar + 16);
        t3.val[0] = vld1q_u8(scalar + 0);
        t3.val[1] = vld1q_u8(scalar + 16);
        t3.val[2] = vld1q_u8(scalar + 32);
        for (int i = 0; i < 4; ++i) {
            t4_0.val[i] = vld1q_u8(scalar + i * 16);
            t4_1.val[i] = vld1q_u8(scalar + 64 + i * 16);
            t4_2.val[i] = vld1q_u8(scalar + 128 + i * 16);
            t4_3.val[i] = vld1q_u8(scalar + 192 + i * 16);
        }
        if (sz <= 16) mode = 1;
        else if (sz <= 32) mode = 2;
        else if (sz <= 48) mode = 3;
        else if (sz <= 64) mode = 4;
        else if (sz <= 128) mode = 5;
        else mode = 6;
    }
};

template <int LutMode>
static inline __attribute__((always_inline)) uint8x16_t neon_lut_lookup(const NeonLut256& L, uint8x16_t idx) {
    if constexpr (LutMode == 1) {
        return vqtbl1q_u8(L.t1, idx);
    } else if constexpr (LutMode == 2) {
        return vqtbl2q_u8(L.t2, idx);
    } else if constexpr (LutMode == 3) {
        return vqtbl3q_u8(L.t3, idx);
    } else if constexpr (LutMode == 4) {
        return vqtbl4q_u8(L.t4_0, idx);
    } else if constexpr (LutMode == 5) {
        uint8x16_t c64 = vdupq_n_u8(64);
        return vorrq_u8(vqtbl4q_u8(L.t4_0, idx),
                        vqtbl4q_u8(L.t4_1, vsubq_u8(idx, c64)));
    } else {
        uint8x16_t c64 = vdupq_n_u8(64);
        uint8x16_t i1 = vsubq_u8(idx, c64);
        uint8x16_t i2 = vsubq_u8(i1, c64);
        uint8x16_t i3 = vsubq_u8(i2, c64);
        uint8x16_t r01 = vorrq_u8(vqtbl4q_u8(L.t4_0, idx), vqtbl4q_u8(L.t4_1, i1));
        uint8x16_t r23 = vorrq_u8(vqtbl4q_u8(L.t4_2, i2),  vqtbl4q_u8(L.t4_3, i3));
        return vorrq_u8(r01, r23);
    }
}

static inline int wrap_i32(int v, int m) {
    v %= m;
    return v < 0 ? v + m : v;
}

static inline void load_tile_row(const ByteGrid& src, uint8_t* dst_padded,
                                 int x0, int K, int W_in, int gy,
                                 bool toroidal, bool x_interior) {
    const int W = int(src.width());
    const int H = int(src.height());
    constexpr int PAD = 16;
    uint8_t* out = dst_padded + PAD;

    if (!toroidal && (gy < 0 || gy >= H)) {
        std::memset(out, 0, size_t(W_in));
        out[-1] = 0;
        out[W_in] = 0;
        return;
    }
    const int ry = toroidal ? wrap_i32(gy, H) : gy;
    const uint8_t* srow = src.row_ptr(uint32_t(ry));

    if (x_interior) {
        std::memcpy(out, srow + (x0 - K), size_t(W_in));
    } else if (toroidal) {
        int gx0 = x0 - K;
        if (W >= W_in) {
            int sx = wrap_i32(gx0, W);
            int first = std::min(W_in, W - sx);
            std::memcpy(out, srow + sx, size_t(first));
            if (first < W_in) {
                std::memcpy(out + first, srow, size_t(W_in - first));
            }
        } else {
            for (int i = 0; i < W_in; ++i) {
                out[i] = srow[wrap_i32(gx0 + i, W)];
            }
        }
    } else {
        int gx0 = x0 - K;
        int left_zero = std::clamp(-gx0, 0, W_in);
        int copy_start = std::max(0, gx0);
        int copy_end = std::min(W, gx0 + W_in);
        int copy_len = std::max(0, copy_end - copy_start);
        if (left_zero > 0) std::memset(out, 0, size_t(left_zero));
        if (copy_len > 0) std::memcpy(out + left_zero, srow + copy_start, size_t(copy_len));
        int tail = left_zero + copy_len;
        if (tail < W_in) std::memset(out + tail, 0, size_t(W_in - tail));
    }
    out[-1] = 0;
    out[W_in] = 0;
}

// Compute horizontal 3-cell sum h[i] = row[i-1] + row[i] + row[i+1] for i in [0, n_vec*16)
static inline void hsum_row_u8(const uint8_t* __restrict row, uint8_t* __restrict h_out, int n_vec) {
    constexpr int PAD = 16;
    const uint8_t* r = row + PAD;
    uint8_t* h = h_out + PAD;
    uint8x16_t v_prev = vdupq_n_u8(0);
    uint8x16_t v_cur = vld1q_u8(r);
    for (int v = 0; v < n_vec - 1; ++v) {
        uint8x16_t v_next = vld1q_u8(r + (v + 1) * 16);
        uint8x16_t vL = vextq_u8(v_prev, v_cur, 15);
        uint8x16_t vR = vextq_u8(v_cur, v_next, 1);
        vst1q_u8(h + v * 16, vaddq_u8(vaddq_u8(vL, v_cur), vR));
        v_prev = v_cur;
        v_cur = v_next;
    }
    {
        uint8x16_t v_next = vdupq_n_u8(0);
        uint8x16_t vL = vextq_u8(v_prev, v_cur, 15);
        uint8x16_t vR = vextq_u8(v_cur, v_next, 1);
        vst1q_u8(h + (n_vec - 1) * 16, vaddq_u8(vaddq_u8(vL, v_cur), vR));
    }
}

// Fused vertical-sum + LUT + horizontal-sum in a single branchless 2x-unrolled pass!
template <int LutMode>
static inline void step_and_hsum_ones_u8(
    const uint8_t* __restrict ht, const uint8_t* __restrict hm, const uint8_t* __restrict hb,
    uint8_t* __restrict h_out, int n_vec, const NeonLut256& L)
{
    constexpr int PAD = 16;
    const uint8_t* pt = ht + PAD;
    const uint8_t* pm = hm + PAD;
    const uint8_t* pb = hb + PAD;
    uint8_t* ho = h_out + PAD;

    uint8x16_t v_prev = vdupq_n_u8(0);
    uint8x16_t s0 = vaddq_u8(vaddq_u8(vld1q_u8(pt), vld1q_u8(pm)), vld1q_u8(pb));
    uint8x16_t v_cur = neon_lut_lookup<LutMode>(L, s0);

    int v = 0;
    for (; v + 2 < n_vec; v += 2) {
        int off1 = (v + 1) * 16;
        int off2 = (v + 2) * 16;
        uint8x16_t s1 = vaddq_u8(vaddq_u8(vld1q_u8(pt + off1), vld1q_u8(pm + off1)), vld1q_u8(pb + off1));
        uint8x16_t s2 = vaddq_u8(vaddq_u8(vld1q_u8(pt + off2), vld1q_u8(pm + off2)), vld1q_u8(pb + off2));
        uint8x16_t v_n1 = neon_lut_lookup<LutMode>(L, s1);
        uint8x16_t v_n2 = neon_lut_lookup<LutMode>(L, s2);

        uint8x16_t vL0 = vextq_u8(v_prev, v_cur, 15);
        uint8x16_t vR0 = vextq_u8(v_cur, v_n1, 1);
        uint8x16_t vL1 = vextq_u8(v_cur, v_n1, 15);
        uint8x16_t vR1 = vextq_u8(v_n1, v_n2, 1);

        vst1q_u8(ho + v * 16, vaddq_u8(vaddq_u8(vL0, v_cur), vR0));
        vst1q_u8(ho + off1,   vaddq_u8(vaddq_u8(vL1, v_n1),  vR1));
        v_prev = v_n1;
        v_cur = v_n2;
    }
    for (; v < n_vec - 1; ++v) {
        int off = (v + 1) * 16;
        uint8x16_t sn = vaddq_u8(vaddq_u8(vld1q_u8(pt + off), vld1q_u8(pm + off)), vld1q_u8(pb + off));
        uint8x16_t v_next = neon_lut_lookup<LutMode>(L, sn);
        uint8x16_t vL = vextq_u8(v_prev, v_cur, 15);
        uint8x16_t vR = vextq_u8(v_cur, v_next, 1);
        vst1q_u8(ho + v * 16, vaddq_u8(vaddq_u8(vL, v_cur), vR));
        v_prev = v_cur;
        v_cur = v_next;
    }
    {
        uint8x16_t v_next = vdupq_n_u8(0);
        uint8x16_t vL = vextq_u8(v_prev, v_cur, 15);
        uint8x16_t vR = vextq_u8(v_cur, v_next, 1);
        vst1q_u8(ho + (n_vec - 1) * 16, vaddq_u8(vaddq_u8(vL, v_cur), vR));
    }
}

template <int LutMode>
static inline void step_ones_write_dst(
    const uint8_t* __restrict ht, const uint8_t* __restrict hm, const uint8_t* __restrict hb,
    uint8_t* __restrict dst_row, int K, int tw, const NeonLut256& L)
{
    constexpr int PAD = 16;
    const uint8_t* pt = ht + PAD + K;
    const uint8_t* pm = hm + PAD + K;
    const uint8_t* pb = hb + PAD + K;
    int i = 0;
    for (; i + 16 <= tw; i += 16) {
        uint8x16_t s = vaddq_u8(vaddq_u8(vld1q_u8(pt + i), vld1q_u8(pm + i)), vld1q_u8(pb + i));
        vst1q_u8(dst_row + i, neon_lut_lookup<LutMode>(L, s));
    }
    for (; i < tw; ++i) {
        dst_row[i] = L.scalar[uint8_t(pt[i] + pm[i] + pb[i])];
    }
}

template <int LutMode>
static void run_tile_all_ones_wavefront(
    const ByteGrid& src, ByteGrid& dst,
    int x0, int y0, int tw, int th, int K,
    bool toroidal, const NeonLut256& L, uint8_t* scratch)
{
    const int W = int(src.width());
    const int H = int(src.height());
    const int W_in = tw + 2 * K;
    const int n_vec = (W_in + 15) / 16;
    constexpr int PAD = 16;
    const int row_stride = ((PAD + n_vec * 16 + 32) + 63) & ~63;
    const bool x_interior = (x0 >= K) && (x0 + tw + K <= W);
    const int valid_x0 = std::max(0, K - x0);
    const int valid_x1 = std::min(W_in, W - x0 + K);

    // Scratch layout: h_ring[K][4][row_stride] + tmp_row[row_stride]
    uint8_t* h_ring = scratch;
    uint8_t* tmp_row = scratch + size_t(K) * 4u * size_t(row_stride);
    auto h_ptr = [&](int t, int slot) -> uint8_t* {
        return h_ring + (size_t(t) * 4u + size_t(slot & 3)) * size_t(row_stride);
    };

    const int total_f = th + 2 * K;
    for (int f = 0; f < total_f; ++f) {
        int gy0 = y0 - K + f;
        load_tile_row(src, tmp_row, x0, K, W_in, gy0, toroidal, x_interior);
        hsum_row_u8(tmp_row, h_ptr(0, f), n_vec);

        for (int t = 1; t < K; ++t) {
            if (f < 2 * t) break;
            const uint8_t* ht = h_ptr(t - 1, f - 2);
            const uint8_t* hm = h_ptr(t - 1, f - 1);
            const uint8_t* hb = h_ptr(t - 1, f);
            uint8_t* ho = h_ptr(t, f);

            if (!toroidal) {
                int gy_t = y0 - K + f - t;
                if (gy_t < 0 || gy_t >= H) {
                    std::memset(ho + PAD, 0, size_t(n_vec * 16));
                    continue;
                }
                if (!x_interior) {
                    const uint8_t* pt = ht + PAD;
                    const uint8_t* pm = hm + PAD;
                    const uint8_t* pb = hb + PAD;
                    uint8_t* tr = tmp_row + PAD;
                    for (int v = 0; v < n_vec; ++v) {
                        int off = v * 16;
                        uint8x16_t s = vaddq_u8(vaddq_u8(vld1q_u8(pt + off), vld1q_u8(pm + off)), vld1q_u8(pb + off));
                        vst1q_u8(tr + off, neon_lut_lookup<LutMode>(L, s));
                    }
                    if (valid_x0 > 0) std::memset(tr, 0, size_t(valid_x0));
                    if (valid_x1 < n_vec * 16) std::memset(tr + valid_x1, 0, size_t(n_vec * 16 - valid_x1));
                    hsum_row_u8(tmp_row, ho, n_vec);
                    continue;
                }
            }
            step_and_hsum_ones_u8<LutMode>(ht, hm, hb, ho, n_vec, L);
        }

        if (f >= 2 * K) {
            int oy = y0 + (f - 2 * K);
            const uint8_t* ht = h_ptr(K - 1, f - 2);
            const uint8_t* hm = h_ptr(K - 1, f - 1);
            const uint8_t* hb = h_ptr(K - 1, f);
            step_ones_write_dst<LutMode>(ht, hm, hb, dst.row_ptr(uint32_t(oy)) + x0, K, tw, L);
        }
    }
}

// Weighted-row NEON kernels (non-negative weights, max_sum <= 255)
// StencilKind: 0 = VN (w00=w02=w20=w22=0, w01=w21=w10=w12=1), 1 = OuterTotMoore (outer=1, center=w11),
//              2 = SymRows (w0* == w2*), 3 = GeneralU8
template <int LutMode, int StencilKind>
static inline void step_weighted_row_u8(
    const uint8_t* __restrict rt, const uint8_t* __restrict rm, const uint8_t* __restrict rb,
    uint8_t* __restrict out_row, int n_vec,
    const uint8_t w[9], const NeonLut256& L)
{
    constexpr int PAD = 16;
    const uint8_t* pt = rt + PAD;
    const uint8_t* pm = rm + PAD;
    const uint8_t* pb = rb + PAD;
    uint8_t* po = out_row + PAD;

    if constexpr (StencilKind == 0) {
        // Von Neumann outer=1, center=w[4] (branchless inner loop!)
        const uint8x16_t vwc = vdupq_n_u8(w[4]);
        const bool wc2 = (w[4] == 2);
        uint8x16_t m_prev = vdupq_n_u8(0);
        uint8x16_t m_cur = vld1q_u8(pm);
        if (wc2) {
            for (int v = 0; v < n_vec - 1; ++v) {
                int off = v * 16;
                uint8x16_t m_next = vld1q_u8(pm + off + 16);
                uint8x16_t mL = vextq_u8(m_prev, m_cur, 15);
                uint8x16_t mR = vextq_u8(m_cur, m_next, 1);
                uint8x16_t s = vaddq_u8(vaddq_u8(vld1q_u8(pt + off), vld1q_u8(pb + off)),
                                        vaddq_u8(mL, mR));
                s = vaddq_u8(s, vaddq_u8(m_cur, m_cur));
                vst1q_u8(po + off, neon_lut_lookup<LutMode>(L, s));
                m_prev = m_cur; m_cur = m_next;
            }
            {
                int off = (n_vec - 1) * 16;
                uint8x16_t mL = vextq_u8(m_prev, m_cur, 15);
                uint8x16_t mR = vextq_u8(m_cur, vdupq_n_u8(0), 1);
                uint8x16_t s = vaddq_u8(vaddq_u8(vld1q_u8(pt + off), vld1q_u8(pb + off)),
                                        vaddq_u8(mL, mR));
                s = vaddq_u8(s, vaddq_u8(m_cur, m_cur));
                vst1q_u8(po + off, neon_lut_lookup<LutMode>(L, s));
            }
        } else {
            for (int v = 0; v < n_vec - 1; ++v) {
                int off = v * 16;
                uint8x16_t m_next = vld1q_u8(pm + off + 16);
                uint8x16_t mL = vextq_u8(m_prev, m_cur, 15);
                uint8x16_t mR = vextq_u8(m_cur, m_next, 1);
                uint8x16_t s = vaddq_u8(vaddq_u8(vld1q_u8(pt + off), vld1q_u8(pb + off)),
                                        vaddq_u8(mL, mR));
                s = vmlaq_u8(s, m_cur, vwc);
                vst1q_u8(po + off, neon_lut_lookup<LutMode>(L, s));
                m_prev = m_cur; m_cur = m_next;
            }
            {
                int off = (n_vec - 1) * 16;
                uint8x16_t mL = vextq_u8(m_prev, m_cur, 15);
                uint8x16_t mR = vextq_u8(m_cur, vdupq_n_u8(0), 1);
                uint8x16_t s = vaddq_u8(vaddq_u8(vld1q_u8(pt + off), vld1q_u8(pb + off)),
                                        vaddq_u8(mL, mR));
                s = vmlaq_u8(s, m_cur, vwc);
                vst1q_u8(po + off, neon_lut_lookup<LutMode>(L, s));
            }
        }
    } else if constexpr (StencilKind == 1) {
        // Outer-totalistic Moore: all 8 outer = 1, center = w[4] (branchless 2x-unrolled!)
        const uint8x16_t vwc = vdupq_n_u8(w[4]);
        const bool wc2 = (w[4] == 2);
        uint8x16_t tb_prev = vdupq_n_u8(0);
        uint8x16_t tb_cur  = vaddq_u8(vld1q_u8(pt), vld1q_u8(pb));
        uint8x16_t m_prev  = vdupq_n_u8(0);
        uint8x16_t m_cur   = vld1q_u8(pm);
        if (wc2) {
            int v = 0;
            for (; v + 2 < n_vec; v += 2) {
                int off0 = v * 16, off1 = off0 + 16, off2 = off0 + 32;
                uint8x16_t tb1 = vaddq_u8(vld1q_u8(pt + off1), vld1q_u8(pb + off1));
                uint8x16_t m1  = vld1q_u8(pm + off1);
                uint8x16_t tb2 = vaddq_u8(vld1q_u8(pt + off2), vld1q_u8(pb + off2));
                uint8x16_t m2  = vld1q_u8(pm + off2);

                uint8x16_t s0 = vaddq_u8(
                    vaddq_u8(vextq_u8(tb_prev, tb_cur, 15), vextq_u8(tb_cur, tb1, 1)),
                    vaddq_u8(tb_cur, vaddq_u8(vextq_u8(m_prev, m_cur, 15), vextq_u8(m_cur, m1, 1))));
                s0 = vaddq_u8(s0, vaddq_u8(m_cur, m_cur));

                uint8x16_t s1 = vaddq_u8(
                    vaddq_u8(vextq_u8(tb_cur, tb1, 15), vextq_u8(tb1, tb2, 1)),
                    vaddq_u8(tb1, vaddq_u8(vextq_u8(m_cur, m1, 15), vextq_u8(m1, m2, 1))));
                s1 = vaddq_u8(s1, vaddq_u8(m1, m1));

                vst1q_u8(po + off0, neon_lut_lookup<LutMode>(L, s0));
                vst1q_u8(po + off1, neon_lut_lookup<LutMode>(L, s1));
                tb_prev = tb1; tb_cur = tb2;
                m_prev = m1;   m_cur = m2;
            }
            for (; v < n_vec - 1; ++v) {
                int off = v * 16;
                uint8x16_t tb_next = vaddq_u8(vld1q_u8(pt + off + 16), vld1q_u8(pb + off + 16));
                uint8x16_t m_next  = vld1q_u8(pm + off + 16);
                uint8x16_t s = vaddq_u8(
                    vaddq_u8(vextq_u8(tb_prev, tb_cur, 15), vextq_u8(tb_cur, tb_next, 1)),
                    vaddq_u8(tb_cur, vaddq_u8(vextq_u8(m_prev, m_cur, 15), vextq_u8(m_cur, m_next, 1))));
                s = vaddq_u8(s, vaddq_u8(m_cur, m_cur));
                vst1q_u8(po + off, neon_lut_lookup<LutMode>(L, s));
                tb_prev = tb_cur; tb_cur = tb_next;
                m_prev = m_cur;   m_cur = m_next;
            }
            {
                int off = (n_vec - 1) * 16;
                uint8x16_t z = vdupq_n_u8(0);
                uint8x16_t s = vaddq_u8(
                    vaddq_u8(vextq_u8(tb_prev, tb_cur, 15), vextq_u8(tb_cur, z, 1)),
                    vaddq_u8(tb_cur, vaddq_u8(vextq_u8(m_prev, m_cur, 15), vextq_u8(m_cur, z, 1))));
                s = vaddq_u8(s, vaddq_u8(m_cur, m_cur));
                vst1q_u8(po + off, neon_lut_lookup<LutMode>(L, s));
            }
        } else {
            for (int v = 0; v < n_vec - 1; ++v) {
                int off = v * 16;
                uint8x16_t tb_next = vaddq_u8(vld1q_u8(pt + off + 16), vld1q_u8(pb + off + 16));
                uint8x16_t m_next  = vld1q_u8(pm + off + 16);
                uint8x16_t s = vaddq_u8(
                    vaddq_u8(vextq_u8(tb_prev, tb_cur, 15), vextq_u8(tb_cur, tb_next, 1)),
                    vaddq_u8(tb_cur, vaddq_u8(vextq_u8(m_prev, m_cur, 15), vextq_u8(m_cur, m_next, 1))));
                s = vmlaq_u8(s, m_cur, vwc);
                vst1q_u8(po + off, neon_lut_lookup<LutMode>(L, s));
                tb_prev = tb_cur; tb_cur = tb_next;
                m_prev = m_cur;   m_cur = m_next;
            }
            {
                int off = (n_vec - 1) * 16;
                uint8x16_t z = vdupq_n_u8(0);
                uint8x16_t s = vaddq_u8(
                    vaddq_u8(vextq_u8(tb_prev, tb_cur, 15), vextq_u8(tb_cur, z, 1)),
                    vaddq_u8(tb_cur, vaddq_u8(vextq_u8(m_prev, m_cur, 15), vextq_u8(m_cur, z, 1))));
                s = vmlaq_u8(s, m_cur, vwc);
                vst1q_u8(po + off, neon_lut_lookup<LutMode>(L, s));
            }
        }
    } else if constexpr (StencilKind == 2) {
        // Vertically symmetric rows: w00==w20, w01==w21, w02==w22 (branchless inner loop!)
        uint8x16_t tb_prev = vdupq_n_u8(0);
        uint8x16_t tb_cur  = vaddq_u8(vld1q_u8(pt), vld1q_u8(pb));
        uint8x16_t m_prev  = vdupq_n_u8(0);
        uint8x16_t m_cur   = vld1q_u8(pm);
        const bool sym_lr = (w[0] == w[2]) && (w[3] == w[5]);
        if (sym_lr) {
            const uint8x16_t vw0 = vdupq_n_u8(w[0]);
            const uint8x16_t vw1 = vdupq_n_u8(w[1]);
            const uint8x16_t vw3 = vdupq_n_u8(w[3]);
            const uint8x16_t vw4 = vdupq_n_u8(w[4]);
            for (int v = 0; v < n_vec; ++v) {
                int off = v * 16;
                uint8x16_t tb_next = (v + 1 < n_vec) ? vaddq_u8(vld1q_u8(pt + off + 16), vld1q_u8(pb + off + 16)) : vdupq_n_u8(0);
                uint8x16_t m_next  = (v + 1 < n_vec) ? vld1q_u8(pm + off + 16) : vdupq_n_u8(0);
                uint8x16_t tb_lr = vaddq_u8(vextq_u8(tb_prev, tb_cur, 15), vextq_u8(tb_cur, tb_next, 1));
                uint8x16_t m_lr  = vaddq_u8(vextq_u8(m_prev, m_cur, 15),   vextq_u8(m_cur, m_next, 1));
                uint8x16_t s = vmulq_u8(tb_lr, vw0);
                s = vmlaq_u8(s, tb_cur, vw1);
                s = vmlaq_u8(s, m_lr,   vw3);
                s = vmlaq_u8(s, m_cur,  vw4);
                vst1q_u8(po + off, neon_lut_lookup<LutMode>(L, s));
                tb_prev = tb_cur; tb_cur = tb_next;
                m_prev = m_cur;   m_cur = m_next;
            }
        } else {
            const uint8x16_t vw0 = vdupq_n_u8(w[0]), vw1 = vdupq_n_u8(w[1]), vw2 = vdupq_n_u8(w[2]);
            const uint8x16_t vw3 = vdupq_n_u8(w[3]), vw4 = vdupq_n_u8(w[4]), vw5 = vdupq_n_u8(w[5]);
            for (int v = 0; v < n_vec; ++v) {
                int off = v * 16;
                uint8x16_t tb_next = (v + 1 < n_vec) ? vaddq_u8(vld1q_u8(pt + off + 16), vld1q_u8(pb + off + 16)) : vdupq_n_u8(0);
                uint8x16_t m_next  = (v + 1 < n_vec) ? vld1q_u8(pm + off + 16) : vdupq_n_u8(0);
                uint8x16_t s = vmulq_u8(vextq_u8(tb_prev, tb_cur, 15), vw0);
                s = vmlaq_u8(s, tb_cur, vw1);
                s = vmlaq_u8(s, vextq_u8(tb_cur, tb_next, 1), vw2);
                s = vmlaq_u8(s, vextq_u8(m_prev, m_cur, 15), vw3);
                s = vmlaq_u8(s, m_cur, vw4);
                s = vmlaq_u8(s, vextq_u8(m_cur, m_next, 1), vw5);
                vst1q_u8(po + off, neon_lut_lookup<LutMode>(L, s));
                tb_prev = tb_cur; tb_cur = tb_next;
                m_prev = m_cur;   m_cur = m_next;
            }
        }
    } else {
        // General 3x3 non-negative u8 weights (branchless vmlaq_u8)
        const uint8x16_t vw0 = vdupq_n_u8(w[0]), vw1 = vdupq_n_u8(w[1]), vw2 = vdupq_n_u8(w[2]);
        const uint8x16_t vw3 = vdupq_n_u8(w[3]), vw4 = vdupq_n_u8(w[4]), vw5 = vdupq_n_u8(w[5]);
        const uint8x16_t vw6 = vdupq_n_u8(w[6]), vw7 = vdupq_n_u8(w[7]), vw8 = vdupq_n_u8(w[8]);
        uint8x16_t t_prev = vdupq_n_u8(0), t_cur = vld1q_u8(pt);
        uint8x16_t m_prev = vdupq_n_u8(0), m_cur = vld1q_u8(pm);
        uint8x16_t b_prev = vdupq_n_u8(0), b_cur = vld1q_u8(pb);
        for (int v = 0; v < n_vec; ++v) {
            int off = v * 16;
            uint8x16_t t_next = (v + 1 < n_vec) ? vld1q_u8(pt + off + 16) : vdupq_n_u8(0);
            uint8x16_t m_next = (v + 1 < n_vec) ? vld1q_u8(pm + off + 16) : vdupq_n_u8(0);
            uint8x16_t b_next = (v + 1 < n_vec) ? vld1q_u8(pb + off + 16) : vdupq_n_u8(0);
            uint8x16_t s = vmulq_u8(vextq_u8(t_prev, t_cur, 15), vw0);
            s = vmlaq_u8(s, t_cur, vw1);
            s = vmlaq_u8(s, vextq_u8(t_cur, t_next, 1), vw2);
            s = vmlaq_u8(s, vextq_u8(m_prev, m_cur, 15), vw3);
            s = vmlaq_u8(s, m_cur, vw4);
            s = vmlaq_u8(s, vextq_u8(m_cur, m_next, 1), vw5);
            s = vmlaq_u8(s, vextq_u8(b_prev, b_cur, 15), vw6);
            s = vmlaq_u8(s, b_cur, vw7);
            s = vmlaq_u8(s, vextq_u8(b_cur, b_next, 1), vw8);
            vst1q_u8(po + off, neon_lut_lookup<LutMode>(L, s));
            t_prev = t_cur; t_cur = t_next;
            m_prev = m_cur; m_cur = m_next;
            b_prev = b_cur; b_cur = b_next;
        }
    }
}

template <int LutMode, int StencilKind>
static void run_tile_weighted_u8_wavefront(
    const ByteGrid& src, ByteGrid& dst,
    int x0, int y0, int tw, int th, int K,
    bool toroidal, const uint8_t w[9], const NeonLut256& L, uint8_t* scratch)
{
    const int W = int(src.width());
    const int H = int(src.height());
    const int W_in = tw + 2 * K;
    const int n_vec = (W_in + 15) / 16;
    constexpr int PAD = 16;
    const int row_stride = ((PAD + n_vec * 16 + 32) + 63) & ~63;
    const bool x_interior = (x0 >= K) && (x0 + tw + K <= W);
    const int valid_x0 = std::max(0, K - x0);
    const int valid_x1 = std::min(W_in, W - x0 + K);

    uint8_t* ring = scratch;
    uint8_t* out_tmp = scratch + size_t(K) * 4u * size_t(row_stride);
    auto r_ptr = [&](int t, int slot) -> uint8_t* {
        return ring + (size_t(t) * 4u + size_t(slot & 3)) * size_t(row_stride);
    };

    const int total_f = th + 2 * K;
    for (int f = 0; f < total_f; ++f) {
        int gy0 = y0 - K + f;
        load_tile_row(src, r_ptr(0, f), x0, K, W_in, gy0, toroidal, x_interior);

        for (int t = 1; t < K; ++t) {
            if (f < 2 * t) break;
            uint8_t* dst_r = r_ptr(t, f);
            if (!toroidal) {
                int gy_t = y0 - K + f - t;
                if (gy_t < 0 || gy_t >= H) {
                    std::memset(dst_r + PAD, 0, size_t(n_vec * 16));
                    continue;
                }
            }
            step_weighted_row_u8<LutMode, StencilKind>(
                r_ptr(t - 1, f - 2), r_ptr(t - 1, f - 1), r_ptr(t - 1, f),
                dst_r, n_vec, w, L);
            if (!toroidal && !x_interior) {
                if (valid_x0 > 0) std::memset(dst_r + PAD, 0, size_t(valid_x0));
                if (valid_x1 < n_vec * 16) std::memset(dst_r + PAD + valid_x1, 0, size_t(n_vec * 16 - valid_x1));
            }
        }

        if (f >= 2 * K) {
            int oy = y0 + (f - 2 * K);
            step_weighted_row_u8<LutMode, StencilKind>(
                r_ptr(K - 1, f - 2), r_ptr(K - 1, f - 1), r_ptr(K - 1, f),
                out_tmp, n_vec, w, L);
            std::memcpy(dst.row_ptr(uint32_t(oy)) + x0, out_tmp + PAD + K, size_t(tw));
        }
    }
}

template <int LutMode>
static void dispatch_weighted_stencil(
    int stencil_kind, const ByteGrid& src, ByteGrid& dst,
    int x0, int y0, int tw, int th, int K,
    bool toroidal, const uint8_t w[9], const NeonLut256& L, uint8_t* scratch)
{
    switch (stencil_kind) {
        case 0: run_tile_weighted_u8_wavefront<LutMode, 0>(src, dst, x0, y0, tw, th, K, toroidal, w, L, scratch); break;
        case 1: run_tile_weighted_u8_wavefront<LutMode, 1>(src, dst, x0, y0, tw, th, K, toroidal, w, L, scratch); break;
        case 2: run_tile_weighted_u8_wavefront<LutMode, 2>(src, dst, x0, y0, tw, th, K, toroidal, w, L, scratch); break;
        default: run_tile_weighted_u8_wavefront<LutMode, 3>(src, dst, x0, y0, tw, th, K, toroidal, w, L, scratch); break;
    }
}

static inline void accum_tap_s16(int16x8_t& acc_lo, int16x8_t& acc_hi,
                                 const uint8_t* ptr, int16_t w) {
    if (w == 0) return;
    uint8x16_t v = vld1q_u8(ptr);
    int16x8_t lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(v)));
    int16x8_t hi = vreinterpretq_s16_u16(vmovl_high_u8(v));
    if (w == 1) {
        acc_lo = vaddq_s16(acc_lo, lo);
        acc_hi = vaddq_s16(acc_hi, hi);
    } else if (w == 2) {
        acc_lo = vaddq_s16(acc_lo, vshlq_n_s16(lo, 1));
        acc_hi = vaddq_s16(acc_hi, vshlq_n_s16(hi, 1));
    } else if (w == -1) {
        acc_lo = vsubq_s16(acc_lo, lo);
        acc_hi = vsubq_s16(acc_hi, hi);
    } else {
        acc_lo = vmlaq_n_s16(acc_lo, lo, w);
        acc_hi = vmlaq_n_s16(acc_hi, hi, w);
    }
}

void step_rows_fallback(const Rule& rule, const ByteGrid& src, ByteGrid& dst,
                        const uint8_t* zero_row, BoundaryMode boundary,
                        bool use_s16, uint32_t y_begin, uint32_t y_end) {
    const uint32_t W = src.width();
    const uint32_t H = src.height();
    const bool toroidal = (boundary == BoundaryMode::Toroidal);
    const int32_t lut_sz = static_cast<int32_t>(rule.multistate_lut.size());
    const uint8_t* lut = rule.multistate_lut.data();

    const int32_t w00 = rule.weights[0][0], w01 = rule.weights[0][1], w02 = rule.weights[0][2];
    const int32_t w10 = rule.weights[1][0], w11 = rule.weights[1][1], w12 = rule.weights[1][2];
    const int32_t w20 = rule.weights[2][0], w21 = rule.weights[2][1], w22 = rule.weights[2][2];

    for (uint32_t y = y_begin; y < y_end; ++y) {
        const uint8_t* r_mid = src.row_ptr(y);
        const uint8_t* r_top = toroidal ? src.row_ptr(y == 0 ? H - 1 : y - 1)
                                        : (y > 0 ? src.row_ptr(y - 1) : zero_row);
        const uint8_t* r_bot = toroidal ? src.row_ptr(y + 1 == H ? 0 : y + 1)
                                        : (y + 1 < H ? src.row_ptr(y + 1) : zero_row);
        uint8_t* out = dst.row_ptr(y);

        {
            uint32_t xm = toroidal ? (W - 1) : 0;
            uint32_t xp = toroidal ? ((W > 1) ? 1 : 0) : 1;
            uint8_t nw = toroidal ? r_top[xm] : 0;
            uint8_t n  = r_top[0];
            uint8_t ne = (W > 1) ? r_top[xp] : (toroidal ? r_top[0] : 0);
            uint8_t w  = toroidal ? r_mid[xm] : 0;
            uint8_t cc = r_mid[0];
            uint8_t e  = (W > 1) ? r_mid[xp] : (toroidal ? r_mid[0] : 0);
            uint8_t sw = toroidal ? r_bot[xm] : 0;
            uint8_t s  = r_bot[0];
            uint8_t se = (W > 1) ? r_bot[xp] : (toroidal ? r_bot[0] : 0);
            out[0] = rule.eval_multistate(nw, n, ne, w, cc, e, sw, s, se);
        }
        if (W <= 1) continue;

        uint32_t x = 1;
        if (use_s16 && W >= 18) {
            const uint32_t vec_end = W - 1;
            const int16_t s00 = int16_t(w00), s01 = int16_t(w01), s02 = int16_t(w02);
            const int16_t s10 = int16_t(w10), s11 = int16_t(w11), s12 = int16_t(w12);
            const int16_t s20 = int16_t(w20), s21 = int16_t(w21), s22 = int16_t(w22);
            for (; x + 16 <= vec_end; x += 16) {
                int16x8_t acc_lo = vdupq_n_s16(0);
                int16x8_t acc_hi = vdupq_n_s16(0);
                accum_tap_s16(acc_lo, acc_hi, r_top + x - 1, s00);
                accum_tap_s16(acc_lo, acc_hi, r_top + x,     s01);
                accum_tap_s16(acc_lo, acc_hi, r_top + x + 1, s02);
                accum_tap_s16(acc_lo, acc_hi, r_mid + x - 1, s10);
                accum_tap_s16(acc_lo, acc_hi, r_mid + x,     s11);
                accum_tap_s16(acc_lo, acc_hi, r_mid + x + 1, s12);
                accum_tap_s16(acc_lo, acc_hi, r_bot + x - 1, s20);
                accum_tap_s16(acc_lo, acc_hi, r_bot + x,     s21);
                accum_tap_s16(acc_lo, acc_hi, r_bot + x + 1, s22);
                alignas(16) int16_t sums[16];
                vst1q_s16(sums, acc_lo);
                vst1q_s16(sums + 8, acc_hi);
                for (int i = 0; i < 16; ++i) {
                    int32_t s = sums[i];
                    out[x + i] = (s >= 0 && s < lut_sz) ? lut[s] : 0;
                }
            }
        }
        for (; x + 1 < W; ++x) {
            int32_t sum = w00 * r_top[x - 1] + w01 * r_top[x] + w02 * r_top[x + 1] +
                          w10 * r_mid[x - 1] + w11 * r_mid[x] + w12 * r_mid[x + 1] +
                          w20 * r_bot[x - 1] + w21 * r_bot[x] + w22 * r_bot[x + 1];
            out[x] = (sum >= 0 && sum < lut_sz) ? lut[sum] : 0;
        }
        if (x == W - 1) {
            uint8_t nw = r_top[x - 1], n = r_top[x], ne = toroidal ? r_top[0] : 0;
            uint8_t w  = r_mid[x - 1], cc = r_mid[x], e = toroidal ? r_mid[0] : 0;
            uint8_t sw = r_bot[x - 1], s = r_bot[x], se = toroidal ? r_bot[0] : 0;
            out[x] = rule.eval_multistate(nw, n, ne, w, cc, e, sw, s, se);
        }
    }
}

// ============================================================================
// 2b. 2-Bit-Sliced Native ARM64 Dual-Issue (NEON + Scalar) Band JIT Engine (k <= 4!)
//     - Vertical-sliding 3-row register reuse (ZERO h_ring memory traffic!)
//     - True 1-cycle ARM64 BSL + EXTR inline asm + Shannon-synthesized LUT DAG
//     - Fused Pass-0 Pack (ByteGrid -> 4MB L2/SLC planar) & Final-Pass Unpack!
// ============================================================================
using MsBs2RunBandKFn = void (*)(
    uint64_t* work0_lo, uint64_t* work0_hi,
    uint64_t* work1_lo, uint64_t* work1_hi,
    uint64_t* seam_lo,  uint64_t* seam_hi,
    int stride_u64, int active_w, int B, int K,
    int64_t r_feed, int64_t H_zero,
    uint64_t clamp_w0_mask,
    int clamp_right_word, uint64_t clamp_right_mask);

static constexpr uint64_t kCpuShannonMask[6] = {
    0xAAAAAAAAAAAAAAAAULL,
    0xCCCCCCCCCCCCCCCCULL,
    0xF0F0F0F0F0F0F0F0ULL,
    0xFF00FF00FF00FF00ULL,
    0xFFFF0000FFFF0000ULL,
    0xFFFFFFFF00000000ULL
};

struct CpuShannonKey {
    uint64_t vc, care;
    bool operator==(const CpuShannonKey& o) const { return vc == o.vc && care == o.care; }
};
struct CpuShannonHash {
    size_t operator()(const CpuShannonKey& k) const {
        uint64_t h = k.vc ^ (k.care * 0x9e3779b97f4a7c15ULL);
        h ^= h >> 30; h *= 0x94d049bb133111ebULL; h ^= h >> 31;
        return static_cast<size_t>(h);
    }
};

// Optimal minimum-gate variable ordering DP for B <= 6 boolean synthesis
static std::pair<int, int> shannon_dp_best(
    uint64_t val, uint64_t care, int B, uint32_t avail,
    std::unordered_map<CpuShannonKey, std::pair<int, int>, CpuShannonHash>& dp)
{
    uint64_t vc = val & care;
    if (vc == 0ULL || (~val & care) == 0ULL) return {0, -1};
    for (int i = 0; i < B; ++i) {
        if (!(avail & (1u << i))) continue;
        if (((val ^ kCpuShannonMask[i]) & care) == 0ULL) return {0, -1};
        if (((val ^ ~kCpuShannonMask[i]) & care) == 0ULL) return {1, -1};
    }
    CpuShannonKey mk{vc, care ^ (uint64_t(avail) << 56)};
    auto it = dp.find(mk);
    if (it != dp.end()) return it->second;

    // 1-op 2-variable exact matches
    for (int i = 0; i < B; ++i) {
        if (!(avail & (1u << i))) continue;
        uint64_t mi = kCpuShannonMask[i];
        for (int j = i + 1; j < B; ++j) {
            if (!(avail & (1u << j))) continue;
            uint64_t mj = kCpuShannonMask[j];
            if (((val ^ ( mi &  mj)) & care) == 0ULL ||
                ((val ^ ( mi |  mj)) & care) == 0ULL ||
                ((val ^ ( mi ^  mj)) & care) == 0ULL ||
                ((val ^ ( mi & ~mj)) & care) == 0ULL ||
                ((val ^ (~mi &  mj)) & care) == 0ULL ||
                ((val ^ ( mi | ~mj)) & care) == 0ULL ||
                ((val ^ (~mi |  mj)) & care) == 0ULL) {
                dp.emplace(mk, std::make_pair(1, -1));
                return {1, -1};
            }
        }
    }
    int best_cost = 1000000;
    int best_pick = -1;
    for (int i = 0; i < B; ++i) {
        if (!(avail & (1u << i))) continue;
        uint64_t mi = kCpuShannonMask[i];
        for (int j = i + 1; j < B; ++j) {
            if (!(avail & (1u << j))) continue;
            uint64_t mj = kCpuShannonMask[j];
            if (((val ^ ~(mi ^  mj)) & care) == 0ULL ||
                ((val ^ (~mi & ~mj)) & care) == 0ULL ||
                ((val ^ (~mi | ~mj)) & care) == 0ULL) {
                best_cost = 2;
                best_pick = -1;
                break;
            }
        }
        if (best_cost == 2) break;
    }
    // Check if any available variable is completely redundant on care (0-cost elimination!)
    for (int i = B - 1; i >= 0; --i) {
        if (!(avail & (1u << i))) continue;
        uint64_t mi = kCpuShannonMask[i];
        uint64_t c0 = care & ~mi, c1 = care & mi;
        uint64_t sh = 1ULL << i;
        if (!c0 || !c1 || (((val ^ (val >> sh)) & (c0 & (c1 >> sh))) == 0ULL)) {
            uint64_t mc = c0 | (c1 >> sh);
            uint64_t mv = (val & c0) | ((val & c1) >> sh);
            auto sub = shannon_dp_best(mv, mc, B, avail & ~(1u << i), dp);
            dp.emplace(mk, std::make_pair(sub.first, i));
            return {sub.first, i};
        }
    }
    for (int i = B - 1; i >= 0; --i) {
        if (!(avail & (1u << i))) continue;
        uint64_t mi = kCpuShannonMask[i];
        uint64_t c0 = care & ~mi, c1 = care & mi;
        uint32_t next_av = avail & ~(1u << i);
        auto r0 = shannon_dp_best(val, c0, B, next_av, dp);
        auto r1 = shannon_dp_best(val, c1, B, next_av, dp);
        int cost = r0.first + r1.first + 1;
        if (cost < best_cost) {
            best_cost = cost;
            best_pick = i;
        }
    }
    dp.emplace(mk, std::make_pair(best_cost, best_pick));
    return {best_cost, best_pick};
}

static std::string emit_shannon_c(
    uint64_t val, uint64_t care, int B, uint32_t avail, bool is_neon,
    const std::vector<std::string>& vars,
    std::ostringstream& body, int& tmp_id,
    std::unordered_map<CpuShannonKey, std::string, CpuShannonHash>& memo,
    std::unordered_map<CpuShannonKey, std::pair<int, int>, CpuShannonHash>& dp)
{
    const std::string c0_str = is_neon ? "vdupq_n_u64(0)" : "0ULL";
    const std::string c1_str = is_neon ? "vdupq_n_u64(~0ULL)" : "(~0ULL)";
    const char* ty = is_neon ? "uint64x2_t" : "uint64_t";

    auto emit_not = [&](const std::string& x) -> std::string {
        return is_neon ? ("sfca_not_n(" + x + ")") : ("(~(" + x + "))");
    };

    uint64_t vc = val & care;
    if (vc == 0ULL) return c0_str;
    if ((~val & care) == 0ULL) return c1_str;

    for (int i = 0; i < B; ++i) {
        if (!(avail & (1u << i))) continue;
        if (((val ^ kCpuShannonMask[i]) & care) == 0ULL) return vars[i];
        if (((val ^ ~kCpuShannonMask[i]) & care) == 0ULL) return emit_not(vars[i]);
    }

    CpuShannonKey mk{vc, care ^ (uint64_t(avail) << 56)};
    auto it = memo.find(mk);
    if (it != memo.end()) return it->second;

    // 1-op 2-variable exact matches
    for (int i = 0; i < B; ++i) {
        if (!(avail & (1u << i))) continue;
        uint64_t mi = kCpuShannonMask[i];
        for (int j = i + 1; j < B; ++j) {
            if (!(avail & (1u << j))) continue;
            uint64_t mj = kCpuShannonMask[j];
            std::string expr;
            if (is_neon) {
                if      (((val ^ ( mi &  mj)) & care) == 0ULL) expr = "vandq_u64(" + vars[i] + ", " + vars[j] + ")";
                else if (((val ^ ( mi |  mj)) & care) == 0ULL) expr = "vorrq_u64(" + vars[i] + ", " + vars[j] + ")";
                else if (((val ^ ( mi ^  mj)) & care) == 0ULL) expr = "veorq_u64(" + vars[i] + ", " + vars[j] + ")";
                else if (((val ^ ( mi & ~mj)) & care) == 0ULL) expr = "vbicq_u64(" + vars[i] + ", " + vars[j] + ")";
                else if (((val ^ (~mi &  mj)) & care) == 0ULL) expr = "vbicq_u64(" + vars[j] + ", " + vars[i] + ")";
                else if (((val ^ ( mi | ~mj)) & care) == 0ULL) expr = "vornq_u64(" + vars[i] + ", " + vars[j] + ")";
                else if (((val ^ (~mi |  mj)) & care) == 0ULL) expr = "vornq_u64(" + vars[j] + ", " + vars[i] + ")";
            } else {
                if      (((val ^ ( mi &  mj)) & care) == 0ULL) expr = "(" + vars[i] + " & " + vars[j] + ")";
                else if (((val ^ ( mi |  mj)) & care) == 0ULL) expr = "(" + vars[i] + " | " + vars[j] + ")";
                else if (((val ^ ( mi ^  mj)) & care) == 0ULL) expr = "(" + vars[i] + " ^ " + vars[j] + ")";
                else if (((val ^ ( mi & ~mj)) & care) == 0ULL) expr = "(" + vars[i] + " & ~" + vars[j] + ")";
                else if (((val ^ (~mi &  mj)) & care) == 0ULL) expr = "(" + vars[j] + " & ~" + vars[i] + ")";
                else if (((val ^ ( mi | ~mj)) & care) == 0ULL) expr = "(" + vars[i] + " | ~" + vars[j] + ")";
                else if (((val ^ (~mi |  mj)) & care) == 0ULL) expr = "(" + vars[j] + " | ~" + vars[i] + ")";
            }
            if (!expr.empty()) {
                std::string res = "l" + std::to_string(tmp_id++);
                body << "    " << ty << " " << res << " = " << expr << ";\n";
                memo.emplace(mk, res);
                return res;
            }
        }
    }

    auto [best_cost, pick] = shannon_dp_best(val, care, B, avail, dp);
    (void)best_cost;
    if (pick < 0) {
        for (int i = 0; i < B; ++i) {
            if (!(avail & (1u << i))) continue;
            uint64_t mi = kCpuShannonMask[i];
            for (int j = i + 1; j < B; ++j) {
                if (!(avail & (1u << j))) continue;
                uint64_t mj = kCpuShannonMask[j];
                std::string expr;
                if (is_neon) {
                    if      (((val ^ ~(mi ^  mj)) & care) == 0ULL) expr = "sfca_not_n(veorq_u64(" + vars[i] + ", " + vars[j] + "))";
                    else if (((val ^ (~mi & ~mj)) & care) == 0ULL) expr = "sfca_not_n(vorrq_u64(" + vars[i] + ", " + vars[j] + "))";
                    else if (((val ^ (~mi | ~mj)) & care) == 0ULL) expr = "sfca_not_n(vandq_u64(" + vars[i] + ", " + vars[j] + "))";
                } else {
                    if      (((val ^ ~(mi ^  mj)) & care) == 0ULL) expr = "(~(" + vars[i] + " ^ " + vars[j] + "))";
                    else if (((val ^ (~mi & ~mj)) & care) == 0ULL) expr = "(~(" + vars[i] + " | " + vars[j] + "))";
                    else if (((val ^ (~mi | ~mj)) & care) == 0ULL) expr = "(~(" + vars[i] + " & " + vars[j] + "))";
                }
                if (!expr.empty()) {
                    std::string res = "l" + std::to_string(tmp_id++);
                    body << "    " << ty << " " << res << " = " << expr << ";\n";
                    memo.emplace(mk, res);
                    return res;
                }
            }
        }
        return c0_str;
    }

    uint64_t mp = kCpuShannonMask[pick];
    uint64_t c0 = care & ~mp, c1 = care & mp;
    uint64_t sh = 1ULL << pick;
    uint32_t next_av = avail & ~(1u << pick);
    if (!c0 || !c1 || (((val ^ (val >> sh)) & (c0 & (c1 >> sh))) == 0ULL)) {
        uint64_t mc = c0 | (c1 >> sh);
        uint64_t mv = (val & c0) | ((val & c1) >> sh);
        std::string er = emit_shannon_c(mv, mc, B, next_av, is_neon, vars, body, tmp_id, memo, dp);
        memo.emplace(mk, er);
        return er;
    }

    std::string e0 = emit_shannon_c(val, c0, B, next_av, is_neon, vars, body, tmp_id, memo, dp);
    std::string e1 = emit_shannon_c(val, c1, B, next_av, is_neon, vars, body, tmp_id, memo, dp);
    if (e0 == e1) {
        memo.emplace(mk, e0);
        return e0;
    }

    std::string vn = vars[pick];
    std::string res = "l" + std::to_string(tmp_id++);
    if (e0 == c0_str && e1 == c1_str) return vn;
    if (e0 == c1_str && e1 == c0_str) return emit_not(vn);
    if (is_neon) {
        if      (e0 == c0_str) body << "    uint64x2_t " << res << " = vandq_u64(" << e1 << ", " << vn << ");\n";
        else if (e1 == c0_str) body << "    uint64x2_t " << res << " = vbicq_u64(" << e0 << ", " << vn << ");\n";
        else if (e0 == c1_str) body << "    uint64x2_t " << res << " = vornq_u64(" << e1 << ", " << vn << ");\n";
        else if (e1 == c1_str) body << "    uint64x2_t " << res << " = vorrq_u64(" << e0 << ", " << vn << ");\n";
        else                   body << "    uint64x2_t " << res << " = sfca_true_bsl(" << vn << ", " << e1 << ", " << e0 << ");\n";
    } else {
        if      (e0 == c0_str) body << "    uint64_t " << res << " = (" << e1 << " & " << vn << ");\n";
        else if (e1 == c0_str) body << "    uint64_t " << res << " = (" << e0 << " & ~" << vn << ");\n";
        else if (e0 == c1_str) body << "    uint64_t " << res << " = (" << e1 << " | ~" << vn << ");\n";
        else if (e1 == c1_str) body << "    uint64_t " << res << " = (" << e0 << " | " << vn << ");\n";
        else                   body << "    uint64_t " << res << " = sfca_bsl_u64(" << vn << ", " << e1 << ", " << e0 << ");\n";
    }
    memo.emplace(mk, res);
    return res;
}

static std::string generate_bs2_cpu_c_source(const Rule& rule, bool k3_mode) {
    bool all_ones = true;
    int sum_w = 0;
    for (int dy = 0; dy < 3; ++dy) {
        for (int dx = 0; dx < 3; ++dx) {
            int w = rule.weights[dy][dx];
            if (w != 1) all_ones = false;
            sum_w += w;
        }
    }
    const int max_cell = k3_mode ? 2 : 3;
    const int max_sum = sum_w * max_cell;
    const int B = (max_sum <= 31) ? 5 : 6;

    const bool is_ot_c2 = !all_ones &&
        rule.weights[0][0] == 1 && rule.weights[0][1] == 1 && rule.weights[0][2] == 1 &&
        rule.weights[1][0] == 1 && rule.weights[1][1] == 2 && rule.weights[1][2] == 1 &&
        rule.weights[2][0] == 1 && rule.weights[2][1] == 1 && rule.weights[2][2] == 1;
    const bool is_vn = (rule.weights[0][0] == 0 && rule.weights[0][2] == 0 &&
                        rule.weights[2][0] == 0 && rule.weights[2][2] == 0);

    uint64_t tt_lo = 0ULL, tt_hi = 0ULL, care = 0ULL;
    for (int s = 0; s <= max_sum && s < 64; ++s) {
        care |= (1ULL << s);
        uint8_t out = (s < int(rule.multistate_lut.size())) ? rule.multistate_lut[s] : 0;
        if (out & 1u) tt_lo |= (1ULL << s);
        if (out & 2u) tt_hi |= (1ULL << s);
    }

    std::ostringstream os;
    os << "#include <arm_neon.h>\n"
       << "#include <stddef.h>\n"
       << "#include <stdint.h>\n"
       << "#include <string.h>\n\n"
       << "static inline uint64_t sfca_bsl_u64(uint64_t sel, uint64_t a, uint64_t b) {\n"
       << "    return (sel & a) | ((~sel) & b);\n"
       << "}\n"
       << "static inline uint64_t sfca_extr63(uint64_t hi, uint64_t lo) {\n"
       << "    uint64_t r;\n"
       << "    __asm__(\"extr %0, %1, %2, #63\" : \"=r\"(r) : \"r\"(hi), \"r\"(lo));\n"
       << "    return r;\n"
       << "}\n"
       << "static inline uint64_t sfca_extr1(uint64_t hi, uint64_t lo) {\n"
       << "    uint64_t r;\n"
       << "    __asm__(\"extr %0, %1, %2, #1\" : \"=r\"(r) : \"r\"(hi), \"r\"(lo));\n"
       << "    return r;\n"
       << "}\n"
       << "static inline uint64x2_t sfca_not_n(uint64x2_t x) {\n"
       << "    return vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(x)));\n"
       << "}\n"
       << "static inline uint64x2_t sfca_true_bsl(uint64x2_t sel, uint64x2_t a, uint64x2_t b) {\n"
       << "    __asm__(\"bsl %0.16b, %1.16b, %2.16b\" : \"+w\"(sel) : \"w\"(a), \"w\"(b));\n"
       << "    return sel;\n"
       << "}\n"
       << "static inline void neon_load_we_1(const uint64_t* row, uint64x2_t* c, uint64x2_t* w, uint64x2_t* e) {\n"
       << "    uint64x2_t a = vld1q_u64(row), lw = vld1q_u64(row - 1), rw = vld1q_u64(row + 1);\n"
       << "    *c = a;\n"
       << "    *w = vsraq_n_u64(vaddq_u64(a, a), lw, 63);\n"
       << "    *e = vsraq_n_u64(vshlq_n_u64(rw, 63), a, 1);\n"
       << "}\n"
       << "static inline void neon_load_we_2(const uint64_t* row,\n"
       << "                                  uint64x2_t* c0, uint64x2_t* w0, uint64x2_t* e0,\n"
       << "                                  uint64x2_t* c1, uint64x2_t* w1, uint64x2_t* e1) {\n"
       << "    uint64x2_t a0 = vld1q_u64(row), a1 = vld1q_u64(row + 2);\n"
       << "    uint64x2_t lw0 = vld1q_u64(row - 1), mid = vld1q_u64(row + 1), rw1 = vld1q_u64(row + 3);\n"
       << "    *c0 = a0; *c1 = a1;\n"
       << "    *w0 = vsraq_n_u64(vaddq_u64(a0, a0), lw0, 63);\n"
       << "    *e0 = vsraq_n_u64(vshlq_n_u64(mid, 63), a0, 1);\n"
       << "    *w1 = vsraq_n_u64(vaddq_u64(a1, a1), mid, 63);\n"
       << "    *e1 = vsraq_n_u64(vshlq_n_u64(rw1, 63), a1, 1);\n"
       << "}\n"
       << "static inline void scalar_load_we_1(const uint64_t* row, uint64_t* c, uint64_t* w, uint64_t* e) {\n"
       << "    uint64_t a = row[0];\n"
       << "    *c = a;\n"
       << "    *w = sfca_extr63(a, row[-1]);\n"
       << "    *e = sfca_extr1(row[1], a);\n"
       << "}\n"
       << "static inline void copy_u64_2(uint64_t* __restrict dst, const uint64_t* __restrict src, int cw) {\n"
       << "    for (int i = 0; i < cw; i += 2) vst1q_u64(dst + i, vld1q_u64(src + i));\n"
       << "}\n\n";

    // Emit eval_lut_neon & eval_lut_u64 with optimal DP variable ordering
    std::vector<std::string> svars;
    for (int b = 0; b < B; ++b) svars.push_back("s" + std::to_string(b));
    const uint32_t init_avail = (1u << B) - 1u;
    std::unordered_map<CpuShannonKey, std::pair<int, int>, CpuShannonHash> dp_lo, dp_hi;
    for (int is_n = 1; is_n >= 0; --is_n) {
        std::ostringstream lbody;
        int tid = 0;
        std::unordered_map<CpuShannonKey, std::string, CpuShannonHash> memo;
        std::string elo = emit_shannon_c(tt_lo, care, B, init_avail, is_n != 0, svars, lbody, tid, memo, dp_lo);
        std::string ehi = emit_shannon_c(tt_hi, care, B, init_avail, is_n != 0, svars, lbody, tid, memo, dp_hi);
        const char* ty = is_n ? "uint64x2_t" : "uint64_t";
        os << "static inline void " << (is_n ? "eval_lut_n" : "eval_lut_s") << "(";
        for (int b = 0; b < B; ++b) os << ty << " s" << b << ", ";
        os << ty << "* olo, " << ty << "* ohi) {\n" << lbody.str()
           << "    *olo = " << elo << ";\n"
           << "    *ohi = " << ehi << ";\n}\n\n";
    }

    // Emit stencil helpers & step_band
    if (all_ones || is_ot_c2) {
        if (k3_mode) {
            os << "static inline void hsum_n1(const uint64_t* rlo, const uint64_t* rhi, uint64x2_t* h0, uint64x2_t* h1, uint64x2_t* h2, uint64x2_t* clo, uint64x2_t* chi) {\n"
               << "    uint64x2_t lc, lw, le, hc, hw, he;\n"
               << "    neon_load_we_1(rlo, &lc, &lw, &le); neon_load_we_1(rhi, &hc, &hw, &he);\n"
               << "    uint64x2_t lx = veorq_u64(lw, le), h0l = veorq_u64(lx, lc), h1l = sfca_true_bsl(lx, lc, lw);\n"
               << "    uint64x2_t hx = veorq_u64(hw, he), h0h = veorq_u64(hx, hc), h1h = sfca_true_bsl(hx, hc, hw);\n"
               << "    *h0 = h0l; *h1 = veorq_u64(h1l, h0h); *h2 = vorrq_u64(h1h, vandq_u64(h1l, h0h));\n"
               << "    *clo = lc; *chi = hc;\n"
               << "}\n"
               << "static inline void hsum_n2(const uint64_t* rlo, const uint64_t* rhi,\n"
               << "                           uint64x2_t* a0, uint64x2_t* a1, uint64x2_t* a2, uint64x2_t* al, uint64x2_t* ah,\n"
               << "                           uint64x2_t* b0, uint64x2_t* b1, uint64x2_t* b2, uint64x2_t* bl, uint64x2_t* bh) {\n"
               << "    uint64x2_t lc0,lw0,le0, lc1,lw1,le1, hc0,hw0,he0, hc1,hw1,he1;\n"
               << "    neon_load_we_2(rlo, &lc0,&lw0,&le0, &lc1,&lw1,&le1);\n"
               << "    neon_load_we_2(rhi, &hc0,&hw0,&he0, &hc1,&hw1,&he1);\n"
               << "    uint64x2_t lx0 = veorq_u64(lw0,le0), h0l0 = veorq_u64(lx0,lc0), h1l0 = sfca_true_bsl(lx0,lc0,lw0);\n"
               << "    uint64x2_t hx0 = veorq_u64(hw0,he0), h0h0 = veorq_u64(hx0,hc0), h1h0 = sfca_true_bsl(hx0,hc0,hw0);\n"
               << "    *a0 = h0l0; *a1 = veorq_u64(h1l0, h0h0); *a2 = vorrq_u64(h1h0, vandq_u64(h1l0, h0h0)); *al = lc0; *ah = hc0;\n"
               << "    uint64x2_t lx1 = veorq_u64(lw1,le1), h0l1 = veorq_u64(lx1,lc1), h1l1 = sfca_true_bsl(lx1,lc1,lw1);\n"
               << "    uint64x2_t hx1 = veorq_u64(hw1,he1), h0h1 = veorq_u64(hx1,hc1), h1h1 = sfca_true_bsl(hx1,hc1,hw1);\n"
               << "    *b0 = h0l1; *b1 = veorq_u64(h1l1, h0h1); *b2 = vorrq_u64(h1h1, vandq_u64(h1l1, h0h1)); *bl = lc1; *bh = hc1;\n"
               << "}\n"
               << "static inline void hsum_s1(const uint64_t* rlo, const uint64_t* rhi, uint64_t* h0, uint64_t* h1, uint64_t* h2, uint64_t* clo, uint64_t* chi) {\n"
               << "    uint64_t lc, lw, le, hc, hw, he;\n"
               << "    scalar_load_we_1(rlo, &lc, &lw, &le); scalar_load_we_1(rhi, &hc, &hw, &he);\n"
               << "    uint64_t lx = lw ^ le, h0l = lx ^ lc, h1l = (lw & le) | (lx & lc);\n"
               << "    uint64_t hx = hw ^ he, h0h = hx ^ hc, h1h = (hw & he) | (hx & hc);\n"
               << "    *h0 = h0l; *h1 = h1l ^ h0h; *h2 = h1h | (h1l & h0h);\n"
               << "    *clo = lc; *chi = hc;\n"
               << "}\n";
            if (all_ones) {
                os << "static inline void vsum_n(uint64x2_t p0, uint64x2_t p1, uint64x2_t p2,\n"
                   << "                          uint64x2_t c0, uint64x2_t c1, uint64x2_t c2,\n"
                   << "                          uint64x2_t n0, uint64x2_t n1, uint64x2_t n2,\n"
                   << "                          uint64x2_t* olo, uint64x2_t* ohi) {\n"
                   << "    uint64x2_t x0 = veorq_u64(p0, n0), s0 = veorq_u64(x0, c0), ca1 = sfca_true_bsl(x0, c0, p0);\n"
                   << "    uint64x2_t x1 = veorq_u64(p1, n1), u1 = veorq_u64(x1, c1), c2a = sfca_true_bsl(x1, c1, p1);\n"
                   << "    uint64x2_t s1 = veorq_u64(u1, ca1), c2b = vandq_u64(u1, ca1);\n"
                   << "    uint64x2_t x2 = veorq_u64(p2, n2), u2 = veorq_u64(x2, c2), c3a = sfca_true_bsl(x2, c2, p2);\n"
                   << "    uint64x2_t y2 = veorq_u64(c2a, c2b), s2 = veorq_u64(u2, y2), c3b = sfca_true_bsl(y2, u2, c2a);\n"
                   << "    uint64x2_t s3 = veorq_u64(c3a, c3b), s4 = vandq_u64(c3a, c3b);\n"
                   << "    eval_lut_n(s0, s1, s2, s3, s4, olo, ohi);\n"
                   << "}\n"
                   << "static inline void vsum_s(uint64_t p0, uint64_t p1, uint64_t p2,\n"
                   << "                          uint64_t c0, uint64_t c1, uint64_t c2,\n"
                   << "                          uint64_t n0, uint64_t n1, uint64_t n2,\n"
                   << "                          uint64_t* olo, uint64_t* ohi) {\n"
                   << "    uint64_t x0 = p0 ^ n0, s0 = x0 ^ c0, ca1 = (p0 & n0) | (x0 & c0);\n"
                   << "    uint64_t x1 = p1 ^ n1, u1 = x1 ^ c1, c2a = (p1 & n1) | (x1 & c1);\n"
                   << "    uint64_t s1 = u1 ^ ca1, c2b = u1 & ca1;\n"
                   << "    uint64_t x2 = p2 ^ n2, u2 = x2 ^ c2, c3a = (p2 & n2) | (x2 & c2);\n"
                   << "    uint64_t y2 = c2a ^ c2b, s2 = u2 ^ y2, c3b = (c2a & c2b) | (y2 & u2);\n"
                   << "    uint64_t s3 = c3a ^ c3b, s4 = c3a & c3b;\n"
                   << "    eval_lut_s(s0, s1, s2, s3, s4, olo, ohi);\n"
                   << "}\n\n";
            } else {
                os << "static inline void vsum_n(uint64x2_t p0, uint64x2_t p1, uint64x2_t p2,\n"
                   << "                          uint64x2_t c0, uint64x2_t c1, uint64x2_t c2,\n"
                   << "                          uint64x2_t n0, uint64x2_t n1, uint64x2_t n2,\n"
                   << "                          uint64x2_t clo, uint64x2_t chi,\n"
                   << "                          uint64x2_t* olo, uint64x2_t* ohi) {\n"
                   << "    uint64x2_t x0 = veorq_u64(p0, n0), u0 = veorq_u64(x0, c0), c1a = sfca_true_bsl(x0, c0, p0);\n"
                   << "    uint64x2_t s0 = veorq_u64(u0, clo), c1b = vandq_u64(u0, clo);\n"
                   << "    uint64x2_t x1 = veorq_u64(p1, n1), u1 = veorq_u64(x1, c1), c2a = sfca_true_bsl(x1, c1, p1);\n"
                   << "    uint64x2_t m1 = vorrq_u64(c1b, chi), v1 = veorq_u64(c1a, m1), c2b = vandq_u64(c1a, m1);\n"
                   << "    uint64x2_t s1 = veorq_u64(u1, v1), c2c = vandq_u64(u1, v1);\n"
                   << "    uint64x2_t x2 = veorq_u64(p2, n2), u2 = veorq_u64(x2, c2), c3a = sfca_true_bsl(x2, c2, p2);\n"
                   << "    uint64x2_t y2 = veorq_u64(c2a, c2b), v2 = veorq_u64(y2, c2c), c3b = sfca_true_bsl(y2, c2c, c2a);\n"
                   << "    uint64x2_t s2 = veorq_u64(u2, v2), c3c = vandq_u64(u2, v2);\n"
                   << "    uint64x2_t x3 = veorq_u64(c3a, c3b), s3 = veorq_u64(x3, c3c), s4 = sfca_true_bsl(x3, c3c, c3a);\n"
                   << "    eval_lut_n(s0, s1, s2, s3, s4, olo, ohi);\n"
                   << "}\n"
                   << "static inline void vsum_s(uint64_t p0, uint64_t p1, uint64_t p2,\n"
                   << "                          uint64_t c0, uint64_t c1, uint64_t c2,\n"
                   << "                          uint64_t n0, uint64_t n1, uint64_t n2,\n"
                   << "                          uint64_t clo, uint64_t chi,\n"
                   << "                          uint64_t* olo, uint64_t* ohi) {\n"
                   << "    uint64_t x0 = p0 ^ n0, u0 = x0 ^ c0, c1a = (p0 & n0) | (x0 & c0);\n"
                   << "    uint64_t s0 = u0 ^ clo, c1b = u0 & clo;\n"
                   << "    uint64_t x1 = p1 ^ n1, u1 = x1 ^ c1, c2a = (p1 & n1) | (x1 & c1);\n"
                   << "    uint64_t m1 = c1b | chi, v1 = c1a ^ m1, c2b = c1a & m1;\n"
                   << "    uint64_t s1 = u1 ^ v1, c2c = u1 & v1;\n"
                   << "    uint64_t x2 = p2 ^ n2, u2 = x2 ^ c2, c3a = (p2 & n2) | (x2 & c2);\n"
                   << "    uint64_t y2 = c2a ^ c2b, v2 = y2 ^ c2c, c3b = (c2a & c2b) | (y2 & c2c);\n"
                   << "    uint64_t s2 = u2 ^ v2, c3c = u2 & v2;\n"
                   << "    uint64_t x3 = c3a ^ c3b, s3 = x3 ^ c3c, s4 = (c3a & c3b) | (x3 & c3c);\n"
                   << "    eval_lut_s(s0, s1, s2, s3, s4, olo, ohi);\n"
                   << "}\n\n";
            }
        } else {
            os << "static inline void hsum_n1(const uint64_t* rlo, const uint64_t* rhi, uint64x2_t* h0, uint64x2_t* h1, uint64x2_t* h2, uint64x2_t* h3, uint64x2_t* clo, uint64x2_t* chi) {\n"
               << "    uint64x2_t lc, lw, le, hc, hw, he;\n"
               << "    neon_load_we_1(rlo, &lc, &lw, &le); neon_load_we_1(rhi, &hc, &hw, &he);\n"
               << "    uint64x2_t lx = veorq_u64(lw, le), h0l = veorq_u64(lx, lc), h1l = sfca_true_bsl(lx, lc, lw);\n"
               << "    uint64x2_t hx = veorq_u64(hw, he), h0h = veorq_u64(hx, hc), h1h = sfca_true_bsl(hx, hc, hw);\n"
               << "    uint64x2_t rc = vandq_u64(h1l, h0h);\n"
               << "    *h0 = h0l; *h1 = veorq_u64(h1l, h0h); *h2 = veorq_u64(h1h, rc); *h3 = vandq_u64(h1h, rc);\n"
               << "    *clo = lc; *chi = hc;\n"
               << "}\n"
               << "static inline void hsum_n2(const uint64_t* rlo, const uint64_t* rhi,\n"
               << "                           uint64x2_t* a0, uint64x2_t* a1, uint64x2_t* a2, uint64x2_t* a3, uint64x2_t* al, uint64x2_t* ah,\n"
               << "                           uint64x2_t* b0, uint64x2_t* b1, uint64x2_t* b2, uint64x2_t* b3, uint64x2_t* bl, uint64x2_t* bh) {\n"
               << "    uint64x2_t lc0,lw0,le0, lc1,lw1,le1, hc0,hw0,he0, hc1,hw1,he1;\n"
               << "    neon_load_we_2(rlo, &lc0,&lw0,&le0, &lc1,&lw1,&le1);\n"
               << "    neon_load_we_2(rhi, &hc0,&hw0,&he0, &hc1,&hw1,&he1);\n"
               << "    uint64x2_t lx0 = veorq_u64(lw0,le0), h0l0 = veorq_u64(lx0,lc0), h1l0 = sfca_true_bsl(lx0,lc0,lw0);\n"
               << "    uint64x2_t hx0 = veorq_u64(hw0,he0), h0h0 = veorq_u64(hx0,hc0), h1h0 = sfca_true_bsl(hx0,hc0,hw0);\n"
               << "    uint64x2_t rc0 = vandq_u64(h1l0, h0h0);\n"
               << "    *a0 = h0l0; *a1 = veorq_u64(h1l0, h0h0); *a2 = veorq_u64(h1h0, rc0); *a3 = vandq_u64(h1h0, rc0); *al = lc0; *ah = hc0;\n"
               << "    uint64x2_t lx1 = veorq_u64(lw1,le1), h0l1 = veorq_u64(lx1,lc1), h1l1 = sfca_true_bsl(lx1,lc1,lw1);\n"
               << "    uint64x2_t hx1 = veorq_u64(hw1,he1), h0h1 = veorq_u64(hx1,hc1), h1h1 = sfca_true_bsl(hx1,hc1,hw1);\n"
               << "    uint64x2_t rc1 = vandq_u64(h1l1, h0h1);\n"
               << "    *b0 = h0l1; *b1 = veorq_u64(h1l1, h0h1); *b2 = veorq_u64(h1h1, rc1); *b3 = vandq_u64(h1h1, rc1); *bl = lc1; *bh = hc1;\n"
               << "}\n"
               << "static inline void hsum_s1(const uint64_t* rlo, const uint64_t* rhi, uint64_t* h0, uint64_t* h1, uint64_t* h2, uint64_t* h3, uint64_t* clo, uint64_t* chi) {\n"
               << "    uint64_t lc, lw, le, hc, hw, he;\n"
               << "    scalar_load_we_1(rlo, &lc, &lw, &le); scalar_load_we_1(rhi, &hc, &hw, &he);\n"
               << "    uint64_t lx = lw ^ le, h0l = lx ^ lc, h1l = (lw & le) | (lx & lc);\n"
               << "    uint64_t hx = hw ^ he, h0h = hx ^ hc, h1h = (hw & he) | (hx & hc);\n"
               << "    uint64_t rc = h1l & h0h;\n"
               << "    *h0 = h0l; *h1 = h1l ^ h0h; *h2 = h1h ^ rc; *h3 = h1h & rc;\n"
               << "    *clo = lc; *chi = hc;\n"
               << "}\n";
            if (all_ones) {
                os << "static inline void vsum_n(uint64x2_t p0, uint64x2_t p1, uint64x2_t p2, uint64x2_t p3,\n"
                   << "                          uint64x2_t c0, uint64x2_t c1, uint64x2_t c2, uint64x2_t c3,\n"
                   << "                          uint64x2_t n0, uint64x2_t n1, uint64x2_t n2, uint64x2_t n3,\n"
                   << "                          uint64x2_t* olo, uint64x2_t* ohi) {\n"
                   << "    uint64x2_t x0 = veorq_u64(p0, n0), s0 = veorq_u64(x0, c0), ca1 = sfca_true_bsl(x0, c0, p0);\n"
                   << "    uint64x2_t x1 = veorq_u64(p1, n1), u1 = veorq_u64(x1, c1), c2a = sfca_true_bsl(x1, c1, p1);\n"
                   << "    uint64x2_t s1 = veorq_u64(u1, ca1), c2b = vandq_u64(u1, ca1);\n"
                   << "    uint64x2_t x2 = veorq_u64(p2, n2), u2 = veorq_u64(x2, c2), c3a = sfca_true_bsl(x2, c2, p2);\n"
                   << "    uint64x2_t y2 = veorq_u64(c2a, c2b), s2 = veorq_u64(u2, y2), c3b = sfca_true_bsl(y2, u2, c2a);\n"
                   << "    uint64x2_t x3 = veorq_u64(p3, n3), u3 = veorq_u64(x3, c3), c4a = sfca_true_bsl(x3, c3, p3);\n"
                   << "    uint64x2_t y3 = veorq_u64(c3a, c3b), s3 = veorq_u64(u3, y3), c4b = sfca_true_bsl(y3, u3, c3a);\n"
                   << "    uint64x2_t s4 = vorrq_u64(c4a, c4b);\n"
                   << "    eval_lut_n(s0, s1, s2, s3, s4, olo, ohi);\n"
                   << "}\n"
                   << "static inline void vsum_s(uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,\n"
                   << "                          uint64_t c0, uint64_t c1, uint64_t c2, uint64_t c3,\n"
                   << "                          uint64_t n0, uint64_t n1, uint64_t n2, uint64_t n3,\n"
                   << "                          uint64_t* olo, uint64_t* ohi) {\n"
                   << "    uint64_t x0 = p0 ^ n0, s0 = x0 ^ c0, ca1 = (p0 & n0) | (x0 & c0);\n"
                   << "    uint64_t x1 = p1 ^ n1, u1 = x1 ^ c1, c2a = (p1 & n1) | (x1 & c1);\n"
                   << "    uint64_t s1 = u1 ^ ca1, c2b = u1 & ca1;\n"
                   << "    uint64_t x2 = p2 ^ n2, u2 = x2 ^ c2, c3a = (p2 & n2) | (x2 & c2);\n"
                   << "    uint64_t y2 = c2a ^ c2b, s2 = u2 ^ y2, c3b = (c2a & c2b) | (y2 & u2);\n"
                   << "    uint64_t x3 = p3 ^ n3, u3 = x3 ^ c3, c4a = (p3 & n3) | (x3 & c3);\n"
                   << "    uint64_t y3 = c3a ^ c3b, s3 = u3 ^ y3, c4b = (c3a & c3b) | (y3 & u3);\n"
                   << "    uint64_t s4 = c4a | c4b;\n"
                   << "    eval_lut_s(s0, s1, s2, s3, s4, olo, ohi);\n"
                   << "}\n\n";
            } else {
                os << "static inline void vsum_n(uint64x2_t p0, uint64x2_t p1, uint64x2_t p2, uint64x2_t p3,\n"
                   << "                          uint64x2_t c0, uint64x2_t c1, uint64x2_t c2, uint64x2_t c3,\n"
                   << "                          uint64x2_t n0, uint64x2_t n1, uint64x2_t n2, uint64x2_t n3,\n"
                   << "                          uint64x2_t clo, uint64x2_t chi,\n"
                   << "                          uint64x2_t* olo, uint64x2_t* ohi) {\n"
                   << "    uint64x2_t x0 = veorq_u64(p0, n0), u0 = veorq_u64(x0, c0), c1a = sfca_true_bsl(x0, c0, p0);\n"
                   << "    uint64x2_t s0 = veorq_u64(u0, clo), c1b = vandq_u64(u0, clo);\n"
                   << "    uint64x2_t x1 = veorq_u64(p1, n1), u1 = veorq_u64(x1, c1), c2a = sfca_true_bsl(x1, c1, p1);\n"
                   << "    uint64x2_t y1 = veorq_u64(c1a, c1b), v1 = veorq_u64(y1, chi), c2b = sfca_true_bsl(y1, chi, c1a);\n"
                   << "    uint64x2_t s1 = veorq_u64(u1, v1), c2c = vandq_u64(u1, v1);\n"
                   << "    uint64x2_t x2 = veorq_u64(p2, n2), u2 = veorq_u64(x2, c2), c3a = sfca_true_bsl(x2, c2, p2);\n"
                   << "    uint64x2_t y2 = veorq_u64(c2a, c2b), v2 = veorq_u64(y2, c2c), c3b = sfca_true_bsl(y2, c2c, c2a);\n"
                   << "    uint64x2_t s2 = veorq_u64(u2, v2), c3c = vandq_u64(u2, v2);\n"
                   << "    uint64x2_t x3 = veorq_u64(p3, n3), u3 = veorq_u64(x3, c3), c4a = sfca_true_bsl(x3, c3, p3);\n"
                   << "    uint64x2_t y3 = veorq_u64(c3a, c3b), v3 = veorq_u64(y3, c3c), c4b = sfca_true_bsl(y3, c3c, c3a);\n"
                   << "    uint64x2_t s3 = veorq_u64(u3, v3), c4c = vandq_u64(u3, v3);\n"
                   << "    uint64x2_t s4 = vorrq_u64(vorrq_u64(c4a, c4b), c4c);\n"
                   << "    eval_lut_n(s0, s1, s2, s3, s4, olo, ohi);\n"
                   << "}\n"
                   << "static inline void vsum_s(uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,\n"
                   << "                          uint64_t c0, uint64_t c1, uint64_t c2, uint64_t c3,\n"
                   << "                          uint64_t n0, uint64_t n1, uint64_t n2, uint64_t n3,\n"
                   << "                          uint64_t clo, uint64_t chi,\n"
                   << "                          uint64_t* olo, uint64_t* ohi) {\n"
                   << "    uint64_t x0 = p0 ^ n0, u0 = x0 ^ c0, c1a = (p0 & n0) | (x0 & c0);\n"
                   << "    uint64_t s0 = u0 ^ clo, c1b = u0 & clo;\n"
                   << "    uint64_t x1 = p1 ^ n1, u1 = x1 ^ c1, c2a = (p1 & n1) | (x1 & c1);\n"
                   << "    uint64_t y1 = c1a ^ c1b, v1 = y1 ^ chi, c2b = (c1a & c1b) | (y1 & chi);\n"
                   << "    uint64_t s1 = u1 ^ v1, c2c = u1 & v1;\n"
                   << "    uint64_t x2 = p2 ^ n2, u2 = x2 ^ c2, c3a = (p2 & n2) | (x2 & c2);\n"
                   << "    uint64_t y2 = c2a ^ c2b, v2 = y2 ^ c2c, c3b = (c2a & c2b) | (y2 & c2c);\n"
                   << "    uint64_t s2 = u2 ^ v2, c3c = u2 & v2;\n"
                   << "    uint64_t x3 = p3 ^ n3, u3 = x3 ^ c3, c4a = (p3 & n3) | (x3 & c3);\n"
                   << "    uint64_t y3 = c3a ^ c3b, v3 = y3 ^ c3c, c4b = (c3a & c3b) | (y3 & c3c);\n"
                   << "    uint64_t s3 = u3 ^ v3, c4c = u3 & v3;\n"
                   << "    uint64_t s4 = c4a | c4b | c4c;\n"
                   << "    eval_lut_s(s0, s1, s2, s3, s4, olo, ohi);\n"
                   << "}\n\n";
            }
        }
    } else {
        // Compile-time Wallace bit-heap compressor for VN or General 3x3!
        for (int is_n = 1; is_n >= 0; --is_n) {
            const char* ty = is_n ? "uint64x2_t" : "uint64_t";
            if (is_vn) {
                os << "static inline void step_wallace_" << (is_n ? "n" : "s") << "("
                   << ty << " n_l, " << ty << " n_h, " << ty << " w_l, " << ty << " w_h, "
                   << ty << " c_l, " << ty << " c_h, " << ty << " e_l, " << ty << " e_h, "
                   << ty << " s_l, " << ty << " s_h, " << ty << "* olo, " << ty << "* ohi) {\n";
            } else {
                os << "static inline void step_wallace_" << (is_n ? "n" : "s") << "(\n"
                   << "    " << ty << " nw_l, " << ty << " nw_h, " << ty << " n_l, " << ty << " n_h, " << ty << " ne_l, " << ty << " ne_h,\n"
                   << "    " << ty << " w_l,  " << ty << " w_h,  " << ty << " c_l, " << ty << " c_h, " << ty << " e_l,  " << ty << " e_h,\n"
                   << "    " << ty << " sw_l, " << ty << " sw_h, " << ty << " s_l, " << ty << " s_h, " << ty << " se_l, " << ty << " se_h,\n"
                   << "    " << ty << "* olo, " << ty << "* ohi) {\n";
            }
            static const char* kLoN[3][3] = {{"nw_l","n_l","ne_l"},{"w_l","c_l","e_l"},{"sw_l","s_l","se_l"}};
            static const char* kHiN[3][3] = {{"nw_h","n_h","ne_h"},{"w_h","c_h","e_h"},{"sw_h","s_h","se_h"}};
            std::vector<std::string> cols[8];
            for (int dy = 0; dy < 3; ++dy) {
                for (int dx = 0; dx < 3; ++dx) {
                    int w = rule.weights[dy][dx];
                    if (w <= 0) continue;
                    for (int b = 0; b < B; ++b) {
                        if ((w >> b) & 1) {
                            cols[b].push_back(kLoN[dy][dx]);
                            if (b + 1 < B) cols[b + 1].push_back(kHiN[dy][dx]);
                        }
                    }
                }
            }
            int tid = 0;
            while (true) {
                int pfa = -1, pha = -1;
                for (int b = 0; b < B; ++b) if (cols[b].size() >= 3) { pfa = b; break; }
                if (pfa >= 0) {
                    int b = pfa;
                    std::string a = cols[b][0], c = cols[b][1], d = cols[b][2];
                    cols[b].erase(cols[b].begin(), cols[b].begin() + 3);
                    std::string x = "t" + std::to_string(tid++), s = "t" + std::to_string(tid++);
                    if (is_n) {
                        os << "    uint64x2_t " << x << " = veorq_u64(" << a << ", " << c << "), " << s << " = veorq_u64(" << x << ", " << d << ");\n";
                    } else {
                        os << "    uint64_t " << x << " = " << a << " ^ " << c << ", " << s << " = " << x << " ^ " << d << ";\n";
                    }
                    cols[b].push_back(s);
                    if (b + 1 < B) {
                        std::string ca = "t" + std::to_string(tid++);
                        if (is_n) os << "    uint64x2_t " << ca << " = sfca_true_bsl(" << x << ", " << d << ", " << a << ");\n";
                        else      os << "    uint64_t " << ca << " = (" << a << " & " << c << ") | (" << x << " & " << d << ");\n";
                        cols[b + 1].push_back(ca);
                    }
                    continue;
                }
                for (int b = 0; b < B; ++b) if (cols[b].size() == 2) { pha = b; break; }
                if (pha >= 0) {
                    int b = pha;
                    std::string a = cols[b][0], c = cols[b][1];
                    cols[b].erase(cols[b].begin(), cols[b].begin() + 2);
                    std::string s = "t" + std::to_string(tid++);
                    if (is_n) os << "    uint64x2_t " << s << " = veorq_u64(" << a << ", " << c << ");\n";
                    else      os << "    uint64_t " << s << " = " << a << " ^ " << c << ";\n";
                    cols[b].push_back(s);
                    if (b + 1 < B) {
                        std::string ca = "t" + std::to_string(tid++);
                        if (is_n) os << "    uint64x2_t " << ca << " = vandq_u64(" << a << ", " << c << ");\n";
                        else      os << "    uint64_t " << ca << " = " << a << " & " << c << ";\n";
                        cols[b + 1].push_back(ca);
                    }
                    continue;
                }
                break;
            }
            os << "    " << (is_n ? "eval_lut_n" : "eval_lut_s") << "(";
            for (int b = 0; b < B; ++b) {
                os << (cols[b].empty() ? (is_n ? "vdupq_n_u64(0)" : "0ULL") : cols[b][0]) << ", ";
            }
            os << "olo, ohi);\n}\n\n";
        }
    }

    // Emit SEPARATE __attribute__((noinline)) compact (non-3x-unrolled) strip functions:
    // ZERO inner-loop NEON Q-register spills & 3x smaller L1I/uop-cache footprint!
    if (all_ones || is_ot_c2) {
        const char* extra_n = all_ones ? "" : ", bl, bh";
        const char* extra_s = all_ones ? "" : ", sbl, sbh";
        if (k3_mode) {
            if (all_ones) {
                os << "static __attribute__((noinline)) void strip_2n1s(const uint64_t* __restrict slo, const uint64_t* __restrict shi,\n"
                   << "                                                 uint64_t* __restrict dlo, uint64_t* __restrict dhi,\n"
                   << "                                                 int stride, int n_strips, int rows) {\n"
                   << "    for (int s = 0; s < n_strips; ++s) {\n"
                   << "        int col = s * 5;\n"
                   << "        const uint64_t* pn_lo = slo + col, *pn_hi = shi + col;\n"
                   << "        const uint64_t* ps_lo = slo + col + 4, *ps_hi = shi + col + 4;\n"
                   << "        uint64_t* dn_lo = dlo + col, *dn_hi = dhi + col;\n"
                   << "        uint64_t* ds_lo = dlo + col + 4, *ds_hi = dhi + col + 4;\n"
                   << "        uint64x2_t a0,a1,a2, b0,b1,b2, d0,d1,d2, e0,e1,e2, _dl0,_dh0,_dl1,_dh1;\n"
                   << "        uint64_t sa0,sa1,sa2, sb0,sb1,sb2, _du1,_du2;\n"
                   << "        hsum_n2(pn_lo, pn_hi, &a0,&a1,&a2,&_dl0,&_dh0, &d0,&d1,&d2,&_dl1,&_dh1); pn_lo += stride; pn_hi += stride;\n"
                   << "        hsum_s1(ps_lo, ps_hi, &sa0,&sa1,&sa2, &_du1,&_du2); ps_lo += stride; ps_hi += stride;\n"
                   << "        hsum_n2(pn_lo, pn_hi, &b0,&b1,&b2,&_dl0,&_dh0, &e0,&e1,&e2,&_dl1,&_dh1); pn_lo += stride; pn_hi += stride;\n"
                   << "        hsum_s1(ps_lo, ps_hi, &sb0,&sb1,&sb2, &_du1,&_du2); ps_lo += stride; ps_hi += stride;\n"
                   << "        for (int y = 0; y < rows; ++y) {\n"
                   << "            uint64x2_t c0,c1,c2, f0,f1,f2, _l0,_h0,_l1,_h1;\n"
                   << "            uint64_t sc0,sc1,sc2, _sl,_sh;\n"
                   << "            hsum_n2(pn_lo, pn_hi, &c0,&c1,&c2,&_dl0,&_dh0, &f0,&f1,&f2,&_dl1,&_dh1);\n"
                   << "            hsum_s1(ps_lo, ps_hi, &sc0,&sc1,&sc2, &_du1,&_du2);\n"
                   << "            vsum_n(a0,a1,a2, b0,b1,b2, c0,c1,c2, &_l0,&_h0);\n"
                   << "            vsum_s(sa0,sa1,sa2, sb0,sb1,sb2, sc0,sc1,sc2, &_sl,&_sh);\n"
                   << "            vsum_n(d0,d1,d2, e0,e1,e2, f0,f1,f2, &_l1,&_h1);\n"
                   << "            vst1q_u64(dn_lo,_l0); vst1q_u64(dn_lo+2,_l1);\n"
                   << "            vst1q_u64(dn_hi,_h0); vst1q_u64(dn_hi+2,_h1);\n"
                   << "            *ds_lo = _sl; *ds_hi = _sh;\n"
                   << "            a0=b0;a1=b1;a2=b2; b0=c0;b1=c1;b2=c2;\n"
                   << "            d0=e0;d1=e1;d2=e2; e0=f0;e1=f1;e2=f2;\n"
                   << "            sa0=sb0;sa1=sb1;sa2=sb2; sb0=sc0;sb1=sc1;sb2=sc2;\n"
                   << "            pn_lo += stride; pn_hi += stride; ps_lo += stride; ps_hi += stride;\n"
                   << "            dn_lo += stride; dn_hi += stride; ds_lo += stride; ds_hi += stride;\n"
                   << "        }\n"
                   << "    }\n"
                   << "}\n";
            }
            os << "static __attribute__((noinline)) void strip_1n1s(const uint64_t* __restrict slo, const uint64_t* __restrict shi,\n"
               << "                                                 uint64_t* __restrict dlo, uint64_t* __restrict dhi,\n"
               << "                                                 int stride, int n_strips, int rows) {\n"
               << "    for (int s = 0; s < n_strips; ++s) {\n"
               << "        int col = s * 3;\n"
               << "        const uint64_t* pn_lo = slo + col, *pn_hi = shi + col;\n"
               << "        const uint64_t* ps_lo = slo + col + 2, *ps_hi = shi + col + 2;\n"
               << "        uint64_t* dn_lo = dlo + col, *dn_hi = dhi + col;\n"
               << "        uint64_t* ds_lo = dlo + col + 2, *ds_hi = dhi + col + 2;\n"
               << "        uint64x2_t a0,a1,a2,al,ah, b0,b1,b2,bl,bh;\n"
               << "        uint64_t sa0,sa1,sa2,sal,sah, sb0,sb1,sb2,sbl,sbh;\n"
               << "        hsum_n1(pn_lo, pn_hi, &a0,&a1,&a2,&al,&ah); pn_lo += stride; pn_hi += stride;\n"
               << "        hsum_s1(ps_lo, ps_hi, &sa0,&sa1,&sa2,&sal,&sah); ps_lo += stride; ps_hi += stride;\n"
               << "        hsum_n1(pn_lo, pn_hi, &b0,&b1,&b2,&bl,&bh); pn_lo += stride; pn_hi += stride;\n"
               << "        hsum_s1(ps_lo, ps_hi, &sb0,&sb1,&sb2,&sbl,&sbh); ps_lo += stride; ps_hi += stride;\n"
               << "        for (int y = 0; y < rows; ++y) {\n"
               << "            uint64x2_t c0,c1,c2,cl,ch, _l,_h;\n"
               << "            uint64_t sc0,sc1,sc2,scl,sch, _sl,_sh;\n"
               << "            hsum_n1(pn_lo, pn_hi, &c0,&c1,&c2,&cl,&ch);\n"
               << "            hsum_s1(ps_lo, ps_hi, &sc0,&sc1,&sc2,&scl,&sch);\n"
               << "            vsum_n(a0,a1,a2, b0,b1,b2, c0,c1,c2" << extra_n << ", &_l,&_h);\n"
               << "            vsum_s(sa0,sa1,sa2, sb0,sb1,sb2, sc0,sc1,sc2" << extra_s << ", &_sl,&_sh);\n"
               << "            vst1q_u64(dn_lo,_l); vst1q_u64(dn_hi,_h); *ds_lo = _sl; *ds_hi = _sh;\n"
               << "            a0=b0;a1=b1;a2=b2;al=bl;ah=bh; b0=c0;b1=c1;b2=c2;bl=cl;bh=ch;\n"
               << "            sa0=sb0;sa1=sb1;sa2=sb2;sal=sbl;sah=sbh; sb0=sc0;sb1=sc1;sb2=sc2;sbl=scl;sbh=sch;\n"
               << "            pn_lo += stride; pn_hi += stride; ps_lo += stride; ps_hi += stride;\n"
               << "            dn_lo += stride; dn_hi += stride; ds_lo += stride; ds_hi += stride;\n"
               << "        }\n"
               << "    }\n"
               << "}\n"
               << "static __attribute__((noinline)) void strip_tail(const uint64_t* __restrict slo, const uint64_t* __restrict shi,\n"
               << "                                                 uint64_t* __restrict dlo, uint64_t* __restrict dhi,\n"
               << "                                                 int stride, int active_w, int rows) {\n"
               << "    int col = 0;\n"
               << "    for (; col + 2 <= active_w; col += 2) {\n"
               << "        const uint64_t* pn_lo = slo + col, *pn_hi = shi + col;\n"
               << "        uint64_t* dn_lo = dlo + col, *dn_hi = dhi + col;\n"
               << "        uint64x2_t a0,a1,a2,al,ah, b0,b1,b2,bl,bh, c0,c1,c2,cl,ch;\n"
               << "        hsum_n1(pn_lo, pn_hi, &a0,&a1,&a2,&al,&ah); pn_lo += stride; pn_hi += stride;\n"
               << "        hsum_n1(pn_lo, pn_hi, &b0,&b1,&b2,&bl,&bh); pn_lo += stride; pn_hi += stride;\n"
               << "        for (int y = 0; y < rows; ++y) {\n"
               << "            hsum_n1(pn_lo, pn_hi, &c0,&c1,&c2,&cl,&ch);\n"
               << "            uint64x2_t l, h;\n"
               << "            vsum_n(a0,a1,a2, b0,b1,b2, c0,c1,c2" << (all_ones ? "" : ", bl, bh") << ", &l,&h);\n"
               << "            vst1q_u64(dn_lo, l); vst1q_u64(dn_hi, h);\n"
               << "            a0=b0;a1=b1;a2=b2;al=bl;ah=bh; b0=c0;b1=c1;b2=c2;bl=cl;bh=ch;\n"
               << "            pn_lo += stride; pn_hi += stride; dn_lo += stride; dn_hi += stride;\n"
               << "        }\n"
               << "    }\n"
               << "    for (; col < active_w; ++col) {\n"
               << "        const uint64_t* ps_lo = slo + col, *ps_hi = shi + col;\n"
               << "        uint64_t* ds_lo = dlo + col, *ds_hi = dhi + col;\n"
               << "        uint64_t a0,a1,a2,al,ah, b0,b1,b2,bl,bh, c0,c1,c2,cl,ch;\n"
               << "        hsum_s1(ps_lo, ps_hi, &a0,&a1,&a2,&al,&ah); ps_lo += stride; ps_hi += stride;\n"
               << "        hsum_s1(ps_lo, ps_hi, &b0,&b1,&b2,&bl,&bh); ps_lo += stride; ps_hi += stride;\n"
               << "        for (int y = 0; y < rows; ++y) {\n"
               << "            hsum_s1(ps_lo, ps_hi, &c0,&c1,&c2,&cl,&ch);\n"
               << "            uint64_t l, h;\n"
               << "            vsum_s(a0,a1,a2, b0,b1,b2, c0,c1,c2" << (all_ones ? "" : ", bl, bh") << ", &l,&h);\n"
               << "            *ds_lo = l; *ds_hi = h;\n"
               << "            a0=b0;a1=b1;a2=b2;al=bl;ah=bh; b0=c0;b1=c1;b2=c2;bl=cl;bh=ch;\n"
               << "            ps_lo += stride; ps_hi += stride; ds_lo += stride; ds_hi += stride;\n"
               << "        }\n"
               << "    }\n"
               << "}\n"
               << "static inline void step_band_dual(const uint64_t* __restrict slo, const uint64_t* __restrict shi,\n"
               << "                                  uint64_t* __restrict dlo, uint64_t* __restrict dhi,\n"
               << "                                  int stride, int active_w, int rows) {\n"
               << "    int col = 0;\n";
            if (all_ones) {
                os << "    int n5 = active_w / 5;\n"
                   << "    if (n5 > 0) { strip_2n1s(slo, shi, dlo, dhi, stride, n5, rows); col = n5 * 5; }\n";
            }
            os << "    int n3 = (active_w - col) / 3;\n"
               << "    if (n3 > 0) { strip_1n1s(slo + col, shi + col, dlo + col, dhi + col, stride, n3, rows); col += n3 * 3; }\n"
               << "    if (col < active_w) strip_tail(slo + col, shi + col, dlo + col, dhi + col, stride, active_w - col, rows);\n"
               << "}\n\n";
        } else {
            // k=4: compact zero-spill 1N1S + tail
            os << "static __attribute__((noinline)) void strip_1n1s(const uint64_t* __restrict slo, const uint64_t* __restrict shi,\n"
               << "                                                 uint64_t* __restrict dlo, uint64_t* __restrict dhi,\n"
               << "                                                 int stride, int n_strips, int rows) {\n"
               << "    for (int s = 0; s < n_strips; ++s) {\n"
               << "        int col = s * 3;\n"
               << "        const uint64_t* pn_lo = slo + col, *pn_hi = shi + col;\n"
               << "        const uint64_t* ps_lo = slo + col + 2, *ps_hi = shi + col + 2;\n"
               << "        uint64_t* dn_lo = dlo + col, *dn_hi = dhi + col;\n"
               << "        uint64_t* ds_lo = dlo + col + 2, *ds_hi = dhi + col + 2;\n"
               << "        uint64x2_t a0,a1,a2,a3,al,ah, b0,b1,b2,b3,bl,bh;\n"
               << "        uint64_t sa0,sa1,sa2,sa3,sal,sah, sb0,sb1,sb2,sb3,sbl,sbh;\n"
               << "        hsum_n1(pn_lo, pn_hi, &a0,&a1,&a2,&a3,&al,&ah); pn_lo += stride; pn_hi += stride;\n"
               << "        hsum_s1(ps_lo, ps_hi, &sa0,&sa1,&sa2,&sa3,&sal,&sah); ps_lo += stride; ps_hi += stride;\n"
               << "        hsum_n1(pn_lo, pn_hi, &b0,&b1,&b2,&b3,&bl,&bh); pn_lo += stride; pn_hi += stride;\n"
               << "        hsum_s1(ps_lo, ps_hi, &sb0,&sb1,&sb2,&sb3,&sbl,&sbh); ps_lo += stride; ps_hi += stride;\n"
               << "        for (int y = 0; y < rows; ++y) {\n"
               << "            uint64x2_t c0,c1,c2,c3,cl,ch, _l,_h;\n"
               << "            uint64_t sc0,sc1,sc2,sc3,scl,sch, _sl,_sh;\n"
               << "            hsum_n1(pn_lo, pn_hi, &c0,&c1,&c2,&c3,&cl,&ch);\n"
               << "            hsum_s1(ps_lo, ps_hi, &sc0,&sc1,&sc2,&sc3,&scl,&sch);\n"
               << "            vsum_n(a0,a1,a2,a3, b0,b1,b2,b3, c0,c1,c2,c3" << extra_n << ", &_l,&_h);\n"
               << "            vsum_s(sa0,sa1,sa2,sa3, sb0,sb1,sb2,sb3, sc0,sc1,sc2,sc3" << extra_s << ", &_sl,&_sh);\n"
               << "            vst1q_u64(dn_lo,_l); vst1q_u64(dn_hi,_h); *ds_lo = _sl; *ds_hi = _sh;\n"
               << "            a0=b0;a1=b1;a2=b2;a3=b3;al=bl;ah=bh; b0=c0;b1=c1;b2=c2;b3=c3;bl=cl;bh=ch;\n"
               << "            sa0=sb0;sa1=sb1;sa2=sb2;sa3=sb3;sal=sbl;sah=sbh; sb0=sc0;sb1=sc1;sb2=sc2;sb3=sc3;sbl=scl;sbh=sch;\n"
               << "            pn_lo += stride; pn_hi += stride; ps_lo += stride; ps_hi += stride;\n"
               << "            dn_lo += stride; dn_hi += stride; ds_lo += stride; ds_hi += stride;\n"
               << "        }\n"
               << "    }\n"
               << "}\n"
               << "static __attribute__((noinline)) void strip_tail(const uint64_t* __restrict slo, const uint64_t* __restrict shi,\n"
               << "                                                 uint64_t* __restrict dlo, uint64_t* __restrict dhi,\n"
               << "                                                 int stride, int active_w, int rows) {\n"
               << "    int col = 0;\n"
               << "    for (; col + 2 <= active_w; col += 2) {\n"
               << "        const uint64_t* pn_lo = slo + col, *pn_hi = shi + col;\n"
               << "        uint64_t* dn_lo = dlo + col, *dn_hi = dhi + col;\n"
               << "        uint64x2_t a0,a1,a2,a3,al,ah, b0,b1,b2,b3,bl,bh, c0,c1,c2,c3,cl,ch;\n"
               << "        hsum_n1(pn_lo, pn_hi, &a0,&a1,&a2,&a3,&al,&ah); pn_lo += stride; pn_hi += stride;\n"
               << "        hsum_n1(pn_lo, pn_hi, &b0,&b1,&b2,&b3,&bl,&bh); pn_lo += stride; pn_hi += stride;\n"
               << "        for (int y = 0; y < rows; ++y) {\n"
               << "            hsum_n1(pn_lo, pn_hi, &c0,&c1,&c2,&c3,&cl,&ch);\n"
               << "            uint64x2_t l, h;\n"
               << "            vsum_n(a0,a1,a2,a3, b0,b1,b2,b3, c0,c1,c2,c3" << (all_ones ? "" : ", bl, bh") << ", &l,&h);\n"
               << "            vst1q_u64(dn_lo, l); vst1q_u64(dn_hi, h);\n"
               << "            a0=b0;a1=b1;a2=b2;a3=b3;al=bl;ah=bh; b0=c0;b1=c1;b2=c2;b3=c3;bl=cl;bh=ch;\n"
               << "            pn_lo += stride; pn_hi += stride; dn_lo += stride; dn_hi += stride;\n"
               << "        }\n"
               << "    }\n"
               << "    for (; col < active_w; ++col) {\n"
               << "        const uint64_t* ps_lo = slo + col, *ps_hi = shi + col;\n"
               << "        uint64_t* ds_lo = dlo + col, *ds_hi = dhi + col;\n"
               << "        uint64_t a0,a1,a2,a3,al,ah, b0,b1,b2,b3,bl,bh, c0,c1,c2,c3,cl,ch;\n"
               << "        hsum_s1(ps_lo, ps_hi, &a0,&a1,&a2,&a3,&al,&ah); ps_lo += stride; ps_hi += stride;\n"
               << "        hsum_s1(ps_lo, ps_hi, &b0,&b1,&b2,&b3,&bl,&bh); ps_lo += stride; ps_hi += stride;\n"
               << "        for (int y = 0; y < rows; ++y) {\n"
               << "            hsum_s1(ps_lo, ps_hi, &c0,&c1,&c2,&c3,&cl,&ch);\n"
               << "            uint64_t l, h;\n"
               << "            vsum_s(a0,a1,a2,a3, b0,b1,b2,b3, c0,c1,c2,c3" << (all_ones ? "" : ", bl, bh") << ", &l,&h);\n"
               << "            *ds_lo = l; *ds_hi = h;\n"
               << "            a0=b0;a1=b1;a2=b2;a3=b3;al=bl;ah=bh; b0=c0;b1=c1;b2=c2;b3=c3;bl=cl;bh=ch;\n"
               << "            ps_lo += stride; ps_hi += stride; ds_lo += stride; ds_hi += stride;\n"
               << "        }\n"
               << "    }\n"
               << "}\n"
               << "static inline void step_band_dual(const uint64_t* __restrict slo, const uint64_t* __restrict shi,\n"
               << "                                  uint64_t* __restrict dlo, uint64_t* __restrict dhi,\n"
               << "                                  int stride, int active_w, int rows) {\n"
               << "    int n3 = active_w / 3;\n"
               << "    int col = 0;\n"
               << "    if (n3 > 0) { strip_1n1s(slo, shi, dlo, dhi, stride, n3, rows); col = n3 * 3; }\n"
               << "    if (col < active_w) strip_tail(slo + col, shi + col, dlo + col, dhi + col, stride, active_w - col, rows);\n"
               << "}\n\n";
        }
    } else if (is_vn) {
        os << "static __attribute__((noinline)) void strip_vn_2n1s(const uint64_t* __restrict slo, const uint64_t* __restrict shi,\n"
           << "                                                    uint64_t* __restrict dlo, uint64_t* __restrict dhi,\n"
           << "                                                    int stride, int n_strips, int rows) {\n"
           << "    for (int s = 0; s < n_strips; ++s) {\n"
           << "        int col = s * 5;\n"
           << "        const uint64_t* pn_lo = slo + col, *pn_hi = shi + col;\n"
           << "        const uint64_t* ps_lo = slo + col + 4, *ps_hi = shi + col + 4;\n"
           << "        uint64_t* dn_lo = dlo + col, *dn_hi = dhi + col;\n"
           << "        uint64_t* ds_lo = dlo + col + 4, *ds_hi = dhi + col + 4;\n"
           << "        uint64x2_t nl0 = vld1q_u64(pn_lo), nl1 = vld1q_u64(pn_lo + 2), nh0 = vld1q_u64(pn_hi), nh1 = vld1q_u64(pn_hi + 2);\n"
           << "        pn_lo += stride; pn_hi += stride;\n"
           << "        uint64_t snl = ps_lo[0], snh = ps_hi[0]; ps_lo += stride; ps_hi += stride;\n"
           << "        uint64x2_t cl0,wl0,el0, cl1,wl1,el1, ch0,wh0,eh0, ch1,wh1,eh1;\n"
           << "        uint64_t scl,swl,sel, sch,swh,seh;\n"
           << "        neon_load_we_2(pn_lo, &cl0,&wl0,&el0, &cl1,&wl1,&el1); neon_load_we_2(pn_hi, &ch0,&wh0,&eh0, &ch1,&wh1,&eh1);\n"
           << "        pn_lo += stride; pn_hi += stride;\n"
           << "        scalar_load_we_1(ps_lo, &scl,&swl,&sel); scalar_load_we_1(ps_hi, &sch,&swh,&seh);\n"
           << "        ps_lo += stride; ps_hi += stride;\n"
           << "        for (int y = 0; y < rows; ++y) {\n"
           << "            uint64x2_t sl0,swl0,sel0, sl1,swl1,sel1, sh0,swh0,seh0, sh1,swh1,seh1;\n"
           << "            uint64_t ssl,sswl,ssel, ssh,sswh,sseh;\n"
           << "            neon_load_we_2(pn_lo, &sl0,&swl0,&sel0, &sl1,&swl1,&sel1); neon_load_we_2(pn_hi, &sh0,&swh0,&seh0, &sh1,&swh1,&seh1);\n"
           << "            scalar_load_we_1(ps_lo, &ssl,&sswl,&ssel); scalar_load_we_1(ps_hi, &ssh,&sswh,&sseh);\n"
           << "            uint64x2_t ol0,oh0,ol1,oh1; uint64_t sol,soh;\n"
           << "            step_wallace_n(nl0,nh0, wl0,wh0, cl0,ch0, el0,eh0, sl0,sh0, &ol0,&oh0);\n"
           << "            step_wallace_s(snl,snh, swl,swh, scl,sch, sel,seh, ssl,ssh, &sol,&soh);\n"
           << "            step_wallace_n(nl1,nh1, wl1,wh1, cl1,ch1, el1,eh1, sl1,sh1, &ol1,&oh1);\n"
           << "            vst1q_u64(dn_lo, ol0); vst1q_u64(dn_lo + 2, ol1);\n"
           << "            vst1q_u64(dn_hi, oh0); vst1q_u64(dn_hi + 2, oh1);\n"
           << "            *ds_lo = sol; *ds_hi = soh;\n"
           << "            nl0=cl0;nh0=ch0; nl1=cl1;nh1=ch1; cl0=sl0;wl0=swl0;el0=sel0; ch0=sh0;wh0=swh0;eh0=seh0; cl1=sl1;wl1=swl1;el1=sel1; ch1=sh1;wh1=swh1;eh1=seh1;\n"
           << "            snl=scl;snh=sch; scl=ssl;swl=sswl;sel=ssel; sch=ssh;swh=sswh;seh=sseh;\n"
           << "            pn_lo += stride; pn_hi += stride; ps_lo += stride; ps_hi += stride;\n"
           << "            dn_lo += stride; dn_hi += stride; ds_lo += stride; ds_hi += stride;\n"
           << "        }\n"
           << "    }\n"
           << "}\n"
           << "static __attribute__((noinline)) void strip_vn_tail(const uint64_t* __restrict slo, const uint64_t* __restrict shi,\n"
           << "                                                    uint64_t* __restrict dlo, uint64_t* __restrict dhi,\n"
           << "                                                    int stride, int active_w, int rows) {\n"
           << "    int col = 0;\n"
           << "    for (; col + 2 <= active_w; col += 2) {\n"
           << "        const uint64_t* pn_lo = slo + col, *pn_hi = shi + col;\n"
           << "        uint64_t* dn_lo = dlo + col, *dn_hi = dhi + col;\n"
           << "        uint64x2_t nl = vld1q_u64(pn_lo), nh = vld1q_u64(pn_hi); pn_lo += stride; pn_hi += stride;\n"
           << "        uint64x2_t cl,wl,el, ch,wh,eh;\n"
           << "        neon_load_we_1(pn_lo, &cl,&wl,&el); neon_load_we_1(pn_hi, &ch,&wh,&eh); pn_lo += stride; pn_hi += stride;\n"
           << "        for (int y = 0; y < rows; ++y) {\n"
           << "            uint64x2_t sl,swl,sel, sh,swh,seh, ol, oh;\n"
           << "            neon_load_we_1(pn_lo, &sl,&swl,&sel); neon_load_we_1(pn_hi, &sh,&swh,&seh);\n"
           << "            step_wallace_n(nl,nh, wl,wh, cl,ch, el,eh, sl,sh, &ol,&oh);\n"
           << "            vst1q_u64(dn_lo, ol); vst1q_u64(dn_hi, oh);\n"
           << "            nl=cl;nh=ch; cl=sl;wl=swl;el=sel; ch=sh;wh=swh;eh=seh;\n"
           << "            pn_lo += stride; pn_hi += stride; dn_lo += stride; dn_hi += stride;\n"
           << "        }\n"
           << "    }\n"
           << "    for (; col < active_w; ++col) {\n"
           << "        const uint64_t* ps_lo = slo + col, *ps_hi = shi + col;\n"
           << "        uint64_t* ds_lo = dlo + col, *ds_hi = dhi + col;\n"
           << "        uint64_t nl = ps_lo[0], nh = ps_hi[0]; ps_lo += stride; ps_hi += stride;\n"
           << "        uint64_t cl,wl,el, ch,wh,eh;\n"
           << "        scalar_load_we_1(ps_lo, &cl,&wl,&el); scalar_load_we_1(ps_hi, &ch,&wh,&eh); ps_lo += stride; ps_hi += stride;\n"
           << "        for (int y = 0; y < rows; ++y) {\n"
           << "            uint64_t sl,swl,sel, sh,swh,seh, ol, oh;\n"
           << "            scalar_load_we_1(ps_lo, &sl,&swl,&sel); scalar_load_we_1(ps_hi, &sh,&swh,&seh);\n"
           << "            step_wallace_s(nl,nh, wl,wh, cl,ch, el,eh, sl,sh, &ol,&oh);\n"
           << "            *ds_lo = ol; *ds_hi = oh;\n"
           << "            nl=cl;nh=ch; cl=sl;wl=swl;el=sel; ch=sh;wh=swh;eh=seh;\n"
           << "            ps_lo += stride; ps_hi += stride; ds_lo += stride; ds_hi += stride;\n"
           << "        }\n"
           << "    }\n"
           << "}\n"
           << "static inline void step_band_dual(const uint64_t* __restrict slo, const uint64_t* __restrict shi,\n"
           << "                                  uint64_t* __restrict dlo, uint64_t* __restrict dhi,\n"
           << "                                  int stride, int active_w, int rows) {\n"
           << "    int n5 = active_w / 5, col = 0;\n"
           << "    if (n5 > 0) { strip_vn_2n1s(slo, shi, dlo, dhi, stride, n5, rows); col = n5 * 5; }\n"
           << "    if (col < active_w) strip_vn_tail(slo + col, shi + col, dlo + col, dhi + col, stride, active_w - col, rows);\n"
           << "}\n\n";
    } else {
        os << "static __attribute__((noinline)) void step_band_dual(const uint64_t* __restrict slo, const uint64_t* __restrict shi,\n"
           << "                                                     uint64_t* __restrict dlo, uint64_t* __restrict dhi,\n"
           << "                                                     int stride, int active_w, int rows) {\n"
           << "    int col = 0;\n"
           << "    for (; col + 3 <= active_w; col += 3) {\n"
           << "        const uint64_t* pn_lo = slo + col, *pn_hi = shi + col;\n"
           << "        const uint64_t* ps_lo = slo + col + 2, *ps_hi = shi + col + 2;\n"
           << "        uint64_t* dn_lo = dlo + col, *dn_hi = dhi + col;\n"
           << "        uint64_t* ds_lo = dlo + col + 2, *ds_hi = dhi + col + 2;\n"
           << "        uint64x2_t nl,nwl,nel, nh,nwh,neh, cl,wl,el, ch,wh,eh;\n"
           << "        uint64_t snl,snwl,snel, snh,snwh,sneh, scl,swl,sel, sch,swh,seh;\n"
           << "        neon_load_we_1(pn_lo,&nl,&nwl,&nel); neon_load_we_1(pn_hi,&nh,&nwh,&neh); pn_lo += stride; pn_hi += stride;\n"
           << "        scalar_load_we_1(ps_lo,&snl,&snwl,&snel); scalar_load_we_1(ps_hi,&snh,&snwh,&sneh); ps_lo += stride; ps_hi += stride;\n"
           << "        neon_load_we_1(pn_lo,&cl,&wl,&el); neon_load_we_1(pn_hi,&ch,&wh,&eh); pn_lo += stride; pn_hi += stride;\n"
           << "        scalar_load_we_1(ps_lo,&scl,&swl,&sel); scalar_load_we_1(ps_hi,&sch,&swh,&seh); ps_lo += stride; ps_hi += stride;\n"
           << "        for (int y = 0; y < rows; ++y) {\n"
           << "            uint64x2_t sl,swl0,sel0, sh,swh0,seh0, ol, oh;\n"
           << "            uint64_t ssl,sswl,ssel, ssh,sswh,sseh, sol, soh;\n"
           << "            neon_load_we_1(pn_lo,&sl,&swl0,&sel0); neon_load_we_1(pn_hi,&sh,&swh0,&seh0);\n"
           << "            scalar_load_we_1(ps_lo,&ssl,&sswl,&ssel); scalar_load_we_1(ps_hi,&ssh,&sswh,&sseh);\n"
           << "            step_wallace_n(nwl,nwh,nl,nh,nel,neh, wl,wh,cl,ch,el,eh, swl0,swh0,sl,sh,sel0,seh0, &ol,&oh);\n"
           << "            step_wallace_s(snwl,snwh,snl,snh,snel,sneh, swl,swh,scl,sch,sel,seh, sswl,sswh,ssl,ssh,ssel,sseh, &sol,&soh);\n"
           << "            vst1q_u64(dn_lo, ol); vst1q_u64(dn_hi, oh); *ds_lo = sol; *ds_hi = soh;\n"
           << "            nl=cl;nwl=wl;nel=el; nh=ch;nwh=wh;neh=eh; cl=sl;wl=swl0;el=sel0; ch=sh;wh=swh0;eh=seh0;\n"
           << "            snl=scl;snwl=swl;snel=sel; snh=sch;snwh=swh;sneh=seh; scl=ssl;swl=sswl;sel=ssel; sch=ssh;swh=sswh;seh=sseh;\n"
           << "            pn_lo += stride; pn_hi += stride; ps_lo += stride; ps_hi += stride;\n"
           << "            dn_lo += stride; dn_hi += stride; ds_lo += stride; ds_hi += stride;\n"
           << "        }\n"
           << "    }\n"
           << "    for (; col + 2 <= active_w; col += 2) {\n"
           << "        const uint64_t* pn_lo = slo + col, *pn_hi = shi + col;\n"
           << "        uint64_t* dn_lo = dlo + col, *dn_hi = dhi + col;\n"
           << "        uint64x2_t nl,nwl,nel, nh,nwh,neh, cl,wl,el, ch,wh,eh;\n"
           << "        neon_load_we_1(pn_lo,&nl,&nwl,&nel); neon_load_we_1(pn_hi,&nh,&nwh,&neh); pn_lo += stride; pn_hi += stride;\n"
           << "        neon_load_we_1(pn_lo,&cl,&wl,&el); neon_load_we_1(pn_hi,&ch,&wh,&eh); pn_lo += stride; pn_hi += stride;\n"
           << "        for (int y = 0; y < rows; ++y) {\n"
           << "            uint64x2_t sl,swl0,sel0, sh,swh0,seh0, ol, oh;\n"
           << "            neon_load_we_1(pn_lo,&sl,&swl0,&sel0); neon_load_we_1(pn_hi,&sh,&swh0,&seh0);\n"
           << "            step_wallace_n(nwl,nwh,nl,nh,nel,neh, wl,wh,cl,ch,el,eh, swl0,swh0,sl,sh,sel0,seh0, &ol,&oh);\n"
           << "            vst1q_u64(dn_lo, ol); vst1q_u64(dn_hi, oh);\n"
           << "            nl=cl;nwl=wl;nel=el; nh=ch;nwh=wh;neh=eh; cl=sl;wl=swl0;el=sel0; ch=sh;wh=swh0;eh=seh0;\n"
           << "            pn_lo += stride; pn_hi += stride; dn_lo += stride; dn_hi += stride;\n"
           << "        }\n"
           << "    }\n"
           << "    for (; col < active_w; ++col) {\n"
           << "        const uint64_t* ps_lo = slo + col, *ps_hi = shi + col;\n"
           << "        uint64_t* ds_lo = dlo + col, *ds_hi = dhi + col;\n"
           << "        uint64_t snl,snwl,snel, snh,snwh,sneh, scl,swl,sel, sch,swh,seh;\n"
           << "        scalar_load_we_1(ps_lo,&snl,&snwl,&snel); scalar_load_we_1(ps_hi,&snh,&snwh,&sneh); ps_lo += stride; ps_hi += stride;\n"
           << "        scalar_load_we_1(ps_lo,&scl,&swl,&sel); scalar_load_we_1(ps_hi,&sch,&swh,&seh); ps_lo += stride; ps_hi += stride;\n"
           << "        for (int y = 0; y < rows; ++y) {\n"
           << "            uint64_t ssl,sswl,ssel, ssh,sswh,sseh, sol, soh;\n"
           << "            scalar_load_we_1(ps_lo,&ssl,&sswl,&ssel); scalar_load_we_1(ps_hi,&ssh,&sswh,&sseh);\n"
           << "            step_wallace_s(snwl,snwh,snl,snh,snel,sneh, swl,swh,scl,sch,sel,seh, sswl,sswh,ssl,ssh,ssel,sseh, &sol,&soh);\n"
           << "            *ds_lo = sol; *ds_hi = soh;\n"
           << "            snl=scl;snwl=swl;snel=sel; snh=sch;snwh=swh;sneh=seh; scl=ssl;swl=sswl;sel=ssel; sch=ssh;swh=sswh;seh=sseh;\n"
           << "            ps_lo += stride; ps_hi += stride; ds_lo += stride; ds_hi += stride;\n"
           << "        }\n"
           << "    }\n"
           << "}\n\n";
    }

    // Exported blocked time-skewed band runner (toroidal fast loop hoisted outside!)
    os << "void sfca_ms_bs2_run_band_k(\n"
       << "    uint64_t* work0_lo, uint64_t* work0_hi,\n"
       << "    uint64_t* work1_lo, uint64_t* work1_hi,\n"
       << "    uint64_t* seam_lo,  uint64_t* seam_hi,\n"
       << "    int stride, int active_w, int B, int K,\n"
       << "    int64_t r_feed, int64_t H_zero,\n"
       << "    uint64_t clamp_w0_mask,\n"
       << "    int clamp_right_word, uint64_t clamp_right_mask)\n"
       << "{\n"
       << "    uint64_t* clo = work0_lo, *chi = work0_hi;\n"
       << "    uint64_t* nlo = work1_lo, *nhi = work1_hi;\n"
       << "    const int cw = (active_w + 1) & ~1;\n"
       << "    if (H_zero == 0) {\n"
       << "        for (int t = 0; t < K; ++t) {\n"
       << "            uint64_t* sl = seam_lo + (size_t)t * 2u * (size_t)stride;\n"
       << "            uint64_t* sh = seam_hi + (size_t)t * 2u * (size_t)stride;\n"
       << "            copy_u64_2(clo,          sl,          cw);\n"
       << "            copy_u64_2(clo + stride, sl + stride, cw);\n"
       << "            copy_u64_2(chi,          sh,          cw);\n"
       << "            copy_u64_2(chi + stride, sh + stride, cw);\n"
       << "            copy_u64_2(sl,          clo + (size_t)B * stride,       cw);\n"
       << "            copy_u64_2(sl + stride, clo + (size_t)(B + 1) * stride, cw);\n"
       << "            copy_u64_2(sh,          chi + (size_t)B * stride,       cw);\n"
       << "            copy_u64_2(sh + stride, chi + (size_t)(B + 1) * stride, cw);\n"
       << "            step_band_dual(clo, chi, nlo + 2 * stride, nhi + 2 * stride, stride, active_w, B);\n"
       << "            uint64_t* tl = clo; clo = nlo; nlo = tl;\n"
       << "            uint64_t* th = chi; chi = nhi; nhi = th;\n"
       << "        }\n"
       << "        return;\n"
       << "    }\n"
       << "    for (int t = 0; t < K; ++t) {\n"
       << "        uint64_t* sl = seam_lo + (size_t)t * 2u * (size_t)stride;\n"
       << "        uint64_t* sh = seam_hi + (size_t)t * 2u * (size_t)stride;\n"
       << "        copy_u64_2(clo,          sl,          cw);\n"
       << "        copy_u64_2(clo + stride, sl + stride, cw);\n"
       << "        copy_u64_2(chi,          sh,          cw);\n"
       << "        copy_u64_2(chi + stride, sh + stride, cw);\n"
       << "        copy_u64_2(sl,          clo + (size_t)B * stride,       cw);\n"
       << "        copy_u64_2(sl + stride, clo + (size_t)(B + 1) * stride, cw);\n"
       << "        copy_u64_2(sh,          chi + (size_t)B * stride,       cw);\n"
       << "        copy_u64_2(sh + stride, chi + (size_t)(B + 1) * stride, cw);\n"
       << "        step_band_dual(clo, chi, nlo + 2 * stride, nhi + 2 * stride, stride, active_w, B);\n"
       << "        if (t + 1 < K) {\n"
       << "            int64_t gy0 = r_feed - (int64_t)(t + 1);\n"
       << "            for (int b = 0; b < B; ++b) {\n"
       << "                int64_t gy = gy0 + b;\n"
       << "                uint64_t* rl = nlo + (size_t)(b + 2) * stride;\n"
       << "                uint64_t* rh = nhi + (size_t)(b + 2) * stride;\n"
       << "                if (gy < 0 || gy >= H_zero) {\n"
       << "                    memset(rl, 0, (size_t)active_w * sizeof(uint64_t));\n"
       << "                    memset(rh, 0, (size_t)active_w * sizeof(uint64_t));\n"
       << "                } else {\n"
       << "                    if (clamp_w0_mask != ~0ULL) {\n"
       << "                        rl[0] &= clamp_w0_mask;\n"
       << "                        rh[0] &= clamp_w0_mask;\n"
       << "                    }\n"
       << "                    if (clamp_right_word >= 0 && clamp_right_word < active_w) {\n"
       << "                        rl[clamp_right_word] &= clamp_right_mask;\n"
       << "                        rh[clamp_right_word] &= clamp_right_mask;\n"
       << "                        for (int w = clamp_right_word + 1; w < active_w; ++w) {\n"
       << "                            rl[w] = 0ULL; rh[w] = 0ULL;\n"
       << "                        }\n"
       << "                    }\n"
       << "                }\n"
       << "            }\n"
       << "        }\n"
       << "        uint64_t* tl = clo; clo = nlo; nlo = tl;\n"
       << "        uint64_t* th = chi; chi = nhi; nhi = th;\n"
       << "    }\n"
       << "}\n";
    return os.str();
}

struct MsBs2CpuKernel {
    void* dl_handle = nullptr;
    MsBs2RunBandKFn run_band_k = nullptr;
    bool valid = false;
};

struct MsBs2CpuJitKey {
    uint64_t hash;
    uint8_t k3;
    bool operator==(const MsBs2CpuJitKey& o) const { return hash == o.hash && k3 == o.k3; }
};
struct MsBs2CpuJitKeyHash {
    size_t operator()(const MsBs2CpuJitKey& k) const {
        return size_t(k.hash ^ (uint64_t(k.k3) * 0x9e3779b97f4a7c15ULL));
    }
};

class MsBs2CpuJitCache {
public:
    static MsBs2CpuJitCache& instance() {
        static MsBs2CpuJitCache c;
        return c;
    }

    const MsBs2CpuKernel* get_or_compile(const Rule& rule, bool k3_mode) {
        MsBs2CpuJitKey key{rule.hash64(), uint8_t(k3_mode ? 1 : 0)};
        {
            std::lock_guard<std::mutex> lk(mtx_);
            auto it = map_.find(key);
            if (it != map_.end()) return it->second.valid ? &it->second : nullptr;
        }

        std::string c_src = generate_bs2_cpu_c_source(rule, k3_mode);
        constexpr const char* kCacheDir = "/tmp/sfca_jit_cache";
        mkdir(kCacheDir, 0755);

        char hex[32];
        std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(key.hash));
        std::string dylib_path = std::string(kCacheDir) + "/sfca_ms_bs2_v8_" + hex + (k3_mode ? "_k3.dylib" : "_k4.dylib");

        struct stat st{};
        bool have_cached = (stat(dylib_path.c_str(), &st) == 0 && st.st_size > 0);
        if (!have_cached) {
            static std::atomic<uint64_t> seq{0};
            uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
            std::string tmp_c = std::string(kCacheDir) + "/tmp_ms_" + hex + "_" +
                                std::to_string(getpid()) + "_" + std::to_string(id) + ".c";
            std::string tmp_so = std::string(kCacheDir) + "/tmp_ms_" + hex + "_" +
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

        MsBs2CpuKernel k{};
        void* handle = dlopen(dylib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (handle) {
            k.dl_handle = handle;
            k.run_band_k = reinterpret_cast<MsBs2RunBandKFn>(dlsym(handle, "sfca_ms_bs2_run_band_k"));
            if (k.run_band_k) k.valid = true;
            else { dlclose(handle); k.dl_handle = nullptr; }
        }

        std::lock_guard<std::mutex> lk(mtx_);
        auto [it, inserted] = map_.emplace(key, k);
        if (!inserted && k.dl_handle) dlclose(k.dl_handle);
        return it->second.valid ? &it->second : nullptr;
    }

private:
    std::mutex mtx_;
    std::unordered_map<MsBs2CpuJitKey, MsBs2CpuKernel, MsBs2CpuJitKeyHash> map_;
};

static inline void bs2_pack_64_neon(const uint8_t* src, uint64_t& olo, uint64_t& ohi) {
    static const uint8_t kBM[16] = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    const uint8x16_t bm = vld1q_u8(kBM), one = vdupq_n_u8(1), two = vdupq_n_u8(2);
    uint8x16_t v0 = vld1q_u8(src), v1 = vld1q_u8(src + 16), v2 = vld1q_u8(src + 32), v3 = vld1q_u8(src + 48);
    uint8x16_t pl = vpaddq_u8(vpaddq_u8(vandq_u8(vtstq_u8(v0, one), bm), vandq_u8(vtstq_u8(v1, one), bm)),
                              vpaddq_u8(vandq_u8(vtstq_u8(v2, one), bm), vandq_u8(vtstq_u8(v3, one), bm)));
    uint8x16_t ph = vpaddq_u8(vpaddq_u8(vandq_u8(vtstq_u8(v0, two), bm), vandq_u8(vtstq_u8(v1, two), bm)),
                              vpaddq_u8(vandq_u8(vtstq_u8(v2, two), bm), vandq_u8(vtstq_u8(v3, two), bm)));
    uint64x2_t r = vreinterpretq_u64_u8(vpaddq_u8(pl, ph));
    olo = vgetq_lane_u64(r, 0);
    ohi = vgetq_lane_u64(r, 1);
}

// Zero-UMOV 128-byte NEON pack -> direct 128-bit vst1q_u64 stores into (rl, rh)!
static inline void bs2_pack_row_neon(const uint8_t* __restrict src, uint64_t* __restrict rl, uint64_t* __restrict rh, int n_u64) {
    static const uint8_t kBM[16] = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    const uint8x16_t bm = vld1q_u8(kBM), one = vdupq_n_u8(1), two = vdupq_n_u8(2);
    int w = 0;
    for (; w + 2 <= n_u64; w += 2) {
        const uint8_t* p0 = src + w * 64;
        const uint8_t* p1 = p0 + 64;
        uint8x16_t a0 = vld1q_u8(p0),      a1 = vld1q_u8(p0 + 16), a2 = vld1q_u8(p0 + 32), a3 = vld1q_u8(p0 + 48);
        uint8x16_t b0 = vld1q_u8(p1),      b1 = vld1q_u8(p1 + 16), b2 = vld1q_u8(p1 + 32), b3 = vld1q_u8(p1 + 48);
        uint8x16_t pl0 = vpaddq_u8(vpaddq_u8(vandq_u8(vtstq_u8(a0, one), bm), vandq_u8(vtstq_u8(a1, one), bm)),
                                   vpaddq_u8(vandq_u8(vtstq_u8(a2, one), bm), vandq_u8(vtstq_u8(a3, one), bm)));
        uint8x16_t pl1 = vpaddq_u8(vpaddq_u8(vandq_u8(vtstq_u8(b0, one), bm), vandq_u8(vtstq_u8(b1, one), bm)),
                                   vpaddq_u8(vandq_u8(vtstq_u8(b2, one), bm), vandq_u8(vtstq_u8(b3, one), bm)));
        uint8x16_t ph0 = vpaddq_u8(vpaddq_u8(vandq_u8(vtstq_u8(a0, two), bm), vandq_u8(vtstq_u8(a1, two), bm)),
                                   vpaddq_u8(vandq_u8(vtstq_u8(a2, two), bm), vandq_u8(vtstq_u8(a3, two), bm)));
        uint8x16_t ph1 = vpaddq_u8(vpaddq_u8(vandq_u8(vtstq_u8(b0, two), bm), vandq_u8(vtstq_u8(b1, two), bm)),
                                   vpaddq_u8(vandq_u8(vtstq_u8(b2, two), bm), vandq_u8(vtstq_u8(b3, two), bm)));
        vst1q_u64(rl + w, vreinterpretq_u64_u8(vpaddq_u8(pl0, pl1)));
        vst1q_u64(rh + w, vreinterpretq_u64_u8(vpaddq_u8(ph0, ph1)));
    }
    if (w < n_u64) bs2_pack_64_neon(src + w * 64, rl[w], rh[w]);
}

static inline void bs2_unpack_64_neon(uint64_t lo, uint64_t hi, uint8_t* dst) {
    static const uint8_t kBM[16] = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    static const uint8_t kI[4][16] = {
        {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1},
        {2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3},
        {4,4,4,4,4,4,4,4, 5,5,5,5,5,5,5,5},
        {6,6,6,6,6,6,6,6, 7,7,7,7,7,7,7,7}
    };
    const uint8x16_t bm = vld1q_u8(kBM), one = vdupq_n_u8(1), two = vdupq_n_u8(2);
    uint8x16_t vlo = vreinterpretq_u8_u64(vdupq_n_u64(lo));
    uint8x16_t vhi = vreinterpretq_u8_u64(vdupq_n_u64(hi));
    for (int c = 0; c < 4; ++c) {
        uint8x16_t ti = vld1q_u8(kI[c]);
        vst1q_u8(dst + c * 16, vorrq_u8(vandq_u8(vtstq_u8(vqtbl1q_u8(vlo, ti), bm), one),
                                        vandq_u8(vtstq_u8(vqtbl1q_u8(vhi, ti), bm), two)));
    }
}

// Zero-DUP 128-byte NEON unpack directly from 128-bit vld1q_u8(rl+w) / (rh+w)!
static inline void bs2_unpack_row_neon(const uint64_t* __restrict rl, const uint64_t* __restrict rh, uint8_t* __restrict dst, int n_u64) {
    static const uint8_t kBM[16] = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    static const uint8_t kI[8][16] = {
        {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1},
        {2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3},
        {4,4,4,4,4,4,4,4, 5,5,5,5,5,5,5,5},
        {6,6,6,6,6,6,6,6, 7,7,7,7,7,7,7,7},
        {8,8,8,8,8,8,8,8, 9,9,9,9,9,9,9,9},
        {10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11},
        {12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13},
        {14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15}
    };
    const uint8x16_t bm = vld1q_u8(kBM), one = vdupq_n_u8(1), two = vdupq_n_u8(2);
    int w = 0;
    for (; w + 2 <= n_u64; w += 2) {
        uint8x16_t vlo = vreinterpretq_u8_u64(vld1q_u64(rl + w));
        uint8x16_t vhi = vreinterpretq_u8_u64(vld1q_u64(rh + w));
        uint8_t* out = dst + w * 64;
        for (int c = 0; c < 8; ++c) {
            uint8x16_t ti = vld1q_u8(kI[c]);
            vst1q_u8(out + c * 16, vorrq_u8(vandq_u8(vtstq_u8(vqtbl1q_u8(vlo, ti), bm), one),
                                            vandq_u8(vtstq_u8(vqtbl1q_u8(vhi, ti), bm), two)));
        }
    }
    if (w < n_u64) bs2_unpack_64_neon(rl[w], rh[w], dst + w * 64);
}

static inline void bs2_copy_u64_neon(uint64_t* __restrict dst, const uint64_t* __restrict src, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_u64(dst + i,     vld1q_u64(src + i));
        vst1q_u64(dst + i + 2, vld1q_u64(src + i + 2));
    }
    for (; i + 2 <= n; i += 2) vst1q_u64(dst + i, vld1q_u64(src + i));
    if (i < n) dst[i] = src[i];
}

static inline uint64_t bs2_load_toroidal_u64(const uint64_t* row, int bit0, int W) {
    int b = bit0 % W;
    if (b < 0) b += W;
    int w0 = b >> 6, sh = b & 63;
    uint64_t v = row[w0] >> sh;
    if (sh != 0 && ((w0 + 1) << 6) < W) v |= row[w0 + 1] << (64 - sh);
    int rem = W - b;
    if (rem < 64) {
        uint64_t m = (1ULL << rem) - 1ULL;
        v = (v & m) | (row[0] << rem);
    }
    return v;
}

struct MsBs2PlanarPool {
    std::mutex mtx;
    std::vector<uint64_t> a_lo, a_hi, b_lo, b_hi;
    static MsBs2PlanarPool& instance() {
        static MsBs2PlanarPool p;
        return p;
    }
    void ensure(size_t n) {
        if (a_lo.size() < n) {
            a_lo.resize(n); a_hi.resize(n);
            b_lo.resize(n); b_hi.resize(n);
        }
    }
};

static bool run_multistate_cpu_bs2_jit(
    const Rule& rule, ByteGrid& grid, uint64_t steps, BoundaryMode boundary,
    int threads, bool k3_mode, bool all_ones, MsThreadPool& pool, RunStats& stats)
{
    const MsBs2CpuKernel* kern = MsBs2CpuJitCache::instance().get_or_compile(rule, k3_mode);
    if (!kern || !kern->run_band_k) return false;

    const uint32_t W = grid.width();
    const uint32_t H = grid.height();
    const bool toroidal = (boundary == BoundaryMode::Toroidal);
    const uint32_t words_x = (W + 63u) / 64u;
    const uint32_t rem_bits = W & 63u;
    const uint64_t last_word_mask = (rem_bits == 0u) ? ~0ULL : ((1ULL << rem_bits) - 1ULL);
    const bool aligned64 = (rem_bits == 0u);

    // Persistent 4 MB planar buffers (or local fallback if another thread holds the pool lock)
    auto& ppool = MsBs2PlanarPool::instance();
    std::unique_lock<std::mutex> plk(ppool.mtx, std::try_to_lock);
    std::vector<uint64_t> loc_al, loc_ah, loc_bl, loc_bh;
    const size_t plane_words = size_t(H) * size_t(words_x);
    uint64_t* pa_lo = nullptr, *pa_hi = nullptr, *pb_lo = nullptr, *pb_hi = nullptr;
    if (plk.owns_lock()) {
        ppool.ensure(plane_words);
        pa_lo = ppool.a_lo.data(); pa_hi = ppool.a_hi.data();
        pb_lo = ppool.b_lo.data(); pb_hi = ppool.b_hi.data();
    } else {
        loc_al.resize(plane_words); loc_ah.resize(plane_words);
        loc_bl.resize(plane_words); loc_bh.resize(plane_words);
        pa_lo = loc_al.data(); pa_hi = loc_ah.data();
        pb_lo = loc_bl.data(); pb_hi = loc_bh.data();
    }

    auto t0 = std::chrono::steady_clock::now();

    const bool is_vn_rule = (rule.weights[0][0] == 0 && rule.weights[0][2] == 0 &&
                             rule.weights[2][0] == 0 && rule.weights[2][2] == 0);
    const bool use_2n1s = (k3_mode && all_ones) || is_vn_rule;
    // Choose TW_u64 so active_w = TW_u64 + 2 is an exact multiple of strip width:
    // - 2N1S (5 u64/strip): TW=13 -> active_w=15 (3x5, 80 tiles at 4K)
    // - 1N1S (3 u64/strip): TW=16 -> active_w=18 (6x3, zero tail strips at 4K)
    const int TW_u64 = use_2n1s
        ? ((words_x >= 26u) ? 13 : int(words_x))
        : ((words_x >= 32u) ? 16 : int(words_x));
    const int TH = (H >= 1024u) ? 256 : ((H >= 256u) ? 128 : int(H));
    const int nx = (int(words_x) + TW_u64 - 1) / TW_u64;
    const int ny = (int(H) + TH - 1) / TH;
    const uint32_t num_tiles = uint32_t(nx * ny);
    const int B_band = (TH >= 256) ? 32 : ((TH >= 128) ? 24 : 16);

    const int max_active_w = TW_u64 + 2;
    const int max_stride = ((max_active_w + 4) + 7) & ~7;
    const size_t max_band_sz = size_t(B_band + 2) * size_t(max_stride);
    const size_t max_seam_sz = 16u * 2u * size_t(max_stride);
    const size_t scratch_u64s = 4u * max_band_sz + 2u * max_seam_sz + 32u;
    const size_t scratch_bytes = scratch_u64s * sizeof(uint64_t);

    auto run_pass = [&](int K, bool load_bytes, bool store_bytes,
                        const uint64_t* src_lo, const uint64_t* src_hi,
                        uint64_t* dst_lo, uint64_t* dst_hi) {
        pool.parallel_for(num_tiles, threads, [&](int tid, uint32_t tile_id) {
            const int tx = int(tile_id) % nx;
            const int ty = int(tile_id) / nx;
            const int wx0 = tx * TW_u64;
            const int tw_u = std::min(TW_u64, int(words_x) - wx0);
            const int x0 = wx0 * 64;
            const int tw_cells = std::min(tw_u * 64, int(W) - x0);
            const int y0 = ty * TH;
            const int th = std::min(TH, int(H) - y0);
            const int active_w = tw_u + 2;
            const int stride = ((active_w + 4) + 7) & ~7;
            const int B = B_band;
            const size_t band_sz = size_t(B + 2) * size_t(stride);
            const size_t seam_sz = size_t(K) * 2u * size_t(stride);

            uint64_t* scr = reinterpret_cast<uint64_t*>(pool.scratch(tid).ensure(scratch_bytes));
            uint64_t* w0_lo = scr + 2;
            uint64_t* w0_hi = w0_lo + band_sz;
            uint64_t* w1_lo = w0_hi + band_sz;
            uint64_t* w1_hi = w1_lo + band_sz;
            uint64_t* sm_lo = w1_hi + band_sz;
            uint64_t* sm_hi = sm_lo + seam_sz;

            // Zero sentinel guard words once + zero seam for tile start
            for (int r = 0; r < B + 2; ++r) {
                size_t ro = size_t(r) * size_t(stride);
                w0_lo[ro - 1] = 0; w0_lo[ro + active_w] = 0; w0_lo[ro + active_w + 1] = 0;
                w0_hi[ro - 1] = 0; w0_hi[ro + active_w] = 0; w0_hi[ro + active_w + 1] = 0;
                w1_lo[ro - 1] = 0; w1_lo[ro + active_w] = 0; w1_lo[ro + active_w + 1] = 0;
                w1_hi[ro - 1] = 0; w1_hi[ro + active_w] = 0; w1_hi[ro + active_w + 1] = 0;
            }
            std::memset(sm_lo - 2, 0, seam_sz * 2u * sizeof(uint64_t));

            const uint64_t clamp_w0_mask = (!toroidal && wx0 == 0) ? 0ULL : ~0ULL;
            const bool is_right_edge = (wx0 + tw_u == int(words_x));
            const int clamp_right_word = (!toroidal && is_right_edge) ? tw_u : -1;
            const uint64_t clamp_right_mask = last_word_mask;
            const int64_t H_zero = toroidal ? 0 : int64_t(H);
            const bool x_interior_bytes = (x0 >= 64) && (x0 - 64 + active_w * 64 <= int(W));

            alignas(64) uint8_t row_buf[2048 + 256];
            alignas(64) uint8_t tail_buf[64];

            for (int r_feed = y0 - K; r_feed - K < y0 + th; r_feed += B) {
                // Feed B rows into w0[2 .. B+1]
                for (int b = 0; b < B; ++b) {
                    int gy = r_feed + b;
                    uint64_t* rl = w0_lo + size_t(b + 2) * size_t(stride);
                    uint64_t* rh = w0_hi + size_t(b + 2) * size_t(stride);
                    if (!toroidal && (gy < 0 || gy >= int(H))) {
                        std::memset(rl, 0, size_t(active_w) * sizeof(uint64_t));
                        std::memset(rh, 0, size_t(active_w) * sizeof(uint64_t));
                        continue;
                    }
                    if (toroidal) {
                        gy %= int(H);
                        if (gy < 0) gy += int(H);
                    }
                    if (load_bytes) {
                        const uint8_t* sr = grid.row_ptr(uint32_t(gy));
                        if (x_interior_bytes) {
                            bs2_pack_row_neon(sr + (x0 - 64), rl, rh, active_w);
                        } else if (aligned64 && toroidal) {
                            int wl = (wx0 + int(words_x) - 1) % int(words_x);
                            bs2_pack_64_neon(sr + wl * 64, rl[0], rh[0]);
                            bs2_pack_row_neon(sr + wx0 * 64, rl + 1, rh + 1, tw_u);
                            int wr = (wx0 + tw_u) % int(words_x);
                            bs2_pack_64_neon(sr + wr * 64, rl[1 + tw_u], rh[1 + tw_u]);
                        } else {
                            const int load_b = active_w * 64;
                            const int x_st = x0 - 64;
                            if (toroidal) {
                                for (int i = 0; i < load_b; ++i) {
                                    int gx = (x_st + i) % int(W);
                                    if (gx < 0) gx += int(W);
                                    row_buf[i] = sr[gx];
                                }
                            } else {
                                std::memset(row_buf, 0, size_t(load_b));
                                int c0 = std::max(0, x_st);
                                int c1 = std::min(int(W), x_st + load_b);
                                if (c1 > c0) std::memcpy(row_buf + (c0 - x_st), sr + c0, size_t(c1 - c0));
                            }
                            bs2_pack_row_neon(row_buf, rl, rh, active_w);
                        }
                    } else {
                        const uint64_t* sl = src_lo + size_t(gy) * size_t(words_x);
                        const uint64_t* sh = src_hi + size_t(gy) * size_t(words_x);
                        if (toroidal) {
                            if (aligned64) {
                                int wl = (wx0 + int(words_x) - 1) % int(words_x);
                                int wr = (wx0 + tw_u) % int(words_x);
                                rl[0] = sl[wl]; rh[0] = sh[wl];
                                bs2_copy_u64_neon(rl + 1, sl + wx0, tw_u);
                                bs2_copy_u64_neon(rh + 1, sh + wx0, tw_u);
                                rl[1 + tw_u] = sl[wr]; rh[1 + tw_u] = sh[wr];
                            } else {
                                rl[0] = bs2_load_toroidal_u64(sl, x0 - 64, int(W));
                                rh[0] = bs2_load_toroidal_u64(sh, x0 - 64, int(W));
                                int full_u = (is_right_edge && !aligned64) ? (tw_u - 1) : tw_u;
                                if (full_u > 0) {
                                    bs2_copy_u64_neon(rl + 1, sl + wx0, full_u);
                                    bs2_copy_u64_neon(rh + 1, sh + wx0, full_u);
                                }
                                if (full_u < tw_u) {
                                    rl[1 + full_u] = bs2_load_toroidal_u64(sl, x0 + full_u * 64, int(W));
                                    rh[1 + full_u] = bs2_load_toroidal_u64(sh, x0 + full_u * 64, int(W));
                                }
                                rl[1 + tw_u] = bs2_load_toroidal_u64(sl, x0 + tw_u * 64, int(W));
                                rh[1 + tw_u] = bs2_load_toroidal_u64(sh, x0 + tw_u * 64, int(W));
                            }
                        } else {
                            rl[0] = (wx0 > 0) ? sl[wx0 - 1] : 0ULL;
                            rh[0] = (wx0 > 0) ? sh[wx0 - 1] : 0ULL;
                            bs2_copy_u64_neon(rl + 1, sl + wx0, tw_u);
                            bs2_copy_u64_neon(rh + 1, sh + wx0, tw_u);
                            rl[1 + tw_u] = (!is_right_edge) ? sl[wx0 + tw_u] : 0ULL;
                            rh[1 + tw_u] = (!is_right_edge) ? sh[wx0 + tw_u] : 0ULL;
                        }
                    }
                }

                // Advance K steps in L1D!
                kern->run_band_k(w0_lo, w0_hi, w1_lo, w1_hi, sm_lo, sm_hi,
                                 stride, active_w, B, K, int64_t(r_feed), H_zero,
                                 clamp_w0_mask, clamp_right_word, clamp_right_mask);

                const uint64_t* fin_lo = ((K & 1) == 0) ? w0_lo : w1_lo;
                const uint64_t* fin_hi = ((K & 1) == 0) ? w0_hi : w1_hi;

                int oy0 = r_feed - K;
                for (int b = 0; b < B; ++b) {
                    int oy = oy0 + b;
                    if (oy < y0 || oy >= y0 + th) continue;
                    const uint64_t* rl = fin_lo + size_t(b + 2) * size_t(stride) + 1;
                    const uint64_t* rh = fin_hi + size_t(b + 2) * size_t(stride) + 1;
                    if (store_bytes) {
                        uint8_t* dr = grid.row_ptr(uint32_t(oy)) + x0;
                        int full_w = tw_cells / 64;
                        bs2_unpack_row_neon(rl, rh, dr, full_w);
                        int tail_c = tw_cells - full_w * 64;
                        if (tail_c > 0) {
                            bs2_unpack_64_neon(rl[full_w], rh[full_w], tail_buf);
                            std::memcpy(dr + full_w * 64, tail_buf, size_t(tail_c));
                        }
                    } else {
                        uint64_t* dl = dst_lo + size_t(oy) * size_t(words_x) + wx0;
                        uint64_t* dh = dst_hi + size_t(oy) * size_t(words_x) + wx0;
                        bs2_copy_u64_neon(dl, rl, tw_u);
                        bs2_copy_u64_neon(dh, rh, tw_u);
                        if (is_right_edge && !aligned64) {
                            dl[tw_u - 1] &= last_word_mask;
                            dh[tw_u - 1] &= last_word_mask;
                        }
                    }
                }
            }
        });
    };

    if (steps <= 16u) {
        // Single fused load pass (ByteGrid -> planar_a) + fast parallel unpack (planar_a -> ByteGrid)
        run_pass(int(steps), true, false, nullptr, nullptr, pa_lo, pa_hi);
        const uint32_t chunk = std::max<uint32_t>(1, (H + uint32_t(threads * 4) - 1) / uint32_t(threads * 4));
        const uint32_t ntasks = (H + chunk - 1) / chunk;
        pool.parallel_for(ntasks, threads, [&](int, uint32_t idx) {
            uint32_t yb = idx * chunk, ye = std::min(H, yb + chunk);
            alignas(64) uint8_t tail_buf[64];
            uint32_t full_w = W / 64u, tail_c = W - full_w * 64u;
            for (uint32_t y = yb; y < ye; ++y) {
                const uint64_t* sl = pa_lo + size_t(y) * size_t(words_x);
                const uint64_t* sh = pa_hi + size_t(y) * size_t(words_x);
                uint8_t* dr = grid.row_ptr(y);
                bs2_unpack_row_neon(sl, sh, dr, int(full_w));
                if (tail_c > 0) {
                    bs2_unpack_64_neon(sl[full_w], sh[full_w], tail_buf);
                    std::memcpy(dr + full_w * 64u, tail_buf, tail_c);
                }
            }
        });
    } else {
        // Fused Pass 0 (ByteGrid -> planar_a), middle planar ping-pong, Fused Final Pass (cur_planar -> ByteGrid)!
        run_pass(16, true, false, nullptr, nullptr, pa_lo, pa_hi);
        uint64_t rem = steps - 16u;
        uint64_t* cur_lo = pa_lo, *cur_hi = pa_hi;
        uint64_t* nxt_lo = pb_lo, *nxt_hi = pb_hi;
        while (rem > 16u) {
            run_pass(16, false, false, cur_lo, cur_hi, nxt_lo, nxt_hi);
            std::swap(cur_lo, nxt_lo);
            std::swap(cur_hi, nxt_hi);
            rem -= 16u;
        }
        run_pass(int(rem), false, true, cur_lo, cur_hi, nullptr, nullptr);
    }

    auto t1 = std::chrono::steady_clock::now();
    stats.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    double total_cell_steps = double(W) * double(H) * double(steps);
    stats.gcells_per_sec = (stats.elapsed_sec > 0.0) ? (total_cell_steps / (stats.elapsed_sec * 1e9)) : 0.0;
    std::ostringstream det;
    det << "MultiStateCPU(k=" << rule.num_states << ",T=" << threads
        << ",BS2-JIT-BandK16-" << (all_ones ? "2N1S" : "Dual") << ")";
    stats.kernel_detail = det.str();
    return true;
}

} // namespace

RunStats multistate_run_cpu(const Rule& rule, ByteGrid& grid, uint64_t steps,
                            BoundaryMode boundary, int num_threads) {
    RunStats stats{};
    stats.backend_used = Backend::CpuNeon;
    stats.steps = steps;
    stats.width = grid.width();
    stats.height = grid.height();

    const uint32_t W = grid.width();
    const uint32_t H = grid.height();
    if (steps == 0 || W == 0 || H == 0) {
        stats.kernel_detail = "noop";
        return stats;
    }

    auto& pool = MsThreadPool::instance();
    int threads = (num_threads > 0) ? num_threads : pool.hw_threads();
    if (uint64_t(W) * uint64_t(H) < 4096ULL) {
        threads = 1;
    }
    threads = std::clamp<int>(threads, 1, pool.hw_threads());

    // Analyze weights & max sum for NEON u8 wavefront fast paths
    int64_t abs_w_sum = 0;
    bool all_nonneg = true;
    bool all_ones = true;
    uint8_t w8[9]{};
    for (int dy = 0; dy < 3; ++dy) {
        for (int dx = 0; dx < 3; ++dx) {
            int32_t w = rule.weights[dy][dx];
            if (w < 0) all_nonneg = false;
            if (w != 1) all_ones = false;
            abs_w_sum += std::abs(int64_t(w));
            w8[dy * 3 + dx] = static_cast<uint8_t>(std::clamp(w, 0, 255));
        }
    }
    int64_t max_cell = std::max<int64_t>(int64_t(rule.num_states) - 1, int64_t(grid.num_states()) - 1);
    if (max_cell < 0) max_cell = 0;
    const bool use_u8_wave = all_nonneg && (abs_w_sum * max_cell <= 255) &&
                             (rule.multistate_lut.size() <= 256) && (W >= 2) && (H >= 2);
    const bool use_s16 = (abs_w_sum * 255LL <= 32767LL);

    int stencil_kind = 3; // GeneralU8
    if (!all_ones && use_u8_wave) {
        bool sym_tb = (w8[0] == w8[6]) && (w8[1] == w8[7]) && (w8[2] == w8[8]);
        if (w8[0] == 0 && w8[2] == 0 && w8[6] == 0 && w8[8] == 0 &&
            w8[1] == 1 && w8[3] == 1 && w8[5] == 1 && w8[7] == 1) {
            stencil_kind = 0; // VN
        } else if (w8[0] == 1 && w8[1] == 1 && w8[2] == 1 &&
                   w8[3] == 1 && w8[5] == 1 &&
                   w8[6] == 1 && w8[7] == 1 && w8[8] == 1) {
            stencil_kind = 1; // OuterTotMoore
        } else if (sym_tb) {
            stencil_kind = 2; // SymRows
        }
    }

    // Fast path: 2-Bit-Sliced Native ARM64 Dual-Issue Band JIT Engine for k <= 4!
    const bool bs2_k3 = (rule.num_states <= 3u && grid.num_states() <= 3u);
    const bool bs2_cpu_ok = all_nonneg && (rule.num_states <= 4u && grid.num_states() <= 4u) &&
                            (abs_w_sum * (bs2_k3 ? 2LL : 3LL) <= 63LL) &&
                            (W >= 128u && H >= 64u && steps >= 8u) &&
                            (uint64_t(W) * uint64_t(H) * steps >= 262144ULL);
    if (bs2_cpu_ok) {
        if (run_multistate_cpu_bs2_jit(rule, grid, steps, boundary, threads, bs2_k3, all_ones, pool, stats)) {
            return stats;
        }
    }

    ByteGrid scratch(W, H, grid.num_states());

    auto t0 = std::chrono::steady_clock::now();
    int used_K = 1;
    int lut_mode = 0;

    if (use_u8_wave) {
        NeonLut256 L{};
        L.init(rule.multistate_lut);
        lut_mode = L.mode;
        const bool toroidal = (boundary == BoundaryMode::Toroidal);

        // Choose temporal blocking depth K (up to 16 for large grids/steps)
        int max_K = 1;
        if (steps >= 16 && W >= 128 && H >= 128) max_K = 16;
        else if (steps >= 8 && W >= 64 && H >= 64) max_K = 8;
        else if (steps >= 4 && W >= 32 && H >= 32) max_K = 4;
        else if (steps >= 2 && W >= 16 && H >= 16) max_K = 2;
        used_K = max_K;

        ByteGrid* cur = &grid;
        ByteGrid* nxt = &scratch;
        uint64_t rem = steps;
        uint64_t passes = 0;

        while (rem > 0) {
            int K = static_cast<int>(std::min<uint64_t>(rem, uint64_t(max_K)));
            // Tile size tuned for L1D residency (~36 KB) + low halo overhead + heterogeneous 18-core work stealing
            const int TILE_W = 512;
            const int TILE_H = (H >= 1024) ? 256 : ((H >= 512) ? 128 : std::max<int>(16, int((H + threads - 1) / threads)));
            const int nx = (int(W) + TILE_W - 1) / TILE_W;
            const int ny = (int(H) + TILE_H - 1) / TILE_H;
            const uint32_t num_tiles = uint32_t(nx * ny);

            const int max_w_in = TILE_W + 2 * K;
            const int max_nvec = (max_w_in + 15) / 16;
            const int max_rstride = ((16 + max_nvec * 16 + 32) + 63) & ~63;
            const size_t scratch_need = size_t(K * 4 + 2) * size_t(max_rstride);

            pool.parallel_for(num_tiles, threads, [&](int tid, uint32_t tile_id) {
                int ty = int(tile_id) / nx;
                int tx = int(tile_id) % nx;
                int x0 = tx * TILE_W;
                int y0 = ty * TILE_H;
                int tw = std::min(TILE_W, int(W) - x0);
                int th = std::min(TILE_H, int(H) - y0);
                uint8_t* scr = pool.scratch(tid).ensure(scratch_need);

                if (all_ones) {
                    switch (L.mode) {
                        case 1: run_tile_all_ones_wavefront<1>(*cur, *nxt, x0, y0, tw, th, K, toroidal, L, scr); break;
                        case 2: run_tile_all_ones_wavefront<2>(*cur, *nxt, x0, y0, tw, th, K, toroidal, L, scr); break;
                        case 3: run_tile_all_ones_wavefront<3>(*cur, *nxt, x0, y0, tw, th, K, toroidal, L, scr); break;
                        case 4: run_tile_all_ones_wavefront<4>(*cur, *nxt, x0, y0, tw, th, K, toroidal, L, scr); break;
                        case 5: run_tile_all_ones_wavefront<5>(*cur, *nxt, x0, y0, tw, th, K, toroidal, L, scr); break;
                        default: run_tile_all_ones_wavefront<6>(*cur, *nxt, x0, y0, tw, th, K, toroidal, L, scr); break;
                    }
                } else {
                    switch (L.mode) {
                        case 1: dispatch_weighted_stencil<1>(stencil_kind, *cur, *nxt, x0, y0, tw, th, K, toroidal, w8, L, scr); break;
                        case 2: dispatch_weighted_stencil<2>(stencil_kind, *cur, *nxt, x0, y0, tw, th, K, toroidal, w8, L, scr); break;
                        case 3: dispatch_weighted_stencil<3>(stencil_kind, *cur, *nxt, x0, y0, tw, th, K, toroidal, w8, L, scr); break;
                        case 4: dispatch_weighted_stencil<4>(stencil_kind, *cur, *nxt, x0, y0, tw, th, K, toroidal, w8, L, scr); break;
                        case 5: dispatch_weighted_stencil<5>(stencil_kind, *cur, *nxt, x0, y0, tw, th, K, toroidal, w8, L, scr); break;
                        default: dispatch_weighted_stencil<6>(stencil_kind, *cur, *nxt, x0, y0, tw, th, K, toroidal, w8, L, scr); break;
                    }
                }
            });

            std::swap(cur, nxt);
            rem -= uint64_t(K);
            passes++;
        }

        if ((passes & 1ULL) != 0ULL) {
            grid.swap(scratch);
        }
    } else {
        std::vector<uint8_t> zero_row(size_t(grid.stride()) + 64, 0);
        ByteGrid* cur = &grid;
        ByteGrid* nxt = &scratch;
        const uint32_t chunk = std::max<uint32_t>(1, (H + uint32_t(threads * 4) - 1) / uint32_t(threads * 4));
        const uint32_t ntasks = (H + chunk - 1) / chunk;
        for (uint64_t s = 0; s < steps; ++s) {
            pool.parallel_for(ntasks, threads, [&](int, uint32_t idx) {
                uint32_t yb = idx * chunk;
                uint32_t ye = std::min(H, yb + chunk);
                step_rows_fallback(rule, *cur, *nxt, zero_row.data(), boundary, use_s16, yb, ye);
            });
            std::swap(cur, nxt);
        }
        if ((steps & 1ULL) != 0ULL) {
            grid.swap(scratch);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    stats.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    double total_cell_steps = double(W) * double(H) * double(steps);
    stats.gcells_per_sec = (stats.elapsed_sec > 0.0) ? (total_cell_steps / (stats.elapsed_sec * 1e9)) : 0.0;

    static const char* kLutNames[] = {"", "TBL16", "TBL32", "TBL48", "TBL64", "TBL128", "TBL256"};
    std::ostringstream det;
    det << "MultiStateCPU(k=" << rule.num_states << ",T=" << threads;
    if (use_u8_wave) {
        det << ",WaveK" << used_K << "-" << (all_ones ? "OnesH-" : "W8-") << kLutNames[lut_mode];
    } else {
        det << (use_s16 ? ",NEON-S16" : ",Scalar");
    }
    det << ")";
    stats.kernel_detail = det.str();
    return stats;
}

// ============================================================================
// 3. High-Speed Metal GPU Multi-State Engine (Threadgroup-Tiled + K=4 Temporal)
// ============================================================================
namespace {

struct MultiStateParams {
    uint32_t W;
    uint32_t H;
    uint32_t stride;
    uint32_t lut_size;
    uint32_t is_toroidal;
    uint32_t w_mode; // 0=general, 1=outer_tot_moore (outer=1, center=w11), 2=vn (outer=1, center=w11), 3=sym_tb
    int32_t w00, w01, w02;
    int32_t w10, w11, w12;
    int32_t w20, w21, w22;
    uint8_t lut_pad[256];
};

static const char* kMultiStateMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct MultiStateParams {
    uint W;
    uint H;
    uint stride;
    uint lut_size;
    uint is_toroidal;
    uint w_mode;
    int w00, w01, w02;
    int w10, w11, w12;
    int w20, w21, w22;
    uchar lut_pad[256];
};

inline int wrap_mod(int v, int m) {
    while (v < 0) v += m;
    while (v >= m) v -= m;
    return v;
}

inline uint8_t load_cell(device const uint8_t* src, int gx, int gy, constant MultiStateParams& p) {
    if (p.is_toroidal != 0u) {
        int rx = wrap_mod(gx, int(p.W));
        int ry = wrap_mod(gy, int(p.H));
        return src[uint(ry) * p.stride + uint(rx)];
    } else {
        if (gx < 0 || gx >= int(p.W) || gy < 0 || gy >= int(p.H)) return 0;
        return src[uint(gy) * p.stride + uint(gx)];
    }
}

inline uint8_t eval_ms(int nw, int n, int ne, int w, int c, int e, int sw, int s, int se,
                       constant MultiStateParams& p,
                       threadgroup const uint8_t* tg_lut,
                       device const uint8_t* dev_lut) {
    int sum = p.w00 * nw + p.w01 * n + p.w02 * ne +
              p.w10 * w  + p.w11 * c + p.w12 * e  +
              p.w20 * sw + p.w21 * s + p.w22 * se;
    if (sum < 0 || uint(sum) >= p.lut_size) return 0;
    if (p.lut_size <= 256u) {
        return tg_lut[uint(sum)];
    }
    return dev_lut[uint(sum)];
}

inline short4 unpack_s4(uint w) {
    return short4(short(w & 0xFFu), short((w >> 8) & 0xFFu), short((w >> 16) & 0xFFu), short(w >> 24));
}

inline short4 hsum_w3(uint w, uint wL, uint wR, short wl, short wm, short wr) {
    short4 c = unpack_s4(w);
    short4 l = short4(short(wL >> 24), c.x, c.y, c.z);
    short4 r = short4(c.y, c.z, c.w, short(wR & 0xFFu));
    return l * wl + c * wm + r * wr;
}

inline uint pack_lut4_safe(short4 s, threadgroup const uchar* tg_lut, uint lut_size) {
    uchar r0 = (s.x >= 0 && uint(s.x) < lut_size) ? tg_lut[uint(s.x)] : 0;
    uchar r1 = (s.y >= 0 && uint(s.y) < lut_size) ? tg_lut[uint(s.y)] : 0;
    uchar r2 = (s.z >= 0 && uint(s.z) < lut_size) ? tg_lut[uint(s.z)] : 0;
    uchar r3 = (s.w >= 0 && uint(s.w) < lut_size) ? tg_lut[uint(s.w)] : 0;
    return uint(r0) | (uint(r1) << 8) | (uint(r2) << 16) | (uint(r3) << 24);
}

// ============================================================================
// SWAR 4-Cells-Per-Uint Helpers (Zero short4 unpack! Valid when all w >= 0 & max_sum <= 255)
// ============================================================================
inline uint swar_hsum_ones(uint w) {
    uint wL = simd_shuffle_up(w, 1);
    uint wR = simd_shuffle_down(w, 1);
    uint l = (w << 8) | (wL >> 24);
    uint r = (w >> 8) | (wR << 24);
    return l + w + r;
}

inline uint swar_hsum_w3(uint w, uint wL, uint wR, uint wl, uint wm, uint wr) {
    uint l = (w << 8) | (wL >> 24);
    uint r = (w >> 8) | (wR << 24);
    return l * wl + w * wm + r * wr;
}

inline uint pack_lut4_swar(uint s, threadgroup const uchar* tg_lut) {
    return uint(tg_lut[s & 0xFFu]) |
           (uint(tg_lut[(s >> 8) & 0xFFu]) << 8) |
           (uint(tg_lut[(s >> 16) & 0xFFu]) << 16) |
           (uint(tg_lut[s >> 24]) << 24);
}

// ============================================================================
// High-Speed SWAR K=8 Register-Wavefront (16 rows/SG = 128 rows -> 112x112 out!)
//   - Universal for all k <= 28 unit-weight (Toroidal AND Zero at full speed!)
//   - Only 4 KB seam TG memory + 256B TG SRAM LUT -> maximum GPU occupancy!
// ============================================================================
kernel void ms_swar_u4_k8_ones(
    device const uint* src4 [[buffer(0)]],
    device uint* dst4 [[buffer(1)]],
    device const uchar* lut [[buffer(2)]],
    constant MultiStateParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup uint seam_top[2][8][32];
    threadgroup uint seam_bot[2][8][32];
    threadgroup uchar tg_lut[256];
    tg_lut[tid] = p.lut_pad[tid];

    int W4 = int(p.W >> 2);
    int H  = int(p.H);
    uint stride4 = p.stride >> 2;
    int wx_i = int(tgid.x * 28u) - 2 + int(lane);
    int ty0  = int(tgid.y * 112u);
    int gy_base = ty0 - 8 + int(sg * 16u);

    bool interior_tg = (p.is_toroidal != 0u) ||
                       (int(tgid.x * 28u) >= 2 && int(tgid.x * 28u) + 30 <= W4 &&
                        ty0 >= 8 && ty0 + 120 <= H);

    uint r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15;
    uint x_mask = 0xFFFFFFFFu;
    uint y_valid = 0xFFFFu;

    if (p.is_toroidal != 0u) {
        uint mwx = uint(wrap_mod(wx_i, W4));
        #define LD_T(i, rv) rv = src4[uint(wrap_mod(gy_base + i, H)) * stride4 + mwx];
        LD_T(0, r0)  LD_T(1, r1)  LD_T(2, r2)  LD_T(3, r3)
        LD_T(4, r4)  LD_T(5, r5)  LD_T(6, r6)  LD_T(7, r7)
        LD_T(8, r8)  LD_T(9, r9)  LD_T(10, r10) LD_T(11, r11)
        LD_T(12, r12) LD_T(13, r13) LD_T(14, r14) LD_T(15, r15)
        #undef LD_T
    } else if (interior_tg) {
        uint mwx = uint(wx_i);
        device const uint* col = src4 + uint(gy_base) * stride4 + mwx;
        r0 = col[0 * stride4];  r1 = col[1 * stride4];  r2 = col[2 * stride4];  r3 = col[3 * stride4];
        r4 = col[4 * stride4];  r5 = col[5 * stride4];  r6 = col[6 * stride4];  r7 = col[7 * stride4];
        r8 = col[8 * stride4];  r9 = col[9 * stride4];  r10 = col[10 * stride4]; r11 = col[11 * stride4];
        r12 = col[12 * stride4]; r13 = col[13 * stride4]; r14 = col[14 * stride4]; r15 = col[15 * stride4];
    } else {
        bool x_ok = (wx_i >= 0 && wx_i < W4);
        x_mask = x_ok ? 0xFFFFFFFFu : 0u;
        y_valid = 0u;
        #define LD_Z(i, rv) { \
            int gy = gy_base + i; \
            if (gy >= 0 && gy < H) { y_valid |= (1u << i); rv = x_ok ? src4[uint(gy) * stride4 + uint(wx_i)] : 0u; } \
            else { rv = 0u; } \
        }
        LD_Z(0, r0)  LD_Z(1, r1)  LD_Z(2, r2)  LD_Z(3, r3)
        LD_Z(4, r4)  LD_Z(5, r5)  LD_Z(6, r6)  LD_Z(7, r7)
        LD_Z(8, r8)  LD_Z(9, r9)  LD_Z(10, r10) LD_Z(11, r11)
        LD_Z(12, r12) LD_Z(13, r13) LD_Z(14, r14) LD_Z(15, r15)
        #undef LD_Z
    }

    for (uint step = 0u; step < 8u; ++step) {
        uint buf = step & 1u;
        seam_top[buf][sg][lane] = r0;
        seam_bot[buf][sg][lane] = r15;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint top_w = (sg > 0u) ? seam_bot[buf][sg - 1u][lane] : 0u;
        uint bot_w = (sg < 7u) ? seam_top[buf][sg + 1u][lane] : 0u;

        uint hp = swar_hsum_ones(top_w);
        uint hc = swar_hsum_ones(r0);
        uint hn;
        #define MS_SW_O(rc, rn) \
            hn = swar_hsum_ones(rn); \
            rc = pack_lut4_swar(hp + hc + hn, tg_lut); \
            hp = hc; hc = hn;
        MS_SW_O(r0, r1)   MS_SW_O(r1, r2)   MS_SW_O(r2, r3)   MS_SW_O(r3, r4)
        MS_SW_O(r4, r5)   MS_SW_O(r5, r6)   MS_SW_O(r6, r7)   MS_SW_O(r7, r8)
        MS_SW_O(r8, r9)   MS_SW_O(r9, r10)  MS_SW_O(r10, r11) MS_SW_O(r11, r12)
        MS_SW_O(r12, r13) MS_SW_O(r13, r14) MS_SW_O(r14, r15) MS_SW_O(r15, bot_w)
        #undef MS_SW_O

        if (!interior_tg && step < 7u) {
            #define ZM(i, rv) rv &= (x_mask & (0u - ((y_valid >> i) & 1u)));
            ZM(0, r0)  ZM(1, r1)  ZM(2, r2)  ZM(3, r3)
            ZM(4, r4)  ZM(5, r5)  ZM(6, r6)  ZM(7, r7)
            ZM(8, r8)  ZM(9, r9)  ZM(10, r10) ZM(11, r11)
            ZM(12, r12) ZM(13, r13) ZM(14, r14) ZM(15, r15)
            #undef ZM
        }
    }

    if (lane >= 2u && lane <= 29u) {
        uint owx = tgid.x * 28u + (lane - 2u);
        if (owx < uint(W4)) {
            #define MS_STO(idx, rv) { \
                uint ly = sg * 16u + idx; \
                if (ly >= 8u && ly < 120u) { \
                    uint oy = uint(ty0 + int(ly - 8u)); \
                    if (oy < uint(H)) dst4[oy * stride4 + owx] = rv; \
                } \
            }
            MS_STO(0, r0)   MS_STO(1, r1)   MS_STO(2, r2)   MS_STO(3, r3)
            MS_STO(4, r4)   MS_STO(5, r5)   MS_STO(6, r6)   MS_STO(7, r7)
            MS_STO(8, r8)   MS_STO(9, r9)   MS_STO(10, r10) MS_STO(11, r11)
            MS_STO(12, r12) MS_STO(13, r13) MS_STO(14, r14) MS_STO(15, r15)
            #undef MS_STO
        }
    }
}

// ============================================================================
// High-Speed SWAR K=8 Weighted Register-Wavefront (all w >= 0, max_sum <= 255)
//   Specializes OuterTotMoore (w_mode=1), VN (w_mode=2), SymTB (w_mode=3), General (0)
//   with threadgroup-uniform dispatch and zero-overhead interior Zero boundary!
// ============================================================================
kernel void ms_swar_u4_k8_gen(
    device const uint* src4 [[buffer(0)]],
    device uint* dst4 [[buffer(1)]],
    device const uchar* lut [[buffer(2)]],
    constant MultiStateParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup uint seam_top[2][8][32];
    threadgroup uint seam_bot[2][8][32];
    threadgroup uchar tg_lut[256];
    tg_lut[tid] = p.lut_pad[tid];

    int W4 = int(p.W >> 2);
    int H  = int(p.H);
    uint stride4 = p.stride >> 2;
    int wx_i = int(tgid.x * 28u) - 2 + int(lane);
    int ty0  = int(tgid.y * 112u);
    int gy_base = ty0 - 8 + int(sg * 16u);

    bool interior_tg = (p.is_toroidal != 0u) ||
                       (int(tgid.x * 28u) >= 2 && int(tgid.x * 28u) + 30 <= W4 &&
                        ty0 >= 8 && ty0 + 120 <= H);

    uint r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15;
    uint x_mask = 0xFFFFFFFFu;
    uint y_valid = 0xFFFFu;

    if (p.is_toroidal != 0u) {
        uint mwx = uint(wrap_mod(wx_i, W4));
        #define LD_T(i, rv) rv = src4[uint(wrap_mod(gy_base + i, H)) * stride4 + mwx];
        LD_T(0, r0)  LD_T(1, r1)  LD_T(2, r2)  LD_T(3, r3)
        LD_T(4, r4)  LD_T(5, r5)  LD_T(6, r6)  LD_T(7, r7)
        LD_T(8, r8)  LD_T(9, r9)  LD_T(10, r10) LD_T(11, r11)
        LD_T(12, r12) LD_T(13, r13) LD_T(14, r14) LD_T(15, r15)
        #undef LD_T
    } else if (interior_tg) {
        uint mwx = uint(wx_i);
        device const uint* col = src4 + uint(gy_base) * stride4 + mwx;
        r0 = col[0 * stride4];  r1 = col[1 * stride4];  r2 = col[2 * stride4];  r3 = col[3 * stride4];
        r4 = col[4 * stride4];  r5 = col[5 * stride4];  r6 = col[6 * stride4];  r7 = col[7 * stride4];
        r8 = col[8 * stride4];  r9 = col[9 * stride4];  r10 = col[10 * stride4]; r11 = col[11 * stride4];
        r12 = col[12 * stride4]; r13 = col[13 * stride4]; r14 = col[14 * stride4]; r15 = col[15 * stride4];
    } else {
        bool x_ok = (wx_i >= 0 && wx_i < W4);
        x_mask = x_ok ? 0xFFFFFFFFu : 0u;
        y_valid = 0u;
        #define LD_Z(i, rv) { \
            int gy = gy_base + i; \
            if (gy >= 0 && gy < H) { y_valid |= (1u << i); rv = x_ok ? src4[uint(gy) * stride4 + uint(wx_i)] : 0u; } \
            else { rv = 0u; } \
        }
        LD_Z(0, r0)  LD_Z(1, r1)  LD_Z(2, r2)  LD_Z(3, r3)
        LD_Z(4, r4)  LD_Z(5, r5)  LD_Z(6, r6)  LD_Z(7, r7)
        LD_Z(8, r8)  LD_Z(9, r9)  LD_Z(10, r10) LD_Z(11, r11)
        LD_Z(12, r12) LD_Z(13, r13) LD_Z(14, r14) LD_Z(15, r15)
        #undef LD_Z
    }

    uint w00 = uint(p.w00), w01 = uint(p.w01), w02 = uint(p.w02);
    uint w10 = uint(p.w10), w11 = uint(p.w11), w12 = uint(p.w12);
    uint w20 = uint(p.w20), w21 = uint(p.w21), w22 = uint(p.w22);

    for (uint step = 0u; step < 8u; ++step) {
        uint buf = step & 1u;
        seam_top[buf][sg][lane] = r0;
        seam_bot[buf][sg][lane] = r15;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint top_w = (sg > 0u) ? seam_bot[buf][sg - 1u][lane] : 0u;
        uint bot_w = (sg < 7u) ? seam_top[buf][sg + 1u][lane] : 0u;

        if (p.w_mode == 1u) {
            // Outer-totalistic Moore: outer=1, center=w11 (>= 1)
            uint cw_extra = w11 - 1u;
            uint hp = swar_hsum_ones(top_w);
            uint hc = swar_hsum_ones(r0);
            uint hn;
            #define MS_SW_OT(rc, rn) \
                hn = swar_hsum_ones(rn); \
                rc = pack_lut4_swar(hp + hc + hn + rc * cw_extra, tg_lut); \
                hp = hc; hc = hn;
            MS_SW_OT(r0, r1)   MS_SW_OT(r1, r2)   MS_SW_OT(r2, r3)   MS_SW_OT(r3, r4)
            MS_SW_OT(r4, r5)   MS_SW_OT(r5, r6)   MS_SW_OT(r6, r7)   MS_SW_OT(r7, r8)
            MS_SW_OT(r8, r9)   MS_SW_OT(r9, r10)  MS_SW_OT(r10, r11) MS_SW_OT(r11, r12)
            MS_SW_OT(r12, r13) MS_SW_OT(r13, r14) MS_SW_OT(r14, r15) MS_SW_OT(r15, bot_w)
            #undef MS_SW_OT
        } else if (p.w_mode == 2u) {
            // Von Neumann: N+S+W+E + w11*C
            uint pw = top_w, cw = r0, nw;
            #define MS_SW_VN(rc, rn) \
                nw = rn; \
                { uint cL = simd_shuffle_up(cw, 1), cR = simd_shuffle_down(cw, 1); \
                  uint l = (cw << 8) | (cL >> 24); \
                  uint r = (cw >> 8) | (cR << 24); \
                  rc = pack_lut4_swar(pw + nw + l + r + cw * w11, tg_lut); } \
                pw = cw; cw = nw;
            MS_SW_VN(r0, r1)   MS_SW_VN(r1, r2)   MS_SW_VN(r2, r3)   MS_SW_VN(r3, r4)
            MS_SW_VN(r4, r5)   MS_SW_VN(r5, r6)   MS_SW_VN(r6, r7)   MS_SW_VN(r7, r8)
            MS_SW_VN(r8, r9)   MS_SW_VN(r9, r10)  MS_SW_VN(r10, r11) MS_SW_VN(r11, r12)
            MS_SW_VN(r12, r13) MS_SW_VN(r13, r14) MS_SW_VN(r14, r15) MS_SW_VN(r15, bot_w)
            #undef MS_SW_VN
        } else if (p.w_mode == 3u) {
            // Vertically symmetric rows: w0* == w2* -> horizontal sum of top/bot computed ONCE per row!
            uint tL = simd_shuffle_up(top_w, 1), tR = simd_shuffle_down(top_w, 1);
            uint hp = swar_hsum_w3(top_w, tL, tR, w00, w01, w02);
            uint cw = r0, cL = simd_shuffle_up(cw, 1), cR = simd_shuffle_down(cw, 1);
            uint htb_c = swar_hsum_w3(cw, cL, cR, w00, w01, w02);
            uint nw, nL, nR, hn;
            #define MS_SW_SYM(rc, rn) \
                nw = rn; nL = simd_shuffle_up(nw, 1); nR = simd_shuffle_down(nw, 1); \
                hn = swar_hsum_w3(nw, nL, nR, w00, w01, w02); \
                rc = pack_lut4_swar(hp + hn + swar_hsum_w3(cw, cL, cR, w10, w11, w12), tg_lut); \
                hp = htb_c; htb_c = hn; cw = nw; cL = nL; cR = nR;
            MS_SW_SYM(r0, r1)   MS_SW_SYM(r1, r2)   MS_SW_SYM(r2, r3)   MS_SW_SYM(r3, r4)
            MS_SW_SYM(r4, r5)   MS_SW_SYM(r5, r6)   MS_SW_SYM(r6, r7)   MS_SW_SYM(r7, r8)
            MS_SW_SYM(r8, r9)   MS_SW_SYM(r9, r10)  MS_SW_SYM(r10, r11) MS_SW_SYM(r11, r12)
            MS_SW_SYM(r12, r13) MS_SW_SYM(r13, r14) MS_SW_SYM(r14, r15) MS_SW_SYM(r15, bot_w)
            #undef MS_SW_SYM
        } else {
            // General non-negative 3x3 SWAR
            uint pw = top_w, pL = simd_shuffle_up(pw, 1), pR = simd_shuffle_down(pw, 1);
            uint cw = r0,    cL = simd_shuffle_up(cw, 1), cR = simd_shuffle_down(cw, 1);
            uint nw, nL, nR;
            #define MS_SW_GEN(rc, rn) \
                nw = rn; nL = simd_shuffle_up(nw, 1); nR = simd_shuffle_down(nw, 1); \
                rc = pack_lut4_swar(swar_hsum_w3(pw, pL, pR, w00, w01, w02) + \
                                    swar_hsum_w3(cw, cL, cR, w10, w11, w12) + \
                                    swar_hsum_w3(nw, nL, nR, w20, w21, w22), tg_lut); \
                pw = cw; pL = cL; pR = cR; cw = nw; cL = nL; cR = nR;
            MS_SW_GEN(r0, r1)   MS_SW_GEN(r1, r2)   MS_SW_GEN(r2, r3)   MS_SW_GEN(r3, r4)
            MS_SW_GEN(r4, r5)   MS_SW_GEN(r5, r6)   MS_SW_GEN(r6, r7)   MS_SW_GEN(r7, r8)
            MS_SW_GEN(r8, r9)   MS_SW_GEN(r9, r10)  MS_SW_GEN(r10, r11) MS_SW_GEN(r11, r12)
            MS_SW_GEN(r12, r13) MS_SW_GEN(r13, r14) MS_SW_GEN(r14, r15) MS_SW_GEN(r15, bot_w)
            #undef MS_SW_GEN
        }

        if (!interior_tg && step < 7u) {
            #define ZM(i, rv) rv &= (x_mask & (0u - ((y_valid >> i) & 1u)));
            ZM(0, r0)  ZM(1, r1)  ZM(2, r2)  ZM(3, r3)
            ZM(4, r4)  ZM(5, r5)  ZM(6, r6)  ZM(7, r7)
            ZM(8, r8)  ZM(9, r9)  ZM(10, r10) ZM(11, r11)
            ZM(12, r12) ZM(13, r13) ZM(14, r14) ZM(15, r15)
            #undef ZM
        }
    }

    if (lane >= 2u && lane <= 29u) {
        uint owx = tgid.x * 28u + (lane - 2u);
        if (owx < uint(W4)) {
            #define MS_ST(idx, rv) { \
                uint ly = sg * 16u + idx; \
                if (ly >= 8u && ly < 120u) { \
                    uint oy = uint(ty0 + int(ly - 8u)); \
                    if (oy < uint(H)) dst4[oy * stride4 + owx] = rv; \
                } \
            }
            MS_ST(0, r0)   MS_ST(1, r1)   MS_ST(2, r2)   MS_ST(3, r3)
            MS_ST(4, r4)   MS_ST(5, r5)   MS_ST(6, r6)   MS_ST(7, r7)
            MS_ST(8, r8)   MS_ST(9, r9)   MS_ST(10, r10) MS_ST(11, r11)
            MS_ST(12, r12) MS_ST(13, r13) MS_ST(14, r14) MS_ST(15, r15)
            #undef MS_ST
        }
    }
}

// ============================================================================
// Short-safe K=4 Fallback (for negative weights or max_sum > 255 with lut <= 256)
// ============================================================================
kernel void ms_reg_u4_k4_gen(
    device const uint* src4 [[buffer(0)]],
    device uint* dst4 [[buffer(1)]],
    device const uchar* lut [[buffer(2)]],
    constant MultiStateParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup uint seam_top[2][8][32];
    threadgroup uint seam_bot[2][8][32];
    threadgroup uchar tg_lut[256];
    tg_lut[tid] = (tid < p.lut_size) ? lut[tid] : 0;

    int W4 = int(p.W >> 2);
    int H  = int(p.H);
    uint stride4 = p.stride >> 2;
    int wx_i = int(tgid.x * 30u) - 1 + int(lane);
    int ty0  = int(tgid.y * 56u);
    int gy_base = ty0 - 4 + int(sg * 8u);

    uint r0, r1, r2, r3, r4, r5, r6, r7;
    uint x_mask = 0xFFFFFFFFu;
    uint y_valid = 0xFFu;

    if (p.is_toroidal != 0u) {
        uint mwx = uint(wrap_mod(wx_i, W4));
        r0 = src4[uint(wrap_mod(gy_base + 0, H)) * stride4 + mwx];
        r1 = src4[uint(wrap_mod(gy_base + 1, H)) * stride4 + mwx];
        r2 = src4[uint(wrap_mod(gy_base + 2, H)) * stride4 + mwx];
        r3 = src4[uint(wrap_mod(gy_base + 3, H)) * stride4 + mwx];
        r4 = src4[uint(wrap_mod(gy_base + 4, H)) * stride4 + mwx];
        r5 = src4[uint(wrap_mod(gy_base + 5, H)) * stride4 + mwx];
        r6 = src4[uint(wrap_mod(gy_base + 6, H)) * stride4 + mwx];
        r7 = src4[uint(wrap_mod(gy_base + 7, H)) * stride4 + mwx];
    } else {
        bool x_ok = (wx_i >= 0 && wx_i < W4);
        x_mask = x_ok ? 0xFFFFFFFFu : 0u;
        y_valid = 0u;
        #define LD_Z(idx, rv) { \
            int gy = gy_base + idx; \
            if (gy >= 0 && gy < H) { y_valid |= (1u << idx); rv = x_ok ? src4[uint(gy) * stride4 + uint(wx_i)] : 0u; } \
            else { rv = 0u; } \
        }
        LD_Z(0, r0) LD_Z(1, r1) LD_Z(2, r2) LD_Z(3, r3)
        LD_Z(4, r4) LD_Z(5, r5) LD_Z(6, r6) LD_Z(7, r7)
        #undef LD_Z
    }

    short w00 = short(p.w00), w01 = short(p.w01), w02 = short(p.w02);
    short w10 = short(p.w10), w11 = short(p.w11), w12 = short(p.w12);
    short w20 = short(p.w20), w21 = short(p.w21), w22 = short(p.w22);

    for (uint step = 0u; step < 4u; ++step) {
        uint buf = step & 1u;
        seam_top[buf][sg][lane] = r0;
        seam_bot[buf][sg][lane] = r7;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint top_w = (sg > 0u) ? seam_bot[buf][sg - 1u][lane] : 0u;
        uint bot_w = (sg < 7u) ? seam_top[buf][sg + 1u][lane] : 0u;

        uint pw = top_w, pL = simd_shuffle_up(pw, 1), pR = simd_shuffle_down(pw, 1);
        uint cw = r0,    cL = simd_shuffle_up(cw, 1), cR = simd_shuffle_down(cw, 1);
        uint nw, nL, nR;
        #define MS_SR_GEN(rc, rn) \
            nw = rn; nL = simd_shuffle_up(nw, 1); nR = simd_shuffle_down(nw, 1); \
            rc = pack_lut4_safe(hsum_w3(pw, pL, pR, w00, w01, w02) + \
                                hsum_w3(cw, cL, cR, w10, w11, w12) + \
                                hsum_w3(nw, nL, nR, w20, w21, w22), tg_lut, p.lut_size); \
            pw = cw; pL = cL; pR = cR; cw = nw; cL = nL; cR = nR;
        MS_SR_GEN(r0, r1) MS_SR_GEN(r1, r2) MS_SR_GEN(r2, r3) MS_SR_GEN(r3, r4)
        MS_SR_GEN(r4, r5) MS_SR_GEN(r5, r6) MS_SR_GEN(r6, r7) MS_SR_GEN(r7, bot_w)
        #undef MS_SR_GEN

        if (p.is_toroidal == 0u) {
            r0 &= (x_mask & (0u - ((y_valid >> 0u) & 1u)));
            r1 &= (x_mask & (0u - ((y_valid >> 1u) & 1u)));
            r2 &= (x_mask & (0u - ((y_valid >> 2u) & 1u)));
            r3 &= (x_mask & (0u - ((y_valid >> 3u) & 1u)));
            r4 &= (x_mask & (0u - ((y_valid >> 4u) & 1u)));
            r5 &= (x_mask & (0u - ((y_valid >> 5u) & 1u)));
            r6 &= (x_mask & (0u - ((y_valid >> 6u) & 1u)));
            r7 &= (x_mask & (0u - ((y_valid >> 7u) & 1u)));
        }
    }

    if (lane >= 1u && lane <= 30u) {
        uint owx = tgid.x * 30u + (lane - 1u);
        if (owx < uint(W4)) {
            #define MS_ST(idx, rv) { \
                uint ly = sg * 8u + idx; \
                if (ly >= 4u && ly < 60u) { \
                    uint oy = uint(ty0 + int(ly - 4u)); \
                    if (oy < uint(H)) dst4[oy * stride4 + owx] = rv; \
                } \
            }
            MS_ST(0, r0) MS_ST(1, r1) MS_ST(2, r2) MS_ST(3, r3)
            MS_ST(4, r4) MS_ST(5, r5) MS_ST(6, r6) MS_ST(7, r7)
            #undef MS_ST
        }
    }
}

// 1-step threadgroup-tiled kernel (general fallback for ANY W>=1, H>=1, ANY lut_size, ANY weights)
kernel void ms_step_1(
    device const uint8_t* src [[buffer(0)]],
    device uint8_t* dst [[buffer(1)]],
    device const uint8_t* lut [[buffer(2)]],
    constant MultiStateParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint8_t tile[18][34];
    threadgroup uint8_t tg_lut[256];

    if (p.lut_size <= 256u && tid < p.lut_size) {
        tg_lut[tid] = lut[tid];
    }

    uint tx = tid & 31u;
    uint ty = tid >> 5;
    int tx0 = int(tgid.x * 32u);
    int ty0 = int(tgid.y * 16u);

    #pragma unroll
    for (uint dy = 0u; dy < 3u; ++dy) {
        uint ly = ty + dy * 8u;
        if (ly < 18u) {
            int gy = ty0 - 1 + int(ly);
            tile[ly][tx] = load_cell(src, tx0 - 1 + int(tx), gy, p);
            if (tx < 2u) {
                tile[ly][32u + tx] = load_cell(src, tx0 - 1 + 32 + int(tx), gy, p);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int gx = tx0 + int(tx);
    if (gx < int(p.W)) {
        uint sx = tx + 1u;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            uint ly = ty * 2u + r;
            int gy = ty0 + int(ly);
            if (gy < int(p.H)) {
                uint sy = ly + 1u;
                dst[uint(gy) * p.stride + uint(gx)] = eval_ms(
                    tile[sy - 1][sx - 1], tile[sy - 1][sx], tile[sy - 1][sx + 1],
                    tile[sy    ][sx - 1], tile[sy    ][sx], tile[sy    ][sx + 1],
                    tile[sy + 1][sx - 1], tile[sy + 1][sx], tile[sy + 1][sx + 1],
                    p, tg_lut, lut);
            }
        }
    }
}

// General K=4 temporal threadgroup-tiled kernel (for non-multiple-of-4 widths or lut_size > 256)
kernel void ms_step_k4(
    device const uint8_t* src [[buffer(0)]],
    device uint8_t* dst [[buffer(1)]],
    device const uint8_t* lut [[buffer(2)]],
    constant MultiStateParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint8_t buf[2][40][40];
    threadgroup uint8_t tg_lut[256];

    if (p.lut_size <= 256u && tid < p.lut_size) {
        tg_lut[tid] = lut[tid];
    }

    uint tx = tid & 31u;
    uint ty = tid >> 5;
    int tx0 = int(tgid.x * 32u);
    int ty0 = int(tgid.y * 32u);

    #pragma unroll
    for (uint dy = 0u; dy < 5u; ++dy) {
        uint ly = ty + dy * 8u;
        int gy = ty0 - 4 + int(ly);
        buf[0][ly][tx] = load_cell(src, tx0 - 4 + int(tx), gy, p);
        if (tx < 8u) {
            buf[0][ly][32u + tx] = load_cell(src, tx0 - 4 + 32 + int(tx), gy, p);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint step = 0u; step < 3u; ++step) {
        uint cur_b = step & 1u;
        uint nxt_b = cur_b ^ 1u;
        uint margin = step + 1u;
        uint hi = 40u - margin;

        #pragma unroll
        for (uint dy = 0u; dy < 5u; ++dy) {
            uint ly = ty + dy * 8u;
            if (ly >= margin && ly < hi) {
                int gy = ty0 - 4 + int(ly);
                if (tx >= margin && tx < hi) {
                    int gx = tx0 - 4 + int(tx);
                    if (p.is_toroidal == 0u && (gx < 0 || gx >= int(p.W) || gy < 0 || gy >= int(p.H))) {
                        buf[nxt_b][ly][tx] = 0;
                    } else {
                        buf[nxt_b][ly][tx] = eval_ms(
                            buf[cur_b][ly - 1][tx - 1], buf[cur_b][ly - 1][tx], buf[cur_b][ly - 1][tx + 1],
                            buf[cur_b][ly    ][tx - 1], buf[cur_b][ly    ][tx], buf[cur_b][ly    ][tx + 1],
                            buf[cur_b][ly + 1][tx - 1], buf[cur_b][ly + 1][tx], buf[cur_b][ly + 1][tx + 1],
                            p, tg_lut, lut);
                    }
                }
                uint lx2 = 32u + tx;
                if (lx2 < hi) {
                    int gx = tx0 - 4 + int(lx2);
                    if (p.is_toroidal == 0u && (gx < 0 || gx >= int(p.W) || gy < 0 || gy >= int(p.H))) {
                        buf[nxt_b][ly][lx2] = 0;
                    } else {
                        buf[nxt_b][ly][lx2] = eval_ms(
                            buf[cur_b][ly - 1][lx2 - 1], buf[cur_b][ly - 1][lx2], buf[cur_b][ly - 1][lx2 + 1],
                            buf[cur_b][ly    ][lx2 - 1], buf[cur_b][ly    ][lx2], buf[cur_b][ly    ][lx2 + 1],
                            buf[cur_b][ly + 1][lx2 - 1], buf[cur_b][ly + 1][lx2], buf[cur_b][ly + 1][lx2 + 1],
                            p, tg_lut, lut);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int gx = tx0 + int(tx);
    if (gx < int(p.W)) {
        uint lx = tx + 4u;
        #pragma unroll
        for (uint dy = 0u; dy < 4u; ++dy) {
            uint oy = ty + dy * 8u;
            int gy = ty0 + int(oy);
            if (gy < int(p.H)) {
                uint ly = oy + 4u;
                dst[uint(gy) * p.stride + uint(gx)] = eval_ms(
                    buf[1][ly - 1][lx - 1], buf[1][ly - 1][lx], buf[1][ly - 1][lx + 1],
                    buf[1][ly    ][lx - 1], buf[1][ly    ][lx], buf[1][ly    ][lx + 1],
                    buf[1][ly + 1][lx - 1], buf[1][ly + 1][lx], buf[1][ly + 1][lx + 1],
                    p, tg_lut, lut);
            }
        }
    }
}

// ============================================================================
// 2-Bit-Planar Pack / Unpack Kernels (for k <= 4 Bit-Sliced GPU Engine!)
//   100% coalesced 128-byte-per-SG loads/stores + 3-shuffle SIMD bit packing!
// ============================================================================
struct Bs2PackParams {
    uint W;
    uint H;
    uint byte_stride;
    uint words_x;
    uint stride_u32;
    uint plane_words;
    uint last_mask;
};

kernel void ms_pack_2bit(
    device const uchar* src [[buffer(0)]],
    device uint* dst_planar [[buffer(1)]],
    constant Bs2PackParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint gy = tgid.y * 8u + sg;
    if (gy >= p.H) return;

    uint gx = tgid.x * 128u + lane * 4u;
    uint v = 0u;
    device const uchar* srow = src + gy * p.byte_stride;
    if (gx + 4u <= p.W) {
        v = reinterpret_cast<device const uint*>(srow)[gx >> 2];
    } else if (gx < p.W) {
        uint b0 = srow[gx];
        uint b1 = (gx + 1u < p.W) ? uint(srow[gx + 1u]) : 0u;
        uint b2 = (gx + 2u < p.W) ? uint(srow[gx + 2u]) : 0u;
        v = b0 | (b1 << 8) | (b2 << 16);
    }

    uint lo4 = (v & 0x01u) | ((v >> 7) & 0x02u) | ((v >> 14) & 0x04u) | ((v >> 21) & 0x08u);
    uint hi4 = ((v >> 1) & 0x01u) | ((v >> 8) & 0x02u) | ((v >> 15) & 0x04u) | ((v >> 22) & 0x08u);

    uint lo8  = lo4  | (simd_shuffle_down(lo4,  1) << 4);
    uint lo16 = lo8  | (simd_shuffle_down(lo8,  2) << 8);
    uint lo32 = lo16 | (simd_shuffle_down(lo16, 4) << 16);

    uint hi8  = hi4  | (simd_shuffle_down(hi4,  1) << 4);
    uint hi16 = hi8  | (simd_shuffle_down(hi8,  2) << 8);
    uint hi32 = hi16 | (simd_shuffle_down(hi16, 4) << 16);

    if ((lane & 7u) == 0u) {
        uint wx = tgid.x * 4u + (lane >> 3);
        if (wx < p.words_x) {
            uint mask = (wx + 1u == p.words_x) ? p.last_mask : 0xFFFFFFFFu;
            dst_planar[gy * p.stride_u32 + wx] = lo32 & mask;
            dst_planar[p.plane_words + gy * p.stride_u32 + wx] = hi32 & mask;
        }
    }
}

kernel void ms_unpack_2bit(
    device const uint* src_planar [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant Bs2PackParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint gy = tgid.y * 8u + sg;
    if (gy >= p.H) return;

    uint wx = tgid.x * 4u + (lane >> 3);
    uint lo32 = (wx < p.words_x) ? src_planar[gy * p.stride_u32 + wx] : 0u;
    uint hi32 = (wx < p.words_x) ? src_planar[p.plane_words + gy * p.stride_u32 + wx] : 0u;

    uint sh = (lane & 7u) * 4u;
    uint lo4 = (lo32 >> sh) & 0xFu;
    uint hi4 = (hi32 >> sh) & 0xFu;

    uint b0 = ((lo4     ) & 1u) | (((hi4     ) & 1u) << 1);
    uint b1 = ((lo4 >> 1) & 1u) | (((hi4 >> 1) & 1u) << 1);
    uint b2 = ((lo4 >> 2) & 1u) | (((hi4 >> 2) & 1u) << 1);
    uint b3 = ((lo4 >> 3) & 1u) | (((hi4 >> 3) & 1u) << 1);
    uint packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

    uint gx = tgid.x * 128u + lane * 4u;
    device uchar* drow = dst + gy * p.byte_stride;
    if (gx + 4u <= p.W) {
        reinterpret_cast<device uint*>(drow)[gx >> 2] = packed;
    } else if (gx < p.W) {
        drow[gx] = uchar(b0);
        if (gx + 1u < p.W) drow[gx + 1u] = uchar(b1);
        if (gx + 2u < p.W) drow[gx + 2u] = uchar(b2);
    }
}
inline uint scatter4_to_u32(uint lo4, uint hi4) {
    return ((lo4 * 0x00204081u) & 0x01010101u) | (((hi4 * 0x00204081u) & 0x01010101u) << 1);
}

// Fast 128-bit uint4 4-row-unrolled Pack/Unpack (for (W & 15) == 0 && (byte_stride & 15) == 0!)
kernel void ms_pack_2bit_u4(
    device const uint4* src16 [[buffer(0)]],
    device uint* dst_planar [[buffer(1)]],
    constant Bs2PackParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint gy0 = tgid.y * 32u + sg * 4u;
    uint stride16 = p.byte_stride >> 4;
    uint w16 = p.W >> 4;
    uint bx16 = tgid.x * 32u + lane;
    bool in_x = (bx16 < w16);
    uint wx = tgid.x * 16u + (lane >> 1);
    bool do_wr = ((lane & 1u) == 0u) && (wx < p.words_x);
    uint mask = (wx + 1u == p.words_x) ? p.last_mask : 0xFFFFFFFFu;

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        uint gy = gy0 + r;
        if (gy >= p.H) break;
        uint4 v = in_x ? src16[gy * stride16 + bx16] : uint4(0u);
        uint l0 = ((v.x & 0x01010101u) * 0x01020408u) >> 24;
        uint l1 = ((v.y & 0x01010101u) * 0x01020408u) >> 24;
        uint l2 = ((v.z & 0x01010101u) * 0x01020408u) >> 24;
        uint l3 = ((v.w & 0x01010101u) * 0x01020408u) >> 24;
        uint lo16 = l0 | (l1 << 4) | (l2 << 8) | (l3 << 12);
        uint h0 = (((v.x >> 1) & 0x01010101u) * 0x01020408u) >> 24;
        uint h1 = (((v.y >> 1) & 0x01010101u) * 0x01020408u) >> 24;
        uint h2 = (((v.z >> 1) & 0x01010101u) * 0x01020408u) >> 24;
        uint h3 = (((v.w >> 1) & 0x01010101u) * 0x01020408u) >> 24;
        uint hi16 = h0 | (h1 << 4) | (h2 << 8) | (h3 << 12);

        uint lo32 = lo16 | (simd_shuffle_down(lo16, 1) << 16);
        uint hi32 = hi16 | (simd_shuffle_down(hi16, 1) << 16);
        if (do_wr) {
            uint off = gy * p.stride_u32 + wx;
            dst_planar[off] = lo32 & mask;
            dst_planar[p.plane_words + off] = hi32 & mask;
        }
    }
}

kernel void ms_unpack_2bit_u4(
    device const uint* src_planar [[buffer(0)]],
    device uint4* dst16 [[buffer(1)]],
    constant Bs2PackParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint gy0 = tgid.y * 32u + sg * 4u;
    uint stride16 = p.byte_stride >> 4;
    uint w16 = p.W >> 4;
    uint bx16 = tgid.x * 32u + lane;
    if (bx16 >= w16) return;
    uint wx = tgid.x * 16u + (lane >> 1);
    uint sh = (lane & 1u) * 16u;

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        uint gy = gy0 + r;
        if (gy >= p.H) break;
        uint off = gy * p.stride_u32 + wx;
        uint lo16 = (src_planar[off] >> sh) & 0xFFFFu;
        uint hi16 = (src_planar[p.plane_words + off] >> sh) & 0xFFFFu;
        dst16[gy * stride16 + bx16] = uint4(
            scatter4_to_u32(lo16 & 0xFu,         hi16 & 0xFu),
            scatter4_to_u32((lo16 >> 4) & 0xFu,  (hi16 >> 4) & 0xFu),
            scatter4_to_u32((lo16 >> 8) & 0xFu,  (hi16 >> 8) & 0xFu),
            scatter4_to_u32((lo16 >> 12) & 0xFu, (hi16 >> 12) & 0xFu));
    }
}
)MSL";

// ============================================================================
// 4. Runtime-JIT 2-Bit-Sliced Bit-Parallel GPU Shader Synthesizer (k <= 4!)
//    - Compile-time Wallace bit-heap compressor + Shannon bitselect LUT emitter
//    - 224x224 output tile, K=1..16 steps per dispatch, 4 MB Private planar buffers!
// ============================================================================
struct Bs2PackParamsHost {
    uint32_t W;
    uint32_t H;
    uint32_t byte_stride;
    uint32_t words_x;
    uint32_t stride_u32;
    uint32_t plane_words;
    uint32_t last_mask;
};

struct Bs2StepParamsHost {
    uint32_t W;
    uint32_t H;
    uint32_t words_x;
    uint32_t stride_u32;
    uint32_t plane_words;
    uint32_t last_mask;
    uint32_t K;
    uint32_t aligned32;
    uint32_t byte_stride16;
    uint32_t W16;
};

struct Bs2PipelineSet {
    id<MTLComputePipelineState> k16    = nil; // constexpr K = 16 planar -> planar (2KB TG SRAM)
    id<MTLComputePipelineState> k16_bp = nil; // constexpr K = 16 uint4 bytes -> planar (2KB TG SRAM)
    id<MTLComputePipelineState> k16_pb = nil; // constexpr K = 16 planar -> uint4 bytes (2KB TG SRAM)
    id<MTLComputePipelineState> k16_bb = nil; // constexpr K = 16 uint4 bytes -> uint4 bytes (live mode)
    id<MTLComputePipelineState> kvar   = nil; // runtime K in 1..15 remainder
};

struct Bs2PipelineKey {
    uint64_t rule_hash;
    uint8_t is_toroidal;
    uint8_t k3_mode;
    bool operator==(const Bs2PipelineKey& o) const {
        return rule_hash == o.rule_hash && is_toroidal == o.is_toroidal && k3_mode == o.k3_mode;
    }
};

struct Bs2PipelineKeyHash {
    size_t operator()(const Bs2PipelineKey& k) const {
        uint64_t h = k.rule_hash ^ ((uint64_t(k.is_toroidal) << 8) | uint64_t(k.k3_mode)) * 0x9e3779b97f4a7c15ULL;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        return static_cast<size_t>(h);
    }
};

struct ShannonMemoKey {
    uint64_t vc;
    uint64_t care;
    int n;
    bool operator==(const ShannonMemoKey& o) const { return vc == o.vc && care == o.care && n == o.n; }
};

struct ShannonMemoHash {
    size_t operator()(const ShannonMemoKey& k) const {
        uint64_t h = k.vc ^ (k.care * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(k.n) * 0xbf58476d1ce4e5b9ULL);
        h ^= h >> 30; h *= 0x94d049bb133111ebULL; h ^= h >> 31;
        return static_cast<size_t>(h);
    }
};

static constexpr uint64_t kShannonVarMask[6] = {
    0xAAAAAAAAAAAAAAAAULL,
    0xCCCCCCCCCCCCCCCCULL,
    0xF0F0F0F0F0F0F0F0ULL,
    0xFF00FF00FF00FF00ULL,
    0xFFFF0000FFFF0000ULL,
    0xFFFFFFFF00000000ULL
};

static std::string emit_shannon_msl(
    uint64_t val, uint64_t care, int B, uint32_t avail,
    const std::vector<std::string>& vars,
    std::ostringstream& body, int& tmp_id,
    std::unordered_map<ShannonMemoKey, std::string, ShannonMemoHash>& memo,
    std::unordered_map<CpuShannonKey, std::pair<int, int>, CpuShannonHash>& dp)
{
    uint64_t vc = val & care;
    if (vc == 0ULL) return "0u";
    if ((~val & care) == 0ULL) return "0xFFFFFFFFu";

    for (int i = 0; i < B; ++i) {
        if (!(avail & (1u << i))) continue;
        if (((val ^ kShannonVarMask[i]) & care) == 0ULL) return vars[i];
        if (((val ^ ~kShannonVarMask[i]) & care) == 0ULL) return "(~" + vars[i] + ")";
    }

    ShannonMemoKey mk{vc, care ^ (uint64_t(avail) << 56), B};
    auto it = memo.find(mk);
    if (it != memo.end()) return it->second;

    // 1-op 2-variable exact matches
    for (int i = 0; i < B; ++i) {
        if (!(avail & (1u << i))) continue;
        uint64_t mi = kShannonVarMask[i];
        for (int j = i + 1; j < B; ++j) {
            if (!(avail & (1u << j))) continue;
            uint64_t mj = kShannonVarMask[j];
            const char* op = nullptr;
            bool neg_i = false, neg_j = false;
            if      (((val ^ ( mi &  mj)) & care) == 0ULL) { op = " & "; }
            else if (((val ^ ( mi |  mj)) & care) == 0ULL) { op = " | "; }
            else if (((val ^ ( mi ^  mj)) & care) == 0ULL) { op = " ^ "; }
            else if (((val ^ ( mi & ~mj)) & care) == 0ULL) { op = " & "; neg_j = true; }
            else if (((val ^ (~mi &  mj)) & care) == 0ULL) { op = " & "; neg_i = true; }
            else if (((val ^ ( mi | ~mj)) & care) == 0ULL) { op = " | "; neg_j = true; }
            else if (((val ^ (~mi |  mj)) & care) == 0ULL) { op = " | "; neg_i = true; }
            if (op) {
                std::string a = neg_i ? ("(~" + vars[i] + ")") : vars[i];
                std::string b = neg_j ? ("(~" + vars[j] + ")") : vars[j];
                std::string res = "l" + std::to_string(tmp_id++);
                body << "    uint " << res << " = " << a << op << b << ";\n";
                memo.emplace(mk, res);
                return res;
            }
        }
    }

    auto [best_cost, pick] = shannon_dp_best(val, care, B, avail, dp);
    (void)best_cost;
    if (pick < 0) {
        for (int i = 0; i < B; ++i) {
            if (!(avail & (1u << i))) continue;
            uint64_t mi = kShannonVarMask[i];
            for (int j = i + 1; j < B; ++j) {
                if (!(avail & (1u << j))) continue;
                uint64_t mj = kShannonVarMask[j];
                const char* op = nullptr;
                if      (((val ^ ~(mi ^  mj)) & care) == 0ULL) { op = " ^ "; }
                else if (((val ^ (~mi & ~mj)) & care) == 0ULL) { op = " | "; }
                else if (((val ^ (~mi | ~mj)) & care) == 0ULL) { op = " & "; }
                if (op) {
                    std::string res = "l" + std::to_string(tmp_id++);
                    body << "    uint " << res << " = ~(" << vars[i] << op << vars[j] << ");\n";
                    memo.emplace(mk, res);
                    return res;
                }
            }
        }
        return "0u";
    }

    uint64_t mp = kShannonVarMask[pick];
    uint64_t c0 = care & ~mp, c1 = care & mp;
    uint64_t sh = 1ULL << pick;
    uint32_t next_av = avail & ~(1u << pick);
    if (!c0 || !c1 || (((val ^ (val >> sh)) & (c0 & (c1 >> sh))) == 0ULL)) {
        uint64_t mc = c0 | (c1 >> sh);
        uint64_t mv = (val & c0) | ((val & c1) >> sh);
        std::string er = emit_shannon_msl(mv, mc, B, next_av, vars, body, tmp_id, memo, dp);
        memo.emplace(mk, er);
        return er;
    }

    std::string e0 = emit_shannon_msl(val, c0, B, next_av, vars, body, tmp_id, memo, dp);
    std::string e1 = emit_shannon_msl(val, c1, B, next_av, vars, body, tmp_id, memo, dp);
    if (e0 == e1) {
        memo.emplace(mk, e0);
        return e0;
    }

    std::string vname = vars[pick];
    std::string res = "l" + std::to_string(tmp_id++);
    if (e0 == "0u" && e1 == "0xFFFFFFFFu") {
        return vname;
    } else if (e0 == "0xFFFFFFFFu" && e1 == "0u") {
        return "(~" + vname + ")";
    } else if (e0 == "0u") {
        body << "    uint " << res << " = " << e1 << " & " << vname << ";\n";
    } else if (e1 == "0u") {
        body << "    uint " << res << " = " << e0 << " & (~" << vname << ");\n";
    } else if (e0 == "0xFFFFFFFFu") {
        body << "    uint " << res << " = " << e1 << " | (~" << vname << ");\n";
    } else if (e1 == "0xFFFFFFFFu") {
        body << "    uint " << res << " = " << e0 << " | " << vname << ";\n";
    } else if (e0 == ("(~" + e1 + ")") || e1 == ("(~" + e0 + ")")) {
        body << "    uint " << res << " = " << e0 << " ^ " << vname << ";\n";
    } else {
        body << "    uint " << res << " = bsel(" << e0 << ", " << e1 << ", " << vname << ");\n";
    }
    memo.emplace(mk, res);
    return res;
}

static std::string generate_bs2_tg_wave_msl(const Rule& rule, bool is_toroidal, bool k3_mode) {
    bool all_ones = true;
    int sum_w = 0;
    for (int dy = 0; dy < 3; ++dy) {
        for (int dx = 0; dx < 3; ++dx) {
            int w = rule.weights[dy][dx];
            if (w != 1) all_ones = false;
            sum_w += w;
        }
    }
    int max_cell = k3_mode ? 2 : 3;
    int max_sum = sum_w * max_cell;
    int B = (max_sum <= 31) ? 5 : 6;

    // Build truth tables for next_lo and next_hi over sums [0..max_sum]
    uint64_t tt_lo = 0ULL, tt_hi = 0ULL, care = 0ULL;
    for (int s = 0; s <= max_sum && s < 64; ++s) {
        care |= (1ULL << s);
        uint8_t out = (s < int(rule.multistate_lut.size())) ? rule.multistate_lut[s] : 0;
        if (out & 1u) tt_lo |= (1ULL << s);
        if (out & 2u) tt_hi |= (1ULL << s);
    }

    const bool is_ot_c2 = !all_ones &&
        rule.weights[0][0] == 1 && rule.weights[0][1] == 1 && rule.weights[0][2] == 1 &&
        rule.weights[1][0] == 1 && rule.weights[1][1] == 2 && rule.weights[1][2] == 1 &&
        rule.weights[2][0] == 1 && rule.weights[2][1] == 1 && rule.weights[2][2] == 1;
    const bool is_vn = (rule.weights[0][0] == 0 && rule.weights[0][2] == 0 &&
                        rule.weights[2][0] == 0 && rule.weights[2][2] == 0);

    std::ostringstream os;
    os << "#include <metal_stdlib>\n"
       << "using namespace metal;\n\n"
       << "struct Bs2Params {\n"
       << "    uint W;\n"
       << "    uint H;\n"
       << "    uint words_x;\n"
       << "    uint stride_u32;\n"
       << "    uint plane_words;\n"
       << "    uint last_mask;\n"
       << "    uint K;\n"
       << "    uint aligned32;\n"
       << "    uint byte_stride16;\n"
       << "    uint W16;\n"
       << "};\n\n"
       << "inline uint bsel(uint a, uint b, uint c) { return (a & ~c) | (b & c); }\n\n"
       << "inline uint scatter4_to_u32(uint lo4, uint hi4) {\n"
       << "    return ((lo4 * 0x00204081u) & 0x01010101u) | (((hi4 * 0x00204081u) & 0x01010101u) << 1);\n"
       << "}\n\n"
       << "inline uint2 pack_u4_to_16(uint4 v) {\n"
       << "    uint l0 = ((v.x & 0x01010101u) * 0x01020408u) >> 24;\n"
       << "    uint l1 = ((v.y & 0x01010101u) * 0x01020408u) >> 24;\n"
       << "    uint l2 = ((v.z & 0x01010101u) * 0x01020408u) >> 24;\n"
       << "    uint l3 = ((v.w & 0x01010101u) * 0x01020408u) >> 24;\n"
       << "    uint h0 = (((v.x >> 1) & 0x01010101u) * 0x01020408u) >> 24;\n"
       << "    uint h1 = (((v.y >> 1) & 0x01010101u) * 0x01020408u) >> 24;\n"
       << "    uint h2 = (((v.z >> 1) & 0x01010101u) * 0x01020408u) >> 24;\n"
       << "    uint h3 = (((v.w >> 1) & 0x01010101u) * 0x01020408u) >> 24;\n"
       << "    return uint2(l0 | (l1 << 4) | (l2 << 8) | (l3 << 12),\n"
       << "                 h0 | (h1 << 4) | (h2 << 8) | (h3 << 12));\n"
       << "}\n\n"
       << "inline int wrap_mod(int v, int m) {\n"
       << "    v %= m;\n"
       << "    return (v < 0) ? (v + m) : v;\n"
       << "}\n\n"
       << "inline uint load_bits32_toroidal(device const uint* row, int bit0, int W) {\n"
       << "    int b = wrap_mod(bit0, W);\n"
       << "    uint w0 = uint(b) >> 5, sh = uint(b) & 31u;\n"
       << "    uint v = row[w0] >> sh;\n"
       << "    if (sh != 0u && int((w0 + 1u) << 5) < W) v |= row[w0 + 1u] << (32u - sh);\n"
       << "    int rem = W - b;\n"
       << "    if (rem < 32) {\n"
       << "        uint mask = (1u << uint(rem)) - 1u;\n"
       << "        v = (v & mask) | (row[0] << uint(rem));\n"
       << "    }\n"
       << "    return v;\n"
       << "}\n\n"
       << "inline uint compute_x_mask(int bit0, int W) {\n"
       << "    if (bit0 >= W || bit0 + 32 <= 0) return 0u;\n"
       << "    uint lo_clip = (bit0 < 0) ? uint(-bit0) : 0u;\n"
       << "    uint hi_clip = (bit0 + 32 > W) ? uint(bit0 + 32 - W) : 0u;\n"
       << "    return (0xFFFFFFFFu << lo_clip) & (0xFFFFFFFFu >> hi_clip);\n"
       << "}\n\n";

    // Emit eval_lut(s0..s_{B-1}) -> uint2(next_lo, next_hi)
    {
        std::vector<std::string> svars;
        for (int b = 0; b < B; ++b) svars.push_back("s" + std::to_string(b));
        std::ostringstream lbody;
        int tid = 0;
        std::unordered_map<ShannonMemoKey, std::string, ShannonMemoHash> memo;
        std::unordered_map<CpuShannonKey, std::pair<int, int>, CpuShannonHash> dp_lo, dp_hi;
        const uint32_t init_avail = (1u << B) - 1u;
        std::string elo = emit_shannon_msl(tt_lo, care, B, init_avail, svars, lbody, tid, memo, dp_lo);
        std::string ehi = emit_shannon_msl(tt_hi, care, B, init_avail, svars, lbody, tid, memo, dp_hi);
        os << "inline uint2 eval_lut(";
        for (int b = 0; b < B; ++b) {
            if (b > 0) os << ", ";
            os << "uint s" << b;
        }
        os << ") {\n" << lbody.str()
           << "    return uint2(" << elo << ", " << ehi << ");\n}\n\n";
    }

    if (all_ones || is_ot_c2) {
        if (k3_mode) {
            os << "inline uint3 hsum_k3(uint lo, uint hi, uint lw, uint le, uint hw, uint he) {\n"
               << "    uint lL = (lo << 1) | lw, lR = (lo >> 1) | (le << 31);\n"
               << "    uint lx = lL ^ lR;\n"
               << "    uint h0l = lx ^ lo, h1l = (lL & lR) | (lx & lo);\n"
               << "    uint hL = (hi << 1) | hw, hR = (hi >> 1) | (he << 31);\n"
               << "    uint hx = hL ^ hR;\n"
               << "    uint h0h = hx ^ hi, h1h = (hL & hR) | (hx & hi);\n"
               << "    return uint3(h0l, h1l ^ h0h, h1h | (h1l & h0h));\n"
               << "}\n\n";
            if (all_ones) {
                os << "inline uint2 vsum_k3(uint3 p, uint3 c, uint3 n) {\n"
                   << "    uint x0 = p.x ^ n.x; uint s0 = x0 ^ c.x; uint c1 = (p.x & n.x) | (x0 & c.x);\n"
                   << "    uint x1 = p.y ^ n.y; uint u1 = x1 ^ c.y; uint c2a = (p.y & n.y) | (x1 & c.y);\n"
                   << "    uint s1 = u1 ^ c1;   uint c2b = u1 & c1;\n"
                   << "    uint x2 = p.z ^ n.z; uint u2 = x2 ^ c.z; uint c3a = (p.z & n.z) | (x2 & c.z);\n"
                   << "    uint y2 = c2a ^ c2b; uint s2 = u2 ^ y2;  uint c3b = (c2a & c2b) | (y2 & u2);\n"
                   << "    uint s3 = c3a ^ c3b; uint s4 = c3a & c3b;\n"
                   << "    return eval_lut(s0, s1, s2, s3, s4);\n"
                   << "}\n\n";
            } else {
                os << "inline uint2 vsum_k3_c2(uint3 p, uint3 c, uint3 n, uint clo, uint chi) {\n"
                   << "    uint x0 = p.x ^ n.x; uint u0 = x0 ^ c.x; uint c1a = (p.x & n.x) | (x0 & c.x);\n"
                   << "    uint s0 = u0 ^ clo;  uint c1b = u0 & clo;\n"
                   << "    uint x1 = p.y ^ n.y; uint u1 = x1 ^ c.y; uint c2a = (p.y & n.y) | (x1 & c.y);\n"
                   << "    uint m1 = c1b | chi; uint v1 = c1a ^ m1; uint c2b = c1a & m1;\n"
                   << "    uint s1 = u1 ^ v1;   uint c2c = u1 & v1;\n"
                   << "    uint x2 = p.z ^ n.z; uint u2 = x2 ^ c.z; uint c3a = (p.z & n.z) | (x2 & c.z);\n"
                   << "    uint y2 = c2a ^ c2b; uint v2 = y2 ^ c2c; uint c3b = (c2a & c2b) | (y2 & c2c);\n"
                   << "    uint s2 = u2 ^ v2;   uint c3c = u2 & v2;\n"
                   << "    uint x3 = c3a ^ c3b; uint s3 = x3 ^ c3c; uint s4 = (c3a & c3b) | (x3 & c3c);\n"
                   << "    return eval_lut(s0, s1, s2, s3, s4);\n"
                   << "}\n\n";
            }
        } else {
            os << "inline uint4 hsum_k4(uint lo, uint hi, uint lw, uint le, uint hw, uint he) {\n"
               << "    uint lL = (lo << 1) | lw, lR = (lo >> 1) | (le << 31);\n"
               << "    uint lx = lL ^ lR;\n"
               << "    uint h0l = lx ^ lo, h1l = (lL & lR) | (lx & lo);\n"
               << "    uint hL = (hi << 1) | hw, hR = (hi >> 1) | (he << 31);\n"
               << "    uint hx = hL ^ hR;\n"
               << "    uint h0h = hx ^ hi, h1h = (hL & hR) | (hx & hi);\n"
               << "    uint rc = h1l & h0h;\n"
               << "    return uint4(h0l, h1l ^ h0h, h1h ^ rc, h1h & rc);\n"
               << "}\n\n";
            if (all_ones) {
                os << "inline uint2 vsum_k4(uint4 p, uint4 c, uint4 n) {\n"
                   << "    uint x0 = p.x ^ n.x; uint s0 = x0 ^ c.x; uint c1 = (p.x & n.x) | (x0 & c.x);\n"
                   << "    uint x1 = p.y ^ n.y; uint u1 = x1 ^ c.y; uint c2a = (p.y & n.y) | (x1 & c.y);\n"
                   << "    uint s1 = u1 ^ c1;   uint c2b = u1 & c1;\n"
                   << "    uint x2 = p.z ^ n.z; uint u2 = x2 ^ c.z; uint c3a = (p.z & n.z) | (x2 & c.z);\n"
                   << "    uint y2 = c2a ^ c2b; uint s2 = u2 ^ y2;  uint c3b = (c2a & c2b) | (y2 & u2);\n"
                   << "    uint x3 = p.w ^ n.w; uint u3 = x3 ^ c.w; uint c4a = (p.w & n.w) | (x3 & c.w);\n"
                   << "    uint y3 = c3a ^ c3b; uint s3 = u3 ^ y3;  uint c4b = (c3a & c3b) | (y3 & u3);\n"
                   << "    uint s4 = c4a | c4b;\n"
                   << "    return eval_lut(s0, s1, s2, s3, s4);\n"
                   << "}\n\n";
            } else {
                os << "inline uint2 vsum_k4_c2(uint4 p, uint4 c, uint4 n, uint clo, uint chi) {\n"
                   << "    uint x0 = p.x ^ n.x; uint u0 = x0 ^ c.x; uint c1a = (p.x & n.x) | (x0 & c.x);\n"
                   << "    uint s0 = u0 ^ clo;  uint c1b = u0 & clo;\n"
                   << "    uint x1 = p.y ^ n.y; uint u1 = x1 ^ c.y; uint c2a = (p.y & n.y) | (x1 & c.y);\n"
                   << "    uint y1 = c1a ^ c1b; uint v1 = y1 ^ chi; uint c2b = (c1a & c1b) | (y1 & chi);\n"
                   << "    uint s1 = u1 ^ v1;   uint c2c = u1 & v1;\n"
                   << "    uint x2 = p.z ^ n.z; uint u2 = x2 ^ c.z; uint c3a = (p.z & n.z) | (x2 & c.z);\n"
                   << "    uint y2 = c2a ^ c2b; uint v2 = y2 ^ c2c; uint c3b = (c2a & c2b) | (y2 & c2c);\n"
                   << "    uint s2 = u2 ^ v2;   uint c3c = u2 & v2;\n"
                   << "    uint x3 = p.w ^ n.w; uint u3 = x3 ^ c.w; uint c4a = (p.w & n.w) | (x3 & c.w);\n"
                   << "    uint y3 = c3a ^ c3b; uint v3 = y3 ^ c3c; uint c4b = (c3a & c3b) | (y3 & c3c);\n"
                   << "    uint s3 = u3 ^ v3;   uint c4c = u3 & v3;\n"
                   << "    uint s4 = c4a | c4b | c4c;\n"
                   << "    return eval_lut(s0, s1, s2, s3, s4);\n"
                   << "}\n\n";
            }
        }
    } else {
        // Compile-time Wallace bit-heap compressor for ANY non-negative 3x3 weights (max_sum <= 63)!
        if (is_vn) {
            os << "inline uint2 step_wallace(uint n_l, uint n_h, uint w_l, uint w_h, uint c_l, uint c_h, uint e_l, uint e_h, uint s_l, uint s_h) {\n";
        } else {
            os << "inline uint2 step_wallace(\n"
               << "    uint nw_l, uint nw_h, uint n_l, uint n_h, uint ne_l, uint ne_h,\n"
               << "    uint w_l,  uint w_h,  uint c_l, uint c_h, uint e_l,  uint e_h,\n"
               << "    uint sw_l, uint sw_h, uint s_l, uint s_h, uint se_l, uint se_h) {\n";
        }
        static const char* kLoNames[3][3] = {{"nw_l","n_l","ne_l"},{"w_l","c_l","e_l"},{"sw_l","s_l","se_l"}};
        static const char* kHiNames[3][3] = {{"nw_h","n_h","ne_h"},{"w_h","c_h","e_h"},{"sw_h","s_h","se_h"}};
        std::vector<std::string> cols[8];
        for (int dy = 0; dy < 3; ++dy) {
            for (int dx = 0; dx < 3; ++dx) {
                int w = rule.weights[dy][dx];
                if (w <= 0) continue;
                for (int b = 0; b < B; ++b) {
                    if ((w >> b) & 1) {
                        cols[b].push_back(kLoNames[dy][dx]);
                        if (b + 1 < B) cols[b + 1].push_back(kHiNames[dy][dx]);
                    }
                }
            }
        }
        int tid = 0;
        while (true) {
            int pick_fa = -1, pick_ha = -1;
            for (int b = 0; b < B; ++b) {
                if (cols[b].size() >= 3) { pick_fa = b; break; }
            }
            if (pick_fa >= 0) {
                int b = pick_fa;
                std::string a = cols[b][0], c = cols[b][1], d = cols[b][2];
                cols[b].erase(cols[b].begin(), cols[b].begin() + 3);
                std::string x = "t" + std::to_string(tid++);
                std::string s = "t" + std::to_string(tid++);
                os << "    uint " << x << " = " << a << " ^ " << c << "; uint " << s << " = " << x << " ^ " << d << ";\n";
                cols[b].push_back(s);
                if (b + 1 < B) {
                    std::string ca = "t" + std::to_string(tid++);
                    os << "    uint " << ca << " = (" << a << " & " << c << ") | (" << x << " & " << d << ");\n";
                    cols[b + 1].push_back(ca);
                }
                continue;
            }
            for (int b = 0; b < B; ++b) {
                if (cols[b].size() == 2) { pick_ha = b; break; }
            }
            if (pick_ha >= 0) {
                int b = pick_ha;
                std::string a = cols[b][0], c = cols[b][1];
                cols[b].erase(cols[b].begin(), cols[b].begin() + 2);
                std::string s = "t" + std::to_string(tid++);
                os << "    uint " << s << " = " << a << " ^ " << c << ";\n";
                cols[b].push_back(s);
                if (b + 1 < B) {
                    std::string ca = "t" + std::to_string(tid++);
                    os << "    uint " << ca << " = " << a << " & " << c << ";\n";
                    cols[b + 1].push_back(ca);
                }
                continue;
            }
            break;
        }
        os << "    return eval_lut(";
        for (int b = 0; b < B; ++b) {
            if (b > 0) os << ", ";
            os << (cols[b].empty() ? std::string("0u") : cols[b][0]);
        }
        os << ");\n}\n\n";
    }

    auto emit_bs2_kernel = [&](const char* kname, bool fixed_k16, bool load_bytes, bool store_bytes) {
        os << "kernel void " << kname << "(\n"
           << "    " << (load_bytes ? "device const uint4* src16 [[buffer(0)]],\n"
                                    : "device const uint* src [[buffer(0)]],\n")
           << "    " << (store_bytes ? "device uint4* dst16 [[buffer(1)]],\n"
                                     : "device uint* dst [[buffer(1)]],\n")
           << "    constant Bs2Params& p [[buffer(2)]],\n"
           << "    uint2 tgid [[threadgroup_position_in_grid]],\n"
           << "    uint sg [[simdgroup_index_in_threadgroup]],\n"
           << "    uint lane [[thread_index_in_simdgroup]])\n"
           << "{\n";
        if (fixed_k16) {
            os << "    constexpr uint K = 16u;\n"
               << "    constexpr uint OUT_ROWS = 224u;\n";
        } else {
            os << "    uint K = p.K;\n"
               << "    uint OUT_ROWS = 256u - 2u * K;\n";
        }
        os << "    uint tile_wx = tgid.x * 7u;\n"
           << "    int  tile_y0 = int(tgid.y * OUT_ROWS);\n"
           << "    if (tile_wx >= p.words_x || tile_y0 >= int(p.H)) return;\n\n"
           << "    // ONLY 2 KB TG SRAM (`tg_mem[512]`) -> maximum GPU core occupancy!\n"
           << "    threadgroup uint tg_mem[512];\n"
           << "    uint a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;\n"
           << "    uint b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u, b4 = 0u, b5 = 0u, b6 = 0u, b7 = 0u;\n";

        if (load_bytes) {
            // Direct ZERO-BARRIER, ZERO-TG-SRAM 128-bit uint4 ByteGrid -> 2-bit planar register load!
            os << "    int bx0_i = int(tile_wx) * 2 - 1 + int(sg) * 2;\n"
               << "    int bx1_i = bx0_i + 1;\n";
            if (is_toroidal) {
                os << "    uint bx0 = uint(wrap_mod(bx0_i, int(p.W16)));\n"
                   << "    uint bx1 = (bx0 + 1u == p.W16) ? 0u : (bx0 + 1u);\n";
                for (int r = 0; r < 8; ++r) {
                    os << "    { uint ry = uint(wrap_mod(tile_y0 - int(K) + int(lane * 8u + " << r << "u), int(p.H)));\n"
                       << "      uint roff = ry * p.byte_stride16;\n"
                       << "      uint2 p0 = pack_u4_to_16(src16[roff + bx0]);\n"
                       << "      uint2 p1 = pack_u4_to_16(src16[roff + bx1]);\n"
                       << "      a" << r << " = p0.x | (p1.x << 16); b" << r << " = p0.y | (p1.y << 16); }\n";
                }
            } else {
                os << "    int bit0 = int(tile_wx) * 32 - 16 + int(sg) * 32;\n"
                   << "    bool interior_tg = (tile_wx >= 1u) && ((tile_wx + 7u) * 32u + 16u <= p.W) &&\n"
                   << "                       (tile_y0 >= int(K)) && (tile_y0 - int(K) + 256 <= int(p.H));\n"
                   << "    uint xm = compute_x_mask(bit0, int(p.W));\n"
                   << "    uint y_valid = 0u;\n"
                   << "    if (interior_tg) {\n";
                for (int r = 0; r < 8; ++r) {
                    os << "        { uint ry = uint(tile_y0 - int(K) + int(lane * 8u + " << r << "u));\n"
                       << "          uint roff = ry * p.byte_stride16;\n"
                       << "          uint2 p0 = pack_u4_to_16(src16[roff + uint(bx0_i)]);\n"
                       << "          uint2 p1 = pack_u4_to_16(src16[roff + uint(bx1_i)]);\n"
                       << "          a" << r << " = p0.x | (p1.x << 16); b" << r << " = p0.y | (p1.y << 16); }\n";
                }
                os << "        y_valid = 0xFFu;\n"
                   << "    } else {\n"
                   << "        bool in0 = (bx0_i >= 0 && bx0_i < int(p.W16));\n"
                   << "        bool in1 = (bx1_i >= 0 && bx1_i < int(p.W16));\n";
                for (int r = 0; r < 8; ++r) {
                    os << "        { int gy = tile_y0 - int(K) + int(lane * 8u + " << r << "u);\n"
                       << "          if (gy >= 0 && gy < int(p.H)) {\n"
                       << "              y_valid |= (1u << " << r << "u);\n"
                       << "              uint roff = uint(gy) * p.byte_stride16;\n"
                       << "              uint2 p0 = in0 ? pack_u4_to_16(src16[roff + uint(bx0_i)]) : uint2(0u);\n"
                       << "              uint2 p1 = in1 ? pack_u4_to_16(src16[roff + uint(bx1_i)]) : uint2(0u);\n"
                       << "              a" << r << " = p0.x | (p1.x << 16); b" << r << " = p0.y | (p1.y << 16);\n"
                       << "          } else { a" << r << " = 0u; b" << r << " = 0u; } }\n";
                }
                os << "    }\n\n";
            }
        } else {
            os << "    device const uint* src_lo = src;\n"
               << "    device const uint* src_hi = src + p.plane_words;\n";
            if (is_toroidal) {
                os << "    int bit0 = int(tile_wx) * 32 - 16 + int(sg) * 32;\n"
                   << "    if (p.aligned32 != 0u) {\n"
                   << "        uint mw0 = uint(wrap_mod(int(tile_wx) + int(sg) - 1, int(p.words_x)));\n"
                   << "        uint mw1 = (mw0 + 1u == p.words_x) ? 0u : (mw0 + 1u);\n";
                for (int r = 0; r < 8; ++r) {
                    os << "        { uint ry = uint(wrap_mod(tile_y0 - int(K) + int(lane * 8u + " << r << "u), int(p.H)));\n"
                       << "          uint roff = ry * p.stride_u32;\n"
                       << "          a" << r << " = (src_lo[roff + mw0] >> 16) | (src_lo[roff + mw1] << 16);\n"
                       << "          b" << r << " = (src_hi[roff + mw0] >> 16) | (src_hi[roff + mw1] << 16); }\n";
                }
                os << "    } else {\n";
                for (int r = 0; r < 8; ++r) {
                    os << "        { uint ry = uint(wrap_mod(tile_y0 - int(K) + int(lane * 8u + " << r << "u), int(p.H)));\n"
                       << "          uint roff = ry * p.stride_u32;\n"
                       << "          a" << r << " = load_bits32_toroidal(src_lo + roff, bit0, int(p.W));\n"
                       << "          b" << r << " = load_bits32_toroidal(src_hi + roff, bit0, int(p.W)); }\n";
                }
                os << "    }\n\n";
            } else {
                os << "    int bit0 = int(tile_wx) * 32 - 16 + int(sg) * 32;\n"
                   << "    bool interior_tg = (tile_wx >= 1u) && ((tile_wx + 7u) * 32u + 16u <= p.W) &&\n"
                   << "                       (tile_y0 >= int(K)) && (tile_y0 - int(K) + 256 <= int(p.H));\n"
                   << "    uint xm = compute_x_mask(bit0, int(p.W));\n"
                   << "    uint y_valid = 0u;\n"
                   << "    int w0_i = int(tile_wx) + int(sg) - 1;\n"
                   << "    int w1_i = w0_i + 1;\n"
                   << "    if (interior_tg) {\n";
                for (int r = 0; r < 8; ++r) {
                    os << "        { uint ry = uint(tile_y0 - int(K) + int(lane * 8u + " << r << "u));\n"
                       << "          uint roff = ry * p.stride_u32;\n"
                       << "          a" << r << " = (src_lo[roff + uint(w0_i)] >> 16) | (src_lo[roff + uint(w1_i)] << 16);\n"
                       << "          b" << r << " = (src_hi[roff + uint(w0_i)] >> 16) | (src_hi[roff + uint(w1_i)] << 16); }\n";
                }
                os << "        y_valid = 0xFFu;\n"
                   << "    } else {\n";
                for (int r = 0; r < 8; ++r) {
                    os << "        { int gy = tile_y0 - int(K) + int(lane * 8u + " << r << "u);\n"
                       << "          if (gy >= 0 && gy < int(p.H)) {\n"
                       << "              y_valid |= (1u << " << r << "u);\n"
                       << "              uint roff = uint(gy) * p.stride_u32;\n"
                       << "              uint l0 = (w0_i >= 0 && w0_i < int(p.words_x)) ? src_lo[roff + uint(w0_i)] : 0u;\n"
                       << "              uint l1 = (w1_i >= 0 && w1_i < int(p.words_x)) ? src_lo[roff + uint(w1_i)] : 0u;\n"
                       << "              uint h0 = (w0_i >= 0 && w0_i < int(p.words_x)) ? src_hi[roff + uint(w0_i)] : 0u;\n"
                       << "              uint h1 = (w1_i >= 0 && w1_i < int(p.words_x)) ? src_hi[roff + uint(w1_i)] : 0u;\n"
                       << "              a" << r << " = ((l0 >> 16) | (l1 << 16)) & xm;\n"
                       << "              b" << r << " = ((h0 >> 16) | (h1 << 16)) & xm;\n"
                       << "          } else { a" << r << " = 0u; b" << r << " = 0u; } }\n";
                }
                os << "    }\n\n";
            }
        }

        auto emit_one_step = [&](const char* base_expr, const char* check_last_cond) {
            os << "        {\n"
               << "        uint my_lL = (a0&1u)|((a1&1u)<<1)|((a2&1u)<<2)|((a3&1u)<<3)|((a4&1u)<<4)|((a5&1u)<<5)|((a6&1u)<<6)|((a7&1u)<<7);\n"
               << "        uint my_lR = (a0>>31)|((a1>>31)<<1)|((a2>>31)<<2)|((a3>>31)<<3)|((a4>>31)<<4)|((a5>>31)<<5)|((a6>>31)<<6)|((a7>>31)<<7);\n"
               << "        uint my_hL = (b0&1u)|((b1&1u)<<1)|((b2&1u)<<2)|((b3&1u)<<3)|((b4&1u)<<4)|((b5&1u)<<5)|((b6&1u)<<6)|((b7&1u)<<7);\n"
               << "        uint my_hR = (b0>>31)|((b1>>31)<<1)|((b2>>31)<<2)|((b3>>31)<<3)|((b4>>31)<<4)|((b5>>31)<<5)|((b6>>31)<<6)|((b7>>31)<<7);\n"
               << "        uint base = " << base_expr << ";\n"
               << "        tg_mem[base + sg * 32u + lane] = my_lL | (my_lR << 8) | (my_hL << 16) | (my_hR << 24);\n"
               << "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
               << "        uint prev_s = (sg > 0u) ? tg_mem[base + (sg - 1u) * 32u + lane] : 0u;\n"
               << "        uint next_s = (sg < 7u) ? tg_mem[base + (sg + 1u) * 32u + lane] : 0u;\n"
               << "        uint lwb = (prev_s >> 8) & 0xFFu, leb = next_s & 0xFFu;\n"
               << "        uint hwb = (prev_s >> 24) & 0xFFu, heb = (next_s >> 16) & 0xFFu;\n\n";

            if (all_ones || is_ot_c2) {
                const char* ht = k3_mode ? "uint3" : "uint4";
                const char* hf = k3_mode ? "hsum_k3" : "hsum_k4";
                const char* vf = all_ones ? (k3_mode ? "vsum_k3" : "vsum_k4")
                                          : (k3_mode ? "vsum_k3_c2" : "vsum_k4_c2");
                os << "        " << ht << " hc = " << hf << "(a0, b0, lwb&1u, leb&1u, hwb&1u, heb&1u);\n"
                   << "        " << ht << " hb = simd_shuffle_down(hc, 1);\n"
                   << "        " << ht << " ht7 = " << hf << "(a7, b7, (lwb>>7)&1u, (leb>>7)&1u, (hwb>>7)&1u, (heb>>7)&1u);\n"
                   << "        " << ht << " hp = simd_shuffle_up(ht7, 1);\n"
                   << "        " << ht << " hn;\n"
                   << "        uint2 nv;\n";
                for (int r = 0; r < 8; ++r) {
                    std::string extra = all_ones ? "" : (", a" + std::to_string(r) + ", b" + std::to_string(r));
                    if (r < 6) {
                        os << "        hn = " << hf << "(a" << (r + 1) << ", b" << (r + 1)
                           << ", (lwb>>" << (r + 1) << "u)&1u, (leb>>" << (r + 1) << "u)&1u, (hwb>>" << (r + 1) << "u)&1u, (heb>>" << (r + 1) << "u)&1u);\n"
                           << "        nv = " << vf << "(hp, hc, hn" << extra << "); a" << r << " = nv.x; b" << r << " = nv.y;\n"
                           << "        hp = hc; hc = hn;\n";
                    } else if (r == 6) {
                        os << "        nv = " << vf << "(hp, hc, ht7" << extra << "); a6 = nv.x; b6 = nv.y;\n";
                    } else {
                        os << "        nv = " << vf << "(hc, ht7, hb" << extra << "); a7 = nv.x; b7 = nv.y;\n";
                    }
                }
            } else if (is_vn) {
                os << "        uint pa = simd_shuffle_up(a7, 1), pb = simd_shuffle_up(b7, 1);\n"
                   << "        uint ba = simd_shuffle_down(a0, 1), bb = simd_shuffle_down(b0, 1);\n"
                   << "        uint ca = a0, cb = b0, na, nb;\n"
                   << "        uint2 nv;\n";
                for (int r = 0; r < 8; ++r) {
                    if (r < 7) os << "        na = a" << (r + 1) << "; nb = b" << (r + 1) << ";\n";
                    else       os << "        na = ba; nb = bb;\n";
                    os << "        nv = step_wallace(pa, pb, (ca<<1)|((lwb>>" << r << "u)&1u), (cb<<1)|((hwb>>" << r << "u)&1u), ca, cb, (ca>>1)|(((leb>>" << r << "u)&1u)<<31), (cb>>1)|(((heb>>" << r << "u)&1u)<<31), na, nb);\n"
                       << "        a" << r << " = nv.x; b" << r << " = nv.y;\n";
                    if (r < 7) os << "        pa = ca; pb = cb; ca = na; cb = nb;\n";
                }
            } else {
                os << "        uint pa = simd_shuffle_up(a7, 1), pb = simd_shuffle_up(b7, 1);\n"
                   << "        uint ps_u = simd_shuffle_up(prev_s, 1), ns_u = simd_shuffle_up(next_s, 1);\n"
                   << "        uint pLa = (pa<<1)|((ps_u>>15)&1u), pRa = (pa>>1)|(((ns_u>>7)&1u)<<31);\n"
                   << "        uint pLb = (pb<<1)|((ps_u>>31)&1u), pRb = (pb>>1)|(((ns_u>>23)&1u)<<31);\n"
                   << "        uint ba = simd_shuffle_down(a0, 1), bb = simd_shuffle_down(b0, 1);\n"
                   << "        uint ps_d = simd_shuffle_down(prev_s, 1), ns_d = simd_shuffle_down(next_s, 1);\n"
                   << "        uint ca = a0, cb = b0;\n"
                   << "        uint cLa = (ca<<1)|(lwb&1u), cRa = (ca>>1)|((leb&1u)<<31);\n"
                   << "        uint cLb = (cb<<1)|(hwb&1u), cRb = (cb>>1)|((heb&1u)<<31);\n"
                   << "        uint2 nv;\n";
                for (int r = 0; r < 8; ++r) {
                    if (r < 7) {
                        os << "        { uint na = a" << (r + 1) << ", nb = b" << (r + 1) << ";\n"
                           << "          uint nLa = (na<<1)|((lwb>>" << (r + 1) << "u)&1u), nRa = (na>>1)|(((leb>>" << (r + 1) << "u)&1u)<<31);\n"
                           << "          uint nLb = (nb<<1)|((hwb>>" << (r + 1) << "u)&1u), nRb = (nb>>1)|(((heb>>" << (r + 1) << "u)&1u)<<31);\n"
                           << "          nv = step_wallace(pLa,pLb, pa,pb, pRa,pRb, cLa,cLb, ca,cb, cRa,cRb, nLa,nLb, na,nb, nRa,nRb);\n"
                           << "          a" << r << " = nv.x; b" << r << " = nv.y;\n"
                           << "          pa=ca; pb=cb; pLa=cLa; pLb=cLb; pRa=cRa; pRb=cRb;\n"
                           << "          ca=na; cb=nb; cLa=nLa; cLb=nLb; cRa=nRa; cRb=nRb; }\n";
                    } else {
                        os << "        { uint nLa = (ba<<1)|((ps_d>>8)&1u), nRa = (ba>>1)|((ns_d&1u)<<31);\n"
                           << "          uint nLb = (bb<<1)|((ps_d>>24)&1u), nRb = (bb>>1)|(((ns_d>>16)&1u)<<31);\n"
                           << "          nv = step_wallace(pLa,pLb, pa,pb, pRa,pRb, cLa,cLb, ca,cb, cRa,cRb, nLa,nLb, ba,bb, nRa,nRb);\n"
                           << "          a7 = nv.x; b7 = nv.y; }\n";
                    }
                }
            }

            if (!is_toroidal) {
                os << "        if (!interior_tg && (" << check_last_cond << ")) {\n";
                for (int r = 0; r < 8; ++r) {
                    os << "            { uint m = xm & (0u - ((y_valid >> " << r << "u) & 1u)); a" << r << " &= m; b" << r << " &= m; }\n";
                }
                os << "        }\n";
            }
            os << "        }\n";
        };

        os << "    for (uint step = 0u; step < K; ++step) {\n";
        emit_one_step("(step & 1u) * 256u", "step + 1u < K");
        os << "    }\n\n";

        if (store_bytes) {
            os << "    // Direct ZERO-BARRIER, ZERO-TG-SRAM 128-bit uint4 2-bit planar -> ByteGrid writeback!\n"
               << "    uint bx_lo = (sg >= 1u) ? (tile_wx * 2u + sg * 2u - 1u) : p.W16;\n"
               << "    uint bx_hi = (sg <= 6u) ? (tile_wx * 2u + sg * 2u)      : p.W16;\n"
               << "    bool do_lo = (bx_lo < p.W16);\n"
               << "    bool do_hi = (bx_hi < p.W16);\n";
            for (int r = 0; r < 8; ++r) {
                os << "    { uint ly = lane * 8u + " << r << "u;\n"
                   << "      if (ly >= K && ly < 256u - K) {\n"
                   << "          uint oy = uint(tile_y0) + (ly - K);\n"
                   << "          if (oy < p.H) {\n"
                   << "              uint roff = oy * p.byte_stride16;\n"
                   << "              if (do_lo) {\n"
                   << "                  uint lo16 = a" << r << " & 0xFFFFu, hi16 = b" << r << " & 0xFFFFu;\n"
                   << "                  dst16[roff + bx_lo] = uint4(\n"
                   << "                      scatter4_to_u32(lo16 & 0xFu,         hi16 & 0xFu),\n"
                   << "                      scatter4_to_u32((lo16 >> 4) & 0xFu,  (hi16 >> 4) & 0xFu),\n"
                   << "                      scatter4_to_u32((lo16 >> 8) & 0xFu,  (hi16 >> 8) & 0xFu),\n"
                   << "                      scatter4_to_u32((lo16 >> 12) & 0xFu, (hi16 >> 12) & 0xFu));\n"
                   << "              }\n"
                   << "              if (do_hi) {\n"
                   << "                  uint lo16 = a" << r << " >> 16, hi16 = b" << r << " >> 16;\n"
                   << "                  dst16[roff + bx_hi] = uint4(\n"
                   << "                      scatter4_to_u32(lo16 & 0xFu,         hi16 & 0xFu),\n"
                   << "                      scatter4_to_u32((lo16 >> 4) & 0xFu,  (hi16 >> 4) & 0xFu),\n"
                   << "                      scatter4_to_u32((lo16 >> 8) & 0xFu,  (hi16 >> 8) & 0xFu),\n"
                   << "                      scatter4_to_u32((lo16 >> 12) & 0xFu, (hi16 >> 12) & 0xFu));\n"
                   << "              }\n"
                   << "          }\n"
                   << "      } }\n";
            }
        } else {
            os << "    // 2 KB half-word writeback in 4 lightweight 2-row chunks (keeps TG SRAM = 2 KB!)\n"
               << "    uint owx = tile_wx + sg;\n"
               << "    bool do_w = (sg < 7u) && (owx < p.words_x);\n"
               << "    uint omask = (owx + 1u == p.words_x) ? p.last_mask : 0xFFFFFFFFu;\n"
               << "    device uint* dst_lo = dst;\n"
               << "    device uint* dst_hi = dst + p.plane_words;\n";
            for (int blk = 0; blk < 4; ++blk) {
                int r0 = blk * 2, r1 = blk * 2 + 1;
                os << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                   << "    tg_mem[sg * 32u + lane]        = (a" << r0 << " & 0xFFFFu) | ((b" << r0 << " & 0xFFFFu) << 16);\n"
                   << "    tg_mem[256u + sg * 32u + lane] = (a" << r1 << " & 0xFFFFu) | ((b" << r1 << " & 0xFFFFu) << 16);\n"
                   << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                   << "    if (do_w) {\n"
                   << "        uint ly0 = lane * 8u + " << r0 << "u;\n"
                   << "        if (ly0 >= K && ly0 < 256u - K) {\n"
                   << "            uint oy0 = uint(tile_y0 + int(ly0 - K));\n"
                   << "            if (oy0 < p.H) {\n"
                   << "                uint nxt = tg_mem[(sg + 1u) * 32u + lane];\n"
                   << "                uint roff = oy0 * p.stride_u32 + owx;\n"
                   << "                dst_lo[roff] = ((a" << r0 << " >> 16) | (nxt << 16)) & omask;\n"
                   << "                dst_hi[roff] = ((b" << r0 << " >> 16) | (nxt & 0xFFFF0000u)) & omask;\n"
                   << "            }\n"
                   << "        }\n"
                   << "        uint ly1 = lane * 8u + " << r1 << "u;\n"
                   << "        if (ly1 >= K && ly1 < 256u - K) {\n"
                   << "            uint oy1 = uint(tile_y0 + int(ly1 - K));\n"
                   << "            if (oy1 < p.H) {\n"
                   << "                uint nxt = tg_mem[256u + (sg + 1u) * 32u + lane];\n"
                   << "                uint roff = oy1 * p.stride_u32 + owx;\n"
                   << "                dst_lo[roff] = ((a" << r1 << " >> 16) | (nxt << 16)) & omask;\n"
                   << "                dst_hi[roff] = ((b" << r1 << " >> 16) | (nxt & 0xFFFF0000u)) & omask;\n"
                   << "            }\n"
                   << "        }\n"
                   << "    }\n";
            }
        }
        os << "}\n\n";
    };

    emit_bs2_kernel("ms_bs2_k16",    true,  false, false);
    emit_bs2_kernel("ms_bs2_k16_bp", true,  true,  false);
    emit_bs2_kernel("ms_bs2_k16_pb", true,  false, true);
    emit_bs2_kernel("ms_bs2_k16_bb", true,  true,  true);
    emit_bs2_kernel("ms_bs2_kvar",   false, false, false);
    return os.str();
}

struct MultiStateMetalCtx {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso_1 = nil;
    id<MTLComputePipelineState> pso_k4 = nil;
    id<MTLComputePipelineState> pso_reg_u4_k4_gen = nil;
    id<MTLComputePipelineState> pso_swar_k8_ones = nil;
    id<MTLComputePipelineState> pso_swar_k8_gen = nil;
    id<MTLComputePipelineState> pso_pack_2bit = nil;
    id<MTLComputePipelineState> pso_unpack_2bit = nil;
    id<MTLComputePipelineState> pso_pack_2bit_u4 = nil;
    id<MTLComputePipelineState> pso_unpack_2bit_u4 = nil;
    std::mutex mutex;
    std::unordered_map<Bs2PipelineKey, Bs2PipelineSet, Bs2PipelineKeyHash> bs2_pipelines;
    id<MTLBuffer> priv_a = nil;
    id<MTLBuffer> priv_b = nil;
    size_t priv_bytes = 0;
    id<MTLBuffer> planar_a = nil;
    id<MTLBuffer> planar_b = nil;
    size_t planar_bytes = 0;
    id<MTLBuffer> shared_planar_a = nil;
    id<MTLBuffer> shared_planar_b = nil;
    size_t shared_planar_bytes = 0;
    id<MTLBuffer> shared_tmp = nil;
    size_t shared_bytes = 0;
    id<MTLBuffer> lut_buf = nil;
    size_t lut_bytes = 0;
    uint64_t cached_lut_hash = 0;
    size_t cached_lut_size = 0;

    MultiStateMetalCtx() {
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (!device) return;
            queue = [device newCommandQueue];
            NSError* err = nil;
            NSString* srcStr = [NSString stringWithUTF8String:kMultiStateMSL];
            id<MTLLibrary> lib = [device newLibraryWithSource:srcStr options:nil error:&err];
            if (lib) {
                auto make_pso = [&](NSString* name) -> id<MTLComputePipelineState> {
                    id<MTLFunction> f = [lib newFunctionWithName:name];
                    if (!f) return nil;
                    MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
                    desc.computeFunction = f;
                    desc.maxTotalThreadsPerThreadgroup = 256;
                    desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
                    NSError* e = nil;
                    id<MTLComputePipelineState> p = [device newComputePipelineStateWithDescriptor:desc
                                                                                          options:MTLPipelineOptionNone
                                                                                       reflection:nil
                                                                                            error:&e];
                    CA_MS_RELEASE(desc);
                    CA_MS_RELEASE(f);
                    return p;
                };
                pso_1              = make_pso(@"ms_step_1");
                pso_k4             = make_pso(@"ms_step_k4");
                pso_reg_u4_k4_gen  = make_pso(@"ms_reg_u4_k4_gen");
                pso_swar_k8_ones   = make_pso(@"ms_swar_u4_k8_ones");
                pso_swar_k8_gen    = make_pso(@"ms_swar_u4_k8_gen");
                pso_pack_2bit      = make_pso(@"ms_pack_2bit");
                pso_unpack_2bit    = make_pso(@"ms_unpack_2bit");
                pso_pack_2bit_u4   = make_pso(@"ms_pack_2bit_u4");
                pso_unpack_2bit_u4 = make_pso(@"ms_unpack_2bit_u4");
                CA_MS_RELEASE(lib);
            }
        }
    }

    ~MultiStateMetalCtx() {
        @autoreleasepool {
            for (auto& kv : bs2_pipelines) {
                if (kv.second.k16) CA_MS_RELEASE(kv.second.k16);
                if (kv.second.k16_bp) CA_MS_RELEASE(kv.second.k16_bp);
                if (kv.second.k16_pb) CA_MS_RELEASE(kv.second.k16_pb);
                if (kv.second.k16_bb) CA_MS_RELEASE(kv.second.k16_bb);
                if (kv.second.kvar) CA_MS_RELEASE(kv.second.kvar);
            }
            bs2_pipelines.clear();
            if (priv_a) CA_MS_RELEASE(priv_a);
            if (priv_b) CA_MS_RELEASE(priv_b);
            if (planar_a) CA_MS_RELEASE(planar_a);
            if (planar_b) CA_MS_RELEASE(planar_b);
            if (shared_planar_a) CA_MS_RELEASE(shared_planar_a);
            if (shared_planar_b) CA_MS_RELEASE(shared_planar_b);
            if (shared_tmp) CA_MS_RELEASE(shared_tmp);
            if (lut_buf) CA_MS_RELEASE(lut_buf);
            if (pso_1) CA_MS_RELEASE(pso_1);
            if (pso_k4) CA_MS_RELEASE(pso_k4);
            if (pso_reg_u4_k4_gen) CA_MS_RELEASE(pso_reg_u4_k4_gen);
            if (pso_swar_k8_ones) CA_MS_RELEASE(pso_swar_k8_ones);
            if (pso_swar_k8_gen) CA_MS_RELEASE(pso_swar_k8_gen);
            if (pso_pack_2bit) CA_MS_RELEASE(pso_pack_2bit);
            if (pso_unpack_2bit) CA_MS_RELEASE(pso_unpack_2bit);
            if (pso_pack_2bit_u4) CA_MS_RELEASE(pso_pack_2bit_u4);
            if (pso_unpack_2bit_u4) CA_MS_RELEASE(pso_unpack_2bit_u4);
            if (queue) CA_MS_RELEASE(queue);
            if (device) CA_MS_RELEASE(device);
        }
    }

    Bs2PipelineSet get_bs2_psos(const Rule& rule, bool is_toroidal, bool k3_mode) {
        Bs2PipelineKey key{rule.hash64(), uint8_t(is_toroidal ? 1 : 0), uint8_t(k3_mode ? 1 : 0)};
        auto it = bs2_pipelines.find(key);
        if (it != bs2_pipelines.end()) return it->second;

        std::string msl = generate_bs2_tg_wave_msl(rule, is_toroidal, k3_mode);
        NSError* err = nil;
        NSString* srcStr = [NSString stringWithUTF8String:msl.c_str()];
        id<MTLLibrary> lib = [device newLibraryWithSource:srcStr options:nil error:&err];
        Bs2PipelineSet ps{};
        if (!lib && err) {
            NSLog(@"SFCA bs2 MSL compile error: %@", err.localizedDescription);
        }
        if (lib) {
            auto make_one = [&](NSString* nm) -> id<MTLComputePipelineState> {
                id<MTLFunction> fn = [lib newFunctionWithName:nm];
                if (!fn) return nil;
                MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
                desc.computeFunction = fn;
                desc.maxTotalThreadsPerThreadgroup = 256;
                desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
                NSError* e = nil;
                id<MTLComputePipelineState> p = [device newComputePipelineStateWithDescriptor:desc
                                                                                      options:MTLPipelineOptionNone
                                                                                   reflection:nil
                                                                                        error:&e];
                if (!p && e) NSLog(@"SFCA bs2 PSO error (%@): %@", nm, e.localizedDescription);
                CA_MS_RELEASE(desc);
                CA_MS_RELEASE(fn);
                return p;
            };
            ps.k16    = make_one(@"ms_bs2_k16");
            ps.k16_bp = make_one(@"ms_bs2_k16_bp");
            ps.k16_pb = make_one(@"ms_bs2_k16_pb");
            ps.k16_bb = make_one(@"ms_bs2_k16_bb");
            ps.kvar   = make_one(@"ms_bs2_kvar");
            CA_MS_RELEASE(lib);
        }
        bs2_pipelines.emplace(key, ps);
        return ps;
    }

    void ensure_priv(size_t bytes) {
        if (bytes <= priv_bytes && priv_a && priv_b) return;
        size_t sz = (std::max<size_t>(bytes, 4096) + 4095) & ~size_t(4095);
        if (priv_a) { CA_MS_RELEASE(priv_a); priv_a = nil; }
        if (priv_b) { CA_MS_RELEASE(priv_b); priv_b = nil; }
        priv_a = [device newBufferWithLength:sz options:MTLResourceStorageModePrivate];
        priv_b = [device newBufferWithLength:sz options:MTLResourceStorageModePrivate];
        priv_bytes = sz;
    }

    void ensure_planar(size_t bytes) {
        if (bytes <= planar_bytes && planar_a && planar_b) return;
        size_t sz = (std::max<size_t>(bytes, 4096) + 4095) & ~size_t(4095);
        if (planar_a) { CA_MS_RELEASE(planar_a); planar_a = nil; }
        if (planar_b) { CA_MS_RELEASE(planar_b); planar_b = nil; }
        planar_a = [device newBufferWithLength:sz options:MTLResourceStorageModePrivate];
        planar_b = [device newBufferWithLength:sz options:MTLResourceStorageModePrivate];
        planar_bytes = sz;
    }

    void ensure_shared_planar(size_t bytes) {
        if (bytes <= shared_planar_bytes && shared_planar_a && shared_planar_b) return;
        size_t sz = (std::max<size_t>(bytes, 16384) + 16383) & ~size_t(16383);
        if (shared_planar_a) { CA_MS_RELEASE(shared_planar_a); shared_planar_a = nil; }
        if (shared_planar_b) { CA_MS_RELEASE(shared_planar_b); shared_planar_b = nil; }
        shared_planar_a = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
        shared_planar_b = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
        shared_planar_bytes = sz;
    }

    void ensure_shared(size_t bytes) {
        if (bytes <= shared_bytes && shared_tmp) return;
        size_t sz = (std::max<size_t>(bytes, 4096) + 4095) & ~size_t(4095);
        if (shared_tmp) { CA_MS_RELEASE(shared_tmp); shared_tmp = nil; }
        shared_tmp = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
        shared_bytes = sz;
    }

    id<MTLBuffer> ensure_lut(uint64_t rule_hash, const std::vector<uint8_t>& lut) {
        size_t need = std::max<size_t>(lut.size(), 256);
        if (need <= lut_bytes && lut_buf && cached_lut_hash == rule_hash && cached_lut_size == lut.size()) {
            return lut_buf;
        }
        if (need > lut_bytes || !lut_buf) {
            size_t sz = (need + 4095) & ~size_t(4095);
            if (lut_buf) { CA_MS_RELEASE(lut_buf); lut_buf = nil; }
            lut_buf = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
            lut_bytes = sz;
        }
        std::memset([lut_buf contents], 0, need);
        if (!lut.empty()) {
            std::memcpy([lut_buf contents], lut.data(), lut.size());
        }
        cached_lut_hash = rule_hash;
        cached_lut_size = lut.size();
        return lut_buf;
    }
};

MultiStateMetalCtx& get_ms_metal_ctx() {
    static MultiStateMetalCtx ctx;
    return ctx;
}

struct MsRuleProps {
    bool all_ones = false;
    bool all_nonneg = false;
    bool swar_safe = false;
    bool short_safe = false;
    bool bs2_safe = false;
    bool k3_mode = false;
    uint32_t w_mode = 0; // 0=gen, 1=outer_tot_moore, 2=vn, 3=sym_tb
};

MsRuleProps analyze_ms_rule(const Rule& rule, uint32_t grid_states) {
    MsRuleProps rp{};
    int64_t abs_w_sum = 0;
    rp.all_ones = true;
    rp.all_nonneg = true;
    for (int dy = 0; dy < 3; ++dy) {
        for (int dx = 0; dx < 3; ++dx) {
            int32_t w = rule.weights[dy][dx];
            if (w != 1) rp.all_ones = false;
            if (w < 0) rp.all_nonneg = false;
            abs_w_sum += std::abs(int64_t(w));
        }
    }
    int64_t max_cell = std::max<int64_t>(int64_t(rule.num_states) - 1, int64_t(grid_states) - 1);
    if (max_cell < 0) max_cell = 0;
    rp.short_safe = (abs_w_sum * 255LL <= 32767LL);
    rp.swar_safe  = rp.all_nonneg && (abs_w_sum * max_cell <= 255LL) && (rule.multistate_lut.size() <= 256u);
    rp.k3_mode    = (rule.num_states <= 3u && grid_states <= 3u);
    rp.bs2_safe   = rp.all_nonneg && (rule.num_states <= 4u && grid_states <= 4u) &&
                    (abs_w_sum * (rp.k3_mode ? 2LL : 3LL) <= 63LL);

    const auto& w = rule.weights;
    if (w[0][0] == 1 && w[0][1] == 1 && w[0][2] == 1 &&
        w[1][0] == 1 && w[1][2] == 1 &&
        w[2][0] == 1 && w[2][1] == 1 && w[2][2] == 1 && w[1][1] >= 1) {
        rp.w_mode = 1;
    } else if (w[0][0] == 0 && w[0][2] == 0 && w[2][0] == 0 && w[2][2] == 0 &&
               w[0][1] == 1 && w[1][0] == 1 && w[1][2] == 1 && w[2][1] == 1 && w[1][1] >= 0) {
        rp.w_mode = 2;
    } else if (w[0][0] == w[2][0] && w[0][1] == w[2][1] && w[0][2] == w[2][2]) {
        rp.w_mode = 3;
    }
    return rp;
}

MultiStateParams make_ms_params(const Rule& rule, uint32_t W, uint32_t H, uint32_t stride,
                                BoundaryMode boundary, const MsRuleProps& rp) {
    MultiStateParams params{};
    params.W = W;
    params.H = H;
    params.stride = stride;
    params.lut_size = static_cast<uint32_t>(rule.multistate_lut.size());
    params.is_toroidal = (boundary == BoundaryMode::Toroidal) ? 1u : 0u;
    params.w_mode = rp.w_mode;
    params.w00 = rule.weights[0][0]; params.w01 = rule.weights[0][1]; params.w02 = rule.weights[0][2];
    params.w10 = rule.weights[1][0]; params.w11 = rule.weights[1][1]; params.w12 = rule.weights[1][2];
    params.w20 = rule.weights[2][0]; params.w21 = rule.weights[2][1]; params.w22 = rule.weights[2][2];
    std::memset(params.lut_pad, 0, sizeof(params.lut_pad));
    if (!rule.multistate_lut.empty()) {
        std::memcpy(params.lut_pad, rule.multistate_lut.data(),
                    std::min<size_t>(rule.multistate_lut.size(), 256));
    }
    return params;
}

} // namespace

RunStats multistate_run_metal(const Rule& rule, ByteGrid& grid, uint64_t steps,
                              BoundaryMode boundary) {
    RunStats stats{};
    stats.backend_used = Backend::MetalTgWave;
    stats.steps = steps;
    stats.width = grid.width();
    stats.height = grid.height();

    const uint32_t W = grid.width();
    const uint32_t H = grid.height();
    if (steps == 0 || W == 0 || H == 0) {
        stats.kernel_detail = "noop";
        return stats;
    }

    auto& ctx = get_ms_metal_ctx();
    if (!ctx.device || !ctx.queue || !ctx.pso_1 || !ctx.pso_k4 ||
        !ctx.pso_reg_u4_k4_gen || !ctx.pso_swar_k8_ones || !ctx.pso_swar_k8_gen) {
        return multistate_run_cpu(rule, grid, steps, boundary, 0);
    }

    MsRuleProps rp = analyze_ms_rule(rule, grid.num_states());
    const bool is_toroidal = (boundary == BoundaryMode::Toroidal);
    const bool try_bs2 = rp.bs2_safe && ctx.pso_pack_2bit && ctx.pso_unpack_2bit &&
                         (W >= 32u && H >= 16u && steps >= 4u);

    if (try_bs2) {
        Bs2PipelineSet ps{};
        {
            std::lock_guard<std::mutex> lk(ctx.mutex);
            ps = ctx.get_bs2_psos(rule, is_toroidal, rp.k3_mode);
        }
        if (ps.k16 && ps.kvar) {
            const uint32_t words_x = (W + 31u) / 32u;
            const uint32_t stride_u32 = (words_x + 15u) & ~15u; // always multiple of 16 -> even uint64_t stride!
            const uint32_t stride_u64 = stride_u32 >> 1;
            const uint32_t plane_words = H * stride_u32;
            const size_t plane_u64 = size_t(plane_words) >> 1;
            const size_t planar_bytes = size_t(plane_words) * 2u * sizeof(uint32_t);
            const uint32_t rem_bits = W & 31u;
            const uint32_t last_mask = (rem_bits == 0u) ? 0xFFFFFFFFu : ((1u << rem_bits) - 1u);

            Bs2StepParamsHost step_p{W, H, words_x, stride_u32, plane_words, last_mask, 16u,
                                     (rem_bits == 0u) ? 1u : 0u, grid.stride() >> 4, W >> 4};

            // Pre-allocate persistent GPU buffers outside timed window on first call, or ensure inside lock:
            auto t0 = std::chrono::steady_clock::now();
            @autoreleasepool {
                std::lock_guard<std::mutex> lk(ctx.mutex);
                ctx.ensure_shared_planar(planar_bytes);
                ctx.ensure_planar(planar_bytes);

                auto& pool = MsThreadPool::instance();
                const int pack_threads = (uint64_t(W) * uint64_t(H) >= 65536ULL) ? pool.hw_threads() : 1;
                const uint32_t chunk_h = std::max<uint32_t>(1, (H + uint32_t(pack_threads * 4) - 1u) / uint32_t(pack_threads * 4));
                const uint32_t n_chunks = (H + chunk_h - 1u) / chunk_h;
                const uint32_t full_u64 = W / 64u;
                const uint32_t tail_c = W - full_u64 * 64u;

                // 1. Zero-NoCopy 18-core NEON pack: ByteGrid (16 MB) -> pre-wired Shared Planar (4 MB, ~55 us!)
                //    Eliminates ~210 us IOKit newBufferWithBytesNoCopy page-wiring AND cuts GPU IO 4x!
                uint64_t* sh_lo = reinterpret_cast<uint64_t*>([ctx.shared_planar_a contents]);
                uint64_t* sh_hi = sh_lo + plane_u64;
                // Park immediately after pack so spinning CPU cores NEVER steal SoC power from the GPU!
                // After unpack, workers stay warm briefly so the next pack wakes in <100ns with 0 futexes!
                pool.parallel_for(n_chunks, pack_threads, [&](int, uint32_t cid) {
                    uint32_t yb = cid * chunk_h, ye = std::min(H, yb + chunk_h);
                    alignas(64) uint8_t tbuf[64];
                    for (uint32_t y = yb; y < ye; ++y) {
                        const uint8_t* sr = grid.row_ptr(y);
                        uint64_t* dl = sh_lo + size_t(y) * size_t(stride_u64);
                        uint64_t* dh = sh_hi + size_t(y) * size_t(stride_u64);
                        if (full_u64 > 0) bs2_pack_row_neon(sr, dl, dh, int(full_u64));
                        if (tail_c > 0) {
                            std::memset(tbuf, 0, 64);
                            std::memcpy(tbuf, sr + full_u64 * 64u, tail_c);
                            bs2_pack_64_neon(tbuf, dl[full_u64], dh[full_u64]);
                        }
                    }
                }, /*park_after=*/true);

                // 2. Pure 4 MB planar GPU bit-sliced K=16 wavefront (0 NoCopy overhead, ~24 us kernel submit!):
                //    - 1 dispatch:  shared_planar_a -> shared_planar_b
                //    - >=2 dispatches: shared_planar_a -> planar_a (Private) <-> planar_b -> shared_planar_a
                const uint64_t total_dispatches = (steps + 15u) / 16u;
                id<MTLBuffer> cur_p = ctx.shared_planar_a;
                id<MTLBuffer> nxt_p = (total_dispatches == 1u) ? ctx.shared_planar_b : ctx.planar_a;
                id<MTLBuffer> out_shared = (total_dispatches == 1u) ? ctx.shared_planar_b : ctx.shared_planar_a;

                id<MTLCommandBuffer> cmd = [ctx.queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

                const uint64_t BATCH_SIZE = 128;
                uint64_t dispatches = 0;
                uint64_t rem = steps;
                while (rem > 0) {
                    if (!cmd) cmd = [ctx.queue commandBufferWithUnretainedReferences];
                    if (!enc) enc = [cmd computeCommandEncoder];
                    uint32_t k_cur = static_cast<uint32_t>(std::min<uint64_t>(rem, 16u));
                    bool is_last = (rem == uint64_t(k_cur));
                    id<MTLBuffer> dst_p = is_last ? out_shared : nxt_p;
                    step_p.K = k_cur;
                    uint32_t out_rows = 256u - 2u * k_cur;
                    MTLSize ng_bs = MTLSizeMake((words_x + 6u) / 7u, (H + out_rows - 1u) / out_rows, 1);
                    [enc setComputePipelineState:(k_cur == 16u ? ps.k16 : ps.kvar)];
                    [enc setBuffer:cur_p offset:0 atIndex:0];
                    [enc setBuffer:dst_p offset:0 atIndex:1];
                    [enc setBytes:&step_p length:sizeof(step_p) atIndex:2];
                    [enc dispatchThreadgroups:ng_bs threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (dispatches == 0u) {
                        cur_p = ctx.planar_a;
                        nxt_p = ctx.planar_b;
                    } else {
                        std::swap(cur_p, nxt_p);
                    }
                    rem -= k_cur;
                    dispatches++;
                    if ((dispatches % BATCH_SIZE) == 0 && rem > 0) {
                        [enc endEncoding]; enc = nil;
                        [cmd commit]; cmd = nil;
                    }
                }
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];

                // 3. 18-core NEON unpack: pre-wired Shared Planar (4 MB) -> ByteGrid (16 MB, ~75 us!)
                const uint64_t* out_lo = reinterpret_cast<const uint64_t*>([out_shared contents]);
                const uint64_t* out_hi = out_lo + plane_u64;
                // Park immediately after unpack too so CPU draws 0% SoC power between Metal calls!
                pool.parallel_for(n_chunks, pack_threads, [&](int, uint32_t cid) {
                    uint32_t yb = cid * chunk_h, ye = std::min(H, yb + chunk_h);
                    alignas(64) uint8_t tbuf[64];
                    for (uint32_t y = yb; y < ye; ++y) {
                        const uint64_t* sl = out_lo + size_t(y) * size_t(stride_u64);
                        const uint64_t* sh = out_hi + size_t(y) * size_t(stride_u64);
                        uint8_t* dr = grid.row_ptr(y);
                        if (full_u64 > 0) bs2_unpack_row_neon(sl, sh, dr, int(full_u64));
                        if (tail_c > 0) {
                            bs2_unpack_64_neon(sl[full_u64], sh[full_u64], tbuf);
                            std::memcpy(dr + full_u64 * 64u, tbuf, tail_c);
                        }
                    }
                }, /*park_after=*/true);
            }
            auto t1 = std::chrono::steady_clock::now();
            stats.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
            double total_cell_steps = double(W) * double(H) * double(steps);
            stats.gcells_per_sec = (stats.elapsed_sec > 0.0) ? (total_cell_steps / (stats.elapsed_sec * 1e9)) : 0.0;
            std::ostringstream det;
            det << "MultiStateMetal(k=" << rule.num_states << ",BitSliced2-K16"
                << (rp.all_ones ? "-CSA" : (rp.w_mode == 1u ? "-OT-CSA" : "-Wallace")) << ")";
            stats.kernel_detail = det.str();
            return stats;
        }
    }

    MultiStateParams params = make_ms_params(rule, W, H, grid.stride(), boundary, rp);

    const bool aligned4 = (W >= 16 && H >= 16 && (W & 3u) == 0u && (grid.stride() & 3u) == 0u);
    const bool use_swar_k8 = aligned4 && rp.swar_safe && (steps >= 8);
    const bool use_reg_u4  = aligned4 && rp.short_safe && (rule.multistate_lut.size() <= 256u);

    uint64_t rem = steps;
    const uint64_t k8_iters = use_swar_k8 ? (rem / 8) : 0;
    rem -= k8_iters * 8;
    const bool use_k4 = (rem >= 4 && W >= 16 && H >= 16);
    const uint64_t k4_iters = use_k4 ? (rem / 4) : 0;
    rem -= k4_iters * 4;
    const uint64_t rem_1 = rem;
    const uint64_t total_dispatches = k8_iters + k4_iters + rem_1;

    auto t0 = std::chrono::steady_clock::now();

    @autoreleasepool {
        std::lock_guard<std::mutex> lk(ctx.mutex);

        size_t active_bytes = size_t(H) * size_t(grid.stride());
        if (active_bytes == 0) active_bytes = grid.alloc_bytes();

        bool nocopy = false;
        id<MTLBuffer> host_buf = nil;
        if (grid.data() && grid.alloc_bytes() > 0 &&
            ((uintptr_t(grid.data()) & 4095u) == 0) && ((grid.alloc_bytes() & 4095u) == 0)) {
            host_buf = [ctx.device newBufferWithBytesNoCopy:grid.data()
                                                     length:grid.alloc_bytes()
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
            if (host_buf) nocopy = true;
        }
        if (!host_buf) {
            host_buf = [ctx.device newBufferWithLength:std::max<size_t>(grid.alloc_bytes(), 4096)
                                               options:MTLResourceStorageModeShared];
            std::memcpy([host_buf contents], grid.data(), active_bytes);
        }

        id<MTLBuffer> lut_buf = ctx.ensure_lut(rule.hash64(), rule.multistate_lut);

        // Zero-blit ping-pong: dispatch 0 reads directly from zero-copy host_buf -> priv_a,
        // middle dispatches ping-pong priv_a <-> priv_b, and the final dispatch writes
        // directly back into host_buf! (Zero 32 MB blit overhead!)
        bool use_private = (total_dispatches >= 2);
        id<MTLBuffer> cur_buf = host_buf;
        id<MTLBuffer> nxt_buf = nil;
        if (use_private) {
            ctx.ensure_priv(grid.alloc_bytes());
            nxt_buf = ctx.priv_a;
        } else {
            ctx.ensure_shared(grid.alloc_bytes());
            nxt_buf = ctx.shared_tmp;
        }

        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        const uint64_t BATCH_SIZE = 128;
        uint64_t done = 0;
        id<MTLComputeCommandEncoder> enc = nil;

        auto ensure_enc = [&]() {
            if (!cmd) cmd = [ctx.queue commandBuffer];
            if (!enc) enc = [cmd computeCommandEncoder];
        };
        auto flush = [&](bool wait) {
            if (enc) { [enc endEncoding]; enc = nil; }
            if (cmd) {
                [cmd commit];
                if (wait) [cmd waitUntilCompleted];
                cmd = nil;
            }
        };

        auto dispatch_one = [&](id<MTLComputePipelineState> pso, MTLSize ng) {
            ensure_enc();
            bool is_last = (done + 1 == total_dispatches);
            id<MTLBuffer> dst_buf = (use_private && is_last) ? host_buf : nxt_buf;
            [enc setComputePipelineState:pso];
            [enc setBuffer:cur_buf offset:0 atIndex:0];
            [enc setBuffer:dst_buf offset:0 atIndex:1];
            [enc setBuffer:lut_buf offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            [enc dispatchThreadgroups:ng threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (use_private) {
                if (done == 0) {
                    cur_buf = ctx.priv_a;
                    nxt_buf = ctx.priv_b;
                } else {
                    std::swap(cur_buf, nxt_buf);
                }
            } else {
                std::swap(cur_buf, nxt_buf);
            }
            done++;
            if ((done % BATCH_SIZE) == 0 && done < total_dispatches) flush(false);
        };

        MTLSize ng_k8  = MTLSizeMake(((W >> 2) + 27u) / 28u, (H + 111u) / 112u, 1);
        MTLSize ng_reg = MTLSizeMake(((W >> 2) + 29u) / 30u, (H + 55u) / 56u, 1);
        MTLSize ng_k4  = MTLSizeMake((W + 31u) / 32u, (H + 31u) / 32u, 1);
        MTLSize ng_1   = MTLSizeMake((W + 31u) / 32u, (H + 15u) / 16u, 1);

        for (uint64_t i = 0; i < k8_iters; ++i) {
            dispatch_one(rp.all_ones ? ctx.pso_swar_k8_ones : ctx.pso_swar_k8_gen, ng_k8);
        }
        for (uint64_t i = 0; i < k4_iters; ++i) {
            if (use_reg_u4) dispatch_one(ctx.pso_reg_u4_k4_gen, ng_reg);
            else            dispatch_one(ctx.pso_k4, ng_k4);
        }
        for (uint64_t i = 0; i < rem_1; ++i) {
            dispatch_one(ctx.pso_1, ng_1);
        }

        flush(true);
        if (use_private) {
            if (!nocopy) {
                std::memcpy(grid.data(), [host_buf contents], active_bytes);
            }
        } else {
            if (cur_buf != host_buf) {
                std::memcpy(grid.data(), [cur_buf contents], active_bytes);
            } else if (!nocopy) {
                std::memcpy(grid.data(), [host_buf contents], active_bytes);
            }
        }

        CA_MS_RELEASE(host_buf);
    }

    auto t1 = std::chrono::steady_clock::now();
    stats.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    double total_cell_steps = double(W) * double(H) * double(steps);
    stats.gcells_per_sec = (stats.elapsed_sec > 0.0) ? (total_cell_steps / (stats.elapsed_sec * 1e9)) : 0.0;

    std::ostringstream det;
    det << "MultiStateMetal(k=" << rule.num_states;
    if (k8_iters > 0) det << (rp.all_ones ? ",SwarU4K8Ones" : ",SwarU4K8Gen");
    else if (k4_iters > 0) det << (use_reg_u4 ? ",RegU4K4" : ",TgK4");
    else det << ",Tg1";
    det << ")";
    stats.kernel_detail = det.str();
    return stats;
}

bool multistate_encode_live_metal_steps(
    void* mtl_cmd_buffer,
    void* mtl_buf_a,
    void* mtl_buf_b,
    void* mtl_lut_buf,
    const Rule& rule,
    uint32_t width,
    uint32_t height,
    uint32_t stride,
    uint64_t steps,
    BoundaryMode boundary,
    std::string* out_kernel_name) {
    if (!mtl_cmd_buffer || !mtl_buf_a || !mtl_buf_b || !mtl_lut_buf || steps == 0 || width == 0 || height == 0) {
        return false;
    }

    auto& ctx = get_ms_metal_ctx();
    if (!ctx.device || !ctx.pso_1 || !ctx.pso_k4 ||
        !ctx.pso_reg_u4_k4_gen || !ctx.pso_swar_k8_ones || !ctx.pso_swar_k8_gen) {
        return false;
    }

    MsRuleProps rp = analyze_ms_rule(rule, rule.num_states);
    const bool is_toroidal = (boundary == BoundaryMode::Toroidal);
    id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buffer;
    id<MTLBuffer> buf_a = (__bridge id<MTLBuffer>)mtl_buf_a;
    id<MTLBuffer> buf_b = (__bridge id<MTLBuffer>)mtl_buf_b;

    // Fast path: 2-bit-sliced K=16 GPU engine for k <= 4 rules when steps >= 4
    if (rp.bs2_safe && ctx.pso_pack_2bit && ctx.pso_unpack_2bit &&
        width >= 32u && height >= 16u && steps >= 4u) {
        Bs2PipelineSet ps{};
        id<MTLBuffer> cur_p = nil;
        id<MTLBuffer> nxt_p = nil;
        const uint32_t words_x = (width + 31u) / 32u;
        const uint32_t stride_u32 = (words_x + 15u) & ~15u;
        const uint32_t plane_words = height * stride_u32;
        const size_t planar_bytes = size_t(plane_words) * 2u * sizeof(uint32_t);
        const uint32_t rem_bits = width & 31u;
        const uint32_t last_mask = (rem_bits == 0u) ? 0xFFFFFFFFu : ((1u << rem_bits) - 1u);
        {
            std::lock_guard<std::mutex> lk(ctx.mutex);
            ps = ctx.get_bs2_psos(rule, is_toroidal, rp.k3_mode);
            if (ps.k16 && ps.kvar) {
                ctx.ensure_planar(planar_bytes);
                cur_p = ctx.planar_a;
                nxt_p = ctx.planar_b;
            }
        }
        if (ps.k16 && ps.kvar && cur_p && nxt_p) {
            const bool use_u4_pack = ((width & 15u) == 0u) && ((stride & 15u) == 0u) &&
                                     ctx.pso_pack_2bit_u4 && ctx.pso_unpack_2bit_u4;
            const bool use_u4_fused = use_u4_pack && ps.k16_bp && ps.k16_pb && (steps >= 16u);
            Bs2PackParamsHost pack_p{width, height, stride, words_x, stride_u32, plane_words, last_mask};
            Bs2StepParamsHost step_p{width, height, words_x, stride_u32, plane_words, last_mask, 16u,
                                     (rem_bits == 0u) ? 1u : 0u, stride >> 4, width >> 4};
            MTLSize ng_pack = use_u4_pack
                ? MTLSizeMake((width + 511u) / 512u, (height + 31u) / 32u, 1)
                : MTLSizeMake((width + 127u) / 128u, (height + 7u) / 8u, 1);
            MTLSize ng_k16 = MTLSizeMake((words_x + 6u) / 7u, (height + 223u) / 224u, 1);

            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (use_u4_fused && ps.k16_bb && steps == 16u && buf_a != buf_b) {
                // Single-dispatch fused uint4 load -> 16 steps -> uint4 store (ZERO barriers, ZERO planar IO!)
                [enc setComputePipelineState:ps.k16_bb];
                [enc setBuffer:buf_a offset:0 atIndex:0];
                [enc setBuffer:buf_b offset:0 atIndex:1];
                [enc setBytes:&step_p length:sizeof(step_p) atIndex:2];
                [enc dispatchThreadgroups:ng_k16 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                uint64_t rem = steps;
                bool fused_stored = false;
                if (use_u4_fused) {
                    [enc setComputePipelineState:ps.k16_bp];
                    [enc setBuffer:buf_a offset:0 atIndex:0];
                    [enc setBuffer:cur_p offset:0 atIndex:1];
                    [enc setBytes:&step_p length:sizeof(step_p) atIndex:2];
                    [enc dispatchThreadgroups:ng_k16 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    rem -= 16u;
                } else {
                    [enc setComputePipelineState:(use_u4_pack ? ctx.pso_pack_2bit_u4 : ctx.pso_pack_2bit)];
                    [enc setBuffer:buf_a offset:0 atIndex:0];
                    [enc setBuffer:cur_p offset:0 atIndex:1];
                    [enc setBytes:&pack_p length:sizeof(pack_p) atIndex:2];
                    [enc dispatchThreadgroups:ng_pack threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                while (rem > 0) {
                    if (use_u4_fused && rem == 16u) {
                        step_p.K = 16u;
                        [enc setComputePipelineState:ps.k16_pb];
                        [enc setBuffer:cur_p offset:0 atIndex:0];
                        [enc setBuffer:buf_b offset:0 atIndex:1];
                        [enc setBytes:&step_p length:sizeof(step_p) atIndex:2];
                        [enc dispatchThreadgroups:ng_k16 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        rem = 0;
                        fused_stored = true;
                        break;
                    }
                    uint32_t k_cur = static_cast<uint32_t>(std::min<uint64_t>(rem, 16u));
                    step_p.K = k_cur;
                    uint32_t out_rows = 256u - 2u * k_cur;
                    MTLSize ng_bs = MTLSizeMake((words_x + 6u) / 7u, (height + out_rows - 1u) / out_rows, 1);
                    [enc setComputePipelineState:(k_cur == 16u ? ps.k16 : ps.kvar)];
                    [enc setBuffer:cur_p offset:0 atIndex:0];
                    [enc setBuffer:nxt_p offset:0 atIndex:1];
                    [enc setBytes:&step_p length:sizeof(step_p) atIndex:2];
                    [enc dispatchThreadgroups:ng_bs threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    std::swap(cur_p, nxt_p);
                    rem -= k_cur;
                }

                if (!fused_stored) {
                    [enc setComputePipelineState:(use_u4_pack ? ctx.pso_unpack_2bit_u4 : ctx.pso_unpack_2bit)];
                    [enc setBuffer:cur_p offset:0 atIndex:0];
                    [enc setBuffer:buf_b offset:0 atIndex:1];
                    [enc setBytes:&pack_p length:sizeof(pack_p) atIndex:2];
                    [enc dispatchThreadgroups:ng_pack threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            [enc endEncoding];

            if (out_kernel_name) {
                std::ostringstream oss;
                oss << "MultiState(k=" << rule.num_states << ",BitSliced2-K16"
                    << (rp.all_ones ? "-CSA)" : (rp.w_mode == 1u ? "-OT-CSA)" : "-Wallace)"));
                *out_kernel_name = oss.str();
            }
            return true;
        }
    }

    MultiStateParams params = make_ms_params(rule, width, height, stride, boundary, rp);

    const bool aligned4 = (width >= 16 && height >= 16 && (width & 3u) == 0u && (stride & 3u) == 0u);
    const bool use_swar_k8 = aligned4 && rp.swar_safe && (steps >= 8);
    const bool use_reg_u4  = aligned4 && rp.short_safe && (rule.multistate_lut.size() <= 256u);

    uint64_t rem = steps;
    const uint64_t k8_iters = use_swar_k8 ? (rem / 8) : 0;
    rem -= k8_iters * 8;
    const bool use_k4 = (rem >= 4 && width >= 16 && height >= 16);
    const uint64_t k4_iters = use_k4 ? (rem / 4) : 0;
    rem -= k4_iters * 4;
    const uint64_t rem_1 = rem;

    id<MTLBuffer> cur_buf = buf_a;
    id<MTLBuffer> nxt_buf = buf_b;
    id<MTLBuffer> lut_buf = (__bridge id<MTLBuffer>)mtl_lut_buf;

    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    uint64_t dispatches = 0;
    auto dispatch_one = [&](id<MTLComputePipelineState> pso, MTLSize ng) {
        [enc setComputePipelineState:pso];
        [enc setBuffer:cur_buf offset:0 atIndex:0];
        [enc setBuffer:nxt_buf offset:0 atIndex:1];
        [enc setBuffer:lut_buf offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:ng threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        std::swap(cur_buf, nxt_buf);
        dispatches++;
    };

    MTLSize ng_k8  = MTLSizeMake(((width >> 2) + 27u) / 28u, (height + 111u) / 112u, 1);
    MTLSize ng_reg = MTLSizeMake(((width >> 2) + 29u) / 30u, (height + 55u) / 56u, 1);
    MTLSize ng_k4  = MTLSizeMake((width + 31u) / 32u, (height + 31u) / 32u, 1);
    MTLSize ng_1   = MTLSizeMake((width + 31u) / 32u, (height + 15u) / 16u, 1);

    for (uint64_t i = 0; i < k8_iters; ++i) {
        dispatch_one(rp.all_ones ? ctx.pso_swar_k8_ones : ctx.pso_swar_k8_gen, ng_k8);
    }
    for (uint64_t i = 0; i < k4_iters; ++i) {
        if (use_reg_u4) dispatch_one(ctx.pso_reg_u4_k4_gen, ng_reg);
        else            dispatch_one(ctx.pso_k4, ng_k4);
    }
    for (uint64_t i = 0; i < rem_1; ++i) {
        dispatch_one(ctx.pso_1, ng_1);
    }
    [enc endEncoding];

    if (out_kernel_name) {
        std::ostringstream oss;
        oss << "MultiState(k=" << rule.num_states;
        if (k8_iters > 0) oss << (rp.all_ones ? ",SwarU4K8Ones)" : ",SwarU4K8Gen)");
        else if (k4_iters > 0) oss << (use_reg_u4 ? ",RegU4K4)" : ",TgK4)");
        else oss << ",Tg1)";
        *out_kernel_name = oss.str();
    }
    return (dispatches & 1ULL) != 0;
}

} // namespace ca
