// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#include "ca/hashlife.hpp"

#include "ca/cpu_engine.hpp"
#include "ca/synth.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__aarch64__)
#include <arm_acle.h>
#include <arm_neon.h>
#endif

#if defined(__APPLE__) || defined(__linux__)
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ca {

namespace {

static constexpr uint32_t INVALID_NODE = 0xFFFFFFFFu;
static constexpr uint32_t LEAF_BIT = 0x80000000u;
static constexpr uint32_t LEAF_MASK = 0x7FFFFFFFu;
static constexpr uint32_t MAX_TREE_LEVEL = 60;
static constexpr uint8_t CTRL_EMPTY = 0x80u;
static constexpr uint64_t POP_UNKNOWN = 0xFFFFFFFFFFFFFFFEULL;

// Minimal zero-overhead contiguous pool for trivially copyable PODs (Node, uint64_t).
// Separates hot unchecked push from cold noinline grow() so insert_node_slow / insert_leaf_slow
// compile as zero-spill, zero-stack-frame leaf functions!
template <typename T>
class PodVec {
    static_assert(std::is_trivially_copyable_v<T>, "PodVec requires trivially copyable T");
public:
    PodVec() = default;
    ~PodVec() { std::free(ptr_); }
    PodVec(const PodVec&) = delete;
    PodVec& operator=(const PodVec&) = delete;

    inline T* data() noexcept { return ptr_; }
    inline const T* data() const noexcept { return ptr_; }
    inline size_t size() const noexcept { return len_; }
    inline size_t capacity() const noexcept { return cap_; }
    inline T& operator[](size_t i) noexcept { return ptr_[i]; }
    inline const T& operator[](size_t i) const noexcept { return ptr_[i]; }

    void reserve(size_t new_cap) {
        if (new_cap <= cap_) return;
        T* p = static_cast<T*>(std::realloc(ptr_, new_cap * sizeof(T)));
        if (!p) throw std::bad_alloc();
        ptr_ = p;
        cap_ = new_cap;
    }

    __attribute__((noinline))
    void grow() {
        size_t next_cap = (cap_ == 0) ? 1024 : (cap_ * 2);
        reserve(next_cap);
    }

    inline void push_back_unchecked(const T& v) noexcept {
        ptr_[len_++] = v;
    }

    inline void push_back(const T& v) {
        if (__builtin_expect(len_ == cap_, 0)) grow();
        ptr_[len_++] = v;
    }

    void swap(PodVec& other) noexcept {
        std::swap(ptr_, other.ptr_);
        std::swap(len_, other.len_);
        std::swap(cap_, other.cap_);
    }

private:
    T* ptr_ = nullptr;
    size_t len_ = 0;
    size_t cap_ = 0;
};

static inline uint64_t sat_add(uint64_t a, uint64_t b) {
    uint64_t r = a + b;
    return (r < a) ? std::numeric_limits<uint64_t>::max() : r;
}

static inline uint32_t hash_leaf(uint64_t bits) {
#if defined(__aarch64__)
    return __crc32cd(1u, bits);
#else
    uint64_t h = (bits ^ 0x9e3779b97f4a7c15ULL) * 0xbf58476d1ce4e5b9ULL;
    return static_cast<uint32_t>(h ^ (h >> 32));
#endif
}

static inline uint32_t hash_node_ab_cd(uint64_t ab, uint64_t cd) {
#if defined(__aarch64__)
    uint32_t c = __crc32cd(1u, ab);
    return __crc32cd(c, cd);
#else
    uint64_t h = (ab * 0x9e3779b97f4a7c15ULL) ^ (cd * 0xbf58476d1ce4e5b9ULL);
    return static_cast<uint32_t>(h ^ (h >> 32));
#endif
}

static inline uint64_t hash_partial_key(uint64_t key) {
#if defined(__aarch64__)
    return __crc32cd(0xd6e8feb8u, key);
#else
    uint64_t h = (key ^ 0xd6e8feb86659fd93ULL) * 0x94d049bb133111ebULL;
    return h ^ (h >> 32);
#endif
}

// 32-bit flat linear-probe hash table for `leaf_table` (2-load latency, <=50% load, 32 KB L1D).
struct FlatLeafTable {
    uint32_t* slots_ptr = nullptr;
    size_t mask = 0;
    size_t cap = 0;
    size_t count = 0;
    size_t grow_limit = 0;
    std::unique_ptr<uint32_t[]> slots_buf;

    void init(size_t new_cap) {
        cap = new_cap;
        mask = new_cap - 1;
        count = 0;
        grow_limit = (new_cap * 5) / 8;
        slots_buf.reset(new uint32_t[new_cap]);
        std::memset(slots_buf.get(), 0xFF, new_cap * sizeof(uint32_t));
        slots_ptr = slots_buf.get();
    }

    inline void set_entry(size_t pos, uint32_t val) {
        slots_ptr[pos] = val;
    }

    inline void insert_unique(uint32_t h, uint32_t val) {
        size_t idx = static_cast<size_t>(h) & mask;
        uint32_t* const sptr = slots_ptr;
        while (sptr[idx] != INVALID_NODE) {
            idx = (idx + 1) & mask;
        }
        sptr[idx] = val;
        count++;
    }
};

// 8-way sliding-window SWAR GPR SwissTable for `node_table` (7-bit tag filtering in L1D,
// ZERO GPR<->NEON crossing, ZERO probe-length branch mispredicts!).
// Only `ctrl` (1 byte/slot) is memset in init(); `slots` stays uninitialized (zero init traffic!).
struct SwissTable {
    uint8_t* ctrl_ptr = nullptr;
    uint32_t* slots_ptr = nullptr;
    size_t mask = 0; // cap - 1
    size_t cap = 0;
    size_t count = 0;
    size_t grow_limit = 0;
    std::unique_ptr<uint8_t[]> ctrl_buf;
    std::unique_ptr<uint32_t[]> slots_buf;

    void init(size_t new_cap) {
        cap = new_cap;
        mask = new_cap - 1;
        count = 0;
        grow_limit = (new_cap * 13) / 16; // 81.25% load factor (eliminates late rehashes)
        ctrl_buf.reset(new uint8_t[new_cap + 8]);
        std::memset(ctrl_buf.get(), CTRL_EMPTY, new_cap + 8);
        slots_buf.reset(new uint32_t[new_cap + 8]);
        ctrl_ptr = ctrl_buf.get();
        slots_ptr = slots_buf.get();
    }

    inline void set_entry(size_t pos, uint8_t h2, uint32_t val) {
        ctrl_ptr[pos] = h2;
        slots_ptr[pos] = val;
        if (__builtin_expect(pos < 8, 0)) {
            ctrl_ptr[cap + pos] = h2;
            slots_ptr[cap + pos] = val;
        }
    }

    inline void insert_unique(uint32_t h, uint32_t val) {
        const uint8_t h2 = static_cast<uint8_t>(h >> 25);
        size_t idx = static_cast<size_t>(h) & mask;
        const uint8_t* const cptr = ctrl_ptr;
        while (true) {
            uint64_t grp;
            std::memcpy(&grp, cptr + idx, 8);
            const uint64_t emp = grp & 0x8080808080808080ULL;
            if (__builtin_expect(emp != 0, 1)) {
                const uint32_t off = static_cast<uint32_t>(__builtin_ctzll(emp) >> 3);
                set_entry((idx + off) & mask, h2, val);
                count++;
                return;
            }
            idx = (idx + 8) & mask;
        }
    }
};

// Pack 4 8x8 macro-leaves (nw, ne, sw, se) into 4 uint64_t words (q0..q3),
// where each uint64_t holds 4 consecutive 16-bit rows:
//   q0: rows 0..3,  q1: rows 4..7,  q2: rows 8..11,  q3: rows 12..15.
// Within each 16-bit lane, bit x (0..15) is column x (LSB = westmost).
static inline void pack_16x16_to_4x64(uint64_t nw, uint64_t ne, uint64_t sw, uint64_t se,
                                      uint64_t& q0, uint64_t& q1, uint64_t& q2, uint64_t& q3) {
#if defined(__aarch64__)
    uint8x8_t vnw = vcreate_u8(nw);
    uint8x8_t vne = vcreate_u8(ne);
    uint8x8_t vsw = vcreate_u8(sw);
    uint8x8_t vse = vcreate_u8(se);
    q0 = vget_lane_u64(vreinterpret_u64_u8(vzip1_u8(vnw, vne)), 0);
    q1 = vget_lane_u64(vreinterpret_u64_u8(vzip2_u8(vnw, vne)), 0);
    q2 = vget_lane_u64(vreinterpret_u64_u8(vzip1_u8(vsw, vse)), 0);
    q3 = vget_lane_u64(vreinterpret_u64_u8(vzip2_u8(vsw, vse)), 0);
#else
    auto spread4 = [](uint32_t v) -> uint64_t {
        uint64_t x = v;
        x = (x | (x << 16)) & 0x0000FFFF0000FFFFULL;
        x = (x | (x << 8)) & 0x00FF00FF00FF00FFULL;
        return x;
    };
    q0 = spread4(uint32_t(nw)) | (spread4(uint32_t(ne)) << 8);
    q1 = spread4(uint32_t(nw >> 32)) | (spread4(uint32_t(ne >> 32)) << 8);
    q2 = spread4(uint32_t(sw)) | (spread4(uint32_t(se)) << 8);
    q3 = spread4(uint32_t(sw >> 32)) | (spread4(uint32_t(se >> 32)) << 8);
#endif
}

// Extract centered 8x8 (rows 4..11, cols 4..11) from (q1, q2) back into a single 8x8 leaf uint64_t.
static inline uint64_t unpack_center_8x8(uint64_t q1, uint64_t q2) {
#if defined(__aarch64__)
    uint8x8_t lo = vcreate_u8(q1 >> 4);
    uint8x8_t hi = vcreate_u8(q2 >> 4);
    return vget_lane_u64(vreinterpret_u64_u8(vuzp1_u8(lo, hi)), 0);
#else
    auto compact4 = [](uint64_t x) -> uint64_t {
        x &= 0x00FF00FF00FF00FFULL;
        x = (x | (x >> 8)) & 0x0000FFFF0000FFFFULL;
        x = (x | (x >> 16)) & 0x00000000FFFFFFFFULL;
        return x;
    };
    return compact4(q1 >> 4) | (compact4(q2 >> 4) << 32);
#endif
}

// Extract centered 8x8 (rows 4..11, cols 4..11) directly from 4 8x8 leaves at 0 steps.
static inline uint64_t center_8x8_zero_step(uint64_t nw, uint64_t ne, uint64_t sw, uint64_t se) {
    uint64_t top4 = ((nw >> 36) & 0x0F0F0F0FULL) | (((ne >> 32) & 0x0F0F0F0FULL) << 4);
    uint64_t bot4 = ((sw >> 4) & 0x0F0F0F0FULL) | ((se & 0x0F0F0F0FULL) << 4);
    return top4 | (bot4 << 32);
}

// Ultra-fast bit-parallel 64-bit Game of Life (B3/S23) row step (non-ARM64 fallback)
static inline uint64_t step_gol_u64(uint64_t top, uint64_t mid, uint64_t bot) {
    uint64_t nw = top << 1, n = top, ne = top >> 1;
    uint64_t w = mid << 1, c = mid, e = mid >> 1;
    uint64_t sw = bot << 1, s = bot, se = bot >> 1;

    uint64_t x0 = nw ^ n;
    uint64_t a0 = x0 ^ ne;
    uint64_t a1 = (nw & n) | (ne & x0);

    uint64_t x1 = sw ^ s;
    uint64_t b0 = x1 ^ se;
    uint64_t b1 = (sw & s) | (se & x1);

    uint64_t c0 = w ^ e;
    uint64_t c1 = w & e;

    uint64_t x2 = a0 ^ b0;
    uint64_t s0 = x2 ^ c0;
    uint64_t d1 = (a0 & b0) | (c0 & x2);

    uint64_t x3 = a1 ^ b1;
    uint64_t e1 = x3 ^ c1;
    uint64_t e2 = (a1 & b1) | (c1 & x3);

    uint64_t s1 = e1 ^ d1;
    uint64_t f2 = e1 & d1;
    return ~(e2 | f2) & s1 & (s0 | c);
}

#if defined(__aarch64__)
// True 1-cycle ARM64 NEON BSL/BIT preventing LLVM DAGCombiner from expanding MAJ into 3-4 ops!
static inline uint16x8_t hl_bsl(uint16x8_t sel, uint16x8_t if1, uint16x8_t if0) {
    __asm__("bsl %0.16b, %1.16b, %2.16b" : "+w"(sel) : "w"(if1), "w"(if0));
    return sel;
}
static inline uint16x8_t hl_bit(uint16x8_t sel, uint16x8_t if1, uint16x8_t if0) {
    __asm__("bit %0.16b, %1.16b, %2.16b" : "+w"(if0) : "w"(if1), "w"(sel));
    return if0;
}
static inline uint16x8_t hl_eor3(uint16x8_t a, uint16x8_t b, uint16x8_t c) {
    return vreinterpretq_u16_u64(veor3q_u64(vreinterpretq_u64_u16(a),
                                            vreinterpretq_u64_u16(b),
                                            vreinterpretq_u64_u16(c)));
}

// Pack 4 8x8 macro-leaves into TWO 128-bit NEON registers (r_top = rows 0..7, r_bot = rows 8..15)
// in just 2 zip instructions (zip1 + zip2)!
static inline void pack_16x16_to_2x128(uint64_t nw, uint64_t ne, uint64_t sw, uint64_t se,
                                       uint16x8_t& r_top, uint16x8_t& r_bot) {
    uint8x16_t lo_src = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(nw), vcreate_u64(sw)));
    uint8x16_t hi_src = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(ne), vcreate_u64(se)));
    r_top = vreinterpretq_u16_u8(vzip1q_u8(lo_src, hi_src));
    r_bot = vreinterpretq_u16_u8(vzip2q_u8(lo_src, hi_src));
}

// Unpack center 8x8 (cols 4..11 of rows 4..11 in r_mid) in 2 instructions (ushr + xtn)!
static inline uint64_t unpack_center_8x8_neon(uint16x8_t r_mid) {
    uint8x8_t out8 = vmovn_u16(vshrq_n_u16(r_mid, 4));
    return vget_lane_u64(vreinterpret_u64_u8(out8), 0);
}

// 1-wide NEON GoL step (8 rows at once) using true BSL + eq1 reduction
static inline uint16x8_t step_gol_1reg_neon(uint16x8_t n, uint16x8_t c, uint16x8_t s) {
    uint16x8_t nw = vshlq_n_u16(n, 1), ne = vshrq_n_u16(n, 1);
    uint16x8_t dt_n = veorq_u16(nw, ne);
    uint16x8_t hs_n = veorq_u16(dt_n, n);
    uint16x8_t hc_n = hl_bsl(dt_n, n, nw);

    uint16x8_t sw = vshlq_n_u16(s, 1), se = vshrq_n_u16(s, 1);
    uint16x8_t dt_s = veorq_u16(sw, se);
    uint16x8_t hs_s = veorq_u16(dt_s, s);
    uint16x8_t hc_s = hl_bsl(dt_s, s, sw);

    uint16x8_t w = vshlq_n_u16(c, 1), e = vshrq_n_u16(c, 1);
    uint16x8_t ms = veorq_u16(w, e);
    uint16x8_t mc = vandq_u16(w, e);

    uint16x8_t d0 = veorq_u16(hs_n, hs_s);
    uint16x8_t b0 = veorq_u16(d0, ms);
    uint16x8_t ca0 = hl_bsl(d0, ms, hs_n);

    uint16x8_t d1 = veorq_u16(hc_n, hc_s);
    uint16x8_t t1 = veorq_u16(d1, mc);
    uint16x8_t ca1 = hl_bsl(d1, mc, hc_n);

    uint16x8_t eq1 = vbicq_u16(veorq_u16(t1, ca0), ca1);
    return vandq_u16(eq1, vorrq_u16(b0, c));
}

// Horizontal-first 2-wide NEON GoL step on ALL 16 rows simultaneously (r_top + r_bot)!
__attribute__((always_inline))
static inline void step_gol_2reg_neon(uint16x8_t& r_top, uint16x8_t& r_bot) {
    const uint16x8_t zero = vdupq_n_u16(0);

    // Horizontal 3-cell CSA computed ONCE per row register (4 shifts total instead of 12!)
    uint16x8_t wt = vshlq_n_u16(r_top, 1), et = vshrq_n_u16(r_top, 1);
    uint16x8_t dt = veorq_u16(wt, et);
    uint16x8_t mct = vandq_u16(wt, et);
    uint16x8_t hst = veorq_u16(dt, r_top);
    uint16x8_t hct = hl_bit(dt, r_top, wt);

    uint16x8_t wb = vshlq_n_u16(r_bot, 1), eb = vshrq_n_u16(r_bot, 1);
    uint16x8_t db = veorq_u16(wb, eb);
    uint16x8_t mcb = vandq_u16(wb, eb);
    uint16x8_t hsb = veorq_u16(db, r_bot);
    uint16x8_t hcb = hl_bit(db, r_bot, wb);

    // Vertical neighbors via 1-cycle EXT
    uint16x8_t hs_nt = vextq_u16(zero, hst, 7);
    uint16x8_t hc_nt = vextq_u16(zero, hct, 7);
    uint16x8_t hs_st = vextq_u16(hst, hsb, 1);
    uint16x8_t hc_st = vextq_u16(hct, hcb, 1);

    uint16x8_t hs_nb = vextq_u16(hst, hsb, 7);
    uint16x8_t hc_nb = vextq_u16(hct, hcb, 7);
    uint16x8_t hs_sb = vextq_u16(hsb, zero, 1);
    uint16x8_t hc_sb = vextq_u16(hcb, zero, 1);

    // Vertical CSA + eq1 GoL (interleaved top + bot for 4-wide M-series ILP)
    uint16x8_t d0t = veorq_u16(hs_nt, hs_st);
    uint16x8_t d0b = veorq_u16(hs_nb, hs_sb);
    uint16x8_t b0t = veorq_u16(d0t, dt);
    uint16x8_t b0b = veorq_u16(d0b, db);
    uint16x8_t ca0t = hl_bsl(d0t, dt, hs_nt);
    uint16x8_t ca0b = hl_bsl(d0b, db, hs_nb);

    uint16x8_t d1t = veorq_u16(hc_nt, hc_st);
    uint16x8_t d1b = veorq_u16(hc_nb, hc_sb);
    uint16x8_t t1t = veorq_u16(d1t, mct);
    uint16x8_t t1b = veorq_u16(d1b, mcb);
    uint16x8_t ca1t = hl_bsl(d1t, mct, hc_nt);
    uint16x8_t ca1b = hl_bsl(d1b, mcb, hc_nb);

    uint16x8_t eq1t = vbicq_u16(veorq_u16(t1t, ca0t), ca1t);
    uint16x8_t eq1b = vbicq_u16(veorq_u16(t1b, ca0b), ca1b);
    r_top = vandq_u16(eq1t, vorrq_u16(b0t, r_top));
    r_bot = vandq_u16(eq1b, vorrq_u16(b0b, r_bot));
}

__attribute__((always_inline))
static inline uint64_t finish_gol_mid_neon(uint16x8_t r_top, uint16x8_t r_bot) {
    uint16x8_t n_mid = vextq_u16(r_top, r_bot, 3);
    uint16x8_t c_mid = vextq_u16(r_top, r_bot, 4);
    uint16x8_t s_mid = vextq_u16(r_top, r_bot, 5);
    return unpack_center_8x8_neon(step_gol_1reg_neon(n_mid, c_mid, s_mid));
}

__attribute__((always_inline))
static inline uint64_t eval_l4_gol_k4_neon(uint64_t nw, uint64_t ne, uint64_t sw, uint64_t se) {
    uint16x8_t r_top, r_bot;
    pack_16x16_to_2x128(nw, ne, sw, se, r_top, r_bot);
    step_gol_2reg_neon(r_top, r_bot);
    step_gol_2reg_neon(r_top, r_bot);
    step_gol_2reg_neon(r_top, r_bot);
    return finish_gol_mid_neon(r_top, r_bot);
}

static inline uint64_t eval_l4_gol_neon(uint64_t nw, uint64_t ne, uint64_t sw, uint64_t se, uint32_t k) {
    if (__builtin_expect(k == 4, 1)) {
        return eval_l4_gol_k4_neon(nw, ne, sw, se);
    }
    uint16x8_t r_top, r_bot;
    pack_16x16_to_2x128(nw, ne, sw, se, r_top, r_bot);
    if (k == 2) {
        step_gol_2reg_neon(r_top, r_bot);
    }
    return finish_gol_mid_neon(r_top, r_bot);
}

// NEON JIT function pointers for arbitrary 512-bit MooreGeneral Level-4 macro-leaf evaluation
using HlL4NeonK4Fn = uint64_t (*)(uint64_t nw, uint64_t ne, uint64_t sw, uint64_t se);
using HlL4NeonKFn = uint64_t (*)(uint64_t nw, uint64_t ne, uint64_t sw, uint64_t se, uint32_t k);
using HlL4NeonK4BatchFn = void (*)(const uint64_t* in4m, uint64_t* outm, uint32_t m);

#if defined(__APPLE__) || defined(__linux__)
struct CompiledHlNeon {
    void* dl_handle = nullptr;
    HlL4NeonK4Fn fn_k4 = nullptr;
    HlL4NeonKFn fn_k = nullptr;
    HlL4NeonK4BatchFn fn_k4_batch = nullptr;
    bool valid = false;
};

class HashLifeNeonJitCache {
public:
    static HashLifeNeonJitCache& instance() {
        static HashLifeNeonJitCache cache;
        return cache;
    }

    const CompiledHlNeon* get_or_compile(const Rule& rule) {
        const uint64_t h = rule.hash64();
        {
            std::lock_guard<std::mutex> lk(mtx_);
            auto it = map_.find(h);
            if (it != map_.end()) {
                return it->second.valid ? &it->second : nullptr;
            }
        }

        SynthesizedCircuit circuit = synthesize_rule(rule, TargetArch::ARM64);
        if (circuit.input_kind != CircuitInputKind::MooreDirect9) {
            std::lock_guard<std::mutex> lk(mtx_);
            map_.emplace(h, CompiledHlNeon{});
            return nullptr;
        }

        static constexpr const char* kDefaults[9] = {"nw", "n", "ne", "w", "c", "e", "sw", "s", "se"};
        std::ostringstream os;
        os << "#include <arm_neon.h>\n";
        os << "#include <stdint.h>\n\n";
        // True 1-cycle ARM64 BIT preventing LLVM DAGCombiner from expanding BSL into and+bic+orr!
        // Uses BIT (+w on `b`) instead of BSL (+w on `sel`) because `sel` is typically a reused
        // input variable while `b` is a dead temporary -> slashes redundant `mov.16b` copies!
        os << "__attribute__((always_inline)) static inline uint64x2_t hl_true_bsl("
              "uint64x2_t sel, uint64x2_t a, uint64x2_t b) {\n";
        os << "    __asm__(\"bit %0.16b, %1.16b, %2.16b\" : \"+w\"(b) : \"w\"(a), \"w\"(sel));\n";
        os << "    return b;\n}\n\n";
        os << "__attribute__((always_inline)) static inline uint64x2_t eval_neon(";
        for (int i = 0; i < 9; ++i) {
            if (i > 0) os << ", ";
            const std::string& nm = (static_cast<size_t>(i) < circuit.input_names.size() &&
                                     !circuit.input_names[i].empty())
                                        ? circuit.input_names[i]
                                        : std::string(kDefaults[i]);
            os << "uint64x2_t " << nm;
        }
        os << ") {\n";
        std::string body = circuit.emit_c_neon_body();
        for (size_t p = 0; (p = body.find("vbslq_u64(", p)) != std::string::npos; p += 12) {
            body.replace(p, 10, "hl_true_bsl(");
        }
        os << body << "\n}\n\n";

        os << "typedef struct { uint16x8_t t, b; } Pair16;\n";
        os << "__attribute__((always_inline)) static inline Pair16 step_2reg(uint16x8_t rt, uint16x8_t rb) {\n";
        os << "    const uint16x8_t zero = vdupq_n_u16(0);\n";
        os << "    uint16x8_t wt = vshlq_n_u16(rt, 1), et = vshrq_n_u16(rt, 1);\n";
        os << "    uint16x8_t wb = vshlq_n_u16(rb, 1), eb = vshrq_n_u16(rb, 1);\n";
        os << "    uint16x8_t nt = vextq_u16(zero, rt, 7), st = vextq_u16(rt, rb, 1);\n";
        os << "    uint16x8_t nwt = vextq_u16(zero, wt, 7), net = vextq_u16(zero, et, 7);\n";
        os << "    uint16x8_t swt = vextq_u16(wt, wb, 1), set = vextq_u16(et, eb, 1);\n";
        os << "    uint16x8_t nb = vextq_u16(rt, rb, 7), sb = vextq_u16(rb, zero, 1);\n";
        os << "    uint16x8_t nwb = vextq_u16(wt, wb, 7), neb = vextq_u16(et, eb, 7);\n";
        os << "    uint16x8_t swb = vextq_u16(wb, zero, 1), seb = vextq_u16(eb, zero, 1);\n";
        os << "    Pair16 p;\n";
        os << "    p.t = vreinterpretq_u16_u64(eval_neon(\n";
        os << "        vreinterpretq_u64_u16(nwt), vreinterpretq_u64_u16(nt), vreinterpretq_u64_u16(net),\n";
        os << "        vreinterpretq_u64_u16(wt),  vreinterpretq_u64_u16(rt), vreinterpretq_u64_u16(et),\n";
        os << "        vreinterpretq_u64_u16(swt), vreinterpretq_u64_u16(st), vreinterpretq_u64_u16(set)));\n";
        os << "    p.b = vreinterpretq_u16_u64(eval_neon(\n";
        os << "        vreinterpretq_u64_u16(nwb), vreinterpretq_u64_u16(nb), vreinterpretq_u64_u16(neb),\n";
        os << "        vreinterpretq_u64_u16(wb),  vreinterpretq_u64_u16(rb), vreinterpretq_u64_u16(eb),\n";
        os << "        vreinterpretq_u64_u16(swb), vreinterpretq_u64_u16(sb), vreinterpretq_u64_u16(seb)));\n";
        os << "    return p;\n";
        os << "}\n\n";

        os << "__attribute__((always_inline)) static inline uint64_t step_mid_unpack(uint16x8_t rt, uint16x8_t rb) {\n";
        os << "    uint16x8_t n = vextq_u16(rt, rb, 3);\n";
        os << "    uint16x8_t c = vextq_u16(rt, rb, 4);\n";
        os << "    uint16x8_t s = vextq_u16(rt, rb, 5);\n";
        os << "    uint16x8_t nw = vshlq_n_u16(n, 1), ne = vshrq_n_u16(n, 1);\n";
        os << "    uint16x8_t w  = vshlq_n_u16(c, 1), e  = vshrq_n_u16(c, 1);\n";
        os << "    uint16x8_t sw = vshlq_n_u16(s, 1), se = vshrq_n_u16(s, 1);\n";
        os << "    uint16x8_t out = vreinterpretq_u16_u64(eval_neon(\n";
        os << "        vreinterpretq_u64_u16(nw), vreinterpretq_u64_u16(n), vreinterpretq_u64_u16(ne),\n";
        os << "        vreinterpretq_u64_u16(w),  vreinterpretq_u64_u16(c), vreinterpretq_u64_u16(e),\n";
        os << "        vreinterpretq_u64_u16(sw), vreinterpretq_u64_u16(s), vreinterpretq_u64_u16(se)));\n";
        os << "    uint8x8_t out8 = vmovn_u16(vshrq_n_u16(out, 4));\n";
        os << "    return vget_lane_u64(vreinterpret_u64_u8(out8), 0);\n";
        os << "}\n\n";

        os << "uint64_t sfca_hl_l4_neon_k4(uint64_t nw, uint64_t ne, uint64_t sw, uint64_t se) {\n";
        os << "    uint8x16_t lo_src = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(nw), vcreate_u64(sw)));\n";
        os << "    uint8x16_t hi_src = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(ne), vcreate_u64(se)));\n";
        os << "    Pair16 p = { vreinterpretq_u16_u8(vzip1q_u8(lo_src, hi_src)),\n";
        os << "                 vreinterpretq_u16_u8(vzip2q_u8(lo_src, hi_src)) };\n";
        os << "    p = step_2reg(p.t, p.b);\n";
        os << "    p = step_2reg(p.t, p.b);\n";
        os << "    p = step_2reg(p.t, p.b);\n";
        os << "    return step_mid_unpack(p.t, p.b);\n";
        os << "}\n\n";

        os << "uint64_t sfca_hl_l4_neon_k(uint64_t nw, uint64_t ne, uint64_t sw, uint64_t se, uint32_t k) {\n";
        os << "    uint8x16_t lo_src = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(nw), vcreate_u64(sw)));\n";
        os << "    uint8x16_t hi_src = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(ne), vcreate_u64(se)));\n";
        os << "    Pair16 p = { vreinterpretq_u16_u8(vzip1q_u8(lo_src, hi_src)),\n";
        os << "                 vreinterpretq_u16_u8(vzip2q_u8(lo_src, hi_src)) };\n";
        os << "    for (uint32_t s = 1; s < k; ++s) {\n";
        os << "        p = step_2reg(p.t, p.b);\n";
        os << "    }\n";
        os << "    return step_mid_unpack(p.t, p.b);\n";
        os << "}\n\n";

        // Step-interleaved multi-block NEON batch evaluator (m <= 9) saturating all 4 NEON pipes!
        os << "void sfca_hl_l4_neon_k4_batch(const uint64_t* in4m, uint64_t* outm, uint32_t m) {\n";
        os << "    Pair16 p[9];\n";
        os << "    for (uint32_t i = 0; i < m; ++i) {\n";
        os << "        uint8x16_t lo = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(in4m[4*i]), vcreate_u64(in4m[4*i+2])));\n";
        os << "        uint8x16_t hi = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(in4m[4*i+1]), vcreate_u64(in4m[4*i+3])));\n";
        os << "        p[i].t = vreinterpretq_u16_u8(vzip1q_u8(lo, hi));\n";
        os << "        p[i].b = vreinterpretq_u16_u8(vzip2q_u8(lo, hi));\n";
        os << "    }\n";
        os << "    for (int s = 0; s < 3; ++s) {\n";
        os << "        for (uint32_t i = 0; i < m; ++i) {\n";
        os << "            p[i] = step_2reg(p[i].t, p[i].b);\n";
        os << "        }\n";
        os << "    }\n";
        os << "    for (uint32_t i = 0; i < m; ++i) {\n";
        os << "        outm[i] = step_mid_unpack(p[i].t, p[i].b);\n";
        os << "    }\n";
        os << "}\n";

        constexpr const char* kCacheDir = "/tmp/sfca_jit_cache";
        mkdir(kCacheDir, 0755);

        uint64_t body_hash = 14695981039346656037ULL;
        for (unsigned char ch : body) {
            body_hash ^= ch;
            body_hash *= 1099511628211ULL;
        }
        char hex[64];
        std::snprintf(hex, sizeof(hex), "%016llx_%u_%08x",
                      static_cast<unsigned long long>(h),
                      static_cast<unsigned>(circuit.op_count),
                      static_cast<unsigned>(body_hash ^ (body_hash >> 32)));
        std::string dylib_path = std::string(kCacheDir) + "/sfca_hl_neon_v8_" + hex + ".dylib";

        struct stat st{};
        bool have_cached = (stat(dylib_path.c_str(), &st) == 0 && st.st_size > 0);
        if (!have_cached) {
            static std::atomic<uint64_t> seq{0};
            uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
            std::string tmp_c = std::string(kCacheDir) + "/hl_tmp_" + hex + "_" +
                                std::to_string(getpid()) + "_" + std::to_string(id) + ".c";
            std::string tmp_so = std::string(kCacheDir) + "/hl_tmp_" + hex + "_" +
                                 std::to_string(getpid()) + "_" + std::to_string(id) + ".dylib";
            {
                std::ofstream ofs(tmp_c);
                ofs << os.str();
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

        CompiledHlNeon res;
        void* handle = dlopen(dylib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (handle) {
            res.dl_handle = handle;
            res.fn_k4 = reinterpret_cast<HlL4NeonK4Fn>(dlsym(handle, "sfca_hl_l4_neon_k4"));
            res.fn_k = reinterpret_cast<HlL4NeonKFn>(dlsym(handle, "sfca_hl_l4_neon_k"));
            res.fn_k4_batch = reinterpret_cast<HlL4NeonK4BatchFn>(dlsym(handle, "sfca_hl_l4_neon_k4_batch"));
            if (res.fn_k4 && res.fn_k && res.fn_k4_batch) {
                res.valid = true;
            } else {
                dlclose(handle);
                res.dl_handle = nullptr;
            }
        }

        std::lock_guard<std::mutex> lk(mtx_);
        auto [it, inserted] = map_.emplace(h, std::move(res));
        if (!inserted && res.dl_handle) {
            dlclose(res.dl_handle);
        }
        return it->second.valid ? &it->second : nullptr;
    }

private:
    HashLifeNeonJitCache() = default;
    ~HashLifeNeonJitCache() {
        for (auto& kv : map_) {
            if (kv.second.dl_handle) {
                dlclose(kv.second.dl_handle);
            }
        }
    }
    std::mutex mtx_;
    std::unordered_map<uint64_t, CompiledHlNeon> map_;
};
#endif
#endif

// Compact 32-byte 16-byte-aligned internal quadtree node (2 nodes per 64B cache line, ZERO splits,
// 1-cycle `lsl #5` indexing!). Stores result_full (L-2) and result_half (L-3) inline; population
// is computed lazily on demand in population() (ZERO child loads/popcounts on insert!).
struct alignas(16) Node {
    uint32_t nw = 0;
    uint32_t ne = 0;
    uint32_t sw = 0;
    uint32_t se = 0;
    uint32_t result_full = INVALID_NODE; // Cached result at step_exp == level - 2
    uint32_t result_half = INVALID_NODE; // Cached result at step_exp == level - 3
    uint64_t pop = POP_UNKNOWN;          // Lazy exact pop (ZERO alloc on population()!)
};
static_assert(sizeof(Node) == 32, "Node must remain 32 bytes for 1-cycle shift indexing");

struct PartialCacheEntry {
    uint64_t key = 0xFFFFFFFFFFFFFFFFULL; // (uint64_t(node_id) << 8) | step_exp
    uint32_t val = INVALID_NODE;
    uint32_t pad = 0;
};

enum class StepKind : uint8_t {
    Const0,
    Const1,
    Identity,
    GameOfLife,
    MooreOT,
    VnOT,
    VnGeneral,
    JitNeon,
    JitU64,
    CircuitFallback,
    Table512Fallback
};

} // namespace

struct HashLifeEngine::Impl {
    // === HOT CACHE LINES (offsets 0..256): accessed on every node/leaf lookup & recursion ===
    PodVec<Node> nodes;
    SwissTable node_table;
    PodVec<uint64_t> leaves;
    FlatLeafTable leaf_table;
    size_t cache_hits = 0;
    size_t pin_top = 0;
    size_t max_nodes = (1ULL << 22);
    size_t gc_threshold = ((1ULL << 22) * 7) / 10;
    uint8_t need_gc = 0;
    StepKind step_kind = StepKind::Table512Fallback;
    uint8_t rule_all0 = 0;
    uint8_t rule_all1 = 0;
    uint8_t bg_state = 0;

    // Direct function pointers for hot k=4 Level-4 & Level-5 evaluation
    using EvalL4K4Fn = uint64_t (*)(const Impl*, uint64_t nw, uint64_t ne, uint64_t sw, uint64_t se);
    using EvalL4K4BatchFn = void (*)(const Impl*, const uint64_t* in4m, uint64_t* outm, uint32_t m);
    using EvalL5MissFn = uint32_t (*)(Impl*, uint32_t id);
    EvalL4K4Fn eval_l4_k4_fn = nullptr;
    EvalL4K4BatchFn eval_l4_k4_batch_fn = nullptr;
    EvalL5MissFn eval_l5_miss_fn = nullptr;

    // Canonical uniform nodes at each level (all-0 and all-1) — inline arrays, zero heap alloc!
    std::array<uint32_t, MAX_TREE_LEVEL + 1> zero_nodes{};
    std::array<uint32_t, MAX_TREE_LEVEL + 1> one_nodes{};

    // Current universe root & top-left world coordinate
    uint32_t root = INVALID_NODE;
    uint32_t root_level = 4;
    int64_t root_x = 0;
    int64_t root_y = 0;

    // Lazy-allocated auxiliary cache for rare partial step sizes (step_exp < level - 3)
    std::vector<PartialCacheEntry> partial_cache;
    size_t partial_count = 0;

    // === COLD / STEPPER-SPECIFIC STATE ===
    Rule rule;
    std::array<uint64_t, 9> ot_b{};
    std::array<uint64_t, 9> ot_s{};
    std::array<uint64_t, 5> vn_b{};
    std::array<uint64_t, 5> vn_s{};
    std::array<uint64_t, 32> vn32{};
#if defined(__aarch64__)
    std::array<uint16x8_t, 9> ot_b_v{};
    std::array<uint16x8_t, 9> ot_s_v{};
    struct SparseOtTerm {
        uint16x8_t p0, p1, p2, mb, ms;
    };
    SparseOtTerm sparse_ot[3]{};
    std::array<uint16x8_t, 5> vn_b_v{};
    std::array<uint16x8_t, 5> vn_s_v{};
    std::array<uint16x8_t, 32> vn32_v{};
    HlL4NeonK4Fn hl_jit_k4 = nullptr;
    HlL4NeonKFn hl_jit_k = nullptr;
    HlL4NeonK4BatchFn hl_jit_k4_batch = nullptr;
#endif

    // Compiled JIT / synthesized circuit fallback for arbitrary 512-bit Moore rules
    RowStepU64Fn jit_fn = nullptr;
    SynthesizedCircuit circuit;

    // Flat inline pin stack for mid-recursion safe compacting GC (zero stack canary!)
    static constexpr size_t PIN_FRAME_SIZE = 14;
    uint32_t pin_stack[128 * PIN_FRAME_SIZE];

    struct ScopedPinFrame {
        Impl* self;
        uint32_t* loc;
        explicit ScopedPinFrame(Impl* s, uint32_t id0) : self(s) {
            loc = self->pin_stack + self->pin_top;
            self->pin_top += PIN_FRAME_SIZE;
            loc[0] = id0;
            for (size_t i = 1; i < PIN_FRAME_SIZE; ++i) loc[i] = INVALID_NODE;
        }
        ~ScopedPinFrame() {
            self->pin_top -= PIN_FRAME_SIZE;
        }
    };

    explicit Impl(const Rule& r, size_t max_n) : rule(r) {
        if (rule.num_states != 2) {
            throw std::invalid_argument("HashLifeEngine only supports binary (2-state) rules");
        }
        max_nodes = std::max<size_t>(max_n, 4096);
        gc_threshold = std::max<size_t>(2048, (max_nodes * 7) / 10);
        need_gc = 0;

        rule_all0 = rule.eval_binary(0);
        rule_all1 = rule.eval_binary(511);

        init_stepper();

        leaves.reserve(4096);
        leaf_table.init(8192);
        nodes.reserve(16384);
        node_table.init(16384);
        partial_count = 0;

        zero_nodes.fill(INVALID_NODE);
        one_nodes.fill(INVALID_NODE);

        root_level = 4;
        root_x = 0;
        root_y = 0;
        bg_state = 0;
        root = get_uniform_node(4, 0);
    }

    void init_stepper() {
        eval_l5_miss_fn = &eval_level5_miss_direct_dispatch;
        switch (rule.rule_class) {
            case RuleClass::Constant0:
                step_kind = StepKind::Const0;
                return;
            case RuleClass::Constant1:
                step_kind = StepKind::Const1;
                return;
            case RuleClass::Identity:
                step_kind = StepKind::Identity;
                return;
            case RuleClass::MooreOuterTotalistic:
            case RuleClass::MooreTotalistic: {
                static constexpr uint32_t outer_bits[8] = {8, 7, 6, 5, 3, 2, 1, 0};
                uint32_t bmask = 0, smask = 0;
                for (uint32_t k = 0; k <= 8; ++k) {
                    uint32_t mask = 0;
                    for (uint32_t i = 0; i < k; ++i) mask |= (1u << outer_bits[i]);
                    uint8_t bv = rule.eval_binary(mask);
                    uint8_t sv = rule.eval_binary(mask | 16u);
                    ot_b[k] = bv ? ~0ULL : 0ULL;
                    ot_s[k] = sv ? ~0ULL : 0ULL;
#if defined(__aarch64__)
                    ot_b_v[k] = vdupq_n_u16(bv ? 0xFFFFu : 0u);
                    ot_s_v[k] = vdupq_n_u16(sv ? 0xFFFFu : 0u);
#endif
                    if (bv) bmask |= (1u << k);
                    if (sv) smask |= (1u << k);
                }
                if (bmask == (1u << 3) && smask == ((1u << 2) | (1u << 3))) {
                    step_kind = StepKind::GameOfLife;
#if defined(__aarch64__)
                    eval_l4_k4_fn = &eval_l4_gol_k4_dispatch;
                    eval_l5_miss_fn = &eval_level5_miss_gol_dispatch;
#endif
                } else {
                    step_kind = StepKind::MooreOT;
#if defined(__aarch64__)
                    const uint32_t u = bmask | smask;
                    const int nt = __builtin_popcount(u);
                    if ((u & 0x101u) == 0 && nt >= 1 && nt <= 3) {
                        int idx = 0;
                        for (uint32_t k = 1; k <= 7; ++k) {
                            if (u & (1u << k)) {
                                sparse_ot[idx].p0 = vdupq_n_u16((k & 1u) ? 0u : 0xFFFFu);
                                sparse_ot[idx].p1 = vdupq_n_u16((k & 2u) ? 0u : 0xFFFFu);
                                sparse_ot[idx].p2 = vdupq_n_u16((k & 4u) ? 0u : 0xFFFFu);
                                sparse_ot[idx].mb = vdupq_n_u16((bmask & (1u << k)) ? 0xFFFFu : 0u);
                                sparse_ot[idx].ms = vdupq_n_u16((smask & (1u << k)) ? 0xFFFFu : 0u);
                                idx++;
                            }
                        }
                        if (nt == 1) {
                            eval_l4_k4_fn = &eval_l4_moore_ot_sparse_dispatch<1>;
                            eval_l4_k4_batch_fn = &eval_l4_moore_ot_sparse_batch_dispatch<1>;
                            eval_l5_miss_fn = &eval_level5_miss_batch_dispatch;
                        } else if (nt == 2) {
                            eval_l4_k4_fn = &eval_l4_moore_ot_sparse_dispatch<2>;
                            eval_l4_k4_batch_fn = &eval_l4_moore_ot_sparse_batch_dispatch<2>;
                            eval_l5_miss_fn = &eval_level5_miss_batch_dispatch;
                        } else {
                            eval_l4_k4_fn = &eval_l4_moore_ot_sparse_dispatch<3>;
                            eval_l4_k4_batch_fn = &eval_l4_moore_ot_sparse_batch_dispatch<3>;
                            eval_l5_miss_fn = &eval_level5_miss_batch_dispatch;
                        }
                    } else {
                        eval_l4_k4_fn = &eval_l4_moore_ot_k4_dispatch;
                        eval_l4_k4_batch_fn = &eval_l4_moore_ot_k4_batch_dispatch;
                        eval_l5_miss_fn = &eval_level5_miss_batch_dispatch;
                    }
#endif
                }
                return;
            }
            case RuleClass::VnTotalistic:
            case RuleClass::VnOuterTotalistic: {
                static constexpr uint32_t vn_bits[4] = {7, 5, 3, 1};
                for (uint32_t k = 0; k <= 4; ++k) {
                    uint32_t mask = 0;
                    for (uint32_t i = 0; i < k; ++i) mask |= (1u << vn_bits[i]);
                    uint8_t bv = rule.eval_binary(mask);
                    uint8_t sv = rule.eval_binary(mask | 16u);
                    vn_b[k] = bv ? ~0ULL : 0ULL;
                    vn_s[k] = sv ? ~0ULL : 0ULL;
#if defined(__aarch64__)
                    vn_b_v[k] = vdupq_n_u16(bv ? 0xFFFFu : 0u);
                    vn_s_v[k] = vdupq_n_u16(sv ? 0xFFFFu : 0u);
#endif
                }
                step_kind = StepKind::VnOT;
#if defined(__aarch64__)
                eval_l4_k4_fn = &eval_l4_vn_ot_k4_dispatch;
#endif
                return;
            }
            case RuleClass::VnGeneral: {
                for (uint32_t idx5 = 0; idx5 < 32; ++idx5) {
                    uint32_t n = (idx5 >> 4) & 1u;
                    uint32_t w = (idx5 >> 3) & 1u;
                    uint32_t c = (idx5 >> 2) & 1u;
                    uint32_t e = (idx5 >> 1) & 1u;
                    uint32_t s = idx5 & 1u;
                    uint32_t idx9 = (n << 7) | (w << 5) | (c << 4) | (e << 3) | (s << 1);
                    uint8_t v = rule.eval_binary(idx9);
                    vn32[idx5] = v ? ~0ULL : 0ULL;
#if defined(__aarch64__)
                    vn32_v[idx5] = vdupq_n_u16(v ? 0xFFFFu : 0u);
#endif
                }
                step_kind = StepKind::VnGeneral;
#if defined(__aarch64__)
                eval_l4_k4_fn = &eval_l4_vn_gen_k4_dispatch;
#endif
                return;
            }
            case RuleClass::MooreGeneral:
            default: {
#if defined(__aarch64__) && (defined(__APPLE__) || defined(__linux__))
                const CompiledHlNeon* nj = HashLifeNeonJitCache::instance().get_or_compile(rule);
                if (nj != nullptr) {
                    hl_jit_k4 = nj->fn_k4;
                    hl_jit_k = nj->fn_k;
                    hl_jit_k4_batch = nj->fn_k4_batch;
                    step_kind = StepKind::JitNeon;
                    eval_l4_k4_fn = &eval_l4_jit_k4_dispatch;
                    eval_l4_k4_batch_fn = &eval_l4_jit_k4_batch_dispatch;
                    eval_l5_miss_fn = &eval_level5_miss_batch_dispatch;
                    return;
                }
#endif
                jit_fn = cpu_get_jit_u64_fn(rule);
                if (jit_fn != nullptr) {
                    step_kind = StepKind::JitU64;
                    return;
                }
                circuit = synthesize_rule(rule, TargetArch::ARM64);
                if (circuit.input_kind == CircuitInputKind::MooreDirect9) {
                    step_kind = StepKind::CircuitFallback;
                } else {
                    step_kind = StepKind::Table512Fallback;
                }
                return;
            }
        }
    }

    inline uint64_t step_moore_ot_u64(uint64_t top, uint64_t mid, uint64_t bot) const {
        uint64_t nw = top << 1, n = top, ne = top >> 1;
        uint64_t w = mid << 1, c = mid, e = mid >> 1;
        uint64_t sw = bot << 1, s = bot, se = bot >> 1;

        uint64_t x0 = nw ^ n;
        uint64_t a0 = x0 ^ ne;
        uint64_t a1 = (nw & n) | (ne & x0);

        uint64_t x1 = sw ^ s;
        uint64_t b0 = x1 ^ se;
        uint64_t b1 = (sw & s) | (se & x1);

        uint64_t c0 = w ^ e;
        uint64_t c1 = w & e;

        uint64_t x2 = a0 ^ b0;
        uint64_t s0 = x2 ^ c0;
        uint64_t d1 = (a0 & b0) | (c0 & x2);

        uint64_t x3 = a1 ^ b1;
        uint64_t e1 = x3 ^ c1;
        uint64_t e2 = (a1 & b1) | (c1 & x3);

        uint64_t s1 = e1 ^ d1;
        uint64_t f2 = e1 & d1;
        uint64_t s2 = e2 ^ f2;
        uint64_t s3 = e2 & f2;

        auto eval9 = [&](const std::array<uint64_t, 9>& m) -> uint64_t {
            uint64_t t0 = (s0 & m[1]) | (~s0 & m[0]);
            uint64_t t1 = (s0 & m[3]) | (~s0 & m[2]);
            uint64_t t2 = (s0 & m[5]) | (~s0 & m[4]);
            uint64_t t3 = (s0 & m[7]) | (~s0 & m[6]);
            uint64_t u0 = (s1 & t1) | (~s1 & t0);
            uint64_t u1 = (s1 & t3) | (~s1 & t2);
            uint64_t v0 = (s2 & u1) | (~s2 & u0);
            return (s3 & m[8]) | (~s3 & v0);
        };
        uint64_t rb = eval9(ot_b);
        uint64_t rs = eval9(ot_s);
        return (c & rs) | (~c & rb);
    }

    inline uint64_t step_vn_ot_u64(uint64_t top, uint64_t mid, uint64_t bot) const {
        uint64_t n = top, w = mid << 1, c = mid, e = mid >> 1, s = bot;
        uint64_t a0 = n ^ s, a1 = n & s;
        uint64_t b0 = w ^ e, b1 = w & e;
        uint64_t s0 = a0 ^ b0, c1 = a0 & b0;
        uint64_t x1 = a1 ^ b1;
        uint64_t s1 = x1 ^ c1;
        uint64_t s2 = (a1 & b1) | (c1 & x1);

        auto eval5 = [&](const std::array<uint64_t, 5>& m) -> uint64_t {
            uint64_t t0 = (s0 & m[1]) | (~s0 & m[0]);
            uint64_t t1 = (s0 & m[3]) | (~s0 & m[2]);
            uint64_t v0 = (s1 & t1) | (~s1 & t0);
            return (s2 & m[4]) | (~s2 & v0);
        };
        return (c & eval5(vn_s)) | (~c & eval5(vn_b));
    }

    inline uint64_t step_vn_general_u64(uint64_t top, uint64_t mid, uint64_t bot) const {
        uint64_t n = top, w = mid << 1, c = mid, e = mid >> 1, s = bot;
        uint64_t l1[16];
        for (int i = 0; i < 16; ++i) {
            l1[i] = (s & vn32[2 * i + 1]) | (~s & vn32[2 * i]);
        }
        uint64_t l2[8];
        for (int i = 0; i < 8; ++i) {
            l2[i] = (e & l1[2 * i + 1]) | (~e & l1[2 * i]);
        }
        uint64_t l3[4];
        for (int i = 0; i < 4; ++i) {
            l3[i] = (c & l2[2 * i + 1]) | (~c & l2[2 * i]);
        }
        uint64_t l4_0 = (w & l3[1]) | (~w & l3[0]);
        uint64_t l4_1 = (w & l3[3]) | (~w & l3[2]);
        return (n & l4_1) | (~n & l4_0);
    }

    inline uint64_t step_table512_u64(uint64_t top, uint64_t mid, uint64_t bot) const {
        uint64_t nw = top << 1, n = top, ne = top >> 1;
        uint64_t w = mid << 1, c = mid, e = mid >> 1;
        uint64_t sw = bot << 1, s = bot, se = bot >> 1;
        uint64_t out = 0;
        for (int b = 0; b < 64; ++b) {
            uint32_t idx = uint32_t(((nw >> b) & 1ULL) << 8) |
                           uint32_t(((n >> b) & 1ULL) << 7) |
                           uint32_t(((ne >> b) & 1ULL) << 6) |
                           uint32_t(((w >> b) & 1ULL) << 5) |
                           uint32_t(((c >> b) & 1ULL) << 4) |
                           uint32_t(((e >> b) & 1ULL) << 3) |
                           uint32_t(((sw >> b) & 1ULL) << 2) |
                           uint32_t(((s >> b) & 1ULL) << 1) |
                           uint32_t((se >> b) & 1ULL);
            out |= uint64_t(rule.eval_binary(idx)) << b;
        }
        return out;
    }

    inline uint64_t step_word(uint64_t top, uint64_t mid, uint64_t bot) const {
        switch (step_kind) {
            case StepKind::Const0:
                return 0ULL;
            case StepKind::Const1:
                return ~0ULL;
            case StepKind::Identity:
                return mid;
            case StepKind::GameOfLife:
                return step_gol_u64(top, mid, bot);
            case StepKind::MooreOT:
                return step_moore_ot_u64(top, mid, bot);
            case StepKind::VnOT:
                return step_vn_ot_u64(top, mid, bot);
            case StepKind::VnGeneral:
                return step_vn_general_u64(top, mid, bot);
            case StepKind::JitU64:
                return jit_fn(top, mid, bot, 0, 0, 0, 0, 0, 0);
            case StepKind::JitNeon:
            case StepKind::CircuitFallback: {
                uint64_t in[9] = {top << 1, top, top >> 1,
                                  mid << 1, mid, mid >> 1,
                                  bot << 1, bot, bot >> 1};
                return circuit.eval_u64(in);
            }
            case StepKind::Table512Fallback:
            default:
                return step_table512_u64(top, mid, bot);
        }
    }

    // Advance infinite background state `bg` by `dt` steps (dt >= 0)
    inline uint8_t step_bg_state(uint8_t bg, uint64_t dt) const {
        if (dt == 0) return bg;
        if (bg == 0) {
            if (rule_all0 == 0) return 0;
            if (rule_all1 == 1) return 1;
            return static_cast<uint8_t>(dt & 1ULL);
        } else {
            if (rule_all1 == 1) return 1;
            if (rule_all0 == 0) return 0;
            return static_cast<uint8_t>((dt & 1ULL) ? 0 : 1);
        }
    }

    void rehash_leaves(size_t new_cap) {
        leaf_table.init(new_cap);
        const uint32_t n = static_cast<uint32_t>(leaves.size());
        for (uint32_t idx = 0; idx < n; ++idx) {
            leaf_table.insert_unique(hash_leaf(leaves[idx]), idx);
        }
    }

    void rehash_nodes(size_t new_cap) {
        node_table.init(new_cap);
        const uint32_t n = static_cast<uint32_t>(nodes.size());
        for (uint32_t id = 0; id < n; ++id) {
            uint64_t ab, cd;
            std::memcpy(&ab, &nodes[id].nw, 8);
            std::memcpy(&cd, &nodes[id].sw, 8);
            node_table.insert_unique(hash_node_ab_cd(ab, cd), id);
        }
    }

    __attribute__((noinline))
    uint32_t insert_leaf_cold(uint64_t bits, size_t pos) {
        if (leaves.size() == leaves.capacity()) {
            leaves.grow();
        }
        uint32_t new_idx = static_cast<uint32_t>(leaves.size());
        leaves.push_back_unchecked(bits);
        leaf_table.set_entry(pos, new_idx);
        leaf_table.count++;
        if (leaf_table.count >= leaf_table.grow_limit) {
            rehash_leaves(leaf_table.cap * 2);
        }
        if (nodes.size() + leaves.size() >= gc_threshold) {
            need_gc = 1;
        }
        return LEAF_BIT | new_idx;
    }

    // Zero-spill, zero-stack-frame leaf insert fast path!
    __attribute__((noinline))
    uint32_t insert_leaf_slow(uint64_t bits, size_t pos) {
        const size_t sz = leaves.size();
        const size_t next_cnt = leaf_table.count + 1;
        if (__builtin_expect(sz == leaves.capacity() || next_cnt >= leaf_table.grow_limit, 0)) {
            return insert_leaf_cold(bits, pos);
        }
        leaves.push_back_unchecked(bits);
        leaf_table.set_entry(pos, static_cast<uint32_t>(sz));
        leaf_table.count = next_cnt;
        if (__builtin_expect(nodes.size() + sz + 1 >= gc_threshold, 0)) {
            need_gc = 1;
        }
        return LEAF_BIT | static_cast<uint32_t>(sz);
    }

    // Zero-spill 2-load flat linear-probe leaf lookup!
    __attribute__((noinline))
    uint32_t make_leaf_lookup(uint64_t bits) {
        const uint32_t h = hash_leaf(bits);
        const uint32_t* const sptr = leaf_table.slots_ptr;
        const size_t m = leaf_table.mask;
        const uint64_t* const lptr = leaves.data();
        size_t idx = static_cast<size_t>(h) & m;
        while (true) {
            const uint32_t id = sptr[idx];
            if (id == INVALID_NODE) {
                return insert_leaf_slow(bits, idx);
            }
            if (__builtin_expect(lptr[id] == bits, 1)) {
                return LEAF_BIT | id;
            }
            idx = (idx + 1) & m;
        }
    }

    inline uint32_t make_leaf(uint64_t bits) {
        if (bits == 0ULL && zero_nodes[3] != INVALID_NODE) return zero_nodes[3];
        if (__builtin_expect(bits == ~0ULL, 0)) {
            if (one_nodes[3] != INVALID_NODE) return one_nodes[3];
            uint32_t res = make_leaf_lookup(bits);
            one_nodes[3] = res;
            return res;
        }
        return make_leaf_lookup(bits);
    }

    __attribute__((noinline))
    uint32_t insert_node_cold(uint64_t ab, uint64_t cd, size_t pos, uint8_t h2) {
        if (nodes.size() == nodes.capacity()) {
            nodes.grow();
        }
        const uint32_t new_id = static_cast<uint32_t>(nodes.size());
        Node nd;
        std::memcpy(&nd.nw, &ab, 8);
        std::memcpy(&nd.sw, &cd, 8);
        nd.result_full = INVALID_NODE;
        nd.result_half = INVALID_NODE;
        nd.pop = POP_UNKNOWN;
        nodes.push_back_unchecked(nd);
        node_table.set_entry(pos, h2, new_id);
        node_table.count++;
        if (node_table.count >= node_table.grow_limit) {
            rehash_nodes(node_table.cap * 2);
        }
        if (nodes.size() + leaves.size() >= gc_threshold) {
            need_gc = 1;
        }
        return new_id;
    }

    // Zero-spill, zero-stack-frame 32-byte node insert fast path!
    __attribute__((noinline))
    uint32_t insert_node_slow(uint64_t ab, uint64_t cd, size_t pos, uint8_t h2) {
        const size_t sz = nodes.size();
        const size_t next_cnt = node_table.count + 1;
        if (__builtin_expect(sz == nodes.capacity() || next_cnt >= node_table.grow_limit, 0)) {
            return insert_node_cold(ab, cd, pos, h2);
        }
        Node nd;
        std::memcpy(&nd.nw, &ab, 8);
        std::memcpy(&nd.sw, &cd, 8);
        nd.result_full = INVALID_NODE;
        nd.result_half = INVALID_NODE;
        nd.pop = POP_UNKNOWN;
        nodes.push_back_unchecked(nd);
        node_table.set_entry(pos, h2, static_cast<uint32_t>(sz));
        node_table.count = next_cnt;
        if (__builtin_expect(sz + 1 + leaves.size() >= gc_threshold, 0)) {
            need_gc = 1;
        }
        return static_cast<uint32_t>(sz);
    }

    // Zero-spill, zero-stack-frame 8-way sliding-window SwissTable node lookup taking pre-packed
    // 64-bit `(ab, cd)` -> starts `crc32cx` on instruction #1 and frees 2 arg registers!
    __attribute__((noinline))
    uint32_t make_node_lookup_abcd(uint64_t ab, uint64_t cd) {
        const uint32_t h = hash_node_ab_cd(ab, cd);
        const uint8_t h2 = static_cast<uint8_t>(h >> 25);
        const uint64_t tag_rep = uint64_t(h2) * 0x0101010101010101ULL;
        const uint8_t* const cptr = node_table.ctrl_ptr;
        const uint32_t* const sptr = node_table.slots_ptr;
        const size_t m = node_table.mask;
        const Node* const nptr = nodes.data();
        size_t idx = static_cast<size_t>(h) & m;
        while (true) {
            uint64_t grp;
            std::memcpy(&grp, cptr + idx, 8);
            const uint64_t x = grp ^ tag_rep;
            uint64_t match = (x - 0x0101010101010101ULL) & ~x & 0x8080808080808080ULL;
            while (match) {
                const uint32_t off = static_cast<uint32_t>(__builtin_ctzll(match) >> 3);
                match &= match - 1;
                const uint32_t id = sptr[idx + off];
                uint64_t nab, ncd;
                std::memcpy(&nab, &nptr[id].nw, 8);
                std::memcpy(&ncd, &nptr[id].sw, 8);
                if (__builtin_expect(((nab ^ ab) | (ncd ^ cd)) == 0, 1)) {
                    return id;
                }
            }
            const uint64_t emp = grp & 0x8080808080808080ULL;
            if (__builtin_expect(emp != 0, 1)) {
                const uint32_t off = static_cast<uint32_t>(__builtin_ctzll(emp) >> 3);
                return insert_node_slow(ab, cd, (idx + off) & m, h2);
            }
            idx = (idx + 8) & m;
        }
    }

    inline uint32_t make_node_lookup(uint32_t nw, uint32_t ne, uint32_t sw, uint32_t se) {
        return make_node_lookup_abcd(uint64_t(nw) | (uint64_t(ne) << 32),
                                     uint64_t(sw) | (uint64_t(se) << 32));
    }

    inline uint32_t make_node(uint32_t level, uint32_t nw, uint32_t ne, uint32_t sw, uint32_t se) {
        // O(1) uniform node short-circuit (avoids hashing & table probe on all-0 / all-1 quads!)
        if (((nw ^ ne) | (sw ^ se) | (nw ^ sw)) == 0) {
            if (nw == zero_nodes[level - 1] && zero_nodes[level] != INVALID_NODE) {
                return zero_nodes[level];
            }
            if (nw == one_nodes[level - 1]) {
                return (one_nodes[level] != INVALID_NODE) ? one_nodes[level] : get_uniform_node(level, 1);
            }
        }
        return make_node_lookup(nw, ne, sw, se);
    }

    uint32_t get_uniform_node(uint32_t level, uint8_t val) {
        auto& tbl = val ? one_nodes : zero_nodes;
        if (tbl[level] != INVALID_NODE) return tbl[level];
        if (level == 3) {
            tbl[3] = make_leaf(val ? ~0ULL : 0ULL);
            return tbl[3];
        }
        uint32_t child = get_uniform_node(level - 1, val);
        uint32_t id = make_node_lookup(child, child, child, child);
        tbl[level] = id;
        // Pre-populate analytical full & half step results on canonical uniform nodes!
        uint32_t r_full = get_uniform_node(level - 1, step_bg_state(val, 1ULL << (level - 2)));
        uint32_t r_half = get_uniform_node(level - 1, step_bg_state(val, 1ULL << (level - 3)));
        nodes[id].result_full = r_full;
        nodes[id].result_half = r_half;
        nodes[id].pop = val ? ((level >= 32) ? std::numeric_limits<uint64_t>::max()
                                             : (1ULL << (2u * level)))
                            : 0ULL;
        return id;
    }

    // Zero-allocation lazy memoized population computation directly in Node::pop!
    uint64_t compute_pop_node(uint32_t id) {
        if (id & LEAF_BIT) {
            return static_cast<uint64_t>(__builtin_popcountll(leaves[id & LEAF_MASK]));
        }
        Node* nptr = nodes.data();
        const uint64_t cached = nptr[id].pop;
        if (cached != POP_UNKNOWN) return cached;
        const Node& nd = nptr[id];
        uint64_t total;
        if (nd.nw & LEAF_BIT) {
            const uint64_t* lptr = leaves.data();
            total = static_cast<uint64_t>(__builtin_popcountll(lptr[nd.nw & LEAF_MASK]) +
                                          __builtin_popcountll(lptr[nd.ne & LEAF_MASK]) +
                                          __builtin_popcountll(lptr[nd.sw & LEAF_MASK]) +
                                          __builtin_popcountll(lptr[nd.se & LEAF_MASK]));
        } else {
            total = sat_add(sat_add(compute_pop_node(nd.nw), compute_pop_node(nd.ne)),
                            sat_add(compute_pop_node(nd.sw), compute_pop_node(nd.se)));
        }
        nptr[id].pop = total;
        return total;
    }

    uint64_t compute_pop_root() {
        return compute_pop_node(root);
    }

    // Partial step cache operations (only for rare step_exp < level - 3; lazy-allocated!)
    uint32_t partial_lookup(uint32_t node_id, uint32_t step_exp) const {
        if (partial_cache.empty()) return INVALID_NODE;
        const uint64_t key = (uint64_t(node_id) << 8) | uint64_t(step_exp);
        const size_t mask = partial_cache.size() - 1;
        size_t idx = static_cast<size_t>(hash_partial_key(key)) & mask;
        while (true) {
            const PartialCacheEntry& e = partial_cache[idx];
            if (e.key == 0xFFFFFFFFFFFFFFFFULL) return INVALID_NODE;
            if (e.key == key) return e.val;
            idx = (idx + 1) & mask;
        }
    }

    void partial_insert(uint32_t node_id, uint32_t step_exp, uint32_t res_id) {
        if (partial_cache.empty()) {
            partial_cache.assign(1024, PartialCacheEntry{});
            partial_count = 0;
        }
        if (partial_count * 2 >= partial_cache.size()) {
            size_t new_cap = partial_cache.size() * 2;
            if (new_cap > std::max<size_t>(max_nodes, 65536)) {
                partial_cache.assign(partial_cache.size(), PartialCacheEntry{});
                partial_count = 0;
            } else {
                std::vector<PartialCacheEntry> old = std::move(partial_cache);
                partial_cache.assign(new_cap, PartialCacheEntry{});
                const size_t nmask = new_cap - 1;
                for (const auto& e : old) {
                    if (e.key == 0xFFFFFFFFFFFFFFFFULL) continue;
                    size_t idx = static_cast<size_t>(hash_partial_key(e.key)) & nmask;
                    while (partial_cache[idx].key != 0xFFFFFFFFFFFFFFFFULL) {
                        idx = (idx + 1) & nmask;
                    }
                    partial_cache[idx] = e;
                }
            }
        }
        const uint64_t key = (uint64_t(node_id) << 8) | uint64_t(step_exp);
        const size_t mask = partial_cache.size() - 1;
        size_t idx = static_cast<size_t>(hash_partial_key(key)) & mask;
        while (true) {
            PartialCacheEntry& e = partial_cache[idx];
            if (e.key == 0xFFFFFFFFFFFFFFFFULL) {
                e.key = key;
                e.val = res_id;
                partial_count++;
                return;
            }
            if (e.key == key) {
                e.val = res_id;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    // Mark-and-sweep compacting Garbage Collection.
    // Only called at safe points (top of advance() or top of result() with all active locals pinned).
    void run_gc() {
        const size_t old_n = nodes.size();
        const size_t old_l = leaves.size();
        if (old_n == 0 && old_l == 0) return;

        std::vector<uint8_t> marked_n(old_n, 0);
        std::vector<uint8_t> marked_l(old_l, 0);
        std::vector<uint32_t> work;
        work.reserve(4096);

        auto push_root = [&](uint32_t id) {
            if (id == INVALID_NODE) return;
            if (id & LEAF_BIT) {
                uint32_t li = id & LEAF_MASK;
                if (li < old_l) marked_l[li] = 1;
            } else if (id < old_n && !marked_n[id]) {
                marked_n[id] = 1;
                work.push_back(id);
            }
        };

        push_root(root);
        for (uint32_t id : zero_nodes) push_root(id);
        for (uint32_t id : one_nodes) push_root(id);
        for (size_t i = 0; i < pin_top; ++i) {
            push_root(pin_stack[i]);
        }

        // Iterative DFS mark through structural children (nw, ne, sw, se)
        while (!work.empty()) {
            uint32_t id = work.back();
            work.pop_back();
            const Node& nd = nodes[id];
            if (nd.nw & LEAF_BIT) {
                marked_l[nd.nw & LEAF_MASK] = 1;
                marked_l[nd.ne & LEAF_MASK] = 1;
                marked_l[nd.sw & LEAF_MASK] = 1;
                marked_l[nd.se & LEAF_MASK] = 1;
            } else {
                if (!marked_n[nd.nw]) { marked_n[nd.nw] = 1; work.push_back(nd.nw); }
                if (!marked_n[nd.ne]) { marked_n[nd.ne] = 1; work.push_back(nd.ne); }
                if (!marked_n[nd.sw]) { marked_n[nd.sw] = 1; work.push_back(nd.sw); }
                if (!marked_n[nd.se]) { marked_n[nd.se] = 1; work.push_back(nd.se); }
            }
        }

        // Compact leaves
        std::vector<uint32_t> remap_l(old_l, INVALID_NODE);
        PodVec<uint64_t> new_leaves;
        new_leaves.reserve(std::max<size_t>(old_l / 2, 1024));
        for (size_t i = 0; i < old_l; ++i) {
            if (marked_l[i]) {
                remap_l[i] = LEAF_BIT | static_cast<uint32_t>(new_leaves.size());
                new_leaves.push_back(leaves[i]);
            }
        }
        leaves.swap(new_leaves);

        // Compute compact forwarding map for internal nodes
        std::vector<uint32_t> remap_n(old_n, INVALID_NODE);
        uint32_t new_n = 0;
        for (size_t i = 0; i < old_n; ++i) {
            if (marked_n[i]) {
                remap_n[i] = new_n++;
            }
        }

        auto remap_id = [&](uint32_t id) -> uint32_t {
            if (id == INVALID_NODE) return INVALID_NODE;
            return (id & LEAF_BIT) ? remap_l[id & LEAF_MASK] : remap_n[id];
        };

        // Compact surviving internal nodes and preserve surviving result_full / result_half links
        PodVec<Node> new_nodes;
        new_nodes.reserve(std::max<size_t>(new_n * 2, 4096));
        for (size_t i = 0; i < old_n; ++i) {
            if (!marked_n[i]) continue;
            Node nd = nodes[i];
            nd.nw = remap_id(nd.nw);
            nd.ne = remap_id(nd.ne);
            nd.sw = remap_id(nd.sw);
            nd.se = remap_id(nd.se);
            nd.result_full = remap_id(nd.result_full);
            nd.result_half = remap_id(nd.result_half);
            new_nodes.push_back(nd);
        }
        nodes.swap(new_nodes);

        // Remap all roots and pinned stack slots
        root = remap_id(root);
        for (uint32_t& id : zero_nodes) id = remap_id(id);
        for (uint32_t& id : one_nodes) id = remap_id(id);
        for (size_t i = 0; i < pin_top; ++i) {
            pin_stack[i] = remap_id(pin_stack[i]);
        }

        // Clear partial cache (safe to discard memoized partial results)
        if (!partial_cache.empty()) {
            partial_cache.assign(std::min<size_t>(partial_cache.size(), 4096), PartialCacheEntry{});
            partial_count = 0;
        }

        // Rebuild canonicalization hash tables sized to surviving nodes & leaves
        size_t new_lcap = 2048;
        while (new_lcap * 5 < leaves.size() * 8 + 8) new_lcap *= 2;
        rehash_leaves(new_lcap);

        size_t new_ncap = 8192;
        while (new_ncap * 13 < nodes.size() * 16 + 16) new_ncap *= 2;
        rehash_nodes(new_ncap);

        // Prevent GC thrashing if live set exceeds nominal threshold
        const size_t total_live = nodes.size() + leaves.size();
        size_t base_thresh = std::max<size_t>(2048, (max_nodes * 7) / 10);
        if (total_live * 10 >= base_thresh * 8) {
            gc_threshold = std::max(base_thresh, total_live + total_live / 2);
        } else {
            gc_threshold = base_thresh;
        }
        need_gc = (total_live >= gc_threshold) ? 1 : 0;
    }

    // Extract centered level-(child_level) subnode from 4 level-(child_level) nodes (a, b, c, d)
    // forming a virtual level-(child_level + 1) node.
    uint32_t centered_subnode_of_quad(uint32_t child_level,
                                      uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        if (((a ^ b) | (c ^ d) | (a ^ c)) == 0) {
            if (a == zero_nodes[child_level] || a == one_nodes[child_level]) {
                return a;
            }
        }
        if (child_level == 3) {
            uint64_t bits = center_8x8_zero_step(leaves[a & LEAF_MASK], leaves[b & LEAF_MASK],
                                                 leaves[c & LEAF_MASK], leaves[d & LEAF_MASK]);
            return make_leaf(bits);
        }
        uint32_t nw = nodes[a].se;
        uint32_t ne = nodes[b].sw;
        uint32_t sw = nodes[c].ne;
        uint32_t se = nodes[d].nw;
        return make_node(child_level, nw, ne, sw, se);
    }

#if defined(__aarch64__)
    __attribute__((always_inline))
    inline uint16x8_t eval_ot_bsl_neon(uint16x8_t s0, uint16x8_t s1, uint16x8_t s2,
                                       uint16x8_t s3, uint16x8_t c) const {
        auto eval9 = [&](const std::array<uint16x8_t, 9>& m) -> uint16x8_t {
            uint16x8_t t0 = hl_bit(s0, m[1], m[0]);
            uint16x8_t t1 = hl_bit(s0, m[3], m[2]);
            uint16x8_t t2 = hl_bit(s0, m[5], m[4]);
            uint16x8_t t3 = hl_bit(s0, m[7], m[6]);
            uint16x8_t u0 = hl_bit(s1, t1, t0);
            uint16x8_t u1 = hl_bit(s1, t3, t2);
            uint16x8_t v0 = hl_bit(s2, u1, u0);
            return hl_bit(s3, m[8], v0);
        };
        uint16x8_t rb = eval9(ot_b_v);
        uint16x8_t rs = eval9(ot_s_v);
        return hl_bit(c, rs, rb);
    }

    // Interleaved 2-wide OT LUT evaluation (loads each ot_b_v/ot_s_v ONCE for both top & bot!)
    __attribute__((always_inline))
    inline void eval_ot_bsl_neon_pair(uint16x8_t s0t, uint16x8_t s1t, uint16x8_t s2t,
                                      uint16x8_t s3t, uint16x8_t ct, uint16x8_t& out_t,
                                      uint16x8_t s0b, uint16x8_t s1b, uint16x8_t s2b,
                                      uint16x8_t s3b, uint16x8_t cb, uint16x8_t& out_b) const {
        auto eval9_pair = [&](const std::array<uint16x8_t, 9>& m,
                              uint16x8_t& rt, uint16x8_t& rb) {
            uint16x8_t m0 = m[0], m1 = m[1];
            uint16x8_t t0t = hl_bit(s0t, m1, m0), t0b = hl_bit(s0b, m1, m0);
            uint16x8_t m2 = m[2], m3 = m[3];
            uint16x8_t t1t = hl_bit(s0t, m3, m2), t1b = hl_bit(s0b, m3, m2);
            uint16x8_t m4 = m[4], m5 = m[5];
            uint16x8_t t2t = hl_bit(s0t, m5, m4), t2b = hl_bit(s0b, m5, m4);
            uint16x8_t m6 = m[6], m7 = m[7];
            uint16x8_t t3t = hl_bit(s0t, m7, m6), t3b = hl_bit(s0b, m7, m6);
            uint16x8_t u0t = hl_bit(s1t, t1t, t0t), u0b = hl_bit(s1b, t1b, t0b);
            uint16x8_t u1t = hl_bit(s1t, t3t, t2t), u1b = hl_bit(s1b, t3b, t2b);
            uint16x8_t v0t = hl_bit(s2t, u1t, u0t), v0b = hl_bit(s2b, u1b, u0b);
            uint16x8_t m8 = m[8];
            rt = hl_bit(s3t, m8, v0t);
            rb = hl_bit(s3b, m8, v0b);
        };
        uint16x8_t rbt, rbb, rst, rsb;
        eval9_pair(ot_b_v, rbt, rbb);
        eval9_pair(ot_s_v, rst, rsb);
        out_t = hl_bit(ct, rst, rbt);
        out_b = hl_bit(cb, rsb, rbb);
    }

    __attribute__((always_inline))
    inline void step_moore_ot_2reg_neon(uint16x8_t& r_top, uint16x8_t& r_bot) const {
        const uint16x8_t zero = vdupq_n_u16(0);

        uint16x8_t wt = vshlq_n_u16(r_top, 1), et = vshrq_n_u16(r_top, 1);
        uint16x8_t dt = veorq_u16(wt, et);
        uint16x8_t mct = vandq_u16(wt, et);
        uint16x8_t hst = veorq_u16(dt, r_top);
        uint16x8_t hct = hl_bit(dt, r_top, wt);

        uint16x8_t wb = vshlq_n_u16(r_bot, 1), eb = vshrq_n_u16(r_bot, 1);
        uint16x8_t db = veorq_u16(wb, eb);
        uint16x8_t mcb = vandq_u16(wb, eb);
        uint16x8_t hsb = veorq_u16(db, r_bot);
        uint16x8_t hcb = hl_bit(db, r_bot, wb);

        uint16x8_t hs_nt = vextq_u16(zero, hst, 7);
        uint16x8_t hc_nt = vextq_u16(zero, hct, 7);
        uint16x8_t hs_st = vextq_u16(hst, hsb, 1);
        uint16x8_t hc_st = vextq_u16(hct, hcb, 1);

        uint16x8_t hs_nb = vextq_u16(hst, hsb, 7);
        uint16x8_t hc_nb = vextq_u16(hct, hcb, 7);
        uint16x8_t hs_sb = vextq_u16(hsb, zero, 1);
        uint16x8_t hc_sb = vextq_u16(hcb, zero, 1);

        uint16x8_t d0t = veorq_u16(hs_nt, hs_st), d0b = veorq_u16(hs_nb, hs_sb);
        uint16x8_t s0t = veorq_u16(d0t, dt),      s0b = veorq_u16(d0b, db);
        uint16x8_t ca0t = hl_bsl(d0t, dt, hs_nt), ca0b = hl_bsl(d0b, db, hs_nb);

        uint16x8_t d1t = veorq_u16(hc_nt, hc_st), d1b = veorq_u16(hc_nb, hc_sb);
        uint16x8_t t1t = veorq_u16(d1t, mct),     t1b = veorq_u16(d1b, mcb);
        uint16x8_t ca1t = hl_bsl(d1t, mct, hc_nt), ca1b = hl_bsl(d1b, mcb, hc_nb);

        uint16x8_t s1t = veorq_u16(t1t, ca0t),    s1b = veorq_u16(t1b, ca0b);
        uint16x8_t f2t = vandq_u16(t1t, ca0t),    f2b = vandq_u16(t1b, ca0b);
        uint16x8_t s2t = veorq_u16(ca1t, f2t),    s2b = veorq_u16(ca1b, f2b);
        uint16x8_t s3t = vandq_u16(ca1t, f2t),    s3b = vandq_u16(ca1b, f2b);

        uint16x8_t next_top, next_bot;
        eval_ot_bsl_neon_pair(s0t, s1t, s2t, s3t, r_top, next_top,
                              s0b, s1b, s2b, s3b, r_bot, next_bot);
        r_top = next_top;
        r_bot = next_bot;
    }

    __attribute__((always_inline))
    inline uint16x8_t step_moore_ot_1reg_neon(uint16x8_t n, uint16x8_t c, uint16x8_t s) const {
        uint16x8_t nw = vshlq_n_u16(n, 1), ne = vshrq_n_u16(n, 1);
        uint16x8_t dt_n = veorq_u16(nw, ne);
        uint16x8_t hs_n = veorq_u16(dt_n, n);
        uint16x8_t hc_n = hl_bsl(dt_n, n, nw);

        uint16x8_t sw = vshlq_n_u16(s, 1), se = vshrq_n_u16(s, 1);
        uint16x8_t dt_s = veorq_u16(sw, se);
        uint16x8_t hs_s = veorq_u16(dt_s, s);
        uint16x8_t hc_s = hl_bsl(dt_s, s, sw);

        uint16x8_t w = vshlq_n_u16(c, 1), e = vshrq_n_u16(c, 1);
        uint16x8_t ms = veorq_u16(w, e);
        uint16x8_t mc = vandq_u16(w, e);

        uint16x8_t d0 = veorq_u16(hs_n, hs_s);
        uint16x8_t s0 = veorq_u16(d0, ms);
        uint16x8_t ca0 = hl_bsl(d0, ms, hs_n);

        uint16x8_t d1 = veorq_u16(hc_n, hc_s);
        uint16x8_t t1 = veorq_u16(d1, mc);
        uint16x8_t ca1 = hl_bsl(d1, mc, hc_n);

        uint16x8_t s1 = veorq_u16(t1, ca0);
        uint16x8_t f2 = vandq_u16(t1, ca0);
        uint16x8_t s2 = veorq_u16(ca1, f2);
        uint16x8_t s3 = vandq_u16(ca1, f2);
        return eval_ot_bsl_neon(s0, s1, s2, s3, c);
    }

    inline uint64_t eval_l4_moore_ot_neon(uint64_t nw, uint64_t ne, uint64_t sw, uint64_t se, uint32_t k) const {
        uint16x8_t r_top, r_bot;
        pack_16x16_to_2x128(nw, ne, sw, se, r_top, r_bot);
        if (__builtin_expect(k == 4, 1)) {
            step_moore_ot_2reg_neon(r_top, r_bot);
            step_moore_ot_2reg_neon(r_top, r_bot);
            step_moore_ot_2reg_neon(r_top, r_bot);
        } else if (k == 2) {
            step_moore_ot_2reg_neon(r_top, r_bot);
        }
        uint16x8_t n_mid = vextq_u16(r_top, r_bot, 3);
        uint16x8_t c_mid = vextq_u16(r_top, r_bot, 4);
        uint16x8_t s_mid = vextq_u16(r_top, r_bot, 5);
        return unpack_center_8x8_neon(step_moore_ot_1reg_neon(n_mid, c_mid, s_mid));
    }

    __attribute__((always_inline))
    inline uint16x8_t step_vn_ot_1reg_neon(uint16x8_t n, uint16x8_t c, uint16x8_t s) const {
        uint16x8_t w = vshlq_n_u16(c, 1), e = vshrq_n_u16(c, 1);
        uint16x8_t a0 = veorq_u16(n, s), a1 = vandq_u16(n, s);
        uint16x8_t b0 = veorq_u16(w, e), b1 = vandq_u16(w, e);
        uint16x8_t s0 = veorq_u16(a0, b0), c1 = vandq_u16(a0, b0);
        uint16x8_t s1 = hl_eor3(a1, b1, c1);
        uint16x8_t s2 = vandq_u16(a1, b1);

        auto eval5 = [&](const std::array<uint16x8_t, 5>& m) -> uint16x8_t {
            uint16x8_t t0 = hl_bit(s0, m[1], m[0]);
            uint16x8_t t1 = hl_bit(s0, m[3], m[2]);
            uint16x8_t v0 = hl_bit(s1, t1, t0);
            return hl_bit(s2, m[4], v0);
        };
        uint16x8_t rb = eval5(vn_b_v);
        uint16x8_t rs = eval5(vn_s_v);
        return hl_bit(c, rs, rb);
    }

    inline uint64_t eval_l4_vn_ot_neon(uint64_t nw, uint64_t ne, uint64_t sw, uint64_t se, uint32_t k) const {
        uint16x8_t r_top, r_bot;
        pack_16x16_to_2x128(nw, ne, sw, se, r_top, r_bot);
        const uint16x8_t zero = vdupq_n_u16(0);
        for (uint32_t s = 1; s < k; ++s) {
            uint16x8_t nt = vextq_u16(zero, r_top, 7);
            uint16x8_t st = vextq_u16(r_top, r_bot, 1);
            uint16x8_t nb = vextq_u16(r_top, r_bot, 7);
            uint16x8_t sb = vextq_u16(r_bot, zero, 1);
            uint16x8_t next_top = step_vn_ot_1reg_neon(nt, r_top, st);
            uint16x8_t next_bot = step_vn_ot_1reg_neon(nb, r_bot, sb);
            r_top = next_top;
            r_bot = next_bot;
        }
        uint16x8_t n_mid = vextq_u16(r_top, r_bot, 3);
        uint16x8_t c_mid = vextq_u16(r_top, r_bot, 4);
        uint16x8_t s_mid = vextq_u16(r_top, r_bot, 5);
        return unpack_center_8x8_neon(step_vn_ot_1reg_neon(n_mid, c_mid, s_mid));
    }

    __attribute__((always_inline))
    inline uint16x8_t step_vn_gen_1reg_neon(uint16x8_t n, uint16x8_t c, uint16x8_t s) const {
        uint16x8_t w = vshlq_n_u16(c, 1), e = vshrq_n_u16(c, 1);
        uint16x8_t l1[16];
        for (int i = 0; i < 16; ++i) l1[i] = hl_bit(s, vn32_v[2 * i + 1], vn32_v[2 * i]);
        uint16x8_t l2[8];
        for (int i = 0; i < 8; ++i) l2[i] = hl_bit(e, l1[2 * i + 1], l1[2 * i]);
        uint16x8_t l3[4];
        for (int i = 0; i < 4; ++i) l3[i] = hl_bit(c, l2[2 * i + 1], l2[2 * i]);
        uint16x8_t l4_0 = hl_bit(w, l3[1], l3[0]);
        uint16x8_t l4_1 = hl_bit(w, l3[3], l3[2]);
        return hl_bit(n, l4_1, l4_0);
    }

    inline uint64_t eval_l4_vn_gen_neon(uint64_t nw, uint64_t ne, uint64_t sw, uint64_t se, uint32_t k) const {
        uint16x8_t r_top, r_bot;
        pack_16x16_to_2x128(nw, ne, sw, se, r_top, r_bot);
        const uint16x8_t zero = vdupq_n_u16(0);
        for (uint32_t s = 1; s < k; ++s) {
            uint16x8_t nt = vextq_u16(zero, r_top, 7);
            uint16x8_t st = vextq_u16(r_top, r_bot, 1);
            uint16x8_t nb = vextq_u16(r_top, r_bot, 7);
            uint16x8_t sb = vextq_u16(r_bot, zero, 1);
            uint16x8_t next_top = step_vn_gen_1reg_neon(nt, r_top, st);
            uint16x8_t next_bot = step_vn_gen_1reg_neon(nb, r_bot, sb);
            r_top = next_top;
            r_bot = next_bot;
        }
        uint16x8_t n_mid = vextq_u16(r_top, r_bot, 3);
        uint16x8_t c_mid = vextq_u16(r_top, r_bot, 4);
        uint16x8_t s_mid = vextq_u16(r_top, r_bot, 5);
        return unpack_center_8x8_neon(step_vn_gen_1reg_neon(n_mid, c_mid, s_mid));
    }

    // Zero-load sparse algebraic NEON stepper for MooreOT rules with 1..3 active counts in 1..7!
    template <int NT>
    static uint64_t eval_l4_moore_ot_sparse_dispatch(const Impl* self,
                                                     uint64_t nw, uint64_t ne, uint64_t sw, uint64_t se) {
        uint16x8_t r_top, r_bot;
        pack_16x16_to_2x128(nw, ne, sw, se, r_top, r_bot);
        const uint16x8_t zero = vdupq_n_u16(0);

        SparseOtTerm tm[NT];
        for (int t = 0; t < NT; ++t) tm[t] = self->sparse_ot[t];

        auto eval_sparse = [&](uint16x8_t s0, uint16x8_t s1, uint16x8_t s2, uint16x8_t c) -> uint16x8_t {
            uint16x8_t e0 = vandq_u16(vandq_u16(veorq_u16(s0, tm[0].p0), veorq_u16(s1, tm[0].p1)),
                                      veorq_u16(s2, tm[0].p2));
            uint16x8_t ab = vandq_u16(e0, tm[0].mb);
            uint16x8_t as = vandq_u16(e0, tm[0].ms);
            if constexpr (NT >= 2) {
                uint16x8_t e1 = vandq_u16(vandq_u16(veorq_u16(s0, tm[1].p0), veorq_u16(s1, tm[1].p1)),
                                          veorq_u16(s2, tm[1].p2));
                ab = vorrq_u16(ab, vandq_u16(e1, tm[1].mb));
                as = vorrq_u16(as, vandq_u16(e1, tm[1].ms));
            }
            if constexpr (NT >= 3) {
                uint16x8_t e2 = vandq_u16(vandq_u16(veorq_u16(s0, tm[2].p0), veorq_u16(s1, tm[2].p1)),
                                          veorq_u16(s2, tm[2].p2));
                ab = vorrq_u16(ab, vandq_u16(e2, tm[2].mb));
                as = vorrq_u16(as, vandq_u16(e2, tm[2].ms));
            }
            return hl_bit(c, as, ab);
        };

        auto step2 = [&]() {
            uint16x8_t wt = vshlq_n_u16(r_top, 1), et = vshrq_n_u16(r_top, 1);
            uint16x8_t dt = veorq_u16(wt, et), mct = vandq_u16(wt, et);
            uint16x8_t hst = veorq_u16(dt, r_top), hct = hl_bit(dt, r_top, wt);

            uint16x8_t wb = vshlq_n_u16(r_bot, 1), eb = vshrq_n_u16(r_bot, 1);
            uint16x8_t db = veorq_u16(wb, eb), mcb = vandq_u16(wb, eb);
            uint16x8_t hsb = veorq_u16(db, r_bot), hcb = hl_bit(db, r_bot, wb);

            uint16x8_t hs_nt = vextq_u16(zero, hst, 7), hc_nt = vextq_u16(zero, hct, 7);
            uint16x8_t hs_st = vextq_u16(hst, hsb, 1),  hc_st = vextq_u16(hct, hcb, 1);
            uint16x8_t hs_nb = vextq_u16(hst, hsb, 7),  hc_nb = vextq_u16(hct, hcb, 7);
            uint16x8_t hs_sb = vextq_u16(hsb, zero, 1), hc_sb = vextq_u16(hcb, zero, 1);

            uint16x8_t d0t = veorq_u16(hs_nt, hs_st), d0b = veorq_u16(hs_nb, hs_sb);
            uint16x8_t s0t = veorq_u16(d0t, dt),      s0b = veorq_u16(d0b, db);
            uint16x8_t ca0t = hl_bsl(d0t, dt, hs_nt), ca0b = hl_bsl(d0b, db, hs_nb);

            uint16x8_t d1t = veorq_u16(hc_nt, hc_st), d1b = veorq_u16(hc_nb, hc_sb);
            uint16x8_t t1t = veorq_u16(d1t, mct),     t1b = veorq_u16(d1b, mcb);
            uint16x8_t ca1t = hl_bsl(d1t, mct, hc_nt), ca1b = hl_bsl(d1b, mcb, hc_nb);

            uint16x8_t s1t = veorq_u16(t1t, ca0t),    s1b = veorq_u16(t1b, ca0b);
            uint16x8_t f2t = vandq_u16(t1t, ca0t),    f2b = vandq_u16(t1b, ca0b);
            uint16x8_t s2t = veorq_u16(ca1t, f2t),    s2b = veorq_u16(ca1b, f2b);

            r_top = eval_sparse(s0t, s1t, s2t, r_top);
            r_bot = eval_sparse(s0b, s1b, s2b, r_bot);
        };

        step2();
        step2();
        step2();

        uint16x8_t n = vextq_u16(r_top, r_bot, 3);
        uint16x8_t c = vextq_u16(r_top, r_bot, 4);
        uint16x8_t s = vextq_u16(r_top, r_bot, 5);
        uint16x8_t nw_m = vshlq_n_u16(n, 1), ne_m = vshrq_n_u16(n, 1);
        uint16x8_t dt_n = veorq_u16(nw_m, ne_m), hs_n = veorq_u16(dt_n, n), hc_n = hl_bsl(dt_n, n, nw_m);
        uint16x8_t sw_m = vshlq_n_u16(s, 1), se_m = vshrq_n_u16(s, 1);
        uint16x8_t dt_s = veorq_u16(sw_m, se_m), hs_s = veorq_u16(dt_s, s), hc_s = hl_bsl(dt_s, s, sw_m);
        uint16x8_t w = vshlq_n_u16(c, 1), e = vshrq_n_u16(c, 1);
        uint16x8_t ms = veorq_u16(w, e), mc = vandq_u16(w, e);
        uint16x8_t d0 = veorq_u16(hs_n, hs_s), s0 = veorq_u16(d0, ms), ca0 = hl_bsl(d0, ms, hs_n);
        uint16x8_t d1 = veorq_u16(hc_n, hc_s), t1 = veorq_u16(d1, mc), ca1 = hl_bsl(d1, mc, hc_n);
        uint16x8_t s1 = veorq_u16(t1, ca0), f2 = vandq_u16(t1, ca0), s2 = veorq_u16(ca1, f2);
        return unpack_center_8x8_neon(eval_sparse(s0, s1, s2, c));
    }

    // Dedicated zero-overhead k=4 single & batched leaf dispatchers
    static uint64_t eval_l4_gol_k4_dispatch(const Impl*, uint64_t nw, uint64_t ne, uint64_t sw, uint64_t se) {
        return eval_l4_gol_k4_neon(nw, ne, sw, se);
    }

    // Register-only 1/2/3/4-wide Game of Life k=4 Level-4 evaluators (ZERO stack buffer copies,
    // ZERO indirect calls, saturating all 4 M-series NEON pipes -> 8.8 ns/blk vs 33.7 ns/blk!)
    __attribute__((noinline))
    void eval_gol_1(uint32_t id0) {
        const Node& nd0 = nodes[id0];
        const uint64_t* lptr = leaves.data();
        const uint64_t out0 = eval_l4_gol_k4_neon(
            lptr[nd0.nw & LEAF_MASK], lptr[nd0.ne & LEAF_MASK],
            lptr[nd0.sw & LEAF_MASK], lptr[nd0.se & LEAF_MASK]);
        const uint32_t z3 = zero_nodes[3];
        const uint32_t r0 = (out0 == 0ULL) ? z3 : make_leaf_lookup(out0);
        nodes[id0].result_full = r0;
    }

    __attribute__((noinline))
    void eval_gol_2(uint32_t id0, uint32_t id1) {
        const Node* nptr = nodes.data();
        const uint64_t* lptr = leaves.data();
        uint16x8_t rt0, rb0, rt1, rb1;
        {
            const Node& nd = nptr[id0];
            pack_16x16_to_2x128(lptr[nd.nw & LEAF_MASK], lptr[nd.ne & LEAF_MASK],
                                lptr[nd.sw & LEAF_MASK], lptr[nd.se & LEAF_MASK], rt0, rb0);
        }
        {
            const Node& nd = nptr[id1];
            pack_16x16_to_2x128(lptr[nd.nw & LEAF_MASK], lptr[nd.ne & LEAF_MASK],
                                lptr[nd.sw & LEAF_MASK], lptr[nd.se & LEAF_MASK], rt1, rb1);
        }
        for (int s = 0; s < 3; ++s) {
            step_gol_2reg_neon(rt0, rb0);
            step_gol_2reg_neon(rt1, rb1);
        }
        const uint64_t out0 = finish_gol_mid_neon(rt0, rb0);
        const uint64_t out1 = finish_gol_mid_neon(rt1, rb1);
        const uint32_t z3 = zero_nodes[3];
        const uint32_t r0 = (out0 == 0ULL) ? z3 : make_leaf_lookup(out0);
        const uint32_t r1 = (out1 == 0ULL) ? z3 : make_leaf_lookup(out1);
        Node* nout = nodes.data();
        nout[id0].result_full = r0;
        nout[id1].result_full = r1;
    }

    __attribute__((noinline))
    void eval_gol_3(uint32_t id0, uint32_t id1, uint32_t id2) {
        const Node* nptr = nodes.data();
        const uint64_t* lptr = leaves.data();
        uint16x8_t rt0, rb0, rt1, rb1, rt2, rb2;
        {
            const Node& nd = nptr[id0];
            pack_16x16_to_2x128(lptr[nd.nw & LEAF_MASK], lptr[nd.ne & LEAF_MASK],
                                lptr[nd.sw & LEAF_MASK], lptr[nd.se & LEAF_MASK], rt0, rb0);
        }
        {
            const Node& nd = nptr[id1];
            pack_16x16_to_2x128(lptr[nd.nw & LEAF_MASK], lptr[nd.ne & LEAF_MASK],
                                lptr[nd.sw & LEAF_MASK], lptr[nd.se & LEAF_MASK], rt1, rb1);
        }
        {
            const Node& nd = nptr[id2];
            pack_16x16_to_2x128(lptr[nd.nw & LEAF_MASK], lptr[nd.ne & LEAF_MASK],
                                lptr[nd.sw & LEAF_MASK], lptr[nd.se & LEAF_MASK], rt2, rb2);
        }
        for (int s = 0; s < 3; ++s) {
            step_gol_2reg_neon(rt0, rb0);
            step_gol_2reg_neon(rt1, rb1);
            step_gol_2reg_neon(rt2, rb2);
        }
        const uint64_t out0 = finish_gol_mid_neon(rt0, rb0);
        const uint64_t out1 = finish_gol_mid_neon(rt1, rb1);
        const uint64_t out2 = finish_gol_mid_neon(rt2, rb2);
        const uint32_t z3 = zero_nodes[3];
        const uint32_t r0 = (out0 == 0ULL) ? z3 : make_leaf_lookup(out0);
        const uint32_t r1 = (out1 == 0ULL) ? z3 : make_leaf_lookup(out1);
        const uint32_t r2 = (out2 == 0ULL) ? z3 : make_leaf_lookup(out2);
        Node* nout = nodes.data();
        nout[id0].result_full = r0;
        nout[id1].result_full = r1;
        nout[id2].result_full = r2;
    }

    __attribute__((noinline))
    void eval_gol_4(uint32_t id0, uint32_t id1, uint32_t id2, uint32_t id3) {
        const Node* nptr = nodes.data();
        const uint64_t* lptr = leaves.data();
        uint16x8_t rt0, rb0, rt1, rb1, rt2, rb2, rt3, rb3;
        {
            const Node& nd = nptr[id0];
            pack_16x16_to_2x128(lptr[nd.nw & LEAF_MASK], lptr[nd.ne & LEAF_MASK],
                                lptr[nd.sw & LEAF_MASK], lptr[nd.se & LEAF_MASK], rt0, rb0);
        }
        {
            const Node& nd = nptr[id1];
            pack_16x16_to_2x128(lptr[nd.nw & LEAF_MASK], lptr[nd.ne & LEAF_MASK],
                                lptr[nd.sw & LEAF_MASK], lptr[nd.se & LEAF_MASK], rt1, rb1);
        }
        {
            const Node& nd = nptr[id2];
            pack_16x16_to_2x128(lptr[nd.nw & LEAF_MASK], lptr[nd.ne & LEAF_MASK],
                                lptr[nd.sw & LEAF_MASK], lptr[nd.se & LEAF_MASK], rt2, rb2);
        }
        {
            const Node& nd = nptr[id3];
            pack_16x16_to_2x128(lptr[nd.nw & LEAF_MASK], lptr[nd.ne & LEAF_MASK],
                                lptr[nd.sw & LEAF_MASK], lptr[nd.se & LEAF_MASK], rt3, rb3);
        }
        for (int s = 0; s < 3; ++s) {
            step_gol_2reg_neon(rt0, rb0);
            step_gol_2reg_neon(rt1, rb1);
            step_gol_2reg_neon(rt2, rb2);
            step_gol_2reg_neon(rt3, rb3);
        }
        const uint64_t out0 = finish_gol_mid_neon(rt0, rb0);
        const uint64_t out1 = finish_gol_mid_neon(rt1, rb1);
        const uint64_t out2 = finish_gol_mid_neon(rt2, rb2);
        const uint64_t out3 = finish_gol_mid_neon(rt3, rb3);
        const uint32_t z3 = zero_nodes[3];
        const uint32_t r0 = (out0 == 0ULL) ? z3 : make_leaf_lookup(out0);
        const uint32_t r1 = (out1 == 0ULL) ? z3 : make_leaf_lookup(out1);
        const uint32_t r2 = (out2 == 0ULL) ? z3 : make_leaf_lookup(out2);
        const uint32_t r3 = (out3 == 0ULL) ? z3 : make_leaf_lookup(out3);
        Node* nout = nodes.data();
        nout[id0].result_full = r0;
        nout[id1].result_full = r1;
        nout[id2].result_full = r2;
        nout[id3].result_full = r3;
    }

    inline void dispatch_gol_misses(const uint32_t* miss, uint32_t m) {
        switch (m) {
            case 0: return;
            case 1: eval_gol_1(miss[0]); return;
            case 2: eval_gol_2(miss[0], miss[1]); return;
            case 3: eval_gol_3(miss[0], miss[1], miss[2]); return;
            case 4: eval_gol_4(miss[0], miss[1], miss[2], miss[3]); return;
            case 5: eval_gol_3(miss[0], miss[1], miss[2]); eval_gol_2(miss[3], miss[4]); return;
            case 6: eval_gol_3(miss[0], miss[1], miss[2]); eval_gol_3(miss[3], miss[4], miss[5]); return;
            case 7: eval_gol_4(miss[0], miss[1], miss[2], miss[3]); eval_gol_3(miss[4], miss[5], miss[6]); return;
            case 8: eval_gol_4(miss[0], miss[1], miss[2], miss[3]); eval_gol_4(miss[4], miss[5], miss[6], miss[7]); return;
            default:
                eval_gol_3(miss[0], miss[1], miss[2]);
                eval_gol_3(miss[3], miss[4], miss[5]);
                eval_gol_3(miss[6], miss[7], miss[8]);
                return;
        }
    }

    template <int NT>
    static void eval_l4_moore_ot_sparse_batch_dispatch(const Impl* self, const uint64_t* in,
                                                       uint64_t* out, uint32_t m) {
        uint16x8_t rt[9], rb[9];
        for (uint32_t i = 0; i < m; ++i) {
            pack_16x16_to_2x128(in[4 * i], in[4 * i + 1], in[4 * i + 2], in[4 * i + 3], rt[i], rb[i]);
        }
        const uint16x8_t zero = vdupq_n_u16(0);
        SparseOtTerm tm[NT];
        for (int t = 0; t < NT; ++t) tm[t] = self->sparse_ot[t];

        auto eval_sparse = [&](uint16x8_t s0, uint16x8_t s1, uint16x8_t s2, uint16x8_t c) -> uint16x8_t {
            uint16x8_t e0 = vandq_u16(vandq_u16(veorq_u16(s0, tm[0].p0), veorq_u16(s1, tm[0].p1)),
                                      veorq_u16(s2, tm[0].p2));
            uint16x8_t ab = vandq_u16(e0, tm[0].mb);
            uint16x8_t as = vandq_u16(e0, tm[0].ms);
            if constexpr (NT >= 2) {
                uint16x8_t e1 = vandq_u16(vandq_u16(veorq_u16(s0, tm[1].p0), veorq_u16(s1, tm[1].p1)),
                                          veorq_u16(s2, tm[1].p2));
                ab = vorrq_u16(ab, vandq_u16(e1, tm[1].mb));
                as = vorrq_u16(as, vandq_u16(e1, tm[1].ms));
            }
            if constexpr (NT >= 3) {
                uint16x8_t e2 = vandq_u16(vandq_u16(veorq_u16(s0, tm[2].p0), veorq_u16(s1, tm[2].p1)),
                                          veorq_u16(s2, tm[2].p2));
                ab = vorrq_u16(ab, vandq_u16(e2, tm[2].mb));
                as = vorrq_u16(as, vandq_u16(e2, tm[2].ms));
            }
            return hl_bit(c, as, ab);
        };

        for (int s = 0; s < 3; ++s) {
            for (uint32_t i = 0; i < m; ++i) {
                uint16x8_t r_top = rt[i], r_bot = rb[i];
                uint16x8_t wt = vshlq_n_u16(r_top, 1), et = vshrq_n_u16(r_top, 1);
                uint16x8_t dt = veorq_u16(wt, et), mct = vandq_u16(wt, et);
                uint16x8_t hst = veorq_u16(dt, r_top), hct = hl_bit(dt, r_top, wt);

                uint16x8_t wb = vshlq_n_u16(r_bot, 1), eb = vshrq_n_u16(r_bot, 1);
                uint16x8_t db = veorq_u16(wb, eb), mcb = vandq_u16(wb, eb);
                uint16x8_t hsb = veorq_u16(db, r_bot), hcb = hl_bit(db, r_bot, wb);

                uint16x8_t hs_nt = vextq_u16(zero, hst, 7), hc_nt = vextq_u16(zero, hct, 7);
                uint16x8_t hs_st = vextq_u16(hst, hsb, 1),  hc_st = vextq_u16(hct, hcb, 1);
                uint16x8_t hs_nb = vextq_u16(hst, hsb, 7),  hc_nb = vextq_u16(hct, hcb, 7);
                uint16x8_t hs_sb = vextq_u16(hsb, zero, 1), hc_sb = vextq_u16(hcb, zero, 1);

                uint16x8_t d0t = veorq_u16(hs_nt, hs_st), d0b = veorq_u16(hs_nb, hs_sb);
                uint16x8_t s0t = veorq_u16(d0t, dt),      s0b = veorq_u16(d0b, db);
                uint16x8_t ca0t = hl_bsl(d0t, dt, hs_nt), ca0b = hl_bsl(d0b, db, hs_nb);

                uint16x8_t d1t = veorq_u16(hc_nt, hc_st), d1b = veorq_u16(hc_nb, hc_sb);
                uint16x8_t t1t = veorq_u16(d1t, mct),     t1b = veorq_u16(d1b, mcb);
                uint16x8_t ca1t = hl_bsl(d1t, mct, hc_nt), ca1b = hl_bsl(d1b, mcb, hc_nb);

                uint16x8_t s1t = veorq_u16(t1t, ca0t),    s1b = veorq_u16(t1b, ca0b);
                uint16x8_t f2t = vandq_u16(t1t, ca0t),    f2b = vandq_u16(t1b, ca0b);
                uint16x8_t s2t = veorq_u16(ca1t, f2t),    s2b = veorq_u16(ca1b, f2b);

                rt[i] = eval_sparse(s0t, s1t, s2t, r_top);
                rb[i] = eval_sparse(s0b, s1b, s2b, r_bot);
            }
        }
        for (uint32_t i = 0; i < m; ++i) {
            uint16x8_t n = vextq_u16(rt[i], rb[i], 3);
            uint16x8_t c = vextq_u16(rt[i], rb[i], 4);
            uint16x8_t s = vextq_u16(rt[i], rb[i], 5);
            uint16x8_t nw_m = vshlq_n_u16(n, 1), ne_m = vshrq_n_u16(n, 1);
            uint16x8_t dt_n = veorq_u16(nw_m, ne_m), hs_n = veorq_u16(dt_n, n), hc_n = hl_bsl(dt_n, n, nw_m);
            uint16x8_t sw_m = vshlq_n_u16(s, 1), se_m = vshrq_n_u16(s, 1);
            uint16x8_t dt_s = veorq_u16(sw_m, se_m), hs_s = veorq_u16(dt_s, s), hc_s = hl_bsl(dt_s, s, sw_m);
            uint16x8_t w = vshlq_n_u16(c, 1), e = vshrq_n_u16(c, 1);
            uint16x8_t ms = veorq_u16(w, e), mc = vandq_u16(w, e);
            uint16x8_t d0 = veorq_u16(hs_n, hs_s), s0 = veorq_u16(d0, ms), ca0 = hl_bsl(d0, ms, hs_n);
            uint16x8_t d1 = veorq_u16(hc_n, hc_s), t1 = veorq_u16(d1, mc), ca1 = hl_bsl(d1, mc, hc_n);
            uint16x8_t s1 = veorq_u16(t1, ca0), f2 = vandq_u16(t1, ca0), s2 = veorq_u16(ca1, f2);
            out[i] = unpack_center_8x8_neon(eval_sparse(s0, s1, s2, c));
        }
    }

    static uint64_t eval_l4_moore_ot_k4_dispatch(const Impl* self, uint64_t nw, uint64_t ne, uint64_t sw, uint64_t se) {
        return self->eval_l4_moore_ot_neon(nw, ne, sw, se, 4);
    }
    static void eval_l4_moore_ot_k4_batch_dispatch(const Impl* self, const uint64_t* in,
                                                   uint64_t* out, uint32_t m) {
        uint16x8_t rt[9], rb[9];
        for (uint32_t i = 0; i < m; ++i) {
            pack_16x16_to_2x128(in[4 * i], in[4 * i + 1], in[4 * i + 2], in[4 * i + 3], rt[i], rb[i]);
        }
        for (int s = 0; s < 3; ++s) {
            for (uint32_t i = 0; i < m; ++i) {
                self->step_moore_ot_2reg_neon(rt[i], rb[i]);
            }
        }
        for (uint32_t i = 0; i < m; ++i) {
            uint16x8_t n_mid = vextq_u16(rt[i], rb[i], 3);
            uint16x8_t c_mid = vextq_u16(rt[i], rb[i], 4);
            uint16x8_t s_mid = vextq_u16(rt[i], rb[i], 5);
            out[i] = unpack_center_8x8_neon(self->step_moore_ot_1reg_neon(n_mid, c_mid, s_mid));
        }
    }
    static uint64_t eval_l4_vn_ot_k4_dispatch(const Impl* self, uint64_t nw, uint64_t ne, uint64_t sw, uint64_t se) {
        return self->eval_l4_vn_ot_neon(nw, ne, sw, se, 4);
    }
    static uint64_t eval_l4_vn_gen_k4_dispatch(const Impl* self, uint64_t nw, uint64_t ne, uint64_t sw, uint64_t se) {
        return self->eval_l4_vn_gen_neon(nw, ne, sw, se, 4);
    }
    static uint64_t eval_l4_jit_k4_dispatch(const Impl* self, uint64_t nw, uint64_t ne, uint64_t sw, uint64_t se) {
        return self->hl_jit_k4(nw, ne, sw, se);
    }
    static void eval_l4_jit_k4_batch_dispatch(const Impl* self, const uint64_t* in,
                                              uint64_t* out, uint32_t m) {
        self->hl_jit_k4_batch(in, out, m);
    }
#endif

    // Level 4 base case: 16x16 -> centered 8x8 after 2^step_exp steps (step_exp in {0, 1, 2} -> 1, 2, 4 steps)
    __attribute__((noinline))
    uint32_t eval_level4(uint32_t id, uint32_t step_exp) {
        const Node& nd = nodes[id];
        const uint64_t b_nw = leaves[nd.nw & LEAF_MASK];
        const uint64_t b_ne = leaves[nd.ne & LEAF_MASK];
        const uint64_t b_sw = leaves[nd.sw & LEAF_MASK];
        const uint64_t b_se = leaves[nd.se & LEAF_MASK];
        const uint32_t k = 1u << step_exp; // 1, 2, or 4

        uint64_t center = 0;
        switch (step_kind) {
            case StepKind::Const0:
                return get_uniform_node(3, 0);
            case StepKind::Const1:
                return get_uniform_node(3, 1);
            case StepKind::Identity:
                return make_leaf(center_8x8_zero_step(b_nw, b_ne, b_sw, b_se));
#if defined(__aarch64__)
            case StepKind::GameOfLife:
                center = eval_l4_gol_neon(b_nw, b_ne, b_sw, b_se, k);
                return make_leaf(center);
            case StepKind::MooreOT:
                center = eval_l4_moore_ot_neon(b_nw, b_ne, b_sw, b_se, k);
                return make_leaf(center);
            case StepKind::VnOT:
                center = eval_l4_vn_ot_neon(b_nw, b_ne, b_sw, b_se, k);
                return make_leaf(center);
            case StepKind::VnGeneral:
                center = eval_l4_vn_gen_neon(b_nw, b_ne, b_sw, b_se, k);
                return make_leaf(center);
            case StepKind::JitNeon:
                center = (k == 4) ? hl_jit_k4(b_nw, b_ne, b_sw, b_se)
                                  : hl_jit_k(b_nw, b_ne, b_sw, b_se, k);
                return make_leaf(center);
#endif
            default:
                break;
        }

        uint64_t q0, q1, q2, q3;
        pack_16x16_to_4x64(b_nw, b_ne, b_sw, b_se, q0, q1, q2, q3);

        for (uint32_t s = 0; s < k; ++s) {
            uint64_t top1 = (q1 << 16) | (q0 >> 48);
            uint64_t bot1 = (q1 >> 16) | (q2 << 48);
            uint64_t top2 = (q2 << 16) | (q1 >> 48);
            uint64_t bot2 = (q2 >> 16) | (q3 << 48);

            if (s + 1 < k) {
                uint64_t top0 = q0 << 16;
                uint64_t bot0 = (q0 >> 16) | (q1 << 48);
                uint64_t top3 = (q3 << 16) | (q2 >> 48);
                uint64_t bot3 = q3 >> 16;

                uint64_t nq0 = step_word(top0, q0, bot0);
                uint64_t nq1 = step_word(top1, q1, bot1);
                uint64_t nq2 = step_word(top2, q2, bot2);
                uint64_t nq3 = step_word(top3, q3, bot3);
                q0 = nq0;
                q1 = nq1;
                q2 = nq2;
                q3 = nq3;
            } else {
                // Final step only needs center rows 4..11 (q1 and q2)
                uint64_t nq1 = step_word(top1, q1, bot1);
                uint64_t nq2 = step_word(top2, q2, bot2);
                q1 = nq1;
                q2 = nq2;
            }
        }

        center = unpack_center_8x8(q1, q2);
        return make_leaf(center);
    }

    __attribute__((noinline))
    uint32_t eval_level4_full_cached(uint32_t id) {
        uint32_t res;
        if (__builtin_expect(eval_l4_k4_fn != nullptr, 1)) {
            const Node& nd = nodes[id];
            const uint64_t* lptr = leaves.data();
            const uint64_t center = eval_l4_k4_fn(
                this,
                lptr[nd.nw & LEAF_MASK],
                lptr[nd.ne & LEAF_MASK],
                lptr[nd.sw & LEAF_MASK],
                lptr[nd.se & LEAF_MASK]);
            res = make_leaf(center);
        } else {
            res = eval_level4(id, 2);
        }
        nodes[id].result_full = res;
        return res;
    }

    // Batched Level-4 full evaluator for Level 5 Pass 1 (n=9) & Pass 2 (n=4).
    // Deduplicates repeated misses in `arr[0..n-1]`, runs all unique misses in ONE step-interleaved
    // NEON batch (eliminating 4-step serial latency bubbles -> 2x-3.3x faster L4!), then caches results.
    template <int N>
    inline uint32_t eval_l4_array(uint32_t* arr) {
        uint32_t local_hits = 0;
        uint32_t miss_nodes[N];
        uint8_t slot_map[N]; // 0xFF if hit, else index into miss_nodes[0..m-1]
        uint32_t m = 0;

        const Node* nptr = nodes.data();
        for (int i = 0; i < N; ++i) {
            const uint32_t c = arr[i];
            const uint32_t r = nptr[c].result_full;
            if (__builtin_expect(r != INVALID_NODE, 1)) {
                local_hits++;
                arr[i] = r;
                slot_map[i] = 0xFFu;
            } else {
                uint32_t dup_k = m;
                for (uint32_t k = 0; k < m; ++k) {
                    if (miss_nodes[k] == c) {
                        dup_k = k;
                        local_hits++;
                        break;
                    }
                }
                if (dup_k == m) {
                    miss_nodes[m++] = c;
                }
                slot_map[i] = static_cast<uint8_t>(dup_k);
            }
        }

        if (m == 0) {
            return local_hits;
        }
        if (m == 1 || eval_l4_k4_batch_fn == nullptr) {
            uint32_t results[N];
            for (uint32_t k = 0; k < m; ++k) {
                results[k] = eval_level4_full_cached(miss_nodes[k]);
            }
            for (int i = 0; i < N; ++i) {
                if (slot_map[i] != 0xFFu) arr[i] = results[slot_map[i]];
            }
            return local_hits;
        }

        uint64_t in_buf[N * 4];
        uint64_t out_buf[N];
        const uint64_t* lptr = leaves.data();
        for (uint32_t k = 0; k < m; ++k) {
            const Node& nd = nptr[miss_nodes[k]];
            in_buf[4 * k + 0] = lptr[nd.nw & LEAF_MASK];
            in_buf[4 * k + 1] = lptr[nd.ne & LEAF_MASK];
            in_buf[4 * k + 2] = lptr[nd.sw & LEAF_MASK];
            in_buf[4 * k + 3] = lptr[nd.se & LEAF_MASK];
        }
        eval_l4_k4_batch_fn(this, in_buf, out_buf, m);

        uint32_t results[N];
        for (uint32_t k = 0; k < m; ++k) {
            const uint32_t leaf_id = make_leaf(out_buf[k]);
            nodes[miss_nodes[k]].result_full = leaf_id;
            results[k] = leaf_id;
        }
        for (int i = 0; i < N; ++i) {
            if (slot_map[i] != 0xFFu) arr[i] = results[slot_map[i]];
        }
        return local_hits;
    }

    // Dedicated Level-5 full-speed miss handlers (dispatched via eval_l5_miss_fn, separated from
    // result_full_miss so level>=6 stays compact with ZERO stack arrays and ZERO stack canary!).
#if defined(__aarch64__)
    __attribute__((noinline))
    uint32_t eval_level5_miss_gol(uint32_t id) {
        if (__builtin_expect(need_gc, 0)) {
            pin_stack[pin_top++] = id;
            run_gc();
            id = pin_stack[--pin_top];
        }

        const uint32_t z_sub = zero_nodes[4];
        const uint32_t z_grand = (z_sub != INVALID_NODE) ? zero_nodes[3] : INVALID_NODE;
        const uint64_t z_pair = uint64_t(z_grand) | (uint64_t(z_grand) << 32);
        auto mk4_ab = [&](uint64_t ab, uint64_t cd) -> uint32_t {
            if (((ab ^ z_pair) | (cd ^ z_pair)) == 0) {
                return z_sub;
            }
            return make_node_lookup_abcd(ab, cd);
        };

        const Node* n0 = nodes.data();
        const Node& cur = n0[id];
        const uint32_t nw = cur.nw;
        const uint32_t ne = cur.ne;
        const uint32_t sw = cur.sw;
        const uint32_t se = cur.se;

        uint64_t nw_bot, ne_bot, sw_top, se_top;
        std::memcpy(&nw_bot, &n0[nw].sw, 8);
        std::memcpy(&ne_bot, &n0[ne].sw, 8);
        std::memcpy(&sw_top, &n0[sw].nw, 8);
        std::memcpy(&se_top, &n0[se].nw, 8);
        const uint32_t g01 = n0[nw].ne, g02 = n0[ne].nw;
        const uint32_t g31 = n0[sw].se, g32 = n0[se].sw;
        const uint64_t mid_top = (nw_bot >> 32) | (ne_bot << 32);
        const uint64_t mid_bot = (sw_top >> 32) | (se_top << 32);

        uint32_t cs[9] = {
            nw,
            mk4_ab(uint64_t(g01) | (uint64_t(g02) << 32), mid_top),
            ne,
            mk4_ab(nw_bot, sw_top),
            mk4_ab(mid_top, mid_bot),
            mk4_ab(ne_bot, se_top),
            sw,
            mk4_ab(mid_bot, uint64_t(g31) | (uint64_t(g32) << 32)),
            se
        };

        uint32_t local_hits = 0;
        {
            const Node* nptr = nodes.data();
            uint32_t miss[9];
            uint32_t m = 0;
            for (int i = 0; i < 9; ++i) {
                const uint32_t c = cs[i];
                const uint32_t r = nptr[c].result_full;
                if (__builtin_expect(r != INVALID_NODE, 1)) {
                    local_hits++;
                    cs[i] = r;
                } else {
                    bool dup = false;
                    for (uint32_t k = 0; k < m; ++k) {
                        if (miss[k] == c) { dup = true; local_hits++; break; }
                    }
                    if (!dup) miss[m++] = c;
                }
            }
            if (m != 0) {
                dispatch_gol_misses(miss, m);
                const Node* nptr2 = nodes.data();
                for (int i = 0; i < 9; ++i) {
                    if (!(cs[i] & LEAF_BIT)) {
                        cs[i] = nptr2[cs[i]].result_full;
                    }
                }
            }
        }

        const uint64_t cs34 = uint64_t(cs[3]) | (uint64_t(cs[4]) << 32);
        const uint64_t cs45 = uint64_t(cs[4]) | (uint64_t(cs[5]) << 32);
        uint32_t ps[4] = {
            mk4_ab(uint64_t(cs[0]) | (uint64_t(cs[1]) << 32), cs34),
            mk4_ab(uint64_t(cs[1]) | (uint64_t(cs[2]) << 32), cs45),
            mk4_ab(cs34, uint64_t(cs[6]) | (uint64_t(cs[7]) << 32)),
            mk4_ab(cs45, uint64_t(cs[7]) | (uint64_t(cs[8]) << 32)),
        };

        {
            const Node* nptr = nodes.data();
            uint32_t miss[4];
            uint32_t m = 0;
            for (int i = 0; i < 4; ++i) {
                const uint32_t c = ps[i];
                const uint32_t r = nptr[c].result_full;
                if (__builtin_expect(r != INVALID_NODE, 1)) {
                    local_hits++;
                    ps[i] = r;
                } else {
                    bool dup = false;
                    for (uint32_t k = 0; k < m; ++k) {
                        if (miss[k] == c) { dup = true; local_hits++; break; }
                    }
                    if (!dup) miss[m++] = c;
                }
            }
            if (m != 0) {
                dispatch_gol_misses(miss, m);
                const Node* nptr2 = nodes.data();
                for (int i = 0; i < 4; ++i) {
                    if (!(ps[i] & LEAF_BIT)) {
                        ps[i] = nptr2[ps[i]].result_full;
                    }
                }
            }
        }

        cache_hits += local_hits;
        const uint32_t res = mk4_ab(uint64_t(ps[0]) | (uint64_t(ps[1]) << 32),
                                    uint64_t(ps[2]) | (uint64_t(ps[3]) << 32));
        nodes[id].result_full = res;
        return res;
    }

    static uint32_t eval_level5_miss_gol_dispatch(Impl* self, uint32_t id) {
        return self->eval_level5_miss_gol(id);
    }
#endif

    __attribute__((noinline))
    uint32_t eval_level5_miss_batch(uint32_t id) {
        if (__builtin_expect(need_gc, 0)) {
            pin_stack[pin_top++] = id;
            run_gc();
            id = pin_stack[--pin_top];
        }

        const uint32_t z_sub = zero_nodes[4];
        const uint32_t z_grand = (z_sub != INVALID_NODE) ? zero_nodes[3] : INVALID_NODE;
        const uint64_t z_pair = uint64_t(z_grand) | (uint64_t(z_grand) << 32);
        auto mk4_ab = [&](uint64_t ab, uint64_t cd) -> uint32_t {
            if (((ab ^ z_pair) | (cd ^ z_pair)) == 0) {
                return z_sub;
            }
            return make_node_lookup_abcd(ab, cd);
        };

        const Node* n0 = nodes.data();
        const Node& cur = n0[id];
        const uint32_t nw = cur.nw;
        const uint32_t ne = cur.ne;
        const uint32_t sw = cur.sw;
        const uint32_t se = cur.se;

        uint64_t nw_bot, ne_bot, sw_top, se_top;
        std::memcpy(&nw_bot, &n0[nw].sw, 8);
        std::memcpy(&ne_bot, &n0[ne].sw, 8);
        std::memcpy(&sw_top, &n0[sw].nw, 8);
        std::memcpy(&se_top, &n0[se].nw, 8);
        const uint32_t g01 = n0[nw].ne, g02 = n0[ne].nw;
        const uint32_t g31 = n0[sw].se, g32 = n0[se].sw;
        const uint64_t mid_top = (nw_bot >> 32) | (ne_bot << 32);
        const uint64_t mid_bot = (sw_top >> 32) | (se_top << 32);

        uint32_t cs[9] = {
            nw,
            mk4_ab(uint64_t(g01) | (uint64_t(g02) << 32), mid_top),
            ne,
            mk4_ab(nw_bot, sw_top),
            mk4_ab(mid_top, mid_bot),
            mk4_ab(ne_bot, se_top),
            sw,
            mk4_ab(mid_bot, uint64_t(g31) | (uint64_t(g32) << 32)),
            se
        };

        uint32_t local_hits = eval_l4_array<9>(cs);
        const uint64_t cs34 = uint64_t(cs[3]) | (uint64_t(cs[4]) << 32);
        const uint64_t cs45 = uint64_t(cs[4]) | (uint64_t(cs[5]) << 32);
        uint32_t ps[4] = {
            mk4_ab(uint64_t(cs[0]) | (uint64_t(cs[1]) << 32), cs34),
            mk4_ab(uint64_t(cs[1]) | (uint64_t(cs[2]) << 32), cs45),
            mk4_ab(cs34, uint64_t(cs[6]) | (uint64_t(cs[7]) << 32)),
            mk4_ab(cs45, uint64_t(cs[7]) | (uint64_t(cs[8]) << 32)),
        };
        local_hits += eval_l4_array<4>(ps);
        cache_hits += local_hits;
        const uint32_t res = mk4_ab(uint64_t(ps[0]) | (uint64_t(ps[1]) << 32),
                                    uint64_t(ps[2]) | (uint64_t(ps[3]) << 32));
        nodes[id].result_full = res;
        return res;
    }

    static uint32_t eval_level5_miss_batch_dispatch(Impl* self, uint32_t id) {
        return self->eval_level5_miss_batch(id);
    }

    __attribute__((noinline))
    uint32_t eval_level5_miss_direct(uint32_t id) {
        if (__builtin_expect(need_gc, 0)) {
            pin_stack[pin_top++] = id;
            run_gc();
            id = pin_stack[--pin_top];
        }

        const uint32_t z_sub = zero_nodes[4];
        const uint32_t z_grand = (z_sub != INVALID_NODE) ? zero_nodes[3] : INVALID_NODE;
        const uint64_t z_pair = uint64_t(z_grand) | (uint64_t(z_grand) << 32);
        auto mk4_ab = [&](uint64_t ab, uint64_t cd) -> uint32_t {
            if (((ab ^ z_pair) | (cd ^ z_pair)) == 0) {
                return z_sub;
            }
            if (__builtin_expect(ab == cd && (ab >> 32) == uint32_t(ab), 0)) {
                if (uint32_t(ab) == one_nodes[3]) {
                    const uint32_t o4 = one_nodes[4];
                    return (o4 != INVALID_NODE) ? o4 : get_uniform_node(4, 1);
                }
            }
            return make_node_lookup_abcd(ab, cd);
        };

        const Node* n0 = nodes.data();
        const Node& cur = n0[id];
        const uint32_t nw = cur.nw;
        const uint32_t ne = cur.ne;
        const uint32_t sw = cur.sw;
        const uint32_t se = cur.se;

        uint64_t nw_bot, ne_bot, sw_top, se_top;
        std::memcpy(&nw_bot, &n0[nw].sw, 8);
        std::memcpy(&ne_bot, &n0[ne].sw, 8);
        std::memcpy(&sw_top, &n0[sw].nw, 8);
        std::memcpy(&se_top, &n0[se].nw, 8);
        const uint32_t g01 = n0[nw].ne, g02 = n0[ne].nw;
        const uint32_t g31 = n0[sw].se, g32 = n0[se].sw;
        const uint64_t mid_top = (nw_bot >> 32) | (ne_bot << 32);
        const uint64_t mid_bot = (sw_top >> 32) | (se_top << 32);

        uint32_t c1 = nw;
        uint32_t c2 = mk4_ab(uint64_t(g01) | (uint64_t(g02) << 32), mid_top);
        uint32_t c3 = ne;
        uint32_t c4 = mk4_ab(nw_bot, sw_top);
        uint32_t c5 = mk4_ab(mid_top, mid_bot);
        uint32_t c6 = mk4_ab(ne_bot, se_top);
        uint32_t c7 = sw;
        uint32_t c8 = mk4_ab(mid_bot, uint64_t(g31) | (uint64_t(g32) << 32));
        uint32_t c9 = se;

        uint32_t local_hits = 0;
        auto eval4 = [&](uint32_t c) -> uint32_t {
            const uint32_t r = nodes[c].result_full;
            if (__builtin_expect(r != INVALID_NODE, 1)) {
                local_hits++;
                return r;
            }
            return eval_level4_full_cached(c);
        };
        c1 = eval4(c1); c2 = eval4(c2); c3 = eval4(c3);
        c4 = eval4(c4); c5 = eval4(c5); c6 = eval4(c6);
        c7 = eval4(c7); c8 = eval4(c8); c9 = eval4(c9);

        const uint64_t c45 = uint64_t(c4) | (uint64_t(c5) << 32);
        const uint64_t c56 = uint64_t(c5) | (uint64_t(c6) << 32);
        const uint32_t p0 = eval4(mk4_ab(uint64_t(c1) | (uint64_t(c2) << 32), c45));
        const uint32_t p1 = eval4(mk4_ab(uint64_t(c2) | (uint64_t(c3) << 32), c56));
        const uint32_t p2 = eval4(mk4_ab(c45, uint64_t(c7) | (uint64_t(c8) << 32)));
        const uint32_t p3 = eval4(mk4_ab(c56, uint64_t(c8) | (uint64_t(c9) << 32)));
        cache_hits += local_hits;

        const uint32_t res = mk4_ab(uint64_t(p0) | (uint64_t(p1) << 32),
                                    uint64_t(p2) | (uint64_t(p3) << 32));
        nodes[id].result_full = res;
        return res;
    }

    static uint32_t eval_level5_miss_direct_dispatch(Impl* self, uint32_t id) {
        return self->eval_level5_miss_direct(id);
    }

    // Cold recursive miss helpers for result_full_miss (level >= 6)
    __attribute__((noinline))
    uint32_t result_full_miss_p2(uint32_t id, uint32_t sub_level,
                                 uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
        uint32_t* const loc = pin_stack + pin_top;
        pin_top += 5;
        loc[0] = id;
        loc[1] = p0;
        loc[2] = p1;
        loc[3] = p2;
        loc[4] = p3;
        uint32_t local_hits = 9;
        for (int i = 1; i <= 4; ++i) {
            const uint32_t c = loc[i];
            const uint32_t r = nodes[c].result_full;
            if (r != INVALID_NODE) {
                local_hits++;
                loc[i] = r;
            } else {
                loc[i] = (sub_level == 5) ? eval_l5_miss_fn(this, c) : result_full_miss(c, sub_level);
            }
        }
        cache_hits += local_hits;
        const uint32_t res = make_node(sub_level, loc[1], loc[2], loc[3], loc[4]);
        nodes[loc[0]].result_full = res;
        pin_top -= 5;
        return res;
    }

    __attribute__((noinline))
    uint32_t result_full_miss_slow(uint32_t id, uint32_t sub_level,
                                   uint32_t c1, uint32_t c2, uint32_t c3,
                                   uint32_t c4, uint32_t c5, uint32_t c6,
                                   uint32_t c7, uint32_t c8, uint32_t c9) {
        ScopedPinFrame pin(this, id);
        uint32_t* const loc = pin.loc;
        loc[1] = c1; loc[2] = c2; loc[3] = c3;
        loc[4] = c4; loc[5] = c5; loc[6] = c6;
        loc[7] = c7; loc[8] = c8; loc[9] = c9;

        uint32_t local_hits = 0;
        for (int i = 1; i <= 9; ++i) {
            const uint32_t c = loc[i];
            const uint32_t r = nodes[c].result_full;
            if (__builtin_expect(r != INVALID_NODE, 1)) {
                local_hits++;
                loc[i] = r;
            } else {
                loc[i] = (sub_level == 5) ? eval_l5_miss_fn(this, c) : result_full_miss(c, sub_level);
            }
        }
        loc[10] = make_node(sub_level, loc[1], loc[2], loc[4], loc[5]);
        loc[11] = make_node(sub_level, loc[2], loc[3], loc[5], loc[6]);
        loc[12] = make_node(sub_level, loc[4], loc[5], loc[7], loc[8]);
        loc[13] = make_node(sub_level, loc[5], loc[6], loc[8], loc[9]);
        for (int i = 10; i <= 13; ++i) {
            const uint32_t c = loc[i];
            const uint32_t r = nodes[c].result_full;
            if (__builtin_expect(r != INVALID_NODE, 1)) {
                local_hits++;
                loc[i] = r;
            } else {
                loc[i] = (sub_level == 5) ? eval_l5_miss_fn(this, c) : result_full_miss(c, sub_level);
            }
        }
        cache_hits += local_hits;

        const uint32_t res = make_node(sub_level, loc[10], loc[11], loc[12], loc[13]);
        nodes[loc[0]].result_full = res;
        return res;
    }

    // Specialized hot path for full-speed HashLife (step_exp == level - 2, level >= 6 ONLY!).
    // ZERO local arrays -> ZERO stack canary! Cold recursive paths split into noinline tail helpers!
    uint32_t result_full_miss(uint32_t id, uint32_t level) {
        if (__builtin_expect(need_gc, 0)) {
            pin_stack[pin_top++] = id;
            run_gc();
            id = pin_stack[--pin_top];
        }

        const uint32_t sub_level = level - 1;
        const uint32_t grand_level = level - 2;
        const uint32_t z_sub = zero_nodes[sub_level];
        const uint32_t z_grand = (z_sub != INVALID_NODE) ? zero_nodes[grand_level] : INVALID_NODE;
        const uint64_t z_pair = uint64_t(z_grand) | (uint64_t(z_grand) << 32);

        auto mk_sub_ab = [&](uint64_t ab, uint64_t cd) -> uint32_t {
            if (((ab ^ z_pair) | (cd ^ z_pair)) == 0) {
                return z_sub;
            }
            if (__builtin_expect(ab == cd && (ab >> 32) == uint32_t(ab), 0)) {
                if (uint32_t(ab) == one_nodes[grand_level]) {
                    const uint32_t o_sub = one_nodes[sub_level];
                    return (o_sub != INVALID_NODE) ? o_sub : get_uniform_node(sub_level, 1);
                }
            }
            return make_node_lookup_abcd(ab, cd);
        };
        auto mk_sub = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) -> uint32_t {
            return mk_sub_ab(uint64_t(a) | (uint64_t(b) << 32),
                             uint64_t(c) | (uint64_t(d) << 32));
        };

        const Node* n0 = nodes.data();
        const Node& cur = n0[id];
        const uint32_t nw = cur.nw;
        const uint32_t ne = cur.ne;
        const uint32_t sw = cur.sw;
        const uint32_t se = cur.se;

        // Load 64-bit contiguous pairs directly from children -> c4 & c6 need ZERO packing!
        uint64_t nw_bot, ne_bot, sw_top, se_top;
        std::memcpy(&nw_bot, &n0[nw].sw, 8); // (g10, g11)
        std::memcpy(&ne_bot, &n0[ne].sw, 8); // (g12, g13)
        std::memcpy(&sw_top, &n0[sw].nw, 8); // (g20, g21)
        std::memcpy(&se_top, &n0[se].nw, 8); // (g22, g23)
        const uint32_t g01 = n0[nw].ne, g02 = n0[ne].nw;
        const uint32_t g31 = n0[sw].se, g32 = n0[se].sw;
        const uint64_t mid_top = (nw_bot >> 32) | (ne_bot << 32); // (g11, g12)
        const uint64_t mid_bot = (sw_top >> 32) | (se_top << 32); // (g21, g22)

        // Pass 1: build 9 level-(L-1) subnodes in registers
        const uint32_t c1 = nw;
        const uint32_t c2 = mk_sub_ab(uint64_t(g01) | (uint64_t(g02) << 32), mid_top);
        const uint32_t c3 = ne;
        const uint32_t c4 = mk_sub_ab(nw_bot, sw_top);
        const uint32_t c5 = mk_sub_ab(mid_top, mid_bot);
        const uint32_t c6 = mk_sub_ab(ne_bot, se_top);
        const uint32_t c7 = sw;
        const uint32_t c8 = mk_sub_ab(mid_bot, uint64_t(g31) | (uint64_t(g32) << 32));
        const uint32_t c9 = se;

        // Zero-pin fast path when all Pass 1 & Pass 2 children are already cached!
        const Node* nptr = nodes.data();
        const uint32_t r1 = nptr[c1].result_full;
        const uint32_t r2 = nptr[c2].result_full;
        const uint32_t r3 = nptr[c3].result_full;
        const uint32_t r4 = nptr[c4].result_full;
        const uint32_t r5 = nptr[c5].result_full;
        const uint32_t r6 = nptr[c6].result_full;
        const uint32_t r7 = nptr[c7].result_full;
        const uint32_t r8 = nptr[c8].result_full;
        const uint32_t r9 = nptr[c9].result_full;

        // For level >= 6, all valid r1..r9 and q0..q3 are internal nodes (bit 31 == 0),
        // while INVALID_NODE = 0xFFFFFFFF has bit 31 == 1 -> single OR-tree sign check!
        const bool p1_all_hit = (static_cast<int32_t>(r1 | r2 | r3 | r4 | r5 | r6 | r7 | r8 | r9) >= 0);
        if (__builtin_expect(p1_all_hit, 1)) {
            const uint64_t r45 = uint64_t(r4) | (uint64_t(r5) << 32);
            const uint64_t r56 = uint64_t(r5) | (uint64_t(r6) << 32);
            const uint32_t p0 = mk_sub_ab(uint64_t(r1) | (uint64_t(r2) << 32), r45);
            const uint32_t p1 = mk_sub_ab(uint64_t(r2) | (uint64_t(r3) << 32), r56);
            const uint32_t p2 = mk_sub_ab(r45, uint64_t(r7) | (uint64_t(r8) << 32));
            const uint32_t p3 = mk_sub_ab(r56, uint64_t(r8) | (uint64_t(r9) << 32));

            const Node* nptr2 = nodes.data();
            const uint32_t q0 = nptr2[p0].result_full;
            const uint32_t q1 = nptr2[p1].result_full;
            const uint32_t q2 = nptr2[p2].result_full;
            const uint32_t q3 = nptr2[p3].result_full;
            if (__builtin_expect(static_cast<int32_t>(q0 | q1 | q2 | q3) >= 0, 1)) {
                cache_hits += 13;
                const uint32_t res = mk_sub(q0, q1, q2, q3);
                nodes[id].result_full = res;
                return res;
            }
            return result_full_miss_p2(id, sub_level, p0, p1, p2, p3);
        }
        return result_full_miss_slow(id, sub_level, c1, c2, c3, c4, c5, c6, c7, c8, c9);
    }

    // Universal memoized HashLife recursion:
    // Given node `id` of level L >= 4, computes centered level-(L-1) node after 2^step_exp steps
    // (0 <= step_exp <= L - 2).
    uint32_t result(uint32_t id, uint32_t level, uint32_t step_exp) {
        if (step_exp == level - 2) {
            const uint32_t cached = nodes[id].result_full;
            if (__builtin_expect(cached != INVALID_NODE, 1)) {
                cache_hits++;
                return cached;
            }
            if (level == 4) {
                return eval_level4_full_cached(id);
            }
            if (level == 5) {
                return eval_l5_miss_fn(this, id);
            }
            return result_full_miss(id, level);
        }

        const bool is_half = (step_exp == level - 3);
        if (is_half) {
            const uint32_t cached = nodes[id].result_half;
            if (__builtin_expect(cached != INVALID_NODE, 1)) {
                cache_hits++;
                return cached;
            }
        } else {
            // O(1) analytical short-circuit for uniform nodes at any partial step_exp!
            if (id == zero_nodes[level]) {
                cache_hits++;
                return get_uniform_node(level - 1, step_bg_state(0, 1ULL << step_exp));
            }
            if (id == one_nodes[level]) {
                cache_hits++;
                return get_uniform_node(level - 1, step_bg_state(1, 1ULL << step_exp));
            }
            const uint32_t cached = partial_lookup(id, step_exp);
            if (cached != INVALID_NODE) {
                cache_hits++;
                return cached;
            }
        }

        if (level == 4) {
            uint32_t res = eval_level4(id, step_exp);
            if (is_half) {
                nodes[id].result_half = res;
            } else {
                partial_insert(id, step_exp, res);
            }
            return res;
        }

        ScopedPinFrame pin(this, id);
        uint32_t* const loc = pin.loc;

        if (__builtin_expect(need_gc, 0)) {
            run_gc();
        }

        const uint32_t sub_level = level - 1;
        const uint32_t grand_level = level - 2;

        const uint32_t nw = nodes[loc[0]].nw;
        const uint32_t ne = nodes[loc[0]].ne;
        const uint32_t sw = nodes[loc[0]].sw;
        const uint32_t se = nodes[loc[0]].se;

        const uint32_t g00 = nodes[nw].nw, g01 = nodes[nw].ne, g02 = nodes[ne].nw, g03 = nodes[ne].ne;
        const uint32_t g10 = nodes[nw].sw, g11 = nodes[nw].se, g12 = nodes[ne].sw, g13 = nodes[ne].se;
        const uint32_t g20 = nodes[sw].nw, g21 = nodes[sw].ne, g22 = nodes[se].nw, g23 = nodes[se].ne;
        const uint32_t g30 = nodes[sw].sw, g31 = nodes[sw].se, g32 = nodes[se].sw, g33 = nodes[se].se;

        // Partial speed (step_exp <= L - 3):
        // Pass 1 extracts centered level-(L-2) subnodes without advancing (0 steps)
        loc[1] = centered_subnode_of_quad(grand_level, g00, g01, g10, g11);
        loc[2] = centered_subnode_of_quad(grand_level, g01, g02, g11, g12);
        loc[3] = centered_subnode_of_quad(grand_level, g02, g03, g12, g13);
        loc[4] = centered_subnode_of_quad(grand_level, g10, g11, g20, g21);
        loc[5] = centered_subnode_of_quad(grand_level, g11, g12, g21, g22);
        loc[6] = centered_subnode_of_quad(grand_level, g12, g13, g22, g23);
        loc[7] = centered_subnode_of_quad(grand_level, g20, g21, g30, g31);
        loc[8] = centered_subnode_of_quad(grand_level, g21, g22, g31, g32);
        loc[9] = centered_subnode_of_quad(grand_level, g22, g23, g32, g33);

        // Pass 2 advances the 4 level-(L-1) subnodes by 2^step_exp
        loc[10] = make_node(sub_level, loc[1], loc[2], loc[4], loc[5]);
        loc[11] = make_node(sub_level, loc[2], loc[3], loc[5], loc[6]);
        loc[12] = make_node(sub_level, loc[4], loc[5], loc[7], loc[8]);
        loc[13] = make_node(sub_level, loc[5], loc[6], loc[8], loc[9]);

        if (is_half) {
            // step_exp == sub_level - 2 -> direct full-speed path!
            for (int i = 10; i <= 13; ++i) {
                const uint32_t c = loc[i];
                const uint32_t r = nodes[c].result_full;
                if (__builtin_expect(r != INVALID_NODE, 1)) {
                    cache_hits++;
                    loc[i] = r;
                } else {
                    if (sub_level == 4) {
                        loc[i] = eval_level4_full_cached(c);
                    } else if (sub_level == 5) {
                        loc[i] = eval_l5_miss_fn(this, c);
                    } else {
                        loc[i] = result_full_miss(c, sub_level);
                    }
                }
            }
        } else {
            for (int i = 10; i <= 13; ++i) {
                loc[i] = result(loc[i], sub_level, step_exp);
            }
        }

        const uint32_t res = make_node(sub_level, loc[10], loc[11], loc[12], loc[13]);
        if (is_half) {
            nodes[loc[0]].result_half = res;
        } else {
            partial_insert(loc[0], step_exp, res);
        }
        return res;
    }

    // Wrap root in a ring of `bg_state` nodes (doubles side length, keeps center fixed)
    void expand_root() {
        if (root_level >= MAX_TREE_LEVEL) {
            throw std::overflow_error("HashLife universe exceeded maximum supported level (2^60)");
        }
        const uint32_t L = root_level;
        const uint32_t e = get_uniform_node(L - 1, bg_state);
        const uint32_t nw = nodes[root].nw;
        const uint32_t ne = nodes[root].ne;
        const uint32_t sw = nodes[root].sw;
        const uint32_t se = nodes[root].se;

        const uint32_t nnw = make_node(L, e, e, e, nw);
        const uint32_t nne = make_node(L, e, e, ne, e);
        const uint32_t nsw = make_node(L, e, sw, e, e);
        const uint32_t nse = make_node(L, se, e, e, e);

        root = make_node(L + 1, nnw, nne, nsw, nse);
        root_x -= (1LL << (L - 1));
        root_y -= (1LL << (L - 1));
        root_level = L + 1;
    }

    // Strip redundant outer rings of uniform `bg_state` nodes (maintains root_level >= 4)
    void shrink_root() {
        while (root_level > 4) {
            const uint32_t L = root_level;
            const uint32_t e2 = get_uniform_node(L - 2, bg_state);
            const uint32_t nw = nodes[root].nw;
            const uint32_t ne = nodes[root].ne;
            const uint32_t sw = nodes[root].sw;
            const uint32_t se = nodes[root].se;

            if (nodes[nw].nw != e2 || nodes[nw].ne != e2 || nodes[nw].sw != e2) break;
            if (nodes[ne].nw != e2 || nodes[ne].ne != e2 || nodes[ne].se != e2) break;
            if (nodes[sw].nw != e2 || nodes[sw].sw != e2 || nodes[sw].se != e2) break;
            if (nodes[se].ne != e2 || nodes[se].sw != e2 || nodes[se].se != e2) break;

            const uint32_t c_nw = nodes[nw].se;
            const uint32_t c_ne = nodes[ne].sw;
            const uint32_t c_sw = nodes[sw].ne;
            const uint32_t c_se = nodes[se].nw;

            root = make_node(L - 1, c_nw, c_ne, c_sw, c_se);
            root_x += (1LL << (L - 2));
            root_y += (1LL << (L - 2));
            root_level = L - 1;
        }
    }

    // Check if ALL non-background cells lie strictly inside the central 1/4 x 1/4 of `root`
    // (required so advancing by up to 2^(root_level - 3) steps never escapes the returned 1/2 x 1/2).
    bool is_centered_quarter() {
        if (root_level < 5) return false;
        const uint32_t L = root_level;
        const uint32_t e2 = get_uniform_node(L - 2, bg_state);
        const uint32_t nw = nodes[root].nw;
        const uint32_t ne = nodes[root].ne;
        const uint32_t sw = nodes[root].sw;
        const uint32_t se = nodes[root].se;

        if (nodes[nw].nw != e2 || nodes[nw].ne != e2 || nodes[nw].sw != e2) return false;
        if (nodes[ne].nw != e2 || nodes[ne].ne != e2 || nodes[ne].se != e2) return false;
        if (nodes[sw].nw != e2 || nodes[sw].sw != e2 || nodes[sw].se != e2) return false;
        if (nodes[se].ne != e2 || nodes[se].sw != e2 || nodes[se].se != e2) return false;

        const uint32_t in_nw = nodes[nw].se;
        const uint32_t in_ne = nodes[ne].sw;
        const uint32_t in_sw = nodes[sw].ne;
        const uint32_t in_se = nodes[se].nw;

        if (L >= 6) {
            const uint32_t e3 = get_uniform_node(L - 3, bg_state);
            if (nodes[in_nw].nw != e3 || nodes[in_nw].ne != e3 || nodes[in_nw].sw != e3) return false;
            if (nodes[in_ne].nw != e3 || nodes[in_ne].ne != e3 || nodes[in_ne].se != e3) return false;
            if (nodes[in_sw].nw != e3 || nodes[in_sw].sw != e3 || nodes[in_sw].se != e3) return false;
            if (nodes[in_se].ne != e3 || nodes[in_se].sw != e3 || nodes[in_se].se != e3) return false;
            return true;
        }

        // L == 5: inner 4 grandchildren are 8x8 macro-leaves
        const uint64_t bg_mask = bg_state ? ~0ULL : 0ULL;
        if (((leaves[in_nw & LEAF_MASK] ^ bg_mask) & ~0xF0F0F0F000000000ULL) != 0) return false;
        if (((leaves[in_ne & LEAF_MASK] ^ bg_mask) & ~0x0F0F0F0F00000000ULL) != 0) return false;
        if (((leaves[in_sw & LEAF_MASK] ^ bg_mask) & ~0x00000000F0F0F0F0ULL) != 0) return false;
        if (((leaves[in_se & LEAF_MASK] ^ bg_mask) & ~0x000000000F0F0F0FULL) != 0) return false;
        return true;
    }

    void advance_power_of_2(uint32_t step_exp) {
        if (__builtin_expect(need_gc, 0)) {
            run_gc();
        }
        const uint32_t min_level = std::max<uint32_t>(5u, step_exp + 3u);
        while (root_level < min_level || !is_centered_quarter()) {
            expand_root();
        }

        const uint32_t old_level = root_level;
        root = result(root, old_level, step_exp);
        root_x += (1LL << (old_level - 2));
        root_y += (1LL << (old_level - 2));
        root_level = old_level - 1;

        bg_state = step_bg_state(bg_state, 1ULL << step_exp);
        shrink_root();
    }

    uint32_t build_from_grid(const BitGrid& grid, uint32_t level, uint64_t bx, uint64_t by) {
        const uint64_t w = grid.width();
        const uint64_t h = grid.height();
        if (bx >= w || by >= h) {
            return get_uniform_node(level, 0);
        }
        // Fast empty-block skip at level 6 (64x64, word-aligned -> skips 64 leaves + 21 nodes!)
        if (level == 6 && (bx & 63ULL) == 0 && bx + 64ULL <= w) {
            const uint32_t max_dy = static_cast<uint32_t>(std::min<uint64_t>(64, h - by));
            const uint32_t widx = static_cast<uint32_t>(bx >> 6);
            uint64_t any = 0;
            for (uint32_t dy = 0; dy < max_dy; ++dy) {
                any |= grid.row_ptr(static_cast<uint32_t>(by + dy))[widx];
            }
            if (any == 0) {
                return get_uniform_node(6, 0);
            }
        }
        if (level == 3) {
            uint64_t bits = 0;
            const uint32_t max_dy = static_cast<uint32_t>(std::min<uint64_t>(8, h - by));
            const uint32_t cnt = static_cast<uint32_t>(std::min<uint64_t>(8, w - bx));
            const uint64_t mask = (cnt == 8) ? 0xFFULL : ((1ULL << cnt) - 1ULL);
            const uint32_t widx = static_cast<uint32_t>(bx >> 6);
            const uint32_t boff = static_cast<uint32_t>(bx & 63);
            for (uint32_t dy = 0; dy < max_dy; ++dy) {
                const uint64_t* row = grid.row_ptr(static_cast<uint32_t>(by + dy));
                uint64_t word = row[widx] >> boff;
                if (boff + cnt > 64) {
                    word |= row[widx + 1] << (64 - boff);
                }
                bits |= (word & mask) << (8 * dy);
            }
            return make_leaf(bits);
        }
        const uint64_t half = 1ULL << (level - 1);
        uint32_t nw = build_from_grid(grid, level - 1, bx, by);
        uint32_t ne = build_from_grid(grid, level - 1, bx + half, by);
        uint32_t sw = build_from_grid(grid, level - 1, bx, by + half);
        uint32_t se = build_from_grid(grid, level - 1, bx + half, by + half);
        return make_node(level, nw, ne, sw, se);
    }

    void export_node(uint32_t id, uint32_t level, int64_t nx, int64_t ny,
                     BitGrid& dst, int64_t x0, int64_t y0, int64_t x1, int64_t y1) const {
        const int64_t size = 1LL << level;

        // Disjoint from requested export rectangle?
        if (nx + size <= x0 || nx >= x1 || ny + size <= y0 || ny >= y1) {
            return;
        }

        // Skip subtrees that match the pre-filled background state
        const uint32_t bg_node = bg_state ? one_nodes[level] : zero_nodes[level];
        if (id == bg_node) {
            return;
        }
        if (level == 3) {
            const uint64_t bits = leaves[id & LEAF_MASK];
            if (bg_state == 0 && bits == 0) {
                return;
            }
            const int64_t lx0 = std::max(nx, x0);
            const int64_t lx1 = std::min(nx + 8, x1);
            const int64_t ly0 = std::max(ny, y0);
            const int64_t ly1 = std::min(ny + 8, y1);

            const uint32_t sx0 = static_cast<uint32_t>(lx0 - nx);
            const uint32_t cnt = static_cast<uint32_t>(lx1 - lx0);
            const uint64_t mask = (cnt == 64) ? ~0ULL : ((1ULL << cnt) - 1ULL);
            const uint32_t dx0 = static_cast<uint32_t>(lx0 - x0);
            const uint32_t widx = dx0 >> 6;
            const uint32_t boff = dx0 & 63;

            for (int64_t gy = ly0; gy < ly1; ++gy) {
                const uint32_t sy = static_cast<uint32_t>(gy - ny);
                const uint64_t row_byte = (bits >> (8 * sy)) & 0xFFULL;
                const uint64_t val = (row_byte >> sx0) & mask;
                uint64_t* dst_row = dst.row_ptr(static_cast<uint32_t>(gy - y0));

                if (boff + cnt <= 64) {
                    dst_row[widx] = (dst_row[widx] & ~(mask << boff)) | (val << boff);
                } else {
                    const uint32_t lo_cnt = 64 - boff;
                    const uint64_t lo_mask = (1ULL << lo_cnt) - 1ULL;
                    dst_row[widx] = (dst_row[widx] & ~(lo_mask << boff)) | ((val & lo_mask) << boff);
                    const uint64_t hi_mask = mask >> lo_cnt;
                    dst_row[widx + 1] = (dst_row[widx + 1] & ~hi_mask) | (val >> lo_cnt);
                }
            }
            return;
        }
        if (bg_state == 0 && id == zero_nodes[level]) {
            return;
        }
        if (bg_state == 1 && id == one_nodes[level]) {
            return;
        }

        const int64_t half = size >> 1;
        const Node& nd = nodes[id];
        export_node(nd.nw, level - 1, nx, ny, dst, x0, y0, x1, y1);
        export_node(nd.ne, level - 1, nx + half, ny, dst, x0, y0, x1, y1);
        export_node(nd.sw, level - 1, nx, ny + half, dst, x0, y0, x1, y1);
        export_node(nd.se, level - 1, nx + half, ny + half, dst, x0, y0, x1, y1);
    }
};

HashLifeEngine::HashLifeEngine(const Rule& rule, size_t max_nodes)
    : impl_(new Impl(rule, max_nodes)), generation_(0) {}

HashLifeEngine::~HashLifeEngine() {
    delete impl_;
}

void HashLifeEngine::load_from_grid(const BitGrid& grid) {
    generation_ = 0;
    impl_->bg_state = 0;
    const uint64_t w = grid.width();
    const uint64_t h = grid.height();
    if (w == 0 || h == 0) {
        impl_->root_level = 4;
        impl_->root_x = 0;
        impl_->root_y = 0;
        impl_->root = impl_->get_uniform_node(4, 0);
        return;
    }

    uint64_t dim = std::max(w, h);
    uint32_t L = 4;
    while ((1ULL << L) < dim) {
        L++;
    }
    impl_->root_level = L;
    impl_->root_x = 0;
    impl_->root_y = 0;
    impl_->root = impl_->build_from_grid(grid, L, 0, 0);
    impl_->shrink_root();
}

void HashLifeEngine::load_from_cells(const std::vector<std::pair<int64_t, int64_t>>& cells) {
    generation_ = 0;
    impl_->bg_state = 0;
    if (cells.empty()) {
        impl_->root_level = 4;
        impl_->root_x = 0;
        impl_->root_y = 0;
        impl_->root = impl_->get_uniform_node(4, 0);
        return;
    }

    // Group live cells into 8x8 macro-leaf tiles using floor-div by 8 (arithmetic shift)
    struct TileCell {
        int64_t tx;
        int64_t ty;
        uint8_t bit;
    };
    std::vector<TileCell> tc;
    tc.reserve(cells.size());
    int64_t min_tx = std::numeric_limits<int64_t>::max();
    int64_t max_tx = std::numeric_limits<int64_t>::min();
    int64_t min_ty = std::numeric_limits<int64_t>::max();
    int64_t max_ty = std::numeric_limits<int64_t>::min();

    for (const auto& [x, y] : cells) {
        int64_t tx = x >> 3;
        int64_t ty = y >> 3;
        uint8_t lx = static_cast<uint8_t>(x & 7);
        uint8_t ly = static_cast<uint8_t>(y & 7);
        tc.push_back({tx, ty, static_cast<uint8_t>((ly << 3) | lx)});
        if (tx < min_tx) min_tx = tx;
        if (tx > max_tx) max_tx = tx;
        if (ty < min_ty) min_ty = ty;
        if (ty > max_ty) max_ty = ty;
    }

    std::sort(tc.begin(), tc.end(), [](const TileCell& a, const TileCell& b) {
        if (a.ty != b.ty) return a.ty < b.ty;
        return a.tx < b.tx;
    });

    const uint64_t span_x = static_cast<uint64_t>(max_tx - min_tx) + 1ULL;
    const uint64_t span_y = static_cast<uint64_t>(max_ty - min_ty) + 1ULL;
    const uint64_t span = std::max(span_x, span_y);

    uint32_t L = 4;
    while ((1ULL << (L - 3)) < span) {
        L++;
        if (L > MAX_TREE_LEVEL) {
            throw std::overflow_error("Cell coordinates span exceeds maximum HashLife level");
        }
    }

    struct LevelEntry {
        uint64_t ux;
        uint64_t uy;
        uint32_t id;
    };
    std::vector<LevelEntry> cur;
    cur.reserve(tc.size());

    size_t i = 0;
    while (i < tc.size()) {
        int64_t tx = tc[i].tx;
        int64_t ty = tc[i].ty;
        uint64_t bits = 0;
        while (i < tc.size() && tc[i].tx == tx && tc[i].ty == ty) {
            bits |= (1ULL << tc[i].bit);
            i++;
        }
        cur.push_back({static_cast<uint64_t>(tx - min_tx),
                       static_cast<uint64_t>(ty - min_ty),
                       impl_->make_leaf(bits)});
    }

    // Bottom-up quadtree construction from level 3 to level L
    std::vector<LevelEntry> next;
    for (uint32_t lvl = 3; lvl < L; ++lvl) {
        const uint32_t empty_child = impl_->get_uniform_node(lvl, 0);
        struct ParentChild {
            uint64_t px;
            uint64_t py;
            uint8_t quad;
            uint32_t id;
        };
        std::vector<ParentChild> pc;
        pc.reserve(cur.size());
        for (const auto& e : cur) {
            uint8_t q = static_cast<uint8_t>(((e.uy & 1ULL) << 1) | (e.ux & 1ULL));
            pc.push_back({e.ux >> 1, e.uy >> 1, q, e.id});
        }
        std::sort(pc.begin(), pc.end(), [](const ParentChild& a, const ParentChild& b) {
            if (a.py != b.py) return a.py < b.py;
            return a.px < b.px;
        });

        next.clear();
        next.reserve(pc.size());
        size_t j = 0;
        while (j < pc.size()) {
            uint64_t px = pc[j].px;
            uint64_t py = pc[j].py;
            uint32_t ch[4] = {empty_child, empty_child, empty_child, empty_child};
            while (j < pc.size() && pc[j].px == px && pc[j].py == py) {
                ch[pc[j].quad] = pc[j].id;
                j++;
            }
            uint32_t pid = impl_->make_node(lvl + 1, ch[0], ch[1], ch[2], ch[3]);
            next.push_back({px, py, pid});
        }
        cur.swap(next);
    }

    impl_->root = cur.empty() ? impl_->get_uniform_node(L, 0) : cur[0].id;
    impl_->root_level = L;
    impl_->root_x = min_tx * 8;
    impl_->root_y = min_ty * 8;
    impl_->shrink_root();
}

void HashLifeEngine::advance(uint64_t steps) {
    if (steps == 0) return;

    // Decompose into power-of-2 jumps from lowest set bit up, so smaller steps run
    // on compact universes and larger steps run at full HashLife speed!
    // Chunk any step >= 2^56 so root_level stays within MAX_TREE_LEVEL (60).
    uint64_t remaining = steps;
    while (remaining > 0) {
        uint32_t bit = static_cast<uint32_t>(std::countr_zero(remaining));
        if (bit > 56) bit = 56;
        impl_->advance_power_of_2(bit);
        const uint64_t dt = 1ULL << bit;
        remaining -= dt;
        generation_ += dt;
    }
}

void HashLifeEngine::export_to_grid(BitGrid& dst, int64_t x0, int64_t y0) const {
    if (dst.width() == 0 || dst.height() == 0) return;
    if (impl_->bg_state == 0) {
        dst.clear();
    } else {
        dst.fill_ones();
    }
    const int64_t x1 = x0 + static_cast<int64_t>(dst.width());
    const int64_t y1 = y0 + static_cast<int64_t>(dst.height());
    impl_->export_node(impl_->root, impl_->root_level, impl_->root_x, impl_->root_y, dst, x0, y0, x1, y1);
    dst.mask_padding_bits();
}

uint64_t HashLifeEngine::population() const {
    return impl_->compute_pop_root();
}

uint32_t HashLifeEngine::root_level() const {
    return impl_->root_level;
}

size_t HashLifeEngine::node_count() const {
    return impl_->nodes.size() + impl_->leaves.size();
}

size_t HashLifeEngine::cache_hits() const {
    return impl_->cache_hits;
}

RunStats hashlife_run(const Rule& rule, BitGrid& grid, uint64_t steps) {
    auto t0 = std::chrono::steady_clock::now();

    HashLifeEngine engine(rule);
    engine.load_from_grid(grid);
    engine.advance(steps);
    engine.export_to_grid(grid, 0, 0);

    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    RunStats stats;
    stats.backend_used = Backend::HashLife;
    stats.width = grid.width();
    stats.height = grid.height();
    stats.steps = steps;
    stats.elapsed_sec = elapsed;
    stats.gcells_per_sec =
        (elapsed > 0.0)
            ? (double(grid.width()) * double(grid.height()) * double(steps) / (elapsed * 1e9))
            : 0.0;
    stats.kernel_detail = "8x8-macro-leaf bit-parallel HashLife (unbounded zero-padded, L=" +
                          std::to_string(engine.root_level()) +
                          ", nodes=" + std::to_string(engine.node_count()) +
                          ", hits=" + std::to_string(engine.cache_hits()) + ")";
    return stats;
}

} // namespace ca
