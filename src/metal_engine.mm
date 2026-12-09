// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ca/metal_engine.hpp"
#include "ca/synth.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

#if __has_feature(objc_arc)
#define CA_RETAIN(x) (x)
#define CA_RELEASE(x) ((void)(x))
#else
#define CA_RETAIN(x) ([(x) retain])
#define CA_RELEASE(x) ([(x) release])
#endif

namespace ca {

namespace {

enum class KernelKind : uint8_t {
    SingleStep     = 0,
    RegWave        = 1,
    TgWave         = 2, // 16KB-union M=1 per-step seam (any K in 1..32, any rule)
    TgWaveCoarse   = 3, // 8SG  x R=8  M=4 Direct-Load/Store (4KB seam, 256 threads)
    TgWaveCoarse12 = 4, // 12SG x R=12 M=4 Direct-Load/Store (9KB tight seam, 384 threads, 20w x 352r @ K=16)
    TgWaveCoarse16 = 5, // 16SG x R=12 M=4 Direct-Load/Store (12KB tight seam, 512 threads, 27w x 352r @ K=16)
    TgWaveCoarseVN = 6  // 8SG  x R=16 M=4 Direct-Load/Store (8KB seam, 256 threads, 13w x 472r @ K=20)
};

struct CoarseGeom {
    uint32_t sgs;
    uint32_t R;
    uint32_t block_rows;
    uint32_t out_rows;
    uint32_t start_off;
    uint32_t out_b_off;
    uint32_t out_words;
};

inline CoarseGeom coarse_geom(KernelKind kind, uint32_t K) {
    uint32_t sgs = (kind == KernelKind::TgWaveCoarse16) ? 16u
                 : (kind == KernelKind::TgWaveCoarse12) ? 12u : 8u;
    uint32_t R   = (kind == KernelKind::TgWaveCoarseVN) ? 16u
                 : (kind == KernelKind::TgWaveCoarse12 || kind == KernelKind::TgWaveCoarse16) ? 12u : 8u;
    uint32_t block_rows = 32u * R;
    uint32_t out_rows   = block_rows - 2u * K;
    uint32_t total_span = (sgs - 1u) * 56u + 64u;
    uint32_t start_off  = ((K - 4u + 7u) / 8u) * 8u + 4u;
    uint32_t out_b_off  = (start_off - 4u) / 8u;
    uint32_t out_words  = (total_span - start_off - K) / 32u;
    return {sgs, R, block_rows, out_rows, start_off, out_b_off, out_words};
}

inline bool is_coarse_kind(KernelKind kind) {
    return kind == KernelKind::TgWaveCoarse ||
           kind == KernelKind::TgWaveCoarse12 ||
           kind == KernelKind::TgWaveCoarse16 ||
           kind == KernelKind::TgWaveCoarseVN;
}

struct PipelineKey {
    uint64_t rule_hash;
    uint8_t kind;
    uint8_t boundary;
    uint8_t k;
    uint8_t flags; // bit0=sparse_skip, bit1=aligned32

    bool operator==(const PipelineKey& o) const {
        return rule_hash == o.rule_hash && kind == o.kind &&
               boundary == o.boundary && k == o.k && flags == o.flags;
    }
};

struct PipelineKeyHash {
    size_t operator()(const PipelineKey& k) const {
        uint64_t h = k.rule_hash;
        uint64_t meta = (uint64_t(k.kind) << 24) | (uint64_t(k.boundary) << 16) |
                        (uint64_t(k.k) << 8) | uint64_t(k.flags);
        h ^= meta * 0x9e3779b97f4a7c15ULL;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        return static_cast<size_t>(h);
    }
};

struct CachedPipeline {
    id<MTLComputePipelineState> pso = nil;
    uint32_t op_count = 0;
    std::string synth_strategy;
    CircuitInputKind input_kind = CircuitInputKind::MooreDirect9;
};

struct GridParams {
    uint32_t W;
    uint32_t H;
    uint32_t words_x;
    uint32_t stride_u32;
    uint32_t last_mask;
    int32_t  row_start;
    int32_t  row_end;
    uint32_t aligned32;
};

struct MetalContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    std::mutex cache_mutex;
    std::unordered_map<PipelineKey, CachedPipeline, PipelineKeyHash> pipelines;
    std::unordered_map<uint64_t, SynthesizedCircuit> circuit_cache;

    std::mutex pool_mutex;
    id<MTLBuffer> priv_a = nil;
    id<MTLBuffer> priv_b = nil;
    size_t priv_bytes = 0;

    id<MTLBuffer> shared_tmp = nil;
    size_t shared_bytes = 0;

    // Dedicated Private ping-pong buffers for async Hybrid GPU strip execution
    std::mutex async_pool_mutex;
    id<MTLBuffer> async_priv_a = nil;
    id<MTLBuffer> async_priv_b = nil;
    size_t async_priv_bytes = 0;

    MetalContext() {
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (device) {
                queue = [device newCommandQueue];
            }
        }
    }

    ~MetalContext() {
        @autoreleasepool {
            for (auto& kv : pipelines) {
                if (kv.second.pso) CA_RELEASE(kv.second.pso);
            }
            pipelines.clear();
            if (priv_a) CA_RELEASE(priv_a);
            if (priv_b) CA_RELEASE(priv_b);
            if (shared_tmp) CA_RELEASE(shared_tmp);
            if (async_priv_a) CA_RELEASE(async_priv_a);
            if (async_priv_b) CA_RELEASE(async_priv_b);
            if (queue) CA_RELEASE(queue);
            if (device) CA_RELEASE(device);
        }
    }

    void ensure_private_buffers(size_t bytes) {
        if (bytes <= priv_bytes && priv_a && priv_b) return;
        size_t alloc_sz = (std::max<size_t>(bytes, 4096) + 4095) & ~size_t(4095);
        if (priv_a) { CA_RELEASE(priv_a); priv_a = nil; }
        if (priv_b) { CA_RELEASE(priv_b); priv_b = nil; }
        priv_a = [device newBufferWithLength:alloc_sz options:MTLResourceStorageModePrivate];
        priv_b = [device newBufferWithLength:alloc_sz options:MTLResourceStorageModePrivate];
        priv_bytes = alloc_sz;
    }

    void ensure_shared_tmp(size_t bytes) {
        if (bytes <= shared_bytes && shared_tmp) return;
        size_t alloc_sz = (std::max<size_t>(bytes, 4096) + 4095) & ~size_t(4095);
        if (shared_tmp) { CA_RELEASE(shared_tmp); shared_tmp = nil; }
        shared_tmp = [device newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
        shared_bytes = alloc_sz;
    }

    void ensure_async_private_buffers(size_t bytes) {
        if (bytes <= async_priv_bytes && async_priv_a && async_priv_b) return;
        size_t alloc_sz = (std::max<size_t>(bytes, 4096) + 4095) & ~size_t(4095);
        if (async_priv_a) { CA_RELEASE(async_priv_a); async_priv_a = nil; }
        if (async_priv_b) { CA_RELEASE(async_priv_b); async_priv_b = nil; }
        async_priv_a = [device newBufferWithLength:alloc_sz options:MTLResourceStorageModePrivate];
        async_priv_b = [device newBufferWithLength:alloc_sz options:MTLResourceStorageModePrivate];
        async_priv_bytes = alloc_sz;
    }
};

MetalContext& get_metal_ctx() {
    static MetalContext ctx;
    return ctx;
}

const SynthesizedCircuit& get_cached_circuit(const Rule& rule) {
    auto& ctx = get_metal_ctx();
    uint64_t h = rule.hash64();
    {
        std::lock_guard<std::mutex> lk(ctx.cache_mutex);
        auto it = ctx.circuit_cache.find(h);
        if (it != ctx.circuit_cache.end()) return it->second;
    }
    SynthesizedCircuit c = synthesize_rule(rule, TargetArch::MetalGPU);
    std::lock_guard<std::mutex> lk(ctx.cache_mutex);
    auto [it, inserted] = ctx.circuit_cache.emplace(h, std::move(c));
    return it->second;
}

id<MTLBuffer> wrap_or_copy_buffer(id<MTLDevice> dev, void* ptr, size_t alloc_bytes, bool& is_nocopy) {
    is_nocopy = false;
    if (ptr && alloc_bytes > 0 && ((uintptr_t(ptr) & 4095u) == 0) && ((alloc_bytes & 4095u) == 0)) {
        id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:ptr
                                                   length:alloc_bytes
                                                  options:MTLResourceStorageModeShared
                                              deallocator:nil];
        if (buf != nil) {
            is_nocopy = true;
            return buf;
        }
    }
    size_t len = std::max<size_t>(alloc_bytes, 4096);
    id<MTLBuffer> buf = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
    if (ptr && alloc_bytes > 0) {
        std::memcpy([buf contents], ptr, alloc_bytes);
    }
    return buf;
}

std::string vn_mask_expr(uint32_t m) {
    m &= 0x1Fu;
    switch (m) {
        case 0x00: return "0u";
        case 0x1F: return "0xFFFFFFFFu";
        case 0x01: return "~(p | q | a | b)";
        case 0x02: return "((p ^ q) & ~(a | b))";
        case 0x03: return "~(a | b | (p & q))";
        case 0x08: return "((p ^ q) & (a ^ b))";
        case 0x0A: return "(p ^ q)";
        case 0x0C: return "((p & q) | (a ^ b))";
        case 0x0E: return "((p | q | a | b) & ~(a & b))";
        case 0x10: return "(a & b)";
        case 0x12: return "((a & b) | ((p ^ q) & ~(a | b)))";
        case 0x15: return "~(p ^ q)";
        case 0x18: return "((a & b) | ((p ^ q) & (a ^ b)))";
        case 0x1C: return "((p & q) | a | b)";
        case 0x1E: return "(p | q | a | b)";
        default: break;
    }
    uint32_t inv = (~m) & 0x1Fu;
    switch (inv) {
        case 0x02: return "~((p ^ q) & ~(a | b))";
        case 0x08: return "~((p ^ q) & (a ^ b))";
        case 0x0C: return "~((p & q) | (a ^ b))";
        case 0x10: return "~(a & b)";
        case 0x12: return "~((a & b) | ((p ^ q) & ~(a | b)))";
        case 0x18: return "~((a & b) | ((p ^ q) & (a ^ b)))";
        default: return "";
    }
}

std::string try_emit_vn_outer_direct(uint32_t code) {
    uint32_t m0 = 0u, m1 = 0u;
    for (uint32_t s = 0u; s < 5u; ++s) {
        if ((code >> (2u * s)) & 1u)      m0 |= (1u << s);
        if ((code >> (2u * s + 1u)) & 1u) m1 |= (1u << s);
    }
    if (m0 == m1) {
        std::string e = vn_mask_expr(m0);
        if (!e.empty()) return e;
    } else if (m1 == 0x1Fu) {
        std::string e = vn_mask_expr(m0);
        if (!e.empty()) return "(c | " + e + ")";
    } else if (m1 == 0x00u) {
        std::string e = vn_mask_expr(m0);
        if (!e.empty()) return "((~c) & " + e + ")";
    } else if (m0 == 0x00u) {
        std::string e = vn_mask_expr(m1);
        if (!e.empty()) return "(c & " + e + ")";
    } else if (m0 == 0x1Fu) {
        std::string e = vn_mask_expr(m1);
        if (!e.empty()) return "((~c) | " + e + ")";
    } else if ((m0 & m1) == m0) {
        std::string e0 = vn_mask_expr(m0);
        std::string e1 = vn_mask_expr(m1 & ~m0);
        if (!e0.empty() && !e1.empty()) return "(" + e0 + " | (c & " + e1 + "))";
    } else if ((m0 & m1) == m1) {
        std::string e1 = vn_mask_expr(m1);
        std::string e0 = vn_mask_expr(m0 & ~m1);
        if (!e0.empty() && !e1.empty()) return "(" + e1 + " | ((~c) & " + e0 + "))";
    }
    return "";
}

std::string emit_common_msl_prefix(const Rule& rule, const SynthesizedCircuit& circuit, bool is_toroidal) {
    std::ostringstream os;
    os << "#include <metal_stdlib>\n";
    os << "using namespace metal;\n\n";
    os << "struct GridParams {\n";
    os << "    uint W;\n";
    os << "    uint H;\n";
    os << "    uint words_x;\n";
    os << "    uint stride_u32;\n";
    os << "    uint last_mask;\n";
    os << "    int  row_start;\n";
    os << "    int  row_end;\n";
    os << "    uint aligned32;\n";
    os << "};\n\n";

    if (circuit.input_kind == CircuitInputKind::Constant) {
        uint32_t cval = rule.eval_binary(0) ? 0xFFFFFFFFu : 0u;
        os << "inline uint eval_rule() { return " << cval << "u; }\n\n";
    } else {
        // Inline even heavy MooreDirect9 (loops are non-unrolled -> zero code bloat & zero ABI spill!)
        os << "inline uint eval_rule(";
        for (size_t i = 0; i < circuit.input_names.size(); ++i) {
            if (i > 0) os << ", ";
            os << "uint " << circuit.input_names[i];
        }
        os << ") {\n";
        os << circuit.emit_msl_body("uint") << "\n";
        os << "}\n\n";
    }

    switch (circuit.input_kind) {
        case CircuitInputKind::Constant:
            break;
        case CircuitInputKind::OuterTotalisticCSA:
            if (rule.rule_class == RuleClass::MooreOuterTotalistic && rule.code == 0xE0u) {
                // Conway's Game of Life (B3/S23, code=224=0xE0): direct fused xor3 + nand_and eq1!
                os << "inline uint step_ot_csa(uint h0_t, uint h1_t, uint lx_m, uint la_m, uint h0_b, uint h1_b, uint c) {\n"
                   << "    uint ab0 = h0_t ^ h0_b;\n"
                   << "    uint b0  = ab0 ^ lx_m;\n"
                   << "    uint ca0 = (h0_t & h0_b) | (ab0 & lx_m);\n"
                   << "    uint ab1 = h1_t ^ h1_b;\n"
                   << "    uint s   = (ab1 ^ la_m ^ ca0) & (b0 | c);\n"
                   << "    s &= ~(h1_t & h1_b);\n"
                   << "    return s & ~(ab1 & la_m);\n"
                   << "}\n\n";
            } else if (rule.rule_class == RuleClass::MooreOuterTotalistic && rule.code == 0x10u) {
                // Seeds (B2/S, code=16=0x10): direct fused xor3 + nand_and eq1!
                os << "inline uint step_ot_csa(uint h0_t, uint h1_t, uint lx_m, uint la_m, uint h0_b, uint h1_b, uint c) {\n"
                   << "    uint ab0 = h0_t ^ h0_b;\n"
                   << "    uint b0  = ab0 ^ lx_m;\n"
                   << "    uint ca0 = (h0_t & h0_b) | (ab0 & lx_m);\n"
                   << "    uint ab1 = h1_t ^ h1_b;\n"
                   << "    uint s   = (ab1 ^ la_m ^ ca0) & ~(b0 | c);\n"
                   << "    s &= ~(h1_t & h1_b);\n"
                   << "    return s & ~(ab1 & la_m);\n"
                   << "}\n\n";
            } else if (rule.rule_class == RuleClass::MooreOuterTotalistic && (rule.code & ~0xF0u) == 0u) {
                // Ultra-lean fused xor3 + nand_and eq1 path for rules with births/survivals only at counts {2, 3}
                os << "inline uint step_ot_csa(uint h0_t, uint h1_t, uint lx_m, uint la_m, uint h0_b, uint h1_b, uint c) {\n"
                   << "    uint ab0 = h0_t ^ h0_b;\n"
                   << "    uint b0  = ab0 ^ lx_m;\n"
                   << "    uint ca0 = (h0_t & h0_b) | (ab0 & lx_m);\n"
                   << "    uint ab1 = h1_t ^ h1_b;\n"
                   << "    uint s   = (ab1 ^ la_m ^ ca0) & eval_rule(0u, 0xFFFFFFFFu, 0u, b0, c);\n"
                   << "    s &= ~(h1_t & h1_b);\n"
                   << "    return s & ~(ab1 & la_m);\n"
                   << "}\n\n";
            } else if (rule.rule_class == RuleClass::MooreOuterTotalistic && rule.code == 0x10E0u) {
                // Exact ultra-lean HighLife (B36/S23, code=4320=0x10E0):
                // Only odd weight-2 sums (w2 in {1,3}) survive/birth; c2=maj(h1_t,h1_b,la_m) selects {2,3} vs {6,7}!
                os << "inline uint step_ot_csa(uint h0_t, uint h1_t, uint lx_m, uint la_m, uint h0_b, uint h1_b, uint c) {\n"
                   << "    uint ab0 = h0_t ^ h0_b;\n"
                   << "    uint b0  = ab0 ^ lx_m;\n"
                   << "    uint ca0 = (h0_t & h0_b) | (ab0 & lx_m);\n"
                   << "    uint ab1 = h1_t ^ h1_b;\n"
                   << "    uint c2  = (h1_t & h1_b) | (ab1 & la_m);\n"
                   << "    return (ab1 ^ la_m ^ ca0) & (c2 ^ (b0 | c));\n"
                   << "}\n\n";
            } else {
                os << "inline uint step_ot_csa(uint h0_t, uint h1_t, uint lx_m, uint la_m, uint h0_b, uint h1_b, uint c) {\n"
                   << "    uint ab0 = h0_t ^ h0_b;\n"
                   << "    uint b0  = ab0 ^ lx_m;\n"
                   << "    uint ca0 = (h0_t & h0_b) | (ab0 & lx_m);\n"
                   << "    uint ab1 = h1_t ^ h1_b;\n"
                   << "    uint t1  = ab1 ^ la_m;\n"
                   << "    uint ca1 = (h1_t & h1_b) | (ab1 & la_m);\n"
                   << "    return eval_rule(ca1, t1, ca0, b0, c);\n"
                   << "}\n\n";
            }
            break;
        case CircuitInputKind::TotalisticCSA:
            os << "inline uint step_tot_csa(uint h0_t, uint h1_t, uint h0_m, uint h1_m, uint h0_b, uint h1_b) {\n"
               << "    uint ab0 = h0_t ^ h0_b;\n"
               << "    uint b0  = ab0 ^ h0_m;\n"
               << "    uint ca0 = (h0_t & h0_b) | (ab0 & h0_m);\n"
               << "    uint ab1 = h1_t ^ h1_b;\n"
               << "    uint t1  = ab1 ^ h1_m;\n"
               << "    uint ca1 = (h1_t & h1_b) | (ab1 & h1_m);\n"
               << "    return eval_rule(ca1, t1, ca0, b0);\n"
               << "}\n\n";
            break;
        case CircuitInputKind::VnOuterCount: {
            std::string direct = (rule.rule_class == RuleClass::VnOuterTotalistic)
                                 ? try_emit_vn_outer_direct(rule.code) : "";
            if (!direct.empty()) {
                // Direct minimal (p, q, a, b) 5-neighbor formula (e.g. vn-ot:942 -> 11.4 Tc/s raw ALU!)
                os << "inline uint step_vn(uint n, uint w, uint c, uint e, uint s) {\n"
                   << "    uint p = n ^ s, a = n & s;\n"
                   << "    uint q = w ^ e, b = w & e;\n"
                   << "    return " << direct << ";\n"
                   << "}\n\n";
            } else {
                os << "inline uint step_vn(uint n, uint w, uint c, uint e, uint s) {\n"
                   << "    uint s0 = n ^ s;\n"
                   << "    uint c0 = n & s;\n"
                   << "    uint s1 = w ^ e;\n"
                   << "    uint c1 = w & e;\n"
                   << "    uint b0 = s0 ^ s1;\n"
                   << "    uint ca = s0 & s1;\n"
                   << "    uint b1 = (c0 ^ c1) | ca;\n"
                   << "    uint b2 = c0 & c1;\n"
                   << "    return eval_rule(b2, b1, b0, c);\n"
                   << "}\n\n";
            }
            break;
        }
        case CircuitInputKind::VnTotalCount:
            os << "inline uint step_vn(uint n, uint w, uint c, uint e, uint s) {\n"
               << "    uint lx = w ^ e;\n"
               << "    uint la = w & e;\n"
               << "    uint h0 = lx ^ c;\n"
               << "    uint h1 = la | (lx & c);\n"
               << "    uint ns_x = n ^ s;\n"
               << "    uint ns_a = n & s;\n"
               << "    uint b0 = h0 ^ ns_x;\n"
               << "    uint ca = ns_a | (h0 & ns_x);\n"
               << "    uint b1 = h1 ^ ca;\n"
               << "    uint b2 = h1 & ca;\n"
               << "    return eval_rule(b2, b1, b0);\n"
               << "}\n\n";
            break;
        case CircuitInputKind::VnDirect5:
            os << "inline uint step_vn(uint n, uint w, uint c, uint e, uint s) {\n"
               << "    return eval_rule(n, w, c, e, s);\n"
               << "}\n\n";
            break;
        case CircuitInputKind::MooreDirect9:
            os << "inline uint step_moore9(uint nw, uint n, uint ne, uint w, uint c, uint e, uint sw, uint s, uint se) {\n"
               << "    return eval_rule(nw, n, ne, w, c, e, sw, s, se);\n"
               << "}\n\n";
            break;
    }

    if (is_toroidal) {
        // Division-free wrap (avoids 32-bit integer '%' software divider register bloat!)
        os << "inline int wrap_mod(int v, int m) {\n"
           << "    while (v < 0) v += m;\n"
           << "    while (v >= m) v -= m;\n"
           << "    return v;\n"
           << "}\n"
           << "inline uint wrap_fast(int v, int m) {\n"
           << "    int r = (v < 0) ? (v + m) : ((v >= m) ? (v - m) : v);\n"
           << "    return uint(r);\n"
           << "}\n\n";
    } else {
        os << "inline uint compute_x_mask(int bit_start, int W) {\n"
           << "    int lo = max(0, -bit_start);\n"
           << "    int hi = min(32, W - bit_start);\n"
           << "    if (lo >= hi) return 0u;\n"
           << "    uint count = uint(hi - lo);\n"
           << "    uint m = (count == 32u) ? 0xFFFFFFFFu : ((1u << count) - 1u);\n"
           << "    return m << uint(lo);\n"
           << "}\n\n";
    }

    return os.str();
}

// ============================================================================
// Kernel 1: MetalSingleStep
//   - Heavy MooreDirect9 (aligned32): 16 rows/thread, 32x2 pinned TG (64 threads),
//     inlined eval_rule, direct L1-cached 3-load (zero simd_shuffle stalls) +
//     interior pointer-increment fast path -> 810+ Gc/s Rand512!
//   - Standard / !aligned32: 4 rows/thread, 16x16 pinned TG (256 threads).
// ============================================================================
bool is_fast_heavy_single(const SynthesizedCircuit& circuit, bool aligned32) {
    return (circuit.input_kind == CircuitInputKind::MooreDirect9 &&
            circuit.op_count > 32u && aligned32);
}

std::string generate_single_step_msl(const Rule& rule, const SynthesizedCircuit& circuit,
                                     bool is_toroidal, bool aligned32) {
    std::ostringstream os;
    os << emit_common_msl_prefix(rule, circuit, is_toroidal);

    if (is_fast_heavy_single(circuit, aligned32)) {
        os << "kernel void ca_single_step(\n"
           << "    device const uint* src [[buffer(0)]],\n"
           << "    device uint* dst [[buffer(1)]],\n"
           << "    constant GridParams& p [[buffer(2)]],\n"
           << "    uint2 gid [[thread_position_in_grid]])\n"
           << "{\n"
           << "    uint wx = gid.x;\n"
           << "    if (wx >= p.words_x) return;\n"
           << "    int y0 = p.row_start + int(gid.y * 16u);\n"
           << "    if (y0 >= p.row_end) return;\n"
           << "    int H = int(p.H);\n"
           << "    uint st = p.stride_u32;\n";
        if (is_toroidal) {
            os << "    uint wL = (wx == 0u) ? (p.words_x - 1u) : (wx - 1u);\n"
               << "    uint wR = (wx + 1u == p.words_x) ? 0u : (wx + 1u);\n"
               << "    device const uint* rp = src + uint(wrap_mod(y0 - 1, H)) * st;\n"
               << "    device const uint* rc = src + uint(wrap_mod(y0, H)) * st;\n"
               << "    uint pC = rp[wx], pL = (pC << 1) | (rp[wL] >> 31), pR = (pC >> 1) | (rp[wR] << 31);\n"
               << "    uint cC = rc[wx], cL = (cC << 1) | (rc[wL] >> 31), cR = (cC >> 1) | (rc[wR] << 31);\n"
               << "    if (y0 >= 0 && y0 + 16 < H && y0 + 16 <= p.row_end) {\n"
               << "        device const uint* rn = src + uint(y0 + 1) * st;\n"
               << "        device uint* dp = dst + uint(y0) * st + wx;\n"
               << "        for (uint r = 0u; r < 16u; ++r) {\n"
               << "            uint nC = rn[wx];\n"
               << "            uint nL = (nC << 1) | (rn[wL] >> 31);\n"
               << "            uint nR = (nC >> 1) | (rn[wR] << 31);\n"
               << "            *dp = step_moore9(pL, pC, pR, cL, cC, cR, nL, nC, nR);\n"
               << "            rn += st; dp += st;\n"
               << "            pL = cL; pC = cC; pR = cR; cL = nL; cC = nC; cR = nR;\n"
               << "        }\n"
               << "        return;\n"
               << "    }\n"
               << "    int y1 = min(y0 + 16, p.row_end);\n"
               << "    for (int y = y0; y < y1; ++y) {\n"
               << "        device const uint* rn = src + uint(wrap_mod(y + 1, H)) * st;\n"
               << "        uint nC = rn[wx], nL = (nC << 1) | (rn[wL] >> 31), nR = (nC >> 1) | (rn[wR] << 31);\n"
               << "        dst[wrap_fast(y, H) * st + wx] = step_moore9(pL, pC, pR, cL, cC, cR, nL, nC, nR);\n"
               << "        pL = cL; pC = cC; pR = cR; cL = nL; cC = nC; cR = nR;\n"
               << "    }\n";
        } else {
            os << "    bool hasL = (wx > 0u);\n"
               << "    bool hasR = (wx + 1u < p.words_x);\n"
               << "    auto load_z = [&](int gy, thread uint& L, thread uint& C, thread uint& R) {\n"
               << "        if (gy < 0 || gy >= H) { L = 0u; C = 0u; R = 0u; return; }\n"
               << "        device const uint* row = src + uint(gy) * st;\n"
               << "        C = row[wx];\n"
               << "        L = hasL ? ((C << 1) | (row[wx - 1u] >> 31)) : (C << 1);\n"
               << "        R = hasR ? ((C >> 1) | (row[wx + 1u] << 31)) : (C >> 1);\n"
               << "    };\n"
               << "    uint pL, pC, pR, cL, cC, cR;\n"
               << "    load_z(y0 - 1, pL, pC, pR);\n"
               << "    load_z(y0,     cL, cC, cR);\n"
               << "    if (hasL && hasR && y0 >= 0 && y0 + 16 < H && y0 + 16 <= p.row_end) {\n"
               << "        uint wL = wx - 1u, wR = wx + 1u;\n"
               << "        device const uint* rn = src + uint(y0 + 1) * st;\n"
               << "        device uint* dp = dst + uint(y0) * st + wx;\n"
               << "        for (uint r = 0u; r < 16u; ++r) {\n"
               << "            uint nC = rn[wx];\n"
               << "            uint nL = (nC << 1) | (rn[wL] >> 31);\n"
               << "            uint nR = (nC >> 1) | (rn[wR] << 31);\n"
               << "            *dp = step_moore9(pL, pC, pR, cL, cC, cR, nL, nC, nR);\n"
               << "            rn += st; dp += st;\n"
               << "            pL = cL; pC = cC; pR = cR; cL = nL; cC = nC; cR = nR;\n"
               << "        }\n"
               << "        return;\n"
               << "    }\n"
               << "    int y1 = min(y0 + 16, p.row_end);\n"
               << "    for (int y = y0; y < y1; ++y) {\n"
               << "        uint nL, nC, nR;\n"
               << "        load_z(y + 1, nL, nC, nR);\n"
               << "        dst[uint(y) * st + wx] = step_moore9(pL, pC, pR, cL, cC, cR, nL, nC, nR);\n"
               << "        pL = cL; pC = cC; pR = cR; cL = nL; cC = nC; cR = nR;\n"
               << "    }\n";
        }
        os << "}\n";
        return os.str();
    }

    os << "inline void load_row_lcr(device const uint* src, int gy, uint wx, constant GridParams& p,\n"
       << "                         thread uint& L, thread uint& C, thread uint& R) {\n";
    if (is_toroidal) {
        os << "    int ry = wrap_mod(gy, int(p.H));\n";
    } else {
        os << "    if (gy < 0 || gy >= int(p.H)) { L = 0u; C = 0u; R = 0u; return; }\n"
           << "    int ry = gy;\n";
    }
    os << "    device const uint* row = src + uint(ry) * p.stride_u32;\n"
       << "    C = row[wx];\n";
    if (aligned32) {
        if (is_toroidal) {
            os << "    uint wL = (wx == 0u) ? (p.words_x - 1u) : (wx - 1u);\n"
               << "    uint wR = (wx + 1u == p.words_x) ? 0u : (wx + 1u);\n"
               << "    L = (C << 1) | (row[wL] >> 31);\n"
               << "    R = (C >> 1) | (row[wR] << 31);\n";
        } else {
            os << "    L = (wx > 0u) ? ((C << 1) | (row[wx - 1u] >> 31)) : (C << 1);\n"
               << "    R = (wx + 1u < p.words_x) ? ((C >> 1) | (row[wx + 1u] << 31)) : (C >> 1);\n";
        }
    } else {
        os << "    if (wx == p.words_x - 1u) C &= p.last_mask;\n"
           << "    if (wx > 0u) {\n"
           << "        L = (C << 1) | (row[wx - 1u] >> 31);\n"
           << "    } else {\n";
        if (is_toroidal) {
            os << "        uint sw = (p.W - 1u) & 31u;\n"
               << "        uint wb = (row[p.words_x - 1u] >> sw) & 1u;\n"
               << "        L = (C << 1) | wb;\n";
        } else {
            os << "        L = C << 1;\n";
        }
        os << "    }\n"
           << "    if (wx + 1u < p.words_x) {\n"
           << "        R = (C >> 1) | (row[wx + 1u] << 31);\n"
           << "    } else {\n";
        if (is_toroidal) {
            os << "        uint se = (p.W - 1u) & 31u;\n"
               << "        uint eb = row[0] & 1u;\n"
               << "        R = (C >> 1) | (eb << se);\n";
        } else {
            os << "        R = C >> 1;\n";
        }
        os << "    }\n";
    }
    os << "}\n\n";

    os << "kernel void ca_single_step(\n"
       << "    device const uint* src [[buffer(0)]],\n"
       << "    device uint* dst [[buffer(1)]],\n"
       << "    constant GridParams& p [[buffer(2)]],\n"
       << "    uint2 gid [[thread_position_in_grid]])\n"
       << "{\n"
       << "    uint wx = gid.x;\n"
       << "    int y0 = p.row_start + int(gid.y * 4u);\n"
       << "    if (wx >= p.words_x || y0 >= p.row_end) return;\n"
       << "    uint out_mask = (wx == p.words_x - 1u) ? p.last_mask : 0xFFFFFFFFu;\n";

    auto emit_store_y = [&]() -> const char* {
        return is_toroidal ? "wrap_fast(y, int(p.H))" : "uint(y)";
    };

    if (circuit.input_kind == CircuitInputKind::Constant) {
        os << "    uint val = eval_rule() & out_mask;\n"
           << "    #pragma unroll\n"
           << "    for (uint r = 0u; r < 4u; ++r) {\n"
           << "        int y = y0 + int(r);\n"
           << "        if (y < p.row_end) dst[" << emit_store_y() << " * p.stride_u32 + wx] = val;\n"
           << "    }\n"
           << "}\n";
        return os.str();
    }

    bool is_csa = (circuit.input_kind == CircuitInputKind::OuterTotalisticCSA ||
                   circuit.input_kind == CircuitInputKind::TotalisticCSA);
    bool is_vn  = (circuit.input_kind == CircuitInputKind::VnOuterCount ||
                   circuit.input_kind == CircuitInputKind::VnTotalCount ||
                   circuit.input_kind == CircuitInputKind::VnDirect5);

    if (is_csa) {
        os << "    uint L, C, R;\n"
           << "    load_row_lcr(src, y0 - 1, wx, p, L, C, R);\n"
           << "    uint p_lx = L ^ R; uint p_la = L & R;\n"
           << "    uint p_h0 = p_lx ^ C; uint p_h1 = p_la | (p_lx & C);\n"
           << "    load_row_lcr(src, y0, wx, p, L, C, R);\n"
           << "    uint c_val = C;\n"
           << "    uint c_lx = L ^ R; uint c_la = L & R;\n"
           << "    uint c_h0 = c_lx ^ C; uint c_h1 = c_la | (c_lx & C);\n"
           << "    #pragma unroll\n"
           << "    for (uint r = 0u; r < 4u; ++r) {\n"
           << "        int y = y0 + int(r);\n"
           << "        if (y >= p.row_end) break;\n"
           << "        load_row_lcr(src, y + 1, wx, p, L, C, R);\n"
           << "        uint n_val = C;\n"
           << "        uint n_lx = L ^ R; uint n_la = L & R;\n"
           << "        uint n_h0 = n_lx ^ C; uint n_h1 = n_la | (n_lx & C);\n";
        if (circuit.input_kind == CircuitInputKind::OuterTotalisticCSA) {
            os << "        uint res = step_ot_csa(p_h0, p_h1, c_lx, c_la, n_h0, n_h1, c_val);\n";
        } else {
            os << "        uint res = step_tot_csa(p_h0, p_h1, c_h0, c_h1, n_h0, n_h1);\n";
        }
        os << "        dst[" << emit_store_y() << " * p.stride_u32 + wx] = res & out_mask;\n"
           << "        p_h0 = c_h0; p_h1 = c_h1;\n"
           << "        c_val = n_val; c_lx = n_lx; c_la = n_la; c_h0 = n_h0; c_h1 = n_h1;\n"
           << "    }\n"
           << "}\n";
    } else if (is_vn) {
        os << "    uint pL, pC, pR, cL, cC, cR, nL, nC, nR;\n"
           << "    load_row_lcr(src, y0 - 1, wx, p, pL, pC, pR);\n"
           << "    load_row_lcr(src, y0,     wx, p, cL, cC, cR);\n"
           << "    #pragma unroll\n"
           << "    for (uint r = 0u; r < 4u; ++r) {\n"
           << "        int y = y0 + int(r);\n"
           << "        if (y >= p.row_end) break;\n"
           << "        load_row_lcr(src, y + 1, wx, p, nL, nC, nR);\n"
           << "        uint res = step_vn(pC, cL, cC, cR, nC);\n"
           << "        dst[" << emit_store_y() << " * p.stride_u32 + wx] = res & out_mask;\n"
           << "        pC = cC; cL = nL; cC = nC; cR = nR;\n"
           << "    }\n"
           << "}\n";
    } else {
        os << "    uint pL, pC, pR, cL, cC, cR, nL, nC, nR;\n"
           << "    load_row_lcr(src, y0 - 1, wx, p, pL, pC, pR);\n"
           << "    load_row_lcr(src, y0,     wx, p, cL, cC, cR);\n"
           << "    for (uint r = 0u; r < 4u; ++r) {\n"
           << "        int y = y0 + int(r);\n"
           << "        if (y >= p.row_end) break;\n"
           << "        load_row_lcr(src, y + 1, wx, p, nL, nC, nR);\n"
           << "        uint res = step_moore9(pL, pC, pR, cL, cC, cR, nL, nC, nR);\n"
           << "        dst[" << emit_store_y() << " * p.stride_u32 + wx] = res & out_mask;\n"
           << "        pL = cL; pC = cC; pR = cR;\n"
           << "        cL = nL; cC = nC; cR = nR;\n"
           << "    }\n"
           << "}\n";
    }

    return os.str();
}

void emit_aligned_loader(std::ostringstream& os, bool is_toroidal, bool aligned32) {
    if (is_toroidal) {
        if (aligned32) {
            os << "inline uint load_word_aligned(device const uint* src, int gy, int wx, constant GridParams& p) {\n"
               << "    int ry = wrap_mod(gy, int(p.H));\n"
               << "    int mwx = wrap_mod(wx, int(p.words_x));\n"
               << "    return src[uint(ry) * p.stride_u32 + uint(mwx)];\n"
               << "}\n\n";
        } else {
            os << "inline uint load_word_aligned(device const uint* src, int gy, int wx, constant GridParams& p) {\n"
               << "    int ry = wrap_mod(gy, int(p.H));\n"
               << "    device const uint* row = src + uint(ry) * p.stride_u32;\n"
               << "    int W = int(p.W);\n"
               << "    int s = wrap_mod(wx * 32, W);\n"
               << "    uint widx = uint(s) >> 5;\n"
               << "    uint bit = uint(s) & 31u;\n"
               << "    if (s + 32 <= W) {\n"
               << "        uint lo = row[widx];\n"
               << "        if (bit == 0u) return lo;\n"
               << "        uint hi = (widx + 1u < p.words_x) ? row[widx + 1u] : 0u;\n"
               << "        if (widx + 1u == p.words_x - 1u) hi &= p.last_mask;\n"
               << "        return (lo >> bit) | (hi << (32u - bit));\n"
               << "    } else {\n"
               << "        uint len1 = uint(W - s);\n"
               << "        uint lo = row[widx];\n"
               << "        if (widx == p.words_x - 1u) lo &= p.last_mask;\n"
               << "        uint part1;\n"
               << "        if (bit == 0u) {\n"
               << "            part1 = lo;\n"
               << "        } else {\n"
               << "            uint hi = (widx + 1u < p.words_x) ? row[widx + 1u] : 0u;\n"
               << "            if (widx + 1u == p.words_x - 1u) hi &= p.last_mask;\n"
               << "            part1 = (lo >> bit) | (hi << (32u - bit));\n"
               << "        }\n"
               << "        part1 &= ((1u << len1) - 1u);\n"
               << "        return part1 | (row[0] << len1);\n"
               << "    }\n"
               << "}\n\n";
        }
    } else {
        os << "inline uint load_word_aligned(device const uint* src, int gy, int wx, constant GridParams& p) {\n"
           << "    if (gy < 0 || gy >= int(p.H) || wx < 0 || wx >= int(p.words_x)) return 0u;\n"
           << "    uint v = src[uint(gy) * p.stride_u32 + uint(wx)];\n"
           << "    if (wx == int(p.words_x) - 1) v &= p.last_mask;\n"
           << "    return v;\n"
           << "}\n\n";
    }
}

// ============================================================================
// Kernel 2: MetalRegWave (Scalar-Register SIMDgroup Temporal Wavefront)
//   - 4 SIMDgroups (128 threads), 5.5KB coalesced staging, ZERO barriers in loop!
//   - 12 explicit scalar regs/lane -> ~2,400 Gcells/s GoL, ~3,200 Gcells/s vn942!
// ============================================================================
std::string generate_reg_wave_msl(const Rule& rule, const SynthesizedCircuit& circuit,
                                  bool is_toroidal, uint32_t K, bool sparse_skip, bool aligned32) {
    std::ostringstream os;
    os << emit_common_msl_prefix(rule, circuit, is_toroidal);
    emit_aligned_loader(os, is_toroidal, aligned32);

    const uint32_t OUT_ROWS = 128u - 2u * K;
    const bool is_ot_csa  = (circuit.input_kind == CircuitInputKind::OuterTotalisticCSA);
    const bool is_tot_csa = (circuit.input_kind == CircuitInputKind::TotalisticCSA);
    const bool is_csa     = is_ot_csa || is_tot_csa;
    const bool is_vn      = (circuit.input_kind == CircuitInputKind::VnOuterCount ||
                             circuit.input_kind == CircuitInputKind::VnTotalCount ||
                             circuit.input_kind == CircuitInputKind::VnDirect5);
    const bool is_const   = (circuit.input_kind == CircuitInputKind::Constant);
    const bool can_sparse = sparse_skip && (rule.eval_binary(0) == 0);

    os << "kernel void ca_reg_wave(\n"
       << "    device const uint* src [[buffer(0)]],\n"
       << "    device uint* dst [[buffer(1)]],\n"
       << "    constant GridParams& p [[buffer(2)]],\n"
       << "    uint2 tgid [[threadgroup_position_in_grid]],\n"
       << "    uint tid [[thread_index_in_threadgroup]],\n"
       << "    uint sg [[simdgroup_index_in_threadgroup]],\n"
       << "    uint lane [[thread_index_in_simdgroup]])\n"
       << "{\n"
       << "    constexpr uint K = " << K << "u;\n"
       << "    constexpr uint OUT_ROWS = " << OUT_ROWS << "u;\n"
       << "    uint tile_wx = tgid.x * 8u;\n"
       << "    if (tile_wx >= p.words_x) return;\n"
       << "    int tile_y0 = int(p.row_start) + int(tgid.y * OUT_ROWS);\n"
       << "    if (tile_y0 >= int(p.row_end)) return;\n\n";

    if (is_const) {
        os << "    uint val = eval_rule();\n"
           << "    uint slx = tid & 7u, sly0 = tid >> 3, owx = tile_wx + slx;\n"
           << "    if (owx < p.words_x) {\n"
           << "        uint ov = (owx == p.words_x - 1u) ? (val & p.last_mask) : val;\n"
           << "        for (uint ly = K + sly0; ly < 128u - K; ly += 16u) {\n"
           << "            int gy = tile_y0 + int(ly - K);\n"
           << "            if (gy >= p.row_start && gy < p.row_end) dst[" << (is_toroidal ? "uint(wrap_mod(gy, int(p.H)))" : "uint(gy)") << " * p.stride_u32 + owx] = ov;\n"
           << "        }\n"
           << "    }\n"
           << "}\n";
        return os.str();
    }

    os << "    threadgroup uint tile[128][11];\n"
       << "    for (uint idx = tid; idx < 1280u; idx += 128u) {\n"
       << "        uint ly = idx / 10u, lx = idx % 10u;\n"
       << "        tile[ly][lx] = load_word_aligned(src, tile_y0 - int(K) + int(ly), int(tile_wx) - 1 + int(lx), p);\n"
       << "    }\n"
       << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n\n"
       << "    uint bx = sg * 2u;\n"
       << "    uint a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3;\n";
    if (!is_toroidal) {
        os << "    int bit0 = int(tile_wx + bx) * 32 - 16;\n"
           << "    uint xm0 = compute_x_mask(bit0, int(p.W)), xm1 = compute_x_mask(bit0 + 32, int(p.W)), xm2 = compute_x_mask(bit0 + 64, int(p.W));\n"
           << "    uint ym0, ym1, ym2, ym3;\n";
    }
    for (int r = 0; r < 4; ++r) {
        os << "    { uint ly = lane * 4u + " << r << "u;\n"
           << "      uint sL = tile[ly][bx], s0 = tile[ly][bx+1u], s1 = tile[ly][bx+2u], sR = tile[ly][bx+3u];\n"
           << "      a" << r << " = (sL >> 16) | (s0 << 16); b" << r << " = (s0 >> 16) | (s1 << 16); c" << r << " = (s1 >> 16) | (sR << 16);\n";
        if (!is_toroidal) {
            os << "      int gy = tile_y0 - int(K) + int(ly);\n"
               << "      ym" << r << " = (gy >= 0 && gy < int(p.H)) ? 0xFFFFFFFFu : 0u;\n"
               << "      a" << r << " &= (xm0 & ym" << r << "); b" << r << " &= (xm1 & ym" << r << "); c" << r << " &= (xm2 & ym" << r << ");\n";
        }
        os << "    }\n";
    }

    if (can_sparse) {
        os << "    uint any_live = a0|b0|c0 | a1|b1|c1 | a2|b2|c2 | a3|b3|c3;\n"
           << "    if (simd_or(any_live) != 0u) {\n";
    }

    os << "    for (uint step = 0u; step < K; ++step) {\n";

    auto emit_zero_mask = [&](int r) {
        if (!is_toroidal) {
            os << "        a" << r << " &= (xm0 & ym" << r << "); b" << r << " &= (xm1 & ym" << r << "); c" << r << " &= (xm2 & ym" << r << ");\n";
        }
    };

    if (is_csa) {
        auto emit_h3_decl = [&](const char* va, const char* vb, const char* vc, const char* pfx) {
            os << "        uint " << pfx << "L0 = " << va << " << 1, " << pfx << "R0 = (" << va << " >> 1) | (" << vb << " << 31);\n"
               << "        uint " << pfx << "lx0 = " << pfx << "L0 ^ " << pfx << "R0, " << pfx << "la0 = " << pfx << "L0 & " << pfx << "R0;\n"
               << "        uint " << pfx << "h00 = " << pfx << "lx0 ^ " << va << ", " << pfx << "h10 = " << pfx << "la0 | (" << pfx << "lx0 & " << va << ");\n"
               << "        uint " << pfx << "L1 = (" << vb << " << 1) | (" << va << " >> 31), " << pfx << "R1 = (" << vb << " >> 1) | (" << vc << " << 31);\n"
               << "        uint " << pfx << "lx1 = " << pfx << "L1 ^ " << pfx << "R1, " << pfx << "la1 = " << pfx << "L1 & " << pfx << "R1;\n"
               << "        uint " << pfx << "h01 = " << pfx << "lx1 ^ " << vb << ", " << pfx << "h11 = " << pfx << "la1 | (" << pfx << "lx1 & " << vb << ");\n"
               << "        uint " << pfx << "L2 = (" << vc << " << 1) | (" << vb << " >> 31), " << pfx << "R2 = " << vc << " >> 1;\n"
               << "        uint " << pfx << "lx2 = " << pfx << "L2 ^ " << pfx << "R2, " << pfx << "la2 = " << pfx << "L2 & " << pfx << "R2;\n"
               << "        uint " << pfx << "h02 = " << pfx << "lx2 ^ " << vc << ", " << pfx << "h12 = " << pfx << "la2 | (" << pfx << "lx2 & " << vc << ");\n";
        };
        auto emit_h3_assign = [&](const char* va, const char* vb, const char* vc) {
            os << "        {\n"
               << "            uint L0 = " << va << " << 1, R0 = (" << va << " >> 1) | (" << vb << " << 31);\n"
               << "            nlx0 = L0 ^ R0; nla0 = L0 & R0; nh00 = nlx0 ^ " << va << "; nh10 = nla0 | (nlx0 & " << va << ");\n"
               << "            uint L1 = (" << vb << " << 1) | (" << va << " >> 31), R1 = (" << vb << " >> 1) | (" << vc << " << 31);\n"
               << "            nlx1 = L1 ^ R1; nla1 = L1 & R1; nh01 = nlx1 ^ " << vb << "; nh11 = nla1 | (nlx1 & " << vb << ");\n"
               << "            uint L2 = (" << vc << " << 1) | (" << vb << " >> 31), R2 = " << vc << " >> 1;\n"
               << "            nlx2 = L2 ^ R2; nla2 = L2 & R2; nh02 = nlx2 ^ " << vc << "; nh12 = nla2 | (nlx2 & " << vc << ");\n"
               << "        }\n";
        };
        auto emit_v3 = [&](int r, const char* pp, const char* cp, const char* np) {
            for (int u = 0; u < 3; ++u) {
                const char* var = (u == 0) ? "a" : ((u == 1) ? "b" : "c");
                if (is_ot_csa) {
                    os << "        " << var << r << " = step_ot_csa(" << pp << "h0" << u << ", " << pp << "h1" << u << ", "
                       << cp << "lx" << u << ", " << cp << "la" << u << ", " << np << "h0" << u << ", " << np << "h1" << u << ", " << var << r << ");\n";
                } else {
                    os << "        " << var << r << " = step_tot_csa(" << pp << "h0" << u << ", " << pp << "h1" << u << ", "
                       << cp << "h0" << u << ", " << cp << "h1" << u << ", " << np << "h0" << u << ", " << np << "h1" << u << ");\n";
                }
            }
            emit_zero_mask(r);
        };

        emit_h3_decl("a0", "b0", "c0", "c_");
        os << "        uint bh00 = simd_shuffle_down(c_h00, 1), bh10 = simd_shuffle_down(c_h10, 1);\n"
           << "        uint bh01 = simd_shuffle_down(c_h01, 1), bh11 = simd_shuffle_down(c_h11, 1);\n"
           << "        uint bh02 = simd_shuffle_down(c_h02, 1), bh12 = simd_shuffle_down(c_h12, 1);\n";
        emit_h3_decl("a3", "b3", "c3", "t_");
        os << "        uint ph00 = simd_shuffle_up(t_h00, 1), ph10 = simd_shuffle_up(t_h10, 1);\n"
           << "        uint ph01 = simd_shuffle_up(t_h01, 1), ph11 = simd_shuffle_up(t_h11, 1);\n"
           << "        uint ph02 = simd_shuffle_up(t_h02, 1), ph12 = simd_shuffle_up(t_h12, 1);\n"
           << "        uint nlx0, nla0, nh00, nh10, nlx1, nla1, nh01, nh11, nlx2, nla2, nh02, nh12;\n";

        emit_h3_assign("a1", "b1", "c1");
        emit_v3(0, "p", "c_", "n");
        os << "        ph00=c_h00; ph10=c_h10; c_lx0=nlx0; c_la0=nla0; c_h00=nh00; c_h10=nh10;\n"
           << "        ph01=c_h01; ph11=c_h11; c_lx1=nlx1; c_la1=nla1; c_h01=nh01; c_h11=nh11;\n"
           << "        ph02=c_h02; ph12=c_h12; c_lx2=nlx2; c_la2=nla2; c_h02=nh02; c_h12=nh12;\n";

        emit_h3_assign("a2", "b2", "c2");
        emit_v3(1, "p", "c_", "n");
        os << "        ph00=c_h00; ph10=c_h10; c_lx0=nlx0; c_la0=nla0; c_h00=nh00; c_h10=nh10;\n"
           << "        ph01=c_h01; ph11=c_h11; c_lx1=nlx1; c_la1=nla1; c_h01=nh01; c_h11=nh11;\n"
           << "        ph02=c_h02; ph12=c_h12; c_lx2=nlx2; c_la2=nla2; c_h02=nh02; c_h12=nh12;\n";

        emit_v3(2, "p", "c_", "t_");
        emit_v3(3, "c_", "t_", "b");
    } else if (is_vn) {
        os << "        uint pa = simd_shuffle_up(a3, 1), pb = simd_shuffle_up(b3, 1), pc = simd_shuffle_up(c3, 1);\n"
           << "        uint ba = simd_shuffle_down(a0, 1), bb = simd_shuffle_down(b0, 1), bc = simd_shuffle_down(c0, 1);\n"
           << "        uint oa0 = step_vn(pa, a0 << 1,              a0, (a0 >> 1)|(b0 << 31), a1);\n"
           << "        uint ob0 = step_vn(pb, (b0 << 1)|(a0 >> 31), b0, (b0 >> 1)|(c0 << 31), b1);\n"
           << "        uint oc0 = step_vn(pc, (c0 << 1)|(b0 >> 31), c0, c0 >> 1,              c1);\n"
           << "        uint oa1 = step_vn(a0, a1 << 1,              a1, (a1 >> 1)|(b1 << 31), a2);\n"
           << "        uint ob1 = step_vn(b0, (b1 << 1)|(a1 >> 31), b1, (b1 >> 1)|(c1 << 31), b2);\n"
           << "        uint oc1 = step_vn(c0, (c1 << 1)|(b1 >> 31), c1, c1 >> 1,              c2);\n"
           << "        uint oa2 = step_vn(a1, a2 << 1,              a2, (a2 >> 1)|(b2 << 31), a3);\n"
           << "        uint ob2 = step_vn(b1, (b2 << 1)|(a2 >> 31), b2, (b2 >> 1)|(c2 << 31), b3);\n"
           << "        uint oc2 = step_vn(c1, (c2 << 1)|(b2 >> 31), c2, c2 >> 1,              c3);\n"
           << "        uint oa3 = step_vn(a2, a3 << 1,              a3, (a3 >> 1)|(b3 << 31), ba);\n"
           << "        uint ob3 = step_vn(b2, (b3 << 1)|(a3 >> 31), b3, (b3 >> 1)|(c3 << 31), bb);\n"
           << "        uint oc3 = step_vn(c2, (c3 << 1)|(b3 >> 31), c3, c3 >> 1,              bc);\n"
           << "        a0 = oa0; b0 = ob0; c0 = oc0; a1 = oa1; b1 = ob1; c1 = oc1;\n"
           << "        a2 = oa2; b2 = ob2; c2 = oc2; a3 = oa3; b3 = ob3; c3 = oc3;\n";
        for (int r = 0; r < 4; ++r) emit_zero_mask(r);
    } else {
        os << "        uint pa = simd_shuffle_up(a3, 1), pb = simd_shuffle_up(b3, 1), pc = simd_shuffle_up(c3, 1);\n"
           << "        uint ba = simd_shuffle_down(a0, 1), bb = simd_shuffle_down(b0, 1), bc = simd_shuffle_down(c0, 1);\n"
           << "        uint pLa = pa << 1, pRa = (pa >> 1)|(pb << 31), pLb = (pb << 1)|(pa >> 31), pRb = (pb >> 1)|(pc << 31), pLc = (pc << 1)|(pb >> 31), pRc = pc >> 1;\n"
           << "        uint cLa = a0 << 1, cRa = (a0 >> 1)|(b0 << 31), cLb = (b0 << 1)|(a0 >> 31), cRb = (b0 >> 1)|(c0 << 31), cLc = (c0 << 1)|(b0 >> 31), cRc = c0 >> 1;\n"
           << "        uint nLa = a1 << 1, nRa = (a1 >> 1)|(b1 << 31), nLb = (b1 << 1)|(a1 >> 31), nRb = (b1 >> 1)|(c1 << 31), nLc = (c1 << 1)|(b1 >> 31), nRc = c1 >> 1;\n"
           << "        uint oa0 = step_moore9(pLa,pa,pRa, cLa,a0,cRa, nLa,a1,nRa);\n"
           << "        uint ob0 = step_moore9(pLb,pb,pRb, cLb,b0,cRb, nLb,b1,nRb);\n"
           << "        uint oc0 = step_moore9(pLc,pc,pRc, cLc,c0,cRc, nLc,c1,nRc);\n"
           << "        pLa=cLa; pa=a0; pRa=cRa; pLb=cLb; pb=b0; pRb=cRb; pLc=cLc; pc=c0; pRc=cRc;\n"
           << "        cLa=nLa; cRa=nRa; cLb=nLb; cRb=nRb; cLc=nLc; cRc=nRc;\n"
           << "        nLa = a2 << 1; nRa = (a2 >> 1)|(b2 << 31); nLb = (b2 << 1)|(a2 >> 31); nRb = (b2 >> 1)|(c2 << 31); nLc = (c2 << 1)|(b2 >> 31); nRc = c2 >> 1;\n"
           << "        uint oa1 = step_moore9(pLa,pa,pRa, cLa,a1,cRa, nLa,a2,nRa);\n"
           << "        uint ob1 = step_moore9(pLb,pb,pRb, cLb,b1,cRb, nLb,b2,nRb);\n"
           << "        uint oc1 = step_moore9(pLc,pc,pRc, cLc,c1,cRc, nLc,c2,nRc);\n"
           << "        pLa=cLa; pa=a1; pRa=cRa; pLb=cLb; pb=b1; pRb=cRb; pLc=cLc; pc=c1; pRc=cRc;\n"
           << "        cLa=nLa; cRa=nRa; cLb=nLb; cRb=nRb; cLc=nLc; cRc=nRc;\n"
           << "        nLa = a3 << 1; nRa = (a3 >> 1)|(b3 << 31); nLb = (b3 << 1)|(a3 >> 31); nRb = (b3 >> 1)|(c3 << 31); nLc = (c3 << 1)|(b3 >> 31); nRc = c3 >> 1;\n"
           << "        uint oa2 = step_moore9(pLa,pa,pRa, cLa,a2,cRa, nLa,a3,nRa);\n"
           << "        uint ob2 = step_moore9(pLb,pb,pRb, cLb,b2,cRb, nLb,b3,nRb);\n"
           << "        uint oc2 = step_moore9(pLc,pc,pRc, cLc,c2,cRc, nLc,c3,nRc);\n"
           << "        pLa=cLa; pa=a2; pRa=cRa; pLb=cLb; pb=b2; pRb=cRb; pLc=cLc; pc=c2; pRc=cRc;\n"
           << "        cLa=nLa; cRa=nRa; cLb=nLb; cRb=nRb; cLc=nLc; cRc=nRc;\n"
           << "        nLa = ba << 1; nRa = (ba >> 1)|(bb << 31); nLb = (bb << 1)|(ba >> 31); nRb = (bb >> 1)|(bc << 31); nLc = (bc << 1)|(bb >> 31); nRc = bc >> 1;\n"
           << "        uint oa3 = step_moore9(pLa,pa,pRa, cLa,a3,cRa, nLa,ba,nRa);\n"
           << "        uint ob3 = step_moore9(pLb,pb,pRb, cLb,b3,cRb, nLb,bb,nRb);\n"
           << "        uint oc3 = step_moore9(pLc,pc,pRc, cLc,c3,cRc, nLc,bc,nRc);\n"
           << "        a0 = oa0; b0 = ob0; c0 = oc0; a1 = oa1; b1 = ob1; c1 = oc1;\n"
           << "        a2 = oa2; b2 = ob2; c2 = oc2; a3 = oa3; b3 = ob3; c3 = oc3;\n";
        for (int r = 0; r < 4; ++r) emit_zero_mask(r);
    }

    os << "    }\n";
    if (can_sparse) {
        os << "    }\n";
    }

    os << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    for (int r = 0; r < 4; ++r) {
        os << "    tile[lane * 4u + " << r << "u][bx]      = (a" << r << " >> 16) | (b" << r << " << 16);\n"
           << "    tile[lane * 4u + " << r << "u][bx + 1u] = (b" << r << " >> 16) | (c" << r << " << 16);\n";
    }
    os << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "    uint slx = tid & 7u, sly0 = tid >> 3, owx = tile_wx + slx;\n"
       << "    if (owx < p.words_x) {\n"
       << "        uint omask = (owx == p.words_x - 1u) ? p.last_mask : 0xFFFFFFFFu;\n"
       << "        for (uint ly = K + sly0; ly < 128u - K; ly += 16u) {\n"
       << "            int gy = tile_y0 + int(ly - K);\n"
       << "            if (gy >= p.row_start && gy < p.row_end) {\n"
       << "                dst[" << (is_toroidal ? "uint(wrap_mod(gy, int(p.H)))" : "uint(gy)") << " * p.stride_u32 + owx] = tile[ly][slx] & omask;\n"
       << "            }\n"
       << "        }\n"
       << "    }\n"
       << "}\n";

    return os.str();
}

// ============================================================================
// Kernel 3A: MetalTgWave (16KB EXACT union -> 2 TGs/core!, M=1 per-step seam)
//   - Works for ANY K in 1..32 and ANY RuleClass!
//   - 8 SGs (256 threads), 512 cols x 256 rows -> 82.0% halo eff at K=16!
//   - Reuses `threadgroup uint scratch[4096]` (16,384B) for BOTH staging & seam!
// ============================================================================
std::string generate_tg_wave_msl(const Rule& rule, const SynthesizedCircuit& circuit,
                                 bool is_toroidal, uint32_t K, bool sparse_skip, bool aligned32) {
    std::ostringstream os;
    os << emit_common_msl_prefix(rule, circuit, is_toroidal);
    emit_aligned_loader(os, is_toroidal, aligned32);

    const bool half_halo  = (K <= 16u);
    const uint32_t OUT_WORDS = half_halo ? 15u : 14u;
    const uint32_t OUT_ROWS  = 256u - 2u * K;
    const bool is_ot_csa  = (circuit.input_kind == CircuitInputKind::OuterTotalisticCSA);
    const bool is_tot_csa = (circuit.input_kind == CircuitInputKind::TotalisticCSA);
    const bool is_csa     = is_ot_csa || is_tot_csa;
    const bool is_vn      = (circuit.input_kind == CircuitInputKind::VnOuterCount ||
                             circuit.input_kind == CircuitInputKind::VnTotalCount ||
                             circuit.input_kind == CircuitInputKind::VnDirect5);
    const bool is_const   = (circuit.input_kind == CircuitInputKind::Constant);
    const bool can_sparse = sparse_skip && (rule.eval_binary(0) == 0);

    os << "kernel void ca_tg_wave(\n"
       << "    device const uint* src [[buffer(0)]],\n"
       << "    device uint* dst [[buffer(1)]],\n"
       << "    constant GridParams& p [[buffer(2)]],\n"
       << "    uint2 tgid [[threadgroup_position_in_grid]],\n"
       << "    uint tid [[thread_index_in_threadgroup]],\n"
       << "    uint sg [[simdgroup_index_in_threadgroup]],\n"
       << "    uint lane [[thread_index_in_simdgroup]])\n"
       << "{\n"
       << "    constexpr uint K = " << K << "u;\n"
       << "    constexpr uint OUT_WORDS = " << OUT_WORDS << "u;\n"
       << "    constexpr uint OUT_ROWS  = " << OUT_ROWS << "u;\n"
       << "    uint tile_wx = tgid.x * OUT_WORDS;\n"
       << "    int  tile_y0 = int(p.row_start) + int(tgid.y * OUT_ROWS);\n"
       << "    if (tile_wx >= p.words_x || tile_y0 >= int(p.row_end)) return;\n\n";

    if (is_const) {
        os << "    uint val = eval_rule();\n"
           << "    uint lx = tid & 15u, ly0 = tid >> 4;\n"
           << "    if (lx < OUT_WORDS) {\n"
           << "        uint owx = tile_wx + lx;\n"
           << "        if (owx < p.words_x) {\n"
           << "            uint ov = (owx == p.words_x - 1u) ? (val & p.last_mask) : val;\n"
           << "            for (uint ly = K + ly0; ly < 256u - K; ly += 16u) {\n"
           << "                int gy = tile_y0 + int(ly - K);\n"
           << "                if (gy >= p.row_start && gy < p.row_end) dst[" << (is_toroidal ? "uint(wrap_mod(gy, int(p.H)))" : "uint(gy)") << " * p.stride_u32 + owx] = ov;\n"
           << "            }\n"
           << "        }\n"
           << "    }\n"
           << "}\n";
        return os.str();
    }

    // EXACTLY 16,384 bytes -> fits 2 full threadgroups per 32KB M5 Pro GPU core!
    os << "    threadgroup uint scratch[4096];\n"
       << "    uint lx = tid & 15u, ly0 = tid >> 4;\n"
       << "    int wx_load = int(tile_wx) - 1 + int(lx);\n";

    if (is_toroidal && aligned32) {
        os << "    uint mwx0 = uint(wrap_mod(wx_load, int(p.words_x)));\n"
           << "    uint mwx1 = (mwx0 + 1u == p.words_x) ? 0u : (mwx0 + 1u);\n"
           << "    #pragma unroll\n"
           << "    for (uint b = 0u; b < 16u; ++b) {\n"
           << "        uint ly = b * 16u + ly0;\n"
           << "        uint ry = uint(wrap_mod(tile_y0 - int(K) + int(ly), int(p.H)));\n"
           << "        device const uint* row = src + ry * p.stride_u32;\n";
        if (half_halo) {
            os << "        uint s0 = row[mwx0];\n"
               << "        uint s1 = simd_shuffle_down(s0, 1);\n"
               << "        if (lx == 15u) s1 = row[mwx1];\n"
               << "        scratch[ly * 16u + lx] = (s0 >> 16) | (s1 << 16);\n";
        } else {
            os << "        scratch[ly * 16u + lx] = row[mwx0];\n";
        }
        os << "    }\n";
    } else {
        os << "    #pragma unroll\n"
           << "    for (uint b = 0u; b < 16u; ++b) {\n"
           << "        uint ly = b * 16u + ly0;\n"
           << "        int gy = tile_y0 - int(K) + int(ly);\n";
        if (half_halo) {
            os << "        uint s0 = load_word_aligned(src, gy, wx_load, p);\n"
               << "        uint s1 = simd_shuffle_down(s0, 1);\n"
               << "        if (lx == 15u) s1 = load_word_aligned(src, gy, wx_load + 1, p);\n"
               << "        scratch[ly * 16u + lx] = (s0 >> 16) | (s1 << 16);\n";
        } else {
            os << "        scratch[ly * 16u + lx] = load_word_aligned(src, gy, wx_load, p);\n";
        }
        os << "    }\n";
    }
    os << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n\n"
       << "    uint a0, b0, a1, b1, a2, b2, a3, b3, a4, b4, a5, b5, a6, b6, a7, b7;\n";
    if (!is_toroidal) {
        if (half_halo) {
            os << "    int bit0 = int(tile_wx + sg * 2u) * 32 - 16;\n";
        } else {
            os << "    int bit0 = (int(tile_wx) + int(sg * 2u) - 1) * 32;\n";
        }
        os << "    uint xm0 = compute_x_mask(bit0, int(p.W)), xm1 = compute_x_mask(bit0 + 32, int(p.W));\n"
           << "    uint y_valid = 0u;\n";
    }
    for (int r = 0; r < 8; ++r) {
        os << "    a" << r << " = scratch[(lane * 8u + " << r << "u) * 16u + sg * 2u];\n"
           << "    b" << r << " = scratch[(lane * 8u + " << r << "u) * 16u + sg * 2u + 1u];\n";
        if (!is_toroidal) {
            os << "    { int gy = tile_y0 - int(K) + int(lane * 8u + " << r << "u);\n"
               << "      if (gy >= 0 && gy < int(p.H)) { y_valid |= (1u << " << r << "u); a" << r << " &= xm0; b" << r << " &= xm1; }\n"
               << "      else { a" << r << " = 0u; b" << r << " = 0u; } }\n";
        }
    }
    os << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n\n";

    if (can_sparse) {
        os << "    uint any_live = a0|b0|a1|b1|a2|b2|a3|b3|a4|b4|a5|b5|a6|b6|a7|b7;\n"
           << "    uint sg_live = simd_or(any_live);\n"
           << "    if (lane == 0u) scratch[1024u + sg] = sg_live;\n"
           << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
           << "    uint all_live = scratch[1024]|scratch[1025]|scratch[1026]|scratch[1027]|scratch[1028]|scratch[1029]|scratch[1030]|scratch[1031];\n"
           << "    if (all_live == 0u) {\n"
           << "        if (lx < OUT_WORDS) {\n"
           << "            uint owx = tile_wx + lx;\n"
           << "            if (owx < p.words_x) {\n"
           << "                for (uint ly = K + ly0; ly < 256u - K; ly += 16u) {\n"
           << "                    int gy = tile_y0 + int(ly - K);\n"
           << "                    if (gy >= p.row_start && gy < p.row_end) dst[" << (is_toroidal ? "uint(wrap_mod(gy, int(p.H)))" : "uint(gy)") << " * p.stride_u32 + owx] = 0u;\n"
           << "                }\n"
           << "            }\n"
           << "        }\n"
           << "        return;\n"
           << "    }\n\n";
    }

    // Zero-bank-conflict double-buffered seam inside scratch[0..511]: base + sg*32 + lane
    os << "    for (uint step = 0u; step < K; ++step) {\n"
       << "        uint my_L = (a0 & 1u) | ((a1 & 1u)<<1) | ((a2 & 1u)<<2) | ((a3 & 1u)<<3) |\n"
       << "                    ((a4 & 1u)<<4) | ((a5 & 1u)<<5) | ((a6 & 1u)<<6) | ((a7 & 1u)<<7);\n"
       << "        uint my_R = (b0 >> 31) | ((b1 >> 31)<<1) | ((b2 >> 31)<<2) | ((b3 >> 31)<<3) |\n"
       << "                    ((b4 >> 31)<<4) | ((b5 >> 31)<<5) | ((b6 >> 31)<<6) | ((b7 >> 31)<<7);\n"
       << "        uint base = (step & 1u) * 256u;\n"
       << "        scratch[base + sg * 32u + lane] = my_L | (my_R << 8);\n"
       << "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "        uint wb = (sg > 0u) ? (scratch[base + (sg - 1u) * 32u + lane] >> 8) : 0u;\n"
       << "        uint eb = (sg < 7u) ? (scratch[base + (sg + 1u) * 32u + lane] & 0xFFu) : 0u;\n\n";

    auto emit_zero_mask2 = [&](int r) {
        if (!is_toroidal) {
            os << "        { uint ym = 0u - ((y_valid >> " << r << "u) & 1u); a" << r << " &= (xm0 & ym); b" << r << " &= (xm1 & ym); }\n";
        }
    };

    if (is_csa) {
        auto emit_h2_decl = [&](const char* va, const char* vb, int sh, const char* pfx) {
            os << "        uint " << pfx << "L0 = (" << va << " << 1) | ((wb >> " << sh << "u) & 1u);\n"
               << "        uint " << pfx << "R0 = (" << va << " >> 1) | (" << vb << " << 31);\n"
               << "        uint " << pfx << "lx0 = " << pfx << "L0 ^ " << pfx << "R0, " << pfx << "la0 = " << pfx << "L0 & " << pfx << "R0;\n"
               << "        uint " << pfx << "h00 = " << pfx << "lx0 ^ " << va << ", " << pfx << "h10 = " << pfx << "la0 | (" << pfx << "lx0 & " << va << ");\n"
               << "        uint " << pfx << "L1 = (" << vb << " << 1) | (" << va << " >> 31);\n"
               << "        uint " << pfx << "R1 = (" << vb << " >> 1) | (((eb >> " << sh << "u) & 1u) << 31);\n"
               << "        uint " << pfx << "lx1 = " << pfx << "L1 ^ " << pfx << "R1, " << pfx << "la1 = " << pfx << "L1 & " << pfx << "R1;\n"
               << "        uint " << pfx << "h01 = " << pfx << "lx1 ^ " << vb << ", " << pfx << "h11 = " << pfx << "la1 | (" << pfx << "lx1 & " << vb << ");\n";
        };
        auto emit_h2_assign = [&](int r_next) {
            os << "        {\n"
               << "            uint L0 = (a" << r_next << " << 1) | ((wb >> " << r_next << "u) & 1u), R0 = (a" << r_next << " >> 1) | (b" << r_next << " << 31);\n"
               << "            nlx0 = L0 ^ R0; nla0 = L0 & R0; nh00 = nlx0 ^ a" << r_next << "; nh10 = nla0 | (nlx0 & a" << r_next << ");\n"
               << "            uint L1 = (b" << r_next << " << 1) | (a" << r_next << " >> 31), R1 = (b" << r_next << " >> 1) | (((eb >> " << r_next << "u) & 1u) << 31);\n"
               << "            nlx1 = L1 ^ R1; nla1 = L1 & R1; nh01 = nlx1 ^ b" << r_next << "; nh11 = nla1 | (nlx1 & b" << r_next << ");\n"
               << "        }\n";
        };
        auto emit_step_pair = [&](int r, const char* ph00, const char* ph10, const char* ph01, const char* ph11,
                                  const char* clx0, const char* cla0, const char* ch00, const char* ch10,
                                  const char* clx1, const char* cla1, const char* ch01, const char* ch11,
                                  const char* nh00, const char* nh10, const char* nh01, const char* nh11) {
            if (is_ot_csa) {
                os << "        a" << r << " = step_ot_csa(" << ph00 << ", " << ph10 << ", " << clx0 << ", " << cla0 << ", " << nh00 << ", " << nh10 << ", a" << r << ");\n"
                   << "        b" << r << " = step_ot_csa(" << ph01 << ", " << ph11 << ", " << clx1 << ", " << cla1 << ", " << nh01 << ", " << nh11 << ", b" << r << ");\n";
            } else {
                os << "        a" << r << " = step_tot_csa(" << ph00 << ", " << ph10 << ", " << ch00 << ", " << ch10 << ", " << nh00 << ", " << nh10 << ");\n"
                   << "        b" << r << " = step_tot_csa(" << ph01 << ", " << ph11 << ", " << ch01 << ", " << ch11 << ", " << nh01 << ", " << nh11 << ");\n";
            }
            emit_zero_mask2(r);
        };

        emit_h2_decl("a0", "b0", 0, "c_");
        os << "        uint bh00 = simd_shuffle_down(c_h00, 1), bh10 = simd_shuffle_down(c_h10, 1);\n"
           << "        uint bh01 = simd_shuffle_down(c_h01, 1), bh11 = simd_shuffle_down(c_h11, 1);\n";
        emit_h2_decl("a7", "b7", 7, "t_");
        os << "        uint ph00 = simd_shuffle_up(t_h00, 1), ph10 = simd_shuffle_up(t_h10, 1);\n"
           << "        uint ph01 = simd_shuffle_up(t_h01, 1), ph11 = simd_shuffle_up(t_h11, 1);\n"
           << "        uint nlx0, nla0, nh00, nh10, nlx1, nla1, nh01, nh11;\n";

        for (int r = 0; r <= 5; ++r) {
            emit_h2_assign(r + 1);
            emit_step_pair(r, "ph00", "ph10", "ph01", "ph11",
                           "c_lx0", "c_la0", "c_h00", "c_h10",
                           "c_lx1", "c_la1", "c_h01", "c_h11",
                           "nh00", "nh10", "nh01", "nh11");
            os << "        ph00=c_h00; ph10=c_h10; c_lx0=nlx0; c_la0=nla0; c_h00=nh00; c_h10=nh10;\n"
               << "        ph01=c_h01; ph11=c_h11; c_lx1=nlx1; c_la1=nla1; c_h01=nh01; c_h11=nh11;\n";
        }
        emit_step_pair(6, "ph00", "ph10", "ph01", "ph11",
                       "c_lx0", "c_la0", "c_h00", "c_h10",
                       "c_lx1", "c_la1", "c_h01", "c_h11",
                       "t_h00", "t_h10", "t_h01", "t_h11");
        emit_step_pair(7, "c_h00", "c_h10", "c_h01", "c_h11",
                       "t_lx0", "t_la0", "t_h00", "t_h10",
                       "t_lx1", "t_la1", "t_h01", "t_h11",
                       "bh00", "bh10", "bh01", "bh11");
    } else if (is_vn) {
        os << "        uint pa = simd_shuffle_up(a7, 1), pb = simd_shuffle_up(b7, 1);\n"
           << "        uint ba = simd_shuffle_down(a0, 1), bb = simd_shuffle_down(b0, 1);\n"
           << "        uint ca = a0, cb = b0, na, nb;\n";
        for (int r = 0; r < 8; ++r) {
            if (r < 7) os << "        na = a" << (r + 1) << "; nb = b" << (r + 1) << ";\n";
            else       os << "        na = ba; nb = bb;\n";
            os << "        a" << r << " = step_vn(pa, (ca << 1)|((wb >> " << r << "u) & 1u), ca, (ca >> 1)|(cb << 31), na);\n"
               << "        b" << r << " = step_vn(pb, (cb << 1)|(ca >> 31), cb, (cb >> 1)|(((eb >> " << r << "u) & 1u) << 31), nb);\n";
            emit_zero_mask2(r);
            if (r < 7) os << "        pa = ca; pb = cb; ca = na; cb = nb;\n";
        }
    } else {
        os << "        uint pa = simd_shuffle_up(a7, 1), pb = simd_shuffle_up(b7, 1);\n"
           << "        uint pw = (simd_shuffle_up(wb, 1) >> 7) & 1u, pe = (simd_shuffle_up(eb, 1) >> 7) & 1u;\n"
           << "        uint ba = simd_shuffle_down(a0, 1), bb = simd_shuffle_down(b0, 1);\n"
           << "        uint bw = simd_shuffle_down(wb, 1) & 1u, be = simd_shuffle_down(eb, 1) & 1u;\n"
           << "        uint pLa = (pa << 1)|pw, pRa = (pa >> 1)|(pb << 31), pLb = (pb << 1)|(pa >> 31), pRb = (pb >> 1)|(pe << 31);\n"
           << "        uint ca = a0, cb = b0;\n"
           << "        uint cLa = (ca << 1)|(wb & 1u), cRa = (ca >> 1)|(cb << 31), cLb = (cb << 1)|(ca >> 31), cRb = (cb >> 1)|((eb & 1u) << 31);\n";
        for (int r = 0; r < 8; ++r) {
            if (r < 7) {
                os << "        { uint na = a" << (r + 1) << ", nb = b" << (r + 1) << ";\n"
                   << "          uint nw = (wb >> " << (r + 1) << "u) & 1u, ne = (eb >> " << (r + 1) << "u) & 1u;\n"
                   << "          uint nLa = (na << 1)|nw, nRa = (na >> 1)|(nb << 31), nLb = (nb << 1)|(na >> 31), nRb = (nb >> 1)|(ne << 31);\n"
                   << "          a" << r << " = step_moore9(pLa,pa,pRa, cLa,ca,cRa, nLa,na,nRa);\n"
                   << "          b" << r << " = step_moore9(pLb,pb,pRb, cLb,cb,cRb, nLb,nb,nRb);\n";
                emit_zero_mask2(r);
                os << "          pa=ca; pLa=cLa; pRa=cRa; pb=cb; pLb=cLb; pRb=cRb;\n"
                   << "          ca=na; cLa=nLa; cRa=nRa; cb=nb; cLb=nLb; cRb=nRb; }\n";
            } else {
                os << "        { uint nLa = (ba << 1)|bw, nRa = (ba >> 1)|(bb << 31), nLb = (bb << 1)|(ba >> 31), nRb = (bb >> 1)|(be << 31);\n"
                   << "          a7 = step_moore9(pLa,pa,pRa, cLa,ca,cRa, nLa,ba,nRa);\n"
                   << "          b7 = step_moore9(pLb,pb,pRb, cLb,cb,cRb, nLb,bb,nRb); }\n";
                emit_zero_mask2(7);
            }
        }
    }

    os << "    }\n\n"
       << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    for (int r = 0; r < 8; ++r) {
        os << "    scratch[(lane * 8u + " << r << "u) * 16u + sg * 2u]      = a" << r << ";\n"
           << "    scratch[(lane * 8u + " << r << "u) * 16u + sg * 2u + 1u] = b" << r << ";\n";
    }
    os << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n\n";

    if (half_halo) {
        os << "    if (lx < 15u) {\n"
           << "        uint owx = tile_wx + lx;\n"
           << "        if (owx < p.words_x) {\n"
           << "            uint omask = (owx == p.words_x - 1u) ? p.last_mask : 0xFFFFFFFFu;\n"
           << "            for (uint ly = K + ly0; ly < 256u - K; ly += 16u) {\n"
           << "                int gy = tile_y0 + int(ly - K);\n"
           << "                if (gy >= p.row_start && gy < p.row_end) {\n"
           << "                    uint outv = (scratch[ly * 16u + lx] >> 16) | (scratch[ly * 16u + lx + 1u] << 16);\n"
           << "                    dst[" << (is_toroidal ? "uint(wrap_mod(gy, int(p.H)))" : "uint(gy)") << " * p.stride_u32 + owx] = outv & omask;\n"
           << "                }\n"
           << "            }\n"
           << "        }\n"
           << "    }\n";
    } else {
        os << "    if (lx >= 1u && lx <= 14u) {\n"
           << "        uint owx = tile_wx + (lx - 1u);\n"
           << "        if (owx < p.words_x) {\n"
           << "            uint omask = (owx == p.words_x - 1u) ? p.last_mask : 0xFFFFFFFFu;\n"
           << "            for (uint ly = K + ly0; ly < 256u - K; ly += 16u) {\n"
           << "                int gy = tile_y0 + int(ly - K);\n"
           << "                if (gy >= p.row_start && gy < p.row_end) {\n"
           << "                    dst[" << (is_toroidal ? "uint(wrap_mod(gy, int(p.H)))" : "uint(gy)") << " * p.stride_u32 + owx] = scratch[ly * 16u + lx] & omask;\n"
           << "                }\n"
           << "            }\n"
           << "        }\n"
           << "    }\n";
    }

    os << "}\n";
    return os.str();
}

// ============================================================================
// Kernel 3B: MetalTgWaveCoarse (Parameterized Direct-Load/Store M=4 TgWave!)
//   - Supports 3 tuned geometries via CoarseGeom:
//       * TgWaveCoarse   (8SG  x R=8,  256 threads, 4KB seam, 13w x 224r @ K=16)
//       * TgWaveCoarse12 (12SG x R=12, 384 threads, 9KB tight seam, 20w x 352r @ K=16)
//       * TgWaveCoarseVN (8SG  x R=16, 256 threads, 8KB seam, 13w x 480r @ K=16)
//   - Direct global uint loads + direct disjoint 7-byte uchar stores (ZERO scratch transpose!)
//   - 4-bit horizontal overlap between adjacent SGs -> syncs seam ONLY ONCE every 4 steps!
//   - Native 64-bit `ulong` shifts + fused xor3/nand_and eq1 + pinned maxTotalThreadsPerTG!
// ============================================================================
std::string generate_tg_wave_coarse_msl(const Rule& rule, const SynthesizedCircuit& circuit,
                                        KernelKind kind, bool is_toroidal, uint32_t K,
                                        bool sparse_skip, bool aligned32) {
    std::ostringstream os;
    os << emit_common_msl_prefix(rule, circuit, is_toroidal);
    emit_aligned_loader(os, is_toroidal, aligned32);

    const CoarseGeom g = coarse_geom(kind, K);
    const uint32_t SGs        = g.sgs;
    const uint32_t R          = g.R; // 8, 12, or 16
    const uint32_t BLOCK_ROWS = g.block_rows;
    const uint32_t OUT_WORDS  = g.out_words;
    const uint32_t OUT_ROWS   = g.out_rows;
    const uint32_t ROUNDS     = K / 4u;
    const uint32_t START_OFF  = g.start_off;
    const uint32_t OUT_B_OFF  = g.out_b_off;

    const bool is_ot_csa  = (circuit.input_kind == CircuitInputKind::OuterTotalisticCSA);
    const bool is_tot_csa = (circuit.input_kind == CircuitInputKind::TotalisticCSA);
    const bool is_csa     = is_ot_csa || is_tot_csa;
    const bool can_sparse = sparse_skip && (rule.eval_binary(0) == 0);

    // Tightly packed seam: R=8 -> 2 uints/lane, R=12 -> 3 uints/lane, R=16 -> 4 uints/lane
    const uint32_t seam_per_lane = (R == 8u) ? 2u : ((R == 12u) ? 3u : 4u);
    const uint32_t seam_stride   = SGs * 32u;

    os << "kernel void ca_tg_wave_coarse(\n"
       << "    device const uint* src [[buffer(0)]],\n"
       << "    device uint* dst [[buffer(1)]],\n"
       << "    constant GridParams& p [[buffer(2)]],\n"
       << "    uint2 tgid [[threadgroup_position_in_grid]],\n"
       << "    uint sg [[simdgroup_index_in_threadgroup]],\n"
       << "    uint lane [[thread_index_in_simdgroup]])\n"
       << "{\n"
       << "    constexpr uint K = " << K << "u;\n"
       << "    constexpr uint OUT_WORDS  = " << OUT_WORDS << "u;\n"
       << "    constexpr uint OUT_ROWS   = " << OUT_ROWS << "u;\n"
       << "    constexpr uint BLOCK_ROWS = " << BLOCK_ROWS << "u;\n"
       << "    constexpr uint ROUNDS     = " << ROUNDS << "u;\n"
       << "    uint tile_wx = tgid.x * OUT_WORDS;\n"
       << "    int  tile_y0 = p.row_start + int(tgid.y * OUT_ROWS);\n"
       << "    if (tile_wx >= p.words_x || tile_y0 >= p.row_end) return;\n\n";

    if (ROUNDS > 1u || can_sparse) {
        os << "    threadgroup uint seam[2][" << (seam_per_lane * seam_stride) << "];\n";
    }

    // Exact global starting bit for SG `sg` (arithmetic floor division handles negative bit0 cleanly)
    os << "    int tile_bit0 = int(tile_wx) * 32 - " << START_OFF << " + int(sg * 56u);\n"
       << "    int w0_i = (tile_bit0 >= 0) ? (tile_bit0 >> 5) : -((-tile_bit0 + 31) >> 5);\n"
       << "    uint sh  = uint(tile_bit0 - w0_i * 32);\n"
       << "    uint rsh = 32u - sh;\n"
       << "    uint ";
    for (uint32_t r = 0; r < R; ++r) {
        if (r > 0) os << ", ";
        os << "a" << r << ", b" << r;
    }
    os << ";\n";

    if (is_toroidal && aligned32) {
        os << "    uint mw0 = uint(wrap_mod(w0_i, int(p.words_x)));\n"
           << "    uint mw1 = (mw0 + 1u == p.words_x) ? 0u : (mw0 + 1u);\n"
           << "    uint mw2 = (mw1 + 1u == p.words_x) ? 0u : (mw1 + 1u);\n";
        for (uint32_t r = 0; r < R; ++r) {
            os << "    { uint ry = uint(wrap_mod(tile_y0 - int(K) + int(lane * " << R << "u + " << r << "u), int(p.H)));\n"
               << "      device const uint* row = src + ry * p.stride_u32;\n"
               << "      uint s0 = row[mw0], s1 = row[mw1];\n"
               << "      if (sh == 0u) { a" << r << " = s0; b" << r << " = s1; }\n"
               << "      else { uint s2 = row[mw2]; a" << r << " = (s0 >> sh) | (s1 << rsh); b" << r << " = (s1 >> sh) | (s2 << rsh); } }\n";
        }
    } else {
        if (!is_toroidal) {
            os << "    uint xm0 = compute_x_mask(tile_bit0, int(p.W)), xm1 = compute_x_mask(tile_bit0 + 32, int(p.W));\n"
               << "    uint y_valid = 0u;\n";
        }
        for (uint32_t r = 0; r < R; ++r) {
            os << "    { int gy = tile_y0 - int(K) + int(lane * " << R << "u + " << r << "u);\n"
               << "      uint s0 = load_word_aligned(src, gy, w0_i, p);\n"
               << "      uint s1 = load_word_aligned(src, gy, w0_i + 1, p);\n"
               << "      if (sh == 0u) { a" << r << " = s0; b" << r << " = s1; }\n"
               << "      else { uint s2 = load_word_aligned(src, gy, w0_i + 2, p); a" << r << " = (s0 >> sh) | (s1 << rsh); b" << r << " = (s1 >> sh) | (s2 << rsh); }\n";
            if (!is_toroidal) {
                os << "      if (gy >= 0 && gy < int(p.H)) { y_valid |= (1u << " << r << "u); a" << r << " &= xm0; b" << r << " &= xm1; }\n"
                   << "      else { a" << r << " = 0u; b" << r << " = 0u; }\n";
            }
            os << "    }\n";
        }
    }
    os << "\n";

    auto emit_direct_writeback = [&](bool zero_only) {
        os << "    device uchar* db = reinterpret_cast<device uchar*>(dst);\n"
           << "    int base_bx = int(tile_wx * 4u) + int(sg * 7u) - " << OUT_B_OFF << ";\n"
           << "    int min_bx  = int(tile_wx * 4u);\n"
           << "    int max_bx  = min(int((tile_wx + OUT_WORDS) * 4u), int(p.words_x * 4u));\n";
        if (aligned32) {
            os << "    bool fast_b = (base_bx >= min_bx) && (base_bx + 7 <= max_bx);\n";
        } else {
            os << "    uint last_w_base = (p.words_x - 1u) * 4u;\n";
        }
        for (uint32_t r = 0; r < R; ++r) {
            os << "    { uint ly = lane * " << R << "u + " << r << "u;\n"
               << "      if (ly >= K && ly < BLOCK_ROWS - K) {\n"
               << "          int gy = tile_y0 + int(ly - K);\n"
               << "          if (gy >= p.row_start && gy < p.row_end) {\n"
               << "              uint wy = " << (is_toroidal ? "wrap_fast(gy, int(p.H))" : "uint(gy)") << ";\n"
               << "              device uchar* rowb = db + wy * p.stride_u32 * 4u;\n";
            if (zero_only) {
                if (aligned32) {
                    os << "              if (fast_b) {\n"
                       << "                  *reinterpret_cast<device packed_uchar4*>(rowb + base_bx) = packed_uchar4(0);\n"
                       << "                  *reinterpret_cast<device packed_uchar2*>(rowb + base_bx + 4) = packed_uchar2(0);\n"
                       << "                  rowb[base_bx+6] = 0;\n"
                       << "              } else {\n"
                       << "                  for (int i = 0; i < 7; ++i) { int bx = base_bx + i; if (bx >= min_bx && bx < max_bx) rowb[bx] = 0; }\n"
                       << "              }\n";
                } else {
                    os << "              for (int i = 0; i < 7; ++i) { int bx = base_bx + i; if (bx >= min_bx && bx < max_bx) rowb[bx] = 0; }\n";
                }
            } else {
                os << "              uint v0 = (a" << r << " >> 4) | (b" << r << " << 28);\n"
                   << "              uint v1 = (b" << r << " >> 4);\n";
                if (aligned32) {
                    os << "              if (fast_b) {\n"
                       << "                  *reinterpret_cast<device packed_uchar4*>(rowb + base_bx) = packed_uchar4(uchar(v0), uchar(v0>>8), uchar(v0>>16), uchar(v0>>24));\n"
                       << "                  *reinterpret_cast<device packed_uchar2*>(rowb + base_bx + 4) = packed_uchar2(uchar(v1), uchar(v1>>8));\n"
                       << "                  rowb[base_bx+6] = uchar(v1>>16);\n"
                       << "              } else {\n"
                       << "                  if (base_bx+0>=min_bx && base_bx+0<max_bx) rowb[base_bx+0]=uchar(v0);\n"
                       << "                  if (base_bx+1>=min_bx && base_bx+1<max_bx) rowb[base_bx+1]=uchar(v0>>8);\n"
                       << "                  if (base_bx+2>=min_bx && base_bx+2<max_bx) rowb[base_bx+2]=uchar(v0>>16);\n"
                       << "                  if (base_bx+3>=min_bx && base_bx+3<max_bx) rowb[base_bx+3]=uchar(v0>>24);\n"
                       << "                  if (base_bx+4>=min_bx && base_bx+4<max_bx) rowb[base_bx+4]=uchar(v1);\n"
                       << "                  if (base_bx+5>=min_bx && base_bx+5<max_bx) rowb[base_bx+5]=uchar(v1>>8);\n"
                       << "                  if (base_bx+6>=min_bx && base_bx+6<max_bx) rowb[base_bx+6]=uchar(v1>>16);\n"
                       << "              }\n";
                } else {
                    os << "              uchar bs[7] = { uchar(v0), uchar(v0>>8), uchar(v0>>16), uchar(v0>>24), uchar(v1), uchar(v1>>8), uchar(v1>>16) };\n"
                       << "              for (int i = 0; i < 7; ++i) {\n"
                       << "                  int bx = base_bx + i;\n"
                       << "                  if (bx >= min_bx && bx < max_bx) {\n"
                       << "                      uchar val = bs[i];\n"
                       << "                      if (uint(bx) >= last_w_base) val &= uchar((p.last_mask >> ((uint(bx) - last_w_base) * 8u)) & 0xFFu);\n"
                       << "                      rowb[bx] = val;\n"
                       << "                  }\n"
                       << "              }\n";
                }
            }
            os << "          }\n"
               << "      } }\n";
        }
    };

    if (can_sparse) {
        os << "    uint any_live = ";
        for (uint32_t r = 0; r < R; ++r) {
            if (r > 0) os << "|";
            os << "a" << r << "|b" << r;
        }
        os << ";\n"
           << "    uint sg_live = simd_or(any_live);\n"
           << "    if (lane == 0u) seam[0][sg] = sg_live;\n"
           << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
           << "    uint all_live = ";
        for (uint32_t s = 0; s < SGs; ++s) {
            if (s > 0) os << "|";
            os << "seam[0][" << s << "]";
        }
        os << ";\n"
           << "    if (all_live == 0u) {\n";
        emit_direct_writeback(true);
        os << "        return;\n"
           << "    }\n"
           << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n\n";
    }

    auto emit_zero_mask2 = [&](uint32_t r) {
        if (!is_toroidal) {
            os << "            { uint ym = 0u - ((y_valid >> " << r << "u) & 1u); a" << r << " &= (xm0 & ym); b" << r << " &= (xm1 & ym); }\n";
        }
    };

    // ROUNDS x 4 steps with ONLY (ROUNDS - 1) barriers and native 64-bit ulong shifts!
    os << "    for (uint rnd = 0u; rnd < ROUNDS; ++rnd) {\n"
       << "        for (uint step = 0u; step < 4u; ++step) {\n";

    if (is_csa) {
        auto emit_h64_decl = [&](const std::string& va, const std::string& vb, const char* pfx) {
            os << "            uint " << pfx << "lx0, " << pfx << "la0, " << pfx << "h00, " << pfx << "h10, "
               << pfx << "lx1, " << pfx << "la1, " << pfx << "h01, " << pfx << "h11;\n"
               << "            { ulong w = as_type<ulong>(uint2(" << va << ", " << vb << "));\n"
               << "              uint2 Lv = as_type<uint2>(w << 1), Rv = as_type<uint2>(w >> 1);\n"
               << "              " << pfx << "lx0 = Lv.x ^ Rv.x; " << pfx << "la0 = Lv.x & Rv.x; "
               << pfx << "h00 = " << pfx << "lx0 ^ " << va << "; " << pfx << "h10 = " << pfx << "la0 | (" << pfx << "lx0 & " << va << ");\n"
               << "              " << pfx << "lx1 = Lv.y ^ Rv.y; " << pfx << "la1 = Lv.y & Rv.y; "
               << pfx << "h01 = " << pfx << "lx1 ^ " << vb << "; " << pfx << "h11 = " << pfx << "la1 | (" << pfx << "lx1 & " << vb << "); }\n";
        };
        auto emit_h64_assign = [&](uint32_t r_next) {
            os << "            { ulong w = as_type<ulong>(uint2(a" << r_next << ", b" << r_next << "));\n"
               << "              uint2 Lv = as_type<uint2>(w << 1), Rv = as_type<uint2>(w >> 1);\n"
               << "              nlx0 = Lv.x ^ Rv.x; nla0 = Lv.x & Rv.x; nh00 = nlx0 ^ a" << r_next << "; nh10 = nla0 | (nlx0 & a" << r_next << ");\n"
               << "              nlx1 = Lv.y ^ Rv.y; nla1 = Lv.y & Rv.y; nh01 = nlx1 ^ b" << r_next << "; nh11 = nla1 | (nlx1 & b" << r_next << "); }\n";
        };
        auto emit_step_pair = [&](uint32_t r, const char* ph00, const char* ph10, const char* ph01, const char* ph11,
                                  const char* clx0, const char* cla0, const char* ch00, const char* ch10,
                                  const char* clx1, const char* cla1, const char* ch01, const char* ch11,
                                  const char* nh00, const char* nh10, const char* nh01, const char* nh11) {
            if (is_ot_csa) {
                os << "            a" << r << " = step_ot_csa(" << ph00 << ", " << ph10 << ", " << clx0 << ", " << cla0 << ", " << nh00 << ", " << nh10 << ", a" << r << ");\n"
                   << "            b" << r << " = step_ot_csa(" << ph01 << ", " << ph11 << ", " << clx1 << ", " << cla1 << ", " << nh01 << ", " << nh11 << ", b" << r << ");\n";
            } else {
                os << "            a" << r << " = step_tot_csa(" << ph00 << ", " << ph10 << ", " << ch00 << ", " << ch10 << ", " << nh00 << ", " << nh10 << ");\n"
                   << "            b" << r << " = step_tot_csa(" << ph01 << ", " << ph11 << ", " << ch01 << ", " << ch11 << ", " << nh01 << ", " << nh11 << ");\n";
            }
            emit_zero_mask2(r);
        };

        emit_h64_decl("a0", "b0", "c_");
        os << "            uint bh00 = simd_shuffle_down(c_h00, 1), bh10 = simd_shuffle_down(c_h10, 1);\n"
           << "            uint bh01 = simd_shuffle_down(c_h01, 1), bh11 = simd_shuffle_down(c_h11, 1);\n";
        emit_h64_decl("a" + std::to_string(R - 1), "b" + std::to_string(R - 1), "t_");
        os << "            uint ph00 = simd_shuffle_up(t_h00, 1), ph10 = simd_shuffle_up(t_h10, 1);\n"
           << "            uint ph01 = simd_shuffle_up(t_h01, 1), ph11 = simd_shuffle_up(t_h11, 1);\n"
           << "            uint nlx0, nla0, nh00, nh10, nlx1, nla1, nh01, nh11;\n";

        for (uint32_t r = 0; r < R - 2; ++r) {
            emit_h64_assign(r + 1);
            emit_step_pair(r, "ph00", "ph10", "ph01", "ph11",
                           "c_lx0", "c_la0", "c_h00", "c_h10",
                           "c_lx1", "c_la1", "c_h01", "c_h11",
                           "nh00", "nh10", "nh01", "nh11");
            os << "            ph00=c_h00; ph10=c_h10; c_lx0=nlx0; c_la0=nla0; c_h00=nh00; c_h10=nh10;\n"
               << "            ph01=c_h01; ph11=c_h11; c_lx1=nlx1; c_la1=nla1; c_h01=nh01; c_h11=nh11;\n";
        }
        emit_step_pair(R - 2, "ph00", "ph10", "ph01", "ph11",
                       "c_lx0", "c_la0", "c_h00", "c_h10",
                       "c_lx1", "c_la1", "c_h01", "c_h11",
                       "t_h00", "t_h10", "t_h01", "t_h11");
        emit_step_pair(R - 1, "c_h00", "c_h10", "c_h01", "c_h11",
                       "t_lx0", "t_la0", "t_h00", "t_h10",
                       "t_lx1", "t_la1", "t_h01", "t_h11",
                       "bh00", "bh10", "bh01", "bh11");
    } else {
        // Vn* (5-neighbor) with native 64-bit ulong shifts
        os << "            uint pa = simd_shuffle_up(a" << (R - 1) << ", 1), pb = simd_shuffle_up(b" << (R - 1) << ", 1);\n"
           << "            uint ba = simd_shuffle_down(a0, 1), bb = simd_shuffle_down(b0, 1);\n"
           << "            uint ca = a0, cb = b0, na, nb;\n";
        for (uint32_t r = 0; r < R; ++r) {
            if (r + 1 < R) os << "            na = a" << (r + 1) << "; nb = b" << (r + 1) << ";\n";
            else           os << "            na = ba; nb = bb;\n";
            os << "            { ulong w = as_type<ulong>(uint2(ca, cb));\n"
               << "              uint2 Lv = as_type<uint2>(w << 1), Rv = as_type<uint2>(w >> 1);\n"
               << "              a" << r << " = step_vn(pa, Lv.x, ca, Rv.x, na);\n"
               << "              b" << r << " = step_vn(pb, Lv.y, cb, Rv.y, nb); }\n";
            emit_zero_mask2(r);
            if (r + 1 < R) os << "            pa = ca; pb = cb; ca = na; cb = nb;\n";
        }
    }

    // 4-bit seam refresh ONLY once every 4 steps!
    os << "        }\n";
    if (ROUNDS > 1u) {
        os << "        if (rnd + 1u < ROUNDS) {\n"
           << "            uint buf = rnd & 1u;\n"
           << "            uint pL0 = ((a0>>4)&0xFu)       | (((a1>>4)&0xFu)<<4)  | (((a2>>4)&0xFu)<<8)  | (((a3>>4)&0xFu)<<12) |\n"
           << "                       (((a4>>4)&0xFu)<<16) | (((a5>>4)&0xFu)<<20) | (((a6>>4)&0xFu)<<24) | (((a7>>4)&0xFu)<<28);\n"
           << "            uint pR0 = ((b0>>24)&0xFu)       | (((b1>>24)&0xFu)<<4)  | (((b2>>24)&0xFu)<<8)  | (((b3>>24)&0xFu)<<12) |\n"
           << "                       (((b4>>24)&0xFu)<<16) | (((b5>>24)&0xFu)<<20) | (((b6>>24)&0xFu)<<24) | (((b7>>24)&0xFu)<<28);\n"
           << "            seam[buf][sg * 32u + lane] = pL0;\n"
           << "            seam[buf][" << seam_stride << "u + sg * 32u + lane] = pR0;\n";
        if (R == 12u) {
            os << "            uint pLR1 = ((a8>>4)&0xFu) | (((a9>>4)&0xFu)<<4) | (((a10>>4)&0xFu)<<8) | (((a11>>4)&0xFu)<<12) |\n"
               << "                        (((b8>>24)&0xFu)<<16) | (((b9>>24)&0xFu)<<20) | (((b10>>24)&0xFu)<<24) | (((b11>>24)&0xFu)<<28);\n"
               << "            seam[buf][" << (2u * seam_stride) << "u + sg * 32u + lane] = pLR1;\n";
        } else if (R == 16u) {
            os << "            uint pL1 = ((a8>>4)&0xFu)       | (((a9>>4)&0xFu)<<4)  | (((a10>>4)&0xFu)<<8)  | (((a11>>4)&0xFu)<<12) |\n"
               << "                       (((a12>>4)&0xFu)<<16) | (((a13>>4)&0xFu)<<20) | (((a14>>4)&0xFu)<<24) | (((a15>>4)&0xFu)<<28);\n"
               << "            uint pR1 = ((b8>>24)&0xFu)       | (((b9>>24)&0xFu)<<4)  | (((b10>>24)&0xFu)<<8)  | (((b11>>24)&0xFu)<<12) |\n"
               << "                       (((b12>>24)&0xFu)<<16) | (((b13>>24)&0xFu)<<20) | (((b14>>24)&0xFu)<<24) | (((b15>>24)&0xFu)<<28);\n"
               << "            seam[buf][" << (2u * seam_stride) << "u + sg * 32u + lane] = pL1;\n"
               << "            seam[buf][" << (3u * seam_stride) << "u + sg * 32u + lane] = pR1;\n";
        }
        os << "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
           << "            if (sg > 0u) {\n"
           << "                uint lw0 = seam[buf][" << seam_stride << "u + (sg - 1u) * 32u + lane];\n"
           << "                a0=(a0&~0xFu)|(lw0&0xFu);       a1=(a1&~0xFu)|((lw0>>4)&0xFu);  a2=(a2&~0xFu)|((lw0>>8)&0xFu);  a3=(a3&~0xFu)|((lw0>>12)&0xFu);\n"
           << "                a4=(a4&~0xFu)|((lw0>>16)&0xFu); a5=(a5&~0xFu)|((lw0>>20)&0xFu); a6=(a6&~0xFu)|((lw0>>24)&0xFu); a7=(a7&~0xFu)|((lw0>>28)&0xFu);\n";
        if (R == 12u) {
            os << "                uint lw1 = seam[buf][" << (2u * seam_stride) << "u + (sg - 1u) * 32u + lane] >> 16;\n"
               << "                a8=(a8&~0xFu)|(lw1&0xFu); a9=(a9&~0xFu)|((lw1>>4)&0xFu); a10=(a10&~0xFu)|((lw1>>8)&0xFu); a11=(a11&~0xFu)|((lw1>>12)&0xFu);\n";
        } else if (R == 16u) {
            os << "                uint lw1 = seam[buf][" << (3u * seam_stride) << "u + (sg - 1u) * 32u + lane];\n"
               << "                a8=(a8&~0xFu)|(lw1&0xFu);        a9=(a9&~0xFu)|((lw1>>4)&0xFu);   a10=(a10&~0xFu)|((lw1>>8)&0xFu);  a11=(a11&~0xFu)|((lw1>>12)&0xFu);\n"
               << "                a12=(a12&~0xFu)|((lw1>>16)&0xFu); a13=(a13&~0xFu)|((lw1>>20)&0xFu); a14=(a14&~0xFu)|((lw1>>24)&0xFu); a15=(a15&~0xFu)|((lw1>>28)&0xFu);\n";
        }
        os << "            }\n"
           << "            if (sg < " << (SGs - 1u) << "u) {\n"
           << "                uint rw0 = seam[buf][(sg + 1u) * 32u + lane];\n"
           << "                b0=(b0&0x0FFFFFFFu)|((rw0&0xFu)<<28);       b1=(b1&0x0FFFFFFFu)|(((rw0>>4)&0xFu)<<28);\n"
           << "                b2=(b2&0x0FFFFFFFu)|(((rw0>>8)&0xFu)<<28);  b3=(b3&0x0FFFFFFFu)|(((rw0>>12)&0xFu)<<28);\n"
           << "                b4=(b4&0x0FFFFFFFu)|(((rw0>>16)&0xFu)<<28); b5=(b5&0x0FFFFFFFu)|(((rw0>>20)&0xFu)<<28);\n"
           << "                b6=(b6&0x0FFFFFFFu)|(((rw0>>24)&0xFu)<<28); b7=(b7&0x0FFFFFFFu)|(((rw0>>28)&0xFu)<<28);\n";
        if (R == 12u) {
            os << "                uint rw1 = seam[buf][" << (2u * seam_stride) << "u + (sg + 1u) * 32u + lane];\n"
               << "                b8=(b8&0x0FFFFFFFu)|((rw1&0xFu)<<28);       b9=(b9&0x0FFFFFFFu)|(((rw1>>4)&0xFu)<<28);\n"
               << "                b10=(b10&0x0FFFFFFFu)|(((rw1>>8)&0xFu)<<28); b11=(b11&0x0FFFFFFFu)|(((rw1>>12)&0xFu)<<28);\n";
        } else if (R == 16u) {
            os << "                uint rw1 = seam[buf][" << (2u * seam_stride) << "u + (sg + 1u) * 32u + lane];\n"
               << "                b8=(b8&0x0FFFFFFFu)|((rw1&0xFu)<<28);        b9=(b9&0x0FFFFFFFu)|(((rw1>>4)&0xFu)<<28);\n"
               << "                b10=(b10&0x0FFFFFFFu)|(((rw1>>8)&0xFu)<<28);  b11=(b11&0x0FFFFFFFu)|(((rw1>>12)&0xFu)<<28);\n"
               << "                b12=(b12&0x0FFFFFFFu)|(((rw1>>16)&0xFu)<<28); b13=(b13&0x0FFFFFFFu)|(((rw1>>20)&0xFu)<<28);\n"
               << "                b14=(b14&0x0FFFFFFFu)|(((rw1>>24)&0xFu)<<28); b15=(b15&0x0FFFFFFFu)|(((rw1>>28)&0xFu)<<28);\n";
        }
        os << "            }\n"
           << "        }\n";
    }
    os << "    }\n\n";

    // Direct disjoint 7-byte writeback: ZERO TG transpose, ZERO writeback barrier!
    emit_direct_writeback(false);
    os << "}\n";

    return os.str();
}

bool can_use_tg_coarse(const SynthesizedCircuit& c, uint32_t k) {
    bool fast_kind = (c.input_kind == CircuitInputKind::OuterTotalisticCSA ||
                      c.input_kind == CircuitInputKind::TotalisticCSA ||
                      c.input_kind == CircuitInputKind::VnOuterCount ||
                      c.input_kind == CircuitInputKind::VnTotalCount ||
                      c.input_kind == CircuitInputKind::VnDirect5);
    return fast_kind && (k >= 4u && k <= 32u && (k & 3u) == 0u);
}

inline bool is_vn_circuit(const SynthesizedCircuit& c) {
    return c.input_kind == CircuitInputKind::VnOuterCount ||
           c.input_kind == CircuitInputKind::VnTotalCount ||
           c.input_kind == CircuitInputKind::VnDirect5;
}

KernelKind pick_best_tg_kind(const SynthesizedCircuit& c, uint32_t W, uint32_t H, uint32_t k) {
    if (!can_use_tg_coarse(c, k)) return KernelKind::TgWave;
    if (is_vn_circuit(c)) {
        if (W >= 256u && H >= 512u && k <= 24u) {
            return KernelKind::TgWaveCoarseVN;
        }
        return KernelKind::TgWaveCoarse;
    }
    // Moore CSA: 16SGxR12 (512 threads = 2 TGs/core = 100% HW thread fill, 27w exact @ K=20!)
    // empirically beats 8SG and 12SG on BOTH 8K (3,966 Gc/s) and 16K (4,190 Gc/s)!
    if (W >= 2048u && H >= 512u && k <= 24u) {
        return KernelKind::TgWaveCoarse16;
    }
    return KernelKind::TgWaveCoarse;
}

inline uint32_t pick_default_tg_k(const SynthesizedCircuit& c, uint32_t W, uint32_t H, uint64_t steps) {
    if (steps >= 20u && H >= 512u) {
        if (is_vn_circuit(c) && W >= 256u) {
            return 20u;
        }
        if ((c.input_kind == CircuitInputKind::OuterTotalisticCSA ||
             c.input_kind == CircuitInputKind::TotalisticCSA) &&
            W >= 2048u) {
            return 20u;
        }
    }
    return 16u;
}

CachedPipeline get_or_compile_pipeline(const Rule& rule, KernelKind kind,
                                       BoundaryMode boundary, uint32_t k,
                                       bool sparse_skip, bool aligned32) {
    auto& ctx = get_metal_ctx();
    if (!ctx.device) {
        throw std::runtime_error("Metal GPU device not available");
    }

    const SynthesizedCircuit& circuit = get_cached_circuit(rule);
    if (is_coarse_kind(kind) && !can_use_tg_coarse(circuit, k)) {
        kind = KernelKind::TgWave;
    }

    bool effective_sparse = sparse_skip && (kind != KernelKind::SingleStep) && (rule.eval_binary(0) == 0);
    uint8_t flags = (effective_sparse ? 1u : 0u) | (aligned32 ? 2u : 0u);
    PipelineKey key{
        rule.hash64(),
        static_cast<uint8_t>(kind),
        static_cast<uint8_t>(boundary),
        static_cast<uint8_t>(kind == KernelKind::SingleStep ? 1u : k),
        flags
    };

    {
        std::lock_guard<std::mutex> lk(ctx.cache_mutex);
        auto it = ctx.pipelines.find(key);
        if (it != ctx.pipelines.end()) {
            return it->second;
        }
    }

    bool is_toroidal = (boundary == BoundaryMode::Toroidal);
    std::string msl_src;
    const char* fn_name = nullptr;
    uint32_t pin_tg = 256u;

    switch (kind) {
        case KernelKind::SingleStep:
            msl_src = generate_single_step_msl(rule, circuit, is_toroidal, aligned32);
            fn_name = "ca_single_step";
            pin_tg  = is_fast_heavy_single(circuit, aligned32) ? 64u : 256u;
            break;
        case KernelKind::RegWave:
            msl_src = generate_reg_wave_msl(rule, circuit, is_toroidal, k, effective_sparse, aligned32);
            fn_name = "ca_reg_wave";
            pin_tg  = 128u;
            break;
        case KernelKind::TgWave:
            msl_src = generate_tg_wave_msl(rule, circuit, is_toroidal, k, effective_sparse, aligned32);
            fn_name = "ca_tg_wave";
            pin_tg  = 256u;
            break;
        case KernelKind::TgWaveCoarse:
        case KernelKind::TgWaveCoarse12:
        case KernelKind::TgWaveCoarse16:
        case KernelKind::TgWaveCoarseVN:
            msl_src = generate_tg_wave_coarse_msl(rule, circuit, kind, is_toroidal, k, effective_sparse, aligned32);
            fn_name = "ca_tg_wave_coarse";
            pin_tg  = coarse_geom(kind, k).sgs * 32u;
            break;
    }

    CachedPipeline cp;
    cp.op_count = circuit.op_count;
    cp.synth_strategy = circuit.strategy_name;
    cp.input_kind = circuit.input_kind;

    @autoreleasepool {
        NSError* err = nil;
        NSString* srcStr = [NSString stringWithUTF8String:msl_src.c_str()];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        opts.mathMode = MTLMathModeFast;
#else
        opts.fastMathEnabled = YES;
#endif
        id<MTLLibrary> lib = [ctx.device newLibraryWithSource:srcStr options:opts error:&err];
        CA_RELEASE(opts);
        if (!lib) {
            std::string msg = "Metal shader compilation failed: ";
            if (err) msg += [[err localizedDescription] UTF8String];
            msg += "\n--- MSL ---\n" + msl_src;
            throw std::runtime_error(msg);
        }

        NSString* fnStr = [NSString stringWithUTF8String:fn_name];
        id<MTLFunction> fn = [lib newFunctionWithName:fnStr];
        CA_RELEASE(lib);
        if (!fn) {
            throw std::runtime_error(std::string("Metal function not found: ") + fn_name);
        }

        MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = fn;
        desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        desc.maxTotalThreadsPerThreadgroup = pin_tg;
        id<MTLComputePipelineState> pso = [ctx.device newComputePipelineStateWithDescriptor:desc
                                                                                    options:MTLPipelineOptionNone
                                                                                 reflection:nil
                                                                                      error:&err];
        CA_RELEASE(desc);
        CA_RELEASE(fn);
        if (!pso) {
            std::string msg = "Metal pipeline creation failed: ";
            if (err) msg += [[err localizedDescription] UTF8String];
            throw std::runtime_error(msg);
        }
        cp.pso = pso;
    }

    {
        std::lock_guard<std::mutex> lk(ctx.cache_mutex);
        auto [it, inserted] = ctx.pipelines.emplace(key, cp);
        if (!inserted) {
            CA_RELEASE(cp.pso);
            return it->second;
        }
        return it->second;
    }
}

void encode_dispatch(id<MTLComputeCommandEncoder> enc,
                     const CachedPipeline& pipe,
                     KernelKind kind, uint32_t k,
                     id<MTLBuffer> src_buf, id<MTLBuffer> dst_buf,
                     const GridParams& params) {
    if (params.row_end <= params.row_start || params.words_x == 0u) return;
    uint32_t strip_h = static_cast<uint32_t>(params.row_end - params.row_start);

    [enc setComputePipelineState:pipe.pso];
    [enc setBuffer:src_buf offset:0 atIndex:0];
    [enc setBuffer:dst_buf offset:0 atIndex:1];
    [enc setBytes:&params length:sizeof(params) atIndex:2];

    if (kind == KernelKind::SingleStep) {
        bool fast_heavy = (pipe.input_kind == CircuitInputKind::MooreDirect9 &&
                           pipe.op_count > 32u && params.aligned32 != 0u);
        if (fast_heavy) {
            uint32_t y_blocks = (strip_h + 15u) / 16u;
            MTLSize tg = MTLSizeMake(32, 2, 1);
            MTLSize ng = MTLSizeMake((params.words_x + 31u) / 32u, (y_blocks + 1u) / 2u, 1);
            [enc dispatchThreadgroups:ng threadsPerThreadgroup:tg];
        } else {
            uint32_t y_blocks = (strip_h + 3u) / 4u;
            MTLSize tg = MTLSizeMake(16, 16, 1);
            MTLSize ng = MTLSizeMake((params.words_x + 15u) / 16u, (y_blocks + 15u) / 16u, 1);
            [enc dispatchThreadgroups:ng threadsPerThreadgroup:tg];
        }
    } else if (kind == KernelKind::RegWave) {
        uint32_t out_rows = 128u - 2u * k;
        uint32_t tgs_x    = (params.words_x + 7u) / 8u;
        uint32_t tgs_y    = (strip_h + out_rows - 1u) / out_rows;
        [enc dispatchThreadgroups:MTLSizeMake(tgs_x, tgs_y, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (is_coarse_kind(kind)) {
        CoarseGeom g = coarse_geom(kind, k);
        uint32_t tgs_x = (params.words_x + g.out_words - 1u) / g.out_words;
        uint32_t tgs_y = (strip_h + g.out_rows - 1u) / g.out_rows;
        [enc dispatchThreadgroups:MTLSizeMake(tgs_x, tgs_y, 1) threadsPerThreadgroup:MTLSizeMake(g.sgs * 32u, 1, 1)];
    } else {
        uint32_t out_words = (k <= 16u) ? 15u : 14u;
        uint32_t out_rows  = 256u - 2u * k;
        uint32_t tgs_x     = (params.words_x + out_words - 1u) / out_words;
        uint32_t tgs_y     = (strip_h + out_rows - 1u) / out_rows;
        [enc dispatchThreadgroups:MTLSizeMake(tgs_x, tgs_y, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

GridParams make_params_signed(const BitGrid& grid, int32_t row_start, int32_t row_end) {
    uint32_t W = grid.width();
    uint32_t H = grid.height();
    uint32_t rem = W & 31u;
    GridParams p{};
    p.W = W;
    p.H = H;
    p.words_x = (W + 31u) / 32u;
    p.stride_u32 = grid.stride_u32();
    p.last_mask = (rem == 0u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
    p.row_start = row_start;
    p.row_end = row_end;
    p.aligned32 = (rem == 0u) ? 1u : 0u;
    return p;
}

GridParams make_params(const BitGrid& grid, uint32_t row_start, uint32_t row_end) {
    return make_params_signed(grid, static_cast<int32_t>(row_start),
                              static_cast<int32_t>(std::min(row_end, grid.height())));
}

const char* kernel_kind_name(KernelKind kind) {
    switch (kind) {
        case KernelKind::TgWaveCoarse16: return "TgWaveM4-16SG-R12";
        case KernelKind::TgWaveCoarse12: return "TgWaveM4-12SG-R12";
        case KernelKind::TgWaveCoarseVN: return "TgWaveM4-VN16";
        case KernelKind::TgWaveCoarse:   return "TgWaveM4";
        case KernelKind::TgWave:         return "TgWave";
        case KernelKind::RegWave:        return "RegWave";
        default:                         return "SingleStep";
    }
}

struct AsyncMetalHandle {
    id<MTLCommandBuffer> cmd = nil;
    id<MTLBuffer> src_buf = nil;
    id<MTLBuffer> dst_buf = nil;
    bool owns_buffers = true;
    bool dst_is_nocopy = true;
    BitGrid* dst_grid = nullptr;
    int32_t row_start = 0;
    int32_t row_end = 0;
    bool holds_async_pool = false;
};

struct HybridMetalSession {
    id<MTLBuffer> buf_a = nil;
    id<MTLBuffer> buf_b = nil;
    bool a_nocopy = false;
    bool b_nocopy = false;
    size_t alloc_bytes = 0;
};

} // namespace

bool metal_is_available() {
    return get_metal_ctx().device != nil && get_metal_ctx().queue != nil;
}

std::string metal_device_info() {
    @autoreleasepool {
        auto& ctx = get_metal_ctx();
        if (!ctx.device) return "Metal GPU: unavailable";
        std::ostringstream os;
        os << [[ctx.device name] UTF8String]
           << " (unified=" << ([ctx.device hasUnifiedMemory] ? "yes" : "no")
           << ", maxTGMem=" << ([ctx.device maxThreadgroupMemoryLength] / 1024) << "KB"
           << ", maxWorkingSet=" << ([ctx.device recommendedMaxWorkingSetSize] / (1024ULL * 1024ULL * 1024ULL)) << "GB)";
        return os.str();
    }
}

RunStats metal_run(const Rule& rule, BitGrid& grid, uint64_t steps,
                   Backend strategy, BoundaryMode boundary, int temporal_k,
                   bool enable_sparse_skip) {
    RunStats stats{};
    stats.backend_used = strategy;
    stats.steps = steps;
    stats.width = grid.width();
    stats.height = grid.height();

    if (steps == 0 || grid.width() == 0 || grid.height() == 0) {
        stats.kernel_detail = "noop";
        return stats;
    }

    auto& ctx = get_metal_ctx();
    if (!ctx.device || !ctx.queue) {
        throw std::runtime_error("Metal GPU not available");
    }

    const uint32_t W = grid.width();
    const uint32_t H = grid.height();
    const SynthesizedCircuit& circuit = get_cached_circuit(rule);
    const bool heavy_general = (circuit.input_kind == CircuitInputKind::MooreDirect9 && circuit.op_count > 32u);

    KernelKind kind = KernelKind::SingleStep;
    uint32_t K = 1;

    if (strategy == Backend::MetalSingleStep || W < 32u || H < 16u || steps <= 1) {
        kind = KernelKind::SingleStep;
        K = 1;
        stats.backend_used = Backend::MetalSingleStep;
    } else if (strategy == Backend::MetalRegWave) {
        if (W < 32u || H < 32u) {
            kind = KernelKind::SingleStep;
            K = 1;
        } else {
            kind = KernelKind::RegWave;
            uint32_t want_k = (temporal_k > 0) ? uint32_t(std::clamp(temporal_k, 1, 16)) : 16u;
            K = uint32_t(std::min<uint64_t>(steps, want_k));
            if (K <= 1) { kind = KernelKind::SingleStep; K = 1; }
        }
        stats.backend_used = Backend::MetalRegWave;
    } else if (strategy == Backend::MetalTgWave) {
        if (W < 32u || H < 32u) {
            kind = KernelKind::SingleStep;
            K = 1;
        } else {
            uint32_t default_k = heavy_general ? 8u : pick_default_tg_k(circuit, W, H, steps);
            uint32_t want_k = (temporal_k > 0) ? uint32_t(std::clamp(temporal_k, 1, 32)) : default_k;
            K = uint32_t(std::min<uint64_t>(steps, want_k));
            if (K <= 1) {
                kind = KernelKind::SingleStep;
                K = 1;
            } else {
                kind = pick_best_tg_kind(circuit, W, H, K);
            }
        }
        stats.backend_used = Backend::MetalTgWave;
    } else {
        // MetalAuto: select empirically fastest GPU strategy!
        if (W < 64u || H < 32u || steps <= 2 || heavy_general) {
            // For heavy 512-bit MooreGeneral rules (>32 ops), 16-row direct-load 32x2 pinned SingleStep
            // hits 810+ Gc/s at 100% halo efficiency!
            kind = KernelKind::SingleStep;
            K = 1;
            stats.backend_used = Backend::MetalSingleStep;
        } else if (W >= 256u && H >= 128u && steps >= 8) {
            uint32_t default_k = pick_default_tg_k(circuit, W, H, steps);
            uint32_t want_k = (temporal_k > 0) ? uint32_t(std::clamp(temporal_k, 1, 32)) : default_k;
            K = uint32_t(std::min<uint64_t>(steps, want_k));
            kind = pick_best_tg_kind(circuit, W, H, K);
            stats.backend_used = Backend::MetalTgWave;
        } else {
            kind = KernelKind::RegWave;
            uint32_t want_k = (temporal_k > 0) ? uint32_t(std::clamp(temporal_k, 1, 16)) : 16u;
            K = uint32_t(std::min<uint64_t>(steps, want_k));
            stats.backend_used = Backend::MetalRegWave;
        }
    }

    const bool aligned32 = ((W & 31u) == 0u);
    CachedPipeline main_pipe = get_or_compile_pipeline(rule, kind, boundary, K, enable_sparse_skip, aligned32);

    uint64_t main_iters = steps / K;
    uint64_t rem = steps % K;

    uint32_t rem_k = 0;
    KernelKind rem_kind = kind;
    CachedPipeline rem_wave_pipe{};
    CachedPipeline single_pipe{};
    if (rem > 0) {
        if (is_coarse_kind(kind) && rem >= 4 && can_use_tg_coarse(circuit, uint32_t(rem & ~3ULL))) {
            rem_k = uint32_t(rem & ~3ULL);
            rem_kind = pick_best_tg_kind(circuit, W, H, rem_k);
            rem_wave_pipe = get_or_compile_pipeline(rule, rem_kind, boundary, rem_k, enable_sparse_skip, aligned32);
        } else if (rem >= 8 && kind != KernelKind::SingleStep && K > 8) {
            rem_k = 8;
            rem_kind = (is_coarse_kind(kind) && !can_use_tg_coarse(circuit, rem_k)) ? KernelKind::TgWave : kind;
            rem_wave_pipe = get_or_compile_pipeline(rule, rem_kind, boundary, rem_k, enable_sparse_skip, aligned32);
        }
        uint64_t rem_single = rem - rem_k;
        if (rem_single > 0) {
            single_pipe = get_or_compile_pipeline(rule, KernelKind::SingleStep, boundary, 1, false, aligned32);
        }
    }

    uint64_t total_dispatches = main_iters + (rem_k > 0 ? 1 : 0) + (rem - rem_k);
    GridParams params = make_params(grid, 0, H);

    auto t0 = std::chrono::steady_clock::now();

    @autoreleasepool {
        bool grid_nocopy = false;
        id<MTLBuffer> host_buf = wrap_or_copy_buffer(ctx.device, grid.data(), grid.alloc_bytes(), grid_nocopy);

        bool use_private = (total_dispatches >= 4);
        size_t active_bytes = size_t(H) * size_t(grid.stride_u64()) * sizeof(uint64_t);
        if (active_bytes == 0) active_bytes = grid.alloc_bytes();

        std::lock_guard<std::mutex> pool_lk(ctx.pool_mutex);

        id<MTLBuffer> buf_a = nil;
        id<MTLBuffer> buf_b = nil;

        if (use_private) {
            ctx.ensure_private_buffers(grid.alloc_bytes());
            buf_a = ctx.priv_a;
            buf_b = ctx.priv_b;
        } else {
            ctx.ensure_shared_tmp(grid.alloc_bytes());
            buf_a = host_buf;
            buf_b = ctx.shared_tmp;
        }

        id<MTLBuffer> cur_buf = buf_a;
        id<MTLBuffer> nxt_buf = buf_b;

        const uint64_t BATCH_SIZE = 128;
        uint64_t done_dispatches = 0;

        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = nil;

        auto ensure_encoder = [&]() {
            if (!cmd) cmd = [ctx.queue commandBuffer];
            if (!enc) enc = [cmd computeCommandEncoder];
        };
        auto flush_batch = [&](bool wait) {
            if (enc) { [enc endEncoding]; enc = nil; }
            if (cmd) {
                [cmd commit];
                if (wait) [cmd waitUntilCompleted];
                cmd = nil;
            }
        };

        // Zero-blit Private streaming on a serial MTLComputeCommandEncoder (Metal guarantees
        // exact per-buffer hazard visibility between dispatches without redundant global L2 barriers!):
        // dispatch 0 reads directly from zero-copy host_buf into priv_a, intermediate dispatches
        // ping-pong strictly in Private memory, and the final dispatch writes directly into host_buf.
        auto run_one = [&](const CachedPipeline& pipe, KernelKind kk, uint32_t kv) {
            ensure_encoder();
            bool is_first = (done_dispatches == 0);
            bool is_last  = (done_dispatches + 1 == total_dispatches);
            id<MTLBuffer> in_b  = (use_private && is_first) ? host_buf : cur_buf;
            id<MTLBuffer> out_b = (use_private && is_last)  ? host_buf : nxt_buf;
            encode_dispatch(enc, pipe, kk, kv, in_b, out_b, params);
            if (use_private && is_first) {
                cur_buf = buf_b;
                nxt_buf = buf_a;
            } else {
                std::swap(cur_buf, nxt_buf);
            }
            done_dispatches++;
            if ((done_dispatches % BATCH_SIZE) == 0 && done_dispatches < total_dispatches) {
                flush_batch(false);
            }
        };

        for (uint64_t i = 0; i < main_iters; ++i) {
            run_one(main_pipe, kind, K);
        }
        if (rem_k > 0) {
            run_one(rem_wave_pipe, rem_kind, rem_k);
        }
        uint64_t rem_single = rem - rem_k;
        for (uint64_t i = 0; i < rem_single; ++i) {
            run_one(single_pipe, KernelKind::SingleStep, 1);
        }

        flush_batch(true);
        if (use_private) {
            if (!grid_nocopy) {
                std::memcpy(grid.data(), [host_buf contents], active_bytes);
            }
        } else {
            if (cur_buf != host_buf) {
                std::memcpy(grid.data(), [cur_buf contents], active_bytes);
            } else if (!grid_nocopy) {
                std::memcpy(grid.data(), [host_buf contents], active_bytes);
            }
        }

        CA_RELEASE(host_buf);
    }

    auto t1 = std::chrono::steady_clock::now();
    stats.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    double total_cell_steps = double(W) * double(H) * double(steps);
    stats.gcells_per_sec = (stats.elapsed_sec > 0.0) ? (total_cell_steps / (stats.elapsed_sec * 1e9)) : 0.0;

    std::ostringstream det;
    det << kernel_kind_name(kind)
        << "(K=" << K
        << ",ops=" << main_pipe.op_count
        << "," << main_pipe.synth_strategy
        << (enable_sparse_skip && rule.eval_binary(0) == 0 ? ",sparse" : "")
        << ")";
    stats.kernel_detail = det.str();

    return stats;
}

// ============================================================================
// Hybrid Session & Async Strip Execution (Zero Per-Chunk VM Pinning,
// Single Contiguous Toroidal Strip Dispatch, Exact HW GPU Timestamps!)
// ============================================================================
void* metal_hybrid_session_begin(const BitGrid& a, const BitGrid& b) {
    auto& ctx = get_metal_ctx();
    if (!ctx.device) return nullptr;
    auto* s = new HybridMetalSession();
    s->alloc_bytes = a.alloc_bytes();
    @autoreleasepool {
        s->buf_a = wrap_or_copy_buffer(ctx.device, const_cast<uint64_t*>(a.data()), a.alloc_bytes(), s->a_nocopy);
        s->buf_b = wrap_or_copy_buffer(ctx.device, const_cast<uint64_t*>(b.data()), b.alloc_bytes(), s->b_nocopy);
    }
    return s;
}

void metal_hybrid_session_end(void* sess_ptr) {
    if (!sess_ptr) return;
    auto* s = static_cast<HybridMetalSession*>(sess_ptr);
    @autoreleasepool {
        if (s->buf_a) CA_RELEASE(s->buf_a);
        if (s->buf_b) CA_RELEASE(s->buf_b);
    }
    delete s;
}

void metal_warmup_strip_k(const Rule& rule, const BitGrid& src, uint32_t k, BoundaryMode boundary) {
    if (k == 0 || src.width() == 0 || src.height() == 0) return;
    const uint32_t W = src.width();
    const uint32_t H = src.height();
    const bool aligned32 = ((W & 31u) == 0u);
    const SynthesizedCircuit& circuit = get_cached_circuit(rule);
    const bool heavy_general = (circuit.input_kind == CircuitInputKind::MooreDirect9 && circuit.op_count > 32u);

    const uint32_t max_single_k = (!heavy_general && H >= 512u &&
                                   (is_vn_circuit(circuit) ? (W >= 256u) : (W >= 2048u))) ? 20u : 16u;
    bool single_dispatch = (k == 1u) || (!heavy_general && W >= 32u && H >= 32u && k <= max_single_k &&
                                         (k <= 16u || can_use_tg_coarse(circuit, k)));
    if (single_dispatch) {
        KernelKind kind = KernelKind::SingleStep;
        if (k > 1u) {
            if (W >= 256u && H >= 128u) kind = pick_best_tg_kind(circuit, W, H, k);
            else kind = KernelKind::RegWave;
        }
        (void)get_or_compile_pipeline(rule, kind, boundary, k, false, aligned32);
    } else {
        KernelKind step_kind = KernelKind::SingleStep;
        uint32_t step_k = 1u;
        if (!heavy_general && W >= 256u && H >= 128u) {
            uint32_t pref_k = pick_default_tg_k(circuit, W, H, k);
            if (k >= pref_k) {
                step_k = pref_k;
                step_kind = pick_best_tg_kind(circuit, W, H, step_k);
            } else if (k >= 16u) {
                step_k = 16u;
                step_kind = pick_best_tg_kind(circuit, W, H, step_k);
            } else if (k >= 8u) {
                step_k = 8u;
                step_kind = pick_best_tg_kind(circuit, W, H, step_k);
            }
        } else if (!heavy_general && W >= 64u && H >= 32u && k >= 8u) {
            step_k = 8u;
            step_kind = KernelKind::RegWave;
        }
        (void)get_or_compile_pipeline(rule, step_kind, boundary, step_k, false, aligned32);
        uint32_t rem = k % step_k;
        if (rem >= 4u && is_coarse_kind(step_kind) && can_use_tg_coarse(circuit, rem & ~3u)) {
            uint32_t rk = rem & ~3u;
            (void)get_or_compile_pipeline(rule, pick_best_tg_kind(circuit, W, H, rk), boundary, rk, false, aligned32);
            rem -= rk;
        }
        if (rem > 0u) {
            (void)get_or_compile_pipeline(rule, KernelKind::SingleStep, boundary, 1u, false, aligned32);
        }
    }
}

namespace {
void* launch_strip_impl(HybridMetalSession* sess, bool swap_ab,
                        const Rule& rule, const BitGrid& src, BitGrid& dst,
                        int32_t row_start, int32_t row_end, uint32_t k,
                        BoundaryMode boundary) {
    auto& ctx = get_metal_ctx();
    if (!ctx.device || !ctx.queue) {
        throw std::runtime_error("Metal GPU not available");
    }

    const uint32_t W = src.width();
    const uint32_t H = src.height();
    const bool toroidal = (boundary == BoundaryMode::Toroidal);
    if (!toroidal) {
        row_start = std::max<int32_t>(0, row_start);
        row_end   = std::min<int32_t>(row_end, static_cast<int32_t>(H));
    }

    auto* h = new AsyncMetalHandle();
    h->dst_grid = &dst;
    h->row_start = row_start;
    h->row_end = row_end;

    if (k == 0 || row_start >= row_end || W == 0 || H == 0) {
        return h;
    }

    const bool aligned32 = ((W & 31u) == 0u);
    const SynthesizedCircuit& circuit = get_cached_circuit(rule);
    const bool heavy_general = (circuit.input_kind == CircuitInputKind::MooreDirect9 && circuit.op_count > 32u);

    const uint32_t max_single_k = (!heavy_general && H >= 512u &&
                                   (is_vn_circuit(circuit) ? (W >= 256u) : (W >= 2048u))) ? 20u : 16u;
    bool single_dispatch = (k == 1u) || (!heavy_general && W >= 32u && H >= 32u && k <= max_single_k &&
                                         (k <= 16u || can_use_tg_coarse(circuit, k)));

    @autoreleasepool {
        if (sess && sess->a_nocopy && sess->b_nocopy) {
            h->src_buf = swap_ab ? sess->buf_b : sess->buf_a;
            h->dst_buf = swap_ab ? sess->buf_a : sess->buf_b;
            h->dst_is_nocopy = true;
            h->owns_buffers = false;
        } else {
            bool src_nocopy = false;
            h->src_buf = wrap_or_copy_buffer(ctx.device, const_cast<uint64_t*>(src.data()), src.alloc_bytes(), src_nocopy);
            h->dst_buf = wrap_or_copy_buffer(ctx.device, dst.data(), dst.alloc_bytes(), h->dst_is_nocopy);
            h->owns_buffers = true;
        }

        if (single_dispatch) {
            KernelKind kind = KernelKind::SingleStep;
            if (k > 1u) {
                if (W >= 256u && H >= 128u) kind = pick_best_tg_kind(circuit, W, H, k);
                else kind = KernelKind::RegWave;
            }
            CachedPipeline pipe = get_or_compile_pipeline(rule, kind, boundary, k, false, aligned32);
            GridParams params = make_params_signed(src, row_start, row_end);
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            encode_dispatch(enc, pipe, kind, k, h->src_buf, h->dst_buf, params);
            [enc endEncoding];
            [cmd commit];
            h->cmd = CA_RETAIN(cmd);
        } else {
            ctx.async_pool_mutex.lock();
            h->holds_async_pool = true;

            ctx.ensure_async_private_buffers(src.alloc_bytes());

            KernelKind step_kind = KernelKind::SingleStep;
            uint32_t step_k = 1u;
            if (!heavy_general && W >= 256u && H >= 128u) {
                uint32_t pref_k = pick_default_tg_k(circuit, W, H, k);
                if (k >= pref_k) {
                    step_k = pref_k;
                    step_kind = pick_best_tg_kind(circuit, W, H, step_k);
                } else if (k >= 16u) {
                    step_k = 16u;
                    step_kind = pick_best_tg_kind(circuit, W, H, step_k);
                } else if (k >= 8u) {
                    step_k = 8u;
                    step_kind = pick_best_tg_kind(circuit, W, H, step_k);
                }
            } else if (!heavy_general && W >= 64u && H >= 32u && k >= 8u) {
                step_k = 8u;
                step_kind = KernelKind::RegWave;
            }

            CachedPipeline main_p = get_or_compile_pipeline(rule, step_kind, boundary, step_k, false, aligned32);
            uint32_t rem = k % step_k;
            uint32_t rem_k = 0u;
            KernelKind rem_kind = step_kind;
            CachedPipeline rem_p{};
            if (rem >= 4u && is_coarse_kind(step_kind) && can_use_tg_coarse(circuit, rem & ~3u)) {
                rem_k = rem & ~3u;
                rem_kind = pick_best_tg_kind(circuit, W, H, rem_k);
                rem_p = get_or_compile_pipeline(rule, rem_kind, boundary, rem_k, false, aligned32);
            }
            CachedPipeline single_p{};
            if (rem > rem_k) {
                single_p = get_or_compile_pipeline(rule, KernelKind::SingleStep, boundary, 1u, false, aligned32);
            }

            struct StepPlan { KernelKind kind; uint32_t kv; const CachedPipeline* pipe; };
            std::vector<StepPlan> plan;
            uint32_t left = k;
            while (left >= step_k) { plan.push_back({step_kind, step_k, &main_p}); left -= step_k; }
            if (rem_k > 0u)        { plan.push_back({rem_kind, rem_k, &rem_p});    left -= rem_k;  }
            while (left > 0u)      { plan.push_back({KernelKind::SingleStep, 1u, &single_p}); left -= 1u; }

            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            id<MTLBuffer> cur = h->src_buf;
            id<MTLBuffer> nxt = ctx.async_priv_a;

            uint32_t rem_after = k;

            for (size_t idx = 0; idx < plan.size(); ++idx) {
                KernelKind kk = plan[idx].kind;
                uint32_t kv   = plan[idx].kv;
                rem_after -= kv;
                bool is_last = (idx + 1 == plan.size());
                const CachedPipeline& pipe = *plan[idx].pipe;
                id<MTLBuffer> out_buf = is_last ? h->dst_buf : nxt;

                if (is_last) {
                    GridParams gp = make_params_signed(src, row_start, row_end);
                    encode_dispatch(enc, pipe, kk, kv, cur, out_buf, gp);
                } else {
                    int64_t lo = int64_t(row_start) - int64_t(rem_after);
                    int64_t hi = int64_t(row_end) + int64_t(rem_after);

                    if (!toroidal) {
                        uint32_t r0 = uint32_t(std::max<int64_t>(0, lo));
                        uint32_t r1 = uint32_t(std::min<int64_t>(H, hi));
                        encode_dispatch(enc, pipe, kk, kv, cur, out_buf, make_params(src, r0, r1));
                    } else {
                        if (hi - lo >= int64_t(H)) {
                            encode_dispatch(enc, pipe, kk, kv, cur, out_buf, make_params(src, 0u, H));
                        } else {
                            // Normalize [lo, hi) so lo in (-H, H) and hi in (0, 2*H) -> wrap_fast exact!
                            while (lo >= int64_t(H)) { lo -= int64_t(H); hi -= int64_t(H); }
                            while (hi <= 0)          { lo += int64_t(H); hi += int64_t(H); }
                            encode_dispatch(enc, pipe, kk, kv, cur, out_buf,
                                            make_params_signed(src, static_cast<int32_t>(lo), static_cast<int32_t>(hi)));
                        }
                    }
                    if (idx == 0) {
                        cur = ctx.async_priv_a;
                        nxt = ctx.async_priv_b;
                    } else {
                        std::swap(cur, nxt);
                    }
                }
            }

            [enc endEncoding];
            [cmd commit];
            h->cmd = CA_RETAIN(cmd);
        }
    }

    return h;
}
} // namespace

void* metal_launch_strip_k_session(void* sess_ptr, bool swap_ab,
                                   const Rule& rule, const BitGrid& src, BitGrid& dst,
                                   int32_t row_start, int32_t row_end, uint32_t k,
                                   BoundaryMode boundary) {
    return launch_strip_impl(static_cast<HybridMetalSession*>(sess_ptr), swap_ab,
                             rule, src, dst, row_start, row_end, k, boundary);
}

void* metal_launch_strip_k_async(const Rule& rule, const BitGrid& src, BitGrid& dst,
                                 uint32_t row_start, uint32_t row_end, uint32_t k,
                                 BoundaryMode boundary) {
    return launch_strip_impl(nullptr, false, rule, src, dst,
                             static_cast<int32_t>(row_start), static_cast<int32_t>(row_end), k, boundary);
}

double metal_wait_async_timed(void* handle) {
    if (!handle) return 0.0;
    auto* h = static_cast<AsyncMetalHandle*>(handle);
    double gpu_sec = 0.0;
    @autoreleasepool {
        if (h->cmd) {
            [h->cmd waitUntilCompleted];
            double s = [h->cmd GPUStartTime];
            double e = [h->cmd GPUEndTime];
            if (e > s) gpu_sec = e - s;
            CA_RELEASE(h->cmd);
        }
        if (!h->dst_is_nocopy && h->dst_buf && h->dst_grid && h->row_start < h->row_end) {
            size_t row_bytes = size_t(h->dst_grid->stride_u64()) * sizeof(uint64_t);
            const int32_t H = static_cast<int32_t>(h->dst_grid->height());
            const uint8_t* src_p = reinterpret_cast<const uint8_t*>([h->dst_buf contents]);
            uint8_t* dst_p = reinterpret_cast<uint8_t*>(h->dst_grid->data());
            for (int32_t gy = h->row_start; gy < h->row_end; ++gy) {
                int32_t wy = gy % H;
                if (wy < 0) wy += H;
                size_t off = size_t(wy) * row_bytes;
                std::memcpy(dst_p + off, src_p + off, row_bytes);
            }
        }
        if (h->owns_buffers) {
            if (h->src_buf) CA_RELEASE(h->src_buf);
            if (h->dst_buf) CA_RELEASE(h->dst_buf);
        }
    }
    if (h->holds_async_pool) {
        get_metal_ctx().async_pool_mutex.unlock();
    }
    delete h;
    return gpu_sec;
}

void metal_wait_async(void* handle) {
    (void)metal_wait_async_timed(handle);
}

void* metal_shared_device() {
    auto& ctx = get_metal_ctx();
    return (__bridge void*)ctx.device;
}

MetalLiveStepInfo metal_encode_live_binary_steps(
    void* mtl_cmd_buffer,
    void* mtl_buf_a,
    void* mtl_buf_b,
    const Rule& rule,
    uint32_t width,
    uint32_t height,
    uint32_t stride_u32,
    uint64_t steps,
    BoundaryMode boundary,
    bool enable_sparse_skip) {
    MetalLiveStepInfo info{};
    if (!mtl_cmd_buffer || !mtl_buf_a || !mtl_buf_b || steps == 0 || width == 0 || height == 0) {
        return info;
    }

    id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buffer;
    id<MTLBuffer> cur_buf = (__bridge id<MTLBuffer>)mtl_buf_a;
    id<MTLBuffer> nxt_buf = (__bridge id<MTLBuffer>)mtl_buf_b;

    if (rule.rule_class == RuleClass::Identity) {
        info.kernel_name = "Identity";
        return info;
    }
    if (rule.rule_class == RuleClass::Constant0 || rule.rule_class == RuleClass::Constant1) {
        steps = 1;
    }

    const SynthesizedCircuit& circuit = get_cached_circuit(rule);
    const bool heavy_general = (circuit.input_kind == CircuitInputKind::MooreDirect9 && circuit.op_count > 32u);
    const bool aligned32 = ((width & 31u) == 0u);

    KernelKind kind = KernelKind::SingleStep;
    uint32_t K = 1;
    if (width < 64u || height < 32u || steps <= 2 || heavy_general ||
        rule.rule_class == RuleClass::Constant0 || rule.rule_class == RuleClass::Constant1) {
        kind = KernelKind::SingleStep;
        K = 1;
    } else if (width >= 256u && height >= 128u && steps >= 8) {
        uint32_t default_k = pick_default_tg_k(circuit, width, height, steps);
        K = uint32_t(std::min<uint64_t>(steps, default_k));
        kind = pick_best_tg_kind(circuit, width, height, K);
    } else {
        kind = KernelKind::RegWave;
        K = uint32_t(std::min<uint64_t>(steps, 16u));
    }

    CachedPipeline main_pipe = get_or_compile_pipeline(rule, kind, boundary, K, enable_sparse_skip, aligned32);

    uint64_t main_iters = steps / K;
    uint64_t rem = steps % K;
    uint32_t rem_k = 0;
    KernelKind rem_kind = kind;
    CachedPipeline rem_wave_pipe{};
    CachedPipeline single_pipe{};
    if (rem > 0) {
        if (is_coarse_kind(kind) && rem >= 4 && can_use_tg_coarse(circuit, uint32_t(rem & ~3ULL))) {
            rem_k = uint32_t(rem & ~3ULL);
            rem_kind = pick_best_tg_kind(circuit, width, height, rem_k);
            rem_wave_pipe = get_or_compile_pipeline(rule, rem_kind, boundary, rem_k, enable_sparse_skip, aligned32);
        } else if (rem >= 8 && kind != KernelKind::SingleStep && K > 8) {
            rem_k = 8;
            rem_kind = (is_coarse_kind(kind) && !can_use_tg_coarse(circuit, rem_k)) ? KernelKind::TgWave : kind;
            rem_wave_pipe = get_or_compile_pipeline(rule, rem_kind, boundary, rem_k, enable_sparse_skip, aligned32);
        }
        if (rem - rem_k > 0) {
            single_pipe = get_or_compile_pipeline(rule, KernelKind::SingleStep, boundary, 1, false, aligned32);
        }
    }

    GridParams params{};
    params.W = width;
    params.H = height;
    params.words_x = (width + 31u) / 32u;
    params.stride_u32 = stride_u32;
    uint32_t tail = width & 31u;
    params.last_mask = (tail == 0u) ? 0xFFFFFFFFu : ((1u << tail) - 1u);
    params.row_start = 0;
    params.row_end = static_cast<int32_t>(height);
    params.aligned32 = aligned32 ? 1u : 0u;

    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    uint64_t dispatches = 0;
    auto run_one = [&](const CachedPipeline& pipe, KernelKind kk, uint32_t kv) {
        encode_dispatch(enc, pipe, kk, kv, cur_buf, nxt_buf, params);
        std::swap(cur_buf, nxt_buf);
        dispatches++;
    };

    for (uint64_t i = 0; i < main_iters; ++i) {
        run_one(main_pipe, kind, K);
    }
    if (rem_k > 0) {
        run_one(rem_wave_pipe, rem_kind, rem_k);
    }
    uint64_t rem_single = rem - rem_k;
    for (uint64_t i = 0; i < rem_single; ++i) {
        run_one(single_pipe, KernelKind::SingleStep, 1);
    }
    [enc endEncoding];

    info.swapped = (dispatches & 1ULL) != 0;
    info.op_count = main_pipe.op_count;
    std::ostringstream oss;
    oss << kernel_kind_name(kind) << "(K=" << K << ",ops=" << main_pipe.op_count << ")";
    info.kernel_name = oss.str();
    return info;
}

} // namespace ca
