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
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ca;

namespace {

int g_pass = 0;
int g_fail = 0;
bool g_stop_on_fail = false;
std::string g_filter;

struct FailureRecord {
    std::string test_name;
    std::string detail;
};
std::vector<FailureRecord> g_failures;

void record_pass(const std::string& name, const std::string& info = "") {
    ++g_pass;
    std::cout << "  [PASS] " << name;
    if (!info.empty()) std::cout << " (" << info << ")";
    std::cout << "\n";
}

void record_fail(const std::string& name, const std::string& detail) {
    ++g_fail;
    g_failures.push_back({name, detail});
    std::cerr << "  [FAIL] " << name << ": " << detail << "\n";
    if (g_stop_on_fail) {
        std::cerr << "Stopping on first failure.\n";
        std::exit(1);
    }
}

#define CHECK_TRUE(cond, name, msg) \
    do { \
        if (!(cond)) { \
            record_fail((name), (msg)); \
            return; \
        } \
    } while (0)

uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::array<uint64_t, 8> random_table512(uint64_t seed, int force_bit0 = -1) {
    std::array<uint64_t, 8> tbl{};
    uint64_t s = seed;
    for (int i = 0; i < 8; ++i) tbl[i] = splitmix64(s);
    if (force_bit0 == 0) tbl[0] &= ~1ULL;
    else if (force_bit0 == 1) tbl[0] |= 1ULL;
    return tbl;
}

// Convert a 512-bit table to exact decimal string for parser round-trip testing
std::string u512_to_decimal(const std::array<uint64_t, 8>& tbl) {
    std::vector<uint32_t> limbs(16, 0);
    for (int i = 0; i < 8; ++i) {
        limbs[2 * i] = static_cast<uint32_t>(tbl[i] & 0xFFFFFFFFULL);
        limbs[2 * i + 1] = static_cast<uint32_t>(tbl[i] >> 32);
    }
    while (!limbs.empty() && limbs.back() == 0) limbs.pop_back();
    if (limbs.empty()) return "0";
    std::string rev;
    while (!limbs.empty()) {
        uint64_t rem = 0;
        for (size_t i = limbs.size(); i-- > 0;) {
            uint64_t cur = (rem << 32) | limbs[i];
            limbs[i] = static_cast<uint32_t>(cur / 10);
            rem = cur % 10;
        }
        while (!limbs.empty() && limbs.back() == 0) limbs.pop_back();
        rev.push_back(static_cast<char>('0' + rem));
    }
    std::reverse(rev.begin(), rev.end());
    return rev;
}

std::string diff_bitgrids(const BitGrid& ref, const BitGrid& got) {
    if (ref.width() != got.width() || ref.height() != got.height()) {
        return "dimension mismatch";
    }
    uint64_t mismatches = 0;
    uint32_t fx = 0, fy = 0;
    uint8_t fe = 0, fg = 0;
    for (uint32_t y = 0; y < ref.height(); ++y) {
        for (uint32_t x = 0; x < ref.width(); ++x) {
            uint8_t e = ref.get(x, y);
            uint8_t g = got.get(x, y);
            if (e != g) {
                if (mismatches == 0) {
                    fx = x; fy = y; fe = e; fg = g;
                }
                ++mismatches;
            }
        }
    }
    std::ostringstream oss;
    oss << mismatches << " mismatched cells; first at (" << fx << "," << fy
        << ") expected=" << int(fe) << " got=" << int(fg)
        << " (ref_pop=" << ref.popcount() << ", got_pop=" << got.popcount() << ")";
    return oss.str();
}

std::string diff_bytegrids(const ByteGrid& ref, const ByteGrid& got) {
    if (ref.width() != got.width() || ref.height() != got.height()) {
        return "dimension mismatch";
    }
    uint64_t mismatches = 0;
    uint32_t fx = 0, fy = 0;
    uint8_t fe = 0, fg = 0;
    for (uint32_t y = 0; y < ref.height(); ++y) {
        for (uint32_t x = 0; x < ref.width(); ++x) {
            uint8_t e = ref.get(x, y);
            uint8_t g = got.get(x, y);
            if (e != g) {
                if (mismatches == 0) {
                    fx = x; fy = y; fe = e; fg = g;
                }
                ++mismatches;
            }
        }
    }
    std::ostringstream oss;
    oss << mismatches << " mismatched cells; first at (" << fx << "," << fy
        << ") expected=" << int(fe) << " got=" << int(fg);
    return oss.str();
}

const char* boundary_name(BoundaryMode b) {
    return b == BoundaryMode::Toroidal ? "Toroidal" : "Zero";
}

// Standard 36-cell Gosper Glider Gun RLE (period 30)
const char* GOSPER_GLIDER_GUN_RLE =
    "24bo11b$22bobo11b$12b2o6b2o12b2o$11bo3bo4b2o12b2o$2o8bo5bo3b2o14b$"
    "2o8bo3bob2o4bobo11b$10bo5bo7bo11b$11bo3bo20b$12b2o!";

// Glider RLE
const char* GLIDER_RLE = "bo$2bo$3o!";

// R-pentomino RLE
const char* RPENTOMINO_RLE = "b2o$2o$bo!";

bool should_run(const std::string& section) {
    return g_filter.empty() || section.find(g_filter) != std::string::npos;
}

// ============================================================================
// 1. Wolfram Rule Parser Tests
// ============================================================================
void test_rule_parser() {
    std::cout << "\n=== 1. Wolfram Rule Parser Tests ===\n";

    // Game of Life equivalences
    {
        const std::string name = "Parser: Game of Life equivalent notations";
        std::vector<std::string> gol_specs = {
            "224",
            "ot:224",
            "B3/S23",
            "S23/B3",
            "b3/s23",
            "{224, {2, {{2,2,2},{2,1,2},{2,2,2}}}}",
            "life",
            "gol",
            "conway",
            "wolfram:224"
        };
        Rule ref = Rule::parse("224");
        CHECK_TRUE(ref.rule_class == RuleClass::MooreOuterTotalistic, name, "GoL not classified as MooreOuterTotalistic");
        CHECK_TRUE(ref.code == 224, name, "GoL code != 224");
        CHECK_TRUE(ref.num_states == 2, name, "GoL num_states != 2");
        // Verify exact GoL semantics on all 512 neighborhoods
        for (uint32_t idx = 0; idx < 512; ++idx) {
            uint8_t c = (idx >> 4) & 1;
            uint32_t outer = __builtin_popcount(idx & ~(1U << 4));
            uint8_t expect = (outer == 3 || (c == 1 && outer == 2)) ? 1 : 0;
            CHECK_TRUE(ref.eval_binary(idx) == expect, name, "GoL truth table mismatch at idx=" + std::to_string(idx));
        }
        for (const auto& s : gol_specs) {
            Rule r = Rule::parse(s);
            CHECK_TRUE(r.table == ref.table, name, "table mismatch for spec: " + s);
            CHECK_TRUE(r.rule_class == ref.rule_class, name, "class mismatch for spec: " + s);
            CHECK_TRUE(r.code == ref.code, name, "code mismatch for spec: " + s);
            CHECK_TRUE(r.hash64() == ref.hash64(), name, "hash mismatch for spec: " + s);
        }
        record_pass(name, std::to_string(gol_specs.size()) + " forms verified");
    }

    // Named Life-like presets
    {
        const std::string name = "Parser: Life-like named presets";
        struct PresetCheck { const char* preset; const char* bs; RuleClass expected_class; };
        PresetCheck checks[] = {
            {"highlife",   "B36/S23",       RuleClass::MooreOuterTotalistic},
            {"seeds",      "B2/S",          RuleClass::MooreOuterTotalistic},
            {"daynight",   "B3678/S34678",  RuleClass::MooreOuterTotalistic},
            {"anneal",     "B4678/S35678",  RuleClass::MooreTotalistic}, // sum9 in {4,6,7,8,9}
            {"maze",       "B3/S12345",     RuleClass::MooreOuterTotalistic},
            {"replicator", "B1357/S1357",   RuleClass::MooreOuterTotalistic},
        };
        for (const auto& pc : checks) {
            Rule a = Rule::parse(pc.preset);
            Rule b = Rule::parse(pc.bs);
            CHECK_TRUE(a.table == b.table && a.code == b.code, name,
                       std::string("mismatch between ") + pc.preset + " and " + pc.bs);
            CHECK_TRUE(a.rule_class == pc.expected_class, name,
                       std::string(pc.preset) + " wrong class: got " + rule_class_name(a.rule_class));
        }
        record_pass(name, "HighLife, Seeds, Day&Night, Anneal, Maze, Replicator");
    }

    // Totalistic Moore
    {
        const std::string name = "Parser: Totalistic Moore (tot:738)";
        Rule a = Rule::parse("tot:738");
        Rule b = Rule::parse("{738, {2, 1}, {1, 1}}");
        CHECK_TRUE(a.rule_class == RuleClass::MooreTotalistic, name, "wrong class");
        CHECK_TRUE(a.code == 738, name, "wrong code");
        CHECK_TRUE(a.table == b.table, name, "tuple form mismatch");
        for (uint32_t idx = 0; idx < 512; ++idx) {
            uint32_t sum = __builtin_popcount(idx);
            uint8_t expect = (738U >> sum) & 1U;
            CHECK_TRUE(a.eval_binary(idx) == expect, name, "truth table mismatch");
        }
        record_pass(name);
    }

    // von Neumann outer-totalistic
    {
        const std::string name = "Parser: von Neumann outer-totalistic (vn-ot:942)";
        Rule a = Rule::parse("vn-ot:942");
        Rule b = Rule::parse("{942, {2, {{0,2,0},{2,1,2},{0,2,0}}}}");
        Rule c = Rule::parse("vn942");
        CHECK_TRUE(a.rule_class == RuleClass::VnOuterTotalistic, name, "wrong class");
        CHECK_TRUE(a.code == 942, name, "wrong code");
        CHECK_TRUE(a.table == b.table && a.table == c.table, name, "notations differ");
        for (uint32_t idx = 0; idx < 512; ++idx) {
            uint32_t center = (idx >> 4) & 1;
            uint32_t outer = ((idx >> 7) & 1) + ((idx >> 5) & 1) + ((idx >> 3) & 1) + ((idx >> 1) & 1);
            uint8_t expect = (942U >> (2 * outer + center)) & 1U;
            CHECK_TRUE(a.eval_binary(idx) == expect, name, "truth table mismatch");
        }
        record_pass(name);
    }

    // von Neumann totalistic
    {
        const std::string name = "Parser: von Neumann totalistic (vn-tot:42)";
        Rule a = Rule::parse("vn-tot:42");
        Rule b = Rule::parse("{42, {2, 1}, \"VonNeumann\"}");
        CHECK_TRUE(a.rule_class == RuleClass::VnTotalistic, name, "wrong class");
        CHECK_TRUE(a.code == 42, name, "wrong code");
        CHECK_TRUE(a.table == b.table, name, "tuple form mismatch");
        for (uint32_t idx = 0; idx < 512; ++idx) {
            uint32_t sum = ((idx >> 7) & 1) + ((idx >> 5) & 1) + ((idx >> 4) & 1) +
                           ((idx >> 3) & 1) + ((idx >> 1) & 1);
            uint8_t expect = (42U >> sum) & 1U;
            CHECK_TRUE(a.eval_binary(idx) == expect, name, "truth table mismatch");
        }
        record_pass(name);
    }

    // General 5-neighbor von Neumann
    {
        const std::string name = "Parser: General 5-neighbor von Neumann (vn:0x12345678)";
        Rule a = Rule::parse("vn:0x12345678");
        Rule b = Rule::parse("{0x12345678, 2, \"VonNeumann\"}");
        CHECK_TRUE(a.rule_class == RuleClass::VnGeneral, name, "wrong class");
        CHECK_TRUE(a.code == 0x12345678U, name, "wrong code");
        CHECK_TRUE(a.table == b.table, name, "tuple form mismatch");
        for (uint32_t idx = 0; idx < 512; ++idx) {
            uint32_t idx5 = (((idx >> 7) & 1) << 4) | (((idx >> 5) & 1) << 3) |
                            (((idx >> 4) & 1) << 2) | (((idx >> 3) & 1) << 1) |
                            ((idx >> 1) & 1);
            uint8_t expect = (0x12345678U >> idx5) & 1U;
            CHECK_TRUE(a.eval_binary(idx) == expect, name, "truth table mismatch");
        }
        record_pass(name);
    }

    // Arbitrary 512-bit general Moore rules (hex, decimal, tuple, strobing B0, random)
    {
        const std::string name = "Parser: Arbitrary 512-bit Moore rules (hex, decimal, B0 strobing)";
        // Strobing B0 rules
        Rule b0 = Rule::parse("B0/S");
        CHECK_TRUE(b0.eval_binary(0) == 1, name, "B0/S should have eval(0)==1");
        CHECK_TRUE(b0.rule_class == RuleClass::MooreTotalistic, name, "B0/S should be MooreTotalistic (sum9==0)");
        Rule b0_ot = Rule::parse("B01/S23");
        CHECK_TRUE(b0_ot.eval_binary(0) == 1, name, "B01/S23 should have eval(0)==1");
        CHECK_TRUE(b0_ot.rule_class == RuleClass::MooreOuterTotalistic, name, "B01/S23 class mismatch");

        // Constant0, Constant1, Identity
        Rule c0 = Rule::parse("ot:0");
        Rule c1 = Rule::parse("ot:262143");
        Rule id = Rule::parse("B/S012345678");
        CHECK_TRUE(c0.rule_class == RuleClass::Constant0, name, "ot:0 not Constant0");
        CHECK_TRUE(c1.rule_class == RuleClass::Constant1, name, "ot:262143 not Constant1");
        CHECK_TRUE(id.rule_class == RuleClass::Identity, name, "B/S012345678 not Identity");

        // Random 512-bit roundtrip via hex, decimal, and Wolfram tuple
        for (int i = 0; i < 5; ++i) {
            auto tbl = random_table512(0x13370000ULL + i, i % 2);
            Rule r_direct = Rule::from_table512(tbl);
            std::string hex = r_direct.table_hex();
            std::string dec = u512_to_decimal(tbl);
            Rule r_hex = Rule::parse("moore:" + hex);
            Rule r_bare_hex = Rule::parse(hex);
            Rule r_dec = Rule::parse("moore:" + dec);
            Rule r_tuple = Rule::parse("{" + dec + ", 2, {1, 1}}");
            CHECK_TRUE(r_direct.rule_class == RuleClass::MooreGeneral, name, "random table not MooreGeneral");
            CHECK_TRUE(r_hex.table == tbl, name, "moore:hex mismatch");
            CHECK_TRUE(r_bare_hex.table == tbl, name, "bare hex mismatch");
            CHECK_TRUE(r_dec.table == tbl, name, "moore:decimal mismatch");
            CHECK_TRUE(r_tuple.table == tbl, name, "tuple decimal mismatch");
        }
        record_pass(name, "hex + decimal + tuple + B0 + Constant0/1/Identity");
    }

    // Multi-state k-color Wolfram rules
    {
        const std::string name = "Parser: Multi-state k-color Wolfram rules";
        Rule r3 = Rule::parse("{1599, {3, 1}, {1, 1}}");
        CHECK_TRUE(r3.num_states == 3, name, "k=3 num_states mismatch");
        CHECK_TRUE(r3.rule_class == RuleClass::MultiState, name, "k=3 rule_class mismatch");
        CHECK_TRUE(r3.max_weighted_sum == 18, name, "k=3 max_weighted_sum != 18");
        CHECK_TRUE(r3.multistate_lut.size() == 19, name, "k=3 LUT size != 19");
        // Verify base-3 expansion of 1599
        uint32_t val = 1599;
        for (size_t i = 0; i < r3.multistate_lut.size(); ++i) {
            CHECK_TRUE(r3.multistate_lut[i] == static_cast<uint8_t>(val % 3), name,
                       "base-3 digit mismatch at index " + std::to_string(i));
            val /= 3;
        }
        // 4-state weighted rule
        Rule r4 = Rule::parse("{123456789012345, {4, {{0,1,0},{1,2,1},{0,1,0}}}}");
        CHECK_TRUE(r4.num_states == 4, name, "k=4 num_states mismatch");
        CHECK_TRUE(r4.rule_class == RuleClass::MultiState, name, "k=4 rule_class mismatch");
        CHECK_TRUE(r4.max_weighted_sum == 18, name, "k=4 max_weighted_sum != 18");
        CHECK_TRUE(r4.weights[1][1] == 2 && r4.weights[0][1] == 1 && r4.weights[0][0] == 0,
                   name, "k=4 weight matrix mismatch");
        // Verify eval_multistate matches LUT
        uint8_t out = r4.eval_multistate(3, 1, 3, 2, 3, 1, 3, 0, 3); // sum = 1 + 2 + 2*3 + 1 + 0 = 10
        CHECK_TRUE(out == r4.multistate_lut[10], name, "k=4 eval_multistate mismatch");
        record_pass(name, "k=3 totalistic + k=4 weighted");
    }
}

// ============================================================================
// 2. Circuit Synthesizer Tests (50+ diverse rules x ARM64 & MetalGPU)
// ============================================================================
void test_circuit_synthesizer() {
    std::cout << "\n=== 2. Circuit Synthesizer Tests ===\n";

    std::vector<std::pair<std::string, Rule>> rules;
    auto add = [&](const std::string& label, const Rule& r) {
        rules.emplace_back(label, r);
    };

    // Constant & Identity
    add("Constant0", Rule::parse("ot:0"));
    add("Constant1", Rule::parse("ot:262143"));
    add("Identity", Rule::parse("B/S012345678"));
    // Invert center (MooreOuterTotalistic or VnOuterTotalistic)
    add("NotCenter", Rule::parse("vn-ot:341"));

    // VnTotalistic (5 rules)
    for (uint32_t code : {2U, 10U, 21U, 42U, 54U}) {
        add("vn-tot:" + std::to_string(code), Rule::from_vn_totalistic(code));
    }

    // VnOuterTotalistic (6 rules)
    for (uint32_t code : {942U, 170U, 512U, 682U, 340U, 738U}) {
        add("vn-ot:" + std::to_string(code), Rule::from_vn_outer_totalistic(code));
    }

    // VnGeneral (6 random 32-bit rules)
    for (int i = 0; i < 6; ++i) {
        uint64_t s = 0x55550000ULL + i;
        uint32_t c = static_cast<uint32_t>(splitmix64(s));
        add("vn-gen:" + std::to_string(i), Rule::from_vn_general(c));
    }

    // MooreTotalistic (5 rules)
    for (uint32_t code : {738U, 12U, 42U, 682U, 558U}) {
        add("tot:" + std::to_string(code), Rule::from_moore_totalistic(code));
    }

    // MooreOuterTotalistic (15 rules including famous + strobing)
    const char* mot_specs[] = {
        "224", "highlife", "seeds", "daynight", "anneal", "maze", "replicator",
        "B0/S", "B08/S08", "B3/S2345", "B234/S", "B35678/S5678",
        "B368/S245", "B34/S34", "B378/S235678"
    };
    for (const char* sp : mot_specs) {
        add(std::string("mot:") + sp, Rule::parse(sp));
    }

    // 25 Random 512-bit MooreGeneral rules
    for (int i = 0; i < 25; ++i) {
        auto tbl = random_table512(0xCAFEBABE0000ULL + i);
        add("rand512:" + std::to_string(i), Rule::from_table512(tbl));
    }

    uint32_t gol_arm_ops = 0, gol_gpu_ops = 0;
    uint32_t max_rand_arm = 0, max_rand_gpu = 0;
    double sum_rand_arm = 0.0, sum_rand_gpu = 0.0;
    int rand_count = 0;

    for (const auto& [label, rule] : rules) {
        for (TargetArch arch : {TargetArch::ARM64, TargetArch::MetalGPU}) {
            std::string arch_name = (arch == TargetArch::ARM64) ? "ARM64" : "MetalGPU";
            try {
                SynthesizedCircuit c = synthesize_rule(rule, arch);
                verify_circuit_512(rule, c);
                // Verify all emitters produce non-empty code
                if (c.emit_msl_body("uint").empty() ||
                    c.emit_c_u64_body().empty() ||
                    c.emit_c_neon_body().empty() ||
                    c.emit_c_sme2_body().empty()) {
                    record_fail("Synth " + label + " [" + arch_name + "]", "empty emitter output");
                    return;
                }
                if (label == "mot:224") {
                    if (arch == TargetArch::ARM64) gol_arm_ops = c.op_count;
                    else gol_gpu_ops = c.op_count;
                }
                if (label.rfind("rand512:", 0) == 0) {
                    if (arch == TargetArch::ARM64) {
                        max_rand_arm = std::max(max_rand_arm, c.op_count);
                        sum_rand_arm += c.op_count;
                    } else {
                        max_rand_gpu = std::max(max_rand_gpu, c.op_count);
                        sum_rand_gpu += c.op_count;
                        ++rand_count;
                    }
                }
            } catch (const std::exception& e) {
                record_fail("Synth " + label + " [" + arch_name + "]", e.what());
                return;
            }
        }
    }

    std::ostringstream info;
    info << rules.size() << " rules x 2 archs verified; GoL ops ARM64=" << gol_arm_ops
         << " GPU=" << gol_gpu_ops
         << "; rand512 avg/max ARM64=" << std::fixed << std::setprecision(1)
         << (sum_rand_arm / rand_count) << "/" << max_rand_arm
         << " GPU=" << (sum_rand_gpu / rand_count) << "/" << max_rand_gpu;
    record_pass("Synthesizer: 50+ diverse rules verified 512/512", info.str());

    // Explicit GoL op-count assertion (<= 6 ops after CSA)
    if (gol_arm_ops <= 6 && gol_gpu_ops <= 6) {
        record_pass("Synthesizer: GoL op count <= 6 after CSA",
                    "ARM64=" + std::to_string(gol_arm_ops) + ", MetalGPU=" + std::to_string(gol_gpu_ops));
    } else {
        record_fail("Synthesizer: GoL op count <= 6 after CSA",
                    "ARM64=" + std::to_string(gol_arm_ops) + ", MetalGPU=" + std::to_string(gol_gpu_ops));
    }
}

// ============================================================================
// 3. Cross-Backend Bit-Exact Equivalence Tests against CpuScalarRef
// ============================================================================
void verify_case_all_backends(const std::string& rule_label, const Rule& rule,
                              uint32_t w, uint32_t h, uint64_t steps,
                              BoundaryMode boundary, uint64_t seed,
                              const std::vector<Backend>& backends) {
    BitGrid init(w, h);
    init.randomize(seed, 0.37);

    BitGrid ref = init;
    cpu_run_reference(rule, ref, steps, boundary);

    for (Backend b : backends) {
        if ((b == Backend::MetalSingleStep || b == Backend::MetalRegWave ||
             b == Backend::MetalTgWave || b == Backend::MetalAuto ||
             b == Backend::HybridCpuGpu) && !metal_is_available()) {
            continue;
        }
        BitGrid got = init;
        EngineConfig cfg;
        cfg.backend = b;
        cfg.boundary = boundary;
        cfg.enable_jit = true;
        std::ostringstream tname;
        tname << rule_label << " | " << backend_name(b) << " | "
              << w << "x" << h << " | s=" << steps << " | " << boundary_name(boundary);
        try {
            run_binary(rule, got, steps, cfg);
        } catch (const std::exception& e) {
            record_fail(tname.str(), std::string("exception: ") + e.what());
            continue;
        }
        if (!ref.equals(got)) {
            record_fail(tname.str(), diff_bitgrids(ref, got));
        } else {
            ++g_pass;
        }
    }
}

void test_cross_backend_equivalence() {
    std::cout << "\n=== 3. Cross-Backend Bit-Exact Equivalence Tests ===\n";

    const std::vector<Backend> all_backends = {
        Backend::CpuNeon,
        Backend::CpuSme2,
        Backend::MetalSingleStep,
        Backend::MetalRegWave,
        Backend::MetalTgWave,
        Backend::MetalAuto,
        Backend::HybridCpuGpu
    };

    struct NamedRule { std::string name; Rule rule; };
    std::vector<NamedRule> all_rule_classes = {
        {"Constant0",    Rule::parse("ot:0")},
        {"Constant1",    Rule::parse("ot:262143")},
        {"Identity",     Rule::parse("B/S012345678")},
        {"VnTot:42",     Rule::parse("vn-tot:42")},
        {"VnOT:942",     Rule::parse("vn-ot:942")},
        {"VnGen:rand",   Rule::parse("vn:0xA5C37E19")},
        {"MooreTot:738", Rule::parse("tot:738")},
        {"GoL:224",      Rule::parse("224")},
        {"HighLife",     Rule::parse("highlife")},
        {"Seeds",        Rule::parse("seeds")},
        {"DayNight",     Rule::parse("daynight")},
        {"B0StrobeTot",  Rule::parse("B0/S")},
        {"B0StrobeOT",   Rule::parse("B01/S23")},
        {"MooreGen512_0",Rule::from_table512(random_table512(0x11223344ULL, 0))},
        {"MooreGen512_1",Rule::from_table512(random_table512(0x55667788ULL, 1))},
    };

    // 3A. Every rule class x both boundaries x tiny/non-mult-64/medium sizes x key steps
    {
        int before_pass = g_pass;
        int before_fail = g_fail;
        struct SizeSteps { uint32_t w, h; uint64_t steps; };
        std::vector<SizeSteps> cases = {
            {17, 19, 1},
            {17, 19, 7},
            {100, 77, 2},
            {100, 77, 17},
            {333, 257, 16},
            {333, 257, 33},
        };
        uint64_t seed = 1001;
        for (const auto& nr : all_rule_classes) {
            for (BoundaryMode bm : {BoundaryMode::Toroidal, BoundaryMode::Zero}) {
                for (const auto& c : cases) {
                    verify_case_all_backends(nr.name, nr.rule, c.w, c.h, c.steps, bm, seed++, all_backends);
                }
            }
        }
        int dp = g_pass - before_pass, df = g_fail - before_fail;
        std::cout << "  [" << (df == 0 ? "PASS" : "FAIL") << "] All 14 rule classes x (17x19, 100x77, 333x257) x Toroidal/Zero x 7 backends ("
                  << dp << " passed, " << df << " failed)\n";
    }

    // 3B. Exhaustive step-count sweep (1, 2, 7, 16, 17, 32, 33, 64, 100) on 512x512 across key rule classes
    {
        int before_pass = g_pass;
        int before_fail = g_fail;
        std::vector<NamedRule> core_rules = {
            {"GoL:224",       Rule::parse("224")},
            {"VnOT:942",      Rule::parse("vn-ot:942")},
            {"VnGen:rand",    Rule::parse("vn:0xA5C37E19")},
            {"B0Strobe",      Rule::parse("B0/S")},
            {"MooreGen512_0", Rule::from_table512(random_table512(0xABCDEF01ULL, 0))},
        };
        std::vector<uint64_t> step_list = {1, 2, 7, 16, 17, 32, 33, 64, 100};
        uint64_t seed = 2001;
        for (const auto& nr : core_rules) {
            for (BoundaryMode bm : {BoundaryMode::Toroidal, BoundaryMode::Zero}) {
                for (uint64_t st : step_list) {
                    verify_case_all_backends(nr.name, nr.rule, 512, 512, st, bm, seed++, all_backends);
                }
            }
        }
        int dp = g_pass - before_pass, df = g_fail - before_fail;
        std::cout << "  [" << (df == 0 ? "PASS" : "FAIL") << "] 512x512 step sweep {1,2,7,16,17,32,33,64,100} x 5 rule classes x Toroidal/Zero x 7 backends ("
                  << dp << " passed, " << df << " failed)\n";
    }

    // 3C. Medium-large (1024x1024) and Large (2048x2048) tests hitting full GPU tile & threadgroup wavefront paths!
    {
        int before_pass = g_pass;
        int before_fail = g_fail;
        std::vector<NamedRule> large_rules = {
            {"GoL:224",       Rule::parse("224")},
            {"VnOT:942",      Rule::parse("vn-ot:942")},
            {"B0Strobe",      Rule::parse("B0/S")},
            {"MooreGen512_0", Rule::from_table512(random_table512(0x99887766ULL, 0))},
        };
        uint64_t seed = 3001;
        // 1024x1024
        for (const auto& nr : large_rules) {
            for (BoundaryMode bm : {BoundaryMode::Toroidal, BoundaryMode::Zero}) {
                verify_case_all_backends(nr.name, nr.rule, 1024, 1024, 17, bm, seed++, all_backends);
                verify_case_all_backends(nr.name, nr.rule, 1024, 1024, 33, bm, seed++, all_backends);
            }
        }
        // 2048x2048 & tricky aligned/unaligned dimensions hitting K=24/32, coalesced stores & vertical streaming
        verify_case_all_backends("GoL:224", Rule::parse("224"), 480, 512, 33, BoundaryMode::Toroidal, seed++, all_backends);
        verify_case_all_backends("GoL:224", Rule::parse("224"), 513, 513, 33, BoundaryMode::Zero, seed++, all_backends);
        verify_case_all_backends("VnOT:942", Rule::parse("vn-ot:942"), 1056, 513, 33, BoundaryMode::Toroidal, seed++, all_backends);
        verify_case_all_backends("B0Strobe", Rule::parse("B0/S"), 480, 512, 33, BoundaryMode::Zero, seed++, all_backends);

        verify_case_all_backends("GoL:224", Rule::parse("224"), 2048, 2048, 17, BoundaryMode::Toroidal, seed++, all_backends);
        verify_case_all_backends("GoL:224", Rule::parse("224"), 2048, 2048, 33, BoundaryMode::Zero, seed++, all_backends);
        verify_case_all_backends("GoL:224", Rule::parse("224"), 2048, 2048, 64, BoundaryMode::Toroidal, seed++, all_backends);
        verify_case_all_backends("MooreGen512_0", Rule::from_table512(random_table512(0x77665544ULL, 0)),
                                 2048, 2048, 17, BoundaryMode::Toroidal, seed++, all_backends);

        // Test Hybrid K_sync=128/256 & Rand512 K_sync=64 paths against CpuNeon & MetalTgWave/MetalAuto
        if (metal_is_available()) {
            Rule gol = Rule::parse("224");
            Rule vn942 = Rule::parse("vn-ot:942");
            Rule rand512 = Rule::from_table512(random_table512(0x77665544ULL, 0));

            for (BoundaryMode bm : {BoundaryMode::Toroidal, BoundaryMode::Zero}) {
                // GoL 2048x4096 s=131 & s=257 (tests K_sync=128/256 + deep GPU K=16/24/32 + CPU K=256 strip!)
                for (uint64_t steps : {131ULL, 257ULL}) {
                    BitGrid init(2048, 4096);
                    init.randomize(seed++, 0.35);
                    BitGrid ref_neon = init;
                    EngineConfig c_neon; c_neon.backend = Backend::CpuNeon; c_neon.boundary = bm;
                    run_binary(gol, ref_neon, steps, c_neon);

                    for (Backend b : {Backend::MetalTgWave, Backend::MetalAuto, Backend::HybridCpuGpu}) {
                        BitGrid got = init;
                        EngineConfig cfg; cfg.backend = b; cfg.boundary = bm;
                        run_binary(gol, got, steps, cfg);
                        if (!ref_neon.equals(got)) {
                            record_fail("GoL 2048x4096 s=" + std::to_string(steps) + " " +
                                        backend_name(b) + " " + boundary_name(bm),
                                        diff_bitgrids(ref_neon, got));
                        } else {
                            ++g_pass;
                        }
                    }
                }

                // vn-ot:942 2048x4096 s=257
                {
                    BitGrid init(2048, 4096);
                    init.randomize(seed++, 0.35);
                    BitGrid ref_neon = init;
                    EngineConfig c_neon; c_neon.backend = Backend::CpuNeon; c_neon.boundary = bm;
                    run_binary(vn942, ref_neon, 257, c_neon);

                    for (Backend b : {Backend::MetalTgWave, Backend::MetalAuto, Backend::HybridCpuGpu}) {
                        BitGrid got = init;
                        EngineConfig cfg; cfg.backend = b; cfg.boundary = bm;
                        run_binary(vn942, got, 257, cfg);
                        if (!ref_neon.equals(got)) {
                            record_fail(std::string("vn-ot:942 2048x4096 s=257 ") +
                                        backend_name(b) + " " + boundary_name(bm),
                                        diff_bitgrids(ref_neon, got));
                        } else {
                            ++g_pass;
                        }
                    }
                }

                // Rand512 2048x2048 s=65 & s=129 (tests Hybrid K_sync=64/128 + sub-chunked cpu_run_strip_k + GPU SingleStep)
                for (uint64_t rsteps : {65ULL, 129ULL}) {
                    BitGrid init(2048, 2048);
                    init.randomize(seed++, 0.35);
                    BitGrid ref_neon = init;
                    EngineConfig c_neon; c_neon.backend = Backend::CpuNeon; c_neon.boundary = bm;
                    run_binary(rand512, ref_neon, rsteps, c_neon);

                    for (Backend b : {Backend::MetalSingleStep, Backend::MetalAuto, Backend::HybridCpuGpu}) {
                        BitGrid got = init;
                        EngineConfig cfg; cfg.backend = b; cfg.boundary = bm;
                        run_binary(rand512, got, rsteps, cfg);
                        if (!ref_neon.equals(got)) {
                            record_fail(std::string("Rand512 2048x2048 s=") + std::to_string(rsteps) + " " +
                                        backend_name(b) + " " + boundary_name(bm),
                                        diff_bitgrids(ref_neon, got));
                        } else {
                            ++g_pass;
                        }
                    }
                }

                // vn-general 2048x2048 s=33 (tests new MetalGPU MITM4 VnGeneral + coalesced stores/streaming)
                {
                    Rule vngen = Rule::parse("vn:0xA5C37E19");
                    BitGrid init(2048, 2048);
                    init.randomize(seed++, 0.35);
                    BitGrid ref_neon = init;
                    EngineConfig c_neon; c_neon.backend = Backend::CpuNeon; c_neon.boundary = bm;
                    run_binary(vngen, ref_neon, 33, c_neon);

                    for (Backend b : {Backend::MetalTgWave, Backend::MetalAuto, Backend::HybridCpuGpu}) {
                        BitGrid got = init;
                        EngineConfig cfg; cfg.backend = b; cfg.boundary = bm;
                        run_binary(vngen, got, 33, cfg);
                        if (!ref_neon.equals(got)) {
                            record_fail(std::string("vn-general 2048x2048 s=33 ") +
                                        backend_name(b) + " " + boundary_name(bm),
                                        diff_bitgrids(ref_neon, got));
                        } else {
                            ++g_pass;
                        }
                    }
                }
            }
        }
        int dp = g_pass - before_pass, df = g_fail - before_fail;
        std::cout << "  [" << (df == 0 ? "PASS" : "FAIL") << "] Large & tricky grids (480x512, 513x513, 1024..2048x4096 s=257) x backends ("
                  << dp << " passed, " << df << " failed)\n";
    }

    // 3D. Non-JIT CPU fallback & Metal sparse-skip correctness
    {
        int before_pass = g_pass;
        int before_fail = g_fail;
        Rule gol = Rule::parse("224");
        Rule b0 = Rule::parse("B0/S");
        Rule rand512 = Rule::from_table512(random_table512(0x42424242ULL, 0));

        // Non-JIT fallback on CpuNeon & CpuSme2
        for (const auto& [lbl, r] : std::vector<std::pair<std::string, Rule>>{{"GoL", gol}, {"Rand512", rand512}}) {
            BitGrid init(333, 257);
            init.randomize(999, 0.4);
            BitGrid ref = init;
            cpu_run_reference(r, ref, 17, BoundaryMode::Toroidal);
            for (Backend b : {Backend::CpuNeon, Backend::CpuSme2}) {
                BitGrid got = init;
                EngineConfig cfg;
                cfg.backend = b;
                cfg.boundary = BoundaryMode::Toroidal;
                cfg.enable_jit = false;
                run_binary(r, got, 17, cfg);
                if (!ref.equals(got)) {
                    record_fail("NoJIT " + lbl + " " + backend_name(b), diff_bitgrids(ref, got));
                } else {
                    ++g_pass;
                }
            }
        }

        // Metal sparse-skip on sparse grid (glider in 1024x1024) + strobing B0 safety check!
        if (metal_is_available()) {
            for (const auto& [lbl, r] : std::vector<std::pair<std::string, Rule>>{{"GoL-sparse", gol}, {"B0-sparse", b0}}) {
                BitGrid init(1024, 1024);
                init.stamp_rle(GLIDER_RLE, 500, 500);
                BitGrid ref = init;
                cpu_run_reference(r, ref, 32, BoundaryMode::Toroidal);
                for (Backend b : {Backend::MetalRegWave, Backend::MetalTgWave, Backend::MetalAuto}) {
                    BitGrid got = init;
                    EngineConfig cfg;
                    cfg.backend = b;
                    cfg.boundary = BoundaryMode::Toroidal;
                    cfg.enable_sparse_skip = true;
                    run_binary(r, got, 32, cfg);
                    if (!ref.equals(got)) {
                        record_fail("SparseSkip " + lbl + " " + backend_name(b), diff_bitgrids(ref, got));
                    } else {
                        ++g_pass;
                    }
                }
            }
        }
        int dp = g_pass - before_pass, df = g_fail - before_fail;
        std::cout << "  [" << (df == 0 ? "PASS" : "FAIL") << "] Non-JIT fallback & Metal sparse-skip tests ("
                  << dp << " passed, " << df << " failed)\n";
    }
}

// ============================================================================
// 4. HashLife Tests
// ============================================================================
void test_hashlife() {
    std::cout << "\n=== 4. HashLife Universal 8x8-Leaf Tests ===\n";

    Rule gol = Rule::parse("224");
    Rule vn942 = Rule::parse("vn-ot:942");
    Rule rand512 = Rule::from_table512(random_table512(0xDEADBEEF1234ULL, 0));

    struct HLPattern {
        std::string name;
        Rule rule;
        uint32_t box;
        std::vector<std::pair<int32_t, int32_t>> cells;
        std::string rle;
    };

    std::vector<HLPattern> patterns;
    // Glider centered in 320x320 (travels 25 cells in 100 steps, stays well inside)
    patterns.push_back({"Glider (GoL)", gol, 320, {}, GLIDER_RLE});
    // Gosper glider gun centered in 384x384 (at 100 steps, emitted gliders travel <= 25 cells)
    patterns.push_back({"Gosper Glider Gun (GoL)", gol, 384, {}, GOSPER_GLIDER_GUN_RLE});
    // R-pentomino centered in 320x320
    patterns.push_back({"R-pentomino (GoL)", gol, 320, {}, RPENTOMINO_RLE});
    // vn-ot:942 growth from single cell in 320x320 (radius <= 100 < 160)
    patterns.push_back({"vn-ot:942 growth", vn942, 320, {{0, 0}}, ""});
    // Random 512-bit rule (rule(0)==0) from a small 5x5 seed in 320x320 (radius <= 100+2 < 160)
    {
        std::vector<std::pair<int32_t, int32_t>> seed_cells = {
            {-2, -1}, {-1, 0}, {0, -2}, {0, 0}, {0, 1}, {1, -1}, {1, 2}, {2, 0}
        };
        patterns.push_back({"Random 512-bit MooreGeneral", rand512, 320, seed_cells, ""});
    }

    const std::vector<uint64_t> step_counts = {1, 7, 16, 50, 100};

    for (const auto& pat : patterns) {
        int before_fail = g_fail;
        BitGrid init(pat.box, pat.box);
        int32_t cx = static_cast<int32_t>(pat.box / 2) - 18;
        int32_t cy = static_cast<int32_t>(pat.box / 2) - 5;
        if (!pat.rle.empty()) {
            init.stamp_rle(pat.rle, cx, cy);
        } else {
            init.stamp_cells(pat.cells, static_cast<int32_t>(pat.box / 2), static_cast<int32_t>(pat.box / 2));
        }

        for (uint64_t st : step_counts) {
            BitGrid ref = init;
            cpu_run_reference(pat.rule, ref, st, BoundaryMode::Zero);

            // Test HashLifeEngine directly
            HashLifeEngine hl(pat.rule);
            hl.load_from_grid(init);
            hl.advance(st);
            BitGrid got(pat.box, pat.box);
            hl.export_to_grid(got, 0, 0);

            std::string tname = "HashLife: " + pat.name + " step=" + std::to_string(st);
            if (!ref.equals(got)) {
                record_fail(tname, diff_bitgrids(ref, got));
            } else if (hl.population() != ref.popcount()) {
                record_fail(tname + " (pop)",
                            "hl.population()=" + std::to_string(hl.population()) +
                            " != ref=" + std::to_string(ref.popcount()));
            } else {
                ++g_pass;
            }
        }

        // Also test hashlife_run wrapper on step=50
        {
            BitGrid ref = init;
            cpu_run_reference(pat.rule, ref, 50, BoundaryMode::Zero);
            BitGrid got = init;
            hashlife_run(pat.rule, got, 50);
            if (!ref.equals(got)) {
                record_fail("hashlife_run: " + pat.name + " step=50", diff_bitgrids(ref, got));
            } else {
                ++g_pass;
            }
        }

        if (g_fail == before_fail) {
            record_pass("HashLife exact vs Ref: " + pat.name, "steps {1,7,16,50,100} + wrapper");
        }
    }

    // Gosper Glider Gun at 1,000,000 generations!
    {
        const std::string name = "HashLife: Gosper Glider Gun @ 1,000,000 gens";
        BitGrid gun(256, 256);
        gun.stamp_rle(GOSPER_GLIDER_GUN_RLE, 64, 64);

        // Verify base period-30 behavior with CpuScalarRef at t=100 and t=130
        BitGrid ref100 = gun;
        cpu_run_reference(gol, ref100, 100, BoundaryMode::Zero);
        BitGrid ref130 = gun;
        cpu_run_reference(gol, ref130, 130, BoundaryMode::Zero);
        uint64_t pop100 = ref100.popcount();
        uint64_t pop130 = ref130.popcount();
        CHECK_TRUE(pop130 == pop100 + 5, name,
                   "period-30 glider emission check failed: pop100=" + std::to_string(pop100) +
                   " pop130=" + std::to_string(pop130));

        // 1,000,000 = 100 + 33330 * 30 -> exact population = pop100 + 5 * 33330
        const uint64_t expected_pop_1M = pop100 + 5ULL * 33330ULL;

        auto t0 = std::chrono::steady_clock::now();
        HashLifeEngine hl(gol);
        hl.load_from_grid(gun);
        hl.advance(1000000ULL);
        uint64_t got_pop = hl.population();
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();

        std::ostringstream detail;
        detail << "pop=" << got_pop << " (expected=" << expected_pop_1M << "), time="
               << std::fixed << std::setprecision(4) << dt << "s, level=" << hl.root_level()
               << ", nodes=" << hl.node_count() << ", cache_hits=" << hl.cache_hits();

        if (got_pop != expected_pop_1M) {
            record_fail(name, detail.str());
        } else if (dt >= 1.0) {
            record_fail(name, "too slow (>= 1.0s): " + detail.str());
        } else {
            record_pass(name, detail.str());
        }
    }

    // Gosper Glider Gun @ 10^9 gens, vn-ot:942 @ 10^8 gens, R-pentomino @ 1,103 gens, chaotic 64x64 soups
    {
        // Gosper Glider Gun @ 10^9 gens (exact pop = 166,666,713)
        BitGrid gun(256, 256);
        gun.stamp_rle(GOSPER_GLIDER_GUN_RLE, 64, 64);
        HashLifeEngine hl_gun(gol);
        hl_gun.load_from_grid(gun);
        hl_gun.advance(1000000000ULL);
        if (hl_gun.population() != 166666713ULL) {
            record_fail("HashLife: Gosper Glider Gun @ 10^9",
                        "pop=" + std::to_string(hl_gun.population()) + " expected=166666713");
        } else {
            record_pass("HashLife: Gosper Glider Gun @ 10^9", "pop=166666713");
        }

        // vn-ot:942 @ 10^8 gens (exact pop = 14,311,092,552,051,693)
        BitGrid seed1(64, 64);
        seed1.set(32, 32, 1);
        HashLifeEngine hl_vn(vn942);
        hl_vn.load_from_grid(seed1);
        hl_vn.advance(100000000ULL);
        if (hl_vn.population() != 14311092552051693ULL) {
            record_fail("HashLife: vn-ot:942 @ 10^8",
                        "pop=" + std::to_string(hl_vn.population()) + " expected=14311092552051693");
        } else {
            record_pass("HashLife: vn-ot:942 @ 10^8", "pop=14311092552051693");
        }

        // R-pentomino @ 1,103 gens (exact pop = 116)
        BitGrid rpent(64, 64);
        rpent.stamp_rle(RPENTOMINO_RLE, 30, 30);
        HashLifeEngine hl_rp(gol);
        hl_rp.load_from_grid(rpent);
        hl_rp.advance(1103ULL);
        if (hl_rp.population() != 116ULL) {
            record_fail("HashLife: R-pentomino @ 1,103 gens",
                        "pop=" + std::to_string(hl_rp.population()) + " expected=116");
        } else {
            record_pass("HashLife: R-pentomino @ 1,103 gens", "pop=116");
        }

        // Chaotic dense 64x64 soup embedded in 256x256 Zero-boundary grid (s=32, 64) for GoL & Rand512
        for (const auto& [lbl, r] : std::vector<std::pair<std::string, Rule>>{{"GoL", gol}, {"Rand512", rand512}}) {
            BitGrid init(256, 256);
            BitGrid patch(64, 64);
            patch.randomize(lbl == "GoL" ? 8801 : 8802, 0.35);
            for (uint32_t y = 0; y < 64; ++y)
                for (uint32_t x = 0; x < 64; ++x)
                    if (patch.get(x, y)) init.set(x + 96, y + 96, 1);

            int before_fail = g_fail;
            for (uint64_t st : {32ULL, 64ULL}) {
                BitGrid ref = init;
                cpu_run_reference(r, ref, st, BoundaryMode::Zero);
                HashLifeEngine hl(r);
                hl.load_from_grid(init);
                hl.advance(st);
                BitGrid got(256, 256);
                hl.export_to_grid(got, 0, 0);
                if (!ref.equals(got) || hl.population() != ref.popcount()) {
                    record_fail("HashLife chaotic 64x64 " + lbl + " s=" + std::to_string(st),
                                diff_bitgrids(ref, got));
                } else {
                    ++g_pass;
                }
            }
            if (g_fail == before_fail) {
                record_pass("HashLife chaotic 64x64 soup vs Ref: " + lbl, "steps {32, 64}");
            }
        }
    }
}

// ============================================================================
// 5. Multi-State (k=3, k=4, k=8) Tests
// ============================================================================
void test_multistate() {
    std::cout << "\n=== 5. Multi-State (k=3, k=4, k=8) Tests ===\n";

    struct MsCase {
        std::string name;
        Rule rule;
    };
    std::vector<MsCase> cases = {
        {"k=3 totalistic (1599)", Rule::parse("{1599, {3, 1}, {1, 1}}")},
        {"k=4 unit Moore", Rule::parse("{123456789012345, {4, 1}, {1, 1}}")},
        {"k=3 weighted 3x3 Moore", Rule::parse("{9876543210, {3, {{1,1,1},{1,2,1},{1,1,1}}}}")},
        {"k=4 weighted VN+center2", Rule::parse("{123456789012345, {4, {{0,1,0},{1,2,1},{0,1,0}}}}")},
        {"k=8 weighted Moore", Rule::parse("{98765432109876543210987654321, {8, {{1,1,1},{1,2,1},{1,1,1}}}}")},
    };

    struct GridSpec { uint32_t w, h; uint64_t steps; };
    std::vector<GridSpec> grids = {
        {19, 23, 1},
        {19, 23, 7},
        {100, 77, 17},
        {256, 256, 32},
        {512, 512, 33},
        {515, 259, 25},
    };

    uint64_t seed = 5001;
    for (const auto& mc : cases) {
        int before_fail = g_fail;
        for (BoundaryMode bm : {BoundaryMode::Toroidal, BoundaryMode::Zero}) {
            for (const auto& gs : grids) {
                ByteGrid init(gs.w, gs.h, mc.rule.num_states);
                init.randomize(seed++);

                // Scalar reference
                ByteGrid ref = init;
                ByteGrid tmp(gs.w, gs.h, mc.rule.num_states);
                for (uint64_t s = 0; s < gs.steps; ++s) {
                    multistate_step_reference(mc.rule, ref, tmp, bm);
                    ref.swap(tmp);
                }

                // CPU NEON multi-state
                {
                    ByteGrid got = init;
                    multistate_run_cpu(mc.rule, got, gs.steps, bm);
                    if (!ref.equals(got)) {
                        record_fail("MultiState CPU " + mc.name + " " + std::to_string(gs.w) + "x" +
                                    std::to_string(gs.h) + " s=" + std::to_string(gs.steps) + " " + boundary_name(bm),
                                    diff_bytegrids(ref, got));
                    } else {
                        ++g_pass;
                    }
                }

                // Metal GPU multi-state
                if (metal_is_available()) {
                    ByteGrid got = init;
                    multistate_run_metal(mc.rule, got, gs.steps, bm);
                    if (!ref.equals(got)) {
                        record_fail("MultiState Metal " + mc.name + " " + std::to_string(gs.w) + "x" +
                                    std::to_string(gs.h) + " s=" + std::to_string(gs.steps) + " " + boundary_name(bm),
                                    diff_bytegrids(ref, got));
                    } else {
                        ++g_pass;
                    }
                }
            }
        }
        if (g_fail == before_fail) {
            record_pass("MultiState CPU & Metal vs Ref: " + mc.name,
                        "Toroidal & Zero across 19x23, 100x77, 256x256, 512x512, 515x259");
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--stop-on-fail") g_stop_on_fail = true;
        else if (arg == "--filter" && i + 1 < argc) g_filter = argv[++i];
    }

    auto t0 = std::chrono::steady_clock::now();
    std::cout << "================================================================\n";
    std::cout << "  Super-Fast Cellular Automata — Exhaustive Verification Suite\n";
    std::cout << "================================================================\n";
    std::cout << hardware_info_string() << "\n";

    if (should_run("parser"))     test_rule_parser();
    if (should_run("synth"))      test_circuit_synthesizer();
    if (should_run("backend"))    test_cross_backend_equivalence();
    if (should_run("hashlife"))   test_hashlife();
    if (should_run("multistate")) test_multistate();

    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    std::cout << "\n================================================================\n";
    std::cout << "  SUMMARY: " << g_pass << " passed, " << g_fail << " failed ("
              << std::fixed << std::setprecision(2) << elapsed << "s)\n";
    std::cout << "================================================================\n";

    if (!g_failures.empty()) {
        std::cerr << "\nFailed checks (" << g_failures.size() << "):\n";
        for (size_t i = 0; i < std::min<size_t>(g_failures.size(), 50); ++i) {
            std::cerr << "  - " << g_failures[i].test_name << " -> " << g_failures[i].detail << "\n";
        }
        if (g_failures.size() > 50) {
            std::cerr << "  ... and " << (g_failures.size() - 50) << " more.\n";
        }
        return 1;
    }
    return 0;
}
