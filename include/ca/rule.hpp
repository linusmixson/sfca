// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ca {

// Structural classification of any 2-state 3x3 cellular automaton rule.
// Ordered from fastest/most-specialized to most-general.
enum class RuleClass {
    Constant0,          // Always 0
    Constant1,          // Always 1
    Identity,           // Always C (or ~C handled by General/SingleVar)
    VnTotalistic,       // Depends only on N+W+C+E+S (6-bit code)
    VnOuterTotalistic,  // Depends only on (C, N+W+E+S) (10-bit code)
    VnGeneral,          // Arbitrary 5-neighbor von Neumann (32-bit table)
    MooreTotalistic,    // Depends only on sum of all 9 cells (10-bit code)
    MooreOuterTotalistic, // Depends only on (C, sum of 8 outer neighbors) (18-bit code)
    MooreGeneral,       // Arbitrary 9-neighbor Moore (512-bit table)
    MultiState          // k > 2 states (up to 256 states)
};

const char* rule_class_name(RuleClass rc);

// Universal 2D Cellular Automaton Rule representation.
//
// For k == 2 (binary 2D CA), EVERY 3x3 rule (totalistic, outer-totalistic,
// von Neumann, weighted matrix, Life-like B/S, or arbitrary 512-bit Wolfram)
// is represented canonically as a 512-bit truth table `table[8]`, where
// neighborhood bits follow Wolfram's row-major convention:
//   bit 8 (256): NW   bit 7 (128): N   bit 6 (64): NE
//   bit 5 (32):  W    bit 4 (16):  C   bit 3 (8):  E
//   bit 2 (4):   SW   bit 1 (2):   S   bit 0 (1):  SE
//
// For k > 2 (multi-state 2D CA), supports Wolfram weighted-sum rules:
//   next_state = lut[sum_{i,j} weights[i][j] * cell(i,j)]
struct Rule {
    uint32_t num_states = 2;
    RuleClass rule_class = RuleClass::MooreOuterTotalistic;
    std::string spec;        // Original user specification
    std::string canonical;   // Canonical description

    // Binary (k == 2) canonical 512-bit truth table
    std::array<uint64_t, 8> table{};

    // Extracted specialized codes (valid when matching rule_class)
    uint32_t code = 0;       // 6-bit / 10-bit / 18-bit / 32-bit compact code

    // Multi-state (k > 2) weighted-sum representation
    // weights[dy+1][dx+1] for dy,dx in {-1, 0, +1}
    std::array<std::array<int32_t, 3>, 3> weights{};
    int32_t max_weighted_sum = 0;
    std::vector<uint8_t> multistate_lut; // size = max_weighted_sum + 1

    // Quick evaluators
    inline uint8_t eval_binary(uint32_t idx9) const {
        return static_cast<uint8_t>((table[idx9 >> 6] >> (idx9 & 63)) & 1ULL);
    }

    inline uint8_t eval_binary_cells(
        uint8_t nw, uint8_t n, uint8_t ne,
        uint8_t w,  uint8_t c, uint8_t e,
        uint8_t sw, uint8_t s, uint8_t se) const {
        uint32_t idx = (uint32_t(nw) << 8) | (uint32_t(n) << 7) | (uint32_t(ne) << 6) |
                       (uint32_t(w)  << 5) | (uint32_t(c) << 4) | (uint32_t(e)  << 3) |
                       (uint32_t(sw) << 2) | (uint32_t(s) << 1) |  uint32_t(se);
        return eval_binary(idx);
    }

    inline uint8_t eval_multistate(
        uint8_t nw, uint8_t n, uint8_t ne,
        uint8_t w,  uint8_t c, uint8_t e,
        uint8_t sw, uint8_t s, uint8_t se) const {
        int32_t sum = weights[0][0]*nw + weights[0][1]*n + weights[0][2]*ne +
                      weights[1][0]*w  + weights[1][1]*c + weights[1][2]*e  +
                      weights[2][0]*sw + weights[2][1]*s + weights[2][2]*se;
        if (sum < 0 || sum >= (int32_t)multistate_lut.size()) return 0;
        return multistate_lut[sum];
    }

    // Unique 64-bit hash for shader/JIT caching
    uint64_t hash64() const;

    // Parse any Wolfram 2D rule notation:
    //   - "224" or "ot:224" or "B3/S23" (Outer-totalistic Moore)
    //   - "tot:738" (Totalistic Moore)
    //   - "vn-ot:942" (Outer-totalistic von Neumann)
    //   - "vn-tot:42" (Totalistic von Neumann)
    //   - "vn:123456789" (General 5-neighbor von Neumann, 32-bit)
    //   - "moore:0x..." or "moore:<decimal>" (General 9-neighbor Moore, 512-bit)
    //   - Wolfram Language tuple syntax:
    //       "{224, {2, {{2,2,2},{2,1,2},{2,2,2}}}}"
    //       "{942, {2, {{0,2,0},{2,1,2},{0,2,0}}}}"
    //       "{738, {2, 1}, {1, 1}}"
    //       "{code, {k, 1}, {1, 1}}"
    //       "{code, {k, {{w00,w01,w02},{w10,w11,w12},{w20,w21,w22}}}}"
    //       "{rule512, 2, {1, 1}}"
    //       "{rule32, 2, \"VonNeumann\"}"
    //   - Named presets: "life", "gol", "highlife", "seeds", "daynight",
    //                    "anneal", "maze", "replicator", "vn942", "briansbrain"
    static Rule parse(const std::string& spec);

    // Construct directly from a 512-bit truth table and auto-classify
    static Rule from_table512(const std::array<uint64_t, 8>& tbl, const std::string& label = "");

    // Construct outer-totalistic Moore from 18-bit Wolfram code
    static Rule from_moore_outer_totalistic(uint32_t code);

    // Construct totalistic Moore from 10-bit Wolfram code
    static Rule from_moore_totalistic(uint32_t code);

    // Construct outer-totalistic von Neumann from 10-bit Wolfram code
    static Rule from_vn_outer_totalistic(uint32_t code);

    // Construct totalistic von Neumann from 6-bit Wolfram code
    static Rule from_vn_totalistic(uint32_t code);

    // Construct general 5-neighbor von Neumann from 32-bit Wolfram code
    static Rule from_vn_general(uint32_t code);

    // Re-run structural classification on table[8]
    void classify_binary();

    // Format 512-bit table as hex string
    std::string table_hex() const;
};

} // namespace ca
