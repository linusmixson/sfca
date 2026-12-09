// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#pragma once

#include "ca/rule.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ca {

enum class TargetArch {
    ARM64,    // 1-op EOR3, BSL, BCAX, BIC (ANDN)
    MetalGPU  // 32-bit binary ops + fused XOR3
};

enum class GateOp : uint8_t {
    Input,   // Refers to circuit input index a
    Const0,  // All-0 word
    Const1,  // All-1 word
    Not,     // ~a
    And,     // a & b
    Or,      // a | b
    Xor,     // a ^ b
    AndNot,  // a & ~b  (ARM64 BIC)
    OrNot,   // a | ~b  (ARM64 ORN)
    Xor3,    // a ^ b ^ c (ARM64 EOR3)
    Bsl,     // (a & b) | (~a & c)  (ARM64 BSL: a=sel, b=if1, c=if0)
    Bcax     // a ^ (b & ~c) (ARM64 BCAX)
};

struct Gate {
    GateOp op = GateOp::Const0;
    int32_t a = -1;
    int32_t b = -1;
    int32_t c = -1;
};

// Describes what inputs the synthesized circuit expects:
//   - OuterTotalisticCSA: 5 inputs = {ca1, t1, ca0, b0, c} where outer_sum = 4*ca1 + 2*t1 + 2*ca0 + b0
//   - TotalisticCSA:      4 inputs = {ca1, t1, ca0, b0}    where total_sum = 4*ca1 + 2*t1 + 2*ca0 + b0
//   - VnOuterCount:       4 inputs = {b2, b1, b0, c}       where vn_outer  = 4*b2 + 2*b1 + b0
//   - VnTotalCount:       3 inputs = {b2, b1, b0}          where vn_total  = 4*b2 + 2*b1 + b0
//   - VnDirect5:          5 inputs = {n, w, c, e, s}
//   - MooreDirect9:       9 inputs = {nw, n, ne, w, c, e, sw, s, se}
enum class CircuitInputKind {
    Constant,
    OuterTotalisticCSA,
    TotalisticCSA,
    VnOuterCount,
    VnTotalCount,
    VnDirect5,
    MooreDirect9
};

struct SynthesizedCircuit {
    RuleClass rule_class = RuleClass::MooreGeneral;
    CircuitInputKind input_kind = CircuitInputKind::MooreDirect9;
    std::vector<std::string> input_names;
    std::vector<Gate> gates;
    int32_t output_node = -1;
    uint32_t op_count = 0;
    uint32_t estimated_cost = 0;
    std::string strategy_name;

    // Emit the circuit body assigning `return <expr>;` (given named input variables of type `type_name`).
    std::string emit_msl_body(const std::string& type_name) const;
    std::string emit_c_u64_body() const;
    std::string emit_c_neon_body() const;
    std::string emit_c_sme2_body() const;

    // Evaluate circuit on 64-bit bit-sliced inputs (for verification / interpreter fallback)
    uint64_t eval_u64(const uint64_t* inputs) const;
};

// Synthesize the lowest-cost bit-parallel circuit for `rule` targeting `arch`,
// exhaustively verified across all 512 neighborhood configurations!
SynthesizedCircuit synthesize_rule(const Rule& rule, TargetArch arch);

// Verify a synthesized circuit against all 512 entries of `rule.table`. Throws on mismatch.
void verify_circuit_512(const Rule& rule, const SynthesizedCircuit& circuit);

} // namespace ca
