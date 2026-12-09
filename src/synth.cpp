// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#include "ca/synth.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ca {

namespace {

// ============================================================================
// Cost Model & Circuit IR Builder with CSE, Algebraic Folding & DCE
// ============================================================================

inline bool is_logic_op(GateOp op) {
    return op != GateOp::Input && op != GateOp::Const0 && op != GateOp::Const1;
}

inline uint32_t arm64_neon_weight(GateOp op) {
    switch (op) {
        case GateOp::Input:
        case GateOp::Const0:
        case GateOp::Const1:
            return 0u;
        case GateOp::Not:
        case GateOp::And:
        case GateOp::Or:
        case GateOp::Xor:
        case GateOp::AndNot:
        case GateOp::OrNot:
        case GateOp::Bsl:
            return 10u; // 4-pipe on Apple M5 Pro NEON (~10.1 Gvec-ops/s)
        case GateOp::Bcax:
            return 12u; // ~8.90 Gvec-ops/s on Apple M5 Pro NEON
        case GateOp::Xor3:
            return 14u; // 3-pipe on Apple M5 Pro NEON (~7.51 Gvec-ops/s)
    }
    return 10u;
}

inline int agx_cycle_weight(GateOp op) {
    switch (op) {
        case GateOp::Not: case GateOp::And: case GateOp::Or: case GateOp::Xor:
        case GateOp::AndNot: case GateOp::OrNot: return 10;
        case GateOp::Xor3: return 13;
        case GateOp::Bcax: return 16;
        case GateOp::Bsl:  return 24;
        default: return 0;
    }
}

inline uint32_t pipe_weight(GateOp op, TargetArch arch) {
    return (arch == TargetArch::ARM64)
        ? arm64_neon_weight(op)
        : static_cast<uint32_t>(agx_cycle_weight(op));
}

inline uint32_t circuit_pipe_cost(const SynthesizedCircuit& c, TargetArch arch) {
    uint32_t total = 0;
    for (const auto& g : c.gates) {
        if (is_logic_op(g.op)) total += pipe_weight(g.op, arch);
    }
    return total;
}

inline uint32_t gate_cost(GateOp op, TargetArch arch) {
    switch (op) {
        case GateOp::Input:
        case GateOp::Const0:
        case GateOp::Const1:
            return 0;
        case GateOp::Not:
        case GateOp::And:
        case GateOp::Or:
        case GateOp::Xor:
        case GateOp::Xor3:
            return 1;
        case GateOp::AndNot:
        case GateOp::OrNot:
            // Both ARM64 (BIC/ORN) and Apple Silicon AGX GPU (4-bit LUT bitop) execute a&~b and a|~b in 1 cycle.
            return 1u;
        case GateOp::Bcax:
            // ARM64 BCAX is 1 instruction; Apple M5 Pro AGX executes a^(b&~c) as 1 fused 3-input bitop (~1.5x).
            return 1u;
        case GateOp::Bsl:
            return (arch == TargetArch::ARM64) ? 1u : 3u;
    }
    return 1;
}

struct GateKey {
    GateOp op;
    int32_t a;
    int32_t b;
    int32_t c;
    bool operator==(const GateKey& o) const = default;
};

struct GateKeyHash {
    size_t operator()(const GateKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.op);
        h = h * 0x9e3779b97f4a7c15ULL ^ static_cast<uint32_t>(k.a + 17);
        h = h * 0xbf58476d1ce4e5b9ULL ^ static_cast<uint32_t>(k.b + 31);
        h = h * 0x94d049bb133111ebULL ^ static_cast<uint32_t>(k.c + 53);
        return static_cast<size_t>(h ^ (h >> 32));
    }
};

class CircuitBuilder {
public:
    TargetArch arch;
    std::vector<Gate> gates;
    std::unordered_map<GateKey, int32_t, GateKeyHash> cse;
    int32_t c0_id = -1;
    int32_t c1_id = -1;
    std::vector<int32_t> input_ids;

    explicit CircuitBuilder(TargetArch a, int num_inputs) : arch(a) {
        input_ids.reserve(num_inputs);
        for (int i = 0; i < num_inputs; ++i) {
            input_ids.push_back(add_raw(GateOp::Input, i, -1, -1));
        }
    }

    int32_t inp(int idx) const { return input_ids[idx]; }

    int32_t const0() {
        if (c0_id < 0) c0_id = add_raw(GateOp::Const0, -1, -1, -1);
        return c0_id;
    }

    int32_t const1() {
        if (c1_id < 0) c1_id = add_raw(GateOp::Const1, -1, -1, -1);
        return c1_id;
    }

    bool is_c0(int32_t x) const { return x >= 0 && gates[x].op == GateOp::Const0; }
    bool is_c1(int32_t x) const { return x >= 0 && gates[x].op == GateOp::Const1; }
    bool is_not(int32_t x) const { return x >= 0 && gates[x].op == GateOp::Not; }
    bool is_complement(int32_t x, int32_t y) const {
        return (is_not(x) && gates[x].a == y) || (is_not(y) && gates[y].a == x);
    }

    int32_t add_raw(GateOp op, int32_t a, int32_t b, int32_t c) {
        GateKey k{op, a, b, c};
        auto it = cse.find(k);
        if (it != cse.end()) return it->second;
        int32_t id = static_cast<int32_t>(gates.size());
        gates.push_back(Gate{op, a, b, c});
        cse.emplace(k, id);
        return id;
    }

    int32_t mk_not(int32_t a) {
        if (is_c0(a)) return const1();
        if (is_c1(a)) return const0();
        if (is_not(a)) return gates[a].a;
        if (gates[a].op == GateOp::AndNot) return mk_ornot(gates[a].b, gates[a].a);
        if (gates[a].op == GateOp::OrNot)  return mk_andnot(gates[a].b, gates[a].a);
        return add_raw(GateOp::Not, a, -1, -1);
    }

    int32_t mk_and(int32_t a, int32_t b) {
        if (is_c0(a) || is_c0(b)) return const0();
        if (is_c1(a)) return b;
        if (is_c1(b)) return a;
        if (a == b) return a;
        if (is_complement(a, b)) return const0();
        if (is_not(b) && !is_not(a)) return mk_andnot(a, gates[b].a);
        if (is_not(a) && !is_not(b)) return mk_andnot(b, gates[a].a);
        if (a > b) std::swap(a, b);
        return add_raw(GateOp::And, a, b, -1);
    }

    int32_t mk_or(int32_t a, int32_t b) {
        if (is_c1(a) || is_c1(b)) return const1();
        if (is_c0(a)) return b;
        if (is_c0(b)) return a;
        if (a == b) return a;
        if (is_complement(a, b)) return const1();
        if (is_not(b) && !is_not(a)) return mk_ornot(a, gates[b].a);
        if (is_not(a) && !is_not(b)) return mk_ornot(b, gates[a].a);
        if (a > b) std::swap(a, b);
        return add_raw(GateOp::Or, a, b, -1);
    }

    int32_t mk_andnot(int32_t a, int32_t b) {
        // Computes a & ~b (1-cycle BIC on ARM64, 1-cycle bitop on Apple AGX GPU)
        if (is_c0(a) || is_c1(b)) return const0();
        if (is_c0(b)) return a;
        if (is_c1(a)) return mk_not(b);
        if (a == b) return const0();
        if (is_not(b)) return mk_and(a, gates[b].a);
        if (is_complement(a, b)) return a; // ~b & ~b = ~b = a
        return add_raw(GateOp::AndNot, a, b, -1);
    }

    int32_t mk_ornot(int32_t a, int32_t b) {
        // Computes a | ~b (1-cycle ORN on ARM64, 1-cycle bitop on Apple AGX GPU)
        if (is_c1(a) || is_c0(b)) return const1();
        if (is_c1(b)) return a;
        if (is_c0(a)) return mk_not(b);
        if (a == b) return const1();
        if (is_not(b)) return mk_or(a, gates[b].a);
        if (is_complement(a, b)) return a;
        return add_raw(GateOp::OrNot, a, b, -1);
    }

    int32_t mk_xor(int32_t a, int32_t b) {
        if (is_c0(a)) return b;
        if (is_c0(b)) return a;
        if (is_c1(a)) return mk_not(b);
        if (is_c1(b)) return mk_not(a);
        if (a == b) return const0();
        if (is_complement(a, b)) return const1();
        if (is_not(a) && is_not(b)) return mk_xor(gates[a].a, gates[b].a);
        if (a > b) std::swap(a, b);
        return add_raw(GateOp::Xor, a, b, -1);
    }

    int32_t mk_xor3(int32_t a, int32_t b, int32_t c) {
        // Fold constants and cancellations
        if (is_c0(a)) return mk_xor(b, c);
        if (is_c0(b)) return mk_xor(a, c);
        if (is_c0(c)) return mk_xor(a, b);
        if (is_c1(a)) return mk_not(mk_xor(b, c));
        if (is_c1(b)) return mk_not(mk_xor(a, c));
        if (is_c1(c)) return mk_not(mk_xor(a, b));
        if (a == b) return c;
        if (a == c) return b;
        if (b == c) return a;
        if (is_complement(a, b)) return mk_not(c);
        if (is_complement(a, c)) return mk_not(b);
        if (is_complement(b, c)) return mk_not(a);

        // Cancel pairs of Not (preserving a single shared Not inside Xor3 avoids emitting redundant outer Not!)
        bool na = is_not(a), nb = is_not(b), nc = is_not(c);
        if (na && nb) {
            a = gates[a].a;
            b = gates[b].a;
        } else if (na && nc) {
            a = gates[a].a;
            c = gates[c].a;
        } else if (nb && nc) {
            b = gates[b].a;
            c = gates[c].a;
        }
        if (a == b) return c;
        if (a == c) return b;
        if (b == c) return a;
        if (is_complement(a, b)) return mk_not(c);
        if (is_complement(a, c)) return mk_not(b);
        if (is_complement(b, c)) return mk_not(a);

        int32_t arr[3] = {a, b, c};
        std::sort(arr, arr + 3);
        return add_raw(GateOp::Xor3, arr[0], arr[1], arr[2]);
    }

    int32_t mk_bsl(int32_t sel, int32_t if1, int32_t if0) {
        // Computes (sel & if1) | (~sel & if0)
        if (is_c1(sel)) return if1;
        if (is_c0(sel)) return if0;
        if (if1 == if0) return if1;
        if (is_c1(if1) && is_c0(if0)) return sel;
        if (is_c0(if1) && is_c1(if0)) return mk_not(sel);
        if (is_c1(if1)) return mk_or(sel, if0);
        if (is_c0(if1)) return mk_andnot(if0, sel);
        if (is_c0(if0)) return mk_and(sel, if1);
        if (is_c1(if0)) return mk_ornot(if1, sel);
        if (sel == if1) return mk_or(sel, if0);
        if (sel == if0) return mk_and(sel, if1);
        if (is_complement(if1, if0)) {
            // (sel & if1) | (~sel & ~if1) = ~(sel ^ if1) = sel ^ if0
            if (is_not(if1) && gates[if1].a == if0) return mk_xor(sel, if0);
            return mk_not(mk_xor(sel, if1));
        }
        if (is_not(sel)) return mk_bsl(gates[sel].a, if0, if1);
        if (arch == TargetArch::MetalGPU) {
            // On Apple AGX GPU, AndNot is 1 cycle, so (sel & if1) | (if0 & ~sel) = 3 ops with no separate ~sel!
            return mk_or(mk_and(sel, if1), mk_andnot(if0, sel));
        }
        return add_raw(GateOp::Bsl, sel, if1, if0);
    }

    int32_t mk_bcax(int32_t a, int32_t b, int32_t c) {
        // Computes a ^ (b & ~c) (1-op on ARM64 & fused 3-in bitop on Apple M5 Pro AGX GPU)
        if (is_c0(a)) return mk_andnot(b, c);
        if (is_c0(b) || is_c1(c)) return a;
        if (is_c0(c)) return mk_xor(a, b);
        if (b == c) return a;
        if (a == b) return mk_and(a, c);
        return add_raw(GateOp::Bcax, a, b, c);
    }

    int32_t mk_xor_many(const std::vector<int32_t>& terms) {
        std::vector<int32_t> cur;
        cur.reserve(terms.size());
        for (int32_t t : terms) {
            if (!is_c0(t)) cur.push_back(t);
        }
        if (cur.empty()) return const0();
        while (cur.size() > 1) {
            std::vector<int32_t> next;
            next.reserve((cur.size() + 2) / 3);
            size_t i = 0;
            while (i + 3 <= cur.size()) {
                next.push_back(mk_xor3(cur[i], cur[i + 1], cur[i + 2]));
                i += 3;
            }
            if (i + 2 == cur.size()) {
                next.push_back(mk_xor(cur[i], cur[i + 1]));
            } else if (i + 1 == cur.size()) {
                next.push_back(cur[i]);
            }
            cur = std::move(next);
        }
        return cur[0];
    }

    int32_t mk_or_many(const std::vector<int32_t>& terms) {
        std::vector<int32_t> cur;
        cur.reserve(terms.size());
        for (int32_t t : terms) {
            if (is_c1(t)) return const1();
            if (!is_c0(t)) cur.push_back(t);
        }
        if (cur.empty()) return const0();
        while (cur.size() > 1) {
            std::vector<int32_t> next;
            next.reserve((cur.size() + 1) / 2);
            for (size_t i = 0; i < cur.size(); i += 2) {
                if (i + 1 < cur.size()) next.push_back(mk_or(cur[i], cur[i + 1]));
                else next.push_back(cur[i]);
            }
            cur = std::move(next);
        }
        return cur[0];
    }

    int32_t mk_and_many(const std::vector<int32_t>& terms) {
        std::vector<int32_t> cur;
        cur.reserve(terms.size());
        for (int32_t t : terms) {
            if (is_c0(t)) return const0();
            if (!is_c1(t)) cur.push_back(t);
        }
        if (cur.empty()) return const1();
        while (cur.size() > 1) {
            std::vector<int32_t> next;
            next.reserve((cur.size() + 1) / 2);
            for (size_t i = 0; i < cur.size(); i += 2) {
                if (i + 1 < cur.size()) next.push_back(mk_and(cur[i], cur[i + 1]));
                else next.push_back(cur[i]);
            }
            cur = std::move(next);
        }
        return cur[0];
    }
};

// Optimize DAG: fuse Xor+Xor -> Xor3, Xor+AndNot -> Bcax (ARM64), Or(And, AndNot) -> Bsl (ARM64),
// De Morgan / complement folding, CSE, and DCE compaction.
SynthesizedCircuit finalize_circuit(
    const CircuitBuilder& cb,
    int32_t root,
    RuleClass rc,
    CircuitInputKind ik,
    const std::vector<std::string>& in_names,
    const std::string& strategy_name) {

    // Iterative fusion + DCE pass
    std::vector<Gate> cur_gates = cb.gates;
    int32_t cur_root = root;

    auto compute_fanout = [](const std::vector<Gate>& gs, int32_t rt) {
        std::vector<uint32_t> fo(gs.size(), 0);
        if (rt >= 0) fo[rt]++;
        for (const auto& g : gs) {
            if (g.op == GateOp::Input || g.op == GateOp::Const0 || g.op == GateOp::Const1) continue;
            if (g.a >= 0) fo[g.a]++;
            if (g.b >= 0) fo[g.b]++;
            if (g.c >= 0) fo[g.c]++;
        }
        return fo;
    };

    auto compact_dce = [&](std::vector<Gate>& gs, int32_t& rt) {
        std::vector<uint8_t> live(gs.size(), 0);
        std::vector<int32_t> stack;
        if (rt >= 0) {
            live[rt] = 1;
            stack.push_back(rt);
        }
        while (!stack.empty()) {
            int32_t u = stack.back();
            stack.pop_back();
            const Gate& g = gs[u];
            if (g.op == GateOp::Input || g.op == GateOp::Const0 || g.op == GateOp::Const1) continue;
            int32_t kids[3] = {g.a, g.b, g.c};
            for (int32_t k : kids) {
                if (k >= 0 && !live[k]) {
                    live[k] = 1;
                    stack.push_back(k);
                }
            }
        }
        std::vector<int32_t> remap(gs.size(), -1);
        std::vector<Gate> ng;
        ng.reserve(gs.size());
        for (size_t i = 0; i < gs.size(); ++i) {
            if (!live[i]) continue;
            Gate g = gs[i];
            if (g.op != GateOp::Input && g.op != GateOp::Const0 && g.op != GateOp::Const1) {
                if (g.a >= 0) g.a = remap[g.a];
                if (g.b >= 0) g.b = remap[g.b];
                if (g.c >= 0) g.c = remap[g.c];
            }
            remap[i] = static_cast<int32_t>(ng.size());
            ng.push_back(g);
        }
        rt = (rt >= 0) ? remap[rt] : -1;
        gs = std::move(ng);
    };

    compact_dce(cur_gates, cur_root);

    // Up to 3 peephole fusion passes
    for (int pass = 0; pass < 3; ++pass) {
        auto fo = compute_fanout(cur_gates, cur_root);
        bool changed = false;

        for (size_t i = 0; i < cur_gates.size(); ++i) {
            Gate& g = cur_gates[i];
            if (g.op == GateOp::Xor) {
                // Fuse Xor(Xor(x, y), z) -> Xor3(x, y, z) when inner Xor has fanout 1
                if (cur_gates[g.a].op == GateOp::Xor && fo[g.a] == 1) {
                    int32_t x = cur_gates[g.a].a, y = cur_gates[g.a].b, z = g.b;
                    g = Gate{GateOp::Xor3, x, y, z};
                    changed = true;
                } else if (cur_gates[g.b].op == GateOp::Xor && fo[g.b] == 1) {
                    int32_t x = cur_gates[g.b].a, y = cur_gates[g.b].b, z = g.a;
                    g = Gate{GateOp::Xor3, x, y, z};
                    changed = true;
                } else {
                    // Fuse Xor(x, AndNot(y, z)) -> Bcax(x, y, z) on both ARM64 and Apple M5 Pro AGX GPU
                    if (cur_gates[g.b].op == GateOp::AndNot && fo[g.b] == 1) {
                        g = Gate{GateOp::Bcax, g.a, cur_gates[g.b].a, cur_gates[g.b].b};
                        changed = true;
                    } else if (cur_gates[g.a].op == GateOp::AndNot && fo[g.a] == 1) {
                        g = Gate{GateOp::Bcax, g.b, cur_gates[g.a].a, cur_gates[g.a].b};
                        changed = true;
                    }
                }
            } else if (g.op == GateOp::Or) {
                if (cb.arch == TargetArch::ARM64) {
                    // Fuse Or(And(s, b), AndNot(c, s)) -> Bsl(s, b, c)
                    const Gate& ga = cur_gates[g.a];
                    const Gate& gb = cur_gates[g.b];
                    if (ga.op == GateOp::And && gb.op == GateOp::AndNot && fo[g.a] == 1 && fo[g.b] == 1) {
                        if (ga.a == gb.b) {
                            g = Gate{GateOp::Bsl, ga.a, ga.b, gb.a};
                            changed = true;
                        } else if (ga.b == gb.b) {
                            g = Gate{GateOp::Bsl, ga.b, ga.a, gb.a};
                            changed = true;
                        }
                    } else if (gb.op == GateOp::And && ga.op == GateOp::AndNot && fo[g.a] == 1 && fo[g.b] == 1) {
                        if (gb.a == ga.b) {
                            g = Gate{GateOp::Bsl, gb.a, gb.b, ga.a};
                            changed = true;
                        } else if (gb.b == ga.b) {
                            g = Gate{GateOp::Bsl, gb.b, gb.a, ga.a};
                            changed = true;
                        }
                    }
                }
                if (g.op == GateOp::Or) {
                    if (cur_gates[g.b].op == GateOp::Not) {
                        g = Gate{GateOp::OrNot, g.a, cur_gates[g.b].a, -1};
                        changed = true;
                    } else if (cur_gates[g.a].op == GateOp::Not) {
                        g = Gate{GateOp::OrNot, g.b, cur_gates[g.a].a, -1};
                        changed = true;
                    }
                }
            } else if (g.op == GateOp::And) {
                if (cur_gates[g.b].op == GateOp::Not) {
                    g = Gate{GateOp::AndNot, g.a, cur_gates[g.b].a, -1};
                    changed = true;
                } else if (cur_gates[g.a].op == GateOp::Not) {
                    g = Gate{GateOp::AndNot, g.b, cur_gates[g.a].a, -1};
                    changed = true;
                }
            } else if (g.op == GateOp::Not) {
                const Gate& ga = cur_gates[g.a];
                if (ga.op == GateOp::AndNot) {
                    g = Gate{GateOp::OrNot, ga.b, ga.a, -1};
                    changed = true;
                } else if (ga.op == GateOp::OrNot) {
                    g = Gate{GateOp::AndNot, ga.b, ga.a, -1};
                    changed = true;
                } else if ((ga.op == GateOp::Xor || ga.op == GateOp::Xor3) && fo[g.a] == 1) {
                    // Absorb Not into a fanout-1 AndNot/OrNot child of Xor/Xor3!
                    int32_t kids[3] = {ga.a, ga.b, ga.c};
                    int nkids = (ga.op == GateOp::Xor3) ? 3 : 2;
                    for (int ki = 0; ki < nkids; ++ki) {
                        int32_t k = kids[ki];
                        if (k >= 0 && fo[k] == 1 &&
                            (cur_gates[k].op == GateOp::AndNot || cur_gates[k].op == GateOp::OrNot)) {
                            Gate& gk = cur_gates[k];
                            gk = Gate{(gk.op == GateOp::AndNot) ? GateOp::OrNot : GateOp::AndNot, gk.b, gk.a, -1};
                            g = ga;
                            changed = true;
                            break;
                        }
                    }
                }
            }
        }

        if (!changed) break;
        compact_dce(cur_gates, cur_root);
    }

    // Final CSE + canonicalization pass
    {
        CircuitBuilder clean(cb.arch, static_cast<int>(in_names.size()));
        std::vector<int32_t> map(cur_gates.size(), -1);
        for (size_t i = 0; i < cur_gates.size(); ++i) {
            const Gate& g = cur_gates[i];
            switch (g.op) {
                case GateOp::Input:  map[i] = clean.inp(g.a); break;
                case GateOp::Const0: map[i] = clean.const0(); break;
                case GateOp::Const1: map[i] = clean.const1(); break;
                case GateOp::Not:    map[i] = clean.mk_not(map[g.a]); break;
                case GateOp::And:    map[i] = clean.mk_and(map[g.a], map[g.b]); break;
                case GateOp::Or:     map[i] = clean.mk_or(map[g.a], map[g.b]); break;
                case GateOp::Xor:    map[i] = clean.mk_xor(map[g.a], map[g.b]); break;
                case GateOp::AndNot: map[i] = clean.mk_andnot(map[g.a], map[g.b]); break;
                case GateOp::OrNot:  map[i] = clean.mk_ornot(map[g.a], map[g.b]); break;
                case GateOp::Xor3:   map[i] = clean.mk_xor3(map[g.a], map[g.b], map[g.c]); break;
                case GateOp::Bsl:    map[i] = clean.mk_bsl(map[g.a], map[g.b], map[g.c]); break;
                case GateOp::Bcax:   map[i] = clean.mk_bcax(map[g.a], map[g.b], map[g.c]); break;
            }
        }
        cur_gates = std::move(clean.gates);
        cur_root = map[cur_root];
        compact_dce(cur_gates, cur_root);
    }

    SynthesizedCircuit out;
    out.rule_class = rc;
    out.input_kind = ik;
    out.input_names = in_names;
    out.gates = std::move(cur_gates);
    out.output_node = cur_root;
    out.strategy_name = strategy_name;
    out.op_count = 0;
    out.estimated_cost = 0;
    uint32_t pipe_sum = 0;
    for (const auto& g : out.gates) {
        if (is_logic_op(g.op)) {
            out.op_count++;
            out.estimated_cost += gate_cost(g.op, cb.arch);
            pipe_sum += pipe_weight(g.op, cb.arch);
        }
    }
    if (cb.arch == TargetArch::ARM64) {
        out.estimated_cost = (pipe_sum + 5u) / 10u;
    }
    return out;
}

inline bool is_better(const SynthesizedCircuit& cand, const SynthesizedCircuit& best, TargetArch arch) {
    if (best.output_node < 0) return true;
    if (arch == TargetArch::ARM64) {
        uint32_t cc = circuit_pipe_cost(cand, arch);
        uint32_t bc = circuit_pipe_cost(best, arch);
        if (cc != bc) return cc < bc;
        return cand.op_count < best.op_count;
    }
    if (cand.estimated_cost != best.estimated_cost) return cand.estimated_cost < best.estimated_cost;
    return cand.op_count < best.op_count;
}

// ============================================================================
// Small-n (n <= 5) Exact Synthesizers (with Don't-Care support!)
// Truth table convention: bit `m` of `on_mask` / `dc_mask` corresponds to
// assignment where input `i` (`0..n-1`) has value `(m >> i) & 1`.
// ============================================================================

struct SmallFunc {
    int n = 0;
    uint32_t on_mask = 0;  // 1 where output must be 1
    uint32_t dc_mask = 0;  // 1 where output is don't-care
    uint32_t all_mask = 0; // (1u << (1u << n)) - 1 (handles n=5 via uint64_t)
};

inline uint32_t mask_n(int n) {
    return (n == 5) ? 0xFFFFFFFFu : ((1u << (1u << n)) - 1u);
}

// --- Strategy 1A: Exact Quine-McCluskey + Exact Cover + Algebraic/XOR Factoring ---

struct Cube {
    uint8_t care = 0; // bit i = 1 if var i is present in cube
    uint8_t val = 0;  // bit i = 1 if positive literal, 0 if negated literal
    bool operator==(const Cube& o) const = default;
    bool operator<(const Cube& o) const {
        if (care != o.care) return care < o.care;
        return val < o.val;
    }
};

inline uint32_t cube_cover_mask(const Cube& c, int n) {
    uint32_t N = 1u << n;
    uint32_t m = 0;
    for (uint32_t x = 0; x < N; ++x) {
        if ((x & c.care) == (c.val & c.care)) m |= (1u << x);
    }
    return m;
}

std::vector<Cube> quine_mccluskey_min_cover(int n, uint32_t on_mask, uint32_t dc_mask) {
    const uint32_t all = mask_n(n);
    const uint32_t must_on = on_mask & ~dc_mask & all;
    const uint32_t allowed = (on_mask | dc_mask) & all;
    if (must_on == 0) return {};
    if (allowed == all) return {Cube{0, 0}};

    const uint32_t N = 1u << n;
    std::vector<Cube> cur;
    for (uint32_t x = 0; x < N; ++x) {
        if ((allowed >> x) & 1u) {
            cur.push_back(Cube{static_cast<uint8_t>((1u << n) - 1u), static_cast<uint8_t>(x)});
        }
    }

    std::vector<Cube> primes;
    while (!cur.empty()) {
        std::sort(cur.begin(), cur.end());
        cur.erase(std::unique(cur.begin(), cur.end()), cur.end());
        std::vector<bool> used(cur.size(), false);
        std::vector<Cube> next;
        for (size_t i = 0; i < cur.size(); ++i) {
            for (size_t j = i + 1; j < cur.size(); ++j) {
                if (cur[i].care != cur[j].care) continue;
                uint8_t diff = (cur[i].val ^ cur[j].val) & cur[i].care;
                if (diff != 0 && (diff & (diff - 1)) == 0) {
                    used[i] = true;
                    used[j] = true;
                    Cube merged{static_cast<uint8_t>(cur[i].care & ~diff),
                                static_cast<uint8_t>(cur[i].val & ~diff)};
                    next.push_back(merged);
                }
            }
        }
        for (size_t i = 0; i < cur.size(); ++i) {
            if (!used[i]) primes.push_back(cur[i]);
        }
        cur = std::move(next);
    }

    std::sort(primes.begin(), primes.end());
    primes.erase(std::unique(primes.begin(), primes.end()), primes.end());

    // Filter out primes that cover zero must_on minterms
    struct PrimeInfo {
        Cube cube;
        uint32_t cov;
        int lits;
    };
    std::vector<PrimeInfo> pinfo;
    for (const auto& p : primes) {
        uint32_t cov = cube_cover_mask(p, n) & must_on;
        if (cov != 0) {
            pinfo.push_back({p, cov, __builtin_popcount(p.care)});
        }
    }

    // Essential prime implicants first
    std::vector<Cube> chosen;
    uint32_t uncovered = must_on;
    bool progress = true;
    while (progress && uncovered != 0) {
        progress = false;
        for (uint32_t m = 0; m < N; ++m) {
            if (!((uncovered >> m) & 1u)) continue;
            int owner = -1;
            int count = 0;
            for (size_t i = 0; i < pinfo.size(); ++i) {
                if ((pinfo[i].cov >> m) & 1u) {
                    owner = static_cast<int>(i);
                    if (++count > 1) break;
                }
            }
            if (count == 1) {
                chosen.push_back(pinfo[owner].cube);
                uncovered &= ~pinfo[owner].cov;
                progress = true;
            }
        }
    }

    if (uncovered == 0) return chosen;

    // Exact branch-and-bound for remaining uncovered minterms
    std::vector<int> active;
    for (size_t i = 0; i < pinfo.size(); ++i) {
        if (pinfo[i].cov & uncovered) active.push_back(static_cast<int>(i));
    }
    // Sort by descending coverage, ascending literal count
    std::sort(active.begin(), active.end(), [&](int a, int b) {
        int ca = __builtin_popcount(pinfo[a].cov & uncovered);
        int cb = __builtin_popcount(pinfo[b].cov & uncovered);
        if (ca != cb) return ca > cb;
        return pinfo[a].lits < pinfo[b].lits;
    });

    int best_score = std::numeric_limits<int>::max();
    std::vector<int> best_pick;
    std::vector<int> cur_pick;
    int nodes_visited = 0;

    auto dfs = [&](auto&& self, uint32_t rem, int cur_score) -> void {
        if (cur_score >= best_score) return;
        if (rem == 0) {
            best_score = cur_score;
            best_pick = cur_pick;
            return;
        }
        if (++nodes_visited > 20000) return;

        // Pick the remaining minterm covered by fewest active primes (most constrained first)
        uint32_t best_m = 0;
        int min_deg = 1000;
        for (uint32_t m = 0; m < N; ++m) {
            if (!((rem >> m) & 1u)) continue;
            int deg = 0;
            for (int idx : active) {
                if ((pinfo[idx].cov >> m) & 1u) ++deg;
            }
            if (deg < min_deg) {
                min_deg = deg;
                best_m = m;
                if (deg <= 2) break;
            }
        }

        for (int idx : active) {
            if (!((pinfo[idx].cov >> best_m) & 1u)) continue;
            cur_pick.push_back(idx);
            self(self, rem & ~pinfo[idx].cov, cur_score + 10 + pinfo[idx].lits);
            cur_pick.pop_back();
        }
    };

    dfs(dfs, uncovered, 0);
    for (int idx : best_pick) chosen.push_back(pinfo[idx].cube);
    return chosen;
}

// Recursively factor a sum of cubes using common-literal extraction, XOR/XNOR detection, and cofactors!
int32_t emit_factored_cubes(CircuitBuilder& cb, int n, std::vector<Cube> cubes) {
    if (cubes.empty()) return cb.const0();
    for (const auto& c : cubes) {
        if (c.care == 0) return cb.const1();
    }
    std::sort(cubes.begin(), cubes.end());
    cubes.erase(std::unique(cubes.begin(), cubes.end()), cubes.end());

    // 1. Extract literals common to ALL cubes
    uint8_t common_care = cubes[0].care;
    uint8_t common_val = cubes[0].val;
    for (size_t i = 1; i < cubes.size(); ++i) {
        uint8_t same_lit = cubes[i].care & common_care & ~(cubes[i].val ^ common_val);
        common_care = same_lit;
    }
    if (common_care != 0) {
        std::vector<int32_t> lits;
        for (int v = 0; v < n; ++v) {
            if ((common_care >> v) & 1u) {
                lits.push_back(((common_val >> v) & 1u) ? cb.inp(v) : cb.mk_not(cb.inp(v)));
            }
        }
        std::vector<Cube> rest;
        rest.reserve(cubes.size());
        for (const auto& c : cubes) {
            rest.push_back(Cube{static_cast<uint8_t>(c.care & ~common_care),
                                static_cast<uint8_t>(c.val & ~common_care)});
        }
        int32_t sub = emit_factored_cubes(cb, n, std::move(rest));
        lits.push_back(sub);
        return cb.mk_and_many(lits);
    }

    if (cubes.size() == 1) {
        std::vector<int32_t> lits;
        for (int v = 0; v < n; ++v) {
            if ((cubes[0].care >> v) & 1u) {
                lits.push_back(((cubes[0].val >> v) & 1u) ? cb.inp(v) : cb.mk_not(cb.inp(v)));
            }
        }
        return cb.mk_and_many(lits);
    }

    // 2. Check for pure 2-variable XOR / XNOR factor across all cubes:
    //    e.g., every cube contains either (v1 & ~v2) or (~v1 & v2), and the remaining cube sets match!
    for (int v1 = 0; v1 < n; ++v1) {
        for (int v2 = v1 + 1; v2 < n; ++v2) {
            uint8_t mask2 = static_cast<uint8_t>((1u << v1) | (1u << v2));
            bool all_have_both = true;
            std::vector<Cube> p01, p10, p00, p11;
            for (const auto& c : cubes) {
                if ((c.care & mask2) != mask2) { all_have_both = false; break; }
                Cube rem{static_cast<uint8_t>(c.care & ~mask2), static_cast<uint8_t>(c.val & ~mask2)};
                bool b1 = (c.val >> v1) & 1u;
                bool b2 = (c.val >> v2) & 1u;
                if (b1 && !b2) p10.push_back(rem);
                else if (!b1 && b2) p01.push_back(rem);
                else if (b1 && b2) p11.push_back(rem);
                else p00.push_back(rem);
            }
            if (!all_have_both) continue;
            std::sort(p01.begin(), p01.end());
            std::sort(p10.begin(), p10.end());
            std::sort(p00.begin(), p00.end());
            std::sort(p11.begin(), p11.end());
            if (p00.empty() && p11.empty() && !p01.empty() && p01 == p10) {
                // (v1 ^ v2) & sub
                int32_t sub = emit_factored_cubes(cb, n, std::move(p01));
                return cb.mk_and(cb.mk_xor(cb.inp(v1), cb.inp(v2)), sub);
            }
            if (p01.empty() && p10.empty() && !p00.empty() && p00 == p11) {
                // ~(v1 ^ v2) & sub
                int32_t sub = emit_factored_cubes(cb, n, std::move(p00));
                return cb.mk_andnot(sub, cb.mk_xor(cb.inp(v1), cb.inp(v2)));
            }
        }
    }

    // 3. Check if all cubes are single literals -> simple OR
    bool all_single = true;
    for (const auto& c : cubes) {
        if (__builtin_popcount(c.care) != 1) { all_single = false; break; }
    }
    if (all_single) {
        std::vector<int32_t> lits;
        for (const auto& c : cubes) {
            int v = __builtin_ctz(c.care);
            lits.push_back(((c.val >> v) & 1u) ? cb.inp(v) : cb.mk_not(cb.inp(v)));
        }
        return cb.mk_or_many(lits);
    }

    // 4. Pick the most frequent literal (or variable) and split:
    //    First try factoring out the literal appearing in the most cubes (kernel extraction)
    int best_lit = -1;
    int best_cnt = 1;
    for (int v = 0; v < n; ++v) {
        for (int pol = 0; pol < 2; ++pol) {
            int cnt = 0;
            for (const auto& c : cubes) {
                if (((c.care >> v) & 1u) && (((c.val >> v) & 1u) == static_cast<uint32_t>(pol))) {
                    ++cnt;
                }
            }
            if (cnt > best_cnt) {
                best_cnt = cnt;
                best_lit = v * 2 + pol;
            }
        }
    }

    if (best_lit >= 0) {
        int v = best_lit / 2;
        int pol = best_lit % 2;
        std::vector<Cube> with_lit, without_lit;
        for (const auto& c : cubes) {
            if (((c.care >> v) & 1u) && (((c.val >> v) & 1u) == static_cast<uint32_t>(pol))) {
                with_lit.push_back(Cube{static_cast<uint8_t>(c.care & ~(1u << v)),
                                        static_cast<uint8_t>(c.val & ~(1u << v))});
            } else {
                without_lit.push_back(c);
            }
        }
        int32_t lit_node = pol ? cb.inp(v) : cb.mk_not(cb.inp(v));
        int32_t part1 = cb.mk_and(lit_node, emit_factored_cubes(cb, n, std::move(with_lit)));
        if (without_lit.empty()) return part1;
        int32_t part2 = emit_factored_cubes(cb, n, std::move(without_lit));
        return cb.mk_or(part1, part2);
    }

    // Fallback: direct OR of cubes
    std::vector<int32_t> terms;
    for (const auto& c : cubes) {
        terms.push_back(emit_factored_cubes(cb, n, {c}));
    }
    return cb.mk_or_many(terms);
}

SynthesizedCircuit synth_small_qm(
    const SmallFunc& sf, TargetArch arch, RuleClass rc, CircuitInputKind ik,
    const std::vector<std::string>& in_names) {

    SynthesizedCircuit best;
    const uint32_t all = mask_n(sf.n);

    // Try both positive SOP (f) and complemented SOP (~f -> POS)
    for (int inv = 0; inv < 2; ++inv) {
        uint32_t target = inv ? ((~sf.on_mask) & all) : (sf.on_mask & all);
        auto cubes = quine_mccluskey_min_cover(sf.n, target, sf.dc_mask);
        CircuitBuilder cb(arch, sf.n);
        int32_t root = emit_factored_cubes(cb, sf.n, cubes);
        if (inv) root = cb.mk_not(root);
        auto cand = finalize_circuit(cb, root, rc, ik, in_names, inv ? "QM-POS-Factored" : "QM-SOP-Factored");
        if (is_better(cand, best, arch)) best = std::move(cand);
    }
    return best;
}

// --- Strategy 1B: Exact ANF (Reed-Muller) with Don't-Care Enumeration (when #dc <= 6) ---

SynthesizedCircuit synth_small_anf(
    const SmallFunc& sf, TargetArch arch, RuleClass rc, CircuitInputKind ik,
    const std::vector<std::string>& in_names) {

    SynthesizedCircuit best;
    const int n = sf.n;
    const uint32_t N = 1u << n;
    const uint32_t all = mask_n(n);

    std::vector<uint32_t> dc_bits;
    for (uint32_t m = 0; m < N; ++m) {
        if ((sf.dc_mask >> m) & 1u) dc_bits.push_back(m);
    }

    // Try all assignments to don't-care bits if <= 6 (at most 64 combos; VnOuterCount has 6, OuterTotalisticCSA has 2!)
    uint32_t combos = (dc_bits.size() <= 6) ? (1u << dc_bits.size()) : 1u;
    uint32_t best_anf = 0;
    int best_terms = 1000;

    for (uint32_t mask = 0; mask < combos; ++mask) {
        uint32_t tt = sf.on_mask & ~sf.dc_mask & all;
        for (size_t i = 0; i < dc_bits.size() && combos > 1; ++i) {
            if ((mask >> i) & 1u) tt |= (1u << dc_bits[i]);
        }
        // Fast Mobius Transform
        uint32_t anf = tt;
        for (int b = 0; b < n; ++b) {
            for (uint32_t x = 0; x < N; ++x) {
                if ((x >> b) & 1u) {
                    if ((anf >> (x ^ (1u << b))) & 1u) anf ^= (1u << x);
                }
            }
        }
        int cnt = __builtin_popcount(anf);
        if (cnt < best_terms) {
            best_terms = cnt;
            best_anf = anf;
        }
    }

    CircuitBuilder cb(arch, n);
    std::vector<int32_t> terms;
    bool flip = (best_anf & 1u) != 0;
    for (uint32_t m = 1; m < N; ++m) {
        if (!((best_anf >> m) & 1u)) continue;
        std::vector<int32_t> vars;
        for (int b = 0; b < n; ++b) {
            if ((m >> b) & 1u) vars.push_back(cb.inp(b));
        }
        terms.push_back(cb.mk_and_many(vars));
    }
    int32_t root = cb.mk_xor_many(terms);
    if (flip) root = cb.mk_not(root);
    return finalize_circuit(cb, root, rc, ik, in_names, "Exact-ANF");
}

// --- Strategy 1C: Exact Don't-Care-Aware ROBDD with Complement Edges over ALL n! Orderings (n <= 5) ---

using BddEdge = uint32_t;
constexpr BddEdge BDD_ZERO = 0;
constexpr BddEdge BDD_ONE = 1;

struct BddNode {
    uint8_t level = 0;
    BddEdge hi = 0; // Always uncomplemented: (hi & 1) == 0
    BddEdge lo = 0;
};

struct BddKey {
    uint8_t level;
    BddEdge hi;
    BddEdge lo;
    bool operator==(const BddKey& o) const = default;
};

struct BddKeyHash {
    size_t operator()(const BddKey& k) const noexcept {
        uint64_t h = (static_cast<uint64_t>(k.hi) << 32) | k.lo;
        h ^= static_cast<uint64_t>(k.level) * 0x9e3779b97f4a7c15ULL;
        h *= 0xbf58476d1ce4e5b9ULL;
        return static_cast<size_t>(h ^ (h >> 32));
    }
};

struct BddManager {
    std::vector<BddNode> nodes; // index 0 = terminal constant 0
    std::unordered_map<BddKey, uint32_t, BddKeyHash> unique;

    BddManager() {
        nodes.push_back(BddNode{255, 0, 0});
    }

    BddEdge mk(uint8_t level, BddEdge hi, BddEdge lo) {
        if (hi == lo) return hi;
        uint32_t comp = hi & 1u;
        if (comp) {
            hi ^= 1u;
            lo ^= 1u;
        }
        BddKey key{level, hi, lo};
        auto it = unique.find(key);
        if (it != unique.end()) {
            return (it->second << 1) | comp;
        }
        uint32_t id = static_cast<uint32_t>(nodes.size());
        nodes.push_back(BddNode{level, hi, lo});
        unique.emplace(key, id);
        return (id << 1) | comp;
    }

    uint32_t count_reachable(BddEdge root) const {
        std::vector<uint8_t> vis(nodes.size(), 0);
        std::vector<uint32_t> stk;
        uint32_t r = root >> 1;
        if (r == 0) return 0;
        vis[r] = 1;
        stk.push_back(r);
        uint32_t cnt = 0;
        while (!stk.empty()) {
            uint32_t u = stk.back();
            stk.pop_back();
            ++cnt;
            uint32_t h = nodes[u].hi >> 1;
            uint32_t l = nodes[u].lo >> 1;
            if (h != 0 && !vis[h]) { vis[h] = 1; stk.push_back(h); }
            if (l != 0 && !vis[l]) { vis[l] = 1; stk.push_back(l); }
        }
        return cnt;
    }
};

// Emit an ROBDD with complement edges into a CircuitBuilder
int32_t emit_bdd_to_circuit(
    CircuitBuilder& cb,
    const BddManager& mgr,
    BddEdge root,
    const std::vector<int>& order) {

    std::vector<int32_t> memo(mgr.nodes.size(), -1);
    memo[0] = cb.const0();

    auto emit_edge = [&](auto&& self, BddEdge e) -> int32_t {
        uint32_t id = e >> 1;
        uint32_t comp = e & 1u;
        if (id == 0) return comp ? cb.const1() : cb.const0();

        if (memo[id] < 0) {
            const BddNode& nd = mgr.nodes[id];
            int32_t v = cb.inp(order[nd.level]);
            BddEdge hi = nd.hi; // guaranteed uncomplemented
            BddEdge lo = nd.lo;

            int32_t res = -1;
            if (hi == BDD_ZERO) {
                if (lo == BDD_ONE) {
                    res = cb.mk_not(v);
                } else if (lo & 1u) {
                    // ~v & ~x = ~(v | x)
                    int32_t x = self(self, lo ^ 1u);
                    res = cb.mk_not(cb.mk_or(v, x));
                } else {
                    int32_t lo_n = self(self, lo);
                    res = cb.mk_andnot(lo_n, v);
                }
            } else if (lo == BDD_ZERO) {
                int32_t hi_n = self(self, hi);
                res = cb.mk_and(v, hi_n);
            } else if (lo == BDD_ONE) {
                int32_t hi_n = self(self, hi);
                res = cb.mk_ornot(hi_n, v);
            } else if (lo == (hi ^ 1u)) {
                int32_t hi_n = self(self, hi);
                res = cb.mk_not(cb.mk_xor(v, hi_n));
            } else {
                // Check structural factoring: ite(v, f, f & g) = f & (v | g) etc.
                int32_t hi_n = self(self, hi);
                int32_t lo_n = self(self, lo);
                // Detect lo_n = And(hi_n, g) -> hi_n & (v | g)
                if (cb.gates[lo_n].op == GateOp::And && (cb.gates[lo_n].a == hi_n || cb.gates[lo_n].b == hi_n)) {
                    int32_t g = (cb.gates[lo_n].a == hi_n) ? cb.gates[lo_n].b : cb.gates[lo_n].a;
                    res = cb.mk_and(hi_n, cb.mk_or(v, g));
                } else if (cb.gates[hi_n].op == GateOp::And && (cb.gates[hi_n].a == lo_n || cb.gates[hi_n].b == lo_n)) {
                    int32_t g = (cb.gates[hi_n].a == lo_n) ? cb.gates[hi_n].b : cb.gates[hi_n].a;
                    res = cb.mk_and(lo_n, cb.mk_ornot(g, v));
                } else if (cb.gates[lo_n].op == GateOp::Or && (cb.gates[lo_n].a == hi_n || cb.gates[lo_n].b == hi_n)) {
                    int32_t g = (cb.gates[lo_n].a == hi_n) ? cb.gates[lo_n].b : cb.gates[lo_n].a;
                    res = cb.mk_or(hi_n, cb.mk_andnot(g, v));
                } else if (cb.gates[hi_n].op == GateOp::Or && (cb.gates[hi_n].a == lo_n || cb.gates[hi_n].b == lo_n)) {
                    int32_t g = (cb.gates[hi_n].a == lo_n) ? cb.gates[hi_n].b : cb.gates[hi_n].a;
                    res = cb.mk_or(lo_n, cb.mk_and(v, g));
                } else {
                    res = cb.mk_bsl(v, hi_n, lo_n);
                }
            }
            memo[id] = res;
        }
        return comp ? cb.mk_not(memo[id]) : memo[id];
    };

    return emit_edge(emit_edge, root);
}

// Build don't-care-minimized ROBDD for small n (n <= 5) with given variable order
BddEdge build_small_bdd_dc(
    BddManager& mgr, int n, uint32_t on_mask, uint32_t dc_mask,
    const std::vector<int>& order, int level, uint32_t fixed_mask, uint32_t fixed_val) {

    // Check if all non-DC minterms in this subspace agree on constant 0 or 1
    bool has0 = false, has1 = false;
    const uint32_t N = 1u << n;
    for (uint32_t x = 0; x < N; ++x) {
        if ((x & fixed_mask) != fixed_val) continue;
        if ((dc_mask >> x) & 1u) continue;
        if ((on_mask >> x) & 1u) has1 = true;
        else has0 = true;
        if (has0 && has1) break;
    }
    if (!has1) return BDD_ZERO;
    if (!has0) return BDD_ONE;

    int var = order[level];
    uint32_t bit = 1u << var;

    // Check if hi and lo subspaces are compatible (can merge across don't-cares!)
    bool compat = true;
    for (uint32_t x = 0; x < N; ++x) {
        if ((x & (fixed_mask | bit)) != fixed_val) continue;
        uint32_t x1 = x | bit;
        bool dc0 = (dc_mask >> x) & 1u;
        bool dc1 = (dc_mask >> x1) & 1u;
        if (!dc0 && !dc1 && (((on_mask >> x) & 1u) != ((on_mask >> x1) & 1u))) {
            compat = false;
            break;
        }
    }
    if (compat) {
        // Merge hi and lo into a single subspace without testing `var`
        uint32_t merged_on = on_mask;
        uint32_t merged_dc = dc_mask;
        for (uint32_t x = 0; x < N; ++x) {
            if ((x & (fixed_mask | bit)) != fixed_val) continue;
            uint32_t x1 = x | bit;
            bool dc0 = (dc_mask >> x) & 1u;
            bool dc1 = (dc_mask >> x1) & 1u;
            if (dc0 && !dc1) {
                merged_dc &= ~(1u << x);
                if ((on_mask >> x1) & 1u) merged_on |= (1u << x);
                else merged_on &= ~(1u << x);
            } else if (!dc0 && dc1) {
                merged_dc &= ~(1u << x1);
                if ((on_mask >> x) & 1u) merged_on |= (1u << x1);
                else merged_on &= ~(1u << x1);
            }
        }
        return build_small_bdd_dc(mgr, n, merged_on, merged_dc, order, level + 1, fixed_mask | bit, fixed_val);
    }

    BddEdge lo = build_small_bdd_dc(mgr, n, on_mask, dc_mask, order, level + 1, fixed_mask | bit, fixed_val);
    BddEdge hi = build_small_bdd_dc(mgr, n, on_mask, dc_mask, order, level + 1, fixed_mask | bit, fixed_val | bit);
    return mgr.mk(static_cast<uint8_t>(level), hi, lo);
}

SynthesizedCircuit synth_small_bdd(
    const SmallFunc& sf, TargetArch arch, RuleClass rc, CircuitInputKind ik,
    const std::vector<std::string>& in_names) {

    const int n = sf.n;
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);

    // For n <= 5, n! <= 120 — evaluate ALL variable orderings!
    SynthesizedCircuit best;
    do {
        BddManager mgr;
        BddEdge root = build_small_bdd_dc(mgr, n, sf.on_mask, sf.dc_mask, perm, 0, 0, 0);
        CircuitBuilder cb(arch, n);
        int32_t out_node = emit_bdd_to_circuit(cb, mgr, root, perm);
        auto cand = finalize_circuit(cb, out_node, rc, ik, in_names, "Exact-ROBDD");
        if (is_better(cand, best, arch)) best = std::move(cand);
    } while (std::next_permutation(perm.begin(), perm.end()));

    return best;
}

// ============================================================================
// Reusable 4-Variable Non-Linear + Xor3 Meet-in-the-Middle Pool Synthesizers
//   1. solve_arm64_mitm4: 65K-space pool with Not/And/Or/Xor/AndNot/OrNot/Xor3/Bsl/Bcax
//   2. solve_gpu_canon32k_mitm4: 32K complement-canonical pool with And/Or/AndNot/OrNot/Xor/Xor3
// Both use thread_local scratch tables for zero-allocation, 100% thread-safe execution!
// ============================================================================

struct Mitm4Gate {
    GateOp op = GateOp::Const0;
    int16_t a = -1, b = -1, c = -1;
    uint16_t tt = 0;
};

struct Mitm4Result {
    bool ok = false;
    int base_count = 0; // 6 for ARM64, 5 for GPU-Canon32K
    std::vector<uint16_t> pool;
    std::vector<Mitm4Gate> gates;
    std::vector<int> target_id;
    int dce_gates = 999;
    int dce_neon = 99999; // Hardware-calibrated M5 Pro NEON pipe score (tenths of a 4-pipe op)
    int dce_agx = 99999;  // Hardware-calibrated M5 Pro AGX cycle score (tenths of a 2-in bitop)
    int root_not = 0;
};

inline uint16_t canon16(uint16_t v) { return (v & 1u) ? static_cast<uint16_t>(~v) : v; }
inline uint16_t cidx16(uint16_t v)  { return static_cast<uint16_t>(canon16(v) >> 1); }

Mitm4Result solve_arm64_mitm4(
    const std::vector<uint16_t>& targets, int max_gates = 72,
    int bcax_pen = 180, int xor3_pen = 360) {
    Mitm4Result res;
    res.base_count = 6;
    res.pool = {0x0000u, 0xFFFFu, 0xAAAAu, 0xCCCCu, 0xF0F0u, 0xFF00u};
    res.pool.reserve(96);
    res.gates.reserve(80);

    thread_local int16_t val_id[65536];
    thread_local uint32_t xor_pair[65536];
    thread_local uint32_t unlock_mask[65536];
    thread_local uint16_t seen_stamp[65536];
    thread_local uint16_t cur_stamp = 0;

    std::memset(val_id, -1, sizeof(val_id));
    std::memset(xor_pair, 0xFF, sizeof(xor_pair));

    std::vector<uint16_t> pair_list;
    pair_list.reserve(4096);

    for (int i = 0; i < 6; ++i) val_id[res.pool[i]] = static_cast<int16_t>(i);
    for (int i = 2; i < 6; ++i) {
        for (int j = i + 1; j < 6; ++j) {
            uint16_t p = static_cast<uint16_t>(res.pool[i] ^ res.pool[j]);
            if (xor_pair[p] == 0xFFFFFFFFu) {
                xor_pair[p] = (static_cast<uint32_t>(i) << 16) | static_cast<uint32_t>(j);
                pair_list.push_back(p);
            }
        }
    }

    auto add_gate = [&](GateOp op, int a, int b, int c, uint16_t v) -> int {
        if (val_id[v] >= 0) return val_id[v];
        int id = static_cast<int>(res.pool.size());
        res.pool.push_back(v);
        res.gates.push_back(Mitm4Gate{op, static_cast<int16_t>(a), static_cast<int16_t>(b), static_cast<int16_t>(c), v});
        val_id[v] = static_cast<int16_t>(id);
        for (int i = 2; i < id; ++i) {
            uint16_t p = static_cast<uint16_t>(res.pool[i] ^ v);
            if (xor_pair[p] == 0xFFFFFFFFu) {
                xor_pair[p] = (static_cast<uint32_t>(i) << 16) | static_cast<uint32_t>(id);
                pair_list.push_back(p);
            }
        }
        return id;
    };

    auto find_1op = [&](uint16_t t, Mitm4Gate& out) -> bool {
        if (val_id[t] >= 0) return false;
        if (val_id[static_cast<uint16_t>(~t)] >= 0) {
            out = {GateOp::Not, val_id[static_cast<uint16_t>(~t)], -1, -1, t};
            return true;
        }
        if (xor_pair[t] != 0xFFFFFFFFu) {
            out = {GateOp::Xor, static_cast<int16_t>(xor_pair[t] >> 16), static_cast<int16_t>(xor_pair[t] & 0xFFFFu), -1, t};
            return true;
        }
        const int M = static_cast<int>(res.pool.size());
        // Check non-destructive 4-pipe 2-input ops (And/Or/AndNot/OrNot, 0 mov.16b) before destructive Bsl!
        for (int i = 2; i < M; ++i) {
            uint16_t a = res.pool[i];
            if ((a & t) == t) {
                for (int j = 2; j < M; ++j) {
                    if (j == i) continue;
                    if ((a & res.pool[j]) == t) {
                        out = {GateOp::And, static_cast<int16_t>(i), static_cast<int16_t>(j), -1, t};
                        return true;
                    }
                    if ((a & static_cast<uint16_t>(~res.pool[j])) == t) {
                        out = {GateOp::AndNot, static_cast<int16_t>(i), static_cast<int16_t>(j), -1, t};
                        return true;
                    }
                }
            }
            if ((a | t) == t) {
                for (int j = 2; j < M; ++j) {
                    if (j == i) continue;
                    if ((a | res.pool[j]) == t) {
                        out = {GateOp::Or, static_cast<int16_t>(i), static_cast<int16_t>(j), -1, t};
                        return true;
                    }
                    if (static_cast<uint16_t>(a | ~res.pool[j]) == t) {
                        out = {GateOp::OrNot, static_cast<int16_t>(i), static_cast<int16_t>(j), -1, t};
                        return true;
                    }
                }
            }
        }
        // Check 4-pipe Bsl BEFORE Bcax & 3-pipe Xor3 for higher M5 Pro NEON pipe utilization!
        for (int si = 2; si < M; ++si) {
            uint16_t s = res.pool[si], ns = static_cast<uint16_t>(~s);
            int ai = -1, bi = -1;
            for (int i = 0; i < M; ++i) {
                uint16_t d = static_cast<uint16_t>(res.pool[i] ^ t);
                if (ai < 0 && (d & s) == 0) ai = i;
                if (bi < 0 && (d & ns) == 0) bi = i;
                if (ai >= 0 && bi >= 0) {
                    out = {GateOp::Bsl, static_cast<int16_t>(si), static_cast<int16_t>(ai), static_cast<int16_t>(bi), t};
                    return true;
                }
            }
        }
        // Bcax(a, b, c) = a ^ (b & ~c) (8.9 Gvec-ops/s on M5 Pro)
        for (int ci = 2; ci < M; ++ci) {
            uint16_t c = res.pool[ci], nc = static_cast<uint16_t>(~c);
            for (int ai = 0; ai < M; ++ai) {
                uint16_t diff = static_cast<uint16_t>(res.pool[ai] ^ t);
                if ((diff & c) != 0) continue;
                uint16_t need = static_cast<uint16_t>(diff & nc);
                for (int bi = 0; bi < M; ++bi) {
                    if ((res.pool[bi] & nc) == need) {
                        out = {GateOp::Bcax, static_cast<int16_t>(ai), static_cast<int16_t>(bi), static_cast<int16_t>(ci), t};
                        return true;
                    }
                }
            }
        }
        // Xor3(a, b, c)
        for (int k = 2; k < M; ++k) {
            uint32_t p = xor_pair[static_cast<uint16_t>(t ^ res.pool[k])];
            if (p != 0xFFFFFFFFu) {
                int a = static_cast<int>(p >> 16), b = static_cast<int>(p & 0xFFFFu);
                if (a != k && b != k) {
                    out = {GateOp::Xor3, static_cast<int16_t>(a), static_cast<int16_t>(b), static_cast<int16_t>(k), t};
                    return true;
                }
            }
        }
        return false;
    };

    const size_t T = targets.size();
    std::vector<uint8_t> done(T, 0);
    int rem = 0;
    for (size_t r = 0; r < T; ++r) {
        if (val_id[targets[r]] >= 0) done[r] = 1;
        else rem++;
    }

    while (rem > 0 && static_cast<int>(res.gates.size()) < max_gates) {
        // Finish cheapest M5 Pro NEON 1-op target FIRST (4-pipe Not/Xor/Bsl=10 before Bcax=12 before Xor3=14)
        bool already_hit = false;
        int best_r = -1;
        Mitm4Gate best_hit{};
        uint32_t best_hw = 999u;
        for (size_t r = 0; r < T; ++r) {
            if (done[r]) continue;
            if (val_id[targets[r]] >= 0) { done[r] = 1; rem--; already_hit = true; break; }
            Mitm4Gate g;
            if (find_1op(targets[r], g)) {
                uint32_t w = arm64_neon_weight(g.op);
                if (w < best_hw) {
                    best_hw = w;
                    best_r = static_cast<int>(r);
                    best_hit = g;
                    if (w == 10u) break;
                }
            }
        }
        if (already_hit) continue;
        if (best_r >= 0) {
            add_gate(best_hit.op, best_hit.a, best_hit.b, best_hit.c, best_hit.tt);
            done[best_r] = 1;
            rem--;
            continue;
        }

        const int M = static_cast<int>(res.pool.size());
        std::vector<int> act_r;
        act_r.reserve(T);
        for (size_t r = 0; r < T; ++r) if (!done[r]) act_r.push_back(static_cast<int>(r));

        std::memset(unlock_mask, 0, sizeof(unlock_mask));
        std::vector<uint64_t> has_ok1(act_r.size(), 0), has_ok0(act_r.size(), 0);

        for (size_t ai = 0; ai < act_r.size(); ++ai) {
            uint16_t t = targets[act_r[ai]];
            uint32_t bit = 1u << ai;
            unlock_mask[static_cast<uint16_t>(~t)] |= bit;
            for (int i = 2; i < M; ++i) unlock_mask[static_cast<uint16_t>(t ^ res.pool[i])] |= bit;
            for (uint16_t p : pair_list) unlock_mask[static_cast<uint16_t>(t ^ p)] |= bit;

            uint16_t diffs[96];
            for (int i = 0; i < M && i < 96; ++i) diffs[i] = static_cast<uint16_t>(res.pool[i] ^ t);

            // Bsl(v, pool[a], pool[b]) == t selector unlocks!
            const int dlim = std::min(M, 96);
            for (int a = 0; a < dlim; ++a) {
                uint16_t da = diffs[a];
                for (int b = a + 1; b < dlim; ++b) {
                    uint16_t db = diffs[b];
                    if ((da & db) != 0) continue;
                    uint16_t fb = static_cast<uint16_t>(~(da | db));
                    if (__builtin_popcount(fb) <= 6) {
                        uint16_t sub = fb;
                        while (true) {
                            unlock_mask[static_cast<uint16_t>(db | sub)] |= bit;
                            unlock_mask[static_cast<uint16_t>(da | sub)] |= bit;
                            if (sub == 0) break;
                            sub = static_cast<uint16_t>((sub - 1u) & fb);
                        }
                    }
                }
            }

            for (int si = 2; si < M && si < 64; ++si) {
                uint16_t s = res.pool[si], ns = static_cast<uint16_t>(~s);
                bool o1 = false, o0 = false;
                int pcs = __builtin_popcount(s), pcns = 16 - pcs;
                for (int i = 0; i < dlim; ++i) {
                    uint16_t d = diffs[i];
                    if (!o1 && (d & s) == 0) o1 = true;
                    if (!o0 && (d & ns) == 0) o0 = true;
                    if ((d & s) == 0 && pcs <= 8) {
                        uint16_t fixed = static_cast<uint16_t>(d & ns);
                        uint16_t sub = s;
                        while (true) {
                            unlock_mask[static_cast<uint16_t>(fixed | sub)] |= bit;
                            if (sub == 0) break;
                            sub = static_cast<uint16_t>((sub - 1u) & s);
                        }
                    }
                    unlock_mask[static_cast<uint16_t>(t ^ (res.pool[i] & ns))] |= bit;
                }
                if (o1) has_ok1[ai] |= (1ULL << si);
                if (o0) has_ok0[ai] |= (1ULL << si);
                if (o0 && pcns <= 8) {
                    uint16_t fixed = static_cast<uint16_t>(t & s);
                    uint16_t sub = ns;
                    while (true) {
                        unlock_mask[static_cast<uint16_t>(fixed | sub)] |= bit;
                        if (sub == 0) break;
                        sub = static_cast<uint16_t>((sub - 1u) & ns);
                    }
                }
                if (o1 && pcs <= 8) {
                    uint16_t fixed = static_cast<uint16_t>(t & ns);
                    uint16_t sub = s;
                    while (true) {
                        unlock_mask[static_cast<uint16_t>(fixed | sub)] |= bit;
                        if (sub == 0) break;
                        sub = static_cast<uint16_t>((sub - 1u) & s);
                    }
                }
            }
        }

        const uint32_t all_act = (act_r.size() == 32) ? 0xFFFFFFFFu : ((1u << act_r.size()) - 1u);
        if (++cur_stamp == 0) { std::memset(seen_stamp, 0, sizeof(seen_stamp)); cur_stamp = 1; }

        Mitm4Gate best_g{};
        int best_score = -1000000;
        int best_u_seen = 0;

        auto consider = [&](GateOp op, int a, int b, int c, uint16_t v) {
            if (val_id[v] >= 0 || seen_stamp[v] == cur_stamp) return;
            seen_stamp[v] = cur_stamp;

            uint32_t um = unlock_mask[v];
            int u = __builtin_popcount(um);
            if (best_u_seen >= 2 && u < best_u_seen - 1) return;
            if (u > best_u_seen) best_u_seen = u;

            int ppen = (op == GateOp::Bcax) ? bcax_pen : ((op == GateOp::Xor3) ? xor3_pen : 0);
            int sc = u * 2000;
            if (u > 0) {
                uint32_t unlocked = um;
                uint32_t newly = um;
                while (newly) {
                    uint32_t rem_m = all_act & ~unlocked;
                    if (!rem_m) break;
                    uint32_t next_new = 0;
                    uint32_t tmp = newly;
                    while (tmp) {
                        int ai = __builtin_ctz(tmp);
                        next_new |= (unlock_mask[targets[act_r[ai]]] & rem_m);
                        tmp &= tmp - 1u;
                    }
                    unlocked |= next_new;
                    newly = next_new;
                }
                sc = __builtin_popcount(unlocked) * 2000;
            }
            sc -= ppen;
            if (sc + 400 > best_score) {
                int hg = 0;
                if (u == 0) {
                    for (size_t ai = 0; ai < act_r.size(); ++ai) {
                        uint16_t d = static_cast<uint16_t>(v ^ targets[act_r[ai]]);
                        for (int si = 2; si < M && si < 20; ++si) {
                            uint16_t s = res.pool[si];
                            if ((d & s) == 0 && !((has_ok1[ai] >> si) & 1ULL)) hg++;
                            if ((d & static_cast<uint16_t>(~s)) == 0 && !((has_ok0[ai] >> si) & 1ULL)) hg++;
                        }
                    }
                }
                int d2 = 0;
                uint32_t rem_m = all_act & ~um;
                for (int i = 2; i < M; ++i) {
                    uint16_t np = static_cast<uint16_t>(v ^ res.pool[i]);
                    if (xor_pair[np] == 0xFFFFFFFFu) d2 += __builtin_popcount(unlock_mask[np] & rem_m);
                }
                sc += hg * 15 + d2;
                if (sc > best_score) {
                    best_score = sc;
                    best_g = {op, static_cast<int16_t>(a), static_cast<int16_t>(b), static_cast<int16_t>(c), v};
                }
            }
        };

        // Evaluate strictly in M5 Pro NEON pipe-throughput order:
        // 1) 4-pipe 2-input ops (weight 10)
        for (int i = 2; i < M; ++i) {
            consider(GateOp::Not, i, -1, -1, static_cast<uint16_t>(~res.pool[i]));
            for (int j = i + 1; j < M; ++j) {
                uint16_t a = res.pool[i], b = res.pool[j];
                consider(GateOp::And,    i, j, -1, static_cast<uint16_t>(a & b));
                consider(GateOp::Or,     i, j, -1, static_cast<uint16_t>(a | b));
                consider(GateOp::Xor,    i, j, -1, static_cast<uint16_t>(a ^ b));
                consider(GateOp::AndNot, i, j, -1, static_cast<uint16_t>(a & ~b));
                consider(GateOp::AndNot, j, i, -1, static_cast<uint16_t>(b & ~a));
                consider(GateOp::OrNot,  i, j, -1, static_cast<uint16_t>(a | ~b));
                consider(GateOp::OrNot,  j, i, -1, static_cast<uint16_t>(b | ~a));
            }
        }
        // 2) 4-pipe Bsl (weight 10) — BEFORE Bcax & Xor3 so 4-pipe Bsl claims seen_stamp first!
        int s_lim = std::min(M, 18);
        for (int s = 2; s < s_lim; ++s) {
            uint16_t sv = res.pool[s], nsv = static_cast<uint16_t>(~sv);
            for (int i = 0; i < M; ++i) {
                uint16_t p1 = static_cast<uint16_t>(sv & res.pool[i]);
                for (int j = 0; j < M; ++j) {
                    if (i == j) continue;
                    uint16_t v = static_cast<uint16_t>(p1 | (nsv & res.pool[j]));
                    if (val_id[v] >= 0 || seen_stamp[v] == cur_stamp) continue;
                    if (best_u_seen >= 2 && __builtin_popcount(unlock_mask[v]) < best_u_seen - 1) continue;
                    consider(GateOp::Bsl, s, i, j, v);
                }
            }
        }
        // 3) Bcax (weight 12)
        int c_lim = std::min(M, 12);
        for (int c = 2; c < c_lim; ++c) {
            uint16_t ncv = static_cast<uint16_t>(~res.pool[c]);
            for (int b = 2; b < M; ++b) {
                uint16_t bn = static_cast<uint16_t>(res.pool[b] & ncv);
                for (int a = 0; a < M; ++a) {
                    uint16_t v = static_cast<uint16_t>(res.pool[a] ^ bn);
                    if (val_id[v] >= 0 || seen_stamp[v] == cur_stamp) continue;
                    if (best_u_seen >= 2 && __builtin_popcount(unlock_mask[v]) < best_u_seen - 1) continue;
                    consider(GateOp::Bcax, a, b, c, v);
                }
            }
        }
        // 4) 3-pipe Xor3 (weight 14)
        for (int i = 2; i < M; ++i) {
            for (int j = i + 1; j < M; ++j) {
                uint16_t xij = static_cast<uint16_t>(res.pool[i] ^ res.pool[j]);
                for (int k = j + 1; k < M; ++k) {
                    uint16_t v = static_cast<uint16_t>(xij ^ res.pool[k]);
                    if (val_id[v] >= 0 || seen_stamp[v] == cur_stamp) continue;
                    if (best_u_seen >= 2 && __builtin_popcount(unlock_mask[v]) < best_u_seen - 1) continue;
                    consider(GateOp::Xor3, i, j, k, v);
                }
            }
        }

        if (best_g.a < 0) break;
        add_gate(best_g.op, best_g.a, best_g.b, best_g.c, best_g.tt);
    }

    if (rem > 0) return res;

    res.target_id.resize(T);
    const int total_nodes = 6 + static_cast<int>(res.gates.size());
    std::vector<uint8_t> live(total_nodes, 0);
    std::vector<int> stk;
    for (size_t r = 0; r < T; ++r) {
        int id = val_id[targets[r]];
        res.target_id[r] = id;
        if (id >= 6 && !live[id]) { live[id] = 1; stk.push_back(id); }
    }
    while (!stk.empty()) {
        int u = stk.back(); stk.pop_back();
        const auto& g = res.gates[u - 6];
        int kids[3] = {g.a, g.b, g.c};
        for (int k : kids) if (k >= 6 && !live[k]) { live[k] = 1; stk.push_back(k); }
    }
    int cnt = 0, neon = 0;
    for (int i = 6; i < total_nodes; ++i) {
        if (live[i]) {
            cnt++;
            neon += static_cast<int>(arm64_neon_weight(res.gates[i - 6].op));
        }
    }
    res.dce_gates = cnt;
    res.dce_neon = neon;
    res.ok = true;
    return res;
}

Mitm4Result solve_gpu_canon32k_mitm4(
    const std::vector<uint16_t>& targets, int rank_bonus, int max_gates = 72, int bcax_pen = 220) {
    Mitm4Result res;
    res.base_count = 5;
    res.pool = {0x0000u, 0xAAAAu, 0xCCCCu, 0xF0F0u, 0xFF00u};
    res.pool.reserve(96);
    res.gates.reserve(80);

    thread_local int16_t val_id[32768];
    thread_local uint32_t xor_pair[32768];
    thread_local uint32_t unlock_mask[32768];
    thread_local uint16_t seen_stamp[32768];
    thread_local uint16_t cur_stamp = 0;

    std::memset(val_id, -1, sizeof(val_id));
    std::memset(xor_pair, 0xFF, sizeof(xor_pair));

    std::vector<uint16_t> pair_list;
    pair_list.reserve(4096);

    uint16_t lin_basis[16] = {};
    int lin_rank = 0;
    auto in_span = [&](uint16_t cv) -> bool {
        for (int b = 15; b >= 1; --b) {
            if ((cv >> b) & 1u) {
                if (lin_basis[b]) cv ^= lin_basis[b];
                else return false;
            }
        }
        return true;
    };
    auto add_to_span = [&](uint16_t cv) {
        for (int b = 15; b >= 1; --b) {
            if ((cv >> b) & 1u) {
                if (lin_basis[b]) cv ^= lin_basis[b];
                else { lin_basis[b] = cv; lin_rank++; return; }
            }
        }
    };

    for (int i = 0; i < 5; ++i) {
        uint16_t cv = canon16(res.pool[i]);
        val_id[cv >> 1] = static_cast<int16_t>(i);
        if (i >= 1) add_to_span(cv);
    }
    for (int i = 1; i < 5; ++i) {
        for (int j = i + 1; j < 5; ++j) {
            uint16_t cp = canon16(static_cast<uint16_t>(res.pool[i] ^ res.pool[j]));
            if (xor_pair[cp >> 1] == 0xFFFFFFFFu) {
                xor_pair[cp >> 1] = (static_cast<uint32_t>(i) << 16) | static_cast<uint32_t>(j);
                pair_list.push_back(cp);
            }
        }
    }

    auto add_gate = [&](GateOp op, int a, int b, int c, uint16_t actual_v) -> int {
        uint16_t cv = canon16(actual_v);
        if (val_id[cv >> 1] >= 0) return val_id[cv >> 1];
        int id = static_cast<int>(res.pool.size());
        res.pool.push_back(actual_v);
        res.gates.push_back(Mitm4Gate{op, static_cast<int16_t>(a), static_cast<int16_t>(b), static_cast<int16_t>(c), actual_v});
        val_id[cv >> 1] = static_cast<int16_t>(id);
        add_to_span(cv);
        for (int i = 1; i < id; ++i) {
            uint16_t cp = canon16(static_cast<uint16_t>(res.pool[i] ^ actual_v));
            if (xor_pair[cp >> 1] == 0xFFFFFFFFu) {
                xor_pair[cp >> 1] = (static_cast<uint32_t>(i) << 16) | static_cast<uint32_t>(id);
                pair_list.push_back(cp);
            }
        }
        return id;
    };

    // Priority order in find_1op: 1-cycle 2-in ops FIRST (10), then Xor3 (13), then Bcax (16) LAST!
    auto find_1op = [&](uint16_t ct, Mitm4Gate& out) -> bool {
        if (val_id[ct >> 1] >= 0) return false;
        uint32_t p = xor_pair[ct >> 1];
        if (p != 0xFFFFFFFFu) {
            int a = static_cast<int>(p >> 16), b = static_cast<int>(p & 0xFFFFu);
            out = {GateOp::Xor, static_cast<int16_t>(a), static_cast<int16_t>(b), -1, static_cast<uint16_t>(res.pool[a] ^ res.pool[b])};
            return true;
        }
        const int M = static_cast<int>(res.pool.size());
        uint16_t nct = static_cast<uint16_t>(~ct);
        for (int i = 1; i < M; ++i) {
            uint16_t a = res.pool[i], na = static_cast<uint16_t>(~a);
            if ((a & ct) == ct) {
                for (int j = 1; j < M; ++j) {
                    if (j == i) continue;
                    if ((a & res.pool[j]) == ct) { out = {GateOp::And, static_cast<int16_t>(i), static_cast<int16_t>(j), -1, ct}; return true; }
                    if ((a & static_cast<uint16_t>(~res.pool[j])) == ct) { out = {GateOp::AndNot, static_cast<int16_t>(i), static_cast<int16_t>(j), -1, ct}; return true; }
                }
            }
            if ((a & nct) == nct) {
                for (int j = 1; j < M; ++j) {
                    if (j == i) continue;
                    if ((a & res.pool[j]) == nct) { out = {GateOp::And, static_cast<int16_t>(i), static_cast<int16_t>(j), -1, nct}; return true; }
                    if ((a & static_cast<uint16_t>(~res.pool[j])) == nct) { out = {GateOp::AndNot, static_cast<int16_t>(i), static_cast<int16_t>(j), -1, nct}; return true; }
                }
            }
            if ((na & ct) == ct) {
                for (int j = 1; j < M; ++j) {
                    if (j == i) continue;
                    if ((res.pool[j] & na) == ct) { out = {GateOp::AndNot, static_cast<int16_t>(j), static_cast<int16_t>(i), -1, ct}; return true; }
                    if (static_cast<uint16_t>(a | res.pool[j]) == nct) { out = {GateOp::Or, static_cast<int16_t>(i), static_cast<int16_t>(j), -1, nct}; return true; }
                }
            }
            if ((na & nct) == nct) {
                for (int j = 1; j < M; ++j) {
                    if (j == i) continue;
                    if ((res.pool[j] & na) == nct) { out = {GateOp::AndNot, static_cast<int16_t>(j), static_cast<int16_t>(i), -1, nct}; return true; }
                    if (static_cast<uint16_t>(a | res.pool[j]) == ct) { out = {GateOp::Or, static_cast<int16_t>(i), static_cast<int16_t>(j), -1, ct}; return true; }
                }
            }
        }
        for (int k = 1; k < M; ++k) {
            uint16_t need = canon16(static_cast<uint16_t>(ct ^ res.pool[k]));
            uint32_t p2 = xor_pair[need >> 1];
            if (p2 != 0xFFFFFFFFu) {
                int a = static_cast<int>(p2 >> 16), b = static_cast<int>(p2 & 0xFFFFu);
                if (a != k && b != k) {
                    out = {GateOp::Xor3, static_cast<int16_t>(a), static_cast<int16_t>(b), static_cast<int16_t>(k),
                           static_cast<uint16_t>(res.pool[a] ^ res.pool[b] ^ res.pool[k])};
                    return true;
                }
            }
        }
        // Fused AGX 3-input Bcax(a, b, c) = a ^ (b & ~c)
        for (int ci = 1; ci < M; ++ci) {
            uint16_t c = res.pool[ci], nc = static_cast<uint16_t>(~c);
            for (int ai = 0; ai < M; ++ai) {
                for (uint16_t tgt : {ct, nct}) {
                    uint16_t diff = static_cast<uint16_t>(res.pool[ai] ^ tgt);
                    if ((diff & c) != 0) continue;
                    uint16_t need = static_cast<uint16_t>(diff & nc);
                    for (int bi = 1; bi < M; ++bi) {
                        if ((res.pool[bi] & nc) == need) {
                            out = {GateOp::Bcax, static_cast<int16_t>(ai), static_cast<int16_t>(bi), static_cast<int16_t>(ci), tgt};
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    };

    const size_t T = targets.size();
    const bool use_rank_bonus = (T >= 12 && rank_bonus > 0);
    std::vector<uint16_t> ctargets(T);
    std::vector<uint8_t> done(T, 0);
    int rem = 0;
    for (size_t r = 0; r < T; ++r) {
        ctargets[r] = canon16(targets[r]);
        if (val_id[ctargets[r] >> 1] >= 0) done[r] = 1;
        else rem++;
    }

    while (rem > 0 && static_cast<int>(res.gates.size()) < max_gates) {
        // Finish cheapest 1-op target FIRST (2-in before Xor3 before Bcax) so cheap targets seed the pool!
        bool already_hit = false;
        int best_r = -1;
        Mitm4Gate best_hit{};
        int best_hw = 999;
        for (size_t r = 0; r < T; ++r) {
            if (done[r]) continue;
            if (val_id[ctargets[r] >> 1] >= 0) { done[r] = 1; rem--; already_hit = true; break; }
            Mitm4Gate g;
            if (find_1op(ctargets[r], g)) {
                int w = agx_cycle_weight(g.op);
                if (w < best_hw) {
                    best_hw = w;
                    best_r = static_cast<int>(r);
                    best_hit = g;
                    if (w == 10) break;
                }
            }
        }
        if (already_hit) continue;
        if (best_r >= 0) {
            add_gate(best_hit.op, best_hit.a, best_hit.b, best_hit.c, best_hit.tt);
            done[best_r] = 1;
            rem--;
            continue;
        }

        const int M = static_cast<int>(res.pool.size());
        std::vector<int> act_r;
        act_r.reserve(T);
        for (size_t r = 0; r < T; ++r) if (!done[r]) act_r.push_back(static_cast<int>(r));

        std::memset(unlock_mask, 0, sizeof(unlock_mask));
        for (size_t ai = 0; ai < act_r.size(); ++ai) {
            uint16_t ct = ctargets[act_r[ai]];
            uint16_t nct = static_cast<uint16_t>(~ct);
            uint32_t bit = 1u << ai;
            for (int i = 1; i < M; ++i) unlock_mask[cidx16(static_cast<uint16_t>(ct ^ res.pool[i]))] |= bit;
            for (uint16_t cp : pair_list) unlock_mask[cidx16(static_cast<uint16_t>(ct ^ cp))] |= bit;
            // Bcax + And/AndNot/Or unlocks
            const int clim = std::min(M, 40);
            for (int ci = 1; ci < clim; ++ci) {
                uint16_t c = res.pool[ci], nc = static_cast<uint16_t>(~c);
                int pcc = __builtin_popcount(c);
                for (int i = 0; i < M; ++i) {
                    unlock_mask[cidx16(static_cast<uint16_t>(ct ^ (res.pool[i] & nc)))] |= bit;
                    if (pcc <= 8) {
                        for (uint16_t tgt : {ct, nct}) {
                            uint16_t d = static_cast<uint16_t>(res.pool[i] ^ tgt);
                            if ((d & c) == 0) {
                                uint16_t fixed = static_cast<uint16_t>(d & nc);
                                uint16_t sub = c;
                                while (true) {
                                    unlock_mask[cidx16(static_cast<uint16_t>(fixed | sub))] |= bit;
                                    if (sub == 0) break;
                                    sub = static_cast<uint16_t>((sub - 1u) & c);
                                }
                            }
                        }
                    }
                }
            }
        }

        const uint32_t all_act = (act_r.size() == 32) ? 0xFFFFFFFFu : ((1u << act_r.size()) - 1u);
        if (++cur_stamp == 0) { std::memset(seen_stamp, 0, sizeof(seen_stamp)); cur_stamp = 1; }

        Mitm4Gate best_g{};
        int best_score = -1;
        int best_u_seen = 0;

        auto consider = [&](GateOp op, int a, int b, int c, uint16_t actual_v) {
            uint16_t cv = canon16(actual_v);
            uint16_t ci = static_cast<uint16_t>(cv >> 1);
            if (val_id[ci] >= 0 || seen_stamp[ci] == cur_stamp) return;
            seen_stamp[ci] = cur_stamp;

            uint32_t um = unlock_mask[ci];
            int u = __builtin_popcount(um);
            bool is_nl = (op != GateOp::Xor && op != GateOp::Xor3);
            bool inc_rank = use_rank_bonus && (lin_rank < 15) && is_nl && !in_span(cv);

            if (best_u_seen >= 2 && !inc_rank && u < best_u_seen - 1) return;
            if (u > best_u_seen) best_u_seen = u;

            int sc = u * 2000;
            if (u > 0) {
                uint32_t unlocked = um;
                uint32_t newly = um;
                while (newly) {
                    uint32_t rem_m = all_act & ~unlocked;
                    if (!rem_m) break;
                    uint32_t next_new = 0;
                    uint32_t tmp = newly;
                    while (tmp) {
                        int ai = __builtin_ctz(tmp);
                        next_new |= (unlock_mask[ctargets[act_r[ai]] >> 1] & rem_m);
                        tmp &= tmp - 1u;
                    }
                    unlocked |= next_new;
                    newly = next_new;
                }
                sc = __builtin_popcount(unlocked) * 2000;
            }
            if (inc_rank) sc += rank_bonus;
            sc -= (op == GateOp::Bcax ? bcax_pen : (op == GateOp::Xor3 ? 60 : 0));

            if (sc + 500 > best_score) {
                int d2 = 0;
                uint32_t rem_m = all_act & ~um;
                for (int i = 1; i < M; ++i) {
                    uint16_t np = cidx16(static_cast<uint16_t>(cv ^ res.pool[i]));
                    if (xor_pair[np] == 0xFFFFFFFFu) d2 += __builtin_popcount(unlock_mask[np] & rem_m);
                }
                int hbonus = 0;
                if (T <= 4 && u == 0) {
                    for (int r : act_r) {
                        uint16_t diff = static_cast<uint16_t>(cv ^ ctargets[r]);
                        int h = __builtin_popcount(diff);
                        int hmin = std::min(h, 16 - h);
                        hbonus += (8 - hmin) * 20;
                    }
                }
                sc += d2 + hbonus;
                if (sc > best_score) {
                    best_score = sc;
                    best_g = {op, static_cast<int16_t>(a), static_cast<int16_t>(b), static_cast<int16_t>(c), actual_v};
                }
            }
        };

        for (int i = 1; i < M; ++i) {
            uint16_t a = res.pool[i];
            for (int j = i + 1; j < M; ++j) {
                uint16_t b = res.pool[j];
                consider(GateOp::And,    i, j, -1, static_cast<uint16_t>(a & b));
                consider(GateOp::AndNot, i, j, -1, static_cast<uint16_t>(a & ~b));
                consider(GateOp::AndNot, j, i, -1, static_cast<uint16_t>(b & ~a));
                consider(GateOp::Or,     i, j, -1, static_cast<uint16_t>(a | b));
                consider(GateOp::Xor,    i, j, -1, static_cast<uint16_t>(a ^ b));
            }
        }
        for (int i = 1; i < M; ++i) {
            for (int j = i + 1; j < M; ++j) {
                uint16_t xij = static_cast<uint16_t>(res.pool[i] ^ res.pool[j]);
                for (int k = j + 1; k < M; ++k) {
                    uint16_t v = static_cast<uint16_t>(xij ^ res.pool[k]);
                    uint16_t ci = cidx16(v);
                    if (val_id[ci] >= 0 || seen_stamp[ci] == cur_stamp) continue;
                    if (best_u_seen >= 2 && __builtin_popcount(unlock_mask[ci]) < best_u_seen - 1) continue;
                    consider(GateOp::Xor3, i, j, k, v);
                }
            }
        }
        const int c_lim = std::min(M, 14);
        for (int c = 1; c < c_lim; ++c) {
            uint16_t ncv = static_cast<uint16_t>(~res.pool[c]);
            for (int b = 1; b < M; ++b) {
                uint16_t bn = static_cast<uint16_t>(res.pool[b] & ncv);
                for (int a = 0; a < M; ++a) {
                    uint16_t v = static_cast<uint16_t>(res.pool[a] ^ bn);
                    uint16_t ci = cidx16(v);
                    if (val_id[ci] >= 0 || seen_stamp[ci] == cur_stamp) continue;
                    if (best_u_seen >= 2 && __builtin_popcount(unlock_mask[ci]) < best_u_seen - 1) continue;
                    consider(GateOp::Bcax, a, b, c, v);
                }
            }
        }

        if (best_g.a < 0) break;
        add_gate(best_g.op, best_g.a, best_g.b, best_g.c, best_g.tt);
    }

    if (rem > 0) return res;

    res.target_id.resize(T);
    const int total_nodes = 5 + static_cast<int>(res.gates.size());
    std::vector<uint8_t> live(total_nodes, 0);
    std::vector<int> fanout(total_nodes, 0);
    std::vector<int> stk;
    for (size_t r = 0; r < T; ++r) {
        int id = val_id[ctargets[r] >> 1];
        res.target_id[r] = id;
        fanout[id]++;
        if (id >= 5 && !live[id]) { live[id] = 1; stk.push_back(id); }
    }
    while (!stk.empty()) {
        int u = stk.back(); stk.pop_back();
        const auto& g = res.gates[u - 5];
        int kids[3] = {g.a, g.b, g.c};
        for (int k : kids) {
            if (k >= 0) fanout[k]++;
            if (k >= 5 && !live[k]) { live[k] = 1; stk.push_back(k); }
        }
    }
    int cnt = 0, agx = 0;
    for (int i = 5; i < total_nodes; ++i) {
        if (live[i]) {
            cnt++;
            agx += agx_cycle_weight(res.gates[i - 5].op);
        }
    }

    int id0 = res.target_id[0];
    int rnot = (res.pool[id0] != targets[0]) ? 1 : 0;
    if (rnot == 1 && id0 >= 5 && fanout[id0] == 1) {
        auto op0 = res.gates[id0 - 5].op;
        if (op0 == GateOp::AndNot || op0 == GateOp::OrNot) rnot = 0;
    }
    res.dce_gates = cnt;
    res.dce_agx = agx;
    res.root_not = rnot;
    res.ok = true;
    return res;
}

// Emit a solved Mitm4Result into `cb` given 4 input node IDs `in4[4]`, returning node IDs for all pool entries.
std::vector<int32_t> emit_mitm4_pool(CircuitBuilder& cb, const Mitm4Result& mr, const int32_t in4[4]) {
    const int B = mr.base_count;
    std::vector<int32_t> nodes(B + mr.gates.size(), -1);
    if (B == 6) {
        nodes[0] = cb.const0();
        nodes[1] = cb.const1();
        for (int i = 0; i < 4; ++i) nodes[2 + i] = in4[i];
    } else {
        nodes[0] = cb.const0();
        for (int i = 0; i < 4; ++i) nodes[1 + i] = in4[i];
    }
    for (size_t i = 0; i < mr.gates.size(); ++i) {
        const auto& g = mr.gates[i];
        int32_t nd = -1;
        switch (g.op) {
            case GateOp::Not:    nd = cb.mk_not(nodes[g.a]); break;
            case GateOp::And:    nd = cb.mk_and(nodes[g.a], nodes[g.b]); break;
            case GateOp::Or:     nd = cb.mk_or(nodes[g.a], nodes[g.b]); break;
            case GateOp::Xor:    nd = cb.mk_xor(nodes[g.a], nodes[g.b]); break;
            case GateOp::AndNot: nd = cb.mk_andnot(nodes[g.a], nodes[g.b]); break;
            case GateOp::OrNot:  nd = cb.mk_ornot(nodes[g.a], nodes[g.b]); break;
            case GateOp::Xor3:   nd = cb.mk_xor3(nodes[g.a], nodes[g.b], nodes[g.c]); break;
            case GateOp::Bsl:    nd = cb.mk_bsl(nodes[g.a], nodes[g.b], nodes[g.c]); break;
            case GateOp::Bcax:   nd = cb.mk_bcax(nodes[g.a], nodes[g.b], nodes[g.c]); break;
            default: break;
        }
        nodes[B + i] = nd;
    }
    return nodes;
}

// --- Strategy 1D: Fast Filtered Depth-2/3 Exact MITM Search (finds global 1..5-op optima for n <= 5 in < 2ms!) ---

SynthesizedCircuit synth_small_exact_bfs(
    const SmallFunc& sf, TargetArch arch, RuleClass rc, CircuitInputKind ik,
    const std::vector<std::string>& in_names) {

    const int n = sf.n;
    const uint32_t all = mask_n(n);
    const uint32_t care = (~sf.dc_mask) & all;
    const uint32_t target = sf.on_mask & care;
    const uint32_t off_care = (~target) & care;
    const bool is_arm64 = (arch == TargetArch::ARM64);

    struct NodeRec {
        uint32_t tt;
        GateOp op;
        int16_t a, b, c;
        uint8_t cost;
    };

    std::vector<NodeRec> pool;
    pool.reserve(4096);
    std::unordered_map<uint32_t, int> seen;
    seen.reserve(8192);

    auto try_add = [&](uint32_t tt, GateOp op, int16_t a, int16_t b, int16_t c, uint8_t cost) -> int {
        tt &= all;
        auto it = seen.find(tt);
        if (it != seen.end()) {
            if (cost < pool[it->second].cost) {
                pool[it->second] = NodeRec{tt, op, a, b, c, cost};
            }
            return it->second;
        }
        if (pool.size() >= 8192) return -1;
        int id = static_cast<int>(pool.size());
        pool.push_back(NodeRec{tt, op, a, b, c, cost});
        seen.emplace(tt, id);
        return id;
    };

    try_add(0u, GateOp::Const0, -1, -1, -1, 0);
    try_add(all, GateOp::Const1, -1, -1, -1, 0);
    for (int v = 0; v < n; ++v) {
        uint32_t tt = 0;
        for (uint32_t x = 0; x < (1u << n); ++x) {
            if ((x >> v) & 1u) tt |= (1u << x);
        }
        try_add(tt, GateOp::Input, static_cast<int16_t>(v), -1, -1, 0);
    }

    auto build_from_rec = [&](int id, const char* strat) -> SynthesizedCircuit {
        CircuitBuilder cb(arch, n);
        std::vector<int32_t> memo(pool.size(), -1);
        auto emit = [&](auto&& self, int u) -> int32_t {
            if (memo[u] >= 0) return memo[u];
            const auto& r = pool[u];
            int32_t res = -1;
            switch (r.op) {
                case GateOp::Const0: res = cb.const0(); break;
                case GateOp::Const1: res = cb.const1(); break;
                case GateOp::Input:  res = cb.inp(r.a); break;
                case GateOp::Not:    res = cb.mk_not(self(self, r.a)); break;
                case GateOp::And:    res = cb.mk_and(self(self, r.a), self(self, r.b)); break;
                case GateOp::Or:     res = cb.mk_or(self(self, r.a), self(self, r.b)); break;
                case GateOp::Xor:    res = cb.mk_xor(self(self, r.a), self(self, r.b)); break;
                case GateOp::AndNot: res = cb.mk_andnot(self(self, r.a), self(self, r.b)); break;
                case GateOp::OrNot:  res = cb.mk_ornot(self(self, r.a), self(self, r.b)); break;
                case GateOp::Xor3:   res = cb.mk_xor3(self(self, r.a), self(self, r.b), self(self, r.c)); break;
                case GateOp::Bsl:    res = cb.mk_bsl(self(self, r.a), self(self, r.b), self(self, r.c)); break;
                case GateOp::Bcax:   res = cb.mk_bcax(self(self, r.a), self(self, r.b), self(self, r.c)); break;
            }
            memo[u] = res;
            return res;
        };
        int32_t root = emit(emit, id);
        return finalize_circuit(cb, root, rc, ik, in_names, strat);
    };

    auto check_hit = [&]() -> int {
        int best_id = -1;
        uint8_t best_c = 255;
        for (size_t i = 0; i < pool.size(); ++i) {
            if ((pool[i].tt & care) == target && pool[i].cost < best_c) {
                best_c = pool[i].cost;
                best_id = static_cast<int>(i);
            }
        }
        return best_id;
    };

    int hit = check_hit();
    if (hit >= 0) return build_from_rec(hit, "Exact-BFS");

    // Depth 1 (cost 1 from cost-0 inputs)
    const size_t n0 = pool.size();
    for (size_t i = 2; i < n0; ++i) {
        try_add(~pool[i].tt, GateOp::Not, static_cast<int16_t>(i), -1, -1, 1);
    }
    for (size_t i = 2; i < n0; ++i) {
        for (size_t j = i + 1; j < n0; ++j) {
            uint32_t a = pool[i].tt, b = pool[j].tt;
            try_add(a & b,  GateOp::And,    static_cast<int16_t>(i), static_cast<int16_t>(j), -1, 1);
            try_add(a | b,  GateOp::Or,     static_cast<int16_t>(i), static_cast<int16_t>(j), -1, 1);
            try_add(a ^ b,  GateOp::Xor,    static_cast<int16_t>(i), static_cast<int16_t>(j), -1, 1);
            try_add(a & ~b, GateOp::AndNot, static_cast<int16_t>(i), static_cast<int16_t>(j), -1, 1);
            try_add(b & ~a, GateOp::AndNot, static_cast<int16_t>(j), static_cast<int16_t>(i), -1, 1);
            try_add(a | ~b, GateOp::OrNot,  static_cast<int16_t>(i), static_cast<int16_t>(j), -1, 1);
            try_add(b | ~a, GateOp::OrNot,  static_cast<int16_t>(j), static_cast<int16_t>(i), -1, 1);
            for (size_t k = j + 1; k < n0; ++k) {
                try_add(a ^ b ^ pool[k].tt, GateOp::Xor3, static_cast<int16_t>(i), static_cast<int16_t>(j), static_cast<int16_t>(k), 1);
            }
        }
    }
    for (size_t i = 2; i < n0; ++i) {
        for (size_t j = 2; j < n0; ++j) {
            if (j == i) continue;
            for (size_t k = 2; k < n0; ++k) {
                if (k == i || k == j) continue;
                uint32_t a = pool[i].tt, b = pool[j].tt, c = pool[k].tt;
                if (is_arm64) {
                    try_add((a & b) | (~a & c), GateOp::Bsl, static_cast<int16_t>(i), static_cast<int16_t>(j), static_cast<int16_t>(k), 1);
                }
                try_add(a ^ (b & ~c), GateOp::Bcax, static_cast<int16_t>(i), static_cast<int16_t>(j), static_cast<int16_t>(k), 1);
            }
        }
    }

    hit = check_hit();
    if (hit >= 0) return build_from_rec(hit, "Exact-BFS");

    // Depth 2: first materialize binary/Xor3 cost-2 nodes (fast! ~0.4ms)
    const size_t n1 = pool.size();
    for (size_t i = n0; i < n1; ++i) {
        try_add(~pool[i].tt, GateOp::Not, static_cast<int16_t>(i), -1, -1, 2);
    }
    for (size_t i = n0; i < n1; ++i) {
        uint32_t a = pool[i].tt;
        for (size_t j = 2; j < n0; ++j) {
            uint32_t b = pool[j].tt;
            try_add(a & b,  GateOp::And,    static_cast<int16_t>(i), static_cast<int16_t>(j), -1, 2);
            try_add(a | b,  GateOp::Or,     static_cast<int16_t>(i), static_cast<int16_t>(j), -1, 2);
            try_add(a ^ b,  GateOp::Xor,    static_cast<int16_t>(i), static_cast<int16_t>(j), -1, 2);
            try_add(a & ~b, GateOp::AndNot, static_cast<int16_t>(i), static_cast<int16_t>(j), -1, 2);
            try_add(b & ~a, GateOp::AndNot, static_cast<int16_t>(j), static_cast<int16_t>(i), -1, 2);
            try_add(a | ~b, GateOp::OrNot,  static_cast<int16_t>(i), static_cast<int16_t>(j), -1, 2);
            try_add(b | ~a, GateOp::OrNot,  static_cast<int16_t>(j), static_cast<int16_t>(i), -1, 2);
            for (size_t k = j + 1; k < n0; ++k) {
                try_add(a ^ b ^ pool[k].tt, GateOp::Xor3, static_cast<int16_t>(i), static_cast<int16_t>(j), static_cast<int16_t>(k), 2);
            }
        }
    }

    hit = check_hit();
    if (hit >= 0) return build_from_rec(hit, "Exact-BFS");

    int best_c = 6; // strictly looking for <= 5
    GateOp best_op = GateOp::Const0;
    int16_t best_a = -1, best_b = -1, best_k = -1;

    auto record_hit = [&](int cost, GateOp op, int a, int b, int c) {
        if (cost < best_c) {
            best_c = cost;
            best_op = op;
            best_a = static_cast<int16_t>(a);
            best_b = static_cast<int16_t>(b);
            best_k = static_cast<int16_t>(c);
        }
    };

    auto run_mitm_pass = [&]() {
        const size_t n2 = pool.size();
        // 1. O(n2) hash-table lookup for Xor(i, j) and Not(i), plus O(n1^2) lookup for Xor3(i, j, k)!
        std::unordered_map<uint32_t, int> care_map;
        care_map.reserve(n2 * 2);
        for (size_t i = 0; i < n2; ++i) {
            uint32_t key = pool[i].tt & care;
            auto it = care_map.find(key);
            if (it == care_map.end() || pool[i].cost < pool[it->second].cost) {
                care_map[key] = static_cast<int>(i);
            }
        }
        for (size_t i = 2; i < n2; ++i) {
            uint32_t a = pool[i].tt & care;
            if (pool[i].cost + 1 < best_c && ((~a) & care) == target) {
                record_hit(pool[i].cost + 1, GateOp::Not, static_cast<int>(i), -1, -1);
            }
            auto it = care_map.find(target ^ a);
            if (it != care_map.end()) {
                int j = it->second;
                record_hit(pool[i].cost + pool[j].cost + 1, GateOp::Xor, static_cast<int>(i), j, -1);
            }
        }
        if (best_c > 3) {
            for (size_t i = 2; i < n1; ++i) {
                uint32_t ai = pool[i].tt & care;
                int ci = pool[i].cost;
                if (ci + 1 >= best_c) continue;
                for (size_t j = i + 1; j < n1; ++j) {
                    int cij = ci + pool[j].cost;
                    if (cij + 1 >= best_c) continue;
                    auto it = care_map.find(target ^ ai ^ (pool[j].tt & care));
                    if (it != care_map.end()) {
                        int k = it->second;
                        record_hit(cij + pool[k].cost + 1, GateOp::Xor3, static_cast<int>(i), static_cast<int>(j), k);
                    }
                }
            }
        }

        // 2. Filtered superset/subset lists for And, Or, AndNot, OrNot
        std::vector<int> sup_on, sub_on, disj_on, sup_off;
        sup_on.reserve(256); sub_on.reserve(256); disj_on.reserve(256); sup_off.reserve(256);
        for (size_t i = 2; i < n2; ++i) {
            uint32_t tt = pool[i].tt;
            if ((tt & target) == target) sup_on.push_back(static_cast<int>(i));
            if ((tt & off_care) == 0)    sub_on.push_back(static_cast<int>(i));
            if ((tt & target) == 0)      disj_on.push_back(static_cast<int>(i));
            if ((tt & off_care) == off_care) sup_off.push_back(static_cast<int>(i));
        }

        for (size_t ii = 0; ii < sup_on.size(); ++ii) {
            int i = sup_on[ii];
            uint32_t a = pool[i].tt;
            int ci = pool[i].cost;
            if (ci + 1 >= best_c) continue;
            for (size_t jj = ii + 1; jj < sup_on.size(); ++jj) {
                int j = sup_on[jj];
                int c2 = ci + pool[j].cost + 1;
                if (c2 < best_c && ((a & pool[j].tt) & care) == target) record_hit(c2, GateOp::And, i, j, -1);
            }
            for (int j : disj_on) {
                int c2 = ci + pool[j].cost + 1;
                if (c2 < best_c && ((a & ~pool[j].tt) & care) == target) record_hit(c2, GateOp::AndNot, i, j, -1);
            }
        }
        for (size_t ii = 0; ii < sub_on.size(); ++ii) {
            int i = sub_on[ii];
            uint32_t a = pool[i].tt;
            int ci = pool[i].cost;
            if (ci + 1 >= best_c) continue;
            for (size_t jj = ii + 1; jj < sub_on.size(); ++jj) {
                int j = sub_on[jj];
                int c2 = ci + pool[j].cost + 1;
                if (c2 < best_c && ((a | pool[j].tt) & care) == target) record_hit(c2, GateOp::Or, i, j, -1);
            }
            for (int j : sup_off) {
                int c2 = ci + pool[j].cost + 1;
                if (c2 < best_c && ((a | ~pool[j].tt) & care) == target) record_hit(c2, GateOp::OrNot, i, j, -1);
            }
        }

        // 3. ARM64 Bsl(sel in n1, a in n2, b in n2) in O(n1 * n2)!
        if (is_arm64 && best_c > 3) {
            for (size_t si = 2; si < n1; ++si) {
                int cs = pool[si].cost;
                if (cs + 1 >= best_c) continue;
                uint32_t s = pool[si].tt;
                uint32_t m1 = s & care;
                uint32_t m0 = (~s) & care;
                int min_a = 99, best_ai = -1;
                int min_b = 99, best_bi = -1;
                for (size_t i = 0; i < n2; ++i) {
                    uint32_t d = pool[i].tt ^ target;
                    int ci = pool[i].cost;
                    if (ci < min_a && (d & m1) == 0) { min_a = ci; best_ai = static_cast<int>(i); }
                    if (ci < min_b && (d & m0) == 0) { min_b = ci; best_bi = static_cast<int>(i); }
                    if (min_a == 0 && min_b == 0) break;
                }
                if (best_ai >= 0 && best_bi >= 0) {
                    record_hit(cs + min_a + min_b + 1, GateOp::Bsl, static_cast<int>(si), best_ai, best_bi);
                }
            }
        }
    };

    // Fast pass 1 (binary/Xor3 Layer 2): finds GoL/HighLife/Seeds/Anneal in < 0.6ms!
    run_mitm_pass();

    // If n <= 4 (tiny! < 0.1ms) or ARM64 hasn't hit <= 4 ops yet, expand Bsl/Bcax into Layer 2 (capped at 6000)
    if (is_arm64 && (n <= 4 || best_c > 4)) {
        const size_t prev_n2 = pool.size();
        for (size_t i = n0; i < n1 && pool.size() < 8192; ++i) {
            uint32_t a = pool[i].tt;
            for (size_t j = 2; j < n0 && pool.size() < 8192; ++j) {
                uint32_t b = pool[j].tt;
                for (size_t k = 2; k < n0 && pool.size() < 8192; ++k) {
                    if (k == j) continue;
                    uint32_t c = pool[k].tt;
                    try_add((b & a) | (~b & c), GateOp::Bsl,  static_cast<int16_t>(j), static_cast<int16_t>(i), static_cast<int16_t>(k), 2);
                    try_add((b & c) | (~b & a), GateOp::Bsl,  static_cast<int16_t>(j), static_cast<int16_t>(k), static_cast<int16_t>(i), 2);
                    try_add((a & b) | (~a & c), GateOp::Bsl,  static_cast<int16_t>(i), static_cast<int16_t>(j), static_cast<int16_t>(k), 2);
                    try_add(a ^ (b & ~c),       GateOp::Bcax, static_cast<int16_t>(i), static_cast<int16_t>(j), static_cast<int16_t>(k), 2);
                    try_add(b ^ (a & ~c),       GateOp::Bcax, static_cast<int16_t>(j), static_cast<int16_t>(i), static_cast<int16_t>(k), 2);
                    try_add(b ^ (c & ~a),       GateOp::Bcax, static_cast<int16_t>(j), static_cast<int16_t>(k), static_cast<int16_t>(i), 2);
                }
            }
        }
        if (pool.size() > prev_n2) {
            hit = check_hit();
            if (hit >= 0) return build_from_rec(hit, "Exact-BFS");
            run_mitm_pass();
        }
    }

    if (best_c <= 5 && best_a >= 0) {
        int id = static_cast<int>(pool.size());
        pool.push_back(NodeRec{target, best_op, best_a, best_b, best_k, static_cast<uint8_t>(best_c)});
        return build_from_rec(id, "Exact-MITM");
    }

    return SynthesizedCircuit{};
}

// --- Strategy 1E: 5-Variable Shannon + Joint 4-Variable MITM Pool Synthesis ---
SynthesizedCircuit synth_small_shannon_mitm(
    const SmallFunc& sf, TargetArch arch, RuleClass rc, CircuitInputKind ik,
    const std::vector<std::string>& in_names) {

    if (sf.n != 5) return SynthesizedCircuit{};
    SynthesizedCircuit best;

    for (int sv = 0; sv < 5; ++sv) {
        int bvars[4], bi = 0;
        for (int v = 0; v < 5; ++v) if (v != sv) bvars[bi++] = v;

        // Extract 16-bit cofactors f0 (sv=0) and f1 (sv=1), resolving don't-cares by inheriting the other cofactor!
        uint16_t f0 = 0, f1 = 0;
        for (uint32_t m = 0; m < 16; ++m) {
            uint32_t base = 0;
            for (int i = 0; i < 4; ++i) if ((m >> i) & 1u) base |= (1u << bvars[i]);
            uint32_t x0 = base;
            uint32_t x1 = base | (1u << sv);
            bool dc0 = ((sf.dc_mask >> x0) & 1u) != 0;
            bool dc1 = ((sf.dc_mask >> x1) & 1u) != 0;
            bool v0 = ((sf.on_mask >> x0) & 1u) != 0;
            bool v1 = ((sf.on_mask >> x1) & 1u) != 0;
            if (dc0 && !dc1) v0 = v1;
            else if (!dc0 && dc1) v1 = v0;
            if (v0) f0 |= static_cast<uint16_t>(1u << m);
            if (v1) f1 |= static_cast<uint16_t>(1u << m);
        }

        if (arch == TargetArch::ARM64) {
            auto mr = solve_arm64_mitm4({f0, f1}, 32);
            if (!mr.ok) continue;
            CircuitBuilder cb(arch, 5);
            int32_t in4[4] = {cb.inp(bvars[0]), cb.inp(bvars[1]), cb.inp(bvars[2]), cb.inp(bvars[3])};
            auto nodes = emit_mitm4_pool(cb, mr, in4);
            int32_t root = cb.mk_bsl(cb.inp(sv), nodes[mr.target_id[1]], nodes[mr.target_id[0]]);
            auto cand = finalize_circuit(cb, root, rc, ik, in_names, "Shannon-MITM4");
            if (is_better(cand, best, arch)) best = std::move(cand);
        } else {
            uint16_t diff = static_cast<uint16_t>(f0 ^ f1);
            // Try both RM-pos (f0 ^ (sv & diff), 1 Bcax if diff inverted) and RM-neg (Bcax(f1, diff, sv), 1 Bcax if diff positive)!
            for (int dir = 0; dir < 2; ++dir) {
                uint16_t base_f = (dir == 0) ? f0 : f1;
                auto mr = solve_gpu_canon32k_mitm4({base_f, diff}, 0, 28, 60);
                if (!mr.ok) continue;
                CircuitBuilder cb(arch, 5);
                int32_t in4[4] = {cb.inp(bvars[0]), cb.inp(bvars[1]), cb.inp(bvars[2]), cb.inp(bvars[3])};
                auto nodes = emit_mitm4_pool(cb, mr, in4);
                int32_t nb = nodes[mr.target_id[0]];
                bool invb = (mr.pool[mr.target_id[0]] != base_f);
                int32_t nd = nodes[mr.target_id[1]];
                bool invd = (mr.pool[mr.target_id[1]] != diff);
                int32_t root = -1;
                if (dir == 0) {
                    // base_f ^ (sv & diff): if invd -> Bcax(nb, sv, nd) in 1 op!
                    root = invd ? cb.mk_bcax(nb, cb.inp(sv), nd)
                                : cb.mk_xor(nb, cb.mk_and(cb.inp(sv), nd));
                } else {
                    // f1 ^ (diff & ~sv): if !invd -> Bcax(nb, nd, sv) in 1 op!
                    root = (!invd) ? cb.mk_bcax(nb, nd, cb.inp(sv))
                                   : cb.mk_xor(nb, cb.mk_andnot(cb.mk_not(nd), cb.inp(sv)));
                }
                if (invb) root = cb.mk_not(root);
                auto cand = finalize_circuit(cb, root, rc, ik, in_names, "Shannon-MITM4");
                if (is_better(cand, best, arch)) best = std::move(cand);
            }
        }
    }
    return best;
}

SynthesizedCircuit synthesize_small(
    const SmallFunc& sf, TargetArch arch, RuleClass rc, CircuitInputKind ik,
    const std::vector<std::string>& in_names) {

    SynthesizedCircuit best;
    auto consider = [&](SynthesizedCircuit c) {
        if (c.output_node >= 0 && is_better(c, best, arch)) best = std::move(c);
    };

    consider(synth_small_exact_bfs(sf, arch, rc, ik, in_names));
    if (best.output_node >= 0 && best.op_count <= 4) return best;

    consider(synth_small_qm(sf, arch, rc, ik, in_names));
    consider(synth_small_anf(sf, arch, rc, ik, in_names));
    consider(synth_small_bdd(sf, arch, rc, ik, in_names));
    if (sf.n == 5 && (best.output_node < 0 || best.op_count > 5)) {
        consider(synth_small_shannon_mitm(sf, arch, rc, ik, in_names));
    }
    return best;
}

// ============================================================================
// 9-Variable (512-bit) Universal Synthesizers for MooreDirect9
// ============================================================================

inline uint8_t eval_table512(const std::array<uint64_t, 8>& tbl, uint32_t idx9) {
    return static_cast<uint8_t>((tbl[idx9 >> 6] >> (idx9 & 63)) & 1ULL);
}

// Note on MooreDirect9 input index mapping:
// input_names = {"nw", "n", "ne", "w", "c", "e", "sw", "s", "se"}
// input i corresponds to bit (8 - i) of idx9!
// i=0: nw (bit 8), i=1: n (bit 7), ..., i=4: c (bit 4), ..., i=8: se (bit 0).
inline uint32_t moore_input_bit(int inp_idx) {
    return 1u << (8 - inp_idx);
}

// --- Strategy 2A: ROBDD with Complement Edges + Dynamic Variable Sifting ---

BddEdge build_moore9_bdd(
    BddManager& mgr,
    const std::array<uint64_t, 8>& tbl,
    const std::vector<int>& order,
    int level,
    uint32_t idx9) {

    if (level == 9) {
        return eval_table512(tbl, idx9) ? BDD_ONE : BDD_ZERO;
    }
    uint32_t bit = moore_input_bit(order[level]);
    BddEdge lo = build_moore9_bdd(mgr, tbl, order, level + 1, idx9);
    BddEdge hi = build_moore9_bdd(mgr, tbl, order, level + 1, idx9 | bit);
    return mgr.mk(static_cast<uint8_t>(level), hi, lo);
}

uint32_t bdd_size_for_order(const std::array<uint64_t, 8>& tbl, const std::vector<int>& order) {
    BddManager mgr;
    BddEdge root = build_moore9_bdd(mgr, tbl, order, 0, 0);
    return mgr.count_reachable(root);
}

SynthesizedCircuit synth_moore9_robdd_sift(const Rule& rule, TargetArch arch, const std::vector<std::string>& in_names) {
    // Compute Boolean influence of each variable to craft smart initial orderings
    std::array<uint32_t, 9> infl{};
    for (int v = 0; v < 9; ++v) {
        uint32_t bit = moore_input_bit(v);
        uint32_t cnt = 0;
        for (uint32_t idx = 0; idx < 512; ++idx) {
            if ((idx & bit) == 0 && rule.eval_binary(idx) != rule.eval_binary(idx | bit)) {
                ++cnt;
            }
        }
        infl[v] = cnt;
    }

    std::vector<int> ord_natural = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<int> ord_center = {4, 1, 3, 5, 7, 0, 2, 6, 8};
    std::vector<int> ord_infl = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    std::sort(ord_infl.begin(), ord_infl.end(), [&](int a, int b) {
        if (infl[a] != infl[b]) return infl[a] > infl[b];
        return a < b;
    });

    std::vector<int> best_order = ord_natural;
    uint32_t best_nodes = bdd_size_for_order(rule.table, ord_natural);
    for (const auto& cand : {ord_center, ord_infl}) {
        uint32_t sz = bdd_size_for_order(rule.table, cand);
        if (sz < best_nodes) {
            best_nodes = sz;
            best_order = cand;
        }
    }

    // Two-pass Rudell variable sifting
    for (int pass = 0; pass < 2; ++pass) {
        bool improved = false;
        for (int var = 0; var < 9; ++var) {
            if (infl[var] == 0) continue; // dead variable has no effect
            int pos = -1;
            for (int i = 0; i < 9; ++i) {
                if (best_order[i] == var) { pos = i; break; }
            }
            std::vector<int> base = best_order;
            base.erase(base.begin() + pos);

            int best_pos = pos;
            for (int p = 0; p < 9; ++p) {
                if (p == pos) continue;
                std::vector<int> trial = base;
                trial.insert(trial.begin() + p, var);
                uint32_t sz = bdd_size_for_order(rule.table, trial);
                if (sz < best_nodes) {
                    best_nodes = sz;
                    best_pos = p;
                    improved = true;
                }
            }
            if (best_pos != pos) {
                best_order = base;
                best_order.insert(best_order.begin() + best_pos, var);
            }
        }
        if (!improved) break;
    }

    BddManager mgr;
    BddEdge root = build_moore9_bdd(mgr, rule.table, best_order, 0, 0);
    CircuitBuilder cb(arch, 9);
    int32_t out_node = emit_bdd_to_circuit(cb, mgr, root, best_order);
    return finalize_circuit(cb, out_node, RuleClass::MooreGeneral, CircuitInputKind::MooreDirect9, in_names, "ROBDD-Sift");
}

// --- Strategy 2B: Lupanov 4-Russians (Bottom 3 vars + 6-level BSL tree) — Ultra-compact on ARM64! ---

SynthesizedCircuit synth_moore9_lupanov3_bsl(
    const Rule& rule, TargetArch arch, const std::vector<std::string>& in_names) {

    // Pick the best bottom-3 variable choice (out of all 84 combinations) minimizing unique 3-var leaves!
    std::array<int, 3> best_bot = {6, 7, 8};
    int best_unique = 1000;

    for (int b0 = 0; b0 < 9; ++b0) {
        for (int b1 = b0 + 1; b1 < 9; ++b1) {
            for (int b2 = b1 + 1; b2 < 9; ++b2) {
                int top[6];
                int ti = 0;
                for (int v = 0; v < 9; ++v) {
                    if (v != b0 && v != b1 && v != b2) top[ti++] = v;
                }
                uint32_t bm0 = moore_input_bit(b0);
                uint32_t bm1 = moore_input_bit(b1);
                uint32_t bm2 = moore_input_bit(b2);
                uint32_t tm[6];
                for (int i = 0; i < 6; ++i) tm[i] = moore_input_bit(top[i]);

                std::array<uint8_t, 256> seen{};
                int uniq = 0;
                for (uint32_t t = 0; t < 64; ++t) {
                    uint32_t base = 0;
                    for (int i = 0; i < 6; ++i) {
                        if ((t >> i) & 1u) base |= tm[i];
                    }
                    uint8_t fn = 0;
                    for (uint32_t b = 0; b < 8; ++b) {
                        uint32_t idx = base | ((b & 1) ? bm0 : 0) | ((b & 2) ? bm1 : 0) | ((b & 4) ? bm2 : 0);
                        if (rule.eval_binary(idx)) fn |= static_cast<uint8_t>(1u << b);
                    }
                    // Exclude trivial 2-var functions (lo nibble == hi nibble) from unique cost count
                    uint8_t lo = fn & 0x0Fu;
                    uint8_t hi = (fn >> 4) & 0x0Fu;
                    if (lo != hi && !seen[fn]) {
                        seen[fn] = 1;
                        ++uniq;
                    }
                }
                if (uniq < best_unique) {
                    best_unique = uniq;
                    best_bot = {b0, b1, b2};
                }
            }
        }
    }

    int top[6];
    int ti = 0;
    for (int v = 0; v < 9; ++v) {
        if (v != best_bot[0] && v != best_bot[1] && v != best_bot[2]) top[ti++] = v;
    }

    CircuitBuilder cb(arch, 9);
    int32_t x0 = cb.inp(best_bot[0]);
    int32_t x1 = cb.inp(best_bot[1]);
    int32_t x2 = cb.inp(best_bot[2]);

    // Lazily build any of the 16 2-var functions of (x0, x1) on demand (bit 0=(0,0), 1=(1,0), 2=(0,1), 3=(1,1))
    std::array<int32_t, 16> fn2;
    fn2.fill(-1);
    auto get_fn2 = [&](uint8_t nib) -> int32_t {
        if (fn2[nib] >= 0) return fn2[nib];
        int32_t r = -1;
        switch (nib) {
            case 0x0: r = cb.const0(); break;
            case 0xF: r = cb.const1(); break;
            case 0xA: r = x0; break;            // bits 1,3: x0=1
            case 0x5: r = cb.mk_not(x0); break; // bits 0,2: x0=0
            case 0xC: r = x1; break;            // bits 2,3: x1=1
            case 0x3: r = cb.mk_not(x1); break; // bits 0,1: x1=0
            case 0x8: r = cb.mk_and(x0, x1); break;
            case 0xE: r = cb.mk_or(x0, x1); break;
            case 0x6: r = cb.mk_xor(x0, x1); break;
            case 0x9: r = cb.mk_not(cb.mk_xor(x0, x1)); break;
            case 0x2: r = cb.mk_andnot(x0, x1); break; // x0 & ~x1
            case 0x4: r = cb.mk_andnot(x1, x0); break; // x1 & ~x0
            case 0xB: r = cb.mk_ornot(x0, x1); break;  // x0 | ~x1
            case 0xD: r = cb.mk_ornot(x1, x0); break;  // x1 | ~x0
            case 0x7: r = cb.mk_not(cb.mk_and(x0, x1)); break;
            case 0x1: r = cb.mk_not(cb.mk_or(x0, x1)); break;
        }
        fn2[nib] = r;
        return r;
    };

    std::array<int32_t, 256> fn3;
    fn3.fill(-1);
    auto get_fn3 = [&](uint8_t byte) -> int32_t {
        if (fn3[byte] >= 0) return fn3[byte];
        uint8_t lo = byte & 0x0Fu;
        uint8_t hi = (byte >> 4) & 0x0Fu;
        int32_t r = cb.mk_bsl(x2, get_fn2(hi), get_fn2(lo));
        fn3[byte] = r;
        return r;
    };

    uint32_t bm0 = moore_input_bit(best_bot[0]);
    uint32_t bm1 = moore_input_bit(best_bot[1]);
    uint32_t bm2 = moore_input_bit(best_bot[2]);
    uint32_t tm[6];
    for (int i = 0; i < 6; ++i) tm[i] = moore_input_bit(top[i]);

    // Build 64 leaves
    std::array<int32_t, 64> layer{};
    for (uint32_t t = 0; t < 64; ++t) {
        uint32_t base = 0;
        for (int i = 0; i < 6; ++i) {
            if ((t >> i) & 1u) base |= tm[i];
        }
        uint8_t fn = 0;
        for (uint32_t b = 0; b < 8; ++b) {
            uint32_t idx = base | ((b & 1) ? bm0 : 0) | ((b & 2) ? bm1 : 0) | ((b & 4) ? bm2 : 0);
            if (rule.eval_binary(idx)) fn |= static_cast<uint8_t>(1u << b);
        }
        layer[t] = get_fn3(fn);
    }

    // 6-level Shannon-BSL mux tree (63 BSL ops max on ARM64!)
    int count = 64;
    for (int lvl = 0; lvl < 6; ++lvl) {
        int32_t sel = cb.inp(top[lvl]);
        int half = count >> 1;
        for (int i = 0; i < half; ++i) {
            layer[i] = cb.mk_bsl(sel, layer[2 * i + 1], layer[2 * i]);
        }
        count = half;
    }

    return finalize_circuit(cb, layer[0], RuleClass::MooreGeneral, CircuitInputKind::MooreDirect9, in_names, "Lupanov3-BSL");
}

// --- Strategy 2C: Lupanov 4-Russians Reed-Muller Stripes (Bottom 4 vars + Top 5 vars) ---
// Bounds ANY worst-case random 512-bit rule to <= 158 Metal GPU ops AND <= 130 ARM64 ops!

SynthesizedCircuit synth_moore9_lupanov4_rm(
    const Rule& rule, TargetArch arch, const std::vector<std::string>& in_names, bool use_bsl_top) {

    // Evaluate a few candidate bottom-4 variable subsets and pick the lowest-cost one
    // (Natural split + center/orthogonal splits -> fast and catches symmetry!)
    const std::array<std::array<int, 4>, 6> splits = {{
        {5, 6, 7, 8},
        {0, 1, 2, 3},
        {0, 2, 6, 8}, // 4 corners at bottom
        {1, 3, 5, 7}, // 4 edges at bottom
        {0, 1, 7, 8},
        {2, 3, 4, 5}
    }};

    SynthesizedCircuit best;

    for (const auto& bot : splits) {
        int top[5];
        int ti = 0;
        for (int v = 0; v < 9; ++v) {
            if (v != bot[0] && v != bot[1] && v != bot[2] && v != bot[3]) top[ti++] = v;
        }

        uint32_t bm[4], tm[5];
        for (int i = 0; i < 4; ++i) bm[i] = moore_input_bit(bot[i]);
        for (int i = 0; i < 5; ++i) tm[i] = moore_input_bit(top[i]);

        // Extract 32 16-bit truth tables (one per top-5 assignment)
        std::array<uint16_t, 32> slice{};
        for (uint32_t t = 0; t < 32; ++t) {
            uint32_t base = 0;
            for (int i = 0; i < 5; ++i) {
                if ((t >> i) & 1u) base |= tm[i];
            }
            uint16_t fn = 0;
            for (uint32_t b = 0; b < 16; ++b) {
                uint32_t idx = base;
                for (int i = 0; i < 4; ++i) {
                    if ((b >> i) & 1u) idx |= bm[i];
                }
                if (rule.eval_binary(idx)) fn |= static_cast<uint16_t>(1u << b);
            }
            slice[t] = fn;
        }

        // If using Reed-Muller mux on top 5 vars, transform top 5 slices via 5-var Mobius transform
        if (!use_bsl_top) {
            for (int b = 0; b < 5; ++b) {
                for (uint32_t t = 0; t < 32; ++t) {
                    if ((t >> b) & 1u) slice[t] ^= slice[t ^ (1u << b)];
                }
            }
        }

        // Transform each 16-bit slice to its 4-var ANF (Reed-Muller) mask
        std::array<uint16_t, 32> anf{};
        for (uint32_t t = 0; t < 32; ++t) {
            uint16_t a = slice[t];
            for (int b = 0; b < 4; ++b) {
                for (uint32_t x = 0; x < 16; ++x) {
                    if ((x >> b) & 1u) {
                        if ((a >> (x ^ (1u << b))) & 1u) a ^= static_cast<uint16_t>(1u << x);
                    }
                }
            }
            anf[t] = a;
        }

        CircuitBuilder cb(arch, 9);
        int32_t bx0 = cb.inp(bot[0]);
        int32_t bx1 = cb.inp(bot[1]);
        int32_t bx2 = cb.inp(bot[2]);
        int32_t bx3 = cb.inp(bot[3]);

        // 16 monomials of bottom 4 variables (11 AND ops total; DCE cleans unused ones!)
        std::array<int32_t, 16> mon{};
        mon[0]  = cb.const1();
        mon[1]  = bx0;
        mon[2]  = bx1;
        mon[4]  = bx2;
        mon[8]  = bx3;
        mon[3]  = cb.mk_and(bx0, bx1);
        mon[5]  = cb.mk_and(bx0, bx2);
        mon[6]  = cb.mk_and(bx1, bx2);
        mon[9]  = cb.mk_and(bx0, bx3);
        mon[10] = cb.mk_and(bx1, bx3);
        mon[12] = cb.mk_and(bx2, bx3);
        mon[7]  = cb.mk_and(mon[3], bx2);
        mon[11] = cb.mk_and(mon[3], bx3);
        mon[13] = cb.mk_and(mon[5], bx3);
        mon[14] = cb.mk_and(mon[6], bx3);
        mon[15] = cb.mk_and(mon[7], bx3);

        // Partition the 16 monomials into 5 stripes:
        // Stripe 0: {1, 2, 4}      (3 monomials -> 4 XOR subsets)
        // Stripe 1: {8, 3, 5}      (3 monomials -> 4 XOR subsets)
        // Stripe 2: {6, 9, 10}     (3 monomials -> 4 XOR subsets)
        // Stripe 3: {12, 7, 11}    (3 monomials -> 4 XOR subsets)
        // Stripe 4: {0, 13, 14, 15}(4 monomials -> 11 subsets; bit 0 = const1 = Not!)
        auto build_stripe3 = [&](int m0, int m1, int m2) -> std::array<int32_t, 8> {
            std::array<int32_t, 8> s{};
            s[0] = cb.const0();
            s[1] = mon[m0];
            s[2] = mon[m1];
            s[4] = mon[m2];
            s[3] = cb.mk_xor(mon[m0], mon[m1]);
            s[5] = cb.mk_xor(mon[m0], mon[m2]);
            s[6] = cb.mk_xor(mon[m1], mon[m2]);
            s[7] = cb.mk_xor3(mon[m0], mon[m1], mon[m2]);
            return s;
        };

        auto st0 = build_stripe3(1, 2, 4);
        auto st1 = build_stripe3(8, 3, 5);
        auto st2 = build_stripe3(6, 9, 10);
        auto st3 = build_stripe3(12, 7, 11);

        // Stripe 4 built lazily so unused ~subsets are never even created
        auto st4_base = build_stripe3(13, 14, 15);
        std::array<int32_t, 16> st4;
        st4.fill(-1);
        auto get_st4 = [&](uint32_t idx4) -> int32_t {
            if (st4[idx4] >= 0) return st4[idx4];
            uint32_t sub = idx4 >> 1;
            int32_t v = st4_base[sub];
            if (idx4 & 1u) v = cb.mk_not(v);
            st4[idx4] = v;
            return v;
        };

        auto extract_idx3 = [](uint16_t a, int b0, int b1, int b2) -> uint32_t {
            return (((a >> b0) & 1u) << 0) | (((a >> b1) & 1u) << 1) | (((a >> b2) & 1u) << 2);
        };

        // Compute the 32 4-var leaves, each in <= 2 Xor3 ops!
        std::array<int32_t, 32> leaves{};
        for (uint32_t t = 0; t < 32; ++t) {
            uint16_t a = anf[t];
            uint32_t i0 = extract_idx3(a, 1, 2, 4);
            uint32_t i1 = extract_idx3(a, 8, 3, 5);
            uint32_t i2 = extract_idx3(a, 6, 9, 10);
            uint32_t i3 = extract_idx3(a, 12, 7, 11);
            uint32_t i4 = ((a & 1u) << 0) | (((a >> 13) & 1u) << 1) |
                          (((a >> 14) & 1u) << 2) | (((a >> 15) & 1u) << 3);

            std::vector<int32_t> parts;
            parts.reserve(5);
            if (i0) parts.push_back(st0[i0]);
            if (i1) parts.push_back(st1[i1]);
            if (i2) parts.push_back(st2[i2]);
            if (i3) parts.push_back(st3[i3]);
            if (i4) parts.push_back(get_st4(i4));
            leaves[t] = cb.mk_xor_many(parts);
        }

        int32_t root = -1;
        if (use_bsl_top) {
            // 5-level BSL tree (31 BSL ops on ARM64!)
            int count = 32;
            for (int lvl = 0; lvl < 5; ++lvl) {
                int32_t sel = cb.inp(top[lvl]);
                int half = count >> 1;
                for (int i = 0; i < half; ++i) {
                    leaves[i] = cb.mk_bsl(sel, leaves[2 * i + 1], leaves[2 * i]);
                }
                count = half;
            }
            root = leaves[0];
        } else {
            // (2 + 3) Reed-Muller mux tree: 1 + 40 + 4 + 11 = 56 ops max on MetalGPU!
            // Inner 2 vars: top[0], top[1] (bits 0, 1 of t)
            // Outer 3 vars: top[2], top[3], top[4] (bits 2, 3, 4 of t)
            int32_t t0 = cb.inp(top[0]);
            int32_t t1 = cb.inp(top[1]);
            int32_t t01 = cb.mk_and(t0, t1);

            std::array<int32_t, 8> mid{};
            for (uint32_t u = 0; u < 8; ++u) {
                uint32_t base = u << 2;
                int32_t p0 = leaves[base + 0];
                int32_t p1 = cb.mk_and(t0, leaves[base + 1]);
                int32_t p2 = cb.mk_and(t1, leaves[base + 2]);
                int32_t p3 = cb.mk_and(t01, leaves[base + 3]);
                mid[u] = cb.mk_xor_many({p0, p1, p2, p3});
            }

            int32_t t2 = cb.inp(top[2]);
            int32_t t3 = cb.inp(top[3]);
            int32_t t4 = cb.inp(top[4]);
            int32_t t23 = cb.mk_and(t2, t3);
            int32_t t24 = cb.mk_and(t2, t4);
            int32_t t34 = cb.mk_and(t3, t4);
            int32_t t234 = cb.mk_and(t23, t4);

            std::vector<int32_t> top_terms = {
                mid[0],
                cb.mk_and(t2, mid[1]),
                cb.mk_and(t3, mid[2]),
                cb.mk_and(t23, mid[3]),
                cb.mk_and(t4, mid[4]),
                cb.mk_and(t24, mid[5]),
                cb.mk_and(t34, mid[6]),
                cb.mk_and(t234, mid[7])
            };
            root = cb.mk_xor_many(top_terms);
        }

        auto cand = finalize_circuit(
            cb, root, RuleClass::MooreGeneral, CircuitInputKind::MooreDirect9,
            in_names, use_bsl_top ? "Lupanov4-RM-BSL" : "Lupanov4-RM-Xor3");
        if (is_better(cand, best, arch)) best = std::move(cand);
    }

    return best;
}

// --- Strategy 2D: Paar-Xor3 Linear GF(2) Matrix CSE + Horner RM / BSL Decomposition ---
// Splits 9 variables into (top_n, bot_n) = (4, 5) or (5, 4), builds the 2^bot_n Reed-Muller
// monomial basis, synthesizes the (2^top_n x 2^bot_n) GF(2) coefficient matrix using greedy
// triple-XOR3 / pair-XOR / Not-const1 cancellation, and combines the 2^top_n leaves via
// either a 25-op/53-op Horner-factored RM-Xor3 mux (MetalGPU) or 15-op/31-op BSL tree (ARM64)!

std::vector<int32_t> emit_paar_xor3_matrix(
    CircuitBuilder& cb,
    int R,
    std::vector<int32_t> basis_nodes,
    std::vector<uint32_t> cols,
    bool pair_boost) {

    std::vector<int> w(R, 0);
    for (size_t c = 0; c < cols.size(); ++c) {
        uint32_t m = cols[c];
        while (m) {
            int r = __builtin_ctz(m);
            w[r]++;
            m &= m - 1;
        }
    }

    std::vector<int> act;
    std::vector<int> act2;
    act.reserve(96);
    act2.reserve(96);

    while (true) {
        const int curC = static_cast<int>(cols.size());
        act.clear();
        act2.clear();
        for (int c = 0; c < curC; ++c) {
            uint32_t m = cols[c];
            if (m != 0) {
                act.push_back(c);
                if (c != 0 && __builtin_popcount(m) >= 2) act2.push_back(c);
            }
        }

        uint32_t even_rows = 0;
        for (int r = 0; r < R; ++r) {
            if (w[r] >= 2 && (w[r] & 1) == 0) even_rows |= (1u << r);
        }

        int best_type = 0; // 1 = pair (i,j), 2 = triple (i,j,k)
        int bi = -1, bj = -1, bk = -1;
        int best_score = 0;
        uint32_t best_shared = 0;

        // 1. Evaluate all triples of non-const1 columns (each costs 1 Xor3, saves 1 op per shared row!)
        const int A2 = static_cast<int>(act2.size());
        for (int ii = 0; ii < A2; ++ii) {
            int i = act2[ii];
            uint32_t mi = cols[i];
            for (int jj = ii + 1; jj < A2; ++jj) {
                int j = act2[jj];
                uint32_t mij = mi & cols[j];
                if (__builtin_popcount(mij) < 2) continue;
                for (int kk = jj + 1; kk < A2; ++kk) {
                    int k = act2[kk];
                    uint32_t mijk = mij & cols[k];
                    int cnt = __builtin_popcount(mijk);
                    if (cnt < 2) continue;
                    int score = (cnt - 1) * 100 + cnt;
                    if (score > best_score) {
                        best_score = score;
                        best_type = 2;
                        bi = i; bj = j; bk = k;
                        best_shared = mijk;
                    }
                }
            }
        }

        // 2. Evaluate all pairs (including col 0 = const1 -> Not(c_j), which saves 1 op in EVERY shared row!)
        const int A = static_cast<int>(act.size());
        for (int ii = 0; ii < A; ++ii) {
            int i = act[ii];
            uint32_t mi = cols[i];
            if (__builtin_popcount(mi) < 2) continue;
            for (int jj = ii + 1; jj < A; ++jj) {
                int j = act[jj];
                uint32_t mij = mi & cols[j];
                int cnt = __builtin_popcount(mij);
                if (cnt < 2) continue;
                int exact_save = (i == 0) ? cnt : __builtin_popcount(mij & even_rows);
                int net = exact_save - 1;
                int score = net * 100 + cnt + (pair_boost ? (cnt * 12) : 0);
                if (exact_save >= 2 || (best_type == 0 && cnt >= 3) || (pair_boost && cnt >= 5)) {
                    if (score > best_score) {
                        best_score = score;
                        best_type = 1;
                        bi = i; bj = j; bk = -1;
                        best_shared = mij;
                    }
                }
            }
        }

        if (best_type == 0) break;

        if (best_type == 2) {
            int32_t nd = cb.mk_xor3(basis_nodes[bi], basis_nodes[bj], basis_nodes[bk]);
            cols[bi] &= ~best_shared;
            cols[bj] &= ~best_shared;
            cols[bk] &= ~best_shared;
            cols.push_back(best_shared);
            basis_nodes.push_back(nd);
            uint32_t m = best_shared;
            while (m) { int r = __builtin_ctz(m); w[r] -= 2; m &= m - 1; }
        } else {
            int32_t nd = (bi == 0) ? cb.mk_not(basis_nodes[bj])
                                   : cb.mk_xor(basis_nodes[bi], basis_nodes[bj]);
            cols[bi] &= ~best_shared;
            cols[bj] &= ~best_shared;
            cols.push_back(best_shared);
            basis_nodes.push_back(nd);
            uint32_t m = best_shared;
            while (m) { int r = __builtin_ctz(m); w[r] -= 1; m &= m - 1; }
        }
    }

    // Finish each row with Xor3/Xor + optional Not for remaining col[0]
    std::vector<int32_t> leaves(R, cb.const0());
    std::vector<int32_t> terms;
    terms.reserve(16);
    for (int r = 0; r < R; ++r) {
        terms.clear();
        bool has_c0 = ((cols[0] >> r) & 1u) != 0;
        for (size_t c = 1; c < cols.size(); ++c) {
            if ((cols[c] >> r) & 1u) terms.push_back(basis_nodes[c]);
        }
        int32_t leaf = cb.mk_xor_many(terms);
        if (has_c0) leaf = cb.mk_not(leaf);
        leaves[r] = leaf;
    }
    return leaves;
}

SynthesizedCircuit synth_moore9_paar_xor3(
    const Rule& rule, TargetArch arch, const std::vector<std::string>& in_names) {

    SynthesizedCircuit best;

    auto run_split = [&](int top_n, const std::vector<int>& bot, bool bsl_top, bool pair_boost) {
        const int bot_n = 9 - top_n;
        std::vector<int> top;
        top.reserve(top_n);
        for (int v = 0; v < 9; ++v) {
            if (std::find(bot.begin(), bot.end(), v) == bot.end()) top.push_back(v);
        }

        const int R = 1 << top_n;
        const int C = 1 << bot_n;

        uint32_t bm[5], tm[5];
        for (int i = 0; i < bot_n; ++i) bm[i] = moore_input_bit(bot[i]);
        for (int i = 0; i < top_n; ++i) tm[i] = moore_input_bit(top[i]);

        std::vector<uint32_t> slice(R, 0);
        for (int t = 0; t < R; ++t) {
            uint32_t base = 0;
            for (int i = 0; i < top_n; ++i) if ((t >> i) & 1) base |= tm[i];
            uint32_t fn = 0;
            for (int b = 0; b < C; ++b) {
                uint32_t idx = base;
                for (int i = 0; i < bot_n; ++i) if ((b >> i) & 1) idx |= bm[i];
                if (rule.eval_binary(idx)) fn |= (1u << b);
            }
            slice[t] = fn;
        }

        // Top Mobius transform for Reed-Muller mux
        if (!bsl_top) {
            for (int b = 0; b < top_n; ++b) {
                for (int t = 0; t < R; ++t) {
                    if ((t >> b) & 1) slice[t] ^= slice[t ^ (1 << b)];
                }
            }
        }

        // Bottom Mobius transform -> build C column bitmasks (each R bits)
        std::vector<uint32_t> cols(C, 0);
        for (int t = 0; t < R; ++t) {
            uint32_t a = slice[t];
            for (int b = 0; b < bot_n; ++b) {
                for (int x = 0; x < C; ++x) {
                    if ((x >> b) & 1) {
                        if ((a >> (x ^ (1 << b))) & 1u) a ^= (1u << x);
                    }
                }
            }
            for (int c = 0; c < C; ++c) {
                if ((a >> c) & 1u) cols[c] |= (1u << t);
            }
        }

        CircuitBuilder cb(arch, 9);
        // Build all 2^bot_n monomials of bottom variables (11 ops for bot=4, 26 ops for bot=5)
        std::vector<int32_t> mon(C, -1);
        mon[0] = cb.const1();
        for (int i = 0; i < bot_n; ++i) mon[1 << i] = cb.inp(bot[i]);
        for (int m = 1; m < C; ++m) {
            if (mon[m] >= 0) continue;
            int lsb = m & -m;
            mon[m] = cb.mk_and(mon[m ^ lsb], mon[lsb]);
        }

        std::vector<int32_t> leaves = emit_paar_xor3_matrix(cb, R, mon, std::move(cols), pair_boost);

        int32_t root = -1;
        if (bsl_top) {
            int count = R;
            for (int lvl = 0; lvl < top_n; ++lvl) {
                int32_t sel = cb.inp(top[lvl]);
                int half = count >> 1;
                for (int i = 0; i < half; ++i) {
                    leaves[i] = cb.mk_bsl(sel, leaves[2 * i + 1], leaves[2 * i]);
                }
                count = half;
            }
            root = leaves[0];
        } else if (top_n == 4) {
            // 25-op Horner-factored (2+2) RM-Xor3 mux (ZERO t01/t23 monomials needed!)
            // g0 ^ (t0 & g1) ^ (t1 & (g2 ^ (t0 & g3))) = 5 ops per 4-to-1 mux!
            int32_t t0 = cb.inp(top[0]);
            int32_t t1 = cb.inp(top[1]);
            int32_t t2 = cb.inp(top[2]);
            int32_t t3 = cb.inp(top[3]);
            auto rm4 = [&](int32_t a, int32_t b, int32_t c, int32_t d, int32_t s0, int32_t s1) {
                int32_t p3 = cb.mk_and(s0, d);
                int32_t q2 = cb.mk_xor(c, p3);
                int32_t p2 = cb.mk_and(s1, q2);
                int32_t p1 = cb.mk_and(s0, b);
                return cb.mk_xor3(a, p1, p2);
            };
            int32_t m0 = rm4(leaves[0],  leaves[1],  leaves[2],  leaves[3],  t0, t1);
            int32_t m1 = rm4(leaves[4],  leaves[5],  leaves[6],  leaves[7],  t0, t1);
            int32_t m2 = rm4(leaves[8],  leaves[9],  leaves[10], leaves[11], t0, t1);
            int32_t m3 = rm4(leaves[12], leaves[13], leaves[14], leaves[15], t0, t1);
            root = rm4(m0, m1, m2, m3, t2, t3);
        } else {
            // top_n == 5: 50-op shared-t01 (4x rm8 + outer rm4) RM-Xor3 mux!
            int32_t t0 = cb.inp(top[0]);
            int32_t t1 = cb.inp(top[1]);
            int32_t t2 = cb.inp(top[2]);
            int32_t t01 = cb.mk_and(t0, t1);
            int32_t mid[4];
            for (int u = 0; u < 4; ++u) {
                int base = u << 3;
                int32_t p5 = cb.mk_and(t0,  leaves[base + 5]);
                int32_t p6 = cb.mk_and(t1,  leaves[base + 6]);
                int32_t p7 = cb.mk_and(t01, leaves[base + 7]);
                int32_t inner = cb.mk_xor(cb.mk_xor3(leaves[base + 4], p5, p6), p7);
                int32_t pt2 = cb.mk_and(t2, inner);
                int32_t p1 = cb.mk_and(t0,  leaves[base + 1]);
                int32_t p2 = cb.mk_and(t1,  leaves[base + 2]);
                int32_t p3 = cb.mk_and(t01, leaves[base + 3]);
                mid[u] = cb.mk_xor3(cb.mk_xor3(leaves[base + 0], p1, p2), p3, pt2);
            }
            int32_t t3 = cb.inp(top[3]);
            int32_t t4 = cb.inp(top[4]);
            int32_t q2 = cb.mk_xor(mid[2], cb.mk_and(t3, mid[3]));
            root = cb.mk_xor3(mid[0], cb.mk_and(t3, mid[1]), cb.mk_and(t4, q2));
        }

        const char* strat = (top_n == 4)
            ? (bsl_top ? "PaarXor3-45-BSL" : "PaarXor3-45-RM")
            : (bsl_top ? "PaarXor3-54-BSL" : "PaarXor3-54-RM");
        auto cand = finalize_circuit(cb, root, RuleClass::MooreGeneral, CircuitInputKind::MooreDirect9, in_names, strat);
        if (is_better(cand, best, arch)) best = std::move(cand);
    };

    // Diverse bottom-5 variable subsets (for top=4, bot=5)
    static const std::array<std::array<int, 5>, 16> splits5 = {{
        {4, 5, 6, 7, 8}, {0, 1, 2, 3, 4}, {0, 2, 4, 6, 8}, {1, 3, 4, 5, 7},
        {0, 1, 2, 7, 8}, {2, 3, 5, 6, 8}, {0, 3, 4, 5, 8}, {1, 2, 4, 6, 7},
        {0, 1, 3, 6, 8}, {0, 2, 3, 5, 7}, {1, 2, 5, 6, 8}, {0, 1, 4, 5, 7},
        {2, 3, 4, 7, 8}, {0, 2, 5, 6, 7}, {1, 3, 5, 6, 8}, {0, 3, 4, 6, 7}
    }};

    // Diverse bottom-4 variable subsets (for top=5, bot=4)
    static const std::array<std::array<int, 4>, 10> splits4 = {{
        {5, 6, 7, 8}, {0, 1, 2, 3}, {0, 2, 6, 8}, {1, 3, 5, 7}, {0, 1, 7, 8},
        {2, 3, 4, 5}, {1, 2, 4, 7}, {0, 3, 5, 8}, {1, 4, 6, 8}, {0, 2, 4, 7}
    }};

    if (arch == TargetArch::MetalGPU) {
        // Fast check on 6 diverse splits (structured/sparse rules finish in < 2ms; random rules use MITM4-Canon32K-RM5)
        for (int i = 0; i < 6; ++i) {
            std::vector<int> b(splits5[i].begin(), splits5[i].end());
            run_split(4, b, false, false);
        }
        for (int i = 0; i < 2; ++i) {
            std::vector<int> b(splits4[i].begin(), splits4[i].end());
            run_split(5, b, false, false);
        }
    } else {
        for (int i = 0; i < 4; ++i) {
            std::vector<int> b(splits4[i].begin(), splits4[i].end());
            run_split(5, b, true, false);
        }
        for (int i = 0; i < 4; ++i) {
            std::vector<int> b(splits5[i].begin(), splits5[i].end());
            run_split(4, b, true, false);
        }
    }

    return best;
}

// --- Strategy 2E: ARM64 Non-Linear 4-Var MITM Pool + 31-op BSL/BCAX Top Tree ---
// Synthesizes 32 4-var leaves in ~40 ops using native ARM64 BSL/BCAX/EOR3/BIC/ORN + 31-op top tree
// -> ~71.5 ops average for arbitrary random 512-bit rules (32% reduction vs PaarXor3!).

SynthesizedCircuit synth_moore9_mitm4_arm64(
    const Rule& rule, const std::vector<std::string>& in_names) {

    std::vector<std::array<int, 4>> all_splits;
    all_splits.reserve(126);
    for (int a = 0; a < 9; ++a)
        for (int b = a + 1; b < 9; ++b)
            for (int c = b + 1; c < 9; ++c)
                for (int d = c + 1; d < 9; ++d)
                    all_splits.push_back({a, b, c, d});

    Mitm4Result best_mr;
    std::array<int, 4> best_bot{5, 6, 7, 8};
    bool best_bcax_top = false;
    int best_total_neon = 999999;

    // Evaluate 40 distinct (5,4) splits prioritizing 4-pipe BSL top trees (31*10=310 vs BCAX 31*12=372).
    // Also opportunistically check BCAX top if a split has collapsed RM leaves (< 28 non-const distinct leaves).
    auto eval_split = [&](const std::array<int, 4>& bot4, bool use_bcax_top) {
        int top5[5], ti = 0;
        for (int v = 0; v < 9; ++v) {
            if (v != bot4[0] && v != bot4[1] && v != bot4[2] && v != bot4[3]) top5[ti++] = v;
        }
        uint32_t bm[4], tm[5];
        for (int i = 0; i < 4; ++i) bm[i] = moore_input_bit(bot4[i]);
        for (int i = 0; i < 5; ++i) tm[i] = moore_input_bit(top5[i]);

        std::vector<uint16_t> tt(32, 0);
        for (int t = 0; t < 32; ++t) {
            uint32_t base = 0;
            for (int i = 0; i < 5; ++i) if ((t >> i) & 1) base |= tm[i];
            uint16_t fn = 0;
            for (int b = 0; b < 16; ++b) {
                uint32_t x = base;
                for (int i = 0; i < 4; ++i) if ((b >> i) & 1) x |= bm[i];
                if (rule.eval_binary(x)) fn |= static_cast<uint16_t>(1u << b);
            }
            tt[t] = fn;
        }
        if (use_bcax_top) {
            // Bcax(hi, lo ^ hi, sel) = hi ^ ((lo ^ hi) & ~sel) -> lo slot holds lo ^ hi!
            for (int b = 0; b < 5; ++b) {
                for (int t = 0; t < 32; ++t) {
                    if (!((t >> b) & 1)) tt[t] ^= tt[t | (1 << b)];
                }
            }
        }

        auto mr = solve_arm64_mitm4(tt, 68);
        if (!mr.ok) return;
        const int top_neon = use_bcax_top ? (31 * 12) : (31 * 10);
        const int total_neon = mr.dce_neon + top_neon;
        if (!best_mr.ok || total_neon < best_total_neon ||
            (total_neon == best_total_neon && mr.dce_gates < best_mr.dce_gates)) {
            best_mr = std::move(mr);
            best_bot = bot4;
            best_bcax_top = use_bcax_top;
            best_total_neon = total_neon;
        }
    };

    // 50 distinct 4-pipe BSL-top splits across C(9,4)=126 (coprime stride 5 hits 50 diverse splits)
    constexpr int NUM_TRIALS = 50;
    for (int s = 0; s < NUM_TRIALS; ++s) {
        eval_split(all_splits[(s * 5) % 126], false);
    }
    // Check if any split collapses significantly under RM/BCAX (e.g. structured/affine top-5 rules)
    int best_rm_split = -1, best_rm_nonzero = 28;
    for (int s = 0; s < 126; ++s) {
        const auto& bot4 = all_splits[s];
        int top5[5], ti = 0;
        for (int v = 0; v < 9; ++v) {
            if (v != bot4[0] && v != bot4[1] && v != bot4[2] && v != bot4[3]) top5[ti++] = v;
        }
        uint32_t bm[4], tm[5];
        for (int i = 0; i < 4; ++i) bm[i] = moore_input_bit(bot4[i]);
        for (int i = 0; i < 5; ++i) tm[i] = moore_input_bit(top5[i]);
        uint16_t tt[32];
        for (int t = 0; t < 32; ++t) {
            uint32_t base = 0;
            for (int i = 0; i < 5; ++i) if ((t >> i) & 1) base |= tm[i];
            uint16_t fn = 0;
            for (int b = 0; b < 16; ++b) {
                uint32_t x = base;
                for (int i = 0; i < 4; ++i) if ((b >> i) & 1) x |= bm[i];
                if (rule.eval_binary(x)) fn |= static_cast<uint16_t>(1u << b);
            }
            tt[t] = fn;
        }
        for (int b = 0; b < 5; ++b)
            for (int t = 0; t < 32; ++t)
                if (!((t >> b) & 1)) tt[t] ^= tt[t | (1 << b)];
        int nz = 0;
        for (int t = 0; t < 32; ++t) if (tt[t] != 0 && tt[t] != 0xFFFFu) nz++;
        if (nz < best_rm_nonzero) { best_rm_nonzero = nz; best_rm_split = s; }
    }
    if (best_rm_split >= 0) {
        eval_split(all_splits[best_rm_split], true);
    }

    if (!best_mr.ok) return SynthesizedCircuit{};

    int top5[5], ti = 0;
    for (int v = 0; v < 9; ++v) {
        if (v != best_bot[0] && v != best_bot[1] && v != best_bot[2] && v != best_bot[3]) top5[ti++] = v;
    }

    CircuitBuilder cb(TargetArch::ARM64, 9);
    int32_t in4[4] = {cb.inp(best_bot[0]), cb.inp(best_bot[1]), cb.inp(best_bot[2]), cb.inp(best_bot[3])};
    auto nodes = emit_mitm4_pool(cb, best_mr, in4);

    std::array<int32_t, 32> layer{};
    for (int t = 0; t < 32; ++t) layer[t] = nodes[best_mr.target_id[t]];

    int count = 32;
    for (int lvl = 0; lvl < 5; ++lvl) {
        int32_t sel = cb.inp(top5[lvl]);
        int half = count >> 1;
        for (int i = 0; i < half; ++i) {
            layer[i] = best_bcax_top
                ? cb.mk_bcax(layer[2 * i + 1], layer[2 * i], sel)
                : cb.mk_bsl(sel, layer[2 * i + 1], layer[2 * i]);
        }
        count = half;
    }

    return finalize_circuit(
        cb, layer[0], RuleClass::MooreGeneral, CircuitInputKind::MooreDirect9,
        in_names, best_bcax_top ? "MITM4-NL-BCAX" : "MITM4-NL-BSL");
}

// --- Strategy 2F: MetalGPU Complement-Canonical 32K MITM Pool + 50-op Zero-Negation-Cost RM5 ---
// Uses ONLY 1-cycle Apple AGX ops (And, Or, AndNot, OrNot, Xor, Xor3, Not).
// Absorbs ALL 31 leaf negations L_1..L_31 into AndNot inside RM5 for ZERO extra ops!
// -> ~97 ops average for arbitrary random 512-bit rules (down from 116.4!).

SynthesizedCircuit synth_moore9_mitm4_canon32k_gpu(
    const Rule& rule, const std::vector<std::string>& in_names) {

    std::vector<std::array<int, 4>> all_splits;
    all_splits.reserve(126);
    for (int a = 0; a < 9; ++a)
        for (int b = a + 1; b < 9; ++b)
            for (int c = b + 1; c < 9; ++c)
                for (int d = c + 1; d < 9; ++d)
                    all_splits.push_back({a, b, c, d});

    auto extract_rm = [&](const std::array<int, 4>& bot4) {
        int top5[5], ti = 0;
        for (int v = 0; v < 9; ++v) {
            if (v != bot4[0] && v != bot4[1] && v != bot4[2] && v != bot4[3]) top5[ti++] = v;
        }
        uint32_t bm[4], tm[5];
        for (int i = 0; i < 4; ++i) bm[i] = moore_input_bit(bot4[i]);
        for (int i = 0; i < 5; ++i) tm[i] = moore_input_bit(top5[i]);

        std::vector<uint16_t> tt(32, 0);
        for (int t = 0; t < 32; ++t) {
            uint32_t base = 0;
            for (int i = 0; i < 5; ++i) if ((t >> i) & 1) base |= tm[i];
            uint16_t fn = 0;
            for (int b = 0; b < 16; ++b) {
                uint32_t x = base;
                for (int i = 0; i < 4; ++i) if ((b >> i) & 1) x |= bm[i];
                if (rule.eval_binary(x)) fn |= static_cast<uint16_t>(1u << b);
            }
            tt[t] = fn;
        }
        for (int b = 0; b < 5; ++b) {
            for (int t = 0; t < 32; ++t) {
                if ((t >> b) & 1) tt[t] ^= tt[t ^ (1 << b)];
            }
        }
        return tt;
    };

    Mitm4Result best_mr;
    std::array<int, 4> best_bot{5, 6, 7, 8};
    std::vector<uint16_t> best_tt;
    int best_agx = 999999;
    int best_ops = 9999;

    auto score_split = [](const Mitm4Result& mr, const std::vector<uint16_t>& tt, int& out_agx, int& out_ops) {
        auto iv = [&](int u) { return mr.pool[mr.target_id[u]] != tt[u]; };
        int rm5_ops = 1, rm5_agx = 10; // t01 = t0 & t1
        for (int u = 0; u < 4; ++u) {
            int bs = u << 3;
            bool can_bcax = iv(bs + 5) || iv(bs + 6) || iv(bs + 7);
            rm5_ops += (can_bcax ? 4 : 5) + 6;
            rm5_agx += (can_bcax ? (16 + 20 + 13) : (30 + 13 + 10)) + (40 + 26);
        }
        rm5_ops += (iv(24) ? 4 : 5);
        rm5_agx += (iv(24) ? (16 + 20 + 13) : (30 + 10 + 13));
        bool inv0 = iv(0);
        bool can_abs = iv(1) || iv(2) || iv(3) || iv(4) || iv(8) || iv(16);
        int extra_not = (inv0 && !can_abs) ? mr.root_not : 0;
        out_ops = mr.dce_gates + rm5_ops + extra_not;
        out_agx = mr.dce_agx + rm5_agx + extra_not * 10;
    };

    // Evaluate 48 diverse (5,4) splits selecting by real M5 Pro AGX cycle score (tie-break op count)!
    constexpr int NUM_SPLITS = 48;
    for (int s = 0; s < NUM_SPLITS; ++s) {
        const auto& bot4 = all_splits[(s * 5) % 126];
        auto tt = extract_rm(bot4);
        int rb = (s & 1) ? 1000 : 0;
        auto mr = solve_gpu_canon32k_mitm4(tt, rb, 64, 220);
        if (mr.ok) {
            int agx = 0, ops = 0;
            score_split(mr, tt, agx, ops);
            if (agx < best_agx || (agx == best_agx && ops < best_ops)) {
                best_agx = agx;
                best_ops = ops;
                best_mr = std::move(mr);
                best_bot = bot4;
                best_tt = std::move(tt);
            }
        }
    }

    // Refine best split with alternate rank_bonus / bcax_pen schedules
    if (best_mr.ok) {
        for (int rb : {0, 1000, 2500}) {
            auto mr = solve_gpu_canon32k_mitm4(best_tt, rb, 64, 200);
            if (mr.ok) {
                int agx = 0, ops = 0;
                score_split(mr, best_tt, agx, ops);
                if (agx < best_agx || (agx == best_agx && ops < best_ops)) {
                    best_agx = agx;
                    best_ops = ops;
                    best_mr = std::move(mr);
                }
            }
        }
    }

    if (!best_mr.ok) return SynthesizedCircuit{};

    int top5[5], ti = 0;
    for (int v = 0; v < 9; ++v) {
        if (v != best_bot[0] && v != best_bot[1] && v != best_bot[2] && v != best_bot[3]) top5[ti++] = v;
    }

    CircuitBuilder cb(TargetArch::MetalGPU, 9);
    int32_t in4[4] = {cb.inp(best_bot[0]), cb.inp(best_bot[1]), cb.inp(best_bot[2]), cb.inp(best_bot[3])};
    auto nodes = emit_mitm4_pool(cb, best_mr, in4);

    int32_t leaf_nd[32];
    bool leaf_inv[32];
    for (int u = 0; u < 32; ++u) {
        int id = best_mr.target_id[u];
        leaf_nd[u] = nodes[id];
        leaf_inv[u] = (best_mr.pool[id] != best_tt[u]);
    }

    // 45-46 op Bcax-fused shared-t01 RM5 mux absorbing ALL 31 leaf negations leaf_inv[1..31] at 0 extra ops,
    // PLUS zero-cost root_not absorption by flipping ONE AndNot(sel, x) on the root XOR path to OrNot(x, sel)!
    int32_t t0 = cb.inp(top5[0]);
    int32_t t1 = cb.inp(top5[1]);
    int32_t t2 = cb.inp(top5[2]);
    int32_t t3 = cb.inp(top5[3]);
    int32_t t4 = cb.inp(top5[4]);
    int32_t t01 = cb.mk_and(t0, t1);

    bool need_root_flip = leaf_inv[0];
    auto gate_sel = [&](int32_t sel, int32_t nd, bool inv, bool on_root_xor_path) -> int32_t {
        if (inv) {
            if (on_root_xor_path && need_root_flip) {
                need_root_flip = false;
                return cb.mk_ornot(nd, sel);
            }
            return cb.mk_andnot(sel, nd);
        }
        return cb.mk_and(sel, nd);
    };

    int32_t m_nd[4];
    bool m_inv[4];
    for (int u = 0; u < 4; ++u) {
        int base = u << 3;
        bool on_root = (u == 0);
        // Fuse L4 ^ (sel & ~L_k) -> Bcax(L4, sel, L_k) whenever any of {5,6,7} is inverted (4 ops instead of 5!)
        int32_t inner = -1;
        if (leaf_inv[base + 5]) {
            int32_t b5 = cb.mk_bcax(leaf_nd[base + 4], t0, leaf_nd[base + 5]);
            int32_t p6 = gate_sel(t1,  leaf_nd[base + 6], leaf_inv[base + 6], false);
            int32_t p7 = gate_sel(t01, leaf_nd[base + 7], leaf_inv[base + 7], false);
            inner = cb.mk_xor3(b5, p6, p7);
        } else if (leaf_inv[base + 6]) {
            int32_t b6 = cb.mk_bcax(leaf_nd[base + 4], t1, leaf_nd[base + 6]);
            int32_t p5 = gate_sel(t0,  leaf_nd[base + 5], leaf_inv[base + 5], false);
            int32_t p7 = gate_sel(t01, leaf_nd[base + 7], leaf_inv[base + 7], false);
            inner = cb.mk_xor3(b6, p5, p7);
        } else if (leaf_inv[base + 7]) {
            int32_t b7 = cb.mk_bcax(leaf_nd[base + 4], t01, leaf_nd[base + 7]);
            int32_t p5 = gate_sel(t0,  leaf_nd[base + 5], leaf_inv[base + 5], false);
            int32_t p6 = gate_sel(t1,  leaf_nd[base + 6], leaf_inv[base + 6], false);
            inner = cb.mk_xor3(b7, p5, p6);
        } else {
            int32_t p5 = gate_sel(t0,  leaf_nd[base + 5], false, false);
            int32_t p6 = gate_sel(t1,  leaf_nd[base + 6], false, false);
            int32_t p7 = gate_sel(t01, leaf_nd[base + 7], false, false);
            inner = cb.mk_xor(cb.mk_xor3(leaf_nd[base + 4], p5, p6), p7);
        }
        int32_t pt2 = gate_sel(t2, inner, leaf_inv[base + 4], on_root);

        int32_t p1 = gate_sel(t0,  leaf_nd[base + 1], leaf_inv[base + 1], on_root);
        int32_t p2 = gate_sel(t1,  leaf_nd[base + 2], leaf_inv[base + 2], on_root);
        int32_t p3 = gate_sel(t01, leaf_nd[base + 3], leaf_inv[base + 3], on_root);
        m_nd[u] = cb.mk_xor3(cb.mk_xor3(leaf_nd[base + 0], p1, p2), p3, pt2);
        m_inv[u] = leaf_inv[base + 0];
    }

    int32_t q2 = m_inv[3]
        ? cb.mk_bcax(m_nd[2], t3, m_nd[3])
        : cb.mk_xor(m_nd[2], cb.mk_and(t3, m_nd[3]));
    int32_t pt4 = gate_sel(t4, q2, m_inv[2], true);
    int32_t pt3 = gate_sel(t3, m_nd[1], m_inv[1], true);
    int32_t root = cb.mk_xor3(m_nd[0], pt3, pt4);
    if (need_root_flip) root = cb.mk_not(root);

    return finalize_circuit(
        cb, root, RuleClass::MooreGeneral, CircuitInputKind::MooreDirect9,
        in_names, "MITM4-Canon32K-BcaxRM5");
}

} // namespace

// ============================================================================
// SynthesizedCircuit Code Emitters & Bit-Sliced Evaluator
// ============================================================================

uint64_t SynthesizedCircuit::eval_u64(const uint64_t* inputs) const {
    if (output_node < 0 || gates.empty()) return 0ULL;
    std::vector<uint64_t> val(gates.size(), 0ULL);
    for (size_t i = 0; i < gates.size(); ++i) {
        const Gate& g = gates[i];
        switch (g.op) {
            case GateOp::Input:  val[i] = inputs[g.a]; break;
            case GateOp::Const0: val[i] = 0ULL; break;
            case GateOp::Const1: val[i] = ~0ULL; break;
            case GateOp::Not:    val[i] = ~val[g.a]; break;
            case GateOp::And:    val[i] = val[g.a] & val[g.b]; break;
            case GateOp::Or:     val[i] = val[g.a] | val[g.b]; break;
            case GateOp::Xor:    val[i] = val[g.a] ^ val[g.b]; break;
            case GateOp::AndNot: val[i] = val[g.a] & ~val[g.b]; break;
            case GateOp::OrNot:  val[i] = val[g.a] | ~val[g.b]; break;
            case GateOp::Xor3:   val[i] = val[g.a] ^ val[g.b] ^ val[g.c]; break;
            case GateOp::Bsl:    val[i] = (val[g.a] & val[g.b]) | (~val[g.a] & val[g.c]); break;
            case GateOp::Bcax:   val[i] = val[g.a] ^ (val[g.b] & ~val[g.c]); break;
        }
    }
    return val[output_node];
}

std::string SynthesizedCircuit::emit_msl_body(const std::string& type_name) const {
    std::ostringstream oss;
    auto ref = [&](int32_t id) -> std::string {
        const Gate& g = gates[id];
        if (g.op == GateOp::Input) return input_names[g.a];
        if (g.op == GateOp::Const0) return type_name + "(0u)";
        if (g.op == GateOp::Const1) return type_name + "(~0u)";
        return "g" + std::to_string(id);
    };

    for (size_t i = 0; i < gates.size(); ++i) {
        const Gate& g = gates[i];
        if (!is_logic_op(g.op)) continue;
        oss << "    const " << type_name << " g" << i << " = ";
        switch (g.op) {
            case GateOp::Not:    oss << "(~" << ref(g.a) << ")"; break;
            case GateOp::And:    oss << "(" << ref(g.a) << " & " << ref(g.b) << ")"; break;
            case GateOp::Or:     oss << "(" << ref(g.a) << " | " << ref(g.b) << ")"; break;
            case GateOp::Xor:    oss << "(" << ref(g.a) << " ^ " << ref(g.b) << ")"; break;
            case GateOp::AndNot: oss << "(" << ref(g.a) << " & ~" << ref(g.b) << ")"; break;
            case GateOp::OrNot:  oss << "(" << ref(g.a) << " | ~" << ref(g.b) << ")"; break;
            case GateOp::Xor3:   oss << "(" << ref(g.a) << " ^ " << ref(g.b) << " ^ " << ref(g.c) << ")"; break;
            case GateOp::Bsl:    oss << "((" << ref(g.a) << " & " << ref(g.b) << ") | (~" << ref(g.a) << " & " << ref(g.c) << "))"; break;
            case GateOp::Bcax:   oss << "(" << ref(g.a) << " ^ (" << ref(g.b) << " & ~" << ref(g.c) << "))"; break;
            default: break;
        }
        oss << ";\n";
    }
    oss << "    return " << ref(output_node) << ";\n";
    return oss.str();
}

std::string SynthesizedCircuit::emit_c_u64_body() const {
    std::ostringstream oss;
    auto ref = [&](int32_t id) -> std::string {
        const Gate& g = gates[id];
        if (g.op == GateOp::Input) return input_names[g.a];
        if (g.op == GateOp::Const0) return "0ULL";
        if (g.op == GateOp::Const1) return "~0ULL";
        return "g" + std::to_string(id);
    };

    for (size_t i = 0; i < gates.size(); ++i) {
        const Gate& g = gates[i];
        if (!is_logic_op(g.op)) continue;
        oss << "    const uint64_t g" << i << " = ";
        switch (g.op) {
            case GateOp::Not:    oss << "(~" << ref(g.a) << ")"; break;
            case GateOp::And:    oss << "(" << ref(g.a) << " & " << ref(g.b) << ")"; break;
            case GateOp::Or:     oss << "(" << ref(g.a) << " | " << ref(g.b) << ")"; break;
            case GateOp::Xor:    oss << "(" << ref(g.a) << " ^ " << ref(g.b) << ")"; break;
            case GateOp::AndNot: oss << "(" << ref(g.a) << " & ~" << ref(g.b) << ")"; break;
            case GateOp::OrNot:  oss << "(" << ref(g.a) << " | ~" << ref(g.b) << ")"; break;
            case GateOp::Xor3:   oss << "(" << ref(g.a) << " ^ " << ref(g.b) << " ^ " << ref(g.c) << ")"; break;
            case GateOp::Bsl:    oss << "((" << ref(g.a) << " & " << ref(g.b) << ") | (~" << ref(g.a) << " & " << ref(g.c) << "))"; break;
            case GateOp::Bcax:   oss << "(" << ref(g.a) << " ^ (" << ref(g.b) << " & ~" << ref(g.c) << "))"; break;
            default: break;
        }
        oss << ";\n";
    }
    oss << "    return " << ref(output_node) << ";\n";
    return oss.str();
}

std::string SynthesizedCircuit::emit_c_neon_body() const {
    std::ostringstream oss;
    auto ref = [&](int32_t id) -> std::string {
        const Gate& g = gates[id];
        if (g.op == GateOp::Input) return input_names[g.a];
        if (g.op == GateOp::Const0) return "vdupq_n_u64(0ULL)";
        if (g.op == GateOp::Const1) return "vdupq_n_u64(~0ULL)";
        return "g" + std::to_string(id);
    };

    for (size_t i = 0; i < gates.size(); ++i) {
        const Gate& g = gates[i];
        if (!is_logic_op(g.op)) continue;
        oss << "    const uint64x2_t g" << i << " = ";
        switch (g.op) {
            case GateOp::Not:
                oss << "vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(" << ref(g.a) << ")))";
                break;
            case GateOp::And:    oss << "vandq_u64(" << ref(g.a) << ", " << ref(g.b) << ")"; break;
            case GateOp::Or:     oss << "vorrq_u64(" << ref(g.a) << ", " << ref(g.b) << ")"; break;
            case GateOp::Xor:    oss << "veorq_u64(" << ref(g.a) << ", " << ref(g.b) << ")"; break;
            case GateOp::AndNot: oss << "vbicq_u64(" << ref(g.a) << ", " << ref(g.b) << ")"; break;
            case GateOp::OrNot:  oss << "vornq_u64(" << ref(g.a) << ", " << ref(g.b) << ")"; break;
            case GateOp::Xor3:   oss << "veor3q_u64(" << ref(g.a) << ", " << ref(g.b) << ", " << ref(g.c) << ")"; break;
            case GateOp::Bsl:    oss << "vbslq_u64(" << ref(g.a) << ", " << ref(g.b) << ", " << ref(g.c) << ")"; break;
            case GateOp::Bcax:   oss << "vbcaxq_u64(" << ref(g.a) << ", " << ref(g.b) << ", " << ref(g.c) << ")"; break;
            default: break;
        }
        oss << ";\n";
    }
    oss << "    return " << ref(output_node) << ";\n";
    return oss.str();
}

std::string SynthesizedCircuit::emit_c_sme2_body() const {
    std::ostringstream oss;
    auto ref = [&](int32_t id) -> std::string {
        const Gate& g = gates[id];
        if (g.op == GateOp::Input) return input_names[g.a];
        if (g.op == GateOp::Const0) return "svdup_u64(0ULL)";
        if (g.op == GateOp::Const1) return "svdup_u64(~0ULL)";
        return "g" + std::to_string(id);
    };

    for (size_t i = 0; i < gates.size(); ++i) {
        const Gate& g = gates[i];
        if (!is_logic_op(g.op)) continue;
        oss << "    const svuint64_t g" << i << " = ";
        switch (g.op) {
            case GateOp::Not:    oss << "svnot_u64_x(pg, " << ref(g.a) << ")"; break;
            case GateOp::And:    oss << "svand_u64_x(pg, " << ref(g.a) << ", " << ref(g.b) << ")"; break;
            case GateOp::Or:     oss << "svorr_u64_x(pg, " << ref(g.a) << ", " << ref(g.b) << ")"; break;
            case GateOp::Xor:    oss << "sveor_u64_x(pg, " << ref(g.a) << ", " << ref(g.b) << ")"; break;
            case GateOp::AndNot: oss << "svbic_u64_x(pg, " << ref(g.a) << ", " << ref(g.b) << ")"; break;
            // SVE2 BSL2N(op1, op2, op3) = (op3 & op1) | (~op3 & ~op2) -> BSL2N(a, b, a) = a | ~b in 1 instruction!
            case GateOp::OrNot:  oss << "svbsl2n_u64(" << ref(g.a) << ", " << ref(g.b) << ", " << ref(g.a) << ")"; break;
            case GateOp::Xor3:   oss << "sveor3_u64(" << ref(g.a) << ", " << ref(g.b) << ", " << ref(g.c) << ")"; break;
            // SVE2 svbsl_u64(op1, op2, op3) = (op3 & op1) | (~op3 & op2) -> selector is 3rd arg!
            case GateOp::Bsl:    oss << "svbsl_u64(" << ref(g.b) << ", " << ref(g.c) << ", " << ref(g.a) << ")"; break;
            case GateOp::Bcax:   oss << "svbcax_u64(" << ref(g.a) << ", " << ref(g.b) << ", " << ref(g.c) << ")"; break;
            default: break;
        }
        oss << ";\n";
    }
    oss << "    return " << ref(output_node) << ";\n";
    return oss.str();
}

// ============================================================================
// Exhaustive 512-bit Circuit Verification
// ============================================================================

void verify_circuit_512(const Rule& rule, const SynthesizedCircuit& circuit) {
    if (rule.num_states != 2) {
        throw std::invalid_argument("verify_circuit_512 only applies to 2-state binary rules");
    }

    auto fail = [&](uint32_t idx9, uint8_t got, uint8_t exp, const std::string& detail) {
        std::ostringstream oss;
        oss << "Circuit verification failed for rule '" << rule.spec
            << "' (strategy=" << circuit.strategy_name << ") at idx9=" << idx9
            << " (" << detail << "): got=" << int(got) << ", expected=" << int(exp);
        throw std::runtime_error(oss.str());
    };

    if (circuit.input_kind == CircuitInputKind::Constant) {
        uint64_t got_word = circuit.eval_u64(nullptr);
        for (uint32_t idx = 0; idx < 512; ++idx) {
            uint8_t got = static_cast<uint8_t>((got_word >> (idx & 63)) & 1ULL);
            uint8_t exp = rule.eval_binary(idx);
            if (got != exp) fail(idx, got, exp, "Constant");
        }
        return;
    }

    // 1. Verify bit-exact across ALL 512 neighborhood configurations in 8 batches of 64!
    for (uint32_t batch = 0; batch < 8; ++batch) {
        uint64_t nw = 0, n = 0, ne = 0, w = 0, c = 0, e = 0, sw = 0, s = 0, se = 0;
        for (uint32_t bit = 0; bit < 64; ++bit) {
            uint32_t idx = (batch << 6) | bit;
            uint64_t m = 1ULL << bit;
            if ((idx >> 8) & 1) nw |= m;
            if ((idx >> 7) & 1) n  |= m;
            if ((idx >> 6) & 1) ne |= m;
            if ((idx >> 5) & 1) w  |= m;
            if ((idx >> 4) & 1) c  |= m;
            if ((idx >> 3) & 1) e  |= m;
            if ((idx >> 2) & 1) sw |= m;
            if ((idx >> 1) & 1) s  |= m;
            if ((idx >> 0) & 1) se |= m;
        }

        uint64_t out = 0ULL;
        switch (circuit.input_kind) {
            case CircuitInputKind::MooreDirect9: {
                uint64_t in[9] = {nw, n, ne, w, c, e, sw, s, se};
                out = circuit.eval_u64(in);
                break;
            }
            case CircuitInputKind::VnDirect5: {
                uint64_t in[5] = {n, w, c, e, s};
                out = circuit.eval_u64(in);
                break;
            }
            case CircuitInputKind::VnOuterCount: {
                // Full adder on (n, w, e) -> (s0, c0), half adder (s0, s) -> (b0, c1), half adder (c0, c1) -> (b1, b2)
                uint64_t s0 = n ^ w ^ e;
                uint64_t c0 = (n & w) | (e & (n ^ w));
                uint64_t b0 = s0 ^ s;
                uint64_t c1 = s0 & s;
                uint64_t b1 = c0 ^ c1;
                uint64_t b2 = c0 & c1;
                uint64_t in[4] = {b2, b1, b0, c};
                out = circuit.eval_u64(in);
                break;
            }
            case CircuitInputKind::VnTotalCount: {
                // FA(n, w, e) -> (s0, c0), FA(s0, c, s) -> (b0, c1), HA(c0, c1) -> (b1, b2)
                uint64_t s0 = n ^ w ^ e;
                uint64_t c0 = (n & w) | (e & (n ^ w));
                uint64_t b0 = s0 ^ c ^ s;
                uint64_t c1 = (s0 & c) | (s & (s0 ^ c));
                uint64_t b1 = c0 ^ c1;
                uint64_t b2 = c0 & c1;
                uint64_t in[3] = {b2, b1, b0};
                out = circuit.eval_u64(in);
                break;
            }
            case CircuitInputKind::OuterTotalisticCSA: {
                // Horizontal-first CSA on 8 outer neighbors:
                // Row top: FA(nw, n, ne) -> (ts, tc)
                // Row bot: FA(sw, s, se) -> (bs, bc)
                // Row mid: HA(w, e)      -> (ms, mc)
                // Vertical FA(ts, ms, bs) -> (b0, ca0)
                // Vertical FA(tc, mc, bc) -> (t1, ca1)
                // Sum = 4*ca1 + 2*t1 + 2*ca0 + b0
                uint64_t ts = nw ^ n ^ ne;
                uint64_t tc = (nw & n) | (ne & (nw ^ n));
                uint64_t bs = sw ^ s ^ se;
                uint64_t bc = (sw & s) | (se & (sw ^ s));
                uint64_t ms = w ^ e;
                uint64_t mc = w & e;
                uint64_t b0 = ts ^ ms ^ bs;
                uint64_t ca0 = (ts & ms) | (bs & (ts ^ ms));
                uint64_t t1 = tc ^ mc ^ bc;
                uint64_t ca1 = (tc & mc) | (bc & (tc ^ mc));
                uint64_t in[5] = {ca1, t1, ca0, b0, c};
                out = circuit.eval_u64(in);
                break;
            }
            case CircuitInputKind::TotalisticCSA: {
                // Horizontal-first CSA on all 9 cells:
                uint64_t ts = nw ^ n ^ ne;
                uint64_t tc = (nw & n) | (ne & (nw ^ n));
                uint64_t ms = w ^ c ^ e;
                uint64_t mc = (w & c) | (e & (w ^ c));
                uint64_t bs = sw ^ s ^ se;
                uint64_t bc = (sw & s) | (se & (sw ^ s));
                uint64_t b0 = ts ^ ms ^ bs;
                uint64_t ca0 = (ts & ms) | (bs & (ts ^ ms));
                uint64_t t1 = tc ^ mc ^ bc;
                uint64_t ca1 = (tc & mc) | (bc & (tc ^ mc));
                uint64_t in[4] = {ca1, t1, ca0, b0};
                out = circuit.eval_u64(in);
                break;
            }
            case CircuitInputKind::Constant:
                break;
        }

        if (out != rule.table[batch]) {
            uint64_t diff = out ^ rule.table[batch];
            uint32_t bad_bit = static_cast<uint32_t>(__builtin_ctzll(diff));
            uint32_t idx9 = (batch << 6) | bad_bit;
            fail(idx9, static_cast<uint8_t>((out >> bad_bit) & 1ULL), rule.eval_binary(idx9), "512-table");
        }
    }

    // 2. For CSA input kinds, ALSO verify ALL valid CSA encodings (not just horizontal-first!)
    if (circuit.input_kind == CircuitInputKind::OuterTotalisticCSA) {
        for (uint32_t m = 0; m < 32; ++m) {
            uint32_t ca1 = (m >> 0) & 1u;
            uint32_t t1  = (m >> 1) & 1u;
            uint32_t ca0 = (m >> 2) & 1u;
            uint32_t b0  = (m >> 3) & 1u;
            uint32_t c   = (m >> 4) & 1u;
            uint32_t sum = 4 * ca1 + 2 * t1 + 2 * ca0 + b0;
            if (sum > 8) continue; // unreachable don't-care (sum == 9)
            uint64_t in[5] = {
                ca1 ? ~0ULL : 0ULL,
                t1  ? ~0ULL : 0ULL,
                ca0 ? ~0ULL : 0ULL,
                b0  ? ~0ULL : 0ULL,
                c   ? ~0ULL : 0ULL
            };
            uint8_t got = static_cast<uint8_t>(circuit.eval_u64(in) & 1ULL);
            uint8_t exp = static_cast<uint8_t>((rule.code >> (2 * sum + c)) & 1u);
            if (got != exp) fail(m, got, exp, "OuterTotalisticCSA-all-encodings");
        }
    } else if (circuit.input_kind == CircuitInputKind::TotalisticCSA) {
        for (uint32_t m = 0; m < 16; ++m) {
            uint32_t ca1 = (m >> 0) & 1u;
            uint32_t t1  = (m >> 1) & 1u;
            uint32_t ca0 = (m >> 2) & 1u;
            uint32_t b0  = (m >> 3) & 1u;
            uint32_t sum = 4 * ca1 + 2 * t1 + 2 * ca0 + b0;
            uint64_t in[4] = {
                ca1 ? ~0ULL : 0ULL,
                t1  ? ~0ULL : 0ULL,
                ca0 ? ~0ULL : 0ULL,
                b0  ? ~0ULL : 0ULL
            };
            uint8_t got = static_cast<uint8_t>(circuit.eval_u64(in) & 1ULL);
            uint8_t exp = static_cast<uint8_t>((rule.code >> sum) & 1u);
            if (got != exp) fail(m, got, exp, "TotalisticCSA-all-encodings");
        }
    }
}

// ============================================================================
// Main Universal Rule Synthesizer Entry Point
// ============================================================================

SynthesizedCircuit synthesize_rule(const Rule& rule, TargetArch arch) {
    if (rule.num_states != 2) {
        throw std::invalid_argument("synthesize_rule only supports 2-state binary rules");
    }

    SynthesizedCircuit result;

    switch (rule.rule_class) {
        case RuleClass::Constant0: {
            CircuitBuilder cb(arch, 0);
            result = finalize_circuit(cb, cb.const0(), RuleClass::Constant0, CircuitInputKind::Constant, {}, "Constant0");
            break;
        }
        case RuleClass::Constant1: {
            CircuitBuilder cb(arch, 0);
            result = finalize_circuit(cb, cb.const1(), RuleClass::Constant1, CircuitInputKind::Constant, {}, "Constant1");
            break;
        }
        case RuleClass::Identity: {
            const std::vector<std::string> names = {"n", "w", "c", "e", "s"};
            CircuitBuilder cb(arch, 5);
            result = finalize_circuit(cb, cb.inp(2), RuleClass::Identity, CircuitInputKind::VnDirect5, names, "Identity");
            break;
        }
        case RuleClass::VnTotalistic: {
            // 3 inputs: {b2, b1, b0}, vn_total = 4*b2 + 2*b1 + b0, sums 6..7 are DON'T CARE
            const std::vector<std::string> names = {"b2", "b1", "b0"};
            SmallFunc sf;
            sf.n = 3;
            sf.all_mask = mask_n(3);
            for (uint32_t m = 0; m < 8; ++m) {
                uint32_t b2 = (m >> 0) & 1u;
                uint32_t b1 = (m >> 1) & 1u;
                uint32_t b0 = (m >> 2) & 1u;
                uint32_t sum = 4 * b2 + 2 * b1 + b0;
                if (sum > 5) {
                    sf.dc_mask |= (1u << m);
                } else if ((rule.code >> sum) & 1u) {
                    sf.on_mask |= (1u << m);
                }
            }
            result = synthesize_small(sf, arch, RuleClass::VnTotalistic, CircuitInputKind::VnTotalCount, names);
            break;
        }
        case RuleClass::VnOuterTotalistic: {
            // 4 inputs: {b2, b1, b0, c}, vn_outer = 4*b2 + 2*b1 + b0, sums 5..7 are DON'T CARE
            const std::vector<std::string> names = {"b2", "b1", "b0", "c"};
            SmallFunc sf;
            sf.n = 4;
            sf.all_mask = mask_n(4);
            for (uint32_t m = 0; m < 16; ++m) {
                uint32_t b2 = (m >> 0) & 1u;
                uint32_t b1 = (m >> 1) & 1u;
                uint32_t b0 = (m >> 2) & 1u;
                uint32_t c  = (m >> 3) & 1u;
                uint32_t sum = 4 * b2 + 2 * b1 + b0;
                if (sum > 4) {
                    sf.dc_mask |= (1u << m);
                } else if ((rule.code >> (2 * sum + c)) & 1u) {
                    sf.on_mask |= (1u << m);
                }
            }
            result = synthesize_small(sf, arch, RuleClass::VnOuterTotalistic, CircuitInputKind::VnOuterCount, names);
            break;
        }
        case RuleClass::VnGeneral: {
            // 5 inputs: {n, w, c, e, s}, idx5 = (n<<4)|(w<<3)|(c<<2)|(e<<1)|s
            const std::vector<std::string> names = {"n", "w", "c", "e", "s"};
            SmallFunc sf;
            sf.n = 5;
            sf.all_mask = mask_n(5);
            for (uint32_t m = 0; m < 32; ++m) {
                uint32_t n = (m >> 0) & 1u;
                uint32_t w = (m >> 1) & 1u;
                uint32_t c = (m >> 2) & 1u;
                uint32_t e = (m >> 3) & 1u;
                uint32_t s = (m >> 4) & 1u;
                uint32_t idx5 = (n << 4) | (w << 3) | (c << 2) | (e << 1) | s;
                if ((rule.code >> idx5) & 1u) {
                    sf.on_mask |= (1u << m);
                }
            }
            result = synthesize_small(sf, arch, RuleClass::VnGeneral, CircuitInputKind::VnDirect5, names);
            break;
        }
        case RuleClass::MooreTotalistic: {
            // 4 inputs: {ca1, t1, ca0, b0}, total_sum = 4*ca1 + 2*t1 + 2*ca0 + b0 (0..9, all reachable)
            const std::vector<std::string> names = {"ca1", "t1", "ca0", "b0"};
            SmallFunc sf;
            sf.n = 4;
            sf.all_mask = mask_n(4);
            for (uint32_t m = 0; m < 16; ++m) {
                uint32_t ca1 = (m >> 0) & 1u;
                uint32_t t1  = (m >> 1) & 1u;
                uint32_t ca0 = (m >> 2) & 1u;
                uint32_t b0  = (m >> 3) & 1u;
                uint32_t sum = 4 * ca1 + 2 * t1 + 2 * ca0 + b0;
                if ((rule.code >> sum) & 1u) {
                    sf.on_mask |= (1u << m);
                }
            }
            result = synthesize_small(sf, arch, RuleClass::MooreTotalistic, CircuitInputKind::TotalisticCSA, names);
            break;
        }
        case RuleClass::MooreOuterTotalistic: {
            // 5 inputs: {ca1, t1, ca0, b0, c}, outer_sum = 4*ca1 + 2*t1 + 2*ca0 + b0 (sum == 9 is DON'T CARE!)
            const std::vector<std::string> names = {"ca1", "t1", "ca0", "b0", "c"};
            SmallFunc sf;
            sf.n = 5;
            sf.all_mask = mask_n(5);
            for (uint32_t m = 0; m < 32; ++m) {
                uint32_t ca1 = (m >> 0) & 1u;
                uint32_t t1  = (m >> 1) & 1u;
                uint32_t ca0 = (m >> 2) & 1u;
                uint32_t b0  = (m >> 3) & 1u;
                uint32_t c   = (m >> 4) & 1u;
                uint32_t sum = 4 * ca1 + 2 * t1 + 2 * ca0 + b0;
                if (sum > 8) {
                    sf.dc_mask |= (1u << m);
                } else if ((rule.code >> (2 * sum + c)) & 1u) {
                    sf.on_mask |= (1u << m);
                }
            }
            result = synthesize_small(sf, arch, RuleClass::MooreOuterTotalistic, CircuitInputKind::OuterTotalisticCSA, names);
            break;
        }
        case RuleClass::MooreGeneral: {
            const std::vector<std::string> names = {"nw", "n", "ne", "w", "c", "e", "sw", "s", "se"};
            SynthesizedCircuit best;
            auto consider = [&](SynthesizedCircuit c) {
                if (c.output_node >= 0 && is_better(c, best, arch)) best = std::move(c);
            };

            // (a) ROBDD with complement edges + dynamic variable sifting
            consider(synth_moore9_robdd_sift(rule, arch, names));
            // (b) Paar-Xor3 GF(2) Linear Matrix CSE + Horner RM / BSL Decomposition
            consider(synth_moore9_paar_xor3(rule, arch, names));
            // (c) Non-Linear 4-Var Meet-in-the-Middle Pool Decomposition (when not already tiny!)
            if (best.output_node < 0 || best.op_count > 40) {
                if (arch == TargetArch::ARM64) {
                    consider(synth_moore9_mitm4_arm64(rule, names));
                } else {
                    consider(synth_moore9_mitm4_canon32k_gpu(rule, names));
                }
            }
            // (d) Lupanov 4-Russians / Shannon-BSL & Reed-Muller-Xor3 fallback
            if (best.output_node < 0 || best.op_count > 120) {
                if (arch == TargetArch::ARM64) {
                    consider(synth_moore9_lupanov3_bsl(rule, arch, names));
                    consider(synth_moore9_lupanov4_rm(rule, arch, names, true));
                    consider(synth_moore9_lupanov4_rm(rule, arch, names, false));
                } else {
                    consider(synth_moore9_lupanov4_rm(rule, arch, names, false));
                    consider(synth_moore9_lupanov3_bsl(rule, arch, names));
                }
            }
            result = std::move(best);
            break;
        }
        case RuleClass::MultiState:
            throw std::invalid_argument("synthesize_rule cannot synthesize MultiState rules");
    }

    // Mathematically verify bit-exact equivalence on ALL 512 neighborhood inputs!
    verify_circuit_512(rule, result);
    return result;
}

} // namespace ca
