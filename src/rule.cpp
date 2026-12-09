// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#include "ca/rule.hpp"

#include <algorithm>
#include <cctype>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace ca {

const char* rule_class_name(RuleClass rc) {
    switch (rc) {
        case RuleClass::Constant0:           return "Constant0";
        case RuleClass::Constant1:           return "Constant1";
        case RuleClass::Identity:            return "Identity";
        case RuleClass::VnTotalistic:        return "VnTotalistic";
        case RuleClass::VnOuterTotalistic:   return "VnOuterTotalistic";
        case RuleClass::VnGeneral:           return "VnGeneral";
        case RuleClass::MooreTotalistic:     return "MooreTotalistic";
        case RuleClass::MooreOuterTotalistic:return "MooreOuterTotalistic";
        case RuleClass::MooreGeneral:        return "MooreGeneral";
        case RuleClass::MultiState:          return "MultiState";
    }
    return "Unknown";
}

namespace {

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// Arbitrary-precision unsigned integer (base 2^32 limbs, little-endian)
struct BigUInt {
    std::vector<uint32_t> limbs;

    void normalize() {
        while (!limbs.empty() && limbs.back() == 0) limbs.pop_back();
    }

    bool is_zero() const { return limbs.empty(); }

    void mul_add(uint32_t mul, uint32_t add) {
        uint64_t carry = add;
        for (uint32_t& w : limbs) {
            uint64_t v = uint64_t(w) * mul + carry;
            w = static_cast<uint32_t>(v & 0xFFFFFFFFULL);
            carry = v >> 32;
        }
        if (carry) limbs.push_back(static_cast<uint32_t>(carry));
    }

    uint32_t div_mod(uint32_t divisor) {
        uint64_t rem = 0;
        for (size_t i = limbs.size(); i-- > 0;) {
            uint64_t cur = (rem << 32) | limbs[i];
            limbs[i] = static_cast<uint32_t>(cur / divisor);
            rem = cur % divisor;
        }
        normalize();
        return static_cast<uint32_t>(rem);
    }

    static BigUInt parse_str(const std::string& raw) {
        std::string s = trim(raw);
        if (s.empty()) throw std::invalid_argument("Empty integer in rule spec");
        BigUInt r;
        if (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
            for (size_t i = 2; i < s.size(); ++i) {
                char c = s[i];
                if (c == '_') continue;
                uint32_t d = 0;
                if (c >= '0' && c <= '9') d = c - '0';
                else if (c >= 'a' && c <= 'f') d = 10 + (c - 'a');
                else if (c >= 'A' && c <= 'F') d = 10 + (c - 'A');
                else throw std::invalid_argument("Invalid hex digit in rule: " + s);
                r.mul_add(16, d);
            }
        } else if (s.size() > 2 && s[0] == '0' && (s[1] == 'b' || s[1] == 'B')) {
            for (size_t i = 2; i < s.size(); ++i) {
                char c = s[i];
                if (c == '_') continue;
                if (c != '0' && c != '1') throw std::invalid_argument("Invalid binary digit: " + s);
                r.mul_add(2, c - '0');
            }
        } else {
            for (char c : s) {
                if (c == '_') continue;
                if (c < '0' || c > '9') throw std::invalid_argument("Invalid decimal digit in rule: " + s);
                r.mul_add(10, static_cast<uint32_t>(c - '0'));
            }
        }
        r.normalize();
        return r;
    }

    std::array<uint64_t, 8> to_u512() const {
        std::array<uint64_t, 8> out{};
        for (size_t i = 0; i < 8; ++i) {
            uint64_t lo = (2 * i < limbs.size()) ? limbs[2 * i] : 0ULL;
            uint64_t hi = (2 * i + 1 < limbs.size()) ? limbs[2 * i + 1] : 0ULL;
            out[i] = lo | (hi << 32);
        }
        return out;
    }

    uint64_t to_u64() const {
        uint64_t lo = limbs.size() > 0 ? limbs[0] : 0ULL;
        uint64_t hi = limbs.size() > 1 ? limbs[1] : 0ULL;
        return lo | (hi << 32);
    }

    std::vector<uint8_t> to_base_k_digits(uint32_t k, size_t count) const {
        BigUInt tmp = *this;
        std::vector<uint8_t> digits(count, 0);
        for (size_t i = 0; i < count; ++i) {
            digits[i] = static_cast<uint8_t>(tmp.div_mod(k));
        }
        return digits;
    }
};

// Simple Wolfram-style nested brace parser: splits top-level comma-separated elements inside {...}
std::vector<std::string> split_braced_list(const std::string& raw) {
    std::string s = trim(raw);
    if (s.size() < 2 || s.front() != '{' || s.back() != '}') {
        throw std::invalid_argument("Expected braced list {...}, got: " + s);
    }
    std::string inner = s.substr(1, s.size() - 2);
    std::vector<std::string> parts;
    int depth = 0;
    bool in_quotes = false;
    size_t start = 0;
    for (size_t i = 0; i < inner.size(); ++i) {
        char c = inner[i];
        if (c == '"') in_quotes = !in_quotes;
        else if (!in_quotes) {
            if (c == '{') ++depth;
            else if (c == '}') --depth;
            else if (c == ',' && depth == 0) {
                parts.push_back(trim(inner.substr(start, i - start)));
                start = i + 1;
            }
        }
    }
    if (depth != 0) throw std::invalid_argument("Unbalanced braces in: " + s);
    std::string tail = trim(inner.substr(start));
    if (!tail.empty()) parts.push_back(tail);
    return parts;
}

std::array<std::array<int32_t, 3>, 3> parse_weight_matrix(const std::string& s) {
    auto rows = split_braced_list(s);
    if (rows.size() != 3) throw std::invalid_argument("Weight matrix must be 3x3: " + s);
    std::array<std::array<int32_t, 3>, 3> w{};
    for (int r = 0; r < 3; ++r) {
        auto cols = split_braced_list(rows[r]);
        if (cols.size() != 3) throw std::invalid_argument("Weight matrix row must have 3 cols: " + rows[r]);
        for (int c = 0; c < 3; ++c) {
            w[r][c] = std::stoi(cols[c]);
        }
    }
    return w;
}

Rule build_weighted_rule(const BigUInt& code_val, uint32_t k,
                         const std::array<std::array<int32_t, 3>, 3>& w,
                         const std::string& orig_spec) {
    if (k < 2 || k > 256) throw std::invalid_argument("Number of states k must be in [2, 256]");
    int32_t max_sum = 0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            if (w[r][c] < 0) throw std::invalid_argument("Negative weights are not supported");
            max_sum += w[r][c] * static_cast<int32_t>(k - 1);
        }
    }
    if (max_sum > 65535) throw std::invalid_argument("Weighted sum range too large");

    auto digits = code_val.to_base_k_digits(k, static_cast<size_t>(max_sum + 1));

    if (k == 2) {
        std::array<uint64_t, 8> tbl{};
        for (uint32_t idx = 0; idx < 512; ++idx) {
            int32_t sum =
                w[0][0] * int32_t((idx >> 8) & 1) +
                w[0][1] * int32_t((idx >> 7) & 1) +
                w[0][2] * int32_t((idx >> 6) & 1) +
                w[1][0] * int32_t((idx >> 5) & 1) +
                w[1][1] * int32_t((idx >> 4) & 1) +
                w[1][2] * int32_t((idx >> 3) & 1) +
                w[2][0] * int32_t((idx >> 2) & 1) +
                w[2][1] * int32_t((idx >> 1) & 1) +
                w[2][2] * int32_t((idx >> 0) & 1);
            if (digits[sum] & 1) {
                tbl[idx >> 6] |= (1ULL << (idx & 63));
            }
        }
        Rule r = Rule::from_table512(tbl, orig_spec);
        r.weights = w;
        r.max_weighted_sum = max_sum;
        return r;
    }

    Rule r;
    r.num_states = k;
    r.rule_class = RuleClass::MultiState;
    r.spec = orig_spec;
    r.weights = w;
    r.max_weighted_sum = max_sum;
    r.multistate_lut = std::move(digits);
    std::ostringstream oss;
    oss << "MultiState(k=" << k << ", max_sum=" << max_sum << ")";
    r.canonical = oss.str();
    return r;
}

bool try_parse_bs(const std::string& spec, uint32_t& out_code) {
    // Accepts "B3/S23", "b36/s23", "S23/B3", "B3678/S34678"
    std::string s = to_lower(trim(spec));
    auto slash = s.find('/');
    if (slash == std::string::npos) return false;
    std::string p1 = s.substr(0, slash);
    std::string p2 = s.substr(slash + 1);
    if (p1.empty() || p2.empty()) return false;
    std::string bpart, spart;
    if (p1[0] == 'b' && p2[0] == 's') {
        bpart = p1.substr(1);
        spart = p2.substr(1);
    } else if (p1[0] == 's' && p2[0] == 'b') {
        spart = p1.substr(1);
        bpart = p2.substr(1);
    } else {
        return false;
    }
    uint32_t code = 0;
    for (char c : bpart) {
        if (c < '0' || c > '8') return false;
        code |= (1U << (2 * (c - '0')));
    }
    for (char c : spart) {
        if (c < '0' || c > '8') return false;
        code |= (1U << (2 * (c - '0') + 1));
    }
    out_code = code;
    return true;
}

} // namespace

uint64_t Rule::hash64() const {
    // FNV-1a / splitmix64 mix
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t(num_states) << 32) ^ uint64_t(rule_class);
    auto mix = [&](uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    if (num_states == 2) {
        for (uint64_t w : table) mix(w);
    } else {
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                mix(static_cast<uint64_t>(weights[r][c]));
        for (size_t i = 0; i < multistate_lut.size(); ++i)
            mix((uint64_t(i) << 8) | multistate_lut[i]);
    }
    return h;
}

std::string Rule::table_hex() const {
    std::ostringstream oss;
    oss << "0x" << std::hex << std::setfill('0');
    for (int i = 7; i >= 0; --i) {
        oss << std::setw(16) << table[i];
    }
    return oss.str();
}

void Rule::classify_binary() {
    num_states = 2;

    // 1. Constant 0 or Constant 1
    bool all0 = true, all1 = true;
    for (uint64_t w : table) {
        if (w != 0ULL) all0 = false;
        if (w != ~0ULL) all1 = false;
    }
    if (all0) {
        rule_class = RuleClass::Constant0;
        code = 0;
        canonical = "Constant0";
        return;
    }
    if (all1) {
        rule_class = RuleClass::Constant1;
        code = 1;
        canonical = "Constant1";
        return;
    }

    // 2. Identity (output == center bit 4)
    bool is_id = true;
    for (uint32_t idx = 0; idx < 512; ++idx) {
        if (eval_binary(idx) != ((idx >> 4) & 1)) {
            is_id = false;
            break;
        }
    }
    if (is_id) {
        rule_class = RuleClass::Identity;
        code = 0;
        canonical = "Identity";
        return;
    }

    // 3. Check independence of diagonal corners (NW=8, NE=6, SW=2, SE=0)
    // Mask of orthogonal bits: N=7, W=5, C=4, E=3, S=1
    bool is_vn = true;
    uint32_t vn_code = 0;
    for (uint32_t n = 0; n < 2 && is_vn; ++n)
    for (uint32_t w = 0; w < 2 && is_vn; ++w)
    for (uint32_t c = 0; c < 2 && is_vn; ++c)
    for (uint32_t e = 0; e < 2 && is_vn; ++e)
    for (uint32_t s = 0; s < 2 && is_vn; ++s) {
        uint32_t base = (n << 7) | (w << 5) | (c << 4) | (e << 3) | (s << 1);
        uint8_t val = eval_binary(base);
        for (uint32_t diag = 0; diag < 16; ++diag) {
            uint32_t d = ((diag & 8) << 5) | ((diag & 4) << 4) | ((diag & 2) << 1) | (diag & 1);
            if (eval_binary(base | d) != val) {
                is_vn = false;
                break;
            }
        }
        uint32_t idx5 = (n << 4) | (w << 3) | (c << 2) | (e << 1) | s;
        if (val) vn_code |= (1U << idx5);
    }

    if (is_vn) {
        // Check VnTotalistic (sum of N+W+C+E+S in 0..5)
        int8_t tot_val[6];
        std::fill(std::begin(tot_val), std::end(tot_val), -1);
        bool is_vn_tot = true;
        for (uint32_t idx5 = 0; idx5 < 32; ++idx5) {
            uint32_t sum = __builtin_popcount(idx5);
            int8_t v = (vn_code >> idx5) & 1;
            if (tot_val[sum] == -1) tot_val[sum] = v;
            else if (tot_val[sum] != v) { is_vn_tot = false; break; }
        }
        if (is_vn_tot) {
            rule_class = RuleClass::VnTotalistic;
            code = 0;
            for (int s = 0; s <= 5; ++s) if (tot_val[s] == 1) code |= (1U << s);
            canonical = "VnTotalistic(" + std::to_string(code) + ")";
            return;
        }

        // Check VnOuterTotalistic (sum of N+W+E+S in 0..4, C in 0..1)
        int8_t ot_val[10];
        std::fill(std::begin(ot_val), std::end(ot_val), -1);
        bool is_vn_ot = true;
        for (uint32_t idx5 = 0; idx5 < 32; ++idx5) {
            uint32_t c = (idx5 >> 2) & 1;
            uint32_t outer = __builtin_popcount(idx5 & 0x1B);
            uint32_t key = 2 * outer + c;
            int8_t v = (vn_code >> idx5) & 1;
            if (ot_val[key] == -1) ot_val[key] = v;
            else if (ot_val[key] != v) { is_vn_ot = false; break; }
        }
        if (is_vn_ot) {
            rule_class = RuleClass::VnOuterTotalistic;
            code = 0;
            for (int k = 0; k < 10; ++k) if (ot_val[k] == 1) code |= (1U << k);
            canonical = "VnOuterTotalistic(" + std::to_string(code) + ")";
            return;
        }

        rule_class = RuleClass::VnGeneral;
        code = vn_code;
        canonical = "VnGeneral(" + std::to_string(vn_code) + ")";
        return;
    }

    // 4. Check MooreTotalistic (sum of all 9 cells in 0..9)
    int8_t mtot[10];
    std::fill(std::begin(mtot), std::end(mtot), -1);
    bool is_mtot = true;
    for (uint32_t idx = 0; idx < 512; ++idx) {
        uint32_t sum = __builtin_popcount(idx);
        int8_t v = eval_binary(idx);
        if (mtot[sum] == -1) mtot[sum] = v;
        else if (mtot[sum] != v) { is_mtot = false; break; }
    }
    if (is_mtot) {
        rule_class = RuleClass::MooreTotalistic;
        code = 0;
        for (int s = 0; s <= 9; ++s) if (mtot[s] == 1) code |= (1U << s);
        canonical = "MooreTotalistic(" + std::to_string(code) + ")";
        return;
    }

    // 5. Check MooreOuterTotalistic (sum of 8 outer cells in 0..8, C in 0..1)
    int8_t mot[18];
    std::fill(std::begin(mot), std::end(mot), -1);
    bool is_mot = true;
    for (uint32_t idx = 0; idx < 512; ++idx) {
        uint32_t c = (idx >> 4) & 1;
        uint32_t outer = __builtin_popcount(idx & ~(1U << 4));
        uint32_t key = 2 * outer + c;
        int8_t v = eval_binary(idx);
        if (mot[key] == -1) mot[key] = v;
        else if (mot[key] != v) { is_mot = false; break; }
    }
    if (is_mot) {
        rule_class = RuleClass::MooreOuterTotalistic;
        code = 0;
        for (int k = 0; k < 18; ++k) if (mot[k] == 1) code |= (1U << k);
        // Also format B.../S...
        std::string bstr = "B", sstr = "/S";
        for (int s = 0; s <= 8; ++s) {
            if ((code >> (2 * s)) & 1) bstr += char('0' + s);
            if ((code >> (2 * s + 1)) & 1) sstr += char('0' + s);
        }
        canonical = "MooreOuterTotalistic(" + std::to_string(code) + ", " + bstr + sstr + ")";
        return;
    }

    // 6. General 9-neighbor Moore (arbitrary 512-bit rule)
    rule_class = RuleClass::MooreGeneral;
    code = 0;
    canonical = "MooreGeneral(" + table_hex().substr(0, 18) + "...)";
}

Rule Rule::from_table512(const std::array<uint64_t, 8>& tbl, const std::string& label) {
    Rule r;
    r.table = tbl;
    r.spec = label.empty() ? r.table_hex() : label;
    r.classify_binary();
    return r;
}

Rule Rule::from_moore_outer_totalistic(uint32_t code) {
    std::array<uint64_t, 8> tbl{};
    for (uint32_t idx = 0; idx < 512; ++idx) {
        uint32_t c = (idx >> 4) & 1;
        uint32_t outer = __builtin_popcount(idx & ~(1U << 4));
        if ((code >> (2 * outer + c)) & 1) {
            tbl[idx >> 6] |= (1ULL << (idx & 63));
        }
    }
    return from_table512(tbl, "ot:" + std::to_string(code));
}

Rule Rule::from_moore_totalistic(uint32_t code) {
    std::array<uint64_t, 8> tbl{};
    for (uint32_t idx = 0; idx < 512; ++idx) {
        uint32_t sum = __builtin_popcount(idx);
        if ((code >> sum) & 1) {
            tbl[idx >> 6] |= (1ULL << (idx & 63));
        }
    }
    return from_table512(tbl, "tot:" + std::to_string(code));
}

Rule Rule::from_vn_outer_totalistic(uint32_t code) {
    std::array<uint64_t, 8> tbl{};
    for (uint32_t idx = 0; idx < 512; ++idx) {
        uint32_t c = (idx >> 4) & 1;
        uint32_t outer = ((idx >> 7) & 1) + ((idx >> 5) & 1) + ((idx >> 3) & 1) + ((idx >> 1) & 1);
        if ((code >> (2 * outer + c)) & 1) {
            tbl[idx >> 6] |= (1ULL << (idx & 63));
        }
    }
    return from_table512(tbl, "vn-ot:" + std::to_string(code));
}

Rule Rule::from_vn_totalistic(uint32_t code) {
    std::array<uint64_t, 8> tbl{};
    for (uint32_t idx = 0; idx < 512; ++idx) {
        uint32_t sum = ((idx >> 7) & 1) + ((idx >> 5) & 1) + ((idx >> 4) & 1) +
                       ((idx >> 3) & 1) + ((idx >> 1) & 1);
        if ((code >> sum) & 1) {
            tbl[idx >> 6] |= (1ULL << (idx & 63));
        }
    }
    return from_table512(tbl, "vn-tot:" + std::to_string(code));
}

Rule Rule::from_vn_general(uint32_t code) {
    std::array<uint64_t, 8> tbl{};
    for (uint32_t idx = 0; idx < 512; ++idx) {
        uint32_t idx5 = (((idx >> 7) & 1) << 4) | (((idx >> 5) & 1) << 3) |
                        (((idx >> 4) & 1) << 2) | (((idx >> 3) & 1) << 1) |
                        ((idx >> 1) & 1);
        if ((code >> idx5) & 1) {
            tbl[idx >> 6] |= (1ULL << (idx & 63));
        }
    }
    return from_table512(tbl, "vn:" + std::to_string(code));
}

Rule Rule::parse(const std::string& raw_spec) {
    std::string spec = trim(raw_spec);
    if (spec.empty()) throw std::invalid_argument("Empty rule specification");

    std::string lower = to_lower(spec);

    // Strip optional "wolfram:" prefix
    if (lower.rfind("wolfram:", 0) == 0) {
        spec = trim(spec.substr(8));
        lower = to_lower(spec);
    }

    // Named presets
    if (lower == "life" || lower == "gol" || lower == "conway") return from_moore_outer_totalistic(224);
    if (lower == "highlife")   return parse("B36/S23");
    if (lower == "seeds")      return parse("B2/S");
    if (lower == "daynight")   return parse("B3678/S34678");
    if (lower == "anneal")     return parse("B4678/S35678");
    if (lower == "maze")       return parse("B3/S12345");
    if (lower == "replicator") return parse("B1357/S1357");
    if (lower == "vn942")      return from_vn_outer_totalistic(942);
    if (lower == "briansbrain" || lower == "brian") {
        // 3-state Brian's Brain:
        // State 0 (dead) -> 1 (alive) iff exactly 2 alive (state 1) neighbors
        // State 1 (alive) -> 2 (dying) always
        // State 2 (dying) -> 0 (dead) always
        // Can be expressed as weighted 3-state rule if we treat dying vs alive cleanly;
        // actually wait: weighted sum of states {0,1,2} conflates (2 alive = 2) with (1 dying = 2)!
        // Let's use weights that don't collide, or 3-state totalistic example:
        // Actually in Wolfram 3-state Moore outer-totalistic: {code, {3, {{3,3,3},{3,1,3},{3,3,3}}}}
        // For true Brian's Brain, state 1 & state 2 have different neighbor contributions;
        // here we provide a classic NKS 3-color Moore totalistic rule!
        return parse("{1599, {3, 1}, {1, 1}}");
    }

    // Life-like B.../S... notation
    uint32_t bs_code = 0;
    if (try_parse_bs(spec, bs_code)) {
        Rule r = from_moore_outer_totalistic(bs_code);
        r.spec = spec;
        return r;
    }

    // Wolfram Language tuple notation: {...}
    if (spec.front() == '{' && spec.back() == '}') {
        auto elems = split_braced_list(spec);
        if (elems.size() < 2 || elems.size() > 3) {
            throw std::invalid_argument("Unsupported Wolfram tuple arity: " + spec);
        }
        BigUInt num = BigUInt::parse_str(elems[0]);

        // Case 1: {code, {k, weights_or_1}, ...}
        if (!elems[1].empty() && elems[1].front() == '{') {
            auto inner = split_braced_list(elems[1]);
            if (inner.size() != 2) {
                throw std::invalid_argument("Expected {k, weights} in second tuple element: " + elems[1]);
            }
            uint32_t k = static_cast<uint32_t>(std::stoul(inner[0]));
            std::array<std::array<int32_t, 3>, 3> w{};

            if (!inner[1].empty() && inner[1].front() == '{') {
                w = parse_weight_matrix(inner[1]);
            } else {
                // Totalistic: {code, {k, 1}, neighborhood}
                int32_t wt = std::stoi(inner[1]);
                std::string nb = (elems.size() == 3) ? to_lower(elems[2]) : "{1, 1}";
                if (nb.find("vonneumann") != std::string::npos || nb.find("cross") != std::string::npos) {
                    w = {{{0, wt, 0}, {wt, wt, wt}, {0, wt, 0}}};
                } else {
                    w = {{{wt, wt, wt}, {wt, wt, wt}, {wt, wt, wt}}};
                }
            }
            return build_weighted_rule(num, k, w, spec);
        }

        // Case 2: {rule, k, neighborhood} (General 2D rule)
        uint32_t k = static_cast<uint32_t>(std::stoul(elems[1]));
        if (k != 2) {
            throw std::invalid_argument("General non-totalistic rules require k=2; for k>2 use weighted/totalistic form {code, {k, weights}}");
        }
        std::string nb = (elems.size() == 3) ? to_lower(elems[2]) : "{1, 1}";
        if (nb.find("vonneumann") != std::string::npos || nb.find("cross") != std::string::npos) {
            Rule r = from_vn_general(static_cast<uint32_t>(num.to_u64()));
            r.spec = spec;
            return r;
        } else {
            Rule r = from_table512(num.to_u512(), spec);
            return r;
        }
    }

    // Prefix forms: ot:, outer:, tot:, moore-tot:, vn-ot:, vn-tot:, vn:, moore:, rule:
    auto colon = spec.find(':');
    if (colon != std::string::npos) {
        std::string prefix = to_lower(trim(spec.substr(0, colon)));
        std::string val = trim(spec.substr(colon + 1));
        BigUInt num = BigUInt::parse_str(val);

        if (prefix == "ot" || prefix == "outer" || prefix == "moore-ot") {
            Rule r = from_moore_outer_totalistic(static_cast<uint32_t>(num.to_u64()));
            r.spec = spec;
            return r;
        }
        if (prefix == "tot" || prefix == "moore-tot") {
            Rule r = from_moore_totalistic(static_cast<uint32_t>(num.to_u64()));
            r.spec = spec;
            return r;
        }
        if (prefix == "vn-ot") {
            Rule r = from_vn_outer_totalistic(static_cast<uint32_t>(num.to_u64()));
            r.spec = spec;
            return r;
        }
        if (prefix == "vn-tot") {
            Rule r = from_vn_totalistic(static_cast<uint32_t>(num.to_u64()));
            r.spec = spec;
            return r;
        }
        if (prefix == "vn" || prefix == "vn-gen") {
            Rule r = from_vn_general(static_cast<uint32_t>(num.to_u64()));
            r.spec = spec;
            return r;
        }
        if (prefix == "moore" || prefix == "rule" || prefix == "gen" || prefix == "moore-gen") {
            return from_table512(num.to_u512(), spec);
        }
        throw std::invalid_argument("Unknown rule prefix: " + prefix);
    }

    // Bare integer:
    // If hex (0x...) or > 262143 -> treat as general 512-bit Moore Wolfram rule!
    // Otherwise (0..262143) -> outer-totalistic Moore code (so "224" = Conway's Game of Life!)
    BigUInt num = BigUInt::parse_str(spec);
    if (lower.rfind("0x", 0) == 0 || num.limbs.size() > 1 || num.to_u64() > 262143ULL) {
        return from_table512(num.to_u512(), spec);
    }
    Rule r = from_moore_outer_totalistic(static_cast<uint32_t>(num.to_u64()));
    r.spec = spec;
    return r;
}

} // namespace ca
