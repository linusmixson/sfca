// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#pragma once

#include "ca/engine.hpp"
#include "ca/grid.hpp"
#include "ca/rule.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace ca {

// Universal 8x8-Macro-Leaf Bit-Parallel HashLife Engine for ANY 512-bit 2D Wolfram rule!
//
// - Works for EVERY binary 2D Wolfram rule (outer-totalistic, totalistic, von Neumann,
//   and completely arbitrary 512-bit Moore rules) via compiled bit-parallel leaf evaluation.
// - Leaf nodes are 8x8 bitmaps stored directly as a single `uint64_t` (collapsing the bottom
//   3 quadtree levels into registers -> 16x-64x smaller memory & hash-table footprint!).
// - Supports arbitrary step counts `t` (both powers of 2 and exact arbitrary integers)
//   via binary decomposition of step sizes in O(log t) for periodic/structured/fractal patterns.
class HashLifeEngine {
public:
    explicit HashLifeEngine(const Rule& rule, size_t max_nodes = (1ULL << 22));
    ~HashLifeEngine();

    HashLifeEngine(const HashLifeEngine&) = delete;
    HashLifeEngine& operator=(const HashLifeEngine&) = delete;

    // Load cells from a BitGrid (zero-padded infinite plane) or coordinate list
    void load_from_grid(const BitGrid& grid);
    void load_from_cells(const std::vector<std::pair<int64_t, int64_t>>& cells);

    // Advance by an exact arbitrary number of generations `steps` (can be 10^9+!)
    void advance(uint64_t steps);

    // Extract region [x0, x0+dst.width()) x [y0, y0+dst.height()) into `dst`
    void export_to_grid(BitGrid& dst, int64_t x0 = 0, int64_t y0 = 0) const;

    uint64_t population() const;
    uint64_t generation() const { return generation_; }
    uint32_t root_level() const;
    size_t node_count() const;
    size_t cache_hits() const;

private:
    struct Impl;
    Impl* impl_;
    uint64_t generation_ = 0;
};

// Convenience wrapper matching RunStats interface (Zero boundary on finite region)
RunStats hashlife_run(const Rule& rule, BitGrid& grid, uint64_t steps);

} // namespace ca
