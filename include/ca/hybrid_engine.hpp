// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#pragma once

#include "ca/engine.hpp"
#include "ca/grid.hpp"
#include "ca/rule.hpp"

#include <cstdint>

namespace ca {

// Simultaneous 18-core CPU + 20-core Metal GPU heterogeneous execution on Unified Memory.
RunStats hybrid_run(const Rule& rule, BitGrid& grid, uint64_t steps,
                    BoundaryMode boundary, int cpu_threads = 0,
                    int temporal_k = 0, double gpu_frac = 0.0);

} // namespace ca
