// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#pragma once

#include "ca/engine.hpp"
#include "ca/grid.hpp"
#include "ca/rule.hpp"

#include <cstdint>

namespace ca {

// Bit-exact scalar reference implementation (always 100% ground truth)
void cpu_step_reference(const Rule& rule, const BitGrid& src, BitGrid& dst, BoundaryMode boundary);
RunStats cpu_run_reference(const Rule& rule, BitGrid& grid, uint64_t steps, BoundaryMode boundary);

// High-performance 18-core NEON (EOR3/BSL/BCAX) + temporal wavefront + dynamic JIT
RunStats cpu_run_neon(const Rule& rule, BitGrid& grid, uint64_t steps,
                      BoundaryMode boundary, int num_threads = 0, int temporal_k = 0, bool enable_jit = true);

// High-performance SME2 512-bit Streaming SVE + temporal wavefront + dynamic JIT
RunStats cpu_run_sme2(const Rule& rule, BitGrid& grid, uint64_t steps,
                      BoundaryMode boundary, int num_threads = 0, int temporal_k = 0, bool enable_jit = true);

// Strip execution helper used by Hybrid CPU+GPU engine:
// Advances rows [row_start, row_end) of `src` by `k` steps into `dst` (using halo rows outside [row_start, row_end) in `src`).
void cpu_run_strip_k(const Rule& rule, const BitGrid& src, BitGrid& dst,
                     uint32_t row_start, uint32_t row_end, uint32_t k,
                     BoundaryMode boundary, int num_threads = 0, bool enable_jit = true);

// Compiled single-step function pointer for 8x8 bit-parallel HashLife macro-leaf evaluation:
// Given 16x16 neighborhood (16 uint16_t rows, or 32-bit packed), steps 1 generation.
// Actually even simpler: step an entire array of 16 uint64_t words (or single 64-bit word row).
using RowStepU64Fn = uint64_t(*)(uint64_t top, uint64_t mid, uint64_t bot,
                                 uint64_t topL, uint64_t midL, uint64_t botL,
                                 uint64_t topR, uint64_t midR, uint64_t botR);
RowStepU64Fn cpu_get_jit_u64_fn(const Rule& rule);

} // namespace ca
