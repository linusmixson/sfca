// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#pragma once

#include "ca/engine.hpp"
#include "ca/grid.hpp"
#include "ca/rule.hpp"

#include <cstdint>

namespace ca {

// Bit-exact scalar reference for multi-state k > 2 Wolfram weighted rules
void multistate_step_reference(const Rule& rule, const ByteGrid& src, ByteGrid& dst, BoundaryMode boundary);

// High-speed 18-core NEON multi-state engine
RunStats multistate_run_cpu(const Rule& rule, ByteGrid& grid, uint64_t steps,
                            BoundaryMode boundary, int num_threads = 0);

// High-speed Metal GPU multi-state engine (threadgroup-tiled)
RunStats multistate_run_metal(const Rule& rule, ByteGrid& grid, uint64_t steps,
                              BoundaryMode boundary);

// Zero-copy GPU-resident live simulation hook for multi-state (k > 2) rules.
// Encodes `steps` into an existing MTLCommandBuffer ping-ponging Private `buf_a` and `buf_b`.
// Returns true if output ended up in `buf_b` (caller swaps `buf_a` <-> `buf_b`).
bool multistate_encode_live_metal_steps(
    void* mtl_cmd_buffer,
    void* mtl_buf_a,
    void* mtl_buf_b,
    void* mtl_lut_buf,
    const Rule& rule,
    uint32_t width,
    uint32_t height,
    uint32_t stride,
    uint64_t steps,
    BoundaryMode boundary,
    std::string* out_kernel_name = nullptr);

} // namespace ca
