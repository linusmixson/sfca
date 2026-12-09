// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#pragma once

#include "ca/engine.hpp"
#include "ca/grid.hpp"
#include "ca/rule.hpp"

#include <cstdint>
#include <string>

namespace ca {

bool metal_is_available();
std::string metal_device_info();

// Run binary CA on Apple M5 Pro GPU via runtime-JIT-compiled Metal compute shaders.
// Supports MetalSingleStep, MetalRegWave, MetalTgWave, and MetalAuto.
RunStats metal_run(const Rule& rule, BitGrid& grid, uint64_t steps,
                   Backend strategy, BoundaryMode boundary, int temporal_k = 0,
                   bool enable_sparse_skip = false);

// Async strip dispatch API for Hybrid CPU+GPU simultaneous execution:
// Launches GPU asynchronously on rows [row_start, row_end) for `k` steps from `src` -> `dst`
// using zero-copy unified memory buffers. Returns an opaque handle to wait on.
void* metal_launch_strip_k_async(const Rule& rule, const BitGrid& src, BitGrid& dst,
                                 uint32_t row_start, uint32_t row_end, uint32_t k,
                                 BoundaryMode boundary);
void metal_wait_async(void* handle);

// Zero-copy GPU-resident live simulation hook for interactive Metal UI:
// Encodes `steps` of the fastest Metal compute kernel directly into an existing
// MTLCommandBuffer (passed as `void*`), ping-ponging between Private `buf_a` and `buf_b`.
// Returns true if the output ended up in `buf_b` (so caller swaps `buf_a` <-> `buf_b`).
struct MetalLiveStepInfo {
    bool swapped = false;
    uint32_t op_count = 0;
    std::string kernel_name;
};
void* metal_shared_device(); // Returns retained/global id<MTLDevice> as void*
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
    bool enable_sparse_skip = false);

} // namespace ca
