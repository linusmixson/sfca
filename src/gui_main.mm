// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <MetalKit/MetalKit.h>
#import <QuartzCore/QuartzCore.h>

#include "ca/grid.hpp"
#include "ca/metal_engine.hpp"
#include "ca/multistate.hpp"
#include "ca/rule.hpp"
#include "ca/starts.hpp"
#include "ca/synth.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

// ============================================================================
// Metal Shaders: Zero-Copy Bit-Packed / Multi-State Renderer + GPU Brush Stamp
// ============================================================================
static const char* kGuiShaderMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct RenderUniforms {
    uint  grid_w;
    uint  grid_h;
    uint  stride_u32;   // for binary: u32 words/row; for multistate: bytes/row
    uint  num_states;   // 2 = binary bit-packed, >2 = byte-packed
    float view_w;
    float view_h;
    float cam_x;        // grid coordinate at viewport center
    float cam_y;
    float zoom;         // screen pixels per cell
    uint  palette;      // 0=Obsidian Cyan, 1=Thermal Magma, 2=Matrix Emerald, 3=NKS Paper, 4=Spectrum
    uint  show_grid;
    uint  pad;
};

struct VertexOut {
    float4 pos [[position]];
    float2 px;
};

vertex VertexOut vs_fullscreen(uint vid [[vertex_id]],
                               constant RenderUniforms& u [[buffer(0)]]) {
    // Fullscreen triangle covering [-1, 3] x [-1, 3]
    float2 pos[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VertexOut o;
    o.pos = float4(pos[vid], 0.0, 1.0);
    float2 uv = pos[vid] * 0.5 + 0.5;
    // Flip Y so grid row 0 is at top of window
    o.px = float2(uv.x * u.view_w, (1.0 - uv.y) * u.view_h);
    return o;
}

inline float3 palette_binary(float d, uint pal) {
    d = clamp(d, 0.0f, 1.0f);
    if (pal == 0u) {
        // Obsidian Cyan: deep midnight -> electric teal -> glowing cyan -> crisp white
        float3 c0 = float3(0.025, 0.040, 0.075);
        float3 c1 = float3(0.020, 0.360, 0.580);
        float3 c2 = float3(0.180, 0.880, 0.960);
        float3 c3 = float3(0.920, 0.990, 1.000);
        if (d < 0.35f) return mix(c0, c1, d / 0.35f);
        if (d < 0.75f) return mix(c1, c2, (d - 0.35f) / 0.40f);
        return mix(c2, c3, (d - 0.75f) / 0.25f);
    } else if (pal == 1u) {
        // Thermal Magma
        float3 c0 = float3(0.020, 0.015, 0.045);
        float3 c1 = float3(0.450, 0.080, 0.380);
        float3 c2 = float3(0.950, 0.360, 0.120);
        float3 c3 = float3(1.000, 0.960, 0.720);
        if (d < 0.35f) return mix(c0, c1, d / 0.35f);
        if (d < 0.72f) return mix(c1, c2, (d - 0.35f) / 0.37f);
        return mix(c2, c3, (d - 0.72f) / 0.28f);
    } else if (pal == 2u) {
        // Matrix Emerald
        float3 c0 = float3(0.020, 0.040, 0.030);
        float3 c1 = float3(0.050, 0.480, 0.220);
        float3 c2 = float3(0.240, 0.960, 0.480);
        float3 c3 = float3(0.900, 1.000, 0.940);
        if (d < 0.40f) return mix(c0, c1, d / 0.40f);
        if (d < 0.80f) return mix(c1, c2, (d - 0.40f) / 0.40f);
        return mix(c2, c3, (d - 0.80f) / 0.20f);
    } else if (pal == 3u) {
        // NKS Paper Ink (Wolfram book aesthetic: crisp cream paper + jet ink)
        float3 paper = float3(0.965, 0.960, 0.942);
        float3 ink   = float3(0.065, 0.070, 0.085);
        return mix(paper, ink, pow(d, 0.85f));
    } else {
        // Spectrum
        float3 c0 = float3(0.035, 0.030, 0.065);
        if (d < 0.001f) return c0;
        float h = fract(0.62f - 0.55f * d);
        float3 rgb = clamp(abs(fract(h + float3(1.0, 2.0/3.0, 1.0/3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
        return mix(c0, mix(rgb, float3(1.0), 0.18f * d), smoothstep(0.0f, 0.12f, d));
    }
}

inline float3 palette_multistate(uint s, uint k, uint pal) {
    if (s == 0u) {
        return (pal == 3u) ? float3(0.965, 0.960, 0.942) : float3(0.030, 0.038, 0.062);
    }
    float t = float(s) / float(max(k - 1u, 1u));
    if (pal == 4u || pal == 0u) {
        // High-contrast categorical/spectral colors for multi-state CA
        float3 cols[8] = {
            float3(0.030, 0.038, 0.062),
            float3(0.140, 0.850, 0.980),
            float3(0.980, 0.440, 0.220),
            float3(0.680, 0.950, 0.260),
            float3(0.860, 0.340, 0.960),
            float3(1.000, 0.840, 0.220),
            float3(0.240, 0.540, 1.000),
            float3(1.000, 0.280, 0.540)
        };
        if (k <= 8u) return cols[s & 7u];
        return palette_binary(t, 4u);
    }
    return palette_binary(t, pal);
}

// Fast bit-packed binary renderer with hardware popcount horizontal supersampling!
fragment float4 fs_render_binary(VertexOut in [[stage_in]],
                                 device const uint* grid [[buffer(0)]],
                                 constant RenderUniforms& u [[buffer(1)]]) {
    float2 center = float2(u.view_w, u.view_h) * 0.5f;
    float gx = u.cam_x + (in.px.x - center.x) / u.zoom;
    float gy = u.cam_y + (in.px.y - center.y) / u.zoom;

    // Out-of-bounds subtle frame border
    if (gx < 0.0f || gy < 0.0f || gx >= float(u.grid_w) || gy >= float(u.grid_h)) {
        float dist_x = max(-gx, gx - float(u.grid_w));
        float dist_y = max(-gy, gy - float(u.grid_h));
        float dpx = max(dist_x, dist_y) * u.zoom;
        float3 bg = (u.palette == 3u) ? float3(0.84, 0.83, 0.81) : float3(0.012, 0.016, 0.028);
        if (dpx < 1.5f) {
            return float4(mix(float3(0.25, 0.55, 0.72), bg, dpx / 1.5f), 1.0f);
        }
        return float4(bg, 1.0f);
    }

    float cells_per_px = 1.0f / u.zoom;
    float density = 0.0f;

    if (cells_per_px <= 1.15f) {
        // Zoomed in: exact 1-bit lookup
        uint ix = min(uint(gx), u.grid_w - 1u);
        uint iy = min(uint(gy), u.grid_h - 1u);
        uint w = grid[iy * u.stride_u32 + (ix >> 5)];
        density = float((w >> (ix & 31u)) & 1u);

        float3 col = palette_binary(density, u.palette);
        if (u.show_grid != 0u && u.zoom >= 5.0f) {
            float fx = fract(gx);
            float fy = fract(gy);
            float edge = min(min(fx, 1.0f - fx), min(fy, 1.0f - fy)) * u.zoom;
            if (edge < 0.65f) {
                float alpha = clamp((u.zoom - 5.0f) / 10.0f, 0.0f, 0.35f);
                float3 gcol = (u.palette == 3u) ? float3(0.75) : float3(0.20, 0.28, 0.38);
                col = mix(col, gcol, alpha);
            }
        }
        return float4(col, 1.0f);
    } else {
        // Zoomed out: hardware popcount box-filter across footprint!
        // Covers up to 32 cells horizontally in 1-2 uint reads via popcount(),
        // and up to 8 sampled rows vertically -> smooth AA, <0.25ms even at 16384x16384!
        uint span = clamp(uint(ceil(cells_per_px)), 2u, 32u);
        uint x0 = uint(gx);
        uint y0 = uint(gy);
        uint x1 = min(x0 + span, u.grid_w);
        uint y1 = min(y0 + span, u.grid_h);
        uint dx = max(x1 - x0, 1u);
        uint dy = max(y1 - y0, 1u);

        uint y_stride = max(dy / 8u, 1u);
        uint w0 = x0 >> 5;
        uint b0 = x0 & 31u;
        uint w1 = (x1 - 1u) >> 5;
        uint b1 = (x1 - 1u) & 31u;

        uint mask0 = (~0u << b0);
        uint mask1 = (b1 == 31u) ? ~0u : ((1u << (b1 + 1u)) - 1u);
        if (w0 == w1) mask0 &= mask1;

        uint live = 0u;
        uint total_rows = 0u;
        for (uint y = y0; y < y1; y += y_stride) {
            uint base = y * u.stride_u32;
            live += popcount(grid[base + w0] & mask0);
            if (w1 > w0) {
                live += popcount(grid[base + w1] & mask1);
            }
            total_rows++;
        }
        float raw = float(live) / float(max(total_rows * dx, 1u));
        // Subtle gamma lift so sparse structures (gliders, fractals) stay clearly visible when zoomed out
        density = (raw > 0.0f) ? clamp(pow(raw, 0.62f) * 1.15f, 0.08f, 1.0f) : 0.0f;
        return float4(palette_binary(density, u.palette), 1.0f);
    }
}

// Fast byte-packed multi-state renderer
fragment float4 fs_render_multistate(VertexOut in [[stage_in]],
                                     device const uchar* grid [[buffer(0)]],
                                     constant RenderUniforms& u [[buffer(1)]]) {
    float2 center = float2(u.view_w, u.view_h) * 0.5f;
    float gx = u.cam_x + (in.px.x - center.x) / u.zoom;
    float gy = u.cam_y + (in.px.y - center.y) / u.zoom;

    if (gx < 0.0f || gy < 0.0f || gx >= float(u.grid_w) || gy >= float(u.grid_h)) {
        float3 bg = (u.palette == 3u) ? float3(0.84, 0.83, 0.81) : float3(0.012, 0.016, 0.028);
        return float4(bg, 1.0f);
    }

    float cells_per_px = 1.0f / u.zoom;
    if (cells_per_px <= 1.5f) {
        uint ix = min(uint(gx), u.grid_w - 1u);
        uint iy = min(uint(gy), u.grid_h - 1u);
        uint s = uint(grid[iy * u.stride_u32 + ix]);
        float3 col = palette_multistate(s, u.num_states, u.palette);
        if (u.show_grid != 0u && u.zoom >= 5.0f) {
            float fx = fract(gx), fy = fract(gy);
            float edge = min(min(fx, 1.0f - fx), min(fy, 1.0f - fy)) * u.zoom;
            if (edge < 0.65f) {
                col = mix(col, float3(0.20, 0.25, 0.35), clamp((u.zoom - 5.0f) / 10.0f, 0.0f, 0.35f));
            }
        }
        return float4(col, 1.0f);
    } else {
        // 2x2 stratified box average for crisp zoomed-out multi-state
        float step = max(cells_per_px * 0.45f, 1.0f);
        float3 accum = float3(0.0);
        for (int dy = 0; dy < 2; ++dy) {
            for (int dx = 0; dx < 2; ++dx) {
                uint ix = min(uint(gx + float(dx) * step), u.grid_w - 1u);
                uint iy = min(uint(gy + float(dy) * step), u.grid_h - 1u);
                uint s = uint(grid[iy * u.stride_u32 + ix]);
                accum += palette_multistate(s, u.num_states, u.palette);
            }
        }
        return float4(accum * 0.25f, 1.0f);
    }
}

// Direct GPU edit kernel: paints/stamps cell coordinates straight into Private GPU buffer
struct EditCell {
    uint x;
    uint y;
    uint val;
    uint pad;
};

struct EditParams {
    uint count;
    uint stride_u32;
    uint grid_w;
    uint grid_h;
};

kernel void cs_edit_binary(device atomic_uint* grid [[buffer(0)]],
                           device const EditCell* edits [[buffer(1)]],
                           constant EditParams& p [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) return;
    EditCell e = edits[gid];
    if (e.x >= p.grid_w || e.y >= p.grid_h) return;
    uint idx = e.y * p.stride_u32 + (e.x >> 5);
    uint bit = 1u << (e.x & 31u);
    if (e.val != 0u) {
        atomic_fetch_or_explicit(&grid[idx], bit, memory_order_relaxed);
    } else {
        atomic_fetch_and_explicit(&grid[idx], ~bit, memory_order_relaxed);
    }
}

kernel void cs_edit_multistate(device uchar* grid [[buffer(0)]],
                               device const EditCell* edits [[buffer(1)]],
                               constant EditParams& p [[buffer(2)]],
                               uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) return;
    EditCell e = edits[gid];
    if (e.x >= p.grid_w || e.y >= p.grid_h) return;
    grid[e.y * p.stride_u32 + e.x] = uchar(e.val);
}
)MSL";

// ============================================================================
// Curated Presets & Pattern Stamps
// ============================================================================
struct RulePreset {
    const char* title;
    const char* spec;
    double default_density;
    bool center_seed;
};

static const RulePreset kRulePresets[] = {
    {"Conway's Game of Life (224)",         "224",                             0.35, false},
    {"HighLife (B36/S23)",                  "B36/S23",                         0.30, false},
    {"Seeds (B2/S)",                        "B2/S",                            0.02, true},
    {"Day & Night (B3678/S34678)",          "B3678/S34678",                    0.50, false},
    {"Anneal (B4678/S35678)",               "B4678/S35678",                    0.50, false},
    {"Maze (B3/S12345)",                    "B3/S12345",                       0.12, false},
    {"Replicator (B1357/S1357)",            "B1357/S1357",                     0.00, true},
    {"Wolfram vn-ot:942 (Fractal)",         "vn-ot:942",                       0.00, true},
    {"Wolfram Totalistic tot:738",          "tot:738",                         0.40, false},
    {"VN General Parity (vn:0x69969669)",   "vn:0x69969669",                   0.00, true},
    {"Random 512-bit General Moore",        "moore:0x5a3c9e1f8b2d4706c1e93f7a5284d6b09f4c2e817a3b5d92e6f108c4a3d7b52e19c4e7f2a8b35d60f1e4c9a27b83d5164f2a9c7e3b6d8015a4c2f9e73b5d8146", 0.50, false},
    {"Multi-State k=3 ({1599,{3,1},{1,1}})","{1599, {3, 1}, {1, 1}}",           0.40, false},
    {"Multi-State k=4 Totalistic",          "{12345678901234567890, {4, 1}, {1, 1}}", 0.40, false},
};

struct PatternStamp {
    const char* name;
    const char* rle;
};

static const PatternStamp kPatterns[] = {
    {"Gosper Glider Gun", "24bo11b$22bobo11b$12b2o6b2o12b2o$11bo3bo4b2o12b2o$2o8bo5bo3b2o14b$2o8bo3bob2o4bobo11b$10bo5bo7bo11b$11bo3bo20b$12b2o!"},
    {"Glider",            "bo$2bo$3o!"},
    {"R-Pentomino",       "b2o$2o$bo!"},
    {"Acorn",             "bo$3bo$2o2b3o!"},
    {"LWSS Spaceship",    "bo2bo$o$o3bo$4o!"},
    {"Pulsar (P3)",       "2b3o3b3o2b2$o4bobo4bo$o4bobo4bo$o4bobo4bo$2b3o3b3o2b2$2b3o3b3o2b$o4bobo4bo$o4bobo4bo$o4bobo4bo2$2b3o3b3o2b!"},
    {"Single Seed (1x1)", "o!"},
};

static std::vector<std::pair<int32_t, int32_t>> parse_rle_cells(const char* rle) {
    std::vector<std::pair<int32_t, int32_t>> cells;
    int32_t x = 0, y = 0, run = 0;
    for (const char* p = rle; *p && *p != '!'; ++p) {
        char c = *p;
        if (c >= '0' && c <= '9') {
            run = run * 10 + (c - '0');
        } else if (c == 'b' || c == '.') {
            x += (run ? run : 1);
            run = 0;
        } else if (c == 'o' || c == 'A') {
            int n = run ? run : 1;
            for (int i = 0; i < n; ++i) cells.push_back({x + i, y});
            x += n;
            run = 0;
        } else if (c == '$') {
            y += (run ? run : 1);
            x = 0;
            run = 0;
        }
    }
    if (cells.empty()) return cells;
    int32_t minx = cells[0].first, maxx = minx, miny = cells[0].second, maxy = miny;
    for (auto& pt : cells) {
        minx = std::min(minx, pt.first); maxx = std::max(maxx, pt.first);
        miny = std::min(miny, pt.second); maxy = std::max(maxy, pt.second);
    }
    int32_t cx = (minx + maxx) / 2;
    int32_t cy = (miny + maxy) / 2;
    for (auto& pt : cells) {
        pt.first -= cx;
        pt.second -= cy;
    }
    return cells;
}

// ============================================================================
// GPU Struct Mirrors
// ============================================================================
struct RenderUniforms {
    uint32_t grid_w;
    uint32_t grid_h;
    uint32_t stride_u32;
    uint32_t num_states;
    float view_w;
    float view_h;
    float cam_x;
    float cam_y;
    float zoom;
    uint32_t palette;
    uint32_t show_grid;
    uint32_t pad;
};

struct EditCell {
    uint32_t x;
    uint32_t y;
    uint32_t val;
    uint32_t pad;
};

struct EditParams {
    uint32_t count;
    uint32_t stride_u32;
    uint32_t grid_w;
    uint32_t grid_h;
};

// ============================================================================
// Zero-Overhead Live GPU Engine (Decoupled Compute + Render)
// ============================================================================
class LiveGPUController {
public:
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> renderQueue = nil;
    id<MTLCommandQueue> computeQueue = nil;

    id<MTLRenderPipelineState> rpsoBinary = nil;
    id<MTLRenderPipelineState> rpsoMulti = nil;
    id<MTLComputePipelineState> cpsoEditBinary = nil;
    id<MTLComputePipelineState> cpsoEditMulti = nil;

    // Triple-buffered Private GPU buffers (zero CPU copy during live execution!)
    id<MTLBuffer> simA = nil;
    id<MTLBuffer> simB = nil;
    id<MTLBuffer> dispBuf = nil;
    id<MTLBuffer> msLutBuf = nil;
    size_t bufBytes = 0;

    // Simulation state (guarded by stateMutex when reconfiguring / switching modes)
    std::mutex stateMutex;
    ca::Rule rule = ca::Rule::parse("224");
    ca::BoundaryMode boundary = ca::BoundaryMode::Toroidal;
    uint32_t gridW = 4096;
    uint32_t gridH = 4096;
    uint32_t strideU32 = 128; // u32 words/row for binary, bytes/row for multistate
    uint64_t seed = 42;
    double density = 0.35;
    std::vector<ca::StartPreset> availableStarts;
    ca::StartKind activeStartKind = ca::StartKind::RandomSoup;

    std::atomic<bool> playing{true};
    std::atomic<bool> turboMode{false};
    std::atomic<int>  stepsPerFrame{4};     // >0 = steps/frame; <=0 = slow-mo (-1..-60 -> gen/s)
    std::atomic<double> slowGenPerSec{0.0}; // >0 => cap gens/sec in slow-mo
    std::atomic<uint64_t> singleStepPending{0};
    std::atomic<uint64_t> generation{0};

    // Pending GPU edits from mouse clicks/drags
    std::mutex editMutex;
    std::vector<EditCell> pendingEdits;

    // Turbo background compute thread (never blocks UI, never choked by VSync!)
    std::atomic<bool> turboThreadQuit{false};
    std::atomic<bool> turboRunning{false};
    std::atomic<bool> wantSnapshot{false};
    std::atomic<bool> snapshotReady{false};
    std::thread turboThread;

    // Live telemetry (updated lock-free / atomically)
    std::atomic<double> gpuComputeGcellsSec{0.0};
    std::atomic<double> wallGcellsSec{0.0};
    std::atomic<double> lastRenderMs{0.0};
    std::atomic<double> lastComputeMs{0.0};
    std::atomic<double> currentFps{0.0};
    std::mutex infoMutex;
    std::string activeKernelName = "TgWaveM4";
    std::string lastRuleError;

    // Frame pacing / slow-mo / FPS tracking
    dispatch_semaphore_t frameSem = nil;
    double slowAccum = 0.0;
    std::chrono::steady_clock::time_point lastFrameTime = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point fpsWindowStart = std::chrono::steady_clock::now();
    uint32_t fpsFrameCount = 0;

    // Camera & visual state
    float camX = 2048.0f;
    float camY = 2048.0f;
    float zoom = 0.25f;
    uint32_t palette = 0;
    bool showGrid = true;
    int toolMode = 0; // 0=Pan, 1=Draw, 2=Erase, 3=Stamp
    int stampIndex = 0;
    int brushRadius = 2;

    bool init(MTLPixelFormat colorFormat) {
        @autoreleasepool {
            device = (__bridge id<MTLDevice>)ca::metal_shared_device();
            if (!device) device = MTLCreateSystemDefaultDevice();
            if (!device) return false;
            renderQueue = [device newCommandQueue];
            computeQueue = [device newCommandQueue];
            frameSem = dispatch_semaphore_create(2);

            NSError* err = nil;
            id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:kGuiShaderMSL]
                                                      options:nil
                                                        error:&err];
            if (!lib) {
                std::fprintf(stderr, "GUI shader compile error: %s\n", [[err localizedDescription] UTF8String]);
                return false;
            }

            id<MTLFunction> vs = [lib newFunctionWithName:@"vs_fullscreen"];
            id<MTLFunction> fsBin = [lib newFunctionWithName:@"fs_render_binary"];
            id<MTLFunction> fsMs  = [lib newFunctionWithName:@"fs_render_multistate"];

            MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
            rpd.vertexFunction = vs;
            rpd.fragmentFunction = fsBin;
            rpd.colorAttachments[0].pixelFormat = colorFormat;
            rpsoBinary = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
            if (!rpsoBinary) {
                std::fprintf(stderr, "rpsoBinary error: %s\n", [[err localizedDescription] UTF8String]);
                return false;
            }

            rpd.fragmentFunction = fsMs;
            rpsoMulti = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
            if (!rpsoMulti) {
                std::fprintf(stderr, "rpsoMulti error: %s\n", [[err localizedDescription] UTF8String]);
                return false;
            }

            cpsoEditBinary = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"cs_edit_binary"] error:&err];
            cpsoEditMulti  = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"cs_edit_multistate"] error:&err];
            if (!cpsoEditBinary || !cpsoEditMulti) return false;
        }

        refresh_starts_for_current_rule();
        rebuild_grid(gridW, gridH, /*clear_only=*/false);
        start_turbo_worker();
        return true;
    }

    void refresh_starts_for_current_rule() {
        ca::Rule rcopy;
        {
            std::lock_guard<std::mutex> lk(stateMutex);
            rcopy = rule;
        }
        availableStarts = ca::get_starting_points_for_rule(rcopy);
        if (!availableStarts.empty()) {
            activeStartKind = availableStarts[0].kind;
        }
    }

    ~LiveGPUController() {
        turboThreadQuit.store(true);
        if (turboThread.joinable()) turboThread.join();
    }

    void fit_view(float viewW, float viewH) {
        if (viewW < 10.0f || viewH < 10.0f) return;
        camX = float(gridW) * 0.5f;
        camY = float(gridH) * 0.5f;
        float zx = (viewW * 0.96f) / float(gridW);
        float zy = (viewH * 0.96f) / float(gridH);
        zoom = std::clamp(std::min(zx, zy), 0.02f, 64.0f);
    }

    void allocate_gpu_buffers_locked(size_t bytes) {
        size_t aligned = (std::max<size_t>(bytes, 4096) + 4095) & ~size_t(4095);
        if (aligned != bufBytes || !simA || !simB || !dispBuf) {
            simA    = [device newBufferWithLength:aligned options:MTLResourceStorageModePrivate];
            simB    = [device newBufferWithLength:aligned options:MTLResourceStorageModePrivate];
            dispBuf = [device newBufferWithLength:aligned options:MTLResourceStorageModePrivate];
            bufBytes = aligned;
        }
    }

    void upload_lut_locked() {
        if (rule.num_states <= 2) return;
        size_t lut_bytes = std::max<size_t>(rule.multistate_lut.size(), 256);
        msLutBuf = [device newBufferWithLength:lut_bytes options:MTLResourceStorageModeShared];
        std::memset([msLutBuf contents], 0, lut_bytes);
        if (!rule.multistate_lut.empty()) {
            std::memcpy([msLutBuf contents], rule.multistate_lut.data(), rule.multistate_lut.size());
        }
    }

    void rebuild_grid(uint32_t w, uint32_t h, bool clear_only) {
        std::lock_guard<std::mutex> lk(stateMutex);
        // Drain any in-flight GPU work before resizing/uploading
        @autoreleasepool {
            id<MTLCommandBuffer> drain = [computeQueue commandBuffer];
            [drain commit];
            [drain waitUntilCompleted];
        }
        gridW = w;
        gridH = h;
        generation.store(0);
        gpuComputeGcellsSec.store(0.0);
        wallGcellsSec.store(0.0);

        @autoreleasepool {
            if (rule.num_states == 2) {
                ca::BitGrid g(w, h);
                if (clear_only) {
                    g.clear();
                } else {
                    ca::generate_binary_start(g, activeStartKind, seed++, density);
                }
                strideU32 = g.stride_u32();
                size_t activeBytes = size_t(h) * size_t(strideU32) * sizeof(uint32_t);
                allocate_gpu_buffers_locked(g.alloc_bytes());

                id<MTLBuffer> stage = [device newBufferWithBytes:g.data()
                                                          length:std::max<size_t>(activeBytes, 4096)
                                                         options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> cmd = [computeQueue commandBuffer];
                id<MTLBlitCommandEncoder> bl = [cmd blitCommandEncoder];
                [bl copyFromBuffer:stage sourceOffset:0 toBuffer:simA destinationOffset:0 size:activeBytes];
                [bl copyFromBuffer:stage sourceOffset:0 toBuffer:dispBuf destinationOffset:0 size:activeBytes];
                [bl endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
            } else {
                ca::ByteGrid g(w, h, rule.num_states);
                if (clear_only) {
                    g.clear();
                } else {
                    ca::generate_multistate_start(g, activeStartKind, seed++);
                }
                strideU32 = g.stride();
                size_t activeBytes = size_t(h) * size_t(strideU32);
                allocate_gpu_buffers_locked(g.alloc_bytes());
                upload_lut_locked();

                id<MTLBuffer> stage = [device newBufferWithBytes:g.data()
                                                          length:std::max<size_t>(activeBytes, 4096)
                                                         options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> cmd = [computeQueue commandBuffer];
                id<MTLBlitCommandEncoder> bl = [cmd blitCommandEncoder];
                [bl copyFromBuffer:stage sourceOffset:0 toBuffer:simA destinationOffset:0 size:activeBytes];
                [bl copyFromBuffer:stage sourceOffset:0 toBuffer:dispBuf destinationOffset:0 size:activeBytes];
                [bl endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
            }
        }
        snapshotReady.store(true);
    }

    void rebuild_grid(uint32_t w, uint32_t h, bool center_seed, bool clear_only) {
        if (center_seed) {
            activeStartKind = (rule.num_states == 2) ? ca::StartKind::SingleCenterSeed : ca::StartKind::MultiSingleSeed;
        }
        rebuild_grid(w, h, clear_only);
    }

    bool set_rule_spec(const std::string& spec, bool reinit_if_k_changes = true) {
        try {
            ca::Rule parsed = ca::Rule::parse(spec);
            bool need_reinit = false;
            {
                std::lock_guard<std::mutex> lk(stateMutex);
                bool k_changed = (parsed.num_states != rule.num_states);
                rule = std::move(parsed);
                if (rule.num_states > 2) {
                    upload_lut_locked();
                } else {
                    // Warm synthesize immediately so first frame has zero hitch
                    auto c = ca::synthesize_rule(rule, ca::TargetArch::MetalGPU);
                    std::lock_guard<std::mutex> ik(infoMutex);
                    activeKernelName = std::string(ca::rule_class_name(rule.rule_class)) +
                                       " (" + std::to_string(c.op_count) + " GPU ops)";
                }
                need_reinit = k_changed && reinit_if_k_changes;
            }
            {
                std::lock_guard<std::mutex> ik(infoMutex);
                lastRuleError.clear();
            }
            if (need_reinit) {
                rebuild_grid(gridW, gridH, false, false);
            }
            return true;
        } catch (const std::exception& ex) {
            std::lock_guard<std::mutex> ik(infoMutex);
            lastRuleError = ex.what();
            return false;
        }
    }

    void queue_edits(const std::vector<EditCell>& cells) {
        if (cells.empty()) return;
        std::lock_guard<std::mutex> lk(editMutex);
        pendingEdits.insert(pendingEdits.end(), cells.begin(), cells.end());
    }

    void flush_edits_encoded(id<MTLCommandBuffer> cmd, id<MTLBuffer> targetA, id<MTLBuffer> targetDisp) {
        std::vector<EditCell> batch;
        {
            std::lock_guard<std::mutex> lk(editMutex);
            if (pendingEdits.empty()) return;
            batch.swap(pendingEdits);
        }
        id<MTLBuffer> editBuf = [device newBufferWithBytes:batch.data()
                                                    length:batch.size() * sizeof(EditCell)
                                                   options:MTLResourceStorageModeShared];
        EditParams ep{};
        ep.count = uint32_t(batch.size());
        ep.stride_u32 = strideU32;
        ep.grid_w = gridW;
        ep.grid_h = gridH;

        id<MTLComputePipelineState> pso = (rule.num_states == 2) ? cpsoEditBinary : cpsoEditMulti;
        auto encode_into = [&](id<MTLBuffer> dst) {
            if (!dst) return;
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:dst offset:0 atIndex:0];
            [enc setBuffer:editBuf offset:0 atIndex:1];
            [enc setBytes:&ep length:sizeof(ep) atIndex:2];
            uint32_t tg = 64;
            uint32_t n = uint32_t(batch.size());
            [enc dispatchThreads:MTLSizeMake(n, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(std::min(n, tg), 1, 1)];
            [enc endEncoding];
        };
        encode_into(targetA);
        if (targetDisp && targetDisp != targetA) encode_into(targetDisp);
    }

    // Background uncapped Turbo Compute Worker:
    // Keeps 2 batched Private-buffer command buffers in flight continuously on `computeQueue`
    // so the 20-core M5 Pro GPU stays 100% saturated (3.4–4.7+ Tcells/s) while UI previews at 60/120Hz!
    void start_turbo_worker() {
        turboThread = std::thread([this]() {
            dispatch_semaphore_t inflight = dispatch_semaphore_create(2);
            auto wallStart = std::chrono::steady_clock::now();
            uint64_t wallSteps = 0;

            while (!turboThreadQuit.load(std::memory_order_relaxed)) {
                if (!turboMode.load(std::memory_order_relaxed) || !playing.load(std::memory_order_relaxed)) {
                    turboRunning.store(false);
                    wallSteps = 0;
                    std::this_thread::sleep_for(std::chrono::milliseconds(4));
                    continue;
                }

                turboRunning.store(true);
                dispatch_semaphore_wait(inflight, DISPATCH_TIME_FOREVER);
                if (turboThreadQuit.load()) {
                    dispatch_semaphore_signal(inflight);
                    break;
                }

                @autoreleasepool {
                    std::lock_guard<std::mutex> lk(stateMutex);
                    if (!turboMode.load() || !playing.load() || !simA || !simB) {
                        dispatch_semaphore_signal(inflight);
                        continue;
                    }

                    uint64_t batchSteps = 256;
                    if (rule.num_states > 2) {
                        batchSteps = (gridW >= 4096) ? 32 : 64;
                    } else if (rule.rule_class == ca::RuleClass::MooreGeneral) {
                        batchSteps = (gridW >= 8192) ? 64 : 128;
                    } else if (gridW >= 16384) {
                        batchSteps = 128;
                    }

                    id<MTLCommandBuffer> cmd = [computeQueue commandBuffer];
                    flush_edits_encoded(cmd, simA, nil);

                    std::string kname;
                    bool swapped = false;
                    if (rule.num_states == 2) {
                        auto info = ca::metal_encode_live_binary_steps(
                            (__bridge void*)cmd, (__bridge void*)simA, (__bridge void*)simB,
                            rule, gridW, gridH, strideU32, batchSteps, boundary, false);
                        swapped = info.swapped;
                        kname = info.kernel_name;
                    } else {
                        swapped = ca::multistate_encode_live_metal_steps(
                            (__bridge void*)cmd, (__bridge void*)simA, (__bridge void*)simB,
                            (__bridge void*)msLutBuf, rule, gridW, gridH, strideU32, batchSteps, boundary, &kname);
                    }
                    if (swapped) std::swap(simA, simB);

                    // Non-blocking UI snapshot: ONLY blit Private->Private (~0.06ms on 8K) when UI requested a fresh frame!
                    bool didSnap = false;
                    if (wantSnapshot.exchange(false, std::memory_order_acq_rel) && dispBuf) {
                        size_t activeBytes = (rule.num_states == 2)
                            ? (size_t(gridH) * size_t(strideU32) * sizeof(uint32_t))
                            : (size_t(gridH) * size_t(strideU32));
                        id<MTLBlitCommandEncoder> bl = [cmd blitCommandEncoder];
                        [bl copyFromBuffer:simA sourceOffset:0 toBuffer:dispBuf destinationOffset:0 size:activeBytes];
                        [bl endEncoding];
                        didSnap = true;
                    }

                    uint64_t cells = uint64_t(gridW) * uint64_t(gridH);
                    if (wallSteps == 0) wallStart = std::chrono::steady_clock::now();
                    wallSteps += batchSteps;

                    if (!kname.empty()) {
                        std::lock_guard<std::mutex> ik(infoMutex);
                        activeKernelName = kname + " [TURBO]";
                    }

                    [cmd addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                        double gpuSec = cb.GPUEndTime - cb.GPUStartTime;
                        if (gpuSec > 1e-6) {
                            double gcs = (double(cells) * double(batchSteps)) / (gpuSec * 1e9);
                            double prev = this->gpuComputeGcellsSec.load(std::memory_order_relaxed);
                            this->gpuComputeGcellsSec.store(prev > 0.0 ? (0.7 * prev + 0.3 * gcs) : gcs);
                            this->lastComputeMs.store(gpuSec * 1000.0);
                        }
                        this->generation.fetch_add(batchSteps, std::memory_order_relaxed);
                        if (didSnap) this->snapshotReady.store(true, std::memory_order_release);
                        dispatch_semaphore_signal(inflight);
                    }];

                    [cmd commit];

                    auto now = std::chrono::steady_clock::now();
                    double dt = std::chrono::duration<double>(now - wallStart).count();
                    if (dt >= 0.25) {
                        double wgcs = (double(cells) * double(wallSteps)) / (dt * 1e9);
                        wallGcellsSec.store(wgcs);
                        wallStart = now;
                        wallSteps = 0;
                    }
                }
            }
        });
    }

    // Called by MTKView at 120 Hz ProMotion (NEVER blocks on GPU wait!)
    void draw_frame(MTKView* view) {
        auto now = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(now - lastFrameTime).count();
        lastFrameTime = now;
        dt = std::min(dt, 0.1);

        fpsFrameCount++;
        double fpsDt = std::chrono::duration<double>(now - fpsWindowStart).count();
        if (fpsDt >= 0.35) {
            currentFps.store(double(fpsFrameCount) / fpsDt);
            fpsFrameCount = 0;
            fpsWindowStart = now;
        }

        // Non-blocking frame throttle (max 2 frames in flight)
        if (dispatch_semaphore_wait(frameSem, DISPATCH_TIME_NOW) != 0) {
            return;
        }

        id<CAMetalDrawable> drawable = view.currentDrawable;
        MTLRenderPassDescriptor* rpd = view.currentRenderPassDescriptor;
        if (!drawable || !rpd) {
            dispatch_semaphore_signal(frameSem);
            return;
        }

        const bool isTurbo = turboMode.load(std::memory_order_relaxed) && playing.load(std::memory_order_relaxed);

        if (isTurbo) {
            // TURBO PATH: request non-blocking snapshot & render dispBuf independently — ZERO compute choke!
            wantSnapshot.store(true, std::memory_order_release);

            id<MTLBuffer> renderBuf = nil;
            RenderUniforms u{};
            uint32_t kStates = 2;
            {
                std::lock_guard<std::mutex> lk(stateMutex);
                renderBuf = dispBuf;
                u.grid_w = gridW;
                u.grid_h = gridH;
                u.stride_u32 = strideU32;
                u.num_states = rule.num_states;
                kStates = rule.num_states;
            }
            if (!renderBuf) {
                dispatch_semaphore_signal(frameSem);
                return;
            }
            CGSize sz = view.drawableSize;
            u.view_w = float(sz.width);
            u.view_h = float(sz.height);
            u.cam_x = camX;
            u.cam_y = camY;
            u.zoom = zoom * float(view.window.backingScaleFactor > 0 ? view.window.backingScaleFactor : 2.0);
            u.palette = palette;
            u.show_grid = showGrid ? 1u : 0u;

            id<MTLCommandBuffer> cmd = [renderQueue commandBuffer];
            id<MTLRenderCommandEncoder> renc = [cmd renderCommandEncoderWithDescriptor:rpd];
            [renc setRenderPipelineState:(kStates == 2 ? rpsoBinary : rpsoMulti)];
            [renc setVertexBytes:&u length:sizeof(u) atIndex:0];
            [renc setFragmentBuffer:renderBuf offset:0 atIndex:0];
            [renc setFragmentBytes:&u length:sizeof(u) atIndex:1];
            [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [renc endEncoding];

            [cmd presentDrawable:drawable];
            [cmd addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                double rMs = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                if (rMs >= 0.0 && rMs < 100.0) this->lastRenderMs.store(rMs);
                dispatch_semaphore_signal(this->frameSem);
            }];
            [cmd commit];
            return;
        }

        // NORMAL SYNCED 120 Hz PATH: compute + render inside ONE single zero-blit command buffer!
        uint64_t stepsToRun = 0;
        uint64_t pendingSingle = singleStepPending.exchange(0);
        if (pendingSingle > 0) {
            stepsToRun = pendingSingle;
        } else if (playing.load(std::memory_order_relaxed)) {
            double slowRate = slowGenPerSec.load(std::memory_order_relaxed);
            if (slowRate > 0.0) {
                slowAccum += dt * slowRate;
                if (slowAccum >= 1.0) {
                    stepsToRun = uint64_t(std::floor(slowAccum));
                    slowAccum -= double(stepsToRun);
                    stepsToRun = std::min<uint64_t>(stepsToRun, 4);
                }
            } else {
                stepsToRun = uint64_t(std::max(1, stepsPerFrame.load(std::memory_order_relaxed)));
            }
        }

        std::unique_lock<std::mutex> lk(stateMutex, std::try_to_lock);
        if (!lk.owns_lock() || !simA || !simB) {
            dispatch_semaphore_signal(frameSem);
            return;
        }

        id<MTLCommandBuffer> cmd = [renderQueue commandBuffer];
        flush_edits_encoded(cmd, simA, dispBuf);

        std::string kname;
        if (stepsToRun > 0) {
            bool swapped = false;
            if (rule.num_states == 2) {
                auto info = ca::metal_encode_live_binary_steps(
                    (__bridge void*)cmd, (__bridge void*)simA, (__bridge void*)simB,
                    rule, gridW, gridH, strideU32, stepsToRun, boundary, false);
                swapped = info.swapped;
                kname = info.kernel_name;
            } else {
                swapped = ca::multistate_encode_live_metal_steps(
                    (__bridge void*)cmd, (__bridge void*)simA, (__bridge void*)simB,
                    (__bridge void*)msLutBuf, rule, gridW, gridH, strideU32, stepsToRun, boundary, &kname);
            }
            if (swapped) std::swap(simA, simB);
            if (!kname.empty()) {
                std::lock_guard<std::mutex> ik(infoMutex);
                activeKernelName = kname;
            }
        }

        RenderUniforms u{};
        u.grid_w = gridW;
        u.grid_h = gridH;
        u.stride_u32 = strideU32;
        u.num_states = rule.num_states;
        CGSize sz = view.drawableSize;
        u.view_w = float(sz.width);
        u.view_h = float(sz.height);
        u.cam_x = camX;
        u.cam_y = camY;
        float scale = float(view.window.backingScaleFactor > 0 ? view.window.backingScaleFactor : 2.0);
        u.zoom = zoom * scale;
        u.palette = palette;
        u.show_grid = showGrid ? 1u : 0u;

        id<MTLRenderCommandEncoder> renc = [cmd renderCommandEncoderWithDescriptor:rpd];
        [renc setRenderPipelineState:(rule.num_states == 2 ? rpsoBinary : rpsoMulti)];
        [renc setVertexBytes:&u length:sizeof(u) atIndex:0];
        [renc setFragmentBuffer:simA offset:0 atIndex:0];
        [renc setFragmentBytes:&u length:sizeof(u) atIndex:1];
        [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [renc endEncoding];

        [cmd presentDrawable:drawable];

        uint64_t cells = uint64_t(gridW) * uint64_t(gridH);
        [cmd addCompletedHandler:^(id<MTLCommandBuffer> cb) {
            double totalGpuSec = cb.GPUEndTime - cb.GPUStartTime;
            if (stepsToRun > 0 && totalGpuSec > 1e-6) {
                double gcs = (double(cells) * double(stepsToRun)) / (totalGpuSec * 1e9);
                double prev = this->gpuComputeGcellsSec.load(std::memory_order_relaxed);
                this->gpuComputeGcellsSec.store(prev > 0.0 ? (0.75 * prev + 0.25 * gcs) : gcs);
                this->lastComputeMs.store(totalGpuSec * 1000.0);
                this->generation.fetch_add(stepsToRun, std::memory_order_relaxed);
            } else if (totalGpuSec >= 0.0 && totalGpuSec < 0.1) {
                this->lastRenderMs.store(totalGpuSec * 1000.0);
            }
            dispatch_semaphore_signal(this->frameSem);
        }];
        [cmd commit];
    }

    // Headless UI overhead verification benchmark (--benchmark-ui)
    int run_headless_ui_benchmark() {
        std::printf("=== SFCA Native Metal UI Zero-Choke Verification ===\n");
        auto bench_rule = [&](const char* label, const char* spec, uint32_t W, uint32_t H, uint64_t batchSteps) {
            set_rule_spec(spec, false);
            rebuild_grid(W, H, false, false);

            // Create offscreen 2560x1600 Retina render target (same pixel load as MacBook Pro display!)
            MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                          width:2560
                                                                                         height:1600
                                                                                      mipmapped:NO];
            td.usage = MTLTextureUsageRenderTarget;
            td.storageMode = MTLStorageModePrivate;
            id<MTLTexture> rt = [device newTextureWithDescriptor:td];

            MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture = rt;
            rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

            RenderUniforms u{};
            u.grid_w = W; u.grid_h = H; u.stride_u32 = strideU32; u.num_states = rule.num_states;
            u.view_w = 2560.0f; u.view_h = 1600.0f;
            u.cam_x = float(W) * 0.5f; u.cam_y = float(H) * 0.5f;
            u.zoom = 1600.0f / float(H); // Full-grid zoomed-out worst-case popcount super-sampling!
            u.palette = 0; u.show_grid = 1;

            // 1. Measure standalone 2560x1600 Retina fragment render pass time
            const int rIters = 40;
            // Warmup
            for (int i = 0; i < 5; ++i) {
                id<MTLCommandBuffer> cb = [renderQueue commandBuffer];
                id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:rpd];
                [renc setRenderPipelineState:(rule.num_states == 2 ? rpsoBinary : rpsoMulti)];
                [renc setVertexBytes:&u length:sizeof(u) atIndex:0];
                [renc setFragmentBuffer:simA offset:0 atIndex:0];
                [renc setFragmentBytes:&u length:sizeof(u) atIndex:1];
                [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [renc endEncoding];
                [cb commit]; [cb waitUntilCompleted];
            }
            auto rt0 = std::chrono::steady_clock::now();
            for (int i = 0; i < rIters; ++i) {
                id<MTLCommandBuffer> cb = [renderQueue commandBuffer];
                id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:rpd];
                [renc setRenderPipelineState:(rule.num_states == 2 ? rpsoBinary : rpsoMulti)];
                [renc setVertexBytes:&u length:sizeof(u) atIndex:0];
                [renc setFragmentBuffer:simA offset:0 atIndex:0];
                [renc setFragmentBytes:&u length:sizeof(u) atIndex:1];
                [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [renc endEncoding];
                [cb commit]; [cb waitUntilCompleted];
            }
            double renderMs = std::chrono::duration<double>(std::chrono::steady_clock::now() - rt0).count() * 1000.0 / rIters;

            // 2. Measure Pure Compute-Only GPU-Resident throughput
            const int cBatches = 4;
            for (int w = 0; w < 2; ++w) {
                id<MTLCommandBuffer> cb = [computeQueue commandBuffer];
                bool sw = (rule.num_states == 2)
                    ? ca::metal_encode_live_binary_steps((__bridge void*)cb, (__bridge void*)simA, (__bridge void*)simB, rule, W, H, strideU32, batchSteps, boundary).swapped
                    : ca::multistate_encode_live_metal_steps((__bridge void*)cb, (__bridge void*)simA, (__bridge void*)simB, (__bridge void*)msLutBuf, rule, W, H, strideU32, batchSteps, boundary);
                if (sw) std::swap(simA, simB);
                [cb commit]; [cb waitUntilCompleted];
            }
            auto ct0 = std::chrono::steady_clock::now();
            for (int i = 0; i < cBatches; ++i) {
                id<MTLCommandBuffer> cb = [computeQueue commandBuffer];
                bool sw = (rule.num_states == 2)
                    ? ca::metal_encode_live_binary_steps((__bridge void*)cb, (__bridge void*)simA, (__bridge void*)simB, rule, W, H, strideU32, batchSteps, boundary).swapped
                    : ca::multistate_encode_live_metal_steps((__bridge void*)cb, (__bridge void*)simA, (__bridge void*)simB, (__bridge void*)msLutBuf, rule, W, H, strideU32, batchSteps, boundary);
                if (sw) std::swap(simA, simB);
                [cb commit];
                if (i == cBatches - 1) [cb waitUntilCompleted];
            }
            double cSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ct0).count();
            double pureGcs = double(W) * double(H) * double(batchSteps * cBatches) / (cSec * 1e9);

            // 3. Measure Combined Compute + Live 2560x1600 Retina Render per batch (zero-blit fused!)
            auto bt0 = std::chrono::steady_clock::now();
            for (int i = 0; i < cBatches; ++i) {
                id<MTLCommandBuffer> cb = [computeQueue commandBuffer];
                bool sw = (rule.num_states == 2)
                    ? ca::metal_encode_live_binary_steps((__bridge void*)cb, (__bridge void*)simA, (__bridge void*)simB, rule, W, H, strideU32, batchSteps, boundary).swapped
                    : ca::multistate_encode_live_metal_steps((__bridge void*)cb, (__bridge void*)simA, (__bridge void*)simB, (__bridge void*)msLutBuf, rule, W, H, strideU32, batchSteps, boundary);
                if (sw) std::swap(simA, simB);
                id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:rpd];
                [renc setRenderPipelineState:(rule.num_states == 2 ? rpsoBinary : rpsoMulti)];
                [renc setVertexBytes:&u length:sizeof(u) atIndex:0];
                [renc setFragmentBuffer:simA offset:0 atIndex:0];
                [renc setFragmentBytes:&u length:sizeof(u) atIndex:1];
                [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [renc endEncoding];
                [cb commit];
                if (i == cBatches - 1) [cb waitUntilCompleted];
            }
            double bSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - bt0).count();
            double liveGcs = double(W) * double(H) * double(batchSteps * cBatches) / (bSec * 1e9);
            double retainedPct = (pureGcs > 0.0) ? (liveGcs / pureGcs * 100.0) : 0.0;

            std::printf("%-22s %5ux%-5u | Render(2560x1600): %5.2f ms | Pure: %7.1f Gc/s | Live+UI: %7.1f Gc/s (%.1f%% retained)\n",
                        label, W, H, renderMs, pureGcs, liveGcs, retainedPct);
        };

        bench_rule("GoL (224)",       "224",                  8192,  8192,  256);
        bench_rule("GoL (224) 16K",   "224",                 16384, 16384,  128);
        bench_rule("vn-ot:942",       "vn-ot:942",            8192,  8192,  256);
        bench_rule("MultiState k=3",  "{1599,{3,1},{1,1}}",   4096,  4096,   32);
        return 0;
    }
};

// ============================================================================
// Interactive MTKView Subclass (Pan, Cursor-Centered Zoom, Pinch, Draw, Stamp)
// ============================================================================
@interface CACanvasView : MTKView
@property (nonatomic, assign) LiveGPUController* ctrl;
@property (nonatomic, assign) NSPoint lastDragPt;
@property (nonatomic, assign) BOOL isPanning;
@property (nonatomic, assign) BOOL isPainting;
@end

@implementation CACanvasView

- (BOOL)acceptsFirstResponder { return YES; }

- (NSPoint)screenToGrid:(NSPoint)pt {
    NSRect b = self.bounds;
    float cx = float(b.size.width) * 0.5f;
    float cy = float(b.size.height) * 0.5f;
    // AppKit pt.y is bottom-up; flip to top-down matching shader
    float px = float(pt.x);
    float py = float(b.size.height - pt.y);
    float gx = _ctrl->camX + (px - cx) / _ctrl->zoom;
    float gy = _ctrl->camY + (py - cy) / _ctrl->zoom;
    return NSMakePoint(gx, gy);
}

- (void)paintAtPoint:(NSPoint)pt erase:(BOOL)erase {
    NSPoint gp = [self screenToGrid:pt];
    int32_t gx = int32_t(std::floor(gp.x));
    int32_t gy = int32_t(std::floor(gp.y));
    int32_t r = std::max(0, _ctrl->brushRadius);
    uint32_t val = erase ? 0u : 1u;
    std::vector<EditCell> edits;
    for (int32_t dy = -r; dy <= r; ++dy) {
        for (int32_t dx = -r; dx <= r; ++dx) {
            if (dx * dx + dy * dy <= r * r + 1) {
                int32_t x = gx + dx, y = gy + dy;
                if (x >= 0 && y >= 0 && x < int32_t(_ctrl->gridW) && y < int32_t(_ctrl->gridH)) {
                    edits.push_back({uint32_t(x), uint32_t(y), val, 0u});
                }
            }
        }
    }
    _ctrl->queue_edits(edits);
}

- (void)stampAtPoint:(NSPoint)pt {
    NSPoint gp = [self screenToGrid:pt];
    int32_t gx = int32_t(std::floor(gp.x));
    int32_t gy = int32_t(std::floor(gp.y));
    int idx = std::clamp(_ctrl->stampIndex, 0, int(sizeof(kPatterns)/sizeof(kPatterns[0]) - 1));
    auto cells = parse_rle_cells(kPatterns[idx].rle);
    std::vector<EditCell> edits;
    edits.reserve(cells.size());
    for (auto& c : cells) {
        int32_t x = gx + c.first, y = gy + c.second;
        if (x >= 0 && y >= 0 && x < int32_t(_ctrl->gridW) && y < int32_t(_ctrl->gridH)) {
            edits.push_back({uint32_t(x), uint32_t(y), 1u, 0u});
        }
    }
    _ctrl->queue_edits(edits);
}

- (void)mouseDown:(NSEvent*)event {
    [self.window makeFirstResponder:self];
    NSPoint pt = [self convertPoint:event.locationInWindow fromView:nil];
    _lastDragPt = pt;
    BOOL altHeld = (event.modifierFlags & NSEventModifierFlagOption) != 0;
    if (_ctrl->toolMode == 0 || altHeld) {
        _isPanning = YES;
        _isPainting = NO;
    } else if (_ctrl->toolMode == 1) {
        _isPanning = NO;
        _isPainting = YES;
        [self paintAtPoint:pt erase:NO];
    } else if (_ctrl->toolMode == 2) {
        _isPanning = NO;
        _isPainting = YES;
        [self paintAtPoint:pt erase:YES];
    } else if (_ctrl->toolMode == 3) {
        _isPanning = NO;
        _isPainting = NO;
        [self stampAtPoint:pt];
    }
}

- (void)mouseDragged:(NSEvent*)event {
    NSPoint pt = [self convertPoint:event.locationInWindow fromView:nil];
    if (_isPanning) {
        float dx = float(pt.x - _lastDragPt.x);
        float dy = float(pt.y - _lastDragPt.y);
        _ctrl->camX -= dx / _ctrl->zoom;
        _ctrl->camY += dy / _ctrl->zoom;
    } else if (_isPainting) {
        [self paintAtPoint:pt erase:(_ctrl->toolMode == 2)];
    }
    _lastDragPt = pt;
}

- (void)mouseUp:(NSEvent*)event {
    _isPanning = NO;
    _isPainting = NO;
}

- (void)rightMouseDown:(NSEvent*)event {
    _lastDragPt = [self convertPoint:event.locationInWindow fromView:nil];
    _isPanning = YES;
}

- (void)rightMouseDragged:(NSEvent*)event {
    NSPoint pt = [self convertPoint:event.locationInWindow fromView:nil];
    float dx = float(pt.x - _lastDragPt.x);
    float dy = float(pt.y - _lastDragPt.y);
    _ctrl->camX -= dx / _ctrl->zoom;
    _ctrl->camY += dy / _ctrl->zoom;
    _lastDragPt = pt;
}

- (void)rightMouseUp:(NSEvent*)event {
    _isPanning = NO;
}

- (void)zoomByFactor:(float)factor aroundViewPoint:(NSPoint)pt {
    NSPoint before = [self screenToGrid:pt];
    _ctrl->zoom = std::clamp(_ctrl->zoom * factor, 0.015f, 96.0f);
    NSRect b = self.bounds;
    float cx = float(b.size.width) * 0.5f;
    float cy = float(b.size.height) * 0.5f;
    float px = float(pt.x);
    float py = float(b.size.height - pt.y);
    _ctrl->camX = float(before.x) - (px - cx) / _ctrl->zoom;
    _ctrl->camY = float(before.y) - (py - cy) / _ctrl->zoom;
}

- (void)scrollWheel:(NSEvent*)event {
    NSPoint pt = [self convertPoint:event.locationInWindow fromView:nil];
    double dy = event.scrollingDeltaY;
    if (std::abs(dy) < 0.001) return;
    float sensitivity = event.hasPreciseScrollingDeltas ? 0.012f : 0.12f;
    float factor = std::exp(float(dy) * sensitivity);
    [self zoomByFactor:factor aroundViewPoint:pt];
}

- (void)magnifyWithEvent:(NSEvent*)event {
    NSPoint pt = [self convertPoint:event.locationInWindow fromView:nil];
    float factor = std::max(0.2f, 1.0f + float(event.magnification));
    [self zoomByFactor:factor aroundViewPoint:pt];
}

@end

// ============================================================================
// AppKit Application Delegate & Studio Control Panel
// ============================================================================
@interface SFCAAppDelegate : NSObject <NSApplicationDelegate, MTKViewDelegate, NSWindowDelegate>
@property (nonatomic, strong) NSWindow* window;
@property (nonatomic, strong) CACanvasView* canvasView;
@property (nonatomic, strong) NSVisualEffectView* sidebar;
@property (nonatomic, assign) BOOL sidebarVisible;

@property (nonatomic, strong) NSTextField* lblThroughput;
@property (nonatomic, strong) NSTextField* lblGenFps;
@property (nonatomic, strong) NSTextField* lblKernel;
@property (nonatomic, strong) NSTextField* lblRuleError;

@property (nonatomic, strong) NSPopUpButton* popPresets;
@property (nonatomic, strong) NSTextField* txtRule;
@property (nonatomic, strong) NSPopUpButton* popStarts;
@property (nonatomic, strong) NSTextField* lblStartDesc;
@property (nonatomic, strong) NSButton* btnPlay;
@property (nonatomic, strong) NSButton* btnTurbo;
@property (nonatomic, strong) NSSlider* sldSpeed;
@property (nonatomic, strong) NSTextField* lblSpeed;
@property (nonatomic, strong) NSPopUpButton* popSize;
@property (nonatomic, strong) NSSegmentedControl* segBoundary;
@property (nonatomic, strong) NSSlider* sldDensity;
@property (nonatomic, strong) NSSegmentedControl* segTool;
@property (nonatomic, strong) NSPopUpButton* popStamp;
@property (nonatomic, strong) NSPopUpButton* popPalette;
@property (nonatomic, strong) NSButton* btnGrid;

@property (nonatomic, strong) NSTimer* hudTimer;
@property (nonatomic, assign) LiveGPUController* ctrl;
@end

static NSTextField* makeLabel(NSString* text, CGFloat size, NSFontWeight weight, NSColor* color) {
    NSTextField* tf = [NSTextField labelWithString:text];
    tf.font = [NSFont systemFontOfSize:size weight:weight];
    tf.textColor = color;
    tf.lineBreakMode = NSLineBreakByTruncatingTail;
    return tf;
}

static NSTextField* makeMonoLabel(NSString* text, CGFloat size, NSFontWeight weight, NSColor* color) {
    NSTextField* tf = [NSTextField labelWithString:text];
    tf.font = [NSFont monospacedDigitSystemFontOfSize:size weight:weight];
    tf.textColor = color;
    tf.lineBreakMode = NSLineBreakByTruncatingTail;
    return tf;
}

@implementation SFCAAppDelegate

- (void)setupMainMenu {
    NSMenu* mainMenu = [[NSMenu alloc] init];

    // App Menu (SFCA)
    NSMenuItem* appItem = [[NSMenuItem alloc] init];
    NSMenu* appMenu = [[NSMenu alloc] initWithTitle:@"SFCA"];
    [appMenu addItemWithTitle:@"About SFCA" action:@selector(orderFrontStandardAboutPanel:) keyEquivalent:@""];
    [appMenu addItem:[NSMenuItem separatorItem]];
    [appMenu addItemWithTitle:@"Hide SFCA" action:@selector(hide:) keyEquivalent:@"h"];
    NSMenuItem* hideOthers = [appMenu addItemWithTitle:@"Hide Others" action:@selector(hideOtherApplications:) keyEquivalent:@"h"];
    hideOthers.keyEquivalentModifierMask = NSEventModifierFlagCommand | NSEventModifierFlagOption;
    [appMenu addItemWithTitle:@"Show All" action:@selector(unhideAllApplications:) keyEquivalent:@""];
    [appMenu addItem:[NSMenuItem separatorItem]];
    [appMenu addItemWithTitle:@"Quit SFCA" action:@selector(terminate:) keyEquivalent:@"q"];
    appItem.submenu = appMenu;
    [mainMenu addItem:appItem];

    // Edit Menu (enables Cmd+C/V/X/A in the Wolfram Rule text field!)
    NSMenuItem* editItem = [[NSMenuItem alloc] init];
    NSMenu* editMenu = [[NSMenu alloc] initWithTitle:@"Edit"];
    [editMenu addItemWithTitle:@"Undo" action:@selector(undo:) keyEquivalent:@"z"];
    [editMenu addItemWithTitle:@"Redo" action:@selector(redo:) keyEquivalent:@"Z"];
    [editMenu addItem:[NSMenuItem separatorItem]];
    [editMenu addItemWithTitle:@"Cut" action:@selector(cut:) keyEquivalent:@"x"];
    [editMenu addItemWithTitle:@"Copy" action:@selector(copy:) keyEquivalent:@"c"];
    [editMenu addItemWithTitle:@"Paste" action:@selector(paste:) keyEquivalent:@"v"];
    [editMenu addItemWithTitle:@"Select All" action:@selector(selectAll:) keyEquivalent:@"a"];
    editItem.submenu = editMenu;
    [mainMenu addItem:editItem];

    // View Menu
    NSMenuItem* viewItem = [[NSMenuItem alloc] init];
    NSMenu* viewMenu = [[NSMenu alloc] initWithTitle:@"View"];
    [viewMenu addItemWithTitle:@"Toggle Sidebar" action:@selector(toggleSidebar) keyEquivalent:@"\\"];
    [viewMenu addItemWithTitle:@"Fit Grid to Window" action:@selector(onFitView:) keyEquivalent:@"0"];
    [viewMenu addItem:[NSMenuItem separatorItem]];
    [viewMenu addItemWithTitle:@"Enter Full Screen" action:@selector(toggleFullScreen:) keyEquivalent:@"f"];
    viewItem.submenu = viewMenu;
    [mainMenu addItem:viewItem];

    // Window Menu
    NSMenuItem* winItem = [[NSMenuItem alloc] init];
    NSMenu* winMenu = [[NSMenu alloc] initWithTitle:@"Window"];
    [winMenu addItemWithTitle:@"Minimize" action:@selector(performMiniaturize:) keyEquivalent:@"m"];
    [winMenu addItemWithTitle:@"Zoom" action:@selector(performZoom:) keyEquivalent:@""];
    [winMenu addItemWithTitle:@"Close Window" action:@selector(performClose:) keyEquivalent:@"w"];
    winItem.submenu = winMenu;
    [mainMenu addItem:winItem];

    [NSApp setMainMenu:mainMenu];
    [NSApp setWindowsMenu:winMenu];
}

- (void)applicationDidFinishLaunching:(NSNotification*)notification {
    [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
    [NSApp setAppearance:[NSAppearance appearanceNamed:NSAppearanceNameDarkAqua]];
    [self setupMainMenu];

    NSRect frame = NSMakeRect(0, 0, 1480, 920);
    NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                              NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
    self.window = [[NSWindow alloc] initWithContentRect:frame styleMask:style backing:NSBackingStoreBuffered defer:NO];
    self.window.title = @"SFCA — Super-Fast 2D Wolfram Cellular Automaton Engine (Apple M5 Pro Metal)";
    self.window.minSize = NSMakeSize(900, 620);
    self.window.delegate = self;
    [self.window center];

    NSView* root = self.window.contentView;
    root.wantsLayer = YES;
    self.sidebarVisible = YES;

    const CGFloat sideW = 292.0;

    // Metal Canvas View (occupies full right area, 120 Hz ProMotion)
    self.canvasView = [[CACanvasView alloc] initWithFrame:NSMakeRect(sideW, 0, frame.size.width - sideW, frame.size.height)
                                                   device:self.ctrl->device];
    self.canvasView.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    self.canvasView.colorPixelFormat = MTLPixelFormatBGRA8Unorm;
    self.canvasView.preferredFramesPerSecond = 120;
    self.canvasView.enableSetNeedsDisplay = NO;
    self.canvasView.paused = NO;
    self.canvasView.delegate = self;
    self.canvasView.ctrl = self.ctrl;
    [root addSubview:self.canvasView];

    // Sleek Dark Translucent Inspector Sidebar
    self.sidebar = [[NSVisualEffectView alloc] initWithFrame:NSMakeRect(0, 0, sideW, frame.size.height)];
    self.sidebar.autoresizingMask = NSViewHeightSizable;
    self.sidebar.material = NSVisualEffectMaterialSidebar;
    self.sidebar.blendingMode = NSVisualEffectBlendingModeBehindWindow;
    self.sidebar.state = NSVisualEffectStateActive;
    [root addSubview:self.sidebar];

    // Layout sidebar controls top-down inside a flipped container
    CGFloat y = frame.size.height - 20.0;
    CGFloat x = 14.0;
    CGFloat w = sideW - 28.0;

    auto addView = [&](NSView* v, CGFloat h, CGFloat gap = 6.0) {
        y -= h;
        v.frame = NSMakeRect(x, y, w, h);
        v.autoresizingMask = NSViewMinYMargin;
        [self.sidebar addSubview:v];
        y -= gap;
    };

    // Header
    addView(makeLabel(@"SFCA LIVE ENGINE", 13, NSFontWeightBold, [NSColor colorWithRed:0.30 green:0.88 blue:0.98 alpha:1.0]), 18, 2);
    addView(makeLabel(@"Zero-Copy Metal GPU • Arbitrary Wolfram 2D", 10.5, NSFontWeightRegular, [NSColor secondaryLabelColor]), 14, 10);

    // Telemetry Card
    NSBox* hudBox = [[NSBox alloc] initWithFrame:NSMakeRect(x, y - 92, w, 92)];
    hudBox.boxType = NSBoxCustom;
    hudBox.cornerRadius = 8.0;
    hudBox.fillColor = [NSColor colorWithWhite:0.06 alpha:0.65];
    hudBox.borderColor = [NSColor colorWithRed:0.20 green:0.65 blue:0.80 alpha:0.35];
    hudBox.borderWidth = 1.0;
    hudBox.titlePosition = NSNoTitle;
    hudBox.autoresizingMask = NSViewMinYMargin;
    [self.sidebar addSubview:hudBox];

    self.lblThroughput = makeMonoLabel(@"0.00 Gcells/s", 20, NSFontWeightBold, [NSColor colorWithRed:0.26 green:0.95 blue:0.85 alpha:1.0]);
    self.lblThroughput.frame = NSMakeRect(10, 56, w - 20, 26);
    [hudBox.contentView addSubview:self.lblThroughput];

    self.lblGenFps = makeMonoLabel(@"Gen 0  •  120 FPS", 11.5, NSFontWeightMedium, [NSColor labelColor]);
    self.lblGenFps.frame = NSMakeRect(10, 34, w - 20, 18);
    [hudBox.contentView addSubview:self.lblGenFps];

    self.lblKernel = makeMonoLabel(@"TgWaveM4(K=16,ops=5)  •  4096²", 10.5, NSFontWeightRegular, [NSColor secondaryLabelColor]);
    self.lblKernel.frame = NSMakeRect(10, 12, w - 20, 16);
    [hudBox.contentView addSubview:self.lblKernel];
    y -= (92 + 12);

    // Wolfram Rule Section
    addView(makeLabel(@"WOLFRAM RULE", 10.5, NSFontWeightSemibold, [NSColor secondaryLabelColor]), 14, 4);

    self.popPresets = [[NSPopUpButton alloc] initWithFrame:NSZeroRect pullsDown:NO];
    for (const auto& p : kRulePresets) {
        [self.popPresets addItemWithTitle:[NSString stringWithUTF8String:p.title]];
    }
    self.popPresets.target = self;
    self.popPresets.action = @selector(onPresetChanged:);
    addView(self.popPresets, 24, 6);

    // Rule text box + Apply + Random 512-bit
    self.txtRule = [[NSTextField alloc] initWithFrame:NSZeroRect];
    self.txtRule.stringValue = [NSString stringWithUTF8String:self.ctrl->rule.spec.c_str()];
    self.txtRule.font = [NSFont monospacedSystemFontOfSize:11 weight:NSFontWeightRegular];
    self.txtRule.placeholderString = @"e.g. 224, B36/S23, vn-ot:942, moore:0x...";
    self.txtRule.target = self;
    self.txtRule.action = @selector(onApplyRule:);
    addView(self.txtRule, 24, 5);

    NSView* ruleBtns = [[NSView alloc] initWithFrame:NSZeroRect];
    NSButton* btnApply = [NSButton buttonWithTitle:@"Apply Rule" target:self action:@selector(onApplyRule:)];
    btnApply.bezelStyle = NSBezelStyleRounded;
    btnApply.frame = NSMakeRect(0, 0, (w - 6) * 0.48, 24);
    [ruleBtns addSubview:btnApply];

    NSButton* btnRand512 = [NSButton buttonWithTitle:@"Rand 512-bit" target:self action:@selector(onRandom512Rule:)];
    btnRand512.bezelStyle = NSBezelStyleRounded;
    btnRand512.frame = NSMakeRect((w - 6) * 0.48 + 6, 0, (w - 6) * 0.52, 24);
    [ruleBtns addSubview:btnRand512];
    addView(ruleBtns, 24, 4);

    self.lblRuleError = makeLabel(@"", 10, NSFontWeightMedium, [NSColor systemRedColor]);
    addView(self.lblRuleError, 14, 6);

    // Starting State Section
    addView(makeLabel(@"STARTING STATE", 10.5, NSFontWeightSemibold, [NSColor secondaryLabelColor]), 14, 4);

    self.popStarts = [[NSPopUpButton alloc] initWithFrame:NSZeroRect pullsDown:NO];
    self.popStarts.target = self;
    self.popStarts.action = @selector(onStartPointChanged:);
    addView(self.popStarts, 24, 2);

    self.lblStartDesc = makeLabel(@"", 9.5, NSFontWeightRegular, [NSColor tertiaryLabelColor]);
    addView(self.lblStartDesc, 14, 6);

    // Simulation Playback & Turbo
    addView(makeLabel(@"SIMULATION", 10.5, NSFontWeightSemibold, [NSColor secondaryLabelColor]), 14, 4);

    NSView* playRow = [[NSView alloc] initWithFrame:NSZeroRect];
    self.btnPlay = [NSButton buttonWithTitle:@"Pause" target:self action:@selector(onTogglePlay:)];
    self.btnPlay.bezelStyle = NSBezelStyleRounded;
    self.btnPlay.frame = NSMakeRect(0, 0, (w - 12) / 3, 25);
    [playRow addSubview:self.btnPlay];

    NSButton* btnStep = [NSButton buttonWithTitle:@"Step" target:self action:@selector(onSingleStep:)];
    btnStep.bezelStyle = NSBezelStyleRounded;
    btnStep.frame = NSMakeRect((w - 12) / 3 + 6, 0, (w - 12) / 3, 25);
    [playRow addSubview:btnStep];

    NSButton* btnReset = [NSButton buttonWithTitle:@"Reset (R)" target:self action:@selector(onResetRandom:)];
    btnReset.bezelStyle = NSBezelStyleRounded;
    btnReset.frame = NSMakeRect(2 * ((w - 12) / 3 + 6), 0, (w - 12) / 3, 25);
    [playRow addSubview:btnReset];
    addView(playRow, 25, 5);

    NSView* seedRow = [[NSView alloc] initWithFrame:NSZeroRect];
    NSButton* btnSeed = [NSButton buttonWithTitle:@"1×1 Seed" target:self action:@selector(onCenterSeed:)];
    btnSeed.bezelStyle = NSBezelStyleRounded;
    btnSeed.frame = NSMakeRect(0, 0, (w - 6) * 0.50, 23);
    [seedRow addSubview:btnSeed];

    NSButton* btnClear = [NSButton buttonWithTitle:@"Clear" target:self action:@selector(onClearGrid:)];
    btnClear.bezelStyle = NSBezelStyleRounded;
    btnClear.frame = NSMakeRect((w - 6) * 0.50 + 6, 0, (w - 6) * 0.50, 23);
    [seedRow addSubview:btnClear];
    addView(seedRow, 23, 7);

    // Turbo Max-Speed Toggle
    self.btnTurbo = [NSButton checkboxWithTitle:@"Turbo Max-Speed (Uncapped Async GPU)" target:self action:@selector(onToggleTurbo:)];
    self.btnTurbo.font = [NSFont systemFontOfSize:11.5 weight:NSFontWeightSemibold];
    self.btnTurbo.state = self.ctrl->turboMode.load() ? NSControlStateValueOn : NSControlStateValueOff;
    addView(self.btnTurbo, 20, 8);

    // Speed Slider (0..13 discrete stops: 2g/s, 5g/s, 15g/s, 30g/s, 1/f, 2/f, 4/f, 8/f, 16/f, 32/f, 64/f, 128/f, 256/f, 512/f)
    self.lblSpeed = makeMonoLabel(self.ctrl->turboMode.load() ? @"Speed: TURBO (Uncapped GPU!)" : @"Speed: 4 steps / frame",
                                  11, NSFontWeightMedium, [NSColor labelColor]);
    addView(self.lblSpeed, 15, 2);

    self.sldSpeed = [NSSlider sliderWithValue:6 minValue:0 maxValue:13 target:self action:@selector(onSpeedChanged:)];
    self.sldSpeed.numberOfTickMarks = 14;
    self.sldSpeed.allowsTickMarkValuesOnly = YES;
    addView(self.sldSpeed, 22, 10);

    // Grid Size & Boundary
    addView(makeLabel(@"GRID & BOUNDARY", 10.5, NSFontWeightSemibold, [NSColor secondaryLabelColor]), 14, 4);

    self.popSize = [[NSPopUpButton alloc] initWithFrame:NSZeroRect pullsDown:NO];
    [self.popSize addItemsWithTitles:@[@"512 × 512 (262K cells)",
                                       @"1024 × 1024 (1M cells)",
                                       @"2048 × 2048 (4M cells)",
                                       @"4096 × 4096 (16.7M cells)",
                                       @"8192 × 8192 (67.1M cells)",
                                       @"16384 × 16384 (268.4M cells)"]];
    [self.popSize selectItemAtIndex:3]; // default 4096x4096
    self.popSize.target = self;
    self.popSize.action = @selector(onSizeChanged:);
    addView(self.popSize, 24, 6);

    self.segBoundary = [NSSegmentedControl segmentedControlWithLabels:@[@"Toroidal (Wrap)", @"Zero Border"]
                                                         trackingMode:NSSegmentSwitchTrackingSelectOne
                                                               target:self
                                                               action:@selector(onBoundaryChanged:)];
    self.segBoundary.selectedSegment = 0;
    addView(self.segBoundary, 24, 6);

    addView(makeLabel(@"Initial Random Density", 10.5, NSFontWeightRegular, [NSColor secondaryLabelColor]), 14, 2);
    self.sldDensity = [NSSlider sliderWithValue:0.35 minValue:0.01 maxValue:0.90 target:self action:@selector(onDensityChanged:)];
    addView(self.sldDensity, 20, 10);

    // Canvas Tools & Palette
    addView(makeLabel(@"INTERACTIVE CANVAS", 10.5, NSFontWeightSemibold, [NSColor secondaryLabelColor]), 14, 4);

    self.segTool = [NSSegmentedControl segmentedControlWithLabels:@[@"Pan", @"Draw", @"Erase", @"Stamp"]
                                                     trackingMode:NSSegmentSwitchTrackingSelectOne
                                                           target:self
                                                           action:@selector(onToolChanged:)];
    self.segTool.selectedSegment = 0;
    addView(self.segTool, 24, 6);

    self.popStamp = [[NSPopUpButton alloc] initWithFrame:NSZeroRect pullsDown:NO];
    for (const auto& pat : kPatterns) {
        [self.popStamp addItemWithTitle:[NSString stringWithUTF8String:pat.name]];
    }
    self.popStamp.target = self;
    self.popStamp.action = @selector(onStampChanged:);
    addView(self.popStamp, 24, 6);

    self.popPalette = [[NSPopUpButton alloc] initWithFrame:NSZeroRect pullsDown:NO];
    [self.popPalette addItemsWithTitles:@[@"Palette: Obsidian Cyan",
                                          @"Palette: Thermal Magma",
                                          @"Palette: Matrix Emerald",
                                          @"Palette: NKS Paper Ink",
                                          @"Palette: Spectrum"]];
    self.popPalette.target = self;
    self.popPalette.action = @selector(onPaletteChanged:);
    addView(self.popPalette, 24, 6);

    NSView* viewRow = [[NSView alloc] initWithFrame:NSZeroRect];
    self.btnGrid = [NSButton checkboxWithTitle:@"Cell Grid" target:self action:@selector(onGridToggle:)];
    self.btnGrid.state = NSControlStateValueOn;
    self.btnGrid.frame = NSMakeRect(0, 2, 110, 20);
    [viewRow addSubview:self.btnGrid];

    NSButton* btnFit = [NSButton buttonWithTitle:@"Fit View (F)" target:self action:@selector(onFitView:)];
    btnFit.bezelStyle = NSBezelStyleRounded;
    btnFit.frame = NSMakeRect(w - 115, 0, 115, 24);
    [viewRow addSubview:btnFit];
    addView(viewRow, 24, 10);

    addView(makeLabel(@"Keys: Space=Play  S=Step  T=Turbo  R=Reset\nF=Fit  1=Seed  Tab=Sidebar  Scroll=Zoom", 10, NSFontWeightRegular, [NSColor tertiaryLabelColor]), 28, 4);

    // Sync initial grid size dropdown to ctrl->gridW
    int sizeIdx = 3;
    if (self.ctrl->gridW == 512) sizeIdx = 0;
    else if (self.ctrl->gridW == 1024) sizeIdx = 1;
    else if (self.ctrl->gridW == 2048) sizeIdx = 2;
    else if (self.ctrl->gridW == 4096) sizeIdx = 3;
    else if (self.ctrl->gridW == 8192) sizeIdx = 4;
    else if (self.ctrl->gridW == 16384) sizeIdx = 5;
    [self.popSize selectItemAtIndex:sizeIdx];
    [self syncStartingPointsUI:NO];

    self.ctrl->fit_view(float(self.canvasView.bounds.size.width), float(self.canvasView.bounds.size.height));

    // Global keyboard shortcut monitor (never intercept Cmd+... menu shortcuts!)
    [NSEvent addLocalMonitorForEventsMatchingMask:NSEventMaskKeyDown handler:^NSEvent*(NSEvent* ev) {
        if ((ev.modifierFlags & (NSEventModifierFlagCommand | NSEventModifierFlagControl)) != 0) {
            return ev;
        }
        if ([self.window.firstResponder isKindOfClass:[NSTextView class]]) {
            // Let user type freely in rule text box (Escape blurs it)
            if (ev.keyCode == 53) {
                [self.window makeFirstResponder:self.canvasView];
                return nil;
            }
            return ev;
        }
        NSString* ch = [ev.charactersIgnoringModifiers lowercaseString];
        if ([ch isEqualToString:@" "]) { [self onTogglePlay:nil]; return nil; }
        if ([ch isEqualToString:@"s"] || [ch isEqualToString:@"."]) { [self onSingleStep:nil]; return nil; }
        if ([ch isEqualToString:@"t"]) {
            self.btnTurbo.state = (self.btnTurbo.state == NSControlStateValueOn) ? NSControlStateValueOff : NSControlStateValueOn;
            [self onToggleTurbo:self.btnTurbo];
            return nil;
        }
        if ([ch isEqualToString:@"r"]) { [self onResetRandom:nil]; return nil; }
        if ([ch isEqualToString:@"c"]) { [self onClearGrid:nil]; return nil; }
        if ([ch isEqualToString:@"1"]) { [self onCenterSeed:nil]; return nil; }
        if ([ch isEqualToString:@"f"]) { [self onFitView:nil]; return nil; }
        if ([ch isEqualToString:@"="] || [ch isEqualToString:@"+"]) {
            self.ctrl->zoom = std::min(96.0f, self.ctrl->zoom * 1.35f);
            return nil;
        }
        if ([ch isEqualToString:@"-"]) {
            self.ctrl->zoom = std::max(0.015f, self.ctrl->zoom / 1.35f);
            return nil;
        }
        if (ev.keyCode == 48) { // Tab toggles sidebar
            [self toggleSidebar];
            return nil;
        }
        return ev;
    }];

    // Low-frequency 5 Hz HUD refresh (zero impact on 120 Hz Metal render loop!)
    self.hudTimer = [NSTimer scheduledTimerWithTimeInterval:0.20 target:self selector:@selector(updateHud) userInfo:nil repeats:YES];

    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)sender {
    return YES;
}

- (void)toggleSidebar {
    self.sidebarVisible = !self.sidebarVisible;
    self.sidebar.hidden = !self.sidebarVisible;
    CGFloat sideW = self.sidebarVisible ? self.sidebar.frame.size.width : 0.0;
    NSRect content = self.window.contentView.bounds;
    self.canvasView.frame = NSMakeRect(sideW, 0, content.size.width - sideW, content.size.height);
}

- (void)updateHud {
    double gcs = self.ctrl->turboMode.load() ? self.ctrl->wallGcellsSec.load() : self.ctrl->gpuComputeGcellsSec.load();
    if (gcs <= 0.0) gcs = self.ctrl->gpuComputeGcellsSec.load();

    if (gcs >= 1000.0) {
        self.lblThroughput.stringValue = [NSString stringWithFormat:@"%.2f Tcells/s", gcs / 1000.0];
        self.lblThroughput.textColor = [NSColor colorWithRed:0.32 green:1.00 blue:0.65 alpha:1.0];
    } else {
        self.lblThroughput.stringValue = [NSString stringWithFormat:@"%.1f Gcells/s", gcs];
        self.lblThroughput.textColor = [NSColor colorWithRed:0.26 green:0.92 blue:0.98 alpha:1.0];
    }

    uint64_t gen = self.ctrl->generation.load();
    double fps = self.ctrl->currentFps.load();
    double rMs = self.ctrl->lastRenderMs.load();
    self.lblGenFps.stringValue = [NSString stringWithFormat:@"Gen %llu • %.0f FPS • UI %.2f ms",
                                  (unsigned long long)gen, fps, rMs];

    std::string kname, err;
    {
        std::lock_guard<std::mutex> ik(self.ctrl->infoMutex);
        kname = self.ctrl->activeKernelName;
        err = self.ctrl->lastRuleError;
    }
    self.lblKernel.stringValue = [NSString stringWithFormat:@"%s • %u×%u",
                                  kname.c_str(), self.ctrl->gridW, self.ctrl->gridH];
    self.lblRuleError.stringValue = [NSString stringWithUTF8String:err.c_str()];
}

// MTKViewDelegate
- (void)mtkView:(MTKView*)view drawableSizeWillChange:(CGSize)size {}
- (void)drawInMTKView:(MTKView*)view {
    self.ctrl->draw_frame(view);
}

// Helper: refresh the rule-tailored Starting State popup whenever the active Wolfram rule changes
- (void)syncStartingPointsUI:(BOOL)rebuildNow {
    self.ctrl->refresh_starts_for_current_rule();
    [self.popStarts removeAllItems];
    for (const auto& sp : self.ctrl->availableStarts) {
        [self.popStarts addItemWithTitle:[NSString stringWithUTF8String:sp.name.c_str()]];
    }
    if (!self.ctrl->availableStarts.empty()) {
        [self.popStarts selectItemAtIndex:0];
        const auto& sp = self.ctrl->availableStarts[0];
        self.ctrl->activeStartKind = sp.kind;
        self.lblStartDesc.stringValue = [NSString stringWithUTF8String:sp.description.c_str()];
        if (sp.suggested_density > 0.0) {
            self.ctrl->density = sp.suggested_density;
            self.sldDensity.doubleValue = sp.suggested_density;
        }
        if (rebuildNow) {
            self.ctrl->rebuild_grid(self.ctrl->gridW, self.ctrl->gridH, false);
            if (sp.prefer_center_zoom) {
                self.ctrl->camX = float(self.ctrl->gridW) * 0.5f;
                self.ctrl->camY = float(self.ctrl->gridH) * 0.5f;
                self.ctrl->zoom = std::max(self.ctrl->zoom, 4.0f);
            } else {
                self.ctrl->fit_view(float(self.canvasView.bounds.size.width), float(self.canvasView.bounds.size.height));
            }
        }
    }
}

// Actions
- (void)onStartPointChanged:(id)sender {
    NSInteger idx = self.popStarts.indexOfSelectedItem;
    if (idx < 0 || idx >= NSInteger(self.ctrl->availableStarts.size())) return;
    const auto& sp = self.ctrl->availableStarts[size_t(idx)];
    self.ctrl->activeStartKind = sp.kind;
    self.lblStartDesc.stringValue = [NSString stringWithUTF8String:sp.description.c_str()];
    if (sp.suggested_density > 0.0) {
        self.ctrl->density = sp.suggested_density;
        self.sldDensity.doubleValue = sp.suggested_density;
    }
    self.ctrl->rebuild_grid(self.ctrl->gridW, self.ctrl->gridH, false);
    if (sp.prefer_center_zoom) {
        self.ctrl->camX = float(self.ctrl->gridW) * 0.5f;
        self.ctrl->camY = float(self.ctrl->gridH) * 0.5f;
        self.ctrl->zoom = std::clamp(std::max(self.ctrl->zoom, 4.0f), 4.0f, 16.0f);
    } else {
        self.ctrl->fit_view(float(self.canvasView.bounds.size.width), float(self.canvasView.bounds.size.height));
    }
    [self.window makeFirstResponder:self.canvasView];
}

- (void)onPresetChanged:(id)sender {
    NSInteger idx = self.popPresets.indexOfSelectedItem;
    if (idx < 0 || idx >= NSInteger(sizeof(kRulePresets)/sizeof(kRulePresets[0]))) return;
    const auto& p = kRulePresets[idx];
    self.txtRule.stringValue = [NSString stringWithUTF8String:p.spec];
    if (self.ctrl->set_rule_spec(p.spec, false)) {
        [self syncStartingPointsUI:YES];
    }
    [self.window makeFirstResponder:self.canvasView];
}

- (void)onApplyRule:(id)sender {
    std::string spec = [self.txtRule.stringValue UTF8String];
    if (self.ctrl->set_rule_spec(spec, false)) {
        [self syncStartingPointsUI:YES];
    }
    [self.window makeFirstResponder:self.canvasView];
}

- (void)onRandom512Rule:(id)sender {
    std::random_device rd;
    std::mt19937_64 rng(rd());
    std::ostringstream hex;
    hex << "moore:0x" << std::hex;
    for (int i = 0; i < 8; ++i) {
        uint64_t w = rng();
        if (i == 7) w &= ~1ULL; // Keep rule(0)=0 so background stays clean!
        char buf[24];
        std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)w);
        hex << buf;
    }
    std::string spec = hex.str();
    self.txtRule.stringValue = [NSString stringWithUTF8String:spec.c_str()];
    if (self.ctrl->set_rule_spec(spec, false)) {
        [self syncStartingPointsUI:YES];
    }
    [self.window makeFirstResponder:self.canvasView];
}

- (void)onTogglePlay:(id)sender {
    bool nowPlaying = !self.ctrl->playing.load();
    self.ctrl->playing.store(nowPlaying);
    self.btnPlay.title = nowPlaying ? @"Pause" : @"Play";
}

- (void)onSingleStep:(id)sender {
    self.ctrl->playing.store(false);
    self.btnPlay.title = @"Play";
    self.ctrl->singleStepPending.fetch_add(1);
}

- (void)onResetRandom:(id)sender {
    self.ctrl->rebuild_grid(self.ctrl->gridW, self.ctrl->gridH, false);
}

- (void)onCenterSeed:(id)sender {
    self.ctrl->rebuild_grid(self.ctrl->gridW, self.ctrl->gridH, true, false);
}

- (void)onClearGrid:(id)sender {
    self.ctrl->rebuild_grid(self.ctrl->gridW, self.ctrl->gridH, true);
}

- (void)onToggleTurbo:(id)sender {
    bool on = (self.btnTurbo.state == NSControlStateValueOn);
    self.ctrl->turboMode.store(on);
    if (on) {
        self.ctrl->playing.store(true);
        self.btnPlay.title = @"Pause";
        self.lblSpeed.stringValue = @"Speed: TURBO (Uncapped GPU!)";
    } else {
        [self onSpeedChanged:self.sldSpeed];
    }
}

- (void)onSpeedChanged:(id)sender {
    int v = int(std::round(self.sldSpeed.doubleValue));
    static const double kSlowRates[4] = {2.0, 5.0, 15.0, 30.0};
    static const int kStepStops[10] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512};
    if (v < 4) {
        self.ctrl->slowGenPerSec.store(kSlowRates[v]);
        self.ctrl->stepsPerFrame.store(1);
        if (!self.ctrl->turboMode.load()) {
            self.lblSpeed.stringValue = [NSString stringWithFormat:@"Speed: %.0f gen / sec (Slow-Mo)", kSlowRates[v]];
        }
    } else {
        int s = kStepStops[std::clamp(v - 4, 0, 9)];
        self.ctrl->slowGenPerSec.store(0.0);
        self.ctrl->stepsPerFrame.store(s);
        if (!self.ctrl->turboMode.load()) {
            self.lblSpeed.stringValue = [NSString stringWithFormat:@"Speed: %d steps / frame", s];
        }
    }
}

- (void)onSizeChanged:(id)sender {
    static const uint32_t kSizes[6] = {512, 1024, 2048, 4096, 8192, 16384};
    NSInteger idx = std::clamp<NSInteger>(self.popSize.indexOfSelectedItem, 0, 5);
    uint32_t s = kSizes[idx];
    self.ctrl->rebuild_grid(s, s, false);
    self.ctrl->fit_view(float(self.canvasView.bounds.size.width), float(self.canvasView.bounds.size.height));
}

- (void)onBoundaryChanged:(id)sender {
    std::lock_guard<std::mutex> lk(self.ctrl->stateMutex);
    self.ctrl->boundary = (self.segBoundary.selectedSegment == 0) ? ca::BoundaryMode::Toroidal : ca::BoundaryMode::Zero;
}

- (void)onDensityChanged:(id)sender {
    self.ctrl->density = self.sldDensity.doubleValue;
}

- (void)onToolChanged:(id)sender {
    self.ctrl->toolMode = int(self.segTool.selectedSegment);
}

- (void)onStampChanged:(id)sender {
    self.ctrl->stampIndex = int(self.popStamp.indexOfSelectedItem);
    self.ctrl->toolMode = 3;
    self.segTool.selectedSegment = 3;
}

- (void)onPaletteChanged:(id)sender {
    self.ctrl->palette = uint32_t(std::max<NSInteger>(0, self.popPalette.indexOfSelectedItem));
}

- (void)onGridToggle:(id)sender {
    self.ctrl->showGrid = (self.btnGrid.state == NSControlStateValueOn);
}

- (void)onFitView:(id)sender {
    self.ctrl->fit_view(float(self.canvasView.bounds.size.width), float(self.canvasView.bounds.size.height));
}

@end

// ============================================================================
// Main Entry Point
// ============================================================================
int main(int argc, const char** argv) {
    @autoreleasepool {
        LiveGPUController ctrl;
        std::string initRule = "224";
        uint32_t initSize = 4096;
        bool benchUi = false;
        bool startTurbo = false;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--benchmark-ui") {
                benchUi = true;
            } else if (arg == "--turbo") {
                startTurbo = true;
            } else if ((arg == "--rule" || arg == "-r") && i + 1 < argc) {
                initRule = argv[++i];
            } else if ((arg == "--size" || arg == "-s") && i + 1 < argc) {
                initSize = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--help" || arg == "-h") {
                std::printf("Usage: sfca_gui [--rule <wolfram_spec>] [--size 512..16384] [--turbo] [--benchmark-ui]\n");
                return 0;
            }
        }

        ctrl.gridW = initSize;
        ctrl.gridH = initSize;
        ctrl.set_rule_spec(initRule, false);
        if (!ctrl.init(MTLPixelFormatBGRA8Unorm)) {
            std::fprintf(stderr, "Failed to initialize Metal GPU for sfca_gui.\n");
            return 1;
        }

        if (benchUi) {
            return ctrl.run_headless_ui_benchmark();
        }

        if (startTurbo) {
            ctrl.turboMode.store(true);
        }

        NSApplication* app = [NSApplication sharedApplication];
        SFCAAppDelegate* del = [[SFCAAppDelegate alloc] init];
        del.ctrl = &ctrl;
        app.delegate = del;
        [app run];
    }
    return 0;
}
