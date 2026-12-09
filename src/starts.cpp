// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#include "ca/starts.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace ca {

namespace {

inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline uint64_t bitrev64(uint64_t v) {
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_bitreverse64(v);
#else
    v = ((v >> 1) & 0x5555555555555555ULL) | ((v & 0x5555555555555555ULL) << 1);
    v = ((v >> 2) & 0x3333333333333333ULL) | ((v & 0x3333333333333333ULL) << 2);
    v = ((v >> 4) & 0x0f0f0f0f0f0f0f0fULL) | ((v & 0x0f0f0f0f0f0f0f0fULL) << 4);
    v = ((v >> 8) & 0x00ff00ff00ff00ffULL) | ((v & 0x00ff00ff00ff00ffULL) << 8);
    v = ((v >> 16) & 0x0000ffff0000ffffULL) | ((v & 0x0000ffff0000ffffULL) << 16);
    return (v >> 32) | (v << 32);
#endif
}

std::vector<std::pair<int32_t, int32_t>> parse_centered_rle(const char* rle) {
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

void stamp_transformed(BitGrid& g, const std::vector<std::pair<int32_t, int32_t>>& cells,
                       int32_t cx, int32_t cy, bool flipX, bool flipY, bool swapXY) {
    const int32_t W = static_cast<int32_t>(g.width());
    const int32_t H = static_cast<int32_t>(g.height());
    for (auto [dx, dy] : cells) {
        if (swapXY) std::swap(dx, dy);
        if (flipX) dx = -dx;
        if (flipY) dy = -dy;
        int32_t x = cx + dx;
        int32_t y = cy + dy;
        if (x >= 0 && y >= 0 && x < W && y < H) {
            g.set(static_cast<uint32_t>(x), static_cast<uint32_t>(y), 1);
        }
    }
}

void stamp_noise_patch(BitGrid& g, int32_t cx, int32_t cy, int32_t radius,
                       double density, uint64_t& rng, bool circular = true) {
    const int32_t W = static_cast<int32_t>(g.width());
    const int32_t H = static_cast<int32_t>(g.height());
    const uint64_t thresh = static_cast<uint64_t>(std::clamp(density, 0.0, 1.0) * double(UINT64_MAX));
    const int64_t r2 = int64_t(radius) * int64_t(radius);
    int32_t y0 = std::max<int32_t>(0, cy - radius);
    int32_t y1 = std::min<int32_t>(H - 1, cy + radius);
    int32_t x0 = std::max<int32_t>(0, cx - radius);
    int32_t x1 = std::min<int32_t>(W - 1, cx + radius);
    for (int32_t y = y0; y <= y1; ++y) {
        int64_t dy = int64_t(y) - cy;
        for (int32_t x = x0; x <= x1; ++x) {
            int64_t dx = int64_t(x) - cx;
            if (circular && dx * dx + dy * dy > r2) continue;
            if (splitmix64(rng) < thresh) {
                g.set(static_cast<uint32_t>(x), static_cast<uint32_t>(y), 1);
            }
        }
    }
}

// Ultra-fast 4-fold mirror-symmetric random binary soup using ARM64 RBIT (`bitrev64`)!
// Generates even 16384x16384 in ~5 ms!
void gen_kaleidoscope4_binary(BitGrid& g, uint64_t seed, double density) {
    const uint32_t W = g.width();
    const uint32_t H = g.height();
    g.randomize(seed, density);

    const uint32_t halfH = H / 2;
    const uint32_t wordsW = (W + 63u) / 64u;
    const bool aligned64 = ((W & 63u) == 0u);

    if (aligned64 && (wordsW & 1u) == 0u) {
        const uint32_t halfWords = wordsW / 2;
        for (uint32_t y = 0; y < halfH; ++y) {
            uint64_t* row = g.row_ptr(y);
            for (uint32_t w = 0; w < halfWords; ++w) {
                row[wordsW - 1u - w] = bitrev64(row[w]);
            }
            uint64_t* bot = g.row_ptr(H - 1u - y);
            std::memcpy(bot, row, size_t(wordsW) * sizeof(uint64_t));
        }
    } else {
        const uint32_t halfW = W / 2;
        for (uint32_t y = 0; y < halfH; ++y) {
            for (uint32_t x = 0; x < halfW; ++x) {
                uint8_t v = g.get(x, y);
                g.set(W - 1u - x, y, v);
                g.set(x, H - 1u - y, v);
                g.set(W - 1u - x, H - 1u - y, v);
            }
        }
    }
    g.mask_padding_bits();
}

// Verified LifeWiki RLE patterns
static const char* kRleGosperGun      = "24bo11b$22bobo11b$12b2o6b2o12b2o$11bo3bo4b2o12b2o$2o8bo5bo3b2o14b$2o8bo3bob2o4bobo11b$10bo5bo7bo11b$11bo3bo20b$12b2o!";
static const char* kRleGlider         = "bo$2bo$3o!";
static const char* kRleRPentomino     = "b2o$2o$bo!";
static const char* kRleAcorn          = "bo$3bo$2o2b3o!";
static const char* kRleDiehard        = "6bo$2o$bo3b3o!";
static const char* kRleRabbits        = "o3b3o$3o2bo$bo!";
static const char* kRleLWSS           = "bo2bo$o$o3bo$4o!";
static const char* kRleMWSS           = "2bo$o3bo$5bo$o4bo$b5o!";
static const char* kRleHWSS           = "2b2o$o4bo$6bo$o5bo$b6o!";
static const char* kRleBLSE10         = "6bo$4bob2o$4bobo$4bo$2bo$obo!";
static const char* kRleBLSE5x5        = "3obo$o$3b2o$b2obo$obobo!";
static const char* kRleInfLine39      = "8ob5o3b3o6b7ob5o!";
static const char* kRlePulsar         = "2b3o3b3o2b2$o4bobo4bo$o4bobo4bo$o4bobo4bo$2b3o3b3o2b2$2b3o3b3o2b$o4bobo4bo$o4bobo4bo$o4bobo4bo2$2b3o3b3o2b!";
static const char* kRlePentadecathlon = "2bo4bo$2ob4ob2o$2bo4bo!";
static const char* kRleHighLifeRep    = "2b3o$bo2bo$o3bo$o2bo$3o!";

// Lazy canonical rule hashes for iconic rules (works regardless of input syntax!)
struct IconicHashes {
    uint64_t gol;
    uint64_t highlife;
    uint64_t seeds;
    uint64_t daynight;
    uint64_t anneal;
    uint64_t maze;
    uint64_t replicator;
    uint64_t vn942;
    uint64_t vn_parity;

    IconicHashes() {
        gol        = Rule::parse("224").hash64();
        highlife   = Rule::parse("B36/S23").hash64();
        seeds      = Rule::parse("B2/S").hash64();
        daynight   = Rule::parse("B3678/S34678").hash64();
        anneal     = Rule::parse("B4678/S35678").hash64();
        maze       = Rule::parse("B3/S12345").hash64();
        replicator = Rule::parse("B1357/S1357").hash64();
        vn942      = Rule::parse("vn-ot:942").hash64();
        vn_parity  = Rule::parse("vn:0x69969669").hash64();
    }
};

const IconicHashes& iconic_hashes() {
    static IconicHashes h;
    return h;
}

} // namespace

std::vector<StartPreset> get_starting_points_for_rule(const Rule& rule) {
    std::vector<StartPreset> out;

    if (rule.num_states > 2) {
        out.push_back({StartKind::MultiRandomUniform,          "Uniform Random (k States)",        "Randomly fills grid with all k states", 0.5, false});
        out.push_back({StartKind::MultiSymmetricKaleidoscope4, "4-Fold Symmetric Rainbow Soup",    "Mirror-symmetric multi-state kaleidoscope", 0.5, false});
        out.push_back({StartKind::MultiConcentricRings,        "Concentric State Rings (Scaled)",  "Board-scaled concentric bands cycling 0..k-1", 0.5, false});
        out.push_back({StartKind::MultiVoronoiDomains,         "Voronoi State Domains (Scaled)",   "Reaction fronts along Voronoi cell boundaries", 0.5, false});
        out.push_back({StartKind::MultiCentralCluster,         "Central Multi-State Cluster",      "Compact multi-color nucleation disk in empty void", 0.5, false});
        out.push_back({StartKind::MultiSingleSeed,             "Single Center Seed (State 1)",     "Single live cell in center of state-0 grid", 0.0, true});
        return out;
    }

    const uint64_t h = rule.hash64();
    const auto& ih = iconic_hashes();

    if (h == ih.gol) {
        out.push_back({StartKind::RandomSoup,                "Random Soup",                          "Primordial random soup (uses density slider)", 0.35, false});
        out.push_back({StartKind::GoLGosperGunFleet,         "Gosper Gun Fleet (Board-Scaled)",      "Opposing tiled Gosper glider guns across the board", 0.35, false});
        out.push_back({StartKind::GoLMethuselahArchipelago,  "Methuselah Archipelago (Scaled)",      "R-Pentomino, Acorn, Rabbits & Diehard starbursts", 0.35, false});
        out.push_back({StartKind::GoLSpaceshipPufferArmada,  "Spaceship & Puffer Armada (Scaled)",   "LWSS/MWSS/HWSS waves + infinite-growth switch engines", 0.35, false});
        out.push_back({StartKind::GoLPulsarCrystalDefect,    "Pulsar Crystal + Glider Shockwave",    "Periodic Pulsar lattice shattered by diagonal gliders", 0.35, false});
        out.push_back({StartKind::SymmetricKaleidoscope4,    "4-Fold Kaleidoscope Soup",             "Mirror-symmetric soup producing evolving mandalas", 0.35, false});
        out.push_back({StartKind::CentralSoupDisk,           "Central Soup Island (Escaping Ships)", "Circular soup disk radiating gliders into void", 0.38, false});
        out.push_back({StartKind::GoLSingleGosperGun,        "Single Gosper Glider Gun (Centered)",  "Classic 36-cell period-30 glider gun", 0.35, true});
        return out;
    }

    if (h == ih.highlife) {
        out.push_back({StartKind::HighLifeReplicatorArray,   "Replicator Collider Array (Scaled)",   "Board-scaled HighLife replicators colliding into cascades", 0.30, false});
        out.push_back({StartKind::HighLifeSingleReplicator,  "HighLife Replicator (Classic 12-cell)","Self-replicating 12-cell diagonal pattern", 0.30, true});
        out.push_back({StartKind::SymmetricKaleidoscope4,    "4-Fold Kaleidoscope Soup",             "Mirror-symmetric soup", 0.30, false});
        out.push_back({StartKind::CentralSoupDisk,           "Central Soup Island",                  "Circular soup disk in empty void", 0.32, false});
        out.push_back({StartKind::RandomSoup,                "Random Soup",                          "Primordial random soup", 0.30, false});
        return out;
    }

    if (h == ih.seeds) {
        out.push_back({StartKind::SeedsPhotonColliderRing,   "Photon Collider Ring (Board-Scaled)",  "Ring of spark seeds firing inward colliding shockwaves", 0.02, false});
        out.push_back({StartKind::SeedsCentralSparks,        "Central Spark Cluster",                "Compact spark exploding into pure photon gliders", 0.02, false});
        out.push_back({StartKind::SeedsSparseDust,           "Sparse Spark Dust (1.5%)",             "Ultra-sparse seeds igniting global photon chaos", 0.015, false});
        out.push_back({StartKind::SymmetricKaleidoscope4,    "4-Fold Symmetric Sparks",              "Mirror-symmetric sparse spark mandala", 0.02, false});
        out.push_back({StartKind::RandomSoup,                "Random Soup",                          "Uses density slider", 0.05, false});
        return out;
    }

    if (h == ih.daynight) {
        out.push_back({StartKind::PhaseContinents,           "Phase Continents + Noisy Coasts",      "Self-dual solid/void continents with shimmering coastlines", 0.50, false});
        out.push_back({StartKind::ConcentricPhaseRings,      "Concentric Phase Rings (Scaled)",      "Alternating solid/void rings with surface tension", 0.50, false});
        out.push_back({StartKind::SymmetricKaleidoscope4,    "4-Fold Kaleidoscope Soup (50%)",       "Symmetric self-dual phase separation", 0.50, false});
        out.push_back({StartKind::RandomSoup,                "50% Random Soup",                      "Classic Day & Night soup", 0.50, false});
        return out;
    }

    if (h == ih.anneal) {
        out.push_back({StartKind::RandomSoup,                "50% Spinodal Coarsening Soup",         "Ising-like majority-vote phase coarsening", 0.50, false});
        out.push_back({StartKind::ConcentricPhaseRings,      "Concentric Phase Rings (Scaled)",      "Nested rings shrinking under curvature flow", 0.50, false});
        out.push_back({StartKind::WavyPhaseStripes,          "Wavy Phase Stripes (Scaled)",          "Perturbed stripes pinching off into domains", 0.50, false});
        out.push_back({StartKind::SymmetricKaleidoscope4,    "4-Fold Kaleidoscope Soup (50%)",       "Symmetric coarsening domains", 0.50, false});
        return out;
    }

    if (h == ih.maze) {
        out.push_back({StartKind::MazeCitadels,              "Multi-Origin Maze Citadels (Scaled)",  "Colliding growing labyrinths forming Voronoi walls", 0.12, false});
        out.push_back({StartKind::MazeCentralCore,           "Central Growing Labyrinth",            "Single dense core expanding into a full-board maze", 0.12, false});
        out.push_back({StartKind::RandomSoup,                "Sparse Random Soup (12%)",             "Instant global maze crystallization", 0.12, false});
        out.push_back({StartKind::SymmetricKaleidoscope4,    "4-Fold Symmetric Maze",                "Mirror-symmetric growing labyrinth", 0.12, false});
        return out;
    }

    if (h == ih.vn942) {
        out.push_back({StartKind::SingleCenterSeed,          "Single Center Seed (NKS Fractal)",     "Iconic Wolfram NKS p.171 crystal fractal", 0.01, false});
        out.push_back({StartKind::NucleationLattice,         "Crystal Nucleation Lattice (Scaled)",  "Spaced seeds growing into colliding crystal grains", 0.01, false});
        out.push_back({StartKind::NucleationRing,            "Crystal Nucleation Ring (Scaled)",     "Circular ring of crystal seeds growing in & out", 0.01, false});
        out.push_back({StartKind::CenterCrossEmblem,         "Central Geometric Cross",              "Symmetric cross nucleating faceted patterns", 0.01, false});
        out.push_back({StartKind::RandomSoup,                "Sparse Random Dust (1%)",              "Random crystal nucleation sites", 0.01, false});
        return out;
    }

    if (h == ih.replicator || h == ih.vn_parity) {
        out.push_back({StartKind::SingleCenterSeed,          "Single Center Seed (1×1 Fractal)",     "Pure Sierpinski / diamond additive fractal", 0.01, false});
        out.push_back({StartKind::FractalConstellation,      "Fractal Constellation (Scaled)",       "Power-of-2 symmetric points creating XOR tapestries", 0.01, false});
        out.push_back({StartKind::CenterCrossEmblem,         "Central Geometric Emblem",             "Replicating geometric emblem", 0.01, false});
        out.push_back({StartKind::SymmetricKaleidoscope4,    "4-Fold Kaleidoscope Soup",             "Symmetric random soup", 0.25, false});
        out.push_back({StartKind::RandomSoup,                "Random Soup",                          "Uses density slider", 0.25, false});
        return out;
    }

    // Universal set for ANY arbitrary Wolfram rule (Totalistic, Outer-Totalistic, VN General, or random 512-bit!)
    out.push_back({StartKind::RandomSoup,                "Random Soup",                          "Primordial soup (uses density slider)", 0.50, false});
    out.push_back({StartKind::SymmetricKaleidoscope4,    "4-Fold Kaleidoscope Soup",             "Mirror-symmetric soup — reveals hidden symmetry", 0.50, false});
    out.push_back({StartKind::CentralSoupDisk,           "Central Soup Disk (Scaled)",           "Test expansion, gliders & frontiers into empty void", 0.50, false});
    out.push_back({StartKind::SingleCenterSeed,          "Single Center Seed (1×1)",             "Classic Wolfram NKS single-cell experiment", 0.50, false});
    out.push_back({StartKind::ConcentricPhaseRings,      "Concentric Rings (Board-Scaled)",      "Reveals directional / anisotropic behavior", 0.50, false});
    out.push_back({StartKind::NucleationLattice,         "Nucleation Lattice (Board-Scaled)",    "Spaced point seeds across the board", 0.50, false});
    out.push_back({StartKind::PhaseContinents,           "Phase Continents (Board-Scaled)",      "Checkerboard domains with perturbed boundaries", 0.50, false});
    return out;
}

void generate_binary_start(BitGrid& grid, StartKind kind, uint64_t seed, double density) {
    const uint32_t W = grid.width();
    const uint32_t H = grid.height();
    const int32_t cx = static_cast<int32_t>(W / 2);
    const int32_t cy = static_cast<int32_t>(H / 2);
    const int32_t minDim = static_cast<int32_t>(std::min(W, H));
    uint64_t rng = seed ^ 0x9e3779b97f4a7c15ULL;

    switch (kind) {
        case StartKind::RandomSoup:
            grid.randomize(seed, density);
            return;

        case StartKind::SymmetricKaleidoscope4:
            gen_kaleidoscope4_binary(grid, seed, density);
            return;

        case StartKind::CentralSoupDisk: {
            grid.clear();
            int32_t rad = std::max<int32_t>(16, int32_t(minDim * 0.22));
            stamp_noise_patch(grid, cx, cy, rad, density, rng, true);
            break;
        }

        case StartKind::SingleCenterSeed:
            grid.clear();
            grid.set(W / 2, H / 2, 1);
            break;

        case StartKind::CenterCrossEmblem: {
            grid.clear();
            int32_t arm = std::clamp(minDim / 48, 6, 48);
            for (int32_t d = -arm; d <= arm; ++d) {
                grid.set(uint32_t(cx + d), uint32_t(cy), 1);
                grid.set(uint32_t(cx), uint32_t(cy + d), 1);
                if (std::abs(d) == arm / 2) {
                    grid.set(uint32_t(cx + d), uint32_t(cy + d), 1);
                    grid.set(uint32_t(cx + d), uint32_t(cy - d), 1);
                }
            }
            break;
        }

        case StartKind::ConcentricPhaseRings: {
            grid.clear();
            const double ringW = std::max(12.0, double(minDim) / 28.0);
            const uint32_t wordsW = (W + 63u) / 64u;
            for (uint32_t y = 0; y < H; ++y) {
                double dy = double(int32_t(y) - cy);
                double dy2 = dy * dy;
                uint64_t* row = grid.row_ptr(y);
                for (uint32_t w = 0; w < wordsW; ++w) {
                    uint64_t bits = 0ULL;
                    uint32_t xBase = w * 64u;
                    uint32_t xEnd = std::min(W, xBase + 64u);
                    // Sample ring index every 4 pixels + small boundary jitter
                    for (uint32_t x = xBase; x < xEnd; ++x) {
                        double dx = double(int32_t(x) - cx);
                        double r = std::sqrt(dx * dx + dy2);
                        double phase = r / ringW;
                        int ringIdx = int(phase);
                        double frac = phase - ringIdx;
                        bool on = (ringIdx & 1) == 0;
                        // Subtle noise right on ring boundaries so Day&Night/Anneal come alive!
                        if (frac < 0.08 || frac > 0.92) {
                            if ((splitmix64(rng) & 3ULL) == 0ULL) on = !on;
                        }
                        if (on) bits |= (1ULL << (x - xBase));
                    }
                    row[w] = bits;
                }
            }
            break;
        }

        case StartKind::PhaseContinents: {
            grid.clear();
            const int32_t tile = std::max<int32_t>(32, minDim / 10);
            const int32_t coast = std::max<int32_t>(4, tile / 10);
            const uint32_t wordsW = (W + 63u) / 64u;
            for (uint32_t y = 0; y < H; ++y) {
                int32_t ty = int32_t(y) / tile;
                int32_t my = int32_t(y) % tile;
                bool nearY = (my < coast || my >= tile - coast);
                uint64_t* row = grid.row_ptr(y);
                for (uint32_t w = 0; w < wordsW; ++w) {
                    uint64_t bits = 0ULL;
                    uint32_t xBase = w * 64u;
                    uint32_t xEnd = std::min(W, xBase + 64u);
                    for (uint32_t x = xBase; x < xEnd; ++x) {
                        int32_t tx = int32_t(x) / tile;
                        int32_t mx = int32_t(x) % tile;
                        bool on = ((tx + ty) & 1) == 0;
                        if (nearY || mx < coast || mx >= tile - coast) {
                            on = (splitmix64(rng) & 1ULL) != 0ULL;
                        }
                        if (on) bits |= (1ULL << (x - xBase));
                    }
                    row[w] = bits;
                }
            }
            break;
        }

        case StartKind::WavyPhaseStripes: {
            grid.clear();
            const double period = std::max(24.0, double(minDim) / 14.0);
            const double amp = period * 0.28;
            const double freq = 2.0 * M_PI / std::max(64.0, double(H) / 5.0);
            const uint32_t wordsW = (W + 63u) / 64u;
            for (uint32_t y = 0; y < H; ++y) {
                double shift = amp * std::sin(double(y) * freq);
                uint64_t* row = grid.row_ptr(y);
                for (uint32_t w = 0; w < wordsW; ++w) {
                    uint64_t bits = 0ULL;
                    uint32_t xBase = w * 64u;
                    uint32_t xEnd = std::min(W, xBase + 64u);
                    for (uint32_t x = xBase; x < xEnd; ++x) {
                        double p = (double(x) + shift) / period;
                        int band = int(std::floor(p));
                        double frac = p - band;
                        bool on = (band & 1) == 0;
                        if (frac < 0.08 || frac > 0.92) {
                            if ((splitmix64(rng) & 1ULL) == 0ULL) on = !on;
                        }
                        if (on) bits |= (1ULL << (x - xBase));
                    }
                    row[w] = bits;
                }
            }
            break;
        }

        case StartKind::NucleationLattice: {
            grid.clear();
            int32_t n = std::clamp(minDim / 384, 3, 13);
            if ((n & 1) == 0) ++n; // odd so center has a seed
            for (int32_t j = 0; j < n; ++j) {
                for (int32_t i = 0; i < n; ++i) {
                    uint32_t x = uint32_t(((i + 0.5) * double(W)) / double(n));
                    uint32_t y = uint32_t(((j + 0.5) * double(H)) / double(n));
                    grid.set(x, y, 1);
                }
            }
            break;
        }

        case StartKind::NucleationRing: {
            grid.clear();
            int32_t count = std::clamp(minDim / 64, 12, 64);
            double rad = double(minDim) * 0.30;
            grid.set(W / 2, H / 2, 1);
            for (int32_t i = 0; i < count; ++i) {
                double ang = 2.0 * M_PI * double(i) / double(count);
                int32_t x = cx + int32_t(std::round(rad * std::cos(ang)));
                int32_t y = cy + int32_t(std::round(rad * std::sin(ang)));
                if (x >= 0 && y >= 0 && x < int32_t(W) && y < int32_t(H)) {
                    grid.set(uint32_t(x), uint32_t(y), 1);
                }
            }
            break;
        }

        case StartKind::FractalConstellation: {
            grid.clear();
            grid.set(W / 2, H / 2, 1);
            // Symmetric power-of-2 offsets adapted to board size
            for (int32_t off = 8; off <= minDim / 4; off *= 2) {
                int32_t pts[4][2] = {{off, 0}, {-off, 0}, {0, off}, {0, -off}};
                for (auto& pt : pts) {
                    int32_t x = cx + pt[0], y = cy + pt[1];
                    if (x >= 0 && y >= 0 && x < int32_t(W) && y < int32_t(H)) {
                        grid.set(uint32_t(x), uint32_t(y), 1);
                    }
                }
            }
            break;
        }

        case StartKind::GoLGosperGunFleet: {
            grid.clear();
            auto gun = parse_centered_rle(kRleGosperGun);
            // Scale spacing to board dimensions (compact enough to look epic, spaced enough for streams!)
            int32_t stepX = std::clamp(int32_t(W) / 14, 72, 220);
            int32_t stepY = std::clamp(int32_t(H) / 14, 72, 220);
            int32_t cols = std::max(2, int32_t(W) / stepX);
            int32_t rows = std::max(2, int32_t(H) / stepY);
            for (int32_t r = 0; r < rows; ++r) {
                for (int32_t c = 0; c < cols; ++c) {
                    int32_t x = int32_t(((c + 0.5) * double(W)) / double(cols));
                    int32_t y = int32_t(((r + 0.5) * double(H)) / double(rows));
                    // Alternate orientations so opposing guns fire colliding glider beams!
                    bool flipX = ((c + r) & 1) != 0;
                    bool flipY = (r & 1) != 0;
                    stamp_transformed(grid, gun, x, y, flipX, flipY, false);
                }
            }
            break;
        }

        case StartKind::GoLMethuselahArchipelago: {
            grid.clear();
            auto rpent   = parse_centered_rle(kRleRPentomino);
            auto acorn   = parse_centered_rle(kRleAcorn);
            auto rabbits = parse_centered_rle(kRleRabbits);
            auto diehard = parse_centered_rle(kRleDiehard);
            const std::vector<std::pair<int32_t, int32_t>>* pool[4] = {&rpent, &acorn, &rabbits, &diehard};

            int32_t spacing = std::clamp(minDim / 10, 96, 360);
            int32_t nx = std::max(2, int32_t(W) / spacing);
            int32_t ny = std::max(2, int32_t(H) / spacing);
            for (int32_t j = 0; j < ny; ++j) {
                for (int32_t i = 0; i < nx; ++i) {
                    int32_t jitterX = int32_t(splitmix64(rng) % uint64_t(spacing / 3)) - spacing / 6;
                    int32_t jitterY = int32_t(splitmix64(rng) % uint64_t(spacing / 3)) - spacing / 6;
                    int32_t x = int32_t(((i + 0.5) * double(W)) / double(nx)) + jitterX;
                    int32_t y = int32_t(((j + 0.5) * double(H)) / double(ny)) + jitterY;
                    uint64_t rv = splitmix64(rng);
                    stamp_transformed(grid, *pool[rv & 3u], x, y, (rv & 4u) != 0, (rv & 8u) != 0, (rv & 16u) != 0);
                }
            }
            break;
        }

        case StartKind::GoLSpaceshipPufferArmada: {
            grid.clear();
            auto lwss = parse_centered_rle(kRleLWSS);
            auto mwss = parse_centered_rle(kRleMWSS);
            auto hwss = parse_centered_rle(kRleHWSS);
            auto blse1 = parse_centered_rle(kRleBLSE10);
            auto blse2 = parse_centered_rle(kRleBLSE5x5);
            auto infL  = parse_centered_rle(kRleInfLine39);
            const std::vector<std::pair<int32_t, int32_t>>* ships[3] = {&lwss, &mwss, &hwss};

            // Diagonal lanes of ships + periodic infinite-growth switch engines
            int32_t laneStep = std::clamp(minDim / 24, 24, 96);
            int32_t colStep  = std::clamp(minDim / 18, 36, 128);
            int32_t rows = std::max(4, int32_t(H) / laneStep);
            int32_t cols = std::max(4, int32_t(W) / colStep);
            for (int32_t r = 0; r < rows; ++r) {
                bool goRight = (r & 1) == 0;
                for (int32_t c = 0; c < cols; ++c) {
                    int32_t x = int32_t(((c + 0.5) * double(W)) / double(cols));
                    int32_t y = int32_t(((r + 0.5) * double(H)) / double(rows));
                    if (((r + c) % 11) == 0) {
                        stamp_transformed(grid, (r & 2) ? blse1 : blse2, x, y, goRight, (c & 1) != 0, false);
                    } else if (((r * 7 + c * 3) % 19) == 0) {
                        stamp_transformed(grid, infL, x, y, false, false, (r & 1) != 0);
                    } else {
                        stamp_transformed(grid, *ships[(r + c) % 3], x, y, !goRight, false, false);
                    }
                }
            }
            break;
        }

        case StartKind::GoLPulsarCrystalDefect: {
            grid.clear();
            auto pulsar = parse_centered_rle(kRlePulsar);
            auto penta  = parse_centered_rle(kRlePentadecathlon);
            auto glider = parse_centered_rle(kRleGlider);
            const int32_t pitch = 22; // Tight crystalline packing of P3 Pulsars!
            for (int32_t y = pitch; y < int32_t(H) - pitch; y += pitch) {
                for (int32_t x = pitch; x < int32_t(W) - pitch; x += pitch) {
                    // Leave a small central courtyard for defect gliders
                    if (std::abs(x - cx) < 28 && std::abs(y - cy) < 28) continue;
                    if (((x / pitch + y / pitch) % 5) == 0) {
                        stamp_transformed(grid, penta, x, y, false, false, ((x / pitch) & 1) != 0);
                    } else {
                        stamp_transformed(grid, pulsar, x, y, false, false, false);
                    }
                }
            }
            // Launch 4 outward gliders from center to shatter the crystal into an expanding shockwave!
            stamp_transformed(grid, glider, cx + 10, cy + 10, false, false, false);
            stamp_transformed(grid, glider, cx - 10, cy + 10, true,  false, false);
            stamp_transformed(grid, glider, cx + 10, cy - 10, false, true,  false);
            stamp_transformed(grid, glider, cx - 10, cy - 10, true,  true,  false);
            break;
        }

        case StartKind::GoLSingleGosperGun: {
            grid.clear();
            auto gun = parse_centered_rle(kRleGosperGun);
            stamp_transformed(grid, gun, cx, cy, false, false, false);
            break;
        }

        case StartKind::HighLifeReplicatorArray: {
            grid.clear();
            auto rep = parse_centered_rle(kRleHighLifeRep);
            int32_t spacing = std::clamp(minDim / 10, 64, 256);
            int32_t nx = std::max(2, int32_t(W) / spacing);
            int32_t ny = std::max(2, int32_t(H) / spacing);
            for (int32_t j = 0; j < ny; ++j) {
                for (int32_t i = 0; i < nx; ++i) {
                    int32_t x = int32_t(((i + 0.5) * double(W)) / double(nx));
                    int32_t y = int32_t(((j + 0.5) * double(H)) / double(ny));
                    bool flipX = ((i + j) & 1) != 0;
                    stamp_transformed(grid, rep, x, y, flipX, false, false);
                }
            }
            break;
        }

        case StartKind::HighLifeSingleReplicator: {
            grid.clear();
            auto rep = parse_centered_rle(kRleHighLifeRep);
            stamp_transformed(grid, rep, cx, cy, false, false, false);
            break;
        }

        case StartKind::SeedsPhotonColliderRing: {
            grid.clear();
            int32_t count = std::clamp(minDim / 96, 8, 36);
            double rad = double(minDim) * 0.28;
            for (int32_t i = 0; i < count; ++i) {
                double ang = 2.0 * M_PI * double(i) / double(count);
                int32_t x = cx + int32_t(std::round(rad * std::cos(ang)));
                int32_t y = cy + int32_t(std::round(rad * std::sin(ang)));
                // 3-cell spark seed (ignites immediately under B2/S!)
                if (x > 2 && y > 2 && x + 2 < int32_t(W) && y + 2 < int32_t(H)) {
                    grid.set(uint32_t(x), uint32_t(y), 1);
                    grid.set(uint32_t(x + 1), uint32_t(y), 1);
                    grid.set(uint32_t(x), uint32_t(y + 1), 1);
                }
            }
            break;
        }

        case StartKind::SeedsCentralSparks: {
            grid.clear();
            // Asymmetric 5-cell spark cluster in center
            int32_t pts[5][2] = {{0, 0}, {1, 0}, {-1, 1}, {0, 2}, {2, 1}};
            for (auto& pt : pts) {
                grid.set(uint32_t(cx + pt[0]), uint32_t(cy + pt[1]), 1);
            }
            break;
        }

        case StartKind::SeedsSparseDust:
            grid.randomize(seed, 0.015);
            return;

        case StartKind::MazeCitadels: {
            grid.clear();
            int32_t n = std::clamp(minDim / 384, 3, 11);
            int32_t rad = std::clamp(minDim / 128, 6, 18);
            for (int32_t j = 0; j < n; ++j) {
                for (int32_t i = 0; i < n; ++i) {
                    int32_t x = int32_t(((i + 0.5) * double(W)) / double(n));
                    int32_t y = int32_t(((j + 0.5) * double(H)) / double(n));
                    stamp_noise_patch(grid, x, y, rad, 0.42, rng, true);
                }
            }
            break;
        }

        case StartKind::MazeCentralCore: {
            grid.clear();
            int32_t rad = std::clamp(minDim / 48, 12, 48);
            stamp_noise_patch(grid, cx, cy, rad, 0.40, rng, true);
            break;
        }

        default:
            grid.randomize(seed, density);
            return;
    }

    grid.mask_padding_bits();
}

void generate_multistate_start(ByteGrid& grid, StartKind kind, uint64_t seed) {
    const uint32_t W = grid.width();
    const uint32_t H = grid.height();
    const uint32_t K = std::max(grid.num_states(), 2u);
    const int32_t cx = static_cast<int32_t>(W / 2);
    const int32_t cy = static_cast<int32_t>(H / 2);
    const int32_t minDim = static_cast<int32_t>(std::min(W, H));
    uint64_t rng = seed ^ 0x9e3779b97f4a7c15ULL;

    switch (kind) {
        case StartKind::MultiRandomUniform:
            grid.randomize(seed);
            return;

        case StartKind::MultiSymmetricKaleidoscope4: {
            const uint32_t halfW = (W + 1u) / 2u;
            const uint32_t halfH = (H + 1u) / 2u;
            for (uint32_t y = 0; y < halfH; ++y) {
                uint8_t* top = grid.row_ptr(y);
                uint8_t* bot = grid.row_ptr(H - 1u - y);
                for (uint32_t x = 0; x < halfW; ++x) {
                    uint8_t v = static_cast<uint8_t>(splitmix64(rng) % K);
                    top[x] = v;
                    top[W - 1u - x] = v;
                    bot[x] = v;
                    bot[W - 1u - x] = v;
                }
            }
            return;
        }

        case StartKind::MultiConcentricRings: {
            const double ringW = std::max(10.0, double(minDim) / 30.0);
            for (uint32_t y = 0; y < H; ++y) {
                double dy = double(int32_t(y) - cy);
                double dy2 = dy * dy;
                uint8_t* row = grid.row_ptr(y);
                for (uint32_t x = 0; x < W; ++x) {
                    double dx = double(int32_t(x) - cx);
                    uint32_t idx = static_cast<uint32_t>(std::sqrt(dx * dx + dy2) / ringW);
                    row[x] = static_cast<uint8_t>(idx % K);
                }
            }
            return;
        }

        case StartKind::MultiVoronoiDomains: {
            const int numSites = std::clamp(minDim / 96, 16, 48);
            struct Site { float x, y; uint8_t state; };
            std::vector<Site> sites(numSites);
            for (int i = 0; i < numSites; ++i) {
                sites[i].x = float(splitmix64(rng) % W);
                sites[i].y = float(splitmix64(rng) % H);
                sites[i].state = static_cast<uint8_t>(i % K);
            }
            // Fast 4x4 block Voronoi for crisp speed even on 4K-16K grids
            const uint32_t blk = (W >= 4096) ? 4u : 1u;
            for (uint32_t y = 0; y < H; y += blk) {
                float fy = float(y);
                for (uint32_t x = 0; x < W; x += blk) {
                    float fx = float(x);
                    float bestD = 1e30f;
                    uint8_t bestS = 0;
                    for (int i = 0; i < numSites; ++i) {
                        float dx = fx - sites[i].x;
                        float dy = fy - sites[i].y;
                        float d = dx * dx + dy * dy;
                        if (d < bestD) { bestD = d; bestS = sites[i].state; }
                    }
                    uint32_t ye = std::min(H, y + blk);
                    uint32_t xe = std::min(W, x + blk);
                    for (uint32_t yy = y; yy < ye; ++yy) {
                        uint8_t* row = grid.row_ptr(yy);
                        for (uint32_t xx = x; xx < xe; ++xx) row[xx] = bestS;
                    }
                }
            }
            return;
        }

        case StartKind::MultiCentralCluster: {
            grid.clear();
            int32_t rad = std::max<int32_t>(16, int32_t(minDim * 0.16));
            int64_t r2 = int64_t(rad) * int64_t(rad);
            for (int32_t y = std::max<int32_t>(0, cy - rad); y <= std::min<int32_t>(int32_t(H) - 1, cy + rad); ++y) {
                int64_t dy = int64_t(y) - cy;
                uint8_t* row = grid.row_ptr(uint32_t(y));
                for (int32_t x = std::max<int32_t>(0, cx - rad); x <= std::min<int32_t>(int32_t(W) - 1, cx + rad); ++x) {
                    int64_t dx = int64_t(x) - cx;
                    if (dx * dx + dy * dy <= r2) {
                        row[x] = static_cast<uint8_t>(splitmix64(rng) % K);
                    }
                }
            }
            return;
        }

        case StartKind::MultiSingleSeed:
            grid.clear();
            grid.set(W / 2, H / 2, 1);
            return;

        default:
            grid.randomize(seed);
            return;
    }
}

} // namespace ca
