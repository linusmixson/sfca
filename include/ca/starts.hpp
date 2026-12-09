// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#pragma once

#include "ca/grid.hpp"
#include "ca/rule.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ca {

enum class StartKind : uint32_t {
    // Universal binary starts
    RandomSoup,
    SymmetricKaleidoscope4,
    CentralSoupDisk,
    SingleCenterSeed,
    CenterCrossEmblem,
    ConcentricPhaseRings,
    PhaseContinents,
    WavyPhaseStripes,
    NucleationLattice,
    NucleationRing,
    FractalConstellation,

    // Conway's Game of Life (224 / B3/S23)
    GoLGosperGunFleet,
    GoLMethuselahArchipelago,
    GoLSpaceshipPufferArmada,
    GoLPulsarCrystalDefect,
    GoLSingleGosperGun,

    // HighLife (B36/S23)
    HighLifeReplicatorArray,
    HighLifeSingleReplicator,

    // Seeds (B2/S)
    SeedsPhotonColliderRing,
    SeedsCentralSparks,
    SeedsSparseDust,

    // Maze (B3/S12345)
    MazeCitadels,
    MazeCentralCore,

    // Multi-state (k > 2) starts
    MultiRandomUniform,
    MultiSymmetricKaleidoscope4,
    MultiConcentricRings,
    MultiVoronoiDomains,
    MultiCentralCluster,
    MultiSingleSeed
};

struct StartPreset {
    StartKind kind;
    std::string name;
    std::string description;
    double suggested_density = 0.35; // >0 overrides default density if relevant
    bool prefer_center_zoom = false; // If true & grid huge, gently frame the center motif
};

// Returns curated & board-scaled procedural starting points tailored to `rule`.
// Works for iconic rules (matched by canonical 512-bit hash!) AND arbitrary Wolfram rules.
std::vector<StartPreset> get_starting_points_for_rule(const Rule& rule);

// Procedurally generate a binary starting configuration scaled to `grid.width() x grid.height()`.
void generate_binary_start(BitGrid& grid, StartKind kind, uint64_t seed, double density);

// Procedurally generate a multi-state (k > 2) starting configuration scaled to `grid.width() x grid.height()`.
void generate_multistate_start(ByteGrid& grid, StartKind kind, uint64_t seed);

} // namespace ca
