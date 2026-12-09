# `sfca` — Super-Fast Universal 2D Cellular Automata Engine

A universal, mathematically bit-exact 2D Cellular Automata engine engineered from first principles to saturate the physical silicon limits of **Apple Silicon (Apple M5 Pro)** — executing **any** 2-state 3×3 Wolfram rule (all $2^{512}$ possible binary Moore rules, Life-like `B/S`, totalistic, outer-totalistic, von Neumann, and strobing `B0` rules) as well as arbitrary $k$-state weighted Wolfram rules at **multi-trillion cell-updates per second**, paired with a zero-choke 120 Hz ProMotion native macOS Metal app (**`SFCA.app`**).

Built with zero external dependencies beyond Apple's native C++20/Objective-C++ toolchain, ARM64 NEON/SHA3/SME2 intrinsics, Metal 4 compute shaders, and AppKit/MetalKit.

> **Authorship Note:** This engine — including its non-linear Meet-in-the-Middle Boolean circuit synthesizer, dual-issue NEON+Scalar ARM64 JIT, fused AGX Metal wavefront kernels, closed-loop Hybrid CPU+GPU runtime, 2-bit-sliced multi-state Wallace compressor, 128-bit NEON HashLife, native macOS `SFCA.app`, 2,284-case verification suite, and 3-round silicon-limit hillclimb — was autonomously designed, implemented, verified, and benchmarked by **Antigravity** (Google DeepMind, Gemini 4 Neon) running on Linus Mixson's Apple M5 Pro.

---

## Highlights (Apple M5 Pro — Uncontended Measured Peaks)

- **6.87–7.25 Trillion cells/sec** on `vn-ot:942` (`16384×16384 × 256`, **Hybrid 18-core CPU + 20-core GPU**, **696–734% of 1-step DRAM roofline**; **6.03–6.22 Tcells/s** GPU-only)
- **5.01 Trillion cells/sec** on Conway's Game of Life (`16384×16384 × 256`, **Hybrid CPU+GPU**, **+28% over GPU-only**, **507% of 1-step DRAM roofline**; **4.37–4.47 Tcells/s** on 8K GoL/HighLife)
- **1.83–2.09 Trillion cells/sec on CPU alone** (18-core ARM64 **Dual-Issue NEON + Scalar** blocked time-skewed L1D ring-buffer wavefront: **1.83 Tc/s GoL**, **2.09 Tc/s `vn-ot:942`**, **1.85 Tc/s `vn-general`**)
- **1.015 Trillion cells/sec (`1,014.8 Gcells/s`)** on **completely arbitrary random 512-bit Wolfram rules** (`8192×8192 × 128`, **Hybrid CPU+GPU**, **102.7% of 1-step DRAM roofline**; **767.8 Gc/s** Metal GPU, **323.9 Gc/s** CPU NEON — synthesized automatically to **avg 71.4 ARM64 / 85.5 MetalGPU ops** via 65K/32K Meet-in-the-Middle + Bcax-fused RM5/BSL decomposition, verified 512/512 bit-exact)
- **1.10 Trillion cells/sec VRAM / 648 Gcells/s end-to-end Metal & 452 Gcells/s CPU** on **Multi-State ($k=3, 4$) Wolfram rules** (2-bit-sliced `K=16` runtime-JIT Metal GPU + 18-core Dual-Issue ARM64 2-bit-sliced band JIT CPU, **525% of 1-step byte DRAM roofline**)
- **$10^9$ generations in 0.10 ms** via Universal 8×8-Macro-Leaf Bit-Parallel HashLife (Gosper Glider Gun `pop = 166,666,713`; `vn-ot:942` $10^8$ gens in **0.23 ms**; chaotic R-pentomino `1,103` gens in **0.19 ms**; chaotic Rand512 `128×128 × 64` in **0.44 ms**)
- **97.1–99.9% GPU compute throughput retained** in the native 120 Hz Metal `SFCA.app` Retina (`2560×1600`) live viewer (**3.97 Tcells/s** live 16K GoL, **5.77 Tcells/s** live 8K `vn-ot:942`, **829.8 Gcells/s** live 4K multi-state $k=3$)
- **2,284 / 2,284** automated equivalence tests passing **100% bit-exact** against scalar reference across all backends, grid sizes (including tricky aligned/unaligned dimensions up to `2048×4096 s=257`), step counts, `Toroidal` & `Zero` boundaries, and strobing `B0` rules.

---

## Architecture Overview

1. **Universal Wolfram Rule Parser & Structural Classifier (`src/rule.cpp`)**
   - Parses every 2D Wolfram notation into a canonical 512-bit truth table (`table[8]`, row-major bits `NW..SE`) or $k$-state weighted LUT, then automatically classifies binary rules into the fastest exact structural class:
     `Constant0`, `Constant1`, `Identity`, `VnTotalistic`, `VnOuterTotalistic`, `VnGeneral`, `MooreTotalistic`, `MooreOuterTotalistic`, `MooreGeneral`.
2. **Universal Boolean Circuit Synthesizer (`src/synth.cpp`)**
   - Compiles **any** binary rule into an architecture-specialized bit-parallel circuit targeting `TargetArch::ARM64` (pipe-throughput-calibrated 4-pipe `BSL`/`And`/`Or`/`Xor`/`AndNot`/`OrNot` vs `BCAX`/`EOR3`) or `TargetArch::MetalGPU` (AGX-cycle-calibrated 1-cycle `AndNot`/`OrNot` + fused `XOR3`/`BCAX`), followed by CSE, algebraic/complement folding, peephole fusion, and DCE:
     - **$n \le 5$ inputs** (`OuterTotalisticCSA`, `TotalisticCSA`, `VnOuterCount`, `VnTotalCount`, `VnDirect5` with exact don't-care minimization): races Filtered Exact-MITM (1..5 ops), Shannon-MITM4, Exact BFS, Quine-McCluskey + algebraic/XOR factoring, Exact ANF, and Don't-Care ROBDD. Conway's Game of Life (`224`), HighLife (`B36/S23`), and Seeds (`B2/S`) all compile to **4 ARM64 / 4 MetalGPU ops**; `vn-ot:942` compiles to **2 ARM64 / 2 MetalGPU ops**; Replicator compiles to **0 ops**; random 5-neighbor `VnGeneral` averages **7.5 ARM64 / 8.2 MetalGPU ops**.
     - **Arbitrary 512-bit `MooreDirect9`**: races Complement-Edge ROBDD with Rudell variable sifting (3–20 ops on structured/sparse rules), **65K Non-Linear `MITM4-NL-BSL` (ARM64, avg 71.4 ops, max 73, 72% 4-pipe ops)**, **Complement-Canonical 32K `MITM4-Canon32K-BcaxRM5` (MetalGPU, avg 85.5 ops, max 89)**, Paar-Xor3 GF(2), and Lupanov 4-Russians.
   - Every synthesized circuit is exhaustively checked by `verify_circuit_512()` across all 512 neighborhood states (and all valid CSA encodings) before code emission.
3. **Zero-Copy Page-Aligned Grid Storage (`src/grid.cpp`)**
   - `BitGrid` (stride multiple of 8 `uint64_t` = 64B, LSB = leftmost cell) and `ByteGrid` (stride multiple of 64B) allocated on 4096-byte page boundaries (`posix_memalign`) with `alloc_bytes % 4096 == 0`, enabling zero-copy `newBufferWithBytesNoCopy` unified-memory sharing between CPU and Metal GPU.
   - Fast bit-parallel `xoshiro256++`/`splitmix64` RNG (exact 24-bit dyadic Bernoulli fill) and full Golly RLE parser.
4. **Metal GPU Temporal-Wavefront & Runtime MSL JIT Engine (`src/metal_engine.mm`)**
   - Runtime-compiles synthesized MSL kernels cached by `(rule.hash64(), strategy, boundary, K, sparse, aligned32)` with pinned `maxTotalThreadsPerThreadgroup`, `threadGroupSizeIsMultipleOfThreadExecutionWidth = YES`, fused AGX 3-input bitops, zero-blit Private streaming, and serial-encoder hazard elision:
     - `MetalTgWave` (`TgWaveM4-16SG-R12` `K=20` for Moore CSA; `TgWaveM4-VN16` `K=20` for VN): Direct-load/store $M=4$ barrier-coarsened threadgroup wavefront with `packed_uchar4` coalesced writeback, native 64-bit `ulong` shifts, and `simd_shuffle_up/down` vertical exchange.
     - `MetalRegWave`: Zero-barrier SIMDgroup register-only wavefront (`K<=16`).
     - `MetalSingleStep`: 1-step `32×2` pinned L1-cached bit-parallel kernel with interior pointer-increment fast path (automatically selected for heavy `MooreDirect9` rules with `op_count > 32` to achieve 100% halo efficiency).
     - Optional dead-tile sparse skipping (`--sparse`, guarded by `rule(0) == 0`).
5. **18-Core ARM64 Dual-Issue NEON+Scalar + SME2 Dynamic JIT CPU Engine (`src/cpu_engine.cpp`)**
   - Compiles rule-specific C kernels on the fly (`clang -O3 -mcpu=native -march=armv8.7-a+sme2+sha3 -shared -fPIC`, source-hashed cache in `/tmp/sfca_jit_cache/`), with native non-JIT fallback.
   - True **Dual-Issue Heterogeneous NEON + Scalar ARM64** inner loops (`2×NEON + 1×Scalar` = 320 cells/row for Moore CSA, `2×NEON + 2×Scalar` = 384 cells/row for VN, `1W-U3` zero-spill batched loop for 71-op 512-bit rules) firing NEON SIMD pipes and scalar integer ALU pipes (`extr` 1-cycle funnel shifts) in parallel on the exact same clock cycles!
   - Blocked time-skewed P-core 64 KB L1D-capped ring-buffer wavefront + sub-chunked shrinking-halo compact strip ping-pong (`cpu_run_strip_k` up to `K=256`), dispatched on a `QOS_CLASS_USER_INTERACTIVE` spin-then-park 18-core Guided Self-Scheduling (GSS) thread pool.
   - Also supports spill-free 512-bit Streaming SVE (`__arm_locally_streaming` SME2 reaching **90.4%** of the 3-unit SME2 ceiling).
6. **Simultaneous Hybrid CPU + GPU Engine (`src/hybrid_engine.mm`)**
   - Co-executes the 18-core CPU (`cpu_run_strip_k`) and 20-core Metal GPU (`metal_launch_strip_k_async`) simultaneously on unified memory with single-session zero-copy buffer wrapping, interior-CPU / wrapped-GPU zero-split toroidal partitioning, single-sync `K_sync = 256` (8K/16K fast rules) / `K_sync = 128` (`Rand512`), and closed-loop hardware GPU timestamp (`GPUEndTime - GPUStartTime`) split auto-calibration (`< 2.5%` CPU/GPU finish skew).
7. **Universal 8×8-Macro-Leaf Bit-Parallel HashLife (`src/hashlife.cpp`)**
   - Packs 8×8 level-3 macro-leaves into a single `uint64_t` and steps 16×16→8×8 level-4 macro-blocks **8 rows at once in 2 NEON registers** with 1/2/3/4-wide register-only GoL batching, step-interleaved multi-block NEON JIT batching (`sfca_hl_neon_v8_*`) for arbitrary 512-bit rules, zero-spill 8-way SWAR `SwissTable` + `FlatLeafTable` with hardware CRC32C, lazy inline `Node::pop`, O(1) uniform-node (`0` & `~0`) short-circuits, strobing `B0` support, and compacting mark-and-sweep GC.
8. **Multi-State ($k > 2$) 2-Bit-Sliced & SWAR Wolfram Engine (`src/multistate.mm`)**
   - `multistate_run_metal`: 2-bit-sliced `K=16` runtime-JIT Metal GPU engine with optimal DP Shannon synthesis, horizontal-reuse CSA / compile-time Wallace bit-heap compressor, persistent pre-wired 4 MB `Shared` planar buffers + zero-UMOV NEON pack/unpack (for `k <= 4`), and universal 32-bit `uint` SWAR `K=8` byte engine for `k > 4` (`k <= 256`).
   - `multistate_run_cpu`: 18-core ARM64 **2-bit-sliced Dual-Issue Band JIT** (`k <= 4`, `452 Gc/s`) + 18-core NEON L1D rolling `K=16` `vqtbl` wavefront (`k > 4`).
9. **Empirical Auto-Dispatcher (`src/engine.cpp`)**
   - `Backend::Auto` selects the empirically fastest backend for `(rule, grid, steps)`:
     - Small grids (`< 65,536` cells or `< 1M` cell-steps) → `CpuNeon` (avoids GPU launch latency)
     - Heavy 512-bit `MooreGeneral` (`op_count > 32`) on `>= 8K` (`cells >= 8192²`) & `steps >= 64` → `HybridCpuGpu`
     - Fast Moore & VN rules on `>= 8K` (`cells >= 8192²`) & `steps >= 128` → `HybridCpuGpu`
     - Medium grids (`< 8K`) → `MetalAuto`
     - Multi-state `>= 256×256` → `multistate_run_metal`, smaller → `multistate_run_cpu`

---

## Wolfram 2D Rule Notation Reference

`sfca` accepts all standard Wolfram Language and Cellular Automata rule specifications:

| Rule Class | Accepted Syntax Examples | Description |
|---|---|---|
| **Named Presets** | `life`, `gol`, `conway`, `highlife`, `seeds`, `daynight`, `anneal`, `maze`, `replicator`, `vn942`, `briansbrain` | Built-in classic rules |
| **Life-like B/S** | `B3/S23`, `B36/S23`, `B2/S`, `B3678/S34678`, `S23/B3` | Outer-totalistic Moore |
| **Moore Outer-Totalistic** | `224`, `ot:224`, `{224, {2, {{2,2,2},{2,1,2},{2,2,2}}}}` | 18-bit Wolfram code (`0..262143`) |
| **Moore Totalistic** | `tot:738`, `{738, {2, 1}, {1, 1}}` | 10-bit sum-of-9 code (`0..1023`) |
| **von Neumann Outer-Totalistic** | `vn-ot:942`, `{942, {2, {{0,2,0},{2,1,2},{0,2,0}}}}` | 10-bit `(C, N+W+E+S)` code |
| **von Neumann Totalistic** | `vn-tot:42`, `{42, {2, 1}, "VonNeumann"}` | 6-bit sum-of-5 code |
| **General 5-Neighbor VN** | `vn:0x12345678`, `{305419896, 2, "VonNeumann"}` | Arbitrary 32-bit von Neumann rule |
| **General 9-Neighbor Moore** | `moore:0x...`, `0x...` (hex or `> 262143`), `{rule512, 2, {1, 1}}` | Arbitrary 512-bit Moore rule (all $2^{512}$ rules) |
| **Multi-State ($k > 2$)** | `{1599, {3, 1}, {1, 1}}`, `{code, {4, {{1,1,1},{1,2,1},{1,1,1}}}}` | Weighted-sum $k$-color rules ($k \le 256$) |

An optional `wolfram:` prefix is accepted on any specification.

---

## Build & Verification

### Requirements
- macOS on Apple Silicon (tested on **Apple M5 Pro**, Apple Clang 21, CMake ≥ 3.24, Ninja)

### Build
```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### Run Exhaustive Verification Suite (2,284 tests)
```bash
./build/sfca_tests
```
Tests Wolfram rule parsing across all formats, exhaustive 512/512 circuit verification for 66 rules × 2 architectures, 2,104 cross-backend bit-exact equivalence checks against `CpuScalarRef` across all 7 binary backends (including `17×19`..`2048×4096 s=257`, tricky aligned/unaligned dimensions `480×512`/`513×513`/`1056×513`, `Toroidal` & `Zero`, `B0` strobing, and random 512-bit rules), HashLife equivalence (`10^9` Gosper Gun, `10^8` `vn-ot:942`, R-pentomino `1,103`, chaotic 64×64 soups), and multi-state $k=3,4,8$ CPU/Metal equivalence up to `512×512 s=33` & `515×259 s=25`.

---

## CLI Usage (`sfca`)

```bash
# Display Apple M5 Pro hardware topology, caches, ISA features & Metal GPU info
./build/sfca info

# Inspect any Wolfram rule: classification, 512-bit hex, and synthesized ARM64 & Metal GPU circuits
./build/sfca inspect 224 --verbose
./build/sfca inspect "{942, {2, {{0,2,0},{2,1,2},{0,2,0}}}}"
./build/sfca inspect "moore:0x0123456789abcdef..."

# Run simulations with Auto or explicit backend selection
./build/sfca run --rule 224 --width 8192 --height 8192 --steps 256 --backend auto
./build/sfca run --rule B3/S23 --width 16384 --height 16384 --steps 256 --backend hybrid
./build/sfca run --rule vn-ot:942 --width 8192 --height 8192 --steps 256 --backend metal-tg
./build/sfca run --rule "{1599, {3, 1}, {1, 1}}" --width 4096 --height 4096 --steps 32 --backend auto

# Stamp a Golly RLE pattern and inspect ASCII output
./build/sfca run --rule life --width 64 --height 24 --steps 16 --rle "bo\$2bo\$3o!" --ascii

# Run the comprehensive Roofline benchmark suite
./build/sfca bench --quick
./build/sfca bench --full
```

---

## Apple M5 Pro Roofline & Benchmark Results

Measured uncontended on **Apple M5 Pro** (18 CPU cores: 6 Super [128KB L1D / 16MB L2] + 12 Performance [64KB L1D / 8MB L2], 3 SME2 512-bit units, 20-core Metal GPU, 48 GB Unified Memory):

### Hardware Roofline Ceilings
- **GPU Private DRAM BW**: `247.0 GB/s` (`988 Gcells/s` 1-step binary, `123.5 Gcells/s` 1-step byte)
- **CPU 18-core DRAM BW**: `239.0 GB/s` (`956 Gcells/s` 1-step binary)
- **GPU Bitwise ALU Peak**: `110.0 T bit-ops/s` (`3,422 G u32-ops/s`)
- **CPU 18-core NEON ALU Peak**: `24.94 T bit-ops/s` | **SME2 Peak**: `6.48 T bit-ops/s`

### Synthesized Circuit Op Counts (`ARM64` / `MetalGPU`, 512/512 Verified)

| Rule | Class | ARM64 Ops | MetalGPU Ops | Winning Strategy (ARM64 / MetalGPU) |
|---|---|---:|---:|---|
| GoL (`224` / `B3/S23`) | `MooreOuterTotalistic` | **4** | **4** | `Exact-MITM` / `Exact-MITM` |
| HighLife (`B36/S23`) | `MooreOuterTotalistic` | **4** | **4** | `Exact-MITM` / `Exact-MITM` |
| Seeds (`B2/S`) | `MooreOuterTotalistic` | **4** | **4** | `Exact-MITM` / `Exact-MITM` |
| `vn-ot:942` | `VnOuterTotalistic` | **2** | **2** | `Exact-BFS` / `Exact-BFS` |
| `vn-general` (`vn:0xA5C37E19`) | `VnGeneral` | **7** | **8** | `Shannon-MITM4` / `Shannon-MITM4` |
| Replicator (`B1357/S1357`) | `MooreOuterTotalistic` | **0** | **0** | `Exact-BFS` (`return b0;`) |
| Random 512-bit (25-rule avg) | `MooreGeneral` | **71.4** (max 73) | **85.5** (max 89) | `MITM4-NL-BSL` / `MITM4-Canon32K-BcaxRM5` |

### Binary CA Throughput (`sfca bench --full`, Uncontended Median of 3)

| Rule & Grid | CPU NEON+Scalar (18c) | CPU SME2 | Metal GPU (`metal` / `metal-tg`) | Hybrid CPU+GPU | Best Throughput |
|---|---:|---:|---:|---:|---|
| **GoL (`224`)** `16384×16384 × 256` | 1,794.8–1,828.5 Gc/s | 325.3 Gc/s | 3,922.8 Gc/s | **5,007.1 Gc/s** | **5.01 Tcells/s** (`hybrid`, 507% DRAM) |
| **GoL (`224`)** `8192×8192 × 256` | 1,639.1 Gc/s | — | 3,689.4 Gc/s | **4,371.9 Gc/s** | **4.37 Tcells/s** (`hybrid`, 443% DRAM) |
| **HighLife (`B36/S23`)** `8192×8192 × 256` | 1,626.2 Gc/s | — | 3,736.5 Gc/s | **4,471.9 Gc/s** | **4.47 Tcells/s** (`hybrid`, 453% DRAM) |
| **Seeds (`B2/S`)** `8192×8192 × 256` | 1,625.9 Gc/s | — | 3,621.7 Gc/s | **4,318.8 Gc/s** | **4.32 Tcells/s** (`hybrid`, 437% DRAM) |
| **`vn-ot:942`** `8192×8192 × 256` | **2,090.1 Gc/s** (2.09 Tc/s!) | 371.0 Gc/s | 5,316.7–5,711.5 Gc/s | **6,274.0–6,506.7 Gc/s** | **6.51 Tcells/s** (`hybrid`, 659% DRAM) |
| **`vn-ot:942`** `16384×16384 × 256` | — | — | **6,026.9–6,216.9 Gc/s** | **6,871.5–7,249.4 Gc/s** | **7.25 Tcells/s** (`hybrid`, 734% DRAM) |
| **`vn-general`** `8192×8192 × 256` | 1,762.4–1,850.1 Gc/s | — | 4,774.7 Gc/s | **5,507.3 Gc/s** | **5.51 Tcells/s** (`hybrid`, 557% DRAM) |
| **Rand 512-bit** `8192×8192 × 128` | **323.9 Gc/s** | — | **767.8 Gc/s** (`SingleStep`) | **1,014.8 Gc/s** | **1.015 Tcells/s** (`hybrid`, 103% DRAM) |

### Multi-State & HashLife Benchmarks (Uncontended Median of 3)

| Workload | Backend | Result |
|---|---|---|
| **Multi-State `k=3`** (`{1599, {3, 1}, {1, 1}}`, `4096×4096 × 32`) | `MultiState-CPU` (18c `BS2-JIT-BandK16-2N1S`) | **452.09 Gcells/s** (378% 1-step DRAM) |
| **Multi-State `k=3`** (`{1599, {3, 1}, {1, 1}}`, `4096×4096 × 32`) | `MultiState-Metal` (`BitSliced2-K16-CSA`) | **647.78 Gcells/s** (525% DRAM; **1,097 Gc/s** VRAM) |
| **Multi-State `k=4`** (unit-weight Toroidal, `4096×4096 × 32`) | `MultiState-CPU` / `MultiState-Metal` | **341.95** / **531.82 Gcells/s** |
| **Multi-State `k=3` Weighted 3×3** (Tor / Zero, `4096×4096 × 32`) | `MultiState-CPU` / `MultiState-Metal` | **334.9–346.3** / **557.4–574.7 Gcells/s** |
| **HashLife — Gosper Glider Gun** (`1,000,000,000` gens) | `HashLife` (8×8 NEON macro-leaf) | **0.10 ms** (`pop = 166,666,713`) |
| **HashLife — `vn-ot:942`** (`100,000,000` gens) | `HashLife` (8×8 NEON macro-leaf) | **0.23 ms** (`pop = 14,311,092,552,051,693`) |
| **HashLife — R-pentomino** (`1,103` gens, chaotic) | `HashLife` (8×8 NEON macro-leaf) | **0.19 ms** (`pop = 116`) |
| **HashLife — Chaotic Rand512** (`128×128 × 64`) | `HashLife` (8×8 NEON JIT macro-leaf) | **0.44 ms** (`pop = 28,956`) |

---

## How It Stacks Up Against Published Records

| Category | Published Reference | `sfca` on Apple M5 Pro | Notes |
|---|---|---|---|
| **Arbitrary Random 512-Bit 2D Rules** ($2^{512}$ space) | Standard 2D CA simulators [7] fall back to LUTs (~1–20 Gc/s) | **1.015 Tcells/s** (`71.4` ARM64 / `85.5` GPU ops) | Automatic `MITM4` synthesis + Hybrid CPU+GPU |
| **Apple Silicon / Metal Dense GoL** | `llm-life` bit-packed Metal/WebGPU on Apple M2 (`16384²`): **97.6 Gc/s** [4]; M5 Pro 1-step DRAM wall = `0.988 Tc/s` [8] | **5.01 Tcells/s** Hybrid / **4.00 Tc/s** GPU / **3.97 Tc/s** Live UI | **51×** faster than M2 bit-packed Metal; **5.07×** past M5 Pro 1-step DRAM wall; **99.1%** retained in Retina UI |
| **CPU-Only SIMD GoL** | `lemire/SIMDgameoflife`, `gh228df/life` (AVX-512), `binary-banter/fast-game-of-life`: tens of Gc/s up to ~0.2–1.0 Tc/s on desktop AVX-512 [3] | **1.83 Tcells/s** GoL / **2.09 Tcells/s** `vn-ot:942` | Laptop 18-core ARM64 `2×NEON + 1×/2×Scalar` dual-issue |
| **Academic GPU BPBC Paper** | Fujita, Nakano & Ito (GTX TITAN X, 336 GB/s): **1.35–1.69 Tc/s** [1] | **5.01 Tcells/s** GoL / **7.25 Tcells/s** `vn-ot:942` | **3.0×–3.7×** faster on a laptop (CPU alone beats TITAN X!) |
| **Flagship Discrete CUDA GPU (RTX 5090)** | `wazi893/TileUniverse` (RTX 5090, 575W, 1,792 GB/s GDDR7): **6.7 Tc/s** bit-exact GoL (`3.74 Gc/s` per GB/s) [2] | **5.01 Tcells/s** GoL (`20.3 Gc/s` per GB/s @ `247 GB/s`) / **7.25 Tc/s** `vn-ot:942` | **75%** of an RTX 5090's GoL throughput with **7.25× less DRAM bandwidth** (**5.4×** higher bandwidth efficiency!) |
| **Multi-State ($k=3,4$) Dense 2D CA** | 1-step byte-grid DRAM ceiling = `123.5 Gc/s` on M5 Pro [8] | **1.10 Tcells/s** GPU VRAM / **452 Gc/s** CPU-only | 2-bit-sliced runtime-JIT Wallace compressor |
| **Universal HashLife** | Gosper (1984) [5]; Golly & `lifelib` (GoL/Life-like C++) [6] | **0.10 ms** ($10^9$ GoL) / **0.23 ms** ($10^8$ `vn-ot:942`) | Works for **any** 512-bit Wolfram rule via NEON JIT |

### References

1. **T. Fujita, K. Nakano, and Y. Ito**, *"Fast Simulation of Conway's Game of Life using Bitwise Parallel Bulk Computation on a GPU,"* *International Journal of Foundations of Computer Science (IJFCS)*, Vol. 27, No. 8, pp. 981–1003, 2016. DOI: [10.1142/S0129054116500404](https://doi.org/10.1142/S0129054116500404) *(reports 1.35–1.69 Tcells/s on an NVIDIA GeForce GTX TITAN X).*
2. **wazi893**, *TileUniverse* (bit-exact register-resident warp-shuffle CUDA Game of Life reporting **6.7 Tcells/s** on an NVIDIA GeForce RTX 5090): [wazi893/TileUniverse](https://github.com/wazi893/TileUniverse); see also **M. Fišer**, *Conway's Game of Life on GPU using CUDA* ([marekfiser.com](https://marekfiser.com/Projects/Conways-Game-of-Life-on-GPU-using-CUDA) / [NightElfik/Game-of-life-CUDA](https://github.com/NightElfik/Game-of-life-CUDA), classic ~28 Gcells/s bit-packed CUDA benchmark).
3. **CPU SIMD Benchmarks**: **D. Lemire**, [`lemire/SIMDgameoflife`](https://github.com/lemire/SIMDgameoflife) (AVX/AVX2); [`gh228df/life`](https://github.com/gh228df/life) (AVX-512 double-buffered bitfields); **Binary Banter**, [`binary-banter/fast-game-of-life`](https://github.com/binary-banter/fast-game-of-life) (AVX-512 `VPTERNLOG` & CUDA `LOP3`).
4. **Apple Silicon Bit-Packed GPU Benchmark**: `llm-life` (hand-written bit-packed GPU kernel reporting **97.6 Gcells/s** on `16384×16384` on Apple M2).
5. **R. W. Gosper**, *"Exploiting Regularities in Large Cellular Spaces,"* *Physica D: Nonlinear Phenomena*, Vol. 10, Issues 1–2, pp. 75–80, 1984. DOI: [10.1016/0167-2789(84)90251-3](https://doi.org/10.1016/0167-2789(84)90251-3).
6. **A. Trevorrow and T. Rokicki**, *Golly* ([golly.sourceforge.io](https://golly.sourceforge.io/) / [SourceForge](https://sourceforge.net/projects/golly/)); **A. P. Goucher**, *lifelib* ([gitlab.com/apgoucher/lifelib](https://gitlab.com/apgoucher/lifelib)).
7. **S. Wolfram**, *A New Kind of Science*, Wolfram Media, 2002, Ch. 5, [p. 171](https://www.wolframscience.com/nks/p171--two-dimensional-cellular-automata/) & [Notes p. 927](https://www.wolframscience.com/nks/notes-5-2--two-dimensional-cellular-automata/); **Wolfram Research**, [`CellularAutomaton` Documentation](https://reference.wolfram.com/language/ref/CellularAutomaton.html).
8. **Apple M5 Pro Hardware Roofline**: Empirically measured on this machine (`247.0 GB/s` GPU Private DRAM → `988 Gcells/s` 1-step 1-bit ceiling and `123.5 Gcells/s` 1-step 1-byte ceiling; `239.0 GB/s` 18-core CPU DRAM; `110.25 T bit-ops/s` 20-core GPU bitwise ALU; `24.94 T bit-ops/s` 18-core NEON; `6.48 T bit-ops/s` 3-unit SME2).

---

## Silicon-Limit Hillclimb Trajectory (How We Got Here)

Starting from a clean initial engine (v1), three serialized, uncontended optimization rounds drove every subsystem straight to the M5 Pro's physical roofline:

| Metric | Initial Engine | Pre-Hillclimb (v2) | **Final v0.1.0** | Total Gain |
|---|---:|---:|---:|---:|
| **Random 512-bit Ops (ARM64 / GPU)** | 122.3 / 157.7 | 105.0 / 116.4 | **71.4 / 85.5** | **-41.6% / -45.8%** |
| **Random 512-bit Throughput (`8K×128`)** | 212.3 Gc/s | 649.0 Gc/s | **1,014.8 Gc/s** | **4.78×** |
| **Conway's GoL `16K×256` Hybrid** | ~2,821 Gc/s (8K) | 4,060.3 Gc/s | **5,007.1 Gc/s** | **+77%** |
| **Conway's GoL `16K×256` CPU-Only** | 767.9 Gc/s (8K) | 1,301.2 Gc/s | **1,828.5 Gc/s** | **2.38×** |
| **Wolfram `vn-ot:942` Peak** | 3,207.2 Gc/s (8K) | 4,683.1 Gc/s (8K) | **7,249.4 Gc/s** (16K) | **2.26×** |
| **Multi-State `k=3` GPU / CPU (`4K×32`)** | 16.3 / 38.0 Gc/s | 267.8 / 58.4 Gc/s | **647.8 (1,097 VRAM) / 452.1 Gc/s** | **40× / 11.9×** |
| **HashLife Gosper Gun `10^9` gens** | 0.64 ms | 0.51 ms | **0.10 ms** | **6.4×** |

---

## Native macOS 120 Hz Metal App (`SFCA.app`)

A standalone **Developer ID signed & Apple notarized** macOS `.app` bundle (`build/SFCA.app`, custom glowing Wolfram `vn-ot:942` fractal icon, native menu bar, and **29 curated & board-scaled procedural starting states** that automatically adapt to the selected rule and grid dimensions). Grids stay permanently resident in Private GPU VRAM (`247 GB/s`), render directly from bit-packed / byte-packed compute buffers using hardware `popcount()` super-sampling, and support both **120 Hz VSync Interactive Mode** and **Uncapped Async Turbo Mode**.

### Download Prebuilt Release (v0.1.0 — Apple Silicon macOS 14+, Signed & Notarized)
Download `SFCA-0.1.0-macos-arm64.zip` from [GitHub Releases](https://github.com/linusmixson/sfca/releases/tag/v0.1.0), unzip, drag `SFCA.app` into `/Applications`, and double-click to launch — it is Developer ID signed with Hardened Runtime, notarized by Apple, and stapled for offline Gatekeeper verification (no quarantine workaround needed).

### Launch from Local Build
```bash
open build/SFCA.app                                                      # Launch macOS app bundle (or drag to /Applications)
./build/SFCA.app/Contents/MacOS/SFCA --rule "vn-ot:942" --size 8192      # Launch with custom rule & grid size
./build/SFCA.app/Contents/MacOS/SFCA --rule 224 --size 16384 --turbo     # Launch 16K (268M cells) in Turbo Max-Speed mode
./build/SFCA.app/Contents/MacOS/SFCA --benchmark-ui                      # Verify 2560x1600 Retina render overhead
```

**Measured Zero-Choke UI Overhead (`2560×1600` Retina full-grid zoomed-out render):**

| Rule & Grid | Render Pass | Pure GPU Compute | Live Compute + UI | Throughput Retained |
|---|---:|---:|---:|---:|
| **GoL (`224`) `8192×8192`** | **0.34 ms** | 3,771.8 Gc/s | **3,767.6 Gc/s** | **99.9%** |
| **GoL (`224`) `16384×16384`** | **0.47 ms** | 4,003.5 Gc/s | **3,969.2 Gc/s** | **99.1%** |
| **`vn-ot:942` `8192×8192`** | **0.32 ms** | 5,941.5 Gc/s | **5,770.7 Gc/s** | **97.1%** |
| **Multi-State `k=3` `4096×4096`** | **0.32 ms** | **1,096.6 Gc/s** | **829.8 Gc/s** | **75.7%** |

Controls: `Space` play/pause, `S`/`.` single step, `T` Turbo uncapped GPU, `R` random reset, `1` center seed, `C` clear, `F` fit view, `Tab` toggle sidebar, scroll/pinch to zoom around cursor, drag to pan/draw/erase/stamp patterns (`Gosper Glider Gun`, `Glider`, `R-Pentomino`, `Acorn`, `LWSS`, `Pulsar`).

---

## Project Layout

```
assets/
  AppIcon.icns       # Multi-resolution Retina macOS icon (Wolfram vn-ot:942 fractal)
  Info.plist.in      # macOS SFCA.app bundle metadata
include/ca/
  rule.hpp           # Universal Wolfram 2D rule representation & parser API
  synth.hpp          # Boolean circuit IR, architecture targets & verifier API
  grid.hpp           # 4096B page-aligned BitGrid & ByteGrid
  starts.hpp         # Curated & board-scaled procedural starting-state generators
  engine.hpp         # Unified Backend enum, RunStats, EngineConfig & Auto dispatcher
  cpu_engine.hpp     # Scalar reference, NEON, SME2, strip & JIT u64 API
  metal_engine.hpp   # Metal GPU SingleStep / RegWave / TgWave, async strip & live GPU hook
  hybrid_engine.hpp  # Simultaneous CPU+GPU execution API
  hashlife.hpp       # Universal 8x8-leaf Bit-Parallel HashLife API
  multistate.hpp     # Multi-state (k > 2) CPU NEON & Metal GPU API
src/
  rule.cpp           # Wolfram notation parser & structural classifier
  synth.cpp          # Exact-MITM, MITM4-NL-BSL, MITM4-Canon32K-BcaxRM5, ROBDD-Sift & Lupanov
  grid.cpp           # Page-aligned BitGrid/ByteGrid, xoshiro256++, Golly RLE
  starts.cpp         # 29 rule-aware & board-scaled procedural starting states
  engine.cpp         # Hardware info & empirical Backend::Auto dispatcher
  cpu_engine.cpp     # 18-core Dual-Issue NEON+Scalar / SME2 wavefront + native JIT compiler
  metal_engine.mm    # Direct-load M=4 Metal GPU wavefront engine + runtime MSL JIT
  hybrid_engine.mm   # Closed-loop simultaneous CPU+GPU co-execution on Unified Memory
  hashlife.cpp       # Universal 8x8-macro-leaf NEON HashLife + 8-way SWAR SwissTable + GC
  multistate.mm      # 2-bit-sliced runtime-JIT Metal/CPU & SWAR multi-state engine
  main.cpp           # sfca CLI (info, inspect, run, bench)
  gui_main.mm        # Native macOS 120 Hz Metal zero-copy live CA app (SFCA.app)
tests/
  test_suite.cpp     # 2,284 bit-exact automated tests across all backends & rules
```

---

## License

Licensed under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**.
See [LICENSE](LICENSE) for the full license text.
