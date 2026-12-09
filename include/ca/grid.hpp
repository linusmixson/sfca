// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace ca {

enum class BoundaryMode {
    Toroidal = 0, // Wrap around in X and Y
    Zero     = 1  // Cells outside grid are 0
};

// Bit-packed 2D binary grid optimized for BOTH CPU (NEON/SME2) and Apple GPU (Metal zero-copy).
// - `data` is allocated on a 4096-byte page boundary, with `alloc_bytes` a multiple of 4096,
//   so Metal can wrap it via `newBufferWithBytesNoCopy` with ZERO memory copy!
// - `stride_u64` is always a multiple of 8 uint64_t words (64 bytes = 512 bits),
//   so every row is 64-byte cache-line aligned, SME2-aligned, NEON-aligned, and GPU uint4-aligned.
// - Bit ordering within a word: cell x is at word `x >> 6`, bit `x & 63` (LSB = leftmost cell).
//   In uint32_t view (little-endian ARM64): cell x is at word32 `x >> 5`, bit `x & 31`.
class BitGrid {
public:
    BitGrid() = default;
    BitGrid(uint32_t width, uint32_t height);
    ~BitGrid();

    BitGrid(const BitGrid& other);
    BitGrid& operator=(const BitGrid& other);
    BitGrid(BitGrid&& other) noexcept;
    BitGrid& operator=(BitGrid&& other) noexcept;

    void resize(uint32_t width, uint32_t height);
    void clear();
    void fill_ones();
    void randomize(uint64_t seed, double density = 0.5);
    void mask_padding_bits(); // Zeroes unused tail bits in each row beyond `width`

    inline uint32_t width() const { return width_; }
    inline uint32_t height() const { return height_; }
    inline uint32_t stride_u64() const { return stride_u64_; }
    inline uint32_t stride_u32() const { return stride_u64_ * 2; }
    inline size_t alloc_bytes() const { return alloc_bytes_; }
    inline uint64_t* data() { return data_; }
    inline const uint64_t* data() const { return data_; }
    inline uint32_t* data_u32() { return reinterpret_cast<uint32_t*>(data_); }
    inline const uint32_t* data_u32() const { return reinterpret_cast<const uint32_t*>(data_); }

    inline uint64_t* row_ptr(uint32_t y) { return data_ + size_t(y) * stride_u64_; }
    inline const uint64_t* row_ptr(uint32_t y) const { return data_ + size_t(y) * stride_u64_; }

    inline uint8_t get(uint32_t x, uint32_t y) const {
        return static_cast<uint8_t>((row_ptr(y)[x >> 6] >> (x & 63)) & 1ULL);
    }
    inline void set(uint32_t x, uint32_t y, uint8_t v) {
        uint64_t& w = row_ptr(y)[x >> 6];
        uint64_t m = 1ULL << (x & 63);
        if (v) w |= m; else w &= ~m;
    }

    uint64_t popcount() const;
    uint64_t hash64() const;
    bool equals(const BitGrid& other) const;

    // Pattern helpers (centered at ox, oy)
    void stamp_rle(const std::string& rle, int32_t ox, int32_t oy);
    void stamp_cells(const std::vector<std::pair<int32_t, int32_t>>& cells, int32_t ox, int32_t oy);
    std::string to_ascii(uint32_t x0, uint32_t y0, uint32_t w, uint32_t h) const;

    void swap(BitGrid& other) noexcept;

private:
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t stride_u64_ = 0;
    size_t alloc_bytes_ = 0;
    uint64_t* data_ = nullptr;
};

// Byte-packed 2D grid for multi-state (k > 2, up to 256 states) Wolfram rules.
// Also 4096-byte page aligned for zero-copy Metal sharing, stride multiple of 64 bytes.
class ByteGrid {
public:
    ByteGrid() = default;
    ByteGrid(uint32_t width, uint32_t height, uint32_t num_states);
    ~ByteGrid();

    ByteGrid(const ByteGrid& other);
    ByteGrid& operator=(const ByteGrid& other);
    ByteGrid(ByteGrid&& other) noexcept;
    ByteGrid& operator=(ByteGrid&& other) noexcept;

    void resize(uint32_t width, uint32_t height, uint32_t num_states);
    void clear();
    void randomize(uint64_t seed);

    inline uint32_t width() const { return width_; }
    inline uint32_t height() const { return height_; }
    inline uint32_t num_states() const { return num_states_; }
    inline uint32_t stride() const { return stride_; }
    inline size_t alloc_bytes() const { return alloc_bytes_; }
    inline uint8_t* data() { return data_; }
    inline const uint8_t* data() const { return data_; }
    inline uint8_t* row_ptr(uint32_t y) { return data_ + size_t(y) * stride_; }
    inline const uint8_t* row_ptr(uint32_t y) const { return data_ + size_t(y) * stride_; }

    inline uint8_t get(uint32_t x, uint32_t y) const { return row_ptr(y)[x]; }
    inline void set(uint32_t x, uint32_t y, uint8_t v) { row_ptr(y)[x] = v; }

    uint64_t hash64() const;
    bool equals(const ByteGrid& other) const;
    void swap(ByteGrid& other) noexcept;

private:
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t num_states_ = 2;
    uint32_t stride_ = 0;
    size_t alloc_bytes_ = 0;
    uint8_t* data_ = nullptr;
};

} // namespace ca
