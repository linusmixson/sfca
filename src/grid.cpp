// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

#include "ca/grid.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>
#include <utility>

namespace ca {

namespace {

struct Xoshiro256PP {
    uint64_t s[4];

    static inline uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    static inline uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    explicit Xoshiro256PP(uint64_t seed) {
        uint64_t x = seed;
        for (int i = 0; i < 4; ++i) {
            s[i] = splitmix64(x);
        }
    }

    inline uint64_t next() {
        const uint64_t result = rotl(s[0] + s[3], 23) + s[0];
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }
};

inline uint64_t hash_mix(uint64_t h, uint64_t v) {
    v *= 0xbf58476d1ce4e5b9ULL;
    v ^= v >> 31;
    v *= 0x94d049bb133111ebULL;
    h ^= v;
    h = (h << 27) | (h >> 37);
    return h * 5ULL + 0x52dce729ULL;
}

inline void* alloc_page_aligned(size_t bytes) {
    if (bytes == 0) return nullptr;
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 4096, bytes) != 0 || ptr == nullptr) {
        throw std::bad_alloc();
    }
    std::memset(ptr, 0, bytes);
    return ptr;
}

} // namespace

// ============================================================================
// BitGrid
// ============================================================================

BitGrid::BitGrid(uint32_t width, uint32_t height) {
    resize(width, height);
}

BitGrid::~BitGrid() {
    std::free(data_);
    data_ = nullptr;
}

BitGrid::BitGrid(const BitGrid& other) {
    if (other.width_ > 0 && other.height_ > 0 && other.data_ != nullptr) {
        resize(other.width_, other.height_);
        std::memcpy(data_, other.data_, alloc_bytes_);
    }
}

BitGrid& BitGrid::operator=(const BitGrid& other) {
    if (this == &other) return *this;
    if (other.width_ == 0 || other.height_ == 0 || other.data_ == nullptr) {
        resize(0, 0);
        return *this;
    }
    if (width_ != other.width_ || height_ != other.height_ || data_ == nullptr) {
        resize(other.width_, other.height_);
    }
    std::memcpy(data_, other.data_, alloc_bytes_);
    return *this;
}

BitGrid::BitGrid(BitGrid&& other) noexcept
    : width_(other.width_),
      height_(other.height_),
      stride_u64_(other.stride_u64_),
      alloc_bytes_(other.alloc_bytes_),
      data_(other.data_) {
    other.width_ = 0;
    other.height_ = 0;
    other.stride_u64_ = 0;
    other.alloc_bytes_ = 0;
    other.data_ = nullptr;
}

BitGrid& BitGrid::operator=(BitGrid&& other) noexcept {
    if (this == &other) return *this;
    std::free(data_);
    width_ = other.width_;
    height_ = other.height_;
    stride_u64_ = other.stride_u64_;
    alloc_bytes_ = other.alloc_bytes_;
    data_ = other.data_;
    other.width_ = 0;
    other.height_ = 0;
    other.stride_u64_ = 0;
    other.alloc_bytes_ = 0;
    other.data_ = nullptr;
    return *this;
}

void BitGrid::resize(uint32_t width, uint32_t height) {
    std::free(data_);
    data_ = nullptr;
    width_ = 0;
    height_ = 0;
    stride_u64_ = 0;
    alloc_bytes_ = 0;

    if (width == 0 || height == 0) return;

    const uint32_t words_per_row = (width + 63u) / 64u;
    const uint32_t stride = ((words_per_row + 7u) / 8u) * 8u; // multiple of 8 uint64_t (64 bytes)
    const size_t raw_bytes = static_cast<size_t>(height) * static_cast<size_t>(stride) * sizeof(uint64_t);
    const size_t alloc_sz = ((raw_bytes + 4095u) / 4096u) * 4096u; // multiple of 4096 bytes

    data_ = static_cast<uint64_t*>(alloc_page_aligned(alloc_sz));
    width_ = width;
    height_ = height;
    stride_u64_ = stride;
    alloc_bytes_ = alloc_sz;
}

void BitGrid::clear() {
    if (data_ && alloc_bytes_ > 0) {
        std::memset(data_, 0, alloc_bytes_);
    }
}

void BitGrid::fill_ones() {
    if (!data_ || width_ == 0 || height_ == 0) return;
    const uint32_t full_words = width_ >> 6;
    const uint32_t rem_bits = width_ & 63u;
    const uint64_t tail_mask = rem_bits ? ((1ULL << rem_bits) - 1ULL) : 0ULL;
    const uint32_t active_words = full_words + (rem_bits ? 1u : 0u);

    for (uint32_t y = 0; y < height_; ++y) {
        uint64_t* row = row_ptr(y);
        for (uint32_t w = 0; w < full_words; ++w) {
            row[w] = ~0ULL;
        }
        if (rem_bits) {
            row[full_words] = tail_mask;
        }
        for (uint32_t w = active_words; w < stride_u64_; ++w) {
            row[w] = 0ULL;
        }
    }
}

void BitGrid::mask_padding_bits() {
    if (!data_ || width_ == 0 || height_ == 0) return;
    const uint32_t full_words = width_ >> 6;
    const uint32_t rem_bits = width_ & 63u;
    const uint64_t tail_mask = rem_bits ? ((1ULL << rem_bits) - 1ULL) : 0ULL;
    const uint32_t active_words = full_words + (rem_bits ? 1u : 0u);

    for (uint32_t y = 0; y < height_; ++y) {
        uint64_t* row = row_ptr(y);
        if (rem_bits) {
            row[full_words] &= tail_mask;
        }
        for (uint32_t w = active_words; w < stride_u64_; ++w) {
            row[w] = 0ULL;
        }
    }
}

void BitGrid::randomize(uint64_t seed, double density) {
    if (!data_ || width_ == 0 || height_ == 0) return;
    if (density <= 0.0) {
        clear();
        return;
    }
    if (density >= 1.0) {
        fill_ones();
        return;
    }

    const uint32_t active_words = (width_ + 63u) / 64u;
    Xoshiro256PP rng(seed);

    // Exact bit-parallel Bernoulli(p) via binary expansion of p at 24-bit precision.
    // Trailing zeros are stripped, so dyadic densities (0.5, 0.25, 0.75, 0.125, ...) use minimal RNG calls.
    constexpr int kBits = 24;
    constexpr uint32_t kScale = 1u << kBits;
    uint32_t thresh = static_cast<uint32_t>(std::llround(density * static_cast<double>(kScale)));
    if (thresh == 0) {
        clear();
        return;
    }
    if (thresh >= kScale) {
        fill_ones();
        return;
    }

    int lowest_bit = __builtin_ctz(thresh);

    if (lowest_bit == kBits - 1) {
        // Fast path: density == 0.5 (1 RNG call per 64 cells)
        for (uint32_t y = 0; y < height_; ++y) {
            uint64_t* row = row_ptr(y);
            for (uint32_t w = 0; w < active_words; ++w) {
                row[w] = rng.next();
            }
            for (uint32_t w = active_words; w < stride_u64_; ++w) {
                row[w] = 0ULL;
            }
        }
    } else {
        for (uint32_t y = 0; y < height_; ++y) {
            uint64_t* row = row_ptr(y);
            for (uint32_t w = 0; w < active_words; ++w) {
                uint64_t acc = rng.next(); // lowest_bit is always 1 -> acc | 0 = r
                for (int b = lowest_bit + 1; b < kBits; ++b) {
                    uint64_t r = rng.next();
                    if ((thresh >> b) & 1u) {
                        acc |= r;
                    } else {
                        acc &= r;
                    }
                }
                row[w] = acc;
            }
            for (uint32_t w = active_words; w < stride_u64_; ++w) {
                row[w] = 0ULL;
            }
        }
    }

    mask_padding_bits();
}

uint64_t BitGrid::popcount() const {
    if (!data_ || width_ == 0 || height_ == 0) return 0;
    const uint32_t full_words = width_ >> 6;
    const uint32_t rem_bits = width_ & 63u;
    const uint64_t tail_mask = rem_bits ? ((1ULL << rem_bits) - 1ULL) : 0ULL;

    uint64_t total = 0;
    for (uint32_t y = 0; y < height_; ++y) {
        const uint64_t* row = row_ptr(y);
        for (uint32_t w = 0; w < full_words; ++w) {
            total += static_cast<uint64_t>(__builtin_popcountll(row[w]));
        }
        if (rem_bits) {
            total += static_cast<uint64_t>(__builtin_popcountll(row[full_words] & tail_mask));
        }
    }
    return total;
}

uint64_t BitGrid::hash64() const {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    h = hash_mix(h, (static_cast<uint64_t>(width_) << 32) | static_cast<uint64_t>(height_));
    if (!data_ || width_ == 0 || height_ == 0) return h;

    const uint32_t full_words = width_ >> 6;
    const uint32_t rem_bits = width_ & 63u;
    const uint64_t tail_mask = rem_bits ? ((1ULL << rem_bits) - 1ULL) : 0ULL;

    for (uint32_t y = 0; y < height_; ++y) {
        const uint64_t* row = row_ptr(y);
        for (uint32_t w = 0; w < full_words; ++w) {
            h = hash_mix(h, row[w]);
        }
        if (rem_bits) {
            h = hash_mix(h, row[full_words] & tail_mask);
        }
    }
    return h;
}

bool BitGrid::equals(const BitGrid& other) const {
    if (width_ != other.width_ || height_ != other.height_) return false;
    if (width_ == 0 || height_ == 0) return true;

    const uint32_t full_words = width_ >> 6;
    const uint32_t rem_bits = width_ & 63u;
    const uint64_t tail_mask = rem_bits ? ((1ULL << rem_bits) - 1ULL) : 0ULL;

    for (uint32_t y = 0; y < height_; ++y) {
        const uint64_t* r1 = row_ptr(y);
        const uint64_t* r2 = other.row_ptr(y);
        if (full_words > 0 && std::memcmp(r1, r2, static_cast<size_t>(full_words) * sizeof(uint64_t)) != 0) {
            return false;
        }
        if (rem_bits && ((r1[full_words] ^ r2[full_words]) & tail_mask) != 0) {
            return false;
        }
    }
    return true;
}

void BitGrid::stamp_rle(const std::string& rle, int32_t ox, int32_t oy) {
    if (!data_ || width_ == 0 || height_ == 0) return;

    int32_t x = 0;
    int32_t y = 0;
    int32_t run = 0;
    bool has_run = false;

    size_t i = 0;
    const size_t n = rle.size();

    auto skip_to_eol = [&]() {
        while (i < n && rle[i] != '\n') ++i;
        if (i < n && rle[i] == '\n') ++i;
    };

    bool at_line_start = true;
    while (i < n) {
        char c = rle[i];
        if (c == '\r' || c == '\n') {
            at_line_start = true;
            ++i;
            continue;
        }
        if (std::isspace(static_cast<unsigned char>(c))) {
            ++i;
            continue;
        }

        if (at_line_start) {
            // Skip Golly comment lines starting with '#'
            if (c == '#') {
                skip_to_eol();
                continue;
            }
            // Skip header lines like "x = 36, y = 9, rule = B3/S23"
            if (c == 'x' || c == 'X') {
                size_t j = i;
                bool has_eq = false;
                while (j < n && rle[j] != '\n') {
                    if (rle[j] == '=') { has_eq = true; break; }
                    ++j;
                }
                if (has_eq) {
                    skip_to_eol();
                    continue;
                }
            }
            at_line_start = false;
        }

        if (c >= '0' && c <= '9') {
            run = run * 10 + (c - '0');
            has_run = true;
            ++i;
        } else if (c == 'b' || c == '.') {
            int32_t count = has_run ? run : 1;
            x += count;
            run = 0;
            has_run = false;
            ++i;
        } else if (c == 'o' || (c >= 'A' && c <= 'Z')) {
            int32_t count = has_run ? run : 1;
            int64_t gy = static_cast<int64_t>(oy) + y;
            if (gy >= 0 && gy < static_cast<int64_t>(height_)) {
                for (int32_t k = 0; k < count; ++k) {
                    int64_t gx = static_cast<int64_t>(ox) + x + k;
                    if (gx >= 0 && gx < static_cast<int64_t>(width_)) {
                        set(static_cast<uint32_t>(gx), static_cast<uint32_t>(gy), 1);
                    }
                }
            }
            x += count;
            run = 0;
            has_run = false;
            ++i;
        } else if (c == '$') {
            int32_t count = has_run ? run : 1;
            y += count;
            x = 0;
            run = 0;
            has_run = false;
            ++i;
        } else if (c == '!') {
            break;
        } else {
            ++i;
        }
    }
}

void BitGrid::stamp_cells(const std::vector<std::pair<int32_t, int32_t>>& cells, int32_t ox, int32_t oy) {
    if (!data_ || width_ == 0 || height_ == 0) return;
    for (const auto& [dx, dy] : cells) {
        int64_t gx = static_cast<int64_t>(ox) + dx;
        int64_t gy = static_cast<int64_t>(oy) + dy;
        if (gx >= 0 && gx < static_cast<int64_t>(width_) &&
            gy >= 0 && gy < static_cast<int64_t>(height_)) {
            set(static_cast<uint32_t>(gx), static_cast<uint32_t>(gy), 1);
        }
    }
}

std::string BitGrid::to_ascii(uint32_t x0, uint32_t y0, uint32_t w, uint32_t h) const {
    std::string out;
    out.reserve(static_cast<size_t>(h) * (static_cast<size_t>(w) + 1));
    for (uint32_t dy = 0; dy < h; ++dy) {
        uint32_t gy = y0 + dy;
        for (uint32_t dx = 0; dx < w; ++dx) {
            uint32_t gx = x0 + dx;
            if (gx < width_ && gy < height_ && get(gx, gy)) {
                out.push_back('#');
            } else {
                out.push_back('.');
            }
        }
        out.push_back('\n');
    }
    return out;
}

void BitGrid::swap(BitGrid& other) noexcept {
    std::swap(width_, other.width_);
    std::swap(height_, other.height_);
    std::swap(stride_u64_, other.stride_u64_);
    std::swap(alloc_bytes_, other.alloc_bytes_);
    std::swap(data_, other.data_);
}

// ============================================================================
// ByteGrid
// ============================================================================

ByteGrid::ByteGrid(uint32_t width, uint32_t height, uint32_t num_states) {
    resize(width, height, num_states);
}

ByteGrid::~ByteGrid() {
    std::free(data_);
    data_ = nullptr;
}

ByteGrid::ByteGrid(const ByteGrid& other) {
    if (other.width_ > 0 && other.height_ > 0 && other.data_ != nullptr) {
        resize(other.width_, other.height_, other.num_states_);
        std::memcpy(data_, other.data_, alloc_bytes_);
    } else {
        num_states_ = other.num_states_;
    }
}

ByteGrid& ByteGrid::operator=(const ByteGrid& other) {
    if (this == &other) return *this;
    if (other.width_ == 0 || other.height_ == 0 || other.data_ == nullptr) {
        resize(0, 0, other.num_states_);
        return *this;
    }
    if (width_ != other.width_ || height_ != other.height_ || num_states_ != other.num_states_ || data_ == nullptr) {
        resize(other.width_, other.height_, other.num_states_);
    }
    std::memcpy(data_, other.data_, alloc_bytes_);
    return *this;
}

ByteGrid::ByteGrid(ByteGrid&& other) noexcept
    : width_(other.width_),
      height_(other.height_),
      num_states_(other.num_states_),
      stride_(other.stride_),
      alloc_bytes_(other.alloc_bytes_),
      data_(other.data_) {
    other.width_ = 0;
    other.height_ = 0;
    other.num_states_ = 2;
    other.stride_ = 0;
    other.alloc_bytes_ = 0;
    other.data_ = nullptr;
}

ByteGrid& ByteGrid::operator=(ByteGrid&& other) noexcept {
    if (this == &other) return *this;
    std::free(data_);
    width_ = other.width_;
    height_ = other.height_;
    num_states_ = other.num_states_;
    stride_ = other.stride_;
    alloc_bytes_ = other.alloc_bytes_;
    data_ = other.data_;
    other.width_ = 0;
    other.height_ = 0;
    other.num_states_ = 2;
    other.stride_ = 0;
    other.alloc_bytes_ = 0;
    other.data_ = nullptr;
    return *this;
}

void ByteGrid::resize(uint32_t width, uint32_t height, uint32_t num_states) {
    std::free(data_);
    data_ = nullptr;
    width_ = 0;
    height_ = 0;
    num_states_ = std::max(2u, std::min(256u, num_states));
    stride_ = 0;
    alloc_bytes_ = 0;

    if (width == 0 || height == 0) return;

    const uint32_t stride = ((width + 63u) / 64u) * 64u; // multiple of 64 bytes
    const size_t raw_bytes = static_cast<size_t>(height) * static_cast<size_t>(stride);
    const size_t alloc_sz = ((raw_bytes + 4095u) / 4096u) * 4096u; // multiple of 4096 bytes

    data_ = static_cast<uint8_t*>(alloc_page_aligned(alloc_sz));
    width_ = width;
    height_ = height;
    stride_ = stride;
    alloc_bytes_ = alloc_sz;
}

void ByteGrid::clear() {
    if (data_ && alloc_bytes_ > 0) {
        std::memset(data_, 0, alloc_bytes_);
    }
}

void ByteGrid::randomize(uint64_t seed) {
    if (!data_ || width_ == 0 || height_ == 0) return;
    Xoshiro256PP rng(seed);
    const uint32_t k = num_states_;
    const bool is_pow2 = (k & (k - 1u)) == 0;
    const uint32_t mask = k - 1u;

    for (uint32_t y = 0; y < height_; ++y) {
        uint8_t* row = row_ptr(y);
        uint32_t x = 0;
        if (is_pow2) {
            while (x + 8 <= width_) {
                uint64_t r = rng.next();
                for (int b = 0; b < 8; ++b) {
                    row[x + b] = static_cast<uint8_t>((r >> (b * 8)) & mask);
                }
                x += 8;
            }
            while (x < width_) {
                row[x++] = static_cast<uint8_t>(rng.next() & mask);
            }
        } else {
            while (x + 2 <= width_) {
                uint64_t r = rng.next();
                row[x++] = static_cast<uint8_t>((static_cast<uint64_t>(r & 0xFFFFFFFFULL) * k) >> 32);
                row[x++] = static_cast<uint8_t>(((r >> 32) * k) >> 32);
            }
            if (x < width_) {
                row[x++] = static_cast<uint8_t>(((rng.next() >> 32) * k) >> 32);
            }
        }
        if (stride_ > width_) {
            std::memset(row + width_, 0, stride_ - width_);
        }
    }
}

uint64_t ByteGrid::hash64() const {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    h = hash_mix(h, (static_cast<uint64_t>(width_) << 32) | static_cast<uint64_t>(height_));
    h = hash_mix(h, static_cast<uint64_t>(num_states_));
    if (!data_ || width_ == 0 || height_ == 0) return h;

    for (uint32_t y = 0; y < height_; ++y) {
        const uint8_t* row = row_ptr(y);
        uint32_t x = 0;
        while (x + 8 <= width_) {
            uint64_t w = 0;
            std::memcpy(&w, row + x, 8);
            h = hash_mix(h, w);
            x += 8;
        }
        if (x < width_) {
            uint64_t tail = 0;
            std::memcpy(&tail, row + x, width_ - x);
            h = hash_mix(h, tail);
        }
    }
    return h;
}

bool ByteGrid::equals(const ByteGrid& other) const {
    if (width_ != other.width_ || height_ != other.height_ || num_states_ != other.num_states_) {
        return false;
    }
    if (width_ == 0 || height_ == 0) return true;

    for (uint32_t y = 0; y < height_; ++y) {
        if (std::memcmp(row_ptr(y), other.row_ptr(y), width_) != 0) {
            return false;
        }
    }
    return true;
}

void ByteGrid::swap(ByteGrid& other) noexcept {
    std::swap(width_, other.width_);
    std::swap(height_, other.height_);
    std::swap(num_states_, other.num_states_);
    std::swap(stride_, other.stride_);
    std::swap(alloc_bytes_, other.alloc_bytes_);
    std::swap(data_, other.data_);
}

} // namespace ca
