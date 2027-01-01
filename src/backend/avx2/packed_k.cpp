// K-quants repacked for AVX2. Eight rows are interleaved so that a vector holds 4 neighbouring columns of
// each. It is multiplied with the 4 matching activations of a token, broadcast to all rows, so there is
// nothing to shuffle or to sum up horizontally, one conversion to float serves 8 rows x 32 columns, and
// weights are unpacked once for all tokens of a tile.
#include "backend/avx2/packed.h"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <utility>

namespace eng {

namespace {

constexpr int kRows = 8;  // rows of a group
constexpr int kTile = 4;  // tokens multiplied together
constexpr int kSteps = 8; // vectors of weights per 32 columns

inline __m256i load(const uint8_t* p) {
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(p));
}
inline __m256i mask8(__m256i v, int mask) {
    return _mm256_and_si256(v, _mm256_set1_epi8(static_cast<char>(mask)));
}
inline __m256i or8(__m256i a, __m256i b) {
    return _mm256_or_si256(a, b);
}
// Shifts bytes, if the bits that leave one are masked off before (shl) or after (shr).
template <int N>
inline __m256i shr(__m256i v) {
    return _mm256_srli_epi16(v, N);
}
template <int N>
inline __m256i shl(__m256i v) {
    return _mm256_slli_epi16(v, N);
}
inline __m256i shr(__m256i v, int n) {
    return _mm256_srl_epi16(v, _mm_cvtsi32_si128(n));
}
inline void save(void* p, __m256i v) {
    _mm256_store_si256(static_cast<__m256i*>(p), v);
}
inline __m256i broadcast4(const void* p) {
    int32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return _mm256_set1_epi32(v);
}
inline __m256 load_f16x8(const uint16_t* p) {
    return _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(p)));
}

// a + b, now: left alone, the compiler regroups the long sums below and runs out of registers.
inline __m256i add16(__m256i a, __m256i b) {
    a = _mm256_add_epi16(a, b);
#if defined(__GNUC__)
    __asm__("" : "+x"(a));
#endif
    return a;
}

// Calls fn(0) .. fn(N - 1) without a loop; the argument is a constant for the compiler.
template <typename Fn, int... I>
inline void repeat(Fn&& fn, std::integer_sequence<int, I...>) {
    (fn(std::integral_constant<int, I>{}), ...);
}
template <int N, typename Fn>
inline void repeat(Fn&& fn) {
    repeat(fn, std::make_integer_sequence<int, N>{});
}

// out[i] receives columns 4 i .. 4 i + 3 of the 16 bytes at `offset` in each of 8 rows.
inline void columns(const uint8_t* const* rows, size_t offset, __m256i* out) {
    __m256i v[4];
    for (int i = 0; i < 4; ++i) {
        const auto at = [&](int r) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[r] + offset)); };
        v[i] = _mm256_inserti128_si256(_mm256_castsi128_si256(at(i)), at(i + 4), 1);
    }
    const __m256i lo01 = _mm256_unpacklo_epi32(v[0], v[1]);
    const __m256i hi01 = _mm256_unpackhi_epi32(v[0], v[1]);
    const __m256i lo23 = _mm256_unpacklo_epi32(v[2], v[3]);
    const __m256i hi23 = _mm256_unpackhi_epi32(v[2], v[3]);
    out[0] = _mm256_unpacklo_epi64(lo01, lo23);
    out[1] = _mm256_unpackhi_epi64(lo01, lo23);
    out[2] = _mm256_unpacklo_epi64(hi01, hi23);
    out[3] = _mm256_unpackhi_epi64(hi01, hi23);
}

// The same byte of 4 rows side by side, for the 4 bytes that each row has in a vector of columns().
inline __m256i by_byte(__m256i v) {
    return _mm256_shuffle_epi8(v, _mm256_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
                                                   0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
}

// A format has
//   Group     8 rows x 256 columns
//   weights   unpacks step s: columns 4 s .. 4 s + 3 of a block of 32 for all rows, as unsigned bytes
//   store     packs those of all 8 steps
//   read      gets them from the file: q holds the columns() of 32-byte pieces of the blocks, from kFirst on
//   kFlush    steps whose products fit into 16 bits when added up. A step adds two products of a weight and
//             an activation (-128 .. 127) to every 16-bit lane.
//   scales    the factor of the lanes after a flush
//   kMins     whether there are minimums, and for how many columns each
//   kOffset   without minimums: what has been added to the weights
enum class Mins { None, Each32, Each16 };

// 8 scales and minimums per row, and weights 0 .. 2^Bits - 1.
template <int Bits>
struct MinFormat {
    struct Group {
        uint16_t d[kRows];
        uint16_t dmin[kRows];
        uint8_t scales[8][kRows];
        uint8_t mins[8][kRows];
        uint8_t qs[8][4 * kRows * Bits];
    };
    static constexpr Mins kMins = Mins::Each32;
    static constexpr int kOffset = 0;

    static __m256i scales(const Group& g, int b, int) {
        const __m256i spread = _mm256_setr_epi8(0, -1, 0, -1, 1, -1, 1, -1, 2, -1, 2, -1, 3, -1, 3, -1,
                                                4, -1, 4, -1, 5, -1, 5, -1, 6, -1, 6, -1, 7, -1, 7, -1);
        // Loads 16 bytes for the 8 it needs, because that takes no shuffle; the minimums follow.
        const auto* p = reinterpret_cast<const uint8_t*>(&g) + offsetof(Group, scales) + b * kRows;
        const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(s), spread);
    }

    // See get_scale_min_k4.
    static void store_scales(const uint8_t* const* rows, Group& g) {
        static_assert(offsetof(Q4KBlock, scales) == 4 && offsetof(Q5KBlock, scales) == 4 && offsetof(Group, dmin) == 16);
        __m256i v[4];
        columns(rows, 0, v);
        const __m256i d = _mm256_packus_epi32(_mm256_and_si256(v[0], _mm256_set1_epi32(0xFFFF)), _mm256_srli_epi32(v[0], 16));
        save(g.d, _mm256_permute4x64_epi64(d, 0xD8));
        const auto put = [](uint8_t(*to)[kRows], __m256i four) {
            save(to, _mm256_permutevar8x32_epi32(by_byte(four), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
        };
        put(g.scales, mask8(v[1], 0x3F));
        put(g.mins, mask8(v[2], 0x3F));
        put(g.scales + 4, or8(mask8(v[3], 0x0F), mask8(shr<2>(v[1]), 0x30)));
        put(g.mins + 4, or8(mask8(shr<4>(v[3]), 0x0F), mask8(shr<2>(v[2]), 0x30)));
    }
};

struct Q4K : MinFormat<4> {
    using Block = Q4KBlock;
    static constexpr int kFlush = 8; // 8 * 2 * 15 * 128 = 30720

    static __m256i weights(const uint8_t* q, int s) {
        const __m256i v = load(q + s / 2 * 32);
        return mask8(s % 2 == 0 ? v : shr<4>(v), 0x0F);
    }
    static void store(uint8_t* q, const __m256i* w) {
        for (int i = 0; i < 4; ++i) {
            save(q + i * 32, or8(w[2 * i], shl<4>(w[2 * i + 1])));
        }
    }
    static constexpr size_t kFirst = offsetof(Block, qs);
    static constexpr int kPieces = 4;
    static __m256i read(const __m256i (*q)[kSteps], int b, int s) { return mask8(shr(q[b / 2][s], b % 2 * 4), 0x0F); }
};

// Five vectors hold steps 0 to 4 in their low 5 bits; their high bits hold steps 5, 6 and 7:
//   vector  0        1             2        3             4
//   bits    5: 4..2  5: 1..0, 7:1  6: 4..2  6: 1..0, 7:0  7: 4..2
struct Q5K : MinFormat<5> {
    using Block = Q5KBlock;
    static constexpr int kFlush = 4; // 4 * 2 * 31 * 128 = 31744

    static __m256i weights(const uint8_t* q, int s) {
        if (s < 5) {
            return mask8(load(q + s * 32), 0x1F);
        }
        if (s < 7) {
            q += (s - 5) * 64;
            return shr<3>(or8(mask8(load(q), 0xE0), shr<3>(mask8(load(q + 32), 0xC0))));
        }
        const __m256i mid = shr<1>(mask8(load(q + 32), 0x20));
        const __m256i low = shr<2>(mask8(load(q + 96), 0x20));
        return shr<3>(or8(mask8(load(q + 128), 0xE0), or8(mid, low)));
    }
    static void store(uint8_t* q, const __m256i* w) {
        save(q, or8(w[0], shl<3>(mask8(w[5], 0x1C))));
        save(q + 32, or8(w[1], or8(shl<6>(mask8(w[5], 0x03)), shl<4>(mask8(w[7], 0x02)))));
        save(q + 64, or8(w[2], shl<3>(mask8(w[6], 0x1C))));
        save(q + 96, or8(w[3], or8(shl<6>(mask8(w[6], 0x03)), shl<5>(mask8(w[7], 0x01)))));
        save(q + 128, or8(w[4], shl<3>(mask8(w[7], 0x1C))));
    }
    static constexpr size_t kFirst = offsetof(Block, qh);
    static constexpr int kPieces = 5;
    static __m256i read(const __m256i (*q)[kSteps], int b, int s) {
        return or8(mask8(shr(q[1 + b / 2][s], b % 2 * 4), 0x0F), shl<4>(mask8(shr(q[0][s], b), 0x01)));
    }
};

// Q6_K has 16 signed scales and no minimums. Weights w are stored as v = 31 - w, which is 0 .. 63, and d as -d.
// Three vectors hold steps 0 to 2 in their low 6 bits and step 3 in the high ones; the next three steps 4 to 7.
//
// The products of 4 steps do not fit into 16 bits, but adding them up modulo 2^16 and subtracting
// 31 * (sum of the 8 activations) gives the sum of 8 products -w * x, which does: with w in -32 .. 31 and
// x in -128 .. 127 it is in -32768 .. 32512. (With w itself it could be +32768, hence the sign.)
struct Q6K {
    using Block = Q6KBlock;
    struct Group {
        float d[kRows];
        int8_t scales[8][2 * kRows]; // of two sub-blocks: rows 0-3 of both, then rows 4-7 of both
        uint8_t qs[8][4 * kRows * 6];
    };
    static constexpr Mins kMins = Mins::None;
    static constexpr int kOffset = 31;
    static constexpr int kFlush = 4;

    static __m256i weights(const uint8_t* q, int s) {
        q += s / 4 * 96;
        if (s % 4 < 3) {
            return mask8(load(q + s % 4 * 32), 0x3F);
        }
        const __m256i low = or8(shr<2>(mask8(load(q + 64), 0xC0)), mask8(load(q + 32), 0xC0));
        return shr<2>(or8(shr<2>(low), mask8(load(q), 0xC0)));
    }
    static void store(uint8_t* q, const __m256i* w) {
        for (int i = 0; i < 2; ++i, q += 96, w += 4) {
            save(q, or8(w[0], shl<2>(mask8(w[3], 0x30))));
            save(q + 32, or8(w[1], shl<4>(mask8(w[3], 0x0C))));
            save(q + 64, or8(w[2], shl<6>(mask8(w[3], 0x03))));
        }
    }
    static constexpr size_t kFirst = offsetof(Block, ql);
    static constexpr int kPieces = 6;
    static __m256i read(const __m256i (*q)[kSteps], int b, int s) {
        const int part = b % 4; // see dequantize_row
        const __m256i low = mask8(shr(q[b / 4 * 2 + part % 2][s], part / 2 * 4), 0x0F);
        const __m256i high = mask8(shr(q[4 + b / 4][s], part * 2), 0x03);
        return _mm256_xor_si256(or8(low, shl<4>(high)), _mm256_set1_epi8(0x3F));
    }

    template <typename AnyGroup> // that of Q3_K too
    static __m256i scales(const AnyGroup& g, int b, int half) {
        const __m256i v = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(g.scales[b])));
        return half == 0 ? _mm256_unpacklo_epi16(v, v) : _mm256_unpackhi_epi16(v, v);
    }
    // four[i]: the scales of sub-blocks 4 i .. 4 i + 3.
    static void save_scales(const __m256i* four, int8_t (*scales)[2 * kRows]) {
        for (int i = 0; i < 4; ++i) {
            save(scales[2 * i], _mm256_permute4x64_epi64(by_byte(four[i]), 0xD8));
        }
    }
    // The half floats at `offset` in the blocks.
    static __m256 halves(const uint8_t* const* rows, size_t offset) {
        alignas(16) uint16_t d[kRows];
        for (int r = 0; r < kRows; ++r) {
            std::memcpy(&d[r], rows[r] + offset, sizeof(d[r]));
        }
        return load_f16x8(d);
    }
    static void store_scales(const uint8_t* const* rows, Group& g) {
        __m256i v[4];
        columns(rows, offsetof(Block, scales), v);
        save_scales(v, g.scales);
        _mm256_store_ps(g.d, _mm256_xor_ps(halves(rows, offsetof(Block, d)), _mm256_set1_ps(-0.0f)));
    }
};

// Like Q6_K, but the weights are w + 4, from 0 to 7. Three vectors hold steps 0 to 2 in their bits 0-2 and steps 3 to 5
// in bits 3-5. Steps 6 and 7 have their lower two bits on top of the first and second vector, and the third on the last.
struct Q3K : Q6K {
    using Block = Q3KBlock;
    struct Group {
        float d[kRows];
        int8_t scales[8][2 * kRows];
        uint8_t qs[8][4 * kRows * 3];
    };
    static constexpr int kOffset = 4;

    static __m256i weights(const uint8_t* q, int s) {
        const __m256i v = load(q + s % 3 * 32);
        if (s < 6) {
            return mask8(s < 3 ? v : shr<3>(v), 0x07);
        }
        const __m256i last = load(q + 64);
        return or8(mask8(shr<6>(v), 0x03), mask8(s == 6 ? shr<4>(last) : shr<5>(last), 0x04));
    }
    static void store(uint8_t* q, const __m256i* w) {
        save(q, or8(or8(w[0], shl<3>(w[3])), shl<6>(mask8(w[6], 0x03))));
        save(q + 32, or8(or8(w[1], shl<3>(w[4])), shl<6>(mask8(w[7], 0x03))));
        save(q + 64, or8(or8(w[2], shl<3>(w[5])), or8(shl<4>(mask8(w[6], 0x04)), shl<5>(mask8(w[7], 0x04)))));
    }
    static constexpr size_t kFirst = offsetof(Block, hmask);
    static constexpr int kPieces = 3;
    static __m256i read(const __m256i (*q)[kSteps], int b, int s) {
        return or8(mask8(shr(q[1 + b / 4][s], b % 4 * 2), 0x03), shl<2>(mask8(shr(q[0][s], b), 0x01)));
    }

    static void store_scales(const uint8_t* const* rows, Group& g) {
        uint8_t last[kRows][16]; // what follows the block is none of our business
        const uint8_t* lasts[kRows];
        for (int r = 0; r < kRows; ++r) {
            std::memcpy(last[r], rows[r] + offsetof(Block, scales), sizeof(Block::scales));
            lasts[r] = last[r];
        }
        __m256i v[4];
        columns(lasts, 0, v);
        __m256i four[4];
        for (int i = 0; i < 4; ++i) {
            const __m256i low = mask8(shr(v[i % 2], i / 2 * 4), 0x0F);
            const __m256i high = mask8(shr(v[2], i * 2), 0x03);
            four[i] = _mm256_sub_epi8(or8(low, shl<4>(high)), _mm256_set1_epi8(32));
        }
        save_scales(four, g.scales);
        _mm256_store_ps(g.d, halves(rows, offsetof(Block, d)));
    }
};

// Weights from 0 to 3, four steps to a vector. The bytes of `scales` have the minimum in their upper half.
struct Q2K : Q6K {
    using Block = Q2KBlock;
    struct Group {
        float d[kRows];
        float dmin[kRows];
        int8_t scales[8][2 * kRows];
        uint8_t qs[8][4 * kRows * 2];
    };
    static constexpr Mins kMins = Mins::Each16;

    static __m256i weights(const uint8_t* q, int s) {
        const __m256i v = load(q + s / 4 * 32);
        return mask8(s % 4 == 0 ? v : s % 4 == 1 ? shr<2>(v) : s % 4 == 2 ? shr<4>(v) : shr<6>(v), 0x03);
    }
    static void store(uint8_t* q, const __m256i* w) {
        for (int i = 0; i < 2; ++i, q += 32, w += 4) {
            save(q, or8(or8(w[0], shl<2>(w[1])), or8(shl<4>(w[2]), shl<6>(w[3]))));
        }
    }
    static constexpr size_t kFirst = offsetof(Block, qs);
    static constexpr int kPieces = 2;
    static __m256i read(const __m256i (*q)[kSteps], int b, int s) { return mask8(shr(q[b / 4][s], b % 4 * 2), 0x03); }

    static __m256i scales(const Group& g, int b, int half) {
        const __m256i v = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_load_si128(reinterpret_cast<const __m128i*>(g.scales[b])), _mm_set1_epi8(0x0F)));
        return half == 0 ? _mm256_unpacklo_epi16(v, v) : _mm256_unpackhi_epi16(v, v);
    }
    // Two of 16 bits per row.
    static __m256i mins(const Group& g, int b) {
        const __m256i v = _mm256_cvtepu8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(g.scales[b])));
        return _mm256_srli_epi16(_mm256_unpacklo_epi16(v, _mm256_unpackhi_epi64(v, v)), 4);
    }
    static void store_scales(const uint8_t* const* rows, Group& g) {
        __m256i v[4];
        columns(rows, offsetof(Block, scales), v);
        save_scales(v, g.scales);
        _mm256_store_ps(g.d, halves(rows, offsetof(Block, d)));
        _mm256_store_ps(g.dmin, halves(rows, offsetof(Block, dmin)));
    }
};

// What a kernel needs to know about the 32 activations of a block besides themselves.
union Sum {
    float scaled;      // Mins::Each32: scale * sum
    int32_t pair;      // Mins::Each16: the sums of columns 0-15 and 16-31, 16 bits each
    int32_t halves[2]; // Mins::None: what to add to the lanes of dot16, for columns 0-15 and 16-31
};
constexpr size_t kBlocks = 64; // blocks of 32 columns that are multiplied before going to the next rows
constexpr size_t kTokens = 32; // tokens that see the same rows in turn

// The weights of a single token come from memory, and are asked for this many bytes before they are needed:
// measured 10 to 40 % faster than leaving it to the processor, and equal from 2 to 4 KB.
constexpr size_t kAhead = 3072;
inline void prefetch(const uint8_t* p, size_t size) {
    for (size_t i = 0; i < size; i += 64) {
        _mm_prefetch(reinterpret_cast<const char*>(p + i), _MM_HINT_T0);
    }
}

// For 4 blocks b and both halves h, 32-bit lane 4 h + b has two sums of 16 bits, each over the 8 columns of
// that half which share a lane in the kernel, times k.
inline __m256i lane_sums(const Q8Act* x, int k) {
    __m256i p[4];
    for (int b = 0; b < 4; ++b) {
        p[b] = _mm256_maddubs_epi16(_mm256_set1_epi8(static_cast<char>(k)),
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs)));
    }
    const __m256i p01 = _mm256_add_epi16(_mm256_unpacklo_epi32(p[0], p[1]), _mm256_unpackhi_epi32(p[0], p[1]));
    const __m256i p23 = _mm256_add_epi16(_mm256_unpacklo_epi32(p[2], p[3]), _mm256_unpackhi_epi32(p[2], p[3]));
    return _mm256_add_epi16(_mm256_unpacklo_epi64(p01, p23), _mm256_unpackhi_epi64(p01, p23));
}

template <Mins mins, int offset>
void sum_activations(const Q8Act* x, size_t blocks, Sum* out) {
    for (size_t b = 0; b < blocks; b += 4, x += 4, out += 4) {
        if constexpr (mins == Mins::None) {
            const __m256i s = _mm256_sub_epi16(_mm256_setzero_si256(), lane_sums(x, offset));
            const __m128i h0 = _mm256_castsi256_si128(s);
            const __m128i h1 = _mm256_extracti128_si256(s, 1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out), _mm_unpacklo_epi32(h0, h1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 2), _mm_unpackhi_epi32(h0, h1));
            continue;
        }
        const __m256i s = _mm256_madd_epi16(lane_sums(x, 1), _mm256_set1_epi16(1));
        const __m128i h0 = _mm256_castsi256_si128(s);
        const __m128i h1 = _mm256_extracti128_si256(s, 1);
        alignas(16) float f[4];
        if constexpr (mins == Mins::Each16) {
            _mm_store_ps(f, _mm_castsi128_ps(_mm_blend_epi16(h0, _mm_slli_epi32(h1, 16), 0xAA)));
        } else {
            _mm_store_ps(f, _mm_mul_ps(_mm_cvtepi32_ps(_mm_add_epi32(h0, h1)), _mm_setr_ps(x[0].scale, x[1].scale, x[2].scale, x[3].scale)));
        }
        for (int i = 0; i < 4; ++i) {
            std::memcpy(&out[i], &f[i], sizeof(f[i])); // scaled or pair
        }
    }
}

// Adds the products of one group of rows, n_super * 256 columns wide, with T tokens to out, or starts there if
// `first`. `mask` selects the rows. Every token takes the same steps in the same order whatever T is, so the
// result does not depend on how a batch is cut.
template <typename F, int T>
void multiply(const void* groups, size_t n_super, const Q8Act* x, size_t x_stride, const Sum* sums, float* out,
              size_t out_stride, __m256i mask, bool first) {
    const auto* g = static_cast<const typename F::Group*>(groups);
    const auto at = [&](int t, int b) -> const Q8Act& { return x[static_cast<size_t>(t) * x_stride + static_cast<size_t>(b)]; };
    const auto sum = [&](int t, int b) -> const Sum& { return sums[static_cast<size_t>(t) * kBlocks + static_cast<size_t>(b)]; };
    __m256 total[T];
#pragma GCC unroll 4
    for (int t = 0; t < T; ++t) {
        total[t] = first ? _mm256_setzero_ps() : _mm256_maskload_ps(out + static_cast<size_t>(t) * out_stride, mask);
    }
    for (size_t i = 0; i < n_super; ++i, ++g, x += 8, sums += 8) {
        __m256 acc[T];
#pragma GCC unroll 4
        for (int t = 0; t < T; ++t) {
            acc[t] = _mm256_setzero_ps();
        }
        for (int b = 0; b < 8; ++b) {
            if constexpr (T == 1) {
                prefetch(reinterpret_cast<const uint8_t*>(g) + kAhead + sizeof(*g) / 8 * static_cast<size_t>(b), sizeof(*g) / 8);
            }
            __m256i dot16[T];
            __m256i dot32[T];
            repeat<kSteps>([&](auto s) {
                constexpr int part = s / F::kFlush;
                const __m256i w = F::weights(g->qs[b], s);
                repeat<T>([&](auto t) {
                    const __m256i p = _mm256_maddubs_epi16(w, broadcast4(at(t, b).qs + 4 * s));
                    if constexpr (s % F::kFlush != 0) {
                        dot16[t] = add16(dot16[t], p);
                    } else {
                        dot16[t] = F::kMins != Mins::None ? p : add16(p, broadcast4(&sum(t, b).halves[part]));
                    }
                });
                if constexpr (s % F::kFlush == F::kFlush - 1) {
                    const __m256i scales = F::scales(*g, b, part);
                    repeat<T>([&](auto t) {
                        const __m256i p = _mm256_madd_epi16(dot16[t], scales);
                        if constexpr (part == 0) {
                            dot32[t] = p;
                        } else {
                            dot32[t] = _mm256_add_epi32(dot32[t], p);
                        }
                    });
                }
            });
#pragma GCC unroll 4
            for (int t = 0; t < T; ++t) {
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot32[t]), _mm256_set1_ps(at(t, b).scale), acc[t]);
            }
            if constexpr (F::kMins == Mins::Each16) {
                const __m256i mins = F::mins(*g, b);
#pragma GCC unroll 4
                for (int t = 0; t < T; ++t) {
                    const __m256 m = _mm256_cvtepi32_ps(_mm256_madd_epi16(mins, broadcast4(&sum(t, b).pair)));
                    total[t] = _mm256_fnmadd_ps(_mm256_mul_ps(m, _mm256_set1_ps(at(t, b).scale)), _mm256_load_ps(g->dmin), total[t]);
                }
            }
            if constexpr (F::kMins == Mins::Each32) {
                const __m128i m = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(g->mins[b]));
                const __m256 min = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(m)), load_f16x8(g->dmin));
#pragma GCC unroll 4
                for (int t = 0; t < T; ++t) {
                    total[t] = _mm256_fnmadd_ps(min, _mm256_set1_ps(sum(t, b).scaled), total[t]);
                }
            }
        }
        __m256 d;
        if constexpr (F::kMins == Mins::Each32) {
            d = load_f16x8(g->d);
        } else {
            d = _mm256_load_ps(g->d);
        }
#pragma GCC unroll 4
        for (int t = 0; t < T; ++t) {
            total[t] = _mm256_fmadd_ps(acc[t], d, total[t]);
        }
    }
#pragma GCC unroll 4
    for (int t = 0; t < T; ++t) {
        _mm256_maskstore_ps(out + static_cast<size_t>(t) * out_stride, mask, total[t]);
    }
}

// Repacks blocks [first, first + n) of 8 rows from r on. Missing rows repeat the last one.
template <typename F>
void pack_rows(const Tensor* w, uint64_t r, size_t first, size_t n, void* dst) {
    using Block = typename F::Block;
    const uint8_t* rows[kRows];
    for (uint64_t i = 0; i < kRows; ++i) {
        rows[i] = w->row(std::min(r + i, w->rows - 1)) + first * sizeof(Block);
    }
    for (auto* g = static_cast<typename F::Group*>(dst); n != 0; ++g, --n) {
        F::store_scales(rows, *g);
        __m256i q[F::kPieces][kSteps];
        for (int i = 0; i < 2 * F::kPieces; ++i) {
            columns(rows, F::kFirst + static_cast<size_t>(i) * 16, q[i / 2] + i % 2 * 4);
        }
        for (int b = 0; b < 8; ++b) {
            __m256i v[kSteps];
            for (int s = 0; s < kSteps; ++s) {
                v[s] = F::read(q, b, s);
            }
            F::store(g->qs[b], v);
        }
        for (const uint8_t*& row : rows) {
            row += sizeof(Block);
        }
    }
}

// What differs between the formats, so that the rest exists only once.
struct Format {
    using Multiply = void (*)(const void* groups, size_t n_super, const Q8Act* x, size_t x_stride, const Sum* sums, float* out,
                              size_t out_stride, __m256i mask, bool first);
    size_t group_bytes;
    void (*pack_rows)(const Tensor* w, uint64_t r, size_t first, size_t n, void* dst);
    void (*sum)(const Q8Act* x, size_t blocks, Sum* out);
    Multiply one;  // token
    Multiply tile; // kTile tokens
};

template <typename F>
constexpr Format kFormat = {sizeof(typename F::Group), pack_rows<F>, sum_activations<F::kMins, F::kOffset>, multiply<F, 1>, multiply<F, kTile>};

const Format& format(TensorType type) {
    switch (type) {
    case TensorType::Q2_K: return kFormat<Q2K>;
    case TensorType::Q3_K: return kFormat<Q3K>;
    case TensorType::Q4_K: return kFormat<Q4K>;
    case TensorType::Q5_K: return kFormat<Q5K>;
    default: return kFormat<Q6K>;
    }
}

// In a batch, each piece of a group of rows stays in the L1 cache until kTokens tokens have used it. A single
// token goes along whole rows, because the weights come from memory. Without a repacked copy the pieces are
// repacked here, one at a time; that costs a batch little and changes no result.
void matmul(const Tensor* w, const void* packed, const Q8Act* x, size_t x_stride, int n, float* out, size_t out_stride,
            int row0, int row1) {
    constexpr size_t kPiece = kBlocks / 8; // in blocks of 256 columns
    const Format& f = format(w->type);
    const size_t n_super = static_cast<size_t>(w->cols / 256);
    const size_t n_tokens = static_cast<size_t>(n);
    const size_t step = n_tokens == 1 ? kPiece * kTokens : kPiece;
    const size_t piece = packed != nullptr ? step : kPiece;
    Sum sums[kTokens * kBlocks];
    alignas(32) uint8_t repacked[kPiece * sizeof(Q6K::Group)]; // the largest

    for (size_t t0 = 0; t0 < n_tokens; t0 += kTokens) {
        const size_t count = std::min(kTokens, n_tokens - t0);
        for (size_t c0 = 0; c0 < n_super; c0 += step) {
            const size_t c1 = std::min(c0 + step, n_super);
            for (size_t t = 0; t < count; ++t) {
                f.sum(x + (t0 + t) * x_stride + c0 * 8, (c1 - c0) * 8, sums + t * kBlocks);
            }
            for (int r = row0; r < row1; r += kRows) {
                const __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(row1 - r), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
                for (size_t c = c0; c < c1; c += piece) {
                    const size_t len = std::min(piece, c1 - c);
                    const uint8_t* g = repacked;
                    if (packed != nullptr) {
                        g = static_cast<const uint8_t*>(packed) + (static_cast<size_t>(r / kRows) * n_super + c) * f.group_bytes;
                    } else {
                        f.pack_rows(w, static_cast<uint64_t>(r), c, len, repacked);
                    }
                    for (size_t t = 0; t < count;) {
                        const bool four = t + kTile <= count;
                        (four ? f.tile : f.one)(g, len, x + (t0 + t) * x_stride + c * 8, x_stride, sums + t * kBlocks + (c - c0) * 8,
                                                out + (t0 + t) * out_stride + (r - row0), out_stride, mask, c == 0);
                        t += four ? kTile : 1;
                    }
                }
            }
        }
    }
}

size_t bytes(const Tensor* w) {
    static_assert((sizeof(Q2K::Group) | sizeof(Q3K::Group) | sizeof(Q4K::Group) | sizeof(Q5K::Group) | sizeof(Q6K::Group)) % 32 == 0,
                  "vectors are loaded from aligned addresses");
    return w->cols % 256 != 0 ? 0 : static_cast<size_t>((w->rows + kRows - 1) / kRows * (w->cols / 256)) * format(w->type).group_bytes;
}

void pack(const Tensor* w, void* dst) {
    const Format& f = format(w->type);
    const size_t n_super = static_cast<size_t>(w->cols / 256);
    auto* to = static_cast<uint8_t*>(dst);
    for (uint64_t r = 0; r < w->rows; r += kRows, to += n_super * f.group_bytes) {
        f.pack_rows(w, r, 0, n_super, to);
    }
}

constexpr PackedKernel kKernel = {bytes, pack, matmul};

} // namespace

const PackedKernel* packed_kernel_k(TensorType type) {
    return type >= TensorType::Q2_K && type <= TensorType::Q6_K ? &kKernel : nullptr; // five numbers in a row
}

} // namespace eng

#endif
