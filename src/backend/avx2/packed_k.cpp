// K-quants repacked for AVX2. Eight rows are interleaved so that a vector holds 4 neighbouring columns of
// each. It is multiplied with the 4 matching activations of a token, broadcast to all rows, so there is
// nothing to shuffle or to sum up horizontally, and one conversion to float serves 8 rows x 32 columns. In a
// batch, 2 such groups meet 4 tokens at once: weights are unpacked once for 4 tokens, and activations are
// broadcast once for 16 rows.
#include "backend/avx2/packed.h"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <utility>

namespace eng {

namespace {

constexpr int kRows = 8;   // rows of a group
constexpr int kGroups = 2; // groups that are multiplied at once
constexpr int kTile = 4;   // with so many tokens
constexpr int kSteps = 8;  // vectors of weights per 32 columns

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
//   kLow      bytes that Group lacks of 256 columns; weights() gets them from a place of their own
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
    static constexpr size_t kLow = 0;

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
    static constexpr size_t kLow = 0;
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

    template <typename G>
    static __m256i scales(const G& g, int b, int half) {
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

// Q6_K with Tensor::split: a Group has only the upper 4 bits of every v, and the lower 2 are stored apart.
struct Q6KSplit : Q6K {
    struct Group {
        float d[kRows];
        int8_t scales[8][2 * kRows];
        uint8_t qs[8][4 * kRows * 4];
    };
    static constexpr size_t kLow = 2 * 8 * 32;

    static __m256i weights(const uint8_t* q, const uint8_t* low, int s) {
        const __m256i v = load(q + s / 2 * 32); // as in Q4_K, but moved up by 2 bits
        const __m256i two = mask8(_mm256_srli_epi16(load(low + s / 4 * 32), s % 4 * 2), 0x03);
        return or8(mask8(s % 2 == 0 ? shl<2>(v) : shr<2>(v), 0x3C), two);
    }
    // Puts both parts together as Q6K::store would: steps 0 to 2, and a third of step 3 above each.
    static void join(const Group& g, const uint8_t* low, Q6K::Group& out) {
        std::memcpy(&out, &g, offsetof(Group, qs));
        for (int half = 0; half < 2 * 8; ++half, low += 32) {
            const uint8_t* q = g.qs[half / 2] + half % 2 * 64;
            uint8_t* to = out.qs[half / 2] + half % 2 * 96;
            const __m256i v01 = load(q);
            const __m256i v23 = load(q + 32);
            const __m256i two = load(low);
            save(to, or8(or8(mask8(shl<2>(v01), 0x3C), mask8(two, 0x03)), mask8(v23, 0xC0)));
            save(to + 32, or8(or8(mask8(shr<2>(v01), 0x3C), mask8(shr<2>(two), 0x03)), mask8(shl<2>(v23), 0xC0)));
            save(to + 64, or8(or8(mask8(shl<2>(v23), 0x3C), mask8(shr<4>(two), 0x03)), mask8(two, 0xC0)));
        }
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

// Some columns of a few groups of rows, and the tokens they are multiplied with.
struct Piece {
    const uint8_t* g;
    const uint8_t* low; // see Q6KSplit
    size_t next;        // bytes from one group to the next
    size_t n_super; // blocks of 256 columns
    const Q8Act* x;
    size_t x_stride;
    const Sum* sums;
    float* out;
    size_t out_stride;
    __m256i mask; // selects the rows of the last group
    bool first;   // whether the sums start here, or go on from `out`
};

// Multiplies G groups of rows with T tokens. Every row and token takes the same steps in the same order whatever
// G and T are, so the result does not depend on how the work is cut.
template <typename F, int G, int T>
void multiply(const Piece& p) {
    const uint8_t* g = p.g;
    const uint8_t* low = p.low;
    const Q8Act* x = p.x;
    const Sum* sums = p.sums;
    const auto at = [&](int t, int b) -> const Q8Act& { return x[static_cast<size_t>(t) * p.x_stride + static_cast<size_t>(b)]; };
    const auto sum = [&](int t, int b) -> const Sum& { return sums[static_cast<size_t>(t) * kBlocks + static_cast<size_t>(b)]; };
    const auto group = [&](int k) -> const typename F::Group& {
        return *reinterpret_cast<const typename F::Group*>(g + static_cast<size_t>(k) * p.next);
    };
    // Calls fn(k, t) for all groups and tokens.
    const auto all = [](auto&& fn) { repeat<T>([&](auto t) { repeat<G>([&](auto k) { fn(k, t); }); }); };
    const auto to = [&](int k, int t) { return p.out + static_cast<size_t>(t) * p.out_stride + k * kRows; };
    __m256i masks[G];
    std::fill_n(masks, G, _mm256_set1_epi32(-1));
    masks[G - 1] = p.mask;
    __m256 total[G][T];
    all([&](auto k, auto t) { total[k][t] = p.first ? _mm256_setzero_ps() : _mm256_maskload_ps(to(k, t), masks[k]); });
    for (size_t i = 0; i < p.n_super; ++i, g += sizeof(typename F::Group), low += F::kLow, x += 8, sums += 8) {
        __m256 acc[G][T];
        all([&](auto k, auto t) { acc[k][t] = _mm256_setzero_ps(); });
        for (int b = 0; b < 8; ++b) {
            if constexpr (T == 1) {
                constexpr size_t kPart = sizeof(typename F::Group) / 8;
                prefetch(g + kAhead + kPart * static_cast<size_t>(b), kPart);
                prefetch(low + kAhead + F::kLow / 8 * static_cast<size_t>(b), F::kLow / 8);
            }
            __m256i dot16[G][T];
            __m256i dot32[G][T];
            repeat<kSteps>([&](auto s) {
                constexpr int part = s / F::kFlush;
                __m256i w[G];
                repeat<G>([&](auto k) {
                    if constexpr (F::kLow != 0) {
                        w[k] = F::weights(group(k).qs[b], low + static_cast<size_t>(k) * p.next + F::kLow / 8 * static_cast<size_t>(b), s);
                    } else {
                        w[k] = F::weights(group(k).qs[b], s);
                    }
                });
                repeat<T>([&](auto t) {
                    const __m256i four = broadcast4(at(t, b).qs + 4 * s);
                    repeat<G>([&](auto k) {
                        const __m256i p = _mm256_maddubs_epi16(w[k], four);
                        if constexpr (s % F::kFlush != 0) {
                            dot16[k][t] = add16(dot16[k][t], p);
                        } else {
                            dot16[k][t] = F::kMins != Mins::None ? p : add16(p, broadcast4(&sum(t, b).halves[part]));
                        }
                    });
                });
                if constexpr (s % F::kFlush == F::kFlush - 1) {
                    repeat<G>([&](auto k) {
                        const __m256i scales = F::scales(group(k), b, part);
                        repeat<T>([&](auto t) {
                            const __m256i p = _mm256_madd_epi16(dot16[k][t], scales);
                            if constexpr (part == 0) {
                                dot32[k][t] = p;
                            } else {
                                dot32[k][t] = _mm256_add_epi32(dot32[k][t], p);
                            }
                        });
                    });
                }
            });
            repeat<T>([&](auto t) {
                const __m256 scale = _mm256_set1_ps(at(t, b).scale);
                repeat<G>([&](auto k) { acc[k][t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot32[k][t]), scale, acc[k][t]); });
            });
        }
        if constexpr (F::kMins == Mins::Each16) {
            for (int b = 0; b < 8; ++b) {
                repeat<G>([&](auto k) {
                    const __m256i mins = F::mins(group(k), b);
                    repeat<T>([&](auto t) {
                        const __m256 m = _mm256_cvtepi32_ps(_mm256_madd_epi16(mins, broadcast4(&sum(t, b).pair)));
                        total[k][t] = _mm256_fnmadd_ps(_mm256_mul_ps(m, _mm256_set1_ps(at(t, b).scale)), _mm256_load_ps(group(k).dmin), total[k][t]);
                    });
                });
            }
        }
        if constexpr (F::kMins == Mins::Each32) {
            for (int b = 0; b < 8; ++b) { // on its own, so that the sums can stay in registers
                repeat<G>([&](auto k) {
                    const __m128i m = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(group(k).mins[b]));
                    const __m256 min = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(m)), load_f16x8(group(k).dmin));
                    repeat<T>([&](auto t) { total[k][t] = _mm256_fnmadd_ps(min, _mm256_set1_ps(sum(t, b).scaled), total[k][t]); });
                });
            }
        }
        repeat<G>([&](auto k) {
            __m256 d;
            if constexpr (F::kMins == Mins::Each32) {
                d = load_f16x8(group(k).d);
            } else {
                d = _mm256_load_ps(group(k).d);
            }
            repeat<T>([&](auto t) { total[k][t] = _mm256_fmadd_ps(acc[k][t], d, total[k][t]); });
        });
    }
    all([&](auto k, auto t) { _mm256_maskstore_ps(to(k, t), masks[k], total[k][t]); });
}

// Repacks blocks [first, first + n) of 8 rows from r on. Missing rows repeat the last one.
template <typename F>
void pack_rows(const Tensor* w, const void*, uint64_t r, size_t first, size_t n, void* dst) {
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

SplitRows split_rows(const Tensor* w, const void* packed, int row) {
    const size_t n_super = static_cast<size_t>(w->cols / 256);
    return SplitRows(w, packed, row, n_super * sizeof(Q6KSplit::Group), n_super * Q6KSplit::kLow);
}

void pack_split(const Tensor* w, void* dst) {
    for (uint64_t r = 0; r < w->rows; r += kRows) {
        const SplitRows to = split_rows(w, dst, static_cast<int>(r));
        auto* upper = reinterpret_cast<Q6KSplit::Group*>(to.upper);
        uint8_t* lower = to.lower;
        __m256 most = _mm256_setzero_ps();
        for (size_t i = 0; i < static_cast<size_t>(w->cols / 256); ++i) {
            alignas(32) Q6K::Group whole;
            pack_rows<Q6K>(w, nullptr, r, i, 1, &whole);
            std::memcpy(&upper[i], &whole, offsetof(Q6K::Group, qs));
            for (int b = 0; b < 8; ++b, lower += 64) {
                __m256i high[kSteps];
                __m256i low[2] = {};
                __m256i squares = _mm256_setzero_si256(); // of 2 * two - 3
                for (int s = 0; s < kSteps; ++s) {
                    const __m256i v = Q6K::weights(whole.qs[b], s);
                    const __m256i two = mask8(v, 0x03);
                    high[s] = mask8(shr<2>(v), 0x0F);
                    low[s / 4] = or8(low[s / 4], _mm256_slli_epi16(two, s % 4 * 2));
                    const __m256i e = _mm256_abs_epi8(_mm256_sub_epi8(_mm256_add_epi8(two, two), _mm256_set1_epi8(3)));
                    squares = _mm256_add_epi32(squares, _mm256_madd_epi16(_mm256_maddubs_epi16(e, e), _mm256_set1_epi16(1)));
                }
                Q4K::store(upper[i].qs[b], high);
                save(lower, low[0]);
                save(lower + 32, low[1]);
                most = _mm256_max_ps(most, _mm256_mul_ps(_mm256_cvtepi32_ps(squares), _mm256_set1_ps(1.0f / 9.0f)));
            }
        }
        _mm256_store_ps(to.left_out, most);
    }
}

// Blocks [first, first + n) of 8 split rows as Q6K has them.
void join_rows(const Tensor* w, const void* packed, uint64_t r, size_t first, size_t n, void* dst) {
    const SplitRows from = split_rows(w, packed, static_cast<int>(r));
    for (size_t i = 0; i < n; ++i) {
        Q6KSplit::join(reinterpret_cast<const Q6KSplit::Group*>(from.upper)[first + i], from.lower + (first + i) * Q6KSplit::kLow,
                       static_cast<Q6K::Group*>(dst)[i]);
    }
}

// What differs between the formats, so that the rest exists only once.
struct Format {
    size_t group_bytes;
    void (*pack_rows)(const Tensor* w, const void* packed, uint64_t r, size_t first, size_t n, void* dst);
    void (*sum)(const Q8Act* x, size_t blocks, Sum* out);
    void (*one)(const Piece& p);  // one group and one token
    void (*tile)(const Piece& p); // kGroups and kTile, or nullptr
};

template <typename F>
constexpr Format kFormat = {sizeof(typename F::Group), pack_rows<F>, sum_activations<F::kMins, F::kOffset>, multiply<F, 1, 1>,
                            multiply<F, kGroups, kTile>};
constexpr Format kSplit = {sizeof(Q6KSplit::Group), nullptr, sum_activations<Mins::None, Q6K::kOffset>, multiply<Q6KSplit, 1, 1>, nullptr};
constexpr Format kJoined = {sizeof(Q6K::Group), join_rows, sum_activations<Mins::None, Q6K::kOffset>, multiply<Q6K, 1, 1>, multiply<Q6K, kGroups, kTile>};

const Format& format(const Tensor* w, bool split) {
    switch (w->type) {
    case TensorType::Q2_K: return kFormat<Q2K>;
    case TensorType::Q3_K: return kFormat<Q3K>;
    case TensorType::Q4_K: return kFormat<Q4K>;
    case TensorType::Q5_K: return kFormat<Q5K>;
    default: return split ? kSplit : kFormat<Q6K>;
    }
}

// In a batch, each piece of a few rows stays in the L1 cache until kTokens tokens have used it. A single token goes
// along whole rows, because the weights come from memory. Without a repacked copy the pieces are repacked here,
// one at a time; that costs a batch little and changes no result. Split rows are put together in the same way.
void matmul(const Tensor* w, const void* packed, const Q8Act* x, size_t x_stride, int n, float* out, size_t out_stride,
            int row0, int row1) {
    constexpr size_t kPiece = kBlocks / 8; // in blocks of 256 columns
    const bool split = w->split && packed != nullptr;
    const bool join = split && n >= kTile;
    const bool stored = packed != nullptr && !join; // the kernels read the weights where they are
    const Format& f = join ? kJoined : format(w, split);
    const size_t n_super = static_cast<size_t>(w->cols / 256);
    const size_t n_tokens = static_cast<size_t>(n);
    const size_t step = n_tokens == 1 ? kPiece * kTokens : kPiece;
    const size_t piece = stored ? step : kPiece;
    Sum sums[kTokens * kBlocks];
    alignas(32) uint8_t repacked[kGroups * kPiece * sizeof(Q6K::Group)]; // the largest groups
    Piece p;
    p.x_stride = x_stride;
    p.out_stride = out_stride;
    p.next = (stored ? n_super : kPiece) * f.group_bytes;

    for (size_t t0 = 0; t0 < n_tokens; t0 += kTokens) {
        const size_t count = std::min(kTokens, n_tokens - t0);
        for (size_t c0 = 0; c0 < n_super; c0 += step) {
            const size_t c1 = std::min(c0 + step, n_super);
            for (size_t t = 0; t < count; ++t) {
                f.sum(x + (t0 + t) * x_stride + c0 * 8, (c1 - c0) * 8, sums + t * kBlocks);
            }
            for (int r = row0, groups = 0; r < row1; r += groups * kRows) {
                groups = count >= kTile && r + kRows < row1 && f.tile != nullptr ? kGroups : 1;
                for (size_t c = c0; c < c1; c += piece) {
                    p.n_super = std::min(piece, c1 - c);
                    p.first = c == 0;
                    const uint8_t* g = repacked;
                    p.low = repacked;
                    if (f.tile == nullptr) {
                        const SplitRows rows = split_rows(w, packed, r);
                        g = rows.upper + c * f.group_bytes;
                        p.low = rows.lower + c * Q6KSplit::kLow;
                    } else if (stored) {
                        g = static_cast<const uint8_t*>(packed) + static_cast<size_t>(r / kRows) * p.next + c * f.group_bytes;
                    }
                    for (int k = 0; !stored && k < groups; ++k) {
                        f.pack_rows(w, packed, static_cast<uint64_t>(r + k * kRows), c, p.n_super, repacked + static_cast<size_t>(k) * p.next);
                    }
                    for (size_t t = 0; t < count;) {
                        const bool tile = groups == kGroups && t + kTile <= count;
                        p.x = x + (t0 + t) * x_stride + c * 8;
                        p.sums = sums + t * kBlocks + (c - c0) * 8;
                        for (int k = 0; k < groups; k += tile ? kGroups : 1) {
                            p.g = g + static_cast<size_t>(k) * p.next;
                            p.out = out + (t0 + t) * out_stride + (r - row0) + k * kRows;
                            const int last = row1 - r - (tile ? kGroups - 1 : k) * kRows; // rows from the last group on
                            p.mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(last), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
                            (tile ? f.tile : f.one)(p);
                        }
                        t += tile ? kTile : 1;
                    }
                }
            }
        }
    }
}

size_t bytes(const Tensor* w) {
    static_assert((sizeof(Q2K::Group) | sizeof(Q3K::Group) | sizeof(Q4K::Group) | sizeof(Q5K::Group) | sizeof(Q6K::Group) | sizeof(Q6KSplit::Group)) % 32 == 0,
                  "vectors are loaded from aligned addresses");
    static_assert(sizeof(Q6K::Group) >= sizeof(Q5K::Group));
    const size_t n_super = static_cast<size_t>(w->cols / 256);
    const size_t rows = w->split ? SplitRows::bytes(n_super * sizeof(Q6KSplit::Group), n_super * Q6KSplit::kLow)
                                 : n_super * format(w, false).group_bytes;
    return w->cols % 256 != 0 ? 0 : static_cast<size_t>((w->rows + kRows - 1) / kRows) * rows;
}

void pack(const Tensor* w, void* dst) {
    if (w->split) {
        return pack_split(w, dst);
    }
    const Format& f = format(w, false);
    const size_t n_super = static_cast<size_t>(w->cols / 256);
    auto* to = static_cast<uint8_t*>(dst);
    for (uint64_t r = 0; r < w->rows; r += kRows, to += n_super * f.group_bytes) {
        f.pack_rows(w, nullptr, r, 0, n_super, to);
    }
}

} // namespace

const PackedKernel* packed_kernel_k(TensorType type) {
    static constexpr PackedKernel kKernel = {bytes, pack, matmul};
    return type >= TensorType::Q2_K && type <= TensorType::Q6_K ? &kKernel : nullptr; // five numbers in a row
}

// A weight is -(4 * high + 1.5 - 31) - e, where e is at most 1.5 in size and not known without the lower bits.
// Where d is not finite, the limit becomes infinite by itself.
void packed_limits_k(const Tensor* w, const void* packed, const Q8Act* x, const Slack* slack, size_t x_stride, int n,
                     float* out, size_t out_stride, int row0, int row1) {
    const size_t n_super = static_cast<size_t>(w->cols / 256);
    for (int r = row0; r < row1; r += kRows) {
        const SplitRows rows = split_rows(w, packed, r);
        const __m256 left_out = _mm256_load_ps(rows.left_out);
        for (size_t t = 0; t < static_cast<size_t>(n); ++t) {
            const Q8Act* xs = x + t * x_stride;
            const Slack* room = slack + t * x_stride;
            const auto* g = reinterpret_cast<const Q6KSplit::Group*>(rows.upper);
            __m256 total = _mm256_setzero_ps();
            for (size_t i = 0; i < n_super; ++i, ++g) {
                __m256 acc = _mm256_setzero_ps();
                __m256 loose = _mm256_setzero_ps();
                for (int b = 0; b < 8; ++b, ++xs, ++room) {
                    constexpr size_t kPart = sizeof(*g) / 8;
                    const size_t ahead = (i * 8 + static_cast<size_t>(b)) * kPart + kAhead;
                    prefetch(rows.upper + ahead + (ahead < rows.rest ? 0 : rows.skip), kPart);
                    // Of each half of the block, the sums of x in the lanes that the products have.
                    __m256i sums = _mm256_maddubs_epi16(_mm256_set1_epi8(1), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xs->qs)));
                    sums = _mm256_add_epi16(sums, _mm256_shuffle_epi32(sums, 0x4E));
                    sums = _mm256_add_epi16(sums, _mm256_shuffle_epi32(sums, 0xB1));
                    __m256i twice = _mm256_setzero_si256();
                    repeat<2>([&](auto half) {
                        __m256i dot = _mm256_setzero_si256();
                        repeat<4>([&](auto s) {
                            constexpr int step = half * 4 + s;
                            dot = add16(dot, _mm256_maddubs_epi16(Q4K::weights(g->qs[b], step), broadcast4(xs->qs + 4 * step)));
                        });
                        const __m256i scales = Q6K::scales(*g, b, half);
                        const __m256i sum = _mm256_madd_epi16(_mm256_permute4x64_epi64(sums, half == 0 ? 0x00 : 0xAA), scales);
                        twice = _mm256_add_epi32(twice, _mm256_slli_epi32(_mm256_madd_epi16(dot, scales), 3));
                        twice = _mm256_sub_epi32(twice, _mm256_mullo_epi32(sum, _mm256_set1_epi32(59)));
                    });
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(twice), _mm256_set1_ps(0.5f * xs->scale), acc);
                    // The larger scale of both halves.
                    __m256i most = _mm256_abs_epi16(_mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(g->scales[b]))));
                    most = _mm256_max_epi16(most, _mm256_shuffle_epi32(most, 0x4E));
                    most = _mm256_unpacklo_epi16(most, _mm256_setzero_si256());
                    const __m256 v = _mm256_fmadd_ps(left_out, _mm256_set1_ps(room->slope), _mm256_set1_ps(room->fixed));
                    loose = _mm256_fmadd_ps(_mm256_cvtepi32_ps(most), v, loose);
                }
                const __m256 d = _mm256_load_ps(g->d);
                const __m256 size = _mm256_mul_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), d), _mm256_set1_ps(1.5f));
                total = _mm256_fmadd_ps(loose, size, _mm256_fmadd_ps(acc, d, total));
            }
            out[t * out_stride + static_cast<size_t>(r - row0)] = highest(total);
        }
    }
}

} // namespace eng

#endif
