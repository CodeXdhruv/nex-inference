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
template <int N>
inline __m256i shr(__m256i v) {
    return _mm256_srli_epi16(v, N);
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

// Adds (w & mask) << shift to the 4 bytes of row r in a vector; a negative shift goes to the right.
inline void put(uint8_t* p, int r, uint32_t w, uint32_t mask, int shift) {
    uint32_t v = 0;
    std::memcpy(&v, p + 4 * r, sizeof(v));
    w &= mask * 0x01010101u;
    v |= shift < 0 ? w >> -shift : w << shift;
    std::memcpy(p + 4 * r, &v, sizeof(v));
}
inline uint32_t get4(const uint8_t* p, int shift, uint32_t mask) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return (v >> shift) & (mask * 0x01010101u);
}

// A format has
//   Group     8 rows x 256 columns
//   weights   unpacks step s: columns 4 s .. 4 s + 3 of a block of 32 for all rows, as unsigned bytes
//   store     packs those of row r, one per byte of w
//   kFlush    steps whose products fit into 16 bits when added up. A step adds two products of a weight and
//             an activation (-128 .. 127) to every 16-bit lane.
//   scales    the factor of the lanes after a flush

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
    static constexpr bool kMins = true;

    static __m256i scales(const Group& g, int b, int) {
        const __m256i spread = _mm256_setr_epi8(0, -1, 0, -1, 1, -1, 1, -1, 2, -1, 2, -1, 3, -1, 3, -1,
                                                4, -1, 4, -1, 5, -1, 5, -1, 6, -1, 6, -1, 7, -1, 7, -1);
        // Loads 16 bytes for the 8 it needs, because that takes no shuffle; the minimums follow.
        const auto* p = reinterpret_cast<const uint8_t*>(&g) + offsetof(Group, scales) + b * kRows;
        const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(s), spread);
    }

    template <typename Block>
    static void store_scales(const Block& b, int r, Group& g) {
        g.d[r] = b.d;
        g.dmin[r] = b.dmin;
        for (int j = 0; j < 8; ++j) {
            get_scale_min_k4(j, b.scales, g.scales[j][r], g.mins[j][r]);
        }
    }
};

struct Q4K : MinFormat<4> {
    using Block = Q4KBlock;
    static constexpr int kFlush = 8; // 8 * 2 * 15 * 128 = 30720

    static __m256i weights(const uint8_t* q, int s) {
        const __m256i v = load(q + s / 2 * 32);
        return mask8(s % 2 == 0 ? v : shr<4>(v), 0x0F);
    }
    static void store(uint8_t* q, int s, int r, uint32_t w) { put(q + s / 2 * 32, r, w, 0x0F, s % 2 * 4); }
    static uint32_t read(const Block& b, int j, int s) { return get4(b.qs + j / 2 * 32 + 4 * s, j % 2 * 4, 0x0F); }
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
    static void store(uint8_t* q, int s, int r, uint32_t w) {
        if (s < 5) {
            put(q + s * 32, r, w, 0x1F, 0);
        } else if (s < 7) {
            q += (s - 5) * 64;
            put(q, r, w, 0x1C, 3);
            put(q + 32, r, w, 0x03, 6);
        } else {
            put(q + 128, r, w, 0x1C, 3);
            put(q + 32, r, w, 0x02, 4);
            put(q + 96, r, w, 0x01, 5);
        }
    }
    static uint32_t read(const Block& b, int j, int s) {
        return get4(b.qs + j / 2 * 32 + 4 * s, j % 2 * 4, 0x0F) | get4(b.qh + 4 * s, j, 0x01) << 4;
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
    static constexpr bool kMins = false;
    static constexpr int kFlush = 4;

    static __m256i weights(const uint8_t* q, int s) {
        q += s / 4 * 96;
        if (s % 4 < 3) {
            return mask8(load(q + s % 4 * 32), 0x3F);
        }
        const __m256i low = or8(shr<2>(mask8(load(q + 64), 0xC0)), mask8(load(q + 32), 0xC0));
        return shr<2>(or8(shr<2>(low), mask8(load(q), 0xC0)));
    }
    static void store(uint8_t* q, int s, int r, uint32_t w) {
        q += s / 4 * 96;
        w ^= 0x3F3F3F3Fu;
        if (s % 4 < 3) {
            put(q + s % 4 * 32, r, w, 0x3F, 0);
        } else {
            put(q, r, w, 0x30, 2);
            put(q + 32, r, w, 0x0C, 4);
            put(q + 64, r, w, 0x03, 6);
        }
    }
    static uint32_t read(const Block& b, int j, int s) {
        const int part = j % 4; // see dequantize
        return get4(b.ql + j / 4 * 64 + part % 2 * 32 + 4 * s, part / 2 * 4, 0x0F) |
               get4(b.qh + j / 4 * 32 + 4 * s, part * 2, 0x03) << 4;
    }

    static __m256i scales(const Group& g, int b, int half) {
        const __m256i v = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(g.scales[b])));
        return half == 0 ? _mm256_unpacklo_epi16(v, v) : _mm256_unpackhi_epi16(v, v);
    }
    static void store_scales(const Block& b, int r, Group& g) {
        g.d[r] = -f16_to_f32(b.d);
        for (int j = 0; j < 16; ++j) {
            g.scales[j / 2][r / 4 * 8 + j % 2 * 4 + r % 4] = b.scales[j];
        }
    }
};

// What a kernel needs to know about the 32 activations of a block besides themselves.
union Sum {
    float scaled;      // with minimums: scale * sum
    int32_t halves[2]; // Q6_K: what to add to the lanes of dot16, for columns 0-15 and 16-31
};
constexpr size_t kBlocks = 64; // blocks of 32 columns that are multiplied before going to the next rows
constexpr size_t kTokens = 32; // tokens that see the same rows in turn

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

template <typename F>
void sum_activations(const Q8Act* x, size_t blocks, Sum* out) {
    for (size_t b = 0; b < blocks; b += 4, x += 4, out += 4) {
        if constexpr (F::kMins) {
            const __m256i s = _mm256_madd_epi16(lane_sums(x, 1), _mm256_set1_epi16(1));
            const __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
            alignas(16) float f[4];
            _mm_store_ps(f, _mm_mul_ps(_mm_cvtepi32_ps(sum), _mm_setr_ps(x[0].scale, x[1].scale, x[2].scale, x[3].scale)));
            for (int i = 0; i < 4; ++i) {
                out[i].scaled = f[i];
            }
        } else {
            const __m256i s = _mm256_sub_epi16(_mm256_setzero_si256(), lane_sums(x, 31));
            const __m128i h0 = _mm256_castsi256_si128(s);
            const __m128i h1 = _mm256_extracti128_si256(s, 1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out), _mm_unpacklo_epi32(h0, h1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 2), _mm_unpackhi_epi32(h0, h1));
        }
    }
}

// Adds the products of one group of rows, n_super * 256 columns wide, with T tokens to out, or starts there if
// `first`. `mask` selects the rows. Every token takes the same steps in the same order whatever T is, so the
// result does not depend on how a batch is cut.
template <typename F, int T>
void multiply(const typename F::Group* g, size_t n_super, const Q8Act* x, size_t x_stride, const Sum* sums, float* out,
              size_t out_stride, __m256i mask, bool first) {
    const auto at = [&](int t, int b) -> const Q8Act& { return x[static_cast<size_t>(t) * x_stride + static_cast<size_t>(b)]; };
    const auto sum = [&](int t, int b) -> const Sum& { return sums[static_cast<size_t>(t) * kBlocks + static_cast<size_t>(b)]; };
    __m256 total[T];
    for (int t = 0; t < T; ++t) {
        total[t] = first ? _mm256_setzero_ps() : _mm256_maskload_ps(out + static_cast<size_t>(t) * out_stride, mask);
    }
    for (size_t i = 0; i < n_super; ++i, ++g, x += 8, sums += 8) {
        __m256 acc[T];
        for (int t = 0; t < T; ++t) {
            acc[t] = _mm256_setzero_ps();
        }
        for (int b = 0; b < 8; ++b) {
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
                        dot16[t] = F::kMins ? p : add16(p, broadcast4(&sum(t, b).halves[part]));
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
            for (int t = 0; t < T; ++t) {
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot32[t]), _mm256_set1_ps(at(t, b).scale), acc[t]);
            }
            if constexpr (F::kMins) {
                const __m128i m = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(g->mins[b]));
                const __m256 min = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(m)), load_f16x8(g->dmin));
                for (int t = 0; t < T; ++t) {
                    total[t] = _mm256_fnmadd_ps(min, _mm256_set1_ps(sum(t, b).scaled), total[t]);
                }
            }
        }
        __m256 d;
        if constexpr (F::kMins) {
            d = load_f16x8(g->d);
        } else {
            d = _mm256_load_ps(g->d);
        }
        for (int t = 0; t < T; ++t) {
            total[t] = _mm256_fmadd_ps(acc[t], d, total[t]);
        }
    }
    for (int t = 0; t < T; ++t) {
        _mm256_maskstore_ps(out + static_cast<size_t>(t) * out_stride, mask, total[t]);
    }
}

// A single token goes along whole rows, because the weights come from memory. In a batch, each piece of a
// group of rows stays in the L1 cache until kTokens tokens have used it.
template <typename F>
void matmul(const Tensor* w, const void* packed, const Q8Act* x, size_t x_stride, int n, float* out, size_t out_stride,
            int row0, int row1) {
    const size_t n_super = static_cast<size_t>(w->cols / 256);
    const size_t n_tokens = static_cast<size_t>(n);
    const size_t step = (n_tokens == 1 ? kBlocks * kTokens : kBlocks) / 8;
    const auto* groups = static_cast<const typename F::Group*>(packed);
    Sum sums[kTokens * kBlocks];

    for (size_t t0 = 0; t0 < n_tokens; t0 += kTokens) {
        const size_t count = std::min(kTokens, n_tokens - t0);
        for (size_t c = 0; c < n_super; c += step) {
            const size_t len = std::min(step, n_super - c);
            const Q8Act* xc = x + t0 * x_stride + c * 8;
            for (size_t t = 0; t < count; ++t) {
                sum_activations<F>(xc + t * x_stride, len * 8, sums + t * kBlocks);
            }
            for (int r = row0; r < row1; r += kRows) {
                const auto* g = groups + static_cast<size_t>(r / kRows) * n_super + c;
                const __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(row1 - r), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
                float* o = out + t0 * out_stride + (r - row0);
                size_t t = 0;
                for (; t + kTile <= count; t += kTile) {
                    multiply<F, kTile>(g, len, xc + t * x_stride, x_stride, sums + t * kBlocks, o + t * out_stride, out_stride, mask, c == 0);
                }
                for (; t < count; ++t) {
                    multiply<F, 1>(g, len, xc + t * x_stride, x_stride, sums + t * kBlocks, o + t * out_stride, out_stride, mask, c == 0);
                }
            }
        }
    }
}

template <typename F>
size_t bytes(const Tensor* w) {
    static_assert(sizeof(typename F::Group) % 32 == 0, "vectors are loaded from aligned addresses");
    return w->cols % 256 != 0 ? 0 : static_cast<size_t>((w->rows + kRows - 1) / kRows * (w->cols / 256)) * sizeof(typename F::Group);
}

// Rows that are missing in the last group stay zero.
template <typename F>
void pack(const Tensor* w, void* dst) {
    std::memset(dst, 0, bytes<F>(w));
    const size_t n_super = static_cast<size_t>(w->cols / 256);
    auto* groups = static_cast<typename F::Group*>(dst);
    for (uint64_t row = 0; row < w->rows; ++row) {
        const auto* blocks = reinterpret_cast<const typename F::Block*>(w->row(row));
        const int r = static_cast<int>(row % kRows);
        for (size_t i = 0; i < n_super; ++i) {
            typename F::Group& g = groups[static_cast<size_t>(row / kRows) * n_super + i];
            F::store_scales(blocks[i], r, g);
            for (int b = 0; b < 8; ++b) {
                for (int s = 0; s < kSteps; ++s) {
                    F::store(g.qs[b], s, r, F::read(blocks[i], b, s));
                }
            }
        }
    }
}

template <typename F>
constexpr PackedKernel kKernel = {bytes<F>, pack<F>, matmul<F>};

} // namespace

const PackedKernel* packed_kernel_k(TensorType type) {
    switch (type) {
    case TensorType::Q4_K: return &kKernel<Q4K>;
    case TensorType::Q5_K: return &kKernel<Q5K>;
    case TensorType::Q6_K: return &kKernel<Q6K>;
    default: return nullptr;
    }
}

} // namespace eng

#endif
