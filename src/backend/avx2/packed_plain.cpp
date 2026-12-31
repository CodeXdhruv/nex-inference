#include "backend/avx2/packed.h"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)

#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace eng {

namespace {

// Eight rows interleaved, four columns at a time: 32 bytes hold columns c..c+3 of row 0, then of row 1, and so
// on. One register of weights then meets four inputs repeated eight times, and a register of sums holds one sum
// per row, so nothing has to be added across lanes. The copy is as large as the original.
//
// Every row computes sum over blocks of fma(float(integer dot product), weight scale * input scale), whatever
// the number of tokens or rows handled together, so results do not depend on how the work was cut.

constexpr int kRows = 8;
constexpr int kPanel = 32;  // rows that share one rearranged copy of the inputs
constexpr int kChunk = 256; // input blocks (32 values of one token) rearranged at once, 10 KB
constexpr int kAhead = 1536; // bytes to prefetch: a single token mostly waits for memory

// One block of 32 columns for each of the eight rows.
struct Q8x8 {
    using File = Q8Block;
    uint16_t scale[kRows];
    int8_t q[8][32];
};

struct Q5x8 {
    using File = Q5_0Block;
    uint16_t scale[kRows];
    uint8_t high[32];  // bit (s + 4) % 8 belongs to the weight in the same byte of step s
    uint8_t q[4][32];  // low nibble: step s, high nibble: step s + 4
};

struct Q4x8 {
    using File = Q4Block;
    uint16_t scale[kRows];
    uint8_t q[4][32];
};

inline __m256i load(const void* p) {
    return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}

inline void store(void* p, __m256i v) {
    _mm256_storeu_si256(static_cast<__m256i*>(p), v);
}

// Sums of neighbouring 16-bit numbers.
inline __m256i widen(__m256i v) {
    return _mm256_madd_epi16(v, _mm256_set1_epi16(1));
}

// Transposes 4x4 groups of four bytes, separately in both halves of the registers.
inline void transpose4(__m256i* v) {
    const __m256i a = _mm256_unpacklo_epi32(v[0], v[1]);
    const __m256i b = _mm256_unpackhi_epi32(v[0], v[1]);
    const __m256i c = _mm256_unpacklo_epi32(v[2], v[3]);
    const __m256i d = _mm256_unpackhi_epi32(v[2], v[3]);
    v[0] = _mm256_unpacklo_epi64(a, c);
    v[1] = _mm256_unpackhi_epi64(a, c);
    v[2] = _mm256_unpacklo_epi64(b, d);
    v[3] = _mm256_unpackhi_epi64(b, d);
}

// The same for 8x8, with the result in memory.
inline void transpose8(__m256i* v, uint8_t* out) {
    transpose4(v);
    transpose4(v + 4);
    for (int i = 0; i < 4; ++i) {
        store(out + 32 * i, _mm256_permute2x128_si256(v[i], v[i + 4], 0x20));
        store(out + 32 * (i + 4), _mm256_permute2x128_si256(v[i], v[i + 4], 0x31));
    }
}

void interleave(const Q8Block* const* rows, Q8x8& out) {
    __m256i v[kRows];
    for (int r = 0; r < kRows; ++r) {
        v[r] = load(rows[r]->qs);
    }
    transpose8(v, reinterpret_cast<uint8_t*>(out.q));
}

// Bytes that hold columns c and c + 16 in the file still do so afterwards.
template <typename File>
void interleave_nibbles(const File* const* rows, uint8_t (*out)[32]) {
    __m256i v[4];
    for (int r = 0; r < 4; ++r) {
        v[r] = _mm256_loadu2_m128i(reinterpret_cast<const __m128i*>(rows[r + 4]->qs), reinterpret_cast<const __m128i*>(rows[r]->qs));
    }
    transpose4(v);
    for (int s = 0; s < 4; ++s) {
        store(out[s], v[s]);
    }
}

void interleave(const Q4Block* const* rows, Q4x8& out) {
    interleave_nibbles(rows, out.q);
}

void interleave(const Q5_0Block* const* rows, Q5x8& out) {
    interleave_nibbles(rows, out.q);
    for (int r = 0; r < kRows; ++r) {
        uint32_t bits = 0; // four bytes, one per column of a step
        for (int s = 0; s < 8; ++s) {
            const uint32_t four = rows[r]->qh[s / 2] >> (s % 2 * 4) & 0x0Fu;
            bits |= (four * 0x00204081u & 0x01010101u) << ((s + 4) % 8); // bit k of `four` goes to byte k
        }
        std::memcpy(out.high + 4 * r, &bits, sizeof(bits));
    }
}

template <typename Block>
size_t groups_bytes(const Tensor* w) {
    return (w->rows + kRows - 1) / kRows * (w->cols / 32) * sizeof(Block);
}

// A last group with fewer than eight rows is filled up with zeros.
template <typename Block>
void pack(const Tensor* w, void* dst) {
    static constexpr typename Block::File kZero = {};
    auto* to = static_cast<Block*>(dst);
    const uint64_t n_blocks = w->cols / 32;
    for (uint64_t r0 = 0; r0 < w->rows; r0 += kRows) {
        for (uint64_t b = 0; b < n_blocks; ++b, ++to) {
            const typename Block::File* rows[kRows];
            for (uint64_t r = 0; r < kRows; ++r) {
                rows[r] = r0 + r < w->rows ? static_cast<const typename Block::File*>(w->data) + (r0 + r) * n_blocks + b : &kZero;
                to->scale[r] = rows[r]->scale;
            }
            interleave(rows, *to);
        }
    }
}

// The inputs of T tokens in the order in which a tile reads them.
template <int T>
struct Inputs {
    int32_t q[kChunk / T][8][T]; // four values each
    float scale[kChunk / T][T];
    int32_t sum[kChunk / T][T]; // of the 32 values
};

// Fills in `n` blocks of `tokens` <= T tokens; the other tokens become zero.
template <int T>
void rearrange(const Q8Act* x, size_t x_stride, int tokens, int n, Inputs<T>& in) {
    static constexpr Q8Act kZero = {};
    for (int b = 0; b < n; ++b) {
        __m256i v[T];
        __m256i sums[8] = {};
        for (int t = 0; t < T; ++t) {
            const Q8Act& a = t < tokens ? x[static_cast<size_t>(t) * x_stride + static_cast<size_t>(b)] : kZero;
            in.scale[b][t] = a.scale;
            v[t] = load(a.qs);
            sums[t] = widen(_mm256_maddubs_epi16(_mm256_set1_epi8(1), v[t]));
        }
        for (int t = 0; t < T; t += 4) {
            const __m256i s = _mm256_hadd_epi32(_mm256_hadd_epi32(sums[t], sums[t + 1]), _mm256_hadd_epi32(sums[t + 2], sums[t + 3]));
            const __m128i four = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
            std::memcpy(in.sum[b] + t, &four, std::min<size_t>(T, 4) * sizeof(int32_t));
        }
        auto* out = reinterpret_cast<uint8_t*>(in.q[b]);
        if constexpr (T == 8) {
            transpose8(v, out);
        } else if constexpr (T == 4) {
            transpose4(v);
            store(out + 0, _mm256_permute2x128_si256(v[0], v[1], 0x20));
            store(out + 32, _mm256_permute2x128_si256(v[2], v[3], 0x20));
            store(out + 64, _mm256_permute2x128_si256(v[0], v[1], 0x31));
            store(out + 96, _mm256_permute2x128_si256(v[2], v[3], 0x31));
        } else {
            store(out, v[0]);
        }
    }
}

// sum += v. GCC regroups long sums: it would compute all terms first and run out of registers. The empty
// statement hides from it that the partial sums belong together.
inline void add16(__m256i& sum, __m256i v) {
    sum = _mm256_add_epi16(sum, v);
#if defined(__GNUC__)
    __asm__("" : "+x"(sum));
#endif
}

inline void add32(__m256i& sum, __m256i v) {
    sum = _mm256_add_epi32(sum, v);
#if defined(__GNUC__)
    __asm__("" : "+x"(sum));
#endif
}

// Integer dot products of one block, one register of eight rows per token.
//
// maddubs multiplies unsigned by signed bytes and adds two products in 16 bits with saturation. Inputs are in
// [-127, 127] (see quantize_q8), so with |weight| <= 128 the sum stays within 2 * 128 * 127 = 32512.
template <int T>
inline void dot(const Q8x8& w, const int32_t (*x)[T], const int32_t*, __m256i* acc) {
    for (int t = 0; t < T; ++t) {
        acc[t] = _mm256_setzero_si256();
    }
#pragma GCC unroll 1
    for (int s = 0; s < 8; ++s) {
        const __m256i q = load(w.q[s]);
        const __m256i abs = _mm256_sign_epi8(q, q);
#pragma GCC unroll 8
        for (int t = 0; t < T; ++t) {
            const __m256i pairs = _mm256_maddubs_epi16(abs, _mm256_sign_epi8(_mm256_set1_epi32(x[s][t]), q));
            add32(acc[t], widen(pairs));
        }
    }
}

// Weights are stored with an offset of 16, which is taken off at the end. Four steps fit into 16 bits:
// 4 * 2 * 31 * 127 = 31496.
template <int T>
inline void dot(const Q5x8& w, const int32_t (*x)[T], const int32_t* sum, __m256i* acc) {
    __m256i high = load(w.high);
    for (int t = 0; t < T; ++t) {
        acc[t] = _mm256_set1_epi32(-16 * sum[t]);
    }
#pragma GCC unroll 2
    for (int half = 0; half < 2; ++half) {
        __m256i pairs[T];
        for (int t = 0; t < T; ++t) {
            pairs[t] = _mm256_setzero_si256();
        }
#pragma GCC unroll 4
        for (int s = 0; s < 4; ++s) {
            const __m256i bytes = load(w.q[s]);
            const __m256i low = _mm256_and_si256(half == 0 ? bytes : _mm256_srli_epi16(bytes, 4), _mm256_set1_epi8(0x0F));
            const __m256i shifted = half == 0 ? _mm256_srli_epi16(high, s) : _mm256_slli_epi16(high, 4 - s);
            const __m256i q = _mm256_or_si256(low, _mm256_and_si256(shifted, _mm256_set1_epi8(0x10)));
#pragma GCC unroll 8
            for (int t = 0; t < T; ++t) {
                add16(pairs[t], _mm256_maddubs_epi16(q, _mm256_set1_epi32(x[4 * half + s][t])));
            }
        }
#pragma GCC unroll 8
        for (int t = 0; t < T; ++t) {
            add32(acc[t], widen(pairs[t]));
        }
    }
}

// As above with an offset of 8; all eight steps fit: 8 * 2 * 15 * 127 = 30480.
template <int T>
inline void dot(const Q4x8& w, const int32_t (*x)[T], const int32_t* sum, __m256i* acc) {
    __m256i pairs[T];
    for (int t = 0; t < T; ++t) {
        pairs[t] = _mm256_setzero_si256();
    }
#pragma GCC unroll 4
    for (int s = 0; s < 4; ++s) {
        const __m256i bytes = load(w.q[s]);
        const __m256i mask = _mm256_set1_epi8(0x0F);
        const __m256i low = _mm256_and_si256(bytes, mask);
        const __m256i high = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask);
#pragma GCC unroll 8
        for (int t = 0; t < T; ++t) {
            add16(pairs[t], _mm256_maddubs_epi16(low, _mm256_set1_epi32(x[s][t])));
            add16(pairs[t], _mm256_maddubs_epi16(high, _mm256_set1_epi32(x[s + 4][t])));
        }
    }
#pragma GCC unroll 8
    for (int t = 0; t < T; ++t) {
        acc[t] = _mm256_sub_epi32(widen(pairs[t]), _mm256_set1_epi32(8 * sum[t]));
    }
}

inline void prefetch(const void* p, size_t bytes) {
    for (size_t line = 0; line < bytes; line += 64) {
        _mm_prefetch(static_cast<const char*>(p) + kAhead + line, _MM_HINT_T0);
    }
}

// Eight rows of a packed matrix.
template <typename Block>
struct Group {
    const Block* blocks;

    static size_t bytes(size_t n_blocks) { return n_blocks * sizeof(Block); }
    Group(const uint8_t* p, size_t) : blocks(reinterpret_cast<const Block*>(p)) {}

    const uint16_t* scale(int b) const { return blocks[b].scale; }
    void ahead(int b) const { prefetch(blocks + b, sizeof(Block)); }

    template <int T>
    void dot(int b, const int32_t (*x)[T], const int32_t* sum, __m256i* acc) const {
        eng::dot<T>(blocks[b], x, sum, acc);
    }
};

// Adds blocks [first, first + n) of a group of rows to sums[token].
template <typename Rows, int T>
void tile(const Rows& w, int first, const Inputs<T>& in, int n, __m256* sums) {
    __m256 acc[T];
    for (int t = 0; t < T; ++t) {
        acc[t] = sums[t];
    }
    for (int b = 0; b < n; ++b) {
        if constexpr (T == 1) {
            w.ahead(first + b);
        }
        __m256i d[T];
        w.template dot<T>(first + b, in.q[b], in.sum[b], d);
        const __m256 scale = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w.scale(first + b))));
#pragma GCC unroll 8
        for (int t = 0; t < T; ++t) {
            const __m256 s = _mm256_mul_ps(scale, _mm256_set1_ps(in.scale[b][t]));
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d[t]), s, acc[t]);
        }
    }
    for (int t = 0; t < T; ++t) {
        sums[t] = acc[t];
    }
}

// At most kPanel rows times at most T tokens.
template <typename Rows, int T>
void panel(const uint8_t* w, int n_blocks, const Q8Act* x, size_t x_stride, int tokens, float* out, size_t out_stride, int rows) {
    const size_t group_bytes = Rows::bytes(static_cast<size_t>(n_blocks));
    Inputs<T> in;
    __m256 sums[kPanel / kRows][T];
    for (auto& group : sums) {
        for (__m256& s : group) {
            s = _mm256_setzero_ps();
        }
    }
    for (int b = 0; b < n_blocks; b += kChunk / T) {
        const int n = std::min(kChunk / T, n_blocks - b);
        rearrange<T>(x + b, x_stride, tokens, n, in);
        for (int r = 0; r < rows; r += kRows) {
            const Rows group(w + static_cast<size_t>(r / kRows) * group_bytes, static_cast<size_t>(n_blocks));
            tile<Rows, T>(group, b, in, n, sums[r / kRows]);
        }
    }
    for (int r = 0; r < rows; r += kRows) {
        for (int t = 0; t < tokens; ++t) {
            float* o = out + static_cast<size_t>(t) * out_stride + r;
            if (rows - r >= kRows) {
                _mm256_storeu_ps(o, sums[r / kRows][t]);
            } else {
                std::memcpy(o, &sums[r / kRows][t], static_cast<size_t>(rows - r) * sizeof(float));
            }
        }
    }
}

// Calls fn(first token, number of tokens, tile) for all n tokens; tile says how many a kernel takes at once.
template <typename F>
void for_tokens(int n, F fn) {
    for (int t = 0; t < n;) {
        // Two or three tokens cost less as four than one by one.
        if (n - t > 4) {
            fn(t, std::min(8, n - t), std::integral_constant<int, 8>());
            t += 8;
        } else if (n - t > 1) {
            fn(t, n - t, std::integral_constant<int, 4>());
            t += 4;
        } else {
            fn(t, 1, std::integral_constant<int, 1>());
            t += 1;
        }
    }
}

template <typename Rows>
void matmul(const Tensor* w, const void* packed, const Q8Act* x, size_t x_stride, int n, float* out, size_t out_stride,
            int row0, int row1) {
    const int n_blocks = static_cast<int>(w->cols / 32);
    for (int r = row0; r < row1; r += kPanel) {
        const uint8_t* rows = static_cast<const uint8_t*>(packed) + static_cast<size_t>(r / kRows) * Rows::bytes(w->cols / 32);
        for_tokens(n, [&](int t, int tokens, auto tile) {
            const size_t at = static_cast<size_t>(t);
            panel<Rows, tile>(rows, n_blocks, x + at * x_stride, x_stride, tokens, out + at * out_stride + (r - row0), out_stride,
                              std::min(kPanel, row1 - r));
        });
    }
}

template <typename Block>
constexpr PackedKernel kKernel = {groups_bytes<Block>, pack<Block>, matmul<Group<Block>>};

} // namespace

const PackedKernel* packed_kernel_plain(TensorType type) {
    switch (type) {
    case TensorType::Q8_0:
        return &kKernel<Q8x8>;
    case TensorType::Q5_0:
        return &kKernel<Q5x8>;
    case TensorType::Q4_0:
        return &kKernel<Q4x8>;
    default:
        return nullptr;
    }
}

} // namespace eng

#else

namespace eng {

const PackedKernel* packed_kernel_plain(TensorType) {
    return nullptr;
}

} // namespace eng

#endif
