#include "backend/avx2/packed.h"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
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
constexpr int kPanel = 128; // rows that share one rearranged copy of the inputs; they fit into the L2 cache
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

// For weights from 0 to 15 all eight steps fit: 8 * 2 * 15 * 127 = 30480. The sums stay 16 bits wide.
template <int T>
inline void dot_nibbles(const uint8_t (*q)[32], const int32_t (*x)[T], __m256i* pairs) {
    for (int t = 0; t < T; ++t) {
        pairs[t] = _mm256_setzero_si256();
    }
#pragma GCC unroll 4
    for (int s = 0; s < 4; ++s) {
        const __m256i bytes = load(q[s]);
        const __m256i mask = _mm256_set1_epi8(0x0F);
        const __m256i low = _mm256_and_si256(bytes, mask);
        const __m256i high = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask);
#pragma GCC unroll 8
        for (int t = 0; t < T; ++t) {
            add16(pairs[t], _mm256_maddubs_epi16(low, _mm256_set1_epi32(x[s][t])));
            add16(pairs[t], _mm256_maddubs_epi16(high, _mm256_set1_epi32(x[s + 4][t])));
        }
    }
}

template <int T>
inline void dot(const Q4x8& w, const int32_t (*x)[T], const int32_t* sum, __m256i* acc) {
    __m256i pairs[T];
    dot_nibbles<T>(w.q, x, pairs);
#pragma GCC unroll 8
    for (int t = 0; t < T; ++t) {
        acc[t] = _mm256_sub_epi32(widen(pairs[t]), _mm256_set1_epi32(8 * sum[t])); // stored with an offset of 8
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
    static constexpr int kFew = 4; // tokens at once
    static constexpr int kMany = 8;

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

// Q8_0 with Tensor::split. A weight plus 128 is 16 * high + low, each half from 0 to 15, and the halves are
// stored apart, the upper ones like Q4_0. For each group: `left_out`, the upper blocks, the lower blocks.
//
// limits() reads only the upper halves and uses 7.5 for the lower ones. For a row this leaves out
// sum over blocks of scale * dot(e, x), where e = low - 7.5 has elements of at most 7.5 in size and a squared
// length of at most left_out[row] in every block. slack() bounds the dot product: with M = 7.5, every m > 0
// and every e that is allowed,
//     dot(e, x) <= m * |e|^2 + sum over i of max of (e_i * x_i - m * e_i^2) over e_i in [-M, M]
//                = m * |e|^2 + sum over i of (|x_i| < 2 * m * M ? x_i^2 / (4 * m) : M * |x_i| - m * M^2),
// so the choice of m decides how close the bound is, not whether it holds.
struct Low {
    uint8_t q[4][32];
};

constexpr float kMostLeftOut = 7.5f;

template <>
struct Group<Low> {
    static constexpr int kFew = 1; // more at once are only 15 % faster, and whole products are rare
    static constexpr int kMany = 1;

    const float* left_out; // [kRows]
    const Q4x8* high;
    const Low* low;
    int n_blocks;

    static size_t bytes(size_t n) { return kRows * sizeof(float) + n * (sizeof(Q4x8) + sizeof(Low)); }
    Group(const uint8_t* p, size_t n)
        : left_out(reinterpret_cast<const float*>(p)), high(reinterpret_cast<const Q4x8*>(left_out + kRows)),
          low(reinterpret_cast<const Low*>(high + n)), n_blocks(static_cast<int>(n)) {}

    const uint16_t* scale(int b) const { return high[b].scale; }
    void ahead(int b) const {
        prefetch(high + b, sizeof(Q4x8));
        prefetch(low + b, sizeof(Low));
    }

    template <int T>
    void dot(int b, const int32_t (*x)[T], const int32_t* sum, __m256i* acc) const {
        __m256i upper[T];
        eng::dot<T>(high[b], x, sum, upper); // with an offset of 8, like the weights
        dot_nibbles<T>(low[b].q, x, acc);
        for (int t = 0; t < T; ++t) {
            acc[t] = _mm256_add_epi32(widen(acc[t]), _mm256_slli_epi32(upper[t], 4));
        }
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

// sums is [groups][T].
void store_sums(const __m256* sums, int T, int tokens, float* out, size_t out_stride, int rows) {
    for (int r = 0; r < rows; r += kRows, sums += T) {
        for (int t = 0; t < tokens; ++t) {
            std::memcpy(out + static_cast<size_t>(t) * out_stride + r, sums + t, static_cast<size_t>(std::min(kRows, rows - r)) * sizeof(float));
        }
    }
}

// At most kPanel rows times at most T tokens.
template <typename Rows, int T>
void panel(const uint8_t* w, int n_blocks, const Q8Act* x, size_t x_stride, int tokens, float* out, size_t out_stride, int rows) {
    const size_t group_bytes = Rows::bytes(static_cast<size_t>(n_blocks));
    Inputs<T> in;
    __m256 sums[kPanel / kRows][T];
    std::memset(sums, 0, static_cast<size_t>(rows + kRows - 1) / kRows * sizeof(sums[0]));
    for (int b = 0; b < n_blocks; b += kChunk / T) {
        const int n = std::min(kChunk / T, n_blocks - b);
        rearrange<T>(x + b, x_stride, tokens, n, in);
        for (int r = 0; r < rows; r += kRows) {
            const Rows group(w + static_cast<size_t>(r / kRows) * group_bytes, static_cast<size_t>(n_blocks));
            tile<Rows, T>(group, b, in, n, sums[r / kRows]);
        }
    }
    store_sums(sums[0], T, tokens, out, out_stride, rows);
}

// Calls fn(first token, number of tokens, tile) for all n tokens; tile says how many a kernel takes at once.
// Two or three tokens cost less as four than one by one.
template <int kFew, int kMany, typename F>
void for_tokens(int n, F fn) {
    int t = 0;
    for (; kMany > kFew && n - t > 4; t += kMany) {
        fn(t, std::min(kMany, n - t), std::integral_constant<int, kMany>());
    }
    for (; kFew > 1 && n - t > 1; t += kFew) {
        fn(t, std::min(kFew, n - t), std::integral_constant<int, kFew>());
    }
    for (; t < n; ++t) {
        fn(t, 1, std::integral_constant<int, 1>());
    }
}

template <typename Rows>
void matmul(const Tensor* w, const void* packed, const Q8Act* x, size_t x_stride, int n, float* out, size_t out_stride,
            int row0, int row1) {
    const int n_blocks = static_cast<int>(w->cols / 32);
    for (int r = row0; r < row1; r += kPanel) {
        const uint8_t* rows = static_cast<const uint8_t*>(packed) + static_cast<size_t>(r / kRows) * Rows::bytes(w->cols / 32);
        for_tokens<Rows::kFew, Rows::kMany>(n, [&](int t, int tokens, auto tile) {
            const size_t at = static_cast<size_t>(t);
            panel<Rows, tile>(rows, n_blocks, x + at * x_stride, x_stride, tokens, out + at * out_stride + (r - row0), out_stride,
                              std::min(kPanel, row1 - r));
        });
    }
}

template <typename Block>
constexpr PackedKernel kKernel = {groups_bytes<Block>, pack<Block>, matmul<Group<Block>>};

void pack_split(const Tensor* w, void* dst) {
    static constexpr Q8Block kZero = {};
    const uint64_t n_blocks = w->cols / 32;
    Q4Block halves[2][kRows];
    const Q4Block* rows[2][kRows];
    for (int r = 0; r < kRows; ++r) {
        rows[0][r] = &halves[0][r];
        rows[1][r] = &halves[1][r];
    }
    auto* p = static_cast<uint8_t*>(dst);
    for (uint64_t r0 = 0; r0 < w->rows; r0 += kRows, p += Group<Low>::bytes(n_blocks)) {
        auto* left_out = reinterpret_cast<float*>(p);
        auto* high = reinterpret_cast<Q4x8*>(left_out + kRows);
        auto* low = reinterpret_cast<Low*>(high + n_blocks);
        __m256 most = _mm256_setzero_ps();
        for (uint64_t b = 0; b < n_blocks; ++b) {
            alignas(32) int32_t squares[kRows]; // of 2 * low - 15
            for (uint64_t r = 0; r < kRows; ++r) {
                const Q8Block& q = r0 + r < w->rows ? static_cast<const Q8Block*>(w->data)[(r0 + r) * n_blocks + b] : kZero;
                const __m256i mask = _mm256_set1_epi8(0x0F);
                const __m256i v = _mm256_xor_si256(load(q.qs), _mm256_set1_epi8(-128)); // plus 128
                const __m256i parts[2] = {_mm256_and_si256(_mm256_srli_epi16(v, 4), mask), _mm256_and_si256(v, mask)};
                for (int i = 0; i < 2; ++i) {
                    const __m128i upper = _mm_slli_epi16(_mm256_extracti128_si256(parts[i], 1), 4);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(halves[i][r].qs), _mm_or_si128(_mm256_castsi256_si128(parts[i]), upper));
                }
                high[b].scale[r] = q.scale;
                const __m256i e = _mm256_abs_epi8(_mm256_sub_epi8(_mm256_add_epi8(parts[1], parts[1]), _mm256_set1_epi8(15)));
                alignas(32) int32_t some[8];
                store(some, widen(_mm256_maddubs_epi16(e, e)));
                squares[r] = std::accumulate(some, some + 8, 0);
            }
            const __m256 scale = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(high[b].scale)));
            const __m256 zero = _mm256_setzero_ps();
            const __m256 e2 = _mm256_mul_ps(_mm256_cvtepi32_ps(load(squares)), _mm256_set1_ps(0.25f));
            most = _mm256_max_ps(most, _mm256_and_ps(e2, _mm256_cmp_ps(scale, zero, _CMP_NEQ_UQ)));
            // No limit for rows with odd scales.
            const __m256 fine = _mm256_and_ps(_mm256_cmp_ps(scale, zero, _CMP_GE_OQ), _mm256_cmp_ps(scale, _mm256_set1_ps(65504.0f), _CMP_LE_OQ));
            most = _mm256_blendv_ps(_mm256_set1_ps(std::numeric_limits<float>::infinity()), most, fine);
            interleave_nibbles(rows[0], high[b].q);
            interleave_nibbles(rows[1], low[b].q);
        }
        _mm256_storeu_ps(left_out, most);
    }
}

// Adds blocks [first, first + n) of a group to the limits of its rows.
template <int T>
void limit_tile(const Group<Low>& w, int first, const Inputs<T>& in, const Slack (*slack)[T], int n, __m256* sums) {
    const __m256 left_out = _mm256_loadu_ps(w.left_out);
    __m256 acc[T];
    for (int t = 0; t < T; ++t) {
        acc[t] = sums[t];
    }
    for (int b = 0; b < n; ++b) {
        if constexpr (T == 1) {
            // Skips the lower halves.
            const int at = first + b + kAhead / static_cast<int>(sizeof(Q4x8));
            const size_t skip = at < w.n_blocks ? 0 : static_cast<size_t>(w.n_blocks) * sizeof(Low);
            prefetch(reinterpret_cast<const uint8_t*>(w.high + first + b) + skip, sizeof(Q4x8));
        }
        __m256i d[T];
        dot<T>(w.high[first + b], in.q[b], in.sum[b], d);
        const __m256 scale = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w.scale(first + b))));
#pragma GCC unroll 8
        for (int t = 0; t < T; ++t) {
            // Twice the product with 16 * (high - 8) + 7.5
            const __m256i twice = _mm256_add_epi32(_mm256_slli_epi32(d[t], 5), _mm256_set1_epi32(15 * in.sum[b][t]));
            __m256 v = _mm256_fmadd_ps(left_out, _mm256_set1_ps(slack[b][t].slope), _mm256_set1_ps(slack[b][t].fixed));
            v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(twice), _mm256_set1_ps(0.5f * in.scale[b][t]), v);
            acc[t] = _mm256_fmadd_ps(v, scale, acc[t]);
        }
    }
    for (int t = 0; t < T; ++t) {
        sums[t] = acc[t];
    }
}

// The largest of each group; infinity if one of them is no number.
void store_limits(const __m256* sums, int T, int tokens, float* out, size_t out_stride, int rows) {
    for (int r = 0; r < rows; r += kRows, sums += T) {
        for (int t = 0; t < tokens; ++t) {
            float limits[kRows];
            _mm256_storeu_ps(limits, sums[t]);
            const bool numbers = _mm256_movemask_ps(_mm256_cmp_ps(sums[t], sums[t], _CMP_UNORD_Q)) == 0;
            out[static_cast<size_t>(t) * out_stride + static_cast<size_t>(r)] =
                numbers ? *std::max_element(limits, limits + kRows) : std::numeric_limits<float>::infinity();
        }
    }
}

template <int T>
void limit_panel(const uint8_t* w, int n_blocks, const Q8Act* x, const Slack* slack, size_t x_stride, int tokens, float* out,
                 size_t out_stride, int rows) {
    const size_t group_bytes = Group<Low>::bytes(static_cast<size_t>(n_blocks));
    Inputs<T> in;
    Slack s[kChunk / T][T] = {};
    __m256 sums[kPanel / kRows][T];
    std::memset(sums, 0, static_cast<size_t>(rows + kRows - 1) / kRows * sizeof(sums[0]));
    for (int b = 0; b < n_blocks; b += kChunk / T) {
        const int n = std::min(kChunk / T, n_blocks - b);
        rearrange<T>(x + b, x_stride, tokens, n, in);
        for (int i = 0; i < n; ++i) {
            for (int t = 0; t < tokens; ++t) {
                s[i][t] = slack[static_cast<size_t>(t) * x_stride + static_cast<size_t>(b + i)];
            }
        }
        for (int r = 0; r < rows; r += kRows) {
            limit_tile<T>(Group<Low>(w + static_cast<size_t>(r / kRows) * group_bytes, static_cast<size_t>(n_blocks)), b, in, s, n,
                          sums[r / kRows]);
        }
    }
    store_limits(sums[0], T, tokens, out, out_stride, rows);
}

constexpr PackedKernel kSplit = {
    [](const Tensor* w) { return static_cast<size_t>(w->rows + kRows - 1) / kRows * Group<Low>::bytes(w->cols / 32); },
    pack_split, matmul<Group<Low>>};

} // namespace

void packed_slack(const Q8Act* x, uint64_t cols, Slack* out) {
    constexpr float M = kMostLeftOut;
    constexpr float kUsual = 900.0f; // squared length of e that the bound is made for
    const uint64_t n_blocks = cols / 32;
    // Both the limits and the products they are compared with are rounded: at most n_blocks + 4 operations on
    // each term, and no term is larger than 144 * scale * sum of |x|.
    const float rounding = 2.0f * 144.0f * static_cast<float>(n_blocks + 8) * std::numeric_limits<float>::epsilon();
    for (uint64_t b = 0; b < n_blocks; ++b) {
        float sum = 0.0f;
        float squares = 0.0f;
        for (int8_t q : x[b].qs) {
            sum += std::fabs(static_cast<float>(q));
            squares += static_cast<float>(q * q);
        }
        if (squares == 0.0f) {
            out[b] = {0.0f, 0.0f};
            continue;
        }
        // The worst e is g * x, cut off at M. Find g so that it has the usual length; 1 / (2 * g) is m.
        float g = std::sqrt(kUsual / squares);
        for (int i = 0; i < 4; ++i) {
            float cut = 0.0f;
            float rest = 0.0f;
            for (int8_t q : x[b].qs) {
                const bool over = std::fabs(static_cast<float>(q)) * g > M;
                cut += over ? 1.0f : 0.0f;
                rest += over ? 0.0f : static_cast<float>(q * q);
            }
            if (rest == 0.0f || kUsual <= M * M * cut) {
                break;
            }
            g = std::sqrt((kUsual - M * M * cut) / rest);
        }
        const float m = 0.5f / g;
        float fixed = 0.0f;
        for (int8_t q : x[b].qs) {
            const float v = std::fabs(static_cast<float>(q));
            fixed += v * g < M ? 0.5f * g * v * v : M * v - m * M * M;
        }
        constexpr float kMargin = 1.0001f; // for the rounding in this function and of the sums of these terms
        out[b] = {x[b].scale * (fixed * kMargin + rounding * sum), x[b].scale * m * kMargin};
    }
}

void packed_limits(const Tensor* w, const void* packed, const Q8Act* x, const Slack* slack, size_t x_stride, int n, float* out,
                   size_t out_stride, int row0, int row1) {
    const size_t n_blocks = w->cols / 32;
    for (int r = row0; r < row1; r += kPanel) {
        const uint8_t* rows = static_cast<const uint8_t*>(packed) + static_cast<size_t>(r / kRows) * Group<Low>::bytes(n_blocks);
        for_tokens<4, 4>(n, [&](int t, int tokens, auto tile) {
            const size_t at = static_cast<size_t>(t);
            limit_panel<tile>(rows, static_cast<int>(n_blocks), x + at * x_stride, slack + at * x_stride, x_stride, tokens,
                              out + at * out_stride + (r - row0), out_stride, std::min(kPanel, row1 - r));
        });
    }
}

const PackedKernel* packed_kernel_plain(const Tensor* w) {
    switch (w->type) {
    case TensorType::Q8_0:
        return w->split ? &kSplit : &kKernel<Q8x8>;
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

const PackedKernel* packed_kernel_plain(const Tensor*) {
    return nullptr;
}

} // namespace eng

#endif
