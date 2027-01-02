#include "backend/avx2/packed.h"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace eng {

namespace {

// Eight rows interleaved, four columns at a time: 32 bytes hold columns c..c+3 of row 0, then of row 1, and so
// on. One register of weights then meets four inputs repeated eight times, and a register of sums holds one sum
// per row, so nothing has to be added across lanes. The copy is as large as the original, or 6 % larger.
//
// Every row computes sum over blocks of fma(float(integer dot product), weight scale * input scale), whatever
// the number of tokens or rows handled together, so results do not depend on how the work was cut. The same holds if
// there is no copy and pieces of one are made for every product.

constexpr int kRows = 8;
constexpr int kPanel = 128; // rows that share one rearranged copy of the inputs; they fit into the L2 cache
constexpr int kChunk = 256; // input blocks (32 values of one token) rearranged at once, 10 KB
constexpr int kAhead = 1536; // bytes to prefetch: a single token mostly waits for memory

// One block of 32 columns for each of the eight rows.
struct Q8x8 {
    uint16_t scale[kRows];
    int8_t q[8][32];
};

struct Q5x8 {
    uint16_t scale[kRows];
    uint8_t high[32];  // bit (s + 4) % 8 belongs to the weight in the same byte of step s
    uint8_t q[4][32];  // low nibble: step s, high nibble: step s + 4
};

struct Q4x8 {
    uint16_t scale[kRows];
    uint8_t q[4][32];
};

// The same read through a table, see Codes. `scale` has the first two bytes of a block in the file; for IQ4_XS see pack_rows.
struct T4x8 : Q4x8 {};

// The same with kIq4Values. They have 8 bits, so their products are those of Q8_0.
struct I4x8 : Q4x8 {};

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

// The codes of eight rows, as they are in the file.
void interleave(const uint8_t* const* codes, Q8x8& out) {
    __m256i v[kRows];
    for (int r = 0; r < kRows; ++r) {
        v[r] = load(codes[r]);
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

struct Nibbles {
    uint8_t qs[16];
};

void interleave(const uint8_t* const* codes, Q4x8& out) {
    interleave_nibbles(reinterpret_cast<const Nibbles* const*>(codes), out.q);
}

void interleave(const uint8_t* const* codes, Q5x8& out) {
    interleave_nibbles(reinterpret_cast<const Nibbles* const*>(codes), out.q);
    alignas(32) int32_t qh[kRows]; // bit 4 * s + c of a row belongs to column c of step s
    for (int r = 0; r < kRows; ++r) {
        std::memcpy(&qh[r], codes[r] - sizeof(qh[r]), sizeof(qh[r]));
    }
    __m256i v = load(qh);
    __m256i high = _mm256_setzero_si256();
    for (int c = 0; c < 4; ++c) {
        __m256i bits = _mm256_and_si256(v, _mm256_set1_epi32(0x11111111)); // moves every fourth bit into one byte
        bits = _mm256_and_si256(_mm256_or_si256(bits, _mm256_srli_epi32(bits, 3)), _mm256_set1_epi32(0x03030303));
        bits = _mm256_and_si256(_mm256_or_si256(bits, _mm256_srli_epi32(bits, 6)), _mm256_set1_epi32(0x000F000F));
        bits = _mm256_or_si256(bits, _mm256_srli_epi32(bits, 12));
        high = _mm256_or_si256(_mm256_srli_epi32(high, 8), _mm256_slli_epi32(bits, 24));
        v = _mm256_srli_epi32(v, 1);
    }
    const __m256i low = _mm256_set1_epi8(0x0F);
    store(out.high, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(high, 4), low), _mm256_slli_epi16(_mm256_and_si256(high, low), 4)));
}

// What the codes of a type stand for: scale * (code - offset), where a table replaces the codes of Q4x8 first.
struct Codes {
    int16_t offset;
    uint8_t table[16];
};

constexpr Codes kNoOffset = {0, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}};
constexpr Codes kOffset8 = {8, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}};
constexpr Codes kOffset16 = {16, {}};

constexpr Codes kMxfp4 = [] {
    Codes c = {12, {}};
    for (int i = 0; i < 16; ++i) {
        c.table[i] = static_cast<uint8_t>(kMxfp4Values[i] + c.offset);
    }
    return c;
}();

// How a type stores 32 columns.
struct Format {
    size_t bytes; // in the file; the codes come last
    const Codes* codes;
    bool mins;    // behind the scales in the file, behind all blocks of a group in a copy
};

Format format(TensorType type) {
    switch (type) {
    case TensorType::Q4_0: return {sizeof(Q4Block), &kOffset8, false};
    case TensorType::Q4_1: return {sizeof(Q4_1Block), &kNoOffset, true};
    case TensorType::MXFP4: return {sizeof(Mxfp4Block), &kMxfp4, false};
    case TensorType::IQ4_NL: return {sizeof(Q4Block), &kNoOffset, false};
    case TensorType::IQ4_XS: return {sizeof(Iq4XsBlock) / 8, &kNoOffset, false}; // on average
    case TensorType::Q5_0: return {sizeof(Q5_0Block), &kOffset16, false};
    case TensorType::Q5_1: return {sizeof(Q5_1Block), &kNoOffset, true};
    default: return {sizeof(Q8Block), &kNoOffset, false};
    }
}

constexpr size_t kMinBytes = kRows * sizeof(uint16_t); // of the minimums of a block, half floats

// Blocks [first, first + n) of the eight rows from r on. Missing rows repeat the last one.
template <typename Block>
void pack_rows(const Tensor* w, uint64_t r, size_t first, size_t n, uint8_t* dst) {
    const Format f = format(w->type);
    auto* to = reinterpret_cast<Block*>(dst);
    uint8_t* mins = dst + n * sizeof(Block);
    const uint8_t* rows[kRows];
    for (uint64_t i = 0; i < kRows; ++i) {
        rows[i] = w->row(std::min(r + i, w->rows - 1)) + first * f.bytes;
    }
    for (size_t b = 0; b < n; ++b, ++to) {
        const uint8_t* codes[kRows];
        size_t at = b * f.bytes;
        if (w->type != TensorType::IQ4_XS) {
            for (int i = 0; i < kRows; ++i) {
                std::memcpy(&to->scale[i], rows[i] + at, sizeof(uint16_t));
            }
            at += f.bytes - sizeof(Block::q) / kRows;
        } else {
            // The first four of eight blocks hold d, scales_hi, and scales_lo of rows 0 to 3 and 4 to 7, the others nothing.
            at -= b % 8;
            std::fill_n(to->scale, b % 8 < 4 ? 0 : kRows, uint16_t{0});
            if (b % 8 == 0) {
                for (int i = 0; i < kRows; ++i) {
                    const auto& x = *reinterpret_cast<const Iq4XsBlock*>(rows[i] + at);
                    to[0].scale[i] = x.d;
                    to[1].scale[i] = x.scales_hi;
                    std::memcpy(to[2 + i / 4].scale + i % 4 * 2, x.scales_lo, sizeof(x.scales_lo));
                }
            }
            at += offsetof(Iq4XsBlock, qs);
        }
        for (int i = 0; i < kRows; ++i) {
            codes[i] = rows[i] + at;
        }
        interleave(codes, *to);
    }
    for (size_t b = 0; f.mins && b < n; ++b) {
        for (int i = 0; i < kRows; ++i, mins += sizeof(uint16_t)) {
            std::memcpy(mins, rows[i] + b * f.bytes + sizeof(uint16_t), sizeof(uint16_t));
        }
    }
}

// The inputs of T tokens in the order in which a tile reads them.
template <int T>
struct Inputs {
    int32_t q[kChunk / T][8][T]; // four values each
    float scale[kChunk / T][T];
    int32_t sum[kChunk / T][T]; // of the 32 values
    int32_t pairs[kChunk / T][T]; // two sums of 16 bits: of the first two and of the last two values of all steps
};

// Fills in `n` blocks of `tokens` <= T tokens; the other tokens become zero.
template <int T>
[[gnu::noinline]] void rearrange(const Q8Act* x, size_t x_stride, int tokens, int n, Inputs<T>& in) {
    static constexpr Q8Act kZero = {};
    for (int b = 0; b < n; ++b) {
        __m256i v[T];
        __m256i sums[8] = {};
#pragma GCC unroll 8 // or it would write the registers to memory and read them again
        for (int t = 0; t < T; ++t) {
            const Q8Act& a = t < tokens ? x[static_cast<size_t>(t) * x_stride + static_cast<size_t>(b)] : kZero;
            in.scale[b][t] = a.scale;
            v[t] = load(a.qs);
            sums[t] = _mm256_maddubs_epi16(_mm256_set1_epi8(1), v[t]);
        }
        for (int t = 0; t < T; t += 4) {
            transpose4(sums + t);
            const __m256i s = _mm256_add_epi16(_mm256_add_epi16(sums[t], sums[t + 1]), _mm256_add_epi16(sums[t + 2], sums[t + 3]));
            const __m128i pairs = _mm_add_epi16(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
            const __m128i four = _mm_madd_epi16(pairs, _mm_set1_epi16(1));
            std::memcpy(in.pairs[b] + t, &pairs, std::min<size_t>(T, 4) * sizeof(int32_t));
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

// Weights may be stored with an offset, which is taken off at the end. Four steps fit into 16 bits:
// 4 * 2 * 31 * 127 = 31496.
template <int T>
inline void dot(const Q5x8& w, const int32_t (*x)[T], const int32_t* sum, __m256i* acc, int offset) {
    __m256i high = load(w.high);
    for (int t = 0; t < T; ++t) {
        acc[t] = _mm256_set1_epi32(-offset * sum[t]);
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
inline void dot(const Q4x8& w, const int32_t (*x)[T], const int32_t* sum, __m256i* acc, int offset = 8) {
    __m256i pairs[T];
    dot_nibbles<T>(w.q, x, pairs);
#pragma GCC unroll 8
    for (int t = 0; t < T; ++t) {
        acc[t] = _mm256_sub_epi32(widen(pairs[t]), _mm256_set1_epi32(offset * sum[t]));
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

// sums is [groups][T]. The last group may have fewer rows.
[[gnu::noinline]] void store_sums(const __m256* sums, int T, int tokens, float* out, size_t out_stride, int rows) {
    static constexpr int32_t kMask[2 * kRows] = {-1, -1, -1, -1, -1, -1, -1, -1};
    for (int r = 0; r < rows; r += kRows, sums += T) {
        const __m256i mask = load(kMask + std::max(0, r + kRows - rows));
        for (int t = 0; t < tokens; ++t) {
            _mm256_maskstore_ps(out + static_cast<size_t>(t) * out_stride + r, mask, sums[t]);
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
    for (int t = 0; t < n;) {
        if (n - t > 4) {
            fn(t, std::min(kMany, n - t), std::integral_constant<int, kMany>());
            t += kMany;
        } else if (n - t > 1) {
            fn(t, std::min(kFew, n - t), std::integral_constant<int, kFew>());
            t += kFew;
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
        for_tokens<Rows::kFew, Rows::kMany>(n, [&](int t, int tokens, auto tile) {
            const size_t at = static_cast<size_t>(t);
            panel<Rows, tile>(rows, n_blocks, x + at * x_stride, x_stride, tokens, out + at * out_stride + (r - row0), out_stride,
                              std::min(kPanel, row1 - r));
        });
    }
}

void pack_split(const Tensor* w, void* dst) {
    static constexpr Q8Block kZero = {};
    const uint64_t n_blocks = w->cols / 32;
    auto* p = static_cast<uint8_t*>(dst);
    for (uint64_t r0 = 0; r0 < w->rows; r0 += kRows, p += Group<Low>::bytes(n_blocks)) {
        auto* left_out = reinterpret_cast<float*>(p);
        auto* high = reinterpret_cast<Q4x8*>(left_out + kRows);
        auto* low = reinterpret_cast<Low*>(high + n_blocks);
        std::fill_n(left_out, kRows, 0.0f);
        for (uint64_t b = 0; b < n_blocks; ++b) {
            Q4Block halves[2][kRows];
            const Q4Block* rows[2][kRows];
            for (uint64_t r = 0; r < kRows; ++r) {
                const Q8Block& q = r0 + r < w->rows ? static_cast<const Q8Block*>(w->data)[(r0 + r) * n_blocks + b] : kZero;
                int squares = 0; // of 2 * low - 15
                for (int i = 0; i < 16; ++i) {
                    const int x0 = q.qs[i] + 128;
                    const int x1 = q.qs[i + 16] + 128;
                    halves[0][r].qs[i] = static_cast<uint8_t>(x0 / 16 + x1 / 16 * 16);
                    halves[1][r].qs[i] = static_cast<uint8_t>(x0 % 16 + x1 % 16 * 16);
                    squares += (2 * (x0 % 16) - 15) * (2 * (x0 % 16) - 15) + (2 * (x1 % 16) - 15) * (2 * (x1 % 16) - 15);
                }
                rows[0][r] = &halves[0][r];
                rows[1][r] = &halves[1][r];
                high[b].scale[r] = q.scale;
                const float scale = f16_to_f32(q.scale);
                if (scale != 0.0f) {
                    left_out[r] = std::max(left_out[r], static_cast<float>(squares) / 4.0f);
                }
                if (!(scale >= 0.0f && scale <= 65504.0f)) {
                    left_out[r] = std::numeric_limits<float>::infinity(); // no limit for this row
                }
            }
            interleave_nibbles(rows[0], high[b].q);
            interleave_nibbles(rows[1], low[b].q);
        }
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

// Products for the types above, all but Q8_0 with Tensor::split. The overloads of dot with Codes take block b of the inputs.

template <int T>
inline void dot(const Q8x8& w, const Codes&, const Inputs<T>& in, int b, __m256i* acc) {
    dot<T>(w, in.q[b], in.sum[b], acc);
}

template <int T>
inline void dot(const Q5x8& w, const Codes& c, const Inputs<T>& in, int b, __m256i* acc) {
    dot<T>(w, in.q[b], in.sum[b], acc, c.offset);
}

template <int T>
inline void dot(const Q4x8& w, const Codes& c, const Inputs<T>& in, int b, __m256i* acc) {
    dot<T>(w, in.q[b], in.sum[b], acc, c.offset);
}

// For the values in the table. They may be larger than 15 if the sums fit once the offset is taken off, no matter what
// overflows on the way: 8 * 2 * 12 * 127 = 24384.
template <int T>
inline void dot(const T4x8& w, const Codes& c, const Inputs<T>& in, int b, __m256i* acc) {
    const auto* x = in.q[b];
    for (int t = 0; t < T; ++t) {
        acc[t] = _mm256_mullo_epi16(_mm256_set1_epi32(in.pairs[b][t]), _mm256_set1_epi16(static_cast<int16_t>(-c.offset)));
    }
    const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c.table)));
    const __m256i mask = _mm256_set1_epi8(0x0F);
#pragma GCC unroll 4
    for (int s = 0; s < 4; ++s) {
        const __m256i bytes = load(w.q[s]);
        const __m256i low = _mm256_shuffle_epi8(table, _mm256_and_si256(bytes, mask));
        const __m256i high = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask));
#pragma GCC unroll 8
        for (int t = 0; t < T; ++t) {
            add16(acc[t], _mm256_maddubs_epi16(low, _mm256_set1_epi32(x[s][t])));
            add16(acc[t], _mm256_maddubs_epi16(high, _mm256_set1_epi32(x[s + 4][t])));
        }
    }
    for (int t = 0; t < T; ++t) {
        acc[t] = widen(acc[t]);
    }
}

inline void iq4_values(__m256i codes, __m256i* low, __m256i* high) {
    const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4Values)));
    const __m256i mask = _mm256_set1_epi8(0x0F);
    *low = _mm256_shuffle_epi8(table, _mm256_and_si256(codes, mask));
    *high = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(codes, 4), mask));
}

template <int T>
inline void dot(const I4x8& w, const Codes&, const Inputs<T>& in, int b, __m256i* acc) {
    static_assert(T == 1); // for more, see widen
    acc[0] = _mm256_setzero_si256();
#pragma GCC unroll 4
    for (int s = 0; s < 4; ++s) {
        __m256i q[2];
        iq4_values(load(w.q[s]), &q[0], &q[1]);
#pragma GCC unroll 2
        for (int i = 0; i < 2; ++i) {
            const __m256i x = _mm256_sign_epi8(_mm256_set1_epi32(in.q[b][s + 4 * i][0]), q[i]);
            add32(acc[0], widen(_mm256_maddubs_epi16(_mm256_sign_epi8(q[i], q[i]), x)));
        }
    }
}

constexpr int kPiece = 32; // blocks that are prepared at once if a tile cannot read them as they are
using Scales = float[kPiece][kRows];

// Adds the products of n blocks of eight rows, from `first` on, with the inputs from block `at` on to sums[token].
// `scales` is nullptr if the blocks have half floats.
template <typename Block, int T>
void multiply(const uint8_t* group, int first, const Codes* codes, const Scales* scales, const void* inputs, int at, int n, __m256* sums) {
    const auto& in = *static_cast<const Inputs<T>*>(inputs);
    constexpr bool kTable = std::is_same_v<Block, T4x8> || std::is_same_v<Block, I4x8>;
    constexpr bool kHalf = std::is_same_v<Block, Q4x8> || std::is_same_v<Block, Q5x8>; // always
    const auto* w = reinterpret_cast<const Block*>(group) + first;
    __m256 acc[T];
    for (int t = 0; t < T; ++t) {
        acc[t] = sums[t];
    }
    for (int b = 0; b < n; ++b) {
#if defined(__GNUC__)
        __asm__("" : "+r"(scales)); // or there would be one loop for nullptr and one for the rest
#endif
        __m256 scale;
        if (kHalf || scales == nullptr) {
            scale = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w[b].scale)));
        } else {
            scale = _mm256_loadu_ps((*scales)[b]);
        }
        if constexpr (T == 1) {
            prefetch(w + b + (kTable ? kPiece : 0), sizeof(Block));
        }
        __m256i d[T];
        dot<T>(w[b], *codes, in, at + b, d);
#pragma GCC unroll 8
        for (int t = 0; t < T; ++t) {
            const __m256 s = _mm256_mul_ps(scale, _mm256_set1_ps(in.scale[at + b][t]));
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d[t]), s, acc[t]);
        }
    }
    for (int t = 0; t < T; ++t) {
        sums[t] = acc[t];
    }
}

// What the code below needs to know about a layout.
struct Layout {
    size_t block; // bytes of one without minimums
    void (*pack_rows)(const Tensor* w, uint64_t r, size_t first, size_t n, uint8_t* dst);
    void (*multiply[3])(const uint8_t* group, int first, const Codes* codes, const Scales* scales, const void* inputs, int at, int n, __m256* sums);
};

// What is in memory, and what the tiles for one and for several tokens read.
template <typename Packed, typename Block = Packed, typename Batch = Block>
constexpr Layout kLayout = {sizeof(Packed), pack_rows<Packed>, {multiply<Block, 1>, multiply<Batch, 4>, multiply<Batch, 8>}};

const Layout& layout(TensorType type) {
    switch (type) {
    case TensorType::Q4_0:
    case TensorType::Q4_1: return kLayout<T4x8, Q4x8, T4x8>; // for several tokens the table costs little
    case TensorType::MXFP4: return kLayout<T4x8>;
    case TensorType::IQ4_NL:
    case TensorType::IQ4_XS: return kLayout<T4x8, I4x8, Q8x8>;
    case TensorType::Q5_0:
    case TensorType::Q5_1: return kLayout<Q5x8>;
    default: return kLayout<Q8x8>;
    }
}

// Whether tiles can read a copy as it is.
bool is_direct(const Tensor* w, const void* packed) {
    return packed != nullptr && w->type != TensorType::MXFP4 && w->type != TensorType::IQ4_NL && w->type != TensorType::IQ4_XS;
}

size_t group_bytes(const Tensor* w) {
    return w->cols / 32 * (layout(w->type).block + (format(w->type).mins ? kMinBytes : 0));
}

// The scales of n blocks from a multiple of 8 on, for the types whose tiles do not read them from the blocks.
[[gnu::noinline]] void load_scales(TensorType type, const uint8_t* p, size_t stride, int n, Scales& out) {
    const auto load128 = [](const uint8_t* at) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(at)); };
    for (int b = 0; b < n; ++b, p += stride) {
        __m256 scale;
        if (type == TensorType::MXFP4) { // 2^(e - 128), but 0 if that is not a normal number
            const __m128i e = _mm_subs_epu16(_mm_and_si128(load128(p), _mm_set1_epi16(0xFF)), _mm_set1_epi16(1));
            scale = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(e), 23));
        } else if (type == TensorType::IQ4_NL) {
            scale = _mm256_cvtph_ps(load128(p));
        } else { // IQ4_XS, see pack_rows
            const int j = b % 8;
            const uint8_t* first = p - static_cast<size_t>(j) * stride;
            const auto bits = [](__m256i v, int from, int mask) { return _mm256_and_si256(_mm256_srl_epi32(v, _mm_cvtsi32_si128(from)), _mm256_set1_epi32(mask)); };
            const __m256i low = _mm256_inserti128_si256(_mm256_castsi128_si256(load128(first + 2 * stride)), load128(first + 3 * stride), 1);
            const __m256i high = _mm256_cvtepu16_epi32(load128(first + stride));
            const __m256i s = _mm256_or_si256(bits(low, 4 * j, 15), _mm256_slli_epi32(bits(high, 2 * j, 3), 4));
            scale = _mm256_mul_ps(_mm256_cvtph_ps(load128(first)), _mm256_cvtepi32_ps(_mm256_sub_epi32(s, _mm256_set1_epi32(32))));
        }
        _mm256_storeu_ps(out[b], scale);
    }
}

// For several tokens the values of IQ4 are looked up once, and the kernel of Q8_0 does the rest.
[[gnu::noinline]] void widen(const Q4x8* from, int n, Q8x8* to) {
    for (int b = 0; b < n; ++b) {
        for (int s = 0; s < 4; ++s) {
            __m256i q[2];
            iq4_values(load(from[b].q[s]), &q[0], &q[1]);
            store(to[b].q[s], q[0]);
            store(to[b].q[s + 4], q[1]);
        }
    }
}

// Adds the part of the minimums of n blocks to the sums. scale and input_sum are [n][T].
void add_mins(const uint8_t* mins, const float* scale, const int32_t* input_sum, int T, int n, __m256* sums) {
    for (int b = 0; b < n; ++b, mins += kMinBytes) {
        const __m256 m = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mins)));
        for (int t = 0; t < T; ++t, ++scale, ++input_sum) {
            // A scalar conversion would wait for the last sum, which was in the same register.
            const __m256 x = _mm256_mul_ps(_mm256_set1_ps(*scale), _mm256_cvtepi32_ps(_mm256_set1_epi32(*input_sum)));
            sums[t] = _mm256_fmadd_ps(m, x, sums[t]);
        }
    }
}

static_assert(sizeof(Inputs<1>) == sizeof(Inputs<4>) && sizeof(Inputs<1>) == sizeof(Inputs<8>));

// Tokens [first, first + count) in tiles of T >= count.
struct Slice {
    int first, count, T;
    alignas(64) union { // the members of all lie at the same places
        Inputs<1> one;
        Inputs<4> four;
        Inputs<8> eight;
    } in;
    __m256 sums[kPanel / kRows * 8];
    __m256 min_sums[kPanel / kRows * 8]; // apart, so that it does not matter how large a piece is
};

// `rows` <= kPanel rows from row0 on times some tokens. Time goes by in the functions it calls; "cold" keeps it small.
[[gnu::cold]] void multiply_rows(const Tensor* w, const void* packed, int row0, const Q8Act* x, size_t x_stride, Slice* slices, int n_slices, float* out, size_t out_stride, int rows) {
    const Layout& l = layout(w->type);
    const Format f = format(w->type);
    const int n_blocks = static_cast<int>(w->cols / 32);
    const bool iq4 = w->type == TensorType::IQ4_NL || w->type == TensorType::IQ4_XS;
    const bool half = !iq4 && w->type != TensorType::MXFP4;
    const int chunk = n_slices == 1 ? kChunk / slices[0].T : kPiece;
    const int piece = is_direct(w, packed) ? chunk : kPiece;
    const size_t stride = group_bytes(w);
    Scales scales;
    uint8_t copy[kPiece * (sizeof(Q8x8) + kMinBytes)];
    Q8x8 wide[kPiece];
    for (Slice* c = slices; c != slices + n_slices; ++c) {
        for (int i = 0; i < (rows + kRows - 1) / kRows * c->T; ++i) {
            c->sums[i] = _mm256_setzero_ps();
            if (f.mins) {
                c->min_sums[i] = _mm256_setzero_ps();
            }
        }
    }
    for (int b = 0; b < n_blocks; b += chunk) {
        const int n = std::min(chunk, n_blocks - b);
        for (Slice* c = slices; c != slices + n_slices; ++c) {
            const Q8Act* xs = x + static_cast<size_t>(c->first) * x_stride + b;
            switch (c->T) {
            case 8: rearrange<8>(xs, x_stride, c->count, n, c->in.eight); break;
            case 4: rearrange<4>(xs, x_stride, c->count, n, c->in.four); break;
            default: rearrange<1>(xs, x_stride, c->count, n, c->in.one);
            }
        }
        for (int r = 0; r < rows; r += kRows) {
            for (int at = 0; at < n; at += piece) {
                const int m = std::min(piece, n - at);
                const uint8_t* group = copy;
                int size = m;
                int first = 0;
                if (packed != nullptr) {
                    group = static_cast<const uint8_t*>(packed) + static_cast<size_t>((row0 + r) / kRows) * stride;
                    size = n_blocks;
                    first = b + at;
                } else {
                    l.pack_rows(w, static_cast<uint64_t>(row0 + r), static_cast<size_t>(b + at), static_cast<size_t>(m), copy);
                }
                const uint8_t* blocks = group + static_cast<size_t>(first) * l.block;
                const uint8_t* mins = group + static_cast<size_t>(size) * l.block + static_cast<size_t>(first) * kMinBytes;
                if (!half) {
                    load_scales(w->type, blocks, l.block, m, scales);
                }
                if (iq4 && slices[0].T != 1) {
                    widen(reinterpret_cast<const Q4x8*>(blocks), m, wide);
                }
                for (Slice* c = slices; c != slices + n_slices; ++c) {
                    const int i = r / kRows * c->T;
                    const bool is_wide = iq4 && c->T != 1;
                    l.multiply[c->T / 4](is_wide ? reinterpret_cast<const uint8_t*>(wide) : group, is_wide ? 0 : first, f.codes, half ? nullptr : &scales, &c->in, at, m, c->sums + i);
                    if (f.mins) {
                        add_mins(mins, c->in.one.scale[at * c->T], c->in.one.sum[at * c->T], c->T, m, c->min_sums + i);
                    }
                }
            }
        }
    }
    for (Slice* c = slices; c != slices + n_slices; ++c) {
        for (int i = 0; f.mins && i < (rows + kRows - 1) / kRows * c->T; ++i) {
            c->sums[i] = _mm256_add_ps(c->sums[i], c->min_sums[i]);
        }
        store_sums(c->sums, c->T, c->count, out + static_cast<size_t>(c->first) * out_stride, out_stride, rows);
    }
}

// Up to kSlices tiles of tokens share what has to be prepared for them.
template <int kSlices>
[[gnu::cold]] void multiply_all(const Tensor* w, const void* packed, const Q8Act* x, size_t x_stride, int n, float* out, size_t out_stride, int row0,
            int row1) {
    Slice slices[kSlices];
    for (int r = row0; r < row1; r += kPanel) {
        for (int t = 0; t < n;) {
            int k = 0;
            for (; k < kSlices && t < n; ++k) { // two or three tokens cost less as four than one by one
                const int T = n - t > 4 ? 8 : n - t > 1 ? 4 : 1;
                slices[k].first = t;
                slices[k].count = std::min(T, n - t);
                slices[k].T = T;
                t += T;
            }
            multiply_rows(w, packed, r, x, x_stride, slices, k, out + (r - row0), out_stride, std::min(kPanel, row1 - r));
        }
    }
}

void matmul(const Tensor* w, const void* packed, const Q8Act* x, size_t x_stride, int n, float* out, size_t out_stride, int row0,
            int row1) {
    (n == 1 || is_direct(w, packed) ? multiply_all<1> : multiply_all<4>)(w, packed, x, x_stride, n, out, out_stride, row0, row1);
}

size_t bytes(const Tensor* w) {
    return (w->rows + kRows - 1) / kRows * group_bytes(w);
}

void pack(const Tensor* w, void* dst) {
    auto* to = static_cast<uint8_t*>(dst);
    for (uint64_t r = 0; r < w->rows; r += kRows, to += group_bytes(w)) {
        layout(w->type).pack_rows(w, r, 0, w->cols / 32, to);
    }
}

constexpr PackedKernel kKernel = {bytes, pack, matmul};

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
        for_tokens<1, 8>(n, [&](int t, int tokens, auto tile) {
            const size_t at = static_cast<size_t>(t);
            limit_panel<tile>(rows, static_cast<int>(n_blocks), x + at * x_stride, slack + at * x_stride, x_stride, tokens,
                              out + at * out_stride + (r - row0), out_stride, std::min(kPanel, row1 - r));
        });
    }
}

const PackedKernel* packed_kernel_plain(const Tensor* w) {
    return is_float(w->type) ? nullptr : w->split ? &kSplit : &kKernel;
}

} // namespace eng

#else

namespace eng {

const PackedKernel* packed_kernel_plain(const Tensor*) {
    return nullptr;
}

} // namespace eng

#endif
