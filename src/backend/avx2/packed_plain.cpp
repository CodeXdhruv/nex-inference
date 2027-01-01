#include "backend/avx2/packed.h"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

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
constexpr int kPiece = 32;  // blocks that a tile goes through at once; divides the chunks of all tiles
// Blocks to prefetch: a single token mostly waits for memory. The scales are read a piece at a time.
constexpr int kAhead = kPiece + 8;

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
void interleave_nibbles(const uint8_t* const* codes, uint8_t (*out)[32]) {
    __m256i v[4];
    for (int r = 0; r < 4; ++r) {
        v[r] = _mm256_loadu2_m128i(reinterpret_cast<const __m128i*>(codes[r + 4]), reinterpret_cast<const __m128i*>(codes[r]));
    }
    transpose4(v);
    for (int s = 0; s < 4; ++s) {
        store(out[s], v[s]);
    }
}

void interleave(const uint8_t* const* codes, Q4x8& out) {
    interleave_nibbles(codes, out.q);
}

void interleave(const uint8_t* const* codes, Q5x8& out) {
    interleave_nibbles(codes, out.q);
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

// How a type stores 32 columns, and what its codes stand for: scale * (code - offset) + minimum.
struct Format {
    size_t bytes; // in the file; the codes come last
    int16_t offset;
    bool mins;    // behind the scales in the file, behind all blocks of a group in a copy
};

Format format(TensorType type) {
    switch (type) {
    case TensorType::Q4_0: return {sizeof(Q4Block), 8, false};
    case TensorType::Q4_1: return {sizeof(Q4_1Block), 0, true};
    case TensorType::Q5_0: return {sizeof(Q5_0Block), 16, false};
    default: return {sizeof(Q8Block), 0, false};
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
        for (int i = 0; i < kRows; ++i) {
            std::memcpy(&to->scale[i], rows[i], sizeof(uint16_t));
            if (f.mins) {
                std::memcpy(mins, rows[i] + sizeof(uint16_t), sizeof(uint16_t));
                mins += sizeof(uint16_t);
            }
            rows[i] += f.bytes;
            codes[i] = rows[i] - sizeof(Block::q) / kRows;
        }
        interleave(codes, *to);
    }
}

// The inputs of T tokens in the order in which a tile reads them, for at most kChunk / T blocks.
struct Inputs {
    int32_t q[kChunk * 8];  // [blocks][8][T], four values each
    float scale[kChunk];    // [blocks][T]
    int32_t sums[kChunk];   // [blocks][T], two sums of 16 bits: of the first two and of the last two values of all steps
};

inline __m256i times_sums(int32_t sums, int factor) {
    return _mm256_madd_epi16(_mm256_set1_epi32(sums), _mm256_set1_epi16(static_cast<int16_t>(factor)));
}

// Fills in `n` blocks of `tokens` <= T tokens; the other tokens become zero.
template <int T>
void rearrange(const Q8Act* x, size_t x_stride, int tokens, int n, Inputs& in) {
    static constexpr Q8Act kZero = {};
    const auto add = [](const __m256i* v) { return _mm256_add_epi16(_mm256_add_epi16(v[0], v[1]), _mm256_add_epi16(v[2], v[3])); };
    for (int b = 0; b < n; ++b) {
        __m256i v[T];
        __m256i sums[8] = {};
        for (int t = 0; t < T; ++t) {
            const Q8Act& a = t < tokens ? x[static_cast<size_t>(t) * x_stride + static_cast<size_t>(b)] : kZero;
            in.scale[b * T + t] = a.scale;
            v[t] = load(a.qs);
            sums[t] = _mm256_maddubs_epi16(_mm256_set1_epi8(1), v[t]);
        }
        for (int t = 0; t < T; t += 4) {
            transpose4(sums + t);
            const __m256i s = add(sums + t);
            const __m128i four = _mm_add_epi16(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
            std::memcpy(in.sums + b * T + t, &four, std::min<size_t>(T, 4) * sizeof(int32_t));
        }
        auto* out = reinterpret_cast<uint8_t*>(in.q + b * 8 * T);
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
inline void dot(const Q8x8& w, int, const int32_t* x, const int32_t*, __m256i* acc) {
    for (int t = 0; t < T; ++t) {
        acc[t] = _mm256_setzero_si256();
    }
#pragma GCC unroll 1
    for (int s = 0; s < 8; ++s) {
        const __m256i q = load(w.q[s]);
        const __m256i abs = _mm256_sign_epi8(q, q);
#pragma GCC unroll 8
        for (int t = 0; t < T; ++t) {
            const __m256i pairs = _mm256_maddubs_epi16(abs, _mm256_sign_epi8(_mm256_set1_epi32(x[s * T + t]), q));
            add32(acc[t], widen(pairs));
        }
    }
}

// Four steps fit into 16 bits: 4 * 2 * 31 * 127 = 31496.
template <int T>
inline void dot(const Q5x8& w, int offset, const int32_t* x, const int32_t* sums, __m256i* acc) {
    __m256i high = load(w.high);
    for (int t = 0; t < T; ++t) {
        acc[t] = times_sums(sums[t], -offset);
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
                add16(pairs[t], _mm256_maddubs_epi16(q, _mm256_set1_epi32(x[(4 * half + s) * T + t])));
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
inline void dot_nibbles(const uint8_t (*q)[32], const int32_t* x, __m256i* pairs) {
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
            add16(pairs[t], _mm256_maddubs_epi16(low, _mm256_set1_epi32(x[s * T + t])));
            add16(pairs[t], _mm256_maddubs_epi16(high, _mm256_set1_epi32(x[(s + 4) * T + t])));
        }
    }
}

template <int T>
inline void dot(const Q4x8& w, int offset, const int32_t* x, const int32_t* sums, __m256i* acc) {
    __m256i pairs[T];
    dot_nibbles<T>(w.q, x, pairs);
#pragma GCC unroll 8
    for (int t = 0; t < T; ++t) {
        acc[t] = _mm256_sub_epi32(widen(pairs[t]), times_sums(sums[t], offset));
    }
}

inline void prefetch(const void* p, size_t bytes) {
    for (size_t line = 0; line < bytes; line += 64) {
        _mm_prefetch(static_cast<const char*>(p) + line, _MM_HINT_T0);
    }
}

// Eight rows of a packed matrix.
template <typename Block>
struct Group {
    static constexpr size_t kScales = 0; // where they start, and bytes to those of the next block
    static constexpr size_t kStride = sizeof(Block);

    const Block* blocks;

    Group(const uint8_t* p, int) : blocks(reinterpret_cast<const Block*>(p)) {}
    void ahead(int b) const { prefetch(blocks + b + kAhead, sizeof(Block)); }

    template <int T>
    void dot(int b, int offset, const int32_t* x, const int32_t* sums, __m256i* acc) const {
        eng::dot<T>(blocks[b], offset, x, sums, acc);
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
    static constexpr size_t kScales = kRows * sizeof(float);
    static constexpr size_t kStride = sizeof(Q4x8);

    const float* left_out; // [kRows]
    const Q4x8* high;
    const Low* low;
    int n_blocks;

    static size_t bytes(size_t n) { return kScales + n * (sizeof(Q4x8) + sizeof(Low)); }
    Group(const uint8_t* p, int n)
        : left_out(reinterpret_cast<const float*>(p)), high(reinterpret_cast<const Q4x8*>(left_out + kRows)),
          low(reinterpret_cast<const Low*>(high + n)), n_blocks(n) {}

    void ahead(int b) const {
        prefetch(high + b + kAhead, sizeof(Q4x8));
        prefetch(low + b + kAhead, sizeof(Low));
    }

    template <int T>
    void dot(int b, int, const int32_t* x, const int32_t* sums, __m256i* acc) const {
        __m256i upper[T];
        eng::dot<T>(high[b], 8, x, sums, upper);
        dot_nibbles<T>(low[b].q, x, acc);
        for (int t = 0; t < T; ++t) {
            acc[t] = _mm256_add_epi32(widen(acc[t]), _mm256_slli_epi32(upper[t], 4));
        }
    }
};

using Scales = float[kPiece][kRows];

// Adds the products of n <= kPiece blocks of eight rows, from `first` on, with the inputs from block `at` on to sums[token].
template <typename Block, int T>
void tile(const uint8_t* group, int n_blocks, int first, int offset, const Scales& scales, const Inputs& in, int at, int n, __m256* sums) {
    const Group<Block> w(group, n_blocks);
    __m256 acc[T];
    for (int t = 0; t < T; ++t) {
        acc[t] = sums[t];
    }
    for (int b = 0; b < n; ++b) {
        if constexpr (T == 1) {
            w.ahead(first + b);
        }
        __m256i d[T];
        w.template dot<T>(first + b, offset, in.q + (at + b) * 8 * T, in.sums + (at + b) * T, d);
        const __m256 scale = _mm256_loadu_ps(scales[b]);
#pragma GCC unroll 8
        for (int t = 0; t < T; ++t) {
            const __m256 s = _mm256_mul_ps(scale, _mm256_set1_ps(in.scale[(at + b) * T + t]));
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d[t]), s, acc[t]);
        }
    }
    for (int t = 0; t < T; ++t) {
        sums[t] = acc[t];
    }
}

// What the code below needs to know about a layout.
struct Layout {
    size_t scales, stride; // see Group
    size_t block;          // bytes of one without minimums
    size_t extra;          // bytes of a group besides its blocks
    void (*pack_rows)(const Tensor* w, uint64_t r, size_t first, size_t n, uint8_t* dst); // nullptr: always packed
    int few, many;         // tokens that the second and third tile take; the first takes one
    void (*tile[3])(const uint8_t* group, int n_blocks, int first, int offset, const Scales& scales, const Inputs& in, int at, int n, __m256* sums);
};

template <typename Block>
constexpr Layout kLayout = {0, sizeof(Block), sizeof(Block), 0, pack_rows<Block>, 4, 8, {tile<Block, 1>, tile<Block, 4>, tile<Block, 8>}};
// More tokens at once are only 15 % faster here, and whole products are rare.
constexpr Layout kSplitLayout = {kRows * sizeof(float), sizeof(Q4x8), sizeof(Q8x8), kRows * sizeof(float), nullptr, 1, 1, {tile<Low, 1>}};

const Layout& layout(const Tensor* w, bool split) {
    switch (w->type) {
    case TensorType::Q4_0:
    case TensorType::Q4_1: return kLayout<Q4x8>;
    case TensorType::Q5_0: return kLayout<Q5x8>;
    default: return split ? kSplitLayout : kLayout<Q8x8>;
    }
}

size_t group_bytes(const Tensor* w) {
    const Layout& l = layout(w, w->split);
    return l.extra + w->cols / 32 * (l.block + (format(w->type).mins ? kMinBytes : 0));
}

void rearrange(int T, const Q8Act* x, size_t x_stride, int tokens, int n, Inputs& in) {
    (T == 8 ? rearrange<8> : T == 4 ? rearrange<4> : rearrange<1>)(x, x_stride, tokens, n, in);
}

void load_scales(const uint8_t* p, size_t stride, int n, Scales& out) {
    for (int b = 0; b < n; ++b, p += stride) {
        _mm256_storeu_ps(out[b], _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))));
    }
}

// Adds the part of the minimums to the sums.
void add_mins(const uint8_t* mins, const float* scale, const int32_t* input_sums, int T, int n, __m256* sums) {
    for (int b = 0; b < n; ++b, mins += kMinBytes) {
        const __m256 m = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mins)));
        for (int t = 0; t < T; ++t, ++scale, ++input_sums) {
            sums[t] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(times_sums(*input_sums, 1)), _mm256_set1_ps(*scale)), m, sums[t]);
        }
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

// `rows` <= kPanel rows from row0 on times `tokens` <= T tokens. Without a copy, pieces of one are made on the way, for
// the same results.
void panel(const Tensor* w, const void* packed, int row0, const Q8Act* x, size_t x_stride, int T, int tokens, float* out, size_t out_stride, int rows) {
    const Layout& l = layout(w, w->split && packed != nullptr);
    const Format f = format(w->type);
    const int n_blocks = static_cast<int>(w->cols / 32);
    Inputs in;
    Scales scales;
    uint8_t copy[kPiece * (sizeof(Q8x8) + kMinBytes)];
    __m256 sums[kPanel / kRows * 8];
    std::memset(sums, 0, static_cast<size_t>((rows + kRows - 1) / kRows * T) * sizeof(sums[0]));
    for (int b = 0; b < n_blocks; b += kChunk / T) {
        const int n = std::min(kChunk / T, n_blocks - b);
        rearrange(T, x + b, x_stride, tokens, n, in);
        for (int r = 0; r < rows; r += kRows) {
            __m256* sum = sums + r / kRows * T;
            for (int at = 0; at < n; at += kPiece) {
                const int m = std::min(kPiece, n - at);
                const uint8_t* group = copy;
                int size = m;
                int first = 0;
                if (packed != nullptr) {
                    group = static_cast<const uint8_t*>(packed) + static_cast<size_t>((row0 + r) / kRows) * group_bytes(w);
                    size = n_blocks;
                    first = b + at;
                } else {
                    l.pack_rows(w, static_cast<uint64_t>(row0 + r), static_cast<size_t>(b + at), static_cast<size_t>(m), copy);
                }
                load_scales(group + l.scales + static_cast<size_t>(first) * l.stride, l.stride, m, scales);
                l.tile[T / 4](group, size, first, f.offset, scales, in, at, m, sum);
                if (f.mins) {
                    add_mins(group + static_cast<size_t>(size) * l.block + static_cast<size_t>(first) * kMinBytes, in.scale + at * T, in.sums + at * T, T, m, sum);
                }
            }
        }
    }
    store_sums(sums, T, tokens, out, out_stride, rows);
}

// Calls fn(first token, number of tokens, T) for all n tokens; T says how many a kernel takes at once.
// Two or three tokens cost less as four than one by one.
template <typename F>
void for_tokens(int n, int few, int many, F fn) {
    for (int t = 0; t < n;) {
        const int T = n - t > 4 ? many : n - t > 1 ? few : 1;
        fn(t, std::min(T, n - t), T);
        t += T;
    }
}

void matmul(const Tensor* w, const void* packed, const Q8Act* x, size_t x_stride, int n, float* out, size_t out_stride,
            int row0, int row1) {
    const Layout& l = layout(w, w->split && packed != nullptr);
    for (int r = row0; r < row1; r += kPanel) {
        for_tokens(n, l.few, l.many, [&](int t, int tokens, int T) {
            const size_t at = static_cast<size_t>(t);
            panel(w, packed, r, x + at * x_stride, x_stride, T, tokens, out + at * out_stride + (r - row0), out_stride, std::min(kPanel, row1 - r));
        });
    }
}

size_t bytes(const Tensor* w) {
    return (w->rows + kRows - 1) / kRows * group_bytes(w);
}

void pack_split(const Tensor* w, uint8_t* p) {
    static constexpr Q8Block kZero = {};
    const uint64_t n_blocks = w->cols / 32;
    for (uint64_t r0 = 0; r0 < w->rows; r0 += kRows, p += Group<Low>::bytes(n_blocks)) {
        auto* left_out = reinterpret_cast<float*>(p);
        auto* high = reinterpret_cast<Q4x8*>(left_out + kRows);
        auto* low = reinterpret_cast<Low*>(high + n_blocks);
        std::fill_n(left_out, kRows, 0.0f);
        for (uint64_t b = 0; b < n_blocks; ++b) {
            uint8_t halves[2][kRows][16];
            const uint8_t* rows[2][kRows];
            for (uint64_t r = 0; r < kRows; ++r) {
                const Q8Block& q = r0 + r < w->rows ? static_cast<const Q8Block*>(w->data)[(r0 + r) * n_blocks + b] : kZero;
                int squares = 0; // of 2 * low - 15
                for (int i = 0; i < 16; ++i) {
                    const int x0 = q.qs[i] + 128;
                    const int x1 = q.qs[i + 16] + 128;
                    halves[0][r][i] = static_cast<uint8_t>(x0 / 16 + x1 / 16 * 16);
                    halves[1][r][i] = static_cast<uint8_t>(x0 % 16 + x1 % 16 * 16);
                    squares += (2 * (x0 % 16) - 15) * (2 * (x0 % 16) - 15) + (2 * (x1 % 16) - 15) * (2 * (x1 % 16) - 15);
                }
                rows[0][r] = halves[0][r];
                rows[1][r] = halves[1][r];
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

void pack(const Tensor* w, void* dst) {
    auto* to = static_cast<uint8_t*>(dst);
    if (w->split) {
        pack_split(w, to);
        return;
    }
    for (uint64_t r = 0; r < w->rows; r += kRows, to += group_bytes(w)) {
        layout(w, false).pack_rows(w, r, 0, w->cols / 32, to);
    }
}

// Adds blocks [first, first + n) of a group to the limits of its rows.
template <int T>
void limit_tile(const Group<Low>& w, int first, const Inputs& in, const Slack (*slack)[T], int n, __m256* sums) {
    const __m256 left_out = _mm256_loadu_ps(w.left_out);
    __m256 acc[T];
    for (int t = 0; t < T; ++t) {
        acc[t] = sums[t];
    }
    for (int b = 0; b < n; ++b) {
        if constexpr (T == 1) {
            // Skips the lower halves.
            const int at = first + b + 10;
            const size_t skip = at < w.n_blocks ? 0 : static_cast<size_t>(w.n_blocks) * sizeof(Low);
            prefetch(reinterpret_cast<const uint8_t*>(w.high + at) + skip, sizeof(Q4x8));
        }
        __m256i d[T];
        dot<T>(w.high[first + b], 8, in.q + b * 8 * T, in.sums + b * T, d);
        const __m256 scale = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w.high[first + b].scale)));
#pragma GCC unroll 8
        for (int t = 0; t < T; ++t) {
            // Twice the product with 16 * (high - 8) + 7.5
            const __m256i twice = _mm256_add_epi32(_mm256_slli_epi32(d[t], 5), times_sums(in.sums[b * T + t], 15));
            __m256 v = _mm256_fmadd_ps(left_out, _mm256_set1_ps(slack[b][t].slope), _mm256_set1_ps(slack[b][t].fixed));
            v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(twice), _mm256_set1_ps(0.5f * in.scale[b * T + t]), v);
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
    Inputs in;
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
            limit_tile<T>(Group<Low>(w + static_cast<size_t>(r / kRows) * group_bytes, n_blocks), b, in, s, n, sums[r / kRows]);
        }
    }
    store_limits(sums[0], T, tokens, out, out_stride, rows);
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
        for_tokens(n, 1, 8, [&](int t, int tokens, int T) {
            const size_t at = static_cast<size_t>(t);
            (T == 8 ? limit_panel<8> : limit_panel<1>)(rows, static_cast<int>(n_blocks), x + at * x_stride, slack + at * x_stride, x_stride, tokens,
                              out + at * out_stride + (r - row0), out_stride, std::min(kPanel, row1 - r));
        });
    }
}

const PackedKernel* packed_kernel_plain() {
    return &kKernel;
}

} // namespace eng

#else

namespace eng {

const PackedKernel* packed_kernel_plain() {
    return nullptr;
}

} // namespace eng

#endif
