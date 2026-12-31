#include "backend/backend.h"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)

#include <immintrin.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace eng {

namespace {

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline float load_f16(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    return f16_to_f32(h);
#endif
}

inline __m256 fmadd_f32(__m256 a, __m256 b, __m256 acc) {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, acc);
#else
    return _mm256_add_ps(acc, _mm256_mul_ps(a, b));
#endif
}

inline float hsum_f32(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    return _mm_cvtss_f32(s);
}

inline float hmax_f32(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55));
    return _mm_cvtss_f32(m);
}

inline int32_t hsum_i32_128(__m128i s) {
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

inline int32_t hsum_i32(__m256i v) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    return hsum_i32_128(_mm_add_epi32(lo, hi));
}

inline int32_t hsum_s8_32(__m256i vx) {
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    return hsum_i32(_mm256_madd_epi16(ones16, _mm256_maddubs_epi16(ones8, vx)));
}

inline __m256i dot_u8_s8_32_i32(__m256i wu, __m256i xs) {
    const __m256i prod = _mm256_maddubs_epi16(wu, xs);
    return _mm256_madd_epi16(_mm256_set1_epi16(1), prod);
}

inline __m256i dot_s8_s8_32_i32(__m256i vw, __m256i vx) {
    const __m256i ax = _mm256_sign_epi8(vw, vw);
    const __m256i sy = _mm256_sign_epi8(vx, vw);
    const __m256i prod = _mm256_maddubs_epi16(ax, sy);
    return _mm256_madd_epi16(_mm256_set1_epi16(1), prod);
}

inline int32_t dot_s8_s8_32(const int8_t* w, const int8_t* x) {
    const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
    const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
    return hsum_i32(dot_s8_s8_32_i32(vw, vx));
}

inline int32_t dot_s8_s8_16(__m128i vw, __m128i vx) {
    const __m128i ax = _mm_sign_epi8(vw, vw);
    const __m128i sy = _mm_sign_epi8(vx, vw);
    const __m128i prod = _mm_maddubs_epi16(ax, sy);
    return hsum_i32_128(_mm_madd_epi16(_mm_set1_epi16(1), prod));
}

inline __m256i load_q4_u8_32(const uint8_t* qs, __m128i mask0f) {
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i lo = _mm_and_si128(bytes, mask0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

void avx2_quantize_q8(const float* x, Q8Act* out, uint64_t cols) {
    const uint64_t n_blocks = cols / 32;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    for (uint64_t b = 0; b < n_blocks; ++b) {
        const float* xp = x + b * 32;
        const __m256 v0 = _mm256_loadu_ps(xp + 0);
        const __m256 v1 = _mm256_loadu_ps(xp + 8);
        const __m256 v2 = _mm256_loadu_ps(xp + 16);
        const __m256 v3 = _mm256_loadu_ps(xp + 24);

        const __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask),
                                         _mm256_and_ps(v1, abs_mask));
        const __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask),
                                         _mm256_and_ps(v3, abs_mask));
        const float amax = hmax_f32(_mm256_max_ps(m01, m23));

        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        out[b].scale = d;

        const __m256 vid = _mm256_set1_ps(id);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));

        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        const __m256i packed = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[b].qs), packed);
    }
}

inline float dot_q8_q8_block(const Q8Block& w, const Q8Act& x) {
    return (load_f16(w.scale) * x.scale) * static_cast<float>(dot_s8_s8_32(w.qs, x.qs));
}

inline float dot_q4_q8_block(const Q4Block& w, const __m256i vx,
                             int32_t sum_x, float x_scale, __m128i mask0f) {
    const __m256i wu = load_q4_u8_32(w.qs, mask0f);
    const int32_t sumi = hsum_i32(dot_u8_s8_32_i32(wu, vx)) - 8 * sum_x;
    return (load_f16(w.scale) * x_scale) * static_cast<float>(sumi);
}

inline float dot_q4_1_q8_block(const Q4_1Block& w, const Q8Act& x, __m128i mask0f) {
    const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.qs));
    const __m256i wu = load_q4_u8_32(w.qs, mask0f);
    const int32_t sumi = hsum_i32(dot_u8_s8_32_i32(wu, vx));
    const int32_t sum_x = hsum_s8_32(vx);
    const float scale = load_f16(w.scale);
    const float min_val = load_f16(w.min);
    return (scale * x.scale) * static_cast<float>(sumi)
         + (min_val * x.scale) * static_cast<float>(sum_x);
}

// Expands 32 5-bit weights to signed bytes in [-16, 15].
inline __m256i load_q5_0_s8_32(const Q5_0Block& w) {
    const __m256i lo4 = load_q4_u8_32(w.qs, _mm_set1_epi8(0x0F));

    // Spread the 32 high bits so that byte j is 0xFF when bit j is set.
    int32_t qh = 0;
    std::memcpy(&qh, w.qh, sizeof(qh));
    const __m256i byte_idx = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202,
                                               0x0101010101010101, 0x0000000000000000);
    const __m256i bit_mask = _mm256_set1_epi64x(static_cast<int64_t>(0x8040201008040201ULL));
    const __m256i bits = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(qh), byte_idx), bit_mask);
    const __m256i is_set = _mm256_cmpeq_epi8(bits, bit_mask);

    // A clear high bit means the value is lo4 - 16, i.e. lo4 | 0xF0.
    return _mm256_or_si256(lo4, _mm256_andnot_si256(is_set, _mm256_set1_epi8(static_cast<char>(0xF0))));
}

// Multiplies rows of 32-weight blocks, 4 rows at a time. `load` expands one block to signed bytes.
template <typename Block, typename Load>
inline void matmul_s8_blocks(const uint8_t* base, size_t row_bytes, uint64_t n_blocks,
                             const Q8Act* x, float* out, int row0, int row1, Load load) {
    const auto row = [&](int r) {
        return reinterpret_cast<const Block*>(base + static_cast<size_t>(r) * row_bytes);
    };
    const auto accumulate = [&](const Block& w, __m256i vx, float x_scale, __m256 acc) {
        const __m256 dot = _mm256_cvtepi32_ps(dot_s8_s8_32_i32(load(w), vx));
        return fmadd_f32(_mm256_set1_ps(load_f16(w.scale) * x_scale), dot, acc);
    };

    int r = row0;
    for (; r + 4 <= row1; r += 4) {
        const Block* b0 = row(r + 0);
        const Block* b1 = row(r + 1);
        const Block* b2 = row(r + 2);
        const Block* b3 = row(r + 3);
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (uint64_t b = 0; b < n_blocks; ++b) {
            const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs));
            acc0 = accumulate(b0[b], vx, x[b].scale, acc0);
            acc1 = accumulate(b1[b], vx, x[b].scale, acc1);
            acc2 = accumulate(b2[b], vx, x[b].scale, acc2);
            acc3 = accumulate(b3[b], vx, x[b].scale, acc3);
        }
        out[r + 0] = hsum_f32(acc0);
        out[r + 1] = hsum_f32(acc1);
        out[r + 2] = hsum_f32(acc2);
        out[r + 3] = hsum_f32(acc3);
    }
    for (; r < row1; ++r) {
        const Block* blocks = row(r);
        __m256 acc = _mm256_setzero_ps();
        for (uint64_t b = 0; b < n_blocks; ++b) {
            const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs));
            acc = accumulate(blocks[b], vx, x[b].scale, acc);
        }
        out[r] = hsum_f32(acc);
    }
}

inline float dot_q4_k_q8_block(const Q4KBlock& blk, const Q8Act* x, __m256i mask0f) {
    const float d = load_f16(blk.d);
    const float dmin = load_f16(blk.dmin);
    float sum = 0.0f;

    for (int chunk = 0; chunk < 4; ++chunk) {
        const int is = chunk * 2;
        uint8_t sc1 = 0;
        uint8_t m1 = 0;
        uint8_t sc2 = 0;
        uint8_t m2 = 0;
        get_scale_min_k4(is + 0, blk.scales, sc1, m1);
        get_scale_min_k4(is + 1, blk.scales, sc2, m2);

        const __m256i bytes = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(blk.qs + chunk * 32));
        const __m256i lo = _mm256_and_si256(bytes, mask0f);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask0f);

        const Q8Act& xb0 = x[is + 0];
        const Q8Act& xb1 = x[is + 1];
        const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb0.qs));
        const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb1.qs));

        sum += (d * static_cast<float>(sc1) * xb0.scale)
                   * static_cast<float>(hsum_i32(dot_u8_s8_32_i32(lo, vx0)))
             - (dmin * static_cast<float>(m1) * xb0.scale)
                   * static_cast<float>(hsum_s8_32(vx0));
        sum += (d * static_cast<float>(sc2) * xb1.scale)
                   * static_cast<float>(hsum_i32(dot_u8_s8_32_i32(hi, vx1)))
             - (dmin * static_cast<float>(m2) * xb1.scale)
                   * static_cast<float>(hsum_s8_32(vx1));
    }

    return sum;
}

inline float dot_q4_k_q8_chunk(const Q4KBlock& blk, int chunk,
                               float d, float dmin,
                               __m256i vx0, __m256i vx1,
                               float sum_x0, float sum_x1,
                               float xs0, float xs1,
                               __m256i mask0f) {
    const int is = chunk * 2;
    uint8_t sc1 = 0;
    uint8_t m1 = 0;
    uint8_t sc2 = 0;
    uint8_t m2 = 0;
    get_scale_min_k4(is + 0, blk.scales, sc1, m1);
    get_scale_min_k4(is + 1, blk.scales, sc2, m2);

    const __m256i bytes = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(blk.qs + chunk * 32));
    const __m256i lo = _mm256_and_si256(bytes, mask0f);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask0f);

    const float s0 = (d * static_cast<float>(sc1) * xs0)
                         * static_cast<float>(hsum_i32(dot_u8_s8_32_i32(lo, vx0)))
                   - (dmin * static_cast<float>(m1) * xs0) * sum_x0;
    const float s1 = (d * static_cast<float>(sc2) * xs1)
                         * static_cast<float>(hsum_i32(dot_u8_s8_32_i32(hi, vx1)))
                   - (dmin * static_cast<float>(m2) * xs1) * sum_x1;
    return s0 + s1;
}

inline float dot_q6_k_q8_sub(const Q6KBlock& blk, int n, int is,
                             __m128i vx0, __m128i vx1, __m128i vx2, __m128i vx3,
                             float xs0, float xs1, float xs2, float xs3,
                             __m128i mask0f, __m128i mask30, __m128i offset32) {
    const float d = load_f16(blk.d);
    const int off = is * 16;
    const uint8_t* ql = blk.ql + n * 64 + off;
    const uint8_t* qh = blk.qh + n * 32 + off;
    const int8_t* sc = blk.scales + n * 8;

    const __m128i ql0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + 0));
    const __m128i ql1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + 32));
    const __m128i qh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh));

    const __m128i q1 = _mm_sub_epi8(
        _mm_or_si128(_mm_and_si128(ql0, mask0f),
                     _mm_and_si128(_mm_slli_epi16(qh0, 4), mask30)),
        offset32);
    const __m128i q2 = _mm_sub_epi8(
        _mm_or_si128(_mm_and_si128(ql1, mask0f),
                     _mm_and_si128(_mm_slli_epi16(qh0, 2), mask30)),
        offset32);
    const __m128i q3 = _mm_sub_epi8(
        _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), mask0f),
                     _mm_and_si128(qh0, mask30)),
        offset32);
    const __m128i q4 = _mm_sub_epi8(
        _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), mask0f),
                     _mm_and_si128(_mm_srli_epi16(qh0, 2), mask30)),
        offset32);

    const float s0 = (d * xs0 * static_cast<float>(sc[is + 0]))
                   * static_cast<float>(dot_s8_s8_16(q1, vx0));
    const float s1 = (d * xs1 * static_cast<float>(sc[is + 2]))
                   * static_cast<float>(dot_s8_s8_16(q2, vx1));
    const float s2 = (d * xs2 * static_cast<float>(sc[is + 4]))
                   * static_cast<float>(dot_s8_s8_16(q3, vx2));
    const float s3 = (d * xs3 * static_cast<float>(sc[is + 6]))
                   * static_cast<float>(dot_s8_s8_16(q4, vx3));
    return (s0 + s1) + (s2 + s3);
}

inline float dot_q6_k_q8_block(const Q6KBlock& blk, const Q8Act* x,
                               __m128i mask0f, __m128i mask30, __m128i offset32) {
    float sum = 0.0f;
    for (int n = 0; n < 2; ++n) {
        const Q8Act* xb = x + n * 4;
        for (int is = 0; is < 2; ++is) {
            const int off = is * 16;
            const __m128i vx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb[0].qs + off));
            const __m128i vx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb[1].qs + off));
            const __m128i vx2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb[2].qs + off));
            const __m128i vx3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb[3].qs + off));
            sum += dot_q6_k_q8_sub(blk, n, is, vx0, vx1, vx2, vx3,
                                   xb[0].scale, xb[1].scale, xb[2].scale, xb[3].scale,
                                   mask0f, mask30, offset32);
        }
    }
    return sum;
}

void avx2_matmul_q8(const Tensor* w, const Q8Act* x, float* out, int row0, int row1) {
    const uint8_t* base = static_cast<const uint8_t*>(w->data);
    const size_t row_bytes = tensor_row_bytes(w->type, w->cols);
    const uint64_t n_blocks = w->cols / 32;

    switch (w->type) {
    case TensorType::Q8_0: {
        int r = row0;
        for (; r + 4 <= row1; r += 4) {
            const Q8Block* b0 = reinterpret_cast<const Q8Block*>(base + static_cast<size_t>(r + 0) * row_bytes);
            const Q8Block* b1 = reinterpret_cast<const Q8Block*>(base + static_cast<size_t>(r + 1) * row_bytes);
            const Q8Block* b2 = reinterpret_cast<const Q8Block*>(base + static_cast<size_t>(r + 2) * row_bytes);
            const Q8Block* b3 = reinterpret_cast<const Q8Block*>(base + static_cast<size_t>(r + 3) * row_bytes);
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            for (uint64_t b = 0; b < n_blocks; ++b) {
                const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs));
                const float xs = x[b].scale;
                s0 += (load_f16(b0[b].scale) * xs) * static_cast<float>(hsum_i32(dot_s8_s8_32_i32(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0[b].qs)), vx)));
                s1 += (load_f16(b1[b].scale) * xs) * static_cast<float>(hsum_i32(dot_s8_s8_32_i32(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1[b].qs)), vx)));
                s2 += (load_f16(b2[b].scale) * xs) * static_cast<float>(hsum_i32(dot_s8_s8_32_i32(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2[b].qs)), vx)));
                s3 += (load_f16(b3[b].scale) * xs) * static_cast<float>(hsum_i32(dot_s8_s8_32_i32(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3[b].qs)), vx)));
            }
            out[r + 0] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
        }
        for (; r + 2 <= row1; r += 2) {
            const Q8Block* b0 = reinterpret_cast<const Q8Block*>(base + static_cast<size_t>(r + 0) * row_bytes);
            const Q8Block* b1 = reinterpret_cast<const Q8Block*>(base + static_cast<size_t>(r + 1) * row_bytes);
            float s0 = 0.0f;
            float s1 = 0.0f;
            for (uint64_t b = 0; b < n_blocks; ++b) {
                const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs));
                const float xs = x[b].scale;
                s0 += (load_f16(b0[b].scale) * xs) * static_cast<float>(hsum_i32(dot_s8_s8_32_i32(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0[b].qs)), vx)));
                s1 += (load_f16(b1[b].scale) * xs) * static_cast<float>(hsum_i32(dot_s8_s8_32_i32(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1[b].qs)), vx)));
            }
            out[r + 0] = s0;
            out[r + 1] = s1;
        }
        for (; r < row1; ++r) {
            const Q8Block* blocks = reinterpret_cast<const Q8Block*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t b = 0; b < n_blocks; ++b) {
                sum += dot_q8_q8_block(blocks[b], x[b]);
            }
            out[r] = sum;
        }
        break;
    }

    case TensorType::Q4_0: {
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        int r = row0;
        for (; r + 4 <= row1; r += 4) {
            const Q4Block* b0 = reinterpret_cast<const Q4Block*>(base + static_cast<size_t>(r + 0) * row_bytes);
            const Q4Block* b1 = reinterpret_cast<const Q4Block*>(base + static_cast<size_t>(r + 1) * row_bytes);
            const Q4Block* b2 = reinterpret_cast<const Q4Block*>(base + static_cast<size_t>(r + 2) * row_bytes);
            const Q4Block* b3 = reinterpret_cast<const Q4Block*>(base + static_cast<size_t>(r + 3) * row_bytes);
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            for (uint64_t b = 0; b < n_blocks; ++b) {
                const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs));
                const int32_t sum_x = hsum_s8_32(vx);
                const float xs = x[b].scale;
                s0 += dot_q4_q8_block(b0[b], vx, sum_x, xs, mask0f);
                s1 += dot_q4_q8_block(b1[b], vx, sum_x, xs, mask0f);
                s2 += dot_q4_q8_block(b2[b], vx, sum_x, xs, mask0f);
                s3 += dot_q4_q8_block(b3[b], vx, sum_x, xs, mask0f);
            }
            out[r + 0] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
        }
        for (; r + 2 <= row1; r += 2) {
            const Q4Block* b0 = reinterpret_cast<const Q4Block*>(base + static_cast<size_t>(r + 0) * row_bytes);
            const Q4Block* b1 = reinterpret_cast<const Q4Block*>(base + static_cast<size_t>(r + 1) * row_bytes);
            float s0 = 0.0f;
            float s1 = 0.0f;
            for (uint64_t b = 0; b < n_blocks; ++b) {
                const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs));
                const int32_t sum_x = hsum_s8_32(vx);
                const float xs = x[b].scale;
                s0 += dot_q4_q8_block(b0[b], vx, sum_x, xs, mask0f);
                s1 += dot_q4_q8_block(b1[b], vx, sum_x, xs, mask0f);
            }
            out[r + 0] = s0;
            out[r + 1] = s1;
        }
        for (; r < row1; ++r) {
            const Q4Block* blocks = reinterpret_cast<const Q4Block*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t b = 0; b < n_blocks; ++b) {
                const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs));
                sum += dot_q4_q8_block(blocks[b], vx, hsum_s8_32(vx), x[b].scale, mask0f);
            }
            out[r] = sum;
        }
        break;
    }

    case TensorType::Q4_1: {
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        for (int r = row0; r < row1; ++r) {
            const Q4_1Block* blocks = reinterpret_cast<const Q4_1Block*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t b = 0; b < n_blocks; ++b) {
                sum += dot_q4_1_q8_block(blocks[b], x[b], mask0f);
            }
            out[r] = sum;
        }
        break;
    }

    case TensorType::Q5_0:
        matmul_s8_blocks<Q5_0Block>(base, row_bytes, n_blocks, x, out, row0, row1, load_q5_0_s8_32);
        break;

    case TensorType::Q4_K: {
        const uint64_t n_super = w->cols / 256;
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        int r = row0;
        for (; r + 4 <= row1; r += 4) {
            const Q4KBlock* b0 = reinterpret_cast<const Q4KBlock*>(base + static_cast<size_t>(r + 0) * row_bytes);
            const Q4KBlock* b1 = reinterpret_cast<const Q4KBlock*>(base + static_cast<size_t>(r + 1) * row_bytes);
            const Q4KBlock* b2 = reinterpret_cast<const Q4KBlock*>(base + static_cast<size_t>(r + 2) * row_bytes);
            const Q4KBlock* b3 = reinterpret_cast<const Q4KBlock*>(base + static_cast<size_t>(r + 3) * row_bytes);
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            for (uint64_t b = 0; b < n_super; ++b) {
                const Q8Act* xb = x + b * 8;
                const float d0 = load_f16(b0[b].d), dm0 = load_f16(b0[b].dmin);
                const float d1 = load_f16(b1[b].d), dm1 = load_f16(b1[b].dmin);
                const float d2 = load_f16(b2[b].d), dm2 = load_f16(b2[b].dmin);
                const float d3 = load_f16(b3[b].d), dm3 = load_f16(b3[b].dmin);
                for (int chunk = 0; chunk < 4; ++chunk) {
                    const Q8Act& xb0 = xb[chunk * 2 + 0];
                    const Q8Act& xb1 = xb[chunk * 2 + 1];
                    const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb0.qs));
                    const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb1.qs));
                    const float sum_x0 = static_cast<float>(hsum_s8_32(vx0));
                    const float sum_x1 = static_cast<float>(hsum_s8_32(vx1));
                    s0 += dot_q4_k_q8_chunk(b0[b], chunk, d0, dm0, vx0, vx1, sum_x0, sum_x1, xb0.scale, xb1.scale, mask0f);
                    s1 += dot_q4_k_q8_chunk(b1[b], chunk, d1, dm1, vx0, vx1, sum_x0, sum_x1, xb0.scale, xb1.scale, mask0f);
                    s2 += dot_q4_k_q8_chunk(b2[b], chunk, d2, dm2, vx0, vx1, sum_x0, sum_x1, xb0.scale, xb1.scale, mask0f);
                    s3 += dot_q4_k_q8_chunk(b3[b], chunk, d3, dm3, vx0, vx1, sum_x0, sum_x1, xb0.scale, xb1.scale, mask0f);
                }
            }
            out[r + 0] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
        }
        for (; r + 2 <= row1; r += 2) {
            const Q4KBlock* b0 = reinterpret_cast<const Q4KBlock*>(base + static_cast<size_t>(r + 0) * row_bytes);
            const Q4KBlock* b1 = reinterpret_cast<const Q4KBlock*>(base + static_cast<size_t>(r + 1) * row_bytes);
            float s0 = 0.0f;
            float s1 = 0.0f;
            for (uint64_t b = 0; b < n_super; ++b) {
                const Q8Act* xb = x + b * 8;
                const float d0 = load_f16(b0[b].d), dm0 = load_f16(b0[b].dmin);
                const float d1 = load_f16(b1[b].d), dm1 = load_f16(b1[b].dmin);
                for (int chunk = 0; chunk < 4; ++chunk) {
                    const Q8Act& xb0 = xb[chunk * 2 + 0];
                    const Q8Act& xb1 = xb[chunk * 2 + 1];
                    const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb0.qs));
                    const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb1.qs));
                    const float sum_x0 = static_cast<float>(hsum_s8_32(vx0));
                    const float sum_x1 = static_cast<float>(hsum_s8_32(vx1));
                    s0 += dot_q4_k_q8_chunk(b0[b], chunk, d0, dm0, vx0, vx1, sum_x0, sum_x1, xb0.scale, xb1.scale, mask0f);
                    s1 += dot_q4_k_q8_chunk(b1[b], chunk, d1, dm1, vx0, vx1, sum_x0, sum_x1, xb0.scale, xb1.scale, mask0f);
                }
            }
            out[r + 0] = s0;
            out[r + 1] = s1;
        }
        for (; r < row1; ++r) {
            const Q4KBlock* blocks = reinterpret_cast<const Q4KBlock*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t b = 0; b < n_super; ++b) {
                sum += dot_q4_k_q8_block(blocks[b], x + b * 8, mask0f);
            }
            out[r] = sum;
        }
        break;
    }

    case TensorType::Q6_K: {
        const uint64_t n_super = w->cols / 256;
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const __m128i mask30 = _mm_set1_epi8(0x30);
        const __m128i offset32 = _mm_set1_epi8(32);
        int r = row0;
        for (; r + 4 <= row1; r += 4) {
            const Q6KBlock* b0 = reinterpret_cast<const Q6KBlock*>(base + static_cast<size_t>(r + 0) * row_bytes);
            const Q6KBlock* b1 = reinterpret_cast<const Q6KBlock*>(base + static_cast<size_t>(r + 1) * row_bytes);
            const Q6KBlock* b2 = reinterpret_cast<const Q6KBlock*>(base + static_cast<size_t>(r + 2) * row_bytes);
            const Q6KBlock* b3 = reinterpret_cast<const Q6KBlock*>(base + static_cast<size_t>(r + 3) * row_bytes);
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            for (uint64_t b = 0; b < n_super; ++b) {
                const Q8Act* xb = x + b * 8;
                for (int n = 0; n < 2; ++n) {
                    const Q8Act* xn = xb + n * 4;
                    for (int is = 0; is < 2; ++is) {
                        const int off = is * 16;
                        const __m128i vx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xn[0].qs + off));
                        const __m128i vx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xn[1].qs + off));
                        const __m128i vx2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xn[2].qs + off));
                        const __m128i vx3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xn[3].qs + off));
                        const float xs0 = xn[0].scale, xs1 = xn[1].scale, xs2 = xn[2].scale, xs3 = xn[3].scale;
                        s0 += dot_q6_k_q8_sub(b0[b], n, is, vx0, vx1, vx2, vx3, xs0, xs1, xs2, xs3, mask0f, mask30, offset32);
                        s1 += dot_q6_k_q8_sub(b1[b], n, is, vx0, vx1, vx2, vx3, xs0, xs1, xs2, xs3, mask0f, mask30, offset32);
                        s2 += dot_q6_k_q8_sub(b2[b], n, is, vx0, vx1, vx2, vx3, xs0, xs1, xs2, xs3, mask0f, mask30, offset32);
                        s3 += dot_q6_k_q8_sub(b3[b], n, is, vx0, vx1, vx2, vx3, xs0, xs1, xs2, xs3, mask0f, mask30, offset32);
                    }
                }
            }
            out[r + 0] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
        }
        for (; r + 2 <= row1; r += 2) {
            const Q6KBlock* b0 = reinterpret_cast<const Q6KBlock*>(base + static_cast<size_t>(r + 0) * row_bytes);
            const Q6KBlock* b1 = reinterpret_cast<const Q6KBlock*>(base + static_cast<size_t>(r + 1) * row_bytes);
            float s0 = 0.0f;
            float s1 = 0.0f;
            for (uint64_t b = 0; b < n_super; ++b) {
                const Q8Act* xb = x + b * 8;
                for (int n = 0; n < 2; ++n) {
                    const Q8Act* xn = xb + n * 4;
                    for (int is = 0; is < 2; ++is) {
                        const int off = is * 16;
                        const __m128i vx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xn[0].qs + off));
                        const __m128i vx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xn[1].qs + off));
                        const __m128i vx2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xn[2].qs + off));
                        const __m128i vx3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xn[3].qs + off));
                        const float xs0 = xn[0].scale, xs1 = xn[1].scale, xs2 = xn[2].scale, xs3 = xn[3].scale;
                        s0 += dot_q6_k_q8_sub(b0[b], n, is, vx0, vx1, vx2, vx3, xs0, xs1, xs2, xs3, mask0f, mask30, offset32);
                        s1 += dot_q6_k_q8_sub(b1[b], n, is, vx0, vx1, vx2, vx3, xs0, xs1, xs2, xs3, mask0f, mask30, offset32);
                    }
                }
            }
            out[r + 0] = s0;
            out[r + 1] = s1;
        }
        for (; r < row1; ++r) {
            const Q6KBlock* blocks = reinterpret_cast<const Q6KBlock*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t b = 0; b < n_super; ++b) {
                sum += dot_q6_k_q8_block(blocks[b], x + b * 8, mask0f, mask30, offset32);
            }
            out[r] = sum;
        }
        break;
    }

    case TensorType::F32:
        break;
    }
}

int avx2_supported() {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx2") ? 1 : 0;
#elif defined(_MSC_VER)
    return 1;
#else
    return 0;
#endif
}

inline float dot_q8_block(const Q8Block& blk, const float* xp) {
    const __m128i q0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + 0));
    const __m128i q1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + 8));
    const __m128i q2 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + 16));
    const __m128i q3 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + 24));

    __m256 acc = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)),
                               _mm256_loadu_ps(xp + 0));
    acc = fmadd_f32(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)),
                    _mm256_loadu_ps(xp + 8), acc);
    acc = fmadd_f32(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2)),
                    _mm256_loadu_ps(xp + 16), acc);
    acc = fmadd_f32(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3)),
                    _mm256_loadu_ps(xp + 24), acc);

    return load_f16(blk.scale) * hsum_f32(acc);
}

inline float dot_q4_block(const Q4Block& blk, const float* xp,
                          __m128i mask0f, __m128i offset8) {
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
    const __m128i lo = _mm_sub_epi8(_mm_and_si128(bytes, mask0f), offset8);
    const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f), offset8);

    __m256 acc = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)),
                               _mm256_loadu_ps(xp + 0));
    acc = fmadd_f32(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))),
                    _mm256_loadu_ps(xp + 8), acc);
    acc = fmadd_f32(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)),
                    _mm256_loadu_ps(xp + 16), acc);
    acc = fmadd_f32(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))),
                    _mm256_loadu_ps(xp + 24), acc);

    return load_f16(blk.scale) * hsum_f32(acc);
}

inline float dot_q4_1_block(const Q4_1Block& blk, const float* xp, __m128i mask0f) {
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
    const __m128i lo = _mm_and_si128(bytes, mask0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);

    const __m256 x0 = _mm256_loadu_ps(xp + 0);
    const __m256 x1 = _mm256_loadu_ps(xp + 8);
    const __m256 x2 = _mm256_loadu_ps(xp + 16);
    const __m256 x3 = _mm256_loadu_ps(xp + 24);

    __m256 qsum = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), x0);
    qsum = fmadd_f32(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), x1, qsum);
    qsum = fmadd_f32(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), x2, qsum);
    qsum = fmadd_f32(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), x3, qsum);

    const __m256 xsum = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));

    return load_f16(blk.scale) * hsum_f32(qsum) + load_f16(blk.min) * hsum_f32(xsum);
}

inline float dot_q5_0_block(const Q5_0Block& blk, const float* xp,
                            __m128i mask0f, __m256i shift_0_7,
                            __m256i bit0, __m256i offset16) {
    uint32_t qh = 0;
    std::memcpy(&qh, blk.qh, sizeof(qh));
    const __m256i vqh = _mm256_set1_epi32(static_cast<int>(qh));

    const __m256i h0 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(vqh, shift_0_7), bit0), 4);
    const __m256i h1 = _mm256_slli_epi32(
        _mm256_and_si256(_mm256_srlv_epi32(_mm256_srli_epi32(vqh, 8), shift_0_7), bit0), 4);
    const __m256i h2 = _mm256_slli_epi32(
        _mm256_and_si256(_mm256_srlv_epi32(_mm256_srli_epi32(vqh, 16), shift_0_7), bit0), 4);
    const __m256i h3 = _mm256_slli_epi32(
        _mm256_and_si256(_mm256_srlv_epi32(_mm256_srli_epi32(vqh, 24), shift_0_7), bit0), 4);

    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
    const __m128i lo = _mm_and_si128(bytes, mask0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);

    const __m256i q0 = _mm256_sub_epi32(_mm256_or_si256(_mm256_cvtepu8_epi32(lo), h0), offset16);
    const __m256i q1 = _mm256_sub_epi32(
        _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), h1), offset16);
    const __m256i q2 = _mm256_sub_epi32(_mm256_or_si256(_mm256_cvtepu8_epi32(hi), h2), offset16);
    const __m256i q3 = _mm256_sub_epi32(
        _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), h3), offset16);

    __m256 acc = _mm256_mul_ps(_mm256_cvtepi32_ps(q0), _mm256_loadu_ps(xp + 0));
    acc = fmadd_f32(_mm256_cvtepi32_ps(q1), _mm256_loadu_ps(xp + 8), acc);
    acc = fmadd_f32(_mm256_cvtepi32_ps(q2), _mm256_loadu_ps(xp + 16), acc);
    acc = fmadd_f32(_mm256_cvtepi32_ps(q3), _mm256_loadu_ps(xp + 24), acc);

    return load_f16(blk.scale) * hsum_f32(acc);
}

inline float dot_q4k_block(const Q4KBlock& blk, const float* xb, __m128i mask0f) {
    const float d = load_f16(blk.d);
    const float dmin = load_f16(blk.dmin);
    __m256 acc = _mm256_setzero_ps();

    for (int is = 0; is < 8; is += 2) {
        uint8_t sc = 0;
        uint8_t m = 0;
        get_scale_min_k4(is, blk.scales, sc, m);
        const float d1 = d * static_cast<float>(sc);
        const float min1 = dmin * static_cast<float>(m);
        get_scale_min_k4(is + 1, blk.scales, sc, m);
        const float d2 = d * static_cast<float>(sc);
        const float min2 = dmin * static_cast<float>(m);

        const uint8_t* q = blk.qs + is * 16;
        const float* xp = xb + is * 32;

        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 0));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16));
        const __m128i lo0 = _mm_and_si128(b0, mask0f);
        const __m128i lo1 = _mm_and_si128(b1, mask0f);
        const __m128i hi0 = _mm_and_si128(_mm_srli_epi16(b0, 4), mask0f);
        const __m128i hi1 = _mm_and_si128(_mm_srli_epi16(b1, 4), mask0f);

        const __m256 x0 = _mm256_loadu_ps(xp + 0);
        const __m256 x1 = _mm256_loadu_ps(xp + 8);
        const __m256 x2 = _mm256_loadu_ps(xp + 16);
        const __m256 x3 = _mm256_loadu_ps(xp + 24);
        const __m256 x4 = _mm256_loadu_ps(xp + 32);
        const __m256 x5 = _mm256_loadu_ps(xp + 40);
        const __m256 x6 = _mm256_loadu_ps(xp + 48);
        const __m256 x7 = _mm256_loadu_ps(xp + 56);

        __m256 qsum1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo0)), x0);
        qsum1 = fmadd_f32(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8))), x1, qsum1);
        qsum1 = fmadd_f32(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo1)), x2, qsum1);
        qsum1 = fmadd_f32(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo1, 8))), x3, qsum1);
        const __m256 xsum1 = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));

        __m256 qsum2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi0)), x4);
        qsum2 = fmadd_f32(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8))), x5, qsum2);
        qsum2 = fmadd_f32(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi1)), x6, qsum2);
        qsum2 = fmadd_f32(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi1, 8))), x7, qsum2);
        const __m256 xsum2 = _mm256_add_ps(_mm256_add_ps(x4, x5), _mm256_add_ps(x6, x7));

        acc = fmadd_f32(qsum1, _mm256_set1_ps(d1), acc);
        acc = _mm256_sub_ps(acc, _mm256_mul_ps(xsum1, _mm256_set1_ps(min1)));
        acc = fmadd_f32(qsum2, _mm256_set1_ps(d2), acc);
        acc = _mm256_sub_ps(acc, _mm256_mul_ps(xsum2, _mm256_set1_ps(min2)));
    }

    return hsum_f32(acc);
}

inline __m256 dot_i8x16_f32(__m128i q, const float* xp) {
    __m256 s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)),
                             _mm256_loadu_ps(xp + 0));
    return fmadd_f32(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8))),
                     _mm256_loadu_ps(xp + 8), s);
}

inline float dot_q6k_block(const Q6KBlock& blk, const float* xb,
                           __m128i mask0f, __m128i mask30, __m128i offset32) {
    const float d = load_f16(blk.d);
    const uint8_t* ql = blk.ql;
    const uint8_t* qh = blk.qh;
    const int8_t* sc = blk.scales;
    __m256 acc = _mm256_setzero_ps();

    for (int n = 0; n < 256; n += 128) {
        const float* xp = xb + n;
        for (int is = 0; is < 2; ++is) {
            const int off = is * 16;
            const __m128i ql0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + off + 0));
            const __m128i ql1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + off + 32));
            const __m128i qh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + off));

            const __m128i ql0_lo = _mm_and_si128(ql0, mask0f);
            const __m128i ql1_lo = _mm_and_si128(ql1, mask0f);
            const __m128i ql0_hi = _mm_and_si128(_mm_srli_epi16(ql0, 4), mask0f);
            const __m128i ql1_hi = _mm_and_si128(_mm_srli_epi16(ql1, 4), mask0f);

            const __m128i qh_0 = _mm_and_si128(_mm_slli_epi16(qh0, 4), mask30);
            const __m128i qh_1 = _mm_and_si128(_mm_slli_epi16(qh0, 2), mask30);
            const __m128i qh_2 = _mm_and_si128(qh0, mask30);
            const __m128i qh_3 = _mm_and_si128(_mm_srli_epi16(qh0, 2), mask30);

            const __m128i q1 = _mm_sub_epi8(_mm_or_si128(ql0_lo, qh_0), offset32);
            const __m128i q2 = _mm_sub_epi8(_mm_or_si128(ql1_lo, qh_1), offset32);
            const __m128i q3 = _mm_sub_epi8(_mm_or_si128(ql0_hi, qh_2), offset32);
            const __m128i q4 = _mm_sub_epi8(_mm_or_si128(ql1_hi, qh_3), offset32);

            acc = fmadd_f32(dot_i8x16_f32(q1, xp + off + 0),
                            _mm256_set1_ps(static_cast<float>(sc[is + 0])), acc);
            acc = fmadd_f32(dot_i8x16_f32(q2, xp + off + 32),
                            _mm256_set1_ps(static_cast<float>(sc[is + 2])), acc);
            acc = fmadd_f32(dot_i8x16_f32(q3, xp + off + 64),
                            _mm256_set1_ps(static_cast<float>(sc[is + 4])), acc);
            acc = fmadd_f32(dot_i8x16_f32(q4, xp + off + 96),
                            _mm256_set1_ps(static_cast<float>(sc[is + 6])), acc);
        }
        ql += 64;
        qh += 32;
        sc += 8;
    }

    return d * hsum_f32(acc);
}

void avx2_matmul(const Tensor* w, const void* x, float* out, int row0, int row1) {
    const float* xf = static_cast<const float*>(x);
    const uint8_t* base = static_cast<const uint8_t*>(w->data);
    const size_t row_bytes = tensor_row_bytes(w->type, w->cols);
    const uint64_t cols = w->cols;

    switch (w->type) {
    case TensorType::F32:
        for (int r = row0; r < row1; ++r) {
            const float* row = reinterpret_cast<const float*>(base + static_cast<size_t>(r) * row_bytes);
            __m256 acc = _mm256_setzero_ps();
            uint64_t c = 0;
            for (; c + 8 <= cols; c += 8) {
                const __m256 a = _mm256_loadu_ps(row + c);
                const __m256 b = _mm256_loadu_ps(xf + c);
                acc = fmadd_f32(a, b, acc);
            }
            float sum = hsum_f32(acc);
            for (; c < cols; ++c) {
                sum += row[c] * xf[c];
            }
            out[r] = sum;
        }
        break;

    case TensorType::Q8_0: {
        const uint64_t n_blocks = cols / 32;
        for (int r = row0; r < row1; ++r) {
            const Q8Block* blocks = reinterpret_cast<const Q8Block*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t b = 0; b < n_blocks; ++b) {
                sum += dot_q8_block(blocks[b], xf + b * 32);
            }
            out[r] = sum;
        }
        break;
    }

    case TensorType::Q4_0: {
        const uint64_t n_blocks = cols / 32;
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const __m128i offset8 = _mm_set1_epi8(8);
        for (int r = row0; r < row1; ++r) {
            const Q4Block* blocks = reinterpret_cast<const Q4Block*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t b = 0; b < n_blocks; ++b) {
                sum += dot_q4_block(blocks[b], xf + b * 32, mask0f, offset8);
            }
            out[r] = sum;
        }
        break;
    }

    case TensorType::Q4_1: {
        const uint64_t n_blocks = cols / 32;
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        for (int r = row0; r < row1; ++r) {
            const Q4_1Block* blocks = reinterpret_cast<const Q4_1Block*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t b = 0; b < n_blocks; ++b) {
                sum += dot_q4_1_block(blocks[b], xf + b * 32, mask0f);
            }
            out[r] = sum;
        }
        break;
    }

    case TensorType::Q5_0: {
        const uint64_t n_blocks = cols / 32;
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const __m256i shift_0_7 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256i bit0 = _mm256_set1_epi32(1);
        const __m256i offset16 = _mm256_set1_epi32(16);
        for (int r = row0; r < row1; ++r) {
            const Q5_0Block* blocks = reinterpret_cast<const Q5_0Block*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t b = 0; b < n_blocks; ++b) {
                sum += dot_q5_0_block(blocks[b], xf + b * 32, mask0f, shift_0_7, bit0, offset16);
            }
            out[r] = sum;
        }
        break;
    }

    case TensorType::Q4_K: {
        const uint64_t n_blocks = cols / 256;
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        for (int r = row0; r < row1; ++r) {
            const Q4KBlock* blocks = reinterpret_cast<const Q4KBlock*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t b = 0; b < n_blocks; ++b) {
                sum += dot_q4k_block(blocks[b], xf + b * 256, mask0f);
            }
            out[r] = sum;
        }
        break;
    }

    case TensorType::Q6_K: {
        const uint64_t n_blocks = cols / 256;
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const __m128i mask30 = _mm_set1_epi8(0x30);
        const __m128i offset32 = _mm_set1_epi8(32);
        for (int r = row0; r < row1; ++r) {
            const Q6KBlock* blocks = reinterpret_cast<const Q6KBlock*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t b = 0; b < n_blocks; ++b) {
                sum += dot_q6k_block(blocks[b], xf + b * 256, mask0f, mask30, offset32);
            }
            out[r] = sum;
        }
        break;
    }
    }
}

void avx2_attention(const AttnArgs* a, int head0, int head1) {
#if defined(__F16C__)
    const int gqa_ratio = a->n_heads / a->n_kv_heads;
    const int head_dim = a->head_dim;
    const int kv_stride = a->n_kv_heads * head_dim;

    for (int h = head0; h < head1; ++h) {
        const int kv_head = h / gqa_ratio;
        const float* qh = a->q + static_cast<size_t>(h) * head_dim;

        float max_score = -1e38f;
        for (int t = 0; t < a->seq_len; ++t) {
            const uint16_t* k = a->k_cache + static_cast<size_t>(t) * kv_stride + kv_head * head_dim;
            __m256 acc = _mm256_setzero_ps();
            int d = 0;
            for (; d + 8 <= head_dim; d += 8) {
                const __m128i kh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(k + d));
                const __m256 kf = _mm256_cvtph_ps(kh);
                acc = fmadd_f32(_mm256_loadu_ps(qh + d), kf, acc);
            }
            float dot = hsum_f32(acc);
            for (; d < head_dim; ++d) {
                dot += qh[d] * load_f16(k[d]);
            }
            const float s = dot * a->scale;
            a->scores[t] = s;
            if (s > max_score) {
                max_score = s;
            }
        }

        float sum_exp = 0.0f;
        for (int t = 0; t < a->seq_len; ++t) {
            const float e = std::exp(a->scores[t] - max_score);
            a->scores[t] = e;
            sum_exp += e;
        }
        const float inv_sum = 1.0f / sum_exp;

        float* oh = a->out + static_cast<size_t>(h) * head_dim;
        int d = 0;
        const __m256 zero = _mm256_setzero_ps();
        for (; d + 8 <= head_dim; d += 8) {
            _mm256_storeu_ps(oh + d, zero);
        }
        for (; d < head_dim; ++d) {
            oh[d] = 0.0f;
        }

        for (int t = 0; t < a->seq_len; ++t) {
            const float w = a->scores[t] * inv_sum;
            const __m256 wv = _mm256_set1_ps(w);
            const uint16_t* v = a->v_cache + static_cast<size_t>(t) * kv_stride + kv_head * head_dim;
            d = 0;
            for (; d + 8 <= head_dim; d += 8) {
                const __m128i vh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(v + d));
                const __m256 vf = _mm256_cvtph_ps(vh);
                _mm256_storeu_ps(oh + d, fmadd_f32(wv, vf, _mm256_loadu_ps(oh + d)));
            }
            for (; d < head_dim; ++d) {
                oh[d] += w * load_f16(v[d]);
            }
        }
    }
#else
    scalar_backend()->attention(a, head0, head1);
#endif
}

void avx2_rms_norm(const float* in, const float* w, float eps, float* out, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(in + i);
        acc = fmadd_f32(v, v, acc);
    }
    float ss = hsum_f32(acc);
    for (; i < n; ++i) {
        ss += in[i] * in[i];
    }

    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    const __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(in + i);
        const __m256 wv = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(v, vinv), wv));
    }
    for (; i < n; ++i) {
        out[i] = in[i] * inv * w[i];
    }
}

void avx2_rope(float* x, int n_heads, int head_dim, int pos,
               const float* freqs, bool neox_pairing) {
    scalar_backend()->rope(x, n_heads, head_dim, pos, freqs, neox_pairing);
}

void avx2_silu_mul(const float* gate, const float* up, float* out, int n) {
    scalar_backend()->silu_mul(gate, up, out, n);
}

} // namespace

const BackendOps* avx2_backend() {
    static const BackendOps ops = {
        "avx2",
        avx2_supported,
        avx2_matmul,
        avx2_attention,
        avx2_rms_norm,
        avx2_rope,
        avx2_silu_mul,
        avx2_quantize_q8,
        avx2_matmul_q8,
    };
    return &ops;
}

} // namespace eng

#else

namespace eng {

const BackendOps* avx2_backend() {
    return nullptr;
}

} // namespace eng

#endif
