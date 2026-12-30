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

    return f16_to_f32(blk.scale) * hsum_f32(acc);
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

    return f16_to_f32(blk.scale) * hsum_f32(acc);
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

    return f16_to_f32(blk.scale) * hsum_f32(qsum) + f16_to_f32(blk.min) * hsum_f32(xsum);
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

    return f16_to_f32(blk.scale) * hsum_f32(acc);
}

inline float dot_q4k_block(const Q4KBlock& blk, const float* xb, __m128i mask0f) {
    const float d = f16_to_f32(blk.d);
    const float dmin = f16_to_f32(blk.dmin);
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
    const float d = f16_to_f32(blk.d);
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
    scalar_backend()->attention(a, head0, head1);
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
        nullptr,
        nullptr,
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
