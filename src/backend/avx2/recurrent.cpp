#include "backend/avx2/recurrent.h"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)

#include <immintrin.h>

#include <cmath>

namespace eng {

namespace {

// Rows of a memory that are updated together. With two sums for each of them they fill the registers.
constexpr int kRows = 4;

// The four horizontal sums.
inline __m128 sums(__m256 a, __m256 b, __m256 c, __m256 d) {
    const __m256 s = _mm256_hadd_ps(_mm256_hadd_ps(a, b), _mm256_hadd_ps(c, d));
    return _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
}

float dot(const float* a, const float* b, int n) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = s0;
    for (int i = 0; i < n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    const __m256 zero = _mm256_setzero_ps();
    return _mm_cvtss_f32(sums(_mm256_add_ps(s0, s1), zero, zero, zero));
}

// Products of each row with k and with q.
inline void read_rows(const float* rows, const float* k, const float* q, int dim, __m128& with_k, __m128& with_q) {
    const float* r0 = rows;
    const float* r1 = r0 + dim;
    const float* r2 = r1 + dim;
    const float* r3 = r2 + dim;
    __m256 k0 = _mm256_setzero_ps(), k1 = k0, k2 = k0, k3 = k0;
    __m256 q0 = k0, q1 = k0, q2 = k0, q3 = k0;
    for (int i = 0; i < dim; i += 8) {
        const __m256 vk = _mm256_loadu_ps(k + i);
        const __m256 vq = _mm256_loadu_ps(q + i);
        const __m256 x0 = _mm256_loadu_ps(r0 + i);
        const __m256 x1 = _mm256_loadu_ps(r1 + i);
        const __m256 x2 = _mm256_loadu_ps(r2 + i);
        const __m256 x3 = _mm256_loadu_ps(r3 + i);
        k0 = _mm256_fmadd_ps(x0, vk, k0);
        k1 = _mm256_fmadd_ps(x1, vk, k1);
        k2 = _mm256_fmadd_ps(x2, vk, k2);
        k3 = _mm256_fmadd_ps(x3, vk, k3);
        q0 = _mm256_fmadd_ps(x0, vq, q0);
        q1 = _mm256_fmadd_ps(x1, vq, q1);
        q2 = _mm256_fmadd_ps(x2, vq, q2);
        q3 = _mm256_fmadd_ps(x3, vq, q3);
    }
    with_k = sums(k0, k1, k2, k3);
    with_q = sums(q0, q1, q2, q3);
}

// to = a * from + d * k for each row
inline void update_rows(const float* from, float* to, float a, const float* d, const float* k, int dim) {
    const __m256 va = _mm256_set1_ps(a);
    const __m256 d0 = _mm256_broadcast_ss(d);
    const __m256 d1 = _mm256_broadcast_ss(d + 1);
    const __m256 d2 = _mm256_broadcast_ss(d + 2);
    const __m256 d3 = _mm256_broadcast_ss(d + 3);
    for (int i = 0; i < dim; i += 8) {
        const __m256 vk = _mm256_loadu_ps(k + i);
        const auto update = [&](int row, __m256 dr) {
            const __m256 x = _mm256_mul_ps(va, _mm256_loadu_ps(from + row * dim + i));
            _mm256_storeu_ps(to + row * dim + i, _mm256_fmadd_ps(dr, vk, x));
        };
        update(0, d0);
        update(1, d1);
        update(2, d2);
        update(3, d3);
    }
}

} // namespace

void avx2_conv_columns(const float* in, const float* taps, size_t in_stride, int n_taps, int n, int width, float* out,
                       size_t out_stride) {
    for (int t = 0; t < n; ++t, in += in_stride, out += out_stride) {
        int i = 0;
        for (; i + 8 <= width; i += 8) {
            __m256 sum = _mm256_setzero_ps();
            for (size_t j = 0; j < static_cast<size_t>(n_taps); ++j) {
                sum = _mm256_fmadd_ps(_mm256_loadu_ps(taps + j * in_stride + i), _mm256_loadu_ps(in + j * in_stride + i), sum);
            }
            _mm256_storeu_ps(out + i, sum);
        }
        for (; i < width; ++i) {
            float sum = 0.0f;
            for (size_t j = 0; j < static_cast<size_t>(n_taps); ++j) {
                sum += taps[j * in_stride + static_cast<size_t>(i)] * in[j * in_stride + static_cast<size_t>(i)];
            }
            out[i] = sum;
        }
    }
}

void avx2_delta_rows(const DeltaArgs* g, int row0, int row1) {
    const int dim = g->dim;
    const size_t size = static_cast<size_t>(dim);
    const __m128 scale = _mm_set1_ps(1.0f / std::sqrt(static_cast<float>(dim)));
    float* copy = g->scratch;
    float* kq = copy + kRows * size;
    for (int t = 0; t < g->n; ++t) {
        kq[t] = dot(g->k + static_cast<size_t>(t) * size, g->q + static_cast<size_t>(t) * size, dim);
    }
    for (size_t j = static_cast<size_t>(row0); j < static_cast<size_t>(row1); j += kRows) {
        float* rows = g->m + j * size;
        for (int t = 0; t < g->n_old; ++t) {
            const size_t at = static_cast<size_t>(t) * size;
            update_rows(rows, rows, g->old_a[t], g->old_d + at + j, g->old_k + at, dim);
        }
        for (int t = 0; t < g->n; ++t) {
            const size_t at = static_cast<size_t>(t) * size;
            if (t > 0) {
                update_rows(rows, copy, g->a[t - 1], g->d + at - size + j, g->k + at - size, dim);
                rows = copy;
            }
            __m128 with_k;
            __m128 with_q;
            read_rows(rows, g->k + at, g->q + at, dim, with_k, with_q);
            const __m128 a = _mm_set1_ps(g->a[t]);
            const __m128 d = _mm_mul_ps(_mm_set1_ps(g->b[t]), _mm_fnmadd_ps(a, with_k, _mm_loadu_ps(g->v + at + j)));
            _mm_storeu_ps(g->d + at + j, d);
            _mm_storeu_ps(g->out + at + j, _mm_mul_ps(scale, _mm_fmadd_ps(a, with_q, _mm_mul_ps(d, _mm_set1_ps(kq[t])))));
        }
    }
}

} // namespace eng

#endif
