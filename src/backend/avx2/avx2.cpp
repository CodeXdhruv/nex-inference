#include "backend/backend.h"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)

#include <immintrin.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace eng {

namespace {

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

void avx2_matmul(const Tensor* w, const void* x, float* out, int row0, int row1) {
    if (w->type != TensorType::F32) {
        scalar_backend()->matmul(w, x, out, row0, row1);
        return;
    }

    const float* xf = static_cast<const float*>(x);
    const uint8_t* base = static_cast<const uint8_t*>(w->data);
    const size_t row_bytes = tensor_row_bytes(w->type, w->cols);
    const uint64_t cols = w->cols;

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
