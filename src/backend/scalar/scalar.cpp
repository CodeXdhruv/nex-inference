#include "backend/backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace eng {

namespace {

int scalar_supported() {
    return 1;
}

void scalar_matmul(const Tensor* w, const void* x, float* out, int row0, int row1) {
    constexpr uint64_t kChunk = 256; // a multiple of every block size
    const float* xf = static_cast<const float*>(x);
    const uint8_t* base = static_cast<const uint8_t*>(w->data);
    const size_t row_bytes = tensor_row_bytes(w->type, w->cols);
    const size_t chunk_bytes = tensor_row_bytes(w->type, kChunk);
    float buf[kChunk];

    for (int r = row0; r < row1; ++r) {
        const uint8_t* row = base + static_cast<size_t>(r) * row_bytes;
        float sum = 0.0f;
        for (uint64_t c = 0; c < w->cols; c += kChunk, row += chunk_bytes) {
            const uint64_t n = std::min(kChunk, w->cols - c);
            dequantize_row(w->type, row, n, buf);
            for (uint64_t i = 0; i < n; ++i) {
                sum += buf[i] * xf[c + i];
            }
        }
        out[r] = sum;
    }
}

// For the types without a kernel of their own in a backend that rounds activations to int8.
void scalar_matmul_q8(const Tensor* w, const Q8Act* x, float* out, int row0, int row1) {
    float buf[256];
    for (int r = row0; r < row1; ++r) {
        const uint8_t* row = w->row(static_cast<uint64_t>(r));
        float sum = 0.0f;
        for (uint64_t c = 0; c < w->cols; c += 32) {
            if (c % 256 == 0) {
                const uint64_t n = std::min<uint64_t>(256, w->cols - c);
                dequantize_row(w->type, row + tensor_row_bytes(w->type, c), n, buf);
            }
            const Q8Act& block = x[c / 32];
            float dot = 0.0f;
            for (uint64_t i = 0; i < 32; ++i) {
                dot += buf[c % 256 + i] * static_cast<float>(block.qs[i]);
            }
            sum += dot * block.scale;
        }
        out[r] = sum;
    }
}

void scalar_dot_f16(const float* q, const uint16_t* rows, int n, int dim, float scale, float* out) {
    for (int i = 0; i < n; ++i, rows += dim) {
        float sum = 0.0f;
        for (int d = 0; d < dim; ++d) {
            sum += q[d] * f16_to_f32(rows[d]);
        }
        out[i] = sum * scale;
    }
}

void scalar_sum_f16(const float* weights, const uint16_t* rows, int n, int dim, float* out) {
    std::fill_n(out, dim, 0.0f);
    for (int i = 0; i < n; ++i, rows += dim) {
        for (int d = 0; d < dim; ++d) {
            out[d] += weights[i] * f16_to_f32(rows[d]);
        }
    }
}

void scalar_attention(const AttnArgs* a, int head0, int head1) {
    const int gqa_ratio = a->n_heads / a->n_kv_heads;
    const int head_dim = a->head_dim;
    const int kv_stride = a->n_kv_heads * head_dim;

    for (int h = head0; h < head1; ++h) {
        const int kv_head = h / gqa_ratio;
        const float* qh = a->q + static_cast<size_t>(h) * head_dim;

        float max_score = -std::numeric_limits<float>::infinity();
        for (int t = 0; t < a->seq_len; ++t) {
            const uint16_t* k = a->k_cache + static_cast<size_t>(t) * kv_stride + kv_head * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot += qh[d] * f16_to_f32(k[d]);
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
        for (int d = 0; d < head_dim; ++d) {
            oh[d] = 0.0f;
        }
        for (int t = 0; t < a->seq_len; ++t) {
            const float w = a->scores[t] * inv_sum;
            const uint16_t* v = a->v_cache + static_cast<size_t>(t) * kv_stride + kv_head * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                oh[d] += w * f16_to_f32(v[d]);
            }
        }
    }
}

void scalar_rms_norm(const float* in, const float* w, float eps, float* out, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) {
        ss += in[i] * in[i];
    }
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (int i = 0; i < n; ++i) {
        out[i] = in[i] * inv * w[i];
    }
}

void scalar_rope(float* x, int n_heads, int head_dim, int pos,
                 const float* freqs, bool neox_pairing) {
    const int half = head_dim / 2;
    // Every head uses the same angles, so compute each sin/cos pair once.
    for (int i = 0; i < half; ++i) {
        const float angle = static_cast<float>(pos) * freqs[i];
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const int i0 = neox_pairing ? i : (2 * i);
        const int i1 = neox_pairing ? (i + half) : (2 * i + 1);
        for (int h = 0; h < n_heads; ++h) {
            float* xh = x + static_cast<size_t>(h) * head_dim;
            const float v0 = xh[i0];
            const float v1 = xh[i1];
            xh[i0] = v0 * c - v1 * s;
            xh[i1] = v0 * s + v1 * c;
        }
    }
}

void scalar_silu_mul(const float* gate, const float* up, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        const float g = gate[i];
        out[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
}

} // namespace

const BackendOps* scalar_backend() {
    static const BackendOps ops = {
        "scalar",
        scalar_supported,
        scalar_matmul,
        scalar_attention,
        scalar_rms_norm,
        scalar_rope,
        scalar_silu_mul,
        nullptr, // no rounding: matmul takes the floats
        scalar_matmul_q8,
        scalar_dot_f16,
        scalar_sum_f16,
    };
    return &ops;
}

} // namespace eng
