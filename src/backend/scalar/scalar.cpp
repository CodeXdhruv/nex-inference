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

void scalar_conv_columns(const float* in, const float* taps, size_t in_stride, int n_taps, int n, int width,
                         float* out, size_t out_stride) {
    for (int t = 0; t < n; ++t, in += in_stride, out += out_stride) {
        std::fill_n(out, width, 0.0f);
        for (int j = 0; j < n_taps; ++j) {
            const float* x = in + static_cast<size_t>(j) * in_stride;
            const float* w = taps + static_cast<size_t>(j) * in_stride;
            for (int i = 0; i < width; ++i) {
                out[i] += w[i] * x[i];
            }
        }
    }
}

float dot_f32(const float* a, const float* b, int n) {
    float sum[8] = {}; // lets compilers use vectors; n is a multiple of 8
    for (int i = 0; i < n; i += 8) {
        for (int l = 0; l < 8; ++l) {
            sum[l] += a[i + l] * b[i + l];
        }
    }
    return ((sum[0] + sum[4]) + (sum[2] + sum[6])) + ((sum[1] + sum[5]) + (sum[3] + sum[7]));
}

void scalar_delta_rows(const DeltaArgs* g, int row0, int row1) {
    const int dim = g->dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    for (int j = row0; j < row1; ++j) {
        float* row = g->m + static_cast<size_t>(j) * dim;
        for (int e = 0; e < g->n_old + g->n; ++e) {
            const bool old = e < g->n_old;
            const size_t t = static_cast<size_t>(old ? e : e - g->n_old) * dim;
            const float* k = (old ? g->old_k : g->k) + t;
            const float a = old ? g->old_a[e] : g->a[e - g->n_old];
            float d = 0.0f;
            const float* from = row;
            if (old) {
                d = g->old_d[t + j];
            } else {
                const float* q = g->q + t;
                d = g->b[e - g->n_old] * (g->v[t + j] - a * dot_f32(row, k, dim));
                g->d[t + j] = d;
                g->out[t + j] = scale * (a * dot_f32(row, q, dim) + d * dot_f32(k, q, dim));
                if (e + 1 == g->n_old + g->n) {
                    break;
                }
                row = g->scratch;
            }
            // The only place that updates a row, so that doing it late cannot change a bit.
            for (int i = 0; i < dim; ++i) {
                row[i] = a * from[i] + d * k[i];
            }
        }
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
        nullptr,
        nullptr,
        scalar_dot_f16,
        scalar_sum_f16,
        nullptr,
        nullptr,
        nullptr,
        scalar_conv_columns,
        scalar_delta_rows,
    };
    return &ops;
}

} // namespace eng
