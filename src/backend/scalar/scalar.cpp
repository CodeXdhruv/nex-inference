#include "backend/backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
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

// Calls fn(i, scale, value) for each row of a query; value(d) times scale is the number in column d.
template <typename F>
void for_rows(const KvRows& r, const KvQuery& q, F fn) {
    const uint8_t* row = r.data + static_cast<size_t>(q.first - r.base) * r.stride;
    for (int i = 0; i < q.n; ++i, row += r.stride) {
        const auto* f16 = reinterpret_cast<const uint16_t*>(row);
        const auto* f32 = reinterpret_cast<const float*>(row);
        const auto* q8 = reinterpret_cast<const int8_t*>(row + sizeof(float));
        switch (r.type) {
        case KvType::F16:
            fn(i, 1.0f, [&](int d) { return f16_to_f32(f16[d]); });
            break;
        case KvType::Q8: {
            float scale = 0.0f;
            std::memcpy(&scale, row, sizeof(scale));
            fn(i, scale, [&](int d) { return static_cast<float>(q8[d]); });
            break;
        }
        case KvType::F32:
            fn(i, 1.0f, [&](int d) { return f32[d]; });
            break;
        }
    }
}

void scalar_kv_score(const KvRows* k, const KvQuery* queries, int count, float scale) {
    for (const KvQuery* q = queries; q != queries + count; ++q) {
        for_rows(*k, *q, [&](int i, float row_scale, auto value) {
            float sum = 0.0f;
            for (int d = 0; d < k->dim; ++d) {
                sum += q->q[d] * value(d);
            }
            q->scores[i] = scale * row_scale * sum;
        });
    }
}

void scalar_kv_mix(const KvRows* v, const KvQuery* queries, int count) {
    for (const KvQuery* q = queries; q != queries + count; ++q) {
        std::fill_n(q->out, v->dim, 0.0f);
        for_rows(*v, *q, [&](int i, float row_scale, auto value) {
            const float w = q->scores[i] * row_scale;
            for (int d = 0; d < v->dim; ++d) {
                q->out[d] += w * value(d);
            }
        });
    }
}

void scalar_kv_write(KvType type, const float* x, int dim, uint8_t* row) {
    switch (type) {
    case KvType::F32:
        std::memcpy(row, x, static_cast<size_t>(dim) * sizeof(float));
        break;
    case KvType::F16:
        for (int i = 0; i < dim; ++i) {
            reinterpret_cast<uint16_t*>(row)[i] = f32_to_f16(x[i]);
        }
        break;
    case KvType::Q8: {
        float max_abs = 0.0f;
        for (int i = 0; i < dim; ++i) {
            max_abs = std::max(max_abs, std::fabs(x[i]));
        }
        const float scale = max_abs / 127.0f;
        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        std::memcpy(row, &scale, sizeof(scale));
        auto* q = reinterpret_cast<int8_t*>(row + sizeof(scale));
        for (int i = 0; i < dim; ++i) {
            q[i] = static_cast<int8_t>(std::clamp(std::nearbyint(x[i] * inv), -127.0f, 127.0f));
        }
        break;
    }
    }
}

void scalar_softmax(float* x, int n) {
    const float max = *std::max_element(x, x + n);
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - max);
        sum += x[i];
    }
    const float inv = 1.0f / sum;
    for (int i = 0; i < n; ++i) {
        x[i] *= inv;
    }
}

void scalar_gelu_mul(const float* x, const float* up, float* out, int n) {
    constexpr float kSqrt2OverPi = 0.7978845608f;
    constexpr float kCoeff = 0.044715f;
    for (int i = 0; i < n; ++i) {
        const float gelu = 0.5f * x[i] * (1.0f + std::tanh(kSqrt2OverPi * (x[i] + kCoeff * x[i] * x[i] * x[i])));
        out[i] = up != nullptr ? gelu * up[i] : gelu;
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
        scalar_kv_score,
        scalar_kv_mix,
        nullptr,
        nullptr,
        nullptr,
        scalar_kv_write,
        scalar_softmax,
        scalar_gelu_mul,
    };
    return &ops;
}

} // namespace eng
