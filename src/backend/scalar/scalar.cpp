#include "backend/backend.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace eng {

namespace {

inline float bits_to_f32(uint32_t bits) {
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint32_t f32_to_bits(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

int scalar_supported() {
    return 1;
}

void scalar_matmul(const Tensor* w, const void* x, float* out, int row0, int row1) {
    const float* xf = static_cast<const float*>(x);
    const uint8_t* base = static_cast<const uint8_t*>(w->data);
    const size_t row_bytes = tensor_row_bytes(w->type, w->cols);
    const uint64_t cols = w->cols;

    switch (w->type) {
    case TensorType::F32:
        for (int r = row0; r < row1; ++r) {
            const float* row = reinterpret_cast<const float*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t c = 0; c < cols; ++c) {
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
                const float scale = f16_to_f32(blocks[b].scale);
                const float* xp = xf + b * 32;
                float bsum = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    bsum += static_cast<float>(blocks[b].qs[j]) * xp[j];
                }
                sum += scale * bsum;
            }
            out[r] = sum;
        }
        break;
    }

    case TensorType::Q4_0: {
        const uint64_t n_blocks = cols / 32;
        for (int r = row0; r < row1; ++r) {
            const Q4Block* blocks = reinterpret_cast<const Q4Block*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t b = 0; b < n_blocks; ++b) {
                const float scale = f16_to_f32(blocks[b].scale);
                const float* xp = xf + b * 32;
                float bsum = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = blocks[b].qs[j];
                    const float lo = static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8);
                    const float hi = static_cast<float>(static_cast<int>(byte >> 4) - 8);
                    bsum += lo * xp[j] + hi * xp[j + 16];
                }
                sum += scale * bsum;
            }
            out[r] = sum;
        }
        break;
    }

    case TensorType::Q4_1: {
        const uint64_t n_blocks = cols / 32;
        for (int r = row0; r < row1; ++r) {
            const Q4_1Block* blocks = reinterpret_cast<const Q4_1Block*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t b = 0; b < n_blocks; ++b) {
                const float scale = f16_to_f32(blocks[b].scale);
                const float min_val = f16_to_f32(blocks[b].min);
                const float* xp = xf + b * 32;
                float bsum = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = blocks[b].qs[j];
                    const float lo = scale * static_cast<float>(byte & 0x0Fu) + min_val;
                    const float hi = scale * static_cast<float>(byte >> 4) + min_val;
                    bsum += lo * xp[j] + hi * xp[j + 16];
                }
                sum += bsum;
            }
            out[r] = sum;
        }
        break;
    }

    case TensorType::Q5_0: {
        const uint64_t n_blocks = cols / 32;
        for (int r = row0; r < row1; ++r) {
            const Q5_0Block* blocks = reinterpret_cast<const Q5_0Block*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t b = 0; b < n_blocks; ++b) {
                const float scale = f16_to_f32(blocks[b].scale);
                uint32_t qh = 0;
                std::memcpy(&qh, blocks[b].qh, sizeof(qh));
                const float* xp = xf + b * 32;
                float bsum = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = blocks[b].qs[j];
                    const uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
                    const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
                    const float q0 = static_cast<float>(static_cast<int>((byte & 0x0Fu) | xh0) - 16);
                    const float q1 = static_cast<float>(static_cast<int>((byte >> 4) | xh1) - 16);
                    bsum += q0 * xp[j] + q1 * xp[j + 16];
                }
                sum += scale * bsum;
            }
            out[r] = sum;
        }
        break;
    }

    case TensorType::Q4_K: {
        const uint64_t n_blocks = cols / 256;
        for (int r = row0; r < row1; ++r) {
            const Q4KBlock* blocks = reinterpret_cast<const Q4KBlock*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t b = 0; b < n_blocks; ++b) {
                const Q4KBlock& blk = blocks[b];
                const float d = f16_to_f32(blk.d);
                const float dmin = f16_to_f32(blk.dmin);
                const float* xb = xf + b * 256;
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
                    for (int l = 0; l < 32; ++l) {
                        const float y0 = d1 * static_cast<float>(q[l] & 0x0Fu) - min1;
                        const float y1 = d2 * static_cast<float>(q[l] >> 4) - min2;
                        sum += y0 * xp[l] + y1 * xp[l + 32];
                    }
                }
            }
            out[r] = sum;
        }
        break;
    }

    case TensorType::Q6_K: {
        const uint64_t n_blocks = cols / 256;
        for (int r = row0; r < row1; ++r) {
            const Q6KBlock* blocks = reinterpret_cast<const Q6KBlock*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t b = 0; b < n_blocks; ++b) {
                const Q6KBlock& blk = blocks[b];
                const float d = f16_to_f32(blk.d);
                const uint8_t* ql = blk.ql;
                const uint8_t* qh = blk.qh;
                const int8_t* sc = blk.scales;
                const float* xb = xf + b * 256;
                for (int n = 0; n < 256; n += 128) {
                    const float* xp = xb + n;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = static_cast<int>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        sum += d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1) * xp[l + 0];
                        sum += d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2) * xp[l + 32];
                        sum += d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3) * xp[l + 64];
                        sum += d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4) * xp[l + 96];
                    }
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            out[r] = sum;
        }
        break;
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

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;

    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = 127 - 14;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        if (mant == 0) {
            bits = sign | 0x7F800000u;
        } else {
            bits = sign | 0x7F800000u | (mant << 13);
        }
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }

    return bits_to_f32(bits);
}

uint16_t f32_to_f16(float f) {
    const uint32_t bits = f32_to_bits(f);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int exp = static_cast<int>((bits >> 23) & 0xFFu);
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFF) {
        if (mant == 0) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        const uint16_t payload = static_cast<uint16_t>(mant >> 13);
        return static_cast<uint16_t>(sign | 0x7C00u | (payload != 0 ? payload : 0x0200u));
    }

    const int unbiased = exp - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    if (unbiased >= -14) {
        uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
        uint32_t h_mant = mant >> 13;
        const uint32_t rem = mant & 0x00001FFFu;
        const uint32_t half = 0x00001000u;
        if (rem > half || (rem == half && (h_mant & 1u) != 0u)) {
            ++h_mant;
            if (h_mant == 0x0400u) {
                h_mant = 0;
                ++h_exp;
                if (h_exp >= 31u) {
                    return static_cast<uint16_t>(sign | 0x7C00u);
                }
            }
        }
        return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
    }

    if (unbiased < -25) {
        return sign;
    }

    const uint32_t full_mant = mant | 0x00800000u;
    const int shift = (-14 - unbiased) + 13;
    uint32_t h_mant = full_mant >> shift;
    const uint32_t half = 1u << (shift - 1);
    const uint32_t rem = full_mant & ((1u << shift) - 1u);
    if (rem > half || (rem == half && (h_mant & 1u) != 0u)) {
        ++h_mant;
    }
    return static_cast<uint16_t>(sign | h_mant);
}

size_t tensor_row_bytes(TensorType type, uint64_t cols) {
    const size_t max_sz = std::numeric_limits<size_t>::max();
    switch (type) {
    case TensorType::F32:
        if (cols > max_sz / 4) {
            return 0;
        }
        return static_cast<size_t>(cols * 4);
    case TensorType::Q4_0:
        if (cols % 32 != 0) {
            return 0;
        }
        if (cols / 32 > max_sz / 18) {
            return 0;
        }
        return static_cast<size_t>((cols / 32) * 18);
    case TensorType::Q4_1:
        if (cols % 32 != 0) {
            return 0;
        }
        if (cols / 32 > max_sz / 20) {
            return 0;
        }
        return static_cast<size_t>((cols / 32) * 20);
    case TensorType::Q5_0:
        if (cols % 32 != 0) {
            return 0;
        }
        if (cols / 32 > max_sz / 22) {
            return 0;
        }
        return static_cast<size_t>((cols / 32) * 22);
    case TensorType::Q8_0:
        if (cols % 32 != 0) {
            return 0;
        }
        if (cols / 32 > max_sz / 34) {
            return 0;
        }
        return static_cast<size_t>((cols / 32) * 34);
    case TensorType::Q4_K:
        if (cols % 256 != 0) {
            return 0;
        }
        if (cols / 256 > max_sz / 144) {
            return 0;
        }
        return static_cast<size_t>((cols / 256) * 144);
    case TensorType::Q6_K:
        if (cols % 256 != 0) {
            return 0;
        }
        if (cols / 256 > max_sz / 210) {
            return 0;
        }
        return static_cast<size_t>((cols / 256) * 210);
    }
    return 0;
}

size_t tensor_total_bytes(TensorType type, uint64_t cols, uint64_t rows) {
    const size_t row_bytes = tensor_row_bytes(type, cols);
    if (row_bytes == 0 || rows == 0) {
        return 0;
    }
    if (rows > std::numeric_limits<size_t>::max() / row_bytes) {
        return 0;
    }
    return row_bytes * static_cast<size_t>(rows);
}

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
    };
    return &ops;
}

} // namespace eng
