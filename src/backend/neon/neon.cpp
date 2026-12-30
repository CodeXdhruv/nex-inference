#include "backend/backend.h"

#if defined(__aarch64__) || defined(__ARM_NEON)

#include <arm_neon.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace eng {

namespace {

inline float32x4_t fma_f32(float32x4_t acc, float32x4_t a, float32x4_t b) {
#if defined(__aarch64__) || defined(__ARM_FEATURE_FMA)
    return vfmaq_f32(acc, a, b);
#else
    return vmlaq_f32(acc, a, b);
#endif
}

inline float hsum_f32(float32x4_t v) {
#if defined(__aarch64__)
    return vaddvq_f32(v);
#else
    const float32x2_t sum2 = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    const float32x2_t sum1 = vpadd_f32(sum2, sum2);
    return vget_lane_f32(sum1, 0);
#endif
}

inline float f16_to_f32_fast(uint16_t h) {
#if defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__)
    float16_t fh;
    __builtin_memcpy(&fh, &h, sizeof(fh));
    return static_cast<float>(fh);
#else
    return f16_to_f32(h);
#endif
}

void neon_quantize_q8(const float* x, Q8Act* out, uint64_t cols) {
    const uint64_t n_blocks = cols / 32;
    for (uint64_t b = 0; b < n_blocks; ++b) {
        const float* xp = x + b * 32;
        float32x4_t m0 = vabsq_f32(vld1q_f32(xp + 0));
        float32x4_t m1 = vabsq_f32(vld1q_f32(xp + 4));
        float32x4_t m2 = vabsq_f32(vld1q_f32(xp + 8));
        float32x4_t m3 = vabsq_f32(vld1q_f32(xp + 12));
        m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(xp + 16)));
        m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(xp + 20)));
        m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(xp + 24)));
        m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(xp + 28)));
        const float32x4_t m = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
        const float amax = vmaxvq_f32(m);

        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        out[b].scale = d;

        const float32x4_t vid = vdupq_n_f32(id);
        int8_t* qp = out[b].qs;
        for (int j = 0; j < 32; j += 8) {
            const int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + j + 0), vid));
            const int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + j + 4), vid));
            const int16x8_t s16 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            vst1_s8(qp + j, vqmovn_s16(s16));
        }
    }
}

inline float dot_q8_q8_block(const Q8Block& w, const Q8Act& x) {
    const int8x16_t w0 = vld1q_s8(w.qs);
    const int8x16_t w1 = vld1q_s8(w.qs + 16);
    const int8x16_t x0 = vld1q_s8(x.qs);
    const int8x16_t x1 = vld1q_s8(x.qs + 16);
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, x0);
    acc = vdotq_s32(acc, w1, x1);
    const int32_t sumi = vaddvq_s32(acc);
#else
    int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
    int16x8_t p1 = vmull_s8(vget_high_s8(w0), vget_high_s8(x0));
    p0 = vmlal_s8(p0, vget_low_s8(w1), vget_low_s8(x1));
    p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(x1));
    const int32_t sumi = vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
#endif
    return (f16_to_f32_fast(w.scale) * x.scale) * static_cast<float>(sumi);
}

inline float dot_q4_q8_block(const Q4Block& w, const Q8Act& x,
                             uint8x16_t mask0f, int8x16_t offset8) {
    const uint8x16_t bytes = vld1q_u8(w.qs);
    const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes, mask0f)), offset8);
    const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bytes, 4)), offset8);
    const int8x16_t x0 = vld1q_s8(x.qs);
    const int8x16_t x1 = vld1q_s8(x.qs + 16);
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, x0);
    acc = vdotq_s32(acc, w1, x1);
    const int32_t sumi = vaddvq_s32(acc);
#else
    int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
    int16x8_t p1 = vmull_s8(vget_high_s8(w0), vget_high_s8(x0));
    p0 = vmlal_s8(p0, vget_low_s8(w1), vget_low_s8(x1));
    p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(x1));
    const int32_t sumi = vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
#endif
    return (f16_to_f32_fast(w.scale) * x.scale) * static_cast<float>(sumi);
}

void neon_matmul_q8(const Tensor* w, const Q8Act* x, float* out, int row0, int row1) {
    const uint8_t* base = static_cast<const uint8_t*>(w->data);
    const size_t row_bytes = tensor_row_bytes(w->type, w->cols);
    const uint64_t n_blocks = w->cols / 32;

    if (w->type == TensorType::Q8_0) {
        for (int r = row0; r < row1; ++r) {
            const Q8Block* blocks = reinterpret_cast<const Q8Block*>(base + static_cast<size_t>(r) * row_bytes);
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            uint64_t b = 0;
            for (; b + 2 <= n_blocks; b += 2) {
                sum0 += dot_q8_q8_block(blocks[b + 0], x[b + 0]);
                sum1 += dot_q8_q8_block(blocks[b + 1], x[b + 1]);
            }
            float sum = sum0 + sum1;
            for (; b < n_blocks; ++b) {
                sum += dot_q8_q8_block(blocks[b], x[b]);
            }
            out[r] = sum;
        }
    } else if (w->type == TensorType::Q4_0) {
        const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
        const int8x16_t offset8 = vdupq_n_s8(8);
        for (int r = row0; r < row1; ++r) {
            const Q4Block* blocks = reinterpret_cast<const Q4Block*>(base + static_cast<size_t>(r) * row_bytes);
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            uint64_t b = 0;
            for (; b + 2 <= n_blocks; b += 2) {
                sum0 += dot_q4_q8_block(blocks[b + 0], x[b + 0], mask0f, offset8);
                sum1 += dot_q4_q8_block(blocks[b + 1], x[b + 1], mask0f, offset8);
            }
            float sum = sum0 + sum1;
            for (; b < n_blocks; ++b) {
                sum += dot_q4_q8_block(blocks[b], x[b], mask0f, offset8);
            }
            out[r] = sum;
        }
    }
}

inline float dot_q8_block(const Q8Block& blk, const float* xp) {
    const int8x16_t q0 = vld1q_s8(blk.qs);
    const int8x16_t q1 = vld1q_s8(blk.qs + 16);

    const int16x8_t q0_lo = vmovl_s8(vget_low_s8(q0));
    const int16x8_t q0_hi = vmovl_s8(vget_high_s8(q0));
    const int16x8_t q1_lo = vmovl_s8(vget_low_s8(q1));
    const int16x8_t q1_hi = vmovl_s8(vget_high_s8(q1));

    float32x4_t acc0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_lo))), vld1q_f32(xp + 0));
    float32x4_t acc1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_lo))), vld1q_f32(xp + 4));
    float32x4_t acc2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_hi))), vld1q_f32(xp + 8));
    float32x4_t acc3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_hi))), vld1q_f32(xp + 12));

    acc0 = fma_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_lo))), vld1q_f32(xp + 16));
    acc1 = fma_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_lo))), vld1q_f32(xp + 20));
    acc2 = fma_f32(acc2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_hi))), vld1q_f32(xp + 24));
    acc3 = fma_f32(acc3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_hi))), vld1q_f32(xp + 28));

    const float32x4_t total = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    return f16_to_f32(blk.scale) * hsum_f32(total);
}

inline float dot_q4_block(const Q4Block& blk, const float* xp,
                          uint8x16_t mask0f, int8x16_t offset8) {
    const uint8x16_t bytes = vld1q_u8(blk.qs);
    const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes, mask0f)), offset8);
    const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bytes, 4)), offset8);

    const int16x8_t lo_lo = vmovl_s8(vget_low_s8(lo));
    const int16x8_t lo_hi = vmovl_s8(vget_high_s8(lo));
    const int16x8_t hi_lo = vmovl_s8(vget_low_s8(hi));
    const int16x8_t hi_hi = vmovl_s8(vget_high_s8(hi));

    float32x4_t acc0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_lo))), vld1q_f32(xp + 0));
    float32x4_t acc1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_lo))), vld1q_f32(xp + 4));
    float32x4_t acc2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_hi))), vld1q_f32(xp + 8));
    float32x4_t acc3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_hi))), vld1q_f32(xp + 12));

    acc0 = fma_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_lo))), vld1q_f32(xp + 16));
    acc1 = fma_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_lo))), vld1q_f32(xp + 20));
    acc2 = fma_f32(acc2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_hi))), vld1q_f32(xp + 24));
    acc3 = fma_f32(acc3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_hi))), vld1q_f32(xp + 28));

    const float32x4_t total = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    return f16_to_f32(blk.scale) * hsum_f32(total);
}

int neon_supported() {
    return 1;
}

void neon_matmul(const Tensor* w, const void* x, float* out, int row0, int row1) {
    const float* xf = static_cast<const float*>(x);
    const uint8_t* base = static_cast<const uint8_t*>(w->data);
    const size_t row_bytes = tensor_row_bytes(w->type, w->cols);
    const uint64_t cols = w->cols;

    switch (w->type) {
    case TensorType::F32:
        for (int r = row0; r < row1; ++r) {
            const float* row = reinterpret_cast<const float*>(base + static_cast<size_t>(r) * row_bytes);
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            uint64_t c = 0;
            for (; c + 8 <= cols; c += 8) {
                acc0 = fma_f32(acc0, vld1q_f32(row + c), vld1q_f32(xf + c));
                acc1 = fma_f32(acc1, vld1q_f32(row + c + 4), vld1q_f32(xf + c + 4));
            }
            for (; c + 4 <= cols; c += 4) {
                acc0 = fma_f32(acc0, vld1q_f32(row + c), vld1q_f32(xf + c));
            }
            float sum = hsum_f32(vaddq_f32(acc0, acc1));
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
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            float sum2 = 0.0f;
            float sum3 = 0.0f;
            uint64_t b = 0;
            for (; b + 4 <= n_blocks; b += 4) {
                sum0 += dot_q8_block(blocks[b + 0], xf + (b + 0) * 32);
                sum1 += dot_q8_block(blocks[b + 1], xf + (b + 1) * 32);
                sum2 += dot_q8_block(blocks[b + 2], xf + (b + 2) * 32);
                sum3 += dot_q8_block(blocks[b + 3], xf + (b + 3) * 32);
            }
            float sum = (sum0 + sum1) + (sum2 + sum3);
            for (; b < n_blocks; ++b) {
                sum += dot_q8_block(blocks[b], xf + b * 32);
            }
            out[r] = sum;
        }
        break;
    }

    case TensorType::Q4_0: {
        const uint64_t n_blocks = cols / 32;
        const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
        const int8x16_t offset8 = vdupq_n_s8(8);
        for (int r = row0; r < row1; ++r) {
            const Q4Block* blocks = reinterpret_cast<const Q4Block*>(base + static_cast<size_t>(r) * row_bytes);
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            float sum2 = 0.0f;
            float sum3 = 0.0f;
            uint64_t b = 0;
            for (; b + 4 <= n_blocks; b += 4) {
                sum0 += dot_q4_block(blocks[b + 0], xf + (b + 0) * 32, mask0f, offset8);
                sum1 += dot_q4_block(blocks[b + 1], xf + (b + 1) * 32, mask0f, offset8);
                sum2 += dot_q4_block(blocks[b + 2], xf + (b + 2) * 32, mask0f, offset8);
                sum3 += dot_q4_block(blocks[b + 3], xf + (b + 3) * 32, mask0f, offset8);
            }
            float sum = (sum0 + sum1) + (sum2 + sum3);
            for (; b < n_blocks; ++b) {
                sum += dot_q4_block(blocks[b], xf + b * 32, mask0f, offset8);
            }
            out[r] = sum;
        }
        break;
    }
    }
}

void neon_attention(const AttnArgs* a, int head0, int head1) {
    const int gqa_ratio = a->n_heads / a->n_kv_heads;
    const int head_dim = a->head_dim;
    const int kv_stride = a->n_kv_heads * head_dim;

    for (int h = head0; h < head1; ++h) {
        const int kv_head = h / gqa_ratio;
        const float* qh = a->q + static_cast<size_t>(h) * head_dim;

        float max_score = -std::numeric_limits<float>::infinity();
        for (int t = 0; t < a->seq_len; ++t) {
            const uint16_t* k = a->k_cache + static_cast<size_t>(t) * kv_stride + kv_head * head_dim;
            float32x4_t acc = vdupq_n_f32(0.0f);
            int d = 0;
            for (; d + 4 <= head_dim; d += 4) {
                const float kf[4] = {
                    f16_to_f32(k[d + 0]),
                    f16_to_f32(k[d + 1]),
                    f16_to_f32(k[d + 2]),
                    f16_to_f32(k[d + 3]),
                };
                acc = fma_f32(acc, vld1q_f32(qh + d), vld1q_f32(kf));
            }
            float dot = hsum_f32(acc);
            for (; d < head_dim; ++d) {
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
        int d = 0;
        const float32x4_t zero = vdupq_n_f32(0.0f);
        for (; d + 4 <= head_dim; d += 4) {
            vst1q_f32(oh + d, zero);
        }
        for (; d < head_dim; ++d) {
            oh[d] = 0.0f;
        }

        for (int t = 0; t < a->seq_len; ++t) {
            const float w = a->scores[t] * inv_sum;
            const float32x4_t wv = vdupq_n_f32(w);
            const uint16_t* v = a->v_cache + static_cast<size_t>(t) * kv_stride + kv_head * head_dim;
            d = 0;
            for (; d + 4 <= head_dim; d += 4) {
                const float vf[4] = {
                    f16_to_f32(v[d + 0]),
                    f16_to_f32(v[d + 1]),
                    f16_to_f32(v[d + 2]),
                    f16_to_f32(v[d + 3]),
                };
                vst1q_f32(oh + d, fma_f32(vld1q_f32(oh + d), wv, vld1q_f32(vf)));
            }
            for (; d < head_dim; ++d) {
                oh[d] += w * f16_to_f32(v[d]);
            }
        }
    }
}

void neon_rms_norm(const float* in, const float* w, float eps, float* out, int n) {
    float32x4_t ss_vec = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(in + i);
        ss_vec = fma_f32(ss_vec, v, v);
    }
    float ss = hsum_f32(ss_vec);
    for (; i < n; ++i) {
        ss += in[i] * in[i];
    }

    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    const float32x4_t inv_vec = vdupq_n_f32(inv);

    i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(in + i);
        const float32x4_t wv = vld1q_f32(w + i);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(v, inv_vec), wv));
    }
    for (; i < n; ++i) {
        out[i] = in[i] * inv * w[i];
    }
}

void neon_rope(float* x, int n_heads, int head_dim, int pos,
               const float* freqs, bool neox_pairing) {
    scalar_backend()->rope(x, n_heads, head_dim, pos, freqs, neox_pairing);
}

void neon_silu_mul(const float* gate, const float* up, float* out, int n) {
    scalar_backend()->silu_mul(gate, up, out, n);
}

} // namespace

const BackendOps* neon_backend() {
    static const BackendOps ops = {
        "neon",
        neon_supported,
        neon_matmul,
        neon_attention,
        neon_rms_norm,
        neon_rope,
        neon_silu_mul,
        neon_quantize_q8,
        neon_matmul_q8,
    };
    return &ops;
}

} // namespace eng

#else

namespace eng {

const BackendOps* neon_backend() {
    return nullptr;
}

} // namespace eng

#endif
