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

inline int32_t dot_s8_s8_16(int8x16_t a, int8x16_t b) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vaddvq_s32(vdotq_s32(vdupq_n_s32(0), a, b));
#else
    const int16x8_t p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    const int16x8_t p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    return vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
#endif
}

inline int32_t dot_s8_s8_32(int8x16_t a0, int8x16_t a1, int8x16_t b0, int8x16_t b1) {
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), a0, b0);
    acc = vdotq_s32(acc, a1, b1);
    return vaddvq_s32(acc);
#else
    int16x8_t p0 = vmull_s8(vget_low_s8(a0), vget_low_s8(b0));
    int16x8_t p1 = vmull_s8(vget_high_s8(a0), vget_high_s8(b0));
    p0 = vmlal_s8(p0, vget_low_s8(a1), vget_low_s8(b1));
    p1 = vmlal_s8(p1, vget_high_s8(a1), vget_high_s8(b1));
    return vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
#endif
}

inline int32_t hsum_s8_32(int8x16_t v0, int8x16_t v1) {
    const int16x8_t s = vaddq_s16(vpaddlq_s8(v0), vpaddlq_s8(v1));
    return vaddvq_s32(vpaddlq_s16(s));
}

inline float dot_s8_f32_16(int8x16_t q, const float* xp) {
    const int16x8_t q_lo = vmovl_s8(vget_low_s8(q));
    const int16x8_t q_hi = vmovl_s8(vget_high_s8(q));

    const float32x4_t acc0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q_lo))), vld1q_f32(xp + 0));
    const float32x4_t acc1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q_lo))), vld1q_f32(xp + 4));
    const float32x4_t acc2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q_hi))), vld1q_f32(xp + 8));
    const float32x4_t acc3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q_hi))), vld1q_f32(xp + 12));

    return hsum_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
}

inline float dot_s8_f32_32(int8x16_t q0, int8x16_t q1, const float* xp) {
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

    return hsum_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
}

inline float hsum_f32_32(const float* xp) {
    float32x4_t s0 = vaddq_f32(vld1q_f32(xp + 0), vld1q_f32(xp + 4));
    float32x4_t s1 = vaddq_f32(vld1q_f32(xp + 8), vld1q_f32(xp + 12));
    s0 = vaddq_f32(s0, vaddq_f32(vld1q_f32(xp + 16), vld1q_f32(xp + 20)));
    s1 = vaddq_f32(s1, vaddq_f32(vld1q_f32(xp + 24), vld1q_f32(xp + 28)));
    return hsum_f32(vaddq_f32(s0, s1));
}

inline void get_scale_min_k4(int is, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (is < 4) {
        sc = static_cast<uint8_t>(q[is] & 63u);
        m = static_cast<uint8_t>(q[is + 4] & 63u);
    } else {
        sc = static_cast<uint8_t>((q[is + 4] & 0x0Fu) | ((q[is - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[is + 4] >> 4) | ((q[is] >> 6) << 4));
    }
}

inline float dot_q5_0_q8_block(const Q5_0Block& w, const Q8Act& x) {
    uint32_t qh = 0;
    __builtin_memcpy(&qh, w.qh, sizeof(qh));
    int8_t wq[32];
    for (int j = 0; j < 16; ++j) {
        const uint8_t byte = w.qs[j];
        const uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
        const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
        wq[j] = static_cast<int8_t>(static_cast<int>((byte & 0x0Fu) | xh0) - 16);
        wq[j + 16] = static_cast<int8_t>(static_cast<int>((byte >> 4) | xh1) - 16);
    }
    const int32_t sumi = dot_s8_s8_32(vld1q_s8(wq), vld1q_s8(wq + 16),
                                      vld1q_s8(x.qs), vld1q_s8(x.qs + 16));
    return (f16_to_f32_fast(w.scale) * x.scale) * static_cast<float>(sumi);
}

inline float dot_q5_0_block(const Q5_0Block& w, const float* xp) {
    uint32_t qh = 0;
    __builtin_memcpy(&qh, w.qh, sizeof(qh));
    int8_t wq[32];
    for (int j = 0; j < 16; ++j) {
        const uint8_t byte = w.qs[j];
        const uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
        const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
        wq[j] = static_cast<int8_t>(static_cast<int>((byte & 0x0Fu) | xh0) - 16);
        wq[j + 16] = static_cast<int8_t>(static_cast<int>((byte >> 4) | xh1) - 16);
    }
    return f16_to_f32_fast(w.scale) * dot_s8_f32_32(vld1q_s8(wq), vld1q_s8(wq + 16), xp);
}

inline float dot_q8_q8_block(const Q8Block& w, const Q8Act& x) {
    const int32_t sumi = dot_s8_s8_32(vld1q_s8(w.qs), vld1q_s8(w.qs + 16),
                                      vld1q_s8(x.qs), vld1q_s8(x.qs + 16));
    return (f16_to_f32_fast(w.scale) * x.scale) * static_cast<float>(sumi);
}

inline float dot_q4_q8_block(const Q4Block& w, const Q8Act& x,
                             uint8x16_t mask0f, int8x16_t offset8) {
    const uint8x16_t bytes = vld1q_u8(w.qs);
    const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes, mask0f)), offset8);
    const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bytes, 4)), offset8);
    const int32_t sumi = dot_s8_s8_32(w0, w1, vld1q_s8(x.qs), vld1q_s8(x.qs + 16));
    return (f16_to_f32_fast(w.scale) * x.scale) * static_cast<float>(sumi);
}

inline float dot_q4_1_q8_block(const Q4_1Block& w, const Q8Act& x, uint8x16_t mask0f) {
    const uint8x16_t bytes = vld1q_u8(w.qs);
    const int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(bytes, mask0f));
    const int8x16_t w1 = vreinterpretq_s8_u8(vshrq_n_u8(bytes, 4));
    const int8x16_t x0 = vld1q_s8(x.qs);
    const int8x16_t x1 = vld1q_s8(x.qs + 16);
    const int32_t sumi = dot_s8_s8_32(w0, w1, x0, x1);
    const int32_t sum_x = hsum_s8_32(x0, x1);
    const float scale = f16_to_f32_fast(w.scale);
    const float min = f16_to_f32_fast(w.min);
    return (scale * x.scale) * static_cast<float>(sumi)
         + (min * x.scale) * static_cast<float>(sum_x);
}

inline float dot_q4_k_q8_block(const Q4KBlock& blk, const Q8Act* x, uint8x16_t mask0f) {
    const float d = f16_to_f32_fast(blk.d);
    const float dmin = f16_to_f32_fast(blk.dmin);
    float sum = 0.0f;

    for (int chunk = 0; chunk < 4; ++chunk) {
        const int is = chunk * 2;
        uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
        get_scale_min_k4(is + 0, blk.scales, sc1, m1);
        get_scale_min_k4(is + 1, blk.scales, sc2, m2);

        const uint8_t* q = blk.qs + chunk * 32;
        const uint8x16_t b0 = vld1q_u8(q);
        const uint8x16_t b1 = vld1q_u8(q + 16);

        const int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(b0, mask0f));
        const int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(b1, mask0f));
        const int8x16_t hi0 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
        const int8x16_t hi1 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));

        const Q8Act& xb0 = x[chunk * 2 + 0];
        const Q8Act& xb1 = x[chunk * 2 + 1];
        const int8x16_t x00 = vld1q_s8(xb0.qs);
        const int8x16_t x01 = vld1q_s8(xb0.qs + 16);
        const int8x16_t x10 = vld1q_s8(xb1.qs);
        const int8x16_t x11 = vld1q_s8(xb1.qs + 16);

        sum += (d * static_cast<float>(sc1) * xb0.scale) * static_cast<float>(dot_s8_s8_32(lo0, lo1, x00, x01))
             - (dmin * static_cast<float>(m1) * xb0.scale) * static_cast<float>(hsum_s8_32(x00, x01));
        sum += (d * static_cast<float>(sc2) * xb1.scale) * static_cast<float>(dot_s8_s8_32(hi0, hi1, x10, x11))
             - (dmin * static_cast<float>(m2) * xb1.scale) * static_cast<float>(hsum_s8_32(x10, x11));
    }

    return sum;
}

inline float dot_q6_k_q8_block(const Q6KBlock& blk, const Q8Act* x,
                               uint8x16_t mask0f, uint8x16_t mask03, int8x16_t offset32) {
    const float d = f16_to_f32_fast(blk.d);
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;

    for (int n = 0; n < 2; ++n) {
        const uint8_t* ql = blk.ql + n * 64;
        const uint8_t* qh = blk.qh + n * 32;
        const int8_t* sc = blk.scales + n * 8;
        const Q8Act* xb = x + n * 4;
        const float dx0 = d * xb[0].scale;
        const float dx1 = d * xb[1].scale;
        const float dx2 = d * xb[2].scale;
        const float dx3 = d * xb[3].scale;

        for (int is = 0; is < 2; ++is) {
            const int off = is * 16;
            const uint8x16_t ql0 = vld1q_u8(ql + off);
            const uint8x16_t ql1 = vld1q_u8(ql + off + 32);
            const uint8x16_t qhv = vld1q_u8(qh + off);

            const int8x16_t q1 = vsubq_s8(
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask0f),
                                             vshlq_n_u8(vandq_u8(qhv, mask03), 4))),
                offset32);
            const int8x16_t q2 = vsubq_s8(
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask0f),
                                             vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), mask03), 4))),
                offset32);
            const int8x16_t q3 = vsubq_s8(
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4),
                                             vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), mask03), 4))),
                offset32);
            const int8x16_t q4 = vsubq_s8(
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4),
                                             vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 6), mask03), 4))),
                offset32);

            sum0 += (dx0 * static_cast<float>(sc[is + 0]))
                  * static_cast<float>(dot_s8_s8_16(q1, vld1q_s8(xb[0].qs + off)));
            sum1 += (dx1 * static_cast<float>(sc[is + 2]))
                  * static_cast<float>(dot_s8_s8_16(q2, vld1q_s8(xb[1].qs + off)));
            sum2 += (dx2 * static_cast<float>(sc[is + 4]))
                  * static_cast<float>(dot_s8_s8_16(q3, vld1q_s8(xb[2].qs + off)));
            sum3 += (dx3 * static_cast<float>(sc[is + 6]))
                  * static_cast<float>(dot_s8_s8_16(q4, vld1q_s8(xb[3].qs + off)));
        }
    }

    return (sum0 + sum1) + (sum2 + sum3);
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
    } else if (w->type == TensorType::Q4_1) {
        const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
        for (int r = row0; r < row1; ++r) {
            const Q4_1Block* blocks = reinterpret_cast<const Q4_1Block*>(base + static_cast<size_t>(r) * row_bytes);
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            uint64_t b = 0;
            for (; b + 2 <= n_blocks; b += 2) {
                sum0 += dot_q4_1_q8_block(blocks[b + 0], x[b + 0], mask0f);
                sum1 += dot_q4_1_q8_block(blocks[b + 1], x[b + 1], mask0f);
            }
            float sum = sum0 + sum1;
            for (; b < n_blocks; ++b) {
                sum += dot_q4_1_q8_block(blocks[b], x[b], mask0f);
            }
            out[r] = sum;
        }
    } else if (w->type == TensorType::Q5_0) {
        for (int r = row0; r < row1; ++r) {
            const Q5_0Block* blocks = reinterpret_cast<const Q5_0Block*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t b = 0; b < n_blocks; ++b) {
                sum += dot_q5_0_q8_block(blocks[b], x[b]);
            }
            out[r] = sum;
        }
    } else if (w->type == TensorType::Q4_K) {
        const uint64_t n_super = w->cols / 256;
        const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
        int r = row0;
        for (; r + 4 <= row1; r += 4) {
            const Q4KBlock* b0 = reinterpret_cast<const Q4KBlock*>(base + static_cast<size_t>(r + 0) * row_bytes);
            const Q4KBlock* b1 = reinterpret_cast<const Q4KBlock*>(base + static_cast<size_t>(r + 1) * row_bytes);
            const Q4KBlock* b2 = reinterpret_cast<const Q4KBlock*>(base + static_cast<size_t>(r + 2) * row_bytes);
            const Q4KBlock* b3 = reinterpret_cast<const Q4KBlock*>(base + static_cast<size_t>(r + 3) * row_bytes);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint64_t b = 0; b < n_super; ++b) {
                const Q8Act* xb = x + b * 8;
                s0 += dot_q4_k_q8_block(b0[b], xb, mask0f);
                s1 += dot_q4_k_q8_block(b1[b], xb, mask0f);
                s2 += dot_q4_k_q8_block(b2[b], xb, mask0f);
                s3 += dot_q4_k_q8_block(b3[b], xb, mask0f);
            }
            out[r + 0] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
        }
        for (; r + 2 <= row1; r += 2) {
            const Q4KBlock* b0 = reinterpret_cast<const Q4KBlock*>(base + static_cast<size_t>(r) * row_bytes);
            const Q4KBlock* b1 = reinterpret_cast<const Q4KBlock*>(base + static_cast<size_t>(r + 1) * row_bytes);
            float s0 = 0.0f;
            float s1 = 0.0f;
            for (uint64_t b = 0; b < n_super; ++b) {
                const Q8Act* xb = x + b * 8;
                s0 += dot_q4_k_q8_block(b0[b], xb, mask0f);
                s1 += dot_q4_k_q8_block(b1[b], xb, mask0f);
            }
            out[r] = s0;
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
    } else if (w->type == TensorType::Q6_K) {
        const uint64_t n_super = w->cols / 256;
        const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
        const uint8x16_t mask03 = vdupq_n_u8(0x03u);
        const int8x16_t offset32 = vdupq_n_s8(32);
        int r = row0;
        for (; r + 4 <= row1; r += 4) {
            const Q6KBlock* b0 = reinterpret_cast<const Q6KBlock*>(base + static_cast<size_t>(r + 0) * row_bytes);
            const Q6KBlock* b1 = reinterpret_cast<const Q6KBlock*>(base + static_cast<size_t>(r + 1) * row_bytes);
            const Q6KBlock* b2 = reinterpret_cast<const Q6KBlock*>(base + static_cast<size_t>(r + 2) * row_bytes);
            const Q6KBlock* b3 = reinterpret_cast<const Q6KBlock*>(base + static_cast<size_t>(r + 3) * row_bytes);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint64_t b = 0; b < n_super; ++b) {
                const Q8Act* xb = x + b * 8;
                s0 += dot_q6_k_q8_block(b0[b], xb, mask0f, mask03, offset32);
                s1 += dot_q6_k_q8_block(b1[b], xb, mask0f, mask03, offset32);
                s2 += dot_q6_k_q8_block(b2[b], xb, mask0f, mask03, offset32);
                s3 += dot_q6_k_q8_block(b3[b], xb, mask0f, mask03, offset32);
            }
            out[r + 0] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
        }
        for (; r + 2 <= row1; r += 2) {
            const Q6KBlock* b0 = reinterpret_cast<const Q6KBlock*>(base + static_cast<size_t>(r) * row_bytes);
            const Q6KBlock* b1 = reinterpret_cast<const Q6KBlock*>(base + static_cast<size_t>(r + 1) * row_bytes);
            float s0 = 0.0f;
            float s1 = 0.0f;
            for (uint64_t b = 0; b < n_super; ++b) {
                const Q8Act* xb = x + b * 8;
                s0 += dot_q6_k_q8_block(b0[b], xb, mask0f, mask03, offset32);
                s1 += dot_q6_k_q8_block(b1[b], xb, mask0f, mask03, offset32);
            }
            out[r] = s0;
            out[r + 1] = s1;
        }
        for (; r < row1; ++r) {
            const Q6KBlock* blocks = reinterpret_cast<const Q6KBlock*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t b = 0; b < n_super; ++b) {
                sum += dot_q6_k_q8_block(blocks[b], x + b * 8, mask0f, mask03, offset32);
            }
            out[r] = sum;
        }
    }
}

inline float dot_q8_block(const Q8Block& blk, const float* xp) {
    return f16_to_f32_fast(blk.scale) * dot_s8_f32_32(vld1q_s8(blk.qs), vld1q_s8(blk.qs + 16), xp);
}

inline float dot_q4_block(const Q4Block& blk, const float* xp,
                          uint8x16_t mask0f, int8x16_t offset8) {
    const uint8x16_t bytes = vld1q_u8(blk.qs);
    const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes, mask0f)), offset8);
    const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bytes, 4)), offset8);
    return f16_to_f32_fast(blk.scale) * dot_s8_f32_32(lo, hi, xp);
}

inline float dot_q4_1_block(const Q4_1Block& blk, const float* xp, uint8x16_t mask0f) {
    const uint8x16_t bytes = vld1q_u8(blk.qs);
    const int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(bytes, mask0f));
    const int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(bytes, 4));
    return f16_to_f32_fast(blk.scale) * dot_s8_f32_32(lo, hi, xp)
         + f16_to_f32_fast(blk.min) * hsum_f32_32(xp);
}

inline float dot_q4_k_block(const Q4KBlock& blk, const float* xp, uint8x16_t mask0f) {
    const float d = f16_to_f32_fast(blk.d);
    const float dmin = f16_to_f32_fast(blk.dmin);
    float sum = 0.0f;

    for (int chunk = 0; chunk < 4; ++chunk) {
        const int is = chunk * 2;
        uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
        get_scale_min_k4(is + 0, blk.scales, sc1, m1);
        get_scale_min_k4(is + 1, blk.scales, sc2, m2);

        const uint8_t* q = blk.qs + chunk * 32;
        const uint8x16_t b0 = vld1q_u8(q);
        const uint8x16_t b1 = vld1q_u8(q + 16);

        const int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(b0, mask0f));
        const int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(b1, mask0f));
        const int8x16_t hi0 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
        const int8x16_t hi1 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));

        const float* xp0 = xp + (chunk * 2 + 0) * 32;
        const float* xp1 = xp + (chunk * 2 + 1) * 32;

        sum += (d * static_cast<float>(sc1)) * dot_s8_f32_32(lo0, lo1, xp0)
             - (dmin * static_cast<float>(m1)) * hsum_f32_32(xp0);
        sum += (d * static_cast<float>(sc2)) * dot_s8_f32_32(hi0, hi1, xp1)
             - (dmin * static_cast<float>(m2)) * hsum_f32_32(xp1);
    }

    return sum;
}

inline float dot_q6_k_block(const Q6KBlock& blk, const float* xp,
                            uint8x16_t mask0f, uint8x16_t mask03, int8x16_t offset32) {
    const float d = f16_to_f32_fast(blk.d);
    float sum = 0.0f;

    for (int n = 0; n < 2; ++n) {
        const uint8_t* ql = blk.ql + n * 64;
        const uint8_t* qh = blk.qh + n * 32;
        const int8_t* sc = blk.scales + n * 8;
        const float* xh = xp + n * 128;

        for (int is = 0; is < 2; ++is) {
            const int off = is * 16;
            const uint8x16_t ql0 = vld1q_u8(ql + off);
            const uint8x16_t ql1 = vld1q_u8(ql + off + 32);
            const uint8x16_t qhv = vld1q_u8(qh + off);

            const int8x16_t q1 = vsubq_s8(
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask0f),
                                             vshlq_n_u8(vandq_u8(qhv, mask03), 4))),
                offset32);
            const int8x16_t q2 = vsubq_s8(
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask0f),
                                             vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), mask03), 4))),
                offset32);
            const int8x16_t q3 = vsubq_s8(
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4),
                                             vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), mask03), 4))),
                offset32);
            const int8x16_t q4 = vsubq_s8(
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4),
                                             vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 6), mask03), 4))),
                offset32);

            sum += (d * static_cast<float>(sc[is + 0])) * dot_s8_f32_16(q1, xh + 0 + off);
            sum += (d * static_cast<float>(sc[is + 2])) * dot_s8_f32_16(q2, xh + 32 + off);
            sum += (d * static_cast<float>(sc[is + 4])) * dot_s8_f32_16(q3, xh + 64 + off);
            sum += (d * static_cast<float>(sc[is + 6])) * dot_s8_f32_16(q4, xh + 96 + off);
        }
    }

    return sum;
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

    case TensorType::Q4_1: {
        const uint64_t n_blocks = cols / 32;
        const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
        for (int r = row0; r < row1; ++r) {
            const Q4_1Block* blocks = reinterpret_cast<const Q4_1Block*>(base + static_cast<size_t>(r) * row_bytes);
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            float sum2 = 0.0f;
            float sum3 = 0.0f;
            uint64_t b = 0;
            for (; b + 4 <= n_blocks; b += 4) {
                sum0 += dot_q4_1_block(blocks[b + 0], xf + (b + 0) * 32, mask0f);
                sum1 += dot_q4_1_block(blocks[b + 1], xf + (b + 1) * 32, mask0f);
                sum2 += dot_q4_1_block(blocks[b + 2], xf + (b + 2) * 32, mask0f);
                sum3 += dot_q4_1_block(blocks[b + 3], xf + (b + 3) * 32, mask0f);
            }
            float sum = (sum0 + sum1) + (sum2 + sum3);
            for (; b < n_blocks; ++b) {
                sum += dot_q4_1_block(blocks[b], xf + b * 32, mask0f);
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
                sum += dot_q5_0_block(blocks[b], xf + b * 32);
            }
            out[r] = sum;
        }
        break;
    }

    case TensorType::Q4_K: {
        const uint64_t n_super = cols / 256;
        const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
        for (int r = row0; r < row1; ++r) {
            const Q4KBlock* blocks = reinterpret_cast<const Q4KBlock*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t b = 0; b < n_super; ++b) {
                sum += dot_q4_k_block(blocks[b], xf + b * 256, mask0f);
            }
            out[r] = sum;
        }
        break;
    }

    case TensorType::Q6_K: {
        const uint64_t n_super = cols / 256;
        const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
        const uint8x16_t mask03 = vdupq_n_u8(0x03u);
        const int8x16_t offset32 = vdupq_n_s8(32);
        for (int r = row0; r < row1; ++r) {
            const Q6KBlock* blocks = reinterpret_cast<const Q6KBlock*>(base + static_cast<size_t>(r) * row_bytes);
            float sum = 0.0f;
            for (uint64_t b = 0; b < n_super; ++b) {
                sum += dot_q6_k_block(blocks[b], xf + b * 256, mask0f, mask03, offset32);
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
#if defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__)
                const float32x4_t kv = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k + d)));
                acc = fma_f32(acc, vld1q_f32(qh + d), kv);
#else
                const float kf[4] = {
                    f16_to_f32(k[d + 0]),
                    f16_to_f32(k[d + 1]),
                    f16_to_f32(k[d + 2]),
                    f16_to_f32(k[d + 3]),
                };
                acc = fma_f32(acc, vld1q_f32(qh + d), vld1q_f32(kf));
#endif
            }
            float dot = hsum_f32(acc);
            for (; d < head_dim; ++d) {
                dot += qh[d] * f16_to_f32_fast(k[d]);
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
#if defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__)
                const float32x4_t vv = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(v + d)));
                vst1q_f32(oh + d, fma_f32(vld1q_f32(oh + d), wv, vv));
#else
                const float vf[4] = {
                    f16_to_f32(v[d + 0]),
                    f16_to_f32(v[d + 1]),
                    f16_to_f32(v[d + 2]),
                    f16_to_f32(v[d + 3]),
                };
                vst1q_f32(oh + d, fma_f32(vld1q_f32(oh + d), wv, vld1q_f32(vf)));
#endif
            }
            for (; d < head_dim; ++d) {
                oh[d] += w * f16_to_f32_fast(v[d]);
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
