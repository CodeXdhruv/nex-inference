// Weight storage formats: sizes, half-float conversion and conversion of rows to float.
#include "backend/backend.h"

#include <cstring>
#include <limits>

namespace eng {

namespace {

constexpr TypeInfo kTypes[] = {
    {TensorType::F32, 1, 4},
    {TensorType::F16, 1, 2},
    {TensorType::BF16, 1, 2},
    {TensorType::Q4_0, 32, sizeof(Q4Block)},
    {TensorType::Q4_1, 32, sizeof(Q4_1Block)},
    {TensorType::Q5_0, 32, sizeof(Q5_0Block)},
    {TensorType::Q5_1, 32, sizeof(Q5_1Block)},
    {TensorType::Q8_0, 32, sizeof(Q8Block)},
    {TensorType::IQ4_NL, 32, sizeof(Q4Block)},
    {TensorType::MXFP4, 32, sizeof(Mxfp4Block)},
    {TensorType::IQ4_XS, 256, sizeof(Iq4XsBlock)},
    {TensorType::Q2_K, 256, sizeof(Q2KBlock)},
    {TensorType::Q3_K, 256, sizeof(Q3KBlock)},
    {TensorType::Q4_K, 256, sizeof(Q4KBlock)},
    {TensorType::Q5_K, 256, sizeof(Q5KBlock)},
    {TensorType::Q6_K, 256, sizeof(Q6KBlock)},
};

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

// __restrict: `b` is read as bytes, which may alias anything, and compilers would not use vectors at -O2.
void dequantize(const Q8Block& b, float* __restrict out) {
    const float d = f16_to_f32(b.scale);
    for (int j = 0; j < 32; ++j) {
        out[j] = d * static_cast<float>(b.qs[j]);
    }
}

void dequantize(const Q4Block& b, float* __restrict out) {
    const float d = f16_to_f32(b.scale);
    for (int j = 0; j < 16; ++j) {
        out[j] = d * static_cast<float>((b.qs[j] & 0x0F) - 8);
        out[j + 16] = d * static_cast<float>((b.qs[j] >> 4) - 8);
    }
}

void dequantize(const Q4_1Block& b, float* __restrict out) {
    const float d = f16_to_f32(b.scale);
    const float m = f16_to_f32(b.min);
    for (int j = 0; j < 16; ++j) {
        out[j] = d * static_cast<float>(b.qs[j] & 0x0F) + m;
        out[j + 16] = d * static_cast<float>(b.qs[j] >> 4) + m;
    }
}

// 32 codes of 4 bits that stand for scale * values[code].
void dequantize_codes(const uint8_t* qs, float scale, const int8_t* values, float* out) {
    float v[16];
    for (int i = 0; i < 16; ++i) {
        v[i] = scale * static_cast<float>(values[i]);
    }
    for (int j = 0; j < 16; ++j) {
        out[j] = v[qs[j] & 0x0F];
        out[j + 16] = v[qs[j] >> 4];
    }
}

void dequantize(const Mxfp4Block& b, float* out) {
    const uint32_t e = b.exponent; // the scales of the first two are not normal numbers
    dequantize_codes(b.qs, bits_to_f32(e < 2 ? 0x00200000u << e : (e - 1) << 23), kMxfp4Values, out);
}

void dequantize(const Iq4XsBlock& b, float* out) {
    const float d = f16_to_f32(b.d);
    for (int j = 0; j < 8; ++j) {
        const int s = (b.scales_lo[j / 2] >> (j % 2 * 4) & 0x0F) | (b.scales_hi >> (j * 2) & 3) << 4;
        dequantize_codes(b.qs[j], d * static_cast<float>(s - 32), kIq4Values, out + j * 32);
    }
}

// 32 numbers of 5 bits; the upper one is apart.
template <typename F>
inline void dequantize_fives(const uint8_t* high, const uint8_t* qs, float* __restrict out, F value) {
    uint32_t qh = 0;
    std::memcpy(&qh, high, sizeof(qh));
    static constexpr uint32_t kBit[16] = {1u << 0, 1u << 1, 1u << 2,  1u << 3,  1u << 4,  1u << 5,  1u << 6,  1u << 7,
                                          1u << 8, 1u << 9, 1u << 10, 1u << 11, 1u << 12, 1u << 13, 1u << 14, 1u << 15};
    for (int j = 0; j < 16; ++j) {
        out[j] = value((qs[j] & 0x0F) + ((qh & kBit[j]) != 0 ? 16 : 0));
        out[j + 16] = value((qs[j] >> 4) + ((qh >> 16 & kBit[j]) != 0 ? 16 : 0));
    }
}

void dequantize(const Q5_0Block& b, float* __restrict out) {
    const float d = f16_to_f32(b.scale);
    dequantize_fives(b.qh, b.qs, out, [&](int q) { return d * static_cast<float>(q - 16); });
}

void dequantize(const Q5_1Block& b, float* __restrict out) {
    const float d = f16_to_f32(b.scale);
    const float m = f16_to_f32(b.min);
    dequantize_fives(b.qh, b.qs, out, [&](int q) { return d * static_cast<float>(q) + m; });
}

// Q4_K and Q5_K; `high` gives the bits above the lower four.
template <typename Block, typename High>
void dequantize_with_mins(const Block& b, float* __restrict out, High high) {
    const float d = f16_to_f32(b.d);
    const float dmin = f16_to_f32(b.dmin);
    for (int is = 0; is < 8; ++is) {
        uint8_t scale = 0;
        uint8_t min = 0;
        get_scale_min_k4(is, b.scales, scale, min);
        const float ds = d * static_cast<float>(scale);
        const float ms = dmin * static_cast<float>(min);
        const uint8_t* q = b.qs + (is / 2) * 32;
        const int shift = (is % 2) * 4; // even sub-blocks sit in the low nibbles
        for (int l = 0; l < 32; ++l) {
            out[is * 32 + l] = ds * static_cast<float>(((q[l] >> shift) & 0x0F) | high(is, l)) - ms;
        }
    }
}

void dequantize(const Q4KBlock& b, float* __restrict out) {
    dequantize_with_mins(b, out, [](int, int) { return 0; });
}

void dequantize(const Q5KBlock& b, float* __restrict out) {
    dequantize_with_mins(b, out, [&](int is, int l) { return ((b.qh[l] >> is) & 1) << 4; });
}

// Weight l of the 16 in sub-block `is`, lower two bits. Q2_K and Q3_K.
inline int two_bits(const uint8_t* qs, int is, int l) {
    return qs[is / 8 * 32 + is % 2 * 16 + l] >> (is / 2 % 4 * 2) & 3;
}

void dequantize(const Q2KBlock& b, float* __restrict out) {
    const float d = f16_to_f32(b.d);
    const float dmin = f16_to_f32(b.dmin);
    for (int is = 0; is < 16; ++is, out += 16) {
        const float scale = d * static_cast<float>(b.scales[is] & 0x0F);
        const float min = dmin * static_cast<float>(b.scales[is] >> 4);
        for (int l = 0; l < 16; ++l) {
            out[l] = scale * static_cast<float>(two_bits(b.qs, is, l)) - min;
        }
    }
}

void dequantize(const Q3KBlock& b, float* __restrict out) {
    const float d = f16_to_f32(b.d);
    for (int is = 0; is < 16; ++is, out += 16) {
        const int s = (b.scales[is % 8] >> (is / 8 * 4) & 0x0F) | (b.scales[8 + is % 4] >> (is / 4 * 2) & 3) << 4;
        const float scale = d * static_cast<float>(s - 32);
        for (int l = 0; l < 16; ++l) {
            const int high = b.hmask[is % 2 * 16 + l] >> (is / 2) & 1;
            out[l] = scale * static_cast<float>(two_bits(b.qs, is, l) + high * 4 - 4);
        }
    }
}

void dequantize(const Q6KBlock& b, float* __restrict out) {
    const float d = f16_to_f32(b.d);
    for (int is = 0; is < 16; ++is) {
        const int half = is / 8;     // each half has 64 low bytes and 32 high bytes
        const int part = is % 8 / 2; // four groups of 32 share them
        const uint8_t* lo = b.ql + half * 64 + part % 2 * 32 + is % 2 * 16;
        const uint8_t* hi = b.qh + half * 32 + is % 2 * 16;
        const float scale = d * static_cast<float>(b.scales[is]);
        for (int l = 0; l < 16; ++l) {
            const int q = (lo[l] >> (part / 2 * 4) & 0x0F) | (hi[l] >> (part * 2) & 3) << 4;
            out[is * 16 + l] = scale * static_cast<float>(q - 32);
        }
    }
}

template <typename Block>
void dequantize_blocks(const void* src, uint64_t n, uint64_t block, float* out) {
    const auto* blocks = static_cast<const Block*>(src);
    for (uint64_t b = 0; b < n / block; ++b) {
        dequantize(blocks[b], out + b * block);
    }
}

} // namespace

const TypeInfo* type_info(uint32_t raw_type) {
    for (const TypeInfo& t : kTypes) {
        if (static_cast<uint32_t>(t.type) == raw_type) {
            return &t;
        }
    }
    return nullptr;
}

size_t tensor_row_bytes(TensorType type, uint64_t cols) {
    const TypeInfo* t = type_info(static_cast<uint32_t>(type));
    if (t == nullptr || cols % t->block != 0 ||
        cols / t->block > std::numeric_limits<size_t>::max() / t->bytes) {
        return 0;
    }
    return static_cast<size_t>(cols / t->block) * t->bytes;
}

size_t tensor_total_bytes(TensorType type, uint64_t cols, uint64_t rows) {
    const size_t row_bytes = tensor_row_bytes(type, cols);
    if (row_bytes == 0 || rows == 0 || rows > std::numeric_limits<size_t>::max() / row_bytes) {
        return 0;
    }
    return row_bytes * static_cast<size_t>(rows);
}

void dequantize_row(TensorType type, const void* src, uint64_t n, float* out) {
    switch (type) {
    case TensorType::F32:
        std::memcpy(out, src, static_cast<size_t>(n) * sizeof(float));
        break;
    case TensorType::F16:
        for (uint64_t i = 0; i < n; ++i) {
            out[i] = f16_to_f32(static_cast<const uint16_t*>(src)[i]);
        }
        break;
    case TensorType::BF16:
        for (uint64_t i = 0; i < n; ++i) {
            out[i] = bits_to_f32(static_cast<uint32_t>(static_cast<const uint16_t*>(src)[i]) << 16);
        }
        break;
    case TensorType::Q4_0: dequantize_blocks<Q4Block>(src, n, 32, out); break;
    case TensorType::Q4_1: dequantize_blocks<Q4_1Block>(src, n, 32, out); break;
    case TensorType::Q5_0: dequantize_blocks<Q5_0Block>(src, n, 32, out); break;
    case TensorType::Q5_1: dequantize_blocks<Q5_1Block>(src, n, 32, out); break;
    case TensorType::Q8_0: dequantize_blocks<Q8Block>(src, n, 32, out); break;
    case TensorType::MXFP4: dequantize_blocks<Mxfp4Block>(src, n, 32, out); break;
    case TensorType::IQ4_NL:
        for (const auto* b = static_cast<const Q4Block*>(src); n != 0; n -= 32, ++b, out += 32) {
            dequantize_codes(b->qs, f16_to_f32(b->scale), kIq4Values, out);
        }
        break;
    case TensorType::IQ4_XS: dequantize_blocks<Iq4XsBlock>(src, n, 256, out); break;
    case TensorType::Q2_K: dequantize_blocks<Q2KBlock>(src, n, 256, out); break;
    case TensorType::Q3_K: dequantize_blocks<Q3KBlock>(src, n, 256, out); break;
    case TensorType::Q4_K: dequantize_blocks<Q4KBlock>(src, n, 256, out); break;
    case TensorType::Q5_K: dequantize_blocks<Q5KBlock>(src, n, 256, out); break;
    case TensorType::Q6_K: dequantize_blocks<Q6KBlock>(src, n, 256, out); break;
    }
}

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

} // namespace eng
