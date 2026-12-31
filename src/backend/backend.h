#pragma once

#include <cstddef>
#include <cstdint>

namespace eng {

enum class TensorType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q8_0 = 8,
    Q4_K = 12,
    Q6_K = 14,
};


// Returns the byte size of one row of `cols` elements of `type`, or 0 on invalid/overflow.
size_t tensor_row_bytes(TensorType type, uint64_t cols);

struct Tensor {
    const void* data = nullptr;
    TensorType type = TensorType::F32;
    uint64_t cols = 0; // dims[0], contiguous row length
    uint64_t rows = 1; // dims[1]

    const uint8_t* row(uint64_t r) const {
        return static_cast<const uint8_t*>(data) + static_cast<size_t>(r) * tensor_row_bytes(type, cols);
    }
};

struct Q8Block {
    uint16_t scale; // IEEE 754 binary16
    int8_t qs[32];
};

struct Q4Block {
    uint16_t scale; // IEEE 754 binary16
    uint8_t qs[16]; // low nibble: j, high nibble: j + 16
};

struct Q4_1Block {
    uint16_t scale; // IEEE 754 binary16
    uint16_t min;   // IEEE 754 binary16
    uint8_t qs[16]; // low nibble: j, high nibble: j + 16
};

struct Q5_0Block {
    uint16_t scale; // IEEE 754 binary16
    uint8_t qh[4];  // 5th bit of each weight
    uint8_t qs[16]; // low 4 bits: low nibble j, high nibble j + 16
};

// K-quant super-block: 256 weights.
struct Q4KBlock {
    uint16_t d;           // super-block scale (f16)
    uint16_t dmin;        // super-block min (f16)
    uint8_t scales[12];   // 8 packed 6-bit scales and 6-bit mins
    uint8_t qs[128];      // 4-bit quantized weights
};

// K-quant super-block: 256 weights.
struct Q6KBlock {
    uint8_t ql[128];      // lower 4 bits of quants
    uint8_t qh[64];       // upper 2 bits of quants
    int8_t scales[16];    // 8-bit sub-block scales
    uint16_t d;           // super-block scale (f16)
};

struct Q8Act {
    float scale;
    int8_t qs[32];
};

struct AttnArgs {
    const float* q = nullptr;       // [n_heads * head_dim]
    const uint16_t* k_cache = nullptr; // [max_ctx * n_kv_heads * head_dim] F16
    const uint16_t* v_cache = nullptr; // [max_ctx * n_kv_heads * head_dim] F16
    float* out = nullptr;           // [n_heads * head_dim]
    float* scores = nullptr;        // scratch [max_ctx]
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int seq_len = 0; // number of tokens in cache including current token
    int max_ctx = 0;
    float scale = 0.0f;
};

// One head of a gated delta net: a memory m of [dim][dim] with a row per value and a column per key, and a run
// of tokens. Each token replaces row j by a * row + d[j] * k, where d[j] = b * (v[j] - a * dot(row, k)), and then
// reads out[j] = dot(row, q) / sqrt(dim). k, q, v, d and out are [tokens][dim]; a and b are [tokens].
//
// m may lag behind: the kernel brings it up to date with n_old tokens whose d is known, runs n new ones on a
// copy of each row and leaves their updates to the next call.
struct DeltaArgs {
    int dim = 0; // multiple of 32
    float* m = nullptr;

    int n_old = 0;
    const float* old_k = nullptr;
    const float* old_d = nullptr;
    const float* old_a = nullptr;

    int n = 0;
    const float* k = nullptr;
    const float* q = nullptr;
    const float* v = nullptr;
    const float* a = nullptr;
    const float* b = nullptr;
    float* d = nullptr;
    float* out = nullptr;

    float* scratch = nullptr; // [4 * dim + n]
};

struct BackendOps {
    const char* name;
    int  (*supported)();
    void (*matmul)(const Tensor* w, const void* x, float* out, int row0, int row1);
    void (*attention)(const AttnArgs* a, int head0, int head1);
    void (*rms_norm)(const float* in, const float* w, float eps, float* out, int n);
    void (*rope)(float* x, int n_heads, int head_dim, int pos,
                 const float* freqs, bool neox_pairing);
    void (*silu_mul)(const float* gate, const float* up, float* out, int n);
    void (*quantize_q8)(const float* x, Q8Act* out, uint64_t cols);
    void (*matmul_q8)(const Tensor* w, const Q8Act* x, float* out, int row0, int row1);

    // The members below may be nullptr.

    // Attention over n consecutive F16 rows of `dim` values.
    // out[i] = scale * dot(q, row i), and out = sum of weights[i] * row i.
    void (*dot_f16)(const float* q, const uint16_t* rows, int n, int dim, float scale, float* out) = nullptr;
    void (*sum_f16)(const float* weights, const uint16_t* rows, int n, int dim, float* out) = nullptr;

    // Repacked weights. pack_bytes returns the size of the private copy, 0 to use the tensor as it is; pack
    // fills it (64-byte aligned). matmul_packed multiplies rows [row0, row1) with n inputs that are x_stride
    // blocks apart; out[t * out_stride] receives row0 of input t. row0 is a multiple of 32, and so is row1
    // unless it is the last row.
    size_t (*pack_bytes)(const Tensor* w) = nullptr;
    void (*pack)(const Tensor* w, void* dst) = nullptr;
    void (*matmul_packed)(const Tensor* w, const void* packed, const Q8Act* x, size_t x_stride, int n,
                          float* out, size_t out_stride, int row0, int row1) = nullptr;

    // Convolution of every column with its own taps, for n rows t and `width` columns i:
    // out[t * out_stride + i] = sum over j < n_taps of taps[j * in_stride + i] * in[(t + j) * in_stride + i].
    void (*conv_columns)(const float* in, const float* taps, size_t in_stride, int n_taps, int n, int width,
                         float* out, size_t out_stride) = nullptr;
    // Rows [row0, row1), multiples of 32, of a DeltaArgs.
    void (*delta_rows)(const DeltaArgs* a, int row0, int row1) = nullptr;
};

// IEEE 754 binary16 <-> float32 conversion helpers.
float f16_to_f32(uint16_t h);
uint16_t f32_to_f16(float f);

// Storage of one weight type: `block` consecutive values take `bytes` bytes.
struct TypeInfo {
    TensorType type;
    uint32_t block;
    uint32_t bytes;
};
// Looks up a GGUF type id; nullptr when the engine cannot read that type.
const TypeInfo* type_info(uint32_t raw_type);

// Scale and minimum of sub-block j (0..7) of a Q4_K block, 6 bits each.
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// Converts n values (a multiple of the block size) to float.
void dequantize_row(TensorType type, const void* src, uint64_t n, float* out);

// Returns the total byte size of `rows * cols` elements of `type`, or 0 on invalid/overflow.
size_t tensor_total_bytes(TensorType type, uint64_t cols, uint64_t rows);

// Scalar backend operations.
const BackendOps* scalar_backend();

// ARM NEON backend operations (returns nullptr on non-ARM64 targets).
const BackendOps* neon_backend();

// x86 AVX2 backend operations (returns nullptr on non-AVX2 targets).
const BackendOps* avx2_backend();

// Optional Apple Metal GPU backend (returns nullptr when ENG_ENABLE_METAL is OFF).
const BackendOps* metal_backend();

} // namespace eng
