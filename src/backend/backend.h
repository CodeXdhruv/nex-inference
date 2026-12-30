#pragma once

#include <cstddef>
#include <cstdint>

namespace eng {

enum class TensorType : uint32_t {
    F32 = 0,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q8_0 = 8,
    Q4_K = 12,
    Q6_K = 14,
};

struct Tensor {
    const void* data = nullptr;
    TensorType type = TensorType::F32;
    uint64_t cols = 0; // dims[0], contiguous row length
    uint64_t rows = 1; // dims[1]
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
};

// IEEE 754 binary16 <-> float32 conversion helpers.
float f16_to_f32(uint16_t h);
uint16_t f32_to_f16(float f);

// Returns the byte size of one row of `cols` elements of `type`, or 0 on invalid/overflow.
size_t tensor_row_bytes(TensorType type, uint64_t cols);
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
