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
    Q5_1 = 7,
    Q8_0 = 8,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ4_NL = 20,
    IQ4_XS = 23,
    BF16 = 30, // the upper half of a float32
    MXFP4 = 39,
};

// Types that are multiplied with floats and not with activations rounded to int8.
constexpr bool is_float(TensorType t) {
    return t == TensorType::F32 || t == TensorType::F16 || t == TensorType::BF16;
}

// Returns the byte size of one row of `cols` elements of `type`, or 0 on invalid/overflow.
size_t tensor_row_bytes(TensorType type, uint64_t cols);

struct Tensor {
    const void* data = nullptr;
    TensorType type = TensorType::F32;
    uint64_t cols = 0; // dims[0], contiguous row length
    uint64_t rows = 1; // dims[1]
    bool split = false; // Q8_0 and Q6_K: pack the upper and lower bits of each weight apart, see BackendOps::limits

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

struct Q5_1Block {
    uint16_t scale; // IEEE 754 binary16
    uint16_t min;   // IEEE 754 binary16
    uint8_t qh[4];  // like Q5_0Block
    uint8_t qs[16];
};

// Like Q4Block, but the 4 bits choose a value from a table. IQ4_NL is a Q4Block read with kIq4Values.
struct Mxfp4Block {
    uint8_t exponent; // the scale is 2^(exponent - 128)
    uint8_t qs[16];
};
constexpr int8_t kMxfp4Values[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
constexpr int8_t kIq4Values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// Super-block: 8 blocks of 32 weights, read with kIq4Values. The scale of block j is d * (s - 32).
struct Iq4XsBlock {
    uint16_t d;          // super-block scale (f16)
    uint16_t scales_hi;  // upper 2 bits of s, 2 * j bits from the right
    uint8_t scales_lo[4]; // lower 4 bits of s
    uint8_t qs[8][16];   // each like Q4Block
};

// K-quant super-block: 256 weights, each in units of the scale of its 16 neighbours and with their minimum.
struct Q2KBlock {
    uint8_t scales[16];   // low nibble: scale, high nibble: min
    uint8_t qs[64];       // bits 2 * j and 2 * j + 1 of byte l: weight l of sub-block j of 32, four in each half
    uint16_t d;           // super-block scale (f16)
    uint16_t dmin;        // super-block min (f16)
};

// K-quant super-block: 256 weights from -4 to 3, each in units of the scale of its 16 neighbours.
struct Q3KBlock {
    uint8_t hmask[32];    // 3rd bits: bit j of byte l belongs to weight l of sub-block j of 32
    uint8_t qs[64];       // lower 2 bits, like Q2KBlock
    uint8_t scales[12];   // 16 numbers of 6 bits, minus 32: first the lower 4 bits of all, then the upper 2
    uint16_t d;           // super-block scale (f16)
};

// K-quant super-block: 256 weights.
struct Q4KBlock {
    uint16_t d;           // super-block scale (f16)
    uint16_t dmin;        // super-block min (f16)
    uint8_t scales[12];   // 8 packed 6-bit scales and 6-bit mins
    uint8_t qs[128];      // 4-bit quantized weights
};

// K-quant super-block: 256 weights.
struct Q5KBlock {
    uint16_t d;           // super-block scale (f16)
    uint16_t dmin;        // super-block min (f16)
    uint8_t scales[12];   // like Q4KBlock
    uint8_t qh[32];       // 5th bits: bit j of byte l belongs to weight l of sub-block j
    uint8_t qs[128];      // lower 4 bits, like Q4KBlock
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

// For one block of 32 inputs: how much the part of the weights that limits() does not read can add to a sum.
struct Slack {
    float fixed;
    float slope; // times the squared length of that part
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

enum class KvType {
    F16 = 0,
    Q8 = 1,  // one scale per head and token
    F32 = 2, // exact; for checking the maths of a model
};

// Keys or values of one head: `dim` values per position. A Q8 row starts with its scale, a float.
struct KvRows {
    KvType type = KvType::F16;
    int dim = 0;
    size_t stride = 0;             // bytes from one row to the next
    uint32_t base = 0;             // position of the first row
    const uint8_t* data = nullptr;
};

// What one query reads: positions [first, first + n).
struct KvQuery {
    const float* q = nullptr; // [dim]
    uint32_t first = 0;
    int n = 0;
    float* scores = nullptr;  // [n]
    float* out = nullptr;     // [dim]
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
    void (*silu_mul)(const float* gate, const float* up, float* out, int n);
    void (*quantize_q8)(const float* x, Q8Act* out, uint64_t cols);
    void (*matmul_q8)(const Tensor* w, const Q8Act* x, float* out, int row0, int row1);

    // The members below may be nullptr.

    // Attention of several queries over the same head: scores[i] = scale * dot(q, row first + i), and
    // out = sum of scores[i] * row first + i. A query gives the same bits alone and among others.
    void (*kv_score)(const KvRows* k, const KvQuery* queries, int count, float scale) = nullptr;
    void (*kv_mix)(const KvRows* v, const KvQuery* queries, int count) = nullptr;

    // Repacked weights. pack_bytes returns the size of the private copy, 0 to use the tensor as it is; pack
    // fills it. The whole copy is 64-byte aligned, but it is filled in parts and from several threads: what
    // pack writes for rows [r, ...), given as a tensor of their own with r a multiple of 32, must belong at
    // offset pack_bytes(rows [0, r)). matmul_packed multiplies rows [row0, row1) with n inputs that are x_stride
    // blocks apart; out[t * out_stride] receives row0 of input t. row0 is a multiple of 32, and so is row1
    // unless it is the last row. `packed` is nullptr if there is no copy, for want of memory.
    size_t (*pack_bytes)(const Tensor* w) = nullptr;
    void (*pack)(const Tensor* w, void* dst) = nullptr;
    void (*matmul_packed)(const Tensor* w, const void* packed, const Q8Act* x, size_t x_stride, int n,
                          float* out, size_t out_stride, int row0, int row1) = nullptr;

    void (*kv_write)(KvType type, const float* x, int dim, uint8_t* row) = nullptr;
    void (*softmax)(float* x, int n) = nullptr;
    // out = x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3))) / 2 * up; up may be nullptr.
    void (*gelu_mul)(const float* x, const float* up, float* out, int n) = nullptr;

    // Finding the largest product without reading all weights, for packed matrices with Tensor::split.
    // Works like matmul_packed, but reads only the upper 4 bits of each weight. For every multiple i of 8,
    // out[t * out_stride + i] receives a number that none of the products of rows row0 + i .. + 7 exceeds, or
    // infinity. The rest of `out` is left alone. `slack` is what slack() makes of x. After this,
    // matmul_packed takes any multiple of 8 for the first and last row of such a matrix.
    void (*slack)(const Q8Act* x, uint64_t cols, Slack* out) = nullptr;
    void (*limits)(const Tensor* w, const void* packed, const Q8Act* x, const Slack* slack, size_t x_stride,
                   int n, float* out, size_t out_stride, int row0, int row1) = nullptr;

    // Rows [row0, row1) of an F16 or BF16 matrix times n inputs that are x_stride floats apart, with the results of
    // matmul to the bit. out[t * out_stride] receives row0 of input t.
    void (*matmul_f16)(const Tensor* w, const float* x, size_t x_stride, int n, float* out, size_t out_stride,
                       int row0, int row1) = nullptr;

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

// Scale and minimum of sub-block j (0..7) of a Q4_K or Q5_K block, 6 bits each.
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
// Metal keeps copies of weights by their address. Call this before other data can appear in [data, data + size).
void metal_forget(const void* data, size_t size);

} // namespace eng
