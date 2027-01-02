// Repacked weights for AVX2. Each group of formats lives in its own file and is found by type.
#pragma once

#include "backend/backend.h"

#include <algorithm>
#if defined(__AVX2__)
#include <immintrin.h>
#include <limits>
#endif

namespace eng {

// See BackendOps for the contract of the three functions.
struct PackedKernel {
    size_t (*bytes)(const Tensor* w); // 0: use this tensor as it is
    void (*pack)(const Tensor* w, void* dst);
    void (*matmul)(const Tensor* w, const void* packed, const Q8Act* x, size_t x_stride, int n, float* out,
                   size_t out_stride, int row0, int row1);
};

// `packed` may be nullptr, for the same result, if Tensor::split is not set.
const PackedKernel* packed_kernel_k(TensorType type);     // types with blocks of 256, nullptr for others
const PackedKernel* packed_kernel_plain(const Tensor* w); // types with blocks of 32, nullptr for floats

#if defined(__AVX2__)
// The largest of eight limits; infinity if one of them is no number.
inline float highest(__m256 v) {
    float limits[8];
    _mm256_storeu_ps(limits, v);
    const bool numbers = _mm256_movemask_ps(_mm256_cmp_ps(v, v, _CMP_UNORD_Q)) == 0;
    return numbers ? *std::max_element(limits, limits + 8) : std::numeric_limits<float>::infinity();
}
#endif

// Where the parts of 8 rows are in a matrix with Tensor::split. Up to 4 such groups have their left_out side by side,
// then their upper bits, then the lower ones. So whoever reads only the upper bits seldom has to jump, and the
// processor fetches less in vain.
struct SplitRows {
    float* left_out; // [8], for slack(): the squared length of what is missing from 32 weights, at most
    uint8_t* upper;
    uint8_t* lower;
    size_t rest; // bytes from `upper` to where the lower bits begin
    size_t skip; // bytes from there to the next upper bits

    static size_t bytes(size_t upper, size_t lower) { return 8 * sizeof(float) + upper + lower; }
    // The sizes are those of 8 rows. BackendOps::pack gets 32 rows at least, except at the end of a matrix.
    SplitRows(const Tensor* w, const void* packed, int row, size_t upper_bytes, size_t lower_bytes) {
        const size_t at = static_cast<size_t>(row) % 32 / 8;
        const size_t first = static_cast<size_t>(row) / 32 * 4;
        const size_t joined = std::min<size_t>(4, static_cast<size_t>((w->rows + 7) / 8) - first);
        const size_t header = joined * 8 * sizeof(float);
        auto* start = static_cast<uint8_t*>(const_cast<void*>(packed)) + first * bytes(upper_bytes, lower_bytes);
        left_out = reinterpret_cast<float*>(start) + at * 8;
        upper = start + header + at * upper_bytes;
        rest = (joined - at) * upper_bytes;
        lower = upper + rest + at * lower_bytes;
        skip = joined * lower_bytes + header;
    }
};

// BackendOps::slack and limits. slack() counts in units of the most that can be left out of a weight.
void packed_slack(const Q8Act* x, uint64_t cols, Slack* out);
void packed_limits(const Tensor* w, const void* packed, const Q8Act* x, const Slack* slack, size_t x_stride, int n, float* out,
                   size_t out_stride, int row0, int row1);
void packed_limits_k(const Tensor* w, const void* packed, const Q8Act* x, const Slack* slack, size_t x_stride, int n, float* out,
                     size_t out_stride, int row0, int row1); // for Q6_K

} // namespace eng
