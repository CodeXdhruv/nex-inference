// Repacked weights for AVX2. Each group of formats lives in its own file and is found by type.
#pragma once

#include "backend/backend.h"

namespace eng {

// See BackendOps for the contract of the three functions.
struct PackedKernel {
    size_t (*bytes)(const Tensor* w); // 0: use this tensor as it is
    void (*pack)(const Tensor* w, void* dst);
    void (*matmul)(const Tensor* w, const void* packed, const Q8Act* x, size_t x_stride, int n, float* out,
                   size_t out_stride, int row0, int row1);
};

// nullptr for the types a file does not handle.
const PackedKernel* packed_kernel_k(TensorType type);     // Q4_K, Q5_K, Q6_K; `packed` may be nullptr, for the same result
const PackedKernel* packed_kernel_plain(const Tensor* w); // Q4_0, Q5_0, Q8_0

// BackendOps::slack and limits.
void packed_slack(const Q8Act* x, uint64_t cols, Slack* out);
void packed_limits(const Tensor* w, const void* packed, const Q8Act* x, const Slack* slack, size_t x_stride, int n, float* out,
                   size_t out_stride, int row0, int row1);

} // namespace eng
