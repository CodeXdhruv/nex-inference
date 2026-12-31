// Kernels of the layers with convolutions and recurrent memory. See BackendOps.
#pragma once

#include "backend/backend.h"

namespace eng {

void avx2_conv_columns(const float* in, const float* taps, size_t in_stride, int n_taps, int n, int width, float* out,
                       size_t out_stride);
void avx2_delta_rows(const DeltaArgs* a, int row0, int row1);

} // namespace eng
