#include "backend/avx2/packed.h"

namespace eng {

const PackedKernel* packed_kernel_plain(TensorType) {
    return nullptr;
}

} // namespace eng
