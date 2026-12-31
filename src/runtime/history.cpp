#include "runtime/history.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>

namespace eng {

FloatBuffer::FloatBuffer(size_t count) {
    constexpr size_t kAlign = 64;
    if (count > std::numeric_limits<size_t>::max() / sizeof(float) - kAlign) {
        throw std::bad_alloc();
    }
    block_.reset(std::calloc(count * sizeof(float) + kAlign, 1));
    if (!block_) {
        throw std::bad_alloc();
    }
    const uintptr_t p = reinterpret_cast<uintptr_t>(block_.get());
    data_ = reinterpret_cast<float*>(static_cast<uint8_t*>(block_.get()) + (kAlign - p % kAlign) % kAlign);
}

History::History(uint32_t before, uint32_t back, uint32_t batch, size_t width)
    : before_(before), back_(back), capacity_(std::max(back + batch, kSnapshotBack)), width_(width),
      rows_((static_cast<size_t>(before) + capacity_) * width) {}

void History::reset() {
    base_ = 0;
    std::memset(rows_.get(), 0, before_ * width_ * sizeof(float));
}

void History::prepare(uint32_t pos, uint32_t n) {
    if (pos - base_ + n <= capacity_) {
        return;
    }
    const uint32_t from = pos - std::min(pos - base_, back_);
    std::memmove(rows_.get(), row(from, -static_cast<int64_t>(before_)), bytes(from, pos));
    base_ = from;
}

void History::save(uint32_t from, uint32_t pos, uint8_t* out) const {
    std::memcpy(out, row(from, -static_cast<int64_t>(before_)), bytes(from, pos));
}

bool History::restore(uint32_t from, uint32_t pos, const uint8_t* in) {
    if (pos - from > capacity_) {
        return false;
    }
    base_ = from;
    std::memcpy(rows_.get(), in, bytes(from, pos));
    return true;
}

} // namespace eng
