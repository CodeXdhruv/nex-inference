#include "runtime/kv_state.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>
#include <utility>

namespace eng {

KvState::KvState(uint32_t max_ctx, uint32_t n_heads, uint32_t head_dim, KvType type, uint32_t window, uint32_t batch)
    : type_(type), n_heads_(n_heads), head_dim_(head_dim), window_(window < max_ctx ? window : 0),
      batch_(batch) {
    const uint64_t rows_wanted = 2 * (static_cast<uint64_t>(window_) + batch);
    capacity_ = window_ == 0 ? max_ctx : static_cast<uint32_t>(std::min<uint64_t>(max_ctx, rows_wanted));
    row_bytes_ = type == KvType::Q8 ? sizeof(float) + head_dim : (type == KvType::F16 ? 2u : 4u) * static_cast<size_t>(head_dim);

    // calloc hands out untouched zero pages, so memory is only used as the sequence grows.
    const size_t rows = static_cast<size_t>(capacity_) * n_heads_;
    if (rows != 0 && row_bytes_ <= std::numeric_limits<size_t>::max() / rows) {
        k_.reset(static_cast<uint8_t*>(std::calloc(rows, row_bytes_)));
        v_.reset(static_cast<uint8_t*>(std::calloc(rows, row_bytes_)));
    }
    if (!k_ || !v_) {
        throw std::bad_alloc();
    }
}

void KvState::store(uint32_t pos, const float* k, const float* v, const BackendOps& ops) {
    const auto write = ops.kv_write != nullptr ? ops.kv_write : scalar_backend()->kv_write;
    for (uint32_t h = 0; h < n_heads_; ++h) {
        write(type_, k + static_cast<size_t>(h) * head_dim_, static_cast<int>(head_dim_), k_.get() + offset(h, pos));
        write(type_, v + static_cast<size_t>(h) * head_dim_, static_cast<int>(head_dim_), v_.get() + offset(h, pos));
    }
}

void KvState::load(uint32_t pos, float* k, float* v) const {
    for (uint32_t h = 0; h < n_heads_; ++h) {
        for (const auto& [row, out] : {std::pair(k_row(h, pos), k), std::pair(v_row(h, pos), v)}) {
            float* x = out + static_cast<size_t>(h) * head_dim_;
            if (type_ == KvType::Q8) {
                float scale = 0.0f;
                std::memcpy(&scale, row, sizeof(scale));
                for (uint32_t i = 0; i < head_dim_; ++i) {
                    x[i] = scale * static_cast<float>(static_cast<int8_t>(row[sizeof(scale) + i]));
                }
            } else {
                dequantize_row(type_ == KvType::F16 ? TensorType::F16 : TensorType::F32, row, head_dim_, x);
            }
        }
    }
}

void KvState::score(const BackendOps& ops, uint32_t head, const KvQuery* queries, int count, float scale) const {
    const KvRows k = rows(k_, head);
    (ops.kv_score != nullptr ? ops.kv_score : scalar_backend()->kv_score)(&k, queries, count, scale);
}

void KvState::mix(const BackendOps& ops, uint32_t head, const KvQuery* queries, int count) const {
    const KvRows v = rows(v_, head);
    (ops.kv_mix != nullptr ? ops.kv_mix : scalar_backend()->kv_mix)(&v, queries, count);
}

void KvState::prepare(uint32_t pos, uint32_t n) {
    if (pos - base_ + n <= capacity_) {
        return;
    }
    const uint32_t from = std::max(base_, first_visible(pos - std::min(pos, batch_)));
    const size_t bytes = static_cast<size_t>(pos - from) * row_bytes_;
    for (uint32_t h = 0; h < n_heads_; ++h) {
        const size_t front = static_cast<size_t>(h) * capacity_ * row_bytes_;
        std::memmove(k_.get() + front, k_.get() + offset(h, from), bytes);
        std::memmove(v_.get() + front, v_.get() + offset(h, from), bytes);
    }
    base_ = from;
}

bool KvState::can_truncate(uint32_t, uint32_t n) const {
    return first_visible(n) >= base_;
}

// Layout: base, then for every head the k rows [base, pos), then the same for v.
size_t KvState::snapshot_bytes(uint32_t pos) const {
    return sizeof(base_) + 2 * static_cast<size_t>(n_heads_) * (pos - base_) * row_bytes_;
}

void KvState::save(uint32_t pos, uint8_t* out) const {
    const size_t bytes = static_cast<size_t>(pos - base_) * row_bytes_;
    std::memcpy(out, &base_, sizeof(base_));
    out += sizeof(base_);
    for (const Buffer* b : {&k_, &v_}) {
        for (uint32_t h = 0; h < n_heads_; ++h, out += bytes) {
            std::memcpy(out, b->get() + offset(h, base_), bytes);
        }
    }
}

bool KvState::restore(const uint8_t* in, size_t size, uint32_t pos, uint32_t n) {
    uint32_t base = 0;
    if (size < sizeof(base)) {
        return false;
    }
    std::memcpy(&base, in, sizeof(base));
    in += sizeof(base);
    if (base > pos || pos - base > capacity_ || first_visible(n) < base) {
        return false;
    }
    base_ = base;
    if (size != snapshot_bytes(pos)) {
        return false;
    }
    const size_t stride = static_cast<size_t>(pos - base) * row_bytes_;
    const size_t bytes = static_cast<size_t>(n - base) * row_bytes_;
    for (Buffer* b : {&k_, &v_}) {
        for (uint32_t h = 0; h < n_heads_; ++h, in += stride) {
            std::memcpy(b->get() + offset(h, base), in, bytes);
        }
    }
    return true;
}

} // namespace eng
