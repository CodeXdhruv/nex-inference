#include "runtime/kv_state.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>

namespace eng {

KvState::KvState(uint32_t max_ctx, uint32_t n_heads, uint32_t head_dim, KvType type, uint32_t window, uint32_t batch,
                 WindowKind kind, uint32_t value_dim)
    : type_(type), n_heads_(n_heads), window_(window < max_ctx ? window : 0), kind_(kind), batch_(batch) {
    const uint64_t rows_wanted = 2 * (static_cast<uint64_t>(window_) + batch);
    capacity_ = window_ == 0 ? max_ctx : static_cast<uint32_t>(std::min<uint64_t>(max_ctx, rows_wanted));
    k_ = make_table(head_dim);
    if (value_dim != kNoValues) {
        v_ = make_table(value_dim != 0 ? value_dim : head_dim);
    }
}

KvState::Table KvState::make_table(uint32_t dim) const {
    Table t{dim, type_ == KvType::Q8 ? sizeof(float) + dim : (type_ == KvType::F16 ? 2u : 4u) * static_cast<size_t>(dim), nullptr};
    // calloc hands out untouched zero pages, so memory is only used as the sequence grows.
    const size_t rows = static_cast<size_t>(capacity_) * n_heads_;
    if (rows != 0 && t.row_bytes <= std::numeric_limits<size_t>::max() / rows) {
        t.data.reset(static_cast<uint8_t*>(std::calloc(rows, t.row_bytes)));
    }
    if (!t.data) {
        throw std::bad_alloc();
    }
    return t;
}

void KvState::store(uint32_t pos, const float* k, const float* v, const BackendOps& ops) {
    const auto write = ops.kv_write != nullptr ? ops.kv_write : scalar_backend()->kv_write;
    for (uint32_t h = 0; h < n_heads_; ++h) {
        write(type_, k + static_cast<size_t>(h) * k_.dim, static_cast<int>(k_.dim), k_.row(at(h, pos)));
        if (v_.data) {
            write(type_, v + static_cast<size_t>(h) * v_.dim, static_cast<int>(v_.dim), v_.row(at(h, pos)));
        }
    }
}

void KvState::load(uint32_t pos, float* k, float* v) const {
    const auto read = [&](const Table& t, uint32_t h, float* out) {
        const uint8_t* row = t.row(at(h, pos));
        float* x = out + static_cast<size_t>(h) * t.dim;
        if (type_ == KvType::Q8) {
            float scale = 0.0f;
            std::memcpy(&scale, row, sizeof(scale));
            for (uint32_t i = 0; i < t.dim; ++i) {
                x[i] = scale * static_cast<float>(static_cast<int8_t>(row[sizeof(scale) + i]));
            }
        } else {
            dequantize_row(type_ == KvType::F16 ? TensorType::F16 : TensorType::F32, row, t.dim, x);
        }
    };
    for (uint32_t h = 0; h < n_heads_; ++h) {
        read(k_, h, k);
        if (v_.data) {
            read(v_, h, v);
        }
    }
}

void KvState::score(const BackendOps& ops, uint32_t head, const KvQuery* queries, int count, float scale) const {
    const KvRows k = rows(k_, head);
    (ops.kv_score != nullptr ? ops.kv_score : scalar_backend()->kv_score)(&k, queries, count, scale);
}

void KvState::mix(const BackendOps& ops, uint32_t head, const KvQuery* queries, int count) const {
    const KvRows v = rows(v_.data ? v_ : k_, head);
    (ops.kv_mix != nullptr ? ops.kv_mix : scalar_backend()->kv_mix)(&v, queries, count);
}

void KvState::prepare(uint32_t pos, uint32_t n) {
    if (pos - base_ + n <= capacity_) {
        return;
    }
    const uint32_t from = std::max(base_, first_visible(pos - std::min(pos, batch_)));
    for (const Table* t : {&k_, &v_}) {
        for (uint32_t h = 0; t->data && h < n_heads_; ++h) {
            std::memmove(t->row(static_cast<size_t>(h) * capacity_), t->row(at(h, from)), (pos - from) * t->row_bytes);
        }
    }
    base_ = from;
}

bool KvState::can_truncate(uint32_t, uint32_t n) const {
    return first_visible(n) >= base_;
}

// Layout: base, then for every head the k rows [base, pos), then the same for v.
size_t KvState::snapshot_bytes(uint32_t pos) const {
    return sizeof(base_) + static_cast<size_t>(n_heads_) * (pos - base_) * (k_.row_bytes + v_.row_bytes);
}

void KvState::save(uint32_t pos, uint8_t* out) const {
    std::memcpy(out, &base_, sizeof(base_));
    out += sizeof(base_);
    for (const Table* t : {&k_, &v_}) {
        const size_t bytes = (pos - base_) * t->row_bytes;
        for (uint32_t h = 0; t->data && h < n_heads_; ++h, out += bytes) {
            std::memcpy(out, t->row(at(h, base_)), bytes);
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
    for (const Table* t : {&k_, &v_}) {
        for (uint32_t h = 0; t->data && h < n_heads_; ++h, in += (pos - base) * t->row_bytes) {
            std::memcpy(t->row(at(h, base)), in, (n - base) * t->row_bytes);
        }
    }
    return true;
}

} // namespace eng
