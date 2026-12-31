#include "runtime/kv_state.h"

#include <algorithm>
#include <cmath>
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

void KvState::write_row(const Table& t, const float* x, uint8_t* out) const {
    switch (type_) {
    case KvType::F32:
        std::memcpy(out, x, t.row_bytes);
        break;
    case KvType::F16:
        for (uint32_t i = 0; i < t.dim; ++i) {
            const uint16_t h = f32_to_f16(x[i]);
            std::memcpy(out + 2 * i, &h, sizeof(h));
        }
        break;
    case KvType::Q8: {
        float max_abs = 0.0f;
        for (uint32_t i = 0; i < t.dim; ++i) {
            max_abs = std::max(max_abs, std::fabs(x[i]));
        }
        const float scale = max_abs / 127.0f;
        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        std::memcpy(out, &scale, sizeof(scale));
        auto* q = reinterpret_cast<int8_t*>(out + sizeof(scale));
        for (uint32_t i = 0; i < t.dim; ++i) {
            q[i] = static_cast<int8_t>(std::clamp(std::nearbyint(x[i] * inv), -127.0f, 127.0f));
        }
        break;
    }
    }
}

void KvState::read_row(const Table& t, const uint8_t* in, float* x) const {
    switch (type_) {
    case KvType::F32:
        std::memcpy(x, in, t.row_bytes);
        break;
    case KvType::F16:
        dequantize_row(TensorType::F16, in, t.dim, x);
        break;
    case KvType::Q8: {
        float scale = 0.0f;
        std::memcpy(&scale, in, sizeof(scale));
        const auto* q = reinterpret_cast<const int8_t*>(in + sizeof(scale));
        for (uint32_t i = 0; i < t.dim; ++i) {
            x[i] = scale * static_cast<float>(q[i]);
        }
        break;
    }
    }
}

void KvState::store(uint32_t pos, const float* k, const float* v) {
    for (uint32_t h = 0; h < n_heads_; ++h) {
        write_row(k_, k + static_cast<size_t>(h) * k_.dim, k_.row(at(h, pos)));
        if (v_.data) {
            write_row(v_, v + static_cast<size_t>(h) * v_.dim, v_.row(at(h, pos)));
        }
    }
}

void KvState::load(uint32_t pos, float* k, float* v) const {
    for (uint32_t h = 0; h < n_heads_; ++h) {
        read_row(k_, k_row(h, pos), k + static_cast<size_t>(h) * k_.dim);
        if (v_.data) {
            read_row(v_, v_row(h, pos), v + static_cast<size_t>(h) * v_.dim);
        }
    }
}

void KvState::score(const BackendOps& ops, uint32_t head, uint32_t first, int n, const float* q, float scale, float* out) const {
    const uint8_t* rows = k_row(head, first);
    const int dim = static_cast<int>(k_.dim);
    if (type_ == KvType::F16) {
        const auto fn = ops.dot_f16 != nullptr ? ops.dot_f16 : scalar_backend()->dot_f16;
        fn(q, reinterpret_cast<const uint16_t*>(rows), n, dim, scale, out);
        return;
    }
    for (int i = 0; i < n; ++i, rows += k_.row_bytes) {
        float sum = 0.0f;
        float s = scale;
        if (type_ == KvType::F32) {
            const auto* k = reinterpret_cast<const float*>(rows);
            for (int d = 0; d < dim; ++d) {
                sum += q[d] * k[d];
            }
        } else {
            std::memcpy(&s, rows, sizeof(s));
            s *= scale;
            const auto* k = reinterpret_cast<const int8_t*>(rows + sizeof(float));
            for (int d = 0; d < dim; ++d) {
                sum += q[d] * static_cast<float>(k[d]);
            }
        }
        out[i] = s * sum;
    }
}

void KvState::mix(const BackendOps& ops, uint32_t head, uint32_t first, int n, const float* weights, float* out) const {
    const Table& t = v_.data ? v_ : k_;
    const uint8_t* rows = t.row(at(head, first));
    const int dim = static_cast<int>(t.dim);
    if (type_ == KvType::F16) {
        const auto fn = ops.sum_f16 != nullptr ? ops.sum_f16 : scalar_backend()->sum_f16;
        fn(weights, reinterpret_cast<const uint16_t*>(rows), n, dim, out);
        return;
    }
    std::fill_n(out, dim, 0.0f);
    for (int i = 0; i < n; ++i, rows += t.row_bytes) {
        float w = weights[i];
        if (type_ == KvType::F32) {
            const auto* v = reinterpret_cast<const float*>(rows);
            for (int d = 0; d < dim; ++d) {
                out[d] += w * v[d];
            }
        } else {
            float scale = 0.0f;
            std::memcpy(&scale, rows, sizeof(scale));
            w *= scale;
            const auto* v = reinterpret_cast<const int8_t*>(rows + sizeof(float));
            for (int d = 0; d < dim; ++d) {
                out[d] += w * static_cast<float>(v[d]);
            }
        }
    }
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
