#include "runtime/kv_cache.h"

#include "backend/backend.h"

#include <limits>

namespace eng {

bool KvCache::init(uint32_t n_layers, uint32_t max_ctx, uint32_t n_kv_heads, uint32_t head_dim) {
    if (n_layers == 0 || max_ctx == 0 || n_kv_heads == 0 || head_dim == 0) {
        return false;
    }

    const size_t max_sz = std::numeric_limits<size_t>::max();
    size_t total = static_cast<size_t>(n_layers);

    if (total > max_sz / max_ctx) {
        return false;
    }
    total *= static_cast<size_t>(max_ctx);

    if (total > max_sz / n_kv_heads) {
        return false;
    }
    total *= static_cast<size_t>(n_kv_heads);

    if (total > max_sz / head_dim) {
        return false;
    }
    total *= static_cast<size_t>(head_dim);

    k_.assign(total, 0);
    v_.assign(total, 0);

    n_layers_ = n_layers;
    max_ctx_ = max_ctx;
    n_kv_heads_ = n_kv_heads;
    head_dim_ = head_dim;
    pos_ = 0;
    return true;
}

uint16_t* KvCache::k_layer(uint32_t layer) {
    const size_t layer_stride =
        static_cast<size_t>(max_ctx_) * static_cast<size_t>(n_kv_heads_) * static_cast<size_t>(head_dim_);
    return k_.data() + static_cast<size_t>(layer) * layer_stride;
}

uint16_t* KvCache::v_layer(uint32_t layer) {
    const size_t layer_stride =
        static_cast<size_t>(max_ctx_) * static_cast<size_t>(n_kv_heads_) * static_cast<size_t>(head_dim_);
    return v_.data() + static_cast<size_t>(layer) * layer_stride;
}

const uint16_t* KvCache::k_layer(uint32_t layer) const {
    const size_t layer_stride =
        static_cast<size_t>(max_ctx_) * static_cast<size_t>(n_kv_heads_) * static_cast<size_t>(head_dim_);
    return k_.data() + static_cast<size_t>(layer) * layer_stride;
}

const uint16_t* KvCache::v_layer(uint32_t layer) const {
    const size_t layer_stride =
        static_cast<size_t>(max_ctx_) * static_cast<size_t>(n_kv_heads_) * static_cast<size_t>(head_dim_);
    return v_.data() + static_cast<size_t>(layer) * layer_stride;
}

void KvCache::store(uint32_t layer, uint32_t pos, const float* k, const float* v) {
    const size_t row_len = static_cast<size_t>(n_kv_heads_) * static_cast<size_t>(head_dim_);
    const size_t offset = static_cast<size_t>(pos) * row_len;
    uint16_t* kd = k_layer(layer) + offset;
    uint16_t* vd = v_layer(layer) + offset;
    for (size_t i = 0; i < row_len; ++i) {
        kd[i] = f32_to_f16(k[i]);
        vd[i] = f32_to_f16(v[i]);
    }
}

} // namespace eng
