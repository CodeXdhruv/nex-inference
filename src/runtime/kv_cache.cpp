#include "runtime/kv_cache.h"

#include "backend/backend.h"

#include <cmath>
#include <limits>

namespace eng {

namespace {

void quantize_row_q8(const float* src, int8_t* dst, float& scale, uint32_t head_dim) {
    float max_abs = 0.0f;
    for (uint32_t d = 0; d < head_dim; ++d) {
        const float a = std::fabs(src[d]);
        if (a > max_abs) {
            max_abs = a;
        }
    }
    if (max_abs == 0.0f) {
        scale = 0.0f;
        for (uint32_t d = 0; d < head_dim; ++d) {
            dst[d] = 0;
        }
        return;
    }
    scale = max_abs / 127.0f;
    const float inv_scale = 127.0f / max_abs;
    for (uint32_t d = 0; d < head_dim; ++d) {
        int q = static_cast<int>(std::lround(src[d] * inv_scale));
        if (q > 127) {
            q = 127;
        } else if (q < -127) {
            q = -127;
        }
        dst[d] = static_cast<int8_t>(q);
    }
}

void dequantize_row_q8(const int8_t* src, float scale, float* dst, uint32_t head_dim) {
    for (uint32_t d = 0; d < head_dim; ++d) {
        dst[d] = static_cast<float>(src[d]) * scale;
    }
}

} // namespace

bool KvCache::init(uint32_t n_layers, uint32_t max_ctx, uint32_t n_kv_heads, uint32_t head_dim,
                   KvType type) {
    if (n_layers == 0 || max_ctx == 0 || n_kv_heads == 0 || head_dim == 0) {
        return false;
    }

    const size_t max_sz = std::numeric_limits<size_t>::max();
    size_t total_heads = static_cast<size_t>(n_layers);

    if (total_heads > max_sz / max_ctx) {
        return false;
    }
    total_heads *= static_cast<size_t>(max_ctx);

    if (total_heads > max_sz / n_kv_heads) {
        return false;
    }
    total_heads *= static_cast<size_t>(n_kv_heads);

    if (total_heads > max_sz / head_dim) {
        return false;
    }
    const size_t total = total_heads * static_cast<size_t>(head_dim);

    if (type == KvType::Q8) {
        k_.clear();
        v_.clear();
        k_q8_.assign(total, 0);
        v_q8_.assign(total, 0);
        k_scale_.assign(total_heads, 0.0f);
        v_scale_.assign(total_heads, 0.0f);
    } else {
        k_q8_.clear();
        v_q8_.clear();
        k_scale_.clear();
        v_scale_.clear();
        k_.assign(total, 0);
        v_.assign(total, 0);
    }

    type_ = type;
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
    if (type_ == KvType::Q8) {
        const size_t head_base =
            (static_cast<size_t>(layer) * static_cast<size_t>(max_ctx_) + static_cast<size_t>(pos)) *
            static_cast<size_t>(n_kv_heads_);
        const size_t elem_base = head_base * static_cast<size_t>(head_dim_);
        for (uint32_t h = 0; h < n_kv_heads_; ++h) {
            const size_t off = static_cast<size_t>(h) * static_cast<size_t>(head_dim_);
            quantize_row_q8(k + off, k_q8_.data() + elem_base + off, k_scale_[head_base + h], head_dim_);
            quantize_row_q8(v + off, v_q8_.data() + elem_base + off, v_scale_[head_base + h], head_dim_);
        }
        return;
    }

    const size_t offset = static_cast<size_t>(pos) * row_len;
    uint16_t* kd = k_layer(layer) + offset;
    uint16_t* vd = v_layer(layer) + offset;
    for (size_t i = 0; i < row_len; ++i) {
        kd[i] = f32_to_f16(k[i]);
        vd[i] = f32_to_f16(v[i]);
    }
}

void KvCache::load_k_row(uint32_t layer, uint32_t pos, float* out) const {
    const size_t row_len = static_cast<size_t>(n_kv_heads_) * static_cast<size_t>(head_dim_);
    if (type_ == KvType::Q8) {
        const size_t head_base =
            (static_cast<size_t>(layer) * static_cast<size_t>(max_ctx_) + static_cast<size_t>(pos)) *
            static_cast<size_t>(n_kv_heads_);
        const size_t elem_base = head_base * static_cast<size_t>(head_dim_);
        for (uint32_t h = 0; h < n_kv_heads_; ++h) {
            const size_t off = static_cast<size_t>(h) * static_cast<size_t>(head_dim_);
            dequantize_row_q8(k_q8_.data() + elem_base + off, k_scale_[head_base + h], out + off, head_dim_);
        }
        return;
    }

    const uint16_t* ks = k_layer(layer) + static_cast<size_t>(pos) * row_len;
    for (size_t i = 0; i < row_len; ++i) {
        out[i] = f16_to_f32(ks[i]);
    }
}

void KvCache::load_v_row(uint32_t layer, uint32_t pos, float* out) const {
    const size_t row_len = static_cast<size_t>(n_kv_heads_) * static_cast<size_t>(head_dim_);
    if (type_ == KvType::Q8) {
        const size_t head_base =
            (static_cast<size_t>(layer) * static_cast<size_t>(max_ctx_) + static_cast<size_t>(pos)) *
            static_cast<size_t>(n_kv_heads_);
        const size_t elem_base = head_base * static_cast<size_t>(head_dim_);
        for (uint32_t h = 0; h < n_kv_heads_; ++h) {
            const size_t off = static_cast<size_t>(h) * static_cast<size_t>(head_dim_);
            dequantize_row_q8(v_q8_.data() + elem_base + off, v_scale_[head_base + h], out + off, head_dim_);
        }
        return;
    }

    const uint16_t* vs = v_layer(layer) + static_cast<size_t>(pos) * row_len;
    for (size_t i = 0; i < row_len; ++i) {
        out[i] = f16_to_f32(vs[i]);
    }
}

} // namespace eng
