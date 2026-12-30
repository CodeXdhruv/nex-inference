#pragma once

#include <cstdint>
#include <vector>

namespace eng {

class KvCache {
public:
    bool init(uint32_t n_layers, uint32_t max_ctx, uint32_t n_kv_heads, uint32_t head_dim);
    void reset() { pos_ = 0; }

    uint16_t* k_layer(uint32_t layer);
    uint16_t* v_layer(uint32_t layer);
    const uint16_t* k_layer(uint32_t layer) const;
    const uint16_t* v_layer(uint32_t layer) const;

    void store(uint32_t layer, uint32_t pos, const float* k, const float* v);

    uint32_t pos() const { return pos_; }
    void set_pos(uint32_t p) { pos_ = p; }
    uint32_t max_ctx() const { return max_ctx_; }
    uint32_t n_layers() const { return n_layers_; }
    uint32_t n_kv_heads() const { return n_kv_heads_; }
    uint32_t head_dim() const { return head_dim_; }

private:
    uint32_t n_layers_ = 0;
    uint32_t max_ctx_ = 0;
    uint32_t n_kv_heads_ = 0;
    uint32_t head_dim_ = 0;
    uint32_t pos_ = 0;
    std::vector<uint16_t> k_;
    std::vector<uint16_t> v_;
};

} // namespace eng
