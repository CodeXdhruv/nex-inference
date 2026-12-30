#pragma once

#include <cstdint>
#include <vector>

namespace eng {

enum class KvType {
    F16 = 0,
    Q8 = 1,
};

class KvCache {
public:
    bool init(uint32_t n_layers, uint32_t max_ctx, uint32_t n_kv_heads, uint32_t head_dim,
              KvType type = KvType::F16);
    void reset() { pos_ = 0; }

    uint16_t* k_layer(uint32_t layer);
    uint16_t* v_layer(uint32_t layer);
    const uint16_t* k_layer(uint32_t layer) const;
    const uint16_t* v_layer(uint32_t layer) const;

    void store(uint32_t layer, uint32_t pos, const float* k, const float* v);
    void load_k_row(uint32_t layer, uint32_t pos, float* out) const;
    void load_v_row(uint32_t layer, uint32_t pos, float* out) const;

    KvType kv_type() const { return type_; }
    uint32_t pos() const { return pos_; }
    void set_pos(uint32_t p) { pos_ = p; }
    uint32_t max_ctx() const { return max_ctx_; }
    uint32_t n_layers() const { return n_layers_; }
    uint32_t n_kv_heads() const { return n_kv_heads_; }
    uint32_t head_dim() const { return head_dim_; }

private:
    KvType type_ = KvType::F16;
    uint32_t n_layers_ = 0;
    uint32_t max_ctx_ = 0;
    uint32_t n_kv_heads_ = 0;
    uint32_t head_dim_ = 0;
    uint32_t pos_ = 0;
    std::vector<uint16_t> k_;
    std::vector<uint16_t> v_;
    std::vector<int8_t> k_q8_;
    std::vector<int8_t> v_q8_;
    std::vector<float> k_scale_;
    std::vector<float> v_scale_;
};

} // namespace eng
