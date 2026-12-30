#include "runtime/prefix_cache.h"

#include <algorithm>
#include <cstring>

namespace eng {

void PrefixCache::save(uint64_t model_key, uint32_t n_ctx,
                       const std::vector<uint32_t>& tokens,
                       const KvCache& kv,
                       const std::vector<float>& logits) {
    const uint32_t n_layers = kv.n_layers();
    const uint32_t n_kv_heads = kv.n_kv_heads();
    const uint32_t head_dim = kv.head_dim();

    if (tokens.empty() || tokens.size() > kv.max_ctx() ||
        n_layers == 0 || n_kv_heads == 0 || head_dim == 0) {
        clear();
        return;
    }

    model_key_ = model_key;
    n_ctx_ = n_ctx;
    n_layers_ = n_layers;
    n_kv_heads_ = n_kv_heads;
    head_dim_ = head_dim;
    tokens_ = tokens;

    const size_t row_len = static_cast<size_t>(n_kv_heads_) * static_cast<size_t>(head_dim_);
    const size_t layer_elems = tokens_.size() * row_len;
    const size_t total_elems = static_cast<size_t>(n_layers_) * layer_elems;

    k_data_.resize(total_elems);
    v_data_.resize(total_elems);

    for (uint32_t l = 0; l < n_layers_; ++l) {
        const size_t dst_offset = static_cast<size_t>(l) * layer_elems;
        std::memcpy(k_data_.data() + dst_offset, kv.k_layer(l), layer_elems * sizeof(uint16_t));
        std::memcpy(v_data_.data() + dst_offset, kv.v_layer(l), layer_elems * sizeof(uint16_t));
    }

    last_logits_ = logits;
}

size_t PrefixCache::match_prefix(uint64_t model_key, uint32_t n_ctx,
                                 const std::vector<uint32_t>& prompt_tokens) const {
    if (model_key != model_key_ || n_ctx != n_ctx_ ||
        tokens_.empty() || prompt_tokens.empty()) {
        return 0;
    }

    const size_t limit = std::min(tokens_.size(), prompt_tokens.size());
    size_t matched = 0;
    while (matched < limit && tokens_[matched] == prompt_tokens[matched]) {
        ++matched;
    }
    return matched;
}

bool PrefixCache::restore(size_t prefix_len, KvCache& kv, std::vector<float>& logits) const {
    if (prefix_len == 0 || tokens_.empty() ||
        prefix_len > tokens_.size() || prefix_len > kv.max_ctx()) {
        return false;
    }

    if (kv.n_layers() != n_layers_ ||
        kv.n_kv_heads() != n_kv_heads_ ||
        kv.head_dim() != head_dim_) {
        return false;
    }

    const size_t row_len = static_cast<size_t>(n_kv_heads_) * static_cast<size_t>(head_dim_);
    const size_t layer_elems = tokens_.size() * row_len;
    const size_t copy_elems = prefix_len * row_len;
    const size_t required = static_cast<size_t>(n_layers_) * layer_elems;

    if (k_data_.size() < required || v_data_.size() < required) {
        return false;
    }

    for (uint32_t l = 0; l < n_layers_; ++l) {
        const size_t src_offset = static_cast<size_t>(l) * layer_elems;
        std::memcpy(kv.k_layer(l), k_data_.data() + src_offset, copy_elems * sizeof(uint16_t));
        std::memcpy(kv.v_layer(l), v_data_.data() + src_offset, copy_elems * sizeof(uint16_t));
    }

    kv.set_pos(static_cast<uint32_t>(prefix_len));

    if (prefix_len == tokens_.size() && !last_logits_.empty()) {
        logits = last_logits_;
    }

    return true;
}

void PrefixCache::clear() {
    model_key_ = 0;
    n_ctx_ = 0;
    n_layers_ = 0;
    n_kv_heads_ = 0;
    head_dim_ = 0;
    tokens_.clear();
    k_data_.clear();
    v_data_.clear();
    last_logits_.clear();
}

} // namespace eng
