#pragma once

#include "runtime/kv_cache.h"

#include <cstdint>
#include <vector>

namespace eng {

// In-memory KV prefix cache. Reuses saved K/V states and last logits when a new
// prompt shares a prefix with the previous request on the same model and config.
class PrefixCache {
public:
    void save(uint64_t model_key, uint32_t n_ctx,
              const std::vector<uint32_t>& tokens,
              const KvCache& kv,
              const std::vector<float>& logits);

    // Returns the number of leading prompt tokens restored from cache (0 on miss).
    size_t match_prefix(uint64_t model_key, uint32_t n_ctx,
                        const std::vector<uint32_t>& prompt_tokens) const;

    // Restores `prefix_len` cached KV entries (and logits when prefix_len == tokens_.size()).
    bool restore(size_t prefix_len, KvCache& kv, std::vector<float>& logits) const;

    // Atomically save/load the cache to disk (writes temp file then renames).
    bool save_to_file(const char* path) const;
    bool load_from_file(const char* path, uint64_t expected_model_key, uint32_t expected_n_ctx);

    void clear();

private:
    uint64_t model_key_ = 0;
    uint32_t n_ctx_ = 0;
    uint32_t n_layers_ = 0;
    uint32_t n_kv_heads_ = 0;
    uint32_t head_dim_ = 0;
    std::vector<uint32_t> tokens_;
    std::vector<uint16_t> k_data_;
    std::vector<uint16_t> v_data_;
    std::vector<float> last_logits_;
};

} // namespace eng
