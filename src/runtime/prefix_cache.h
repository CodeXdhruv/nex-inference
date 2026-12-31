#pragma once

#include "runtime/state.h"

#include <cstdint>
#include <vector>

namespace eng {

// Remembers the state after one prompt. A new prompt that starts with the same tokens on the same model and
// context size continues from there instead of evaluating them again.
class PrefixCache {
public:
    // `logits` are the n_logits values after the last of `tokens`.
    void save(uint64_t model_key, uint32_t n_ctx, const std::vector<uint32_t>& tokens, const State& state,
              const float* logits, size_t n_logits);

    // Number of leading prompt tokens that are also in the cache (0 on miss).
    size_t match_prefix(uint64_t model_key, uint32_t n_ctx, const std::vector<uint32_t>& prompt_tokens) const;

    // Puts `state` after the first prefix_len cached tokens. Also sets `logits` if these are all of them;
    // for a shorter prefix the cache does not know the logits. Returns false, with an empty state, if a
    // layer cannot stop there (recurrent state only exists for the full length).
    bool restore(size_t prefix_len, State& state, std::vector<float>& logits) const;

    size_t size() const { return tokens_.size(); }

    // Atomically save/load the cache to disk (writes temp file then renames).
    bool save_to_file(const char* path) const;
    bool load_from_file(const char* path, uint64_t expected_model_key, uint32_t expected_n_ctx);

    void clear();

private:
    uint64_t model_key_ = 0;
    uint32_t n_ctx_ = 0;
    std::vector<uint32_t> tokens_;
    std::vector<uint8_t> snapshot_;
    std::vector<float> last_logits_;
};

} // namespace eng
