#pragma once

#include "runtime/state.h"

#include <cstddef>
#include <cstdint>
#include <list>
#include <vector>

namespace eng {

// States of earlier texts, for a new text that starts the same way. Holds a limited number of bytes; what was
// not used for longest goes first. Logits are not kept: whoever restores a state evaluates one more token.
class PrefixCache {
public:
    void set_limit(size_t max_bytes);
    // Whether the states can also be restored up to a shorter length (see LayerState::keeps_all).
    void set_cut(bool cut) { cut_ = cut; }

    // Remembers `state`, which holds exactly `tokens`.
    void put(const std::vector<uint32_t>& tokens, const State& state);

    // How many of the first `limit` tokens of `text` an entry could restore. Marks the entry as used.
    size_t find(const std::vector<uint32_t>& text, size_t limit);
    // Restores that many. Returns 0 and leaves `state` empty if there is nothing to restore.
    size_t restore(const std::vector<uint32_t>& text, size_t limit, State& state);

    size_t count() const { return entries_.size(); }
    size_t bytes() const { return bytes_; }

    // `key` identifies the model and everything else that the states depend on. A file that was cut short,
    // changed or made for another key is refused as a whole. Tokens in it are below n_vocab.
    bool save_file(const char* path, uint64_t key) const;
    bool load_file(const char* path, uint64_t key, uint32_t n_vocab);

private:
    struct Entry {
        std::vector<uint32_t> tokens;
        std::vector<uint8_t> state;
        size_t bytes() const { return tokens.size() * sizeof(uint32_t) + state.size(); }
    };

    size_t usable(const Entry& e, const std::vector<uint32_t>& text, size_t limit) const;

    std::list<Entry> entries_; // last used first
    size_t bytes_ = 0;
    size_t max_bytes_ = 0;
    bool cut_ = true;
};

// Number of tokens at the start that two texts have in common, at most `limit`.
size_t common_prefix(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, size_t limit);

// Continues the checksum h. Finds damage, not malice.
uint64_t checksum(uint64_t h, const void* data, size_t size);

} // namespace eng
