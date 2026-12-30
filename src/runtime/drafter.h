#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace eng {

// Simple n-gram drafter: looks for the last few tokens earlier in the history
// and proposes up to `max_draft` tokens that followed that occurrence.
// Disabled automatically when acceptance drops too low.
class NgramDrafter {
public:
    explicit NgramDrafter(uint32_t max_draft = 0, uint32_t ngram = 3);

    void reset(uint32_t max_draft);
    bool enabled() const { return max_draft_ > 0 && active_; }

    // Fill `out` with up to `max_draft` proposed tokens based on `history`.
    void propose(const std::vector<uint32_t>& history, std::vector<uint32_t>& out) const;

    // Update acceptance tracking after verifying a batch of drafts.
    void record_result(size_t proposed, size_t accepted);

private:
    uint32_t max_draft_ = 0;
    uint32_t ngram_ = 3;
    bool active_ = true;
    size_t total_proposed_ = 0;
    size_t total_accepted_ = 0;
};

} // namespace eng
