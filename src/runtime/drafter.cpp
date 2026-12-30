#include "runtime/drafter.h"

#include <algorithm>
#include <cstddef>

namespace eng {

NgramDrafter::NgramDrafter(uint32_t max_draft, uint32_t ngram)
    : max_draft_(max_draft), ngram_(ngram == 0 ? 1 : ngram) {}

void NgramDrafter::reset(uint32_t max_draft) {
    max_draft_ = max_draft;
    active_ = true;
    total_proposed_ = 0;
    total_accepted_ = 0;
}

void NgramDrafter::propose(const std::vector<uint32_t>& history,
                           std::vector<uint32_t>& out) const {
    out.clear();

    const size_t gram = static_cast<size_t>(ngram_);
    if (!enabled() || history.size() <= gram) {
        return;
    }

    const size_t tail_start = history.size() - gram;
    if (tail_start <= gram) {
        return;
    }

    for (size_t i = tail_start - gram; i > 0; --i) {
        const size_t idx = i - 1;
        bool match = true;
        for (size_t j = 0; j < gram; ++j) {
            if (history[idx + j] != history[tail_start + j]) {
                match = false;
                break;
            }
        }
        if (match) {
            const size_t copy_start = idx + gram;
            const size_t avail = tail_start - copy_start;
            const size_t count = std::min<size_t>(avail, max_draft_);
            const auto first = history.begin() + static_cast<std::ptrdiff_t>(copy_start);
            out.assign(first, first + static_cast<std::ptrdiff_t>(count));
            return;
        }
    }
}

void NgramDrafter::record_result(size_t proposed, size_t accepted) {
    total_proposed_ += proposed;
    total_accepted_ += accepted;
    if (total_proposed_ >= 16) {
        const double rate =
            static_cast<double>(total_accepted_) / static_cast<double>(total_proposed_);
        if (rate < 0.25) {
            active_ = false;
        }
    }
}

} // namespace eng
