#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace eng {

// Guesses how a text goes on: like last time the same words came up. The model then checks the guess in one
// pass, which costs less than one pass per token. How much less depends on the machine, the model and the
// kernels, and how often guesses are right depends on the text, so both are measured while generating.
class Drafter {
public:
    static constexpr size_t kMaxDraft = 31; // with the token before it, one batch

    // Forgets the text, but not what was learned about costs and hits. Room for `expected` tokens.
    void restart(size_t expected);

    // Appends a token to the text. `generated`: by the model, so it shows whether a guess would have been right.
    void add(uint32_t token, bool generated);

    // Up to `max` tokens that may follow the text. With `thrifty` only as many as should save time, and only after
    // a long match or while guesses are right: text that repeats itself by chance must not pay for others.
    void guess(size_t max, bool thrifty, std::vector<uint32_t>& out) const;

    // A pass over n tokens took so long and gave `gained` new tokens of text.
    void record_pass(size_t n, double seconds, size_t gained);
    // The same for a prompt. Its tokens cost a little less, because they need no logits.
    void record_prefill(size_t n, double seconds) { prefill_ = seconds / static_cast<double>(n); }

    // Cost of a pass over n tokens, in passes over one token.
    double cost(size_t n) const;

private:
    struct Rate { // how often a guess with this much trust was right
        float right = 0.0f;
        float tried = 0.0f;
    };

    static size_t rate_index(size_t trust);
    double hit_rate(size_t trust) const;
    size_t common_suffix(size_t end) const;

    // The text, and for every position the one before it that ended with the same few tokens (or 0).
    // A position is a number of tokens: the token that followed is text_[position].
    std::vector<uint32_t> text_;
    std::vector<uint32_t> previous_;
    std::vector<uint32_t> last_; // hash of a few tokens -> last position

    size_t match_ = 0; // the text at this position is expected to repeat
    size_t trust_ = 0; // how many tokens before it are the same as at the end of the text; 0: no match
    size_t rest_ = 0;  // the part of it that is left from before the last wrong guess
    size_t window_ = 0; // longest guess that is worth a try

    std::array<Rate, 8> rates_{};
    std::array<double, kMaxDraft + 2> cost_{}; // measured, 0: not yet
    double extra_ = 0.0;                       // cost of each token after the first, for the others
    double single_ = 0.0;                      // seconds of a pass over one token
    double prefill_ = 0.0;                     // seconds per token of a prompt
    double debt_ = 0.0;                        // what guessing has cost so far, less what it has saved
};

} // namespace eng
