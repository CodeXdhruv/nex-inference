#include "runtime/sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace eng {

namespace {

constexpr float kLowest = -std::numeric_limits<float>::infinity();

// Order of decreasing probability; ties do not depend on the sorting algorithm.
constexpr auto kLikelier = [](const auto& a, const auto& b) {
    return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
};

} // namespace

void Sampler::restart() {
    // splitmix64, so that neighbouring seeds give unrelated streams.
    uint64_t z = params_.seed + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    rng_ = z ^ (z >> 31);
    rng_ += rng_ == 0;
}

double Sampler::next_random() { // xorshift64*
    rng_ ^= rng_ >> 12;
    rng_ ^= rng_ << 25;
    rng_ ^= rng_ >> 27;
    return static_cast<double>((rng_ * 0x2545f4914f6cdd1dULL) >> 11) * 0x1p-53;
}

// All candidates, or the top k of them with the likeliest first.
void Sampler::collect(const float* logits, uint32_t n_vocab, const TokenFilter* filter) {
    const size_t k = params_.top_k > 0 ? static_cast<size_t>(params_.top_k) : n_vocab;
    candidates_.clear();
    float floor = kLowest;
    for (uint32_t i = 0; i < n_vocab; ++i) {
        if (!(logits[i] > floor) || (filter != nullptr && !filter->allows(i))) {
            continue;
        }
        if (k >= n_vocab) {
            candidates_.push_back({logits[i], i});
            continue;
        }
        // A heap with the least likely of the best k on top.
        if (candidates_.size() == k) {
            std::pop_heap(candidates_.begin(), candidates_.end(), kLikelier);
            candidates_.pop_back();
        }
        candidates_.push_back({logits[i], i});
        std::push_heap(candidates_.begin(), candidates_.end(), kLikelier);
        if (candidates_.size() == k) {
            floor = candidates_.front().logit;
        }
    }
    if (k < n_vocab) {
        std::sort_heap(candidates_.begin(), candidates_.end(), kLikelier);
    }
}

// Keeps the likeliest candidates that together reach top_p.
void Sampler::keep_top_p() {
    float max = kLowest;
    for (const Candidate& c : candidates_) {
        max = std::max(max, c.logit);
    }
    double sum = 0.0;
    for (const Candidate& c : candidates_) {
        sum += std::exp(c.logit - max);
    }
    // All candidates below this limit together weigh less than 1 - top_p, so none of them can be needed.
    // What is left is short enough to sort.
    const double rest = (1.0 - params_.top_p) * sum / static_cast<double>(candidates_.size());
    const float limit = max + static_cast<float>(std::log(rest));
    candidates_.erase(std::remove_if(candidates_.begin(), candidates_.end(),
                                     [&](const Candidate& c) { return c.logit < limit && c.logit < max; }),
                      candidates_.end());
    std::sort(candidates_.begin(), candidates_.end(), kLikelier);
    double left = params_.top_p * sum;
    size_t n = 0;
    while (n < candidates_.size() && (n == 0 || left > 0.0)) {
        left -= std::exp(candidates_[n++].logit - max);
    }
    candidates_.resize(n);
}

uint32_t Sampler::sample(const float* logits, uint32_t n_vocab, const std::vector<uint32_t>& text,
                         const TokenFilter* filter) {
    const size_t n_recent = std::min<size_t>(params_.repeat_last_n, text.size());
    if (params_.repeat_penalty != 1.0f && n_recent != 0) {
        penalized_.assign(logits, logits + n_vocab);
        for (size_t i = text.size() - n_recent; i < text.size(); ++i) {
            const uint32_t id = text[i];
            if (id < n_vocab) { // starts from the original, so repeated tokens count once
                penalized_[id] = logits[id] > 0.0f ? logits[id] / params_.repeat_penalty : logits[id] * params_.repeat_penalty;
            }
        }
        logits = penalized_.data();
    }

    if (greedy()) {
        uint32_t best = kNone;
        float max = kLowest;
        for (uint32_t i = 0; i < n_vocab; ++i) {
            if (logits[i] > max && (filter == nullptr || filter->allows(i))) {
                max = logits[i];
                best = i;
            }
        }
        return best;
    }

    collect(logits, n_vocab, filter);
    if (candidates_.empty()) {
        return kNone;
    }
    if (params_.top_p < 1.0f) {
        keep_top_p();
    }
    float max = kLowest;
    for (const Candidate& c : candidates_) {
        max = std::max(max, c.logit);
    }
    if (params_.min_p > 0.0f) {
        const float limit = max + std::log(params_.min_p);
        candidates_.erase(std::remove_if(candidates_.begin(), candidates_.end(),
                                         [&](const Candidate& c) { return c.logit < limit && c.logit < max; }),
                          candidates_.end());
    }
    double sum = 0.0;
    for (Candidate& c : candidates_) {
        c.logit = std::exp((c.logit - max) / params_.temperature); // now a weight
        sum += c.logit;
    }
    double target = next_random() * sum;
    for (const Candidate& c : candidates_) {
        target -= c.logit;
        if (target < 0.0) {
            return c.id;
        }
    }
    return candidates_.back().id;
}

} // namespace eng
