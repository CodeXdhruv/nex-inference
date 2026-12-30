#include "runtime/sampler.h"

#include <algorithm>
#include <cmath>

namespace eng {

Sampler::Sampler(const SamplerParams& p)
    : params_(p),
      rng_state_(p.seed != 0 ? p.seed : 0x9e3779b97f4a7c15ULL) {}

float Sampler::next_float() {
    uint64_t x = rng_state_;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state_ = x;
    const uint64_t r = x * 2685821657736338717ULL;
    return static_cast<float>(r >> 40) * (1.0f / 16777216.0f);
}

uint32_t Sampler::sample(const float* logits, uint32_t n_vocab) {
    if (n_vocab == 0) {
        return 0;
    }

    // Greedy path: argmax with zero allocations.
    if (params_.temperature <= 0.0f || params_.top_k == 1 || n_vocab == 1) {
        uint32_t best_id = 0;
        float best_val = logits[0];
        for (uint32_t i = 1; i < n_vocab; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = i;
            }
        }
        return best_id;
    }

    // Lazily allocate candidate buffer once.
    if (candidates_.size() < n_vocab) {
        candidates_.resize(n_vocab);
    }

    const float inv_temp = 1.0f / params_.temperature;
    for (uint32_t i = 0; i < n_vocab; ++i) {
        candidates_[i].id = i;
        candidates_[i].logit = logits[i] * inv_temp;
        candidates_[i].prob = 0.0f;
    }

    size_t count = n_vocab;
    bool sorted_desc = false;

    if (params_.top_k > 0 && static_cast<uint32_t>(params_.top_k) < n_vocab) {
        count = static_cast<size_t>(params_.top_k);
        std::partial_sort(
            candidates_.begin(),
            candidates_.begin() + static_cast<std::ptrdiff_t>(count),
            candidates_.begin() + static_cast<std::ptrdiff_t>(n_vocab),
            [](const Candidate& a, const Candidate& b) {
                return a.logit > b.logit;
            });
        sorted_desc = true;
    }

    // Softmax over candidates_[0..count).
    float max_logit = candidates_[0].logit;
    for (size_t i = 1; i < count; ++i) {
        if (candidates_[i].logit > max_logit) {
            max_logit = candidates_[i].logit;
        }
    }

    float sum = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        const float p = std::exp(candidates_[i].logit - max_logit);
        candidates_[i].prob = p;
        sum += p;
    }

    const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (size_t i = 0; i < count; ++i) {
        candidates_[i].prob *= inv_sum;
    }

    // Nucleus (top-p) filtering.
    if (params_.top_p > 0.0f && params_.top_p < 1.0f) {
        if (!sorted_desc) {
            std::sort(
                candidates_.begin(),
                candidates_.begin() + static_cast<std::ptrdiff_t>(count),
                [](const Candidate& a, const Candidate& b) {
                    return a.prob > b.prob;
                });
        }

        float cdf = 0.0f;
        size_t kept = 0;
        for (size_t i = 0; i < count; ++i) {
            cdf += candidates_[i].prob;
            kept = i + 1;
            if (cdf >= params_.top_p) {
                break;
            }
        }
        count = kept;

        const float renorm = (cdf > 0.0f) ? (1.0f / cdf) : 0.0f;
        for (size_t i = 0; i < count; ++i) {
            candidates_[i].prob *= renorm;
        }
    }

    const float r = next_float();
    float cdf = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        cdf += candidates_[i].prob;
        if (r <= cdf) {
            return candidates_[i].id;
        }
    }
    return candidates_[count - 1].id;
}

} // namespace eng
