#pragma once

#include <cstdint>
#include <vector>

namespace eng {

struct SamplerParams {
    float temperature = 0.0f;
    int32_t top_k = 0;
    float top_p = 1.0f;
    uint64_t seed = 0;
};

class Sampler {
public:
    explicit Sampler(const SamplerParams& p);

    // Picks the next token ID from logits[0..n_vocab). Uses caller-provided scratch buffer
    // to avoid allocations during generation.
    uint32_t sample(const float* logits, uint32_t n_vocab);

private:
    struct Candidate {
        uint32_t id;
        float logit;
        float prob;
    };

    float next_float();

    SamplerParams params_;
    uint64_t rng_state_;
    std::vector<Candidate> candidates_;
};

} // namespace eng
