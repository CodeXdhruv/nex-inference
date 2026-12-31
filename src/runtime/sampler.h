#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace eng {

struct SamplerParams {
    float temperature = 0.0f;    // 0: always the most likely token
    int32_t top_k = 0;           // 0: off
    float top_p = 1.0f;          // 1: off
    float min_p = 0.0f;          // 0: off
    float repeat_penalty = 1.0f; // 1: off
    uint32_t repeat_last_n = 64;
    uint64_t seed = 0;
};

// Says which tokens may come next.
class TokenFilter {
public:
    virtual bool allows(uint32_t id) const = 0;

protected:
    ~TokenFilter() = default;
};

// Picks the next token like llama.cpp's default chain: repeat penalty, top-k, top-p, min-p, temperature, draw.
class Sampler {
public:
    static constexpr uint32_t kNone = UINT32_MAX;

    explicit Sampler(const SamplerParams& p = {}) : params_(p) { restart(); }

    // Back to the start of the random stream.
    void restart();

    // The penalty looks at the end of `text`. Returns kNone if the filter allows no token or no logit is a
    // number. Uses one random number per call unless it is greedy.
    uint32_t sample(const float* logits, uint32_t n_vocab, const std::vector<uint32_t>& text = {},
                    const TokenFilter* filter = nullptr);

    bool greedy() const { return params_.temperature <= 0.0f || params_.top_k == 1; }

private:
    struct Candidate {
        float logit;
        uint32_t id;
    };

    double next_random(); // in [0, 1)
    void collect(const float* logits, uint32_t n_vocab, const TokenFilter* filter);
    void keep_top_p();

    SamplerParams params_;
    uint64_t rng_ = 0;
    std::vector<float> penalized_;
    std::vector<Candidate> candidates_;
};

} // namespace eng
