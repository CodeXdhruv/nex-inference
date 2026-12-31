#include "ops/rope.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace eng {

std::vector<float> rope_frequencies(const RopeSpec& spec, uint32_t n_ctx) {
    const float* factors = spec.long_factors != nullptr && n_ctx > spec.original_ctx ? spec.long_factors : spec.factors;
    const float n_rot = static_cast<float>(spec.n_rot);

    // YaRN: pairs that turn fast keep their speed, slow ones are slowed by `scale`, with a ramp between.
    const auto pair_with_turns = [&](float turns) {
        constexpr float kTwoPi = 6.283185307f;
        return n_rot * std::log(static_cast<float>(spec.original_ctx) / (turns * kTwoPi)) / (2.0f * std::log(spec.base));
    };
    const float low = spec.yarn ? std::max(0.0f, std::floor(pair_with_turns(spec.beta_fast))) : 0.0f;
    const float high = spec.yarn ? std::min(n_rot - 1.0f, std::ceil(pair_with_turns(spec.beta_slow))) : 0.0f;

    const uint32_t sections = std::accumulate(spec.sections.begin(), spec.sections.end(), 0u);

    std::vector<float> freqs(spec.n_rot / 2);
    for (size_t i = 0; i < freqs.size(); ++i) {
        const float pair = static_cast<float>(i);
        float f = std::pow(spec.base, -(2.0f * pair) / n_rot);
        if (factors != nullptr) {
            f /= factors[i];
        }
        float scale = spec.scale;
        if (spec.yarn) {
            const float ramp = std::clamp((pair - low) / std::max(0.001f, high - low), 0.0f, 1.0f);
            scale = scale * ramp + (1.0f - ramp);
        }
        if (sections != 0) {
            const uint32_t turn = static_cast<uint32_t>(i) % sections;
            if (spec.section_blocks ? turn >= sections - spec.sections[3] : turn >= 3 * spec.sections[turn % 3]) {
                f = 0.0f;
            }
        }
        freqs[i] = f * scale;
    }
    return freqs;
}

void rotate(float* x, const float* cos, const float* sin, int half, bool pairs) {
    const auto turn = [&](float& a, float& b, int i) {
        const float a0 = a;
        const float b0 = b;
        a = a0 * cos[i] - b0 * sin[i];
        b = a0 * sin[i] + b0 * cos[i];
    };
    // Two loops, because the compiler vectorizes them only if the distance does not depend on i.
    if (pairs) {
        for (int i = 0; i < half; ++i) {
            turn(x[2 * i], x[2 * i + 1], i);
        }
    } else {
        for (int i = 0; i < half; ++i) {
            turn(x[i], x[i + half], i);
        }
    }
}

} // namespace eng
