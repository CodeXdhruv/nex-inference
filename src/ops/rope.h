#pragma once

#include <cstdint>
#include <vector>

namespace eng {

// Rotary position embedding of one kind of layer.
struct RopeSpec {
    uint32_t n_rot = 0; // rotated values per head, even; the rest of the head passes through
    bool pairs = false; // rotates (2i, 2i + 1) instead of (i, i + n_rot / 2)
    float base = 10000.0f;
    float scale = 1.0f;     // positions are multiplied by it
    float magnitude = 1.0f; // cos and sin are multiplied by it
    uint32_t original_ctx = 0;

    // Each angle is divided by a factor, [n_rot / 2]. If only one table is given it always applies;
    // otherwise `long_factors` applies to contexts longer than original_ctx.
    const float* factors = nullptr;
    const float* long_factors = nullptr;

    // Interleaved M-RoPE: pairs take turns between time, height and width, as many as each section says. All
    // three equal the position for text; pairs left over belong to a fourth coordinate, which is 0.
    std::vector<uint32_t> sections;
    bool section_blocks = false; // each section takes all its pairs in a row instead

    bool yarn = false;
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;
};

// Radians per position of each rotated pair, for a session with a context of n_ctx tokens.
std::vector<float> rope_frequencies(const RopeSpec& spec, uint32_t n_ctx);

// cos and sin of a batch: [n_tokens][n_rot / 2] each.
struct RopeAngles {
    const float* cos = nullptr;
    const float* sin = nullptr;
    int half = 0;
    bool pairs = false;
};

// Rotates one head in place.
void rotate(float* x, const float* cos, const float* sin, int half, bool pairs);

} // namespace eng
