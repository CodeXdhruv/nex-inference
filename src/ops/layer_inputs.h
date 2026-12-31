#pragma once

#include "ops/op.h"

#include <cstdint>

namespace eng {

class Loader;
struct Hparams;

// A second, small embedding of the input, with a part for every layer (Gemma 4 E2B and E4B). Each layer adds
// what it makes of its part to the residual stream in a third block, see load_layer_input.
struct LayerInputs {
    Tensor embd; // [vocabulary][layers * width]
    Weight proj; // the ordinary embedding -> layers * width
    Norm norm;   // [width]
    int layers = 0;
    float embd_scale = 1.0f;

    explicit operator bool() const { return embd.data != nullptr; }
    size_t values() const { return static_cast<size_t>(layers) * static_cast<size_t>(norm.n); } // per token
    Scratch scratch() const;

    // out: [n][values()] for a batch of tokens whose embeddings are x.
    void run(Pass& p, const uint32_t* tokens, const Input& x, float* out) const;
};

// Empty if the model has none.
LayerInputs load_layer_inputs(Loader& f, const Hparams& hp);

} // namespace eng
