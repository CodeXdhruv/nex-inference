#pragma once

#include "model/arch.h"
#include "ops/op.h"

namespace eng {

// down x (act(gate x) * (up x)), or down x act(up x) without a gate.
struct Mlp final : Ffn {
    Weight gate, up, down;
    Activation activation = Activation::Silu;

    Scratch scratch(const Limits& limits) const override;
    void forward(Pass& p, const Input& in) const override;
};

// out[i] = act(gate[i]) * up[i]; without `up`, act(gate[i]).
void activate(const BackendOps& ops, Activation a, const float* gate, const float* up, float* out, int n);

} // namespace eng
