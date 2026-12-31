#pragma once

#include "model/arch.h"
#include "ops/op.h"

namespace eng {

class Loader;

// down x (act(gate x) * (up x)), or down x act(up x) without a gate.
struct Mlp final : Ffn {
    Weight gate, up, down;
    Activation activation = Activation::Silu;
    float shape[4] = {}; // of the activation, if it has parameters

    Scratch scratch(const Limits& limits) const override;
    void forward(Pass& p, const Input& in) const override;

    // Rows [row0, row1), row0 a multiple of kRowAlign, of what `down` reads, for an input of n tokens:
    // [n][down.cols()], in q rounded to int8 if down takes that and in f otherwise. `work` has work_size(n) floats.
    void hidden(const Pass& p, const Input& in, int n, int row0, int row1, float* work, float* f, Q8Act* q) const;
    static size_t work_size(size_t n);
    // Reads the parameters of the activation in layer i. Its limit, if there is one, is called limit_key.
    void load_shape(Loader& f, uint32_t i, const char* limit_key);
    // Multiply-adds per row of hidden() and token.
    int hidden_work() const { return (gate ? 2 : 1) * up.cols(); }
};

// out[i] = act(gate[i]) * up[i]; without `up`, act(gate[i]).
void activate(const BackendOps& ops, Activation a, const float* gate, const float* up, float* out, int n,
              const float* shape = nullptr);

} // namespace eng
