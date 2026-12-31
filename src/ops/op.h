// The building blocks of a layer. A model is a list of layers, each with a token mixer and a feed-forward
// block; every kind of either lives in its own file and is reached only through the interfaces below.
#pragma once

#include "backend/backend.h"
#include "runtime/kv_state.h"
#include "runtime/state.h"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace eng {

class Pass;

// A matrix as the matmul step sees it: rows of the mapped file, plus an optional private copy in a
// layout the backend likes better.
struct Weight {
    Tensor t;
    const float* bias = nullptr;  // [rows]
    const void* packed = nullptr; // see BackendOps::pack

    explicit operator bool() const { return t.data != nullptr; }
    int rows() const { return static_cast<int>(t.rows); }
    int cols() const { return static_cast<int>(t.cols); }
};

// RMSNorm, or LayerNorm if `center` is set. Without a weight there is nothing to do.
struct Norm {
    const float* w = nullptr;
    const float* b = nullptr;
    float eps = 0.0f;
    int n = 0;
    bool center = false;

    explicit operator bool() const { return w != nullptr; }
};

void apply_norm(const BackendOps& ops, const Norm& norm, const float* in, float* out);

float softplus(float x); // ln(1 + e^x)

// Input of a matmul: one row of `cols` values per token, as floats and rounded to int8. Either may be
// missing if no weight needs it.
struct Input {
    const float* f = nullptr;
    const Q8Act* q = nullptr;
    int cols = 0;
};

// Memory a block needs while it runs, in bytes, for a batch of n tokens.
struct Scratch {
    size_t shared = 0; // one buffer that all threads see
    size_t local = 0;  // one buffer per thread
};

// Largest batch and context a session will use.
struct Limits {
    uint32_t batch = 1;
    uint32_t ctx = 0;
    KvType kv = KvType::F16;
    const BackendOps* ops = nullptr;
};

// Combines tokens: attention, convolution, recurrence.
class Mixer {
public:
    virtual ~Mixer() = default;
    virtual std::unique_ptr<LayerState> make_state(const Limits& limits) const = 0;
    virtual Scratch scratch(const Limits& limits) const = 0;

    // Runs on every thread at once. `in` holds the normalised input of p.n() tokens. The result is
    // handed to p.emit(), which adds it to the residual stream.
    virtual void forward(Pass& p, const Input& in, LayerState& state) const = 0;
};

// Works on each token alone.
class Ffn {
public:
    virtual ~Ffn() = default;
    virtual Scratch scratch(const Limits& limits) const = 0;
    virtual void forward(Pass& p, const Input& in) const = 0;
};

// One layer. Its norms say how the blocks are wired; an absent norm is skipped.
struct Layer {
    Norm mix_norm;
    Norm mix_post;
    Norm ffn_norm;
    Norm ffn_post;
    bool parallel = false; // the ffn reads the input of the mixer
    bool ffn_reads_input = false; // the ffn reads the residual stream as it was before the mixer, through ffn_norm
    uint32_t state = 0;    // the layer whose LayerState the mixer uses, usually this one
    std::unique_ptr<Mixer> mixer;
    std::unique_ptr<Ffn> ffn;

    // Optional third block. It reads the residual stream itself, without a norm.
    std::unique_ptr<Ffn> extra;
    Norm extra_post;
    float out_scale = 1.0f; // the residual stream is multiplied by it at the end

    bool keep_input = false; // some block needs Pass::layer_input()
};

} // namespace eng
