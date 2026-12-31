#include "ops/mlp.h"

#include "model/layer.h"
#include "model/loader.h"
#include "ops/pass.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace eng {

namespace {

// Rows of `gate` and `up` that are finished before the next ones begin.
constexpr int kBlock = 4 * kRowAlign;

float gelu(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608f;
    constexpr float kCoeff = 0.044715f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

template <typename F>
void apply(const float* gate, const float* up, float* out, int n, F act) {
    for (int i = 0; i < n; ++i) {
        out[i] = act(gate[i]) * (up != nullptr ? up[i] : 1.0f);
    }
}

} // namespace

std::unique_ptr<Ffn> load_mlp(Loader& f, const Arch& arch, const Hparams& hp, uint32_t i) {
    auto m = std::make_unique<Mlp>();
    const uint64_t embd = hp.n_embd;
    const uint64_t ff = hp.n_ff[i];
    m->activation = arch.activation;
    if (arch.fused_glu) {
        m->gate = f.weight("ffn_up", embd, 2 * ff, 0, ff);
        m->up = f.weight("ffn_up", embd, 2 * ff, ff, ff);
    } else {
        if (!arch.plain_mlp) {
            m->gate = f.weight("ffn_gate", embd, ff);
        }
        m->up = f.weight("ffn_up", embd, ff);
    }
    m->down = f.weight("ffn_down", ff, embd);
    return m;
}

void activate(const BackendOps& ops, Activation a, const float* gate, const float* up, float* out, int n) {
    switch (a) {
    case Activation::Silu:
        if (up != nullptr) {
            ops.silu_mul(gate, up, out, n);
        } else {
            apply(gate, up, out, n, [](float x) { return x / (1.0f + std::exp(-x)); });
        }
        break;
    case Activation::Gelu:
        apply(gate, up, out, n, gelu);
        break;
    case Activation::Relu2:
        apply(gate, up, out, n, [](float x) { return x > 0.0f ? x * x : 0.0f; });
        break;
    }
}

Scratch Mlp::scratch(const Limits& limits) const {
    const size_t n = limits.batch;
    Scratch s;
    s.shared = scratch_bytes<float>(n * down.t.cols); // int8 needs less
    s.local = 2 * scratch_bytes<float>(n * kBlock);
    return s;
}

void Mlp::forward(Pass& p, const Input& in) const {
    const int hidden = down.cols();
    const size_t n = static_cast<size_t>(p.n());
    const bool int8 = p.takes_int8(down);
    const size_t width = static_cast<size_t>(hidden);
    float* hf = int8 ? nullptr : p.shared<float>(n * width);
    Q8Act* hq = int8 ? p.shared<Q8Act>(n * (width / 32)) : nullptr;

    // Everything up to the rounded input of `down` happens on a few rows at a time, and only that input is
    // kept for the whole batch. It has a quarter of the size of the floats.
    constexpr size_t stride = kBlock;
    float* g = p.local<float>(n * stride);
    float* u = p.local<float>(n * stride);
    p.each(hidden, p.row_grain(gate ? 2 * in.cols : in.cols), [&](int begin, int end) {
        for (int row = begin; row < end; row += kBlock) {
            const int m = std::min(kBlock, end - row);
            p.mul(up, in, row, row + m, u, stride);
            if (gate) {
                p.mul(gate, in, row, row + m, g, stride);
            }
            for (size_t t = 0; t < n; ++t) {
                float* o = u + t * stride;
                if (gate) {
                    activate(p.ops(), activation, g + t * stride, o, o, m);
                } else {
                    activate(p.ops(), activation, o, nullptr, o, m);
                }
                if (int8) {
                    p.ops().quantize_q8(o, hq + (t * width + static_cast<size_t>(row)) / 32, static_cast<uint64_t>(m));
                } else {
                    std::memcpy(hf + t * width + row, o, static_cast<size_t>(m) * sizeof(float));
                }
            }
        }
    });
    p.emit(down, {hf, hq, hidden});
}

} // namespace eng
