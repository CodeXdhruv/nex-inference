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
    // Some files of LFM2 give the width before the model adjusts it.
    const uint64_t width = f.rows_in_file("ffn_gate.weight");
    const bool sure = arch.other_mixer == OtherMixer::ShortConv && width == f.rows_in_file("ffn_up.weight");
    const uint64_t ff = sure ? width : hp.n_ff[i];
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
    m->load_shape(f, i, "swiglu_clamp_shexp");
    return m;
}

void Mlp::load_shape(Loader& f, uint32_t i, const char* limit_key) {
    if (activation == Activation::Xielu) {
        const float beta = f.layer_f32("xielu.beta", i);
        shape[0] = softplus(f.layer_f32("xielu.alpha_p", i));
        shape[1] = beta + softplus(f.layer_f32("xielu.alpha_n", i));
        shape[2] = beta;
        shape[3] = f.layer_f32("xielu.eps", i);
    } else if (gate && (activation == Activation::Silu || activation == Activation::LimitedGate)) {
        shape[0] = f.layer_f32(limit_key, i, 0.0f);
        const bool limited = shape[0] > 1e-6f;
        activation = !limited ? Activation::Silu : activation == Activation::Silu ? Activation::LimitedSilu : activation;
    }
}

void activate(const BackendOps& ops, Activation a, const float* gate, const float* up, float* out, int n,
              const float* shape) {
    switch (a) {
    case Activation::Silu:
        if (up != nullptr) {
            ops.silu_mul(gate, up, out, n);
        } else {
            apply(gate, up, out, n, [](float x) { return x / (1.0f + std::exp(-x)); });
        }
        break;
    case Activation::Gelu:
        (ops.gelu_mul != nullptr ? ops.gelu_mul : scalar_backend()->gelu_mul)(gate, up, out, n);
        break;
    case Activation::Relu:
        apply(gate, up, out, n, [](float x) { return std::max(x, 0.0f); });
        break;
    case Activation::Relu2:
        apply(gate, up, out, n, [](float x) { return x > 0.0f ? x * x : 0.0f; });
        break;
    case Activation::ClampedSwiglu: // always has a gate
        for (int i = 0; i < n; ++i) {
            const float g = std::min(gate[i], 7.0f);
            out[i] = g / (1.0f + std::exp(-1.702f * g)) * (std::clamp(up[i], -7.0f, 7.0f) + 1.0f);
        }
        break;
    case Activation::LimitedSilu: // always has a gate
        for (int i = 0; i < n; ++i) {
            out[i] = std::min(gate[i] / (1.0f + std::exp(-gate[i])), shape[0]) * std::clamp(up[i], -shape[0], shape[0]);
        }
        break;
    case Activation::LimitedGate:
        for (int i = 0; i < n; ++i) {
            const float g = std::min(gate[i], shape[0]);
            out[i] = g / (1.0f + std::exp(-g)) * std::clamp(up[i], -shape[0], shape[0]);
        }
        break;
    case Activation::Xielu:
        apply(gate, up, out, n, [&](float x) {
            return x > 0.0f ? shape[0] * x * x + shape[2] * x : (std::expm1(std::min(x, shape[3])) - x) * shape[1] + shape[2] * x;
        });
        break;
    }
}

size_t Mlp::work_size(size_t n) {
    return 2 * n * kBlock;
}

// Everything up to the rounded input of `down` happens on a few rows at a time, and only that input is
// kept for the whole batch. It has a quarter of the size of the floats.
void Mlp::hidden(const Pass& p, const Input& in, int tokens, int row0, int row1, float* work, float* f, Q8Act* q) const {
    constexpr size_t stride = kBlock;
    const size_t n = static_cast<size_t>(tokens);
    const size_t width = down.t.cols;
    const bool int8 = p.takes_int8(down);
    float* u = work;
    float* g = work + n * stride;
    for (int row = row0; row < row1; row += kBlock) {
        const int m = std::min(kBlock, row1 - row);
        p.mul(up, in, tokens, row, row + m, u, stride);
        if (gate) {
            p.mul(gate, in, tokens, row, row + m, g, stride);
        }
        for (size_t t = 0; t < n; ++t) {
            float* o = u + t * stride;
            if (gate) {
                activate(p.ops(), activation, g + t * stride, o, o, m, shape);
            } else {
                activate(p.ops(), activation, o, nullptr, o, m, shape);
            }
            if (int8) {
                p.ops().quantize_q8(o, q + (t * width + static_cast<size_t>(row)) / 32, static_cast<uint64_t>(m));
            } else {
                std::memcpy(f + t * width + row, o, static_cast<size_t>(m) * sizeof(float));
            }
        }
    }
}

Scratch Mlp::scratch(const Limits& limits) const {
    const size_t n = limits.batch;
    Scratch s;
    s.shared = scratch_bytes<float>(n * down.t.cols); // int8 needs less
    s.local = scratch_bytes<float>(work_size(n));
    return s;
}

void Mlp::forward(Pass& p, const Input& in) const {
    const size_t n = static_cast<size_t>(p.n());
    const bool int8 = p.takes_int8(down);
    float* hf = int8 ? nullptr : p.shared<float>(n * down.t.cols);
    Q8Act* hq = int8 ? p.shared<Q8Act>(n * (down.t.cols / 32)) : nullptr;
    float* work = p.local<float>(work_size(n));
    p.each(down.cols(), p.row_grain(hidden_work()), [&](int row0, int row1) {
        hidden(p, in, p.n(), row0, row1, work, hf, hq);
    });
    p.emit(down, {hf, hq, down.cols()});
}

} // namespace eng
