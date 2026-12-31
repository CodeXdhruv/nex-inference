#include "ops/layer_inputs.h"

#include "model/layer.h"
#include "model/loader.h"
#include "ops/mlp.h"
#include "ops/pass.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace eng {

namespace {

// down x (gelu(up x) * the part of this layer)
struct LayerInput final : Ffn {
    Weight up, down;
    size_t first = 0;  // of this layer in the values of a token
    size_t stride = 0; // values per token

    Scratch scratch(const Limits& limits) const override;
    void forward(Pass& p, const Input& in) const override;
};

Scratch LayerInput::scratch(const Limits& limits) const {
    const size_t n = limits.batch;
    Scratch s;
    s.shared = scratch_bytes<float>(n * up.t.rows);
    s.local = scratch_bytes<float>(n * kRowAlign);
    return s;
}

void LayerInput::forward(Pass& p, const Input& in) const {
    const size_t n = static_cast<size_t>(p.n());
    const size_t width = up.t.rows;
    const bool int8 = p.takes_int8(down);
    float* hf = int8 ? nullptr : p.shared<float>(n * width);
    Q8Act* hq = int8 ? p.shared<Q8Act>(n * (width / 32)) : nullptr;
    float* work = p.local<float>(n * kRowAlign);
    p.each(up.rows(), p.row_grain(in.cols), [&](int begin, int end) {
        for (int row = begin; row < end; row += kRowAlign) {
            const int m = std::min(kRowAlign, end - row);
            p.mul(up, in, row, row + m, work, kRowAlign);
            for (size_t t = 0; t < n; ++t) {
                float* o = work + t * kRowAlign;
                const float* part = p.layer_inputs() + t * stride + first + row;
                activate(p.ops(), Activation::Gelu, o, nullptr, o, m);
                for (int i = 0; i < m; ++i) {
                    o[i] *= part[i];
                }
                if (int8) {
                    p.ops().quantize_q8(o, hq + (t * width + static_cast<size_t>(row)) / 32, static_cast<uint64_t>(m));
                } else {
                    std::memcpy(hf + t * width + row, o, static_cast<size_t>(m) * sizeof(float));
                }
            }
        }
    });
    p.emit(down, {hf, hq, down.cols()});
}

} // namespace

LayerInputs load_layer_inputs(Loader& f, const Hparams& hp) {
    LayerInputs l;
    if (hp.n_embd_per_layer == 0 || !f.ok()) {
        return l;
    }
    const uint64_t values = static_cast<uint64_t>(hp.n_embd_per_layer) * hp.n_layers;
    l.layers = static_cast<int>(hp.n_layers);
    l.embd = f.tensor("per_layer_token_embd.weight", values, hp.n_vocab);
    l.proj = f.weight("per_layer_model_proj", hp.n_embd, values);
    l.norm = f.norm("per_layer_proj_norm", hp.n_embd_per_layer);
    // The projection is meant to be divided by sqrt(n_embd) before the norm, which only changes its epsilon.
    l.norm.eps *= static_cast<float>(hp.n_embd);
    l.embd_scale = std::sqrt(static_cast<float>(hp.n_embd_per_layer));
    return l;
}

std::unique_ptr<Ffn> load_layer_input(Loader& f, const Hparams& hp, uint32_t i) {
    auto l = std::make_unique<LayerInput>();
    l->up = f.weight("inp_gate", hp.n_embd, hp.n_embd_per_layer);
    l->down = f.weight("proj", hp.n_embd_per_layer, hp.n_embd);
    l->first = static_cast<size_t>(i) * hp.n_embd_per_layer;
    l->stride = static_cast<size_t>(hp.n_layers) * hp.n_embd_per_layer;
    return l;
}

Scratch LayerInputs::scratch() const {
    Scratch s;
    s.local = scratch_bytes<float>(values());
    return s;
}

void LayerInputs::run(Pass& p, const uint32_t* tokens, const Input& x, float* out) const {
    const size_t width = static_cast<size_t>(norm.n);
    p.project({{&proj, out, values()}}, x);
    float* row = p.local<float>(values());
    p.each(p.n(), p.grain(4 * static_cast<int64_t>(values())), [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            dequantize_row(embd.type, embd.row(tokens[t]), embd.cols, row);
            float* o = out + static_cast<size_t>(t) * values();
            for (size_t i = 0; i < values(); i += width) {
                apply_norm(p.ops(), norm, o + i, o + i);
            }
            constexpr float kHalfPower = 0.7071067812f;
            for (size_t i = 0; i < values(); ++i) {
                o[i] = (o[i] + embd_scale * row[i]) * kHalfPower;
            }
        }
    });
}

} // namespace eng
