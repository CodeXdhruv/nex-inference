#pragma once

#include "ops/op.h"

#include <memory>

namespace eng {

// Self-attention with optional RoPE, grouped or multi-query keys, Q/K norms, a sliding window and a gate.
struct Attention final : Mixer {
    Weight q, k, v, out; // without k and v: reads what an earlier layer stored
    Weight gate; // sigmoid(gate x input) scales each head (n_heads rows) or each value (n_heads * value_dim rows)
    bool softplus_gate = false; // instead of the sigmoid
    bool gate_in_q = false; // instead, q has twice the rows: for each head a query and then a gate for each value
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int value_dim = 0; // of v and of what a head gives to `out`

    uint32_t window = 0; // 0: a token sees all before it
    WindowKind window_kind = WindowKind::Sliding;
    int rope = -1;       // index into the model's RoPE specs, -1: no positions

    Norm q_norm, k_norm;
    Norm v_norm; // each head
    enum : uint8_t { HeadNorm, FullNorm, HeadNormAfterRope } norm_place = HeadNorm;
    bool norm_per_head = false; // each head has its own norm weights

    float scale = 1.0f;
    float value_scale = 1.0f;     // v is multiplied by it
    float score_cap = 0.0f;       // c * tanh(score / c) if not 0
    const float* sinks = nullptr; // [n_heads]: score of an extra key whose value is zero
    float temperature = 0.0f;     // q is scaled by 1 + temperature * ln(1 + floor((pos + shift) / temperature_ctx))
    uint32_t temperature_ctx = 1;
    uint32_t temperature_shift = 0;

    std::unique_ptr<LayerState> make_state(const Limits& limits) const override;
    Scratch scratch(const Limits& limits) const override;
    void forward(Pass& p, const Input& in, LayerState& state) const override;

private:
    void norm_heads(const BackendOps& ops, const Norm& norm, float* x, int heads, bool per_head) const;
    void place(Pass& p, uint32_t t, float* q, float* k, float* v) const;
    void apply_gate(const float* g, int head, float* o) const;
    void attend(Pass& p, const KvState& kv, int kv_head, const KvQuery* queries, int count) const;
};

void softmax(const BackendOps& ops, float* x, int n);

} // namespace eng
