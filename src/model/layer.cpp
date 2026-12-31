#include "model/layer.h"

#include "model/loader.h"
#include "ops/attention.h"
#include "ops/mlp.h"

#include <cmath>

namespace eng {

namespace {

std::unique_ptr<Mixer> load_attention(Loader& f, const Arch& arch, const Hparams& hp, uint32_t i) {
    auto a = std::make_unique<Attention>();
    const uint32_t kind = hp.sliding[i] != 0 ? 1 : 0;
    const uint64_t embd = hp.n_embd;
    const uint64_t dim = hp.head_dim[kind];
    const uint64_t q_dim = hp.n_heads[i] * dim;
    const uint64_t kv_dim = hp.n_kv_heads[i] * dim;
    a->n_heads = static_cast<int>(hp.n_heads[i]);
    a->n_kv_heads = static_cast<int>(hp.n_kv_heads[i]);
    a->head_dim = static_cast<int>(dim);

    if (f.has_tensor("attn_qkv.weight")) {
        const uint64_t all = q_dim + 2 * kv_dim;
        a->q = f.weight("attn_qkv", embd, all, 0, q_dim);
        a->k = f.weight("attn_qkv", embd, all, q_dim, kv_dim);
        a->v = f.weight("attn_qkv", embd, all, q_dim + kv_dim, kv_dim);
    } else {
        a->q = f.weight("attn_q", embd, q_dim);
        a->k = f.weight("attn_k", embd, kv_dim);
        a->v = f.weight("attn_v", embd, kv_dim);
    }
    a->out = f.weight("attn_output", q_dim, embd);
    if (arch.ignores_out_bias) {
        a->out.bias = nullptr;
    }

    if (arch.qk_norm != QkNorm::None) {
        const bool full = arch.qk_norm == QkNorm::Full;
        const auto need = arch.qk_norm == QkNorm::HeadOptional ? Loader::Optional : Loader::Required;
        a->norm_per_head = !full && f.rows_in_file("attn_q_norm.weight") > 1;
        a->q_norm = f.norm("attn_q_norm", full ? q_dim : dim, need, a->norm_per_head ? hp.n_heads[i] : 1);
        a->k_norm = f.norm("attn_k_norm", full ? kv_dim : dim, a->q_norm ? Loader::Required : need,
                           a->norm_per_head ? hp.n_kv_heads[i] : 1);
        a->norm_place = full ? Attention::FullNorm
                             : arch.qk_norm == QkNorm::HeadPost ? Attention::HeadNormAfterRope : Attention::HeadNorm;
    }
    if (arch.gated) {
        const bool per_head = f.rows_in_file("attn_gate.weight") == hp.n_heads[i];
        a->gate = f.weight("attn_gate", embd, per_head ? hp.n_heads[i] : q_dim);
    }
    a->window = kind == 1 ? hp.window : 0;
    a->rope = hp.has_rope[i] != 0 ? static_cast<int>(kind) : -1;
    a->scale = hp.score_scale != 0.0f ? hp.score_scale : 1.0f / std::sqrt(static_cast<float>(dim));
    a->score_cap = hp.score_cap;
    a->temperature = hp.temperature;
    a->temperature_ctx = hp.rope[0].original_ctx;
    return a;
}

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

} // namespace

Layer load_layer(Loader& f, const Arch& arch, const Hparams& hp, uint32_t i) {
    f.enter_layer(i);
    Layer l;
    if (arch.wiring != Wiring::Post) {
        l.mix_norm = f.norm("attn_norm", hp.n_embd);
    }
    const bool shared = arch.may_share_norm && !f.has_tensor("ffn_norm.weight");
    switch (shared ? Wiring::Parallel : arch.wiring) {
    case Wiring::Pre:
        l.ffn_norm = f.norm("ffn_norm", hp.n_embd);
        break;
    case Wiring::PreAlias:
        l.ffn_norm = f.norm("post_attention_norm", hp.n_embd);
        break;
    case Wiring::Sandwich:
        l.ffn_norm = f.norm("ffn_norm", hp.n_embd);
        [[fallthrough]];
    case Wiring::Post:
        l.mix_post = f.norm("post_attention_norm", hp.n_embd);
        l.ffn_post = f.norm("post_ffw_norm", hp.n_embd);
        break;
    case Wiring::Parallel:
        l.parallel = true;
        break;
    }

    l.mixer = load_attention(f, arch, hp, i);
    if (f.has_tensor("ffn_gate_inp.weight")) {
        f.fail("mixture-of-experts layers are not supported");
    } else {
        l.ffn = load_mlp(f, arch, hp, i);
    }
    return l;
}

} // namespace eng
