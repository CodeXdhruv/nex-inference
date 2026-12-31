#include "model/layer.h"

#include "model/loader.h"
#include "ops/attention.h"
#include "ops/mlp.h"

#include <cmath>
#include <string>

namespace eng {

namespace {

std::unique_ptr<Mixer> load_attention(Loader& f, const Arch& arch, const Hparams& hp, uint32_t i, const std::string& p) {
    auto a = std::make_unique<Attention>();
    const uint32_t kind = hp.sliding[i] != 0 ? 1 : 0;
    const uint64_t embd = hp.n_embd;
    const uint64_t dim = hp.head_dim[kind];
    const uint64_t q_dim = hp.n_heads[i] * dim;
    const uint64_t kv_dim = hp.n_kv_heads[i] * dim;
    a->n_heads = static_cast<int>(hp.n_heads[i]);
    a->n_kv_heads = static_cast<int>(hp.n_kv_heads[i]);
    a->head_dim = static_cast<int>(dim);

    if (f.has_tensor(p + "attn_qkv.weight")) {
        const uint64_t all = q_dim + 2 * kv_dim;
        a->q = f.weight(p + "attn_qkv", embd, all, 0, q_dim);
        a->k = f.weight(p + "attn_qkv", embd, all, q_dim, kv_dim);
        a->v = f.weight(p + "attn_qkv", embd, all, q_dim + kv_dim, kv_dim);
    } else {
        a->q = f.weight(p + "attn_q", embd, q_dim);
        a->k = f.weight(p + "attn_k", embd, kv_dim);
        a->v = f.weight(p + "attn_v", embd, kv_dim);
    }
    a->out = f.weight(p + "attn_output", q_dim, embd);
    if (arch.ignores_out_bias) {
        a->out.bias = nullptr;
    }

    if (arch.qk_norm != QkNorm::None) {
        const bool full = arch.qk_norm == QkNorm::Full;
        const auto need = arch.qk_norm == QkNorm::HeadOptional ? Loader::Optional : Loader::Required;
        a->q_norm = f.norm(p + "attn_q_norm", full ? q_dim : dim, need);
        a->k_norm = f.norm(p + "attn_k_norm", full ? kv_dim : dim, a->q_norm ? Loader::Required : need);
        a->norm_place = full ? Attention::FullNorm
                             : arch.qk_norm == QkNorm::HeadPost ? Attention::HeadNormAfterRope : Attention::HeadNorm;
    }
    a->window = kind == 1 ? hp.window : 0;
    a->rope = hp.has_rope[i] != 0 ? static_cast<int>(kind) : -1;
    a->scale = hp.score_scale != 0.0f ? hp.score_scale : 1.0f / std::sqrt(static_cast<float>(dim));
    a->score_cap = hp.score_cap;
    a->temperature = hp.temperature;
    a->temperature_ctx = hp.rope[0].original_ctx;
    return a;
}

std::unique_ptr<Ffn> load_mlp(Loader& f, const Arch& arch, const Hparams& hp, uint32_t i, const std::string& p) {
    auto m = std::make_unique<Mlp>();
    const uint64_t embd = hp.n_embd;
    const uint64_t ff = hp.n_ff[i];
    m->activation = arch.activation;
    if (arch.fused_glu) {
        m->gate = f.weight(p + "ffn_up", embd, 2 * ff, 0, ff);
        m->up = f.weight(p + "ffn_up", embd, 2 * ff, ff, ff);
    } else {
        if (!arch.plain_mlp) {
            m->gate = f.weight(p + "ffn_gate", embd, ff);
        }
        m->up = f.weight(p + "ffn_up", embd, ff);
    }
    m->down = f.weight(p + "ffn_down", ff, embd);
    return m;
}

} // namespace

Layer load_layer(Loader& f, const Arch& arch, const Hparams& hp, uint32_t i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    Layer l;
    if (arch.wiring != Wiring::Post) {
        l.mix_norm = f.norm(p + "attn_norm", hp.n_embd);
    }
    switch (arch.wiring) {
    case Wiring::Pre:
        l.ffn_norm = f.norm(p + "ffn_norm", hp.n_embd);
        break;
    case Wiring::PreAlias:
        l.ffn_norm = f.norm(p + "post_attention_norm", hp.n_embd);
        break;
    case Wiring::Sandwich:
        l.ffn_norm = f.norm(p + "ffn_norm", hp.n_embd);
        [[fallthrough]];
    case Wiring::Post:
        l.mix_post = f.norm(p + "post_attention_norm", hp.n_embd);
        l.ffn_post = f.norm(p + "post_ffw_norm", hp.n_embd);
        break;
    case Wiring::Parallel:
        l.parallel = true;
        break;
    }

    l.mixer = load_attention(f, arch, hp, i, p);
    if (f.has_tensor(p + "ffn_gate_inp.weight")) {
        f.fail("mixture-of-experts layers are not supported");
    } else {
        l.ffn = load_mlp(f, arch, hp, i, p);
    }
    return l;
}

} // namespace eng
