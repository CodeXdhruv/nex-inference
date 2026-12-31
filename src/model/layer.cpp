#include "model/layer.h"

#include "model/loader.h"

namespace eng {

namespace {

std::unique_ptr<Mixer> load_mixer(Loader& f, const Arch& arch, const Hparams& hp, uint32_t i) {
    switch (arch.other_mixer) {
    case OtherMixer::None:
        break;
    case OtherMixer::ShortConv:
        if (hp.n_kv_heads[i] == 0) {
            return load_short_conv(f, arch, hp, i);
        }
        break;
    case OtherMixer::GatedDelta:
        if (hp.recurrent[i] != 0) {
            return load_gated_delta(f, arch, hp, i);
        }
        break;
    }
    return load_attention(f, arch, hp, i);
}

} // namespace

Layer load_layer(Loader& f, const Arch& arch, const Hparams& hp, uint32_t i) {
    f.enter_layer(i);
    Layer l;
    if (arch.wiring != Wiring::Post) {
        l.mix_norm = f.norm("attn_norm", hp.n_embd);
    }
    Wiring wiring = arch.wiring;
    if (arch.may_share_norm && !f.has_tensor("ffn_norm.weight")) {
        wiring = Wiring::Parallel;
    }
    if (arch.may_lack_post_norms && !f.has_tensor("post_attention_norm.weight")) {
        wiring = Wiring::Pre;
    }
    switch (wiring) {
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

    l.mixer = load_mixer(f, arch, hp, i);
    l.ffn = f.has_tensor("ffn_gate_inp.weight") ? load_moe(f, arch, hp, i) : load_mlp(f, arch, hp, i);
    return l;
}

} // namespace eng
