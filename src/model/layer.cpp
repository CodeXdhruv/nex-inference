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
    case OtherMixer::Latent:
        return load_latent_attention(f, hp, i);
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
    if (arch.maybe_parallel && !f.flag("use_parallel_residual", true)) {
        wiring = Wiring::Pre;
    }
    if (arch.may_lack_post_norms && !f.has_tensor("post_attention_norm.weight")) {
        wiring = Wiring::Pre;
    }
    switch (wiring) {
    case Wiring::Pre:
        l.ffn_norm = f.norm("ffn_norm", hp.n_embd);
        break;
    case Wiring::PreAlias:
        l.ffn_norm = f.norm(f.has_tensor("ffn_norm.weight") ? "ffn_norm" : "post_attention_norm", hp.n_embd);
        break;
    case Wiring::Sandwich:
        l.ffn_norm = f.norm("ffn_norm", hp.n_embd);
        [[fallthrough]];
    case Wiring::Post:
        l.mix_post = f.norm("post_attention_norm", hp.n_embd);
        l.ffn_post = f.norm("post_ffw_norm", hp.n_embd);
        break;
    case Wiring::Parallel:
        if (f.has_tensor("attn_norm_2.weight")) { // then attn_norm belongs to the ffn
            l.ffn_norm = l.mix_norm;
            l.mix_norm = f.norm("attn_norm_2", hp.n_embd);
        } else {
            l.ffn_norm = f.norm("ffn_norm", hp.n_embd, arch.maybe_parallel ? Loader::Required : Loader::Optional);
        }
        l.ffn_reads_input = static_cast<bool>(l.ffn_norm);
        l.parallel = !l.ffn_reads_input;
        break;
    }

    l.state = hp.kv_layer[i];
    l.mixer = load_mixer(f, arch, hp, i);
    l.ffn = f.has_tensor("ffn_gate_inp.weight") ? load_moe(f, arch, hp, i) : load_mlp(f, arch, hp, i);
    l.keep_input = l.ffn_reads_input || arch.early_router;
    if (hp.n_embd_per_layer != 0) {
        l.extra = load_layer_input(f, hp, i);
        l.extra_post = f.norm("post_norm", hp.n_embd);
    }
    if (const float* scale = f.floats("layer_output_scale.weight", 1, Loader::Optional)) {
        l.out_scale = *scale;
    }
    return l;
}

} // namespace eng
