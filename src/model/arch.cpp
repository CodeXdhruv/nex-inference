#include "model/arch.h"

namespace eng {

namespace {

using W = Wiring;
using R = RopeLayout;
using A = Activation;
using M = Multiplier;

constexpr M kSqrtEmbd{M::SqrtEmbd, 1.0f, M::Nothing};
constexpr M kKey{M::Key, 1.0f, M::Nothing};

// To add an ordinary transformer, add its row; spec: which norms, which RoPE pairing, which activation,
// then whatever deviates. Loading fails if a tensor of the file is left unused, so a wrong row rarely passes.
constexpr Arch kArchs[] = {
    Arch{"llama", W::Pre, R::Pairs, A::Silu},
    Arch{"mistral3", W::Pre, R::Pairs, A::Silu}.with(&Arch::yarn_keys).with(&Arch::log_temperature),
    Arch{"qwen2", W::Pre, R::Halves, A::Silu},
    Arch{"qwen3", W::Pre, R::Halves, A::Silu}.qk(QkNorm::Head),
    Arch{"gemma", W::Pre, R::Halves, A::Gelu}.with(&Arch::embed, kSqrtEmbd),
    Arch{"gemma2", W::Sandwich, R::Halves, A::Gelu}
        .with(&Arch::embed, kSqrtEmbd).window(2, 4096, WindowRope::Same).caps(50.0f, 30.0f).scale_embd_at(46),
    Arch{"gemma3", W::Sandwich, R::Halves, A::Gelu}
        .with(&Arch::embed, kSqrtEmbd).qk(QkNorm::Head).window(6, 0, WindowRope::Base10k).scale_embd_at(62),
    Arch{"phi3", W::Pre, R::Halves, A::Silu}.with(&Arch::fused_glu),
    Arch{"smollm3", W::Pre, R::Pairs, A::Silu}.no_positions(NoRope::EveryFourth),
    Arch{"olmo2", W::Post, R::Halves, A::Silu}
        .qk(QkNorm::Full).window(4, 0, WindowRope::Plain).with(&Arch::untied),
    Arch{"granite", W::Pre, R::Pairs, A::Silu}
        .with(&Arch::embed, kKey).with(&Arch::residual, kKey).with(&Arch::logits, kKey).with(&Arch::logits_divide)
        .with(&Arch::scale_from_key).no_positions(NoRope::Finetuned),
    Arch{"lfm3", W::Sandwich, R::Halves, A::Silu}
        .mixer(OtherMixer::ShortConv).qk(QkNorm::Head).with(&Arch::gated).with(&Arch::may_lack_post_norms)
        .window(1, Arch::kFromFile, WindowRope::Base10k).with(&Arch::freqs_full_only),
    Arch{"qwen35", W::PreAlias, R::HalvesSections, A::Silu}
        .mixer(OtherMixer::GatedDelta).qk(QkNorm::Head).with(&Arch::gate_in_q),

    // Checked on random weights only, against llama.cpp's logits.
    Arch{"arcee", W::Pre, R::Pairs, A::Relu2}.with(&Arch::plain_mlp),
    Arch{"chatglm", W::Pre, R::Pairs, A::Silu}.with(&Arch::fused_glu),
    Arch{"cohere2", W::Parallel, R::Pairs, A::Silu}
        .window(4, Arch::kFromFile, WindowRope::Same).no_positions(NoRope::FullLayers).with(&Arch::logits, kKey),
    Arch{"command-r", W::Parallel, R::Pairs, A::Silu}.qk(QkNorm::HeadOptional).with(&Arch::logits, kKey),
    Arch{"ernie4_5", W::Pre, R::Pairs, A::Silu}.with(&Arch::ignores_out_bias),
    Arch{"exaone", W::Pre, R::Halves, A::Silu},
    Arch{"exaone4", W::Post, R::Halves, A::Silu}
        .qk(QkNorm::Head).window(4, 4096, WindowRope::Same, 64).no_positions(NoRope::FullLayers),
    Arch{"glm4", W::Sandwich, R::Pairs, A::Silu}.with(&Arch::fused_glu),
    Arch{"hunyuan-dense", W::Pre, R::Halves, A::Silu}.qk(QkNorm::HeadPost),
    Arch{"internlm2", W::Pre, R::Pairs, A::Silu}.with(&Arch::untied),
    Arch{"lfm2", W::Pre, R::Halves, A::Silu}
        .mixer(OtherMixer::ShortConv).qk(QkNorm::Head).window(Arch::kEveryLayer, 0, WindowRope::Same)
        .last_norm_called("token_embd_norm"),
    Arch{"maincoder", W::Pre, R::Pairs, A::Silu}.qk(QkNorm::HeadPost),
    Arch{"minicpm", W::Pre, R::Pairs, A::Silu}
        .with(&Arch::embed, {M::Key, 12.0f, M::Nothing}).with(&Arch::residual, {M::Key, 1.4f, M::SqrtLayers})
        .with(&Arch::logits, {M::Key, 256.0f, M::Embd}).with(&Arch::logits_divide),
    Arch{"nemotron", W::Pre, R::Halves, A::Relu2}.with(&Arch::plain_mlp).with(&Arch::untied),
    Arch{"phi2", W::Parallel, R::Halves, A::Gelu}.with(&Arch::plain_mlp).with(&Arch::untied),
    Arch{"qwen3vl", W::Pre, R::HalvesSections, A::Silu}.qk(QkNorm::Head),
    Arch{"seed_oss", W::PreAlias, R::Halves, A::Silu},
    Arch{"spark2_5", W::Pre, R::Halves, A::Gelu}.window(1, Arch::kFromFile, WindowRope::Same).with(&Arch::gated),
    Arch{"stablelm", W::Pre, R::Halves, A::Silu}.qk(QkNorm::HeadOptional).with(&Arch::may_share_norm).with(&Arch::untied),
    Arch{"starcoder2", W::Pre, R::Halves, A::Gelu}.with(&Arch::plain_mlp),
};

} // namespace

const Arch* find_arch(const std::string& name) {
    for (const Arch& a : kArchs) {
        if (name == a.name) {
            return &a;
        }
    }
    return nullptr;
}

std::string arch_names() {
    std::string out;
    for (const Arch& a : kArchs) {
        out += (out.empty() ? "" : ", ") + std::string(a.name);
    }
    return out;
}

} // namespace eng
