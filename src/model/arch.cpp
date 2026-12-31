#include "model/arch.h"

namespace eng {

namespace {

using W = Wiring;
using R = RopeLayout;
using A = Activation;
using M = Multiplier;

constexpr M kSqrtEmbd{M::SqrtEmbd, 0.0f};
constexpr M kKey{M::Key, 1.0f};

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
