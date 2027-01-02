#include "model/arch.h"

namespace eng {

namespace {

using W = Wiring;
using R = RopeLayout;
using A = Activation;
using M = Multiplier;
using G = Gating;
using S = SharedExpert;

constexpr M kSqrtEmbd{M::SqrtEmbd, 1.0f, M::Nothing};
constexpr M kKey{M::Key, 1.0f, M::Nothing};

// To add an ordinary transformer, add its row; spec: which norms, which RoPE pairing, which activation,
// then whatever deviates. Loading fails if a tensor of the file is left unused, so a wrong row rarely passes.
// Every row was compared with llama.cpp's logits on random weights. README.md names the few that real models confirmed.
constexpr Arch kArchs[] = {
    Arch{"llama", W::Pre, R::Pairs, A::Silu}.experts(G::Softmax, S::None, true),
    Arch{"mistral3", W::Pre, R::Pairs, A::Silu}
        .with(&Arch::yarn_keys).with(&Arch::log_temperature).splits(SplitsLike::Tekken).experts(G::Softmax, S::None, true),
    Arch{"qwen2", W::Pre, R::Halves, A::Silu},
    Arch{"qwen3", W::Pre, R::Halves, A::Silu}.qk(QkNorm::Head),
    Arch{"gemma", W::Pre, R::Halves, A::Gelu}.with(&Arch::embed, kSqrtEmbd),
    Arch{"gemma2", W::Sandwich, R::Halves, A::Gelu}
        .with(&Arch::embed, kSqrtEmbd).window(2, 4096, WindowRope::Same).caps(50.0f, 30.0f).scale_embd_at(46),
    Arch{"gemma3", W::Sandwich, R::Halves, A::Gelu}
        .with(&Arch::embed, kSqrtEmbd).qk(QkNorm::Head).window(6, 0, WindowRope::Base10k).scale_embd_at(62)
        .with(&Arch::may_lack_keys),
    Arch{"phi3", W::Pre, R::Halves, A::Silu}.with(&Arch::fused_glu),
    Arch{"smollm3", W::Pre, R::Pairs, A::Silu}.no_positions(NoRope::EveryFourth),
    Arch{"olmo2", W::Post, R::Halves, A::Silu}
        .qk(QkNorm::Full).window(4, 0, WindowRope::Plain).with(&Arch::untied),
    Arch{"granite", W::Pre, R::Pairs, A::Silu}
        .with(&Arch::embed, kKey).with(&Arch::residual, kKey).with(&Arch::logits, kKey).with(&Arch::logits_divide)
        .with(&Arch::scale_from_key).no_positions(NoRope::Finetuned).experts(G::Softmax, S::Optional, true),
    Arch{"qwen2moe", W::Pre, R::Halves, A::Silu}.with(&Arch::untied).experts(G::Softmax, S::Gated, false),
    Arch{"qwen3moe", W::Pre, R::Halves, A::Silu}.qk(QkNorm::Head).experts(G::Softmax, S::None, true),
    Arch{"lfm3", W::Sandwich, R::Halves, A::Silu}
        .mixer(OtherMixer::ShortConv).qk(QkNorm::Head).with(&Arch::gated).with(&Arch::may_lack_post_norms)
        .window(1, Arch::kFromFile, WindowRope::Base10k).with(&Arch::freqs_full_only),
    Arch{"qwen35", W::PreAlias, R::HalvesSections, A::Silu}
        .mixer(OtherMixer::GatedDelta).qk(QkNorm::Head).with(&Arch::gate_in_q),

    Arch{"afmoe", W::Sandwich, R::Halves, A::Silu}
        .with(&Arch::embed, kSqrtEmbd).qk(QkNorm::Head).window(4, Arch::kFromFile, WindowRope::Same)
        .no_positions(NoRope::EveryFourth).with(&Arch::gated).experts(G::Sigmoid, S::Added, false),
    Arch{"apertus", W::Pre, R::Halves, A::Xielu}.qk(QkNorm::Head).with(&Arch::plain_mlp).with(&Arch::untied),
    Arch{"arcee", W::Pre, R::Pairs, A::Relu2}.with(&Arch::plain_mlp),
    Arch{"bailingmoe", W::Pre, R::Pairs, A::Silu}.experts(G::Softmax, S::Added, false),
    Arch{"bailingmoe2", W::Pre, R::Halves, A::Silu}
        .qk(QkNorm::Head).with(&Arch::untied).experts(G::FromFile, S::Added, false),
    Arch{"chatglm", W::Pre, R::Pairs, A::Silu}.with(&Arch::fused_glu),
    Arch{"codeshell", W::Pre, R::Halves, A::Gelu}.with(&Arch::layer_norm).with(&Arch::plain_mlp).with(&Arch::untied),
    Arch{"cohere2", W::Parallel, R::Pairs, A::Silu}.with(&Arch::layer_norm)
        .window(4, Arch::kFromFile, WindowRope::Same).no_positions(NoRope::FullLayers).with(&Arch::logits, kKey),
    Arch{"cohere2moe", W::Parallel, R::Pairs, A::Silu}.with(&Arch::layer_norm).with(&Arch::maybe_rms)
        .window(4, Arch::kFromFile, WindowRope::Same).with(&Arch::window_full_first)
        .no_positions(NoRope::FullLayersButLeading).with(&Arch::logits, kKey).experts(G::Sigmoid, S::Averaged, false),
    Arch{"command-r", W::Parallel, R::Pairs, A::Silu}.with(&Arch::layer_norm).qk(QkNorm::HeadOptional).with(&Arch::logits, kKey),
    Arch{"deepseek", W::Pre, R::Pairs, A::Silu}.experts(G::Softmax, S::Added, false),
    Arch{"deepseek2", W::Pre, R::Pairs, A::Silu} // V2, V3 and GLM 4.7 Flash
        .mixer(OtherMixer::Latent).with(&Arch::yarn_scores).with(&Arch::yarn_only_scores)
        .experts(G::Softmax, S::Added, false).with(&Arch::sigmoid_vocab, 154880),
    Arch{"dots1", W::Pre, R::Halves, A::Silu}
        .qk(QkNorm::Head).with(&Arch::untied).experts(G::FromFile, S::Added, false),
    Arch{"ernie4_5", W::Pre, R::Pairs, A::Silu}.with(&Arch::ignores_out_bias),
    Arch{"ernie4_5-moe", W::Pre, R::Pairs, A::Silu}
        .with(&Arch::ignores_out_bias).experts(G::Softmax, S::Added, true),
    Arch{"exaone", W::Pre, R::Halves, A::Silu},
    Arch{"exaone4", W::Post, R::Halves, A::Silu}
        .qk(QkNorm::Head).window(4, 4096, WindowRope::Same, 64).no_positions(NoRope::FullLayers),
    Arch{"exaone-moe", W::Pre, R::Halves, A::Silu}
        .qk(QkNorm::Head).window(4, Arch::kFromFile, WindowRope::Same).no_positions(NoRope::FullLayers)
        .with(&Arch::untied).experts(G::FromFile, S::Added, false),
    Arch{"falcon", W::Parallel, R::Halves, A::Gelu}.with(&Arch::layer_norm).with(&Arch::plain_mlp),
    Arch{"flint", W::Pre, R::Halves, A::Silu}
        .qk(QkNorm::Head).window(1, Arch::kFromFile, WindowRope::Same).no_positions(NoRope::Pattern).with(&Arch::sinks)
        .experts(G::FromFile, S::Added, false),
    Arch{"gemma4", W::Sandwich, R::Halves, A::Gelu}
        .with(&Arch::embed, kSqrtEmbd).qk(QkNorm::Head).window(1, Arch::kFromFile, WindowRope::Base10k).caps(0.0f, 30.0f)
        .with(&Arch::unscaled).with(&Arch::norm_values).with(&Arch::keys_as_values).with(&Arch::shares_kv)
        .with(&Arch::freqs_full_only).experts(G::Softmax, S::Beside, true).splits(SplitsLike::Gemma4),
    Arch{"glm4", W::Sandwich, R::PairsOrBlocks, A::Silu}.with(&Arch::fused_glu),
    Arch{"glm4moe", W::PreAlias, R::HalvesBlocks, A::Silu}.qk(QkNorm::HeadOptional).experts(G::Sigmoid, S::Added, false),
    Arch{"gpt2", W::Pre, R::Halves, A::Gelu}.with(&Arch::layer_norm)
        .with(&Arch::plain_mlp).with(&Arch::learned_positions).no_positions(NoRope::Always),
    Arch{"gptneox", W::Parallel, R::Halves, A::Gelu}.with(&Arch::layer_norm)
        .with(&Arch::plain_mlp).with(&Arch::maybe_parallel).with(&Arch::untied),
    Arch{"gpt-oss", W::PreAlias, R::Halves, A::ClampedSwiglu}
        .window(2, Arch::kFromFile, WindowRope::Same).with(&Arch::sinks).with(&Arch::untied).with(&Arch::yarn_unsaid).splits(SplitsLike::Gpt4o)
        .experts(G::Softmax, S::None, true),
    Arch{"granite_swa", W::Pre, R::Pairs, A::Silu}
        .with(&Arch::embed, kKey).with(&Arch::residual, kKey).with(&Arch::logits, kKey).with(&Arch::logits_divide)
        .with(&Arch::scale_from_key).window(1, Arch::kFromFile, WindowRope::Same).no_positions(NoRope::Pattern)
        .with(&Arch::sinks).experts(G::Softmax, S::Optional, true),
    Arch{"granitemoe", W::Pre, R::Pairs, A::Silu}
        .with(&Arch::embed, kKey).with(&Arch::residual, kKey).with(&Arch::logits, kKey).with(&Arch::logits_divide)
        .with(&Arch::scale_from_key).experts(G::Softmax, S::Optional, true),
    Arch{"hunyuan-dense", W::Pre, R::Halves, A::Silu}.qk(QkNorm::HeadPost),
    Arch{"hunyuan-moe", W::Pre, R::Halves, A::Silu}.qk(QkNorm::HeadPost).experts(G::Softmax, S::Added, true),
    Arch{"hy_v3", W::Pre, R::Halves, A::Silu}.qk(QkNorm::Head).experts(G::Sigmoid, S::Added, false),
    Arch{"internlm2", W::Pre, R::Pairs, A::Silu}.with(&Arch::untied),
    Arch{"jais2", W::Pre, R::Halves, A::Relu2}.with(&Arch::layer_norm).with(&Arch::plain_mlp),
    Arch{"kolibri1", W::Sandwich, R::Halves, A::Silu}
        .qk(QkNorm::Head).window(1, Arch::kFromFile, WindowRope::Same).no_positions(NoRope::FullLayers)
        .with(&Arch::untied).experts(G::FromFile, S::Added, false).with(&Arch::favour_logits),
    Arch{"laguna", W::Pre, R::Halves, A::Silu}
        .qk(QkNorm::Head).window(4, 0, WindowRope::Plain).with(&Arch::window_full_first).with(&Arch::yarn_keys)
        .with(&Arch::gated).with(&Arch::softplus_gate).experts(G::Sigmoid, S::Added, false),
    Arch{"llama4", W::Pre, R::Pairs, A::Silu}
        .qk(QkNorm::UnitPost).with(&Arch::no_qk_norm_experts, 128).window(4, 8192, WindowRope::Same)
        .with(&Arch::window_chunks).no_positions(NoRope::FullLayers).with(&Arch::full_temperature)
        .experts(G::Sigmoid, S::Added, false).with(&Arch::weigh_input),
    Arch{"lfm2", W::Pre, R::Halves, A::Silu}
        .mixer(OtherMixer::ShortConv).qk(QkNorm::Head).window(Arch::kEveryLayer, 0, WindowRope::Same),
    Arch{"lfm2moe", W::Pre, R::Halves, A::Silu}
        .mixer(OtherMixer::ShortConv).qk(QkNorm::Head)
        .experts(G::FromFile, S::None, true),
    Arch{"maincoder", W::Pre, R::Pairs, A::Silu}.qk(QkNorm::HeadPost),
    Arch{"maple", W::Pre, R::Halves, A::LimitedGate}
        .qk(QkNorm::Head).window(1, Arch::kFromFile, WindowRope::Same).no_positions(NoRope::FullLayers)
        .with(&Arch::untied).experts(G::Softmax, S::None, true),
    Arch{"mellum", W::Pre, R::Halves, A::Silu}
        .qk(QkNorm::Head).window(4, 0, WindowRope::Plain).experts(G::Softmax, S::None, true),
    Arch{"mimo2", W::Pre, R::Halves, A::Silu}
        .window(1, Arch::kFromFile, WindowRope::Base10k).with(&Arch::untied).experts(G::Sigmoid, S::None, true),
    Arch{"minicpm", W::Pre, R::Pairs, A::Silu}
        .with(&Arch::embed, {M::Key, 12.0f, M::Nothing}).with(&Arch::residual, {M::Key, 1.4f, M::SqrtLayers})
        .with(&Arch::logits, {M::Key, 256.0f, M::Embd}).with(&Arch::logits_divide),
    Arch{"minicpm3", W::Pre, R::Halves, A::Silu}
        .mixer(OtherMixer::Latent).with(&Arch::embed, {M::Key, 12.0f, M::Nothing})
        .with(&Arch::residual, {M::Key, 1.4f, M::SqrtLayers}).with(&Arch::logits, {M::Key, 256.0f, M::Embd}),
    Arch{"minimax-m2", W::Pre, R::Halves, A::Silu}
        .qk(QkNorm::Full).with(&Arch::untied).experts(G::FromFile, S::None, true),
    Arch{"mistral4", W::Pre, R::Pairs, A::Silu}
        .mixer(OtherMixer::Latent).with(&Arch::yarn_scores).experts(G::Softmax, S::Added, false),
    Arch{"nemotron", W::Pre, R::Halves, A::Relu2}.with(&Arch::layer_norm).with(&Arch::plain_mlp).with(&Arch::untied),
    Arch{"olmoe", W::Pre, R::Halves, A::Silu}.qk(QkNorm::Full).with(&Arch::untied).experts(G::Softmax, S::None, false),
    Arch{"orion", W::Pre, R::Halves, A::Silu}.with(&Arch::layer_norm).with(&Arch::untied),
    Arch{"pangu-embedded", W::Pre, R::Halves, A::Silu},
    Arch{"phi2", W::Parallel, R::Halves, A::Gelu}.with(&Arch::layer_norm).with(&Arch::plain_mlp).with(&Arch::untied),
    Arch{"phimoe", W::Pre, R::Halves, A::Silu}.with(&Arch::untied).experts(G::Softmax, S::None, true),
    Arch{"qwen2vl", W::Pre, R::HalvesBlocks, A::Silu},
    Arch{"qwen3vl", W::Pre, R::HalvesSections, A::Silu}.qk(QkNorm::Head),
    Arch{"qwen3vlmoe", W::Pre, R::HalvesSections, A::Silu}.qk(QkNorm::Head).experts(G::Softmax, S::None, true),
    Arch{"qwen35moe", W::PreAlias, R::HalvesSections, A::Silu}
        .mixer(OtherMixer::GatedDelta).qk(QkNorm::Head).with(&Arch::gate_in_q).experts(G::Softmax, S::Gated, true),
    Arch{"seed_oss", W::PreAlias, R::Halves, A::Silu},
    Arch{"smallthinker", W::Pre, R::Halves, A::Relu}
        .window(4, 0, WindowRope::Same).with(&Arch::window_full_first).no_positions(NoRope::FullLayers)
        .experts(G::FromFile, S::None, true).with(&Arch::early_router),
    Arch{"spark2_5", W::Pre, R::Halves, A::Gelu}.window(1, Arch::kFromFile, WindowRope::Same).with(&Arch::gated),
    Arch{"stablelm", W::Pre, R::Halves, A::Silu}.with(&Arch::layer_norm).qk(QkNorm::HeadOptional).with(&Arch::may_share_norm).with(&Arch::untied),
    Arch{"starcoder", W::Pre, R::Halves, A::Gelu}.with(&Arch::layer_norm)
        .with(&Arch::plain_mlp).with(&Arch::learned_positions).no_positions(NoRope::Always),
    Arch{"starcoder2", W::Pre, R::Halves, A::Gelu}.with(&Arch::layer_norm).with(&Arch::plain_mlp),
    Arch{"step35", W::Pre, R::Halves, A::Silu}
        .qk(QkNorm::HeadOptional).window(1, Arch::kFromFile, WindowRope::Base10k).with(&Arch::full_turns_half)
        .with(&Arch::freqs_full_only).with(&Arch::gated).with(&Arch::untied).experts(G::Sigmoid, S::Added, false),
    Arch{"xverse", W::Pre, R::Pairs, A::Silu}.with(&Arch::untied),
};

// What Ollama's converter calls architectures that have another name everywhere else.
constexpr char kOllamaNames[][2][12] = {{"gptoss", "gpt-oss"}, {"olmo3", "olmo2"}, {"qwen25vl", "qwen2vl"}, {"glm4moelite", "deepseek2"}};

} // namespace

const Arch* find_arch(const std::string& name) {
    std::string_view usual = name;
    for (const auto& [ollama, other] : kOllamaNames) {
        usual = name == ollama ? other : usual;
    }
    for (const Arch& a : kArchs) {
        if (usual == a.name) {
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
