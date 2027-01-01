#include "model/hparams.h"

#include "model/loader.h"

#include <cmath>

namespace eng {

namespace {

// Far above any real model; they keep products of sizes from overflowing before tensors are compared with them.
constexpr uint32_t kMaxHeads = 1u << 16; // k and v heads divide these
constexpr uint32_t kMaxHeadDim = 1u << 16;

constexpr char kRmsEpsilon[] = "attention.layer_norm_rms_epsilon";

bool lacks_keys(const Loader& f, const Arch& arch) {
    return arch.may_lack_keys && (!f.has_key(kRmsEpsilon) || f.has_key("rope.global.freq_base"));
}

float multiplier(Loader& f, const Multiplier& m, const char* key, const Hparams& hp) {
    switch (m.kind) {
    case Multiplier::One: break;
    case Multiplier::SqrtEmbd: return std::sqrt(static_cast<float>(hp.n_embd));
    case Multiplier::Key: {
        const float per = m.per == Multiplier::SqrtLayers ? std::sqrt(static_cast<float>(hp.n_layers))
                          : m.per == Multiplier::Embd     ? static_cast<float>(hp.n_embd)
                                                          : 1.0f;
        const float v = f.f32(key, m.fallback / per);
        return v != 0.0f ? v : 1.0f;
    }
    }
    return 1.0f;
}

void read_window(Loader& f, const Arch& arch, Hparams& hp) {
    hp.sliding.assign(hp.n_layers, 0);
    if (arch.window_period == 0 || (arch.window_only_layers != 0 && arch.window_only_layers != hp.n_layers)) {
        return;
    }
    const char* size = "attention.sliding_window";
    // The pattern is a number (the period) or says for each layer whether it slides.
    const char* key = "attention.sliding_window_pattern";
    hp.window = arch.window_default == Arch::kFromFile ? f.u32(size) : f.u32(size, arch.window_default);
    if (arch.window_period == 1 && !f.is_array(key)) {
        f.fail({"missing metadata key: ", key});
    }
    if (hp.window == 0) {
        return;
    }
    if (arch.window_period == Arch::kEveryLayer) {
        hp.sliding.assign(hp.n_layers, 1);
        return;
    }
    hp.sliding = f.list(key, hp.n_layers, arch.window_period);
    if (!f.is_array(key)) {
        for (uint32_t i = 0; i < hp.n_layers; ++i) {
            const uint32_t period = hp.sliding[i];
            hp.sliding[i] = period == 0 || (arch.window_full_first ? i % period > 0 : i % period < period - 1);
        }
    }
}

void read_rope(Loader& f, const Arch& arch, Hparams& hp) {
    RopeSpec& full = hp.rope[0];
    full.pairs = arch.rope == RopeLayout::Pairs || arch.rope == RopeLayout::PairsOrBlocks;
    full.n_rot = f.u32("rope.dimension_count", hp.head_dim[0]);
    const bool lacking = lacks_keys(f, arch);
    full.base = f.f32("rope.freq_base", lacking ? f.f32("rope.global.freq_base", 1e6f) : 10000.0f);
    full.original_ctx = f.u32("rope.scaling.original_context_length", hp.max_ctx);

    const std::string type = f.str("rope.scaling.type", arch.yarn_unsaid ? "yarn" : "linear");
    float factor = f.f32("rope.scaling.factor", f.f32("rope.scale_linear", lacking && hp.max_ctx >= 131072 ? 8.0f : 0.0f));
    if (type == "none" || factor == 0.0f) {
        factor = 1.0f;
    }
    if (type != "none" && type != "linear" && type != "yarn" && type != "longrope") {
        f.fail({"unsupported rope.scaling.type: ", type});
    }
    full.scale = 1.0f / factor;
    if (type == "yarn") {
        full.yarn = true;
        float log_multiplier = 0.0f;
        if (arch.yarn_keys) { // the second names are those of Ollama's converter
            full.beta_fast = f.f32("rope.scaling.yarn_beta_fast", f.f32("rope.scaling.beta_fast", full.beta_fast));
            full.beta_slow = f.f32("rope.scaling.yarn_beta_slow", f.f32("rope.scaling.beta_slow", full.beta_slow));
            log_multiplier = f.f32("rope.scaling.yarn_log_multiplier", f.f32("rope.scaling.mscale_all_dim", 0.0f));
        } else if (arch.yarn_scores) {
            log_multiplier = 10.0f * f.f32("rope.scaling.yarn_log_multiplier", 0.0f);
        }
        const auto magnitude = [&](float m) { return factor <= 1.0f ? 1.0f : 1.0f + 0.1f * m * std::log(factor); };
        full.magnitude = magnitude(1.0f) / (log_multiplier != 0.0f ? magnitude(log_multiplier) : 1.0f);
        if (arch.yarn_only_scores && log_multiplier != 0.0f) {
            full.magnitude = 1.0f;
        }
        hp.score_factor = arch.yarn_scores ? full.magnitude * magnitude(log_multiplier) : 1.0f;
    }
    const float attn_factor = f.f32("rope.scaling.attn_factor", 1.0f);
    full.magnitude *= attn_factor;
    hp.score_factor *= arch.yarn_scores ? attn_factor : 1.0f;
    hp.score_factor *= hp.score_factor;

    if (full.n_rot == 0 || full.n_rot % 2 != 0 || full.n_rot > hp.head_dim[0] || !(full.base > 0.0f) ||
        !(factor > 0.0f) || full.original_ctx == 0 || !(full.beta_fast > 0.0f) || !(full.beta_slow > 0.0f)) {
        f.fail("invalid RoPE metadata");
        return;
    }
    // The text part of a vision model may have sections although its architecture knows nothing of them.
    const bool reads_sections = arch.rope != RopeLayout::Pairs && arch.rope != RopeLayout::Halves;
    const std::vector<uint32_t> s = f.list("rope.dimension_sections", 4, 0);
    if (arch.rope == RopeLayout::HalvesSections || (reads_sections && s[0] != 0 && s[1] != 0)) {
        full.sections = s;
        full.section_blocks = arch.rope != RopeLayout::HalvesSections;
        full.pairs = false;
        uint64_t sum = 0;
        for (uint32_t v : s) {
            sum += v;
        }
        if (sum == 0 || sum > full.n_rot) {
            f.fail("invalid rope.dimension_sections");
        }
    }
    const bool need_freqs = arch.freqs_full_only && !arch.full_turns_half;
    full.factors = f.floats("rope_freqs.weight", full.n_rot / 2, need_freqs ? Loader::Required : Loader::Optional);
    if (full.factors == nullptr) {
        full.factors = f.floats("rope_factors_short.weight", full.n_rot / 2, Loader::Optional);
        full.long_factors = f.floats("rope_factors_long.weight", full.n_rot / 2, Loader::Optional);
    }

    RopeSpec& sliding = hp.rope[1];
    sliding = full;
    sliding.n_rot = f.u32("rope.dimension_count_swa", full.n_rot);
    sliding.base = f.f32("rope.freq_base_swa", arch.window_rope == WindowRope::Base10k ? 10000.0f : full.base);
    if (arch.window_rope != WindowRope::Same) {
        sliding.scale = 1.0f;
        sliding.magnitude = attn_factor; // the part of YaRN is 1 without a scale
    }
    if (arch.freqs_full_only) {
        sliding.factors = nullptr;
    }
    if (arch.full_turns_half) {
        full.n_rot = full.n_rot / 4 * 2;
    }
    if (arch.window_rope == WindowRope::Plain) {
        sliding.yarn = false;
        sliding.magnitude = 1.0f;
    }
    if (full.n_rot == 0 || sliding.n_rot == 0 || sliding.n_rot % 2 != 0 || sliding.n_rot > hp.head_dim[1] || !(sliding.base > 0.0f) ||
        (sliding.factors != nullptr && sliding.n_rot > full.n_rot)) {
        f.fail("invalid RoPE metadata for sliding window layers");
    }

    hp.has_rope = arch.no_rope == NoRope::Pattern ? f.list("attention.rope_pattern", hp.n_layers, 1)
                                                  : std::vector<uint32_t>(hp.n_layers, 1);
    const uint32_t leading = arch.no_rope == NoRope::FullLayersButLeading ? f.u32("leading_dense_block_count") : 0;
    const bool finetuned = f.flag("rope.scaling.finetuned", true);
    for (uint32_t i = 0; i < hp.n_layers; ++i) {
        switch (arch.no_rope) {
        case NoRope::Never:
        case NoRope::Pattern: break;
        case NoRope::Always: hp.has_rope[i] = 0; break;
        case NoRope::EveryFourth: hp.has_rope[i] = (i + 1) % 4 != 0; break;
        case NoRope::FullLayers:
        case NoRope::FullLayersButLeading: hp.has_rope[i] = hp.window == 0 || hp.sliding[i] != 0 || i < leading; break;
        case NoRope::Finetuned: hp.has_rope[i] = finetuned; break;
        }
    }
}

void read_shared_kv(Loader& f, const Arch& arch, Hparams& hp) {
    const uint32_t shared = arch.shares_kv ? f.u32("attention.shared_kv_layers", 0) : 0;
    hp.kv_layer.resize(hp.n_layers);
    for (uint32_t i = 0; i < hp.n_layers; ++i) {
        hp.kv_layer[i] = i;
        if (shared >= hp.n_layers || i < hp.n_layers - shared) {
            continue;
        }
        // The last two layers with their own keys are a sliding and a full one, in this order.
        const uint32_t own = hp.n_layers - shared;
        const uint32_t from = hp.sliding[i] != 0 && own >= 2 ? own - 2 : own - 1;
        if (hp.sliding[from] != hp.sliding[i] || hp.n_kv_heads[from] != hp.n_kv_heads[i]) {
            f.fail("attention.shared_kv_layers: no layer of the same kind to share with");
        }
        hp.kv_layer[i] = from;
    }
    if (shared >= hp.n_layers) {
        f.fail("invalid attention.shared_kv_layers");
    }
}

} // namespace

Hparams read_hparams(Loader& f, const Arch& arch, uint32_t n_vocab, size_t n_tensors) {
    Hparams hp;
    hp.n_vocab = n_vocab;
    hp.max_ctx = f.u32("context_length");
    hp.n_embd = f.u32("embedding_length");
    const uint32_t blocks = f.u32("block_count");
    const uint32_t extra = f.u32("nextn_predict_layers", 0);
    if (f.ok() && (hp.max_ctx == 0 || hp.n_embd == 0 || blocks <= extra || blocks > n_tensors)) {
        f.fail("invalid context_length, embedding_length or block_count");
    }
    if (!f.flag("attention.causal", true)) {
        f.fail("models that see later tokens are not supported");
    }
    if (f.u32("pooling_type", 0) != 0) {
        f.fail("this model makes embeddings or ranks texts (pooling_type), it does not write");
    }
    if (f.f32("rope.scaling.alpha", 0.0f) > 0.0f) {
        f.fail("rope.scaling.alpha is not supported");
    }
    if (!f.ok()) {
        return hp; // the count of layers sizes everything below
    }
    // Bounded like the sizes of heads: it is multiplied by the number of layers.
    hp.n_embd_per_layer = f.u32("embedding_length_per_layer_input", 0);
    if (hp.n_embd_per_layer > kMaxHeadDim) {
        f.fail("invalid embedding_length_per_layer_input");
    }
    hp.n_layers = blocks - extra;
    hp.n_extra_layers = extra;

    hp.n_heads = f.list("attention.head_count", hp.n_layers, 0);
    hp.n_kv_heads = f.list("attention.head_count_kv", hp.n_layers, 0);
    if (!f.has_key("attention.head_count_kv")) {
        hp.n_kv_heads = hp.n_heads;
    }
    hp.n_ff = f.list("feed_forward_length", hp.n_layers, 0);
    for (uint32_t h : hp.n_heads) {
        if (h == 0 || h > kMaxHeads) {
            f.fail("invalid attention.head_count");
            return hp;
        }
    }
    if (arch.other_mixer == OtherMixer::GatedDelta) {
        const char* key = "attention.recurrent_layers";
        const uint32_t interval = f.u32("full_attention_interval", 4);
        hp.recurrent = f.list(key, hp.n_layers, 0);
        for (uint32_t i = 0; i < hp.n_layers && !f.has_key(key); ++i) {
            hp.recurrent[i] = interval == 0 || (i + 1) % interval != 0;
        }
    }
    const bool rms = !arch.layer_norm || (arch.maybe_rms && f.has_key(kRmsEpsilon));
    const char* eps_key = rms ? kRmsEpsilon : "attention.layer_norm_epsilon";
    if (!f.has_key(eps_key) && !lacks_keys(f, arch)) {
        f.fail({"missing metadata key: ", eps_key});
    }
    f.set_norm(!rms, f.f32(eps_key, 1e-6f));

    const uint32_t per_head = hp.n_embd / hp.n_heads[0];
    hp.head_dim[0] = f.u32("attention.key_length", per_head);
    hp.head_dim[1] = f.u32("attention.key_length_swa", hp.head_dim[0]);
    hp.value_dim[0] = f.u32("attention.value_length", hp.head_dim[0]);
    hp.value_dim[1] = f.u32("attention.value_length_swa", hp.value_dim[0] == hp.head_dim[0] ? hp.head_dim[1] : hp.value_dim[0]);
    for (uint32_t dim : {hp.head_dim[0], hp.head_dim[1], hp.value_dim[0], hp.value_dim[1]}) {
        if (dim == 0 || dim > kMaxHeadDim) {
            f.fail("invalid attention.key_length or value_length");
            return hp;
        }
    }
    read_window(f, arch, hp);
    read_rope(f, arch, hp);
    read_shared_kv(f, arch, hp);

    if (arch.scale_by_embd_layers != 0 && arch.scale_by_embd_layers == hp.n_layers) {
        hp.score_scale = 1.0f / std::sqrt(static_cast<float>(per_head));
    } else if (arch.unscaled) {
        hp.score_scale = 1.0f;
    } else if (arch.scale_from_key) {
        hp.score_scale = f.f32("attention.scale", 0.0f);
    }
    if (arch.score_cap != 0.0f) {
        hp.score_cap = f.f32("attn_logit_softcapping", arch.score_cap);
    }
    if (arch.log_temperature) {
        hp.temperature = f.f32("attention.temperature_scale", f.f32("rope.scaling_beta", 0.0f));
    }
    hp.embed_scale = multiplier(f, arch.embed, "embedding_scale", hp);
    hp.residual_scale = multiplier(f, arch.residual, "residual_scale", hp);
    hp.logit_scale = multiplier(f, arch.logits, "logit_scale", hp);
    if (arch.logits_divide) {
        hp.logit_scale = 1.0f / hp.logit_scale;
    }
    hp.logit_cap = f.f32("final_logit_softcapping", arch.logit_cap);
    return hp;
}

} // namespace eng
