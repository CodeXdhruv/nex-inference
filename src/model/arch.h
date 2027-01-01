// What a model family does that its file does not say. One row per architecture in arch.cpp;
// everything else (sizes, which tensors exist, scaling factors) is read from the file.
#pragma once

#include <cstdint>
#include <string>

namespace eng {

// Where the norms of a layer sit. N, M are the norms before and after a block.
enum class Wiring : uint8_t {
    Pre,      // x += mix(N x), x += ffn(N x)
    PreAlias, // Pre, but the file calls the norm before the ffn post_attention_norm
    Sandwich, // x += M mix(N x), x += M ffn(N x)
    Post,     // x += M mix(x), x += M ffn(x)
    Parallel, // x += mix(h) + ffn(h), h = N x
};

enum class RopeLayout : uint8_t {
    Pairs,          // rotates (2i, 2i + 1)
    Halves,         // rotates (i, i + n/2)
    HalvesSections, // Halves with interleaved M-RoPE sections
    HalvesBlocks,   // Halves; M-RoPE sections, if the file has them, take all their pairs in a row
    PairsOrBlocks,  // HalvesBlocks if the file has M-RoPE sections, otherwise Pairs
};

enum class Activation : uint8_t {
    Silu,
    Gelu,
    Relu,
    Relu2,
    ClampedSwiglu, // g sigmoid(1.702 g) (u + 1) with g <= 7 and |u| <= 7
    LimitedSilu,   // silu(g) u with silu(g) <= limit and |u| <= limit; Silu becomes it in files that name a limit
    LimitedGate,   // the same, but with g <= limit
    Xielu,         // a square for x > 0, an exponential below; each layer has its own shape
};

enum class QkNorm : uint8_t {
    None,
    Head,         // each head, before RoPE
    HeadOptional, // Head, if the file has the tensors
    HeadPost,     // each head, after RoPE
    Full,         // all heads as one vector, before RoPE
    UnitPost,     // each head, after RoPE and only in layers that have it, without weights
};

enum class NoRope : uint8_t {
    Never,
    Always,
    EveryFourth, // layers 3, 7, 11, ... have no positions
    FullLayers,  // layers without a sliding window have none, if the model has a window
    FullLayersButLeading, // the same, except for the leading dense layers
    Pattern,     // attention.rope_pattern says which layers have them
    Finetuned,   // no layer has them if rope.scaling.finetuned is false
};

// How the scores of a router become the weights of the experts, for files without expert_gating_func.
enum class Gating : uint8_t {
    Softmax,
    Sigmoid,
    FromFile, // the file must say
};

// An MLP next to the experts that sees every token.
enum class SharedExpert : uint8_t {
    None,
    Optional, // Added, if the file has the tensors
    Added,
    Averaged, // the mean of it and the experts
    Gated,  // scaled by the sigmoid of a gate
    Beside, // the ordinary ffn tensors; it and the experts have norms of their own
};

// What some layers have instead of attention.
enum class OtherMixer : uint8_t {
    None,
    ShortConv,  // layers whose attention.head_count_kv is 0
    Latent,     // all of them: latent attention
    GatedDelta, // layers listed in attention.recurrent_layers, or all but every full_attention_interval-th
};

// RoPE of the sliding window layers.
enum class WindowRope : uint8_t {
    Same,    // that of the full layers, with rope.freq_base_swa if present
    Plain,   // the same without any scaling
    Base10k, // base 10000 (or rope.freq_base_swa) without a scaling factor
};

// Rules for splitting words that Ollama's converter does not recognize, so that its files name a general one.
enum class SplitsLike : uint8_t { FileSays, Tekken, Gpt4o, Gemma4 };

// A multiplier: a constant, or metadata with a default for files that lack the key.
struct Multiplier {
    enum Kind : uint8_t { One, SqrtEmbd, Key } kind = One;
    float fallback = 1.0f;
    // The default is further multiplied by 1 / sqrt(layers) or by 1 / n_embd.
    enum Per : uint8_t { Nothing, SqrtLayers, Embd } per = Nothing;
};

struct Arch {
    const char* name;
    Wiring wiring;
    RopeLayout rope;
    Activation activation;
    QkNorm qk_norm = QkNorm::None;
    uint32_t no_qk_norm_experts = 0; // the model with this many experts has no QK norm
    NoRope no_rope = NoRope::Never;
    OtherMixer other_mixer = OtherMixer::None;
    bool layer_norm = false; // norms subtract the mean; some files name an epsilon for RMS norms all the same
    bool maybe_rms = false;  // but then the norms are RMS norms

    // Sliding window: layer i slides if i % period < period - 1; period 0 means there is none.
    uint8_t window_period = 0;       // 1: the file must say which layers slide
    bool window_full_first = false;  // slides if i % period > 0 instead
    bool window_chunks = false;      // a layer that slides sees chunks of the sequence instead
    static constexpr uint8_t kEveryLayer = 255; // as window_period
    uint8_t window_only_layers = 0;  // the window exists only in the model with this many layers
    uint32_t window_default = 0;     // size if the file has no attention.sliding_window; 0: then no window
    static constexpr uint32_t kFromFile = UINT32_MAX; // as window_default: the file must have it
    WindowRope window_rope = WindowRope::Same;
    bool freqs_full_only = false; // rope_freqs is required and does not apply to sliding layers

    bool full_turns_half = false; // full layers rotate only half of rope.dimension_count

    // Attention scores are divided by sqrt(head size), except:
    uint8_t scale_by_embd_layers = 0; // the model with this many layers uses sqrt(n_embd / n_heads)
    bool unscaled = false;            // they are not divided at all
    bool scale_from_key = false;      // attention.scale replaces the factor if present
    bool full_temperature = false;    // without positions, also multiplied by 1 + 0.1 ln(1 + floor((pos + 1) / window))

    float score_cap = 0.0f;   // default of attn_logit_softcapping; 0: not capped
    float logit_cap = 0.0f;   // default of final_logit_softcapping; 0: only capped if the key exists
    Multiplier embed{};         // embedding_scale
    Multiplier residual{};      // residual_scale, applied to what a block adds
    Multiplier logits{};        // logit_scale
    bool logits_divide = false; // by logit_scale

    // Mixture-of-experts layers; whether a layer is one is up to the file.
    Gating gating = Gating::Softmax;
    SharedExpert shared_expert = SharedExpert::None;
    uint32_t sigmoid_vocab = 0;       // files with a vocabulary of this size mean Sigmoid if they do not say
    bool favour_logits = false;       // exp_probs_b is added to the logits of the router, not to the probabilities
    bool norm_expert_weights = false; // to a sum of 1, unless expert_weights_norm says otherwise
    bool weigh_input = false;         // the weight of an expert multiplies its input, not its output
    bool early_router = false;        // the router reads the input of the layer, before the mixer and any norm

    bool gated = false;            // attn_gate scales the output of attention by its sigmoid
    bool softplus_gate = false;    // or by its softplus
    bool norm_values = false;      // RMS norm without a weight on each head of V
    bool keys_as_values = false;   // attn_v may be missing: attn_k takes its place
    bool shares_kv = false;        // the last attention.shared_kv_layers layers have no keys and values of their own
    bool sinks = false;            // attn_sinks is required, not just used if present
    bool may_share_norm = false;   // Pre, but Parallel if the file has no ffn_norm
    bool maybe_parallel = false;   // Parallel with an ffn_norm, but Pre if use_parallel_residual is false
    bool learned_positions = false; // position_embd is added to the embedding
    bool gate_in_q = false;        // the same, but each head of attn_q holds a query and then as many gates
    bool may_lack_post_norms = false; // Sandwich, but Pre in layers without them
    bool plain_mlp = false;        // no gate
    bool fused_glu = false;        // gate and up are one tensor, gate rows first
    bool untied = false;           // output.weight is required
    bool yarn_keys = false;        // reads YaRN betas from the file
    bool may_lack_keys = false;    // the first files of Ollama leave out what most sizes of the model have in common
    SplitsLike splits_like = SplitsLike::FileSays; // the tokenizer, also if the file names a general rule
    bool yarn_unsaid = false;      // a scaling factor without a type is one of YaRN
    bool yarn_scores = false;      // YaRN also scales attention scores; yarn_log_multiplier is a tenth of what it says
    bool yarn_only_scores = false; // then, with yarn_log_multiplier, nothing else
    bool log_temperature = false;  // attention.temperature_scale
    bool ignores_out_bias = false; // attn_output.bias exists but is not applied

    // Table notation.
    constexpr Arch qk(QkNorm q) const { Arch a = *this; a.qk_norm = q; return a; }
    constexpr Arch no_positions(NoRope n) const { Arch a = *this; a.no_rope = n; return a; }
    constexpr Arch mixer(OtherMixer m) const { Arch a = *this; a.other_mixer = m; return a; }
    constexpr Arch window(uint8_t period, uint32_t size, WindowRope r, uint8_t only_layers = 0) const {
        Arch a = *this;
        a.window_period = period;
        a.window_default = size;
        a.window_rope = r;
        a.window_only_layers = only_layers;
        return a;
    }
    constexpr Arch caps(float scores, float out) const {
        Arch a = *this;
        a.score_cap = scores;
        a.logit_cap = out;
        return a;
    }
    constexpr Arch scale_embd_at(uint8_t layers) const { Arch a = *this; a.scale_by_embd_layers = layers; return a; }
    constexpr Arch experts(Gating g, SharedExpert shared, bool norm_weights) const {
        Arch a = *this;
        a.gating = g;
        a.shared_expert = shared;
        a.norm_expert_weights = norm_weights;
        return a;
    }
    constexpr Arch splits(SplitsLike s) const { Arch a = *this; a.splits_like = s; return a; }
    constexpr Arch with(bool Arch::*flag) const { Arch a = *this; a.*flag = true; return a; }
    constexpr Arch with(Multiplier Arch::*m, Multiplier v) const { Arch a = *this; a.*m = v; return a; }
    constexpr Arch with(uint32_t Arch::*n, uint32_t v) const { Arch a = *this; a.*n = v; return a; }
};

// nullptr when the architecture is not in the table. Knows the names of Ollama's converter too; keys in the file
// start with the name in the file.
const Arch* find_arch(const std::string& name);
std::string arch_names(); // comma-separated, for messages

} // namespace eng
