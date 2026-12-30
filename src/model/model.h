#pragma once

#include "backend/backend.h"
#include "model/gguf.h"
#include "model/tokenizer.h"
#include "platform/platform.h"

#include <cstdint>
#include <string>
#include <vector>

namespace eng {

enum class Arch {
    Llama,
    Qwen2,
    Gemma,
};

struct ModelConfig {
    Arch arch = Arch::Llama;
    uint32_t n_layers = 0;
    uint32_t max_ctx = 0;
    uint32_t n_embd = 0;
    uint32_t n_ff = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t vocab_size = 0;
    float rms_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    float final_logit_softcap = 0.0f;
    uint32_t rope_dim = 0;
    bool rope_neox = false; // Llama GGUF: false (pairs 2i, 2i+1); Qwen2/Gemma: true (i, i + d/2)
    bool add_bos = false;
};

struct LayerWeights {
    Tensor attn_norm;
    Tensor post_attn_norm; // Gemma2 (data == nullptr if absent)
    Tensor wq, wk, wv, wo;
    Tensor bq, bk, bv; // Qwen2 biases (data == nullptr if absent)
    Tensor ffn_norm;
    Tensor post_ffn_norm; // Gemma2 (data == nullptr if absent)
    Tensor w_gate, w_up, w_down;
};

struct Model {
    platform::MappedFile file;
    GgufFile gguf;
    ModelConfig cfg;
    Tokenizer tokenizer;
    const BackendOps* backend = nullptr;

    Tensor token_embd;
    Tensor output_norm;
    Tensor output; // may alias token_embd
    std::vector<float> rope_freqs; // inverse frequencies [head_dim / 2]
    std::vector<LayerWeights> layers;

    bool load(const char* path, std::string& err);
};

} // namespace eng
