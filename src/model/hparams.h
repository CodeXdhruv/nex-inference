#pragma once

#include "model/arch.h"
#include "ops/rope.h"

#include <cstdint>
#include <vector>

namespace eng {

class Loader;

// Numbers that describe a model, with the defaults of its architecture filled in. Everything that can
// differ between layers has one entry per layer.
struct Hparams {
    uint32_t n_layers = 0;
    uint32_t n_extra_layers = 0; // prediction heads stored after the layers; not used
    uint32_t n_embd = 0;
    uint32_t n_vocab = 0;
    uint32_t n_embd_per_layer = 0; // size of the extra input of each layer
    uint32_t max_ctx = 0; // context the model was trained for

    std::vector<uint32_t> n_heads;
    std::vector<uint32_t> n_kv_heads;
    std::vector<uint32_t> n_ff;
    std::vector<uint32_t> sliding;   // 1: attention looks back `window` tokens only
    std::vector<uint32_t> has_rope;  // 0: no positions
    std::vector<uint32_t> recurrent; // 1: a gated delta net instead of attention

    // Layer whose keys and values a layer reads: itself, or an earlier one for the last layers of some models.
    std::vector<uint32_t> kv_layer;

    uint32_t window = 0;
    // Index 0: layers with full attention, 1: sliding layers.
    uint32_t head_dim[2] = {};  // of queries and keys
    uint32_t value_dim[2] = {}; // usually the same
    RopeSpec rope[2];

    float score_scale = 0.0f; // 0: 1 / sqrt(head_dim)
    float score_factor = 1.0f; // of YaRN, for latent attention
    float score_cap = 0.0f;
    float temperature = 0.0f;

    float embed_scale = 1.0f;
    float residual_scale = 1.0f;
    float logit_scale = 1.0f;
    float logit_cap = 0.0f;
};

// Problems are reported through f.
Hparams read_hparams(Loader& f, const Arch& arch, uint32_t n_vocab, size_t n_tensors);

} // namespace eng
