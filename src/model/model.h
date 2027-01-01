#pragma once

#include "backend/backend.h"
#include "model/arch.h"
#include "model/hparams.h"
#include "model/loader.h"
#include "model/tokenizer.h"
#include "ops/layer_inputs.h"
#include "ops/op.h"
#include "platform/platform.h"

#include <cstdint>
#include <string>
#include <vector>

namespace eng {

// Sampling settings that a file suggests (general.sampling.*).
struct SamplingHints {
    float temperature = 0.0f;
    int32_t top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    uint32_t repeat_last_n = 64;
};

// A loaded model. Read-only after load(), so sessions can share it.
struct Model {
    platform::MappedFile file;
    PackedStore packed;
    uint64_t max_packed = UINT64_MAX; // set before load() to repack fewer bytes than there is memory for
    const BackendOps* backend = nullptr;

    const Arch* arch = nullptr;
    Hparams hp;
    Tokenizer tokenizer;
    std::string chat_template; // Jinja source, may be empty
    SamplingHints sampling;

    Tensor token_embd;
    Tensor position_embd;     // [context][n_embd], only some models
    LayerInputs layer_inputs; // only some models
    Norm output_norm;
    Weight output; // may be token_embd
    std::vector<Layer> layers;

    ~Model();

    // backend: nullptr picks the best one for this machine.
    bool load(const char* path, std::string& err, const BackendOps* backend = nullptr);
};

} // namespace eng
