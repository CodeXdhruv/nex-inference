#pragma once

#include "backend/backend.h"
#include "model/arch.h"
#include "model/hparams.h"
#include "model/loader.h"
#include "model/tokenizer.h"
#include "ops/op.h"
#include "platform/platform.h"

#include <string>
#include <vector>

namespace eng {

// A loaded model. Read-only after load(), so sessions can share it.
struct Model {
    platform::MappedFile file;
    PackedStore packed;
    const BackendOps* backend = nullptr;

    const Arch* arch = nullptr;
    Hparams hp;
    Tokenizer tokenizer;

    Tensor token_embd;
    Norm output_norm;
    Weight output; // may be token_embd
    std::vector<Layer> layers;

    bool load(const char* path, std::string& err);
};

} // namespace eng
