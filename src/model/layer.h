#pragma once

#include "model/arch.h"
#include "model/hparams.h"
#include "ops/op.h"

#include <cstdint>

namespace eng {

class Loader;

// Turns table row + metadata + tensors into layer i. This is where a mixer or ffn kind is chosen.
Layer load_layer(Loader& f, const Arch& arch, const Hparams& hp, uint32_t i);

} // namespace eng
