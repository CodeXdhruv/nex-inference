#pragma once

#include "model/arch.h"
#include "model/hparams.h"
#include "ops/op.h"

#include <cstdint>
#include <memory>

namespace eng {

class Loader;

// Turns table row + metadata + tensors into layer i: its wiring, and which kind of mixer and ffn it has.
Layer load_layer(Loader& f, const Arch& arch, const Hparams& hp, uint32_t i);

// One loader per kind, next to the code that runs it. Each takes the tensors it needs from f, which already
// looks inside layer i, and reports problems there; the result is not used if there are any.
std::unique_ptr<Mixer> load_attention(Loader& f, const Arch& arch, const Hparams& hp, uint32_t i);   // ops/attention.cpp
std::unique_ptr<Mixer> load_short_conv(Loader& f, const Arch& arch, const Hparams& hp, uint32_t i);  // ops/short_conv.cpp
std::unique_ptr<Mixer> load_gated_delta(Loader& f, const Arch& arch, const Hparams& hp, uint32_t i); // ops/gated_delta.cpp
std::unique_ptr<Mixer> load_latent_attention(Loader& f, const Hparams& hp, uint32_t i);              // ops/latent_attention.cpp
std::unique_ptr<Ffn> load_mlp(Loader& f, const Arch& arch, const Hparams& hp, uint32_t i);           // ops/mlp.cpp
std::unique_ptr<Ffn> load_moe(Loader& f, const Arch& arch, const Hparams& hp, uint32_t i);           // ops/moe.cpp
std::unique_ptr<Ffn> load_layer_input(Loader& f, const Hparams& hp, uint32_t i);                     // ops/layer_inputs.cpp

} // namespace eng
