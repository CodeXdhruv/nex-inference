#include "model/model.h"

#include "model/gguf.h"
#include "model/layer.h"

#include <algorithm>

namespace eng {

namespace {

const BackendOps* best_backend() {
    for (const BackendOps* b : {neon_backend(), avx2_backend()}) {
        if (b != nullptr && b->supported() != 0) {
            return b;
        }
    }
    return scalar_backend();
}

// Nonsense in a file is ignored: these are only suggestions.
SamplingHints read_sampling(const GgufFile& gguf) {
    SamplingHints h;
    const auto number = [&](const char* key, float low, float high, float fallback) {
        const GgufValue* v = gguf.get_kv(std::string("general.sampling.") + key);
        float x = 0.0f;
        return v != nullptr && v->as_f32(x) && x >= low && x <= high ? x : fallback;
    };
    h.temperature = number("temp", 0.0f, 100.0f, h.temperature);
    h.top_k = static_cast<int32_t>(number("top_k", 0.0f, 1e6f, 0.0f));
    h.top_p = number("top_p", 0.0f, 1.0f, h.top_p);
    h.min_p = number("min_p", 0.0f, 1.0f, h.min_p);
    h.repeat_penalty = number("penalty_repeat", 0.01f, 100.0f, h.repeat_penalty);
    h.repeat_last_n = static_cast<uint32_t>(number("penalty_last_n", 0.0f, 1e6f, 64.0f));
    return h;
}

// What is wrong with a file that holds something else than a whole model, or one that looks like an ordinary one
// but is not. nullptr if nothing is.
const char* refuse_file(const GgufFile& gguf) {
    const auto get = [&](const char* key) { return gguf.get_kv(key); };
    uint32_t parts = 0;
    if (const GgufValue* v = get("split.count"); v != nullptr && v->as_u32(parts) && parts > 1) {
        return "this is only one part of a model; join the parts first with llama-gguf-split --merge";
    }
    const GgufValue* v = get("general.type");
    const std::string* type = v != nullptr ? std::get_if<std::string>(&v->data) : nullptr;
    if (type != nullptr && (*type == "adapter" || *type == "mmproj" || *type == "imatrix")) {
        return "this file is an adapter, an image encoder or an importance matrix (general.type), not a model";
    }
    return get("prism.hadamard.version") != nullptr ? "weights in a Hadamard basis are not supported" : nullptr;
}

} // namespace

Model::~Model() {
#if defined(ENG_ENABLE_METAL)
    metal_forget(file.data, file.size);
#endif
}

bool Model::load(const char* path, std::string& err, const BackendOps* ops) {
    GgufFile gguf;
    if (!platform::map_file_readonly(path, file, err) || !parse_gguf(file.data, file.size, gguf, err)) {
        return false;
    }
    if (const char* why = refuse_file(gguf)) {
        err = why;
        return false;
    }
    std::string name;
    const GgufValue* v = gguf.get_kv("general.architecture");
    if (v == nullptr || !v->as_str(name)) {
        err = "missing or invalid general.architecture metadata";
        return false;
    }
    arch = find_arch(name);
    if (arch == nullptr) {
        err = "unsupported architecture: " + name + " (supported: " + arch_names() + ")";
        return false;
    }
    const GgufTensorInfo* embd = arch->may_lack_keys ? gguf.get_tensor("token_embd.weight") : nullptr;
    const uint64_t rows = embd != nullptr && embd->dims.size() == 2 ? embd->dims[1] : UINT64_MAX; // may be one less than tokens
    constexpr const char* pre[] = {"", "tekken", "gpt-4o", "gemma4"};
    if (!tokenizer.load_from_gguf(gguf, err, pre[static_cast<int>(arch->splits_like)], rows)) {
        return false;
    }
    if (const GgufValue* t = gguf.get_kv("tokenizer.chat_template"); t != nullptr) {
        t->as_str(chat_template);
    }
    sampling = read_sampling(gguf);

    backend = ops != nullptr ? ops : best_backend();
    Loader f(gguf, file.data, backend, packed, name + ".");
    // Unlike pages of the file, repacked weights cannot be dropped when memory gets short, so a part is left
    // free. If a model is too large, its experts stay in the file: then only those in use take up memory.
    const uint64_t room = std::min(max_packed, platform::available_memory() / 4 * 3);
    f.limit_packing(room, file.size <= room);
    hp = read_hparams(f, *arch, tokenizer.vocab_size(), gguf.tensors.size());
    token_embd = f.tensor("token_embd.weight", hp.n_embd, hp.n_vocab);
    if (arch->learned_positions) {
        position_embd = f.tensor("position_embd.weight", hp.n_embd, hp.max_ctx);
    }
    layer_inputs = load_layer_inputs(f, hp);
    // llama.cpp's converter gives the last norm of LFM2 a misleading name, Ollama's does not.
    output_norm = f.norm(f.has_tensor("token_embd_norm.weight") ? "token_embd_norm" : "output_norm", hp.n_embd);
    const bool tied = !arch->untied && !f.has_tensor("output.weight");
    output = f.weight(tied ? "token_embd" : "output", hp.n_embd, hp.n_vocab, 0, hp.n_vocab, Loader::Required, true);
    layers.reserve(hp.n_layers);
    for (uint32_t i = 0; i < hp.n_layers && f.ok(); ++i) {
        layers.push_back(load_layer(f, *arch, hp, i));
    }
    f.check_all_used(hp.n_layers, hp.n_extra_layers);
    if (f.ok()) {
        f.pack_weights();
    }
    err = f.error();
    return f.ok();
}

} // namespace eng
