#include "model/model.h"

#include "model/gguf.h"
#include "model/layer.h"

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

} // namespace

bool Model::load(const char* path, std::string& err) {
    GgufFile gguf;
    if (!platform::map_file_readonly(path, file, err) || !parse_gguf(file.data, file.size, gguf, err)) {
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
    if (!tokenizer.load_from_gguf(gguf, err)) {
        return false;
    }

    backend = best_backend();
    Loader f(gguf, file.data, backend, packed, name + ".");
    hp = read_hparams(f, *arch, tokenizer.vocab_size(), gguf.tensors.size());
    token_embd = f.tensor("token_embd.weight", hp.n_embd, hp.n_vocab);
    output_norm = f.norm("output_norm", hp.n_embd);
    const bool tied = !arch->untied && !f.has_tensor("output.weight");
    output = f.weight(tied ? "token_embd" : "output", hp.n_embd, hp.n_vocab);
    layers.reserve(hp.n_layers);
    for (uint32_t i = 0; i < hp.n_layers && f.ok(); ++i) {
        layers.push_back(load_layer(f, *arch, hp, i));
    }
    // Layers beyond n_layers are prediction heads that this engine does not run.
    for (const GgufTensorInfo& t : gguf.tensors) {
        if (t.name.compare(0, 4, "blk.") == 0 && std::strtoul(t.name.c_str() + 4, nullptr, 10) >= hp.n_layers) {
            f.ignore(t.name);
        }
    }
    f.check_all_used();
    err = f.error();
    return f.ok();
}

} // namespace eng
