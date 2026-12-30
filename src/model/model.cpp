#include "model/model.h"

#include <cmath>
#include <cstdint>
#include <string>

namespace eng {

namespace {

bool is_supported_type(uint32_t raw_type, TensorType& out) {
    switch (raw_type) {
    case static_cast<uint32_t>(TensorType::F32):
        out = TensorType::F32;
        return true;
    case static_cast<uint32_t>(TensorType::Q4_0):
        out = TensorType::Q4_0;
        return true;
    case static_cast<uint32_t>(TensorType::Q4_1):
        out = TensorType::Q4_1;
        return true;
    case static_cast<uint32_t>(TensorType::Q5_0):
        out = TensorType::Q5_0;
        return true;
    case static_cast<uint32_t>(TensorType::Q8_0):
        out = TensorType::Q8_0;
        return true;
    case static_cast<uint32_t>(TensorType::Q4_K):
        out = TensorType::Q4_K;
        return true;
    case static_cast<uint32_t>(TensorType::Q6_K):
        out = TensorType::Q6_K;
        return true;
    default:
        return false;
    }
}

bool require_u32(const GgufFile& gguf, const std::string& key, uint32_t& out, std::string& err) {
    const GgufValue* v = gguf.get_kv(key);
    if (!v) {
        err = "missing required metadata key: " + key;
        return false;
    }
    if (!v->as_u32(out)) {
        err = "metadata key is not u32: " + key;
        return false;
    }
    return true;
}

bool optional_u32(const GgufFile& gguf, const std::string& key, uint32_t default_val,
                  uint32_t& out, std::string& err) {
    const GgufValue* v = gguf.get_kv(key);
    if (!v) {
        out = default_val;
        return true;
    }
    if (!v->as_u32(out)) {
        err = "metadata key is not u32: " + key;
        return false;
    }
    return true;
}

bool optional_f32(const GgufFile& gguf, const std::string& key, float default_val,
                  float& out, std::string& err) {
    const GgufValue* v = gguf.get_kv(key);
    if (!v) {
        out = default_val;
        return true;
    }
    if (!v->as_f32(out)) {
        err = "metadata key is not f32: " + key;
        return false;
    }
    return true;
}

bool bind_tensor_info(const platform::MappedFile& file, const GgufFile& gguf,
                      const GgufTensorInfo* info, Tensor& out, std::string& err) {
    TensorType type = TensorType::F32;
    if (!is_supported_type(info->type, type)) {
        err = "unsupported tensor type (" + std::string(ggml_type_name(info->type)) +
              ") for tensor: " + info->name;
        return false;
    }

    if (info->dims.empty() || info->dims.size() > 4) {
        err = "invalid tensor rank for tensor: " + info->name;
        return false;
    }
    for (size_t d = 2; d < info->dims.size(); ++d) {
        if (info->dims[d] != 1) {
            err = "unsupported non-unit higher dimension for tensor: " + info->name;
            return false;
        }
    }

    const uint64_t cols = info->dims[0];
    const uint64_t rows = (info->dims.size() >= 2) ? info->dims[1] : 1;
    if (cols == 0 || rows == 0) {
        err = "zero dimension for tensor: " + info->name;
        return false;
    }

    const size_t total_bytes = tensor_total_bytes(type, cols, rows);
    if (total_bytes == 0) {
        err = "invalid dimensions or size overflow for tensor: " + info->name;
        return false;
    }

    if (gguf.data_offset > file.size ||
        info->offset > file.size - gguf.data_offset ||
        total_bytes > file.size - gguf.data_offset - info->offset) {
        err = "tensor data out of file bounds: " + info->name;
        return false;
    }

    out.data = file.data + gguf.data_offset + info->offset;
    out.type = type;
    out.cols = cols;
    out.rows = rows;
    return true;
}

bool bind_required(const platform::MappedFile& file, const GgufFile& gguf,
                   const std::string& name, Tensor& out, std::string& err) {
    const GgufTensorInfo* info = gguf.get_tensor(name);
    if (!info) {
        err = "missing required tensor: " + name;
        return false;
    }
    return bind_tensor_info(file, gguf, info, out, err);
}

bool bind_optional(const platform::MappedFile& file, const GgufFile& gguf,
                   const std::string& name, Tensor& out, std::string& err) {
    const GgufTensorInfo* info = gguf.get_tensor(name);
    if (!info) {
        out = Tensor{};
        return true;
    }
    return bind_tensor_info(file, gguf, info, out, err);
}

} // namespace

bool Model::load(const char* path, std::string& err) {
    if (!platform::map_file_readonly(path, file, err)) {
        return false;
    }

    if (!parse_gguf(file.data, file.size, gguf, err)) {
        return false;
    }

    const GgufValue* arch_val = gguf.get_kv("general.architecture");
    std::string arch_name;
    if (!arch_val || !arch_val->as_str(arch_name)) {
        err = "missing or invalid general.architecture metadata";
        return false;
    }

    if (arch_name == "llama") {
        cfg.arch = Arch::Llama;
        cfg.rope_neox = false;
    } else if (arch_name == "qwen2") {
        cfg.arch = Arch::Qwen2;
        cfg.rope_neox = true;
    } else if (arch_name == "gemma" || arch_name == "gemma2") {
        cfg.arch = Arch::Gemma;
        cfg.rope_neox = true;
    } else {
        err = "unsupported architecture: " + arch_name;
        return false;
    }

    const std::string prefix = arch_name + ".";
    if (!require_u32(gguf, prefix + "block_count", cfg.n_layers, err) ||
        !require_u32(gguf, prefix + "context_length", cfg.max_ctx, err) ||
        !require_u32(gguf, prefix + "embedding_length", cfg.n_embd, err) ||
        !require_u32(gguf, prefix + "feed_forward_length", cfg.n_ff, err) ||
        !require_u32(gguf, prefix + "attention.head_count", cfg.n_heads, err)) {
        return false;
    }

    if (!optional_u32(gguf, prefix + "attention.head_count_kv", cfg.n_heads, cfg.n_kv_heads, err) ||
        !optional_f32(gguf, prefix + "attention.layer_norm_rms_epsilon", 1e-5f, cfg.rms_eps, err) ||
        !optional_f32(gguf, prefix + "rope.freq_base", 10000.0f, cfg.rope_freq_base, err)) {
        return false;
    }

    if (cfg.n_layers == 0 || cfg.n_embd == 0 || cfg.n_heads == 0 || cfg.n_kv_heads == 0) {
        err = "invalid zero model dimension in config";
        return false;
    }
    if (cfg.n_embd % cfg.n_heads != 0) {
        err = "embedding_length must be divisible by head_count";
        return false;
    }
    if (cfg.n_heads % cfg.n_kv_heads != 0) {
        err = "head_count must be divisible by head_count_kv";
        return false;
    }

    cfg.head_dim = cfg.n_embd / cfg.n_heads;
    if (!optional_u32(gguf, prefix + "attention.key_length", cfg.head_dim, cfg.head_dim, err)) {
        return false;
    }
    if (cfg.head_dim == 0 || cfg.head_dim % 2 != 0) {
        err = "head_dim must be non-zero and even";
        return false;
    }
    if (!optional_f32(gguf, prefix + "final_logit_softcapping", 0.0f, cfg.final_logit_softcap, err)) {
        return false;
    }
    if (const GgufValue* ab = gguf.get_kv("tokenizer.ggml.add_bos_token")) {
        if (ab->type == GgufType::Bool) {
            cfg.add_bos = std::get<bool>(ab->data);
        }
    }

    if (!optional_u32(gguf, prefix + "rope.dimension_count", cfg.head_dim, cfg.rope_dim, err)) {
        return false;
    }
    if (cfg.rope_dim == 0) {
        err = "rope.dimension_count must be non-zero";
        return false;
    }

    if (!tokenizer.load_from_gguf(gguf, err)) {
        return false;
    }

    if (!bind_required(file, gguf, "token_embd.weight", token_embd, err) ||
        !bind_required(file, gguf, "output_norm.weight", output_norm, err)) {
        return false;
    }

    if (gguf.get_tensor("output.weight") != nullptr) {
        if (!bind_required(file, gguf, "output.weight", output, err)) {
            return false;
        }
    } else {
        output = token_embd;
    }

    cfg.vocab_size = static_cast<uint32_t>(token_embd.rows);

    layers.resize(cfg.n_layers);
    for (uint32_t i = 0; i < cfg.n_layers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        LayerWeights& lw = layers[i];
        if (!bind_required(file, gguf, p + "attn_norm.weight", lw.attn_norm, err) ||
            !bind_required(file, gguf, p + "attn_q.weight", lw.wq, err) ||
            !bind_required(file, gguf, p + "attn_k.weight", lw.wk, err) ||
            !bind_required(file, gguf, p + "attn_v.weight", lw.wv, err) ||
            !bind_required(file, gguf, p + "attn_output.weight", lw.wo, err) ||
            !bind_required(file, gguf, p + "ffn_norm.weight", lw.ffn_norm, err) ||
            !bind_required(file, gguf, p + "ffn_gate.weight", lw.w_gate, err) ||
            !bind_required(file, gguf, p + "ffn_up.weight", lw.w_up, err) ||
            !bind_required(file, gguf, p + "ffn_down.weight", lw.w_down, err)) {
            return false;
        }

        if (cfg.arch == Arch::Qwen2) {
            if (!bind_optional(file, gguf, p + "attn_q.bias", lw.bq, err) ||
                !bind_optional(file, gguf, p + "attn_k.bias", lw.bk, err) ||
                !bind_optional(file, gguf, p + "attn_v.bias", lw.bv, err)) {
                return false;
            }
        }
        if (cfg.arch == Arch::Gemma) {
            if (!bind_optional(file, gguf, p + "post_attention_norm.weight", lw.post_attn_norm, err) ||
                !bind_optional(file, gguf, p + "post_ffw_norm.weight", lw.post_ffn_norm, err)) {
                return false;
            }
        }
    }

    const uint32_t half = cfg.head_dim / 2;
    rope_freqs.resize(half);

    Tensor rope_scale;
    if (!bind_optional(file, gguf, "rope_freqs.weight", rope_scale, err)) {
        return false;
    }

    if (rope_scale.data != nullptr) {
        if (rope_scale.type != TensorType::F32) {
            err = "rope_freqs.weight must be F32";
            return false;
        }
        if (rope_scale.cols * rope_scale.rows < half) {
            err = "rope_freqs.weight has fewer elements than head_dim / 2";
            return false;
        }
        const float* scale = static_cast<const float*>(rope_scale.data);
        for (uint32_t i = 0; i < half; ++i) {
            const float exp = (2.0f * static_cast<float>(i)) / static_cast<float>(cfg.rope_dim);
            rope_freqs[i] = 1.0f / (std::pow(cfg.rope_freq_base, exp) * scale[i]);
        }
    } else {
        for (uint32_t i = 0; i < half; ++i) {
            const float exp = -(2.0f * static_cast<float>(i)) / static_cast<float>(cfg.rope_dim);
            rope_freqs[i] = std::pow(cfg.rope_freq_base, exp);
        }
    }

    const BackendOps* neon = neon_backend();
    const BackendOps* avx2 = avx2_backend();
    if (neon != nullptr && neon->supported()) {
        backend = neon;
    } else if (avx2 != nullptr && avx2->supported()) {
        backend = avx2;
    } else {
        backend = scalar_backend();
    }
    return true;
}

} // namespace eng
