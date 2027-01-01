// Writes small GGUF files with random weights, so that tests can run whole models without downloading any.
#pragma once

#include "backend/backend.h"
#include "model/gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace tiny {

struct Tensor {
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    std::vector<uint8_t> data;
};

// One file for each process, because tests may run at the same time. Removed at exit.
inline const std::string& temporary_path() {
    static const struct Path {
        std::string name;
        Path() {
            const char* dir = std::getenv("TMPDIR");
            name = std::string(dir != nullptr ? dir : "/tmp") + "/nex_tiny_test." + std::to_string(std::random_device{}()) + ".gguf";
        }
        ~Path() { std::remove(name.c_str()); }
    } path;
    return path.name;
}

// Change the members freely before write(): that is how tests make unusual or broken files.
struct File {
    std::map<std::string, std::vector<uint8_t>> meta; // type and value, encoded
    std::map<std::string, Tensor> tensors;
    std::mt19937 rng{1};

    template <typename T>
    static void put(std::vector<uint8_t>& out, const T& v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        out.insert(out.end(), p, p + sizeof(T));
    }
    static void put_string(std::vector<uint8_t>& out, const std::string& s) {
        put(out, static_cast<uint64_t>(s.size()));
        out.insert(out.end(), s.begin(), s.end());
    }
    template <typename T>
    void scalar(const std::string& key, eng::GgufType type, T v) {
        std::vector<uint8_t> e;
        put(e, static_cast<uint32_t>(type));
        put(e, v);
        meta[key] = e;
    }
    void u32(const std::string& key, uint32_t v) { scalar(key, eng::GgufType::U32, v); }
    void f32(const std::string& key, float v) { scalar(key, eng::GgufType::F32, v); }
    void boolean(const std::string& key, bool v) { scalar(key, eng::GgufType::Bool, static_cast<uint8_t>(v)); }
    void str(const std::string& key, const std::string& v) {
        std::vector<uint8_t> e;
        put(e, static_cast<uint32_t>(eng::GgufType::String));
        put_string(e, v);
        meta[key] = e;
    }
    void strings(const std::string& key, const std::vector<std::string>& v) {
        std::vector<uint8_t> e;
        put(e, static_cast<uint32_t>(eng::GgufType::Array));
        put(e, static_cast<uint32_t>(eng::GgufType::String));
        put(e, static_cast<uint64_t>(v.size()));
        for (const std::string& s : v) put_string(e, s);
        meta[key] = e;
    }
    void i32s(const std::string& key, const std::vector<int32_t>& v) {
        std::vector<uint8_t> e;
        put(e, static_cast<uint32_t>(eng::GgufType::Array));
        put(e, static_cast<uint32_t>(eng::GgufType::I32));
        put(e, static_cast<uint64_t>(v.size()));
        for (int32_t x : v) put(e, x);
        meta[key] = e;
    }

    // Gives the architecture another name.
    void rename(const std::string& from, const std::string& to) {
        std::map<std::string, std::vector<uint8_t>> all;
        for (const auto& [key, value] : meta) all[key.compare(0, from.size() + 1, from + ".") == 0 ? to + key.substr(from.size()) : key] = value;
        meta = std::move(all);
        str("general.architecture", to);
    }
    void rename_tensor(const std::string& from, const std::string& to) {
        tensors[to] = tensors.at(from);
        tensors.erase(from);
    }

    // Normally distributed values with the given spread around `mean`. Dimensions are in file order: [cols, rows].
    void random(const std::string& name, std::vector<uint64_t> dims, float spread, float mean = 0.0f) {
        std::normal_distribution<float> normal; // would refuse a spread of 0
        Tensor t;
        uint64_t n = 1;
        for (uint64_t d : dims) n *= d;
        for (uint64_t i = 0; i < n; ++i) put(t.data, normal(rng) * spread + mean);
        t.dims = std::move(dims);
        tensors[name] = std::move(t);
    }

    // Rewrites an F32 matrix as Q8_0.
    void quantize(const std::string& name) {
        Tensor& t = tensors.at(name);
        std::vector<float> f(t.data.size() / sizeof(float));
        std::memcpy(f.data(), t.data.data(), t.data.size());
        t.data.clear();
        t.type = static_cast<uint32_t>(eng::TensorType::Q8_0);
        for (size_t b = 0; b + 32 <= f.size(); b += 32) {
            float max = 1e-9f;
            for (size_t i = 0; i < 32; ++i) max = std::max(max, std::fabs(f[b + i]));
            eng::Q8Block block{};
            block.scale = eng::f32_to_f16(max / 127.0f);
            for (size_t i = 0; i < 32; ++i) block.qs[i] = static_cast<int8_t>(std::lround(f[b + i] * 127.0f / max));
            put(t.data, block);
        }
    }

    // Writes the file to a temporary place and returns its path.
    std::string write() const {
        std::vector<uint8_t> head = {'G', 'G', 'U', 'F'};
        std::vector<uint8_t> data;
        put(head, uint32_t{3});
        put(head, static_cast<uint64_t>(tensors.size()));
        put(head, static_cast<uint64_t>(meta.size()));
        for (const auto& [key, value] : meta) {
            put_string(head, key);
            head.insert(head.end(), value.begin(), value.end());
        }
        for (const auto& [name, t] : tensors) {
            put_string(head, name);
            put(head, static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) put(head, d);
            put(head, t.type);
            put(head, static_cast<uint64_t>(data.size()));
            data.insert(data.end(), t.data.begin(), t.data.end());
            data.resize((data.size() + 31) / 32 * 32);
        }
        head.resize((head.size() + 31) / 32 * 32);
        const std::string& path = temporary_path();
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(head.data()), static_cast<std::streamsize>(head.size()));
        out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        return path;
    }
};

constexpr uint32_t kVocab = 96;
constexpr uint32_t kEmbd = 64;
constexpr uint32_t kFf = 96;
constexpr uint32_t kHeads = 4;
constexpr uint32_t kKvHeads = 2;
constexpr uint32_t kHeadDim = 24;
constexpr uint32_t kMaxCtx = 128;

// Metadata, tokenizer and the tensors outside the layers.
inline File base(const std::string& arch, uint32_t layers) {
    File f;
    f.str("general.architecture", arch);
    const std::string a = arch + ".";
    f.u32(a + "block_count", layers);
    f.u32(a + "context_length", kMaxCtx);
    f.u32(a + "embedding_length", kEmbd);
    f.u32(a + "feed_forward_length", kFf);
    f.u32(a + "attention.head_count", kHeads);
    f.u32(a + "attention.head_count_kv", kKvHeads);
    f.u32(a + "attention.key_length", kHeadDim);
    f.f32(a + "attention.layer_norm_rms_epsilon", 0.01f);
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    for (uint32_t i = 0; i < kVocab; ++i) {
        tokens.push_back(i < 94 ? std::string(1, static_cast<char>('!' + i)) : "<|special" + std::to_string(i) + "|>");
        types.push_back(i < 94 ? 1 : 3); // normal or control
    }
    f.str("tokenizer.ggml.model", "gpt2");
    f.strings("tokenizer.ggml.tokens", tokens);
    f.i32s("tokenizer.ggml.token_type", types);
    f.strings("tokenizer.ggml.merges", {"a b", "t h"});
    f.u32("tokenizer.ggml.bos_token_id", 94);
    f.u32("tokenizer.ggml.eos_token_id", 95);
    f.random("token_embd.weight", {kEmbd, kVocab}, 1.0f);
    f.random("output.weight", {kEmbd, kVocab}, 0.25f);
    f.random("output_norm.weight", {kEmbd}, 0.2f, 1.0f);
    return f;
}

// A model of ordinary transformer layers: pre-norm attention and a gated feed-forward block.
inline File transformer(const std::string& arch, uint32_t layers) {
    File f = base(arch, layers);
    for (uint32_t i = 0; i < layers; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        f.random(b + "attn_norm.weight", {kEmbd}, 0.2f, 1.0f);
        f.random(b + "attn_q.weight", {kEmbd, kHeads * kHeadDim}, 0.2f);
        f.random(b + "attn_k.weight", {kEmbd, kKvHeads * kHeadDim}, 0.2f);
        f.random(b + "attn_v.weight", {kEmbd, kKvHeads * kHeadDim}, 0.12f);
        f.random(b + "attn_output.weight", {kHeads * kHeadDim, kEmbd}, 0.1f);
        f.random(b + "ffn_norm.weight", {kEmbd}, 0.2f, 1.0f);
        f.random(b + "ffn_gate.weight", {kEmbd, kFf}, 0.12f);
        f.random(b + "ffn_up.weight", {kEmbd, kFf}, 0.12f);
        f.random(b + "ffn_down.weight", {kFf, kEmbd}, 0.1f);
    }
    return f;
}

} // namespace tiny
