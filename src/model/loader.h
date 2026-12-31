// Checked access to a GGUF file while a model is being built. Nothing from the file is used before it has
// gone through here: keys have the expected type and tensors the expected shape, or loading fails.
#pragma once

#include "backend/backend.h"
#include "model/gguf.h"
#include "ops/op.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace eng {

// Memory for repacked weights, 64-byte aligned.
class PackedStore {
public:
    void* add(size_t bytes);

private:
    std::vector<std::unique_ptr<uint8_t[]>> blocks_;
};

// The first problem is kept in error() and makes every later call return a harmless default, so callers
// check ok() once per group of calls: before dividing by a value or allocating with it, and at the end.
class Loader {
public:
    Loader(const GgufFile& gguf, const uint8_t* file, const BackendOps* backend, PackedStore& store, std::string prefix);

    bool ok() const { return error_.empty(); }
    const std::string& error() const { return error_; }
    void fail(const std::string& message);

    // Metadata of the architecture; keys are given without the "<arch>." prefix.
    bool has_key(const char* key) const { return find(key) != nullptr; }
    bool is_array(const char* key) const { return has_key(key) && find(key)->type == GgufType::Array; }
    uint32_t u32(const char* key);
    uint32_t u32(const char* key, uint32_t fallback);
    float f32(const char* key, float fallback); // must be finite
    bool flag(const char* key, bool fallback);
    std::string str(const char* key, const char* fallback);
    // One value per layer. The file may hold a single number or bool for all, or an array with at least n.
    std::vector<uint32_t> per_layer(const char* key, uint32_t n, uint32_t fallback);

    enum Need { Required, Optional };
    bool has_tensor(const std::string& name) const { return gguf_.get_tensor(name) != nullptr; }

    // The one place where tensors are taken from the file. It must have exactly [cols, rows] values (rows may
    // span several dimensions). A missing optional tensor gives data == nullptr.
    Tensor tensor(const std::string& name, uint64_t cols, uint64_t rows, Need need = Required);

    // name.weight with name.bias if there is one, as a matmul operand. For a tensor that fuses several
    // matrices, first and count select the rows of one of them.
    Weight weight(const std::string& name, uint64_t cols, uint64_t rows, Need need = Required);
    Weight weight(const std::string& name, uint64_t cols, uint64_t rows, uint64_t first, uint64_t count, Need need = Required);

    // `count` floats, or nullptr if the tensor is optional and missing.
    const float* floats(const std::string& name, uint64_t count, Need need = Required);

    // name.weight and, if present, name.bias of n values.
    Norm norm(const std::string& name, uint64_t n, Need need = Required);
    void set_norm(bool layer_norm, float eps);

    // Fails if the file has a tensor that nobody asked for: the model would silently compute something else.
    // Layers [first_unused, first_unused + n_unused) and the vision part of a multimodal file are fine.
    void check_all_used(uint32_t first_unused, uint32_t n_unused);

private:
    const GgufValue* find(const std::string& key) const { return gguf_.get_kv(prefix_ + key); }
    std::string message(const std::string& key, const char* problem) const { return prefix_ + key + problem; }

    const GgufFile& gguf_;
    const uint8_t* data_;
    const BackendOps* backend_;
    PackedStore& store_;
    std::string prefix_;
    std::string error_;
    std::vector<bool> used_;
    bool layer_norm_ = false;
    float norm_eps_ = 0.0f;
};

} // namespace eng
