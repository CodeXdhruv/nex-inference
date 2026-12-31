// Checked access to a GGUF file while a model is being built. Nothing from the file is used before it has
// gone through here: keys have the expected type and tensors the expected shape, or loading fails.
#pragma once

#include "backend/backend.h"
#include "model/gguf.h"
#include "ops/op.h"
#include "platform/platform.h"

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace eng {

// Memory for repacked weights. The matrices of a model lie close together in large pages.
class PackedStore {
public:
    // 64-byte aligned.
    void* add(size_t bytes);

private:
    struct Free {
        size_t size;
        void operator()(uint8_t* p) const { platform::free_pages(p, size); }
    };
    std::vector<std::unique_ptr<uint8_t, Free>> chunks_;
    size_t used_ = 0; // of the last chunk
};

// The first problem is kept in error() and makes every later call return a harmless default, so callers
// check ok() once per group of calls: before dividing by a value or allocating with it, and at the end.
class Loader {
public:
    Loader(const GgufFile& gguf, const uint8_t* file, const BackendOps* backend, PackedStore& store, std::string prefix);

    bool ok() const { return error_.empty(); }
    const std::string& error() const { return error_; }
    // Records the parts, joined, as the error unless there is one already.
    void fail(std::initializer_list<std::string_view> parts);
    void fail(std::string_view message) { fail({message}); }

    // Metadata of the architecture; keys are given without the "<arch>." prefix.
    bool has_key(const char* key) const { return find(key) != nullptr; }
    bool is_array(const char* key) const { return has_key(key) && find(key)->type == GgufType::Array; }
    uint32_t u32(const char* key);
    uint32_t u32(const char* key, uint32_t fallback);
    float f32(const char* key, float fallback); // must be finite
    bool flag(const char* key, bool fallback);
    std::string str(const char* key, const char* fallback);
    // n numbers or bools, usually one per layer. The file may hold a single one for all or an array with at least n.
    std::vector<uint32_t> list(const char* key, uint32_t n, uint32_t fallback);

    // The entry for layer i, or the single value for all. Tried without the prefix too, which a few keys lack.
    float layer_f32(const char* key, uint32_t i);
    float layer_f32(const char* key, uint32_t i, float fallback);

    // Tensors. Names are relative to a layer after enter_layer(i): "attn_q" is then "blk.<i>.attn_q".
    enum Need { Required, Optional };
    void enter_layer(uint32_t i) { scope_ = "blk." + std::to_string(i) + "."; }
    bool has_tensor(const char* name) const { return gguf_.get_tensor(scope_ + name) != nullptr; }
    // Rows the file claims for a tensor, 0 if it is missing. Only for choosing between known layouts.
    uint64_t rows_in_file(const char* name) const;

    // The one place where tensors are taken from the file. It must have exactly [cols, rows] values (rows may
    // span several dimensions). A missing optional tensor gives data == nullptr.
    Tensor tensor(const char* name, uint64_t cols, uint64_t rows, Need need = Required);

    // How many bytes of matrices may be repacked, and whether experts may be, which are not all used for every
    // token. Everything may, until this is called. What is over the limit is used as it is in the file.
    void limit_packing(uint64_t bytes, bool experts) {
        may_pack_ = bytes;
        pack_experts_ = experts;
    }

    // name.weight with name.bias if there is one, as a matmul operand. For a tensor that fuses several
    // matrices, first and count select the rows of one of them. If the backend repacks the matrix, the copy
    // is filled in by pack_weights().
    Weight weight(const char* name, uint64_t cols, uint64_t rows, Need need = Required);
    Weight weight(const char* name, uint64_t cols, uint64_t rows, uint64_t first, uint64_t count, Need need = Required,
                  bool split = false); // see Tensor::split

    // `count` floats, or nullptr if the tensor is optional and missing.
    const float* floats(const char* name, uint64_t count, Need need = Required);

    // Rows [first, first + count) of a matrix as floats, column after column: [cols][count].
    const float* transposed(const char* name, uint64_t cols, uint64_t rows, uint64_t first, uint64_t count);

    // name.weight and, if present, name.bias of n values. `copies` > 1: that many weights one after the other.
    Norm norm(const char* name, uint64_t n, Need need = Required, uint64_t copies = 1);
    // An RMS norm whose weight is factor * values[i], or just factor without values.
    Norm scaled_norm(const float* values, uint64_t n, float factor);
    void set_norm(bool layer_norm, float eps);

    // Fails if the file has a tensor that nobody asked for: the model would silently compute something else.
    // Layers [first_unused, first_unused + n_unused) and the vision part of a multimodal file are fine.
    void check_all_used(uint32_t first_unused, uint32_t n_unused);

    // Call last, when nothing has failed: repacks the weights on several threads. The pages of the file that
    // held them are given back on the way, so the weights are never in memory twice.
    void pack_weights();

private:
    const GgufValue* find(const char* key) const { return gguf_.get_kv(prefix_ + key); }
    // The tensor called scope + name + suffix.
    Tensor take(const char* name, const char* suffix, uint64_t cols, uint64_t rows, Need need);
    const float* take_floats(const char* name, const char* suffix, uint64_t cols, uint64_t rows, Need need);

    const GgufFile& gguf_;
    const uint8_t* data_;
    const BackendOps* backend_;
    PackedStore& store_;
    std::string prefix_; // of metadata
    std::string scope_;  // of tensors
    std::string error_;
    std::vector<bool> used_;
    struct Packing {
        Tensor from;
        void* to;
    };
    std::vector<Packing> packings_;
    uint64_t may_pack_ = UINT64_MAX;
    bool pack_experts_ = true;
    bool layer_norm_ = false;
    float norm_eps_ = 0.0f;
};

} // namespace eng
