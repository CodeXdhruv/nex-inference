#include "model/loader.h"

#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace eng {

namespace {

std::string shape_text(const std::vector<uint64_t>& dims) {
    std::string s = "[";
    for (size_t i = 0; i < dims.size(); ++i) {
        s += (i != 0 ? ", " : "") + std::to_string(dims[i]);
    }
    return s + "]";
}

} // namespace

void* PackedStore::add(size_t bytes) {
    blocks_.emplace_back(new uint8_t[bytes + 63]); // not zeroed: pack fills it
    const uintptr_t p = reinterpret_cast<uintptr_t>(blocks_.back().get());
    return blocks_.back().get() + ((64 - p % 64) % 64);
}

Loader::Loader(const GgufFile& gguf, const uint8_t* file, const BackendOps* backend, PackedStore& store, std::string prefix)
    : gguf_(gguf), data_(file + gguf.data_offset), backend_(backend), store_(store), prefix_(std::move(prefix)),
      used_(gguf.tensors.size(), false) {}

void Loader::fail(std::initializer_list<std::string_view> parts) {
    if (error_.empty()) {
        for (std::string_view p : parts) {
            error_ += p;
        }
    }
}

uint32_t Loader::u32(const char* key) {
    if (!has_key(key)) {
        fail({"missing metadata key: ", prefix_, key});
    }
    return u32(key, 0);
}

uint32_t Loader::u32(const char* key, uint32_t fallback) {
    const GgufValue* v = find(key);
    uint32_t out = fallback;
    if (v != nullptr && !v->as_u32(out)) {
        fail({prefix_, key, " is not an unsigned integer"});
        return fallback;
    }
    return out;
}

float Loader::f32(const char* key, float fallback) {
    const GgufValue* v = find(key);
    float out = fallback;
    if (v != nullptr && (!v->as_f32(out) || !std::isfinite(out))) {
        fail({prefix_, key, " is not a finite float"});
        return fallback;
    }
    return out;
}

bool Loader::flag(const char* key, bool fallback) {
    const GgufValue* v = find(key);
    if (v == nullptr) {
        return fallback;
    }
    if (v->type != GgufType::Bool) {
        fail({prefix_, key, " is not a bool"});
        return fallback;
    }
    return std::get<bool>(v->data);
}

std::string Loader::str(const char* key, const char* fallback) {
    const GgufValue* v = find(key);
    std::string out = fallback;
    if (v != nullptr && !v->as_str(out)) {
        fail({prefix_, key, " is not a string"});
    }
    return out;
}

std::vector<uint32_t> Loader::list(const char* key, uint32_t n, uint32_t fallback) {
    const GgufValue* v = find(key);
    if (v == nullptr) {
        return std::vector<uint32_t>(n, fallback);
    }
    if (v->type != GgufType::Array) {
        const uint32_t one = v->type == GgufType::Bool ? flag(key, false) : u32(key, fallback);
        return std::vector<uint32_t>(n, one);
    }
    const GgufArray& a = std::get<GgufArray>(v->data);
    const bool bytes = a.elem_type == GgufType::Bool;
    if ((!bytes && a.elem_type != GgufType::U32 && a.elem_type != GgufType::I32) || a.count < n) {
        fail({prefix_, key, " must have an integer or bool for every layer"});
        return std::vector<uint32_t>(n, fallback);
    }
    std::vector<uint32_t> out(n);
    for (uint32_t i = 0; i < n; ++i) {
        if (bytes) {
            out[i] = a.raw[i] != 0;
        } else {
            std::memcpy(&out[i], a.raw.data() + 4 * static_cast<size_t>(i), 4);
            if (a.elem_type == GgufType::I32 && out[i] > INT32_MAX) {
                fail({prefix_, key, " has a negative value"});
            }
        }
    }
    return out;
}

float Loader::layer_f32(const char* key, uint32_t i) {
    if (!has_key(key) && gguf_.get_kv(key) == nullptr) {
        fail({"missing metadata key: ", key});
    }
    return layer_f32(key, i, 0.0f);
}

float Loader::layer_f32(const char* key, uint32_t i, float fallback) {
    const GgufValue* v = has_key(key) ? find(key) : gguf_.get_kv(key);
    float out = fallback;
    if (v == nullptr) {
        return out;
    }
    if (v->type != GgufType::Array) {
        if (!v->as_f32(out)) {
            fail({key, " is not a float"});
        }
    } else {
        const GgufArray& a = std::get<GgufArray>(v->data);
        if (a.elem_type != GgufType::F32 || a.count <= i) {
            fail({key, " must have a float for every layer"});
            return fallback;
        }
        std::memcpy(&out, a.raw.data() + 4 * static_cast<size_t>(i), 4);
    }
    if (!std::isfinite(out)) {
        fail({key, " is not finite"});
    }
    return out;
}

Tensor Loader::take(const char* base, const char* suffix, uint64_t cols, uint64_t rows, Need need) {
    if (!ok()) {
        return {};
    }
    const std::string name = scope_ + base + suffix;
    const GgufTensorInfo* info = gguf_.get_tensor(name);
    if (info == nullptr) {
        if (need == Required) {
            fail({"missing tensor: ", name});
        }
        return {};
    }
    used_[static_cast<size_t>(info - gguf_.tensors.data())] = true;

    const TypeInfo* type = type_info(info->type);
    if (type == nullptr) {
        fail({"tensor ", name, " has unsupported type ", ggml_type_name(info->type)});
        return {};
    }
    // parse_gguf has checked that the data lies inside the file and that this product does not overflow.
    uint64_t file_rows = 1;
    for (size_t d = 1; d < info->dims.size(); ++d) {
        file_rows *= info->dims[d];
    }
    if (info->dims[0] != cols || file_rows != rows || cols > INT_MAX || rows > INT_MAX) {
        const std::vector<uint64_t> expected = rows == 1 ? std::vector<uint64_t>{cols} : std::vector<uint64_t>{cols, rows};
        fail({"tensor ", name, " has shape ", shape_text(info->dims), ", expected ", shape_text(expected)});
        return {};
    }
    const uint8_t* data = data_ + info->offset;
    if (reinterpret_cast<uintptr_t>(data) % sizeof(float) != 0) {
        fail({"tensor ", name, " is not aligned"});
        return {};
    }
    return Tensor{data, type->type, cols, rows};
}

uint64_t Loader::rows_in_file(const char* name) const {
    const GgufTensorInfo* info = gguf_.get_tensor(scope_ + name);
    return info == nullptr ? 0 : info->dims.size() > 1 ? info->dims[1] : 1;
}

Tensor Loader::tensor(const char* name, uint64_t cols, uint64_t rows, Need need) {
    return take(name, "", cols, rows, need);
}

Weight Loader::weight(const char* name, uint64_t cols, uint64_t rows, Need need) {
    return weight(name, cols, rows, 0, rows, need);
}

Weight Loader::weight(const char* name, uint64_t cols, uint64_t rows, uint64_t first, uint64_t count, Need need, bool split) {
    Weight w;
    w.t = take(name, ".weight", cols, rows, need);
    if (!w) {
        return w;
    }
    // The bias of a tensor that holds equal matrices one behind the other may be [count, matrices].
    const GgufTensorInfo* bias = gguf_.get_tensor(scope_ + name + ".bias");
    const bool each = bias != nullptr && bias->dims.size() == 2;
    w.bias = take_floats(name, ".bias", each ? count : rows, each ? rows / count : 1, Optional);
    if (w.bias != nullptr) {
        w.bias += first;
    }
    w.t.data = w.t.row(first);
    w.t.rows = count;
    w.t.split = split && w.t.type == TensorType::Q8_0;
    if (backend_->pack_bytes != nullptr) {
        if (const size_t bytes = backend_->pack_bytes(&w.t)) {
            void* p = store_.add(bytes);
            backend_->pack(&w.t, p);
            w.packed = p;
        }
    }
    return w;
}

const float* Loader::take_floats(const char* name, const char* suffix, uint64_t cols, uint64_t rows, Need need) {
    const Tensor t = take(name, suffix, cols, rows, need);
    if (t.data != nullptr && t.type != TensorType::F32) {
        fail({"tensor ", scope_, name, suffix, " must be F32"});
        return nullptr;
    }
    return static_cast<const float*>(t.data);
}

const float* Loader::floats(const char* name, uint64_t count, Need need) {
    return take_floats(name, "", count, 1, need);
}

const float* Loader::transposed(const char* name, uint64_t cols, uint64_t rows, uint64_t first, uint64_t count) {
    const Tensor t = take(name, "", cols, rows, Required);
    if (t.data == nullptr) {
        return nullptr;
    }
    float* out = static_cast<float*>(store_.add(static_cast<size_t>(cols * count) * sizeof(float)));
    std::vector<float> row(cols);
    for (uint64_t r = 0; r < count; ++r) {
        dequantize_row(t.type, t.row(first + r), cols, row.data());
        for (uint64_t c = 0; c < cols; ++c) {
            out[c * count + r] = row[c];
        }
    }
    return out;
}

Norm Loader::norm(const char* name, uint64_t n, Need need, uint64_t copies) {
    Norm norm;
    norm.w = take_floats(name, ".weight", n, copies, need);
    if (norm) {
        norm.b = copies == 1 ? take_floats(name, ".bias", n, 1, Optional) : nullptr;
        norm.n = static_cast<int>(n);
        norm.eps = norm_eps_;
        norm.center = layer_norm_;
    }
    return norm;
}

Norm Loader::scaled_norm(const float* values, uint64_t n, float factor) {
    Norm norm;
    if (!ok()) {
        return norm;
    }
    float* w = static_cast<float*>(store_.add(static_cast<size_t>(n) * sizeof(float)));
    for (uint64_t i = 0; i < n; ++i) {
        w[i] = factor * (values != nullptr ? values[i] : 1.0f);
    }
    norm.w = w;
    norm.n = static_cast<int>(n);
    norm.eps = norm_eps_;
    return norm;
}

void Loader::set_norm(bool layer_norm, float eps) {
    layer_norm_ = layer_norm;
    norm_eps_ = eps;
}

void Loader::check_all_used(uint32_t first_unused, uint32_t n_unused) {
    for (size_t i = 0; i < used_.size() && ok(); ++i) {
        const std::string& name = gguf_.tensors[i].name;
        const unsigned long layer = name.compare(0, 4, "blk.") == 0 ? std::strtoul(name.c_str() + 4, nullptr, 10) : 0;
        const bool vision = name.compare(0, 2, "v.") == 0 || name.compare(0, 3, "mm.") == 0;
        if (!used_[i] && !vision && (layer < first_unused || layer - first_unused >= n_unused)) {
            fail({"tensor ", name, " is not part of a model of this architecture"});
        }
    }
}

} // namespace eng
