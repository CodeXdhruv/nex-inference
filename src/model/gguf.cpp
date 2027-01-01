#include "model/gguf.h"

#include "backend/backend.h"

#include <cstring>
#include <limits>
#include <type_traits>

namespace eng {

namespace {

struct Reader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;

    size_t remaining() const { return size - pos; }

    bool read_bytes(void* dst, size_t n) {
        if (n > remaining()) {
            return false;
        }
        if (n > 0) {
            std::memcpy(dst, data + pos, n);
            pos += n;
        }
        return true;
    }

    bool read_u8(uint8_t& out) { return read_bytes(&out, 1); }
    bool read_i8(int8_t& out) { return read_bytes(&out, 1); }
    bool read_u16(uint16_t& out) { return read_bytes(&out, 2); }
    bool read_i16(int16_t& out) { return read_bytes(&out, 2); }
    bool read_u32(uint32_t& out) { return read_bytes(&out, 4); }
    bool read_i32(int32_t& out) { return read_bytes(&out, 4); }
    bool read_u64(uint64_t& out) { return read_bytes(&out, 8); }
    bool read_i64(int64_t& out) { return read_bytes(&out, 8); }
    bool read_f32(float& out) { return read_bytes(&out, 4); }
    bool read_f64(double& out) { return read_bytes(&out, 8); }

    template <typename String> // std::string or std::string_view
    bool read_string(String& out, std::string& err) {
        uint64_t len = 0;
        if (!read_u64(len)) {
            err = "truncated string length";
            return false;
        }
        if (len > remaining()) {
            err = "string length exceeds file size";
            return false;
        }
        size_t n = static_cast<size_t>(len);
        out = String(reinterpret_cast<const char*>(data + pos), n);
        pos += n;
        return true;
    }
};

bool is_valid_gguf_type(uint32_t t) {
    return t <= static_cast<uint32_t>(GgufType::F64);
}

size_t gguf_scalar_size(GgufType t) {
    switch (t) {
        case GgufType::U8:
        case GgufType::I8:
        case GgufType::Bool:
            return 1;
        case GgufType::U16:
        case GgufType::I16:
            return 2;
        case GgufType::U32:
        case GgufType::I32:
        case GgufType::F32:
            return 4;
        case GgufType::U64:
        case GgufType::I64:
        case GgufType::F64:
            return 8;
        case GgufType::String:
        case GgufType::Array:
            return 0;
    }
    return 0;
}

bool read_value(Reader& r, GgufType type, GgufValue& out, std::string& err) {
    out.type = type;
    switch (type) {
        case GgufType::U8: {
            uint8_t v = 0;
            if (!r.read_u8(v)) {
                err = "truncated u8 value";
                return false;
            }
            out.data = v;
            return true;
        }
        case GgufType::I8: {
            int8_t v = 0;
            if (!r.read_i8(v)) {
                err = "truncated i8 value";
                return false;
            }
            out.data = v;
            return true;
        }
        case GgufType::U16: {
            uint16_t v = 0;
            if (!r.read_u16(v)) {
                err = "truncated u16 value";
                return false;
            }
            out.data = v;
            return true;
        }
        case GgufType::I16: {
            int16_t v = 0;
            if (!r.read_i16(v)) {
                err = "truncated i16 value";
                return false;
            }
            out.data = v;
            return true;
        }
        case GgufType::U32: {
            uint32_t v = 0;
            if (!r.read_u32(v)) {
                err = "truncated u32 value";
                return false;
            }
            out.data = v;
            return true;
        }
        case GgufType::I32: {
            int32_t v = 0;
            if (!r.read_i32(v)) {
                err = "truncated i32 value";
                return false;
            }
            out.data = v;
            return true;
        }
        case GgufType::F32: {
            float v = 0.0f;
            if (!r.read_f32(v)) {
                err = "truncated f32 value";
                return false;
            }
            out.data = v;
            return true;
        }
        case GgufType::Bool: {
            uint8_t v = 0;
            if (!r.read_u8(v)) {
                err = "truncated bool value";
                return false;
            }
            if (v > 1) {
                err = "invalid bool value";
                return false;
            }
            out.data = (v != 0);
            return true;
        }
        case GgufType::String: {
            std::string s;
            if (!r.read_string(s, err)) {
                return false;
            }
            out.data = std::move(s);
            return true;
        }
        case GgufType::Array: {
            uint32_t raw_elem_type = 0;
            uint64_t count = 0;
            if (!r.read_u32(raw_elem_type) || !r.read_u64(count)) {
                err = "truncated array header";
                return false;
            }
            if (!is_valid_gguf_type(raw_elem_type)) {
                err = "invalid array element type";
                return false;
            }
            GgufType elem_type = static_cast<GgufType>(raw_elem_type);
            if (elem_type == GgufType::Array) {
                err = "nested arrays are not supported";
                return false;
            }

            GgufArray arr;
            arr.elem_type = elem_type;
            arr.count = count;

            if (elem_type == GgufType::String) {
                if (count > r.remaining() / 8) {
                    err = "string array count exceeds file size";
                    return false;
                }
                arr.strings.reserve(static_cast<size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    std::string_view s;
                    if (!r.read_string(s, err)) {
                        return false;
                    }
                    arr.strings.push_back(s);
                }
            } else {
                size_t elem_size = gguf_scalar_size(elem_type);
                if (elem_size == 0 || count > r.remaining() / elem_size) {
                    err = "array byte size exceeds file size";
                    return false;
                }
                size_t nbytes = static_cast<size_t>(count) * elem_size;
                arr.raw.resize(nbytes);
                if (nbytes > 0 && !r.read_bytes(arr.raw.data(), nbytes)) {
                    err = "truncated array payload";
                    return false;
                }
            }

            out.data = std::move(arr);
            return true;
        }
        case GgufType::U64: {
            uint64_t v = 0;
            if (!r.read_u64(v)) {
                err = "truncated u64 value";
                return false;
            }
            out.data = v;
            return true;
        }
        case GgufType::I64: {
            int64_t v = 0;
            if (!r.read_i64(v)) {
                err = "truncated i64 value";
                return false;
            }
            out.data = v;
            return true;
        }
        case GgufType::F64: {
            double v = 0.0;
            if (!r.read_f64(v)) {
                err = "truncated f64 value";
                return false;
            }
            out.data = v;
            return true;
        }
    }
    err = "unknown gguf value type";
    return false;
}

} // namespace

bool GgufValue::as_u32(uint32_t& out) const {
    if (const auto* v = std::get_if<uint32_t>(&data)) {
        out = *v;
        return true;
    }
    if (const auto* v = std::get_if<uint64_t>(&data)) {
        if (*v <= std::numeric_limits<uint32_t>::max()) {
            out = static_cast<uint32_t>(*v);
            return true;
        }
        return false;
    }
    if (const auto* v = std::get_if<uint16_t>(&data)) {
        out = *v;
        return true;
    }
    if (const auto* v = std::get_if<uint8_t>(&data)) {
        out = *v;
        return true;
    }
    return false;
}

bool GgufValue::as_u64(uint64_t& out) const {
    if (const auto* v = std::get_if<uint64_t>(&data)) {
        out = *v;
        return true;
    }
    if (const auto* v = std::get_if<uint32_t>(&data)) {
        out = *v;
        return true;
    }
    if (const auto* v = std::get_if<uint16_t>(&data)) {
        out = *v;
        return true;
    }
    if (const auto* v = std::get_if<uint8_t>(&data)) {
        out = *v;
        return true;
    }
    return false;
}

bool GgufValue::as_f32(float& out) const {
    return std::visit([&](const auto& v) {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool>) {
            out = static_cast<float>(v);
            return true;
        }
        return false;
    }, data);
}

bool GgufValue::as_str(std::string& out) const {
    if (const auto* v = std::get_if<std::string>(&data)) {
        out = *v;
        return true;
    }
    return false;
}

const GgufValue* GgufFile::get_kv(const std::string& key) const {
    auto it = kv_index.find(key);
    if (it == kv_index.end()) {
        return nullptr;
    }
    return &kv_list[it->second].second;
}

const GgufTensorInfo* GgufFile::get_tensor(const std::string& name) const {
    auto it = tensor_index.find(name);
    if (it == tensor_index.end()) {
        return nullptr;
    }
    return &tensors[it->second];
}

bool parse_gguf(const uint8_t* data, size_t size, GgufFile& out, std::string& err) {
    out = GgufFile{};

    if (data == nullptr || size < 24) {
        err = "file too small to contain gguf header";
        return false;
    }

    Reader r{data, size, 0};

    uint8_t magic[4] = {};
    if (!r.read_bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        err = "invalid gguf magic";
        return false;
    }

    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    if (!r.read_u32(version) || !r.read_u64(tensor_count) || !r.read_u64(kv_count)) {
        err = "truncated gguf header";
        return false;
    }

    // 3 only added files in big-endian order, which read as another number here. 1 had shorter counts.
    if (version != 3 && version != 2) {
        err = "unsupported gguf version: expected 2 or 3";
        return false;
    }
    out.version = version;

    // Minimum bytes per KV: 8 (key len) + 4 (value type) = 12.
    if (kv_count > r.remaining() / 12) {
        err = "kv_count exceeds file size";
        return false;
    }
    out.kv_list.reserve(static_cast<size_t>(kv_count));
    out.kv_index.reserve(static_cast<size_t>(kv_count));

    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        if (!r.read_string(key, err)) {
            return false;
        }
        uint32_t raw_type = 0;
        if (!r.read_u32(raw_type)) {
            err = "truncated kv value type";
            return false;
        }
        if (!is_valid_gguf_type(raw_type)) {
            err = "invalid kv value type";
            return false;
        }
        GgufValue val;
        if (!read_value(r, static_cast<GgufType>(raw_type), val, err)) {
            return false;
        }
        if (out.kv_index.find(key) != out.kv_index.end()) {
            err = "duplicate kv key: " + key;
            return false;
        }
        size_t idx = out.kv_list.size();
        out.kv_list.emplace_back(std::move(key), std::move(val));
        out.kv_index.emplace(out.kv_list[idx].first, idx);
    }

    // Alignment defaults to 32; override if general.alignment is present.
    out.alignment = 32;
    if (const GgufValue* align_kv = out.get_kv("general.alignment")) {
        uint64_t align_val = 0;
        if (!align_kv->as_u64(align_val) || align_val == 0 ||
            (align_val & (align_val - 1)) != 0) {
            err = "invalid general.alignment: must be a positive power of 2";
            return false;
        }
        out.alignment = align_val;
    }

    // Minimum bytes per tensor info: 8 (name len) + 4 (n_dims) + 4 (type) + 8 (offset) = 24.
    if (tensor_count > r.remaining() / 24) {
        err = "tensor_count exceeds file size";
        return false;
    }
    out.tensors.reserve(static_cast<size_t>(tensor_count));
    out.tensor_index.reserve(static_cast<size_t>(tensor_count));

    for (uint64_t i = 0; i < tensor_count; ++i) {
        GgufTensorInfo info;
        if (!r.read_string(info.name, err)) {
            return false;
        }
        uint32_t n_dims = 0;
        if (!r.read_u32(n_dims)) {
            err = "truncated tensor n_dims";
            return false;
        }
        if (n_dims == 0 || n_dims > 4) {
            err = "invalid tensor n_dims (expected 1..4)";
            return false;
        }
        info.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!r.read_u64(info.dims[d])) {
                err = "truncated tensor dimension";
                return false;
            }
            if (info.dims[d] == 0) {
                err = "tensor dimension must be > 0";
                return false;
            }
        }
        if (!r.read_u32(info.type) || !r.read_u64(info.offset)) {
            err = "truncated tensor type or offset";
            return false;
        }
        if (out.tensor_index.find(info.name) != out.tensor_index.end()) {
            err = "duplicate tensor name: " + info.name;
            return false;
        }
        size_t idx = out.tensors.size();
        out.tensors.push_back(std::move(info));
        out.tensor_index.emplace(out.tensors[idx].name, idx);
    }

    // Align tensor data start to out.alignment (overflow-safe).
    uint64_t pos = static_cast<uint64_t>(r.pos);
    uint64_t rem = pos % out.alignment;
    uint64_t pad = (rem == 0) ? 0 : (out.alignment - rem);
    if (pad > static_cast<uint64_t>(size) - pos) {
        err = "aligned data offset exceeds file size";
        return false;
    }
    out.data_offset = pos + pad;

    uint64_t data_size = static_cast<uint64_t>(size) - out.data_offset;
    uint64_t unclaimed = data_size; // tensors share no bytes, or a small file could describe a huge model
    for (const GgufTensorInfo& t : out.tensors) {
        if (t.offset > data_size) {
            err = "tensor offset exceeds file size: " + t.name;
            return false;
        }
        if (const TypeInfo* known = type_info(t.type)) {
            uint64_t cols = t.dims[0];
            uint64_t rows = 1;
            for (size_t d = 1; d < t.dims.size(); ++d) {
                if (t.dims[d] > std::numeric_limits<uint64_t>::max() / rows) {
                    err = "tensor element count overflow: " + t.name;
                    return false;
                }
                rows *= t.dims[d];
            }
            size_t total_bytes = tensor_total_bytes(known->type, cols, rows);
            if (total_bytes == 0 || static_cast<uint64_t>(total_bytes) > data_size - t.offset) {
                err = "tensor data out of bounds: " + t.name;
                return false;
            }
            if (total_bytes > unclaimed) {
                err = "tensors overlap: " + t.name;
                return false;
            }
            unclaimed -= total_bytes;
        }
    }

    return true;
}

const char* gguf_type_name(GgufType t) {
    switch (t) {
        case GgufType::U8: return "u8";
        case GgufType::I8: return "i8";
        case GgufType::U16: return "u16";
        case GgufType::I16: return "i16";
        case GgufType::U32: return "u32";
        case GgufType::I32: return "i32";
        case GgufType::F32: return "f32";
        case GgufType::Bool: return "bool";
        case GgufType::String: return "string";
        case GgufType::Array: return "array";
        case GgufType::U64: return "u64";
        case GgufType::I64: return "i64";
        case GgufType::F64: return "f64";
    }
    return "unknown";
}

const char* ggml_type_name(uint32_t t) {
    switch (t) {
        case 0: return "F32";
        case 1: return "F16";
        case 2: return "Q4_0";
        case 3: return "Q4_1";
        case 6: return "Q5_0";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 9: return "Q8_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 15: return "Q8_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 19: return "IQ1_S";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 24: return "I8";
        case 25: return "I16";
        case 26: return "I32";
        case 27: return "I64";
        case 28: return "F64";
        case 29: return "IQ1_M";
        case 30: return "BF16";
        case 34: return "TQ1_0";
        case 35: return "TQ2_0";
        case 39: return "MXFP4";
        default: return "UNKNOWN";
    }
}

} // namespace eng
