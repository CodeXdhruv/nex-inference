#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace eng {

enum class GgufType : uint32_t {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
};

struct GgufValue;

struct GgufArray {
    GgufType elem_type = GgufType::U8;
    std::vector<uint8_t> raw;        // for fixed-size scalar types
    std::vector<std::string_view> strings; // for GgufType::String; they point into the parsed buffer
    uint64_t count = 0;
};

struct GgufValue {
    GgufType type = GgufType::U8;
    std::variant<
        uint8_t, int8_t, uint16_t, int16_t,
        uint32_t, int32_t, float, bool,
        std::string, GgufArray,
        uint64_t, int64_t, double
    > data;

    bool as_u32(uint32_t& out) const;
    bool as_u64(uint64_t& out) const;
    bool as_f32(float& out) const; // any number
    bool as_str(std::string& out) const;
};

struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims; // dims[0] is contiguous row length
    uint32_t type = 0;
    uint64_t offset = 0;        // relative to GgufFile::data_offset
};

struct GgufFile {
    uint32_t version = 0;
    uint64_t alignment = 32;
    uint64_t data_offset = 0;
    std::vector<std::pair<std::string, GgufValue>> kv_list;
    std::unordered_map<std::string, size_t> kv_index;
    std::vector<GgufTensorInfo> tensors;
    std::unordered_map<std::string, size_t> tensor_index;

    const GgufValue* get_kv(const std::string& key) const;
    const GgufTensorInfo* get_tensor(const std::string& name) const;
};

// Parse GGUF v2 or v3 header, metadata, and tensor table from an in-memory buffer.
// Validates every length, count, offset, alignment, and multiplication against `size`.
bool parse_gguf(const uint8_t* data, size_t size, GgufFile& out, std::string& err);

const char* gguf_type_name(GgufType t);
const char* ggml_type_name(uint32_t t);

} // namespace eng
