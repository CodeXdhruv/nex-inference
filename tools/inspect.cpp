#include "model/gguf.h"
#include "platform/platform.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string>

namespace {

void print_usage(const char* prog) {
    std::fprintf(stderr, "Usage: %s <model.gguf>\n", prog);
}

void print_array_elem(const eng::GgufArray& arr, size_t idx) {
    switch (arr.elem_type) {
        case eng::GgufType::U8: {
            uint8_t v = arr.raw[idx];
            std::printf("%u", static_cast<unsigned>(v));
            break;
        }
        case eng::GgufType::I8: {
            int8_t v = 0;
            std::memcpy(&v, arr.raw.data() + idx, 1);
            std::printf("%d", static_cast<int>(v));
            break;
        }
        case eng::GgufType::U16: {
            uint16_t v = 0;
            std::memcpy(&v, arr.raw.data() + idx * 2, 2);
            std::printf("%u", static_cast<unsigned>(v));
            break;
        }
        case eng::GgufType::I16: {
            int16_t v = 0;
            std::memcpy(&v, arr.raw.data() + idx * 2, 2);
            std::printf("%d", static_cast<int>(v));
            break;
        }
        case eng::GgufType::U32: {
            uint32_t v = 0;
            std::memcpy(&v, arr.raw.data() + idx * 4, 4);
            std::printf("%" PRIu32, v);
            break;
        }
        case eng::GgufType::I32: {
            int32_t v = 0;
            std::memcpy(&v, arr.raw.data() + idx * 4, 4);
            std::printf("%" PRId32, v);
            break;
        }
        case eng::GgufType::F32: {
            float v = 0.0f;
            std::memcpy(&v, arr.raw.data() + idx * 4, 4);
            std::printf("%g", static_cast<double>(v));
            break;
        }
        case eng::GgufType::Bool: {
            std::printf("%s", arr.raw[idx] != 0 ? "true" : "false");
            break;
        }
        case eng::GgufType::String: {
            std::printf("\"%.*s\"", static_cast<int>(arr.strings[idx].size()), arr.strings[idx].data());
            break;
        }
        case eng::GgufType::U64: {
            uint64_t v = 0;
            std::memcpy(&v, arr.raw.data() + idx * 8, 8);
            std::printf("%" PRIu64, v);
            break;
        }
        case eng::GgufType::I64: {
            int64_t v = 0;
            std::memcpy(&v, arr.raw.data() + idx * 8, 8);
            std::printf("%" PRId64, v);
            break;
        }
        case eng::GgufType::F64: {
            double v = 0.0;
            std::memcpy(&v, arr.raw.data() + idx * 8, 8);
            std::printf("%g", v);
            break;
        }
        case eng::GgufType::Array:
            std::printf("<nested>");
            break;
    }
}

void print_value(const eng::GgufValue& val) {
    switch (val.type) {
        case eng::GgufType::U8:
            std::printf("%u", static_cast<unsigned>(std::get<uint8_t>(val.data)));
            break;
        case eng::GgufType::I8:
            std::printf("%d", static_cast<int>(std::get<int8_t>(val.data)));
            break;
        case eng::GgufType::U16:
            std::printf("%u", static_cast<unsigned>(std::get<uint16_t>(val.data)));
            break;
        case eng::GgufType::I16:
            std::printf("%d", static_cast<int>(std::get<int16_t>(val.data)));
            break;
        case eng::GgufType::U32:
            std::printf("%" PRIu32, std::get<uint32_t>(val.data));
            break;
        case eng::GgufType::I32:
            std::printf("%" PRId32, std::get<int32_t>(val.data));
            break;
        case eng::GgufType::F32:
            std::printf("%g", static_cast<double>(std::get<float>(val.data)));
            break;
        case eng::GgufType::Bool:
            std::printf("%s", std::get<bool>(val.data) ? "true" : "false");
            break;
        case eng::GgufType::String:
            std::printf("\"%s\"", std::get<std::string>(val.data).c_str());
            break;
        case eng::GgufType::U64:
            std::printf("%" PRIu64, std::get<uint64_t>(val.data));
            break;
        case eng::GgufType::I64:
            std::printf("%" PRId64, std::get<int64_t>(val.data));
            break;
        case eng::GgufType::F64:
            std::printf("%g", std::get<double>(val.data));
            break;
        case eng::GgufType::Array: {
            const auto& arr = std::get<eng::GgufArray>(val.data);
            constexpr size_t kMaxShow = 8;
            size_t show = arr.count < kMaxShow ? static_cast<size_t>(arr.count) : kMaxShow;
            std::printf("%s[%" PRIu64 "] { ", eng::gguf_type_name(arr.elem_type), arr.count);
            for (size_t i = 0; i < show; ++i) {
                if (i > 0) {
                    std::printf(", ");
                }
                print_array_elem(arr, i);
            }
            if (arr.count > kMaxShow) {
                std::printf(", ... (%" PRIu64 " total)", arr.count);
            }
            std::printf(" }");
            break;
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && (std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0)) {
        print_usage(argv[0]);
        return 0;
    }

    if (argc != 2) {
        print_usage(argv[0]);
        return 1;
    }

    eng::platform::MappedFile file;
    std::string err;
    if (!eng::platform::map_file_readonly(argv[1], file, err)) {
        std::fprintf(stderr, "error: failed to open '%s': %s\n", argv[1], err.c_str());
        return 1;
    }

    eng::GgufFile gguf;
    if (!eng::parse_gguf(file.data, file.size, gguf, err)) {
        std::fprintf(stderr, "error: failed to parse '%s': %s\n", argv[1], err.c_str());
        return 1;
    }

    std::printf("GGUF version: %" PRIu32 "\n", gguf.version);
    std::printf("Alignment:    %" PRIu64 "\n", gguf.alignment);
    std::printf("KV count:     %zu\n", gguf.kv_list.size());
    std::printf("Tensor count: %zu\n", gguf.tensors.size());
    std::printf("Data offset:  %" PRIu64 "\n", gguf.data_offset);

    if (!gguf.kv_list.empty()) {
        std::printf("\nMetadata:\n");
        for (const auto& [key, val] : gguf.kv_list) {
            std::printf("  %s (%s) = ", key.c_str(), eng::gguf_type_name(val.type));
            print_value(val);
            std::printf("\n");
        }
    }

    if (!gguf.tensors.empty()) {
        std::printf("\nTensors:\n");
        for (const auto& t : gguf.tensors) {
            std::printf("  %s [", t.name.c_str());
            for (size_t i = 0; i < t.dims.size(); ++i) {
                if (i > 0) {
                    std::printf(", ");
                }
                std::printf("%" PRIu64, t.dims[i]);
            }
            std::printf("] %s (offset=%" PRIu64 ")\n",
                        eng::ggml_type_name(t.type), t.offset);
        }
    }

    return 0;
}
