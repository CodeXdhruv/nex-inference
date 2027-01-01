#include "model/gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

namespace {

void append_u32(std::vector<uint8_t>& buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}

void append_u64(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}

void append_str(std::vector<uint8_t>& buf, const std::string& s) {
    append_u64(buf, s.size());
    buf.insert(buf.end(), s.begin(), s.end());
}

std::vector<uint8_t> build_valid_gguf(bool second_tensor = false) {
    std::vector<uint8_t> buf;
    // Header: magic, version=3, tensor_count, kv_count=2
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    append_u32(buf, 3);
    append_u64(buf, second_tensor ? 2 : 1);
    append_u64(buf, 2);

    // KV 0: general.architecture = "llama"
    append_str(buf, "general.architecture");
    append_u32(buf, static_cast<uint32_t>(eng::GgufType::String));
    append_str(buf, "llama");

    // KV 1: general.alignment = 32
    append_str(buf, "general.alignment");
    append_u32(buf, static_cast<uint32_t>(eng::GgufType::U32));
    append_u32(buf, 32);

    // Tensor 0: "w", dims=[4], type=F32 (0), offset=0
    append_str(buf, "w");
    append_u32(buf, 1);
    append_u64(buf, 4);
    append_u32(buf, 0);
    append_u64(buf, 0);
    if (second_tensor) { // the same bytes again
        append_str(buf, "v");
        append_u32(buf, 1);
        append_u64(buf, 4);
        append_u32(buf, 0);
        append_u64(buf, 0);
    }

    // Pad to 32-byte alignment
    while (buf.size() % 32 != 0) buf.push_back(0);

    // 4 floats (16 bytes)
    for (int i = 0; i < 16; ++i) buf.push_back(0);
    return buf;
}

} // namespace

int main() {
    std::string err;

    // 1. Valid GGUF v3
    {
        auto buf = build_valid_gguf();
        eng::GgufFile g;
        CHECK(eng::parse_gguf(buf.data(), buf.size(), g, err));
        CHECK(g.version == 3);
        CHECK(g.alignment == 32);
        CHECK(g.kv_list.size() == 2);
        CHECK(g.tensors.size() == 1);

        std::string arch;
        const auto* kv = g.get_kv("general.architecture");
        CHECK(kv && kv->as_str(arch) && arch == "llama");

        const auto* t = g.get_tensor("w");
        CHECK(t && t->dims.size() == 1 && t->dims[0] == 4 && t->type == 0 && t->offset == 0);
    }

    // 2. Bad magic
    {
        auto buf = build_valid_gguf();
        buf[0] = 'X';
        eng::GgufFile g;
        CHECK(!eng::parse_gguf(buf.data(), buf.size(), g, err));
    }

    // 3. Versions: 2 has the layout of 3, 1 has not, and the last one is 3 in big-endian order.
    for (const uint32_t version : {2u, 0u, 1u, 4u, 0x03000000u}) {
        auto buf = build_valid_gguf();
        for (int i = 0; i < 4; ++i) buf[4 + i] = static_cast<uint8_t>(version >> (8 * i));
        eng::GgufFile g;
        CHECK(eng::parse_gguf(buf.data(), buf.size(), g, err) == (version == 2));
        CHECK(version != 2 || (g.version == 2 && g.kv_list.size() == 2 && g.get_tensor("w") != nullptr));
    }

    // 4. Truncated at every prefix length
    {
        auto buf = build_valid_gguf();
        for (size_t len = 0; len < buf.size(); ++len) {
            eng::GgufFile g;
            CHECK(!eng::parse_gguf(buf.data(), len, g, err));
        }
    }

    // 5. Huge tensor count
    {
        std::vector<uint8_t> buf;
        buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
        append_u32(buf, 3);
        append_u64(buf, UINT64_MAX);
        append_u64(buf, 0);
        eng::GgufFile g;
        CHECK(!eng::parse_gguf(buf.data(), buf.size(), g, err));
    }

    // 6. Huge kv count
    {
        std::vector<uint8_t> buf;
        buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
        append_u32(buf, 3);
        append_u64(buf, 0);
        append_u64(buf, UINT64_MAX);
        eng::GgufFile g;
        CHECK(!eng::parse_gguf(buf.data(), buf.size(), g, err));
    }

    // 7. Tensors that share their bytes
    {
        auto buf = build_valid_gguf(true);
        eng::GgufFile g;
        CHECK(!eng::parse_gguf(buf.data(), buf.size(), g, err) && err.find("overlap") != err.npos);
        buf.insert(buf.end(), 16, 0); // room for both, which is all that counts
        CHECK(eng::parse_gguf(buf.data(), buf.size(), g, err));
    }

    std::puts("test_gguf: PASS");
    return 0;
}
