#include "model/unicode.h"

namespace eng {

namespace {

const uint8_t kClassRuns[] = {
#include "model/unicode_table.inc"
};

// The class of each code point as a mask without the shift. Behind the end there are only variation
// selectors (marks) and characters without a class.
struct ClassTable {
    static constexpr uint32_t kSize = 0x32400;
    std::vector<uint8_t> mask;

    ClassTable() {
        mask.reserve(kSize);
        const uint8_t* p = kClassRuns;
        while (mask.size() < kSize) {
            uint32_t run = 0;
            for (int shift = 0;; shift += 7) {
                run |= (*p & 0x7Fu) << shift;
                if (*p++ < 128) {
                    break;
                }
            }
            const size_t end = mask.size() + run / 8;
            mask.resize(end < kSize ? end : kSize, static_cast<uint8_t>(1u << run % 8));
        }
    }
};

// Reads one code point; returns its length or 0 if the bytes are invalid. Surrogates are accepted.
size_t decode(const char* s, size_t n, uint32_t& code) {
    const size_t len = utf8_length(s[0]);
    const auto b = static_cast<uint8_t>(s[0]);
    if ((b & 0xC0) == 0x80 || b >= 0xF8 || len > n) {
        return 0;
    }
    static constexpr uint32_t kLowest[] = {0, 0, 0x80, 0x800, 0x10000};
    code = len == 1 ? b : b & (0x7Fu >> len);
    for (size_t i = 1; i < len; ++i) {
        const auto next = static_cast<uint8_t>(s[i]);
        if ((next & 0xC0) != 0x80) {
            return 0;
        }
        code = code << 6 | (next & 0x3Fu);
    }
    return code >= kLowest[len] && code <= 0x10FFFF ? len : 0;
}

} // namespace

void read_utf8(std::string_view text, std::vector<Char>& out) {
    static const ClassTable table;
    out.reserve(out.size() + text.size());
    for (size_t i = 0; i < text.size();) {
        uint32_t code = 0;
        const size_t len = decode(text.data() + i, text.size() - i, code);
        if (len == 0) {
            code = 0xFFFD;
        }
        i += len == 0 ? 1 : len;
        const Char mark = code - 0xE0100 < 240 ? kMark : kOther;
        out.push_back(code | (code < ClassTable::kSize ? static_cast<Char>(table.mask[code]) << 24 : mark));
    }
}

void append_utf8(std::string& out, uint32_t code) {
    if (code < 0x80) {
        out.push_back(static_cast<char>(code));
        return;
    }
    const int more = code < 0x800 ? 1 : code < 0x10000 ? 2 : 3;
    out.push_back(static_cast<char>((0xFF00u >> (more + 1) & 0xFFu) | code >> 6 * more));
    for (int i = more - 1; i >= 0; --i) {
        out.push_back(static_cast<char>(0x80 | (code >> 6 * i & 0x3F)));
    }
}

} // namespace eng
