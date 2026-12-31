// UTF-8 and the few Unicode properties that tokenizers ask for.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace eng {

// A code point in the low 21 bits and exactly one class bit above them, so a set of classes is a mask.
using Char = uint32_t;
constexpr Char kOther = 1u << 24; // control, private, unassigned
constexpr Char kNumber = 2u << 24;
constexpr Char kLetter = 4u << 24;
constexpr Char kMark = 8u << 24;
constexpr Char kPunct = 16u << 24;
constexpr Char kSymbol = 32u << 24;
constexpr Char kSpace = 64u << 24; // White_Space, line breaks included

constexpr uint32_t code_of(Char c) {
    return c & 0x1FFFFF;
}

// Appends the characters of a text. Every byte that is not part of a valid sequence becomes U+FFFD.
void read_utf8(std::string_view text, std::vector<Char>& out);

void append_utf8(std::string& out, uint32_t code);

// Length that the first byte of a sequence announces, 1 for a stray continuation byte.
constexpr size_t utf8_length(char first) {
    const auto b = static_cast<uint8_t>(first);
    return b < 0xC0 ? 1 : b < 0xE0 ? 2 : b < 0xF0 ? 3 : 4;
}

} // namespace eng
