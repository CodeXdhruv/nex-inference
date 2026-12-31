// Finds tokens that are written out in a text, such as <|im_end|>, before the rest is tokenized.
#pragma once

#include "model/string_table.h"

#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

namespace eng {

enum TokenAttr : uint8_t {
    kUnknown = 1,
    kNormal = 2,
    kControl = 4,
    kUserDefined = 8,
    kByte = 16,
    kStripLeft = 32,  // takes the white space before it
    kStripRight = 64, // and after it
};

class SpecialTokens {
public:
    // A stretch of text, or a token if id is not kNone.
    struct Part {
        uint32_t begin;
        uint32_t end;
        uint32_t id;
    };

    // Looks for the tokens that are control, unknown or user defined.
    void init(const StringTable& strings, const std::vector<uint8_t>& attrs);

    // Longer tokens win over shorter ones wherever they are in the text, and earlier places over later ones.
    // Without `all`, only user defined tokens are recognized.
    std::vector<Part> split(const StringTable& strings, const std::vector<uint8_t>& attrs, std::string_view text, bool all) const;

private:
    struct Token {
        uint32_t id;
        uint32_t shorter; // the longest other token that this one starts with, as an index of tokens_, or kNone
    };
    std::vector<Token> tokens_;     // longest first
    std::vector<uint32_t> by_text_; // indices of tokens_ in alphabetical order
    std::array<uint32_t, 257> first_{}; // where each first byte starts in by_text_
};

} // namespace eng
