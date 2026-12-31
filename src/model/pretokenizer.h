// The first half of byte-level BPE: cutting a text into words that are tokenized one by one.
#pragma once

#include "model/unicode.h"

#include <cstdint>
#include <string_view>
#include <vector>

namespace eng {

// What a value of tokenizer.ggml.pre stands for.
struct PreType {
    enum Flag : uint8_t {
        AddBos = 1,       // unless the file says something else
        WholeWords = 2,   // a word that is in the vocabulary is that token, whatever the merges say
        Utf8 = 4,         // tokens are UTF-8 with U+2581 for a space, not GPT-2's byte alphabet
        NewlineRuns = 8,  // the same as WholeWords for runs of line breaks
        AlwaysBos = 16,   // even if the file says no
        NoMerges = 32,    // a file without merges is complete
    };
    const char* names; // separated by spaces
    uint8_t flags;
    uint8_t steps[6];  // each one cuts the pieces that the one before it left; 0 ends the list
};

// nullptr if the name is unknown. An empty name is the default type.
const PreType* find_pre_type(std::string_view name);

// Writes the end of every word to `ends`.
void split_words(const PreType& type, const std::vector<Char>& text, std::vector<uint32_t>& ends);

} // namespace eng
