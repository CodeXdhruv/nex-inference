// Turns a conversation into a prompt with the chat template of a model.
#pragma once

#include "text/value.h"

namespace eng::text {

struct ChatInput {
    std::string_view source;  // of the template, in Jinja; empty: the file has none
    std::string_view arch;    // then the format is chosen by the architecture
    bool (*has_token)(const void* vocabulary, std::string_view text) = nullptr; // and by the vocabulary
    const void* vocabulary = nullptr;
    Value messages;           // list of dicts as in the OpenAI API: role, content, ...
    Value tools;              // the same, or undefined
    std::string_view bos;     // text of the special tokens
    std::string_view eos;
    bool adds_bos = false;    // the tokenizer puts BOS first, so the prompt must not
    bool add_assistant = true;
    int think = -1;           // 1 or 0; -1: the template decides
    int64_t now = 0;          // seconds since 1970
};

// A message as chat_prompt expects it. The reasoning at the start of an answer (<think>...</think>) goes into
// reasoning_content, where templates look for it: they keep or drop it as the model was trained.
Value make_message(Arena& arena, std::string_view role, std::string_view content);

// If there is no template or it fails, uses the format of the family it belongs to and returns true with the reason
// in `err`. Returns false if that is unknown.
bool chat_prompt(Arena& arena, const ChatInput& in, std::string& out, std::string& err);

} // namespace eng::text
