// A strict JSON parser (RFC 8259) and a writer that prints like Python's json.dumps, which chat templates expect.
#pragma once

#include "text/value.h"

namespace eng::text {

// Strings of the result may point into `json`. Half surrogate pairs and invalid UTF-8 become U+FFFD.
bool parse_json(Arena& arena, std::string_view json, Value& out, std::string& err);

// Appends `s` in quotes. The result is always valid UTF-8.
void write_quoted(std::string& out, std::string_view s, bool ascii = false);

struct JsonStyle {
    std::string_view item = ", ";
    std::string_view key = ": ";
    int indent = -1; // -1: everything on one line
    bool ascii = false;
    bool sort = false;
    bool python = false; // as Python's str(): 'text', True, None
};

// Throws Error if v contains something that JSON has no form for, is nested too deeply, or `out` would grow
// beyond `limit`.
void write_json(std::string& out, const Value& v, const JsonStyle& style = {}, size_t limit = SIZE_MAX);

std::string number_text(double v); // the shortest text that reads back as v, like Python's repr

} // namespace eng::text
