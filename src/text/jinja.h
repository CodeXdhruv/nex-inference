// An interpreter for the part of the Jinja template language that chat templates use. The template comes from
// the model file, so it is not trusted: nesting, steps, memory and output are limited, and it can reach nothing
// but the values it is given and the clock.
#pragma once

#include "text/value.h"

namespace eng::text {

// Tags: if, for, set, macro, filter, break, continue, generation. White space is handled as transformers does it
// (trim_blocks and lstrip_blocks). `globals` is a dict; `now` is the time for strftime_now.
// Appends to `out`; on failure `out` is unspecified and `err` says what is wrong and in which line.
bool render_template(Arena& arena, std::string_view source, const Value& globals, int64_t now, std::string& out,
                     std::string& err);

} // namespace eng::text
