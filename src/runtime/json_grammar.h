#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace eng {

// Incremental RFC 8259 JSON grammar validator / token filter.
// Tracks parser state character-by-character so token candidates can be
// checked non-destructively via can_append() before committing with accept().
class JsonGrammar {
public:
    JsonGrammar() = default;

    void reset();

    // Feed one character through the JSON state machine.
    // Returns false if `c` violates valid JSON syntax (and enters error state).
    bool advance(char c);

    // True when a complete, valid top-level JSON value has finished.
    bool is_complete() const;

    // Non-mutating check whether appending `piece` stays valid JSON.
    bool can_append(const std::string& piece) const;

    // Advance state through all characters of `piece`.
    void accept(const std::string& piece);

private:
    enum class Container : uint8_t {
        Object,
        Array,
    };

    enum class State : uint8_t {
        Value,
        ObjectStart,
        ObjectKey,
        ObjectColon,
        ObjectComma,
        ArrayStart,
        ArrayComma,
        String,
        StringEscape,
        StringUnicode,
        NumberSign,
        NumberZero,
        NumberInt,
        NumberFracStart,
        NumberFrac,
        NumberExpStart,
        NumberExpSign,
        NumberExp,
        Literal,
        Done,
        Error,
    };

    bool fail();
    void finish_value();
    bool advance_number_end(char c);

    State state_ = State::Value;
    bool in_object_key_ = false;
    uint8_t unicode_left_ = 0;
    const char* literal_ = nullptr;
    uint8_t literal_pos_ = 0;
    std::vector<Container> stack_;
};

} // namespace eng
