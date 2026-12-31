#pragma once

#include "model/tokenizer.h"
#include "runtime/sampler.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace eng {

// Follows a JSON text (RFC 8259) byte by byte. Also refuses what the grammar allows but parsers may not like:
// broken UTF-8, half surrogate pairs, more than 64 levels and long runs of white space.
// Small and without heap memory, so that trying out a token on a copy is cheap.
class JsonGrammar {
public:
    // With object_only, the whole text must be an object.
    explicit JsonGrammar(bool object_only = false) : object_only_(object_only) {}

    // Returns false if c cannot come here; the text is lost then.
    bool advance(char c);

    bool can_append(std::string_view piece) const {
        JsonGrammar copy = *this;
        for (char c : piece) {
            if (!copy.advance(c)) {
                return false;
            }
        }
        return true;
    }

    // The text is a whole value. A number may still go on.
    bool is_complete() const {
        return state_ == State::Done || (depth_ == 0 && in_whole_number());
    }
    // Nothing but white space can follow.
    bool is_done() const { return state_ == State::Done; }

    // Closing a string, arrays and objects is enough to complete the text, and says nothing wrong: false after
    // a key, inside an escape sequence, and also inside a number, which may lack digits.
    bool can_close() const;
    // What completes the text, if can_close() or outside of all arrays and objects.
    std::string closing() const;
    // If the text ends with a number that may be whole, takes it as such: something else than a digit follows.
    void end_number() {
        if (in_whole_number()) {
            end_value();
        }
    }

private:
    enum class State : uint8_t {
        Value,
        FirstItem, // of an array
        FirstKey,
        Key,
        Colon,
        Comma, // or the end of the array or object
        String,
        Escape,
        Hex,           // of \uXXXX
        LowBackslash,  // the second half of a surrogate pair must follow
        LowU,
        Minus,
        Zero,
        Int,
        Point,
        Fraction,
        E,
        ESign,
        Exponent,
        Literal,
        Done,
        Error,
    };

    bool to(State s) {
        state_ = s;
        return s != State::Error;
    }
    bool in_whole_number() const {
        return state_ == State::Zero || state_ == State::Int || state_ == State::Fraction || state_ == State::Exponent;
    }
    bool in_object() const { return (objects_ >> (depth_ - 1) & 1) != 0; }
    bool open(bool object);
    bool close(bool object);
    bool end_value() { return to(depth_ == 0 ? State::Done : State::Comma); }
    bool space(char c);
    bool start_value(char c);
    bool string_byte(uint8_t c);
    bool hex_digit(char c);

    State state_ = State::Value;
    bool object_only_;
    bool in_key_ = false;
    uint8_t depth_ = 0;
    uint64_t objects_ = 0;          // one bit per open level: object or array
    uint8_t left_ = 0;              // hex digits or UTF-8 bytes still missing
    uint8_t low_ = 0, high_ = 0;    // limits of the next UTF-8 byte
    bool low_surrogate_ = false;    // this \u must be the second half of a pair
    uint16_t code_ = 0;             // digits of \u so far
    uint8_t newlines_ = 0, blanks_ = 0;
    const char* literal_ = nullptr; // the rest of true, false or null
};

// Allows the tokens after which the text can still become valid JSON.
class JsonFilter final : public TokenFilter {
public:
    explicit JsonFilter(const Tokenizer& tokenizer);

    void restart(bool object_only) { set(JsonGrammar(object_only)); }
    const JsonGrammar& grammar() const { return grammar_; }
    void set(const JsonGrammar& g) {
        grammar_ = g;
        stale_ = true;
    }

    // Call before allows() when the text has changed.
    void prepare();
    bool allows(uint32_t id) const override;

private:
    const Tokenizer& tokenizer_;
    std::string bytes_;             // text of all tokens in a row
    std::vector<uint32_t> offsets_; // [n + 1]
    JsonGrammar grammar_;
    bool first_[256] = {};          // bytes that can come next
    bool stale_ = true;
};

} // namespace eng
