#include "runtime/json_grammar.h"

#include <cstring>

namespace eng {

namespace {

// Models in JSON mode like to go on with white space for ever.
constexpr uint8_t kMaxNewlines = 2;
constexpr uint8_t kMaxBlanks = 100;

bool is_digit(char c) {
    return c >= '0' && c <= '9';
}

} // namespace

bool JsonGrammar::open(bool object) {
    if (depth_ == 64) {
        return to(State::Error);
    }
    objects_ = (objects_ & ~(uint64_t{1} << depth_)) | static_cast<uint64_t>(object) << depth_;
    ++depth_;
    return to(object ? State::FirstKey : State::FirstItem);
}

bool JsonGrammar::close(bool object) {
    if (in_object() != object) {
        return to(State::Error);
    }
    --depth_;
    return end_value();
}

bool JsonGrammar::space(char c) {
    if (c == '\n') {
        blanks_ = 0;
        return ++newlines_ <= kMaxNewlines || to(State::Error);
    }
    return ++blanks_ <= kMaxBlanks || to(State::Error);
}

bool JsonGrammar::start_value(char c) {
    switch (c) {
    case '{': return open(true);
    case '[': return open(false);
    case '"': in_key_ = false; return to(State::String);
    case '-': return to(State::Minus);
    case '0': return to(State::Zero);
    case 't': literal_ = "rue"; return to(State::Literal);
    case 'f': literal_ = "alse"; return to(State::Literal);
    case 'n': literal_ = "ull"; return to(State::Literal);
    default: return to(is_digit(c) ? State::Int : State::Error);
    }
}

bool JsonGrammar::string_byte(uint8_t c) {
    if (left_ != 0) {
        const bool ok = c >= low_ && c <= high_;
        low_ = 0x80;
        high_ = 0xBF;
        --left_;
        return ok || to(State::Error);
    }
    if (c == '\\') {
        return to(State::Escape);
    }
    if (c == '"') {
        return in_key_ ? to(State::Colon) : end_value();
    }
    if (c < 0x80) {
        return c >= 0x20 || to(State::Error);
    }
    // Neither longer forms of short characters, nor surrogates, nor anything above U+10FFFF.
    if (c < 0xC2 || c > 0xF4) {
        return to(State::Error);
    }
    left_ = c < 0xE0 ? 1 : c < 0xF0 ? 2 : 3;
    low_ = c == 0xE0 ? 0xA0 : c == 0xF0 ? 0x90 : 0x80;
    high_ = c == 0xED ? 0x9F : c == 0xF4 ? 0x8F : 0xBF;
    return true;
}

bool JsonGrammar::hex_digit(char c) {
    const char lower = static_cast<char>(c | 0x20);
    if (!is_digit(c) && !(lower >= 'a' && lower <= 'f')) {
        return to(State::Error);
    }
    code_ = static_cast<uint16_t>(code_ * 16 + (is_digit(c) ? c - '0' : lower - 'a' + 10));
    --left_;
    if (left_ == 3 && low_surrogate_ && code_ != 0xD) {
        return to(State::Error);
    }
    if (left_ == 2 && low_surrogate_ != (code_ >= 0xDC && code_ <= 0xDF)) {
        return to(State::Error);
    }
    if (left_ != 0) {
        return true;
    }
    return to(!low_surrogate_ && code_ >= 0xD800 && code_ <= 0xDBFF ? State::LowBackslash : State::String);
}

bool JsonGrammar::advance(char c) {
    if (c == ' ' || c == '\n' || c == '\t' || c == '\r') {
        switch (state_) {
        case State::Zero:
        case State::Int:
        case State::Fraction:
        case State::Exponent:
            end_value();
            newlines_ = blanks_ = 0;
            return space(c);
        case State::Value:
        case State::FirstItem:
        case State::FirstKey:
        case State::Key:
        case State::Colon:
        case State::Comma:
        case State::Done:
            return space(c);
        default:
            break;
        }
    } else {
        newlines_ = blanks_ = 0;
    }

    switch (state_) {
    case State::Value:
        return start_value(c);
    case State::FirstItem:
        return c == ']' ? close(false) : start_value(c);
    case State::FirstKey:
    case State::Key:
        if (c == '}' && state_ == State::FirstKey) {
            return close(true);
        }
        in_key_ = true;
        return to(c == '"' ? State::String : State::Error);
    case State::Colon:
        return to(c == ':' ? State::Value : State::Error);
    case State::Comma:
        if (c == ',') {
            return to(in_object() ? State::Key : State::Value);
        }
        return c == '}' || c == ']' ? close(c == '}') : to(State::Error);

    case State::String:
        return string_byte(static_cast<uint8_t>(c));
    case State::Escape:
        if (c == 'u') {
            left_ = 4;
            code_ = 0;
            low_surrogate_ = false;
            return to(State::Hex);
        }
        return to(c != '\0' && std::strchr("\"\\/bfnrt", c) != nullptr ? State::String : State::Error);
    case State::Hex:
        return hex_digit(c);
    case State::LowBackslash:
        return to(c == '\\' ? State::LowU : State::Error);
    case State::LowU:
        left_ = 4;
        code_ = 0;
        low_surrogate_ = true;
        return to(c == 'u' ? State::Hex : State::Error);

    case State::Minus:
        return to(c == '0' ? State::Zero : is_digit(c) ? State::Int : State::Error);
    case State::Point:
        return to(is_digit(c) ? State::Fraction : State::Error);
    case State::E:
        if (c == '+' || c == '-') {
            return to(State::ESign);
        }
        return to(is_digit(c) ? State::Exponent : State::Error);
    case State::ESign:
        return to(is_digit(c) ? State::Exponent : State::Error);
    case State::Zero:
    case State::Int:
    case State::Fraction:
    case State::Exponent:
        if (is_digit(c)) {
            return state_ != State::Zero || to(State::Error);
        }
        if (c == '.' && (state_ == State::Zero || state_ == State::Int)) {
            return to(State::Point);
        }
        if ((c == 'e' || c == 'E') && state_ != State::Exponent) {
            return to(State::E);
        }
        end_value();
        return advance(c);

    case State::Literal:
        if (c != *literal_) {
            return to(State::Error);
        }
        return *++literal_ != '\0' || end_value();

    case State::Done:
    case State::Error:
        break;
    }
    return to(State::Error);
}

bool JsonGrammar::can_close() const {
    switch (state_) {
    case State::FirstItem:
    case State::FirstKey:
    case State::Comma:
    case State::Done:
        return true;
    case State::String:
        return !in_key_ && left_ == 0;
    default:
        return false;
    }
}

std::string JsonGrammar::closing() const {
    std::string out;
    switch (state_) {
    case State::String: out = "\""; break;
    case State::Value: out = "null"; break;
    case State::Literal: out = literal_; break;
    case State::Minus:
    case State::Point:
    case State::E:
    case State::ESign: out = "0"; break;
    default: break;
    }
    for (int level = depth_; level-- > 0;) {
        out += (objects_ >> level & 1) != 0 ? '}' : ']';
    }
    return out;
}

JsonFilter::JsonFilter(const Tokenizer& tokenizer) : tokenizer_(tokenizer) {
    offsets_.push_back(0);
    for (uint32_t id = 0; id < tokenizer.vocab_size(); ++id) {
        const std::string text = tokenizer.decode_token(id);
        // Control tokens would be harmless text inside of a string, but they are not meant as such.
        const bool control = text.size() > 4 && text.compare(0, 2, "<|") == 0 && text.compare(text.size() - 2, 2, "|>") == 0;
        if (!control && !tokenizer.is_end(id)) {
            bytes_ += text;
        }
        offsets_.push_back(static_cast<uint32_t>(bytes_.size()));
    }
}

void JsonFilter::prepare() {
    if (stale_) {
        for (int c = 0; c < 256; ++c) {
            first_[c] = JsonGrammar(grammar_).advance(static_cast<char>(c));
        }
        stale_ = false;
    }
}

bool JsonFilter::allows(uint32_t id) const {
    if (id + 1 >= offsets_.size()) {
        return false;
    }
    const uint32_t begin = offsets_[id];
    const uint32_t size = offsets_[id + 1] - begin;
    if (size == 0) {
        return grammar_.is_complete() && tokenizer_.is_end(id);
    }
    return first_[static_cast<uint8_t>(bytes_[begin])] && grammar_.can_append({bytes_.data() + begin, size});
}

} // namespace eng
