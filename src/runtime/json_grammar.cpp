#include "runtime/json_grammar.h"

namespace eng {

namespace {

bool is_ws(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

bool is_digit(char c) {
    return c >= '0' && c <= '9';
}

bool is_hex(char c) {
    return (c >= '0' && c <= '9') ||
           (c >= 'a' && c <= 'f') ||
           (c >= 'A' && c <= 'F');
}

} // namespace

void JsonGrammar::reset() {
    state_ = State::Value;
    in_object_key_ = false;
    unicode_left_ = 0;
    literal_ = nullptr;
    literal_pos_ = 0;
    stack_.clear();
}

bool JsonGrammar::fail() {
    state_ = State::Error;
    return false;
}

void JsonGrammar::finish_value() {
    if (stack_.empty()) {
        state_ = State::Done;
    } else if (stack_.back() == Container::Object) {
        state_ = State::ObjectComma;
    } else {
        state_ = State::ArrayComma;
    }
}

bool JsonGrammar::advance_number_end(char c) {
    finish_value();
    return advance(c);
}

bool JsonGrammar::is_complete() const {
    if (state_ == State::Done) {
        return true;
    }
    if (stack_.empty()) {
        return state_ == State::NumberZero ||
               state_ == State::NumberInt ||
               state_ == State::NumberFrac ||
               state_ == State::NumberExp;
    }
    return false;
}

bool JsonGrammar::can_append(const std::string& piece) const {
    JsonGrammar copy = *this;
    for (char c : piece) {
        if (!copy.advance(c)) {
            return false;
        }
    }
    return true;
}

void JsonGrammar::accept(const std::string& piece) {
    for (char c : piece) {
        if (!advance(c)) {
            return;
        }
    }
}

bool JsonGrammar::advance(char c) {
    switch (state_) {
    case State::Error:
        return false;

    case State::Done:
        return is_ws(c) ? true : fail();

    case State::Value:
        if (is_ws(c)) {
            return true;
        }
        if (c == '{') {
            stack_.push_back(Container::Object);
            state_ = State::ObjectStart;
            return true;
        }
        if (c == '[') {
            stack_.push_back(Container::Array);
            state_ = State::ArrayStart;
            return true;
        }
        if (c == '"') {
            in_object_key_ = false;
            state_ = State::String;
            return true;
        }
        if (c == '-') {
            state_ = State::NumberSign;
            return true;
        }
        if (c == '0') {
            state_ = State::NumberZero;
            return true;
        }
        if (c >= '1' && c <= '9') {
            state_ = State::NumberInt;
            return true;
        }
        if (c == 't') {
            literal_ = "true";
            literal_pos_ = 1;
            state_ = State::Literal;
            return true;
        }
        if (c == 'f') {
            literal_ = "false";
            literal_pos_ = 1;
            state_ = State::Literal;
            return true;
        }
        if (c == 'n') {
            literal_ = "null";
            literal_pos_ = 1;
            state_ = State::Literal;
            return true;
        }
        return fail();

    case State::ObjectStart:
        if (is_ws(c)) {
            return true;
        }
        if (c == '}') {
            stack_.pop_back();
            finish_value();
            return true;
        }
        if (c == '"') {
            in_object_key_ = true;
            state_ = State::String;
            return true;
        }
        return fail();

    case State::ObjectKey:
        if (is_ws(c)) {
            return true;
        }
        if (c == '"') {
            in_object_key_ = true;
            state_ = State::String;
            return true;
        }
        return fail();

    case State::ObjectColon:
        if (is_ws(c)) {
            return true;
        }
        if (c == ':') {
            state_ = State::Value;
            return true;
        }
        return fail();

    case State::ObjectComma:
        if (is_ws(c)) {
            return true;
        }
        if (c == ',') {
            state_ = State::ObjectKey;
            return true;
        }
        if (c == '}') {
            stack_.pop_back();
            finish_value();
            return true;
        }
        return fail();

    case State::ArrayStart:
        if (is_ws(c)) {
            return true;
        }
        if (c == ']') {
            stack_.pop_back();
            finish_value();
            return true;
        }
        state_ = State::Value;
        return advance(c);

    case State::ArrayComma:
        if (is_ws(c)) {
            return true;
        }
        if (c == ',') {
            state_ = State::Value;
            return true;
        }
        if (c == ']') {
            stack_.pop_back();
            finish_value();
            return true;
        }
        return fail();

    case State::String: {
        const auto uc = static_cast<unsigned char>(c);
        if (uc < 0x20) {
            return fail();
        }
        if (c == '\\') {
            state_ = State::StringEscape;
            return true;
        }
        if (c == '"') {
            if (in_object_key_) {
                in_object_key_ = false;
                state_ = State::ObjectColon;
            } else {
                finish_value();
            }
            return true;
        }
        return true;
    }

    case State::StringEscape:
        switch (c) {
        case '"':
        case '\\':
        case '/':
        case 'b':
        case 'f':
        case 'n':
        case 'r':
        case 't':
            state_ = State::String;
            return true;
        case 'u':
            unicode_left_ = 4;
            state_ = State::StringUnicode;
            return true;
        default:
            return fail();
        }

    case State::StringUnicode:
        if (!is_hex(c)) {
            return fail();
        }
        --unicode_left_;
        if (unicode_left_ == 0) {
            state_ = State::String;
        }
        return true;

    case State::NumberSign:
        if (c == '0') {
            state_ = State::NumberZero;
            return true;
        }
        if (c >= '1' && c <= '9') {
            state_ = State::NumberInt;
            return true;
        }
        return fail();

    case State::NumberZero:
        if (c == '.') {
            state_ = State::NumberFracStart;
            return true;
        }
        if (c == 'e' || c == 'E') {
            state_ = State::NumberExpStart;
            return true;
        }
        if (is_digit(c)) {
            return fail();
        }
        return advance_number_end(c);

    case State::NumberInt:
        if (is_digit(c)) {
            return true;
        }
        if (c == '.') {
            state_ = State::NumberFracStart;
            return true;
        }
        if (c == 'e' || c == 'E') {
            state_ = State::NumberExpStart;
            return true;
        }
        return advance_number_end(c);

    case State::NumberFracStart:
        if (is_digit(c)) {
            state_ = State::NumberFrac;
            return true;
        }
        return fail();

    case State::NumberFrac:
        if (is_digit(c)) {
            return true;
        }
        if (c == 'e' || c == 'E') {
            state_ = State::NumberExpStart;
            return true;
        }
        return advance_number_end(c);

    case State::NumberExpStart:
        if (c == '+' || c == '-') {
            state_ = State::NumberExpSign;
            return true;
        }
        if (is_digit(c)) {
            state_ = State::NumberExp;
            return true;
        }
        return fail();

    case State::NumberExpSign:
        if (is_digit(c)) {
            state_ = State::NumberExp;
            return true;
        }
        return fail();

    case State::NumberExp:
        if (is_digit(c)) {
            return true;
        }
        return advance_number_end(c);

    case State::Literal:
        if (literal_[literal_pos_] != c) {
            return fail();
        }
        ++literal_pos_;
        if (literal_[literal_pos_] == '\0') {
            literal_ = nullptr;
            literal_pos_ = 0;
            finish_value();
        }
        return true;
    }

    return fail();
}

} // namespace eng
