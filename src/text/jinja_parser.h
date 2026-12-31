// The syntax tree of a template.
#pragma once

#include "text/value.h"

namespace eng::text {

enum class Op : uint8_t {
    // Expressions; a, b, c are operands.
    Const,     // value
    Name,      // name
    Attribute, // a.name
    Index,     // a[b]
    Slice,     // a[list[0] : list[1] : list[2]], each may be nullptr
    Call,      // a(list)
    Filter,    // a | name(list)
    Test,      // a is name(list)
    Argument,  // name = a, in the list of a call; a default value in that of a macro
    Not,
    Negate,
    And,
    Or,
    Choose,  // b if a else c
    Binary,  // a name b
    Compare, // a name b
    List,    // [list]
    Dict,    // {list[0]: list[1], ...}
    Capture, // what the body prints
    // Statements.
    Text,  // name
    Print, // a
    If,    // if a: body, else: list
    For,   // for list in a if b: body, else: c
    Set,   // list = a
    Macro, // name(list): body
    Break,
    Continue,
    Group, // body, with its own variables
};

struct Node;

struct Nodes {
    Node** at = nullptr;
    uint32_t size = 0;
    Node** begin() const { return at; }
    Node** end() const { return at + size; }
};

struct Node {
    Op op;
    uint32_t pos; // in the source
    std::string_view name{};
    Value value{};
    Node* a = nullptr;
    Node* b = nullptr;
    Node* c = nullptr;
    Nodes list{};
    Nodes body{};
};

// Throws Error. `pos` is where the parser is, for the message.
Nodes parse_template(Arena& arena, std::string_view source, uint32_t& pos);

// Removes white space, or the characters of `chars` if it is not empty.
std::string_view strip(std::string_view s, bool left, bool right, std::string_view chars = {});
bool is_space(uint32_t c); // as Python's str.isspace

} // namespace eng::text
