// Separates the reasoning of a model from its answer, while the text arrives in pieces.
#pragma once

#include <string>
#include <string_view>

namespace eng::app {

class ReplySplitter {
public:
    // The prompt tells whether the template has already opened the reasoning.
    explicit ReplySplitter(std::string_view prompt);

    // Appends what has become certain to `reasoning` and `answer`; the caller may take text out of them.
    void add(std::string_view text);
    void finish(); // no more text will come

    std::string reasoning;
    std::string answer;

private:
    struct Marks;
    static const Marks kMarks[];

    enum class Stage { Start, Reasoning, Between, Answer } stage_ = Stage::Start;
    const Marks* marks_ = nullptr;
    std::string_view between_; // what may still come before the answer
    bool began_ = false; // some reasoning has been given out
    std::string held_;   // could be the start of a mark
};

// An answer as eng_chat_format wants it in the history.
std::string with_reasoning(std::string_view reasoning, std::string_view answer);

} // namespace eng::app
