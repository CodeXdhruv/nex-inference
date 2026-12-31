#include "app/reply.h"

#include "text/value.h"

#include <algorithm>

namespace eng::app {

// What models write around their reasoning, and between it and the answer. Without `close` there is no reasoning.
struct ReplySplitter::Marks {
    std::string_view open;
    std::string_view close;
    std::string_view between;
};

const ReplySplitter::Marks ReplySplitter::kMarks[] = {
    {"<think>", "</think>", ""},
    {"[THINK]", "[/THINK]", ""},
    {"<seed:think>", "</seed:think>", ""},
    {"<|channel>thought\n", "<channel|>", ""},                                                           // Gemma 4
    {"<|channel|>analysis<|message|>", "<|end|>", "<|start|>assistant<|channel|>final<|message|>"}, // gpt-oss
    {"<|channel|>final<|message|>", "", ""},
};

namespace {

bool starts_with(std::string_view s, std::string_view start) {
    return s.substr(0, start.size()) == start;
}

std::string_view skip_space(std::string_view s) {
    return s.substr(std::min(s.find_first_not_of(" \n\r\t"), s.size()));
}

std::string_view drop_space(std::string_view s) {
    return s.substr(0, s.find_last_not_of(" \n\r\t") + 1);
}

} // namespace

ReplySplitter::ReplySplitter(std::string_view prompt) {
    prompt = drop_space(prompt);
    for (const Marks& m : kMarks) {
        const std::string_view open = drop_space(m.open);
        if (!m.close.empty() && prompt.size() >= open.size() && prompt.substr(prompt.size() - open.size()) == open) {
            stage_ = Stage::Reasoning;
            marks_ = &m;
            between_ = m.between;
        }
    }
}

void ReplySplitter::add(std::string_view text) {
    held_ += text;
    if (stage_ == Stage::Start) {
        const std::string_view s = skip_space(held_);
        bool maybe = s.empty();
        for (const Marks& m : kMarks) {
            if (starts_with(s, m.open)) {
                marks_ = &m;
                between_ = m.between;
                stage_ = m.close.empty() ? Stage::Between : Stage::Reasoning;
                held_ = std::string(s.substr(m.open.size()));
                break;
            }
            maybe = maybe || starts_with(m.open, s);
        }
        if (marks_ == nullptr) {
            if (maybe) {
                return;
            }
            stage_ = Stage::Answer;
        }
    }
    if (stage_ == Stage::Reasoning) {
        if (!began_) {
            held_ = std::string(skip_space(held_));
        }
        const size_t end = held_.find(marks_->close);
        size_t certain = std::min(end, held_.size());
        if (end == held_.npos) {
            // Keep back what could become the mark, and white space in front of it.
            for (size_t n = std::min(marks_->close.size() - 1, held_.size()); n > 0; --n) {
                if (starts_with(marks_->close, std::string_view(held_).substr(held_.size() - n))) {
                    certain -= n;
                    break;
                }
            }
        }
        certain = drop_space(std::string_view(held_).substr(0, certain)).size();
        reasoning.append(held_, 0, certain);
        began_ = began_ || certain != 0;
        if (end == held_.npos) {
            held_.erase(0, certain);
            return;
        }
        held_.erase(0, end + marks_->close.size());
        stage_ = Stage::Between;
    }
    if (stage_ == Stage::Between) {
        std::string_view s = skip_space(held_);
        if (starts_with(s, between_)) {
            s = skip_space(s.substr(between_.size()));
            between_ = {};
        }
        held_ = std::string(s);
        if (held_.empty() || (held_.size() < between_.size() && starts_with(between_, held_))) {
            return;
        }
        stage_ = Stage::Answer;
    }
    answer += held_;
    held_.clear();
}

void ReplySplitter::finish() {
    if (stage_ == Stage::Start) {
        answer += held_;
    } else if (stage_ == Stage::Reasoning) {
        reasoning += drop_space(held_);
    }
    held_.clear();
}

std::string with_reasoning(std::string_view reasoning, std::string_view answer) {
    return reasoning.empty() ? std::string(answer) : text::join({"<think>\n", reasoning, "\n</think>\n\n", answer});
}

} // namespace eng::app
