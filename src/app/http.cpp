#include "app/http.h"

#include "app/reply.h"
#include "text/json.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace eng::app {

using text::join;
using text::Type;
using text::Value;

namespace {

constexpr size_t kMaxHead = 16384;

const char* status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 411: return "Length Required";
        case 413: return "Content Too Large";
        case 431: return "Request Header Fields Too Large";
        case 503: return "Service Unavailable";
        default: return "Internal Server Error";
    }
}

std::string_view trim(std::string_view s) {
    const size_t begin = std::min(s.find_first_not_of(" \t"), s.size());
    return s.substr(begin, s.find_last_not_of(" \t") + 1 - begin);
}

bool same_word(std::string_view a, std::string_view lower) {
    return a.size() == lower.size() &&
           std::equal(a.begin(), a.end(), lower.begin(), [](char x, char y) { return (x >= 'A' && x <= 'Z' ? x + 32 : x) == y; });
}

} // namespace

// Returns 0 or the status of the error.
int RequestReader::read_head(std::string_view head) {
    size_t end = head.find("\r\n");
    const std::string_view line = head.substr(0, end);
    const size_t a = line.find(' ');
    const size_t b = line.rfind(' ');
    if (a == line.npos || a == 0 || b <= a + 1 || line.substr(b + 1, 5) != "HTTP/" || line[a + 1] != '/') {
        return 400;
    }
    request.method = std::string(line.substr(0, a));
    const std::string_view target = line.substr(a + 1, b - a - 1);
    request.path = std::string(target.substr(0, target.find('?')));

    bool has_length = false;
    while (end != head.npos) {
        const size_t begin = end + 2;
        end = head.find("\r\n", begin);
        const std::string_view field = head.substr(begin, end == head.npos ? end : end - begin);
        const size_t colon = field.find(':');
        if (colon == field.npos || colon == 0) {
            return 400;
        }
        const std::string_view name = field.substr(0, colon);
        const std::string_view value = trim(field.substr(colon + 1));
        if (same_word(name, "content-length")) {
            size_t n = 0;
            if (value.empty() || value.size() > 18 || has_length) {
                return 400;
            }
            for (const char c : value) {
                if (c < '0' || c > '9') {
                    return 400;
                }
                n = n * 10 + static_cast<size_t>(c - '0');
            }
            length_ = n;
            has_length = true;
        } else if (same_word(name, "transfer-encoding")) {
            if (chunked_ || !same_word(value, "chunked")) {
                return 400;
            }
            chunked_ = true;
        } else if (same_word(name, "expect")) {
            expects_continue_ = same_word(value, "100-continue");
        }
    }
    if (has_length && chunked_) {
        return 400;
    }
    if (request.method == "POST" && !has_length && !chunked_) {
        return 411;
    }
    return length_ > max_body_ ? 413 : 0;
}

// Every chunk has its size in hexadecimal on a line of its own, and a line break behind it. Size 0 is the end; fields may
// follow, up to an empty line. Those and extensions behind a size are skipped. Returns the status of the error, or 0.
int RequestReader::add_chunks(std::string_view data) {
    for (size_t i = 0; i < data.size() && !complete_; ++i) {
        if (length_ > 2) {
            request.body += data[i];
            --length_;
            continue;
        }
        raw_ += data[i];
        const size_t size = raw_.size();
        if (data[i] != '\n' && size <= kMaxHead) {
            continue;
        }
        if (size < 2 || raw_[size - 2] != '\r' || (length_ != 0 && size != 2)) {
            return 400;
        }
        if (length_ != 0) {
            length_ = 0;
        } else if (last_chunk_) {
            complete_ = size == 2;
        } else {
            const size_t digits = raw_.find_first_not_of("0123456789abcdefABCDEF");
            if (digits == 0 || digits > 8 || (raw_[digits] != ';' && raw_[digits] != '\r')) {
                return 400;
            }
            length_ = std::strtoul(raw_.c_str(), nullptr, 16);
            if (length_ > max_body_ - request.body.size()) {
                return 413;
            }
            last_chunk_ = length_ == 0;
            length_ += last_chunk_ ? 0 : 2;
        }
        raw_.clear();
    }
    return 0;
}

bool RequestReader::add(std::string_view data) {
    std::string rest; // what comes with the end of the head
    if (!in_body_) {
        // The end of the head may be split between two pieces.
        const size_t from = raw_.size() > 3 ? raw_.size() - 3 : 0;
        raw_ += data;
        const size_t end = raw_.find("\r\n\r\n", from);
        if (end == raw_.npos || end > kMaxHead) {
            status_ = raw_.size() > kMaxHead ? 431 : 0;
            return status_ != 0;
        }
        status_ = read_head(std::string_view(raw_).substr(0, end));
        if (status_ != 0) {
            return true;
        }
        in_body_ = true;
        rest = raw_.substr(end + 4);
        raw_.clear();
        data = rest;
    }
    if (chunked_) {
        status_ = add_chunks(data);
        return complete_ || status_ != 0;
    }
    request.body += data;
    if (request.body.size() < length_) {
        return false;
    }
    request.body.resize(length_);
    return true;
}

bool RequestReader::wants_continue() {
    const bool wants = in_body_ && expects_continue_ && request.body.empty();
    expects_continue_ = expects_continue_ && !in_body_;
    return wants;
}

namespace {

// Reads the fields of a request. Missing and null fields keep their default.
struct Fields {
    const Value& root;
    std::string err;

    const Value* get(std::string_view name) const {
        const Value* v = root.find(name);
        return v != nullptr && !v->is(Type::None) ? v : nullptr;
    }
    void wrong(const char* name, const char* what) {
        if (err.empty()) {
            err = join({"'", name, "' must be ", what});
        }
    }
    void flag(const char* name, bool& out) {
        if (const Value* v = get(name); v != nullptr) {
            if (v->is(Type::Bool)) {
                out = v->i != 0;
            } else {
                wrong(name, "true or false");
            }
        }
    }
    void number(const char* name, double min, double max, float& out) {
        if (const Value* v = get(name); v != nullptr) {
            if (v->is(Type::Bool) || !v->is_number() || !(v->as_double() >= min && v->as_double() <= max)) {
                wrong(name, "a number in its valid range");
            } else {
                out = static_cast<float>(v->as_double());
            }
        }
    }
    template <class T>
    void integer(const char* name, int64_t min, int64_t max, T& out) {
        if (const Value* v = get(name); v != nullptr) {
            const double d = v->is(Type::Int) || v->is(Type::Float) ? v->as_double() : -1e30;
            if (!(d >= static_cast<double>(min) && d <= static_cast<double>(max)) || d != std::floor(d)) {
                wrong(name, "an integer in its valid range");
            } else {
                out = static_cast<T>(v->is(Type::Float) ? static_cast<int64_t>(d) : v->i);
            }
        }
    }
};

// Text for C strings, which cannot have a zero inside.
void append_text(std::string& out, std::string_view s) {
    for (const char c : s) {
        if (c != '\0') {
            out += c;
        }
    }
}

// A string, null, or a list of parts {"type": "text", "text": ...}.
bool read_content(const Value* v, std::string& out) {
    if (v == nullptr || v->is(Type::None)) {
        return true;
    }
    if (v->is(Type::String)) {
        append_text(out, v->str());
        return true;
    }
    if (!v->is(Type::List)) {
        return false;
    }
    for (uint32_t i = 0; i < v->list->size; ++i) {
        const Value* text = v->list->at[i].find("text");
        if (text == nullptr || !text->is(Type::String)) {
            return false;
        }
        append_text(out, text->str());
    }
    return true;
}

bool read_messages(const Value* list, ApiRequest& out, std::string& err) {
    if (list == nullptr || !list->is(Type::List) || list->list->size == 0) {
        err = "'messages' must be a list with at least one message";
        return false;
    }
    for (uint32_t i = 0; i < list->list->size; ++i) {
        const Value& m = list->list->at[i];
        const Value* role = m.find("role");
        ChatMessage message;
        std::string content;
        std::string reasoning;
        if (role == nullptr || role->str().empty()) {
            err = "every message needs a 'role'";
            return false;
        }
        if (!read_content(m.find("content"), content) || !read_content(m.find("reasoning_content"), reasoning)) {
            err = "the 'content' of a message must be a string or a list of text parts";
            return false;
        }
        append_text(message.role, role->str() == "developer" ? "system" : role->str());
        message.content = message.role == "assistant" ? with_reasoning(reasoning, content) : content;
        out.messages.push_back(std::move(message));
    }
    return true;
}

} // namespace

bool read_api_request(std::string_view body, bool chat, const eng_params& defaults, ApiRequest& out, std::string& err) {
    text::Arena arena(size_t{16} << 20);
    Value root;
    if (!text::parse_json(arena, body, root, err)) {
        err = join({"the body is not valid JSON: ", err});
        return false;
    }
    if (!root.is(Type::Dict)) {
        err = "the body must be a JSON object";
        return false;
    }
    Fields f{root, {}};
    out.chat = chat;
    out.params = defaults;
    eng_params& p = out.params;
    if (chat) {
        if (!read_messages(f.get("messages"), out, err)) {
            return false;
        }
    } else {
        const Value* prompt = f.get("prompt");
        if (prompt != nullptr && prompt->is(Type::List) && prompt->list->size == 1) {
            prompt = &prompt->list->at[0];
        }
        if (prompt == nullptr || !prompt->is(Type::String)) {
            err = "'prompt' must be a string";
            return false;
        }
        append_text(out.prompt, prompt->str());
    }

    f.integer("max_tokens", -1, UINT32_MAX, p.max_tokens); // -1: no limit
    f.integer("max_completion_tokens", -1, UINT32_MAX, p.max_tokens);
    if (p.max_tokens == 0) { // the engine would take it for no limit
        f.wrong("max_tokens", "at least 1, or -1 for no limit");
    }
    f.number("temperature", 0.0, 100.0, p.temperature);
    f.number("top_p", 0.0, 1.0, p.top_p);
    f.number("min_p", 0.0, 1.0, p.min_p);
    f.number("repeat_penalty", 0.01, 100.0, p.repeat_penalty);
    f.integer("top_k", -1, INT32_MAX, p.top_k);
    p.top_k = std::max(p.top_k, 0);
    constexpr int64_t kMaxSeed = int64_t{1} << 62;
    f.integer("seed", -kMaxSeed, kMaxSeed, p.seed);
    f.flag("stream", out.stream);
    if (const Value* v = f.get("stream_options"); v != nullptr) {
        Fields options{*v, {}};
        options.flag("include_usage", out.stream_usage);
    }
    if (const Value* v = f.get("response_format"); v != nullptr) {
        const Value* type = v->find("type");
        const std::string_view name = type != nullptr ? type->str() : std::string_view();
        if (name == "json_object") {
            p.json_mode = 2; // as the API promises, an object
            out.chat_flags |= ENG_CHAT_NO_THINK;
        } else if (name != "text") {
            f.wrong("response_format", "of type 'text' or 'json_object'");
        }
    }
    // As in other servers: chat_template_kwargs.enable_thinking, or reasoning_effort.
    if (const Value* v = f.get("chat_template_kwargs"); v != nullptr && p.json_mode == 0) {
        if (const Value* think = v->find("enable_thinking"); think != nullptr && think->is(Type::Bool)) {
            out.chat_flags |= think->i != 0 ? ENG_CHAT_THINK : ENG_CHAT_NO_THINK;
        }
    } else if (const Value* effort = f.get("reasoning_effort"); effort != nullptr && p.json_mode == 0) {
        out.chat_flags |= effort->str() == "none" ? ENG_CHAT_NO_THINK : ENG_CHAT_THINK;
    }

    if (const Value* v = f.get("stop"); v != nullptr) {
        const bool list = v->is(Type::List);
        const uint32_t n = list ? v->list->size : 1;
        for (uint32_t i = 0; i < n; ++i) {
            const Value& s = list ? v->list->at[i] : *v;
            if (!s.is(Type::String) || n > 16) {
                f.wrong("stop", "a string or a list of at most 16 strings");
                break;
            }
            out.stops.emplace_back();
            append_text(out.stops.back(), s.str());
        }
    }

    // What would change the form of the answer must not be ignored.
    uint32_t n = 1;
    bool logprobs = false;
    f.integer("n", 1, 1, n);
    if (const Value* v = f.get("logprobs"); v != nullptr) {
        logprobs = !v->is(Type::Bool) || v->i != 0;
    }
    const Value* tools = f.get("tools");
    if (tools != nullptr && tools->is(Type::List) && tools->list->size != 0) {
        const Value* choice = f.get("tool_choice");
        if (choice == nullptr || choice->str() != "none") {
            f.wrong("tools", "empty, because tool calls are not supported");
        }
    }
    if (logprobs) {
        f.wrong("logprobs", "off, because they are not supported");
    }
    err = f.err;
    return err.empty();
}

namespace {

std::string quoted(std::string_view s) {
    std::string out;
    text::write_quoted(out, s);
    return out;
}

} // namespace

std::string ReplyWriter::head(const char* kind) const {
    return join({"{\"id\": ", quoted(id), ", \"object\": \"", kind, "\", \"created\": ", std::to_string(created), ", \"model\": ",
                 quoted(model), ", \"choices\": ["});
}

namespace {

std::string usage_json(const eng_stats& s) {
    return join({"\"usage\": {\"prompt_tokens\": ", std::to_string(s.prompt_tokens), ", \"completion_tokens\": ",
                 std::to_string(s.generated_tokens), ", \"total_tokens\": ", std::to_string(uint64_t{s.prompt_tokens} + s.generated_tokens),
                 ", \"prompt_tokens_details\": {\"cached_tokens\": ", std::to_string(s.cached_tokens), "}}"});
}

} // namespace

std::string ReplyWriter::whole(std::string_view reasoning, std::string_view answer, const char* finish, const eng_stats& s) const {
    const std::string start = head(chat ? "chat.completion" : "text_completion");
    const std::string why = reasoning.empty() ? "" : join({"\"reasoning_content\": ", quoted(reasoning), ", "});
    const std::string text = quoted(answer);
    const std::string body = chat ? join({"\"message\": {\"role\": \"assistant\", ", why, "\"content\": ", text, "}"}) : join({"\"text\": ", text});
    return join({start, "{\"index\": 0, ", body, ", \"logprobs\": null, \"finish_reason\": \"", finish, "\"}], ", usage_json(s), "}"});
}

std::string ReplyWriter::event(std::string_view delta, const char* finish) const {
    const std::string start = head(chat ? "chat.completion.chunk" : "text_completion");
    return join({"data: ", start, "{\"index\": 0, ", chat ? "\"delta\": {" : "", delta, chat ? "}" : "", ", \"logprobs\": null, \"finish_reason\": ",
                 finish != nullptr ? quoted(finish) : "null", "}]}\n\n"});
}

std::string ReplyWriter::first() const {
    return chat ? event("\"role\": \"assistant\", \"content\": \"\"", nullptr) : "";
}

std::string ReplyWriter::piece(std::string_view reasoning, std::string_view answer) const {
    std::string delta;
    if (!reasoning.empty()) {
        delta = join({"\"reasoning_content\": ", quoted(reasoning), answer.empty() ? "" : ", "});
    }
    if (!answer.empty()) {
        delta += join({chat ? "\"content\": " : "\"text\": ", quoted(answer)});
    }
    return event(delta, nullptr);
}

std::string ReplyWriter::last(const char* finish) const {
    return event(chat ? "" : "\"text\": \"\"", finish);
}

std::string ReplyWriter::usage(const eng_stats& s) const {
    return join({"data: ", head(chat ? "chat.completion.chunk" : "text_completion"), "], ", usage_json(s), "}\n\n"});
}

std::string models_json(std::string_view name) {
    return join({"{\"object\": \"list\", \"data\": [{\"id\": ", quoted(name), ", \"object\": \"model\", \"created\": 0, \"owned_by\": \"nex\"}]}"});
}

std::string error_json(int status, std::string_view message) {
    return join({"{\"error\": {\"message\": ", quoted(message), ", \"type\": \"", status < 500 ? "invalid_request_error" : "server_error",
                 "\", \"code\": ", std::to_string(status), "}}"});
}

std::string http_head(int status, const char* type, const size_t* length) {
    return join({"HTTP/1.1 ", std::to_string(status), " ", status_text(status), "\r\nContent-Type: ", type,
                 length != nullptr ? "\r\nContent-Length: " + std::to_string(*length) : "\r\nCache-Control: no-cache", "\r\nConnection: close\r\n\r\n"});
}

} // namespace eng::app
