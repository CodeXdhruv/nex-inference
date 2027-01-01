#include "text/chat.h"

#include "text/jinja.h"
#include "text/jinja_parser.h"

namespace eng::text {

namespace {

// Formats of well-known families, for files whose template cannot be used. The first one whose mark is in the
// template of the file counts. `pre` is a system message that has not been written yet.
struct Format {
    const char* mark;
    const char* mark2; // needed too, unless nullptr
    const char* source;
};

#define ENG_FOR "{% for m in messages %}"
#define ENG_END "{% endfor %}{% if add_generation_prompt %}"
// For models without system messages: put them in front of the next message of the user.
#define ENG_FOR_NO_SYSTEM                                                                                             \
    "{% set ns = namespace(pre='') %}" ENG_FOR "{% if m.role == 'system' %}{% set ns.pre = ns.pre + m.content|trim + '\n\n' %}{% else %}"
#define ENG_END_NO_SYSTEM "{% if m.role == 'user' %}{% set ns.pre = '' %}{% endif %}{% endif %}" ENG_END

constexpr Format kFormats[] = {
    {"<|im_sep|>", nullptr, // Phi 4
     ENG_FOR "<|im_start|>{{ m.role }}<|im_sep|>{{ m.content }}<|im_end|>" ENG_END "<|im_start|>assistant<|im_sep|>{% endif %}"},
    {"<|im_start|>", nullptr, // ChatML
     ENG_FOR "{{ '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' }}" ENG_END "{{ '<|im_start|>assistant\n' }}{% endif %}"},
    {"<|start_header_id|>", nullptr, // Llama 3
     ENG_FOR "{{ '<|start_header_id|>' + m.role + '<|end_header_id|>\n\n' + m.content|trim + '<|eot_id|>' }}" ENG_END
             "{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}"},
    {"<start_of_turn>", nullptr, // Gemma
     ENG_FOR_NO_SYSTEM "{{ '<start_of_turn>' + ('model' if m.role == 'assistant' else 'user') + '\n' + "
                       "(ns.pre if m.role == 'user' else '') + m.content|trim + '<end_of_turn>\n' }}" ENG_END_NO_SYSTEM
                       "{{ '<start_of_turn>model\n' }}{% endif %}"},
    {"[INST]", nullptr, // Mistral, Llama 2
     ENG_FOR_NO_SYSTEM "{% if m.role == 'assistant' %}{{ ' ' + m.content|trim + eos_token }}{% else %}"
                       "{{ '[INST] ' + ns.pre + m.content + ' [/INST]' }}{% endif %}" ENG_END_NO_SYSTEM "{% endif %}"},
    {"<|assistant|>", "<|end|>", // Phi 3
     ENG_FOR "{{ '<|' + m.role + '|>\n' + m.content + '<|end|>\n' }}" ENG_END "{{ '<|assistant|>\n' }}{% endif %}"},
    {"<|assistant|>", "<|user|>", // Zephyr
     ENG_FOR "{{ '<|' + m.role + '|>\n' + m.content + eos_token + '\n' }}" ENG_END "{{ '<|assistant|>\n' }}{% endif %}"},
};

bool has(std::string_view s, std::string_view part) {
    return s.find(part) != s.npos;
}

bool render(Arena& arena, const ChatInput& in, std::string_view source, const Value& messages, std::string& out,
            std::string& err) {
    Value v = make_list(arena, Type::Dict);
    set(arena, v, "messages", messages);
    set(arena, v, "tools", in.tools.is(Type::Undefined) ? Value::none() : in.tools);
    set(arena, v, "documents", Value::none());
    set(arena, v, "bos_token", Value::string(in.bos));
    set(arena, v, "eos_token", Value::string(in.eos));
    set(arena, v, "add_generation_prompt", Value::boolean(in.add_assistant));
    if (in.think >= 0) {
        for (const char* name : {"enable_thinking", "thinking"}) { // the usual name, and that of Granite and DeepSeek
            set(arena, v, name, Value::boolean(in.think != 0));
        }
    }
    out.clear();
    return render_template(arena, source, v, in.now, out, err);
}

// Rewrites a conversation for templates that cannot take it as it is.
Value adapt(Arena& arena, const Value& messages, bool in_parts, bool merge_system) {
    const Value result = make_list(arena);
    std::string system;
    for (uint32_t i = 0; i < messages.list->size; ++i) {
        const Value& m = messages.list->at[i];
        const Value* role = m.find("role");
        const Value* content = m.find("content");
        if (role == nullptr || content == nullptr || !content->is(Type::String)) {
            push(arena, *result.list, m);
            continue;
        }
        std::string text(content->str());
        bool alone = false; // a system message that no message of the user follows
        if (merge_system) {
            if (role->str() == "system") {
                alone = i + 1 == messages.list->size;
                if (!alone) {
                    system += text + "\n\n";
                    continue;
                }
            }
            if (alone || role->str() == "user") {
                text = system + text;
                system.clear();
            }
        }
        Value changed = make_list(arena, Type::Dict);
        for (uint32_t k = 0; k < m.list->size; k += 2) {
            set(arena, changed, m.list->at[k].str(), m.list->at[k + 1]);
        }
        if (alone) {
            set(arena, changed, "role", Value::string("user"));
        }
        Value v = Value::string(arena.copy(text));
        if (in_parts) {
            Value part = make_list(arena, Type::Dict);
            set(arena, part, "type", Value::string("text"));
            set(arena, part, "text", v);
            v = make_list(arena);
            push(arena, *v.list, part);
        }
        set(arena, changed, "content", v);
        push(arena, *result.list, changed);
    }
    return result;
}

// Whether what matters made it into the prompt. Templates written for content in parts silently drop plain text,
// and some drop system messages without ever mentioning them. Only the start is compared, as templates may
// take switches like /no_think out of the text.
bool complete(std::string_view source, const Value& messages, std::string_view prompt) {
    const uint32_t n = messages.list->size;
    const Value* last = n != 0 ? messages.list->at[n - 1].find("role") : nullptr;
    for (const std::string_view role : {"system", "user"}) {
        // Who mentions system messages writes them, but perhaps only in front of a message of the user.
        const bool trusted = role == "system" && has(source, role) && (last == nullptr || last->str() != role);
        for (uint32_t i = trusted ? 0 : n; i > 0; --i) {
            const Value& m = messages.list->at[i - 1];
            const Value* content = m.find("content");
            if (const Value* r = m.find("role"); r != nullptr && r->str() == role && content != nullptr) {
                if (!has(prompt, strip(content->str(), true, true).substr(0, 32))) {
                    return false;
                }
                break;
            }
        }
    }
    return true;
}

} // namespace

Value make_message(Arena& arena, std::string_view role, std::string_view content) {
    Value m = make_list(arena, Type::Dict);
    set(arena, m, "role", Value::string(role));
    constexpr std::string_view open = "<think>";
    constexpr std::string_view close = "</think>";
    const std::string_view text = strip(content, true, false);
    const size_t end = text.find(close);
    if (role == "assistant" && text.substr(0, open.size()) == open && end != text.npos) {
        set(arena, m, "reasoning_content", Value::string(strip(text.substr(open.size(), end - open.size()), true, true)));
        content = strip(text.substr(end + close.size()), true, false);
    }
    set(arena, m, "content", Value::string(content));
    return m;
}

bool chat_prompt(Arena& arena, const ChatInput& in, std::string& out, std::string& err) {
    try {
        std::string first; // the result to use if none is complete
        bool found = false;
        err.clear();
        for (int attempt = 0; attempt < 4 && !found; ++attempt) {
            const Value messages = attempt == 0 ? in.messages : adapt(arena, in.messages, (attempt & 1) != 0, (attempt & 2) != 0);
            std::string why;
            if (render(arena, in, in.source, messages, out, why)) {
                found = complete(in.source, in.messages, out);
                if (!found && first.empty()) {
                    first = out;
                }
            } else if (err.empty()) {
                err = why;
            }
        }
        if (found) {
            err.clear();
        }
        for (const Format& f : kFormats) {
            if (!found && has(in.source, f.mark) && (f.mark2 == nullptr || has(in.source, f.mark2))) {
                std::string why;
                const std::string source = (has(in.source, "bos_token") ? "{{ bos_token }}" : "") + std::string(f.source);
                found = render(arena, in, arena.copy(source), in.messages, out, why);
                break;
            }
        }
        if (!found && !first.empty()) {
            out = first;
            found = true;
        }
        if (!found) {
            out.clear();
        } else if (in.adds_bos && !in.bos.empty() && out.compare(0, in.bos.size(), in.bos) == 0) {
            out.erase(0, in.bos.size());
        }
        return found;
    } catch (const Error& e) {
        err = e.message;
        return false;
    }
}

} // namespace eng::text
