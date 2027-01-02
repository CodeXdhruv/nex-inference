#include "text/chat.h"

#include "text/jinja.h"
#include "text/jinja_parser.h"

#include <algorithm>

namespace eng::text {

namespace {

// Formats of families, for files without a template or with one that cannot be used. The first row whose marks are all
// there counts: as tokens of the vocabulary or name of the architecture, or as words of the template. Each row has five
// parts, pieces of a Jinja template:
//   marks | what comes first | start of a turn | rest of it | what else starts an answer
// An empty turn is that of the row above. r is the role and c the content; d, if set, is the system message for
// conversations that have none. Blanks that do nothing are left out, for they would be in the program. Reasoning in
// earlier answers is, too: the families keep only what comes after the last question.
#define ENG_BOS "{{bos_token}}"
#define ENG_MODEL "{{r|replace('assistant', 'model')}}"
constexpr char kFormats[] =
    // DeepSeek V2, R1, V3. First, because others were trained further with their own special tokens still there.
    "<｜User｜> <｜completion｜>\0" ENG_BOS "\0" "{{{'user': 'User: ', 'assistant': 'Assistant:'}[r]}}\0"
    "{{' ' + c + eos_token if r == 'assistant' else c + '\n\n'}}\0" "\0"
    "<｜User｜> <think>\0" ENG_BOS "\0" "{{{'user': '<｜User｜>', 'assistant': '<｜Assistant｜>'}[r]}}\0"
    "{{c}}{%if r == 'assistant'%}{{eos_token}}{%endif%}\0" "<think>\n\0"
    "<｜User｜>\0" ENG_BOS "\0" "\0" "\0" "\0"
    // Phi 4
    "<|im_start|> <|im_sep|>\0" "\0" "<|im_start|>{{r}}<|im_sep|>\0" "{{c}}<|im_end|>\0" "\0"
    // Qwen 3.5, as its small models have it: they do not reason unless asked
    "<|im_start|> <tts_text_bos>\0" "\0" "<|im_start|>{{r}}\n\0" "{{c|trim}}<|im_end|>\n\0"
    "<think>\n{%if thinking is not true+%}\n</think>\n\n{%endif%}\0"
    // LFM 3
    "<|im_start|> <|startoftext|> <tool_call>\0" ENG_BOS "\0" "\0"
    "{%if r == 'assistant'%}<think></think>{%endif%}{{c}}<|im_end|>\n\0" "<think>{%if thinking is false%}</think>{%endif%}\0"
    // LFM 2
    "<|im_start|> <|startoftext|>\0" ENG_BOS "\0" "\0" "{{c}}<|im_end|>\n\0" "\0"
    // Qwen 3
    "<|im_start|> <think>\0" "\0" "\0" "\0" "{%if thinking is false%}<think>\n\n</think>\n\n{%endif%}\0"
    // Qwen 2.5
    "<|im_start|> <|quad_start|> qwen2\0" "{%set d = 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'%}\0" "\0" "\0" "\0"
    // ChatML
    "<|im_start|>\0" "\0" "\0" "\0" "\0"
    // Llama 3.1 and later
    "<|start_header_id|> <|eom_id|>\0" ENG_BOS "{%set d = ''%}\0" "<|start_header_id|>{{r}}<|end_header_id|>\n\n\0"
    "{%if loop.first%}Cutting Knowledge Date: December 2023\nToday Date: {{strftime_now('%d %b %Y')}}\n\n{%endif%}{{c|trim}}<|eot_id|>\0" "\0"
    // Llama 3
    "<|start_header_id|>\0" ENG_BOS "\0" "\0" "{{c|trim}}<|eot_id|>\0" "\0"
    // Llama 4
    "<|header_start|>\0" ENG_BOS "\0" "<|header_start|>{{r}}<|header_end|>\n\n\0" "{{c|trim if r == 'system' else c}}<|eot|>\0" "\0"
    // Gemma 4
    "<|turn>\0" ENG_BOS "{%if thinking is true%}{%set d = ''%}{%endif%}\0" "<|turn>" ENG_MODEL "\n\0"
    "{%if thinking is true and r == 'system'%}<|think|>\n{%endif%}{{c|trim}}<turn|>\n\0" "\0"
    // Gemma 1 to 3. Later system messages are refused, so that chat_prompt puts them in front of what the user says.
    "<start_of_turn>\0" ENG_BOS "{%if messages[0].role == 'system'%}{%set s = messages[0].content + '\n\n'%}{%set messages = messages[1:]%}{%endif%}\0"
    "<start_of_turn>" ENG_MODEL "\n\0"
    "{%if r == 'system'%}{{raise_exception()}}{%elif loop.first%}{{s}}{%endif%}{{c|trim}}<end_of_turn>\n\0" "\0"
    // gpt-oss
    "<|start|> <|channel|>\0" "{%set d = ''%}\0" "<|start|>{{r}}\0"
    "{%if r == 'system'%}<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: "
    "{{strftime_now('%Y-%m-%d')}}\n\nReasoning: medium\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message."
    "{%if c%}<|end|><|start|>developer<|message|># Instructions\n\n{{c}}\n\n{%endif%}"
    "{%else%}{%if r == 'assistant'%}<|channel|>final{%endif%}<|message|>{{c}}{%endif%}<|end|>\0" "\0"
    // Mistral since 2025
    "[INST] [SYSTEM_PROMPT]\0" ENG_BOS "\0" "{##}\0"
    "{%if r == 'user'%}[INST]{{c}}[/INST]{%elif r == 'system'%}[SYSTEM_PROMPT]{{c}}[/SYSTEM_PROMPT]{%else%}{{c + eos_token}}{%endif%}\0" "\0"
    // Mistral before, with a SentencePiece vocabulary and without
    "[INST] <0x0A>\0" ENG_BOS "{%set s = ' '%}\0" "\0"
    "{%if r == 'user'%}[INST]{{s}}{%if loop.last and messages[0].role == 'system'%}{{messages[0].content + '\n\n'}}{%endif%}{{c}}[/INST]"
    "{%elif r == 'assistant'%}{{s ~ c|trim if s else c}}{{eos_token}}{%endif%}\0" "\0"
    "[INST]\0" ENG_BOS "\0" "\0" "\0" "\0"
    // Phi 4 mini, Phi 3
    "<|assistant|> <|end|> <|/tool|>\0" "\0" "<|{{r}}|>\0" "{{c}}<|end|>\0" "\0"
    "<|assistant|> <|end|>\0" "\0" "<|{{r}}|>\n\0" "{{c}}<|end|>\n\0" "\0"
    // GLM 4.7 Flash, GLM 4
    "<sop> deepseek2\0" "[gMASK]<sop>\0" "<|{{r}}|>\0" "{%if r == 'assistant'%}</think>{%set c = c|trim%}{%endif%}{{c}}\0"
    "{%if thinking is false%}</think>{%else%}<think>{%endif%}\0"
    "<sop>\0" "[gMASK]<sop>\0" "\0" "\n{{c}}\0" "\0"
    // Zephyr; the last mark is never a token
    "<|assistant|> <|user|> eos_token\0" "\0" "<|{{r}}|>\n\0" "{{c + eos_token}}\n\0" "\0"
    // Granite
    "<|start_of_role|>\0" "\0" "<|start_of_role|>{{r}}<|end_of_role|>\0" "{{c}}<|end_of_text|>\n\0" "";

bool has(std::string_view s, std::string_view part) {
    return s.find(part) != s.npos;
}

// The format of the family that `in` belongs to, as a template; empty if there is none.
std::string family_format(const ChatInput& in) {
    std::string_view part[5];
    for (std::string_view rows(kFormats, sizeof(kFormats)); !rows.empty();) {
        for (size_t i = 0; i < 5; ++i) {
            const std::string_view text = rows.substr(0, rows.find('\0'));
            rows.remove_prefix(text.size() + 1);
            if (!text.empty() || (i != 2 && i != 3)) {
                part[i] = text;
            }
        }
        bool fits = true;
        for (std::string_view marks = part[0]; fits && !marks.empty();) {
            const std::string_view mark = marks.substr(0, marks.find(' '));
            fits = !in.source.empty() ? has(in.source, mark) : mark == in.arch || in.has_token(in.vocabulary, mark);
            marks.remove_prefix(std::min(marks.size(), mark.size() + 1));
        }
        if (fits) {
            return join({part[1],
                         "{%if d is defined and messages[0].role != 'system'%}{%set messages = [{'role': 'system', 'content': d}] + messages%}{%endif%}"
                         "{%for m in messages%}{%set r = m.role%}{%set c = m.content%}",
                         part[2], part[3], "{%endfor%}{%if add_generation_prompt%}{%set r = 'assistant'%}", part[2], part[4], "{%endif%}"});
        }
    }
    return {};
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
        const auto use = [&](std::string_view source) {
            for (int attempt = 0; attempt < 4 && !found; ++attempt) {
                const Value messages = attempt == 0 ? in.messages : adapt(arena, in.messages, (attempt & 1) != 0, (attempt & 2) != 0);
                std::string why;
                if (render(arena, in, source, messages, out, why)) {
                    found = complete(source, in.messages, out);
                    if (!found && first.empty()) {
                        first = out;
                    }
                } else if (err.empty()) {
                    err = why;
                }
            }
        };
        err.clear();
        if (!in.source.empty()) {
            use(in.source);
        } else {
            err = "the model file has no chat template";
        }
        if (found) {
            err.clear();
        } else if (const std::string source = family_format(in); !source.empty()) {
            use(arena.copy(source));
        } else if (in.source.empty()) {
            err += ", and its vocabulary fits none of the known formats";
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
