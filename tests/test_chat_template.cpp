// From messages to a prompt.
#include "text/chat.h"
#include "text/json.h"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace eng::text;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

namespace {

Value parsed(Arena& arena, std::string_view json) {
    Value v;
    std::string err;
    CHECK(parse_json(arena, json, v, err));
    return v;
}

void expect(const char* what, const std::string& got, const std::string& want) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s\n  want: %s\n  got:  %s\n", what, want.c_str(), got.c_str());
        std::exit(1);
    }
}

struct Chat {
    const char* messages;
    bool adds_bos = false;
    int think = -1;
    bool add_assistant = true;
};

std::string prompt_of(const char* source, const Chat& chat, std::string* warning = nullptr) {
    Arena arena;
    const Value raw = parsed(arena, chat.messages);
    ChatInput in;
    in.source = source;
    in.messages = make_list(arena);
    for (uint32_t i = 0; i < raw.list->size; i += 2) {
        push(arena, *in.messages.list, make_message(arena, raw.list->at[i].str(), raw.list->at[i + 1].str()));
    }
    in.bos = "<s>";
    in.eos = "</s>";
    in.adds_bos = chat.adds_bos;
    in.add_assistant = chat.add_assistant;
    in.think = chat.think;
    std::string out;
    std::string err;
    if (!chat_prompt(arena, in, out, err)) {
        return "error: " + err;
    }
    if (warning != nullptr) {
        *warning = err;
    } else {
        CHECK(err.empty());
    }
    return out;
}

// Roles are keys here, which makes the conversations short.
constexpr const char* kShort = R"({"user": "Hi"})";
constexpr const char* kLong = R"({"system": "Be brief.", "user": "Hi", "assistant": "Hello!", "user": "Bye"})";
constexpr const char* kReasoned = R"({"user": "Hi", "assistant": "<think>\nhm\n</think>\n\nHello!", "user": "Bye"})";

void test_prompts() {
    constexpr const char* reasoning =
        "{{- bos_token }}{%- for m in messages %}[{{ m.role }}]{% if m.reasoning_content is defined and loop.index0 > last|default(0) %}"
        "({{ m.reasoning_content }}){% endif %}{{ m.content }}{%- endfor %}{% if add_generation_prompt %}[assistant]"
        "{% if enable_thinking is defined and enable_thinking is false %}<think></think>{% endif %}{% endif %}";
    expect("reasoning", prompt_of(reasoning, {kReasoned}), "<s>[user]Hi[assistant](hm)Hello![user]Bye[assistant]");
    expect("no thinking", prompt_of(reasoning, {kShort, false, 0}), "<s>[user]Hi[assistant]<think></think>");
    expect("thinking", prompt_of(reasoning, {kShort, false, 1}), "<s>[user]Hi[assistant]");
    expect("no answer", prompt_of(reasoning, {kShort, false, 1, false}), "<s>[user]Hi");
    // The tokenizer adds the first token, or the template does, but not both.
    expect("bos", prompt_of(reasoning, {kShort, true}), "[user]Hi[assistant]");

    // A template that refuses system messages gets them with the next message of the user.
    expect("no system",
           prompt_of("{% for m in messages %}{% if m.role == 'system' %}{{ raise_exception('no system') }}{% endif %}"
                     "[{{ m.role }}]{{ m.content }}{% endfor %}", {kLong}),
           "[user]Be brief.\n\nHi[assistant]Hello![user]Bye");
    // One that drops them without a word, too.
    expect("system ignored",
           prompt_of("{% for m in messages %}{% if m.role in ['user', 'assistant'] %}[{{ m.role }}]{{ m.content }}{% endif %}{% endfor %}", {kLong}),
           "[user]Be brief.\n\nHi[assistant]Hello![user]Bye");
    // Without a next message of the user, the system message becomes one.
    expect("only system",
           prompt_of("{% for m in messages %}{% if m.role == 'user' %}[user]{{ m.content }}{% endif %}{% endfor %}{# system #}",
                     {R"({"system": "Say hello."})"}),
           "[user]Say hello.");
    // One that wants content in parts.
    expect("parts",
           prompt_of("{% for m in messages %}[{{ m.role }}]{% for p in m.content %}{% if p.type == 'text' %}{{ p.text }}{% endif %}"
                     "{% endfor %}{% endfor %}", {kLong}),
           "[system]Be brief.[user]Hi[assistant]Hello![user]Bye");
}

void test_families() {
    struct Family {
        const char* marks; // in a template that cannot be used
        const char* prompt;
    };
    constexpr Family families[] = {
        {"<|im_start|>", "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!"
                         "<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n"},
        {"<|start_header_id|> {{ bos_token }}",
         "<s><|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"
         "<|start_header_id|>assistant<|end_header_id|>\n\nHello!<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nBye<|eot_id|>"
         "<|start_header_id|>assistant<|end_header_id|>\n\n"},
        {"<start_of_turn>", "<start_of_turn>user\nBe brief.\n\nHi<end_of_turn>\n<start_of_turn>model\nHello!<end_of_turn>\n"
                            "<start_of_turn>user\nBye<end_of_turn>\n<start_of_turn>model\n"},
        {"[INST]", "[INST] Be brief.\n\nHi [/INST] Hello!</s>[INST] Bye [/INST]"},
        {"<|im_start|><|im_sep|>", "<|im_start|>system<|im_sep|>Be brief.<|im_end|><|im_start|>user<|im_sep|>Hi<|im_end|>"
                                   "<|im_start|>assistant<|im_sep|>Hello!<|im_end|><|im_start|>user<|im_sep|>Bye<|im_end|>"
                                   "<|im_start|>assistant<|im_sep|>"},
        {"<|user|><|assistant|><|end|>", "<|system|>\nBe brief.<|end|>\n<|user|>\nHi<|end|>\n<|assistant|>\nHello!<|end|>\n"
                                         "<|user|>\nBye<|end|>\n<|assistant|>\n"},
        {"<|user|><|assistant|>", "<|system|>\nBe brief.</s>\n<|user|>\nHi</s>\n<|assistant|>\nHello!</s>\n<|user|>\nBye</s>\n"
                                  "<|assistant|>\n"},
    };
    for (const Family& f : families) {
        std::string warning;
        expect(f.marks, prompt_of((std::string(f.marks) + "{% broken").c_str(), {kLong}, &warning), f.prompt);
        CHECK(!warning.empty());
    }
    CHECK(prompt_of("{% broken", {kLong}).substr(0, 7) == "error: ");
}

} // namespace

int main() {
    test_prompts();
    test_families();
    std::printf("chat template tests passed\n");
    return 0;
}
