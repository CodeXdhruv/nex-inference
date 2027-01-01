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
    const char* arch = "";
};

// Without a source, `tokens` is the vocabulary.
std::string prompt_of(const char* source, const Chat& chat, std::string* warning = nullptr, std::string tokens = "") {
    tokens = " " + tokens + " ";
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
    in.now = 36000; // the first of January 1970 almost everywhere
    in.arch = chat.arch;
    in.vocabulary = &tokens;
    in.has_token = [](const void* vocabulary, std::string_view text) {
        return static_cast<const std::string*>(vocabulary)->find(" " + std::string(text) + " ") != std::string::npos;
    };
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

// Templates that cannot be used, by what is in them.
void test_broken_templates() {
    struct Family {
        const char* marks;
        const char* prompt;
    };
    constexpr Family families[] = {
        {"<|im_start|>", "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!"
                         "<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n"},
        {"<|start_header_id|>",
         "<s><|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"
         "<|start_header_id|>assistant<|end_header_id|>\n\nHello!<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nBye<|eot_id|>"
         "<|start_header_id|>assistant<|end_header_id|>\n\n"},
        {"<|user|><|assistant|> eos_token", "<|system|>\nBe brief.</s>\n<|user|>\nHi</s>\n<|assistant|>\nHello!</s>\n<|user|>\nBye</s>\n"
                                            "<|assistant|>\n"},
    };
    for (const Family& f : families) {
        std::string warning;
        expect(f.marks, prompt_of((std::string(f.marks) + "{% broken").c_str(), {kLong}, &warning), f.prompt);
        CHECK(!warning.empty());
    }
    CHECK(prompt_of("{% broken", {kLong}).substr(0, 7) == "error: ");
}

// Files without a template. What each family expects comes from its own template; those of Qwen 2.5, 3 and 3.5,
// Llama 3.2, Gemma 3 and LFM 3 were run on the same conversations.
void test_no_template() {
    struct Family {
        const char* tokens;
        const char* arch;
        const char* turns;       // system S, user U, assistant A, user V
        const char* alone;       // user U
        const char* think;       // how the prompt ends if the model shall reason, and if not; nullptr: as always
        const char* no_think;
        const char* trimmed = ""; // whose text loses the blanks around it: S, U, A
    };
    constexpr const char* kTurns = R"({"system": "S", "user": "U", "assistant": "<think>\nhm\n</think>\n\nA", "user": "V"})";
    constexpr const char* kAlone = R"({"user": "U"})";
#define CHATML(system, answer, end) \
    system "<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n" answer "A<|im_end|>\n<|im_start|>user\nV<|im_end|>\n<|im_start|>assistant\n" end
#define S "<|im_start|>system\nS<|im_end|>\n"
#define U "<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n"
#define LLAMA(role, text) "<|start_header_id|>" role "<|end_header_id|>\n\n" text
#define TODAY "Cutting Knowledge Date: December 2023\nToday Date: 01 Jan 1970\n\n"
#define HARMONY "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n" \
    "Current date: 1970-01-01\n\nReasoning: medium\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>"
    constexpr Family families[] = {
        {"<|im_start|> <think> <|quad_start|> <tool_call>", "qwen3", CHATML(S, "", ""), U, "<|im_start|>assistant\n", "assistant\n<think>\n\n</think>\n\n"},
        {"<|im_start|> <think> <|quad_start|> <tts_text_bos>", "qwen35", CHATML(S, "", "<think>\n\n</think>\n\n"), U "<think>\n\n</think>\n\n",
         "assistant\n<think>\n", "assistant\n<think>\n\n</think>\n\n", "SUA"},
        {"<|im_start|> <|quad_start|> <tool_call>", "qwen2", CHATML(S, "", ""),
         "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n" U, nullptr, nullptr},
        {"<|im_start|> <|quad_start|> <tool_call>", "qwen2vl", CHATML(S, "", ""), U, nullptr, nullptr},
        {"<|im_start|> <|startoftext|> <tool_call> <think>", "lfm3", CHATML("<s>" S, "<think></think>", "<think>"), "<s>" U "<think>", "assistant\n<think>",
         "assistant\n<think></think>"},
        {"<|im_start|> <|startoftext|>", "lfm2", CHATML("<s>" S, "", ""), "<s>" U, nullptr, nullptr},
        {"<|im_start|>", "llama", CHATML(S, "", ""), U, nullptr, nullptr},
        {"<|im_start|> <|im_sep|>", "phi3", "<|im_start|>system<|im_sep|>S<|im_end|><|im_start|>user<|im_sep|>U<|im_end|><|im_start|>assistant<|im_sep|>A<|im_end|>"
                                            "<|im_start|>user<|im_sep|>V<|im_end|><|im_start|>assistant<|im_sep|>",
         "<|im_start|>user<|im_sep|>U<|im_end|><|im_start|>assistant<|im_sep|>", nullptr, nullptr},
        {"<|start_header_id|> <|eom_id|>", "llama",
         "<s>" LLAMA("system", TODAY "S<|eot_id|>") LLAMA("user", "U<|eot_id|>") LLAMA("assistant", "A<|eot_id|>") LLAMA("user", "V<|eot_id|>") LLAMA("assistant", ""),
         "<s>" LLAMA("system", TODAY "<|eot_id|>") LLAMA("user", "U<|eot_id|>") LLAMA("assistant", ""), nullptr, nullptr, "SUA"},
        {"<|start_header_id|>", "llama",
         "<s>" LLAMA("system", "S<|eot_id|>") LLAMA("user", "U<|eot_id|>") LLAMA("assistant", "A<|eot_id|>") LLAMA("user", "V<|eot_id|>") LLAMA("assistant", ""),
         "<s>" LLAMA("user", "U<|eot_id|>") LLAMA("assistant", ""), nullptr, nullptr, "SUA"},
        {"<|header_start|>", "llama4", "<s><|header_start|>system<|header_end|>\n\nS<|eot|><|header_start|>user<|header_end|>\n\nU<|eot|><|header_start|>assistant"
                                       "<|header_end|>\n\nA<|eot|><|header_start|>user<|header_end|>\n\nV<|eot|><|header_start|>assistant<|header_end|>\n\n",
         "<s><|header_start|>user<|header_end|>\n\nU<|eot|><|header_start|>assistant<|header_end|>\n\n", nullptr, nullptr, "S"},
        {"<start_of_turn>", "gemma3", "<s><start_of_turn>user\nS\n\nU<end_of_turn>\n<start_of_turn>model\nA<end_of_turn>\n<start_of_turn>user\nV<end_of_turn>\n"
                                      "<start_of_turn>model\n",
         "<s><start_of_turn>user\nU<end_of_turn>\n<start_of_turn>model\n", nullptr, nullptr, "UA"},
        {"<|turn>", "gemma4", "<s><|turn>system\nS<turn|>\n<|turn>user\nU<turn|>\n<|turn>model\nA<turn|>\n<|turn>user\nV<turn|>\n<|turn>model\n",
         "<s><|turn>user\nU<turn|>\n<|turn>model\n", "<s><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nU<turn|>\n<|turn>model\n",
         "<s><|turn>user\nU<turn|>\n<|turn>model\n", "SUA"},
        {"<|start|> <|channel|> <|end|>", "gpt-oss",
         HARMONY "<|start|>developer<|message|># Instructions\n\nS\n\n<|end|><|start|>user<|message|>U<|end|>"
                 "<|start|>assistant<|channel|>final<|message|>A<|end|><|start|>user<|message|>V<|end|><|start|>assistant",
         HARMONY "<|start|>user<|message|>U<|end|><|start|>assistant", nullptr, nullptr},
        {"[INST] [SYSTEM_PROMPT]", "mistral3", "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][INST]U[/INST]A</s>[INST]V[/INST]", "<s>[INST]U[/INST]", nullptr, nullptr},
        {"[INST] <0x0A>", "llama", "<s>[INST] U[/INST] A</s>[INST] S\n\nV[/INST]", "<s>[INST] U[/INST]", nullptr, nullptr, "A"},
        {"[INST]", "llama", "<s>[INST]U[/INST]A</s>[INST]S\n\nV[/INST]", "<s>[INST]U[/INST]", nullptr, nullptr},
        {"<|assistant|> <|user|> <|end|> <|/tool|>", "phi3", "<|system|>S<|end|><|user|>U<|end|><|assistant|>A<|end|><|user|>V<|end|><|assistant|>",
         "<|user|>U<|end|><|assistant|>", nullptr, nullptr},
        {"<|assistant|> <|user|> <|end|>", "phi3", "<|system|>\nS<|end|>\n<|user|>\nU<|end|>\n<|assistant|>\nA<|end|>\n<|user|>\nV<|end|>\n<|assistant|>\n",
         "<|user|>\nU<|end|>\n<|assistant|>\n", nullptr, nullptr},
        {"<sop> <|user|> <|assistant|> <think>", "deepseek2", "[gMASK]<sop><|system|>S<|user|>U<|assistant|></think>A<|user|>V<|assistant|><think>",
         "[gMASK]<sop><|user|>U<|assistant|><think>", "<|assistant|><think>", "<|assistant|></think>", "A"},
        {"<sop> <|user|> <|assistant|>", "glm4", "[gMASK]<sop><|system|>\nS<|user|>\nU<|assistant|>\nA<|user|>\nV<|assistant|>",
         "[gMASK]<sop><|user|>\nU<|assistant|>", nullptr, nullptr},
        {"<｜User｜> <think>", "qwen2", "<s>S<｜User｜>U<｜Assistant｜>A</s><｜User｜>V<｜Assistant｜><think>\n", "<s><｜User｜>U<｜Assistant｜><think>\n", nullptr, nullptr},
        {"<｜User｜> <think> <|start_header_id|> <|eom_id|> <|im_start|>", "llama", "<s>S<｜User｜>U<｜Assistant｜>A</s><｜User｜>V<｜Assistant｜><think>\n",
         "<s><｜User｜>U<｜Assistant｜><think>\n", nullptr, nullptr},
        {"<｜User｜> <｜completion｜>", "deepseek2", "<s>S\n\nUser: U\n\nAssistant: A</s>User: V\n\nAssistant:", "<s>User: U\n\nAssistant:", nullptr, nullptr},
        {"<｜User｜>", "deepseek2", "<s>S<｜User｜>U<｜Assistant｜>A</s><｜User｜>V<｜Assistant｜>", "<s><｜User｜>U<｜Assistant｜>", nullptr, nullptr},
        {"<|start_of_role|>", "granite", "<|start_of_role|>system<|end_of_role|>S<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>U<|end_of_text|>\n"
                                         "<|start_of_role|>assistant<|end_of_role|>A<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>V<|end_of_text|>\n"
                                         "<|start_of_role|>assistant<|end_of_role|>",
         "<|start_of_role|>user<|end_of_role|>U<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>", nullptr, nullptr},
    };
#undef CHATML
#undef S
#undef U
#undef LLAMA
#undef TODAY
#undef HARMONY
    for (const Family& f : families) {
        std::string warning;
        const auto prompt = [&](const char* messages, int think, bool adds_bos = false) {
            return prompt_of("", {messages, adds_bos, think, true, f.arch}, &warning, f.tokens);
        };
        expect(f.tokens, prompt(kTurns, -1), f.turns);
        CHECK(warning == "the model file has no chat template");
        expect(f.tokens, prompt(kAlone, -1), f.alone);
        for (const int think : {0, 1}) {
            const char* want = think == 1 ? f.think : f.no_think;
            const std::string got = prompt(kAlone, think);
            CHECK(got.find(want != nullptr ? want : f.alone) != got.npos && (want == nullptr || got.substr(got.size() - std::string(want).size()) == want));
        }
        const std::string blanks = prompt(R"({"system": "\tS\t", "user": "\tU\t", "assistant": "\tA\t", "user": "V"})", -1);
        for (const char c : {'S', 'U', 'A'}) {
            const std::string text(1, c);
            const bool kept = blanks.find("\t" + text + "\t") != blanks.npos;
            CHECK(kept == (std::string(f.trimmed).find(c) == std::string::npos));
            CHECK(kept || (blanks.find("\t" + text) == blanks.npos && blanks.find(text + "\t") == blanks.npos));
        }
        const std::string turns = f.turns;
        expect(f.tokens, prompt(kTurns, -1, true), turns.substr(turns.compare(0, 3, "<s>") == 0 ? 3 : 0));
    }
    // Gemma's template takes blanks from what the user says, but not from the system message in front of it. A later
    // system message, which it refuses, goes to the next question.
    std::string warning;
    expect("blanks", prompt_of("", {R"({"system": " S ", "user": "\n U "})"}, &warning, "<start_of_turn>"),
           "<s><start_of_turn>user\n S \n\nU<end_of_turn>\n<start_of_turn>model\n");
    expect("later system", prompt_of("", {R"({"user": "U", "assistant": "A", "system": "S", "user": "V"})"}, &warning, "<start_of_turn>"),
           "<s><start_of_turn>user\nU<end_of_turn>\n<start_of_turn>model\nA<end_of_turn>\n<start_of_turn>user\nS\n\nV<end_of_turn>\n<start_of_turn>model\n");
    expect("only system", prompt_of("", {R"({"system": "S"})"}, &warning, "<start_of_turn>"), "<s><start_of_turn>user\nS<end_of_turn>\n<start_of_turn>model\n");
    // Words of a template are no tokens, and neither is what most vocabularies have.
    for (const char* tokens : {"", "<|user|> <|assistant|> <|endoftext|>", "<s> </s> <0x0A>"}) {
        const std::string err = prompt_of("", {kLong}, nullptr, tokens);
        CHECK(err.substr(0, 7) == "error: " && err.find("no chat template") != err.npos && err.find("vocabulary") != err.npos);
    }
}

} // namespace

int main() {
    test_prompts();
    test_broken_templates();
    test_no_template();
    std::printf("chat template tests passed\n");
    return 0;
}
