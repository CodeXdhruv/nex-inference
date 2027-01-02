#include "app/options.h"

#include "platform/platform.h"
#include "text/value.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

namespace eng::app {

namespace {

constexpr uint32_t kChat = kRun | kLoad;
constexpr uint32_t kText = kChat | kServe;
constexpr uint32_t kAll = kText | kBench;

enum Id : int {
    Threads, Ctx, Kv, Gpu, Draft, MaxTokens, Temp, TopK, TopP, MinP, RepeatPenalty, Seed, Stop, Json,
    System, PromptFile, Raw, Think, NoThink, ShowThinking, HideThinking, Stats, Host, Port, Prompt, Decode, Repeat,
};

struct Flag {
    Id id;
    uint32_t commands;
    const char* name;
    const char* value; // nullptr: takes none
    const char* help;
};

constexpr Flag kFlags[] = {
    {Threads, kAll, "threads", "N", "threads to use, up to 1024 (default: one per physical core)"},
    {Ctx, kAll, "ctx", "N", "context size in tokens (default: 8192 or what the model allows; for nex bench what it needs)"},
    {Kv, kAll, "kv", "f16|q8", "precision of the KV cache (default: f16)"},
    {Gpu, kText, "gpu", nullptr, "use Metal, if built with it"},
    {Draft, kText, "draft", "N|auto|off", "tokens to guess ahead, up to 1024 (default: auto)"},
    {MaxTokens, kText, "max-tokens", "N", "longest answer, at least 1 (default: until the model ends it)"},
    {Temp, kText, "temp", "X", "temperature up to 100, 0 = always the likeliest token (default: what the file says, or 0)"},
    {TopK, kText, "top-k", "N", "choose among the N likeliest tokens, 0 = all"},
    {TopP, kText, "top-p", "X", "choose among the likeliest tokens that add up to X, 0 to 1"},
    {MinP, kText, "min-p", "X", "leave out tokens less likely than X times the best, 0 to 1"},
    {RepeatPenalty, kText, "repeat-penalty", "X", "make recent tokens less likely, 0.01 to 100, 1 = off"},
    {Seed, kText, "seed", "N", "make sampling repeatable"},
    {Stop, kText, "stop", "TEXT", "end the answer at this text; may be given several times"},
    {Json, kChat, "json", nullptr, "answer with valid JSON only; --stop has no effect then"},
    {System, kChat, "system", "TEXT", "system message"},
    {PromptFile, kRun, "prompt-file", "PATH", "read the prompt from a file, - = standard input"},
    {Raw, kChat, "raw", nullptr, "continue the text as it is, without the chat template"},
    {Think, kChat, "think", nullptr, "ask the model to reason first, if it can"},
    {NoThink, kChat, "no-think", nullptr, "ask it not to"},
    {ShowThinking, kChat, "show-thinking", nullptr, "print the reasoning also if the output is not a terminal"},
    {HideThinking, kChat, "hide-thinking", nullptr, "print only the answer"},
    {Stats, kText, "stats", nullptr, "print token counts and speed"},
    {Host, kServe, "host", "ADDRESS", "address to listen on (default: 127.0.0.1, only this machine)"},
    {Port, kServe, "port", "N", "port, 0 = any free one (default: 8080)"},
    {Prompt, kBench, "prompt", "N", "tokens to read (default: 128)"},
    {Decode, kBench, "decode", "N", "tokens to generate, as with --temp 0 --draft off (default: 32)"},
    {Repeat, kBench, "reps", "N", "runs, of which the median counts (default: 3)"},
};

template <class T>
bool whole(const char* s, uint64_t min, uint64_t max, T& out) {
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (s[0] < '0' || s[0] > '9' || *end != '\0' || errno != 0 || v < min || v > max) {
        return false;
    }
    out = static_cast<T>(v);
    return true;
}

bool real(const char* s, float min, float max, float& out) {
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    if (end == s || *end != '\0' || !(v >= min && v <= max)) {
        return false;
    }
    out = v;
    return true;
}

// Options that change `p`. Returns false if the value makes no sense.
bool set_param(int id, const char* v, eng_params& p) {
    switch (id) {
        case Threads: return whole(v, 1, 1024, p.n_threads);
        case Ctx: return whole(v, 1, UINT32_MAX, p.n_ctx);
        case MaxTokens: return whole(v, 1, UINT32_MAX, p.max_tokens);
        case Temp: return real(v, 0.0f, 100.0f, p.temperature);
        case TopK: return whole(v, 0, INT32_MAX, p.top_k);
        case TopP: return real(v, 0.0f, 1.0f, p.top_p);
        case MinP: return real(v, 0.0f, 1.0f, p.min_p);
        case RepeatPenalty: return real(v, 0.01f, 100.0f, p.repeat_penalty);
        case Seed: return whole(v, 0, UINT64_MAX, p.seed);
        case Gpu: p.use_gpu = 1; return true;
        case Json: p.json_mode = 1; return true;
        case Kv:
            p.kv_type = std::strcmp(v, "q8") == 0 ? 1 : 0;
            return p.kv_type == 1 || std::strcmp(v, "f16") == 0;
        case Draft:
            p.draft_max = ENG_DRAFT_AUTO;
            return std::strcmp(v, "auto") == 0 || whole(std::strcmp(v, "off") == 0 ? "0" : v, 0, 1024, p.draft_max);
        default: return true;
    }
}

// The others.
bool set_other(int id, const char* v, Options& o) {
    switch (id) {
        case System: o.system = v; return true;
        case PromptFile: o.prompt_file = v; return true;
        case Raw: o.raw = true; return true;
        case Think: o.chat_flags = ENG_CHAT_THINK; return true;
        case NoThink: o.chat_flags = ENG_CHAT_NO_THINK; return true;
        case ShowThinking: o.show_thinking = 1; return true;
        case HideThinking: o.show_thinking = 0; return true;
        case Stats: o.stats = true; return true;
        case Seed: o.seeded = true; return true;
        case Host: o.host = v; return true;
        case Port: return whole(v, 0, UINT16_MAX, o.port);
        case Prompt: return whole(v, 1, 1000000, o.bench_prompt);
        case Decode: return whole(v, 1, 1000000, o.bench_decode);
        case Repeat: return whole(v, 1, 1000, o.bench_repeat);
        case Stop: return v[0] != '\0';
        default: return true;
    }
}

} // namespace

void Options::apply(eng_params& p) const {
    p.n_threads = platform::physical_cores();
    p.max_tokens = max_tokens;
    p.draft_max = ENG_DRAFT_AUTO;
    p.seed = std::random_device{}();
    for (const auto& [id, value] : given) {
        set_param(id, value, p);
    }
    p.n_stop = static_cast<uint32_t>(stops.size());
    p.stop = stops.data();
}

bool read_options(int argc, char** argv, int first, Command command, Options& out, std::string& err) {
    eng_params ignored{};
    bool only_words = false;
    for (int i = first; i < argc; ++i) {
        const char* arg = argv[i];
        if (only_words || arg[0] != '-' || arg[1] == '\0') {
            out.words.emplace_back(arg);
            continue;
        }
        if (std::strcmp(arg, "--") == 0) {
            only_words = true;
            continue;
        }
        if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
            out.help = true;
            return true;
        }
        const char* equals = std::strchr(arg, '=');
        const std::string name = equals != nullptr ? std::string(arg, equals) : arg;
        const Flag* flag = nullptr;
        for (const Flag& f : kFlags) {
            if (name.compare(0, 2, "--") == 0 && name.compare(2, name.npos, f.name) == 0) {
                flag = &f;
            }
        }
        if (flag == nullptr) {
            err = "unknown option " + name + ", see --help";
            return false;
        }
        if ((flag->commands & command) == 0) {
            err = text::join({"option ", name, " does not belong to this command"});
            return false;
        }
        const char* value = equals != nullptr ? equals + 1 : nullptr;
        if (flag->value != nullptr && value == nullptr) {
            value = i + 1 < argc ? argv[++i] : nullptr;
        }
        if ((flag->value != nullptr) != (value != nullptr)) {
            err = text::join({"option ", name, value != nullptr ? " takes no value" : " needs a value: ", value != nullptr ? "" : flag->value});
            return false;
        }
        if (!set_param(flag->id, value, ignored) || !set_other(flag->id, value, out)) {
            err = text::join({"bad value for ", name, ": ", value, "\n  --", flag->name, " ", flag->value, ": ", flag->help});
            return false;
        }
        out.given.emplace_back(flag->id, value);
        if (flag->id == Stop) {
            out.stops.push_back(value);
        }
    }
    return true;
}

std::string options_help(Command command) {
    std::string help;
    for (const Flag& f : kFlags) {
        if ((f.commands & command) != 0) {
            std::string left = text::join({"  --", f.name, f.value != nullptr ? " " : "", f.value != nullptr ? f.value : ""});
            left.resize(std::max<size_t>(left.size() + 1, 27), ' ');
            help += text::join({left, f.help, "\n"});
        }
    }
    return help;
}

} // namespace eng::app
