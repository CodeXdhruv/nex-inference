#include "app/commands.h"
#include "app/models.h"
#include "app/options.h"
#include "app/reply.h"
#include "engine.h"
#include "model/arch.h"
#include "model/gguf.h"
#include "model/model.h"
#include "runtime/executor.h"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace eng::app;

namespace {

int fail(const std::string& message, int status = 1) {
    std::fprintf(stderr, "nex: %s\n", plain(message).c_str());
    return status;
}

// The command line makes no sense.
int misused(const std::string& message) {
    return fail(message, 2);
}

// What Ctrl-C stops: an answer if there is one, otherwise the program.
eng_session* volatile g_session = nullptr;
volatile std::sig_atomic_t g_interrupted = 0;

void on_interrupt(int) {
    if (g_session == nullptr || g_interrupted != 0) {
        _exit(130);
    }
    g_interrupted = 1;
    eng_cancel(g_session);
}

// Prints an answer while it is generated.
struct Printer {
    ReplySplitter splitter;
    bool color;
    bool thinking; // print the reasoning
    bool dim = false;
    std::string reasoning; // printed or not
    std::string answer;

    void show() {
        if (thinking && !splitter.reasoning.empty()) {
            if (color && !dim) {
                std::fputs("\x1b[2m", stdout);
                dim = true;
            }
            std::fwrite(splitter.reasoning.data(), 1, splitter.reasoning.size(), stdout);
        }
        reasoning += splitter.reasoning;
        if (!splitter.answer.empty()) {
            if (answer.empty()) {
                end_reasoning();
            }
            std::fwrite(splitter.answer.data(), 1, splitter.answer.size(), stdout);
        }
        answer += splitter.answer;
        splitter.reasoning.clear();
        splitter.answer.clear();
        std::fflush(stdout);
    }

    void end_reasoning() {
        std::fputs(dim ? "\x1b[0m" : "", stdout);
        dim = false;
        if (thinking && !reasoning.empty()) {
            std::fputs("\n\n", stdout);
        }
    }

    void finish() {
        splitter.finish();
        show();
        if (answer.empty()) {
            end_reasoning();
        } else if (answer.back() != '\n') {
            std::putchar('\n');
        }
        std::fflush(stdout);
    }

    static int on_text(const char* text, size_t size, void* user) {
        auto& p = *static_cast<Printer*>(user);
        p.splitter.add({text, size});
        p.show();
        return std::ferror(stdout); // the disk is full, for example
    }
};

// A model and the conversation with it.
class Chat {
public:
    Chat(Options& options, const char* more_context) : o_(options), more_context_(more_context) {}
    ~Chat() {
        g_session = nullptr;
        eng_session_free(session_);
        eng_model_free(model_);
    }
    Chat(const Chat&) = delete;
    Chat& operator=(const Chat&) = delete;

    bool open(const std::string& name) {
        FoundModel found;
        std::string err;
        if (!resolve_model(name, found, err)) {
            fail(err);
            return false;
        }
        if (eng_model_load(found.path.c_str(), &model_) != ENG_OK) {
            fail(found.path + ": " + eng_last_error());
            return false;
        }
        params_ = eng_model_params(model_);
        o_.apply(params_);
        if (eng_session_new(model_, &params_, &session_) != ENG_OK) {
            fail(eng_last_error());
            return false;
        }
        if (const char* warning = eng_last_error(); *warning != '\0') {
            note(warning);
        }
        clear();
        return true;
    }

    void clear() {
        messages_.clear();
        text_.clear();
        if (!o_.system.empty()) {
            messages_.emplace_back("system", o_.system);
        }
    }

    // Answers `text` and prints it. Returns false if there is no answer.
    bool ask(const std::string& text) {
        messages_.emplace_back("user", text);
        const std::string prompt = render();
        const bool terminal = isatty(STDOUT_FILENO) != 0;
        Printer printer{ReplySplitter(o_.raw ? "" : prompt), terminal && std::getenv("NO_COLOR") == nullptr,
                        o_.show_thinking < 0 ? terminal : o_.show_thinking != 0, false, {}, {}};
        g_interrupted = 0;
        g_session = session_;
        eng_status st = ENG_OK;
        do { // again, if Ctrl-C came too late for the answer before this one
            st = eng_generate(session_, prompt.c_str(), Printer::on_text, &printer);
        } while (st == ENG_CANCELLED && g_interrupted == 0 && std::ferror(stdout) == 0);
        g_session = nullptr;
        const std::string err = eng_last_error();
        printer.finish();

        eng_stats stats{};
        stats.struct_size = sizeof(stats);
        const bool counted = eng_session_stats(session_, &stats) == ENG_OK;
        const bool full = stats.finish == ENG_FINISH_CONTEXT || (st == ENG_CONTEXT_FULL && !(printer.answer + printer.reasoning).empty());
        if (st != ENG_OK && st != ENG_CANCELLED && !full) {
            fail(err + (st == ENG_CONTEXT_FULL ? "; " + more_context_ : ""));
            messages_.pop_back();
            return false;
        }
        if (full) {
            note("the answer is cut short, because the context is full; " + more_context_);
        } else if (stats.finish == ENG_FINISH_LENGTH) {
            note("the answer is cut short after " + std::to_string(stats.generated_tokens) + " tokens, as --max-tokens asks");
        }
        if (printer.answer.empty() && !printer.reasoning.empty() && !printer.thinking) {
            note("the model only got as far as its reasoning, see --show-thinking and --no-think");
        }
        if (o_.stats && counted) {
            print_stats(stats);
        }
        messages_.emplace_back("assistant", with_reasoning(printer.reasoning, printer.answer));
        text_ = prompt + messages_.back().second;
        return true;
    }

private:
    static void note(const std::string& text) { std::fprintf(stderr, "[%s]\n", text.c_str()); }

    static void print_stats(const eng_stats& s) {
        const uint32_t read = s.prompt_tokens - std::min(s.cached_tokens, s.prompt_tokens);
        const uint32_t passes = s.generated_tokens - (s.finish == ENG_FINISH_LENGTH ? 1 : 0); // the last token was not evaluated
        std::fprintf(stderr, "[prompt: %u tokens, %u from the cache, %.1f/s; answer: %u tokens, %.1f/s", s.prompt_tokens, s.cached_tokens,
                     s.prefill_seconds > 0 ? read / s.prefill_seconds : 0.0, s.generated_tokens,
                     s.decode_seconds > 0 ? passes / s.decode_seconds : 0.0);
        if (s.drafted_tokens != 0) {
            std::fprintf(stderr, "; %u of %u guesses right", s.accepted_tokens, s.drafted_tokens);
        }
        std::fputs("]\n", stderr);
    }

    // The conversation as a prompt.
    std::string render() {
        if (!o_.raw) {
            std::vector<eng_message> all;
            for (const auto& [role, content] : messages_) {
                all.push_back({role.c_str(), content.c_str()});
            }
            const uint32_t think = params_.json_mode != 0 ? ENG_CHAT_NO_THINK : o_.chat_flags;
            char* prompt = nullptr;
            const eng_status st = eng_chat_format(model_, all.data(), all.size(), ENG_CHAT_ADD_ASSISTANT | think, &prompt);
            const std::string reason = eng_last_error();
            if (!reason.empty() && !warned_) {
                note(reason + (st == ENG_OK ? "; using the usual format of its family" : "; continuing the text as it is"));
                warned_ = true;
            }
            if (st == ENG_OK) {
                std::string s = prompt;
                eng_string_free(prompt);
                return s;
            }
            o_.raw = true;
        }
        return text_ + (text_.empty() ? o_.system : "") + messages_.back().second;
    }

    Options& o_;
    const std::string more_context_; // what to do when the context is full
    eng_model* model_ = nullptr;
    eng_session* session_ = nullptr;
    eng_params params_{};
    std::vector<std::pair<std::string, std::string>> messages_; // role and content
    std::string text_;                                          // without a chat template: everything so far
    bool warned_ = false;
};

bool read_all(std::FILE* f, std::string& out) {
    char buf[4096];
    for (size_t n = 0; (n = std::fread(buf, 1, sizeof(buf), f)) > 0;) {
        out.append(buf, n);
    }
    return std::ferror(f) == 0;
}

int run_command(Options& o) {
    std::string prompt;
    size_t words = 1;
    if (!o.prompt_file.empty()) {
        const bool standard = o.prompt_file == "-";
        std::FILE* f = standard ? stdin : std::fopen(o.prompt_file.c_str(), "rb");
        const bool ok = f != nullptr && read_all(f, prompt);
        if (f != nullptr && !standard) {
            std::fclose(f);
        }
        if (!ok) {
            return fail("cannot read " + o.prompt_file);
        }
    } else if (o.words.size() > 1) {
        prompt = o.words[1];
        words = 2;
    } else if (!read_all(stdin, prompt)) {
        return fail("cannot read the prompt");
    }
    prompt.erase(std::remove(prompt.begin(), prompt.end(), '\0'), prompt.end()); // it would end the prompt
    while (words == 1 && !o.raw && !prompt.empty() && prompt.back() == '\n') { // the end of the last line of a file
        prompt.pop_back();
    }
    if (o.words.size() == words + 1) { // the old way to give a limit
        char* end = nullptr;
        const unsigned long n = std::strtoul(o.words[words].c_str(), &end, 10);
        if (*end == '\0' && n > 0 && n < UINT32_MAX) {
            o.max_tokens = static_cast<uint32_t>(n);
            ++words;
        }
    }
    if (o.words.size() != words) {
        return misused("too many arguments; put the prompt in quotes");
    }
    if (prompt.empty()) {
        return fail("the prompt is empty");
    }
    Chat chat(o, "see --ctx");
    const bool ok = chat.open(o.words[0]) && chat.ask(prompt);
    return g_interrupted != 0 ? 130 : ok ? 0 : 1;
}

// Reads a line; one that ends with a backslash goes on in the next.
bool read_line(std::string& out, bool prompts) {
    out.clear();
    const char* mark = ">>> ";
    for (;;) {
        std::fputs(prompts ? mark : "", stdout);
        std::fflush(stdout);
        bool any = false;
        int c = 0;
        while ((c = std::getchar()) != EOF && c != '\n') {
            out.append(c != '\0' ? 1 : 0, static_cast<char>(c));
            any = true;
        }
        if (!out.empty() && out.back() == '\r') { // a file from Windows
            out.pop_back();
        }
        if (c == EOF && !any) {
            return !out.empty();
        }
        if (c == EOF || out.empty() || out.back() != '\\') {
            return true;
        }
        out.back() = '\n';
        mark = "... ";
    }
}

int load_command(Options& o) {
    if (o.words.size() != 1) {
        return misused("usage: nex load [options] MODEL");
    }
    Chat chat(o, "/clear starts a new conversation, --ctx sets the size");
    if (!chat.open(o.words[0])) {
        return 1;
    }
    const bool terminal = isatty(STDIN_FILENO) != 0;
    constexpr const char* help = "/clear starts a new conversation, /system TEXT also sets its system message, /exit ends.\n"
                                 "A line that ends with \\ goes on in the next one. Ctrl-C stops an answer.\n";
    std::fputs(terminal ? help : "", stdout);
    bool ok = true;
    for (std::string line; read_line(line, terminal);) {
        if (line == "/exit" || line == "/bye" || line == "/quit") {
            break;
        }
        if (line == "/clear" || line == "/system" || line.compare(0, 8, "/system ") == 0) {
            if (line != "/clear") {
                o.system = line.substr(std::min<size_t>(8, line.size()));
            }
            chat.clear();
        } else if (line == "/help" || line == "/?") {
            std::fputs(help, stdout);
        } else if (line[0] == '/' && line.find('/', 1) >= line.find(' ')) { // not a path
            fail("no such command: " + line.substr(0, line.find(' ')) + ", see /help; a space in front makes it a question");
        } else if (!line.empty()) {
            ok = chat.ask(line) && ok;
        }
    }
    return ok || terminal ? 0 : 1; // whoever types has seen the error
}

int list_command() {
    const std::vector<FoundModel> models = find_models();
    if (models.empty()) {
        std::puts("No models found. Set NEX_MODELS_DIR to a directory with GGUF files, or try nex scan DIRECTORY.");
        return 0;
    }
    size_t width = 4;
    for (const FoundModel& m : models) {
        width = std::max(width, m.name.size());
    }
    std::printf("%-*s  %8s  %-8s  %s\n", static_cast<int>(width), "NAME", "SIZE", "WEIGHTS", "ARCHITECTURE");
    for (const FoundModel& m : models) {
        std::printf("%-*s  %8s  %-8s  %s%s\n", static_cast<int>(width), plain(m.name).c_str(), size_text(m.size).c_str(), m.type.c_str(),
                    m.arch.empty()                       ? "not a readable GGUF file"
                    : eng::find_arch(m.arch) == nullptr ? (plain(m.arch) + " (not supported)").c_str()
                                                         : m.arch.c_str(),
                    m.shares_name ? ("  " + plain(m.path)).c_str() : "");
    }
    return 0;
}

int scan_command(const Options& o) {
    const char* home = std::getenv("HOME");
    const std::string dir = o.words.empty() ? (home != nullptr ? home : ".") : o.words[0];
    size_t found = 0;
    std::string err;
    if (!scan_models(dir, found, err)) {
        return fail(err);
    }
    std::printf("%zu GGUF files found in %s; nex list shows them from now on\n", found, dir.c_str());
    return 0;
}

int info_command(const Options& o) {
    FoundModel found;
    std::string err;
    if (o.words.size() != 1) {
        return misused("usage: nex info MODEL");
    }
    eng::platform::MappedFile file;
    eng::GgufFile gguf;
    if (!resolve_model(o.words[0], found, err) || !eng::platform::map_file_readonly(found.path.c_str(), file, err) ||
        !eng::parse_gguf(file.data, file.size, gguf, err)) {
        return fail(err);
    }
    const auto text = [&](const std::string& key) {
        const eng::GgufValue* v = gguf.get_kv(key);
        std::string s;
        uint32_t n = 0;
        float f = 0.0f;
        if (v == nullptr || v->as_str(s)) {
            return s;
        }
        if (v->as_u32(n)) {
            return std::to_string(n);
        }
        char buf[32] = "varies"; // a list with a number per layer
        if (v->as_f32(f)) {
            std::snprintf(buf, sizeof(buf), "%g", static_cast<double>(f));
        }
        return std::string(buf);
    };
    const auto line = [](const char* name, const std::string& value) {
        if (!value.empty()) {
            std::printf("%-14s %s\n", name, plain(value).c_str());
        }
    };
    uint64_t weights = 0;
    std::vector<std::pair<std::string, uint64_t>> types; // weights of each type
    for (const eng::GgufTensorInfo& t : gguf.tensors) {
        uint64_t n = 1;
        for (const uint64_t d : t.dims) {
            n *= d;
        }
        weights += n;
        const std::string name = eng::ggml_type_name(t.type);
        const auto at = std::find_if(types.begin(), types.end(), [&](const auto& p) { return p.first == name; });
        if (at == types.end()) {
            types.emplace_back(name, n);
        } else {
            at->second += n;
        }
    }
    sort_few(types, [](const auto& a, const auto& b) { return a.second > b.second; });
    std::string mix;
    for (const auto& [name, n] : types) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%s%s %.1f%%", mix.empty() ? "" : ", ", name.c_str(), 100.0 * static_cast<double>(n) / static_cast<double>(weights));
        mix += buf;
    }
    const std::string arch = text("general.architecture");
    line("name", text("general.name"));
    line("file", found.path);
    line("size", size_text(file.size));
    line("architecture", arch + (eng::find_arch(arch) != nullptr ? "" : " (not supported)"));
    line("parameters", std::to_string(weights / 1000000) + " million");
    line("weights", mix);
    constexpr const char* rest[][2] = {{"layers", ".block_count"}, {"embedding", ".embedding_length"}, {"heads", ".attention.head_count"},
                                       {"kv heads", ".attention.head_count_kv"}, {"experts", ".expert_count"}, {"context", ".context_length"},
                                       {"tokenizer", "tokenizer.ggml.model"}, {"splits like", "tokenizer.ggml.pre"}, {"temperature", "general.sampling.temp"},
                                       {"top-k", "general.sampling.top_k"}, {"top-p", "general.sampling.top_p"}, {"min-p", "general.sampling.min_p"},
                                       {"repeat penalty", "general.sampling.penalty_repeat"}};
    for (const auto& [name, key] : rest) {
        line(name, text(key[0] == '.' ? arch + key : key));
    }
    line("chat template", gguf.get_kv("tokenizer.chat_template") != nullptr ? "yes" : "no");
    return 0;
}

int bench_command(Options& o) {
    FoundModel found;
    std::string err;
    if (o.words.size() != 1) {
        return misused("usage: nex bench [options] MODEL");
    }
    if (!resolve_model(o.words[0], found, err)) {
        return fail(err);
    }
    eng_params p = eng_default_params();
    o.apply(p);
    eng::ExecParams ep;
    ep.n_ctx = std::max(p.n_ctx, o.bench_prompt + o.bench_decode);
    ep.n_threads = p.n_threads;
    ep.kv = p.kv_type == 1 ? eng::KvType::Q8 : eng::KvType::F16;
    eng::Model model;
    eng::Executor exec;
    const auto seconds = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const double start = seconds();
    if (!model.load(found.path.c_str(), err) || !exec.init(model, ep, err)) {
        return fail(err);
    }
    std::printf("%s, %s, %u threads, %u tokens of context, loaded in %.2f s\n", found.name.c_str(), exec.params().backend->name, ep.n_threads,
                exec.params().n_ctx, seconds() - start);
    std::vector<uint32_t> prompt;
    for (uint32_t i = 0; i < o.bench_prompt; ++i) {
        prompt.push_back((100 + i * 7919) % std::min<uint32_t>(5000, exec.n_vocab()));
    }
    exec.set_best_only(true); // like a session at temperature 0
    exec.set_logit_cap(false);
    std::vector<double> speeds[2]; // prefill, decode
    for (uint32_t r = 0; r < o.bench_repeat; ++r) {
        exec.state().reset();
        const double t0 = seconds();
        bool ok = exec.eval(prompt.data(), prompt.size(), eng::Logits::Last);
        const double t1 = seconds();
        for (uint32_t i = 0; i < o.bench_decode && ok; ++i) {
            const float* logits = exec.logits();
            const auto token = static_cast<uint32_t>(std::max_element(logits, logits + exec.n_vocab()) - logits);
            ok = exec.eval(&token, 1, eng::Logits::Last);
        }
        if (!ok) {
            return fail("the model allows only " + std::to_string(exec.params().n_ctx) + " tokens");
        }
        speeds[0].push_back(o.bench_prompt / (t1 - t0));
        speeds[1].push_back(o.bench_decode / (seconds() - t1));
    }
    for (int i = 0; i < 2; ++i) {
        sort_few(speeds[i], [](double a, double b) { return a < b; });
        std::printf("%-8s %6u tokens  %8.1f tokens/s  (%.1f to %.1f in %u runs)\n", i == 0 ? "prompt" : "answer", i == 0 ? o.bench_prompt : o.bench_decode,
                    speeds[i][speeds[i].size() / 2], speeds[i].front(), speeds[i].back(), o.bench_repeat);
    }
    std::puts("The answer is made of the likeliest tokens (--temp 0), one at a time (--draft off).");
    return 0;
}

constexpr const char* kUsage = "nex runs language models from GGUF files.\n"
                               "\n"
                               "  nex list                      models on this machine\n"
                               "  nex run MODEL [\"PROMPT\"]      answer one prompt; without one, read it from standard input\n"
                               "  nex load MODEL                chat\n"
                               "  nex serve MODEL               HTTP server with the chat API of OpenAI\n"
                               "  nex bench MODEL               measure the speed\n"
                               "  nex info MODEL                what is in the file\n"
                               "  nex scan [DIRECTORY]          look for GGUF files and remember them\n"
                               "\n"
                               "MODEL is a file or a name from nex list. nex COMMAND --help shows the options.\n";

} // namespace

int main(int argc, char** argv) {
    const std::string command = argc > 1 ? argv[1] : "help";
    if (command == "help" || command == "--help" || command == "-h") {
        std::fputs(kUsage, stdout);
        return 0;
    }
    if (command == "serve") {
        return serve_command(argc, argv, 2);
    }
    const Command kind = command == "run" ? kRun : command == "load" ? kLoad : command == "bench" ? kBench : kOther;
    if (kind == kOther && command != "list" && command != "info" && command != "scan") {
        return misused("unknown command " + command + ", see nex help");
    }
    Options o;
    std::string err;
    if (!read_options(argc, argv, 2, kind, o, err)) {
        return misused(err);
    }
    if ((command == "list" && !o.words.empty()) || (command == "scan" && o.words.size() > 1)) {
        return misused(command == "list" ? "usage: nex list" : "usage: nex scan [DIRECTORY]");
    }
    if (o.help || (o.words.empty() && command != "list" && command != "scan")) {
        const std::string help = options_help(kind);
        std::fprintf(o.help ? stdout : stderr, "%s%s%s", kUsage, help.empty() ? "" : ("\noptions of nex " + command + ":\n").c_str(), help.c_str());
        return o.help ? 0 : 2;
    }
    struct sigaction action{};
    action.sa_handler = on_interrupt;
    sigaction(SIGINT, &action, nullptr);
    const bool asks = command == "run" && o.words.size() == 1 && o.prompt_file.empty() && isatty(STDIN_FILENO) != 0;
    const int status = command == "load" || asks ? load_command(o)
                       : command == "run"        ? run_command(o)
                       : command == "bench"      ? bench_command(o)
                       : command == "info"       ? info_command(o)
                       : command == "scan"       ? scan_command(o)
                                                 : list_command();
    return std::fflush(stdout) != 0 || std::ferror(stdout) != 0 ? fail("cannot write the output") : status;
}
