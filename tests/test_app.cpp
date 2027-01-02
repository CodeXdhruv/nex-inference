// What the programs share: finding models, reading options, taking answers apart.
#include "app/models.h"
#include "app/options.h"
#include "app/reply.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace eng::app;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

namespace {

void expect(const std::string& got, const std::string& want) {
    if (got != want) {
        std::fprintf(stderr, "FAIL\n  want: %s\n  got:  %s\n", want.c_str(), got.c_str());
        std::exit(1);
    }
}

// A directory tree that is removed again.
struct Tree {
    std::string root;
    std::vector<std::string> made;

    Tree() {
        const char* temporary = std::getenv("TMPDIR");
        root = std::string(temporary != nullptr ? temporary : "/tmp") + "/nex_app_test_XXXXXX";
        CHECK(::mkdtemp(&root[0]) != nullptr);
        char* full = ::realpath(root.c_str(), nullptr);
        if (full != nullptr) {
            root = full;
            std::free(full);
        }
    }
    ~Tree() {
        for (size_t i = made.size(); i > 0; --i) {
            ::remove(made[i - 1].c_str());
        }
        ::rmdir(root.c_str());
    }
    void file(const std::string& name, const std::string& content) {
        for (size_t i = name.find('/'); i != name.npos; i = name.find('/', i + 1)) {
            const std::string dir = root + "/" + name.substr(0, i);
            if (::mkdir(dir.c_str(), 0755) == 0) {
                made.push_back(dir);
            }
        }
        made.push_back(root + "/" + name);
        std::FILE* f = std::fopen(made.back().c_str(), "wb");
        CHECK(f != nullptr);
        std::fwrite(content.data(), 1, content.size(), f);
        std::fclose(f);
    }
    void link(const std::string& name, const char* target) {
        made.push_back(root + "/" + name);
        CHECK(::symlink(target, made.back().c_str()) == 0);
    }
};

void put(std::string& out, uint64_t v, size_t bytes) {
    for (size_t i = 0; i < bytes; ++i) {
        out += static_cast<char>(v >> (8 * i));
    }
}

void put(std::string& out, const std::string& s) {
    put(out, s.size(), 8);
    out += s;
}

// The start of a GGUF file, with a vocabulary of so many words.
std::string gguf(const std::string& arch, uint32_t type, size_t words = 2) {
    std::string s = "GGUF";
    put(s, 3, 4);
    put(s, 0, 8);
    put(s, 5, 8);
    put(s, "general.tags");
    put(s, 9, 4);
    put(s, 8, 4);
    put(s, 2, 8);
    put(s, "a");
    put(s, "b");
    put(s, "general.sampling.temp");
    put(s, 6, 4);
    put(s, 0, 4);
    put(s, "general.architecture");
    put(s, 8, 4);
    put(s, arch);
    put(s, "tokenizer.ggml.tokens");
    put(s, 9, 4);
    put(s, 8, 4);
    put(s, words, 8);
    for (size_t i = 0; i < words; ++i) {
        put(s, "word");
    }
    put(s, "general.file_type");
    put(s, 4, 4);
    put(s, type, 4);
    return s;
}

std::string manifest(const std::string& digest) {
    return R"({"schemaVersion": 2, "layers": [{"mediaType": "application/vnd.ollama.image.license", "digest": "sha256:0"},
              {"mediaType": "application/vnd.ollama.image.model", "digest": ")" + digest + "\"}]}";
}

void test_models() {
    Tree t;
    t.file("manifests/registry.ollama.ai/library/small/1b", manifest("sha256:11"));
    t.file("manifests/registry.ollama.ai/library/small/latest", manifest("sha256:12"));
    t.file("manifests/registry.ollama.ai/ann/tuned/q8", manifest("sha256:13"));
    t.file("manifests/hf.co/bob/other/q4", manifest("sha256:14"));
    t.file("manifests/registry.ollama.ai/library/broken/1b", "{");
    t.file("manifests/registry.ollama.ai/library/missing/1b", manifest("sha256:99"));
    t.file("manifests/registry.ollama.ai/library/evil/1b", manifest("../secret.txt"));
    t.file("manifests/registry.ollama.ai/library/small/copy", manifest("sha256:11"));
    t.file("secret.txt", "x");
    t.file("blobs/sha256-11", gguf("llama", 15));
    t.file("blobs/sha256-12", gguf("nosuch", 7, 100000));
    t.file("blobs/sha256-13", gguf("llama", 7).substr(0, 60));
    t.file("blobs/sha256-14", "GGUF");
    t.file("a/b/File-Q4.GGUF", gguf("qwen2", 999));
    t.file("a/b/readme.txt", "x");
    t.link("a/again", "b");
    t.link("a/link.gguf", "b/File-Q4.GGUF");
    CHECK(::setenv("NEX_MODELS_DIR", t.root.c_str(), 1) == 0 && ::setenv("HOME", (t.root + "/home").c_str(), 1) == 0);

    std::string list;
    for (const FoundModel& m : find_models()) {
        if (m.path.compare(0, t.root.size(), t.root) == 0) { // there may be others on this machine
            list += m.name + " " + m.arch + " " + m.type + "\n";
        }
    }
    expect(list, "File-Q4 qwen2 ?\nann/tuned:q8  \nhf.co/bob/other:q4  \nlink qwen2 ?\nsmall:1b llama Q4_K_M\nsmall:copy llama Q4_K_M\nsmall:latest nosuch Q8_0\n");

    FoundModel m;
    std::string err;
    CHECK(resolve_model("SMALL:1b", m, err) && m.arch == "llama");
    CHECK(resolve_model("small", m, err) && m.name == "small:latest");
    CHECK(resolve_model("le-q4", m, err) && m.name == "File-Q4");
    CHECK(resolve_model("link", m, err) && m.arch == "qwen2"); // another name of the same file
    CHECK(!resolve_model("small:", m, err) && err.find("small:1b, small:latest") != err.npos);
    CHECK(resolve_model(t.root + "/a/b/File-Q4.GGUF", m, err) && m.name == "File-Q4");
    CHECK(!resolve_model("no such model", m, err) && err.find("no such model") != err.npos);
    // Files that end anywhere, or say they are larger than they are.
    const std::string whole = gguf("llama", 15);
    for (size_t size = 1; size <= whole.size(); ++size) {
        t.file("cut.gguf", whole.substr(0, size));
        CHECK(resolve_model(t.root + "/cut.gguf", m, err) && m.arch == (size < whole.find("llama") + 5 ? "" : "llama"));
        std::string wrong = whole;
        wrong[size - 1] = '\xFF';
        t.file("cut.gguf", wrong);
        CHECK(resolve_model(t.root + "/cut.gguf", m, err));
    }
    const std::pair<uint32_t, const char*> types[] = {{0, "F32"}, {4, "MXFP4"}, {5, "?"}, {9, "Q5_1"}, {10, "Q2_K"}, {12, "Q3_K_M"}, {18, "Q6_K"}, {21, "Q2_K_S"},
                                                      {25, "IQ4_NL"}, {30, "IQ4_XS"}, {32, "BF16"}, {35, "?"}, {38, "MXFP4"}, {39, "?"}, {UINT32_MAX, "?"}};
    for (const auto& [number, name] : types) {
        t.file("cut.gguf", gguf("llama", number));
        CHECK(resolve_model(t.root + "/cut.gguf", m, err) && m.type == name);
    }
    CHECK(size_text(398064000) == "398 MB" && size_text(2040000000) == "2.0 GB");
    CHECK(plain("a\x1b[2J\x07\x7f\n\u00e9\tb") == "a?[2J??\n\u00e9?b");
}

// Files with the same name are told apart by their paths.
void test_same_name() {
    Tree t;
    t.file("x/same.gguf", gguf("llama", 15));
    t.file("x/same-2.gguf", gguf("llama", 15));
    t.file("y/same.gguf", gguf("qwen2", 15) + "more");
    t.file("x/copy.gguf", gguf("llama", 15));
    t.file("y/copy.gguf", gguf("llama", 15));
    t.file("empty.gguf", "");
    CHECK(::setenv("NEX_MODELS_DIR", t.root.c_str(), 1) == 0);
    FoundModel m;
    std::string err;
    CHECK(!resolve_model("same", m, err));
    expect(err, "\"same\" could be " + t.root + "/x/same.gguf, " + t.root + "/y/same.gguf");
    CHECK(!resolve_model("sam", m, err) && err.find("/y/same.gguf") != err.npos && err.find(" same-2") != err.npos);
    CHECK(resolve_model("same-2", m, err) && resolve_model("copy", m, err) && m.shares_name);
    CHECK(!resolve_model("", m, err) && !resolve_model(t.root + "/empty.gguf", m, err) && err.find("empty file") != err.npos);
    CHECK(!resolve_model(t.root, m, err) && err.find("is a directory") != err.npos);
}

// Every scan adds to what nex list shows, and forgets only files that are gone from the directory it looks at.
void test_scan() {
    Tree t;
    t.file("one/a.gguf", gguf("llama", 15));
    t.file("one/b.gguf", gguf("llama", 15));
    t.file("two/c.gguf", gguf("qwen2", 15));
    t.file("home/.config/nex/models.txt", "");
    CHECK(::setenv("HOME", (t.root + "/home").c_str(), 1) == 0 && ::unsetenv("NEX_MODELS_DIR") == 0);
    const auto names = [&] {
        std::string s;
        for (const FoundModel& m : find_models()) {
            s += m.path.compare(0, t.root.size(), t.root) == 0 ? m.name + " " : "";
        }
        return s;
    };
    std::string err;
    size_t n = 0;
    CHECK(scan_models(t.root + "/one", n, err) && n == 2);
    CHECK(scan_models(t.root + "/two", n, err) && n == 1);
    expect(names(), "a b c ");
    CHECK(::remove((t.root + "/one/a.gguf").c_str()) == 0);
    t.file("one/d.gguf", gguf("llama", 15));
    CHECK(scan_models(t.root + "/one", n, err) && n == 2);
    expect(names(), "b c d ");
    CHECK(!scan_models(t.root + "/two/c.gguf", n, err) && !scan_models(t.root + "/none", n, err) && err.find("/none") != err.npos);
    expect(names(), "b c d ");
}

void test_options() {
    const auto read = [](std::vector<const char*> args, Command c, Options& o, std::string& err) {
        args.insert(args.begin(), "nex");
        return read_options(static_cast<int>(args.size()), const_cast<char**>(args.data()), 1, c, o, err);
    };
    std::string err;
    Options o;
    CHECK(read({"--temp", "0.5", "model", "--stop=a", "--stop", "b", "--threads=3", "--json", "--", "--prompt"}, kRun, o, err));
    CHECK(o.words.size() == 2 && o.words[1] == "--prompt");
    eng_params p = eng_default_params();
    p.top_k = 9;
    o.apply(p);
    CHECK(p.temperature == 0.5f && p.n_threads == 3 && p.json_mode == 1 && p.top_k == 9 && p.max_tokens == UINT32_MAX);
    CHECK(p.draft_max == ENG_DRAFT_AUTO && p.n_stop == 2 && std::string(p.stop[1]) == "b");
    for (const std::vector<const char*>& bad : std::vector<std::vector<const char*>>{
             {"--tmp", "1"}, {"-x"}, {"--temp"}, {"--temp", "a"}, {"--temp", "-1"}, {"--temp", "nan"}, {"--threads", "0"}, {"--threads", "2x"},
             {"--json=1"}, {"--port", "1"}, {"--kv", "f32"}, {"--draft", "x"}, {"--max-tokens", "-1"}, {"--stop="}}) {
        Options ignored;
        err.clear();
        CHECK(!read(bad, kRun, ignored, err) && err.find(std::string(bad[0]).substr(0, 5)) != err.npos);
    }
    CHECK(!read({"--kv", "q4"}, kRun, o, err) && err.find("f16|q8") != err.npos); // says what is right
    CHECK(!read({"--max-tokens", "0"}, kRun, o, err) && err.find("at least 1") != err.npos);
    CHECK(read({"--gpu"}, kServe, o, err) && !read({"--gpu"}, kBench, o, err)); // bench measures the CPU
    Options other;
    CHECK(read({"--draft", "off", "--kv=q8", "--seed", "18446744073709551615"}, kLoad, other, err));
    other.apply(p);
    CHECK(p.draft_max == 0 && p.kv_type == 1 && p.seed == UINT64_MAX && p.n_threads > 0);
}

// Reasoning and answer, with the text arriving in pieces of every size.
void split(const char* prompt, const std::string& text, const char* reasoning, const char* answer) {
    for (size_t size = 1; size <= text.size(); ++size) {
        ReplySplitter s(prompt);
        std::string all_reasoning;
        std::string all_answer;
        const auto take = [&] {
            all_reasoning += s.reasoning;
            all_answer += s.answer;
            s.reasoning.clear();
            s.answer.clear();
        };
        for (size_t i = 0; i < text.size(); i += size) {
            s.add(std::string_view(text).substr(i, size));
            take();
        }
        s.finish();
        take();
        expect(all_reasoning, reasoning);
        expect(all_answer, answer);
    }
}

void test_splitter() {
    split("", "Hello", "", "Hello");
    split("", " Hello <think>", "", " Hello <think>");
    split("", "<thin", "", "<thin");
    split("", "<think>\na < b </thin\n</think>\n\nHello\n", "a < b </thin", "Hello\n");
    split("", "<think>\n\n</think>\n\nHello", "", "Hello");
    split("", "<think>\nnot done", "not done", "");
    split("x<think>\n", "why\n\nso it is</think>Hello you", "why\n\nso it is", "Hello you");
    split("x<think>\n\n</think>\n\n", "Hello", "", "Hello");
    split("", "[THINK]a[/THINK]b", "a", "b");
    split("", "<|channel>thought\na<channel|>b", "a", "b");
    split("", "<|channel|>analysis<|message|>a<|end|><|start|>assistant<|channel|>final<|message|>\nb c", "a", "b c");
    split("", "<|channel|>analysis<|message|>a<|end|><|start|>b", "a", "<|start|>b");
    split("", "<|channel|>final<|message|>b", "", "b");
    ReplySplitter s("");
    s.add("<think>abc");
    CHECK(s.reasoning == "abc"); // is not held back
    s.add("d\n");
    CHECK(s.reasoning == "abcd");
    CHECK(with_reasoning("", "a") == "a");
}

} // namespace

int main() {
    test_models();
    test_same_name();
    test_scan();
    test_options();
    test_splitter();
    std::printf("app tests passed\n");
    return 0;
}
