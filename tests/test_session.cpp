// Whole generations on tiny models: what the drafter, the prefix cache, JSON mode and stop strings do to the text.
#include "tiny_model.h"

#include "engine.h"
#include "model/model.h"
#include "ops/pass.h"
#include "runtime/session.h"

#include <cctype>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <thread>
#include <unistd.h>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

using namespace eng;

namespace {

struct Answer {
    eng_status status = ENG_OK;
    std::string text;
    eng_stats stats{};
    uint32_t passes = 0;
    std::string err;
};

int append(const char* t, size_t n, void* user) {
    static_cast<std::string*>(user)->append(t, n);
    return 0;
}

Answer run(Session& s, const std::string& prompt) {
    Answer a;
    a.status = s.generate(prompt.c_str(), append, &a.text, a.err);
    a.stats = s.stats();
    a.passes = s.passes();
    return a;
}

std::unique_ptr<Session> session(const Model& m, const eng_params& p) {
    auto s = std::make_unique<Session>();
    std::string err;
    CHECK(s->init(&m, p, err));
    return s;
}

void load(Model& m, const tiny::File& f) {
    std::string err;
    const std::string path = f.write();
    const bool ok = m.load(path.c_str(), err);
    std::filesystem::remove(path); // the model has it mapped, so the next one must not write into it
    if (!ok) std::fprintf(stderr, "%s\n", err.c_str());
    CHECK(ok);
}

// A model that always follows token c by next(c): its layers add nothing, and the output row of next(c) is the
// embedding of c. No token may follow many others, because the sum of their embeddings would be noise.
tiny::File scripted(const std::function<uint32_t(uint32_t)>& next) {
    tiny::File f = tiny::transformer("llama", 1);
    f.strings("tokenizer.ggml.merges", {"^ ^"}); // every letter is a token
    f.random("blk.0.attn_output.weight", {96, tiny::kEmbd}, 0.0f);
    f.random("blk.0.ffn_down.weight", {tiny::kFf, tiny::kEmbd}, 0.0f);
    f.random("output_norm.weight", {tiny::kEmbd}, 0.0f, 1.0f);
    std::vector<float> e(tiny::kEmbd * tiny::kVocab);
    std::memcpy(e.data(), f.tensors["token_embd.weight"].data.data(), e.size() * sizeof(float));
    std::vector<float> out(e.size());
    for (uint32_t c = 0; c < tiny::kVocab; ++c) {
        for (uint32_t i = 0; i < tiny::kEmbd; ++i) out[next(c) * tiny::kEmbd + i] += e[c * tiny::kEmbd + i];
    }
    std::memcpy(f.tensors["output.weight"].data.data(), out.data(), e.size() * sizeof(float));
    return f;
}

// The alphabet in a circle, or up to a letter that ends the answer.
tiny::File alphabet(char last = '\0') {
    return scripted([=](uint32_t c) -> uint32_t {
        const char ch = static_cast<char>('!' + c);
        if (ch == last) return 95; // <|special95|> is the EOS
        if (ch >= 'a' && ch < 'z') return c + 1;
        return ch == 'z' || ch == '"' ? 'a' - '!' : c;
    });
}

// A recurrent layer: a running mean of its input. It can take back the last `journal` tokens, as long as there
// are less than `limit` in all.
struct MeanState final : LayerState {
    MeanState(size_t journal, uint32_t limit) : journal(journal), limit(limit) { reset(); }
    std::vector<std::vector<float>> means; // after each of the last tokens
    size_t journal;
    uint32_t limit;

    void push(const float* x) {
        std::vector<float> m = means.back();
        for (size_t i = 0; i < m.size(); ++i) m[i] = 0.8f * m[i] + 0.2f * x[i];
        means.push_back(m);
        if (means.size() > journal + 1) means.erase(means.begin());
    }
    uint32_t end = 0;
    void prepare(uint32_t pos, uint32_t n) override { end = pos + n; }
    void reset() override { means.assign(1, std::vector<float>(tiny::kEmbd)); }
    bool can_truncate(uint32_t pos, uint32_t n) const override { return pos - n < means.size() && pos < limit; }
    void truncate(uint32_t n) override {
        means.resize(means.size() - (end - n));
        end = n;
    }
    size_t snapshot_bytes(uint32_t) const override { return tiny::kEmbd * sizeof(float); }
    void save(uint32_t, uint8_t* out) const override { std::memcpy(out, means.back().data(), snapshot_bytes(0)); }
    bool restore(const uint8_t* in, size_t size, uint32_t pos, uint32_t n) override {
        if (size != snapshot_bytes(0) || n != pos) return false;
        reset();
        std::memcpy(means.back().data(), in, size);
        end = n;
        return true;
    }
};

struct Mean final : Mixer {
    Mean(size_t journal, uint32_t limit) : journal(journal), limit(limit) {}
    size_t journal;
    uint32_t limit;
    std::unique_ptr<LayerState> make_state(const Limits&) const override { return std::make_unique<MeanState>(journal, limit); }
    Scratch scratch(const Limits& l) const override { return {scratch_bytes<float>(l.batch * tiny::kEmbd), 0}; }
    void forward(Pass& p, const Input& in, LayerState& state) const override {
        auto* out = p.shared<float>(static_cast<size_t>(p.n()) * tiny::kEmbd);
        p.each(1, 1, [&](int, int) {
            auto& s = static_cast<MeanState&>(state);
            for (size_t t = 0; t < static_cast<size_t>(p.n()); ++t) {
                s.push(in.f + t * tiny::kEmbd);
                std::copy(s.means.back().begin(), s.means.back().end(), out + t * tiny::kEmbd);
            }
        });
        p.emit(out);
    }
};

tiny::File sliding_model() {
    tiny::File f = tiny::transformer("gemma3", 3);
    f.u32("gemma3.attention.sliding_window", 5);
    f.u32("gemma3.attention.sliding_window_pattern", 2);
    for (int i = 0; i < 3; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        for (const char* name : {"post_attention_norm", "post_ffw_norm"}) f.random(b + name + ".weight", {tiny::kEmbd}, 0.2f, 1.0f);
        for (const char* name : {"attn_q_norm", "attn_k_norm"}) f.random(b + name + ".weight", {tiny::kHeadDim}, 0.2f, 1.0f);
    }
    return f;
}

// Every kind of state that a session has to deal with. The models never care much for the letters in `dull`.
std::vector<std::unique_ptr<Model>> all_kinds(const std::string& dull = "") {
    std::vector<std::unique_ptr<Model>> models;
    const auto add = [&](tiny::File f) {
        for (char c : dull) {
            constexpr size_t row = tiny::kEmbd * sizeof(float);
            std::memset(f.tensors["output.weight"].data.data() + static_cast<size_t>(c - '!') * row, 0, row);
        }
        models.push_back(std::make_unique<Model>());
        load(*models.back(), f);
    };
    add(tiny::transformer("llama", 2));
    add(sliding_model());
    for (const auto& [journal, limit] : {std::pair<size_t, uint32_t>{0, 1000}, {4, 1000}, {40, 1000}, {40, 45}}) {
        add(tiny::transformer("llama", 2));
        models.back()->layers[1].mixer = std::make_unique<Mean>(journal, limit);
    }
    return models;
}

eng_params params(uint32_t max_tokens = 0) {
    eng_params p = eng_default_params();
    p.max_tokens = max_tokens;
    return p;
}

// A strict JSON reader that shares nothing with the grammar under test. Returns the end of the value, or nullptr.
const char* skip_space(const char* p) {
    while (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r') ++p;
    return p;
}
const char* read_json(const char* p) {
    p = skip_space(p);
    const auto digits = [](const char* q) {
        while (*q >= '0' && *q <= '9') ++q;
        return q;
    };
    if (*p == '"') {
        for (++p; *p != '"'; ++p) {
            if (static_cast<unsigned char>(*p) < 0x20) return nullptr;
            if (*p != '\\') continue;
            ++p;
            if (*p == 'u') {
                for (int i = 0; i < 4; ++i) {
                    if (!std::isxdigit(static_cast<unsigned char>(*++p))) return nullptr;
                }
            } else if (*p == '\0' || std::strchr("\"\\/bfnrt", *p) == nullptr) {
                return nullptr;
            }
        }
        return p + 1;
    }
    if (*p == '[' || *p == '{') {
        const char end = *p == '[' ? ']' : '}';
        p = skip_space(p + 1);
        if (*p == end) return p + 1;
        for (;;) {
            if (end == '}') {
                p = skip_space(p);
                if (*p != '"' || (p = read_json(p)) == nullptr || *(p = skip_space(p)) != ':') return nullptr;
                ++p;
            }
            if ((p = read_json(p)) == nullptr) return nullptr;
            p = skip_space(p);
            if (*p == end) return p + 1;
            if (*p++ != ',') return nullptr;
        }
    }
    for (const char* word : {"true", "false", "null"}) {
        if (std::strncmp(p, word, std::strlen(word)) == 0) return p + std::strlen(word);
    }
    p += *p == '-';
    const char* q = digits(p);
    if (q == p || (*p == '0' && q != p + 1)) return nullptr;
    if (*q == '.') {
        p = q + 1;
        if ((q = digits(p)) == p) return nullptr;
    }
    if (*q == 'e' || *q == 'E') {
        p = q + 1;
        p += *p == '-' || *p == '+';
        if ((q = digits(p)) == p) return nullptr;
    }
    return q;
}
bool valid_json(const std::string& s) {
    const char* end = read_json(s.c_str());
    return end != nullptr && skip_space(end) == s.c_str() + s.size();
}

// Guessing ahead must never change the text, for no kind of state and no way of sampling.
void test_drafting_is_lossless() {
    size_t accepted = 0;
    for (const auto& m : all_kinds()) {
        for (int mode = 0; mode < 5; ++mode) {
            eng_params p = params(90);
            p.n_threads = 2;
            p.json_mode = mode == 3;
            p.temperature = mode == 1 || mode == 3 ? 0.4f : 0.0f;
            p.repeat_penalty = mode == 2 ? 1.05f : 1.0f;
            p.max_tokens = mode == 4 ? 0 : 90;
            const std::string prompt = "abcabcabcab,and,some,more,abcabc";
            const Answer plain = run(*session(*m, p), prompt);
            CHECK(plain.status == ENG_OK && plain.stats.drafted_tokens == 0);
            CHECK(plain.passes == plain.stats.generated_tokens || plain.passes + 1 == plain.stats.generated_tokens);
            for (uint32_t most : {1u, 5u, 31u, 1000u, ENG_DRAFT_AUTO}) {
                p.draft_max = most;
                const auto s = session(*m, p);
                for (int i = 0; i < 2; ++i) { // what was learned must not matter either
                    const Answer a = run(*s, prompt);
                    CHECK(a.status == ENG_OK && a.text == plain.text);
                    CHECK(a.stats.finish == plain.stats.finish && a.stats.generated_tokens == plain.stats.generated_tokens);
                    CHECK(a.stats.accepted_tokens <= a.stats.drafted_tokens);
                    // Every accepted token saves a pass, except the one that completes a JSON text: it needs none.
                    const uint32_t last = mode == 3 && a.stats.finish == ENG_FINISH_STOP ? 1 : 0;
                    CHECK(a.passes + a.stats.accepted_tokens >= plain.passes);
                    CHECK(a.passes + a.stats.accepted_tokens <= plain.passes + last);
                    accepted += a.stats.accepted_tokens;
                }
            }
        }
    }
    CHECK(accepted > 1000); // random models love loops
}

// The answer to a prompt does not depend on what the session did before.
void test_prefix_reuse() {
    const std::vector<std::string> prompts = {
        "Name,three,colours", "Name,three", "Name,three,colours", "Name,three,colours", "Something,else",
        "Name,three,colours,and,two,animals<|special95|>,please", "Something,else,entirely", "Name,three,animals", "N"};
    for (const auto& m : all_kinds()) {
        for (uint32_t cache_mb : {0u, 16u}) {
            eng_params p = params(12);
            p.cache_mb = cache_mb;
            p.draft_max = 4;
            const auto s = session(*m, p);
            std::string talk;
            for (const std::string& prompt : prompts) {
                CHECK(run(*s, prompt).text == run(*session(*m, p), prompt).text);
            }
            for (int turn = 0; turn < 4; ++turn) { // a conversation
                talk += "next<|special95|>a";
                const Answer a = run(*s, talk);
                const Answer fresh = run(*session(*m, p), talk);
                CHECK(a.text == fresh.text && fresh.stats.cached_tokens == 0);
                if (turn > 0 && cache_mb != 0) CHECK(a.stats.cached_tokens + 20 >= a.stats.prompt_tokens);
                talk += a.text;
            }
        }
    }
}

// Two conversations in turns: both are continued, with the state of the other one in the cache.
void test_two_conversations() {
    for (const auto& m : all_kinds()) {
        eng_params p = params(4);
        const auto s = session(*m, p);
        std::string a = "First," + std::string(70, 'x') + "<|special95|>";
        std::string b = "Second," + std::string(70, 'y') + "<|special95|>";
        for (int i = 0; i < 2; ++i) {
            for (std::string* t : {&a, &b}) {
                const Answer r = run(*s, *t);
                CHECK(r.text == run(*session(*m, p), *t).text);
                CHECK(i == 0 ? r.stats.cached_tokens == 0 : r.stats.cached_tokens >= 70);
                *t += r.text + "go<|special95|>";
            }
        }
    }
}

void test_cache_file() {
    const std::string path = std::string(std::getenv("TMPDIR")) + "/states.bin";
    const std::string prompt = "A,long,system,prompt<|special95|>and,a,question<|special95|>";
    std::unique_ptr<Model> other;
    for (const auto& m : all_kinds()) {
        std::filesystem::remove(path);
        eng_params p = params(8);
        p.cache_file = path.c_str();
        const Answer first = run(*session(*m, p), prompt); // a missing file is no error
        CHECK(first.status == ENG_OK && first.stats.cached_tokens == 0 && !std::filesystem::exists(path));
        {
            const auto s = session(*m, p);
            run(*s, prompt);
            s->save_cache();
        }
        CHECK(std::filesystem::exists(path));
        const auto perms = std::filesystem::status(path).permissions();
        CHECK((perms & std::filesystem::perms::others_all) == std::filesystem::perms::none);
        const Answer again = run(*session(*m, p), prompt);
        CHECK(again.text == first.text && again.stats.cached_tokens > 20);

        // Not for another context size, type of cache or model.
        eng_params q = p;
        q.n_ctx = 100;
        CHECK(run(*session(*m, q), prompt).stats.cached_tokens == 0);
        q = p;
        q.kv_type = 1;
        CHECK(run(*session(*m, q), prompt).stats.cached_tokens == 0);
        tiny::File f = tiny::transformer("llama", 2);
        f.random("blk.0.attn_q.weight", {tiny::kEmbd, 96}, 0.2f);
        if (other == nullptr) load(*(other = std::make_unique<Model>()), f);
        CHECK(run(*session(*other, p), prompt).stats.cached_tokens == 0);

        // A damaged file is as good as none.
        std::filesystem::resize_file(path, std::filesystem::file_size(path) - 9);
        const Answer damaged = run(*session(*m, p), prompt);
        CHECK(damaged.text == first.text && damaged.stats.cached_tokens == 0);
    }
}

// Valid JSON in any case: from models that talk nonsense, cut at any length, at any temperature.
void test_json_mode() {
    size_t cut = 0;
    size_t whole = 0;
    size_t nested = 0;
    for (const auto& m : all_kinds("0123456789-tfn")) { // so that they start arrays, objects and strings
        for (uint32_t seed = 0; seed < 60; ++seed) {
            eng_params p = params(seed % 7 == 0 ? 0 : 1 + seed % 40);
            p.n_ctx = 60;
            p.json_mode = 1 + seed / 5 % 2;
            p.seed = seed;
            p.temperature = seed % 3 == 0 ? 0.0f : static_cast<float>(1 + 3 * (seed % 5));
            p.top_k = seed % 2 == 0 ? 0 : 20;
            const char* stop = "\""; // would break it
            p.stop = &stop;
            p.n_stop = 1;
            const Answer a = run(*session(*m, p), "Give,me,JSON" + std::string(seed % 5, '!'));
            const bool object = a.text.compare(std::min(a.text.find_first_not_of(" \n\t\r"), a.text.size()), 1, "{") == 0;
            if (a.status != ENG_OK || !valid_json(a.text) || (p.json_mode == 2 && !object)) {
                std::fprintf(stderr, "seed %u: %s\n", seed, a.text.c_str());
                CHECK(false);
            }
            CHECK(a.stats.finish != ENG_FINISH_NONE);
            ++(a.stats.finish == ENG_FINISH_STOP ? whole : cut);
            nested += a.text.find_first_of("[{") != std::string::npos;
        }
    }
    CHECK(whole > 20 && cut > 100 && nested > 50);

    // The likeliest tokens are all forbidden: this model wants to write letters, and gets to do so in a string.
    Model letters;
    load(letters, alphabet('f'));
    eng_params p = params();
    p.json_mode = 1;
    const Answer a = run(*session(letters, p), "a");
    CHECK(valid_json(a.text) && a.stats.finish != ENG_FINISH_NONE);

    // A number of several digits, which ends when the model says so.
    Model numbers;
    load(numbers, scripted([](uint32_t c) -> uint32_t {
        const char ch = static_cast<char>('!' + c);
        return ch == '7' ? 95 : ch >= '1' && ch < '7' ? c + 1 : ch == 'a' ? '1' - '!' : c;
    }));
    const Answer n = run(*session(numbers, p), "a");
    CHECK(n.text == "1234567" && n.stats.finish == ENG_FINISH_STOP);
    p.max_tokens = 3;
    CHECK(run(*session(numbers, p), "a").text == "123");

    p.json_mode = 2;
    const Answer o = run(*session(numbers, p), "a"); // this model would rather count
    CHECK(o.text[0] == '{' && valid_json(o.text));
    p.json_mode = 3;
    Session refused;
    std::string why;
    CHECK(!refused.init(&numbers, p, why) && why.find("json_mode") != std::string::npos);
    p.json_mode = 1;

    // A cut array keeps the numbers that are known to be whole, and gives them out as soon as that is known.
    Model array;
    load(array, scripted([](uint32_t c) -> uint32_t {
        const char ch = static_cast<char>('!' + c);
        return ch == 'a' ? '[' - '!' : ch == '[' || ch == ',' ? '1' - '!' : ch == '1' ? '2' - '!' : ch == '2' ? ',' - '!' : c;
    }));
    p.max_tokens = 9;
    std::vector<std::string> pieces;
    std::string err;
    CHECK(session(array, p)->generate("a", [](const char* text, size_t size, void* user) {
        static_cast<std::vector<std::string>*>(user)->emplace_back(text, size);
        return 0;
    }, &pieces, err) == ENG_OK);
    CHECK((pieces == std::vector<std::string>{"[", "12", ",12", "]"})); // [12,12,12 was generated
}

void test_finish_reasons() {
    Model m;
    load(m, alphabet());
    Answer a = run(*session(m, params(5)), "xyz");
    CHECK(a.text == "abcde" && a.stats.finish == ENG_FINISH_LENGTH);
    CHECK(a.stats.prompt_tokens == 3 && a.stats.generated_tokens == 5 && a.stats.cached_tokens == 0);
    CHECK(a.stats.prefill_seconds > 0.0 && a.stats.decode_seconds > 0.0);

    // To the end of the context, not a token more or less, and none twice, with and without drafting.
    for (uint32_t draft : {0u, 7u, 31u}) {
        eng_params p = params(0);
        p.n_ctx = 70;
        p.draft_max = draft;
        a = run(*session(m, p), "abcdefghijklmnopqrstuvwxyzabcdefghi");
        CHECK(a.status == ENG_OK && a.stats.finish == ENG_FINISH_CONTEXT);
        CHECK(a.text == "jklmnopqrstuvwxyzabcdefghijklmnopqrs"); // 70 tokens evaluated, and what follows the last
        CHECK(a.passes == (draft == 0 ? 35u : draft == 7 ? 5u : 2u)); // the letters come back after 26
        p.max_tokens = 36;
        CHECK(run(*session(m, p), "abcdefghijklmnopqrstuvwxyzabcdefghi").stats.finish == ENG_FINISH_LENGTH);
    }
    eng_params p = params(4);
    p.n_ctx = 10;
    const auto small = session(m, p);
    a = run(*small, "abcdefghij");
    CHECK(a.status == ENG_CONTEXT_FULL && a.stats.finish == ENG_FINISH_NONE && a.err.find("10") != std::string::npos);
    CHECK(run(*small, "abcdefghi").text == "jk");

    // The end token is not part of the answer.
    Model ends;
    load(ends, alphabet('f'));
    a = run(*session(ends, params(50)), "a");
    CHECK(a.text == "bcdef" && a.stats.finish == ENG_FINISH_STOP && a.stats.generated_tokens == 5);

    // Nor is another one than the EOS of the file, and a guess never goes past it.
    tiny::File f = scripted([](uint32_t c) -> uint32_t { return c == 'f' - '!' ? 94 : c >= 'a' - '!' && c < 'f' - '!' ? c + 1 : c; });
    std::vector<std::string> tokens;
    for (uint32_t i = 0; i < tiny::kVocab; ++i) tokens.push_back(i < 94 ? std::string(1, static_cast<char>('!' + i)) : i == 94 ? "<|endoftext|>" : "</s>");
    f.strings("tokenizer.ggml.tokens", tokens);
    Model two;
    load(two, f);
    for (uint32_t draft : {0u, 31u}) {
        p = params(50);
        p.draft_max = draft;
        a = run(*session(two, p), "abcdef<|endoftext|>a");
        CHECK(a.text == "bcdef" && a.stats.finish == ENG_FINISH_STOP && a.stats.generated_tokens == 5);
    }
}

void test_stop_strings() {
    Model m;
    load(m, alphabet());
    struct Case { std::vector<const char*> stops; const char* text; eng_finish finish; };
    for (const Case& c : {Case{{"hij"}, "abcdefg", ENG_FINISH_STOP}, Case{{"a"}, "", ENG_FINISH_STOP},
                          Case{{"klmno", "", "ef", "defx"}, "abcd", ENG_FINISH_STOP}, Case{{"ghi", "ij", "h"}, "abcdefg", ENG_FINISH_STOP},
                          Case{{"klz", "lm!"}, "abcdefghijkl", ENG_FINISH_LENGTH}, Case{{"klm"}, "abcdefghijkl", ENG_FINISH_LENGTH}}) {
        eng_params p = params(12);
        p.stop = c.stops.data();
        p.n_stop = static_cast<uint32_t>(c.stops.size());
        const auto s = session(m, p);
        std::vector<std::string> seen; // no piece may have contained the start of what became a stop string
        std::string err;
        CHECK(s->generate("z", [](const char* t, size_t n, void* u) {
            static_cast<std::vector<std::string>*>(u)->emplace_back(t, n);
            return 0;
        }, &seen, err) == ENG_OK);
        std::string all;
        for (const std::string& piece : seen) {
            CHECK(!piece.empty());
            all += piece;
        }
        CHECK(all == c.text && s->stats().finish == c.finish);
        CHECK(seen.size() + 2 >= all.size()); // and everything else came at once
    }
}

void test_cancel() {
    Model m;
    load(m, alphabet());
    eng_params p = params(0);
    p.n_threads = 2;
    const auto s = session(m, p);
    s->cancel(); // before the call: it must not be lost
    Answer a = run(*s, "abc");
    CHECK(a.status == ENG_CANCELLED && a.text.empty() && a.stats.finish == ENG_FINISH_CANCELLED);
    CHECK(run(*s, "abc").status == ENG_OK); // and is used up

    struct Stop { Session* s; std::string text; bool refuse; };
    for (bool refuse : {false, true}) {
        Stop stop{s.get(), {}, refuse};
        std::string err;
        CHECK(s->generate("abc", [](const char* t, size_t n, void* u) {
            auto* stop = static_cast<Stop*>(u);
            stop->text.append(t, n);
            if (stop->text.size() < 3) return 0;
            if (!stop->refuse) stop->s->cancel();
            return stop->refuse ? 1 : 0;
        }, &stop, err) == ENG_CANCELLED);
        CHECK(stop.text == "def" && s->stats().finish == ENG_FINISH_CANCELLED && !err.empty());
        CHECK(run(*s, "abc").text.compare(0, 6, "defghi") == 0);
    }

    // Inside a batch: the executor gives up, and nothing is wrong afterwards.
    for (const auto& model : all_kinds()) {
        Executor exec;
        ExecParams ep;
        ep.n_threads = 3;
        std::string err;
        CHECK(exec.init(*model, ep, err));
        std::atomic<bool> flag{true};
        exec.set_interrupt(&flag);
        const std::vector<uint32_t> ids = {1, 2, 3, 4, 5};
        CHECK(exec.eval(ids.data(), 1, Logits::Last));
        CHECK(!exec.eval(ids.data(), 5, Logits::Last));
        CHECK(exec.state().pos() == (exec.state().keeps_all() ? 1u : 0u));
        flag = false;
        exec.state().truncate(0);
        CHECK(exec.eval(ids.data(), 5, Logits::Last));
        const std::vector<float> got(exec.logits(), exec.logits() + exec.n_vocab());
        exec.state().reset();
        CHECK(exec.eval(ids.data(), 5, Logits::Last) && std::equal(got.begin(), got.end(), exec.logits()));
    }

    // From another thread, at any moment.
    const std::string want = run(*s, "abcabc").text;
    for (int i = 0; i < 20; ++i) {
        std::thread other([&] {
            std::this_thread::sleep_for(std::chrono::microseconds(100 * i));
            s->cancel();
        });
        const Answer r = run(*s, "abcabc");
        other.join();
        CHECK(r.status == ENG_OK || r.status == ENG_CANCELLED);
        CHECK(want.compare(0, r.text.size(), r.text) == 0);
        if (r.status == ENG_OK) run(*s, "a"); // the late cancel hits this one
        CHECK(run(*s, "abcabc").text == want);
    }
}

void test_seeds() {
    Model m;
    load(m, tiny::transformer("llama", 2));
    eng_params p = params(30);
    p.temperature = 1.0f;
    const auto s = session(m, p);
    const std::string a = run(*s, "abc").text;
    CHECK(run(*s, "abc").text == a); // every call starts from the seed
    std::string err;
    p.seed = 43;
    CHECK(s->set_params(p, err));
    CHECK(run(*s, "abc").text != a);
    p.seed = 42;
    CHECK(s->set_params(p, err));
    CHECK(run(*s, "abc").text == a);
}

void test_c_api() {
    const std::string path = alphabet().write();
    eng_model* m = nullptr;
    CHECK(eng_model_load(path.c_str(), &m) == ENG_OK);
    eng_params p = params(4);
    eng_session* s = nullptr;
    CHECK(eng_session_new(m, &p, &s) == ENG_OK);
    eng_stats st{};
    CHECK(eng_session_stats(s, &st) == ENG_BAD_ARG); // struct_size is missing
    st.struct_size = sizeof(st);
    CHECK(eng_session_stats(s, &st) == ENG_OK && st.finish == ENG_FINISH_NONE);
    std::string text;
    CHECK(eng_generate(s, "wxy", append, &text) == ENG_OK && text == "zabc");
    CHECK(eng_session_stats(s, &st) == ENG_OK && st.struct_size == sizeof(st));
    CHECK(st.finish == ENG_FINISH_LENGTH && st.generated_tokens == 4 && st.prompt_tokens == 3);

    // The cached prompt survives a change of parameters. The strings are copied.
    {
        std::string stop = "cd";
        const char* stops[] = {stop.c_str()};
        p.max_tokens = 10;
        p.stop = stops;
        p.n_stop = 1;
        CHECK(eng_session_set_params(s, &p) == ENG_OK);
        stop = "??";
    }
    text.clear();
    CHECK(eng_generate(s, "wxyz", append, &text) == ENG_OK && text == "ab");
    CHECK(eng_session_stats(s, &st) == ENG_OK && st.finish == ENG_FINISH_STOP && st.cached_tokens == 3);

    const auto refused = [&](const std::function<void(eng_params&)>& change) {
        eng_params q = params(10);
        change(q);
        const eng_status st = eng_session_set_params(s, &q);
        return st == ENG_BAD_ARG && eng_last_error()[0] != '\0';
    };
    CHECK(refused([](eng_params& q) { q.n_ctx = 50; }));
    CHECK(refused([](eng_params& q) { q.n_threads = 3; }));
    CHECK(refused([](eng_params& q) { q.kv_type = 1; }));
    CHECK(refused([](eng_params& q) { q.use_gpu = 1; }));
    CHECK(refused([](eng_params& q) { q.temperature = NAN; }));
    CHECK(refused([](eng_params& q) { q.repeat_penalty = 0.0f; }));
    CHECK(refused([](eng_params& q) { q.min_p = 2.0f; }));
    CHECK(refused([](eng_params& q) { q.n_stop = 1; }));
    CHECK(refused([](eng_params& q) { q.struct_size = 4; }));
    CHECK(!refused([](eng_params& q) { q.n_ctx = tiny::kMaxCtx; })); // what it already is
    CHECK(refused([](eng_params& q) { q.struct_size = offsetof(eng_params, stop) + 3; })); // half a pointer
    CHECK(eng_session_set_params(nullptr, &p) == ENG_BAD_ARG && eng_session_set_params(s, nullptr) == ENG_BAD_ARG);

    // What a callback does to its own session.
    struct Meddler {
        eng_session* s;
        std::string text;
        int refused;
    } meddler{s, {}, 0};
    p.n_stop = 0;
    CHECK(eng_session_set_params(s, &p) == ENG_OK);
    text.clear();
    CHECK(eng_generate(s, "wxyz", append, &text) == ENG_OK && text.size() == 10);
    const auto meddle = [](const char* piece, size_t size, void* user) {
        Meddler& me = *static_cast<Meddler*>(user);
        me.text.append(piece, size);
        eng_params q = params(3);
        q.json_mode = 1;
        eng_stats st{};
        st.struct_size = sizeof(st);
        CHECK(eng_session_stats(me.s, &st) == ENG_OK && st.generated_tokens == me.text.size());
        me.refused += eng_session_set_params(me.s, &q) == ENG_BAD_ARG && eng_generate(me.s, "b", nullptr, nullptr) == ENG_BAD_ARG;
        return 0;
    };
    CHECK(eng_generate(s, "wxyz", meddle, &meddler) == ENG_OK && meddler.text == text && meddler.refused == 10);

    eng_cancel(s);
    CHECK(eng_generate(s, "wxy", append, &text) == ENG_CANCELLED);
    CHECK(eng_session_stats(s, &st) == ENG_OK && st.finish == ENG_FINISH_CANCELLED);
    eng_session_free(s);

    // What is asked for but has no effect is no error, but it is said.
    const auto warning = [&](uint32_t n_ctx, uint32_t use_gpu) {
        p.n_ctx = n_ctx;
        p.use_gpu = use_gpu;
        CHECK(eng_session_new(m, &p, &s) == ENG_OK);
        const std::string text = eng_last_error();
        eng_session_free(s);
        return text;
    };
    const std::string most = std::to_string(tiny::kMaxCtx);
    CHECK(warning(0, 0).empty() && warning(tiny::kMaxCtx, 0).empty());
    CHECK(warning(tiny::kMaxCtx + 1, 0).compare(0, most.size(), most) == 0);
#if !defined(ENG_ENABLE_METAL)
    CHECK(warning(0, 1).find("GPU") != std::string::npos);
    const std::string both = warning(UINT32_MAX, 1);
    CHECK(both.find(most) == 0 && both.find("GPU") != std::string::npos);
#endif

    p.temperature = -INFINITY;
    CHECK(eng_session_new(m, &p, &s) == ENG_BAD_ARG && s == nullptr);
    eng_model_free(m);
}

// A file without a template: the tokens in it say which format it wants.
void test_chat_without_template() {
    const auto format = [](const char* token, eng_status want) {
        tiny::File f = tiny::transformer("llama", 1);
        std::vector<std::string> tokens;
        for (uint32_t i = 0; i < tiny::kVocab; ++i) tokens.push_back(i < 94 ? std::string(1, static_cast<char>('!' + i)) : i == 94 ? token : "</s>");
        f.strings("tokenizer.ggml.tokens", tokens);
        eng_model* m = nullptr;
        CHECK(eng_model_load(f.write().c_str(), &m) == ENG_OK);
        const eng_message messages[] = {{"system", "S"}, {"user", "U"}};
        char* out = nullptr;
        CHECK(eng_chat_format(m, messages, 2, ENG_CHAT_ADD_ASSISTANT, &out) == want && (out != nullptr) == (want == ENG_OK));
        CHECK(std::string(eng_last_error()).find("no chat template") != std::string::npos);
        const std::string prompt = out != nullptr ? out : "";
        eng_string_free(out);
        eng_model_free(m);
        return prompt;
    };
    CHECK(format("<|im_start|>", ENG_OK) == "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n");
    CHECK(format("<|turn>", ENG_OK) == "<|turn><|turn>system\nS<turn|>\n<|turn>user\nU<turn|>\n<|turn>model\n"); // it is BOS here as well
    format("<|other|>", ENG_UNSUPPORTED);
}

} // namespace

int main() {
    std::string dir = std::string(std::getenv("TMPDIR") != nullptr ? std::getenv("TMPDIR") : "/tmp") + "/nex_session_XXXXXX";
    CHECK(mkdtemp(dir.data()) != nullptr);
    setenv("TMPDIR", dir.c_str(), 1);

    test_chat_without_template();
    test_finish_reasons();
    test_stop_strings();
    test_drafting_is_lossless();
    test_prefix_reuse();
    test_two_conversations();
    test_cache_file();
    test_json_mode();
    test_cancel();
    test_seeds();
    test_c_api();

    std::filesystem::remove_all(dir);
    std::puts("test_session: PASS");
    return 0;
}
