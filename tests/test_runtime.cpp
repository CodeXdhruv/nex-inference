#include "engine.h"
#include "backend/backend.h"
#include "runtime/drafter.h"
#include "runtime/json_grammar.h"
#include "runtime/kv_state.h"
#include "runtime/prefix_cache.h"
#include "runtime/sampler.h"
#include "runtime/thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

static bool near(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol;
}

constexpr uint32_t kLayers = 2;
constexpr uint32_t kMaxCtx = 8;
constexpr uint32_t kHeads = 2;
constexpr uint32_t kHeadDim = 4;
constexpr size_t kRow = kHeads * kHeadDim;

static eng::KvState& kv_layer(eng::State& state, uint32_t l) {
    return static_cast<eng::KvState&>(state.layer(l));
}

static void init_state(eng::State& state) {
    std::vector<std::unique_ptr<eng::LayerState>> layers;
    for (uint32_t l = 0; l < kLayers; ++l) {
        layers.push_back(std::make_unique<eng::KvState>(kMaxCtx, kHeads, kHeadDim, eng::KvType::F16));
    }
    state.init(std::move(layers), kMaxCtx);
}

// Stores recognisable keys and values for n tokens.
static void fill_state(eng::State& state, uint32_t n) {
    float k[kRow];
    float v[kRow];
    for (uint32_t p = 0; p < n; ++p) {
        state.prepare(1);
        for (uint32_t l = 0; l < kLayers; ++l) {
            for (size_t i = 0; i < kRow; ++i) {
                k[i] = static_cast<float>((l + 1) * 10 + p + 1) + static_cast<float>(i) * 0.25f;
                v[i] = static_cast<float>((l + 1) * -10 - static_cast<int>(p) - 1) - static_cast<float>(i) * 0.5f;
            }
            kv_layer(state, l).store(p, k, v);
        }
        state.advance(1);
    }
}

static void check_same_state(eng::State& a, eng::State& b, uint32_t n) {
    CHECK(a.pos() == n);
    for (uint32_t l = 0; l < kLayers; ++l) {
        for (uint32_t h = 0; h < kHeads; ++h) {
            const size_t bytes = n * kHeadDim * sizeof(uint16_t);
            CHECK(std::memcmp(kv_layer(a, l).k_row(h, 0), kv_layer(b, l).k_row(h, 0), bytes) == 0);
            CHECK(std::memcmp(kv_layer(a, l).v_row(h, 0), kv_layer(b, l).v_row(h, 0), bytes) == 0);
        }
    }
}

static void test_prefix_cache() {
    eng::State state;
    init_state(state);
    const std::vector<uint32_t> prompt = {10, 20, 30, 40};
    fill_state(state, 4);
    CHECK(state.keeps_all() && state.can_truncate(0) && !state.can_truncate(5));

    eng::PrefixCache cache;
    cache.put(prompt, state); // there is no memory for it yet
    CHECK(cache.count() == 0);
    cache.set_limit(1 << 20);
    cache.put({10, 20, 30}, state); // not what the state holds
    CHECK(cache.count() == 0);
    cache.put(prompt, state);
    cache.put(prompt, state);
    CHECK(cache.count() == 1 && cache.bytes() == 4 * sizeof(uint32_t) + state.snapshot_bytes());

    eng::State restored;
    init_state(restored);
    CHECK(cache.find({10, 20, 30, 40, 50}, 5) == 4);
    CHECK(cache.find({10, 20, 30, 40, 50}, 3) == 3);
    CHECK(cache.find({11, 20}, 2) == 0);
    CHECK(cache.restore({10, 20, 30, 40, 50}, 5, restored) == 4);
    check_same_state(restored, state, 4);
    CHECK(cache.restore({10, 20, 99}, 3, restored) == 2);
    check_same_state(restored, state, 2);
    CHECK(cache.restore({11}, 1, restored) == 0 && restored.pos() == 0);

    // A longer text replaces its beginning, another text goes next to it, and the budget drops the oldest.
    fill_state(restored, 2);
    CHECK(restored.pos() == 2);
    cache.put({7, 8}, restored);
    CHECK(cache.count() == 2);
    cache.put({10, 20}, restored); // known already
    CHECK(cache.count() == 2);
    CHECK(cache.find({7}, 1) == 1); // now the one used last
    cache.set_limit(cache.bytes() - 1);
    CHECK(cache.count() == 1 && cache.find(prompt, 4) == 0 && cache.find({7, 8}, 2) == 2);

    // A state that cannot be cut only helps a text that contains all of it.
    cache.set_limit(1 << 20);
    cache.set_cut(false);
    cache.put(prompt, state);
    CHECK(cache.find({10, 20, 30}, 3) == 0 && cache.find({10, 20, 30, 40, 50}, 3) == 0);
    CHECK(cache.find({10, 20, 30, 40, 50}, 5) == 4);
}

static void test_prefix_cache_file() {
    const std::string path = std::string(std::getenv("TMPDIR")) + "/cache.bin";
    eng::State state;
    init_state(state);
    fill_state(state, 4);
    const std::vector<uint32_t> prompt = {10, 20, 30, 40};
    eng::PrefixCache cache;
    cache.set_limit(1 << 20);
    cache.put({1, 2, 3, 4}, state);
    cache.put(prompt, state);
    CHECK(!cache.save_file((path + "/no/such/place").c_str(), 5));
    CHECK(cache.save_file(path.c_str(), 5));

    eng::PrefixCache loaded;
    CHECK(!loaded.load_file(path.c_str(), 5, 100)); // no memory for it
    loaded.set_limit(1 << 20);
    CHECK(!loaded.load_file((path + ".nothing").c_str(), 5, 100));
    CHECK(!loaded.load_file(path.c_str(), 6, 100)); // another model
    CHECK(!loaded.load_file(path.c_str(), 5, 40));  // token 40 does not exist
    CHECK(loaded.load_file(path.c_str(), 5, 41));
    CHECK(loaded.count() == 2 && loaded.bytes() == cache.bytes());
    eng::State restored;
    init_state(restored);
    CHECK(loaded.restore(prompt, 4, restored) == 4);
    check_same_state(restored, state, 4);

    // Damage anywhere is noticed, whether a byte is missing or different.
    std::vector<char> bytes;
    {
        std::ifstream in(path, std::ios::binary);
        bytes.assign(std::istreambuf_iterator<char>(in), {});
    }
    const auto write = [&](const std::vector<char>& b, size_t n) {
        std::ofstream(path, std::ios::binary).write(b.data(), static_cast<std::streamsize>(n));
    };
    for (size_t i = 0; i < bytes.size(); i += 7) {
        write(bytes, i);
        CHECK(!loaded.load_file(path.c_str(), 5, 100));
        std::vector<char> bad = bytes;
        bad[i] = static_cast<char>(bad[i] ^ 0x40);
        write(bad, bad.size());
        CHECK(!loaded.load_file(path.c_str(), 5, 100));
    }
    CHECK(loaded.count() == 2); // a failed load changes nothing

    // A file with a right checksum but a state of another shape: the layers refuse it, and the entry goes.
    std::vector<std::unique_ptr<eng::LayerState>> layers;
    layers.push_back(std::make_unique<eng::KvState>(kMaxCtx, kHeads, kHeadDim, eng::KvType::Q8));
    eng::State other;
    other.init(std::move(layers), kMaxCtx);
    CHECK(loaded.restore(prompt, 4, other) == 0 && other.pos() == 0);
    CHECK(loaded.count() == 1);
}

// A window keeps moving forward; the tokens it covers must stay readable and rollback must know its limits.
static void test_sliding_window() {
    constexpr uint32_t kWindow = 4;
    constexpr uint32_t kCtx = 64;
    eng::KvState kv(kCtx, 1, 2, eng::KvType::F16, kWindow, 3);
    const auto value = [](uint32_t p) { return static_cast<float>(p); };
    uint32_t pos = 0;
    for (uint32_t n : {3u, 1u, 1u, 3u, 2u, 3u, 3u, 1u, 3u, 3u}) {
        kv.prepare(pos, n);
        for (uint32_t p = pos; p < pos + n; ++p) {
            const float row[2] = {value(p), -value(p)};
            kv.store(p, row, row);
        }
        for (uint32_t p = pos; p < pos + n; ++p) {
            const uint32_t first = kv.first_visible(p);
            CHECK(first == (p < kWindow ? 0 : p - kWindow + 1));
            CHECK(kv.can_truncate(p, p - std::min(p, 3u)));
            float scores[kWindow];
            const float q[2] = {1.0f, 0.0f};
            const eng::KvQuery query{q, first, static_cast<int>(p + 1 - first), scores, nullptr};
            kv.score(*eng::scalar_backend(), 0, &query, 1, 2.0f);
            for (uint32_t i = first; i <= p; ++i) {
                CHECK(near(scores[i - first], 2.0f * value(i)));
            }
        }
        pos += n;
    }
    CHECK(kv.can_truncate(pos, pos - 1));
    CHECK(!kv.can_truncate(pos, 2)); // the rows before position 2 are gone

    // A snapshot restores into an empty state, also a few tokens earlier, but not where rows are missing.
    std::vector<uint8_t> snapshot(kv.snapshot_bytes(pos));
    kv.save(pos, snapshot.data());
    eng::KvState copy(kCtx, 1, 2, eng::KvType::F16, kWindow, 3);
    CHECK(copy.restore(snapshot.data(), snapshot.size(), pos, pos - 1));
    float k[2];
    float v[2];
    copy.load(pos - 2, k, v);
    CHECK(near(k[0], value(pos - 2)) && near(v[1], -value(pos - 2)));
    CHECK(!copy.restore(snapshot.data(), snapshot.size(), pos, 2));
    CHECK(!copy.restore(snapshot.data(), snapshot.size() - 1, pos, pos));
    CHECK(!copy.restore(snapshot.data(), 3, pos, pos));
}

// State that can only stand where it was saved, like that of a recurrent layer.
struct FixedState final : eng::LayerState {
    uint32_t sum = 0;
    void reset() override { sum = 0; }
    bool can_truncate(uint32_t, uint32_t) const override { return false; }
    void truncate(uint32_t) override {}
    size_t snapshot_bytes(uint32_t) const override { return sizeof(sum); }
    void save(uint32_t, uint8_t* out) const override { std::memcpy(out, &sum, sizeof(sum)); }
    bool restore(const uint8_t* in, size_t size, uint32_t pos, uint32_t n) override {
        if (size != sizeof(sum) || n != pos) {
            return false;
        }
        std::memcpy(&sum, in, sizeof(sum));
        return true;
    }
};

static void test_mixed_state() {
    std::vector<std::unique_ptr<eng::LayerState>> layers;
    layers.push_back(std::make_unique<eng::KvState>(kMaxCtx, kHeads, kHeadDim, eng::KvType::Q8));
    layers.push_back(std::make_unique<FixedState>());
    eng::State state;
    state.init(std::move(layers), kMaxCtx);
    const float row[kRow] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    auto& fixed = static_cast<FixedState&>(state.layer(1));
    for (uint32_t p = 0; p < 4; ++p) {
        static_cast<eng::KvState&>(state.layer(0)).store(p, row, row);
        fixed.sum += p + 1;
        state.advance(1);
    }
    std::vector<uint8_t> snapshot;
    state.save(snapshot);

    CHECK(!state.keeps_all() && !state.can_truncate(2) && state.can_truncate(4));
    CHECK(!state.truncate(2)); // one layer refuses, so nothing changes
    CHECK(state.pos() == 4 && fixed.sum == 10);
    state.reset();
    CHECK(state.pos() == 0 && fixed.sum == 0);
    CHECK(!state.restore(snapshot, 4, 2));
    CHECK(state.pos() == 0);
    CHECK(state.restore(snapshot, 4, 4));
    CHECK(state.pos() == 4 && fixed.sum == 10);
    snapshot.pop_back();
    CHECK(!state.restore(snapshot, 4, 4));
}

static void test_drafter_guesses() {
    eng::Drafter d;
    std::vector<uint32_t> out;
    const auto text = [&](const std::vector<uint32_t>& tokens) {
        d.restart(16);
        for (uint32_t t : tokens) d.add(t, false);
    };
    using Tokens = std::vector<uint32_t>;
    d.restart(0);
    d.guess(8, false, out);
    CHECK(out.empty());
    text({1, 2, 3, 4, 5, 6});
    d.guess(8, false, out);
    CHECK(out.empty());
    text({1, 2, 3, 4, 5, 1, 2, 3});
    d.guess(3, false, out);
    CHECK((out == Tokens{4, 5, 1}));
    d.guess(0, false, out);
    CHECK(out.empty());
    d.guess(3, true, out); // nothing is known about costs yet
    CHECK(out.empty());
    text({7, 8, 9, 7, 8, 9, 7, 8}); // a loop goes on
    d.guess(7, false, out);
    CHECK((out == Tokens{9, 7, 8, 9, 7, 8, 9}));
    // The longer match wins over the later one.
    text({1, 2, 3, 50, 9, 2, 3, 60, 1, 2, 3});
    d.guess(1, false, out);
    CHECK((out == Tokens{50}));
    // Of equal ones the later wins.
    text({8, 2, 3, 50, 9, 2, 3, 60, 1, 2, 3});
    d.guess(1, false, out);
    CHECK((out == Tokens{60}));
}

// Plays the text through the drafter on a machine where a pass over n tokens takes cost(n). Returns the time per
// token, with 1 for no drafting at all.
template <typename Cost>
static double play(eng::Drafter& d, const std::vector<uint32_t>& text, Cost cost) {
    std::vector<uint32_t> guess;
    double time = 0.0;
    d.restart(text.size());
    d.add(text[0], false);
    d.record_prefill(100, 1e-3 * cost(100));
    for (size_t i = 1; i < text.size();) {
        d.guess(eng::Drafter::kMaxDraft, true, guess);
        const double seconds = 1e-3 * cost(guess.size() + 1);
        size_t gained = 0;
        do {
            d.add(text[i++], true);
        } while (++gained <= guess.size() && i < text.size() && guess[gained - 1] == text[i - 1]);
        d.record_pass(guess.size() + 1, seconds, gained);
        time += seconds * 1e3;
    }
    return time / static_cast<double>(text.size() - 1);
}

static void test_drafter_saves_time() {
    std::mt19937 rng(3);
    const auto any = [&](uint32_t n) { return static_cast<uint32_t>(rng() % n); };
    // Words in random order repeat short sequences by chance, and phrases go on differently every time: both are
    // traps. The last text repeats a long one with small changes.
    std::vector<uint32_t> random, phrases, repeated;
    while (random.size() < 4000) random.push_back(any(12) * any(12));
    while (phrases.size() < 4000) {
        for (uint32_t i = 0, phrase = 1000 + 10 * any(5); i < 8; ++i) phrases.push_back(phrase + i);
        for (uint32_t i = 0; i < 4; ++i) phrases.push_back(any(1000));
    }
    for (uint32_t i = 0; i < 4000; ++i) repeated.push_back(i % 400 < 5 ? any(1000) : i % 400);

    constexpr double kMost = 1.013; // 1 %, and what may be lost at once
    for (double extra : {0.1, 0.3, 0.6, 0.9, 1.0}) {
        const auto cost = [&](size_t n) { return 1.0 + extra * static_cast<double>(n - 1); };
        eng::Drafter d;
        CHECK(play(d, random, cost) < kMost);
        CHECK(play(d, phrases, cost) < kMost);
        CHECK(play(d, repeated, cost) < (extra < 0.9 ? 0.3 + extra : kMost));
        CHECK(play(d, random, cost) < kMost); // also after a text where guessing paid off
        CHECK(play(d, phrases, cost) < kMost);
    }
    // Kernels that take four tokens at once: some sizes cost less than others, which has to be found out.
    eng::Drafter d;
    CHECK(play(d, repeated, [](size_t n) { return static_cast<double>((n + 3) / 4 + (n > 1 ? 1 : 0)); }) < 0.5);
}

static void test_sampler() {
    using eng::Sampler;
    using eng::SamplerParams;
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> logits = {1.0f, 3.0f, -2.0f, 2.5f, 3.0f, -inf, 0.0f};
    const auto n = static_cast<uint32_t>(logits.size());
    CHECK(Sampler().sample(logits.data(), n) == 1); // the first of equal ones

    // The penalty applies at temperature 0, once per token, only within its window, and turns negative logits down.
    SamplerParams p;
    p.repeat_penalty = 1.5f;
    p.repeat_last_n = 3;
    CHECK(Sampler(p).sample(logits.data(), n, {1}) == 4);
    CHECK(Sampler(p).sample(logits.data(), n, {1, 4, 4}) == 3);
    CHECK(Sampler(p).sample(logits.data(), n, {1, 6, 6, 6}) == 1);
    const std::vector<float> negative = {-1.0f, -1.2f};
    CHECK(Sampler(p).sample(negative.data(), 2, {0}) == 1);

    struct Odd final : eng::TokenFilter {
        bool allows(uint32_t id) const override { return id % 2 == 1; }
    } odd;
    struct Nothing final : eng::TokenFilter {
        bool allows(uint32_t) const override { return false; }
    } nothing;
    const std::vector<float> nan(5, std::nanf(""));

    // Frequencies must match what llama.cpp's chain defines: top-k, then top-p and min-p on the plain
    // probabilities, then the temperature.
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0f, 2.0f);
    std::vector<float> many(300);
    for (float& x : many) x = normal(rng);
    struct Case { int32_t top_k; float top_p, min_p, temperature; bool filter; };
    for (const Case& c : {Case{0, 1.0f, 0.0f, 1.0f, false}, Case{5, 1.0f, 0.0f, 0.7f, false}, Case{0, 0.6f, 0.0f, 1.5f, false},
                          Case{0, 1.0f, 0.2f, 2.0f, false}, Case{40, 0.8f, 0.1f, 0.8f, false}, Case{40, 0.8f, 0.1f, 0.8f, true},
                          Case{300, 0.95f, 0.0f, 1.0f, true}, Case{0, 0.0f, 0.0f, 1.0f, false}}) {
        std::vector<uint32_t> ids;
        for (uint32_t i = 0; i < 300; ++i) {
            if (!c.filter || odd.allows(i)) ids.push_back(i);
        }
        std::sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) { return many[a] > many[b]; });
        if (c.top_k > 0) ids.resize(std::min(ids.size(), static_cast<size_t>(c.top_k)));
        const auto weight = [&](uint32_t id, float t) { return std::exp((many[id] - many[ids[0]]) / t); };
        double sum = 0.0;
        for (uint32_t id : ids) sum += weight(id, 1.0f);
        double seen = 0.0;
        size_t keep = 0;
        while (keep < ids.size() && (keep == 0 || seen < c.top_p * sum) && weight(ids[keep], 1.0f) >= c.min_p) {
            seen += weight(ids[keep++], 1.0f);
        }
        ids.resize(keep);
        sum = 0.0;
        for (uint32_t id : ids) sum += weight(id, c.temperature);

        SamplerParams q;
        q.top_k = c.top_k;
        q.top_p = c.top_p;
        q.min_p = c.min_p;
        q.temperature = c.temperature;
        q.seed = 5;
        Sampler s(q);
        constexpr int kDraws = 20000;
        std::vector<int> hits(300);
        std::vector<uint32_t> first;
        for (int i = 0; i < kDraws; ++i) {
            const uint32_t id = s.sample(many.data(), 300, {}, c.filter ? &odd : nullptr);
            ++hits[id];
            if (first.size() < 50) first.push_back(id);
        }
        int total = 0;
        for (uint32_t id : ids) {
            const double want = weight(id, c.temperature) / sum;
            CHECK(std::fabs(hits[id] / static_cast<double>(kDraws) - want) < 0.015);
            total += hits[id];
        }
        CHECK(total == kDraws); // nothing else

        // The same seed gives the same tokens, another one does not.
        s.restart();
        Sampler again(q);
        q.seed = 6;
        Sampler other(q);
        bool differs = false;
        for (uint32_t id : first) {
            CHECK(s.sample(many.data(), 300, {}, c.filter ? &odd : nullptr) == id);
            CHECK(again.sample(many.data(), 300, {}, c.filter ? &odd : nullptr) == id);
            differs |= other.sample(many.data(), 300, {}, c.filter ? &odd : nullptr) != id;
        }
        CHECK(differs == (ids.size() > 1));
    }
    for (float t : {0.0f, 1.0f}) {
        p.temperature = t;
        Sampler s(p);
        CHECK(odd.allows(s.sample(logits.data(), n, {}, &odd)));
        CHECK(s.sample(logits.data(), n, {}, &nothing) == Sampler::kNone);
        CHECK(s.sample(nan.data(), 5) == Sampler::kNone);
    }
}

static void test_thread_pool() {
    const int total = 17;
    const int expected_sum = total * (total + 1) / 2;

    for (uint32_t n_threads : {1u, 4u}) {
        eng::ThreadPool pool(n_threads);
        CHECK(pool.size() == n_threads);

        std::vector<int> values(static_cast<size_t>(total), 0);
        pool.run([&](eng::Worker& w) {
            w.each(total, 1, [&](int begin, int end) {
                for (int i = begin; i < end; ++i) {
                    values[static_cast<size_t>(i)] = i + 1;
                }
            });
        });

        int sum = 0;
        for (int v : values) {
            sum += v;
        }
        CHECK(sum == expected_sum);
    }
}

// Steps start only when the one before them is complete, whatever their size, and pieces are aligned.
static void test_parallel_steps() {
    eng::ThreadPool pool(4);
    std::vector<int> a(1000), b(1000);
    for (int round = 0; round < 200; ++round) {
        int total = 0;
        pool.run([&](eng::Worker& w) {
            w.each(1000, 16, [&](int begin, int end) {
                CHECK(begin % 16 == 0 && (end % 16 == 0 || end == 1000));
                for (int i = begin; i < end; ++i) a[static_cast<size_t>(i)] = i + round;
            });
            w.each(1000, 8, [&](int begin, int end) {
                for (int i = begin; i < end; ++i) b[static_cast<size_t>(i)] = a[static_cast<size_t>(999 - i)];
            });
            w.each(1, 1, [&](int, int) {
                for (int v : b) total += v - round;
            });
            w.each(1, 1, [&](int, int) { total *= 2; });
            w.each(1000, 64, [&](int begin, int end) {
                for (int i = begin; i < end; ++i) a[static_cast<size_t>(i)] = total;
            });
        });
        CHECK(a.front() == 999000 && a.back() == 999000);
        if (round % 50 == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2)); // let the workers fall asleep
        }
    }
}

static void test_c_api() {
    eng_model* m = nullptr;
    CHECK(eng_model_load(nullptr, &m) == ENG_BAD_ARG);
    const char* err = eng_last_error();
    CHECK(err != nullptr && err[0] != '\0');

    CHECK(eng_model_load("/nonexistent.gguf", &m) != ENG_OK);
    CHECK(m == nullptr);

    CHECK(eng_generate(nullptr, "hi", nullptr, nullptr) == ENG_BAD_ARG);

    eng_cancel(nullptr);
    eng_session_free(nullptr);
    eng_model_free(nullptr);

    for (int i = 0; i < 1000; ++i) {
        eng_params p = eng_default_params();
        CHECK(p.struct_size == sizeof(eng_params));
        eng_session* s = nullptr;
        CHECK(eng_session_new(nullptr, &p, &s) == ENG_BAD_ARG);
        CHECK(s == nullptr);
    }
}

void test_kv_q8() {
    eng::KvState kv(8, 2, 4, eng::KvType::Q8);
    CHECK(kv.type() == eng::KvType::Q8);

    float k_in[8] = {1.0f, -2.0f, 0.5f, 3.0f, -1.5f, 0.25f, 2.5f, -0.5f};
    float v_in[8] = {-0.5f, 1.25f, -3.0f, 0.75f, 2.0f, -1.0f, 0.0f, 1.5f};
    kv.store(2, k_in, v_in);

    float k_out[8] = {};
    float v_out[8] = {};
    kv.load(2, k_out, v_out);
    for (int i = 0; i < 8; ++i) {
        CHECK(std::fabs(k_in[i] - k_out[i]) < 0.05f);
        CHECK(std::fabs(v_in[i] - v_out[i]) < 0.05f);
    }
}

static eng::JsonGrammar after(const std::string& text) {
    eng::JsonGrammar g;
    for (char c : text) CHECK(g.advance(c));
    return g;
}

static void test_json_grammar() {
    const eng::JsonGrammar start;
    CHECK(!start.is_complete());
    for (const char* good : {"{\"a\": [1, true, null, \"hi\"]}", "0", "-0.5e+10", "12", "1E5", "\"\"", " [ ] ", "{}", "[[],{}]", "false",
                             "\"\\u00e9\\n\\/\\ud83d\\ude00\"", "\"\xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80\"", "[1 , 2]\n",
                             "{\"a\":{\"b\":[0,{\"c\":-1}]},\"d\":\"}\"}"}) {
        CHECK(after(good).is_complete());
    }
    for (const char* bad : {"{\"a\": }", "{bad}", "01", "-a", "1.e", "1e+]", "[1,]", "{\"a\":1,}", "[1}", "{\"a\"]", "tru ", "nulll", "\"\\x",
                            "\"\\u12g", "\"\t", "{} {", "1 2", "+1", ".5", "]", ",", "The", "\"\\udc00", "\"\\ud83dx", "\"\\ud83d\\n",
                            "\"\\ud83d\\u0041", "\"\xff", "\"\xc3\"", "\"\xc0\x80", "\"\xed\xa0\x80", "\"\xf5", "\"\xe0\x80", "\n\n\n\n"}) {
        CHECK(!start.can_append(bad));
    }
    CHECK(!start.can_append(std::string(200, ' ')));
    CHECK(!start.can_append(std::string(65, '[')) && start.can_append(std::string(64, '[')));

    // A number at top level can stop or go on; everything else is done when it is complete.
    CHECK(after("4").is_complete() && !after("4").is_done() && after("4").can_append("2"));
    CHECK(!after("4.").is_complete() && !after("-").is_complete());
    CHECK(after("4 ").is_done() && after("{}").is_done() && after("\"a\"").is_done());

    // Any text can be completed where it is allowed to be closed, and outside of arrays and objects anywhere.
    const std::string text = "{\"key\": [1.5e3, \"a\\n\\ud83d\\ude00\xf0\x9f\x98\x80\", {}, [], null], \"b\": {\"c\": \"d\"}}";
    eng::JsonGrammar g;
    int closable = 0;
    for (char c : text) {
        CHECK(g.advance(c));
        if (g.can_close()) {
            ++closable;
            eng::JsonGrammar closed = g;
            for (char e : g.closing()) CHECK(closed.advance(e));
            CHECK(closed.is_done());
        }
    }
    CHECK(closable == 20);
    CHECK(after("{\"a\":[1").can_close() == false && after("{\"a\":[1,").can_close() == false && after("{\"a").can_close() == false);
    CHECK(after("{\"a\":[1 ").closing() == "]}" && after("[\"x").closing() == "\"]");
    for (const char* number : {"[0", "[12", "{\"a\":-1.5", "[1e5"}) {
        g = after(number);
        g.end_number();
        CHECK(g.can_close() && !g.can_append("1") && g.can_append(","));
    }
    for (const char* other : {"[-", "[1.", "[1e", "[1e+", "[t", "{\"a\"", "{\"1"}) { // half a number, or none
        g = after(other);
        g.end_number();
        CHECK(!g.can_close() && g.can_append(other[1] == 't' ? "rue" : other[1] == '"' ? (other[2] == '1' ? "1" : ":") : "1"));
    }
    for (const char* scalar : {"", "t", "fals", "-", "0.", "1e", "1e-", "12", "\"abc"}) {
        CHECK(after(std::string(scalar) + after(scalar).closing()).is_complete());
    }

    // The whole text must be an object; what is inside may be anything.
    const eng::JsonGrammar object(true);
    for (const char* other : {"[", "1", "-", "\"", "t", "f", "n", " \n[", "{} {"}) CHECK(!object.can_append(other));
    for (const char* good : {"{}", " \n{\"a\": [1, \"b\", {\"c\": null}]} "}) CHECK(object.can_append(good));
    CHECK(object.closing() == "{}" && !object.can_close() && !object.is_complete());
    g = object;
    for (char c : std::string("{\"a\":[")) CHECK(g.advance(c));
    CHECK(g.closing() == "]}" && g.can_append("1]}") && !g.can_append("1]}1"));
}

static void test_json_filter() {
    // <turn> is a control token, <|y|> only looks like one.
    const std::vector<std::string_view> tokens = {"{\"", "a", "\":", "1", "}", "]", "<turn>", "</s>", "-", "\"}", "<|y|>"};
    const std::vector<std::string_view> merges;
    eng::TokenizerData data;
    data.pre = "default";
    data.tokens = &tokens;
    data.merges = &merges;
    data.types = {1, 1, 1, 1, 1, 1, 3, 3, 1, 1, 1};
    data.eos = 7;
    eng::Tokenizer t;
    std::string err;
    CHECK(t.build(data, err));
    eng::JsonFilter f(t);
    const auto allowed = [&](const std::string& text) {
        f.set(after(text));
        f.prepare();
        std::string ids;
        for (uint32_t id = 0; id < 12; ++id) ids += f.allows(id) ? '1' : '0';
        return ids;
    };
    CHECK(allowed("") == "101100001100");
    CHECK(allowed("{\"") == "111111001010"); // plain letters in a key, but no control token and no end
    CHECK(allowed("12") == "000100010000");   // more digits, or the end
    CHECK(allowed("{\"a\":\"") == "110111001110");
    CHECK(allowed("{}") == "000000010000");
}

int main() {
    std::string dir = std::string(std::getenv("TMPDIR") != nullptr ? std::getenv("TMPDIR") : "/tmp") + "/nex_runtime_XXXXXX";
    CHECK(mkdtemp(dir.data()) != nullptr);
    setenv("TMPDIR", dir.c_str(), 1);

    test_prefix_cache();
    test_prefix_cache_file();
    test_sliding_window();
    test_mixed_state();
    test_kv_q8();
    test_sampler();
    test_json_grammar();
    test_json_filter();
    test_drafter_guesses();
    test_drafter_saves_time();
    test_thread_pool();
    test_parallel_steps();
    test_c_api();

    std::filesystem::remove_all(dir);
    std::puts("test_runtime: PASS");
    return 0;
}
