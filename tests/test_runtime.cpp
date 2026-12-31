#include "engine.h"
#include "runtime/drafter.h"
#include "runtime/json_grammar.h"
#include "runtime/kv_cache.h"
#include "runtime/prefix_cache.h"
#include "runtime/thread_pool.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

static bool near(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol;
}

static void test_prefix_cache() {
    const uint32_t n_layers = 2;
    const uint32_t max_ctx = 8;
    const uint32_t n_kv_heads = 2;
    const uint32_t head_dim = 4;
    const size_t row_len = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim);

    eng::KvCache kv;
    CHECK(kv.init(n_layers, max_ctx, n_kv_heads, head_dim));

    const uint64_t model_key = 0x123456789ABCDEF0ULL;
    const std::vector<uint32_t> prompt = {10, 20, 30, 40};
    std::vector<float> k_buf(row_len);
    std::vector<float> v_buf(row_len);

    for (uint32_t l = 0; l < n_layers; ++l) {
        for (uint32_t p = 0; p < prompt.size(); ++p) {
            for (size_t i = 0; i < row_len; ++i) {
                k_buf[i] = static_cast<float>((l + 1) * 10 + p + 1) + static_cast<float>(i) * 0.25f;
                v_buf[i] = static_cast<float>((l + 1) * -10 - static_cast<int>(p) - 1) - static_cast<float>(i) * 0.5f;
            }
            kv.store(l, p, k_buf.data(), v_buf.data());
        }
    }
    kv.set_pos(static_cast<uint32_t>(prompt.size()));

    std::vector<uint16_t> expected_k(n_layers * prompt.size() * row_len);
    std::vector<uint16_t> expected_v(n_layers * prompt.size() * row_len);
    for (uint32_t l = 0; l < n_layers; ++l) {
        const size_t layer_elems = prompt.size() * row_len;
        std::memcpy(expected_k.data() + l * layer_elems, kv.k_layer(l), layer_elems * sizeof(uint16_t));
        std::memcpy(expected_v.data() + l * layer_elems, kv.v_layer(l), layer_elems * sizeof(uint16_t));
    }

    const std::vector<float> expected_logits = {0.5f, -1.25f, 3.0f, 2.5f};

    eng::PrefixCache cache;
    cache.save(model_key, max_ctx, prompt, kv, expected_logits);

    CHECK(cache.match_prefix(model_key + 1, max_ctx, prompt) == 0);
    CHECK(cache.match_prefix(model_key, max_ctx + 1, prompt) == 0);
    CHECK(cache.match_prefix(model_key, max_ctx, prompt) == 4);
    CHECK(cache.match_prefix(model_key, max_ctx, {10, 20, 99}) == 2);

    eng::KvCache restored_kv;
    CHECK(restored_kv.init(n_layers, max_ctx, n_kv_heads, head_dim));
    std::vector<float> restored_logits;

    CHECK(cache.restore(4, restored_kv, restored_logits));
    CHECK(restored_kv.pos() == 4);
    CHECK(restored_logits.size() == expected_logits.size());
    for (size_t i = 0; i < expected_logits.size(); ++i) {
        CHECK(near(restored_logits[i], expected_logits[i]));
    }
    for (uint32_t l = 0; l < n_layers; ++l) {
        const size_t layer_elems = prompt.size() * row_len;
        CHECK(std::memcmp(restored_kv.k_layer(l), expected_k.data() + l * layer_elems,
                          layer_elems * sizeof(uint16_t)) == 0);
        CHECK(std::memcmp(restored_kv.v_layer(l), expected_v.data() + l * layer_elems,
                          layer_elems * sizeof(uint16_t)) == 0);
    }

    cache.clear();
    CHECK(cache.match_prefix(model_key, max_ctx, prompt) == 0);
}

static void test_prefix_cache_disk() {
    const char* tmp = std::getenv("TMPDIR");
    const std::string path = std::string(tmp != nullptr ? tmp : "/tmp") + "/nex_prefix_cache_test.bin";
    const char* cache_path = path.c_str();
    const uint32_t n_layers = 2;
    const uint32_t max_ctx = 8;
    const uint32_t n_kv_heads = 2;
    const uint32_t head_dim = 4;
    const size_t row_len = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim);

    eng::KvCache kv;
    CHECK(kv.init(n_layers, max_ctx, n_kv_heads, head_dim));

    const uint64_t model_key = 0x123456789ABCDEF0ULL;
    const std::vector<uint32_t> prompt = {10, 20, 30, 40};
    std::vector<float> k_buf(row_len);
    std::vector<float> v_buf(row_len);

    for (uint32_t l = 0; l < n_layers; ++l) {
        for (uint32_t p = 0; p < prompt.size(); ++p) {
            for (size_t i = 0; i < row_len; ++i) {
                k_buf[i] = static_cast<float>((l + 1) * 10 + p + 1) + static_cast<float>(i) * 0.25f;
                v_buf[i] = static_cast<float>((l + 1) * -10 - static_cast<int>(p) - 1) - static_cast<float>(i) * 0.5f;
            }
            kv.store(l, p, k_buf.data(), v_buf.data());
        }
    }
    kv.set_pos(static_cast<uint32_t>(prompt.size()));

    std::vector<uint16_t> expected_k(n_layers * prompt.size() * row_len);
    std::vector<uint16_t> expected_v(n_layers * prompt.size() * row_len);
    for (uint32_t l = 0; l < n_layers; ++l) {
        const size_t layer_elems = prompt.size() * row_len;
        std::memcpy(expected_k.data() + l * layer_elems, kv.k_layer(l), layer_elems * sizeof(uint16_t));
        std::memcpy(expected_v.data() + l * layer_elems, kv.v_layer(l), layer_elems * sizeof(uint16_t));
    }

    const std::vector<float> expected_logits = {0.5f, -1.25f, 3.0f, 2.5f};

    eng::PrefixCache cache;
    cache.save(model_key, max_ctx, prompt, kv, expected_logits);
    CHECK(cache.save_to_file(cache_path));

    eng::PrefixCache loaded;
    CHECK(!loaded.load_from_file(cache_path, model_key + 1, max_ctx));
    CHECK(!loaded.load_from_file(cache_path, model_key, max_ctx + 1));
    CHECK(loaded.load_from_file(cache_path, model_key, max_ctx));
    CHECK(loaded.match_prefix(model_key, max_ctx, prompt) == prompt.size());

    eng::KvCache restored_kv;
    CHECK(restored_kv.init(n_layers, max_ctx, n_kv_heads, head_dim));
    std::vector<float> restored_logits;

    CHECK(loaded.restore(prompt.size(), restored_kv, restored_logits));
    CHECK(restored_kv.pos() == prompt.size());
    CHECK(restored_logits.size() == expected_logits.size());
    for (size_t i = 0; i < expected_logits.size(); ++i) {
        CHECK(near(restored_logits[i], expected_logits[i]));
    }
    for (uint32_t l = 0; l < n_layers; ++l) {
        const size_t layer_elems = prompt.size() * row_len;
        CHECK(std::memcmp(restored_kv.k_layer(l), expected_k.data() + l * layer_elems,
                          layer_elems * sizeof(uint16_t)) == 0);
        CHECK(std::memcmp(restored_kv.v_layer(l), expected_v.data() + l * layer_elems,
                          layer_elems * sizeof(uint16_t)) == 0);
    }

    std::remove(cache_path);
}

static void test_ngram_drafter() {
    const std::vector<uint32_t> history = {1, 2, 3, 4, 5, 1, 2, 3};
    std::vector<uint32_t> out;

    eng::NgramDrafter disabled(0, 3);
    CHECK(!disabled.enabled());
    disabled.propose(history, out);
    CHECK(out.empty());

    eng::NgramDrafter drafter(3, 3);
    CHECK(drafter.enabled());
    drafter.propose(history, out);
    CHECK(out.size() == 2);
    CHECK(out[0] == 4);
    CHECK(out[1] == 5);

    drafter.record_result(16, 2);
    CHECK(!drafter.enabled());

    drafter.reset(3);
    CHECK(drafter.enabled());
}

static void test_thread_pool() {
    const int total = 17;
    const int expected_sum = total * (total + 1) / 2;

    for (uint32_t n_threads : {1u, 4u}) {
        eng::ThreadPool pool(n_threads);
        CHECK(pool.size() == n_threads);

        std::vector<int> values(static_cast<size_t>(total), 0);
        pool.parallel_for(total, [&values](int begin, int end) {
            for (int i = begin; i < end; ++i) {
                values[static_cast<size_t>(i)] = i + 1;
            }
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
    eng::KvCache kv;
    CHECK(kv.init(1, 8, 2, 4, eng::KvType::Q8));
    CHECK(kv.kv_type() == eng::KvType::Q8);

    float k_in[8] = {1.0f, -2.0f, 0.5f, 3.0f, -1.5f, 0.25f, 2.5f, -0.5f};
    float v_in[8] = {-0.5f, 1.25f, -3.0f, 0.75f, 2.0f, -1.0f, 0.0f, 1.5f};
    kv.store(0, 2, k_in, v_in);

    float k_out[8] = {};
    float v_out[8] = {};
    kv.load_k_row(0, 2, k_out);
    kv.load_v_row(0, 2, v_out);

    for (int i = 0; i < 8; ++i) {
        CHECK(std::fabs(k_in[i] - k_out[i]) < 0.05f);
        CHECK(std::fabs(v_in[i] - v_out[i]) < 0.05f);
    }
}

void test_json_grammar() {
    eng::JsonGrammar g;
    CHECK(!g.is_complete());
    CHECK(g.can_append("{\"a\": [1, true, null, \"hi\"]}"));
    CHECK(!g.can_append("{\"a\": }"));
    CHECK(!g.can_append("{bad}"));
    g.accept("{\"name\":\"nex\",\"ok\":true}");
    CHECK(g.is_complete());
    g.reset();
    CHECK(!g.is_complete());
}

int main() {
    test_prefix_cache();
    test_prefix_cache_disk();
    test_kv_q8();
    test_json_grammar();
    test_ngram_drafter();
    test_thread_pool();
    test_parallel_steps();
    test_c_api();
    std::puts("test_runtime: PASS");
    return 0;
}
