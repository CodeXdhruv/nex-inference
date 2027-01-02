#include "tiny_model.h"

#include "engine.h"
#include "model/model.h"
#include "runtime/executor.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <new>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

// Counts allocations of the whole program. Not inlined, or GCC takes new and free for a mismatch.
static std::atomic<size_t> g_allocations{0};

[[gnu::noinline]] void* operator new(size_t n) {
    ++g_allocations;
    if (void* p = std::malloc(n != 0 ? n : 1)) {
        return p;
    }
    throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, size_t) noexcept { std::free(p); }

using namespace eng;

namespace {

std::vector<uint32_t> some_tokens(size_t n) {
    std::vector<uint32_t> ids;
    for (size_t i = 0; i < n; ++i) ids.push_back(static_cast<uint32_t>(i * i * 7 + i * 3) % tiny::kVocab);
    return ids;
}

// Logits after every token, evaluating `step` tokens at a time.
std::vector<float> all_logits(Executor& exec, const std::vector<uint32_t>& ids, size_t step) {
    std::vector<float> out;
    exec.state().reset();
    for (size_t i = 0; i < ids.size(); i += step) {
        const size_t n = std::min(step, ids.size() - i);
        CHECK(exec.eval(ids.data() + i, n, Logits::All));
        out.insert(out.end(), exec.logits(0), exec.logits(0) + n * exec.n_vocab());
    }
    return out;
}

void load(Model& m, const tiny::File& f) {
    std::string err;
    const bool ok = m.load(f.write().c_str(), err);
    if (!ok) std::fprintf(stderr, "%s\n", err.c_str());
    CHECK(ok);
}

void init(Executor& exec, const Model& m, ExecParams p) {
    std::string err;
    p.min_work = 1; // share out even the smallest step
    CHECK(exec.init(m, p, err));
}

tiny::File sliding_model() {
    tiny::File f = tiny::transformer("gemma3", 3);
    f.u32("gemma3.attention.sliding_window", 5);
    f.u32("gemma3.attention.sliding_window_pattern", 2);
    for (int i = 0; i < 3; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        f.random(b + "post_attention_norm.weight", {tiny::kEmbd}, 0.2f, 1.0f);
        f.random(b + "post_ffw_norm.weight", {tiny::kEmbd}, 0.2f, 1.0f);
        f.random(b + "attn_q_norm.weight", {tiny::kHeadDim}, 0.2f, 1.0f);
        f.random(b + "attn_k_norm.weight", {tiny::kHeadDim}, 0.2f, 1.0f);
    }
    return f;
}

tiny::File quantized_model() {
    tiny::File f = tiny::transformer("qwen2", 2);
    std::vector<std::string> names;
    for (const auto& [name, t] : f.tensors) {
        if (t.dims.size() == 2 && t.dims[0] % 32 == 0) names.push_back(name);
    }
    for (const std::string& name : names) f.quantize(name);
    return f;
}

// How tokens are grouped and how many threads run must not change a single bit.
void test_same_bits() {
    const std::vector<uint32_t> ids = some_tokens(50);
    for (const tiny::File& f : {tiny::transformer("llama", 2), sliding_model(), quantized_model()}) {
        Model m;
        load(m, f);
        for (KvType kv : {KvType::F16, KvType::Q8, KvType::F32}) {
            std::vector<float> want;
            for (uint32_t threads : {1u, 3u}) {
                for (uint32_t batch : {32u, 7u, 1u}) {
                    Executor exec;
                    ExecParams p;
                    p.n_threads = threads;
                    p.n_batch = batch;
                    p.kv = kv;
                    init(exec, m, p);
                    const std::vector<float> got = all_logits(exec, ids, 50);
                    if (want.empty()) want = got;
                    CHECK(std::isfinite(got.back()));
                    CHECK(got == want);
                }
            }
        }
    }
}

// Going back and evaluating again, or restoring a snapshot, gives what a fresh run gives.
void test_rollback() {
    const std::vector<uint32_t> ids = some_tokens(40);
    for (const tiny::File& f : {tiny::transformer("llama", 2), sliding_model()}) {
        Model m;
        load(m, f);
        Executor exec;
        ExecParams p;
        p.n_threads = 2;
        p.n_batch = 4;
        init(exec, m, p);
        const std::vector<float> want = all_logits(exec, ids, 40);
        const auto check_tail = [&](size_t from) {
            CHECK(exec.state().pos() == from);
            CHECK(exec.eval(ids.data() + from, ids.size() - from, Logits::All));
            const size_t n = (ids.size() - from) * tiny::kVocab;
            CHECK(std::equal(exec.logits(0), exec.logits(0) + n, want.end() - static_cast<std::ptrdiff_t>(n)));
        };

        CHECK(exec.state().truncate(37));
        check_tail(37);

        std::vector<uint8_t> snapshot;
        exec.state().save(snapshot);
        CHECK(exec.eval(ids.data(), 9, Logits::None)); // something else in between
        CHECK(exec.state().restore(snapshot, 40, 38));
        check_tail(38);

        // Text that was only drafted leaves no trace.
        CHECK(exec.state().truncate(38));
        CHECK(exec.eval(ids.data(), 2, Logits::Last));
        CHECK(exec.state().truncate(38));
        check_tail(38);
    }
}

void test_bounds() {
    Model m;
    load(m, tiny::transformer("llama", 1));
    Executor exec;
    ExecParams p;
    p.n_ctx = 8;
    init(exec, m, p);
    const std::vector<uint32_t> ids = some_tokens(9);
    CHECK(!exec.eval(ids.data(), 9, Logits::Last)); // more than the context holds
    CHECK(exec.state().pos() == 0);
    CHECK(exec.eval(ids.data(), 8, Logits::Last));
    CHECK(!exec.eval(ids.data(), 1, Logits::Last));
    exec.state().reset();
    const uint32_t bad = tiny::kVocab;
    CHECK(!exec.eval(&bad, 1, Logits::Last));
    CHECK(!exec.eval(ids.data(), 0, Logits::Last));

    // More threads than the machine could want.
    ExecParams many;
    many.n_threads = 5000;
    many.n_ctx = 8;
    init(exec, m, many);
    CHECK(exec.eval(ids.data(), 8, Logits::Last));
}

void test_no_allocation() {
    const std::vector<uint32_t> ids = some_tokens(60);
    for (const tiny::File& f : {quantized_model(), sliding_model()}) {
        Model m;
        load(m, f);
        Executor exec;
        ExecParams p;
        p.n_threads = 2;
        init(exec, m, p);
        const size_t before = g_allocations;
        CHECK(exec.eval(ids.data(), 40, Logits::Last));
        for (size_t i = 40; i < 60; ++i) CHECK(exec.eval(&ids[i], 1, Logits::Last));
        CHECK(exec.state().truncate(55));
        CHECK(g_allocations == before);
    }
}

// A backend whose packed layout is the original with every byte inverted.
size_t fake_pack_bytes(const Tensor* w) {
    return w->type == TensorType::Q8_0 ? tensor_total_bytes(w->type, w->cols, w->rows) : 0;
}
void fake_pack(const Tensor* w, void* dst) {
    const auto* src = static_cast<const uint8_t*>(w->data);
    for (size_t i = 0; i < fake_pack_bytes(w); ++i) static_cast<uint8_t*>(dst)[i] = static_cast<uint8_t>(~src[i]);
}
void fake_quantize(const float* x, Q8Act* out, uint64_t cols) {
    for (uint64_t b = 0; b < cols / 32; ++b) {
        float max = 0.0f;
        for (int i = 0; i < 32; ++i) max = std::max(max, std::fabs(x[b * 32 + static_cast<uint64_t>(i)]));
        out[b].scale = max / 127.0f;
        for (int i = 0; i < 32; ++i) {
            out[b].qs[i] = max == 0.0f ? int8_t{0} : static_cast<int8_t>(std::lround(x[b * 32 + static_cast<uint64_t>(i)] / out[b].scale));
        }
    }
}
void fake_matmul_q8(const Tensor* w, const Q8Act* x, float* out, int row0, int row1) {
    std::vector<float> f(w->cols);
    for (size_t i = 0; i < f.size(); ++i) f[i] = x[i / 32].scale * static_cast<float>(x[i / 32].qs[i % 32]);
    scalar_backend()->matmul(w, f.data(), out, row0, row1);
}
void fake_matmul_packed(const Tensor* w, const void* packed, const Q8Act* x, size_t x_stride, int n, float* out,
                        size_t out_stride, int row0, int row1) {
    CHECK(row0 % 32 == 0 && (row1 % 32 == 0 || static_cast<uint64_t>(row1) == w->rows));
    CHECK(reinterpret_cast<uintptr_t>(packed) % 64 == 0);
    std::vector<uint8_t> plain(fake_pack_bytes(w));
    for (size_t i = 0; i < plain.size() && packed != nullptr; ++i) plain[i] = static_cast<uint8_t>(~static_cast<const uint8_t*>(packed)[i]);
    const Tensor t{packed != nullptr ? plain.data() : w->data, w->type, w->cols, w->rows};
    std::vector<float> row(w->rows);
    for (int i = 0; i < n; ++i) {
        fake_matmul_q8(&t, x + static_cast<size_t>(i) * x_stride, row.data(), row0, row1);
        std::copy(row.begin() + row0, row.begin() + row1, out + static_cast<size_t>(i) * out_stride);
    }
}

void test_packed_weights() {
    BackendOps plain = *scalar_backend();
    plain.quantize_q8 = fake_quantize;
    plain.matmul_q8 = fake_matmul_q8;
    BackendOps packing = plain;
    packing.pack_bytes = fake_pack_bytes;
    packing.pack = fake_pack;
    packing.matmul_packed = fake_matmul_packed;

    const std::string path = quantized_model().write();
    const std::vector<uint32_t> ids = some_tokens(20);
    std::vector<float> want;
    const uint64_t output_bytes = tensor_total_bytes(TensorType::Q8_0, tiny::kEmbd, tiny::kVocab);
    const std::pair<const BackendOps*, uint64_t> cases[] = {
        {&plain, UINT64_MAX}, {&packing, 0}, {&packing, output_bytes}, {&packing, UINT64_MAX}};
    for (const auto& [ops, limit] : cases) {
        Model m;
        m.max_packed = limit;
        std::string err;
        CHECK(m.load(path.c_str(), err, ops));
        CHECK((m.output.packed != nullptr) == (ops == &packing && limit != 0));
        Executor exec;
        ExecParams p;
        p.n_threads = 2;
        p.n_batch = 5;
        init(exec, m, p);
        const std::vector<float> got = all_logits(exec, ids, 20);
        if (want.empty()) want = got;
        CHECK(got == want);
    }
}

// Makes the matrices of a model 256 wide where they were kEmbd, and the output matrix random Q6_K.
void widen(tiny::File& f, const std::string& arch, uint32_t words) {
    f.u32(arch + ".embedding_length", 256);
    std::vector<std::string> names;
    for (const auto& entry : f.tensors) names.push_back(entry.first);
    for (const std::string& name : names) {
        std::vector<uint64_t> dims = f.tensors.at(name).dims;
        std::replace(dims.begin(), dims.end(), uint64_t{tiny::kEmbd}, uint64_t{256});
        const bool norm = dims.size() == 1;
        f.random(name, dims, norm ? 0.2f : 0.1f, norm ? 1.0f : 0.0f);
    }
    tiny::Tensor t{{256, words}, static_cast<uint32_t>(TensorType::Q6_K), std::vector<uint8_t>(words * sizeof(Q6KBlock))};
    for (uint8_t& b : t.data) b = static_cast<uint8_t>(f.rng());
    for (size_t i = 0; i < words; ++i) {
        const uint16_t d = f32_to_f16(i % 2 == 0 ? 1e-4f : -1e-4f);
        std::memcpy(&t.data[i * sizeof(Q6KBlock) + offsetof(Q6KBlock, d)], &d, sizeof(d));
    }
    f.tensors["output.weight"] = t;
}

// With set_best_only the largest logit is where it was, to the bit, and every other one is either the same or
// -infinity. For the backends that can, most must be -infinity, except with Q6_K in batches of more than 3 tokens.
void test_best_only() {
    constexpr uint32_t kWords = 1003; // the last group of rows is not full
    for (const auto& [name, k_quant] : {std::pair<const char*, bool>{"llama", false}, {"granite", false}, {"llama", true}}) {
        const std::string arch = name;
        tiny::File f = tiny::transformer(arch, 1);
        std::vector<std::string> tokens;
        for (uint32_t i = 0; i < kWords; ++i) tokens.push_back("<" + std::to_string(i) + ">");
        f.strings("tokenizer.ggml.tokens", tokens);
        f.i32s("tokenizer.ggml.token_type", std::vector<int32_t>(kWords, 1));
        f.random("token_embd.weight", {tiny::kEmbd, kWords}, 1.0f);
        f.random("output.weight", {tiny::kEmbd, kWords}, 0.25f);
        if (k_quant) {
            widen(f, arch, kWords);
        } else {
            f.quantize("output.weight");
        }
        f.f32("granite.logit_scale", 3.0f);
        f.f32("granite.attention.scale", 0.2f);
        f.f32("granite.embedding_scale", 1.0f);
        f.f32("granite.residual_scale", 1.0f);
        Model m;
        load(m, f);
        const std::vector<uint32_t> ids = some_tokens(40);
        std::vector<float> want, reduced;
        for (uint32_t threads : {1u, 3u}) {
            for (uint32_t batch : {1u, 3u, 7u, 32u}) {
                Executor exec;
                ExecParams p;
                p.n_threads = threads;
                p.n_batch = batch;
                init(exec, m, p);
                if (want.empty()) want = all_logits(exec, ids, 40);
                exec.set_best_only(true);
                const std::vector<float> got = all_logits(exec, ids, 40);
                if (reduced.empty()) reduced = got;
                CHECK(got == (k_quant && batch > 3 ? want : reduced));
            }
        }
        size_t left = 0;
        for (size_t t = 0; t < ids.size(); ++t) {
            const float best = *std::max_element(&want[t * kWords], &want[t * kWords] + kWords);
            for (size_t i = t * kWords; i < (t + 1) * kWords; ++i) {
                CHECK(reduced[i] == want[i] || (std::isinf(reduced[i]) && reduced[i] < 0.0f && want[i] < best));
                left += std::isinf(reduced[i]) ? 0 : 1;
            }
        }
        CHECK(left < want.size() / (m.backend->limits != nullptr ? 2 : 1) + 1);

        // A low cap makes many logits equal, and then the first of them counts.
        f.f32(arch + ".final_logit_softcapping", 0.01f);
        Model capped;
        load(capped, f);
        Executor exec;
        init(exec, capped, {});
        want = all_logits(exec, ids, 40);
        exec.set_best_only(true);
        CHECK(all_logits(exec, ids, 40) == want);
    }
}

// Every file must load or be refused with a message; none may read or write out of bounds.
void test_bad_files() {
    using Change = std::function<void(tiny::File&)>;
    const auto refused = [](const char* part, const Change& change) {
        tiny::File f = tiny::transformer("llama", 2);
        change(f);
        Model m;
        std::string err;
        if (m.load(f.write().c_str(), err) || err.find(part) == std::string::npos) {
            std::fprintf(stderr, "message \"%s\" does not mention \"%s\"\n", err.c_str(), part);
            CHECK(false);
        }
    };
    const auto shape = [](const char* name, std::vector<uint64_t> dims) {
        return [=](tiny::File& f) { f.random(name, dims, 1.0f); };
    };
    const auto number = [](const char* key, uint32_t v) {
        return [=](tiny::File& f) { f.u32(key, v); };
    };

    for (const auto& entry : tiny::transformer("llama", 2).tensors) {
        if (entry.first != "output.weight") { // then the embedding is used
            refused(entry.first.c_str(), [&](tiny::File& f) { f.tensors.erase(entry.first); });
        }
        refused(entry.first.c_str(), [&](tiny::File& f) {
            std::vector<uint64_t> dims = entry.second.dims;
            dims.front() -= 1;
            f.random(entry.first, dims, 1.0f);
        });
    }
    refused("blk.0.attn_q.weight has shape [64, 97], expected [64, 96]", shape("blk.0.attn_q.weight", {64, 97}));
    refused("blk.0.attn_q.weight", shape("blk.0.attn_q.weight", {96, 64}));
    refused("blk.1.ffn_down.weight", shape("blk.1.ffn_down.weight", {128, 64}));
    refused("blk.0.attn_q.bias", shape("blk.0.attn_q.bias", {95}));
    refused("blk.0.attn_q_norm.weight is not part of", shape("blk.0.attn_q_norm.weight", {24}));
    refused("blk.7.attn_q.weight is not part of", shape("blk.7.attn_q.weight", {64, 96}));
    refused("must be F32", [](tiny::File& f) {
        f.random("output_norm.weight", {64}, 1.0f);
        f.quantize("output_norm.weight");
    });
    refused("unsupported type IQ2_XXS (supported: F32", [](tiny::File& f) { f.tensors["output.weight"].type = 16; });
    refused("unsupported type TQ1_0", [](tiny::File& f) { f.tensors["output.weight"].type = 34; });
    refused("unsupported architecture", [](tiny::File& f) { f.str("general.architecture", "nonesuch"); });
    refused("expert_count", shape("blk.0.ffn_gate_inp.weight", {64, 8}));

    refused("block_count", number("llama.block_count", 0));
    refused("block_count", number("llama.block_count", 1000000));
    refused("blk.2.attn_norm.weight", number("llama.block_count", 3));
    refused("context_length", number("llama.context_length", 0));
    refused("head_count", number("llama.attention.head_count", 0));
    refused("head_count", number("llama.attention.head_count_kv", 0));
    refused("head_count", number("llama.attention.head_count_kv", 3));
    refused("head_count", number("llama.attention.head_count", 0xFFFFFFFFu));
    refused("key_length", number("llama.attention.key_length", 0));
    refused("key_length", number("llama.attention.key_length", 0xFFFFFFFFu));
    refused("blk.0.attn_q.weight", number("llama.attention.key_length", 26));
    refused("RoPE", number("llama.rope.dimension_count", 48));
    refused("RoPE", number("llama.rope.dimension_count", 5));
    refused("rope_freqs.weight", shape("rope_freqs.weight", {11}));
    refused("blk.0.ffn_gate.weight", number("llama.feed_forward_length", 0));
    refused("blk.0.ffn_gate.weight", number("llama.feed_forward_length", 0xFFFFFFFFu));
    refused("for every layer", [](tiny::File& f) { f.i32s("llama.feed_forward_length", {96}); });
    refused("negative", [](tiny::File& f) { f.i32s("llama.feed_forward_length", {96, -96}); });
    refused("not a finite float", [](tiny::File& f) { f.f32("llama.rope.freq_base", NAN); });
    refused("not an unsigned integer", [](tiny::File& f) { f.f32("llama.block_count", 2.0f); });
    refused("vocabulary", number("tokenizer.ggml.bos_token_id", tiny::kVocab));
    refused("vocabulary", number("tokenizer.ggml.eos_token_id", 0x7FFFFFFFu));
    refused("token_embd.weight", [](tiny::File& f) { f.strings("tokenizer.ggml.tokens", {"a", "b"}); f.u32("tokenizer.ggml.bos_token_id", 0); f.u32("tokenizer.ggml.eos_token_id", 1); });
}

// Per-layer numbers and tensors that hold several matrices.
void test_layouts() {
    tiny::File f = tiny::transformer("llama", 2);
    f.i32s("llama.feed_forward_length", {96, 64});
    f.i32s("llama.attention.head_count_kv", {2, 4});
    f.random("blk.1.ffn_gate.weight", {64, 64}, 0.1f);
    f.random("blk.1.ffn_up.weight", {64, 64}, 0.1f);
    f.random("blk.1.ffn_down.weight", {64, 64}, 0.1f);
    f.random("blk.1.attn_k.weight", {64, 96}, 0.1f);
    f.random("blk.1.attn_v.weight", {64, 96}, 0.1f);
    const std::vector<uint32_t> ids = some_tokens(12);
    Model split;
    load(split, f);
    Executor a;
    init(a, split, {});
    const std::vector<float> want = all_logits(a, ids, 12);

    auto& t = f.tensors;
    tiny::Tensor fused = t["blk.1.attn_q.weight"];
    for (const char* name : {"blk.1.attn_k.weight", "blk.1.attn_v.weight"}) {
        fused.data.insert(fused.data.end(), t[name].data.begin(), t[name].data.end());
        fused.dims[1] += t[name].dims[1];
    }
    t.erase("blk.1.attn_q.weight");
    t.erase("blk.1.attn_k.weight");
    t.erase("blk.1.attn_v.weight");
    t["blk.1.attn_qkv.weight"] = fused;
    Model joint;
    load(joint, f);
    Executor b;
    init(b, joint, {});
    CHECK(all_logits(b, ids, 12) == want);
}

// The public API on a model that produces nonsense, but reproducibly: a second call that continues from the
// prefix cache must say the same as the first, whatever was cached in between.
void test_generate() {
    const std::string path = tiny::transformer("llama", 2).write();
    eng_model* m = nullptr;
    CHECK(eng_model_load(path.c_str(), &m) == ENG_OK);
    eng_params p = eng_default_params();
    p.n_threads = 2;
    p.max_tokens = 20;
    eng_session* s = nullptr;
    CHECK(eng_session_new(m, &p, &s) == ENG_OK);
    const auto run = [&](const char* prompt) {
        std::string text;
        CHECK(eng_generate(s, prompt, [](const char* t, size_t n, void* u) {
            static_cast<std::string*>(u)->append(t, n);
            return 0;
        }, &text) == ENG_OK);
        return text;
    };
    const std::string a = run("hello,world");
    CHECK(!a.empty());
    const std::string b = run("hello,world,and,more");
    CHECK(run("hello,world") == a); // a strict prefix of what is cached
    CHECK(run("hello,world") == a); // exactly what is cached
    CHECK(run("hello,world,and,more") == b);
    eng_session_free(s);
    eng_model_free(m);
}

// What a file suggests for sampling reaches the caller, and callers built against an older eng_params still work.
void test_params() {
    tiny::File f = tiny::transformer("llama", 1);
    f.f32("general.sampling.temp", 0.5f);
    f.scalar("general.sampling.top_k", GgufType::I32, static_cast<int32_t>(50));
    f.f32("general.sampling.penalty_repeat", 1.125f);
    f.f32("general.sampling.top_p", -3.0f); // nonsense
    f.str("tokenizer.chat_template", "{{ messages }}");
    const std::string path = f.write();
    Model model;
    std::string err;
    CHECK(model.load(path.c_str(), err) && model.chat_template == "{{ messages }}");

    eng_model* m = nullptr;
    CHECK(eng_model_load(path.c_str(), &m) == ENG_OK);
    eng_params p = eng_model_params(m);
    CHECK(p.temperature == 0.5f && p.top_k == 50 && p.repeat_penalty == 1.125f && p.top_p == 1.0f);

    eng_session* s = nullptr;
    p.struct_size = offsetof(eng_params, min_p);
    CHECK(eng_session_new(m, &p, &s) == ENG_OK);
    eng_session_free(s);
    p.struct_size = 8;
    CHECK(eng_session_new(m, &p, &s) == ENG_BAD_ARG && s == nullptr);
    eng_model_free(m);
}

} // namespace

int main() {
    test_same_bits();
    test_rollback();
    test_bounds();
    test_no_allocation();
    test_packed_weights();
    test_best_only();
    test_bad_files();
    test_layouts();
    test_generate();
    test_params();
    std::puts("test_model: PASS");
    return 0;
}
