// Layers that carry state from token to token other than keys and values, on small random models.
#include "tiny_model.h"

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

constexpr uint64_t kEmbd = tiny::kEmbd;

// Drops the attention of a layer.
void erase_attention(tiny::File& f, const std::string& layer) {
    for (const char* name : {"attn_q", "attn_k", "attn_v", "attn_output"}) {
        f.tensors.erase(layer + name + ".weight");
    }
}

// Convolution, full attention, convolution, sliding attention.
tiny::File lfm3() {
    tiny::File f = tiny::transformer("lfm3", 4);
    f.i32s("lfm3.attention.head_count_kv", {0, 2, 0, 2});
    f.i32s("lfm3.attention.sliding_window_pattern", {0, 0, 0, 1});
    f.u32("lfm3.attention.sliding_window", 5);
    f.f32("lfm3.rope.freq_base_swa", 100.0f);
    f.u32("lfm3.shortconv.l_cache", 7);
    f.random("rope_freqs.weight", {tiny::kHeadDim / 2}, 0.2f, 2.0f);
    for (int i = 0; i < 4; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        f.random(b + "post_attention_norm.weight", {kEmbd}, 0.2f, 1.0f);
        f.random(b + "post_ffw_norm.weight", {kEmbd}, 0.2f, 1.0f);
        if (i % 2 == 0) {
            erase_attention(f, b);
            f.random(b + "shortconv.in_proj.weight", {kEmbd, 3 * kEmbd}, 0.2f);
            f.random(b + "shortconv.conv.weight", {7, kEmbd}, 0.5f);
            f.random(b + "shortconv.out_proj.weight", {kEmbd, kEmbd}, 0.12f);
        } else {
            f.random(b + "attn_q_norm.weight", {tiny::kHeadDim}, 0.2f, 1.0f);
            f.random(b + "attn_k_norm.weight", {tiny::kHeadDim}, 0.2f, 1.0f);
            f.random(b + "attn_gate.weight", {kEmbd, tiny::kHeads}, 0.2f);
        }
    }
    return f;
}

// Three gated delta nets and attention with gates, twice. Four value heads share two key heads.
tiny::File qwen35() {
    constexpr uint64_t dim = 32;
    constexpr uint64_t keys = 2 * dim;
    constexpr uint64_t values = 4 * dim;
    tiny::File f = tiny::transformer("qwen35", 5);
    f.i32s("qwen35.rope.dimension_sections", {3, 2, 1, 0});
    f.u32("qwen35.rope.dimension_count", 12);
    f.u32("qwen35.ssm.conv_kernel", 4);
    f.u32("qwen35.ssm.state_size", dim);
    f.u32("qwen35.ssm.group_count", 2);
    f.u32("qwen35.ssm.time_step_rank", 4);
    f.u32("qwen35.ssm.inner_size", values);
    for (int i = 0; i < 5; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        f.tensors.erase(b + "ffn_norm.weight");
        f.random(b + "post_attention_norm.weight", {kEmbd}, 0.2f, 1.0f);
        if (i != 3) {
            erase_attention(f, b);
            f.random(b + "attn_qkv.weight", {kEmbd, 2 * keys + values}, 0.2f);
            f.random(b + "attn_gate.weight", {kEmbd, values}, 0.2f);
            f.random(b + "ssm_conv1d.weight", {4, 2 * keys + values}, 0.7f);
            f.random(b + "ssm_alpha.weight", {kEmbd, 4}, 0.12f);
            f.random(b + "ssm_beta.weight", {kEmbd, 4}, 0.12f);
            f.random(b + "ssm_dt.bias", {4}, 0.5f);
            f.random(b + "ssm_a", {4}, 0.05f, -0.2f);
            f.random(b + "ssm_norm.weight", {dim}, 0.2f, 1.0f);
            f.random(b + "ssm_out.weight", {values, kEmbd}, 0.09f);
        } else {
            f.random(b + "attn_q.weight", {kEmbd, 2 * tiny::kHeads * tiny::kHeadDim}, 0.2f);
            f.random(b + "attn_q_norm.weight", {tiny::kHeadDim}, 0.2f, 1.0f);
            f.random(b + "attn_k_norm.weight", {tiny::kHeadDim}, 0.2f, 1.0f);
        }
    }
    return f;
}

tiny::File quantized(tiny::File f) {
    for (const char* part : {"ffn_", "attn_q.", "attn_k.", "attn_v.", "attn_qkv.", "attn_gate.", "_proj.", "ssm_out.", "ssm_alpha.", "ssm_beta."}) {
        for (auto& [name, t] : f.tensors) {
            if (name.find(part) != std::string::npos && t.dims.size() == 2 && t.dims[0] % 32 == 0 && t.type == 0) f.quantize(name);
        }
    }
    return f;
}

struct Kind {
    const char* name;
    tiny::File file;
    bool any_batch; // can go back by a whole batch even if the last one was smaller
};

std::vector<Kind> kinds() {
    return {{"lfm3", lfm3(), true}, {"lfm3 q8", quantized(lfm3()), true},
            {"qwen35", qwen35(), false}, {"qwen35 q8", quantized(qwen35()), false}};
}

std::vector<uint32_t> some_tokens(size_t n) {
    std::vector<uint32_t> ids;
    for (size_t i = 0; i < n; ++i) ids.push_back(static_cast<uint32_t>(i * i * 7 + i * 3) % tiny::kVocab);
    return ids;
}

void load(Model& m, const tiny::File& f) {
    std::string err;
    const bool ok = m.load(f.write().c_str(), err);
    if (!ok) std::fprintf(stderr, "%s\n", err.c_str());
    CHECK(ok);
}

void init(Executor& exec, const Model& m, uint32_t threads, uint32_t batch, const BackendOps* backend = nullptr) {
    ExecParams p;
    p.n_threads = threads;
    p.n_batch = batch;
    p.backend = backend;
    p.min_work = 1; // share out even the smallest step
    std::string err;
    CHECK(exec.init(m, p, err));
}

// Evaluates ids[from, to) and compares the logits with those of one uninterrupted run.
void eval(Executor& exec, const std::vector<uint32_t>& ids, const std::vector<float>& want, size_t from, size_t to) {
    CHECK(exec.state().pos() == from);
    CHECK(exec.eval(ids.data() + from, to - from, Logits::All));
    const size_t n = (to - from) * tiny::kVocab;
    CHECK(std::equal(exec.logits(0), exec.logits(0) + n, want.begin() + static_cast<std::ptrdiff_t>(from * tiny::kVocab)));
}

std::vector<float> all_logits(Executor& exec, const std::vector<uint32_t>& ids) {
    exec.state().reset();
    CHECK(exec.eval(ids.data(), ids.size(), Logits::All));
    std::vector<float> out(exec.logits(0), exec.logits(0) + ids.size() * tiny::kVocab);
    for (float x : out) CHECK(std::isfinite(x));
    return out;
}

// How tokens are grouped and how many threads run must not change a single bit, with either backend.
void test_same_bits(const Kind& kind) {
    const std::vector<uint32_t> ids = some_tokens(90);
    Model m;
    load(m, kind.file);
    for (const BackendOps* backend : {m.backend, scalar_backend()}) {
        std::vector<float> want;
        for (uint32_t threads : {1u, 3u}) {
            for (uint32_t batch : {32u, 90u, 7u, 1u}) {
                Executor exec;
                init(exec, m, threads, batch, backend);
                const std::vector<float> got = all_logits(exec, ids);
                if (want.empty()) want = got;
                CHECK(got == want);
                CHECK(all_logits(exec, ids) == want); // reset() leaves nothing behind
            }
        }
    }
}

// Drafts: a few tokens are evaluated in one batch, some of them turn out wrong and are taken back.
void test_drafts(const Kind& kind) {
    const std::vector<uint32_t> ids = some_tokens(120);
    Model m;
    load(m, kind.file);
    Executor exec;
    init(exec, m, 2, 32);
    const std::vector<float> want = all_logits(exec, ids);
    exec.state().reset();
    eval(exec, ids, want, 0, 40);
    std::mt19937 rng(3);
    for (size_t pos = 40; pos + 17 < ids.size();) {
        const size_t right = rng() % 17; // of the 17 tokens in the batch
        std::vector<uint32_t> draft(ids.begin() + static_cast<std::ptrdiff_t>(pos), ids.begin() + static_cast<std::ptrdiff_t>(pos + 17));
        for (size_t i = right; i < draft.size(); ++i) draft[i] = rng() % tiny::kVocab;
        CHECK(exec.eval(draft.data(), draft.size(), Logits::All));
        CHECK(std::equal(want.begin() + static_cast<std::ptrdiff_t>(pos * tiny::kVocab),
                         want.begin() + static_cast<std::ptrdiff_t>((pos + right) * tiny::kVocab), exec.logits(0)));
        if (rng() % 2 == 0) CHECK(exec.state().truncate(static_cast<uint32_t>(pos + 17))); // nothing to do
        if (rng() % 2 == 0) CHECK(exec.state().truncate(static_cast<uint32_t>(pos + (right + 17) / 2)));
        CHECK(exec.state().truncate(static_cast<uint32_t>(pos + right)));
        pos += right;
        if (rng() % 3 == 0) { // some of the time a single token follows
            eval(exec, ids, want, pos, pos + 1);
            ++pos;
        }
    }
}

// How far back it goes, and that a refusal changes nothing.
void test_limits(const Kind& kind) {
    const std::vector<uint32_t> ids = some_tokens(100);
    Model m;
    load(m, kind.file);
    Executor exec;
    init(exec, m, 2, 8);
    const std::vector<float> want = all_logits(exec, ids);
    exec.state().reset();
    eval(exec, ids, want, 0, 50); // batches of 8, the last one starts at 48
    CHECK(!exec.state().truncate(20));
    CHECK(exec.state().pos() == 50);
    CHECK(!exec.state().truncate(0));
    CHECK(exec.state().truncate(48));
    eval(exec, ids, want, 48, 56);
    for (size_t i = 56; i < 70; ++i) eval(exec, ids, want, i, i + 1);
    CHECK(exec.state().truncate(62) == kind.any_batch);
    if (!kind.any_batch) {
        CHECK(!exec.state().truncate(68));
        CHECK(exec.state().truncate(69));
    }
    eval(exec, ids, want, exec.state().pos(), 80);
    // Text shorter than the memory of a convolution.
    exec.state().reset();
    eval(exec, ids, want, 0, 2);
    CHECK(exec.state().truncate(1));
    eval(exec, ids, want, 1, 3);
    CHECK(exec.state().truncate(1));
    eval(exec, ids, want, 1, 12);
}

void test_snapshots(const Kind& kind) {
    const std::vector<uint32_t> ids = some_tokens(100);
    Model m;
    load(m, kind.file);
    Executor exec;
    init(exec, m, 2, 32);
    const std::vector<float> want = all_logits(exec, ids);
    std::vector<uint8_t> snapshot;
    std::vector<uint8_t> again;
    for (size_t at : {1u, 3u, 32u, 60u}) {
        exec.state().reset();
        eval(exec, ids, want, 0, at);
        exec.state().save(snapshot);
        eval(exec, ids, want, at, 80); // saving changed nothing
        const uint32_t pos = static_cast<uint32_t>(at);
        CHECK(!exec.state().restore(snapshot, pos, pos - 1)); // only the length it was made at
        CHECK(exec.state().pos() == 0);
        eval(exec, ids, want, 0, 40);
        CHECK(exec.state().restore(snapshot, pos, pos));
        CHECK(!exec.state().truncate(pos - 1) && exec.state().pos() == pos);
        eval(exec, ids, want, at, at + 10);
        CHECK(exec.state().truncate(pos + 3)); // inside the first batch after it
        eval(exec, ids, want, at + 3, 90);
        // A second session, with other settings.
        for (uint32_t batch : {1u, 64u}) {
            Executor other;
            init(other, m, 1, batch);
            if (!other.state().restore(snapshot, static_cast<uint32_t>(at), static_cast<uint32_t>(at))) {
                CHECK(batch == 1 && at > 9); // the sliding layers of this session have less room
                CHECK(other.state().pos() == 0);
                continue;
            }
            other.state().save(again);
            CHECK(again == snapshot);
            eval(other, ids, want, at, 70);
        }
    }

    // In the middle of a batch that was taken back.
    exec.state().reset();
    eval(exec, ids, want, 0, 20);
    CHECK(exec.eval(&ids[50], 16, Logits::Last));
    CHECK(exec.state().truncate(20));
    exec.state().save(snapshot);
    eval(exec, ids, want, 20, 36);
    CHECK(exec.state().truncate(25));
    exec.state().save(again);
    CHECK(exec.state().restore(snapshot, 20, 20));
    eval(exec, ids, want, 20, 40);
    CHECK(exec.state().restore(again, 25, 25));
    eval(exec, ids, want, 25, 60);
}

// A snapshot may be anything. It must be refused or used, without touching other memory.
void test_bad_snapshots(const Kind& kind) {
    const std::vector<uint32_t> ids = some_tokens(60);
    Model m;
    load(m, kind.file);
    Executor exec;
    init(exec, m, 1, 32);
    const std::vector<float> want = all_logits(exec, ids);
    exec.state().reset();
    eval(exec, ids, want, 0, 40);
    std::vector<uint8_t> good;
    exec.state().save(good);

    State& s = exec.state();
    CHECK(!s.restore(good, 39, 39) && s.pos() == 0);
    CHECK(!s.restore(good, 41, 41));
    CHECK(!s.restore(good, 40, 41));
    CHECK(!s.restore({}, 40, 40));
    for (size_t size = 0; size < good.size(); size += 1 + size / 7) {
        CHECK(!s.restore(std::vector<uint8_t>(good.begin(), good.begin() + static_cast<std::ptrdiff_t>(size)), 40, 40));
    }
    // Headers: the size of a layer and the four bytes behind it.
    size_t at = 0;
    for (size_t layer = 0; layer < m.layers.size(); ++layer) {
        uint64_t size = 0;
        std::memcpy(&size, &good[at], sizeof(size));
        for (size_t byte = 0; byte < 12; ++byte) {
            for (uint8_t value : {0x00, 0x01, 0x27, 0x28, 0x29, 0x7F, 0x80, 0xFF}) {
                std::vector<uint8_t> bad = good;
                bad[at + byte] = value;
                if (s.restore(bad, 40, 40)) CHECK(exec.eval(ids.data(), 20, Logits::Last));
            }
        }
        at += sizeof(size) + size;
    }
    CHECK(at == good.size());
    CHECK(s.restore(good, 40, 40));
    eval(exec, ids, want, 40, 60);
}

void test_no_allocation(const Kind& kind) {
    const std::vector<uint32_t> ids = some_tokens(100);
    Model m;
    load(m, kind.file);
    Executor exec;
    init(exec, m, 2, 32);
    const size_t before = g_allocations;
    CHECK(exec.eval(ids.data(), 40, Logits::Last));
    for (size_t i = 40; i < 80; ++i) CHECK(exec.eval(&ids[i], 1, Logits::Last));
    CHECK(exec.eval(&ids[80], 17, Logits::Last));
    CHECK(exec.state().truncate(85));
    CHECK(g_allocations == before);
}

using Change = std::function<void(tiny::File&)>;

void refused(tiny::File f, const char* part, const Change& change) {
    change(f);
    Model m;
    std::string err;
    if (m.load(f.write().c_str(), err) || err.find(part) == std::string::npos) {
        std::fprintf(stderr, "message \"%s\" does not mention \"%s\"\n", err.c_str(), part);
        CHECK(false);
    }
}

// Every tensor is needed, in exactly its shape.
void test_missing_tensors(const Kind& kind) {
    for (const auto& entry : kind.file.tensors) {
        const std::string& name = entry.first;
        if (name != "output.weight" && name.find("post_attention_norm") == std::string::npos) {
            refused(kind.file, name.c_str(), [&](tiny::File& f) { f.tensors.erase(name); });
        }
        for (size_t d = 0; d < entry.second.dims.size(); ++d) {
            refused(kind.file, name.c_str(), [&](tiny::File& f) {
                std::vector<uint64_t> dims = entry.second.dims;
                dims[d] += 32;
                f.random(name, dims, 1.0f);
            });
        }
    }
}

void test_bad_lfm() {
    const auto number = [](const char* key, uint32_t v) {
        return [=](tiny::File& f) { f.u32(key, v); };
    };
    refused(lfm3(), "l_cache", [](tiny::File& f) { f.meta.erase("lfm3.shortconv.l_cache"); });
    refused(lfm3(), "l_cache", number("lfm3.shortconv.l_cache", 0));
    refused(lfm3(), "l_cache", number("lfm3.shortconv.l_cache", 0xFFFFFFFFu));
    refused(lfm3(), "shortconv.conv.weight", number("lfm3.shortconv.l_cache", 6));
    refused(lfm3(), "sliding_window_pattern", [](tiny::File& f) { f.meta.erase("lfm3.attention.sliding_window_pattern"); });
    refused(lfm3(), "sliding_window", [](tiny::File& f) { f.meta.erase("lfm3.attention.sliding_window"); });
    refused(lfm3(), "post_ffw_norm", [](tiny::File& f) { f.tensors.erase("blk.1.post_attention_norm.weight"); });
    refused(lfm3(), "later tokens", [](tiny::File& f) { f.boolean("lfm3.attention.causal", false); });
    refused(lfm3(), "head_count", [](tiny::File& f) { f.i32s("lfm3.attention.head_count_kv", {0, 3, 0, 2}); });
    refused(lfm3(), "blk.0.attn_q", [](tiny::File& f) { f.i32s("lfm3.attention.head_count_kv", {2, 2, 0, 2}); });

    // A factor table made for fewer pairs than the sliding layers rotate.
    refused(tiny::transformer("gemma3", 1), "sliding window", [](tiny::File& f) {
        f.u32("gemma3.rope.dimension_count", 4);
        f.u32("gemma3.rope.dimension_count_swa", tiny::kHeadDim);
        f.random("rope_freqs.weight", {2}, 0.1f, 1.0f);
    });
}

void test_bad_qwen() {
    const auto number = [](const char* key, uint32_t v) {
        return [=](tiny::File& f) { f.u32(key, v); };
    };
    for (const char* key : {"qwen35.ssm.conv_kernel", "qwen35.ssm.state_size", "qwen35.ssm.group_count", "qwen35.ssm.time_step_rank",
                            "qwen35.ssm.inner_size"}) {
        refused(qwen35(), key, [&](tiny::File& f) { f.meta.erase(key); });
        refused(qwen35(), "ssm", number(key, 0));
        refused(qwen35(), "ssm", number(key, 0xFFFFFFFFu));
        refused(qwen35(), "ssm", number(key, 0x80000000u));
    }
    refused(qwen35(), "ssm", number("qwen35.ssm.state_size", 24));
    refused(qwen35(), "gated delta net", [](tiny::File& f) { // heads larger than the residual stream
        f.u32("qwen35.ssm.state_size", 96);
        f.u32("qwen35.ssm.inner_size", 4 * 96);
    });
    refused(qwen35(), "ssm", number("qwen35.ssm.group_count", 3));
    refused(qwen35(), "blk.0.attn_qkv", number("qwen35.ssm.group_count", 4));
    refused(qwen35(), "ssm_conv1d", number("qwen35.ssm.conv_kernel", 5));
    refused(qwen35(), "sections", [](tiny::File& f) { f.meta.erase("qwen35.rope.dimension_sections"); });
    refused(qwen35(), "blk.3.attn_q.weight has shape [64, 96], expected [64, 192]", [](tiny::File& f) {
        f.random("blk.3.attn_q.weight", {kEmbd, tiny::kHeads * tiny::kHeadDim}, 1.0f);
    });
    // Values of another size than the gates that share the rows of attn_q with the queries.
    refused(qwen35(), "value_length", [](tiny::File& f) {
        f.u32("qwen35.attention.value_length", tiny::kHeadDim / 2);
        f.random("blk.3.attn_v.weight", {kEmbd, tiny::kKvHeads * tiny::kHeadDim / 2}, 0.2f);
        f.random("blk.3.attn_output.weight", {tiny::kHeads * tiny::kHeadDim / 2, kEmbd}, 0.09f);
    });
    refused(qwen35(), "blk.3.", [](tiny::File& f) { f.i32s("qwen35.attention.recurrent_layers", {1, 1, 1, 1, 1}); });
    refused(qwen35(), "for every layer", [](tiny::File& f) { f.i32s("qwen35.attention.recurrent_layers", {1, 1, 1, 0}); });
}

// The kernels against the definition of the recurrence in double precision, and rows whose updates come late.
void test_kernels(const BackendOps& ops) {
    if (ops.delta_rows == nullptr || ops.conv_columns == nullptr || ops.supported() == 0) {
        return;
    }
    std::mt19937 rng(5);
    std::normal_distribution<float> normal;
    const auto random = [&](size_t n, float spread) {
        std::vector<float> x(n);
        for (float& v : x) v = spread * normal(rng);
        return x;
    };
    const auto near = [](const std::vector<float>& a, const std::vector<double>& b) {
        double diff = 0.0;
        double size = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            diff += (a[i] - b[i]) * (a[i] - b[i]);
            size += b[i] * b[i];
        }
        return std::sqrt(diff / size) < 1e-6;
    };
    for (size_t dim : {32u, 128u}) {
        constexpr size_t n = 50;
        const std::vector<float> k = random(n * dim, 1.0f / std::sqrt(static_cast<float>(dim)));
        const std::vector<float> q = random(n * dim, 1.0f / std::sqrt(static_cast<float>(dim)));
        const std::vector<float> v = random(n * dim, 1.0f);
        std::vector<float> a = random(n, 0.1f);
        std::vector<float> b = random(n, 0.2f);
        for (float& x : a) x = std::exp(-std::fabs(x));
        for (float& x : b) x = std::fabs(x);
        const std::vector<float> start = random(dim * dim, 0.1f);

        std::vector<double> m(start.begin(), start.end());
        std::vector<double> out(n * dim);
        for (size_t t = 0; t < n; ++t) {
            for (size_t j = 0; j < dim; ++j) {
                double* row = &m[j * dim];
                double sum = 0.0;
                for (size_t i = 0; i < dim; ++i) sum += (row[i] *= a[t]) * k[t * dim + i];
                const double d = (v[t * dim + j] - sum) * b[t];
                for (size_t i = 0; i < dim; ++i) out[t * dim + j] += (row[i] += d * k[t * dim + i]) * q[t * dim + i];
                out[t * dim + j] /= std::sqrt(static_cast<double>(dim));
            }
        }

        std::vector<float> d(n * dim);
        std::vector<float> scratch(4 * dim + n);
        std::vector<float> want_m;
        std::vector<float> want_y;
        for (size_t step : {n, size_t{1}, size_t{7}}) { // tokens per call
            std::vector<float> state = start;
            std::vector<float> y(n * dim);
            size_t old = 0;
            for (size_t t = 0; t < n + step; t += step) { // the last call only catches up
                const size_t from = std::min(t, n);
                DeltaArgs g;
                g.dim = static_cast<int>(dim);
                g.m = state.data();
                g.n_old = static_cast<int>(from - old);
                g.old_k = &k[old * dim];
                g.old_d = &d[old * dim];
                g.old_a = &a[old];
                g.n = static_cast<int>(std::min(step, n - from));
                if (g.n != 0) {
                    g.k = &k[t * dim], g.q = &q[t * dim], g.v = &v[t * dim], g.a = &a[t], g.b = &b[t];
                    g.d = &d[t * dim], g.out = &y[t * dim];
                }
                g.scratch = scratch.data();
                ops.delta_rows(&g, 32, g.dim);
                ops.delta_rows(&g, 0, 32);
                old = from;
                if (from == n) break;
            }
            if (want_m.empty()) want_m = state, want_y = y;
            CHECK(state == want_m && y == want_y);
            CHECK(near(state, m) && near(y, out));
        }
    }

    constexpr int width = 45;
    constexpr size_t stride = 50;
    const std::vector<float> in = random(20 * stride, 1.0f);
    const std::vector<float> taps = random(7 * stride, 1.0f);
    std::vector<float> got(14 * width);
    std::vector<double> want(14 * width);
    for (size_t t = 0; t < 14; ++t) {
        for (size_t i = 0; i < width; ++i) {
            for (size_t j = 0; j < 7; ++j) want[t * width + i] += static_cast<double>(taps[j * stride + i]) * in[(t + j) * stride + i];
        }
    }
    ops.conv_columns(in.data(), taps.data(), stride, 7, 14, width, got.data(), width);
    CHECK(near(got, want));
}

} // namespace

int main() {
    test_kernels(*scalar_backend());
    if (avx2_backend() != nullptr) {
        test_kernels(*avx2_backend());
    }
    for (const Kind& kind : kinds()) {
        std::printf("%s\n", kind.name);
        test_same_bits(kind);
        test_drafts(kind);
        test_limits(kind);
        test_snapshots(kind);
        test_bad_snapshots(kind);
        test_no_allocation(kind);
        test_missing_tensors(kind);
    }
    test_bad_lfm();
    test_bad_qwen();
    std::puts("test_recurrent: PASS");
    return 0;
}
