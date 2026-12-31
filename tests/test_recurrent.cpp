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
    return {{"lfm3", lfm3(), true}, {"lfm3 q8", quantized(lfm3()), true}};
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
        // The state can be taken back a little even inside a snapshot, but not far.
        for (size_t back : {0u, 1u, 5u, 8u}) {
            if (back > at) continue;
            CHECK(exec.state().restore(snapshot, static_cast<uint32_t>(at), static_cast<uint32_t>(at - back)));
            eval(exec, ids, want, at - back, at + 10);
            CHECK(exec.state().restore(snapshot, static_cast<uint32_t>(at), static_cast<uint32_t>(at)));
            CHECK(exec.state().truncate(static_cast<uint32_t>(at - back)));
            eval(exec, ids, want, at - back, 90);
        }
        if (at > 9) CHECK(!exec.state().restore(snapshot, static_cast<uint32_t>(at), static_cast<uint32_t>(at - 9)));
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

    // Token by token only the last one can be taken back again.
    exec.state().reset();
    for (size_t i = 0; i < 20; ++i) eval(exec, ids, want, i, i + 1);
    exec.state().save(snapshot);
    CHECK(exec.state().restore(snapshot, 20, 19));
    eval(exec, ids, want, 19, 40);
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

} // namespace

int main() {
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
    std::puts("test_recurrent: PASS");
    return 0;
}
