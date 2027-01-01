// Latent attention, on generated models.
#include "tiny_model.h"

#include "model/model.h"
#include "runtime/executor.h"

#include <cmath>
#include <cstdio>
#include <functional>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

using namespace eng;
using tiny::kEmbd;
using tiny::kHeads;

namespace {

constexpr uint32_t kLayers = 2;
constexpr uint32_t kFixed = 32; // values of a query without a position
constexpr uint32_t kRot = 16;
constexpr uint32_t kRank = 64;
constexpr uint32_t kValue = 32;
constexpr uint32_t kNarrow = 32;

std::string blk(uint32_t i, const char* name) { return "blk." + std::to_string(i) + "." + name; }

// One tensor holds, for each head, the rows that make its keys and then those that make its values.
tiny::File unsplit() {
    tiny::File f = tiny::transformer("deepseek2", kLayers);
    f.u32("deepseek2.attention.key_length", kFixed + kRot);
    f.u32("deepseek2.attention.value_length", kValue);
    f.u32("deepseek2.rope.dimension_count", kRot);
    f.u32("deepseek2.attention.kv_lora_rank", kRank);
    f.u32("deepseek2.attention.q_lora_rank", kNarrow);
    for (uint32_t i = 0; i < kLayers; ++i) {
        for (const char* name : {"attn_q.weight", "attn_k.weight", "attn_v.weight"}) f.tensors.erase(blk(i, name));
        f.random(blk(i, "attn_q_a.weight"), {kEmbd, kNarrow}, 0.2f);
        f.random(blk(i, "attn_q_a_norm.weight"), {kNarrow}, 0.2f, 1.0f);
        f.random(blk(i, "attn_q_b.weight"), {kNarrow, kHeads * (kFixed + kRot)}, 0.2f);
        f.random(blk(i, "attn_kv_a_mqa.weight"), {kEmbd, kRank + kRot}, 0.2f);
        f.random(blk(i, "attn_kv_a_norm.weight"), {kRank}, 0.2f, 1.0f);
        f.random(blk(i, "attn_kv_b.weight"), {kRank, kHeads * (kFixed + kValue)}, 0.2f);
        f.random(blk(i, "attn_output.weight"), {kHeads * kValue, kEmbd}, 0.1f);
    }
    return f;
}

// The same model with a tensor for the keys, transposed, and one for the values.
tiny::File split() {
    tiny::File f = unsplit();
    f.u32("deepseek2.attention.key_length", kRank + kRot);
    f.u32("deepseek2.attention.value_length", kRank);
    f.u32("deepseek2.attention.key_length_mla", kFixed + kRot);
    f.u32("deepseek2.attention.value_length_mla", kValue);
    f.u32("deepseek2.attention.head_count_kv", 1);
    for (uint32_t i = 0; i < kLayers; ++i) {
        std::vector<float> both(kRank * kHeads * (kFixed + kValue));
        std::memcpy(both.data(), f.tensors.at(blk(i, "attn_kv_b.weight")).data.data(), both.size() * sizeof(float));
        f.tensors.erase(blk(i, "attn_kv_b.weight"));
        f.random(blk(i, "attn_k_b.weight"), {kFixed, kRank, kHeads}, 1.0f);
        f.random(blk(i, "attn_v_b.weight"), {kRank, kValue, kHeads}, 1.0f);
        const auto set = [&](const char* name, size_t at, float v) {
            std::memcpy(f.tensors[blk(i, name)].data.data() + at * sizeof(float), &v, sizeof(v));
        };
        for (size_t h = 0; h < kHeads; ++h) {
            const float* m = both.data() + h * (kFixed + kValue) * kRank;
            for (size_t c = 0; c < kRank; ++c) {
                for (size_t r = 0; r < kFixed; ++r) set("attn_k_b.weight", (h * kRank + c) * kFixed + r, m[r * kRank + c]);
                for (size_t r = 0; r < kValue; ++r) set("attn_v_b.weight", (h * kValue + r) * kRank + c, m[(kFixed + r) * kRank + c]);
            }
        }
    }
    return f;
}

tiny::File quantized(tiny::File f) {
    for (uint32_t i = 0; i < kLayers; ++i) {
        for (const char* name : {"attn_q_a", "attn_q_b", "attn_kv_a_mqa", "attn_kv_b", "attn_k_b", "attn_v_b", "attn_output"}) {
            const std::string tensor = blk(i, name) + ".weight";
            if (f.tensors.count(tensor) != 0) f.quantize(tensor);
        }
    }
    return f;
}

std::vector<uint32_t> some_tokens(size_t n) {
    std::vector<uint32_t> ids;
    for (size_t i = 0; i < n; ++i) ids.push_back(static_cast<uint32_t>(i * i * 7 + i * 3) % tiny::kVocab);
    return ids;
}

std::vector<float> all_logits(Executor& exec, const std::vector<uint32_t>& ids) {
    exec.state().reset();
    CHECK(exec.eval(ids.data(), ids.size(), Logits::All));
    return std::vector<float>(exec.logits(0), exec.logits(0) + ids.size() * exec.n_vocab());
}

std::vector<float> run(const tiny::File& f, ExecParams p) {
    Model m;
    std::string err;
    const bool ok = m.load(f.write().c_str(), err);
    if (!ok) std::fprintf(stderr, "%s\n", err.c_str());
    CHECK(ok);
    Executor exec;
    p.min_work = 1;
    CHECK(exec.init(m, p, err));
    const std::vector<uint32_t> ids = some_tokens(40);
    const std::vector<float> out = all_logits(exec, ids);
    CHECK(std::isfinite(out.back()));

    // Going back, and starting from a snapshot, must not change anything.
    const auto check_tail = [&](size_t from) {
        CHECK(exec.eval(ids.data() + from, ids.size() - from, Logits::All));
        const size_t n = (ids.size() - from) * tiny::kVocab;
        CHECK(std::equal(exec.logits(0), exec.logits(0) + n, out.end() - static_cast<std::ptrdiff_t>(n)));
    };
    CHECK(exec.state().truncate(17));
    check_tail(17);
    std::vector<uint8_t> snapshot;
    exec.state().save(snapshot);
    exec.state().reset();
    CHECK(exec.eval(ids.data() + 5, 9, Logits::None));
    CHECK(exec.state().restore(snapshot, 40, 38));
    check_tail(38);
    return out;
}

void test_same_bits() {
    for (const tiny::File& f : {unsplit(), split(), quantized(unsplit()), quantized(split())}) {
        for (KvType kv : {KvType::F16, KvType::Q8, KvType::F32}) {
            std::vector<float> want;
            for (uint32_t threads : {1u, 3u}) {
                for (uint32_t batch : {32u, 7u, 1u}) {
                    ExecParams p;
                    p.n_threads = threads;
                    p.n_batch = batch;
                    p.kv = kv;
                    const std::vector<float> got = run(f, p);
                    if (want.empty()) want = got;
                    CHECK(got == want);
                }
            }
        }
    }
}

void test_layouts_agree() {
    ExecParams p;
    p.float_input = true;
    p.kv = KvType::F32;
    const std::vector<float> a = run(unsplit(), p);
    const std::vector<float> b = run(split(), p);
    for (size_t i = 0; i < a.size(); ++i) CHECK(std::fabs(a[i] - b[i]) < 1e-5f);
}

// Ollama's converter swaps the real sizes of a head with those of the stored vector.
void test_glm_of_ollama() {
    for (tiny::File f : {split(), unsplit()}) {
        f.u32("deepseek2.expert_gating_func", 2);
        const std::vector<float> want = run(f, {});
        f.rename("deepseek2", "glm4moelite");
        f.u32("glm4moelite.attention.key_length", kFixed + kRot);
        f.u32("glm4moelite.attention.value_length", kValue);
        f.u32("glm4moelite.attention.key_length_mla", kRank + kRot);
        f.u32("glm4moelite.attention.value_length_mla", kRank);
        f.u32("glm4moelite.attention.head_count_kv", kHeads);
        CHECK(run(f, {}) == want);
    }
}

void test_bad_files() {
    const auto refused = [](const tiny::File& good, const char* part, const std::function<void(tiny::File&)>& change) {
        tiny::File f = good;
        change(f);
        Model m;
        std::string err;
        if (m.load(f.write().c_str(), err) || err.find(part) == std::string::npos) {
            std::fprintf(stderr, "message \"%s\" does not mention \"%s\"\n", err.c_str(), part);
            CHECK(false);
        }
    };
    const auto number = [](const char* key, uint32_t v) {
        return [=](tiny::File& f) { f.u32(key, v); };
    };
    for (const tiny::File& good : {unsplit(), split()}) {
        for (const auto& [name, t] : good.tensors) {
            const std::string tensor = name;
            if (name != "output.weight") refused(good, "tensor", [&](tiny::File& f) { f.tensors.erase(tensor); });
            for (size_t d = 0; d < t.dims.size(); ++d) {
                std::vector<uint64_t> dims = t.dims;
                dims[d] += 32;
                refused(good, "", [&](tiny::File& f) { f.random(tensor, dims, 1.0f); });
            }
        }
        refused(good, "kv_lora_rank", [](tiny::File& f) { f.meta.erase("deepseek2.attention.kv_lora_rank"); });
        refused(good, "latent attention", number("deepseek2.attention.kv_lora_rank", 0));
        refused(good, "latent attention", number("deepseek2.attention.kv_lora_rank", 0xFFFFFFFFu));
        refused(good, "attn_kv_a_mqa", number("deepseek2.attention.kv_lora_rank", kRank + 32));
        refused(good, "attn_q_a", number("deepseek2.attention.q_lora_rank", 0));
        refused(good, "q_lora_rank", number("deepseek2.attention.q_lora_rank", 0xFFFFFFFFu));
        refused(good, "attn_kv_a_mqa", number("deepseek2.rope.dimension_count", kRot + 2));
        refused(good, "temperature_length", [](tiny::File& f) { f.f32("deepseek2.attention.temperature_scale", 0.1f); });
    }
    refused(split(), "latent attention", number("deepseek2.attention.key_length_mla", kRot));
    refused(split(), "latent attention", number("deepseek2.attention.value_length_mla", 0));
    refused(split(), "attn_q_b", number("deepseek2.attention.key_length_mla", 0xFFFFu));
    // As many values as expected, but cut the wrong way.
    refused(split(), "per head", [](tiny::File& f) { f.random("blk.0.attn_k_b.weight", {kFixed, kHeads, kRank}, 1.0f); });
    refused(split(), "per head", [](tiny::File& f) { f.random("blk.0.attn_v_b.weight", {kRank, kHeads, kValue}, 1.0f); });
}

} // namespace

int main() {
    test_same_bits();
    test_layouts_agree();
    test_glm_of_ollama();
    test_bad_files();
    std::puts("test_latent_attention: PASS");
    return 0;
}
