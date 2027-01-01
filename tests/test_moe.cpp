// Mixture-of-experts layers, and the parts of Gemma 4 that no other model has: keys and values shared between
// layers, inputs per layer, experts next to an ordinary MLP.
#include "tiny_model.h"

#include "model/model.h"
#include "runtime/executor.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <new>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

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
using tiny::kEmbd;

namespace {

constexpr uint32_t kExperts = 6;
constexpr uint32_t kUsed = 2;
constexpr uint32_t kExpertFf = 32;

std::string blk(uint32_t i, const char* name) { return "blk." + std::to_string(i) + "." + name; }

void add_experts(tiny::File& f, const std::string& arch, uint32_t layer) {
    f.u32(arch + ".expert_count", kExperts);
    f.u32(arch + ".expert_used_count", kUsed);
    f.random(blk(layer, "ffn_gate_inp.weight"), {kEmbd, kExperts}, 0.3f);
    f.random(blk(layer, "ffn_gate_exps.weight"), {kEmbd, kExpertFf, kExperts}, 0.2f);
    f.random(blk(layer, "ffn_up_exps.weight"), {kEmbd, kExpertFf, kExperts}, 0.2f);
    f.random(blk(layer, "ffn_down_exps.weight"), {kExpertFf, kEmbd, kExperts}, 0.2f);
}

void drop_mlp(tiny::File& f, uint32_t layer) {
    for (const char* name : {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) f.tensors.erase(blk(layer, name));
}

// Layer 0 is dense, the others have experts.
tiny::File moe_model(const std::string& arch = "llama", uint32_t layers = 3) {
    tiny::File f = tiny::transformer(arch, layers);
    for (uint32_t i = 1; i < layers; ++i) {
        drop_mlp(f, i);
        add_experts(f, arch, i);
    }
    return f;
}

void add_shared_expert(tiny::File& f, uint32_t layer) {
    f.random(blk(layer, "ffn_gate_shexp.weight"), {kEmbd, 64}, 0.15f);
    f.random(blk(layer, "ffn_up_shexp.weight"), {kEmbd, 64}, 0.15f);
    f.random(blk(layer, "ffn_down_shexp.weight"), {64, kEmbd}, 0.15f);
}

tiny::File gated_shared_expert() {
    tiny::File f = moe_model("qwen2moe");
    for (uint32_t i = 1; i < 3; ++i) {
        add_shared_expert(f, i);
        f.random(blk(i, "ffn_gate_inp_shexp.weight"), {kEmbd}, 0.3f);
    }
    return f;
}

void quantize_all(tiny::File& f) {
    std::vector<std::string> names;
    for (const auto& [name, t] : f.tensors) {
        if (t.dims.size() >= 2 && t.dims[0] % 32 == 0) names.push_back(name);
    }
    for (const std::string& name : names) f.quantize(name);
}

// Expert biases, attention sinks, RoPE and window on every other layer.
tiny::File biased_experts() {
    tiny::File f = moe_model("gpt-oss");
    f.u32("gpt-oss.attention.sliding_window", 5);
    for (uint32_t i = 0; i < 3; ++i) {
        f.tensors[blk(i, "post_attention_norm.weight")] = f.tensors[blk(i, "ffn_norm.weight")];
        f.tensors.erase(blk(i, "ffn_norm.weight"));
        f.random(blk(i, "attn_sinks.weight"), {tiny::kHeads}, 1.0f);
    }
    for (uint32_t i = 1; i < 3; ++i) {
        f.random(blk(i, "ffn_gate_inp.bias"), {kExperts}, 0.2f);
        f.random(blk(i, "ffn_gate_exps.bias"), {kExpertFf, kExperts}, 0.2f);
        f.random(blk(i, "ffn_up_exps.bias"), {kExpertFf, kExperts}, 0.2f);
        f.random(blk(i, "ffn_down_exps.bias"), {kEmbd, kExperts}, 0.2f);
    }
    return f;
}

// Four layers, sliding and full in turn; the last two read the keys and values of the first two.
tiny::File gemma4() {
    constexpr uint32_t kLayers = 4;
    constexpr uint32_t kPart = 32;
    tiny::File f = tiny::transformer("gemma4", kLayers);
    f.i32s("gemma4.attention.sliding_window_pattern", {1, 0, 1, 0});
    f.u32("gemma4.attention.sliding_window", 5);
    f.u32("gemma4.attention.shared_kv_layers", 2);
    f.u32("gemma4.embedding_length_per_layer_input", kPart);
    f.random("per_layer_token_embd.weight", {kPart * kLayers, tiny::kVocab}, 0.2f);
    f.random("per_layer_model_proj.weight", {kEmbd, kPart * kLayers}, 1.0f);
    f.random("per_layer_proj_norm.weight", {kPart}, 0.2f, 1.0f);
    f.random("rope_freqs.weight", {tiny::kHeadDim / 2}, 0.1f, 2.0f);
    for (uint32_t i = 0; i < kLayers; ++i) {
        for (const char* name : {"post_attention_norm.weight", "post_ffw_norm.weight", "post_norm.weight"}) {
            f.random(blk(i, name), {kEmbd}, 0.2f, 1.0f);
        }
        f.random(blk(i, "attn_q_norm.weight"), {tiny::kHeadDim}, 0.02f, 0.2f);
        f.random(blk(i, "inp_gate.weight"), {kEmbd, kPart}, 0.2f);
        f.random(blk(i, "proj.weight"), {kPart, kEmbd}, 0.2f);
        f.random(blk(i, "layer_output_scale.weight"), {1}, 0.1f, 0.8f);
        if (i < 2) {
            f.random(blk(i, "attn_k_norm.weight"), {tiny::kHeadDim}, 0.2f, 1.0f);
        } else {
            f.tensors.erase(blk(i, "attn_k.weight"));
            f.tensors.erase(blk(i, "attn_v.weight"));
        }
    }
    add_experts(f, "gemma4", 1);
    f.random(blk(1, "ffn_gate_inp.scale"), {kEmbd}, 1.0f, 6.0f);
    f.random(blk(1, "ffn_down_exps.scale"), {kExperts}, 0.2f, 1.0f);
    for (const char* name : {"pre_ffw_norm_2.weight", "post_ffw_norm_1.weight", "post_ffw_norm_2.weight"}) {
        f.random(blk(1, name), {kEmbd}, 0.2f, 1.0f);
    }
    return f;
}

// Weighed inputs, a shared expert and chunks of 5 tokens in all layers but the last.
tiny::File llama4() {
    constexpr uint32_t kLayers = 4;
    tiny::File f = moe_model("llama4", kLayers);
    f.u32("llama4.attention.sliding_window", 5);
    for (uint32_t i = 1; i < kLayers; ++i) add_shared_expert(f, i);
    return f;
}

// Values of another size than keys, and window, sinks and experts besides.
tiny::File wide_values() {
    constexpr uint32_t kValue = 40;
    tiny::File f = moe_model("mimo2");
    f.u32("mimo2.attention.value_length", kValue);
    f.f32("mimo2.attention.value_scale", 0.6f);
    f.u32("mimo2.attention.sliding_window", 5);
    f.i32s("mimo2.attention.sliding_window_pattern", {1, 0, 1});
    for (uint32_t i = 0; i < 3; ++i) {
        f.random(blk(i, "attn_v.weight"), {kEmbd, tiny::kKvHeads * kValue}, 0.12f);
        f.random(blk(i, "attn_output.weight"), {tiny::kHeads * kValue, kEmbd}, 0.1f);
        f.random(blk(i, "attn_sinks.weight"), {tiny::kHeads}, 1.0f);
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

void load(Model& m, const tiny::File& f) {
    std::string err;
    const bool ok = m.load(f.write().c_str(), err);
    if (!ok) std::fprintf(stderr, "%s\n", err.c_str());
    CHECK(ok);
}

void init(Executor& exec, const Model& m, ExecParams p = {}) {
    std::string err;
    p.min_work = 1;
    CHECK(exec.init(m, p, err));
}

// Logits without any rounding to int8, for comparing models.
std::vector<float> float_logits(const tiny::File& f) {
    Model m;
    load(m, f);
    Executor exec;
    ExecParams p;
    p.float_input = true;
    p.kv = KvType::F32;
    init(exec, m, p);
    return all_logits(exec, some_tokens(30));
}

float largest_difference(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK(a.size() == b.size());
    float d = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
    return std::isfinite(d) ? d : INFINITY;
}

// The length of a - b in units of that of b.
double relative_error(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK(a.size() == b.size());
    double difference = 0.0;
    double length = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        difference += std::pow(double{a[i]} - b[i], 2);
        length += std::pow(double{b[i]}, 2);
    }
    return std::sqrt(difference / length);
}

void test_same_bits() {
    const std::vector<uint32_t> ids = some_tokens(50);
    tiny::File q8 = gated_shared_expert();
    quantize_all(q8);
    tiny::File q8_gemma = gemma4();
    quantize_all(q8_gemma);
    tiny::File q8_llama4 = llama4();
    quantize_all(q8_llama4);
    // One of the two matrices that read the input of an expert takes it as int8, the other as floats.
    tiny::File mixed = gated_shared_expert();
    tiny::File mixed_llama4 = llama4();
    for (uint32_t i = 1; i < 3; ++i) {
        mixed.quantize(blk(i, i == 1 ? "ffn_up_exps.weight" : "ffn_gate_exps.weight"));
        mixed.quantize(blk(i, "ffn_up_shexp.weight"));
        mixed_llama4.quantize(blk(i, "ffn_up_exps.weight"));
    }
    for (const tiny::File& f : {moe_model(), gated_shared_expert(), biased_experts(), gemma4(), llama4(), wide_values(), q8, q8_gemma, q8_llama4, mixed, mixed_llama4}) {
        Model m;
        load(m, f);
        for (KvType kv : {KvType::F16, KvType::Q8}) {
            std::vector<float> want;
            for (uint32_t threads : {1u, 3u}) {
                for (uint32_t batch : {32u, 7u, 1u}) {
                    Executor exec;
                    ExecParams p;
                    p.n_threads = threads;
                    p.n_batch = batch;
                    p.kv = kv;
                    init(exec, m, p);
                    const std::vector<float> got = all_logits(exec, ids);
                    if (want.empty()) want = got;
                    CHECK(std::isfinite(got.back()));
                    CHECK(got == want);
                }
            }
        }
    }
}

// Replaces a matrix by random blocks of another type, with values of the same size.
void retype(tiny::Tensor& t, TensorType type, std::mt19937& rng) {
    uint64_t rows = 1;
    for (size_t d = 1; d < t.dims.size(); ++d) rows *= t.dims[d];
    t.type = static_cast<uint32_t>(type);
    t.data.resize(tensor_total_bytes(type, t.dims[0], rows));
    for (uint8_t& b : t.data) b = static_cast<uint8_t>(rng());
    const uint16_t scale = f32_to_f16(type == TensorType::IQ4_NL ? 0.003f : 0.02f);
    const uint16_t min = f32_to_f16(-0.3f);
    for (size_t i = 0; i < t.data.size(); i += type_info(t.type)->bytes) {
        switch (type) {
        case TensorType::MXFP4: t.data[i] = static_cast<uint8_t>(121 + rng() % 3); break;
        case TensorType::BF16: t.data[i + 1] = static_cast<uint8_t>(0x3E | (rng() & 0x80)); break; // 0.125 to 0.5
        case TensorType::Q5_1: std::memcpy(&t.data[i + 2], &min, 2); [[fallthrough]];
        default: std::memcpy(&t.data[i], &scale, 2);
        }
    }
}

// The weights of gpt-oss as its published files have them, and other types whose blocks fit into these small matrices.
// The products must not depend on whether the experts were repacked, and the weights must be those of dequantize_row.
void test_weight_types() {
    const std::vector<uint32_t> ids = some_tokens(40);
    std::mt19937 rng(5);
    for (const auto& [experts, others] : {std::pair(TensorType::MXFP4, TensorType::BF16), std::pair(TensorType::MXFP4, TensorType::Q8_0),
                                          std::pair(TensorType::Q5_1, TensorType::IQ4_NL), std::pair(TensorType::BF16, TensorType::Q5_1)}) {
        tiny::File f = biased_experts();
        tiny::File plain = f;
        for (auto& [name, t] : f.tensors) {
            if (t.dims.size() < 2 || t.dims[0] % 32 != 0 || name.find(".weight") == name.npos) continue;
            retype(t, name.find("_exps.") != name.npos ? experts : others, rng);
            tiny::Tensor& p = plain.tensors[name];
            dequantize_row(static_cast<TensorType>(t.type), t.data.data(), p.data.size() / sizeof(float), reinterpret_cast<float*>(p.data.data()));
        }
        const std::vector<float> exact = float_logits(plain);
        CHECK(relative_error(float_logits(f), exact) < 1e-4); // sums are rounded differently if a backend has a kernel for only one of them
        std::vector<float> want;
        for (uint64_t limit : {UINT64_MAX, uint64_t{0}}) {
            Model m;
            m.max_packed = limit;
            load(m, f);
            CHECK(m.output.packed == nullptr || limit != 0);
            for (uint32_t batch : {32u, 7u, 1u}) {
                Executor exec;
                ExecParams p;
                p.n_threads = 2;
                p.n_batch = batch;
                init(exec, m, p);
                const std::vector<float> got = all_logits(exec, ids);
                if (want.empty()) want = got;
                CHECK(std::isfinite(got.back()) && got == want);
            }
        }
        want.resize(exact.size()); // the first 30 of 40 tokens
        CHECK(relative_error(want, exact) < 0.5); // rounded activations can also change the choice of an expert
    }
}

// Layers that share a state must not disturb it when the sequence is cut or restored.
void test_rollback() {
    const std::vector<uint32_t> ids = some_tokens(40);
    for (const tiny::File& f : {gemma4(), biased_experts(), llama4(), wide_values()}) {
        Model m;
        load(m, f);
        Executor exec;
        ExecParams p;
        p.n_threads = 2;
        p.n_batch = 4;
        init(exec, m, p);
        const std::vector<float> want = all_logits(exec, ids);
        const auto check_tail = [&](size_t from) {
            CHECK(exec.eval(ids.data() + from, ids.size() - from, Logits::All));
            const size_t n = (ids.size() - from) * tiny::kVocab;
            CHECK(std::equal(exec.logits(0), exec.logits(0) + n, want.end() - static_cast<std::ptrdiff_t>(n)));
        };
        CHECK(exec.state().truncate(37));
        check_tail(37);
        std::vector<uint8_t> snapshot;
        exec.state().save(snapshot);
        CHECK(exec.eval(ids.data(), 9, Logits::None));
        CHECK(exec.state().restore(snapshot, 40, 38));
        check_tail(38);
    }
}

void test_no_allocation() {
    const std::vector<uint32_t> ids = some_tokens(60);
    for (const tiny::File& f : {gated_shared_expert(), gemma4()}) {
        Model m;
        load(m, f);
        Executor exec;
        ExecParams p;
        p.n_threads = 2;
        init(exec, m, p);
        const size_t before = g_allocations;
        CHECK(exec.eval(ids.data(), 40, Logits::Last));
        for (size_t i = 40; i < 60; ++i) CHECK(exec.eval(&ids[i], 1, Logits::Last));
        CHECK(g_allocations == before);
    }
}

std::vector<float> values(const tiny::Tensor& t) {
    std::vector<float> v(t.data.size() / sizeof(float));
    std::memcpy(v.data(), t.data.data(), t.data.size());
    return v;
}

void set(tiny::Tensor& t, const std::vector<float>& v) {
    CHECK(t.data.size() == v.size() * sizeof(float));
    std::memcpy(t.data.data(), v.data(), t.data.size());
}

// If all experts are the same, their weighted mean is an ordinary MLP.
void test_equal_experts() {
    tiny::File f = moe_model("llama", 2);
    tiny::File dense = f;
    for (const char* part : {"gate", "up", "down"}) {
        const std::string name = std::string("blk.1.ffn_") + part;
        tiny::Tensor& t = f.tensors[name + "_exps.weight"];
        tiny::Tensor one = t;
        one.dims.pop_back();
        one.data.resize(t.data.size() / kExperts);
        for (size_t e = 0; e < kExperts; ++e) {
            std::copy(one.data.begin(), one.data.end(), t.data.begin() + static_cast<std::ptrdiff_t>(e * one.data.size()));
        }
        dense.tensors.erase(name + "_exps.weight");
        dense.tensors[name + ".weight"] = one;
    }
    dense.tensors.erase("blk.1.ffn_gate_inp.weight");
    dense.i32s("llama.feed_forward_length", {static_cast<int32_t>(tiny::kFf), static_cast<int32_t>(kExpertFf)});
    CHECK(largest_difference(float_logits(f), float_logits(dense)) < 1e-5f);
}

// Experts are numbered consistently, and those that nobody picks are never read.
void test_choice() {
    const tiny::File f = moe_model("llama", 2);
    const std::vector<float> want = float_logits(f);
    tiny::File reversed = f;
    for (const char* name : {"blk.1.ffn_gate_inp.weight", "blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight"}) {
        const std::vector<uint8_t> from = f.tensors.at(name).data;
        const size_t size = from.size() / kExperts;
        for (size_t e = 0; e < kExperts; ++e) {
            std::memcpy(reversed.tensors[name].data.data() + (kExperts - 1 - e) * size, from.data() + e * size, size);
        }
    }
    CHECK(largest_difference(float_logits(reversed), want) < 1e-5f);

    // Experts 1 and 4 always win. Swapping their biases does not change the weights, so nor the output.
    tiny::File two = f;
    two.random("blk.1.exp_probs_b.bias", {kExperts}, 1.0f);
    set(two.tensors["blk.1.exp_probs_b.bias"], {0.0f, 9.0f, 0.0f, 0.0f, 5.0f, 0.0f});
    const std::vector<float> chosen = float_logits(two);
    CHECK(largest_difference(chosen, want) > 1e-3f);
    set(two.tensors["blk.1.exp_probs_b.bias"], {0.0f, 5.0f, 0.0f, 0.0f, 9.0f, 0.0f});
    CHECK(largest_difference(float_logits(two), chosen) < 1e-5f);
    for (const char* name : {"blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight"}) {
        std::vector<float> v = values(two.tensors[name]);
        const size_t size = v.size() / kExperts;
        for (size_t i = 0; i < v.size(); ++i) {
            if (i / size != 1 && i / size != 4) v[i] = std::numeric_limits<float>::quiet_NaN();
        }
        set(two.tensors[name], v);
    }
    CHECK(largest_difference(float_logits(two), chosen) < 1e-5f);

    // In groups of two the pair 2 and 3 wins, although 1 and 5 are better on their own.
    tiny::File grouped = f;
    grouped.random("blk.1.exp_probs_b.bias", {kExperts}, 1.0f);
    set(grouped.tensors["blk.1.exp_probs_b.bias"], {0.0f, 0.0f, 9.0f, 9.0f, 0.0f, 0.0f});
    const std::vector<float> pair = float_logits(grouped);
    set(grouped.tensors["blk.1.exp_probs_b.bias"], {0.0f, 20.0f, 15.0f, 15.0f, 0.0f, 25.0f});
    CHECK(largest_difference(float_logits(grouped), pair) > 1e-3f);
    grouped.u32("llama.expert_group_count", 3);
    grouped.u32("llama.expert_group_used_count", 1);
    CHECK(largest_difference(float_logits(grouped), pair) < 1e-5f);

    // Nonsense from the router still picks experts that exist.
    for (tiny::File bad : {f, grouped}) {
        set(bad.tensors["blk.1.ffn_gate_inp.weight"], std::vector<float>(kEmbd * kExperts, std::numeric_limits<float>::quiet_NaN()));
        Model m;
        load(m, bad);
        Executor exec;
        init(exec, m);
        all_logits(exec, some_tokens(20));
    }
}

// A layer that reads the keys and values of another one gives what the same matrices of its own would give,
// as long as both layers see the same input: here the first one adds nothing.
void test_shared_kv() {
    tiny::File own = gemma4();
    own.u32("gemma4.attention.shared_kv_layers", 0);
    own.u32("gemma4.embedding_length_per_layer_input", 0);
    for (const char* name : {"per_layer_token_embd.weight", "per_layer_model_proj.weight", "per_layer_proj_norm.weight"}) own.tensors.erase(name);
    for (uint32_t i = 0; i < 4; ++i) {
        for (const char* name : {"inp_gate.weight", "proj.weight", "post_norm.weight", "layer_output_scale.weight"}) own.tensors.erase(blk(i, name));
        if (i < 2) {
            set(own.tensors[blk(i, "post_attention_norm.weight")], std::vector<float>(kEmbd, 0.0f));
            set(own.tensors[blk(i, "post_ffw_norm.weight")], std::vector<float>(kEmbd, 0.0f));
        }
        own.tensors[blk(i, "attn_norm.weight")] = own.tensors[blk(0, "attn_norm.weight")];
    }
    set(own.tensors[blk(2, "post_attention_norm.weight")], std::vector<float>(kEmbd, 0.0f));
    set(own.tensors[blk(2, "post_ffw_norm.weight")], std::vector<float>(kEmbd, 0.0f));
    for (const char* name : {"attn_k.weight", "attn_v.weight", "attn_k_norm.weight"}) {
        own.tensors[blk(2, name)] = own.tensors[blk(0, name)];
        own.tensors[blk(3, name)] = own.tensors[blk(1, name)];
    }
    tiny::File shared = own;
    shared.u32("gemma4.attention.shared_kv_layers", 2); // the tensors that are now too many are ignored
    CHECK(largest_difference(float_logits(shared), float_logits(own)) == 0.0f);
    // A model may do without V.
    tiny::File no_v = own;
    for (uint32_t i = 0; i < 4; ++i) {
        own.tensors[blk(i, "attn_v.weight")] = own.tensors[blk(i, "attn_k.weight")];
        no_v.tensors.erase(blk(i, "attn_v.weight"));
    }
    CHECK(largest_difference(float_logits(no_v), float_logits(own)) == 0.0f);
}

// In a layer with chunks a token sees nothing of the chunks before its own.
void test_chunks() {
    tiny::File f = llama4();
    f.u32("llama4.attention.sliding_window_pattern", 0); // all layers
    Model m;
    load(m, f);
    Executor exec;
    init(exec, m);
    std::vector<uint32_t> ids = some_tokens(20);
    const std::vector<float> want = all_logits(exec, ids);
    ids[6] += 1; // the second token of the second chunk
    const std::vector<float> got = all_logits(exec, ids);
    for (size_t t = 0; t < ids.size(); ++t) {
        const auto row = [&](const std::vector<float>& v) { return v.begin() + static_cast<std::ptrdiff_t>(t * tiny::kVocab); };
        CHECK(std::equal(row(want), row(want) + tiny::kVocab, row(got)) == (t < 6 || t >= 10));
    }
}

std::vector<float> logits_of(const tiny::File& f) {
    Model m;
    load(m, f);
    Executor exec;
    init(exec, m, {});
    return all_logits(exec, some_tokens(40));
}

// gpt-oss as Ollama has it: other names for the output of attention, the second norm and the sinks. That the scaling is
// YaRN and the tokenizer that of GPT-4o goes without saying.
void test_gpt_oss_of_ollama() {
    tiny::File f = biased_experts();
    f.str("tokenizer.ggml.pre", "gpt-4o");
    std::vector<std::string> tokens;
    for (uint32_t i = 0; i < tiny::kVocab; ++i) tokens.push_back(i == 93 ? "th" : i > 93 ? "<|" + std::to_string(i) + "|>" : std::string(1, static_cast<char>('!' + i)));
    f.strings("tokenizer.ggml.tokens", tokens);
    f.str("gpt-oss.rope.scaling.type", "yarn");
    f.f32("gpt-oss.rope.scaling.factor", 32.0f);
    f.u32("gpt-oss.rope.scaling.original_context_length", 16);
    f.random("blk.0.attn_output.bias", {kEmbd}, 0.1f);
    tiny::File other = f;
    other.rename("gpt-oss", "gptoss");
    other.meta.erase("gptoss.rope.scaling.type");
    other.str("tokenizer.ggml.pre", "default");
    for (uint32_t i = 0; i < 3; ++i) {
        other.rename_tensor(blk(i, "attn_output.weight"), blk(i, "attn_out.weight"));
        other.rename_tensor(blk(i, "post_attention_norm.weight"), blk(i, "ffn_norm.weight"));
        other.rename_tensor(blk(i, "attn_sinks.weight"), blk(i, "attn_sinks"));
    }
    other.rename_tensor("blk.0.attn_output.bias", "blk.0.attn_out.bias");
    CHECK(logits_of(other) == logits_of(f));
    Model m[2];
    load(m[0], f);
    load(m[1], other);
    for (const char* text : {"a1234", "it's  a\n\nb", "x'th"}) CHECK(m[0].tokenizer.encode(text) == m[1].tokenizer.encode(text));
    CHECK(m[1].tokenizer.encode("x'th").size() == 4); // the rule default leaves the th whole
}

// Gemma 4 as Ollama had it at first: it said the tokenizer is SentencePiece, and the scales of experts sit with the router.
void test_gemma4_of_ollama() {
    tiny::File f = gemma4();
    f.str("tokenizer.ggml.model", "gemma4");
    tiny::File other = f;
    other.str("tokenizer.ggml.model", "llama");
    other.rename_tensor("blk.1.ffn_down_exps.scale", "blk.1.ffn_gate_inp.per_expert_scale");
    CHECK(logits_of(other) == logits_of(f));
    Model m[2];
    load(m[0], f);
    load(m[1], other);
    CHECK(!m[1].tokenizer.is_spm());
    for (const char* text : {"abth", "a  b\n\n"}) CHECK(m[0].tokenizer.encode(text) == m[1].tokenizer.encode(text));
}

void test_bad_files() {
    using Change = std::function<void(tiny::File&)>;
    const auto refused = [](const tiny::File& good, const char* part, const Change& change) {
        tiny::File f = good;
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
    const auto without = [](const char* key) {
        return [=](tiny::File& f) { f.meta.erase(key); f.tensors.erase(key); };
    };

    // Every tensor that a model has is needed, and needs its shape.
    for (const tiny::File& good : {moe_model(), gated_shared_expert(), biased_experts(), gemma4(), llama4()}) {
        for (const auto& [name, t] : good.tensors) {
            const bool optional = name == "output.weight" || name == "rope_freqs.weight" || name.find(".bias") != std::string::npos ||
                                  name.find("exps.scale") != std::string::npos || name.find("layer_output_scale") != std::string::npos ||
                                  (good.tensors.count("per_layer_token_embd.weight") != 0 && name.find("attn_v") != std::string::npos);
            const std::string tensor = name;
            if (!optional) refused(good, "tensor", [&](tiny::File& f) { f.tensors.erase(tensor); });
            for (size_t d = 0; d < t.dims.size(); ++d) {
                std::vector<uint64_t> dims = t.dims;
                dims[d] += dims[d] == 1 ? 1 : 32;
                refused(good, "", [&](tiny::File& f) { f.random(tensor, dims, 1.0f); });
            }
        }
    }

    const tiny::File moe = moe_model();
    refused(moe, "blk.1.ffn_gate.weight", without("blk.1.ffn_gate_inp.weight"));
    refused(moe, "expert_count", number("llama.expert_count", 0));
    refused(moe, "expert_used_count", number("llama.expert_used_count", 0));
    refused(moe, "expert_used_count", number("llama.expert_used_count", kExperts + 1));
    refused(moe, "expert_used_count", number("llama.expert_used_count", 0xFFFFFFFFu));
    refused(moe, "expert_count", without("llama.expert_count"));
    refused(moe, "expert_used_count", without("llama.expert_used_count"));
    refused(moe, "expert_count", number("llama.expert_count", 0xFFFFFFFFu));
    refused(moe, "expected [64, 5]", number("llama.expert_count", kExperts - 1));
    refused(moe, "expected [64, 7]", number("llama.expert_count", kExperts + 1));
    for (const auto& [groups, best] : {std::pair<uint32_t, uint32_t>{4, 1}, {2, 0}, {2, 3}, {6, 3}, {0xFFFFFFFFu, 1}}) {
        const std::pair<uint32_t, uint32_t> g{groups, best};
        refused(moe, "expert_group_count", [g](tiny::File& f) {
            f.u32("llama.expert_group_count", g.first);
            f.u32("llama.expert_group_used_count", g.second);
        });
    }
    refused(moe, "expert_group_used_count", number("llama.expert_group_count", 3));
    refused(moe, "expert_gating_func", number("llama.expert_gating_func", 7));
    refused(moe, "expert_weights_norm", number("llama.expert_weights_norm", 1)); // not a bool
    refused(moe, "expert_weights_scale", [](tiny::File& f) { f.f32("llama.expert_weights_scale", INFINITY); });
    // As many values as expected, but cut the wrong way.
    refused(moe, "_exps", shape("blk.1.ffn_up_exps.weight", {kEmbd, kExperts, kExpertFf}));
    refused(moe, "_exps", shape("blk.1.ffn_gate_exps.weight", {kEmbd, kExpertFf * 2, kExperts / 2 + 1}));
    refused(moe, "ffn_down_exps", shape("blk.1.ffn_down_exps.weight", {kExpertFf, kExperts, kEmbd}));
    refused(moe, "ffn_down_exps", shape("blk.1.ffn_down_exps.weight", {kEmbd, kExpertFf, kExperts}));
    refused(moe, "_exps", shape("blk.1.ffn_up_exps.weight", {kEmbd, kExpertFf * kExperts}));
    refused(moe, "ffn_up_exps.bias", shape("blk.1.ffn_up_exps.bias", {kExperts, kExpertFf}));
    refused(moe, "exp_probs_b", shape("blk.1.exp_probs_b.bias", {kExperts - 1}));
    refused(moe, "shexp.weight is not part", [](tiny::File& f) { add_shared_expert(f, 1); });
    refused(gated_shared_expert(), "ffn_gate_inp_shexp", without("blk.1.ffn_gate_inp_shexp.weight"));
    refused(biased_experts(), "scale and a bias", shape("blk.1.ffn_down_exps.scale", {kExperts}));
    refused(moe_model("minimax-m2"), "expert_gating_func", [](tiny::File& f) {
        for (uint32_t i = 0; i < 3; ++i) {
            f.random(blk(i, "attn_q_norm.weight"), {tiny::kHeads * tiny::kHeadDim}, 1.0f);
            f.random(blk(i, "attn_k_norm.weight"), {tiny::kKvHeads * tiny::kHeadDim}, 1.0f);
        }
    });

    refused(wide_values(), "attn_v.weight", number("mimo2.attention.value_length", 24));
    refused(wide_values(), "value_length", number("mimo2.attention.value_length", 0));
    refused(wide_values(), "value_length", number("mimo2.attention.value_length", 0xFFFFFFFFu));

    const tiny::File g4 = gemma4();
    refused(g4, "shared_kv_layers", number("gemma4.attention.shared_kv_layers", 4));
    refused(g4, "shared_kv_layers", number("gemma4.attention.shared_kv_layers", 0xFFFFFFFFu));
    refused(g4, "same kind", number("gemma4.attention.shared_kv_layers", 3)); // only a sliding layer is left
    refused(g4, "same kind", [](tiny::File& f) { f.i32s("gemma4.attention.head_count_kv", {2, 2, 4, 2}); });
    refused(g4, "per_layer", number("gemma4.embedding_length_per_layer_input", 0xFFFFFFFFu));
    refused(g4, "not part of", number("gemma4.embedding_length_per_layer_input", 0));
    refused(g4, "attn_k", without("blk.0.attn_k.weight")); // V alone is no use
}

} // namespace

int main() {
    test_same_bits();
    test_weight_types();
    test_rollback();
    test_no_allocation();
    test_equal_experts();
    test_choice();
    test_shared_kv();
    test_chunks();
    test_gpt_oss_of_ollama();
    test_gemma4_of_ollama();
    test_bad_files();
    std::puts("test_moe: PASS");
    return 0;
}
