// Metadata as the converters of real models write it, which is not always what one would expect.
#include "tiny_model.h"

#include "model/model.h"
#include "runtime/executor.h"

#include <cmath>
#include <cstdio>
#include <functional>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

using namespace eng;

namespace {

// The logits after every token, without any rounding.
std::vector<float> logits(const tiny::File& f) {
    Model m;
    std::string err;
    if (!m.load(f.write().c_str(), err)) std::fprintf(stderr, "%s\n", err.c_str());
    CHECK(err.empty());
    Executor exec;
    ExecParams p;
    p.float_input = true;
    p.kv = KvType::F32;
    CHECK(exec.init(m, p, err));
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < 40; ++i) ids.push_back((i * i * 7 + i * 3) % tiny::kVocab);
    CHECK(exec.eval(ids.data(), ids.size(), Logits::All));
    return {exec.logits(0), exec.logits(0) + ids.size() * tiny::kVocab};
}

void refused(const tiny::File& f, const char* part) {
    Model m;
    std::string err;
    if (m.load(f.write().c_str(), err) || err.find(part) == std::string::npos) {
        std::fprintf(stderr, "message \"%s\" does not mention \"%s\"\n", err.c_str(), part);
        CHECK(false);
    }
}

// The converter of Nemotron writes the epsilon of its LayerNorm under both names.
void test_norm_kind() {
    tiny::File f = tiny::transformer("nemotron", 2);
    for (const char* b : {"blk.0.", "blk.1."}) f.tensors.erase(b + std::string("ffn_gate.weight"));
    const std::string rms = "nemotron.attention.layer_norm_rms_epsilon";
    f.f32("nemotron.attention.layer_norm_epsilon", 0.01f);
    const std::vector<float> both = logits(f);
    f.meta.erase(rms);
    CHECK(logits(f) == both);
    f.meta.erase("nemotron.attention.layer_norm_epsilon");
    f.f32(rms, 0.01f);
    refused(f, "missing metadata key: attention.layer_norm_epsilon");

    f = tiny::transformer("llama", 1);
    f.meta.erase("llama.attention.layer_norm_rms_epsilon");
    f.f32("llama.attention.layer_norm_epsilon", 0.01f);
    refused(f, "missing metadata key: attention.layer_norm_rms_epsilon");
}

// Sliding layers of Gemma 3 know nothing of the scaling of the others, nor of what YaRN does to the magnitude.
void test_unscaled_windows() {
    tiny::File f = tiny::transformer("gemma3", 2);
    f.u32("gemma3.attention.sliding_window", 5);
    f.u32("gemma3.attention.sliding_window_pattern", 0); // all layers slide
    for (const std::string b : {"blk.0.", "blk.1."}) {
        f.random(b + "post_attention_norm.weight", {tiny::kEmbd}, 0.2f, 1.0f);
        f.random(b + "post_ffw_norm.weight", {tiny::kEmbd}, 0.2f, 1.0f);
        f.random(b + "attn_q_norm.weight", {tiny::kHeadDim}, 0.2f, 1.0f);
        f.random(b + "attn_k_norm.weight", {tiny::kHeadDim}, 0.2f, 1.0f);
    }
    const std::vector<float> plain = logits(f);
    f.str("gemma3.rope.scaling.type", "yarn");
    f.f32("gemma3.rope.scaling.factor", 8.0f);
    f.u32("gemma3.rope.scaling.original_context_length", 16);
    CHECK(logits(f) == plain);
}

// Converters copy M-RoPE sections from any configuration, also for architectures that turn all pairs alike.
void test_ignored_sections() {
    for (const char* arch : {"llama", "qwen2"}) {
        tiny::File f = tiny::transformer(arch, 1);
        const std::vector<float> plain = logits(f);
        f.i32s(arch + std::string(".rope.dimension_sections"), {4, 3, 3, 2});
        CHECK(logits(f) == plain);
    }
}

// Ollama's converter has its own names for some keys of Mistral 3 and names a splitting rule that is not its.
void test_mistral3_of_ollama() {
    tiny::File f = tiny::transformer("mistral3", 2);
    const std::string a = "mistral3.";
    f.str(a + "rope.scaling.type", "yarn");
    f.f32(a + "rope.scaling.factor", 16.0f);
    f.u32(a + "rope.scaling.original_context_length", 16);
    tiny::File other = f;
    f.f32(a + "rope.scaling.yarn_beta_fast", 8.0f);
    f.f32(a + "rope.scaling.yarn_beta_slow", 2.0f);
    f.f32(a + "rope.scaling.yarn_log_multiplier", 1.0f);
    f.f32(a + "attention.temperature_scale", 0.1f);
    f.str("tokenizer.ggml.pre", "tekken");
    other.f32(a + "rope.scaling.beta_fast", 8.0f);
    other.f32(a + "rope.scaling.beta_slow", 2.0f);
    other.f32(a + "rope.scaling.mscale", 1.0f);
    other.f32(a + "rope.scaling.mscale_all_dim", 1.0f);
    other.f32(a + "rope.scaling_beta", 0.1f);
    other.str("tokenizer.ggml.pre", "default");
    CHECK(logits(other) == logits(f));

    // Of these rules only Tekken comes with a BOS token.
    const auto tekken = [](const tiny::File& file) {
        Model m;
        std::string err;
        CHECK(m.load(file.write().c_str(), err));
        return m.tokenizer.add_bos();
    };
    CHECK(tekken(other));
    other.str("tokenizer.ggml.pre", "qwen2");
    CHECK(!tekken(other));
    f = tiny::transformer("llama", 1);
    f.str("tokenizer.ggml.pre", "default");
    CHECK(!tekken(f));
}

// Ollama's files of LFM2 use the usual name for the last norm, and a width that the model does not have.
void test_lfm2_of_ollama() {
    tiny::File f = tiny::transformer("lfm2", 2);
    f.u32("lfm2.attention.key_length", tiny::kHeadDim);
    f.u32("lfm2.shortconv.l_cache", 3);
    for (const std::string b : {"blk.0.", "blk.1."}) {
        f.random(b + "attn_q_norm.weight", {tiny::kHeadDim}, 0.2f, 1.0f);
        f.random(b + "attn_k_norm.weight", {tiny::kHeadDim}, 0.2f, 1.0f);
    }
    tiny::File other = f;
    f.tensors["token_embd_norm.weight"] = f.tensors["output_norm.weight"];
    f.tensors.erase("output_norm.weight");
    other.u32("lfm2.feed_forward_length", 2 * tiny::kFf);
    CHECK(logits(other) == logits(f));
    other.tensors["blk.0.ffn_down.weight"] = other.tensors["blk.0.attn_norm.weight"];
    refused(other, "blk.0.ffn_down.weight");
}

// The first files of Gemma 3 that Ollama made lack keys and have a token more than rows.
void test_gemma3_of_ollama() {
    tiny::File f = tiny::transformer("gemma3", 2);
    const std::string a = "gemma3.";
    f.u32(a + "attention.sliding_window", 5);
    f.u32(a + "attention.sliding_window_pattern", 2);
    f.u32(a + "context_length", 131072);
    f.random("token_embd.weight", {tiny::kEmbd, tiny::kVocab}, 0.1f);
    f.tensors.erase("output.weight");
    for (const std::string b : {"blk.0.", "blk.1."}) {
        f.random(b + "post_attention_norm.weight", {tiny::kEmbd}, 0.2f, 1.0f);
        f.random(b + "post_ffw_norm.weight", {tiny::kEmbd}, 0.2f, 1.0f);
        f.random(b + "attn_q_norm.weight", {tiny::kHeadDim}, 0.2f, 1.0f);
        f.random(b + "attn_k_norm.weight", {tiny::kHeadDim}, 0.2f, 1.0f);
    }
    tiny::File other = f;
    f.f32(a + "attention.layer_norm_rms_epsilon", 1e-6f);
    f.f32(a + "rope.freq_base", 1e6f);
    f.f32(a + "rope.scaling.factor", 8.0f);
    const std::vector<float> want = logits(f);

    other.meta.erase(a + "attention.layer_norm_rms_epsilon");
    std::vector<std::string> tokens;
    for (uint32_t i = 0; i <= tiny::kVocab; ++i) tokens.push_back("<" + std::to_string(i) + ">");
    other.strings("tokenizer.ggml.tokens", tokens);
    other.i32s("tokenizer.ggml.token_type", std::vector<int32_t>(tokens.size(), 1));
    CHECK(logits(other) == want);
    other.f32(a + "rope.global.freq_base", 5e5f);
    CHECK(logits(other) != want);
    f.f32(a + "rope.freq_base", 5e5f);
    CHECK(logits(other) == logits(f));

    f.strings("tokenizer.ggml.tokens", {"a", "b"});
    f.u32("tokenizer.ggml.bos_token_id", 0);
    f.u32("tokenizer.ggml.eos_token_id", 1);
    refused(f, "token_embd.weight");
}

// What Ollama's converter calls OLMo 3, and a pattern of windows with a bool for each layer.
void test_olmo3_of_ollama() {
    tiny::File f = tiny::transformer("olmo2", 5);
    f.u32("olmo2.attention.sliding_window", 5);
    f.str("olmo2.rope.scaling.type", "yarn");
    f.f32("olmo2.rope.scaling.factor", 8.0f);
    f.u32("olmo2.rope.scaling.original_context_length", 16);
    for (uint32_t i = 0; i < 5; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        f.rename_tensor(b + "attn_norm.weight", b + "post_attention_norm.weight");
        f.rename_tensor(b + "ffn_norm.weight", b + "post_ffw_norm.weight");
        f.random(b + "attn_q_norm.weight", {tiny::kHeads * tiny::kHeadDim}, 0.2f, 1.0f);
        f.random(b + "attn_k_norm.weight", {tiny::kKvHeads * tiny::kHeadDim}, 0.2f, 1.0f);
    }
    tiny::File other = f;
    other.rename("olmo2", "olmo3");
    other.i32s("olmo3.attention.sliding_window_pattern", {1, 1, 1, 0, 1});
    CHECK(logits(other) == logits(f));
}

// Qwen 2.5 VL: the M-RoPE sections have another name and change nothing for text, and the image part is in the same file.
void test_qwen25vl_of_ollama() {
    tiny::File f = tiny::transformer("qwen2vl", 2);
    f.i32s("qwen2vl.rope.dimension_sections", {4, 4, 4, 0});
    tiny::File other = f;
    other.rename("qwen2vl", "qwen25vl");
    other.meta.erase("qwen25vl.rope.dimension_sections");
    other.i32s("qwen25vl.rope.mrope_section", {4, 4, 4});
    other.u32("qwen25vl.vision.block_count", 32);
    other.random("v.blk.0.attn_q.weight", {8, 8}, 1.0f);
    other.random("mm.0.weight", {8, 8}, 1.0f);
    CHECK(logits(other) == logits(f));
    other.rename("qwen25vl", "qwen25omni");
    refused(other, "qwen25omni");
}

// Files that would load but not do what they are for, or fail with a message that helps nobody.
void test_refusals() {
    const auto with = [](const std::function<void(tiny::File&)>& change) {
        tiny::File f = tiny::transformer("llama", 1);
        change(f);
        return f;
    };
    refused(with([](tiny::File& f) { f.u32("llama.pooling_type", 3); }), "embeddings");
    refused(with([](tiny::File& f) { f.f32("llama.rope.scaling.alpha", 1000.0f); }), "rope.scaling.alpha");
    refused(with([](tiny::File& f) { f.u32("prism.hadamard.version", 1); }), "Hadamard");
    refused(with([](tiny::File& f) { f.str("general.type", "adapter"); f.tensors.clear(); }), "adapter");
    refused(with([](tiny::File& f) { f.scalar("split.count", GgufType::U16, uint16_t{3}); f.tensors.clear(); }), "only one part");
    refused(with([](tiny::File& f) { f.meta.clear(); f.u32("split.count", 3); }), "only one part"); // all but the first
    refused(with([](tiny::File& f) { f.tensors["blk.0.ffn_up.weight"].type = 16; }), "IQ2_XXS");

    const std::vector<float> plain = logits(tiny::transformer("llama", 1));
    CHECK(logits(with([](tiny::File& f) {
              f.u32("split.count", 1);
              f.str("general.type", "model");
              f.u32("llama.pooling_type", 0);
          })) == plain);
}

} // namespace

int main() {
    test_refusals();
    test_norm_kind();
    test_unscaled_windows();
    test_ignored_sections();
    test_mistral3_of_ollama();
    test_lfm2_of_ollama();
    test_gemma3_of_ollama();
    test_olmo3_of_ollama();
    test_qwen25vl_of_ollama();
    std::puts("test_arch: PASS");
    return 0;
}
