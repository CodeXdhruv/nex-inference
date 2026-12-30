#include "runtime/session.h"

#include "backend/backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace eng {

namespace {

void embed_token(const Tensor& embd, uint32_t token, float* out) {
    const size_t row_bytes = tensor_row_bytes(embd.type, embd.cols);
    const uint8_t* row = static_cast<const uint8_t*>(embd.data) + static_cast<size_t>(token) * row_bytes;
    const uint64_t cols = embd.cols;

    switch (embd.type) {
    case TensorType::F32:
        std::memcpy(out, row, static_cast<size_t>(cols) * sizeof(float));
        break;
    case TensorType::Q8_0: {
        const auto* blocks = reinterpret_cast<const Q8Block*>(row);
        const uint64_t n_blocks = cols / 32;
        for (uint64_t b = 0; b < n_blocks; ++b) {
            const float d = f16_to_f32(blocks[b].scale);
            float* dst = out + b * 32;
            for (int j = 0; j < 32; ++j) {
                dst[j] = d * static_cast<float>(blocks[b].qs[j]);
            }
        }
        break;
    }
    case TensorType::Q4_0: {
        const auto* blocks = reinterpret_cast<const Q4Block*>(row);
        const uint64_t n_blocks = cols / 32;
        for (uint64_t b = 0; b < n_blocks; ++b) {
            const float d = f16_to_f32(blocks[b].scale);
            float* dst = out + b * 32;
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = blocks[b].qs[j];
                dst[j] = d * static_cast<float>(static_cast<int>(byte & 0x0F) - 8);
                dst[j + 16] = d * static_cast<float>(static_cast<int>(byte >> 4) - 8);
            }
        }
        break;
    }
    }
}

void add_bias(float* dst, const Tensor& bias, uint64_t n) {
    if (bias.data == nullptr) {
        return;
    }
    const float* b = static_cast<const float*>(bias.data);
    for (uint64_t i = 0; i < n; ++i) {
        dst[i] += b[i];
    }
}

// Returns the length of the longest prefix of `s` ending on a complete UTF-8 codepoint.
size_t complete_utf8_prefix(const std::string& s) {
    const size_t n = s.size();
    if (n == 0) {
        return 0;
    }
    const unsigned char last = static_cast<unsigned char>(s[n - 1]);
    if (last < 0x80) {
        return n;
    }

    // Walk back up to 3 bytes to locate the lead byte of the trailing sequence.
    const size_t max_back = std::min<size_t>(n, 4);
    for (size_t back = 1; back <= max_back; ++back) {
        const size_t idx = n - back;
        const unsigned char b = static_cast<unsigned char>(s[idx]);
        if ((b & 0xC0) == 0x80) {
            continue;
        }
        size_t expected = 1;
        if ((b & 0xE0) == 0xC0) {
            expected = 2;
        } else if ((b & 0xF0) == 0xE0) {
            expected = 3;
        } else if ((b & 0xF8) == 0xF0) {
            expected = 4;
        }
        return (back < expected) ? idx : n;
    }
    // No lead byte in the last 4 bytes; emit invalid bytes rather than buffering forever.
    return n;
}

} // namespace

bool Session::init(const Model* m, const eng_params& p, std::string& err) {
    if (m == nullptr) {
        err = "model is null";
        return false;
    }
    if (m->backend == nullptr) {
        err = "model backend is null";
        return false;
    }

    const ModelConfig& cfg = m->cfg;
    const uint32_t n_ctx = (p.n_ctx == 0) ? cfg.max_ctx : std::min(p.n_ctx, cfg.max_ctx);
    if (n_ctx == 0 || cfg.n_layers == 0 || cfg.n_heads == 0 || cfg.n_kv_heads == 0 ||
        cfg.head_dim == 0 || cfg.n_embd == 0 || cfg.n_ff == 0 || cfg.vocab_size == 0) {
        err = "invalid model or context dimensions";
        return false;
    }

    if (!kv.init(cfg.n_layers, n_ctx, cfg.n_kv_heads, cfg.head_dim)) {
        err = "failed to allocate KV cache";
        return false;
    }

    model = m;
    params = p;
    params.n_ctx = n_ctx;

    SamplerParams sp{};
    sp.temperature = p.temperature;
    sp.top_k = p.top_k;
    sp.top_p = p.top_p;
    sp.seed = p.seed;
    sampler = Sampler(sp);

    const size_t q_dim = static_cast<size_t>(cfg.n_heads) * static_cast<size_t>(cfg.head_dim);
    const size_t kv_dim = static_cast<size_t>(cfg.n_kv_heads) * static_cast<size_t>(cfg.head_dim);

    x.assign(cfg.n_embd, 0.0f);
    xb.assign(cfg.n_embd, 0.0f);
    xb2.assign(cfg.n_embd, 0.0f);
    q.assign(q_dim, 0.0f);
    k.assign(kv_dim, 0.0f);
    v.assign(kv_dim, 0.0f);
    attn_out.assign(q_dim, 0.0f);
    attn_scores.assign(n_ctx, 0.0f);
    gate.assign(cfg.n_ff, 0.0f);
    up.assign(cfg.n_ff, 0.0f);
    logits.assign(cfg.vocab_size, 0.0f);
    const size_t max_cols = std::max<size_t>({cfg.n_embd, cfg.n_ff, q_dim});
    x_q8.assign((max_cols + 31) / 32, Q8Act{});

    const uint32_t n_threads = (p.n_threads == 0) ? 1 : p.n_threads;
    pool = std::make_unique<ThreadPool>(n_threads);
    drafter.reset(p.draft_max);
    prefix_cache.clear();

    history.clear();
    history.reserve(n_ctx);
    draft_buf.clear();
    draft_buf.reserve(std::max<uint32_t>(p.draft_max, 1));

    cancelled.store(false, std::memory_order_relaxed);
    return true;
}

void Session::forward_token(uint32_t token, uint32_t pos) {
    const ModelConfig& cfg = model->cfg;
    const BackendOps* ops = model->backend;

    const int n_embd = static_cast<int>(cfg.n_embd);
    const int n_ff = static_cast<int>(cfg.n_ff);
    const int n_heads = static_cast<int>(cfg.n_heads);
    const int n_kv_heads = static_cast<int>(cfg.n_kv_heads);
    const int head_dim = static_cast<int>(cfg.head_dim);
    const int max_ctx = static_cast<int>(kv.max_ctx());
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const float* freqs = model->rope_freqs.data();

    const bool has_q8_mm = (ops->quantize_q8 != nullptr && ops->matmul_q8 != nullptr);

    auto matmul_par = [&](const Tensor* w, const float* in, float* out) {
        const int rows = static_cast<int>(w->rows);
        if (pool && pool->size() > 1 && rows >= 64) {
            pool->parallel_for(rows, [&](int r0, int r1) {
                ops->matmul(w, in, out, r0, r1);
            });
        } else {
            ops->matmul(w, in, out, 0, rows);
        }
    };

    auto matmul_q8_par = [&](const Tensor* w, const float* in, bool already_quantized, float* out) {
        if (!has_q8_mm || w->type == TensorType::F32 || (w->cols % 32 != 0)) {
            matmul_par(w, in, out);
            return;
        }
        if (!already_quantized) {
            ops->quantize_q8(in, x_q8.data(), w->cols);
        }
        const int rows = static_cast<int>(w->rows);
        if (pool && pool->size() > 1 && rows >= 64) {
            pool->parallel_for(rows, [&](int r0, int r1) {
                ops->matmul_q8(w, x_q8.data(), out, r0, r1);
            });
        } else {
            ops->matmul_q8(w, x_q8.data(), out, 0, rows);
        }
    };

    embed_token(model->token_embd, token, x.data());

    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        const LayerWeights& layer = model->layers[l];

        // 1. Attention RMSNorm.
        ops->rms_norm(x.data(), static_cast<const float*>(layer.attn_norm.data),
                      cfg.rms_eps, xb.data(), n_embd);

        // 2. Q, K, V projections (share one Q8 activation quantization).
        if (has_q8_mm && (cfg.n_embd % 32 == 0)) {
            ops->quantize_q8(xb.data(), x_q8.data(), cfg.n_embd);
            matmul_q8_par(&layer.wq, xb.data(), true, q.data());
            matmul_q8_par(&layer.wk, xb.data(), true, k.data());
            matmul_q8_par(&layer.wv, xb.data(), true, v.data());
        } else {
            matmul_par(&layer.wq, xb.data(), q.data());
            matmul_par(&layer.wk, xb.data(), k.data());
            matmul_par(&layer.wv, xb.data(), v.data());
        }

        // 3. Optional Qwen2 Q, K, V biases.
        add_bias(q.data(), layer.bq, q.size());
        add_bias(k.data(), layer.bk, k.size());
        add_bias(v.data(), layer.bv, v.size());

        // 4. Rotary position embeddings.
        ops->rope(q.data(), n_heads, head_dim, static_cast<int>(pos), freqs, cfg.rope_neox);
        ops->rope(k.data(), n_kv_heads, head_dim, static_cast<int>(pos), freqs, cfg.rope_neox);

        // 5. Store K/V in cache.
        kv.store(l, pos, k.data(), v.data());

        // 6. Attention.
        AttnArgs args{};
        args.q = q.data();
        args.k_cache = kv.k_layer(l);
        args.v_cache = kv.v_layer(l);
        args.out = attn_out.data();
        args.scores = attn_scores.data();
        args.n_heads = n_heads;
        args.n_kv_heads = n_kv_heads;
        args.head_dim = head_dim;
        args.seq_len = static_cast<int>(pos + 1);
        args.max_ctx = max_ctx;
        args.scale = attn_scale;
        ops->attention(&args, 0, n_heads);

        // 7. Output projection + residual.
        matmul_q8_par(&layer.wo, attn_out.data(), false, xb2.data());
        for (int i = 0; i < n_embd; ++i) {
            x[static_cast<size_t>(i)] += xb2[static_cast<size_t>(i)];
        }

        // 8. FFN RMSNorm.
        ops->rms_norm(x.data(), static_cast<const float*>(layer.ffn_norm.data),
                      cfg.rms_eps, xb.data(), n_embd);

        // 9. Gate and Up projections (share one Q8 activation quantization).
        if (has_q8_mm && (cfg.n_embd % 32 == 0)) {
            ops->quantize_q8(xb.data(), x_q8.data(), cfg.n_embd);
            matmul_q8_par(&layer.w_gate, xb.data(), true, gate.data());
            matmul_q8_par(&layer.w_up, xb.data(), true, up.data());
        } else {
            matmul_par(&layer.w_gate, xb.data(), gate.data());
            matmul_par(&layer.w_up, xb.data(), up.data());
        }

        // 10. SwiGLU activation.
        ops->silu_mul(gate.data(), up.data(), gate.data(), n_ff);

        // 11. Down projection + residual.
        matmul_q8_par(&layer.w_down, gate.data(), false, xb2.data());
        for (int i = 0; i < n_embd; ++i) {
            x[static_cast<size_t>(i)] += xb2[static_cast<size_t>(i)];
        }
    }

    // Final RMSNorm and logits projection.
    ops->rms_norm(x.data(), static_cast<const float*>(model->output_norm.data),
                  cfg.rms_eps, xb.data(), n_embd);
    matmul_q8_par(&model->output, xb.data(), false, logits.data());
}

eng_status Session::generate(const char* prompt, eng_token_cb cb, void* user, std::string& err) {
    if (prompt == nullptr) {
        err = "prompt is null";
        return ENG_BAD_ARG;
    }

    cancelled.store(false, std::memory_order_relaxed);
    kv.reset();

    const std::vector<uint32_t> prompt_tokens = model->tokenizer.encode(prompt, false);
    if (prompt_tokens.empty()) {
        err = "prompt produced no tokens";
        return ENG_BAD_ARG;
    }
    if (prompt_tokens.size() >= kv.max_ctx()) {
        err = "prompt exceeds context length";
        return ENG_CONTEXT_FULL;
    }

    // Key the in-memory prefix cache on the model handle and context size.
    const uint64_t model_key = reinterpret_cast<uintptr_t>(model);
    size_t start_pos = prefix_cache.match_prefix(model_key, kv.max_ctx(), prompt_tokens);
    bool have_logits = false;
    if (start_pos > 0) {
        if (prefix_cache.restore(start_pos, kv, logits)) {
            have_logits = (start_pos == prompt_tokens.size());
        } else {
            start_pos = 0;
        }
    }

    // Recompute the last prompt token if we restored a full prefix without logits.
    if (start_pos == prompt_tokens.size() && !have_logits) {
        start_pos = prompt_tokens.size() - 1;
    }

    // Prefill remaining prompt tokens.
    for (size_t i = start_pos; i < prompt_tokens.size(); ++i) {
        if (cancelled.load(std::memory_order_relaxed)) {
            err = "generation cancelled";
            return ENG_CANCELLED;
        }
        forward_token(prompt_tokens[i], static_cast<uint32_t>(i));
    }

    uint32_t pos = static_cast<uint32_t>(prompt_tokens.size());
    kv.set_pos(pos);

    // Save prompt prefix state so repeated prompts skip prefill.
    prefix_cache.save(model_key, kv.max_ctx(), prompt_tokens, kv, logits);

    history = prompt_tokens;
    const bool use_draft = (params.draft_max > 0 && params.temperature <= 0.0f);
    drafter.reset(use_draft ? params.draft_max : 0);

    const uint32_t eos_id = model->tokenizer.eos_id();
    std::string utf8_buf;

    auto emit_token = [&](uint32_t tok) -> bool {
        if (cb == nullptr) {
            return true;
        }
        utf8_buf += model->tokenizer.decode_token(tok);
        const size_t emit_len = complete_utf8_prefix(utf8_buf);
        if (emit_len > 0) {
            if (cb(utf8_buf.data(), emit_len, user) != 0) {
                err = "generation cancelled by callback";
                return false;
            }
            utf8_buf.erase(0, emit_len);
        }
        return true;
    };

    // Decode loop.
    uint32_t step = 0;
    while (step < params.max_tokens) {
        if (cancelled.load(std::memory_order_relaxed)) {
            err = "generation cancelled";
            return ENG_CANCELLED;
        }

        const uint32_t next = sampler.sample(logits.data(), model->cfg.vocab_size);
        if (next == eos_id) {
            break;
        }
        if (!emit_token(next)) {
            return ENG_CANCELLED;
        }
        history.push_back(next);
        ++step;

        if (step >= params.max_tokens) {
            break;
        }
        if (pos + 1 >= kv.max_ctx()) {
            err = "context full";
            return ENG_CONTEXT_FULL;
        }

        forward_token(next, pos);
        ++pos;
        kv.set_pos(pos);

        // Optional greedy n-gram drafting: verify proposed tokens one by one while they match.
        if (use_draft && drafter.enabled()) {
            drafter.propose(history, draft_buf);
            if (!draft_buf.empty()) {
                size_t accepted = 0;
                for (size_t d = 0; d < draft_buf.size() && step < params.max_tokens; ++d) {
                    if (cancelled.load(std::memory_order_relaxed)) {
                        err = "generation cancelled";
                        return ENG_CANCELLED;
                    }
                    const uint32_t model_tok = sampler.sample(logits.data(), model->cfg.vocab_size);
                    if (model_tok != draft_buf[d] || model_tok == eos_id) {
                        break;
                    }
                    if (!emit_token(model_tok)) {
                        return ENG_CANCELLED;
                    }
                    history.push_back(model_tok);
                    ++accepted;
                    ++step;
                    if (step >= params.max_tokens || pos + 1 >= kv.max_ctx()) {
                        break;
                    }
                    forward_token(model_tok, pos);
                    ++pos;
                    kv.set_pos(pos);
                }
                drafter.record_result(draft_buf.size(), accepted);
            }
        }
    }

    return ENG_OK;
}

} // namespace eng
