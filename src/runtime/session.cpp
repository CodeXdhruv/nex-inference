#include "runtime/session.h"

#include "backend/backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace eng {

namespace {

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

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
    case TensorType::Q4_1: {
        const auto* blocks = reinterpret_cast<const Q4_1Block*>(row);
        const uint64_t n_blocks = cols / 32;
        for (uint64_t b = 0; b < n_blocks; ++b) {
            const float d = f16_to_f32(blocks[b].scale);
            const float m = f16_to_f32(blocks[b].min);
            float* dst = out + b * 32;
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = blocks[b].qs[j];
                dst[j] = d * static_cast<float>(byte & 0x0Fu) + m;
                dst[j + 16] = d * static_cast<float>(byte >> 4) + m;
            }
        }
        break;
    }
    case TensorType::Q5_0: {
        const auto* blocks = reinterpret_cast<const Q5_0Block*>(row);
        const uint64_t n_blocks = cols / 32;
        for (uint64_t b = 0; b < n_blocks; ++b) {
            const float d = f16_to_f32(blocks[b].scale);
            uint32_t qh = 0;
            std::memcpy(&qh, blocks[b].qh, sizeof(qh));
            float* dst = out + b * 32;
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = blocks[b].qs[j];
                const uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
                const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
                dst[j] = d * static_cast<float>(static_cast<int>((byte & 0x0Fu) | xh0) - 16);
                dst[j + 16] = d * static_cast<float>(static_cast<int>((byte >> 4) | xh1) - 16);
            }
        }
        break;
    }
    case TensorType::Q4_K: {
        const auto* blocks = reinterpret_cast<const Q4KBlock*>(row);
        const uint64_t n_blocks = cols / 256;
        for (uint64_t b = 0; b < n_blocks; ++b) {
            const Q4KBlock& blk = blocks[b];
            const float d = f16_to_f32(blk.d);
            const float dmin = f16_to_f32(blk.dmin);
            float* dst = out + b * 256;
            for (int is = 0; is < 8; is += 2) {
                uint8_t sc = 0;
                uint8_t m = 0;
                get_scale_min_k4(is, blk.scales, sc, m);
                const float d1 = d * static_cast<float>(sc);
                const float min1 = dmin * static_cast<float>(m);
                get_scale_min_k4(is + 1, blk.scales, sc, m);
                const float d2 = d * static_cast<float>(sc);
                const float min2 = dmin * static_cast<float>(m);
                const uint8_t* q = blk.qs + is * 16;
                float* y = dst + is * 32;
                for (int l = 0; l < 32; ++l) {
                    y[l] = d1 * static_cast<float>(q[l] & 0x0Fu) - min1;
                    y[l + 32] = d2 * static_cast<float>(q[l] >> 4) - min2;
                }
            }
        }
        break;
    }
    case TensorType::Q6_K: {
        const auto* blocks = reinterpret_cast<const Q6KBlock*>(row);
        const uint64_t n_blocks = cols / 256;
        for (uint64_t b = 0; b < n_blocks; ++b) {
            const Q6KBlock& blk = blocks[b];
            const float d = f16_to_f32(blk.d);
            const uint8_t* ql = blk.ql;
            const uint8_t* qh = blk.qh;
            const int8_t* sc = blk.scales;
            float* dst = out + b * 256;
            for (int n = 0; n < 256; n += 128) {
                float* y = dst + n;
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q1 = static_cast<int>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    y[l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                    y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                    y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                    y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
                }
                ql += 64;
                qh += 32;
                sc += 8;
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

void gelu_mul(const float* gate, const float* up, float* out, int n) {
    constexpr float kSqrt2OverPi = 0.7978845608f;
    constexpr float kCoeff = 0.044715f;
    for (int i = 0; i < n; ++i) {
        const float g = gate[i];
        const float inner = kSqrt2OverPi * (g + kCoeff * g * g * g);
        out[i] = 0.5f * g * (1.0f + std::tanh(inner)) * up[i];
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

void attention_q8(const KvCache& kv, uint32_t layer, const float* q,
                  float* out, float* scores, float* k_row, float* v_row,
                  int n_heads, int n_kv_heads, int head_dim, int seq_len, float scale) {
    const int group = n_heads / n_kv_heads;
    const size_t hd = static_cast<size_t>(head_dim);
    std::fill_n(out, static_cast<size_t>(n_heads) * hd, 0.0f);

    for (int h = 0; h < n_heads; ++h) {
        const int kv_h = h / group;
        const float* qh = q + static_cast<size_t>(h) * hd;
        float max_score = -std::numeric_limits<float>::infinity();

        for (int t = 0; t < seq_len; ++t) {
            kv.load_k_row(layer, static_cast<uint32_t>(t), k_row);
            const float* kh = k_row + static_cast<size_t>(kv_h) * hd;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot += qh[d] * kh[d];
            }
            const float s = dot * scale;
            scores[t] = s;
            if (s > max_score) {
                max_score = s;
            }
        }

        float sum = 0.0f;
        for (int t = 0; t < seq_len; ++t) {
            const float w = std::exp(scores[t] - max_score);
            scores[t] = w;
            sum += w;
        }
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

        float* oh = out + static_cast<size_t>(h) * hd;
        for (int t = 0; t < seq_len; ++t) {
            const float w = scores[t] * inv_sum;
            kv.load_v_row(layer, static_cast<uint32_t>(t), v_row);
            const float* vh = v_row + static_cast<size_t>(kv_h) * hd;
            for (int d = 0; d < head_dim; ++d) {
                oh[d] += w * vh[d];
            }
        }
    }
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
    const uint32_t default_ctx = std::min<uint32_t>(cfg.max_ctx, 8192);
    const uint32_t n_ctx = (p.n_ctx == 0) ? default_ctx : std::min(p.n_ctx, cfg.max_ctx);
    if (n_ctx == 0 || cfg.n_layers == 0 || cfg.n_heads == 0 || cfg.n_kv_heads == 0 ||
        cfg.head_dim == 0 || cfg.n_embd == 0 || cfg.n_ff == 0 || cfg.vocab_size == 0) {
        err = "invalid model or context dimensions";
        return false;
    }

    const KvType kv_t = (p.kv_type == 1) ? KvType::Q8 : KvType::F16;
    if (!kv.init(cfg.n_layers, n_ctx, cfg.n_kv_heads, cfg.head_dim, kv_t)) {
        err = "failed to allocate KV cache";
        return false;
    }

    model = m;
    backend = m->backend;
#if defined(ENG_ENABLE_METAL)
    if (p.use_gpu != 0) {
        const BackendOps* metal = metal_backend();
        if (metal != nullptr && metal->supported != nullptr && metal->supported() != 0) {
            backend = metal;
        }
    }
#endif
    use_json = (p.json_mode != 0);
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
    attn_scores.assign(static_cast<size_t>(cfg.n_heads) * static_cast<size_t>(n_ctx), 0.0f);
    gate.assign(cfg.n_ff, 0.0f);
    up.assign(cfg.n_ff, 0.0f);
    logits.assign(cfg.vocab_size, 0.0f);
    const size_t max_cols = std::max<size_t>({cfg.n_embd, cfg.n_ff, q_dim});
    x_q8.assign((max_cols + 31) / 32, Q8Act{});

    constexpr size_t kPrefillBatch = 32;
    x_batch.assign(kPrefillBatch * static_cast<size_t>(cfg.n_embd), 0.0f);
    xb_batch.assign(kPrefillBatch * static_cast<size_t>(cfg.n_embd), 0.0f);
    xb2_batch.assign(kPrefillBatch * static_cast<size_t>(cfg.n_embd), 0.0f);
    q_batch.assign(kPrefillBatch * q_dim, 0.0f);
    k_batch.assign(kPrefillBatch * kv_dim, 0.0f);
    v_batch.assign(kPrefillBatch * kv_dim, 0.0f);
    attn_batch.assign(kPrefillBatch * q_dim, 0.0f);
    gate_batch.assign(kPrefillBatch * static_cast<size_t>(cfg.n_ff), 0.0f);
    up_batch.assign(kPrefillBatch * static_cast<size_t>(cfg.n_ff), 0.0f);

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
    const BackendOps* ops = (backend != nullptr) ? backend : model->backend;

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

    const bool can_q8_embd = has_q8_mm && (cfg.n_embd % 32 == 0);

    auto run_range = [&](const Tensor* w, bool use_q8, float* out, int r0, int r1) {
        if (r0 >= r1) {
            return;
        }
        if (use_q8) {
            ops->matmul_q8(w, x_q8.data(), out, r0, r1);
        } else {
            ops->matmul(w, xb.data(), out, r0, r1);
        }
    };

    embed_token(model->token_embd, token, x.data());
    if (cfg.arch == Arch::Gemma) {
        const float emb_scale = std::sqrt(static_cast<float>(n_embd));
        for (int i = 0; i < n_embd; ++i) {
            x[static_cast<size_t>(i)] *= emb_scale;
        }
    }

    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        const LayerWeights& layer = model->layers[l];

        // 1. Attention RMSNorm.
        ops->rms_norm(x.data(), static_cast<const float*>(layer.attn_norm.data),
                      cfg.rms_eps, xb.data(), n_embd);

        // 2. Q, K, V projections (share one Q8 activation quantization and one barrier).
        {
            const bool q_q8 = can_q8_embd && layer.wq.type != TensorType::F32;
            const bool k_q8 = can_q8_embd && layer.wk.type != TensorType::F32;
            const bool v_q8 = can_q8_embd && layer.wv.type != TensorType::F32;
            if (q_q8 || k_q8 || v_q8) {
                ops->quantize_q8(xb.data(), x_q8.data(), cfg.n_embd);
            }
            const int n_q = static_cast<int>(layer.wq.rows);
            const int n_k = static_cast<int>(layer.wk.rows);
            const int n_v = static_cast<int>(layer.wv.rows);
            const int qkv_rows = n_q + n_k + n_v;
            if (pool && pool->size() > 1 && qkv_rows >= 64) {
                pool->parallel_for(qkv_rows, [&](int i0, int i1) {
                    run_range(&layer.wq, q_q8, q.data(), std::max(i0, 0), std::min(i1, n_q));
                    run_range(&layer.wk, k_q8, k.data(), std::max(i0 - n_q, 0), std::min(i1 - n_q, n_k));
                    run_range(&layer.wv, v_q8, v.data(), std::max(i0 - n_q - n_k, 0), std::min(i1 - n_q - n_k, n_v));
                });
            } else {
                run_range(&layer.wq, q_q8, q.data(), 0, n_q);
                run_range(&layer.wk, k_q8, k.data(), 0, n_k);
                run_range(&layer.wv, v_q8, v.data(), 0, n_v);
            }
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
        if (kv.kv_type() == KvType::Q8) {
            attention_q8(kv, l, q.data(), attn_out.data(), attn_scores.data(),
                         k.data(), v.data(), n_heads, n_kv_heads, head_dim,
                         static_cast<int>(pos + 1), attn_scale);
        } else {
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
        }

        // 7. Output projection + optional Gemma2 post-norm + residual.
        matmul_q8_par(&layer.wo, attn_out.data(), false, xb2.data());
        if (layer.post_attn_norm.data != nullptr) {
            ops->rms_norm(xb2.data(), static_cast<const float*>(layer.post_attn_norm.data),
                          cfg.rms_eps, xb2.data(), n_embd);
        }
        for (int i = 0; i < n_embd; ++i) {
            x[static_cast<size_t>(i)] += xb2[static_cast<size_t>(i)];
        }

        // 8. FFN RMSNorm.
        ops->rms_norm(x.data(), static_cast<const float*>(layer.ffn_norm.data),
                      cfg.rms_eps, xb.data(), n_embd);

        // 9. Gate and Up projections (share one Q8 activation quantization and one barrier).
        {
            const bool g_q8 = can_q8_embd && layer.w_gate.type != TensorType::F32;
            const bool u_q8 = can_q8_embd && layer.w_up.type != TensorType::F32;
            if (g_q8 || u_q8) {
                ops->quantize_q8(xb.data(), x_q8.data(), cfg.n_embd);
            }
            const int n_g = static_cast<int>(layer.w_gate.rows);
            const int n_u = static_cast<int>(layer.w_up.rows);
            const int gu_rows = n_g + n_u;
            if (pool && pool->size() > 1 && gu_rows >= 64) {
                pool->parallel_for(gu_rows, [&](int i0, int i1) {
                    run_range(&layer.w_gate, g_q8, gate.data(), std::max(i0, 0), std::min(i1, n_g));
                    run_range(&layer.w_up, u_q8, up.data(), std::max(i0 - n_g, 0), std::min(i1 - n_g, n_u));
                });
            } else {
                run_range(&layer.w_gate, g_q8, gate.data(), 0, n_g);
                run_range(&layer.w_up, u_q8, up.data(), 0, n_u);
            }
        }

        // 10. SwiGLU (Llama/Qwen2) or GeGLU (Gemma) activation.
        if (cfg.arch == Arch::Gemma) {
            gelu_mul(gate.data(), up.data(), gate.data(), n_ff);
        } else {
            ops->silu_mul(gate.data(), up.data(), gate.data(), n_ff);
        }

        // 11. Down projection + optional Gemma2 post-norm + residual.
        matmul_q8_par(&layer.w_down, gate.data(), false, xb2.data());
        if (layer.post_ffn_norm.data != nullptr) {
            ops->rms_norm(xb2.data(), static_cast<const float*>(layer.post_ffn_norm.data),
                          cfg.rms_eps, xb2.data(), n_embd);
        }
        for (int i = 0; i < n_embd; ++i) {
            x[static_cast<size_t>(i)] += xb2[static_cast<size_t>(i)];
        }
    }

    // Final RMSNorm and logits projection.
    ops->rms_norm(x.data(), static_cast<const float*>(model->output_norm.data),
                  cfg.rms_eps, xb.data(), n_embd);
    matmul_q8_par(&model->output, xb.data(), false, logits.data());
    if (cfg.final_logit_softcap > 0.0f && params.temperature > 0.0f) {
        const float cap = cfg.final_logit_softcap;
        const float inv_cap = 1.0f / cap;
        for (uint32_t i = 0; i < cfg.vocab_size; ++i) {
            logits[i] = cap * std::tanh(logits[i] * inv_cap);
        }
    }
}

void Session::forward_batch(const uint32_t* tokens, size_t count, uint32_t start_pos) {
    if (count == 0) {
        return;
    }

    const ModelConfig& cfg = model->cfg;
    const BackendOps* ops = (backend != nullptr) ? backend : model->backend;

    const int n_embd = static_cast<int>(cfg.n_embd);
    const int n_ff = static_cast<int>(cfg.n_ff);
    const int n_heads = static_cast<int>(cfg.n_heads);
    const int n_kv_heads = static_cast<int>(cfg.n_kv_heads);
    const int head_dim = static_cast<int>(cfg.head_dim);
    const int max_ctx = static_cast<int>(kv.max_ctx());
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const float* freqs = model->rope_freqs.data();

    const size_t embd_sz = static_cast<size_t>(cfg.n_embd);
    const size_t ff_sz = static_cast<size_t>(cfg.n_ff);
    const size_t q_dim = static_cast<size_t>(cfg.n_heads) * static_cast<size_t>(cfg.head_dim);
    const size_t kv_dim = static_cast<size_t>(cfg.n_kv_heads) * static_cast<size_t>(cfg.head_dim);

    auto ensure_size = [](std::vector<float>& buf, size_t needed) {
        if (buf.size() < needed) {
            buf.resize(needed);
        }
    };
    ensure_size(x_batch, count * embd_sz);
    ensure_size(xb_batch, count * embd_sz);
    ensure_size(xb2_batch, count * embd_sz);
    ensure_size(q_batch, count * q_dim);
    ensure_size(k_batch, count * kv_dim);
    ensure_size(v_batch, count * kv_dim);
    ensure_size(attn_batch, count * q_dim);
    ensure_size(gate_batch, count * ff_sz);
    ensure_size(up_batch, count * ff_sz);

    const bool has_q8_mm = (ops->quantize_q8 != nullptr && ops->matmul_q8 != nullptr);
    const bool can_q8_embd = has_q8_mm && (cfg.n_embd % 32 == 0);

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

    auto matmul_q8_par = [&](const Tensor* w, const float* in, float* out) {
        if (!has_q8_mm || w->type == TensorType::F32 || (w->cols % 32 != 0)) {
            matmul_par(w, in, out);
            return;
        }
        ops->quantize_q8(in, x_q8.data(), w->cols);
        const int rows = static_cast<int>(w->rows);
        if (pool && pool->size() > 1 && rows >= 64) {
            pool->parallel_for(rows, [&](int r0, int r1) {
                ops->matmul_q8(w, x_q8.data(), out, r0, r1);
            });
        } else {
            ops->matmul_q8(w, x_q8.data(), out, 0, rows);
        }
    };

    auto run_range = [&](const Tensor* w, bool use_q8, const float* in, float* out, int r0, int r1) {
        if (r0 >= r1) {
            return;
        }
        if (use_q8) {
            ops->matmul_q8(w, x_q8.data(), out, r0, r1);
        } else {
            ops->matmul(w, in, out, r0, r1);
        }
    };

    // Embed all tokens in the batch.
    const bool is_gemma = (cfg.arch == Arch::Gemma);
    const float emb_scale = is_gemma ? std::sqrt(static_cast<float>(n_embd)) : 1.0f;
    for (size_t t = 0; t < count; ++t) {
        float* xt = x_batch.data() + t * embd_sz;
        embed_token(model->token_embd, tokens[t], xt);
        if (is_gemma) {
            for (int i = 0; i < n_embd; ++i) {
                xt[i] *= emb_scale;
            }
        }
    }

    // Layer-first loop keeps each layer's weights hot in CPU cache across the batch.
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        const LayerWeights& layer = model->layers[l];

        // 1. Attention RMSNorm.
        const float* attn_norm_w = static_cast<const float*>(layer.attn_norm.data);
        for (size_t t = 0; t < count; ++t) {
            ops->rms_norm(x_batch.data() + t * embd_sz, attn_norm_w,
                          cfg.rms_eps, xb_batch.data() + t * embd_sz, n_embd);
        }

        // 2. Q, K, V projections.
        {
            const bool q_q8 = can_q8_embd && layer.wq.type != TensorType::F32;
            const bool k_q8 = can_q8_embd && layer.wk.type != TensorType::F32;
            const bool v_q8 = can_q8_embd && layer.wv.type != TensorType::F32;
            const int n_q = static_cast<int>(layer.wq.rows);
            const int n_k = static_cast<int>(layer.wk.rows);
            const int n_v = static_cast<int>(layer.wv.rows);
            const int qkv_rows = n_q + n_k + n_v;
            const bool use_par = (pool && pool->size() > 1 && qkv_rows >= 64);
            for (size_t t = 0; t < count; ++t) {
                const float* xb_t = xb_batch.data() + t * embd_sz;
                float* q_t = q_batch.data() + t * q_dim;
                float* k_t = k_batch.data() + t * kv_dim;
                float* v_t = v_batch.data() + t * kv_dim;
                if (q_q8 || k_q8 || v_q8) {
                    ops->quantize_q8(xb_t, x_q8.data(), cfg.n_embd);
                }
                if (use_par) {
                    pool->parallel_for(qkv_rows, [&](int i0, int i1) {
                        run_range(&layer.wq, q_q8, xb_t, q_t, std::max(i0, 0), std::min(i1, n_q));
                        run_range(&layer.wk, k_q8, xb_t, k_t, std::max(i0 - n_q, 0), std::min(i1 - n_q, n_k));
                        run_range(&layer.wv, v_q8, xb_t, v_t, std::max(i0 - n_q - n_k, 0), std::min(i1 - n_q - n_k, n_v));
                    });
                } else {
                    run_range(&layer.wq, q_q8, xb_t, q_t, 0, n_q);
                    run_range(&layer.wk, k_q8, xb_t, k_t, 0, n_k);
                    run_range(&layer.wv, v_q8, xb_t, v_t, 0, n_v);
                }
            }
        }

        // 3. Optional Qwen2 Q, K, V biases.
        for (size_t t = 0; t < count; ++t) {
            add_bias(q_batch.data() + t * q_dim, layer.bq, q_dim);
            add_bias(k_batch.data() + t * kv_dim, layer.bk, kv_dim);
            add_bias(v_batch.data() + t * kv_dim, layer.bv, kv_dim);
        }

        // 4. Rotary position embeddings.
        for (size_t t = 0; t < count; ++t) {
            const int pos = static_cast<int>(start_pos + static_cast<uint32_t>(t));
            ops->rope(q_batch.data() + t * q_dim, n_heads, head_dim, pos, freqs, cfg.rope_neox);
            ops->rope(k_batch.data() + t * kv_dim, n_kv_heads, head_dim, pos, freqs, cfg.rope_neox);
        }

        // 5. Store K/V in cache.
        for (size_t t = 0; t < count; ++t) {
            const uint32_t pos = start_pos + static_cast<uint32_t>(t);
            kv.store(l, pos, k_batch.data() + t * kv_dim, v_batch.data() + t * kv_dim);
        }

        // 6. Causal attention (parallelized across heads on long contexts).
        const bool par_attn = (pool && pool->size() > 1 && n_heads >= 4 &&
                               static_cast<int>(start_pos + count) >= 128);
        for (size_t t = 0; t < count; ++t) {
            const int t_seq = static_cast<int>(start_pos + static_cast<uint32_t>(t) + 1);
            if (kv.kv_type() == KvType::Q8) {
                attention_q8(kv, l, q_batch.data() + t * q_dim,
                             attn_batch.data() + t * q_dim, attn_scores.data(),
                             k.data(), v.data(), n_heads, n_kv_heads, head_dim,
                             t_seq, attn_scale);
            } else if (par_attn && t_seq >= 128) {
                pool->parallel_for(n_heads, [&](int h0, int h1) {
                    AttnArgs args{};
                    args.q = q_batch.data() + t * q_dim;
                    args.k_cache = kv.k_layer(l);
                    args.v_cache = kv.v_layer(l);
                    args.out = attn_batch.data() + t * q_dim;
                    args.scores = attn_scores.data() + static_cast<size_t>(h0) * static_cast<size_t>(max_ctx);
                    args.n_heads = n_heads;
                    args.n_kv_heads = n_kv_heads;
                    args.head_dim = head_dim;
                    args.seq_len = t_seq;
                    args.max_ctx = max_ctx;
                    args.scale = attn_scale;
                    ops->attention(&args, h0, h1);
                });
            } else {
                AttnArgs args{};
                args.q = q_batch.data() + t * q_dim;
                args.k_cache = kv.k_layer(l);
                args.v_cache = kv.v_layer(l);
                args.out = attn_batch.data() + t * q_dim;
                args.scores = attn_scores.data();
                args.n_heads = n_heads;
                args.n_kv_heads = n_kv_heads;
                args.head_dim = head_dim;
                args.seq_len = t_seq;
                args.max_ctx = max_ctx;
                args.scale = attn_scale;
                ops->attention(&args, 0, n_heads);
            }
        }

        // 7. Output projection + optional Gemma2 post-norm + residual.
        for (size_t t = 0; t < count; ++t) {
            float* xb2_t = xb2_batch.data() + t * embd_sz;
            float* x_t = x_batch.data() + t * embd_sz;
            matmul_q8_par(&layer.wo, attn_batch.data() + t * q_dim, xb2_t);
            if (layer.post_attn_norm.data != nullptr) {
                ops->rms_norm(xb2_t, static_cast<const float*>(layer.post_attn_norm.data),
                              cfg.rms_eps, xb2_t, n_embd);
            }
            for (int i = 0; i < n_embd; ++i) {
                x_t[static_cast<size_t>(i)] += xb2_t[static_cast<size_t>(i)];
            }
        }

        // 8. FFN RMSNorm.
        const float* ffn_norm_w = static_cast<const float*>(layer.ffn_norm.data);
        for (size_t t = 0; t < count; ++t) {
            ops->rms_norm(x_batch.data() + t * embd_sz, ffn_norm_w,
                          cfg.rms_eps, xb_batch.data() + t * embd_sz, n_embd);
        }

        // 9. Gate and Up projections.
        {
            const bool g_q8 = can_q8_embd && layer.w_gate.type != TensorType::F32;
            const bool u_q8 = can_q8_embd && layer.w_up.type != TensorType::F32;
            const int n_g = static_cast<int>(layer.w_gate.rows);
            const int n_u = static_cast<int>(layer.w_up.rows);
            const int gu_rows = n_g + n_u;
            const bool use_par = (pool && pool->size() > 1 && gu_rows >= 64);
            for (size_t t = 0; t < count; ++t) {
                const float* xb_t = xb_batch.data() + t * embd_sz;
                float* g_t = gate_batch.data() + t * ff_sz;
                float* u_t = up_batch.data() + t * ff_sz;
                if (g_q8 || u_q8) {
                    ops->quantize_q8(xb_t, x_q8.data(), cfg.n_embd);
                }
                if (use_par) {
                    pool->parallel_for(gu_rows, [&](int i0, int i1) {
                        run_range(&layer.w_gate, g_q8, xb_t, g_t, std::max(i0, 0), std::min(i1, n_g));
                        run_range(&layer.w_up, u_q8, xb_t, u_t, std::max(i0 - n_g, 0), std::min(i1 - n_g, n_u));
                    });
                } else {
                    run_range(&layer.w_gate, g_q8, xb_t, g_t, 0, n_g);
                    run_range(&layer.w_up, u_q8, xb_t, u_t, 0, n_u);
                }
            }
        }

        // 10. SwiGLU (Llama/Qwen2) or GeGLU (Gemma) activation.
        for (size_t t = 0; t < count; ++t) {
            float* g_t = gate_batch.data() + t * ff_sz;
            const float* u_t = up_batch.data() + t * ff_sz;
            if (is_gemma) {
                gelu_mul(g_t, u_t, g_t, n_ff);
            } else {
                ops->silu_mul(g_t, u_t, g_t, n_ff);
            }
        }

        // 11. Down projection + optional Gemma2 post-norm + residual.
        for (size_t t = 0; t < count; ++t) {
            float* xb2_t = xb2_batch.data() + t * embd_sz;
            float* x_t = x_batch.data() + t * embd_sz;
            matmul_q8_par(&layer.w_down, gate_batch.data() + t * ff_sz, xb2_t);
            if (layer.post_ffn_norm.data != nullptr) {
                ops->rms_norm(xb2_t, static_cast<const float*>(layer.post_ffn_norm.data),
                              cfg.rms_eps, xb2_t, n_embd);
            }
            for (int i = 0; i < n_embd; ++i) {
                x_t[static_cast<size_t>(i)] += xb2_t[static_cast<size_t>(i)];
            }
        }
    }

    // Final RMSNorm and logits projection only for the last token of the batch.
    const float* x_last = x_batch.data() + (count - 1) * embd_sz;
    ops->rms_norm(x_last, static_cast<const float*>(model->output_norm.data),
                  cfg.rms_eps, xb.data(), n_embd);
    matmul_q8_par(&model->output, xb.data(), logits.data());
    if (cfg.final_logit_softcap > 0.0f && params.temperature > 0.0f) {
        const float cap = cfg.final_logit_softcap;
        const float inv_cap = 1.0f / cap;
        for (uint32_t i = 0; i < cfg.vocab_size; ++i) {
            logits[i] = cap * std::tanh(logits[i] * inv_cap);
        }
    }
}

eng_status Session::generate(const char* prompt, eng_token_cb cb, void* user, std::string& err) {
    if (prompt == nullptr) {
        err = "prompt is null";
        return ENG_BAD_ARG;
    }

    cancelled.store(false, std::memory_order_relaxed);
    kv.reset();

    const std::vector<uint32_t> prompt_tokens = model->tokenizer.encode(prompt, model->cfg.add_bos);
    if (prompt_tokens.empty()) {
        err = "prompt produced no tokens";
        return ENG_BAD_ARG;
    }
    if (prompt_tokens.size() >= kv.max_ctx()) {
        err = "prompt exceeds context length";
        return ENG_CONTEXT_FULL;
    }

    // Key the in-memory prefix cache on the model handle and context size (F16 KV only).
    const bool use_prefix_cache = (kv.kv_type() == KvType::F16);
    const uint64_t model_key = reinterpret_cast<uintptr_t>(model);
    size_t start_pos = use_prefix_cache
        ? prefix_cache.match_prefix(model_key, kv.max_ctx(), prompt_tokens)
        : 0;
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

    // Prefill remaining prompt tokens in batches.
    constexpr size_t kPrefillBatch = 32;
    for (size_t i = start_pos; i < prompt_tokens.size(); ) {
        if (cancelled.load(std::memory_order_relaxed)) {
            err = "generation cancelled";
            return ENG_CANCELLED;
        }
        const size_t chunk = std::min(kPrefillBatch, prompt_tokens.size() - i);
        forward_batch(prompt_tokens.data() + i, chunk, static_cast<uint32_t>(i));
        i += chunk;
    }

    uint32_t pos = static_cast<uint32_t>(prompt_tokens.size());
    kv.set_pos(pos);

    // Save prompt prefix state so repeated prompts skip prefill.
    if (use_prefix_cache) {
        prefix_cache.save(model_key, kv.max_ctx(), prompt_tokens, kv, logits);
    }

    history = prompt_tokens;
    const bool use_draft = (!use_json && params.draft_max > 0 && params.temperature <= 0.0f);
    drafter.reset(use_draft ? params.draft_max : 0);

    if (use_json) {
        json_grammar.reset();
    }

    const uint32_t eos_id = model->tokenizer.eos_id();
    auto is_stop_token = [&](uint32_t tok) -> bool {
        if (tok == eos_id) {
            return true;
        }
        const std::string piece = model->tokenizer.decode_token(tok);
        return piece == "<end_of_turn>" || piece == "<|im_end|>" || piece == "<|eot_id|>";
    };
    std::string utf8_buf;
    std::vector<uint32_t> json_indices;

    auto pick_next_token = [&](uint32_t candidate) -> uint32_t {
        if (!use_json) {
            return candidate;
        }
        if (candidate != eos_id && json_grammar.can_append(model->tokenizer.decode_token(candidate))) {
            return candidate;
        }
        const uint32_t vocab_size = model->cfg.vocab_size;
        const size_t k_top = std::min<size_t>(64, vocab_size);
        if (json_indices.size() != vocab_size) {
            json_indices.resize(vocab_size);
        }
        std::iota(json_indices.begin(), json_indices.end(), 0u);
        std::partial_sort(json_indices.begin(),
                          json_indices.begin() + static_cast<ptrdiff_t>(k_top),
                          json_indices.end(),
                          [&](uint32_t a, uint32_t b) {
                              return logits[a] > logits[b];
                          });
        for (size_t i = 0; i < k_top; ++i) {
            const uint32_t tok = json_indices[i];
            if (tok == eos_id) {
                continue;
            }
            if (json_grammar.can_append(model->tokenizer.decode_token(tok))) {
                return tok;
            }
        }
        return candidate;
    };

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

        const uint32_t next = pick_next_token(sampler.sample(logits.data(), model->cfg.vocab_size));
        if (is_stop_token(next)) {
            break;
        }
        if (!emit_token(next)) {
            return ENG_CANCELLED;
        }
        if (use_json) {
            json_grammar.accept(model->tokenizer.decode_token(next));
        }
        history.push_back(next);
        ++step;

        if (use_json && json_grammar.is_complete()) {
            break;
        }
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
