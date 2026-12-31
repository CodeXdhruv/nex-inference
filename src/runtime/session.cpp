#include "runtime/session.h"

#include <algorithm>
#include <numeric>

namespace eng {

namespace {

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
    model = m;
    params = p;
    use_json = (p.json_mode != 0);

    ExecParams ep;
    ep.n_ctx = p.n_ctx;
    ep.n_threads = p.n_threads;
    ep.kv = (p.kv_type == 1) ? KvType::Q8 : KvType::F16;
#if defined(ENG_ENABLE_METAL)
    if (p.use_gpu != 0) {
        const BackendOps* metal = metal_backend();
        if (metal != nullptr && metal->supported != nullptr && metal->supported() != 0) {
            ep.backend = metal;
        }
    }
#endif
    if (!exec.init(*m, ep, err)) {
        return false;
    }
    params.n_ctx = exec.params().n_ctx;
    SamplerParams sp{};
    sp.temperature = p.temperature;
    sp.top_k = p.top_k;
    sp.top_p = p.top_p;
    sp.min_p = p.min_p;
    sp.repeat_penalty = p.repeat_penalty;
    sp.repeat_last_n = p.repeat_last_n;
    sp.seed = p.seed;
    sampler = Sampler(sp);
    exec.set_logit_cap(!sampler.greedy() || p.repeat_penalty != 1.0f);

    drafter.reset(p.draft_max);
    prefix_cache.clear();
    history.clear();
    history.reserve(params.n_ctx);
    draft_buf.clear();
    draft_buf.reserve(std::max<uint32_t>(p.draft_max, 1));

    cancelled.store(false, std::memory_order_relaxed);
    return true;
}

eng_status Session::eval(const uint32_t* tokens, size_t n, std::string& err) {
    for (size_t i = 0; i < n;) {
        if (cancelled.load(std::memory_order_relaxed)) {
            err = "generation cancelled";
            return ENG_CANCELLED;
        }
        const size_t count = std::min<size_t>(exec.params().n_batch, n - i);
        if (!exec.eval(tokens + i, count, i + count == n ? Logits::Last : Logits::None)) {
            err = "context full";
            return ENG_CONTEXT_FULL;
        }
        i += count;
    }
    logits = exec.logits();
    return ENG_OK;
}

eng_status Session::generate(const char* prompt, eng_token_cb cb, void* user, std::string& err) {
    if (prompt == nullptr) {
        err = "prompt is null";
        return ENG_BAD_ARG;
    }

    cancelled.store(false, std::memory_order_relaxed);

    const std::vector<uint32_t> prompt_tokens = model->tokenizer.encode(prompt, model->tokenizer.add_bos());
    if (prompt_tokens.empty()) {
        err = "prompt produced no tokens";
        return ENG_BAD_ARG;
    }
    if (prompt_tokens.size() >= params.n_ctx) {
        err = "prompt exceeds context length";
        return ENG_CONTEXT_FULL;
    }

    // Continue from the longest prefix of the prompt that the cache can restore. Unless the cache holds exactly
    // this prompt, at least the last token must be evaluated to get its logits.
    State& state = exec.state();
    const uint64_t model_key = reinterpret_cast<uintptr_t>(model);
    size_t done = prefix_cache.match_prefix(model_key, params.n_ctx, prompt_tokens);
    if (done == prompt_tokens.size() && done != prefix_cache.size()) {
        --done;
    }
    if (done == 0 || !prefix_cache.restore(done, state, cached_logits)) {
        state.reset();
        done = 0;
    }
    logits = cached_logits.data();
    if (done < prompt_tokens.size()) {
        const eng_status st = eval(prompt_tokens.data() + done, prompt_tokens.size() - done, err);
        if (st != ENG_OK) {
            return st;
        }
        prefix_cache.save(model_key, params.n_ctx, prompt_tokens, state, logits, exec.n_vocab());
    }

    history = prompt_tokens;
    sampler.restart();
    const bool use_draft = (!use_json && params.draft_max > 0 && params.temperature <= 0.0f);
    drafter.reset(use_draft ? params.draft_max : 0);

    if (use_json) {
        json_grammar.reset();
    }

    const uint32_t eos_id = model->tokenizer.eos_id();
    std::string utf8_buf;
    std::vector<uint32_t> json_indices;

    auto pick_next_token = [&](uint32_t candidate) -> uint32_t {
        if (!use_json || candidate == Sampler::kNone) {
            return candidate;
        }
        if (candidate != eos_id && json_grammar.can_append(model->tokenizer.decode_token(candidate))) {
            return candidate;
        }
        const uint32_t vocab_size = exec.n_vocab();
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

        const uint32_t next = pick_next_token(sampler.sample(logits, exec.n_vocab(), history));
        if (next == Sampler::kNone) {
            err = "the model computed no usable logits";
            return ENG_BAD_MODEL;
        }
        if (model->tokenizer.is_end(next)) {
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
        if (state.pos() + 1 >= params.n_ctx) {
            err = "context full";
            return ENG_CONTEXT_FULL;
        }
        if (const eng_status st = eval(&next, 1, err); st != ENG_OK) {
            return st;
        }

        // Optional greedy n-gram drafting: verify proposed tokens one by one while they match.
        if (use_draft && drafter.enabled()) {
            drafter.propose(history, draft_buf);
            if (!draft_buf.empty()) {
                size_t accepted = 0;
                for (size_t d = 0; d < draft_buf.size() && step < params.max_tokens; ++d) {
                    const uint32_t model_tok = sampler.sample(logits, exec.n_vocab(), history);
                    if (model_tok != draft_buf[d] || model_tok == eos_id) {
                        break;
                    }
                    if (!emit_token(model_tok)) {
                        return ENG_CANCELLED;
                    }
                    history.push_back(model_tok);
                    ++accepted;
                    ++step;
                    if (step >= params.max_tokens || state.pos() + 1 >= params.n_ctx) {
                        break;
                    }
                    if (const eng_status st = eval(&model_tok, 1, err); st != ENG_OK) {
                        return st;
                    }
                }
                drafter.record_result(draft_buf.size(), accepted);
            }
        }
    }

    return ENG_OK;
}

} // namespace eng
