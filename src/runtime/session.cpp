#include "runtime/session.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace eng {

namespace {

constexpr size_t kWorthKeeping = 64; // tokens of a prompt; fewer are evaluated again
constexpr size_t kMaxTurnStart = 64; // tokens of a chat template between two messages

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Length of the longest start of s[0, n) that does not end inside a UTF-8 character.
size_t complete_utf8(const std::string& s, size_t n) {
    for (size_t back = 1; back <= std::min<size_t>(n, 3); ++back) {
        const auto c = static_cast<uint8_t>(s[n - back]);
        if (c >= 0xC0) { // the first byte of a character
            const size_t length = c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
            return back < length ? n - back : n;
        }
        if (c < 0x80) {
            break;
        }
    }
    return n;
}

// Text on its way to the caller.
struct Output {
    eng_token_cb cb;
    void* user;
    std::string held; // not given out yet
    bool refused = false;

    void give(size_t n) {
        if (n != 0 && cb != nullptr && !refused) {
            refused = cb(held.data(), n, user) != 0;
        }
        held.erase(0, n);
    }

    // Gives out what cannot be the start of a stop string. Returns true if there was a whole one.
    bool add(const std::string& piece, const std::vector<std::string>& stops) {
        held += piece;
        size_t end = std::string::npos;
        size_t maybe = 0; // bytes at the end that a stop string starts with
        for (const std::string& s : stops) {
            end = std::min(end, held.find(s));
            size_t n = std::min(s.size() - 1, held.size());
            while (n > maybe && held.compare(held.size() - n, n, s, 0, n) != 0) {
                --n;
            }
            maybe = std::max(maybe, n);
        }
        if (end != std::string::npos) {
            held.resize(end);
            return true;
        }
        give(complete_utf8(held, held.size() - maybe));
        return false;
    }
};

// What the states of a session depend on, besides the text. The file is identified by its size and 64 of its pages.
uint64_t cache_key(const Model& m, const ExecParams& p) {
    const uint64_t numbers[] = {m.file.size, p.n_ctx, static_cast<uint64_t>(p.kv)};
    uint64_t h = checksum(1, numbers, sizeof(numbers));
    h = checksum(h, p.backend->name, std::strlen(p.backend->name));
    const size_t step = m.file.size / 64 + 1;
    for (size_t at = 0; at < m.file.size; at += step) {
        h = checksum(h, m.file.data + at, std::min<size_t>(4096, m.file.size - at));
    }
    return h;
}

} // namespace

bool Session::init(const Model* m, const eng_params& p, std::string& err) {
    model_ = m;
    ExecParams ep;
    ep.n_ctx = p.n_ctx;
    ep.n_threads = p.n_threads;
    ep.kv = p.kv_type == 1 ? KvType::Q8 : KvType::F16;
#if defined(ENG_ENABLE_METAL)
    if (p.use_gpu != 0) {
        const BackendOps* metal = metal_backend();
        if (metal != nullptr && metal->supported != nullptr && metal->supported() != 0) {
            ep.backend = metal;
        }
    }
#endif
    params_ = p;
    if (!set_params(p, err) || !exec_.init(*m, ep, err)) {
        return false;
    }
    exec_.set_interrupt(&cancelled_);
    cache_.set_cut(exec_.state().keeps_all());
    live_.reserve(exec_.params().n_ctx);
    if (p.cache_file != nullptr && p.cache_file[0] != '\0') {
        cache_path_ = p.cache_file;
        cache_.load_file(cache_path_.c_str(), cache_key(*m, exec_.params()), exec_.n_vocab()); // or start without
    }
    if (p.n_ctx > exec_.params().n_ctx) {
        err = std::to_string(exec_.params().n_ctx);
        err += " tokens of context are the most that the model allows";
    }
    if (p.use_gpu != 0 && ep.backend == nullptr) {
        err += err.empty() ? "no GPU to use" : "; no GPU to use";
    }
    return true;
}

bool Session::set_params(const eng_params& p, std::string& err) {
    if (running_) {
        err = "the session is generating";
        return false;
    }
    if ((p.n_ctx != params_.n_ctx && p.n_ctx != exec_.params().n_ctx) || p.n_threads != params_.n_threads ||
        p.use_gpu != params_.use_gpu || p.kv_type != params_.kv_type) {
        err = "n_ctx, n_threads, use_gpu and kv_type of a session cannot change";
        return false;
    }
    if (!std::isfinite(p.temperature) || !(p.top_p >= 0.0f) || !(p.min_p >= 0.0f && p.min_p <= 1.0f) ||
        !(p.repeat_penalty > 0.0f && std::isfinite(p.repeat_penalty))) {
        err = "temperature, top_p, min_p or repeat_penalty is out of range";
        return false;
    }
    if (p.json_mode > 2) {
        err = "json_mode must be 0, 1 or 2";
        return false;
    }
    if (p.n_stop != 0 && (p.stop == nullptr || std::find(p.stop, p.stop + p.n_stop, nullptr) != p.stop + p.n_stop)) {
        err = "a stop string is null";
        return false;
    }
    const uint32_t n_ctx = params_.n_ctx;
    params_ = p;
    params_.n_ctx = n_ctx;
    params_.stop = nullptr;
    params_.cache_file = nullptr;
    stops_.clear();
    for (uint32_t i = 0; i < p.n_stop; ++i) {
        if (p.stop[i][0] != '\0') {
            stops_.emplace_back(p.stop[i]);
        }
    }
    SamplerParams s;
    s.temperature = p.temperature;
    s.top_k = p.top_k;
    s.top_p = p.top_p;
    s.min_p = p.min_p;
    s.repeat_penalty = p.repeat_penalty;
    s.repeat_last_n = p.repeat_last_n;
    s.seed = p.seed;
    sampler_ = Sampler(s);
    const bool best_only = sampler_.greedy() && p.repeat_penalty == 1.0f;
    exec_.set_logit_cap(!best_only);
    exec_.set_best_only(best_only && p.json_mode == 0);
    cache_.set_limit(static_cast<size_t>(p.cache_mb) << 20);
    return true;
}

// Appends tokens to the state. If it fails, live_ still says what the state holds.
eng_status Session::eval(const uint32_t* tokens, size_t n, Logits want) {
    State& state = exec_.state();
    for (size_t i = 0; i < n;) {
        const size_t count = want == Logits::All ? n : std::min<size_t>(exec_.params().n_batch, n - i);
        const bool last = i + count == n;
        if (cancelled_.load(std::memory_order_relaxed) || !exec_.eval(tokens + i, count, last ? want : Logits::None)) {
            live_.resize(state.pos());
            return cancelled_.load(std::memory_order_relaxed) ? ENG_CANCELLED : ENG_CONTEXT_FULL;
        }
        live_.insert(live_.end(), tokens + i, tokens + i + count);
        i += count;
        // Learn how far this kind of state can go back.
        size_t undo = std::min<size_t>(Drafter::kMaxDraft, state.pos() - 1);
        while (undo > undo_ && !state.can_truncate(state.pos() - static_cast<uint32_t>(undo))) {
            --undo;
        }
        undo_ = std::max(undo_, undo);
    }
    return ENG_OK;
}

// Makes the state hold the first tokens of `text`, as many as can be had without evaluating, at most `limit`.
size_t Session::reuse(const std::vector<uint32_t>& text, size_t limit) {
    State& state = exec_.state();
    const size_t same = common_prefix(live_, text, limit);
    const size_t keep = state.can_truncate(static_cast<uint32_t>(same)) ? same : 0;
    const size_t cached = cache_.find(text, limit);
    if (live_prompt_ >= same + kWorthKeeping) { // another conversation, which may go on later
        cache_.put(live_, state);
    }
    size_t done = keep;
    if (cached > keep) {
        done = cache_.restore(text, limit, state);
    } else if (keep == 0) {
        state.reset();
    } else {
        state.truncate(static_cast<uint32_t>(keep));
    }
    live_.assign(text.begin(), text.begin() + static_cast<std::ptrdiff_t>(done));
    return done;
}

// Takes back everything after the first n tokens of the text.
eng_status Session::rewind(size_t n) {
    if (exec_.state().truncate(static_cast<uint32_t>(n))) {
        live_.resize(n);
        return ENG_OK;
    }
    refused_ = true;
    const size_t done = reuse(text_, n);
    return eval(text_.data() + done, n - done, Logits::None);
}

// The place up to which the next prompt of this conversation will probably be the same: the end of the last
// message. How the answer starts often looks different once it is part of the history.
size_t Session::turn_start(const std::vector<uint32_t>& prompt) const {
    const size_t last = prompt.size() - 1;
    for (size_t n = last; n > 0 && n + kMaxTurnStart > last; --n) {
        if (model_->tokenizer.is_end(prompt[n - 1])) {
            return n;
        }
    }
    return last;
}

eng_status Session::prefill(const std::vector<uint32_t>& prompt) {
    // The logits after the last token are not kept anywhere, so that one is always evaluated.
    size_t done = reuse(prompt, prompt.size() - 1);
    stats_.cached_tokens = static_cast<uint32_t>(done);
    live_prompt_ = prompt.size();
    const double t0 = now();
    const size_t first = done;
    if (!exec_.state().keeps_all()) {
        // This state cannot be cut later, so keep it at the place where it will be needed.
        if (const size_t mark = turn_start(prompt); mark > done) {
            if (const eng_status st = eval(prompt.data() + done, mark - done, Logits::None); st != ENG_OK) {
                return st;
            }
            cache_.put(live_, exec_.state());
            done = mark;
        }
    }
    const eng_status st = eval(prompt.data() + done, prompt.size() - done, Logits::Last);
    if (st == ENG_OK && prompt.size() - first >= 16) {
        drafter_.record_prefill(prompt.size() - first, now() - t0);
    }
    return st;
}

uint32_t Session::pick(const float* logits) {
    const uint32_t token = sampler_.sample(logits, exec_.n_vocab(), text_);
    if (params_.json_mode == 0 || token == Sampler::kNone) {
        return token;
    }
    json_->prepare();
    return json_->allows(token) ? token : sampler_.sample(logits, exec_.n_vocab(), text_, json_.get());
}

// Fills draft_ with tokens to check together with the next one.
void Session::guess() {
    draft_.clear();
    size_t most = refused_ ? 0 : std::min<size_t>(params_.draft_max, undo_);
    most = std::min<size_t>(most, exec_.params().n_ctx - exec_.state().pos() - 1);
    if (params_.max_tokens != 0) {
        most = std::min<size_t>(most, params_.max_tokens - stats_.generated_tokens - 1);
    }
    if (most != 0) {
        drafter_.guess(most, params_.draft_max == ENG_DRAFT_AUTO, draft_);
    }
    const auto end = std::find_if(draft_.begin(), draft_.end(), [&](uint32_t t) { return model_->tokenizer.is_end(t); });
    draft_.erase(end, draft_.end()); // nothing after that would be used
    stats_.drafted_tokens += static_cast<uint32_t>(draft_.size());
}

eng_status Session::decode(eng_token_cb cb, void* user, std::string& err) {
    const Tokenizer& tokenizer = model_->tokenizer;
    const bool json = params_.json_mode != 0;
    Output out{cb, user, {}};
    JsonGrammar closer;    // at the last place where the text could be closed;
    bool closable = false; // text up to there is given out, the rest is held
    std::vector<uint32_t> batch;
    double seconds = 0.0; // of the last pass
    size_t row = 0;       // the next logits are those after draft_[row - 1]
    draft_.clear();

    for (;;) {
        if (cancelled_.load(std::memory_order_relaxed)) {
            return ENG_CANCELLED;
        }
        const uint32_t token = pick(exec_.logits(row));
        if (token == Sampler::kNone && !json) {
            err = "the model computed no usable logits";
            return ENG_BAD_MODEL;
        }
        if (token == Sampler::kNone || tokenizer.is_end(token)) {
            stats_.finish = ENG_FINISH_STOP;
            break;
        }
        const bool guessed = row < draft_.size() && draft_[row] == token;
        text_.push_back(token);
        ++stats_.generated_tokens;
        stats_.accepted_tokens += guessed;
        if (params_.draft_max != 0) {
            drafter_.add(token, true);
        }

        const std::string piece = tokenizer.decode_token(token);
        if (json) {
            JsonGrammar g = json_->grammar();
            size_t safe = 0;
            const auto try_close = [&] {
                if (g.can_close()) {
                    closer = g;
                    closable = true;
                    safe = out.held.size();
                }
            };
            for (char c : piece) {
                if (c == ',') { // only now a number before it is known to be whole
                    g.end_number();
                    try_close();
                }
                g.advance(c);
                out.held += c;
                try_close();
            }
            json_->set(g);
            out.give(safe);
        }
        if (json ? json_->grammar().is_done() : out.add(piece, stops_)) {
            stats_.finish = ENG_FINISH_STOP;
            break;
        }
        if (out.refused) {
            return ENG_CANCELLED;
        }
        if (stats_.generated_tokens == params_.max_tokens) {
            stats_.finish = ENG_FINISH_LENGTH;
            break;
        }
        if (guessed) {
            ++row; // the pass that checked the guess has these logits already
            continue;
        }

        if (!batch.empty()) {
            drafter_.record_pass(batch.size(), seconds, row + 1);
        }
        if (const eng_status st = rewind(text_.size() - 1); st != ENG_OK) {
            return st;
        }
        if (exec_.state().pos() == exec_.params().n_ctx) {
            stats_.finish = ENG_FINISH_CONTEXT;
            break;
        }
        guess();
        batch.assign(1, token);
        batch.insert(batch.end(), draft_.begin(), draft_.end());
        const double t0 = now();
        if (const eng_status st = eval(batch.data(), batch.size(), draft_.empty() ? Logits::Last : Logits::All); st != ENG_OK) {
            return st;
        }
        seconds = now() - t0;
        ++passes_;
        row = 0;
    }

    if (json && !json_->grammar().is_complete()) {
        if (closable) {
            out.held = closer.closing(); // drops half a key, number or word
        } else {
            out.held += json_->grammar().closing();
        }
    }
    out.give(complete_utf8(out.held, out.held.size()));
    return out.refused ? ENG_CANCELLED : ENG_OK;
}

eng_status Session::run(const char* prompt, eng_token_cb cb, void* user, std::string& err) {
    std::vector<uint32_t> tokens = model_->tokenizer.encode(prompt, model_->tokenizer.add_bos());
    stats_.prompt_tokens = static_cast<uint32_t>(tokens.size());
    if (tokens.empty()) {
        err = "prompt produced no tokens";
        return ENG_BAD_ARG;
    }
    if (tokens.size() >= exec_.params().n_ctx) {
        err = "the prompt has " + std::to_string(tokens.size()) + " tokens, too many for a context of " +
              std::to_string(exec_.params().n_ctx);
        return ENG_CONTEXT_FULL;
    }
    text_ = std::move(tokens);
    sampler_.restart();
    if (params_.json_mode != 0) {
        if (json_ == nullptr) {
            json_ = std::make_unique<JsonFilter>(model_->tokenizer);
        }
        json_->restart(params_.json_mode == 2);
    }
    if (params_.draft_max != 0) {
        drafter_.restart(exec_.params().n_ctx);
        for (uint32_t t : text_) {
            drafter_.add(t, false);
        }
    }

    const double t0 = now();
    eng_status st = prefill(text_);
    const double t1 = now();
    stats_.prefill_seconds = t1 - t0;
    if (st == ENG_OK) {
        st = decode(cb, user, err);
        stats_.decode_seconds = now() - t1;
    }
    // Take back a guess that was not looked at any more.
    const size_t right = common_prefix(live_, text_, live_.size());
    if (exec_.state().truncate(static_cast<uint32_t>(right))) {
        live_.resize(right);
    }
    live_prompt_ = std::min<size_t>(stats_.prompt_tokens, live_.size());
    return st;
}

eng_status Session::generate(const char* prompt, eng_token_cb cb, void* user, std::string& err) {
    if (running_.exchange(true)) {
        err = "the session is generating";
        return ENG_BAD_ARG;
    }
    struct Done {
        std::atomic<bool>& running;
        ~Done() { running = false; }
    } const done{running_};
    stats_ = eng_stats{};
    passes_ = 0;
    const eng_status st = run(prompt, cb, user, err);
    if (st == ENG_CANCELLED) {
        stats_.finish = ENG_FINISH_CANCELLED;
        err = "generation cancelled";
    }
    cancelled_.store(false, std::memory_order_relaxed); // it was meant for this call
    return st;
}

void Session::save_cache() {
    if (!cache_path_.empty() && !text_.empty()) {
        cache_.put(live_, exec_.state());
        cache_.save_file(cache_path_.c_str(), cache_key(*model_, exec_.params()));
    }
}

} // namespace eng
