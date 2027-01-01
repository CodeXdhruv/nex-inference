#pragma once

#include "engine.h"
#include "model/model.h"
#include "runtime/drafter.h"
#include "runtime/executor.h"
#include "runtime/json_grammar.h"
#include "runtime/prefix_cache.h"
#include "runtime/sampler.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace eng {

// Generates text: tokenizer, executor, sampler, prefix cache and drafter put together.
class Session {
public:
    // Both return false with a message if the parameters make no sense.
    bool init(const Model* m, const eng_params& p, std::string& err);
    bool set_params(const eng_params& p, std::string& err);

    eng_status generate(const char* prompt, eng_token_cb cb, void* user, std::string& err);

    // Ends the running generate(), or the next one if none is running.
    void cancel() { cancelled_.store(true, std::memory_order_relaxed); }

    const eng_stats& stats() const { return stats_; }
    uint32_t passes() const { return passes_; } // forward passes after the prompt

    // Writes the cache file, if there is one and it would change.
    void save_cache();

private:
    eng_status run(const char* prompt, eng_token_cb cb, void* user, std::string& err);
    eng_status decode(eng_token_cb cb, void* user, std::string& err);
    eng_status eval(const uint32_t* tokens, size_t n, Logits want);
    eng_status prefill(const std::vector<uint32_t>& prompt);
    size_t reuse(const std::vector<uint32_t>& text, size_t limit);
    eng_status rewind(size_t n);
    size_t turn_start(const std::vector<uint32_t>& prompt) const;
    void guess();
    uint32_t pick(const float* logits);

    const Model* model_ = nullptr;
    eng_params params_{};  // as the caller gave them, but without pointers
    std::vector<std::string> stops_;
    Executor exec_;
    Sampler sampler_;
    Drafter drafter_;
    PrefixCache cache_;
    std::string cache_path_;
    std::unique_ptr<JsonFilter> json_; // made when first needed
    std::atomic<bool> cancelled_{false};
    std::atomic<bool> running_{false}; // generate(); callbacks cannot change what it is working with

    std::vector<uint32_t> text_; // prompt and answer
    std::vector<uint32_t> live_; // the tokens that the state holds; may end with a wrong guess
    size_t live_prompt_ = 0;     // how many of them were a prompt
    std::vector<uint32_t> draft_;
    size_t undo_ = 0;            // tokens of a batch that the state is known to be able to take back
    bool refused_ = false;       // it once could not, after all

    eng_stats stats_{};
    uint32_t passes_ = 0;
};

} // namespace eng
