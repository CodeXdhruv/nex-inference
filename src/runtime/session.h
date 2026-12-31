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
struct Session {
    const Model* model = nullptr;
    eng_params params{};
    Executor exec;
    PrefixCache prefix_cache;
    NgramDrafter drafter{0, 3};
    Sampler sampler;
    std::unique_ptr<JsonFilter> json; // made when first needed
    bool use_json = false;
    std::atomic<bool> cancelled{false};

    const float* logits = nullptr; // after the last token
    std::vector<float> cached_logits;
    std::vector<uint32_t> history;
    std::vector<uint32_t> draft_buf;

    bool init(const Model* m, const eng_params& p, std::string& err);
    eng_status generate(const char* prompt, eng_token_cb cb, void* user, std::string& err);

private:
    // Evaluates tokens and points `logits` at those after the last one. Stops early when cancelled.
    eng_status eval(const uint32_t* tokens, size_t n, std::string& err);
};

} // namespace eng
