#pragma once

#include "engine.h"
#include "model/model.h"
#include "runtime/drafter.h"
#include "runtime/json_grammar.h"
#include "runtime/kv_cache.h"
#include "runtime/prefix_cache.h"
#include "runtime/sampler.h"
#include "runtime/thread_pool.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace eng {

struct Session {
    const Model* model = nullptr;
    const BackendOps* backend = nullptr;
    eng_params params{};
    KvCache kv;
    PrefixCache prefix_cache;
    NgramDrafter drafter{0, 3};
    Sampler sampler{SamplerParams{}};
    JsonGrammar json_grammar;
    bool use_json = false;
    std::unique_ptr<ThreadPool> pool;
    std::atomic<bool> cancelled{false};

    // Pre-allocated scratch buffers (zero allocations during decode).
    std::vector<float> x;
    std::vector<float> xb;
    std::vector<float> xb2;
    std::vector<float> q;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> attn_out;
    std::vector<float> attn_scores;
    std::vector<float> gate;
    std::vector<float> up;
    std::vector<float> logits;
    std::vector<Q8Act> x_q8;
    std::vector<uint32_t> history;
    std::vector<uint32_t> draft_buf;

    // Pre-allocated batch scratch buffers for prompt prefill.
    std::vector<float> x_batch;
    std::vector<float> xb_batch;
    std::vector<float> xb2_batch;
    std::vector<float> q_batch;
    std::vector<float> k_batch;
    std::vector<float> v_batch;
    std::vector<float> attn_batch;
    std::vector<float> gate_batch;
    std::vector<float> up_batch;

    bool init(const Model* m, const eng_params& p, std::string& err);
    void forward_token(uint32_t token, uint32_t pos);
    void forward_batch(const uint32_t* tokens, size_t count, uint32_t start_pos);
    eng_status generate(const char* prompt, eng_token_cb cb, void* user, std::string& err);
};

} // namespace eng
