#pragma once

#include "engine.h"
#include "model/model.h"
#include "runtime/drafter.h"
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
    eng_params params{};
    KvCache kv;
    PrefixCache prefix_cache;
    NgramDrafter drafter{0, 3};
    Sampler sampler{SamplerParams{}};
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

    bool init(const Model* m, const eng_params& p, std::string& err);
    void forward_token(uint32_t token, uint32_t pos);
    eng_status generate(const char* prompt, eng_token_cb cb, void* user, std::string& err);
};

} // namespace eng
