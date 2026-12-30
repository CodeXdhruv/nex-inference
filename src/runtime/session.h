#pragma once

#include "engine.h"
#include "model/model.h"
#include "runtime/kv_cache.h"
#include "runtime/sampler.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace eng {

struct Session {
    const Model* model = nullptr;
    eng_params params{};
    KvCache kv;
    Sampler sampler{SamplerParams{}};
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

    bool init(const Model* m, const eng_params& p, std::string& err);
    void forward_token(uint32_t token, uint32_t pos);
    eng_status generate(const char* prompt, eng_token_cb cb, void* user, std::string& err);
};

} // namespace eng
