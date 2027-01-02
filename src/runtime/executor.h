#pragma once

#include "model/model.h"
#include "ops/pass.h"
#include "runtime/state.h"
#include "runtime/thread_pool.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace eng {

struct ExecParams {
    uint32_t n_ctx = 0;     // 0: what the model was trained for, at most 8192
    uint32_t n_threads = 1;
    uint32_t n_batch = 32;  // tokens evaluated together
    KvType kv = KvType::F16;
    const BackendOps* backend = nullptr; // nullptr: the model's
    bool float_input = false;            // do not round matmul inputs to int8
    int min_work = 1 << 15;              // see PassContext
};

enum class Logits { None, Last, All };

// Runs a model over one sequence. Prefill and decode are the same code with different batch sizes.
class Executor {
public:
    [[gnu::cold]] bool init(const Model& model, const ExecParams& params, std::string& err);

    // Appends n tokens to the sequence, in batches. Returns false, with nothing done, if a token is not in
    // the vocabulary or the context would overflow. Does not allocate, except for Logits::All with more
    // tokens than ever before.
    bool eval(const uint32_t* tokens, size_t n, Logits want);

    // While *flag is true, eval stops within a layer's time and returns false. The sequence may be empty then.
    void set_interrupt(const std::atomic<bool>* flag) { interrupt_ = flag; }

    // Logits of the last eval: one row of n_vocab for Last, one per token for All.
    const float* logits(size_t row = 0) const { return logits_.data() + row * model_->hp.n_vocab; }
    uint32_t n_vocab() const { return model_->hp.n_vocab; }

    // The final c * tanh(logit / c) of some models does not change their order; greedy callers can skip it.
    void set_logit_cap(bool on) { logit_cap_ = on; }

    // Promises that only the largest logit of each token matters. The others may then be -infinity, which
    // saves reading almost half of an output matrix in Q8_0 and almost a third of one in Q6_K. The largest
    // one is the same to the bit, and so are all that equal it. Every logit is computed while the cap above
    // applies, and with Q6_K for more than 3 tokens at once.
    void set_best_only(bool on) { best_only_ = on; }

    State& state() { return state_; }
    const ExecParams& params() const { return params_; }

private:
    struct Batch {
        const uint32_t* tokens;
        int first_logit; // logits are wanted for tokens [first_logit, n)
        float* logits;
    };

    struct Rope {
        std::vector<float> freqs; // radians per position
        float magnitude;
        float* cos; // of the current batch, [n_batch][n_rot / 2]
        float* sin;
    };

    void run(Worker& w, const Batch& b);
    void best_logits(Pass& p, const Input& in, float* logits);
    int group_logits(const Q8Act* x, int row, float* out) const;
    float promising_logit(const Q8Act* x, const float* limits) const;
    void finish_logits(float* logits, size_t n) const;

    const Model* model_ = nullptr;
    ExecParams params_;
    PassContext ctx_;
    State state_;
    std::unique_ptr<ThreadPool> pool_;
    std::unique_ptr<uint8_t[]> memory_; // everything below except the logits
    std::vector<Rope> ropes_;           // same order as Hparams::rope
    std::vector<RopeAngles> angles_;
    std::vector<float> logits_;
    bool logit_cap_ = true;
    bool best_only_ = false;
    Slack* slack_ = nullptr; // for best_logits(): [n_batch][n_embd / 32], nullptr if the output matrix has no limits
    float* floor_ = nullptr; // [n_batch], a logit that the best one of a token cannot be below
    const std::atomic<bool>* interrupt_ = nullptr;
    bool stop_ = false; // what all threads agreed on
};

} // namespace eng
