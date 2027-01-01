// One forward pass as one of its threads sees it. All threads run the same code from the embedding to the
// logits; work is shared out inside each(). See Worker::each for the rules.
#pragma once

#include "ops/op.h"
#include "ops/rope.h"
#include "runtime/thread_pool.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>

namespace eng {

// Rows of a matrix are cut only at multiples of this, unless it is the last row. Every tile of a kernel and
// every activation block divides it.
constexpr int kRowAlign = 32;

// What all threads of a pass share. Filled in by the executor.
struct PassContext {
    const BackendOps* ops = nullptr;
    int n = 0;            // tokens in this batch
    uint32_t pos = 0;     // position of the first one
    int n_embd = 0;
    int min_work = 0;     // smallest piece worth handing to another thread, in multiply-adds
    bool int8 = false;    // matmuls may round their input to int8
    bool packed = false;  // repacked weights belong to this backend

    float residual_scale = 1.0f;
    float* x = nullptr;      // residual stream [n][n_embd]
    float* h = nullptr;      // its normalised copy [n][n_embd]
    float* kept = nullptr;   // a copy of x at the start of a layer, if some layer needs it
    Q8Act* hq = nullptr;     // the same rounded to int8
    float* branch = nullptr; // output of a block before its post norm [n][n_embd]
    const RopeAngles* ropes = nullptr;
    float* layer_inputs = nullptr; // see LayerInputs [n][values per token]

    uint8_t* shared = nullptr;
    size_t shared_size = 0;
    uint8_t* local = nullptr; // one part per thread
    size_t local_size = 0;    // of one part
};

class Pass {
public:
    Pass(const PassContext& c, Worker& w) : c_(c), w_(w) {}

    int threads() const { return w_.count(); }
    int n() const { return c_.n; }
    uint32_t pos() const { return c_.pos; }
    const BackendOps& ops() const { return *c_.ops; }
    const RopeAngles& rope(int id) const { return c_.ropes[id]; }
    const float* layer_inputs() const { return c_.layer_inputs; }
    // [n][n_embd], as it is before the current block.
    const float* residual() const { return c_.x; }
    const float* layer_input() const { return c_.kept; } // the same at the start of the layer, see Layer::keep_input

    // Runs fn(begin, end) over [0, total); a step starts when the one before it is complete.
    template <typename F>
    void each(int total, int grain, F&& fn) {
        w_.each(total, grain, fn);
    }
    // Grain for each() when one item costs `work` multiply-adds.
    int grain(int64_t work) const {
        return static_cast<int>(std::min<int64_t>(1 << 20, 1 + (c_.min_work - 1) / std::max<int64_t>(1, work)));
    }
    // The same for the rows of matrices with `cols` columns in total, applied to the whole batch.
    int row_grain(int cols) const {
        return (grain(static_cast<int64_t>(cols) * kRowAlign * c_.n)) * kRowAlign;
    }

    // Memory for the current block, within what its scratch() asked for. All threads must call shared() in
    // the same order; they get the same pointers.
    template <typename T>
    T* shared(size_t count) {
        return reinterpret_cast<T*>(take(c_.shared, c_.shared_size, shared_used_, count * sizeof(T)));
    }
    template <typename T>
    T* local(size_t count) {
        return reinterpret_cast<T*>(take(c_.local + static_cast<size_t>(w_.id()) * c_.local_size, c_.local_size,
                                         local_used_, count * sizeof(T)));
    }

    // Whether products with w read Input::q (otherwise Input::f).
    bool takes_int8(const Weight& w) const {
        return c_.int8 && w.t.type != TensorType::F32 && w.t.type != TensorType::F16;
    }

    // Rows [row0, row1) of w times every token of `in`, plus the bias. out[t * stride] receives row0 of token t.
    void mul(const Weight& w, const Input& in, int row0, int row1, float* out, size_t stride) const {
        mul(w, in, c_.n, row0, row1, out, stride);
    }
    // The same for an input of n tokens, at most the size of the batch.
    void mul(const Weight& w, const Input& in, int n, int row0, int row1, float* out, size_t stride) const;

    // Step: whole products that share an input. out is [n][stride]. Empty weights are skipped.
    struct Product {
        const Weight* w;
        float* out;
        size_t stride;
    };
    void project(std::initializer_list<Product> products, const Input& in);

    // Step: the last product of a block. Adds w * in to the residual stream, after the post norm if there is one.
    void emit(const Weight& w, const Input& in);

    // Step: adds a finished block output [n][n_embd], which is overwritten.
    void emit(float* out);

    // Step: adds the output of a block that fn(row0, row1, out) computes for a few rows of all tokens at a
    // time: value `row` of token t goes to out[t * n_embd + row]. The grain is one of rows.
    template <typename F>
    void emit_rows(int grain, F&& fn) {
        if (*post_) {
            each(c_.n_embd, grain, [&](int row0, int row1) { fn(row0, row1, c_.branch); });
            emit(c_.branch);
            return;
        }
        // Nothing else reads the residual stream now, so each piece of rows can be added as soon as it is there.
        each(c_.n_embd, grain, [&](int row0, int row1) {
            fn(row0, row1, c_.branch);
            add_rows(row0, row1);
        });
    }

    // For the executor: normalises x, which is [n][n_embd], and starts a block. `scale` multiplies the residual
    // stream after the output of the block was added.
    Input normalised(const Norm& norm, const float* x);
    void keep_layer_input();
    void begin_block(const Norm& post, float scale = 1.0f) {
        post_ = &post;
        scale_ = scale;
        shared_used_ = 0;
        local_used_ = 0;
    }

private:
    void add_rows(int row0, int row1); // of `branch` to the residual stream
    void add(const float* __restrict y, float* __restrict x, size_t n) const; // x: a part of the residual stream
    static uint8_t* take(uint8_t* base, size_t size, size_t& used, size_t bytes);

    const PassContext& c_;
    Worker& w_;
    const Norm* post_ = nullptr;
    float scale_ = 1.0f;
    size_t shared_used_ = 0;
    size_t local_used_ = 0;
};

// Bytes that shared() or local() use up for `count` values of T.
template <typename T>
constexpr size_t scratch_bytes(size_t count) {
    return (count * sizeof(T) + 63) / 64 * 64;
}

} // namespace eng
