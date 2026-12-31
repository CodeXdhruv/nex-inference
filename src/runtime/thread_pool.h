#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace eng {

// A counter that threads wait on. Waiting spins for a moment and then sleeps, so that short waits
// cost no system call and long ones no CPU time.
class Gate {
public:
    uint32_t value() const { return value_.load(std::memory_order_acquire); }
    void wait(uint32_t old); // returns once value() differs from `old`
    void open();             // changes the value and wakes everyone

private:
    std::atomic<uint32_t> value_{0};
    std::atomic<uint32_t> sleepers_{0};
    std::mutex mutex_;
    std::condition_variable cv_;
};

class ThreadPool;

// One thread's view of a parallel section. Every thread runs the same code and calls the same steps
// in the same order; a step starts only when the one before it is complete.
class Worker {
public:
    Worker(ThreadPool& pool, int id) : pool_(pool), id_(id) {}

    int id() const { return id_; }
    int count() const;

    // Runs fn(begin, end) over [0, total) in pieces of at least `grain`, whose begin is a multiple of it.
    // Threads take pieces as they get done, large ones first, so a slow core simply takes fewer.
    // A step that fits in one piece is run by the last thread to arrive, before the others go on.
    template <typename F>
    void each(int total, int grain, F&& fn);

    // Waits until all threads have finished the last step.
    void sync();

private:
    ThreadPool& pool_;
    const int id_;
    bool pending_ = false; // the last step may still be running on other threads
};

// Fixed set of threads. The caller of run() is worker 0.
class ThreadPool {
public:
    explicit ThreadPool(uint32_t n_threads = 1);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    uint32_t size() const { return n_threads_; }

    // Calls fn(Worker&) on every thread and returns when all are done. fn must not throw.
    template <typename F>
    void run(F&& fn) {
        call_ = [](void* f, Worker& w) { (*static_cast<std::remove_reference_t<F>*>(f))(w); };
        arg_ = const_cast<void*>(static_cast<const void*>(&fn));
        run_all();
    }

    // Runs fn(begin, end) over [0, total).
    template <typename F>
    void parallel_for(int total, F&& fn) {
        run([&](Worker& w) { w.each(total, 1, fn); });
    }

private:
    friend class Worker;

    void run_all();
    void worker_loop(int id);
    bool take(int total, int grain, int& begin, int& end);

    // Waits for all threads; the last one runs `last` before anyone goes on.
    template <typename F>
    void barrier(F&& last) {
        const uint32_t phase = phase_.value();
        if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_threads_) {
            last();
            next_.store(0, std::memory_order_relaxed);
            arrived_.store(0, std::memory_order_relaxed);
            phase_.open();
        } else {
            phase_.wait(phase);
        }
    }

    uint32_t n_threads_ = 1;
    std::vector<std::thread> threads_;
    void (*call_)(void*, Worker&) = nullptr;
    void* arg_ = nullptr;
    bool stop_ = false;

    // Written by different threads at different moments: keep them on separate cache lines.
    alignas(64) std::atomic<int> next_{0};         // first item nobody has taken yet
    alignas(64) std::atomic<uint32_t> arrived_{0}; // threads waiting at the barrier
    alignas(64) Gate phase_;                       // opened by the last thread to arrive
    alignas(64) Gate start_;                       // opened by run()
};

inline int Worker::count() const {
    return static_cast<int>(pool_.size());
}

inline void Worker::sync() {
    if (pending_) {
        pool_.barrier([] {});
        pending_ = false;
    }
}

template <typename F>
void Worker::each(int total, int grain, F&& fn) {
    if (total <= 0) {
        return;
    }
    if (pool_.size() == 1) {
        fn(0, total);
        return;
    }
    if (total <= grain) {
        pool_.barrier([&] { fn(0, total); });
        pending_ = false;
        return;
    }
    sync();
    int begin = 0;
    int end = 0;
    while (pool_.take(total, grain, begin, end)) {
        fn(begin, end);
    }
    pending_ = true;
}

} // namespace eng
