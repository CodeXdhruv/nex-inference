#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

namespace eng {

// Low-latency fixed-size thread pool using a spin-wait atomic barrier.
// Avoids OS mutex/condition_variable wake-ups across the dozens of matmuls per token.
// When n_threads <= 1, work runs directly on the calling thread with zero overhead.
class ThreadPool {
public:
    explicit ThreadPool(uint32_t n_threads = 1);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    uint32_t size() const { return n_threads_; }

    // Runs `fn(begin, end)` across [0, total) using the pool workers.
    void parallel_for(int total, const std::function<void(int, int)>& fn);

private:
    void worker_loop(uint32_t worker_idx);

    uint32_t n_threads_ = 1;
    std::vector<std::thread> workers_;

    std::atomic<bool> stopping_{false};
    std::atomic<uint64_t> generation_{0};
    std::atomic<uint32_t> workers_done_{0};
    int total_ = 0;
    const std::function<void(int, int)>* current_fn_ = nullptr;
};

} // namespace eng
