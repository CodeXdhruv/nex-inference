#pragma once

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace eng {

// Simple fixed-size thread pool for splitting work rows across CPU cores.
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
    void worker_loop();

    uint32_t n_threads_ = 1;
    std::vector<std::thread> workers_;

    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stopping_ = false;
    uint64_t generation_ = 0;
    int total_ = 0;
    int workers_done_ = 0;
    const std::function<void(int, int)>* current_fn_ = nullptr;
};

} // namespace eng
