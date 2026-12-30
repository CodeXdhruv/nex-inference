#include "runtime/thread_pool.h"

#include <algorithm>

namespace eng {

ThreadPool::ThreadPool(uint32_t n_threads)
    : n_threads_(n_threads <= 1 ? 1 : n_threads) {
    if (n_threads_ <= 1) {
        return;
    }

    const uint32_t n_workers = n_threads_ - 1;
    workers_.reserve(n_workers);
    for (uint32_t i = 0; i < n_workers; ++i) {
        workers_.emplace_back([this]() { worker_loop(); });
    }
}

ThreadPool::~ThreadPool() {
    if (workers_.empty()) {
        return;
    }

    {
        std::lock_guard<std::mutex> lock(mu_);
        stopping_ = true;
    }
    cv_work_.notify_all();

    for (std::thread& w : workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
}

void ThreadPool::parallel_for(int total, const std::function<void(int, int)>& fn) {
    if (total <= 0) {
        return;
    }

    if (n_threads_ <= 1 || workers_.empty()) {
        fn(0, total);
        return;
    }

    const int n_workers = static_cast<int>(workers_.size());
    {
        std::lock_guard<std::mutex> lock(mu_);
        total_ = total;
        current_fn_ = &fn;
        workers_done_ = 0;
        ++generation_;
    }
    cv_work_.notify_all();

    // Calling thread executes chunk 0 so all n_threads cores participate.
    const int n_threads = static_cast<int>(n_threads_);
    const int base = total / n_threads;
    const int rem = total % n_threads;
    const int end0 = base + (rem > 0 ? 1 : 0);
    if (end0 > 0) {
        fn(0, end0);
    }

    std::unique_lock<std::mutex> lock(mu_);
    cv_done_.wait(lock, [this, n_workers]() { return workers_done_ == n_workers; });
    current_fn_ = nullptr;
}

void ThreadPool::worker_loop() {
    uint64_t seen_gen = 0;
    bool id_resolved = false;
    int chunk_idx = 0;

    for (;;) {
        const std::function<void(int, int)>* fn = nullptr;
        int total = 0;

        {
            std::unique_lock<std::mutex> lock(mu_);
            cv_work_.wait(lock, [this, seen_gen]() {
                return stopping_ || generation_ != seen_gen;
            });
            if (stopping_) {
                return;
            }
            seen_gen = generation_;
            fn = current_fn_;
            total = total_;
        }

        if (!id_resolved) {
            const std::thread::id self = std::this_thread::get_id();
            for (size_t i = 0; i < workers_.size(); ++i) {
                if (workers_[i].get_id() == self) {
                    chunk_idx = static_cast<int>(i) + 1;
                    id_resolved = true;
                    break;
                }
            }
        }

        if (id_resolved && fn != nullptr) {
            const int n_threads = static_cast<int>(n_threads_);
            const int base = total / n_threads;
            const int rem = total % n_threads;
            const int begin = chunk_idx * base + std::min(chunk_idx, rem);
            const int end = begin + base + (chunk_idx < rem ? 1 : 0);
            if (begin < end) {
                (*fn)(begin, end);
            }
        }

        {
            std::lock_guard<std::mutex> lock(mu_);
            ++workers_done_;
            if (workers_done_ == static_cast<int>(workers_.size())) {
                cv_done_.notify_one();
            }
        }
    }
}

} // namespace eng
