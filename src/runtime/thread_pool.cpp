#include "runtime/thread_pool.h"

#if defined(__aarch64__) || defined(__arm__)
#define ENG_CPU_PAUSE() asm volatile("yield" ::: "memory")
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#define ENG_CPU_PAUSE() asm volatile("pause" ::: "memory")
#else
#define ENG_CPU_PAUSE() std::this_thread::yield()
#endif

namespace eng {

ThreadPool::ThreadPool(uint32_t n_threads)
    : n_threads_(n_threads == 0 ? 1 : n_threads) {
    if (n_threads_ <= 1) {
        return;
    }
    workers_.reserve(n_threads_ - 1);
    for (uint32_t i = 1; i < n_threads_; ++i) {
        workers_.emplace_back([this, i]() { worker_loop(i); });
    }
}

ThreadPool::~ThreadPool() {
    if (workers_.empty()) {
        return;
    }
    stopping_.store(true, std::memory_order_release);
    generation_.fetch_add(1, std::memory_order_release);
    for (auto& w : workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
}

void ThreadPool::worker_loop(uint32_t worker_idx) {
    uint64_t local_gen = 0;
    while (true) {
        uint32_t spins = 0;
        while (generation_.load(std::memory_order_acquire) == local_gen) {
            if (++spins < 10000) {
                ENG_CPU_PAUSE();
            } else {
                std::this_thread::yield();
            }
        }
        local_gen = generation_.load(std::memory_order_acquire);
        if (stopping_.load(std::memory_order_acquire)) {
            return;
        }

        const int total = total_;
        const int n = static_cast<int>(n_threads_);
        const int base = total / n;
        const int rem = total % n;
        const int idx = static_cast<int>(worker_idx);
        const int begin = idx * base + (idx < rem ? idx : rem);
        const int end = begin + base + (idx < rem ? 1 : 0);

        if (begin < end && current_fn_ != nullptr) {
            (*current_fn_)(begin, end);
        }

        workers_done_.fetch_add(1, std::memory_order_release);
    }
}

void ThreadPool::parallel_for(int total, const std::function<void(int, int)>& fn) {
    if (total <= 0) {
        return;
    }
    if (n_threads_ <= 1 || total == 1) {
        fn(0, total);
        return;
    }

    total_ = total;
    current_fn_ = &fn;
    workers_done_.store(0, std::memory_order_relaxed);
    generation_.fetch_add(1, std::memory_order_release);

    // Calling thread runs chunk 0.
    const int n = static_cast<int>(n_threads_);
    const int base = total / n;
    const int rem = total % n;
    const int end0 = base + (rem > 0 ? 1 : 0);
    if (end0 > 0) {
        fn(0, end0);
    }

    const uint32_t expected = n_threads_ - 1;
    uint32_t spins = 0;
    while (workers_done_.load(std::memory_order_acquire) < expected) {
        if (++spins < 10000) {
            ENG_CPU_PAUSE();
        } else {
            std::this_thread::yield();
        }
    }
    current_fn_ = nullptr;
}

} // namespace eng
