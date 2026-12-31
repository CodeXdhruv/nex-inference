#include "runtime/thread_pool.h"

#include <chrono>
#include <system_error>

#if defined(__aarch64__) || defined(__arm__)
#define ENG_CPU_PAUSE() asm volatile("yield" ::: "memory")
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#define ENG_CPU_PAUSE() asm volatile("pause" ::: "memory")
#else
#define ENG_CPU_PAUSE() std::this_thread::yield()
#endif

namespace eng {

namespace {

constexpr uint32_t kMaxThreads = 256;
constexpr std::chrono::microseconds kSpinTime{100};

} // namespace

void Gate::wait(uint32_t old) {
    const auto start = std::chrono::steady_clock::now();
    do {
        for (int i = 0; i < 64; ++i) {
            if (value() != old) {
                return;
            }
            ENG_CPU_PAUSE();
        }
    } while (std::chrono::steady_clock::now() - start < kSpinTime);

    // Announce the sleeper before looking at the value again; open() changes the value before looking for sleepers.
    std::unique_lock<std::mutex> lock(mutex_);
    sleepers_.fetch_add(1);
    cv_.wait(lock, [&] { return value_.load() != old; });
    sleepers_.fetch_sub(1);
}

void Gate::open() {
    value_.fetch_add(1);
    if (sleepers_.load() != 0) {
        { std::lock_guard<std::mutex> lock(mutex_); }
        cv_.notify_all();
    }
}

ThreadPool::ThreadPool(uint32_t n_threads) : n_threads_(std::clamp<uint32_t>(n_threads, 1, kMaxThreads)) {
    threads_.reserve(n_threads_ - 1);
    try {
        for (uint32_t i = 1; i < n_threads_; ++i) {
            threads_.emplace_back([this, i] { worker_loop(static_cast<int>(i)); });
        }
    } catch (const std::system_error&) {
        n_threads_ = static_cast<uint32_t>(threads_.size()) + 1; // the system has no more threads to give
    }
}

ThreadPool::~ThreadPool() {
    stop_ = true;
    start_.open();
    for (std::thread& t : threads_) {
        t.join();
    }
}

void ThreadPool::worker_loop(int id) {
    for (uint32_t round = 0;; ++round) {
        start_.wait(round);
        if (stop_) {
            return;
        }
        Worker w(*this, id);
        call_(arg_, w);
        barrier([] {});
    }
}

void ThreadPool::run_all() {
    Worker w(*this, 0);
    if (n_threads_ == 1) {
        call_(arg_, w);
        return;
    }
    start_.open();
    call_(arg_, w);
    barrier([] {});
}

bool ThreadPool::take(int total, int grain, int& begin, int& end) {
    begin = next_.load(std::memory_order_relaxed);
    do {
        if (begin >= total) {
            return false;
        }
        const int share = (total - begin) / (2 * static_cast<int>(n_threads_));
        end = std::min(total, begin + std::max(1, share / grain) * grain);
    } while (!next_.compare_exchange_weak(begin, end, std::memory_order_relaxed));
    return true;
}

} // namespace eng
