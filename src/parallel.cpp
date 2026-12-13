// SPDX-License-Identifier: MIT
#include "src/parallel.hpp"

#include <algorithm>

namespace gufo::models::gemmascope {

WorkerPool::WorkerPool(unsigned threads) : threads_(std::max(1U, threads)) {
  for (unsigned i = 1; i < threads_; ++i)
    workers_.emplace_back([this] { Work(); });
}

WorkerPool::~WorkerPool() {
  {
    const std::lock_guard lock(mutex_);
    stop_ = true;
  }
  wake_.notify_all();
  for (auto& worker : workers_)
    worker.join();
}

void WorkerPool::RunChunks() {
  for (;;) {
    std::size_t begin = 0;
    {
      const std::lock_guard lock(mutex_);
      if (next_ >= n_ || error_)
        return;
      begin = next_;
      next_ = std::min(n_, next_ + chunk_);
    }
    try {
      (*fn_)(begin, std::min(n_, begin + chunk_));
    } catch (...) {
      const std::lock_guard lock(mutex_);
      if (!error_)
        error_ = std::current_exception();
    }
  }
}

void WorkerPool::Work() {
  std::size_t seen = 0;
  for (;;) {
    {
      std::unique_lock lock(mutex_);
      wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
      if (stop_)
        return;
      seen = generation_;
      ++busy_;
    }
    RunChunks();
    {
      const std::lock_guard lock(mutex_);
      --busy_;
    }
    done_.notify_all();
  }
}

void WorkerPool::For(std::size_t n, std::size_t grain,
                     const std::function<void(std::size_t, std::size_t)>& fn) {
  if (n == 0)
    return;
  grain = std::max<std::size_t>(1, grain);
  if (threads_ == 1 || n <= grain) {
    fn(0, n);
    return;
  }
  const std::lock_guard call(call_);
  {
    const std::lock_guard lock(mutex_);
    fn_ = &fn;
    n_ = n;
    // About four chunks per thread balance uneven rows (causal attention).
    chunk_ = std::max(grain, (n + threads_ * 4 - 1) / (threads_ * 4));
    next_ = 0;
    error_ = nullptr;
    ++generation_;
  }
  wake_.notify_all();
  RunChunks();
  std::exception_ptr error;
  {
    std::unique_lock lock(mutex_);
    done_.wait(lock, [&] { return busy_ == 0 && (next_ >= n_ || error_); });
    error = error_;
    fn_ = nullptr;
    n_ = 0;
  }
  if (error)
    std::rethrow_exception(error);
}

}  // namespace gufo::models::gemmascope
