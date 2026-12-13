// SPDX-License-Identifier: MIT
// A small fixed pool of worker threads for the scalar reference. The
// gemma4 extension's reference.cpp uses OpenMP; this extension avoids the
// OpenMP dependency and splits loops over std::thread workers instead. Work
// items are independent, so results do not depend on the thread count.
#ifndef GUFO_MODELS_GEMMASCOPE_PARALLEL_HPP_
#define GUFO_MODELS_GEMMASCOPE_PARALLEL_HPP_

#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace gufo::models::gemmascope {

class WorkerPool {
public:
  /// `threads` workers in all, the calling thread included (1 = serial).
  explicit WorkerPool(unsigned threads);
  ~WorkerPool();
  WorkerPool(const WorkerPool&) = delete;
  WorkerPool& operator=(const WorkerPool&) = delete;

  [[nodiscard]] unsigned threads() const noexcept { return threads_; }

  /// Calls fn(begin, end) on disjoint ranges that cover [0, n), in chunks of
  /// at least `grain` items, and returns when every call has returned. The
  /// first exception a call throws is rethrown here.
  void For(std::size_t n, std::size_t grain,
           const std::function<void(std::size_t, std::size_t)>& fn);

private:
  void Work();
  void RunChunks();

  unsigned threads_;
  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable wake_;
  std::condition_variable done_;
  std::mutex call_;  ///< One For() at a time.
  // The job being run.
  const std::function<void(std::size_t, std::size_t)>* fn_{nullptr};
  std::size_t n_{0};
  std::size_t chunk_{1};
  std::size_t next_{0};
  unsigned busy_{0};
  std::size_t generation_{0};
  bool stop_{false};
  std::exception_ptr error_;
};

}  // namespace gufo::models::gemmascope

#endif  // GUFO_MODELS_GEMMASCOPE_PARALLEL_HPP_
