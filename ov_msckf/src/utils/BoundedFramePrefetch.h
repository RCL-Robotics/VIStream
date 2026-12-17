#pragma once

#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

namespace ov_msckf {

// One lookahead item plus the consumer's current item. Finish it before next().
template <class T> class BoundedFramePrefetch {
public:
  BoundedFramePrefetch(size_t count, std::function<T(size_t)> produce) {
    worker_ = std::thread([this, count, produce] {
      try {
        for (size_t i = 0; i < count; ++i) {
          {
            std::unique_lock<std::mutex> lock(mutex_);
            room_.wait(lock, [this] { return stopped_ || !item_; });
            if (stopped_)
              break;
          }
          std::unique_ptr<T> item(new T(produce(i)));
          {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopped_)
              break;
            item_ = std::move(item);
          }
          ready_.notify_one();
        }
      } catch (...) {
        std::lock_guard<std::mutex> lock(mutex_);
        error_ = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        done_ = true;
      }
      ready_.notify_all();
    });
  }

  ~BoundedFramePrefetch() { close(); }

  bool next(T &out) {
    std::unique_lock<std::mutex> lock(mutex_);
    ready_.wait(lock, [this] { return stopped_ || item_ || done_; });
    if (stopped_)
      return false;
    if (!item_) {
      if (error_)
        std::rethrow_exception(error_);
      return false;
    }
    out = std::move(*item_);
    item_.reset();
    room_.notify_one();
    return true;
  }

  void close() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopped_ = true;
      item_.reset();
    }
    room_.notify_all();
    ready_.notify_all();
    if (worker_.joinable())
      worker_.join();
  }

private:
  std::mutex mutex_;
  std::condition_variable ready_, room_;
  std::unique_ptr<T> item_;
  bool stopped_ = false, done_ = false;
  std::exception_ptr error_;
  std::thread worker_;
};

} // namespace ov_msckf
