#ifndef THREAD_POOL_HPP
#define THREAD_POOL_HPP

#include "Profiler.h"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

class ThreadPool {
public:
  /** threadCount workers; a name names them in the tracing tools
   *  (profiling::nameThread). */
  explicit ThreadPool(size_t threadCount, const char* name = nullptr)
      : stop(false) {
    for (size_t i = 0; i < threadCount; ++i) {
      workers.emplace_back([this, name] {
        if (name != nullptr)
          profiling::nameThread(name);
        while (true) {
          std::function<void()> task;
          {
            std::unique_lock<std::mutex> lock(this->queueMutex);
            this->condition.wait(
                lock, [this] { return this->stop || !this->tasks.empty(); });
            if (this->stop && this->tasks.empty())
              return;
            task = std::move(this->tasks.front());
            this->tasks.pop();
          }
          task();
        }
      });
    }
  }

  template <class F, class... Args>
  auto enqueue(F&& f, Args&&... args)
      -> std::future<typename std::invoke_result<F, Args...>::type> {
    using returnType = typename std::invoke_result<F, Args...>::type;

    auto task = std::make_shared<std::packaged_task<returnType()>>(
        std::bind(std::forward<F>(f), std::forward<Args>(args)...));

    std::future<returnType> res = task->get_future();
    {
      std::unique_lock<std::mutex> lock(queueMutex);
      if (stop)
        throw std::runtime_error("Enqueue on stopped ThreadPool");
      tasks.emplace([task]() { (*task)(); });
    }
    condition.notify_one();
    return res;
  }

  /** Deferred writes may fail several cycles before their result is read.
   * Add the job name on the writer thread, only on failure. */
  template <class F, class Name> auto enqueueNamed(F task, Name name) {
    return enqueue(
        [task = std::move(task), name = std::move(name)]() -> decltype(auto) {
          try {
            return task();
          } catch (const std::exception& error) {
            throw std::runtime_error(std::string(name()) + ": " + error.what());
          }
        });
  }

  ~ThreadPool() {
    {
      std::unique_lock<std::mutex> lock(queueMutex);
      stop = true;
    }
    condition.notify_all();
#if defined(IPIC3D_TIME_RANKS)
    profiling::ActivityTimer wait(profiling::HostActivity::TaskWait);
#endif
    for (std::thread& worker : workers)
      worker.join();
  }

private:
  std::vector<std::thread> workers;
  std::queue<std::function<void()>> tasks;

  std::mutex queueMutex;
  std::condition_variable condition;
  std::atomic<bool> stop;
};

/** Join tasks directly. A worker failure propagates to the MPI
 * thread through get(), with no local handler in the solver loops. */
template <typename Future> decltype(auto) awaitTask(Future& future) {
#if defined(IPIC3D_TIME_RANKS)
  profiling::ActivityTimer wait(profiling::HostActivity::TaskWait);
#endif
  return future.get();
}

#endif // THREAD_POOL_HPP
