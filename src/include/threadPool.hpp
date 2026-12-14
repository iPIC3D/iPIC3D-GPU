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

/**
 * Propagate a task failure to the waiting thread with its context. Pass a
 * label or a callable to avoid formatting species, cycle or job names on
 * successful waits. The callable runs synchronously, only on failure.
 */
template <typename Future, typename Task>
auto awaitTask(Future& future, const Task& task) -> decltype(future.get()) {
  try {
#if defined(IPIC3D_TIME_RANKS)
    profiling::ActivityTimer wait(profiling::HostActivity::TaskWait);
#endif
    return future.get();
  } catch (const std::exception& error) {
    std::string message;
    if constexpr (std::is_invocable_v<const Task&>)
      message = task();
    else
      message = task;
    throw std::runtime_error(message.append(": ").append(error.what()));
  }
}

#endif // THREAD_POOL_HPP
