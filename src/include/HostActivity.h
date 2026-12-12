#ifndef IPIC3D_HOST_ACTIVITY_H
#define IPIC3D_HOST_ACTIVITY_H

#if defined(IPIC3D_TIME_RANKS)
#include <array>
#include <chrono>
#include <cstdint>

namespace profiling {

// The order matches the activity columns in the rank CSV.
enum class HostActivity { Mpi, MpiWait, GpuWait, TaskWait, Count };

inline constexpr unsigned kHostActivities =
    static_cast<unsigned>(HostActivity::Count);
using ActivityTimes = std::array<std::int64_t, kHostActivities>;
inline thread_local ActivityTimes threadActivity{};

class ActivityTimer {
public:
  explicit ActivityTimer(HostActivity activity) noexcept
      : counter_(threadActivity[static_cast<unsigned>(activity)]),
        start_(Clock::now()) {}
  ~ActivityTimer() {
    const auto elapsed = Clock::now() - start_;
    counter_ +=
        std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
  }
  ActivityTimer(const ActivityTimer&) = delete;
  ActivityTimer& operator=(const ActivityTimer&) = delete;

private:
  using Clock = std::chrono::steady_clock;
  std::int64_t& counter_;
  Clock::time_point start_;
};

} // namespace profiling

#endif // IPIC3D_TIME_RANKS
#endif
