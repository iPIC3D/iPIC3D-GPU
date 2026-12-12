/**
 * @file Profiler.cpp
 * @brief The out-of-line parts of the profiler backends (Profiler.h): the NVTX
 * thread names and recording window, CrayPat's recording switch, the stage
 * timers and their report. Each part is compiled only in the build that
 * enables its backend.
 */

#include "Profiler.h"

#if defined(IPIC3D_PROFILING_NVTX)
#include <cuda_profiler_api.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#if defined(IPIC3D_CRAYPAT)
#include <pat_api.h>
#endif
#if defined(IPIC3D_TIME_TASKS) || defined(IPIC3D_TIME_RANKS)
#include "MPIdata.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#endif
#if defined(IPIC3D_TIME_TASKS)
#include <mpi.h>
#endif
#if defined(IPIC3D_TIME_RANKS)
#include <fstream>
#include <iomanip>
#endif

namespace profiling {

#if defined(IPIC3D_TIME_TASKS)
/** Nanoseconds per millisecond and per second. */
inline constexpr double kNanosecondsPerMs = 1.0e6;
inline constexpr double kNanosecondsPerSecond = 1.0e9;
#endif

#if defined(IPIC3D_PROFILING_NVTX)
void NvtxTracer::nameThread(const char* name) noexcept {
  nvtxNameOsThreadA(static_cast<std::uint32_t>(syscall(SYS_gettid)), name);
}

void NvtxTracer::record(bool on) noexcept {
  // a failure (no profiler attached is not one) leaves the capture as it was
  if (on)
    (void)cudaProfilerStart();
  else
    (void)cudaProfilerStop();
}
#endif

#if defined(IPIC3D_CRAYPAT)
void CrayPat::record(bool on) noexcept {
  (void)PAT_record(on ? PAT_STATE_ON : PAT_STATE_OFF);
}
#endif

#if defined(IPIC3D_TIME_TASKS) || defined(IPIC3D_TIME_RANKS)

namespace {

#if defined(IPIC3D_TIME_RANKS)
// CSV order: host time, remaining host work, then the explicit activities.
constexpr unsigned kTimeCount = 2 + kHostActivities;
#else
constexpr unsigned kTimeCount = 1;
#endif
using Times = std::array<std::int64_t, kTimeCount>;

double sampleMean(std::int64_t total, std::int64_t count) {
  return count ? static_cast<double>(total) / count : 0.0;
}

double sampleVariance(std::int64_t total, double squares, std::int64_t count) {
  if (count < 2)
    return 0.0;
  return std::max(0.0, squares - sampleMean(total, count) * total) /
         (count - 1);
}

struct RegionTotals {
  std::atomic<std::int64_t> other{0}, calls{0};
#if defined(IPIC3D_TIME_RANKS)
  std::atomic<std::int64_t> activity[kHostActivities]{};
  std::atomic<double> callSquares[kTimeCount]{};

  // Concurrent workers can close the same region. C++17 has no floating
  // point fetch_add, and squared nanoseconds can overflow a 64-bit integer.
  void addCallSquare(std::size_t i, std::int64_t ns) noexcept {
    const double square = static_cast<double>(ns) * ns;
    auto& sum = callSquares[i];
    double previous = sum.load(std::memory_order_relaxed);
    while (!sum.compare_exchange_weak(previous, previous + square,
                                      std::memory_order_relaxed)) {
    }
  }
#endif

  Times times() const {
    // Sum disjoint counters so a worker closing during the sample cannot
    // produce a negative residual. Each counter is read only once.
    Times result{other.load(std::memory_order_relaxed)};
#if defined(IPIC3D_TIME_RANKS)
    result[1] = result[0];
    for (unsigned i = 0; i < kHostActivities; ++i) {
      result[i + 2] = activity[i].load(std::memory_order_relaxed);
      result[0] += result[i + 2];
    }
#endif
    return result;
  }
};

// Each call updates only the window it observes at close. Isolate the first
// cycle so all-step statistics can include it without setup or teardown work.
RegionTotals steady[kRegionCount]{}, outside[kRegionCount]{};
#if defined(IPIC3D_TIME_RANKS)
RegionTotals warmup[kRegionCount]{};
#endif
std::atomic<RegionTotals*> active{outside};

struct CycleStats {
  std::int64_t lastStart = 0, lastEnd = 0;
  double sumSquares = 0;

  void sample(std::int64_t total) {
    // Keep the last cycle open for work completed during the final drain.
    const double previous = static_cast<double>(lastEnd - lastStart);
    sumSquares += previous * previous;
    lastStart = lastEnd;
    lastEnd = total;
  }

  double variance(std::int64_t total, int steps, std::int64_t first = 0) const {
    const double last = static_cast<double>(total - first - lastStart);
    const double squares =
        sumSquares + last * last + static_cast<double>(first) * first;
    return sampleVariance(total, squares, steps);
  }
};
CycleStats cycles[kRegionCount][kTimeCount];

// SteadyState spans the entire window and closes only once.
int stepSamples(int region, int steps) {
  return region == static_cast<int>(Region::SteadyState) ? 0 : steps;
}

} // namespace

void StageTimer::stop(Clock::time_point now) const noexcept {
  const auto host =
      std::chrono::duration_cast<std::chrono::nanoseconds>(now - start_)
          .count();
  auto other = host;
  auto& row = active.load(std::memory_order_relaxed)[static_cast<int>(region_)];
#if defined(IPIC3D_TIME_RANKS)
  // Resolve the thread-local counters once, before the atomic updates.
  const auto activityEnd = threadActivity;
  row.addCallSquare(0, host);
  for (std::size_t i = 0; i < activityStart_.size(); ++i) {
    const auto delta = activityEnd[i] - activityStart_[i];
    if (delta) {
      row.activity[i].fetch_add(delta, std::memory_order_relaxed);
      row.addCallSquare(i + 2, delta);
      other -= delta;
    }
  }
  row.addCallSquare(1, other);
#endif
  row.other.fetch_add(other, std::memory_order_relaxed);
  row.calls.fetch_add(1, std::memory_order_relaxed);
}

#if defined(IPIC3D_TIME_RANKS)
void StageTimer::startWarmup() {
  active.store(warmup, std::memory_order_relaxed);
}
#endif

void StageTimer::mark(bool on) {
  active.store(on ? steady : outside, std::memory_order_relaxed);
}

void endSteadyCycle() {
  for (int r = 0; r < kRegionCount; ++r) {
    const auto totals = steady[r].times();
    for (std::size_t i = 0; i < totals.size(); ++i)
      cycles[r][i].sample(totals[i]);
  }
}

#if defined(IPIC3D_TIME_TASKS)
void reportStageTimers(int steadyCycles) {
  const double perCycle = steadyCycles > 0 ? 1.0 / steadyCycles : 0.0;
  double runSeconds[kRegionCount], runCalls[kRegionCount],
      steadyMs[kRegionCount], steadyVariance[kRegionCount],
      steadyCalls[kRegionCount];
  for (int r = 0; r < kRegionCount; ++r) {
    const auto ns = steady[r].times()[0];
    const auto calls = steady[r].calls.load();
    auto runNs = ns + outside[r].times()[0];
    auto count = calls + outside[r].calls.load();
#if defined(IPIC3D_TIME_RANKS)
    runNs += warmup[r].times()[0];
    count += warmup[r].calls.load();
#endif
    runSeconds[r] = runNs / kNanosecondsPerSecond;
    runCalls[r] = static_cast<double>(count);
    steadyMs[r] = ns / kNanosecondsPerMs * perCycle;
    steadyCalls[r] = calls * perCycle;
    steadyVariance[r] =
        cycles[r][0].variance(ns, stepSamples(r, steadyCycles)) /
        (kNanosecondsPerMs * kNanosecondsPerMs);
  }

  const MPI_Comm comm = MPIdata::get_PicGlobalComm();
  const int nprocs = MPIdata::get_nprocs();
  double runMax[kRegionCount], runCallsMax[kRegionCount],
      steadyMin[kRegionCount], steadyMax[kRegionCount], steadySum[kRegionCount],
      steadyVarianceSum[kRegionCount], steadyCallsSum[kRegionCount];
  MPI_Reduce(runSeconds, runMax, kRegionCount, MPI_DOUBLE, MPI_MAX, 0, comm);
  MPI_Reduce(runCalls, runCallsMax, kRegionCount, MPI_DOUBLE, MPI_MAX, 0, comm);
  MPI_Reduce(steadyMs, steadyMin, kRegionCount, MPI_DOUBLE, MPI_MIN, 0, comm);
  MPI_Reduce(steadyMs, steadyMax, kRegionCount, MPI_DOUBLE, MPI_MAX, 0, comm);
  MPI_Reduce(steadyMs, steadySum, kRegionCount, MPI_DOUBLE, MPI_SUM, 0, comm);
  MPI_Reduce(steadyVariance, steadyVarianceSum, kRegionCount, MPI_DOUBLE,
             MPI_SUM, 0, comm);
  MPI_Reduce(steadyCalls, steadyCallsSum, kRegionCount, MPI_DOUBLE, MPI_SUM, 0,
             comm);
  if (MPIdata::get_rank() != 0)
    return;

  std::printf(
      "\n=== Stage timers (TIME_TASKS) ===\n"
      "Host wall time of each region, the regions it contains included,\n"
      "summed over its calls and over the threads that ran it (the mover of\n"
      "each species runs on its own thread). Steady state: the %d cycles\n"
      "after the first, in ms per cycle: minimum, mean and maximum over the\n"
      "%d ranks, and the standard deviation over the cycles, root mean\n"
      "square over the ranks; run: the whole run in s, maximum over the\n"
      "ranks.\n",
      steadyCycles, nprocs);
  std::printf("Stage %-20s %11s %11s %11s %11s %11s %11s\n", "region",
              "calls/cycle", "min ms", "mean ms", "max ms", "std ms",
              "run max s");
  for (int r = 0; r < kRegionCount; ++r)
    if (runCallsMax[r] > 0.0) // the regions that ran on some rank
      std::printf("Stage %-20s %11.2f %11.3f %11.3f %11.3f %11.3f %11.3f\n",
                  kRegionNames[r], steadyCallsSum[r] / nprocs, steadyMin[r],
                  steadySum[r] / nprocs, steadyMax[r],
                  std::sqrt(steadyVarianceSum[r] / nprocs), runMax[r]);
  std::fflush(stdout);
}

#endif // IPIC3D_TIME_TASKS

#if defined(IPIC3D_TIME_RANKS)
bool writeRankReport(const std::string& directory, int firstCycle) {
  const int rank = MPIdata::get_rank();
  const std::string path = directory + "/timing-from-" +
                           std::to_string(firstCycle) + "-rank-" +
                           std::to_string(rank) + ".csv";
  std::ofstream file(path);
  constexpr const char* names[] = {"host",     "compute_other", "mpi",
                                   "mpi_wait", "gpu_wait",      "task_wait"};
  static_assert(std::size(names) == kTimeCount);
  file << std::setprecision(15) << "rank,window,region,calls";
  for (const auto* name : names)
    file << ',' << name << "_ns";
  file << ",steps";
  for (const auto* name : names)
    file << ',' << name << "_mean_ns," << name << "_std_ns";
  for (const auto* name : names)
    file << ',' << name << "_call_mean_ns," << name << "_call_std_ns";
  file << '\n';

  const int cycle = static_cast<int>(Region::Cycle);
  const int steadySteps = static_cast<int>(steady[cycle].calls.load());
  const int allSteps =
      steadySteps + static_cast<int>(warmup[cycle].calls.load());
  for (int r = 0; r < kRegionCount; ++r) {
    Times totals{};
    std::array<double, kTimeCount> callSquares{};
    std::int64_t calls = 0;
    // Each successive window includes the preceding one.
    auto write = [&](const char* window, const RegionTotals& row, int steps) {
      const auto added = row.times();
      calls += row.calls.load();
      file << rank << ',' << window << ',' << kRegionNames[r] << ',' << calls;
      for (std::size_t i = 0; i < totals.size(); ++i) {
        totals[i] += added[i];
        file << ',' << totals[i];
      }
      steps = stepSamples(r, steps);
      file << ',' << steps;
      for (std::size_t i = 0; i < totals.size(); ++i) {
        const auto first = &row == &warmup[r] ? added[i] : 0;
        const double variance = cycles[r][i].variance(totals[i], steps, first);
        file << ',' << sampleMean(totals[i], steps) << ','
             << std::sqrt(variance);
      }
      for (std::size_t i = 0; i < totals.size(); ++i) {
        callSquares[i] += row.callSquares[i].load(std::memory_order_relaxed);
        const double variance =
            sampleVariance(totals[i], callSquares[i], calls);
        file << ',' << sampleMean(totals[i], calls) << ','
             << std::sqrt(variance);
      }
      file << '\n';
    };
    write("steady", steady[r], steadySteps);
    write("loop", warmup[r], allSteps);
    write("run", outside[r], 0);
  }
  file.close();
  if (!file) {
    std::fprintf(stderr, "Rank %d could not write timing report %s\n", rank,
                 path.c_str());
    return false;
  }
  if (rank == 0)
    std::printf("Per-rank stage timers: %s/timing-from-%d-rank-<rank>.csv\n",
                directory.c_str(), firstCycle);
  return true;
}
#endif
#endif // stage timers

} // namespace profiling
