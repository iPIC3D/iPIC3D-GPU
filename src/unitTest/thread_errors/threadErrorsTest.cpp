/**
 * @file threadErrorsTest.cpp
 * @brief Rank 1 reports a failure while rank 0 waits in a collective.
 * Exercise an awaited task, an uncaught thread exception, mixed request
 * statuses and an actual truncated receive. The launcher checks MPI_Abort.
 */

#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

#include "MPIdata.h"
#include "asserts.h"
#include "errors.h"
#include "ompdefs.h"
#include "threadPool.hpp"

namespace {

#ifndef NDEBUG
static_assert(diagnostics::divides(-1, std::numeric_limits<int>::min()));
static_assert(!diagnostics::divides(0, 7));
static_assert(diagnostics::divides(-3, 6u));
static_assert(diagnostics::divides(3u, -6));
static_assert(!diagnostics::divides(3u, -1));
#endif

// ThreadPool workers and OpenMP threads share a stream while the main
// thread is the only one allowed to use MPI. Check complete records in any
// order, including their rank and the OpenMP thread that produced them.
void checkMessages() {
  std::unique_ptr<FILE, int (*)(FILE*)> file(std::tmpfile(), std::fclose);
  if (!file)
    throw std::runtime_error("cannot open diagnostic test file");
  constexpr int workers = 4, records = 64;
  auto write = [&](int worker) {
    for (int i = 0; i < records; ++i)
      fprintf_fileLine(file.get(), "DEBUG", "work", "/dir/test.cpp", 7,
                       "worker %d record %d", worker, i);
  };
  int team = 1;
  {
    ThreadPool pool(workers);
    for (int i = 0; i < workers; ++i)
      pool.enqueue(write, i);
#ifdef _OPENMP
#pragma omp parallel num_threads(workers)
    {
#pragma omp single
      team = omp_get_num_threads();
      write(workers + omp_get_thread_num());
    }
#else
    write(workers);
#endif
  }

  constexpr auto limit = diagnostics::kRecordBytes;
  const std::string longText(2 * limit, 'z');
  fprintf_fileLine(file.get(), "WARNING", "work", "test.cpp", 7, "%s",
                   longText.c_str());
  fprintf_fileLine(file.get(), "DEBUG", longText.c_str(), "test.cpp", 7,
                   "body");
  std::rewind(file.get());
  // Tasks can interleave, but each task writes its records in order.
  char line[limit + 1];
  int next[2 * workers] = {};
  for (int i = 0; i < (workers + team) * records; ++i) {
    if (!std::fgets(line, sizeof(line), file.get()))
      throw std::runtime_error("missing diagnostic");
    int rank, worker, record, end = 0;
#ifdef _OPENMP
    int thread;
    std::sscanf(line, "(%d.%d) DEBUG work(), test.cpp:7: worker %d record %d%n",
                &rank, &thread, &worker, &record, &end);
#else
    std::sscanf(line, "(%d)DEBUG work(), test.cpp:7: worker %d record %d%n",
                &rank, &worker, &record, &end);
#endif
    if (!end || std::strcmp(line + end, "\n") || rank != MPIdata::get_rank() ||
        worker < 0 || worker >= workers + team || record != next[worker]++ ||
        record >= records)
      throw std::runtime_error("interleaved or invalid diagnostic");
#ifdef _OPENMP
    if (thread != (worker < workers ? 0 : worker - workers))
      throw std::runtime_error("wrong OpenMP thread in diagnostic");
#endif
  }
  for (int i = 0; i < 2; ++i)
    if (!std::fgets(line, sizeof(line), file.get()) ||
        std::strlen(line) != limit || std::strcmp(line + limit - 4, "...\n"))
      throw std::runtime_error("incorrect diagnostic truncation");
  if (std::fgetc(file.get()) != EOF)
    throw std::runtime_error("extra diagnostic text");
}

[[noreturn]] void fail() { throw std::runtime_error("injected failure"); }

void raise(const std::string& kind) {
  if (kind == "task") {
    ThreadPool pool(1);
    bool described = false;
    const auto name = [&] {
      described = true;
      return "test task";
    };
    auto success = pool.enqueueNamed([] { return 42; }, name);
    if (awaitTask(success) != 42 || described)
      throw std::runtime_error("successful wait formatted an error");
    auto failure = pool.enqueueNamed(fail, name);
    awaitTask(failure);
  } else if (kind == "status") {
    if (fcmp(std::numeric_limits<double>::quiet_NaN(), 1., 0.) == 0 ||
        fcmp(1., 1.25, 0.25) != 0)
      throw std::runtime_error("incorrect assertion tolerance");
    checkMessages();
    MPI_Status statuses[3]{};
    statuses[0].MPI_ERROR = MPI_SUCCESS;
    statuses[1].MPI_ERROR = MPI_ERR_TRUNCATE;
    statuses[2].MPI_ERROR = MPI_ERR_PENDING;
    MPIdata::checkMPI(MPI_COMM_WORLD, MPI_ERR_IN_STATUS, "halo test",
                      "MPI_Waitall", 3, statuses);
  } else if (kind == "truncate") {
    // Use a real peer. Some MPI libraries optimise same-rank messages.
    MPI_Comm comm = MPIdata::get_PicGlobalComm();
    MPI_Comm_set_errhandler(comm, MPI_ERRORS_RETURN);
    MPIdata::waitAll(comm, "empty", 0, nullptr);
    int value;
    MPI_Request request;
    MPI_Status status;
    MPIdata::checkMPI(comm, MPI_Irecv(&value, 1, MPI_INT, 0, 0, comm, &request),
                      "short receive", "MPI_Irecv");
    MPIdata::waitAll(comm, "short receive", 1, &request, &status);
  } else if (kind == "thread") {
    std::thread worker(fail);
    worker.join();
  } else {
    std::printf("unknown case %s\n", kind.c_str());
  }
}

} // namespace

int main(int argc, char** argv) {
  MPIdata::init(&argc, &argv);
  std::string kind;
  for (int i = 1; i + 1 < argc; i++)
    if (std::string(argv[i]) == "--case")
      kind = argv[i + 1];
  if (MPIdata::get_nprocs() != 2) {
    std::fprintf(stderr, "run on 2 ranks\n");
    MPIdata::finalize_mpi();
    return 1;
  }
  if (MPIdata::get_rank() == 1)
    raise(kind);
  else if (kind == "truncate") {
    const int pair[2] = {1, 2};
    MPI_Send(pair, 2, MPI_INT, 1, 0, MPIdata::get_PicGlobalComm());
  }
  MPI_Barrier(MPI_COMM_WORLD); // rank 0 waits here for rank 1
  std::printf("rank %d: no error ended the run\n", MPIdata::get_rank());
  MPIdata::finalize_mpi();
  return 0;
}
