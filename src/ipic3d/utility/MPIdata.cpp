/* iPIC3D was originally developed by Stefano Markidis and Giovanni Lapenta.
 * This release was contributed by Alec Johnson and Ivy Bo Peng.
 * Publications that use results from iPIC3D need to properly cite
 * 'S. Markidis, G. Lapenta, and Rizwan-uddin. "Multi-scale simulations of
 * plasma with iPIC3D." Mathematics and Computers in Simulation 80.7 (2010):
 * 1509-1519.'
 *
 *        Copyright 2015 KTH Royal Institute of Technology
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "MPIdata.h"
#include "errors.h"
#include "ompdefs.h" // for omp_get_max_threads
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <thread>

int MPIdata::rank = -1;
int MPIdata::nprocs = -1;
static std::thread::id mainThread;

bool MPIdata::onMainThread() noexcept {
  return std::this_thread::get_id() == mainThread;
}

#ifndef NO_MPI
MPI_Comm MPIdata::PIC_COMM = MPI_COMM_NULL;

MPIErrorText::MPIErrorText(int code) {
  int length = 0;
  if (MPI_Error_string(code, text, &length) == MPI_SUCCESS && length > 0 &&
      length <= MPI_MAX_ERROR_STRING)
    text[length] = '\0';
  else
    std::snprintf(text, sizeof(text), "MPI error %d", code);
}

[[noreturn]] void MPIdata::abortMPI(MPI_Comm comm, int error,
                                    const char* context, const char* operation,
                                    int count, const MPI_Status* statuses) {
  fprintf_fileLine(stderr, "ERROR", __func__, __FILE__, __LINE__,
                   "%s MPI failure in %s: %s", context, operation,
                   MPIErrorText(error).text);
  // MPI_STATUSES_IGNORE can be a non-null sentinel. Only an in-status
  // failure defines the per-request MPI_ERROR fields.
  int errorClass;
  if (statuses && statuses != MPI_STATUSES_IGNORE &&
      MPI_Error_class(error, &errorClass) == MPI_SUCCESS &&
      errorClass == MPI_ERR_IN_STATUS) {
    for (int i = 0; i < count; ++i) {
      const int code = statuses[i].MPI_ERROR;
      if (code != MPI_SUCCESS)
        fprintf_fileLine(stderr, "ERROR", __func__, __FILE__, __LINE__,
                         "%s request %d: %s", context, i,
                         code == MPI_ERR_PENDING ? "pending"
                                                 : MPIErrorText(code).text);
    }
  }
  MPI_Abort(comm, error);
  std::abort();
}
#endif

// An exception escaping a task normally reaches the MPI thread via
// awaitTask. For an uncaught exception elsewhere, try to stop the other
// ranks too. MPI_Abort from a secondary thread exceeds MPI_THREAD_FUNNELED.
[[noreturn]] static void abortAllRanks() {
  const char* error = "std::terminate called";
  // keeps the exception, and so its what(), alive
  const std::exception_ptr exception = std::current_exception();
  if (exception) {
    try {
      std::rethrow_exception(exception);
    } catch (const std::exception& e) {
      error = e.what();
    } catch (...) {
      error = "an exception of unknown type";
    }
  }
  std::fflush(stdout);
  std::fprintf(
      stderr, "[!] Fatal error on rank %d%s: %s\n", MPIdata::get_rank(),
      MPIdata::onMainThread() ? "" : " (on a secondary thread)", error);
  std::fflush(stderr);
#ifndef NO_MPI
  int initialized = 0, finalized = 0;
  MPI_Initialized(&initialized);
  MPI_Finalized(&finalized);
  if (initialized && !finalized)
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
#endif
  std::abort();
}

void MPIdata::init(int* argc, char*** argv) {
  assert(rank == -1);
  mainThread = std::this_thread::get_id();
  std::set_terminate(abortAllRanks);

#ifdef NO_MPI
  rank = 0;
  nprocs = 1;
#else
  constexpr int required = MPI_THREAD_FUNNELED;
  int provided;
  const int result = MPI_Init_thread(argc, argv, required, &provided);
  if (result != MPI_SUCCESS)
    eprintf("MPI_Init_thread failed with code %d", result);

  constexpr char context[] = "MPI initialization";
  checkMPI(MPI_COMM_WORLD, MPI_Comm_dup(MPI_COMM_WORLD, &PIC_COMM), context,
           "MPI_Comm_dup");
  checkMPI(PIC_COMM, MPI_Comm_rank(PIC_COMM, &rank), context, "MPI_Comm_rank");
  checkMPI(PIC_COMM, MPI_Comm_size(PIC_COMM, &nprocs), context,
           "MPI_Comm_size");
  if (rank == 0 && provided < required)
    std::fprintf(stderr,
                 "[!] Warning: MPI thread level %d is below the required "
                 "MPI_THREAD_FUNNELED (%d)\n",
                 provided, required);
#endif
}

[[noreturn]] void MPIdata::exit(int code) {
  finalize_mpi();
  ::exit(code);
}

void MPIdata::finalize_mpi() {
#ifndef NO_MPI
  MPI_Finalize();
#endif
}

void MPIdata::Print() {
  printf("\n"
         "Number of processes = %d\n"
         "-------------------------\n"
         "Number of threads = %d\n"
         "-------------------------\n",
         get_nprocs(), omp_get_max_threads());
}
