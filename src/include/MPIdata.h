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

/***************************************************************************
  MPIdata.h  -  MPI data and methods wrapper
  -------------------
begin                : Fri Jun 4 2004
copyright            : (C) 2004 Los Alamos National Laboratory
developers           : Stefano Markidis, Giovanni Lapenta
email                : markidis@lanl.gov, lapenta@lanl.gov
 ***************************************************************************/

#ifndef MPI_DATA_H
#define MPI_DATA_H
#include <cstdio>
#ifndef NO_MPI
#include <mpi.h>

// Own the translated text for the lifetime of the diagnostic.
struct MPIErrorText {
  explicit MPIErrorText(int code);
  char text[MPI_MAX_ERROR_STRING + 1];
};
#endif

/** Process-wide MPI state. Initialise on the main thread before starting
 *  workers. Diagnostics may read the cached rank without calling MPI. */
class MPIdata {
public:
  static void init(int*, char***);
  static void finalize_mpi();
  [[noreturn]] static void exit(int code);
  static void Print();
  static int get_rank() noexcept { return rank; }
  static int get_nprocs() noexcept { return nprocs; }
  static bool onMainThread() noexcept;
#ifndef NO_MPI
  // The common case is a single branch. Error translation stays off the
  // success path, including when rank timing wraps the MPI calls.
  static void checkMPI(MPI_Comm comm, int error, const char* context,
                       const char* operation, int count = 0,
                       const MPI_Status* statuses = nullptr) {
    if (error != MPI_SUCCESS)
      abortMPI(comm, error, context, operation, count, statuses);
  }

  static void waitAll(MPI_Comm comm, const char* context, int count,
                      MPI_Request* requests,
                      MPI_Status* statuses = MPI_STATUSES_IGNORE) {
    if (count != 0)
      checkMPI(comm, MPI_Waitall(count, requests, statuses), context,
               "MPI_Waitall", count, statuses);
  }
  static MPI_Comm get_PicGlobalComm() noexcept { return PIC_COMM; }
#endif

private:
  MPIdata() = delete;
#ifndef NO_MPI
  [[noreturn]] static void abortMPI(MPI_Comm comm, int error,
                                    const char* context, const char* operation,
                                    int count, const MPI_Status* statuses);

  static MPI_Comm PIC_COMM;
#endif
  static int rank;
  static int nprocs;
};

#define printf0(...)                                                           \
  (MPIdata::get_rank() == 0 ? (void)std::printf(__VA_ARGS__) : (void)0)

#endif // MPI_DATA_H
