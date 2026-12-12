#ifndef IPIC3D_RANK_TIMING_CALLS_H
#define IPIC3D_RANK_TIMING_CALLS_H

// Pre-included by CMake only for TIME_RANKS builds. Device compilation keeps
// the vendor's device APIs. Read the native declarations before the aliases.
#if defined(IPIC3D_TIME_RANKS) && !defined(__CUDA_ARCH__) &&                   \
    !defined(__HIP_DEVICE_COMPILE__)
#include "HostActivity.h"
#include <mpi.h>
#ifdef HIPIFLY
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

namespace profiling::rankCalls {

// Take the parameter types from the installed API. Argument evaluation and
// conversion finish before timing starts, including any nested API calls.
template <HostActivity activity, const auto& nativeCall, class Result,
          class... Args>
constexpr auto timedFunction(Result (*)(Args...)) -> Result (*)(Args...) {
  return [](Args... args) -> Result {
    ActivityTimer timer(activity);
    return nativeCall(args...);
  };
}

// Expand the vendor's call here, while its original macros (e.g. per-thread
// default streams) are still in effect. Expose a function with the native
// signature so qualified calls and taking a function address also work.
#define IPIC3D_BIND_CALL(api, activity)                                        \
  inline constexpr auto native_##api = [](auto... args) {                      \
    return api(args...);                                                       \
  };                                                                           \
  inline constexpr auto& timed_##api =                                         \
      *timedFunction<HostActivity::activity, native_##api>(&api)

IPIC3D_BIND_CALL(MPI_Allreduce, Mpi);
#undef MPI_Allreduce
#define MPI_Allreduce profiling::rankCalls::timed_MPI_Allreduce
IPIC3D_BIND_CALL(MPI_Bcast, Mpi);
#undef MPI_Bcast
#define MPI_Bcast profiling::rankCalls::timed_MPI_Bcast
IPIC3D_BIND_CALL(MPI_Gather, Mpi);
#undef MPI_Gather
#define MPI_Gather profiling::rankCalls::timed_MPI_Gather
IPIC3D_BIND_CALL(MPI_Reduce, Mpi);
#undef MPI_Reduce
#define MPI_Reduce profiling::rankCalls::timed_MPI_Reduce
IPIC3D_BIND_CALL(MPI_Irecv, Mpi);
#undef MPI_Irecv
#define MPI_Irecv profiling::rankCalls::timed_MPI_Irecv
IPIC3D_BIND_CALL(MPI_Isend, Mpi);
#undef MPI_Isend
#define MPI_Isend profiling::rankCalls::timed_MPI_Isend
IPIC3D_BIND_CALL(MPI_Recv_init, Mpi);
#undef MPI_Recv_init
#define MPI_Recv_init profiling::rankCalls::timed_MPI_Recv_init
IPIC3D_BIND_CALL(MPI_Send_init, Mpi);
#undef MPI_Send_init
#define MPI_Send_init profiling::rankCalls::timed_MPI_Send_init
IPIC3D_BIND_CALL(MPI_Startall, Mpi);
#undef MPI_Startall
#define MPI_Startall profiling::rankCalls::timed_MPI_Startall
IPIC3D_BIND_CALL(MPI_Ibarrier, Mpi);
#undef MPI_Ibarrier
#define MPI_Ibarrier profiling::rankCalls::timed_MPI_Ibarrier
IPIC3D_BIND_CALL(MPI_Test, Mpi);
#undef MPI_Test
#define MPI_Test profiling::rankCalls::timed_MPI_Test

IPIC3D_BIND_CALL(MPI_Barrier, MpiWait);
#undef MPI_Barrier
#define MPI_Barrier profiling::rankCalls::timed_MPI_Barrier
IPIC3D_BIND_CALL(MPI_Wait, MpiWait);
#undef MPI_Wait
#define MPI_Wait profiling::rankCalls::timed_MPI_Wait
IPIC3D_BIND_CALL(MPI_Waitall, MpiWait);
#undef MPI_Waitall
#define MPI_Waitall profiling::rankCalls::timed_MPI_Waitall
IPIC3D_BIND_CALL(MPI_Waitany, MpiWait);
#undef MPI_Waitany
#define MPI_Waitany profiling::rankCalls::timed_MPI_Waitany

#ifdef HIPIFLY
// hipifly.hpp maps the CUDA spellings to these HIP calls.
IPIC3D_BIND_CALL(hipDeviceSynchronize, GpuWait);
#undef hipDeviceSynchronize
#define hipDeviceSynchronize profiling::rankCalls::timed_hipDeviceSynchronize
IPIC3D_BIND_CALL(hipEventSynchronize, GpuWait);
#undef hipEventSynchronize
#define hipEventSynchronize profiling::rankCalls::timed_hipEventSynchronize
IPIC3D_BIND_CALL(hipStreamSynchronize, GpuWait);
#undef hipStreamSynchronize
#define hipStreamSynchronize profiling::rankCalls::timed_hipStreamSynchronize
#else
IPIC3D_BIND_CALL(cudaDeviceSynchronize, GpuWait);
#undef cudaDeviceSynchronize
#define cudaDeviceSynchronize profiling::rankCalls::timed_cudaDeviceSynchronize
IPIC3D_BIND_CALL(cudaEventSynchronize, GpuWait);
#undef cudaEventSynchronize
#define cudaEventSynchronize profiling::rankCalls::timed_cudaEventSynchronize
IPIC3D_BIND_CALL(cudaStreamSynchronize, GpuWait);
#undef cudaStreamSynchronize
#define cudaStreamSynchronize profiling::rankCalls::timed_cudaStreamSynchronize
#endif

#undef IPIC3D_BIND_CALL

} // namespace profiling::rankCalls

#endif // TIME_RANKS, host pass
#endif
