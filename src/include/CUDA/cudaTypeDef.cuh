#ifndef CUDA_TYPE_DEF_CUH
#define CUDA_TYPE_DEF_CUH

#ifndef HIPIFLY
#include "cuda_fp16.h"
#include <cuda.h>
#include <cuda_runtime.h>
#define WARP_SIZE (32)
inline constexpr uint32_t WARP_FULL_MASK = 0xFFFFFFFF;
using warp_mask_t = uint32_t;
#else
#include "hipifly.hpp"
#define WARP_SIZE (64)
inline constexpr uint64_t WARP_FULL_MASK = 0xFFFFFFFFFFFFFFFF;
using warp_mask_t = uint64_t;

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == WARP_SIZE,
              "HIP kernels require wave64");
#elif __has_builtin(__builtin_amdgcn_is_invocable)
// Newer HIP compilers expose the 32-bit ballot only in wave32 mode.
static_assert(!__builtin_amdgcn_is_invocable(__builtin_amdgcn_ballot_w32),
              "HIP kernels require wave64");
#endif
#endif
#endif

#include <cstdint>
#include <iostream>
#include <limits>
#include <new>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

/** Threads per block of most of the solver's kernels. */
inline constexpr int DEFAULT_BLOCK_SIZE = 256;
/** Threads per block of the compaction (compactParticles1) and of the moment
 *  deposit of the unsorted tail (momentKernelNew). */
inline constexpr int SMALL_BLOCK_SIZE = 128;

// ── Portable warp intrinsic helpers (defined once, used everywhere) ──
// Only available in device compilation units (.cu files compiled by nvcc/hipcc)
#if defined(__CUDACC__) || defined(__HIPCC__)

// Portable warp-wide reduction with op (works for any WARP_SIZE): the whole
// warp calls it, the result is in lane 0
template <typename T, typename Op>
__device__ __forceinline__ T warp_reduce(T val, Op op) {
  for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
    val = op(val, __shfl_down_sync(WARP_FULL_MASK, val, offset));
  return val;
}

// Portable warp-wide sum reduction (works for any WARP_SIZE)
template <typename T> __device__ __forceinline__ T warp_reduce_sum(T val) {
  return warp_reduce(val, [](T a, T b) { return a + b; });
}

// Add one count per active lane, with one atomic per distinct key.
// Reflection also needs each lane's slot in the reserved range.
template <bool ReturnSlot>
__device__ __forceinline__ auto warpGroupIncrement(int* counters, int key) {
  const warp_mask_t active = __activemask();
#if !defined(HIPIFLY)
  const warp_mask_t peers = __match_any_sync(active, key);
#else
  // Older HIP versions expose ballot and shuffle without a match intrinsic.
  warp_mask_t remaining = active;
  warp_mask_t peers;
  for (;;) {
    const int first = __ffs(remaining) - 1;
    const int firstKey = __shfl_sync(remaining, key, first);
    peers = __ballot_sync(remaining, key == firstKey);
    if (key == firstKey)
      break;
    remaining &= ~peers;
  }
#endif
  const int lane = threadIdx.x & (WARP_SIZE - 1);
  const int leader = __ffs(peers) - 1;
  int base = 0;
  if (lane == leader)
    base = atomicAdd(counters + key, __popc(peers));
  if constexpr (ReturnSlot)
    return __shfl_sync(peers, base, leader) +
           __popc(peers & ((warp_mask_t{1} << lane) - 1));
}

// isfinite of a double from its high word (the exponent is not all ones):
// integer operations, while a double compare is slow on consumer GPUs (FP64
// at 1/64 rate) and the compilers turn a test on the whole 64 bits back into
// it. A float compare is fast everywhere.
__device__ __forceinline__ bool isfinite_fast(double x) {
  return (__double2hiint(x) & 0x7ff00000) != 0x7ff00000;
}
__device__ __forceinline__ bool isfinite_fast(float x) { return isfinite(x); }

#endif // __CUDACC__ || __HIPCC__

using cudaTypeSingle = float;
using cudaTypeDouble = double;

using cudaTypeHalf = __half;

using cudaCommonType = cudaTypeDouble;
using cudaParticleType = cudaTypeDouble;
using cudaFieldType =
    cudaTypeDouble; // type for the field array from host to device
using cudaMomentType = cudaTypeDouble; // MUST be DOUBLE now, type for the
                                       // moment array from device to host

// ── Semantic alias for the EM field solver (arrays, Krylov vectors, scalars).
// Changing this to float requires migrating GPUFieldArray, all GPU solver
// kernel APIs (GPUBlas, GPUStencils, GPUPhysicsKernels, GPUMaxwellLocal,
// GPUHaloComm), MPI halo/reduction paths, and host↔device sync conversion
// kernels.
using cudaSolverType = cudaCommonType;

// ── Compile-time guards: prevent silent type corruption when changing the
//    common or moment type before all paths are fully migrated.
static_assert(
    std::is_same<cudaCommonType, double>::value,
    "GPU field solver (stencils, MPI halos, host sync) still assumes "
    "cudaCommonType == double. Migrate all GPU solver APIs before relaxing.");
static_assert(std::is_same<cudaMomentType, double>::value,
              "gpuScatterMomentsD2D still assumes cudaMomentType == double. "
              "Add a type-conversion kernel before changing cudaMomentType.");

// ── Per-field particle types; phase-space fields are floating point, IDs are
// integers. ──
using cudaPclType_U = cudaTypeDouble; // velocity x
using cudaPclType_V = cudaTypeDouble; // velocity y
using cudaPclType_W = cudaTypeDouble; // velocity z
using cudaPclType_Q = cudaTypeDouble; // charge
using cudaPclType_X = cudaTypeDouble; // position x
using cudaPclType_Y = cudaTypeDouble; // position y
using cudaPclType_Z = cudaTypeDouble; // position z
using cudaPclType_ID = std::uint64_t; // particle ID

inline constexpr cudaPclType_ID PARTICLE_ID_INVALID =
    std::numeric_limits<cudaPclType_ID>::max();

template <class T, int dim2, int dim3, int dim4>
using cudaTypeArray4 = T (*)[dim2][dim3][dim4];

template <class T, int dim2, int dim3> using cudaTypeArray3 = T (*)[dim2][dim3];

template <class T, int dim2> using cudaTypeArray2 = T (*)[dim2];

template <class T> using cudaTypeArray1 = T*;

// Keep the exception formatter out of every successful CUDA/HIP call.
// The header also serves standalone device tests without the solver library.
[[noreturn, gnu::cold, gnu::noinline]] __host__ inline void
throwDeviceError(cudaError_t code, const char* file, int line) {
  std::ostringstream message;
  message << "CUDA Check: " << cudaGetErrorString(code) << " File: " << file
          << " Line: " << line;
  throw std::runtime_error(message.str());
}

__host__ inline void cudaCheck(cudaError_t code, const char* file, int line) {
  if (code != cudaSuccess)
    throwDeviceError(code, file, line);
}

#define cudaErrChk(call) cudaCheck((call), __FILE__, __LINE__)

/////////////////////////////////// Stream priorities

/** The GPU work that overlaps, by priority: the halo exchange of the field
 *  solver, the field solver, and the diagnostics (data analysis, heat flux)
 *  that run during the field solve. */
enum class StreamPriority { Halo, FieldSolver, Diagnostic };

/**
 * A non-blocking stream (no implicit synchronisation with the legacy default
 * stream) of the priority. The device range is least >= 0 >= greatest (a
 * lower number is a higher priority), 0 being the priority of
 * cudaStreamCreate (the particle streams): [0, -5] on recent NVIDIA GPUs,
 * [1, -1] with HIP. The halo stream gets the greatest priority; the field
 * solver the next one if that is still higher than 0, else the greatest too;
 * the diagnostics the least.
 */
__host__ inline cudaStream_t createPriorityStream(StreamPriority priority) {
  int least = 0, greatest = 0;
  cudaErrChk(cudaDeviceGetStreamPriorityRange(&least, &greatest));
  int value = least;
  if (priority == StreamPriority::Halo)
    value = greatest;
  else if (priority == StreamPriority::FieldSolver)
    value = greatest + 1 < 0 ? greatest + 1 : greatest;
  cudaStream_t stream;
  cudaErrChk(
      cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, value));
  return stream;
}

/////////////////////////////////// CUDA data alignment

#ifndef HIPIFLY

#if defined(__CUDACC__) // NVCC
#define CUDA_ALIGN(n) __align__(n)
#else
#define CUDA_ALIGN(n)
#endif

#else

#if defined(__HIPCC__) // HIPCC
#define CUDA_ALIGN(n) __align__(n)
#else
#define CUDA_ALIGN(n)
#endif

#endif

/////////////////////////////////// Kernel parameters by value

// A warp can broadcast a kernel parameter load when its lanes read the same
// address. On NVCC >= 11.7, __grid_constant__ also preserves the grid-wide
// address of a const by-value parameter when a kernel takes its address.
// KERNEL_CONSTANT_BY_ADDRESS selects that path. HIP and older NVCC use
// ordinary by-value parameters.
#if !defined(HIPIFLY) && defined(__NVCC__) &&                                  \
    (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1107)
#define KERNEL_CONSTANT __grid_constant__
#define KERNEL_CONSTANT_BY_ADDRESS 1
#else
#define KERNEL_CONSTANT
#define KERNEL_CONSTANT_BY_ADDRESS 0
#endif

/** Row-major [i][j][k], z contiguous. Keep the caller's index width. */
template <class Index>
__host__ __device__ constexpr Index stencilIdx(Index i, Index j, Index k,
                                               Index ny, Index nz) {
  return (i * ny + j) * nz + k;
}

/**
 * @brief Convert a 3D index tuple to a flat row-major index.
 * @param dim1 Extent of the first dimension.
 * @param dim2 Extent of the second dimension.
 * @param dim3 Extent of the third dimension.
 * @param index1 Index along the first dimension.
 * @param index2 Index along the second dimension.
 * @param index3 Index along the third dimension.
 * @return Flattened row-major index.
 */
__host__ __device__ inline uint32_t
toOneDimIndex(uint32_t dim1, uint32_t dim2, uint32_t dim3, uint32_t index1,
              uint32_t index2, uint32_t index3) {
  return stencilIdx(index1, index2, index3, dim2, dim3);
}

/**
 * @brief Convert a 4D index tuple to a flat row-major index.
 * @param dim1 Extent of the first dimension.
 * @param dim2 Extent of the second dimension.
 * @param dim3 Extent of the third dimension.
 * @param dim4 Extent of the fourth dimension.
 * @param index1 Index along the first dimension.
 * @param index2 Index along the second dimension.
 * @param index3 Index along the third dimension.
 * @param index4 Index along the fourth dimension.
 * @return Flattened row-major index.
 */
__host__ __device__ inline uint32_t
toOneDimIndex(uint32_t dim1, uint32_t dim2, uint32_t dim3, uint32_t dim4,
              uint32_t index1, uint32_t index2, uint32_t index3,
              uint32_t index4) {
  return stencilIdx(index1, index2, index3, dim2, dim3) * dim4 + index4;
}

////////////////////////////////// Pinned memory allocation

__host__ inline void* allocateHostPinnedMem(size_t typeSize, size_t num) {
  void* ptr = nullptr;
  if (typeSize && num > std::numeric_limits<size_t>::max() / typeSize)
    throw std::bad_array_new_length();
  cudaErrChk(cudaHostAlloc(&ptr, typeSize * num, cudaHostAllocDefault));
  return ptr;
}

template <typename T, typename... Args> T* newHostPinnedObject(Args&&... args) {
  void* storage = allocateHostPinnedMem(sizeof(T), 1);
  try {
    return ::new (storage) T(std::forward<Args>(args)...);
  } catch (...) {
    (void)cudaFreeHost(storage);
    throw;
  }
}

template <typename T> void deleteHostPinnedObject(T* ptr) {
  ptr->~T();
  cudaErrChk(cudaFreeHost(ptr));
}

/**
 * @brief The std allocator of page-locked host memory. Every copy between
 * the host and the device has page-locked memory on its host side, allocated
 * so where it is created: the objects of newHostPinnedObject, the vectors of
 * this allocator (PinnedVector), the pinned_array host arrays (Alloc.h).
 */
template <typename T> struct PinnedAllocator {
  using value_type = T;
  PinnedAllocator() = default;
  template <typename U> PinnedAllocator(const PinnedAllocator<U>&) {}
  T* allocate(size_t count) {
    return (T*)allocateHostPinnedMem(sizeof(T), count);
  }
  // no throw: it runs in destructors
  void deallocate(T* ptr, size_t) { (void)cudaFreeHost(ptr); }
  template <typename U> bool operator==(const PinnedAllocator<U>&) const {
    return true;
  }
  template <typename U> bool operator!=(const PinnedAllocator<U>&) const {
    return false;
  }
};

/** A std::vector in page-locked host memory: a host buffer that is copied to
 *  or from the device is one, from where it is created. A large one (MBs) is
 *  slow to allocate: keep it where it is copied again. */
template <typename T> using PinnedVector = std::vector<T, PinnedAllocator<T>>;

////////////////////////////////// Round up to
template <typename T>
__host__ __device__ inline T getGridSize(T threadNum, T blockSize) {
  return threadNum / blockSize + (threadNum % blockSize != 0);
}

#endif // CUDA_TYPE_DEF_CUH
