#ifndef GPU_BLAS_CUH
#define GPU_BLAS_CUH

/**
 * @file GPUBlas.cuh
 * @brief GPU BLAS-like operations for the iPIC3D GPU field solver.
 *
 * Element-wise vector operations (fill, scale, sum, sub, addscale, add a
 * constant, neg), reduction operations (dot product, norm, sum, the batched
 * dots of an Arnoldi step) and ordered basis updates (gpuAccumulateBasis)
 * on flat device arrays, and the signed box sums and updates of the
 * cleaning null spaces.
 * Also provides the Krylov <-> physical packing kernels (gpuPhys2Solver*,
 * gpuSolver2Phys*).
 *
 * All operations work on raw device pointers (cudaSolverType*) and can be
 * used with GPUFieldArray3::devPtr(), GPUFieldArray4::speciesPtr(), and
 * GPUKrylovVector::devPtr().
 */

#include "SolverConfig.h"
#include "cudaTypeDef.cuh"
#include <cstddef>

// =========================================================================
//  Element-wise operations (flat device pointers, size n)
// =========================================================================

/** d[i] = val  for i=0..n-1.  Uses cudaMemset for val==0. */
template <class T>
void gpuEqValue(T* d, T val, size_t n, cudaStream_t stream = 0);

/** d[i] *= alfa */
void gpuScale(cudaSolverType* d, cudaSolverType alfa, size_t n,
              cudaStream_t stream = 0);

/** dst[i] = src[i] * alfa */
void gpuScaleCopy(cudaSolverType* dst, const cudaSolverType* src,
                  cudaSolverType alfa, size_t n, cudaStream_t stream = 0);

/** dst[i] += src[i] */
void gpuSum(cudaSolverType* dst, const cudaSolverType* src, size_t n,
            cudaStream_t stream = 0);

/** res[i] = a[i] - b[i] */
void gpuSubRes(cudaSolverType* res, const cudaSolverType* a,
               const cudaSolverType* b, size_t n, cudaStream_t stream = 0);

/** dst[i] += alfa * src[i] */
void gpuAddscale(cudaSolverType alfa, cudaSolverType* dst,
                 const cudaSolverType* src, size_t n, cudaStream_t stream = 0);

/** dst[i] = beta*dst[i] + alfa*src[i]  (not used) */
void gpuAddscale2(cudaSolverType alfa, cudaSolverType beta, cudaSolverType* dst,
                  const cudaSolverType* src, size_t n, cudaStream_t stream = 0);

/** Arnoldi projection subtracts a combination of V. The solution update
 *  adds a combination of V or Z. Apply host coefficients in basis order,
 *  with the same rounding as successive gpuAddscale calls. */
enum class BasisOp { Add, Subtract };
inline constexpr int kMaxCombination = iPic3D::kMaxRestartLength;
void gpuAccumulateBasis(BasisOp op, cudaSolverType* dst,
                        const cudaSolverType* basis, size_t stride, int count,
                        size_t n, const cudaSolverType* coef,
                        cudaStream_t stream = 0);

/** d[i] += c  (not used) */
void gpuAddConst(cudaSolverType* d, cudaSolverType c, size_t n,
                 cudaStream_t stream = 0);

/** d[i] = -d[i]  (not used) */
void gpuNeg(cudaSolverType* d, size_t n, cudaStream_t stream = 0);

/** dst = src  (device-to-device memcpy) */
void gpuEq(cudaSolverType* dst, const cudaSolverType* src, size_t n,
           cudaStream_t stream = 0);

// =========================================================================
//  Fused triple operations (3 arrays in one kernel launch)
// =========================================================================

/** dX[i] = -dX[i];  dY[i] = -dY[i];  dZ[i] = -dZ[i];  (not used currently;
 *  the image-reference test uses it as reference) */
void gpuNeg3(cudaSolverType* dX, cudaSolverType* dY, cudaSolverType* dZ,
             size_t n, cudaStream_t stream = 0);

/** dstX[i] -= srcX[i]; dstY -= srcY; dstZ -= srcZ;  (not used currently;
 *  the image-reference test uses it as reference) */
void gpuSub3(cudaSolverType* dstX, const cudaSolverType* srcX,
             cudaSolverType* dstY, const cudaSolverType* srcY,
             cudaSolverType* dstZ, const cudaSolverType* srcZ, size_t n,
             cudaStream_t stream = 0);

/** dX[i] *= alfa;  dY[i] *= alfa;  dZ[i] *= alfa; */
void gpuScale3(cudaSolverType* dX, cudaSolverType* dY, cudaSolverType* dZ,
               cudaSolverType alfa, size_t n, cudaStream_t stream = 0);

/** dstX += srcAX + srcBX; dstY += srcAY + srcBY; dstZ += srcAZ + srcBZ; */
void gpuSumAddTwo3(cudaSolverType* dstX, const cudaSolverType* srcAX,
                   const cudaSolverType* srcBX, cudaSolverType* dstY,
                   const cudaSolverType* srcAY, const cudaSolverType* srcBY,
                   cudaSolverType* dstZ, const cudaSolverType* srcAZ,
                   const cudaSolverType* srcBZ, size_t n,
                   cudaStream_t stream = 0);

/** Zero N arrays at once:  d_ptrs[f][i] = 0  for f=0..nFields-1 */
void gpuSetAll0_N(cudaSolverType** d_ptrs, int nFields, size_t n,
                  cudaStream_t stream = 0);

/** dstX[i] = srcX[i]*alfa; dstY = srcY*alfa; dstZ = srcZ*alfa; */
void gpuScaleCopy3(cudaSolverType* dstX, const cudaSolverType* srcX,
                   cudaSolverType* dstY, const cudaSolverType* srcY,
                   cudaSolverType* dstZ, const cudaSolverType* srcZ,
                   cudaSolverType alfa, size_t n, cudaStream_t stream = 0);

/** dstX[i] += srcX[i]; dstY += srcY; dstZ += srcZ; */
void gpuSum3(cudaSolverType* dstX, const cudaSolverType* srcX,
             cudaSolverType* dstY, const cudaSolverType* srcY,
             cudaSolverType* dstZ, const cudaSolverType* srcZ, size_t n,
             cudaStream_t stream = 0);

/** dstX[i] += alfa*srcX[i]; dstY += alfa*srcY; dstZ += alfa*srcZ; */
void gpuAddscale3(cudaSolverType alfa, cudaSolverType* dstX,
                  const cudaSolverType* srcX, cudaSolverType* dstY,
                  const cudaSolverType* srcY, cudaSolverType* dstZ,
                  const cudaSolverType* srcZ, size_t n,
                  cudaStream_t stream = 0);

/** dstX[i] = alfa*srcX[i]+beta*dstX[i];  (triple) */
void gpuAddscale2_3(cudaSolverType alfa, cudaSolverType beta,
                    cudaSolverType* dstX, const cudaSolverType* srcX,
                    cudaSolverType* dstY, const cudaSolverType* srcY,
                    cudaSolverType* dstZ, const cudaSolverType* srcZ, size_t n,
                    cudaStream_t stream = 0);

// =========================================================================
//  Reduction operations
// =========================================================================

/**
 * Local dot product: sum_i a[i]*b[i].
 * d_scratch must point to a device cudaSolverType, h_result to one in
 * page-locked host memory (the copy from the device).
 * Returns the result synchronously (D2H copy after kernel).
 * Not used: the solvers use gpuDot_async.
 */
cudaSolverType gpuDot(const cudaSolverType* a, const cudaSolverType* b,
                      size_t n, cudaSolverType* d_scratch,
                      cudaSolverType* h_result, cudaStream_t stream = 0);

/**
 * Local squared norm: sum_i a[i]*a[i].
 * d_scratch and h_result as for gpuDot.
 * Returns the result synchronously.
 * Not used by the solvers (gpuNorm2_async); the Maxwell unit test uses it.
 */
cudaSolverType gpuNorm2(const cudaSolverType* a, size_t n,
                        cudaSolverType* d_scratch, cudaSolverType* h_result,
                        cudaStream_t stream = 0);

/**
 * Local sum: sum_i a[i].
 * d_scratch and h_result as for gpuDot.
 * Returns the result synchronously.  Not used.
 */
cudaSolverType gpuReduceSum(const cudaSolverType* a, size_t n,
                            cudaSolverType* d_scratch, cudaSolverType* h_result,
                            cudaStream_t stream = 0);

/** Add the local squared norm to a device scalar. A batch can clear
 *  all its scalars together and copy the results back in one transfer. */
void gpuAddNorm2(const cudaSolverType* a, size_t n, cudaSolverType* d_sum,
                 cudaStream_t stream);

/**
 * Async variants: launch reduction kernel + D→H copy into PINNED host
 * memory.  No stream synchronisation — caller must sync before reading.
 */
void gpuNorm2_async(const cudaSolverType* a, size_t n,
                    cudaSolverType* d_scratch, cudaSolverType* h_result,
                    cudaStream_t stream = 0);
void gpuDot_async(const cudaSolverType* a, const cudaSolverType* b, size_t n,
                  cudaSolverType* d_scratch, cudaSolverType* h_result,
                  cudaStream_t stream = 0);

/**
 * Batched dot products + norm² for GMRES Arnoldi step.
 * Computes:
 *   d_out[j] = dot(w, V_base + j*stride, n)  for j=0..k
 *   d_out[k+1] = norm2(w, n)
 *
 * d_out is a device array of >= (k+2) cudaSolverType elements (zeroed
 * internally). After call, d_out contains the LOCAL partial sums (caller must
 * MPI_Allreduce).  More than 32 vectors take one pass over w per 32.
 */
void gpuBatchedDotNorm(const cudaSolverType* w, const cudaSolverType* V_base,
                       size_t stride, int k, size_t n, cudaSolverType* d_out,
                       cudaStream_t stream = 0);

// =========================================================================
//  Signed box sums and updates (the null spaces of the cleaning solves)
// =========================================================================

/** A box [lo, hi) of a packed row-major n[0] x n[1] x n[2] vector, and the
 *  sign (-1)^(sum over the axes a with sgn[a] of (index_a + par[a])) of its
 *  points (par: the global offset of the rank's rows). */
struct SignedBox {
  int n[3], lo[3], hi[3], sgn[3], par[3];
};

/**
 * Signed sums over the box: one per plane normal to axis c, out[l] over
 * the plane index_c = lo[c] + l (hi[c] - lo[c] planes), or in total (c = -1,
 * out[0]).  d_out is zeroed here; asynchronous.
 */
void gpuSignedBoxSums(const cudaSolverType* v, const SignedBox& box, int c,
                      cudaSolverType* d_out, cudaStream_t stream = 0);

/** One term of gpuSubSignedTerms: the signs of sgn (with the par of the
 *  box) times line[index_c - lo[c]] (c >= 0, device array) or value. */
struct SignedTerm {
  int c, sgn[3];
  const cudaSolverType* line;
  cudaSolverType value;
};

/** Most terms of gpuSubSignedTerms: a mean, three checkerboard families and
 *  their shared triple checkerboard. */
constexpr int kMaxSignedTerms = 5;

/** v -= sum of the nTerms (<= kMaxSignedTerms) terms over the box (its own
 *  sgn unused). */
void gpuSubSignedTerms(cudaSolverType* v, const SignedBox& box,
                       const SignedTerm* terms, int nTerms,
                       cudaStream_t stream = 0);

// =========================================================================
//  Krylov space  <-->  physical space conversion
// =========================================================================

/**
 * Pack 3 node-based 3D fields [nx][ny][nz] into a single
 * interleaved 1D Krylov vector of length 3*(nx-2)*(ny-2)*(nz-2).
 *
 * Krylov index: ((i-1)*(ny-2)*(nz-2) + (j-1)*(nz-2) + (k-1))*3 + comp
 * Interior indices: i=1..nx-2, j=1..ny-2, k=1..nz-2.
 */
void gpuPhys2Solver3(cudaSolverType* d_solver, const cudaSolverType* d_physX,
                     const cudaSolverType* d_physY,
                     const cudaSolverType* d_physZ, int nx, int ny, int nz,
                     cudaStream_t stream = 0);

/**
 * Pack a single scalar field.  Used only by the unit tests and the 7-point
 * images (not used).
 * Krylov index: (i-1)*(ny-2)*(nz-2) + (j-1)*(nz-2) + (k-1)
 */
void gpuPhys2Solver1(cudaSolverType* d_solver, const cudaSolverType* d_phys,
                     int nx, int ny, int nz, cudaStream_t stream = 0);

/**
 * Unpack the 1D Krylov vector into 3 node-based fields.
 * Populates interior points [1..nx-2][1..ny-2][1..nz-2], ghosts untouched.
 */
void gpuSolver2Phys3(cudaSolverType* d_physX, cudaSolverType* d_physY,
                     cudaSolverType* d_physZ, const cudaSolverType* d_solver,
                     int nx, int ny, int nz, cudaStream_t stream = 0);

/**
 * Unpack a single scalar field.  Used only by the unit tests and the
 * 7-point images (not used); the cleanings use gpuSolver2PhysLap27.
 */
void gpuSolver2Phys1(cudaSolverType* d_phys, const cudaSolverType* d_solver,
                     int nx, int ny, int nz, cudaStream_t stream = 0);

// =========================================================================
//  Scratch buffer helpers
// =========================================================================

/** Allocate a small device scratch buffer (one cudaSolverType) for reductions
 *  (used by the unit tests only). */
void gpuBlasAllocScratch(cudaSolverType** d_scratch);

/** Free the scratch buffer (used by the unit tests only). */
void gpuBlasFreeScratch(cudaSolverType* d_scratch);

#endif // GPU_BLAS_CUH
