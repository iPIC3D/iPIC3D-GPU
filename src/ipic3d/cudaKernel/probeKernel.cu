/**
 * @file probeKernel.cu
 * @brief The sums of the probes over the nodes of their pieces
 * (probeKernel.cuh).
 */

#include "cudaReduction.cuh"
#include "probeKernel.cuh"

/** Threads of a block of the box sums: the smallest of blockReduce on warps
 *  of 32 and of 64. */
constexpr unsigned int kProbeBoxBlock = 128;

/** The weight of node i of a piece along axis a. */
__device__ __forceinline__ double probeWeight(const ProbePiece& piece, int a,
                                              int i) {
  if (i == 0)
    return piece.low[a];
  return i == piece.cells[a] ? piece.high[a] : 1.0;
}

/** The weighted value of node (i, j, k) of a piece. */
__device__ __forceinline__ double probeNode(const ProbeKernelInput& in,
                                            const ProbePiece& piece,
                                            const ProbeArrays& arrays, int i,
                                            int j, int k) {
  const uint32_t node =
      toOneDimIndex(in.nxn, in.nyn, in.nzn, piece.first[0] + i,
                    piece.first[1] + j, piece.first[2] + k);
  double value = arrays.main[node];
  if (arrays.background)
    value += arrays.background[node];
  return probeWeight(piece, 0, i) * probeWeight(piece, 1, j) *
         probeWeight(piece, 2, k) * value;
}

__global__ void probePointKernel(const KERNEL_CONSTANT ProbeKernelInput in,
                                 double* __restrict__ sums) {
  const int t = blockIdx.x * DEFAULT_BLOCK_SIZE + threadIdx.x;
  if (t >= in.pieceCount * in.values)
    return;
  const ProbePiece piece = in.pieces[t / in.values];
  const ProbeArrays arrays = in.arrays[t % in.values];
  double sum = 0.0;
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 2; j++)
      for (int k = 0; k < 2; k++)
        sum += probeNode(in, piece, arrays, i, j, k);
  sums[t] = sum;
}

__global__ void probeBoxKernel(const KERNEL_CONSTANT ProbeKernelInput in,
                               double* __restrict__ sums) {
  __shared__ double sdata[kProbeBoxBlock];
  const ProbePiece piece = in.pieces[blockIdx.x];
  const ProbeArrays arrays = in.arrays[blockIdx.y];
  const int nj = piece.cells[1] + 1, nk = piece.cells[2] + 1;
  const int nodes = (piece.cells[0] + 1) * nj * nk;
  double sum = 0.0;
  for (int n = threadIdx.x; n < nodes; n += kProbeBoxBlock) {
    const int line = n / nk; // of constant (i, j)
    const int i = line / nj;
    sum += probeNode(in, piece, arrays, i, line - i * nj, n - line * nk);
  }
  const double total = cudaReduction::blockReduce<kProbeBoxBlock>(
      sum, sdata, cudaReduction::SumOp());
  if (threadIdx.x == 0)
    sums[(size_t)blockIdx.x * in.values + blockIdx.y] = total;
}

void launchProbePoints(const ProbeKernelInput& input, double* sums,
                       cudaStream_t stream) {
  const int threads = input.pieceCount * input.values;
  probePointKernel<<<getGridSize(threads, DEFAULT_BLOCK_SIZE),
                     DEFAULT_BLOCK_SIZE, 0, stream>>>(input, sums);
  cudaErrChk(cudaGetLastError());
}

void launchProbeBoxes(const ProbeKernelInput& input, double* sums,
                      cudaStream_t stream) {
  probeBoxKernel<<<dim3(input.pieceCount, input.values), kProbeBoxBlock, 0,
                   stream>>>(input, sums);
  cudaErrChk(cudaGetLastError());
}
