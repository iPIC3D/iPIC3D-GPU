#ifndef PROBE_KERNEL_CUH
#define PROBE_KERNEL_CUH

/**
 * @file probeKernel.cuh
 * @brief The GPU sums of the probes (Probes.h): of every value over the nodes
 * of every piece of a rank, with the weights of the piece (ProbePlan.h).
 */

#include "ProbePlan.h"
#include "cudaTypeDef.cuh"

/** The node arrays of a value on the GPU, of nxn * nyn * nzn doubles with the
 *  ghost nodes, z fastest: the value is main + background. */
struct ProbeArrays {
  const double* main;
  const double* background; // nullptr: none
};

/** The pieces and the arrays of the values, all in device memory, and the
 *  nodes of the rank, its ghost nodes included (the arrays are z fastest). */
struct ProbeKernelInput {
  const ProbePiece* pieces;
  const ProbeArrays* arrays;
  int pieceCount, values, nxn, nyn, nzn;
};

/**
 * @brief The sum of value v over piece p into sums[p * values + v] (device
 * memory), on stream, for pieces of one cell (the 8 nodes around each
 * probe): one thread per sum.
 */
void launchProbePoints(const ProbeKernelInput& input, double* sums,
                       cudaStream_t stream);

/** @brief The same for pieces of any number of cells: one block per sum. */
void launchProbeBoxes(const ProbeKernelInput& input, double* sums,
                      cudaStream_t stream);

#endif // PROBE_KERNEL_CUH
