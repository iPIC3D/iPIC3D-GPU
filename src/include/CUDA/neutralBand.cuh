#ifndef NEUTRAL_BAND_CUH
#define NEUTRAL_BAND_CUH

#include "OpenFaceNeutralBand.h"
#include "cudaTypeDef.cuh"
#include "gridCUDA.cuh"
#include "moverKernel.cuh"
#include "patchState.cuh"

/**
 * @brief The neutral bands of the open outflow faces of this rank
 * (OpenFaceNeutralBand.h): the device state and the launches of its kernels.
 *
 * Per cycle, controlCopies follows the mover of each negative species, and
 * update the moments of all species.  Neither waits on the host, and no rank
 * reads another: a patch that a rank boundary cuts is controlled in its
 * pieces.
 */
class NeutralBand
    : public PatchState<BandPatches, kBandCheckpointFields, kBandRecord> {
public:
  NeutralBand() = default;
  NeutralBand(const Collective& col, const Grid3DCU& grid);

  /**
   * @brief Multiply the number of the copies the mover appended to a negative
   * species by the factor g of the patch each lands in: one is dropped with
   * probability 1 - g, or doubled with probability g - 1, the second one
   * elsewhere in the patch.  Their charges and velocities do not change.  A
   * copy that the exchange will send to a neighbour stays as it is.
   *
   * Launch it on the mover's stream, before any reader of the appended
   * particles or of their count (the extraction of the leaving particles, the
   * deposit).
   *
   * @param species Species index for the random seed.
   * @param mover The parameters of the species, as the mover took them.
   * @param expected Copies the launch is sized for; a thread takes several
   * when there are more.
   */
  void controlCopies(int species, const moverParameter& mover,
                     uint32_t expected, const grid3DCUDA& grid,
                     cudaStream_t stream) const;

  /**
   * @brief The charge of every patch from the node densities of all species,
   * and the factor of its next copies.
   *
   * Launch it after the ghost exchange of the densities (their shared nodes
   * complete) and before the outflow layers are neutralized, once
   * controlCopies has finished for every species.
   *
   * @param rhons Species densities, ns node arrays.
   * @param tau Relaxation time in cycles.
   * @param advance Count the copies of the cycle and advance the integral;
   * false to evaluate the factor of a fresh or restored state.
   */
  void update(const cudaSolverType* rhons, int ns, const grid3DCUDA& grid,
              double tau, bool advance, cudaStream_t stream);
};

#endif // NEUTRAL_BAND_CUH
