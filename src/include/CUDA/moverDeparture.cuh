#ifndef MOVER_DEPARTURE_CUH
#define MOVER_DEPARTURE_CUH

/**
 * @file moverDeparture.cuh
 * @brief How the kernels of the mover stage (the mover, and the neutral bands
 * of the open outflow faces) mark a particle for deletion, classify it for the
 * exchange, and append a copy at an open outflow face.
 */

#include "BCparticles.h"
#include "gridCUDA.cuh"
#include "ipicmath.h"
#include "moverKernel.cuh"
#include "particleArrayCUDA.cuh"
#include "particleExchange.cuh"

/** Record each non-staying particle exactly once in its destination bucket. */
static __device__ __forceinline__ void
recordDeparture(departureArrayElementType* departures, hashedSum* sums,
                uint32_t index, uint32_t dest) {
  departureArrayElementType element;
  element.dest = dest;
  if (dest != departureArrayElementType::STAY)
    element.hashedId = sums[dest - 1].add(index);
  else
    element.hashedId = 0;
  departures[index] = element;
}

/**
 * @brief Mark a particle for deletion and register it in the delete hashed sum.
 *
 * The particle state itself is left untouched; only the departure metadata is
 * updated so later compaction and communication stages can remove it safely.
 *
 * @param moverParam The mover parameters of the species.
 * @param pidx Particle index in the species SoA buffer.
 */
__device__ __forceinline__ void
markForDeletion(const moverParameter* moverParam, uint32_t pidx) {
  moverParam->departureArray[pidx].dest = departureArrayElementType::DELETE;
  moverParam->departureArray[pidx].hashedId =
      moverParam
          ->hashedSumArray[departureArrayElementType::DELETE_HASHEDSUM_INDEX]
          .add(pidx);
}

/**
 * @brief The exchange destination of the particle at a position: 0 inside
 * the rank's box, DELETE beyond an EXIT face, else 1 + the face it leaves
 * through.
 *
 * On an axis where the rank is its own periodic neighbour
 * (MoverBoundaries::wrapAxes), a coordinate beyond the box is first wrapped
 * by the domain length, as the host exchange would, and written to the SoA:
 * the particle stays on the GPU.
 *
 * @param at Position of the particle, which the SoA holds.
 * @param index Particle index in the species SoA buffer.
 * @param moverParam The mover parameters of the species.
 * @param grid The grid descriptor.
 */
static __device__ __forceinline__ uint32_t
exchangeDestination(const cudaParticleType at[3], uint32_t index,
                    const moverParameter* moverParam, const grid3DCUDA* grid) {
  const cudaParticleType lo[] = {grid->xStart, grid->yStart, grid->zStart};
  const cudaParticleType hi[] = {grid->xEnd, grid->yEnd, grid->zEnd};
  cudaParticleType pos[] = {at[0], at[1], at[2]};
  const auto beyond = [&](int a) {
    return BCparticles::beyond(pos[a], lo[a], hi[a]);
  };
  // most particles stay in the box: one test, without selecting a face
  if (!(beyond(0) || beyond(1) || beyond(2)))
    return 0;
  ParticleSoADevice* const pclsArray = moverParam->pclsArray;
#pragma unroll
  for (int a = 0; a < 3; a++)
    if (((moverParam->wrapAxes >> a) & 1u) && beyond(a)) {
      auto* const coordinate = a == 0   ? pclsArray->getX()
                               : a == 1 ? pclsArray->getY()
                                        : pclsArray->getZ();
      coordinate[index] = pos[a] =
          modulo(pos[a], moverParam->wrapLength[a], moverParam->wrapInverse[a]);
    }
  const uint32_t dest =
      1 + BCparticles::departureFace(pos[0], pos[1], pos[2], lo[0], hi[0],
                                     lo[1], hi[1], lo[2], hi[2]);
  return (moverParam->exitDestinations & (1u << dest))
             ? departureArrayElementType::DELETE
             : dest;
}

/**
 * @brief Append a particle that enters through the open outflow faces, and
 * classify it for the exchange.
 *
 * @param pos Position of the new particle.
 * @param vel Velocity of the new particle.
 * @param charge Charge of the new particle.
 * @param moverParam The mover parameters of the species.
 * @param grid The grid descriptor.
 * @return False when the append tail is full (the run then aborts).
 */
static __device__ bool appendOpenBCCopy(const cudaParticleType pos[3],
                                        const cudaParticleType vel[3],
                                        cudaParticleType charge,
                                        const moverParameter* moverParam,
                                        const grid3DCUDA* grid) {
  ParticleSoADevice* const pclsArray = moverParam->pclsArray;
  const uint32_t appendBase = pclsArray->getNOP();
  const uint32_t capacity = pclsArray->getCapacity();
  const uint32_t appendCapacity =
      appendBase < capacity ? capacity - appendBase : 0u;
  const uint32_t appendOffset =
      atomicAdd(&moverParam->counters->openBCAppendCounters.accepted, 1u);

  if (appendOffset >= appendCapacity) {
    // Keep the final accepted count equal to the dense initialized
    // append prefix. The rejected ticket is necessarily outside that
    // prefix, so rollback cannot make a valid slot available twice.
    atomicSub(&moverParam->counters->openBCAppendCounters.accepted, 1u);
    atomicAdd(&moverParam->counters->openBCAppendCounters.rejected, 1u);
    return false;
  }

  const uint32_t index = appendBase + appendOffset;
  // Write new particle to SoA arrays
  pclsArray->getX()[index] = pos[0];
  pclsArray->getY()[index] = pos[1];
  pclsArray->getZ()[index] = pos[2];
  pclsArray->getU()[index] = vel[0];
  pclsArray->getV()[index] = vel[1];
  pclsArray->getW()[index] = vel[2];
  pclsArray->getQ()[index] = charge;
  if (pclsArray->tracksParticleID())
    pclsArray->getID()[index] = moverParam->particleIDGenerator.generateID();

  recordDeparture(moverParam->departureArray, moverParam->hashedSumArray, index,
                  exchangeDestination(pos, index, moverParam, grid));
  return true;
}

#endif // MOVER_DEPARTURE_CUH
