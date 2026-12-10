#ifndef PARTICLE_EXCHANGE_CUH
#define PARTICLE_EXCHANGE_CUH

#include "BoundaryFaces.h"
#include "cudaTypeDef.cuh"
#include "hashedSum.cuh"
#include "particleArrayCUDA.cuh"

typedef struct departureArrayElement_s {
  enum departureDestination {
    STAY = 0,

    XLOW = FACE_XL + 1,
    XHIGH = FACE_XR + 1,
    YLOW = FACE_YL + 1,
    YHIGH = FACE_YR + 1,
    ZLOW = FACE_ZL + 1,
    ZHIGH = FACE_ZR + 1,

    DELETE = kFaces + 1,
    PLANET
  };

  // the departures to destination d are counted in hashed sum d - 1
  enum hashedSumIndex {
    XLOW_HASHEDSUM_INDEX = XLOW - 1,
    XHIGH_HASHEDSUM_INDEX,
    YLOW_HASHEDSUM_INDEX,
    YHIGH_HASHEDSUM_INDEX,
    ZLOW_HASHEDSUM_INDEX,
    ZHIGH_HASHEDSUM_INDEX,
    DELETE_HASHEDSUM_INDEX = DELETE - 1,
    PLANET_HASHEDSUM_INDEX = PLANET - 1,
    HOLE_HASHEDSUM_INDEX,
    FILLER_HASHEDSUM_INDEX,

    HASHED_SUM_NUM = 10
  };

  uint32_t dest;     // destination of the particle exchange
  uint32_t hashedId; // the id got from hashed sum
} departureArrayElement_t;

using departureArrayElementType = departureArrayElement_t;

/** Bucket starts in the concatenated face buffer and the separate planet
 * buffer. */
struct DepartureOffsets {
  hashedSum::Buckets
      starts[departureArrayElementType::PLANET_HASHEDSUM_INDEX + 1];
};

/** Pack face departures into one direction-ordered buffer and planet hits into
 *  their own buffer. Record front holes and rear fillers for compaction. */
__global__ void exitingKernel(const KERNEL_CONSTANT ParticleSoADevice pclsArray,
                              departureArrayElementType* departureArray,
                              SpeciesParticle* exitingArray,
                              hashedSum* hashedSumArray,
                              SpeciesParticle* planetHits,
                              const KERNEL_CONSTANT DepartureOffsets offsets,
                              uint32_t stayedCount);

/** Index the staying particles in the rear region [stayedCount, stayedCount +
 * rearCount). */
__global__ void compactParticles1(uint32_t stayedCount,
                                  const departureArrayElementType* departures,
                                  int* fillers, const hashedSum* fillerCounts,
                                  int rearCount);

/** Fill holes in [0, stayedCount) from the rear indices collected by
 * compactParticles1. */
__global__ void
compactParticles2(const KERNEL_CONSTANT ParticleSoADevice particles,
                  const departureArrayElementType* departures,
                  const int* fillers, const hashedSum* holeCounts,
                  uint32_t stayedCount);

#endif // PARTICLE_EXCHANGE_CUH
