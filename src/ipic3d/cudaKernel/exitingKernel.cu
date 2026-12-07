#include "particleExchange.cuh"

__global__ void exitingKernel(const KERNEL_CONSTANT ParticleSoADevice pclsArray,
                              departureArrayElementType* departureArray,
                              SpeciesParticle* exitingArray,
                              hashedSum* hashedSumArray,
                              SpeciesParticle* planetHits,
                              const KERNEL_CONSTANT DepartureOffsets offsets,
                              uint32_t stayedCount) {
  const uint32_t pidx = blockIdx.x * blockDim.x + threadIdx.x;
  if (pidx >= pclsArray.nop)
    return;

  auto& departure = departureArray[pidx];
  if (departure.dest == departureArrayElementType::STAY) {
    if (pidx >= stayedCount)
      departure.hashedId =
          hashedSumArray[departureArrayElementType::FILLER_HASHEDSUM_INDEX].add(
              pidx);
    return;
  }

  // Pack the record before replacing its departure hash with a hole hash.
  if (departure.dest != departureArrayElementType::DELETE) {
    const int index =
        offsets.starts[departure.dest - 1][hashedSum::bucketOf(pidx)] +
        departure.hashedId;
    SpeciesParticle* output =
        departure.dest == departureArrayElementType::PLANET ? planetHits
                                                            : exitingArray;
    output[index] = SpeciesParticle(
        pclsArray.u[pidx], pclsArray.v[pidx], pclsArray.w[pidx],
        pclsArray.q[pidx], pclsArray.x[pidx], pclsArray.y[pidx],
        pclsArray.z[pidx],
        pclsArray.id ? pclsArray.id[pidx] : PARTICLE_ID_INVALID);
  }
  if (pidx < stayedCount)
    departure.hashedId =
        hashedSumArray[departureArrayElementType::HOLE_HASHEDSUM_INDEX].add(
            pidx);
}
