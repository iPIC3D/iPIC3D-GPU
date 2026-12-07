#ifndef PLANET_KERNEL_CUH
#define PLANET_KERNEL_CUH

#include "Particle.h"
#include <stdexcept>

struct PlanetIntervalStats {
  cudaParticleType cutoffEnergySum[2]; // electrons, ions
  uint32_t cutoffSamples[2];
  uint32_t electronLimitedCycles;
  uint32_t ionsOnlyCycles;
};

/** Only the rank-local surface charge carries across writes and restarts. */
struct PlanetBCState {
  cudaParticleType residualCharge;
  PlanetIntervalStats interval;
};

/** The current device buffer of one species and its first merged hit index. */
struct PlanetSpeciesHits {
  const SpeciesParticle* particles;
  int offset;
};

// Compensated sum for the surface charge budget and remapped checkpoint
// charges. The low part retains contributions lost to rounding in the sum.
struct PlanetCharge {
  cudaParticleType sum, correction;

  __host__ __device__ void add(cudaParticleType q) {
    const auto next = sum + q;
    correction += fabs(sum) >= fabs(q) ? (sum - next) + q : (q - next) + sum;
    sum = next;
  }

  __host__ __device__ void add(PlanetCharge part) {
    add(part.sum);
    correction += part.correction;
  }

  __host__ __device__ cudaParticleType value() const {
    return sum + correction;
  }
};

/** Device view of one sign's hits. A particle's merged index is its local
 *  index plus its species offset. Sorted positions run from high to low energy.
 */
struct PlanetHits {
  PlanetSpeciesHits lastSpecies; // kernel argument, also for a single species
  const PlanetSpeciesHits* precedingSpecies; // device ranges [0, nSpecies - 1)
  const uint32_t* sortedGlobalIdx;
  const cudaParticleType* sortedEnergy;
  PlanetCharge* blockCharge;    // [sorted block][species], sum of |q|
  cudaParticleType* diagCharge; // optional interval [hit, absorbed][species]
  int* survivorCounters;        // one counter per species
  int nSpecies;
  int total;
};

struct PlanetReflection {
  cudaCommonType originX, originY, originZ;
  cudaCommonType radius;
  cudaCommonType minRadius; // minimum placement distance in planet radii
  int doSphere;             // 1 for a sphere, 2 for an x-z circle
  bool diffuse;
  uint32_t rngSeed;
};

/** Diffuse directions depend on the simulation cycle, rank, charge sign,
 *  and sorted position. A restart at the same cycle reproduces the seed. */
inline uint32_t planetReflectionSeed(int cycle, int rank, int set) {
  uint32_t h = (uint32_t)cycle * 2654435761u;
  h ^= ((uint32_t)rank + 0x9e3779b9u) * 2246822519u;
  h ^= (uint32_t)set * 3266489917u;
  h ^= h >> 15;
  h *= 2246822519u;
  h ^= h >> 13;
  return h;
}

// Largest power-of-two buffer representable by the signed sort indices.
inline constexpr int kMaxPlanetSortSize = 1 << 30;

/**
 * @brief Entries the key and value buffers given to planetSortByEnergy hold
 *        for n pairs: the next power of two, the length of its bitonic
 *        network.
 * @param n Number of pairs.
 */
inline int planetSortCapacity(int n) {
  if (n > kMaxPlanetSortSize)
    throw std::length_error("Planet sort capacity exceeds the index range");
  int capacity = 1;
  while (capacity < n)
    capacity <<= 1;
  return capacity;
}

/**
 * @brief Number of sums planetBlockChargeKernel writes: one per block of the
 *        sorted particles and species of a set.
 * @param total Particles of all species of the set.
 * @param nSpecies Species of the set.
 */
inline size_t planetBlockChargeCount(int total, int nSpecies) {
  return size_t(getGridSize(total, DEFAULT_BLOCK_SIZE)) * nSpecies;
}

/** Write each particle's relativistic kinetic energy per unit charge and
 *  merged index. The energy is independent of macroparticle weight. */
__global__ void planetEnergyKernel(const SpeciesParticle* planetArr, int count,
                                   cudaParticleType qom, cudaParticleType c,
                                   cudaParticleType* energyBuf,
                                   uint32_t* globalIdxBuf, int speciesOffset);

/** Sort n pairs by descending energy on stream. Both buffers must hold
 *  planetSortCapacity(n) entries. Only the first n need initial values. */
void planetSortByEnergy(cudaParticleType* keys, uint32_t* values, int n,
                        cudaStream_t stream);

/** Reduce |q| per species in each sorted block. Launch DEFAULT_BLOCK_SIZE
 * threads per block, covering all particles. */
__global__ void planetBlockChargeKernel(PlanetHits hits);

/** Choose the electron prefix closest in charge to the incident ion charge
 *  plus the carry. If electrons run out, trim the ion prefix to balance.
 *  Ties reflect the marginal particle. Store both prefix lengths and the
 *  new carry, accumulate diagnostics, and clear the survivor counters.
 *  Launch one thread after both block reductions. Either set may be empty. */
__global__ void chargeCutoffKernel(PlanetHits electrons, PlanetHits ions,
                                   PlanetBCState* state, int* cutoffIndex);

/** Reflect particles at sorted positions >= *cutoffDevice, and pack them
 *  into their species segment of outputBuf. A single species writes the
 *  sorted suffix directly. Multiple species reserve adjacent slots per warp
 *  and species. Launch one thread per hit.
 *  Radius after reflection is max(minRadius * R, 2R - r). Specular reflection
 *  reverses inward normal velocity. Diffuse reflection preserves speed and
 *  samples the outward hemisphere with the Lambert cosine law. */
__global__ void planetReflectCompactKernel(PlanetHits hits,
                                           const int* cutoffDevice,
                                           PlanetReflection reflection,
                                           SpeciesParticle* outputBuf);

#endif // PLANET_KERNEL_CUH
