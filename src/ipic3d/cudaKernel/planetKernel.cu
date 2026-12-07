#include "planetKernel.cuh"

#include <algorithm>

// ======= Constants =======

constexpr cudaCommonType TWO_PI = (cudaCommonType)6.28318530717958647692;

// Relative tolerance below which a positive residual counts as balanced when
// counting electron-limited cycles when every ion is absorbed.
constexpr cudaParticleType PLANET_RESIDUAL_REL_TOL = (cudaParticleType)1e-12;

// Sort key of a particle whose energy is not finite (a NaN or infinite
// velocity): above any energy, so that the keys are totally ordered and the
// particle ranks ahead of finite energies.
constexpr cudaParticleType PLANET_NONFINITE_ENERGY =
    std::numeric_limits<cudaParticleType>::infinity();

// Padding of the bitonic sort past the last particle: a key below any
// energy, so it stays at the end of the descending order, and a value that
// is no merged index.
constexpr cudaParticleType BITONIC_PAD_KEY = (cudaParticleType)(-1e30);
constexpr uint32_t BITONIC_PAD_VALUE = 0xFFFFFFFFu;

// Threads of a block of bitonicSortBlockKernel, one per pair of its chunk of
// twice as many entries: the largest block, so that the whole sort of up to
// 2048 entries is one launch.
constexpr int BITONIC_BLOCK_THREADS = 1024;

// ======= Energy staging =======

/**
 * @brief Relativistic kinetic energy per unit species charge magnitude,
 *        (gamma - 1) c^2 / |qom|, using the full speed. Evaluating
 *        gamma^2 v^2 / ((gamma + 1) |qom|) avoids low-speed cancellation and
 *        reduces to v^2 / (2 |qom|) for v << c.
 * @param u X velocity.
 * @param v Y velocity.
 * @param w Z velocity.
 * @param qom Charge-to-mass ratio of the species.
 * @param c Speed of light in code units.
 * @return Kinetic energy per unit charge in code units.
 */
__device__ inline cudaParticleType
planetParticleEnergy(cudaParticleType u, cudaParticleType v, cudaParticleType w,
                     cudaParticleType qom, cudaParticleType c) {
  const cudaParticleType v2 = u * u + v * v + w * w;
  const cudaParticleType beta2 = v2 / (c * c);
  if (!(beta2 < 1))
    return PLANET_NONFINITE_ENERGY;
  const cudaParticleType gamma = 1 / sqrt(1 - beta2);
  return gamma * gamma / (gamma + 1) * v2 / fabs(qom);
}

__global__ void planetEnergyKernel(const SpeciesParticle* planetArr, int count,
                                   cudaParticleType qom, cudaParticleType c,
                                   cudaParticleType* energyBuf,
                                   uint32_t* globalIdxBuf, int speciesOffset) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= (uint)count)
    return;

  const SpeciesParticle& pcl = planetArr[gid];
  const cudaParticleType energy =
      planetParticleEnergy(pcl.get_u(), pcl.get_v(), pcl.get_w(), qom, c);
  const int idx = speciesOffset + gid;
  energyBuf[idx] = isfinite_fast(energy) ? energy : PLANET_NONFINITE_ENERGY;
  globalIdxBuf[idx] = (uint32_t)idx;
}

// ======= Bitonic energy sort =======

/**
 * @brief Lower entry of the pair that thread t handles in a step of the
 *        bitonic sort with pairs (i, i + j): t with a 0 bit inserted at the
 *        position of j, so every thread has a pair.
 * @param t Index of the pair, in [0, n / 2).
 * @param j Distance between the two entries of a pair (a power of two).
 */
__device__ inline int bitonicPairLow(int t, int j) {
  const int low = t & (j - 1);
  return ((t - low) << 1) | low;
}

/**
 * @brief Compare-and-swap of one pair of the bitonic sort: the entries a and
 *        b > a of the keys, with their values, put in ascending or descending
 *        order.
 * @param keys Sort keys.
 * @param values Payload permuted in lockstep with `keys`.
 * @param a Lower entry of the pair.
 * @param b Upper entry of the pair.
 * @param ascending Order of the pair.
 */
__device__ inline void bitonicCompareSwap(cudaParticleType* keys,
                                          uint32_t* values, int a, int b,
                                          bool ascending) {
  const cudaParticleType keyA = keys[a];
  const cudaParticleType keyB = keys[b];
  if (ascending ? keyA > keyB : keyA < keyB) {
    keys[a] = keyB;
    keys[b] = keyA;

    const uint32_t valueA = values[a];
    values[a] = values[b];
    values[b] = valueA;
  }
}

/**
 * @brief One step of the bitonic network over n entries: the compare-and-swap
 *        of the pairs (i, i + j) of stage k, ascending where (i & k) != 0 and
 *        descending elsewhere, so that the last stage, k = n, leaves a
 *        descending sequence. One thread per pair: launch n / 2 threads.
 * @param keys Sort keys updated in place.
 * @param values Payload buffer permuted in lockstep with `keys`.
 * @param j Distance between the two entries of a pair (a power of two).
 * @param k Stage: the length of the sequences it merges (a power of two).
 * @param n Padded array length (a power of two).
 */
__global__ void bitonicSortStepKernel(cudaParticleType* __restrict__ keys,
                                      uint32_t* __restrict__ values, int j,
                                      int k, int n) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n / 2)
    return;

  // ascending when (i & k) != 0, descending otherwise
  const int i = bitonicPairLow(t, j);
  bitonicCompareSwap(keys, values, i, i + j, (i & k) != 0);
}

/**
 * @brief The steps of the bitonic sort within chunks of 2 blockDim.x entries,
 *        one chunk per block, in shared memory: for the stages
 *        k = kBegin .. kEnd, the steps j = min(k, chunk) / 2 .. 1 of
 *        bitonicSortStepKernel. A pair (i, i + j) with j below the chunk
 *        size lies in one chunk, so these steps need no other block; they are
 *        the same compare-and-swaps in the same order, in one launch.
 *
 *        Each thread handles one pair of its chunk per step, and loads and
 *        stores two entries. The entries from realN on are the padding: not
 *        read, they enter the chunk as BITONIC_PAD_KEY and
 *        BITONIC_PAD_VALUE.
 * @param keys Sort keys updated in place.
 * @param values Payload buffer permuted in lockstep with `keys`.
 * @param realN Entries before the padding.
 * @param kBegin First stage (a power of two).
 * @param kEnd Last stage.
 */
__global__ void bitonicSortBlockKernel(cudaParticleType* __restrict__ keys,
                                       uint32_t* __restrict__ values, int realN,
                                       int kBegin, int kEnd) {
  extern __shared__ cudaParticleType chunkKeys[];
  const int pairs = blockDim.x;
  const int chunk = 2 * pairs;
  uint32_t* const chunkValues = reinterpret_cast<uint32_t*>(chunkKeys + chunk);
  const int base = blockIdx.x * chunk;
  const int t = threadIdx.x;

  for (int local = t; local < chunk; local += pairs) {
    const bool real = base + local < realN;
    chunkKeys[local] = real ? keys[base + local] : BITONIC_PAD_KEY;
    chunkValues[local] = real ? values[base + local] : BITONIC_PAD_VALUE;
  }
  __syncthreads();

  for (unsigned k = kBegin; k <= (unsigned)kEnd; k <<= 1) {
    for (int j = min((int)k, chunk) >> 1; j > 0; j >>= 1) {
      const int i = bitonicPairLow(t, j);
      bitonicCompareSwap(chunkKeys, chunkValues, i, i + j,
                         ((base + i) & k) != 0);
      __syncthreads();
    }
  }

  for (int local = t; local < chunk; local += pairs) {
    keys[base + local] = chunkKeys[local];
    values[base + local] = chunkValues[local];
  }
}

void planetSortByEnergy(cudaParticleType* keys, uint32_t* values, int n,
                        cudaStream_t stream) {
  if (n < 2)
    return;
  const int nPad = planetSortCapacity(n);
  const int chunk = std::min(nPad, 2 * BITONIC_BLOCK_THREADS);
  const int blocks = nPad / chunk;
  const int pairs = chunk / 2;
  const size_t shared = chunk * (sizeof(cudaParticleType) + sizeof(uint32_t));

  // The stages up to the chunk size have every pair within a chunk.
  bitonicSortBlockKernel<<<blocks, pairs, shared, stream>>>(keys, values, n, 2,
                                                            chunk);
  // A larger stage k starts with pairs across chunks, one launch per step,
  // and ends within the chunks.
  for (unsigned k = 2 * chunk; k <= (unsigned)nPad; k <<= 1) {
    for (int j = k >> 1; j >= chunk; j >>= 1) {
      bitonicSortStepKernel<<<getGridSize(nPad / 2, DEFAULT_BLOCK_SIZE),
                              DEFAULT_BLOCK_SIZE, 0, stream>>>(keys, values, j,
                                                               k, nPad);
    }
    bitonicSortBlockKernel<<<blocks, pairs, shared, stream>>>(keys, values,
                                                              nPad, k, k);
  }
}

// ======= Particle lookup =======

struct PlanetHit {
  const SpeciesParticle& particle;
  int species;
  int offset;
};

/** Equal offsets from empty species belong to the last species at that offset.
 *  The first range starts at zero, including for a single-species set. */
__device__ inline PlanetHit planetHitAt(const PlanetHits& hits,
                                        uint32_t position) {
  const uint32_t index = hits.sortedGlobalIdx[position];
  int species = hits.nSpecies - 1;
  PlanetSpeciesHits range = hits.lastSpecies;
  while (index < (uint32_t)range.offset)
    range = hits.precedingSpecies[--species];
  return {range.particles[index - range.offset], species, range.offset};
}

// ======= Charge cutoff =======

// A species often has one macro-particle weight throughout a warp. Its
// charge is then one product, with the rounding error recovered by FMA.
__device__ inline PlanetCharge planetWarpSum(cudaParticleType q, bool member) {
  const auto lanes = __ballot_sync(WARP_FULL_MASK, member);
  if (!lanes)
    return {};
  const auto first = __shfl_sync(WARP_FULL_MASK, q, __ffs(lanes) - 1);
  if (!__ballot_sync(WARP_FULL_MASK, member && q != first)) {
    const auto count = static_cast<cudaParticleType>(__popc(lanes));
    const auto sum = first * count;
    return {sum, fma(first, count, -sum)};
  }
  PlanetCharge sum{member ? q : 0, 0};
  for (int step = WARP_SIZE / 2; step; step /= 2) {
    const auto high = __shfl_down_sync(WARP_FULL_MASK, sum.sum, step);
    const auto low = __shfl_down_sync(WARP_FULL_MASK, sum.correction, step);
    sum.add({high, low});
  }
  return sum;
}

// The gather of the particles, random in memory, is done here by all threads,
// so that chargeCutoffKernel reads one sum per block and species.
__global__ void planetBlockChargeKernel(PlanetHits hits) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;

  // No early return: every lane must reach the warp reductions below.
  cudaParticleType absq = 0;
  int species = -1;
  if (gid < (uint)hits.total) {
    const auto hit = planetHitAt(hits, gid);
    absq = fabs(hit.particle.get_q());
    species = hit.species;
  }

  constexpr int warps = DEFAULT_BLOCK_SIZE / WARP_SIZE;
  __shared__ PlanetCharge warpSums[warps];
  for (int s = 0; s < hits.nSpecies; s++) {
    const PlanetCharge sum = planetWarpSum(absq, species == s);
    if ((threadIdx.x & (WARP_SIZE - 1)) == 0)
      warpSums[threadIdx.x / WARP_SIZE] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
      PlanetCharge block{};
      for (int w = 0; w < warps; ++w) {
        block.add(warpSums[w]);
      }
      hits.blockCharge[(size_t)blockIdx.x * hits.nSpecies + s] = block;
    }
    __syncthreads();
  }
}

/** Find the closest charged prefix. Skip whole blocks within the
 *  budget, then compare individual particles at the crossing. Ties reflect.
 *  A target outside the available range selects an endpoint. */
__device__ inline int planetCutoffWalk(const PlanetHits& hits,
                                       PlanetCharge& budget) {
  const int n = hits.total;
  if (budget.value() <= 0)
    return 0;

  // Whole blocks.
  int blocksAbsorbed = 0;
  for (; blocksAbsorbed * DEFAULT_BLOCK_SIZE < n; blocksAbsorbed++) {
    const PlanetCharge* sums =
        hits.blockCharge + (size_t)blocksAbsorbed * hits.nSpecies;
    PlanetCharge after = budget;
    for (int s = 0; s < hits.nSpecies; s++) {
      after.add({-sums[s].sum, -sums[s].correction});
    }
    if (after.value() < 0)
      break;
    if (after.value() == 0) {
      // If the last hit carries charge, absorbing this entire block is the
      // exact match. A trailing zero must go through the ordinary tie rule.
      const int end = min((blocksAbsorbed + 1) * DEFAULT_BLOCK_SIZE, n);
      if (planetHitAt(hits, end - 1).particle.get_q() == 0)
        break;
      budget = after;
      return end;
    }
    budget = after;
  }

  // One particle at a time.
  int cutoff = min(blocksAbsorbed * DEFAULT_BLOCK_SIZE, n);
  for (; cutoff < n; cutoff++) {
    const cudaParticleType absq =
        fabs(planetHitAt(hits, cutoff).particle.get_q());

    // Stop once absorbing this particle would move away from the target
    // (ties are reflected).
    PlanetCharge margin = budget;
    margin.add(-0.5 * absq);
    if (margin.value() <= 0)
      break;
    budget.add(-absq);
  }
  return cutoff;
}

/**
 * @brief The |q| of the first `count` particles of the sorted order of a
 *        set: whole blocks with their sums, then the rest one particle at a
 *        time. With count = hits.total it is the charge that hit (the last
 *        block, even partial, by its sums); with the cutoff, the charge
 *        absorbed.
 * @param hits Energy-sorted particles of the set (total may be 0).
 * @param count Number of sorted positions, from the most energetic.
 * @param accum Per-species accumulators the charges are added to, or nullptr.
 * @return The |q| of all species.
 */
__device__ inline PlanetCharge
planetHeadCharge(const PlanetHits& hits, int count, cudaParticleType* accum) {
  const int blocks = count == hits.total
                         ? getGridSize(count, DEFAULT_BLOCK_SIZE)
                         : count / DEFAULT_BLOCK_SIZE;
  PlanetCharge charge{};
  for (int b = 0; b < blocks; b++) {
    const PlanetCharge* sums = hits.blockCharge + (size_t)b * hits.nSpecies;
    for (int s = 0; s < hits.nSpecies; s++) {
      charge.add(sums[s]);
      if (accum != nullptr)
        accum[s] += sums[s].value();
    }
  }
  for (int i = blocks * DEFAULT_BLOCK_SIZE; i < count; i++) {
    const auto hit = planetHitAt(hits, i);
    const cudaParticleType absq = fabs(hit.particle.get_q());
    charge.add(absq);
    if (accum != nullptr)
      accum[hit.species] += absq;
  }
  return charge;
}

/** Finish one sign's absorption diagnostics and prepare its reflection
 * counters. */
__device__ inline void planetCloseSet(const PlanetHits& hits, int cutoff,
                                      cudaParticleType& energySum,
                                      uint32_t& samples) {
  if (hits.diagCharge != nullptr) {
    planetHeadCharge(hits, cutoff, hits.diagCharge + hits.nSpecies);
    if (cutoff > 0 && cutoff < hits.total) {
      const auto high = hits.sortedEnergy[cutoff - 1];
      if (isfinite_fast(high)) {
        energySum += 0.5 * high + 0.5 * hits.sortedEnergy[cutoff];
        ++samples;
      }
    }
  }
  for (int s = 0; s < hits.nSpecies; s++)
    hits.survivorCounters[s] = 0;
}

__global__ void chargeCutoffKernel(PlanetHits electrons, PlanetHits ions,
                                   PlanetBCState* state, int* cutoffIndex) {
  if (threadIdx.x != 0 || blockIdx.x != 0)
    return;

  // Electrons, against the ions that hit and the carried charge.
  const int n = electrons.total;
  const PlanetCharge ionCharge =
      planetHeadCharge(ions, ions.total, ions.diagCharge);
  PlanetCharge budget = ionCharge;
  budget.add(state->residualCharge);
  const bool diagnostics = electrons.diagCharge || ions.diagCharge;
  const cudaParticleType target = budget.value();
  const int cutoff = planetCutoffWalk(electrons, budget);
  cudaParticleType residual = budget.value();

  // With all electrons absorbed, their charge minus the previous carry is
  // the ion budget. A positive residual can still reflect a marginal ion.
  const int nIons = ions.total;
  int ionCutoff = nIons;
  if (cutoff == n && residual > 0) {
    PlanetCharge ionBudget = ionCharge;
    ionBudget.add(-budget.sum);
    ionBudget.add(-budget.correction);
    ionCutoff = planetCutoffWalk(ions, ionBudget);
    if (diagnostics && (ionCutoff < nIons ||
                        residual > PLANET_RESIDUAL_REL_TOL * fabs(target)))
      ++state->interval.electronLimitedCycles;
    if (ionCutoff < nIons)
      residual = -ionBudget.value();
  }
  state->residualCharge = residual;
  cutoffIndex[0] = cutoff;
  cutoffIndex[1] = ionCutoff;

  if (electrons.diagCharge != nullptr)
    planetHeadCharge(electrons, n, electrons.diagCharge);
  planetCloseSet(electrons, cutoff, state->interval.cutoffEnergySum[0],
                 state->interval.cutoffSamples[0]);
  planetCloseSet(ions, ionCutoff, state->interval.cutoffEnergySum[1],
                 state->interval.cutoffSamples[1]);
  if (diagnostics && n == 0 && nIons > 0)
    ++state->interval.ionsOnlyCycles;
}

// ======= Reflection =======

/// Outward unit normal of the planet surface.
struct PlanetNormal {
  cudaCommonType x, y, z;
};

/**
 * @brief Move a particle that ended its push inside the planet back out (the
 *        placement of planetReflectCompactKernel), and return the outward
 *        unit normal n at its end position: radial from the planet centre,
 *        in the x-z plane for the 2D circle (a cylinder along y), and +x for
 *        a particle exactly at the centre.
 * @param pcl Particle whose position is updated in place.
 * @param planet Planet centre, radius and geometry (doSphere).
 * @return Outward unit normal at the end position of the push.
 */
__device__ inline PlanetNormal
planetPlaceReflected(SpeciesParticle& pcl, const PlanetReflection& planet) {
  const bool sphere3D = planet.doSphere == 1;
  const cudaCommonType dx = pcl.get_x() - planet.originX;
  const cudaCommonType dy =
      sphere3D ? pcl.get_y() - planet.originY : (cudaCommonType)0.0;
  const cudaCommonType dz = pcl.get_z() - planet.originZ;
  const cudaCommonType r = sqrt(dx * dx + dy * dy + dz * dz);
  const PlanetNormal n =
      r > (cudaCommonType)0.0
          ? PlanetNormal{dx / r, dy / r, dz / r}
          : PlanetNormal{(cudaCommonType)1.0, (cudaCommonType)0.0,
                         (cudaCommonType)0.0};

  const cudaCommonType rNew = fmax(planet.minRadius * planet.radius,
                                   (cudaCommonType)2.0 * planet.radius - r);
  pcl.set_x(0, planet.originX + rNew * n.x);
  if (sphere3D)
    pcl.set_x(1, planet.originY + rNew * n.y);
  pcl.set_x(2, planet.originZ + rNew * n.z);
  return n;
}

/**
 * @brief Specular reflection of the inward normal velocity component,
 *        v' = v - 2 min(v.n, 0) n.
 *
 *        A particle moving into the planet leaves with the mirrored velocity;
 *        one already moving outward at its end point (its path inside the
 *        planet went past the deepest point, or turned) keeps its velocity,
 *        which a full mirror would point back into the planet. Either way
 *        v'.n >= 0, and |v| and the tangential component are kept. In 2D n
 *        lies in the x-z plane, so the y component is unchanged.
 * @param pcl Particle whose velocity is updated in place.
 * @param n Outward unit normal.
 */
__device__ inline void planetSpecularVelocity(SpeciesParticle& pcl,
                                              const PlanetNormal& n) {
  const cudaCommonType u = pcl.get_u();
  const cudaCommonType v = pcl.get_v();
  const cudaCommonType w = pcl.get_w();
  const cudaCommonType vnInward =
      fmin(u * n.x + v * n.y + w * n.z, (cudaCommonType)0.0);
  pcl.set_u(0, u - (cudaCommonType)2.0 * vnInward * n.x);
  pcl.set_u(1, v - (cudaCommonType)2.0 * vnInward * n.y);
  pcl.set_u(2, w - (cudaCommonType)2.0 * vnInward * n.z);
}

/**
 * @brief Advance a simple xorshift32 PRNG state.
 * @param seed Current PRNG state.
 * @return Updated PRNG state after one xorshift step.
 */
__device__ inline uint32_t planetRngHash(uint32_t seed) {
  seed ^= seed << 13;
  seed ^= seed >> 17;
  seed ^= seed << 5;
  return seed;
}

/**
 * @brief Return a uniform random variate in the open interval (0, 1).
 *
 * The xorshift state is never 0, so the variate is at least 2^-32; it stays
 * below 1 in double precision, where every state converts exactly.
 * @param state PRNG state updated in place.
 * @return Pseudorandom variate in `(0, 1)`.
 */
__device__ inline cudaCommonType planetRngUniform(uint32_t& state) {
  state = planetRngHash(state);
  return (cudaCommonType)(state) * (cudaCommonType)(1.0 / 4294967296.0);
}

/**
 * @brief Diffuse reflection: a random direction on the outward hemisphere by
 *        the Lambert cosine law, keeping the speed |v|.
 *
 *        The emitted flux per solid angle is proportional to cos(theta), so
 *        cos^2(theta) is uniform (<cos(theta)> = 2/3) and the azimuth is
 *        uniform. The same law holds for the 2D circle, a cylinder along y,
 *        about its in-plane normal, since the particles have three velocity
 *        components. The direction is drawn in a local frame whose z axis is
 *        the normal and rotated to the global frame by an orthonormal basis
 *        (t1, t2, n): no rejection loop, so the lanes of a warp do not
 *        diverge.
 *
 *        The xorshift state is never 0, so u1 >= 2^-32 and
 *        cos(theta) >= 2^-16: v'.n > 0 for any nonzero speed, far above the
 *        round-off of the rotation.
 * @param pcl Particle whose velocity is updated in place.
 * @param n Outward unit normal.
 * @param seed Seed of the cycle.
 * @param sortedIdx Position of the particle in the sorted order, which makes
 * its random stream distinct.
 */
__device__ inline void planetDiffuseVelocity(SpeciesParticle& pcl,
                                             const PlanetNormal& n,
                                             uint32_t seed,
                                             uint32_t sortedIdx) {
  uint32_t rngState = planetRngHash(seed ^ (sortedIdx * 2654435761u + 1u));
  if (rngState == 0u)
    rngState = 1u; // xorshift32 absorbs at 0

  const cudaCommonType u = pcl.get_u();
  const cudaCommonType v = pcl.get_v();
  const cudaCommonType w = pcl.get_w();
  const cudaCommonType speed = sqrt(u * u + v * v + w * w);

  const cudaCommonType u1 = planetRngUniform(rngState); // in (0, 1)
  const cudaCommonType cosTheta = sqrt(u1);
  const cudaCommonType sinTheta = sqrt((cudaCommonType)1.0 - u1);
  const cudaCommonType phi = TWO_PI * planetRngUniform(rngState);

  // Velocity in the local frame where z_local aligns with the normal.
  const cudaCommonType vl_x = speed * sinTheta * cos(phi);
  const cudaCommonType vl_y = speed * sinTheta * sin(phi);
  const cudaCommonType vl_z = speed * cosTheta;

  // Build an orthonormal basis (t1, t2, n).
  cudaCommonType t1x, t1y, t1z;
  if (fabs(n.x) < (cudaCommonType)0.9) {
    const cudaCommonType len = sqrt(n.z * n.z + n.y * n.y);
    const cudaCommonType invLen = (cudaCommonType)1.0 / len;
    t1x = (cudaCommonType)0.0;
    t1y = n.z * invLen;
    t1z = -n.y * invLen;
  } else {
    const cudaCommonType len = sqrt(n.z * n.z + n.x * n.x);
    const cudaCommonType invLen = (cudaCommonType)1.0 / len;
    t1x = -n.z * invLen;
    t1y = (cudaCommonType)0.0;
    t1z = n.x * invLen;
  }
  // t2 = cross(n, t1).
  const cudaCommonType t2x = n.y * t1z - n.z * t1y;
  const cudaCommonType t2y = n.z * t1x - n.x * t1z;
  const cudaCommonType t2z = n.x * t1y - n.y * t1x;

  // Rotate back to the global frame: v = vl_x * t1 + vl_y * t2 + vl_z * n.
  pcl.set_u(0, vl_x * t1x + vl_y * t2x + vl_z * n.x);
  pcl.set_u(1, vl_x * t1y + vl_y * t2y + vl_z * n.y);
  pcl.set_u(2, vl_x * t1z + vl_y * t2z + vl_z * n.z);
}

__global__ void planetReflectCompactKernel(PlanetHits hits,
                                           const int* cutoffDevice,
                                           PlanetReflection reflection,
                                           SpeciesParticle* outputBuf) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint cutoff = *cutoffDevice;
  const uint sortedIdx = cutoff + gid;
  if (sortedIdx >= (uint)hits.total)
    return;

  const auto hit = planetHitAt(hits, sortedIdx);
  int slot = gid;
  if (hits.nSpecies == 1) {
    if (gid == 0)
      hits.survivorCounters[0] = hits.total - cutoff;
  } else {
    slot = hit.offset +
           warpGroupIncrement<true>(hits.survivorCounters, hit.species);
  }

  SpeciesParticle pcl = hit.particle;
  const PlanetNormal n = planetPlaceReflected(pcl, reflection);
  if (reflection.diffuse)
    planetDiffuseVelocity(pcl, n, reflection.rngSeed, sortedIdx);
  else
    planetSpecularVelocity(pcl, n);

  outputBuf[slot] = pcl;
}
