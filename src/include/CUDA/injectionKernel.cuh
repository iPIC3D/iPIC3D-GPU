#ifndef INJECTION_KERNEL_CUH
#define INJECTION_KERNEL_CUH

#include "BoundaryFaces.h"
#include "ParticleLoading.h"
#include "cudaTypeDef.cuh"
#include "particleArrayCUDA.cuh"

/**
 * @brief The cells of one of the 6 boundary faces
 * (ParticleCommInjection::makeInjectionParameter): nCells cells from (ixBeg,
 * iyBeg, izBeg), z fastest.
 */
struct InjectionFaceRange {
  int ixBeg, iyBeg, izBeg; // the first cell
  FastDiv nY, nZ;          // cells along y and z
  int nCells;              // nX nY nZ, 0 if the face injects nothing
};

/**
 * @brief The parameters of the GPU injection kernel, which it takes by value
 * (KERNEL_CONSTANT).
 *
 * One instance per species, built once at initialization.
 */
struct injectionParameter {

  iPic3D::loading::Source source;
  cudaParticleType chargePerParticle;
  cudaParticleType domainLengthX, domainLengthY, domainLengthZ;

  // --- the face ranges (Face order) with cumulative particle offsets ---
  InjectionFaceRange faces[kFaces];
  int pclOffset[kFaces]; // pclOffset[f] = sum of faces[0..f-1].nCells * nppc
  int totalInjected;     // total particles across all faces

  ParticleIDGenerator particleIDGenerator;
};
static_assert(std::is_trivially_copyable_v<injectionParameter>,
              "a kernel parameter (KERNEL_CONSTANT) is copied bytewise");

// ================================================================
// Kernel declaration
// ================================================================

/**
 * @brief GPU kernel: inject Maxwellian particles directly into SoA tail.
 *
 * One thread per particle.  Each thread:
 *  1. Determines its face, cell, and subcell from globalIdx
 *  2. Initializes a Philox RNG state (stateless, no warm-up)
 *  3. Generates position (uniform jitter) and velocity (Maxwellian)
 *  4. Applies rejection sampling (domain bounds + speed-of-light)
 *  5. Writes the selected particle arrays at soaWriteOffset + globalIdx
 *
 * @param dst           View of the current particle arrays
 * @param param          Injection parameters (faces, physics, grid)
 * @param soaWriteOffset First SoA index to write (= stayedParticle[i])
 * @param rngSeed        Per-cycle seed for Philox RNG
 */
__global__ void injectionKernel(const KERNEL_CONSTANT ParticleSoADevice dst,
                                const KERNEL_CONSTANT injectionParameter param,
                                uint32_t soaWriteOffset,
                                unsigned long long rngSeed);

// Enqueue the fresh population, with a small diagnostic record for invalid
// current-derived distributions. The caller collects errors in species order.
namespace iPic3D::loading {
struct LoadError {
  unsigned long long driftBits;
  int invalidThermal;
  int slot;
};
void launchInitialLoad(const Initial& load, const Nodes& nodes,
                       ParticleSoADevice particles, ParticleIDGenerator ids,
                       LoadError* error, cudaStream_t stream, int first = 0);
void checkInitialLoad(const Initial& load, const Nodes& nodes,
                      const ParticleSoAHost& host, LoadError* error,
                      cudaStream_t stream);
} // namespace iPic3D::loading

#endif // INJECTION_KERNEL_CUH
