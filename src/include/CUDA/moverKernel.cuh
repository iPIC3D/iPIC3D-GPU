#ifndef MOVER_KERNEL_CUH
#define MOVER_KERNEL_CUH

#include "ParticleIDGenerator.cuh"
#include "ParticleSoAHost.h"
#include "cudaTypeDef.cuh"
#include "gridCUDA.cuh"
#include "hashedSum.cuh"
#include "particleArrayCUDA.cuh"
#include "particleExchange.cuh"

/** Threads per block of the mover kernels. */
constexpr int kMoverBlockSize = 256;

/** Per-cycle OpenBC append accounting shared by the mover and host pipeline. */
struct OpenBCAppendCounters {
  uint32_t accepted = 0; ///< Dense initialized prefix at mover completion.
  uint32_t rejected = 0; ///< Reservations rejected because the tail was full.
};

/** What the mover kernels of one species write (atomics), in device memory
 *  (moverParameter::counters). */
struct MoverCounters {
  /** The particles that reached a reflecting wall in this cycle: the first
   *  wallCapacity wait in moverParameter::wallList for the wall pass,
   *  the mover kernel pushed the others itself.  The host zeroes it after the
   *  wall pass. */
  uint32_t wallCount = 0;
  OpenBCAppendCounters openBCAppendCounters;
};

/**
 * @brief The parameters of the GPU mover kernels for one species, which they
 * take by value (KERNEL_CONSTANT): device buffers, scalar species constants
 * and boundary-condition flags.
 */
class moverParameter : public MoverBoundaries {

public:
  // device buffers
  ParticleSoADevice* pclsArray = nullptr; // main device particle array
  departureArrayElementType* departureArray = nullptr; // device departure flags
  hashedSum* hashedSumArray = nullptr; // departure-direction hashed sums
  MoverCounters* counters = nullptr;   // what the kernels write
  // The indices of the particles a mover kernel left to its wall pass (see
  // MoverCounters::wallCount), held in the filler buffer of the compaction,
  // which is idle during the mover
  int* wallList = nullptr;
  uint32_t wallCapacity = 0;

  // species constants
  cudaParticleType dt;
  cudaParticleType qom;
  cudaParticleType c;
  cudaParticleType invc; // 1 / c
  int NiterMover;

  ParticleIDGenerator particleIDGenerator;

  // For sphere
  int doSphere = 0; // 0: no sphere, 1: sphere, 2: sphere2D(XZ)
  cudaCommonType sphereOrigin[3] = {};
  cudaCommonType sphereRadius = 0;

  /** The surface itself is outside the absorbing region. */
  __host__ __device__ bool insidePlanet(cudaCommonType x, cudaCommonType y,
                                        cudaCommonType z) const {
    if (doSphere == 0)
      return false;
    const auto dx = x - sphereOrigin[0];
    const auto dy = doSphere == 1 ? y - sphereOrigin[1] : 0.0;
    const auto dz = z - sphereOrigin[2];
    return dx * dx + dy * dy + dz * dz < sphereRadius * sphereRadius;
  }

  // Landing tolerance of a push on a reflecting wall (pushWithWalls); the
  // walls are MoverBoundaries::reflectLo and reflectHi
  cudaCommonType reflectTol = 0;

  /**
   * @brief The parameters of species pclHost on its device buffers, with its
   * scalar constants and boundary flags; countersCUDAPtr must hold zeros.
   * The caller binds the current departure and wall buffers before each
   * launch and sets reflectTol and the planet (doSphere, sphereOrigin,
   * sphereRadius).
   */
  __host__ moverParameter(const ParticleSoAHost* pclHost,
                          ParticleSoADevice* pclsArrayCUDAPtr,
                          hashedSum* hashedSumArrayCUDAPtr,
                          MoverCounters* countersCUDAPtr)
      : MoverBoundaries(pclHost->moverBoundaries()),
        pclsArray(pclsArrayCUDAPtr), hashedSumArray(hashedSumArrayCUDAPtr),
        counters(countersCUDAPtr), dt(pclHost->timeStep_),
        qom(pclHost->chargeOverMass_), c(pclHost->speedOfLight_),
        invc(1.0 / pclHost->speedOfLight_),
        NiterMover(pclHost->numMoverIterations_) {
    if (pclHost->tracksParticleID())
      particleIDGenerator = pclHost->getParticleIDGenerator();
  }
};
static_assert(std::is_trivially_copyable_v<moverParameter>,
              "a kernel parameter (KERNEL_CONSTANT) is copied bytewise");

// CUDA: at least 3 blocks of kMoverBlockSize threads per SM, which bounds the
// registers to 80 per thread (65536 per SM); the block size alone would let
// ptxas take about 160.  HIP reads the second argument as waves per
// execution unit and is not tuned here, so it gets no bound, nor do host
// compilers.
#if defined(__CUDACC__) && !defined(__HIPCC__)
#define MOVER_LAUNCH_BOUNDS __launch_bounds__(kMoverBlockSize, 3)
#else
#define MOVER_LAUNCH_BOUNDS
#endif

/** Advance this species and finish the particles on its wall list. Outflow
 *  and relativistic policies select the kernels once per launch. */
void launchMover(const moverParameter& mover,
                 cudaTypeArray1<cudaFieldType> fields, const grid3DCUDA& grid,
                 uint32_t nop, bool relativistic, cudaStream_t stream);

#endif // MOVER_KERNEL_CUH
