#ifndef MOVER_KERNEL_CUH
#define MOVER_KERNEL_CUH

#include "BoundaryFaces.h"
#include "OpenFaceSheath.h"
#include "ParticleIDGenerator.cuh"
#include "ParticleSoAHost.h"
#include "cudaTypeDef.cuh"
#include "gridCUDA.cuh"
#include "hashedSum.cuh"
#include "particleArrayCUDA.cuh"
#include "particleExchange.cuh"

/** Threads per block of the mover kernels. */
constexpr int kMoverBlockSize = 256;

// Rank-local mover parameters. Inactive thresholds are outside the domain.
// The flags are uniform over a launch: outflowFaces (or the sheath of the
// open-inflow faces, moverParameter::sheath) selects the kernel
// (launchMover), doInflow, doReflect and wrapAxes guard their tests in it.
// Those guards are run-time branches on purpose: every thread of a launch
// takes the same way (uniform branches, BRA.U in the SASS), so no warp
// diverges.  The branch-free forms measured 5 % slower, and template
// parameters for the guards would multiply the mover kernels.
struct MoverBoundaries {
  bool doInflow = false, doReflect = false; // any face
  unsigned outflowFaces = 0; // bit f: this rank meets the copy band
  // Subset of outflowFaces selected by OpenFaceZeroCurrent.
  unsigned countOutflowFaces = 0;
  unsigned exitDestinations = 0; // bit (face + 1), bit 0 is STAY
  cudaCommonType deleteBoundary[kFaces] = {}, openBoundary[kFaces] = {};
  cudaCommonType repopulateBoundary[kFaces] = {};
  cudaCommonType reflectLo[3] = {}, reflectHi[3] = {};
  cudaCommonType reflectTol = 0; // landing tolerance for pushWithWalls
  // The periodic axes on which this rank is its own neighbour (bit a): the
  // mover wraps a particle across them (modulo by wrapLength, wrapInverse =
  // 1 / wrapLength) instead of sending it through the host exchange.
  unsigned wrapAxes = 0;
  cudaCommonType wrapLength[3] = {}, wrapInverse[3] = {};
  // Two ranges per axis for the mover, as high words of the coordinates
  // (nonnegative doubles order as their high words do): x is in a range if
  // unsigned(highWord(x) - first[a]) < span[a], an integer test (a span of
  // 0: an empty range).  A coordinate a high word short of a plane fails
  // the test, and the mover applies the exact rules to its particle.
  //  - the interior of the rank, where no rule of its faces applies:
  //    strictly inside the rank's box, the layers of its open-inflow faces
  //    and the bands of its open outflow faces;
  //  - clear of the open faces: strictly inside those layers and bands
  //    only (everywhere along an axis without them), where the rules of the
  //    open faces do not apply.
  int interiorFirst[3] = {};
  unsigned interiorSpan[3] = {};
  int openClearFirst[3] = {};
  unsigned openClearSpan[3] = {};

  // Planet geometry within reach of this rank: 0 for none, 1 for a sphere,
  // 2 for a circle in the x-z plane.
  int doSphere = 0;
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

  static MoverBoundaries build(const Collective& col, const Grid3DCU& grid);
};

/** Per-cycle OpenBC append accounting shared by the mover and host pipeline. */
struct OpenBCAppendCounters {
  uint32_t accepted = 0; ///< Dense initialized prefix after the mover stage.
  uint32_t rejected = 0; ///< Reservations rejected because the tail was full.
  /// Charge lost through the zero-current outflow faces (countOutflowFaces).
  double lostCharge = 0;
  /// Charge of the copies appended on the bands of those faces.
  double copiedCharge = 0;
};

/** What the mover kernels of one species write (atomics), in device memory
 *  (moverParameter::counters). */
struct MoverCounters {
  /** The particles that reached a reflecting wall in this cycle: the first
   *  wallCapacity wait in moverParameter::wallList for the wall pass,
   *  the mover kernel pushed the others itself.  The host zeroes it after the
   *  wall pass. */
  uint32_t wallCount = 0;
  /** The copies the mover appended: openBCAppendCounters.accepted before the
   *  neutral bands append second ones. */
  uint32_t moverCopies = 0;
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

  // The sheath of the open-inflow faces (OpenFaceSheath): a potential step
  // at the inner edge of the layer of each face patch, which holds the net
  // current through the patch at zero.  The patches of the faces of the rank
  // (sheath.faces, 0 without a sheath), and per patch the step (the
  // potential of the box over that of the layer) and what the mover adds in
  // a cycle: the net charge the box gained and the charge that crossed the
  // edge or was turned back there.  A crossing counts for the patch at the
  // intersection of the push segment with the layer's inner edge.
  SheathLayout sheath;
  // SheathLayout::first of each face, set once by the host: the mover reads
  // the entry of a crossing's face with one load instead of the sum
  int sheathFirst[kFaces] = {};
  const cudaCommonType* sheathPotential = nullptr;
  double* sheathGain = nullptr;
  double* sheathExchange = nullptr;

  // g: the factor of the charge of the copies on the zero-current outflow
  // bands (countOutflowFaces), over their source's (c_Solver sets it)
  cudaCommonType copyChargeFactor = 1;

  /**
   * @brief The parameters of species pclHost on its device buffers, with its
   * scalar constants and boundary flags; countersCUDAPtr must hold zeros.
   * The caller binds the current departure and wall buffers before each
   * launch. The rank geometry is copied at initialization so kernels read
   * it directly from the by-value launch parameter. MoverSheath::bind
   * supplies the sheath patch layout and device buffers.
   */
  __host__ moverParameter(const MoverBoundaries& boundaries,
                          const ParticleSoAHost* pclHost,
                          ParticleSoADevice* pclsArrayCUDAPtr,
                          hashedSum* hashedSumArrayCUDAPtr,
                          MoverCounters* countersCUDAPtr)
      : MoverBoundaries(boundaries), pclsArray(pclsArrayCUDAPtr),
        hashedSumArray(hashedSumArrayCUDAPtr), counters(countersCUDAPtr),
        dt(pclHost->timeStep_), qom(pclHost->chargeOverMass_),
        c(pclHost->speedOfLight_), invc(1.0 / pclHost->speedOfLight_),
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

/** Advance this species and finish the particles on its wall list. The
 *  open-face (outflow faces or a sheath) and relativistic policies select the
 *  kernels once per launch. */
void launchMover(const moverParameter& mover,
                 cudaTypeArray1<cudaFieldType> fields, const grid3DCUDA& grid,
                 uint32_t nop, bool relativistic, cudaStream_t stream);

/** Rebuild the mover's potential from checkpointed controller levels. */
__global__ void restoreSheathPotentialKernel(SheathArrays sheath, double scale);

/**
 * @brief The sheath of the open-inflow faces after the movers of all species:
 * add the cycle's net charge to the ledger, update the level and the
 * potential step of every patch (see kSheathGain), and zero the cycle's
 * counts.
 *
 * @param sheath The sheath arrays of the rank.
 * @param potentialScale The potential scale (kSheathPotentialScale times the
 * thermal energy per charge of the reference species).
 * @param chargeFloor Lower bound of the mean charge exchanged per cycle: one
 * particle of the reference species.
 * @param cyclesCounted The cycles already in the mean charge exchanged (see
 * kSheathSettleCycles).
 */
__global__ void sheathUpdateKernel(const SheathArrays sheath,
                                   const double potentialScale,
                                   const double chargeFloor,
                                   const int cyclesCounted);

#endif // MOVER_KERNEL_CUH
