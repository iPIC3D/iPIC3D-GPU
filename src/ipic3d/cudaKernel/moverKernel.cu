#include <algorithm>
#include <assert.h>
#include <cstdint>
#include <cstring>
#include <limits>
#include <math.h>

#include "BCparticles.h"
#include "Collective.h"
#include "Grid3DCU.h"
#include "ParticleGridLayout.cuh"
#include "VCtopology3D.h"
#include "cudaTypeDef.cuh"
#include "gridCUDA.cuh"
#include "hashedSum.cuh"
#include "moverKernel.cuh"
#include "moverPush.cuh"
#include "particleArrayCUDA.cuh"
#include "particleExchange.cuh"

using commonType = cudaParticleType;

/** Safety cap of the particle speed, |v| < kVelocityCapOverC c. */
constexpr commonType kVelocityCapOverC = 0.9999;

/** Most subcycles of one relativistic push.  The implicit rotation is stable
 *  at any angle; the subcycles keep it accurate (at most pi/4 of gyration
 *  each), and the shipped dipole decks need about 50 at the planet surface.
 *  The cap bounds the cost of a corrupted, huge or infinite, |B|. */
constexpr int kMaxSubcycles = 1024;

/** Alignment in bytes of the mover's field buffer (a cudaMalloc base),
 *  promised to the compiler for its 128-bit loads (GridFields). */
constexpr std::uintptr_t kFieldBufferAlignment = 16;

MoverBoundaries MoverBoundaries::build(const Collective& col,
                                       const Grid3DCU& grid) {
  const auto& topology = grid.get_vct();
  MoverBoundaries b;
  const double spacing[] = {grid.getDX(), grid.getDY(), grid.getDZ()};
  const double start[] = {grid.getXstart(), grid.getYstart(), grid.getZstart()};
  const double end[] = {grid.getXend(), grid.getYend(), grid.getZend()};
  const double length[] = {col.getLx(), col.getLy(), col.getLz()};
  const double reach = col.pushReach();
  const auto inf = std::numeric_limits<cudaCommonType>::infinity();
  const auto unbounded = std::numeric_limits<cudaCommonType>::max();
  // The faces whose rules the mover applies on this rank, an inflow layer or
  // an outflow band: their inner plane is openBoundary
  bool openFace[kFaces] = {};
  for (int f = 0; f < kFaces; ++f) {
    const int a = faceAxis(f), code = col.particleFaceCode(f);
    const bool high = faceHigh(f),
               physical = topology.neighbourP(f) == MPI_PROC_NULL;
    const bool mirror = physical && code == BCparticles::PERFECT_MIRROR;
    const double width = BCparticles::kOpenFaceLayers * spacing[a];
    b.openBoundary[f] = high ? length[a] - width : width;
    // A particle exactly on a rank seam may belong to either rank.
    const bool outflow =
        code == BCparticles::OPEN_OUTFLOW &&
        (high ? end[a] >= b.openBoundary[f] : start[a] <= b.openBoundary[f]);
    if (outflow)
      b.outflowFaces |= 1u << f;
    b.deleteBoundary[f] = topology.particlePeriodic(a)
                              ? (high ? unbounded : -unbounded)
                              : (high ? length[a] : 0.);
    // The inflow layer is global, so that a push that crosses a rank
    // boundary into it is removed in the same cycle; it is tested on the
    // ranks a push can reach it from.
    const bool inflow = code == BCparticles::OPEN_INFLOW &&
                        (high ? end[a] + reach >= b.openBoundary[f]
                              : start[a] - reach <= b.openBoundary[f]);
    b.doInflow |= inflow;
    b.repopulateBoundary[f] =
        inflow ? b.openBoundary[f] : (high ? unbounded : -unbounded);
    openFace[f] = inflow || outflow;
    if (physical && code == BCparticles::EXIT)
      b.exitDestinations |= 1u << (f + 1);
    b.doReflect |= mirror;
    if (high)
      b.reflectHi[a] = mirror ? end[a] : inf;
    else
      b.reflectLo[a] = mirror ? start[a] : -inf;
  }
  b.countOutflowFaces = b.outflowFaces & col.getZeroCurrentOutflowFaces();
  // The ranges of the mover's integer tests: per axis, between the planes of
  // the open faces (the inner edge of an inflow layer or of an outflow
  // band), and those and the rank's box
  const auto highWord = [](double x) {
    std::int64_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    return std::int64_t(bits >> 32);
  };
  // the high words strictly between those of low and high (which a range
  // without a plane on that side replaces by the least or largest word)
  const auto wordRange = [&](bool hasLow, double low, bool hasHigh, double high,
                             int& first, unsigned& span) {
    const std::int64_t least = std::numeric_limits<int>::min(),
                       largest = std::numeric_limits<int>::max();
    const std::int64_t from = hasLow ? highWord(low) + 1 : least;
    const std::int64_t to = hasHigh ? highWord(high) - 1 : largest;
    const bool ordered = (!hasLow || low >= 0) && (!hasHigh || high >= 0);
    first = int(from);
    span = ordered && to >= from
               ? unsigned(std::min<std::int64_t>(
                     to - from + 1, std::numeric_limits<unsigned>::max()))
               : 0u;
  };
  for (int a = 0; a < 3; ++a) {
    const int lowFace = 2 * a, highFace = 2 * a + 1;
    const bool hasLow = openFace[lowFace], hasHigh = openFace[highFace];
    const double low = b.openBoundary[lowFace], high = b.openBoundary[highFace];
    wordRange(hasLow, low, hasHigh, high, b.openClearFirst[a],
              b.openClearSpan[a]);
    wordRange(true, hasLow ? std::max(low, start[a]) : start[a], true,
              hasHigh ? std::min(high, end[a]) : end[a], b.interiorFirst[a],
              b.interiorSpan[a]);
  }
  // Both faces of an axis wrap only on the one rank along it: its own
  // periodic neighbour.
  for (int a = 0; a < 3; ++a)
    if (topology.wrapsParticles(2 * a) && topology.wrapsParticles(2 * a + 1)) {
      b.wrapAxes |= 1u << a;
      b.wrapLength[a] = length[a];
      b.wrapInverse[a] = 1. / length[a];
    }
  b.reflectTol =
      kWallTolerance * std::min({spacing[0], spacing[1], spacing[2]});
  if (col.hasPlanet()) {
    const bool planeXZ = col.getCaseType() == iPic3D::CaseType::Dipole2D;
    b.sphereOrigin[0] = col.getx_center_planet();
    b.sphereOrigin[1] = planeXZ ? 0.0 : col.gety_center_planet();
    b.sphereOrigin[2] = col.getz_center_planet();
    b.sphereRadius = col.getPlanet_radius();
    // Distance from the planet centre to the rank's box. Keep one cell of
    // margin for round-off in the push.
    double distance2 = 0;
    for (int a = 0; a < 3; ++a) {
      if (planeXZ && a == 1)
        continue;
      const double gap = std::max(
          {start[a] - b.sphereOrigin[a], b.sphereOrigin[a] - end[a], 0.0});
      distance2 += gap * gap;
    }
    const double margin = std::max({spacing[0], spacing[1], spacing[2]});
    const double limit = b.sphereRadius + (reach + margin);
    if (distance2 <= limit * limit)
      b.doSphere = planeXZ ? 2 : 1;
  }
  return b;
}

// ======= Inline mover helpers =======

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
 * @brief Clamp finite superluminal velocities and delete non-finite particles.
 *
 * Operates on the end state of a push of duration h, in registers. Finite
 * velocities with |v| at or above the safety cap are rescaled back to it;
 * NaN and Inf values are marked for deletion because they would poison
 * later gamma and moment calculations.
 *
 * kStandard: the end of a standard push (implicitPush), which moved the
 * particle by h times the mean of its start and end velocities.  A capped
 * end velocity moves the position back by h / 2 times its change, so that
 * the push moves the particle by h times the mean of the start velocity and
 * the capped one: less than c h (Collective::pushReach).  The relativistic
 * push moves the particle with its mean velocity, below c, whatever the cap.
 *
 * @param e In-out: the end of the push.
 * @param h The duration of the push (kStandard only).
 * @param v2max Square of the cap, in the units of the components
 *        ((kVelocityCapOverC c)^2 for physical velocities).
 * @param moverParam The mover parameters of the species.
 * @param pidx Particle index in the species SoA buffer.
 * @return True if the particle was deleted and the caller should return.
 */
template <bool kStandard>
__device__ __forceinline__ bool
capVelocityOrDelete(MoverState& e, commonType h, commonType v2max,
                    const moverParameter* moverParam, uint32_t pidx) {
  const commonType v2 = e.v[0] * e.v[0] + e.v[1] * e.v[1] + e.v[2] * e.v[2];
  if (!(v2 < v2max)) {
    if (isfinite(v2)) {
      const commonType scale = sqrt(v2max / v2);
#pragma unroll
      for (int i = 0; i < 3; i++) {
        const commonType capped = e.v[i] * scale;
        if constexpr (kStandard)
          e.x[i] += 0.5 * h * (capped - e.v[i]);
        e.v[i] = capped;
      }
    } else {
      markForDeletion(moverParam, pidx);
      return true;
    }
  }
  return false;
}

/**
 * @brief The field gather of the mover kernels: B and E at a position, from
 * the packed node-centered field buffer (per cell, its 8 corner nodes with 6
 * components each).
 */
struct GridFields {
  const grid3DCUDA* grid;
  cudaTypeArray1<cudaFieldType> buffer;

  /** f = {Bx, By, Bz, Ex, Ey, Ez} at (x, y, z). */
  __device__ __forceinline__ void
  operator()(commonType x, commonType y, commonType z,
             commonType f[PackedField::Components]) const {
    commonType weights[8];
    int cx, cy, cz;
    grid->get_safe_cell_and_weights(x, y, z, cx, cy, cz, weights);
    const int cell = PackedField::record(cx, cy, cz, grid->nyn, grid->nzn);
    assert(cx >= 0 && cx < grid->nxc && cy >= 0 && cy < grid->nyc && cz >= 0 &&
           cz + 1 < grid->nzn);
    // Every even offset below is a multiple of 16 bytes: told that the
    // buffer is aligned, the compiler pairs the 48 loads into 24 of 128
    // bits (6 % fewer executed instructions).  The hint must be on the base
    // pointer: on buffer + cell * 24 it is ignored.
    assert(reinterpret_cast<std::uintptr_t>(buffer) % kFieldBufferAlignment ==
           0);
    const auto* const base = static_cast<const cudaFieldType*>(
        __builtin_assume_aligned(buffer, kFieldBufferAlignment));
    for (int i = 0; i < PackedField::Components; i++)
      f[i] = 0;
    for (int c = 0; c < 8; c++)
      for (int i = 0; i < PackedField::Components; i++)
        f[i] += weights[c] * base[PackedField::offset(cell, c, i)];
  }
};

// ======= End inline mover helpers =======

/** Classify a moved particle (see the departure classification below). */
template <bool kOpenFaces>
static __device__ void
prepareDepartureArray(commonType xpcl, commonType ypcl, commonType zpcl,
                      commonType xstart, commonType ystart, commonType zstart,
                      uint32_t pidx, const moverParameter* moverParam,
                      const grid3DCUDA* grid);

/** How the pushes of one particle over the step ended. */
enum class PushEnd : int {
  Pushed,  ///< the particle is at its end state
  Deleted, ///< a velocity at or beyond c, or not finite: marked for deletion
  Wall,    ///< a push ended beyond a reflecting wall: the particle is left
};

/**
 * @brief One push of duration h from s, in place (a push reads its start
 * before it writes its end).
 *
 * With kWalls the push reflects at the reflecting walls (pushWithWalls).
 * Without it, a push that ends beyond a reflecting wall is reported
 * (PushEnd::Wall), for the caller to abandon the particle.
 *
 * @param speed Physical speed per unit of the state's velocity.
 * @param push push(from, h, to): the push; false when it deleted the
 *        particle.
 */
template <bool kWalls, typename Push>
__device__ __forceinline__ PushEnd pushToWalls(const moverParameter* moverParam,
                                               MoverState& s, commonType h,
                                               commonType speed,
                                               const Push& push) {
  if constexpr (kWalls) {
    if (!pushWithWalls(s, h, moverParam->reflectLo, moverParam->reflectHi,
                       moverParam->reflectTol, speed, push))
      return PushEnd::Deleted;
  } else {
    if (!push(s, h, s))
      return PushEnd::Deleted;
    if (moverParam->doReflect &&
        beyondWalls(s, moverParam->reflectLo, moverParam->reflectHi))
      return PushEnd::Wall;
  }
  return PushEnd::Pushed;
}

/**
 * @brief The standard push of one particle over the full solver time step:
 * the predictor-corrector push (implicitPush) from its SoA state, each push
 * followed by the velocity cap, with or without the walls (pushToWalls).
 *
 * @param end Output: the state after the push.
 */
template <bool kWalls>
__device__ __forceinline__ PushEnd
pushStandard(const moverParameter* moverParam, const GridFields& fields,
             uint32_t pidx, MoverState& end) {
  auto pclsArray = moverParam->pclsArray;
  end = {{pclsArray->getX()[pidx], pclsArray->getY()[pidx],
          pclsArray->getZ()[pidx]},
         {pclsArray->getU()[pidx], pclsArray->getV()[pidx],
          pclsArray->getW()[pidx]}};
  // The non-relativistic implicit push has no speed limit of its own: an
  // extreme E can give |v| >= c.  Each push caps its end velocity and moves
  // the particle with the capped one (capVelocityOrDelete).
  const commonType vmax = kVelocityCapOverC * moverParam->c;
  const auto push = [&](const MoverState& from, commonType h, MoverState& to) {
    implicitPush(from, h, moverParam->qom, moverParam->invc,
                 moverParam->NiterMover, fields, to);
    return !capVelocityOrDelete<true>(to, h, vmax * vmax, moverParam, pidx);
  };
  return pushToWalls<kWalls>(moverParam, end, moverParam->dt, 1.0, push);
}

/**
 * @brief The push of one particle over the step with adaptive subcycling
 * based on local magnetic field strength.
 *
 * The full step is split into smaller substeps when the local gyrofrequency
 * is large, each a relativistic push (relativisticPush) followed by the
 * velocity cap, with or without the walls (pushToWalls).
 *
 * @param cur Output: the state after the push.
 */
template <bool kWalls>
__device__ __forceinline__ PushEnd
pushSubcycled(const moverParameter* moverParam, const GridFields& fields,
              uint32_t pidx, MoverState& cur) {
  // Load particle state from SoA and keep it in registers across all
  // subcycles.  The push works in units of c: cur.v holds beta = v / c
  // (gamma = 1 / sqrt(1 - beta^2), momentum u = gamma beta), and positions
  // advance with c beta.
  auto pclsArray = moverParam->pclsArray;
  const commonType c = moverParam->c;
  const commonType invc = moverParam->invc;
  cur = {{pclsArray->getX()[pidx], pclsArray->getY()[pidx],
          pclsArray->getZ()[pidx]},
         {pclsArray->getU()[pidx] * invc, pclsArray->getV()[pidx] * invc,
          pclsArray->getW()[pidx] * invc}};

  // The fields at the start position: |B| there sets the number of
  // subcycles, and the first gather of the first subcycle is there.  Every
  // gather goes through the one array, so that the start fields occupy no
  // registers of their own during the later gathers.
  commonType sampled[PackedField::Components];
  fields(cur.x[0], cur.x[1], cur.x[2], sampled);
  bool atStart = true;
  const auto gather = [&](commonType x, commonType y, commonType z,
                          commonType f[PackedField::Components]) {
    if (!atStart)
      fields(x, y, z, sampled);
    atStart = false;
#pragma unroll
    for (int i = 0; i < PackedField::Components; i++)
      f[i] = sampled[i];
  };

  // evaluate local B field magnitude
  const commonType B_mag =
      sqrt(sampled[PackedField::Bx] * sampled[PackedField::Bx] +
           sampled[PackedField::By] * sampled[PackedField::By] +
           sampled[PackedField::Bz] * sampled[PackedField::Bz]);

  // number of sub cycles: at most pi/4 of gyration per subcycle, so
  // nsub = dt |q/m| |B| / (c pi/4).  int() of a NaN or of a value past
  // INT_MAX is undefined: a NaN |B| takes one subcycle (its NaN result
  // deletes the particle after the push), a huge one kMaxSubcycles.
  const commonType qom = moverParam->qom;
  const commonType nsub =
      (4 / M_PI) * fabs(qom) * moverParam->dt * invc * B_mag;
  const int sub_cycles = !(nsub >= 0)               ? 1
                         : nsub < kMaxSubcycles - 1 ? (int)nsub + 1
                                                    : kMaxSubcycles;
  const commonType dt_sub =
      sub_cycles == 1 ? moverParam->dt : moverParam->dt / sub_cycles;

  // Safety: check initial velocity before entering subcycle loop.
  // If beta² >= 1 or NaN (e.g. from MPI injection or previous-cycle noise),
  // gamma0 = 1/sqrt(1-beta²) would produce NaN, cascading through the mover.
  // After subcycle 0, the velocity cap at the end of each push keeps beta²
  // at kVelocityCapOverC² or below (to round-off), well below 1, so this
  // check is only needed once.
  {
    const commonType v2_init =
        cur.v[0] * cur.v[0] + cur.v[1] * cur.v[1] + cur.v[2] * cur.v[2];
    if (!(v2_init < 1.0)) {
      markForDeletion(moverParam, pidx);
      return PushEnd::Deleted;
    }
  }

  // One push, with the cap that keeps beta^2 < 1 for the next push's
  // gamma = 1 / sqrt(1 - beta^2); false when the particle was deleted
  const auto push = [&](const MoverState& from, commonType h, MoverState& to) {
    relativisticPush(from, h, qom, c, invc, moverParam->NiterMover, gather, to);
    return !capVelocityOrDelete<false>(
        to, h, kVelocityCapOverC * kVelocityCapOverC, moverParam, pidx);
  };

  for (int cyc_cnt = 0; cyc_cnt < sub_cycles; cyc_cnt++) {
    const PushEnd how = pushToWalls<kWalls>(moverParam, cur, dt_sub, c, push);
    if (how != PushEnd::Pushed)
      return how;
  }

  // back to physical velocities
#pragma unroll
  for (int i = 0; i < 3; i++)
    cur.v[i] *= c;
  return PushEnd::Pushed;
}

/** What pushAgainWithWalls returns: the end state and how the push ended. */
struct WallPush {
  MoverState end;
  PushEnd how;
};

// pushAgainWithWalls is not inlined where the kernels pass it the address of
// their parameters for free; elsewhere a call would copy the parameters to
// local memory in every thread (see KERNEL_CONSTANT).
#if KERNEL_CONSTANT_BY_ADDRESS
#define WALL_PUSH_INLINING __noinline__
#else
#define WALL_PUSH_INLINING __forceinline__
#endif

/**
 * @brief The push of a particle whose push ended beyond a reflecting wall and
 * that the wall list has no room for: the whole push again, from its SoA
 * state, with the walls.
 *
 * Not inlined where KERNEL_CONSTANT_BY_ADDRESS (WALL_PUSH_INLINING), and
 * without particle state in its arguments: a mover kernel is at its register
 * bound, and the particles that reach a wall must keep nothing alive, in
 * registers or on the stack, during the push of all the others.  Internal
 * linkage: the function is compiled with each kernel that calls it, under that
 * kernel's register bound.
 */
template <bool kRelativistic>
static __device__ WALL_PUSH_INLINING WallPush pushAgainWithWalls(
    const moverParameter* moverParam, GridFields fields, uint32_t pidx) {
  WallPush w;
  if constexpr (kRelativistic)
    w.how = pushSubcycled<true>(moverParam, fields, pidx, w.end);
  else
    w.how = pushStandard<true>(moverParam, fields, pidx, w.end);
  return w;
}

/**
 * @brief One particle of a mover kernel: the push over the step, standard or
 * subcycled relativistic, then the final state to the SoA and the departure
 * classification.
 *
 * kOpenFaces: the rank has open faces whose rules follow the push from its
 * start to its end, the open outflow faces (their copies) or the sheath of
 * the open-inflow faces (launchMover); the other kernels hold neither.
 *
 * A particle whose push ends beyond a reflecting wall is left untouched to
 * the wall pass (kWallPass), which pushes the particles of
 * moverParameter::wallList with the walls.  Few particles reach a wall in a
 * step: gathered, they fill warps of their own instead of holding the warps
 * of their neighbours through the wall loop.  A particle the list has no
 * room for is pushed again here.
 */
template <bool kRelativistic, bool kWallPass, bool kOpenFaces>
__device__ __forceinline__ void
moveParticle(const moverParameter* moverParam,
             cudaTypeArray1<cudaFieldType> fieldForPcls,
             const grid3DCUDA* grid) {
  const uint32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
  auto pclsArray = moverParam->pclsArray;
  uint32_t pidx = thread;
  if constexpr (kWallPass) {
    // the thread's entry of the wall list
    const auto wallList = moverParam->wallList;
    if (thread >= moverParam->counters->wallCount ||
        thread >= moverParam->wallCapacity)
      return;
    pidx = wallList[thread];
  } else {
    if (pidx >= pclsArray->getNOP())
      return;

    // Particles already deleted (e.g. during merging) are not moved, only
    // counted in the hashed sum of their departure
    departureArrayElementType& departure = moverParam->departureArray[pidx];
    if (departure.dest != 0) {
      departure.hashedId =
          moverParam->hashedSumArray[departure.dest - 1].add(pidx);
      return;
    }
  }

  const GridFields fields = {grid, fieldForPcls};
  MoverState end;
  PushEnd how;
  if constexpr (kRelativistic)
    how = pushSubcycled<kWallPass>(moverParam, fields, pidx, end);
  else
    how = pushStandard<kWallPass>(moverParam, fields, pidx, end);
  if constexpr (!kWallPass) {
    if (how == PushEnd::Wall) {
      const auto wallList = moverParam->wallList;
      const uint32_t slot = atomicAdd(&moverParam->counters->wallCount, 1u);
      if (slot < moverParam->wallCapacity) {
        wallList[slot] = pidx;
        return;
      }
      const WallPush w =
          pushAgainWithWalls<kRelativistic>(moverParam, fields, pidx);
      end = w.end;
      how = w.how;
    }
  }
  if (how == PushEnd::Deleted)
    return;

  // The open outflow faces and the sheath of the open-inflow faces need the
  // position before the push, to find the planes the push crossed: the SoA
  // holds it until the write below.  The position arrays are taken once: a
  // store could change the SoA's pointers for all the compiler knows, and it
  // would load them again between the read and the write.
  auto* const x = pclsArray->getX();
  auto* const y = pclsArray->getY();
  auto* const z = pclsArray->getZ();
  commonType xstart = end.x[0], ystart = end.x[1], zstart = end.x[2];
  if constexpr (kOpenFaces) {
    xstart = x[pidx];
    ystart = y[pidx];
    zstart = z[pidx];
  }

  // Write final state to SoA once
  x[pidx] = end.x[0];
  y[pidx] = end.x[1];
  z[pidx] = end.x[2];
  pclsArray->getU()[pidx] = end.v[0];
  pclsArray->getV()[pidx] = end.v[1];
  pclsArray->getW()[pidx] = end.v[2];

  // prepare the departure array
  prepareDepartureArray<kOpenFaces>(end.x[0], end.x[1], end.x[2], xstart,
                                    ystart, zstart, pidx, moverParam, grid);
}

// Keep the regular mover's launch bounds; the wall pass has its own register
// budget.
template <bool kOpenFaces>
__global__ void MOVER_LAUNCH_BOUNDS
moverKernel(const KERNEL_CONSTANT moverParameter mover,
            cudaTypeArray1<cudaFieldType> fields,
            const KERNEL_CONSTANT grid3DCUDA grid) {
  moveParticle<false, false, kOpenFaces>(&mover, fields, &grid);
}

template <bool kOpenFaces>
__global__ void MOVER_LAUNCH_BOUNDS
moverSubcyclesKernel(const KERNEL_CONSTANT moverParameter mover,
                     cudaTypeArray1<cudaFieldType> fields,
                     const KERNEL_CONSTANT grid3DCUDA grid) {
  moveParticle<true, false, kOpenFaces>(&mover, fields, &grid);
}

template <bool kRelativistic, bool kOpenFaces>
__global__ void moverWallsKernel(const KERNEL_CONSTANT moverParameter mover,
                                 cudaTypeArray1<cudaFieldType> fields,
                                 const KERNEL_CONSTANT grid3DCUDA grid) {
  moveParticle<kRelativistic, true, kOpenFaces>(&mover, fields, &grid);
}

template <bool kRelativistic, bool kOpenFaces>
static void launchMoverPasses(const moverParameter& mover,
                              cudaTypeArray1<cudaFieldType> fields,
                              const grid3DCUDA& grid, uint32_t nop,
                              cudaStream_t stream) {
  const auto kernel = kRelativistic ? moverSubcyclesKernel<kOpenFaces>
                                    : moverKernel<kOpenFaces>;
  kernel<<<getGridSize(nop, uint32_t{kMoverBlockSize}), kMoverBlockSize, 0,
           stream>>>(mover, fields, grid);
  // The wall pass: the particles the mover left at a reflecting wall, then
  // the list is emptied for the next cycle.
  if (mover.doReflect) {
    if (mover.wallCapacity)
      moverWallsKernel<kRelativistic, kOpenFaces>
          <<<getGridSize(mover.wallCapacity, uint32_t{kMoverBlockSize}),
             kMoverBlockSize, 0, stream>>>(mover, fields, grid);
    cudaErrChk(cudaMemsetAsync(&mover.counters->wallCount, 0, sizeof(uint32_t),
                               stream));
  }
  cudaErrChk(cudaGetLastError());
}

void launchMover(const moverParameter& mover,
                 cudaTypeArray1<cudaFieldType> fields, const grid3DCUDA& grid,
                 uint32_t nop, bool relativistic, cudaStream_t stream) {
  if (!nop)
    return;
  const bool openFaces = mover.outflowFaces || mover.sheath.faces;
  if (relativistic) {
    if (openFaces)
      launchMoverPasses<true, true>(mover, fields, grid, nop, stream);
    else
      launchMoverPasses<true, false>(mover, fields, grid, nop, stream);
  } else if (openFaces) {
    launchMoverPasses<false, true>(mover, fields, grid, nop, stream);
  } else {
    launchMoverPasses<false, false>(mover, fields, grid, nop, stream);
  }
}

// ======= Boundary classification helpers =======

/** The open-inflow layer a position lies in, the first in Face order where
 *  layers overlap, or -1 outside them. */
static __device__ int repopulationFace(commonType x, commonType y, commonType z,
                                       const moverParameter* mover) {
  const auto& edge = mover->repopulateBoundary;
  return BCparticles::departureFace(x, y, z, edge[FACE_XL], edge[FACE_XR],
                                    edge[FACE_YL], edge[FACE_YR], edge[FACE_ZL],
                                    edge[FACE_ZR]);
}

/** The entry of the sheath arrays of the patch of open-inflow face `face`
 *  that holds the point (x, y, z) of its inner plane.  A point beyond the
 *  rank's cells along an axis of the face counts for the rank's last patch
 *  there. */
static __device__ int sheathPatch(int face, commonType x, commonType y,
                                  commonType z,
                                  const moverParameter* moverParam,
                                  const grid3DCUDA* grid) {
  const SheathLayout& layout = moverParam->sheath;
  // the position in the rank's cells
  const commonType at[3] = {(x - grid->xStart) * grid->invdx,
                            (y - grid->yStart) * grid->invdy,
                            (z - grid->zStart) * grid->invdz};
  const int axis = faceAxis(face);
  const int b = slowAxis(axis), c = fastAxis(axis);
  const auto localPatch = [&](int d) {
    const int cell = min(max((int)floor(at[d]), 0), layout.cells[d] - 1);
    return sheathPatchOf(layout.cellStart[d] + cell, layout.boxStart[d],
                         layout.boxPatches[d]) -
           layout.patchStart[d];
  };
  return layout.entry(moverParam->sheathFirst[face], face, localPatch(b),
                      localPatch(c));
}

/** First face (or axis) in the mover's ownership order, zero for an empty mask.
 */
static __device__ __forceinline__ unsigned firstBit(unsigned mask) {
  return mask & -mask;
}

/**
 * @brief The sheath of the layer face whose inner plane a push crosses, from
 * `box` to `layer` (a particle that leaves the box) or the reverse
 * (`entering`).
 *
 * Both directions use the same plane, patch and signed charge.  A crossing
 * where the particle had already left the domain (beyond an outflow or exit
 * face, at the point where the segment meets the plane) is not one: a
 * leaving particle passes, an entering one is deleted.  Inside the copy band
 * of an open outflow face the sheath does not act: a particle turned back
 * there would stay in the band and make a copy each time it crossed the edge
 * of the band inward.  Otherwise, on a face with a sheath, the step φ of the
 * patch acts on the normal velocity v_n at the end of the push:
 *  - a leaving particle with v_n^2/2 + (q/m) φ < 0 is turned back (reflected
 *    by the caller), any sign of charge;
 *  - an entering particle with q < 0 and v_n^2/2 < (q/m) φ is turned back
 *    (deleted, returned to the layer); one that enters where (q/m) φ > 0 is
 *    slowed to sqrt(v_n^2 - 2 (q/m) φ).  Ions always enter as they are.
 * The patch adds |q| to the charge that reached its edge, and the charge the
 * box gained (+q entering, -q leaving) if the particle crossed.
 *
 * When a leaving segment reaches the layer beyond an outflow or exit, the
 * first such face in Face order owns the loss. At a sheath hit within the
 * domain, the first overlapping outflow band owns the crossing. In either
 * case only a selected outflow contributes to the charge ledger.
 *
 * @param box A point of the segment in the box.
 * @param layer A point of the segment in the layers.
 * @param hit Out: the point where the segment meets the plane.
 * @return The face if the particle is turned back, else -1.
 */
template <bool entering>
static __device__ int
blockedInflowFace(const commonType box[3], const commonType layer[3],
                  commonType hit[3], uint32_t pidx, const moverParameter* mover,
                  const grid3DCUDA* grid) {
  const int face = inflowCrossing(box, layer, mover->repopulateBoundary, hit);
  const bool sheath = mover->sheath.faces & (1 << face);
  if (!sheath && (entering || !mover->countOutflowFaces))
    return -1;
  const auto particles = mover->pclsArray;
  const double q = particles->getQ()[pidx];
  const double gain = entering ? q : -q;
  unsigned exits = 0, bands = 0;
  for (int f = 0; f < kFaces; ++f) {
    const int d = faceAxis(f);
    const unsigned bit = 1u << f;
    const bool outflow = mover->outflowFaces & bit;
    if (!outflow && !(mover->exitDestinations & (1u << (f + 1))))
      continue;
    const commonType plane = mover->deleteBoundary[f];
    if (faceHigh(f) ? hit[d] > plane : hit[d] < plane)
      exits |= bit;
    if (sheath && outflow &&
        (faceHigh(f) ? hit[d] >= mover->openBoundary[f]
                     : hit[d] <= mover->openBoundary[f]))
      bands |= bit;
  }
  if (exits) {
    if (!entering && (mover->countOutflowFaces & firstBit(exits)))
      atomicAdd(&mover->counters->openBCAppendCounters.lostCharge, q);
    return entering ? face : -1;
  }
  if (!sheath)
    return -1;
  if (bands) {
    if (mover->countOutflowFaces & firstBit(bands))
      atomicAdd(&mover->counters->openBCAppendCounters.lostCharge, -gain);
    return -1;
  }

  const int patch = sheathPatch(face, hit[0], hit[1], hit[2], mover, grid);
  atomicAdd(&mover->sheathExchange[patch], fabs(q));
  if (!entering || mover->qom < 0) {
    const int axis = faceAxis(face);
    auto* velocity = axis == 0   ? particles->getU()
                     : axis == 1 ? particles->getV()
                                 : particles->getW();
    const commonType vn = velocity[pidx];
    const commonType step = mover->qom * mover->sheathPotential[patch];
    if (0.5 * vn * vn < (entering ? step : -step)) {
      if (!entering)
        velocity[pidx] = -vn;
      return face;
    }
    if (entering && step > 0)
      velocity[pidx] = copysign(sqrt(fmax(0.0, vn * vn - 2 * step)), vn);
  }
  atomicAdd(&mover->sheathGain[patch], gain);
  return -1;
}

/** A particle of the box that ends its push at `pos` in the layers: false if
 *  the sheaths turn it back into the box, true if it leaves.  Each time it
 *  is turned back, its position (in the SoA and in `pos`) is mirrored across
 *  the plane it met, and the rest of the segment, from the point where it
 *  met it (`box`), is tested again while it ends in a layer. */
static __device__ bool leavesThroughInflow(commonType box[3], commonType pos[3],
                                           uint32_t pidx,
                                           const moverParameter* mover,
                                           const grid3DCUDA* grid) {
  do {
    commonType hit[3];
    const int face = blockedInflowFace<false>(box, pos, hit, pidx, mover, grid);
    if (face < 0)
      return true;
    const int axis = faceAxis(face);
    auto p = mover->pclsArray;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      if (d == axis) {
        pos[d] = 2 * hit[d] - pos[d];
        (d == 0 ? p->getX() : d == 1 ? p->getY() : p->getZ())[pidx] = pos[d];
      }
      box[d] = hit[d];
    }
  } while (repopulationFace(pos[0], pos[1], pos[2], mover) >= 0);
  return false;
}

/**
 * @brief Apply the open-inflow layers, including any sheath reflection and
 * the charge ledger at a selected outflow.
 *
 * A particle that ends in a layer leaves the box, unless the sheath turns it
 * back (leavesThroughInflow), and one that starts in a layer and ends in the
 * box enters it, unless the sheath turns it back.  A push between two
 * layers that passes through the box does both; one within the layers
 * (from one layer to the same, or past the box) is deleted.
 *
 * @param pos In: the position after the push; out: after the reflections.
 * @param start The position before the push.
 * @return True if the particle is deleted.
 */
static __device__ bool inflowDeletes(commonType pos[3],
                                     const commonType start[3], uint32_t pidx,
                                     const moverParameter* moverParam,
                                     const grid3DCUDA* grid) {
  const int to = repopulationFace(pos[0], pos[1], pos[2], moverParam);
  // Without a sheath an entering particle always passes. Only a particle
  // ending beyond the domain can have exited through a selected outflow
  // before reaching the inflow layer.
  if (!moverParam->sheath.faces) {
    if (to < 0 || !moverParam->countOutflowFaces)
      return to >= 0;
    const auto& edge = moverParam->deleteBoundary;
    if (BCparticles::departureFace(pos[0], pos[1], pos[2], edge[FACE_XL],
                                   edge[FACE_XR], edge[FACE_YL], edge[FACE_YR],
                                   edge[FACE_ZL], edge[FACE_ZR]) < 0)
      return true;
  }
  const int from = repopulationFace(start[0], start[1], start[2], moverParam);
  commonType hit[3];
  if (to < 0)
    return from >= 0 && blockedInflowFace<true>(pos, start, hit, pidx,
                                                moverParam, grid) >= 0;
  if (from == to)
    return true;
  commonType box[] = {start[0], start[1], start[2]};
  if (from >= 0 &&
      !inflowTransit(start, pos, moverParam->repopulateBoundary, box))
    return true;
  return (from >= 0 && blockedInflowFace<true>(box, start, hit, pidx,
                                               moverParam, grid) >= 0) ||
         leavesThroughInflow(box, pos, pidx, moverParam, grid);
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
exchangeDestination(const commonType at[3], uint32_t index,
                    const moverParameter* moverParam, const grid3DCUDA* grid) {
  const commonType lo[] = {grid->xStart, grid->yStart, grid->zStart};
  const commonType hi[] = {grid->xEnd, grid->yEnd, grid->zEnd};
  commonType pos[] = {at[0], at[1], at[2]};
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
static __device__ bool appendOpenBCCopy(const commonType pos[3],
                                        const commonType vel[3],
                                        commonType charge,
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
  departureArrayElementType element;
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

  element.dest = exchangeDestination(pos, index, moverParam, grid);

  if (element.dest != 0) {
    element.hashedId = moverParam->hashedSumArray[element.dest - 1].add(index);
  } else {
    element.hashedId = 0;
  }

  moverParam->departureArray[index] = element;
  return true;
}

/**
 * @brief Delete particles beyond an open outflow face, and append the
 * particles that enter through it.
 *
 * Beyond each open outflow face the plasma is the band of its particle layer
 * (BCparticles::kOpenFaceLayers cells, openBoundary) shifted outward by its
 * width (zero-gradient continuation), and its particles move as their sources
 * in the band.  A particle that crosses the inner edge of the band inward
 * during the push therefore re-enters through the face: a copy with its
 * velocity and charge is appended at its end position shifted outward by the
 * band width, and pushed from the next cycle.  Beyond an edge or a corner
 * of the domain the plasma is the band shifted across each of its faces, so a
 * particle that crosses the band edges of several faces gives one copy for
 * each set of them.  A copy is kept if it lies inside the domain and outside
 * the repopulation layers, which injectionKernel refills.
 *
 * On the zero-current outflow bands (moverParameter::countOutflowFaces) a
 * particle deleted beyond the face, the first in Face order, counts as lost
 * through it (OpenBCAppendCounters::lostCharge), and a copy whose first
 * shifted axis (x, y, z order) is that of such a band carries its source's
 * charge times copyChargeFactor and counts as copied (copiedCharge).
 *
 * @param xpcl Particle x position after the mover.
 * @param ypcl Particle y position after the mover.
 * @param zpcl Particle z position after the mover.
 * @param xstart Particle x position before the mover.
 * @param ystart Particle y position before the mover.
 * @param zstart Particle z position before the mover.
 * @param pidx Particle index in the species SoA buffer.
 * @param moverParam The mover parameters of the species.
 * @param grid The grid descriptor.
 * @return `DELETE` for a particle beyond an open outflow face, otherwise 0.
 */
static __device__ uint32_t deleteAppendOpenBCOutflow(
    commonType xpcl, commonType ypcl, commonType zpcl, commonType xstart,
    commonType ystart, commonType zstart, uint32_t pidx,
    const moverParameter* moverParam, const grid3DCUDA* grid) {

  auto& delBdry = moverParam->deleteBoundary;
  auto& openBdry = moverParam->openBoundary;

  const commonType pos[3] = {xpcl, ypcl, zpcl};
  const commonType start[3] = {xstart, ystart, zstart};

  // Crossing inward on the two faces of one axis requires opposite
  // displacements, so a subset of crossed faces has at most one per axis.
  unsigned crossed = 0;
  // Beyond an outflow face the particle is deleted, lost through the first
  // such face.  Its copies are still made: on a domain thinner than a push
  // plus the band, a push from one band can end beyond the opposite face
  // with its copy inside.
  unsigned exited = 0;
  for (int a = 0; a < 3; ++a) {
    const unsigned faces = (moverParam->outflowFaces >> (2 * a)) & 3u;
    if (!faces)
      continue;
    const int low = 2 * a, high = low + 1;
    const unsigned outside = unsigned(pos[a] < delBdry[low]) |
                             (unsigned(pos[a] > delBdry[high]) << 1);
    const unsigned inward =
        unsigned(start[a] <= openBdry[low] && pos[a] > openBdry[low]) |
        (unsigned(start[a] >= openBdry[high] && pos[a] < openBdry[high]) << 1);
    exited |= (outside & faces) << low;
    crossed |= (inward & faces) << low;
  }
  if (moverParam->countOutflowFaces & firstBit(exited))
    atomicAdd(&moverParam->counters->openBCAppendCounters.lostCharge,
              (double)moverParam->pclsArray->getQ()[pidx]);
  uint32_t destination = exited ? departureArrayElementType::DELETE : 0;
  if (crossed == 0)
    return destination;

  // Velocity (already the new one) and charge from SoA for the copies
  ParticleSoADevice* const pclsArray = moverParam->pclsArray;
  const commonType vel[3] = {pclsArray->getU()[pidx], pclsArray->getV()[pidx],
                             pclsArray->getW()[pidx]};
  const commonType sourceCharge = pclsArray->getQ()[pidx];
  const commonType scaledCharge = sourceCharge * moverParam->copyChargeFactor;
  double copiedCharge = 0;

  // One copy for each nonempty set of the crossed faces
  for (unsigned set = crossed; set != 0; set = (set - 1) & crossed) {
    commonType newPos[3];
    for (int d = 0; d < 3; ++d) {
      const unsigned faces = (set >> (2 * d)) & 3u;
      const commonType width = openBdry[2 * d];
      newPos[d] = faces ? pos[d] + (faces == 1 ? -width : width) : pos[d];
    }

    // kept inside the domain and outside the repopulation layers
    if (!(newPos[0] > delBdry[FACE_XL] && newPos[0] < delBdry[FACE_XR] &&
          newPos[1] > delBdry[FACE_YL] && newPos[1] < delBdry[FACE_YR] &&
          newPos[2] > delBdry[FACE_ZL] && newPos[2] < delBdry[FACE_ZR]) ||
        (moverParam->doInflow &&
         repopulationFace(newPos[0], newPos[1], newPos[2], moverParam) >= 0))
      continue;

    // a copy across several faces belongs to the band of its first axis
    const bool counted = (moverParam->countOutflowFaces & firstBit(set)) != 0;
    const commonType charge = counted ? scaledCharge : sourceCharge;
    if (!appendOpenBCCopy(newPos, vel, charge, moverParam, grid)) {
      destination = departureArrayElementType::DELETE;
      break;
    }
    if (counted)
      copiedCharge += charge;
  }
  // Edge and corner copies of the same source share one global atomic.
  if (copiedCharge != 0)
    atomicAdd(&moverParam->counters->openBCAppendCounters.copiedCharge,
              copiedCharge);

  return destination;
}

// ======= Departure classification =======

/** Whether the coordinates of a position lie in the ranges `first`, `span`
 *  of MoverBoundaries (its interior, or clear of its open faces), from
 *  their high words: integer operations (see isfinite_fast). */
static __device__ __forceinline__ bool inWordRanges(commonType x, commonType y,
                                                    commonType z,
                                                    const int first[3],
                                                    const unsigned span[3]) {
  const auto inside = [&](commonType coordinate, int a) {
    return unsigned(__double2hiint(coordinate)) - unsigned(first[a]) < span[a];
  };
  return inside(x, 0) & inside(y, 1) & inside(z, 2);
}

/**
 * @brief Finalize departure metadata for one moved particle.
 *
 * The routine applies, in order, repopulation-layer deletion (with the sheath
 * of the open-inflow faces, if a face has one), open-boundary outflow
 * handling, planet absorption, and regular domain-exit checks
 * (exchangeDestination, with its periodic wrap). Any non-staying destination
 * is registered in the matching hashed-sum bucket.
 *
 * Two integer tests on the high words of the coordinates
 * (MoverBoundaries::interiorFirst, openClearFirst) spare most particles the
 * double-precision compares of those rules: a particle in the interior of
 * the rank meets only the planet's, and one clear of the open faces skips
 * theirs.  The tests never pass a particle a rule applies to.
 *
 * @param xpcl Particle x position after the mover.
 * @param ypcl Particle y position after the mover.
 * @param zpcl Particle z position after the mover.
 * @param xstart Particle x position before the mover.
 * @param ystart Particle y position before the mover.
 * @param zstart Particle z position before the mover.
 * @param pidx Particle index in the species SoA buffer.
 * @param moverParam The mover parameters of the species.
 * @param grid The grid descriptor.
 */
template <bool kOpenFaces>
static __device__ void
prepareDepartureArray(commonType xpcl, commonType ypcl, commonType zpcl,
                      commonType xstart, commonType ystart, commonType zstart,
                      uint32_t pidx, const moverParameter* moverParam,
                      const grid3DCUDA* grid) {
  departureArrayElementType* const departureArray = moverParam->departureArray;
  hashedSum* const hashedSumArray = moverParam->hashedSumArray;

  departureArrayElementType element;

  do {
    // Most particles stay in the interior of the rank, where no rule of its
    // faces applies (with open faces: the whole push, from its start).  The
    // others, the ones that are not finite among them, take the exact tests
    // below.
    const bool startClear =
        !kOpenFaces ||
        inWordRanges(xstart, ystart, zstart, moverParam->openClearFirst,
                     moverParam->openClearSpan);
    if (startClear & inWordRanges(xpcl, ypcl, zpcl, moverParam->interiorFirst,
                                  moverParam->interiorSpan)) {
      element.dest = moverParam->insidePlanet(xpcl, ypcl, zpcl)
                         ? departureArrayElementType::PLANET
                         : 0;
      break;
    }

    // Safety: NaN positions bypass all comparison-based boundary checks
    // (IEEE 754: NaN < x and NaN > x are both false), so a NaN particle
    // would fall through to STAY and deposit NaN into the moments array.
    if (!isfinite_fast(xpcl) || !isfinite_fast(ypcl) || !isfinite_fast(zpcl)) {
      markForDeletion(moverParam, pidx);
      return;
    }

    // The rules of the open faces, unless the push stayed clear of their
    // planes: a particle that only left the rank's box through another face
    if (!(startClear & inWordRanges(xpcl, ypcl, zpcl,
                                    moverParam->openClearFirst,
                                    moverParam->openClearSpan))) {
      // The open-inflow layers first: a particle in a layer at an edge of
      // the domain counts for its layer, not for the outflow face next to
      // it.  With a sheath the crossings of the layer edges decide, and a
      // particle turned back goes on from its mirrored position; with
      // zero-current outflow bands the same rules count what leaves through
      // their faces before it reaches a layer.
      if (moverParam->doInflow) {
        bool deleted;
        if constexpr (kOpenFaces) {
          commonType pos[] = {xpcl, ypcl, zpcl};
          const commonType start[] = {xstart, ystart, zstart};
          deleted = inflowDeletes(pos, start, pidx, moverParam, grid);
          xpcl = pos[0];
          ypcl = pos[1];
          zpcl = pos[2];
        } else {
          deleted = repopulationFace(xpcl, ypcl, zpcl, moverParam) >= 0;
        }
        if (deleted) {
          element.dest = departureArrayElementType::DELETE;
          break;
        }
      }

      if constexpr (kOpenFaces) {
        element.dest = deleteAppendOpenBCOutflow(
            xpcl, ypcl, zpcl, xstart, ystart, zstart, pidx, moverParam, grid);
        if (element.dest != 0)
          break;
      }
    }

    if (moverParam->insidePlanet(xpcl, ypcl, zpcl)) {
      element.dest = departureArrayElementType::PLANET;
      break;
    }

    const commonType pos[3] = {xpcl, ypcl, zpcl};
    element.dest = exchangeDestination(pos, pidx, moverParam, grid);
  } while (0);

  if (element.dest != 0) {
    element.hashedId = hashedSumArray[element.dest - 1].add(pidx);
  } else {
    element.hashedId = 0;
  }

  departureArray[pidx] = element;
}

// ======= Sheath of the open-inflow faces =======

static __device__ __forceinline__ double sheathPotential(double level,
                                                         double scale) {
  return scale * sinh(level);
}

/** Restore the mover's cache once, before any species reads it. */
__global__ void restoreSheathPotentialKernel(const SheathArrays sheath,
                                             const double scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < sheath.count)
    sheath[SheathField::Potential][i] =
        sheathPotential(sheath[SheathField::Level][i], scale);
}

__global__ void sheathUpdateKernel(const SheathArrays sheath,
                                   const double potentialScale,
                                   const double chargeFloor,
                                   const int cyclesCounted) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= sheath.count)
    return;
  const double gain = sheath[SheathField::Gain][i];
  const double exchange = sheath[SheathField::Exchange][i];
  sheath[SheathField::Gain][i] = 0.0;
  sheath[SheathField::Exchange][i] = 0.0;
  const double ledger = sheath[SheathField::Ledger][i] + gain;
  // The move of the level, over the mean exchange of the cycles before (the
  // cycle's own would weigh its net charge by its size, and bias the
  // ledger), and limited: a burst cannot throw the level.  No move until
  // that mean holds kSheathSettleCycles cycles.
  const double before = sheath[SheathField::Mean][i];
  const double move =
      cyclesCounted < kSheathSettleCycles
          ? 0.0
          : fmin(fmax(kSheathGain * (gain + kSheathLedgerGain * ledger) /
                          fmax(before, chargeFloor),
                      -kSheathMaxMove),
                 kSheathMaxMove);
  const double level =
      fmin(fmax(sheath[SheathField::Level][i] + move, -kSheathMaxLevel),
           kSheathMaxLevel);
  // the plain mean of the first cycles, then the running mean
  const double weight = fmax(kSheathMeanWeight, 1.0 / (cyclesCounted + 1));
  const double mean = before + weight * (exchange - before);
  sheath[SheathField::Ledger][i] = ledger;
  sheath[SheathField::Mean][i] = mean;
  sheath[SheathField::Level][i] = level;
  sheath[SheathField::Potential][i] = sheathPotential(level, potentialScale);
}
