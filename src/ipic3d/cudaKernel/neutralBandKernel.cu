#include "cudaReduction.cuh"
#include "ipicmath.h"
#include "moverDeparture.cuh"
#include "neutralBand.cuh"

#include <algorithm>

using iPic3D::mix64;

/** The increment of the splitmix64 sequence (the golden ratio times 2^64):
 *  the random numbers of a copy are that sequence from the hash of its
 *  position. */
constexpr uint64_t kSplitmixIncrement = 0x9e3779b97f4a7c15ULL;

// =========================================================================
//  Setup
// =========================================================================

static BandPatches bandPatches(const Collective& col, const Grid3DCU& grid) {
  const unsigned selected = col.getNeutralBandFaces();
  auto layout = rankPatches<BandPatches>(selected, col, grid);
  if (!layout.faces)
    return layout;
  layout.boundaryMasks[0] = selected;
  for (int f = 0; f < kFaces; ++f)
    if (col.isOpenInflowFace(f))
      layout.boundaryMasks[1] |= 1 << f;
  const int domain[] = {col.getNxc(), col.getNyc(), col.getNzc()};
  constexpr int width = BCparticles::kOpenFaceLayers;
  for (int f = 0; f < kFaces; ++f) {
    if (!(layout.faces >> f & 1))
      continue;
    const unsigned excluded =
        layout.boundaryMasks[1] | (selected & ((1u << f) - 1));
    BandCells& cells = layout.bands[f];
    for (int a = 0; a < 3; ++a) {
      cells.begin[a] = (excluded >> (2 * a) & 1) ? width : 0;
      cells.end[a] = domain[a] - ((excluded >> (2 * a + 1) & 1) ? width : 0);
      if (f == 2 * a)
        cells.end[a] = std::min(cells.end[a], width);
      if (f == 2 * a + 1)
        cells.begin[a] = std::max(cells.begin[a], domain[a] - width);
      // A thin rank may lie entirely in an inflow or an earlier band: it has
      // no charge, copies or factors on this face. On the faces that remain
      // every patch has cells.
      if (std::max(cells.begin[a], layout.cellStart[a]) >=
          std::min(cells.end[a], layout.cellStart[a] + layout.cells[a]))
        layout.faces &= ~(1 << f);
    }
  }
  for (int f = 0; f <= kFaces; ++f)
    layout.offsets[f] = layout.first(f);
  return layout;
}

NeutralBand::NeutralBand(const Collective& col, const Grid3DCU& grid)
    : PatchState(bandPatches(col, grid)) {}

// =========================================================================
//  Copies
// =========================================================================

/** A patch of the rank: its face, and its index along the slow and the fast
 *  axis of the face. */
struct BandPatch {
  int face = -1; ///< -1: none
  int slow, fast;
};

/** The patch whose cells hold a position of the rank, if a band has them. */
static __device__ BandPatch bandPatchAt(const BandPatches& patches,
                                        const grid3DCUDA& grid,
                                        cudaParticleType x, cudaParticleType y,
                                        cudaParticleType z) {
  const int i = patches.cellAt(0, (x - grid.xStart) * grid.invdx);
  const int j = patches.cellAt(1, (y - grid.yStart) * grid.invdy);
  const int k = patches.cellAt(2, (z - grid.zStart) * grid.invdz);
  for (int f = 0; f < kFaces; ++f) {
    if (!(patches.faces >> f & 1))
      continue;
    const BandCells& cells = patches.bands[f];
    const auto inside = [&](int a, int cell) {
      const int global = patches.cellStart[a] + cell;
      return (global >= cells.begin[a]) & (global < cells.end[a]);
    };
    if (inside(0, i) & inside(1, j) & inside(2, k)) {
      // the cells along the slow and the fast axis of the face; indexing an
      // array of the three would put it on the stack
      const int a = faceAxis(f);
      return {f, patches.localPatch(slowAxis(a), a == 0 ? j : i),
              patches.localPatch(fastAxis(a), a == 2 ? j : k)};
    }
  }
  return {};
}

/** See NeutralBand::controlCopies.  The host does not know the count of the
 *  copies yet: each thread strides over the launch. */
__global__ void
neutralBandCopiesKernel(const KERNEL_CONSTANT moverParameter mover,
                        const KERNEL_CONSTANT grid3DCUDA grid,
                        const KERNEL_CONSTANT BandPatches patches,
                        const BandArrays state, const uint64_t seed) {
  const uint32_t threads = gridDim.x * blockDim.x;
  const ParticleSoADevice* const particles = mover.pclsArray;
  const uint32_t first = particles->getNOP(),
                 end = first + mover.counters->moverCopies;
  for (uint32_t p = first + blockIdx.x * blockDim.x + threadIdx.x; p < end;
       p += threads) {
    if (mover.departureArray[p].dest != departureArrayElementType::STAY)
      continue;
    const cudaParticleType x = particles->getX()[p], y = particles->getY()[p],
                           z = particles->getZ()[p];
    const BandPatch patch = bandPatchAt(patches, grid, x, y, z);
    if (patch.face < 0)
      continue;
    const int entry = patches.entry(patches.offsets[patch.face], patch.face,
                                    patch.slow, patch.fast);
    const cudaParticleType q = particles->getQ()[p];
    atomicAdd(&state[BandField::Copied][entry], (double)fabs(q));

    const double g = state[BandField::Factor][entry];
    if (g == 1.0)
      continue;
    uint64_t random = iPic3D::hashPosition(seed, x, y, z);
    const auto uniform = [&] { // in [0, 1)
      random += kSplitmixIncrement;
      return (mix64(random) >> 11) * 0x1p-53;
    };
    const double u = uniform();
    if (u >= g) {
      markForDeletion(&mover, p);
    } else if (u < g - 1.0) {
      const auto inPatch = [&](int a, int index, cudaParticleType start,
                               cudaParticleType spacing) {
        int begin, end;
        patches.patchCells(patch.face, a, patches.patchStart[a] + index, begin,
                           end);
        return start +
               (begin - patches.cellStart[a] + uniform() * (end - begin)) *
                   spacing;
      };
      const int a = faceAxis(patch.face);
      const cudaParticleType pos[] = {
          a == 0 ? x : inPatch(0, patch.slow, grid.xStart, grid.dx),
          a == 1 ? y
                 : inPatch(1, a == 0 ? patch.slow : patch.fast, grid.yStart,
                           grid.dy),
          a == 2 ? z : inPatch(2, patch.fast, grid.zStart, grid.dz)};
      const cudaParticleType vel[] = {
          particles->getU()[p], particles->getV()[p], particles->getW()[p]};
      appendOpenBCCopy(pos, vel, q, &mover, &grid);
    }
  }
}

void NeutralBand::controlCopies(int species, const moverParameter& mover,
                                uint32_t expected, const grid3DCUDA& grid,
                                cudaStream_t stream) const {
  cudaErrChk(cudaMemcpyAsync(&mover.counters->moverCopies,
                             &mover.counters->openBCAppendCounters.accepted,
                             sizeof(uint32_t), cudaMemcpyDeviceToDevice,
                             stream));
  // Spread the first push over the face even without a previous count.
  const unsigned blocks =
      expected ? getGridSize(expected, uint32_t{DEFAULT_BLOCK_SIZE})
               : arrays.count;
  // Repeated crossings at the same position need a fresh draw each cycle.
  const auto seed = mix64((uint64_t(cycles) << 32) | unsigned(species));
  neutralBandCopiesKernel<<<blocks, DEFAULT_BLOCK_SIZE, 0, stream>>>(
      mover, grid, layout, arrays, seed);
  cudaErrChk(cudaGetLastError());
}

// =========================================================================
//  Update
// =========================================================================

/** The nodes of the cells [begin, end) of the domain along one axis, in the
 *  node arrays of the rank (ghosts included): the first, and their number. */
struct BandNodes {
  int first, count;
  /** The weight of node n of them in the trapezoidal rule. */
  __device__ double weight(int n) const {
    return n == 0 || n == count - 1 ? 0.5 : 1.0;
  }
};

/**
 * See NeutralBand::update.  One block per patch: its threads sum the node
 * densities of the patch's cells (trapezoidal rule, exact for the linear
 * shape function), each through the band at the nodes of the face it takes,
 * and the first one updates the state from the total.
 */
__global__ void
neutralBandUpdateKernel(const KERNEL_CONSTANT BandPatches patches,
                        const BandArrays state,
                        const cudaSolverType* __restrict__ rhons, const int ns,
                        const KERNEL_CONSTANT grid3DCUDA grid, const double tau,
                        const int cycles, const bool advance) {
  __shared__ double partial[DEFAULT_BLOCK_SIZE];
  const int entry = blockIdx.x;
  int face = 0;
  while (entry >= patches.offsets[face + 1])
    ++face;
  const int a = faceAxis(face), b = slowAxis(a), c = fastAxis(a);
  const BandCells& cells = patches.bands[face];
  const auto nodesOf = [&](int axis, int begin, int end) {
    return BandNodes{begin - patches.cellStart[axis] + 1, end - begin + 1};
  };
  const auto nodesOfPatch = [&](int axis, int patch) {
    int begin, end;
    patches.patchCells(face, axis, patches.patchStart[axis] + patch, begin,
                       end);
    return nodesOf(axis, begin, end);
  };
  const int patch = entry - patches.offsets[face];
  const BandNodes normal = nodesOf(a, cells.begin[a], cells.end[a]);
  const BandNodes slow = nodesOfPatch(b, patch % patches.patches[b]);
  const BandNodes fast = nodesOfPatch(c, patch / patches.patches[b]);

  const size_t strideX = size_t(grid.nyn) * grid.nzn;
  const auto stride = [&](int axis) {
    return axis == 0 ? strideX : axis == 1 ? size_t(grid.nzn) : size_t(1);
  };
  const size_t across = stride(a), down = stride(b), along = stride(c);
  const size_t nodeSize = grid.nxn * strideX;
  const int faceNodes = slow.count * fast.count;
  double sum = 0;
  for (int n = threadIdx.x; n < faceNodes; n += DEFAULT_BLOCK_SIZE) {
    const int i = n / fast.count, j = n % fast.count;
    const auto* node = rhons + normal.first * across + (slow.first + i) * down +
                       (fast.first + j) * along;
    double column = 0;
    for (int s = 0; s < ns; ++s) {
      // Advance only when another species exists, keeping node in bounds.
      if (s)
        node += nodeSize;
      // a band has at most kOpenFaceLayers cells across
#pragma unroll
      for (int m = 0; m <= BCparticles::kOpenFaceLayers; ++m)
        if (m < normal.count)
          column += normal.weight(m) * node[m * across];
    }
    sum += slow.weight(i) * fast.weight(j) * column;
  }
  sum = cudaReduction::blockReduce<DEFAULT_BLOCK_SIZE>(sum, partial,
                                                       cudaReduction::SumOp());
  if (threadIdx.x != 0)
    return;

  const double charge = sum * (grid.dx * grid.dy * grid.dz);

  double mean = state[BandField::Mean][entry];
  double integral = state[BandField::Integral][entry];
  if (advance) {
    mean = runningMean(mean, state[BandField::Copied][entry], cycles,
                       kBandMeanWeight);
    state[BandField::Mean][entry] = mean;
    state[BandField::Copied][entry] = 0.0;
  }
  state[BandField::Charge][entry] = charge;
  state[BandField::Factor][entry] =
      neutralBandFactor(charge, mean, tau, advance, integral);
  state[BandField::Integral][entry] = integral;
}

void NeutralBand::update(const cudaSolverType* rhons, int ns,
                         const grid3DCUDA& grid, double tau, bool advance,
                         cudaStream_t stream) {
  neutralBandUpdateKernel<<<arrays.count, DEFAULT_BLOCK_SIZE, 0, stream>>>(
      layout, arrays, rhons, ns, grid, tau, cycles, advance);
  cudaErrChk(cudaGetLastError());
  cycles += advance;
}
