#include "injectionKernel.cuh"
#include <cstring>

#ifndef HIPIFLY
#include <curand_kernel.h>
#else
#include <hiprand/hiprand_kernel.h>
#endif

namespace {
using namespace iPic3D::loading;
using RNG = curandStatePhilox4_32_10_t;

// Nonnegative double bit patterns have the same ordering as unsigned integers.
__device__ unsigned long long driftBits(double sq) {
  return static_cast<unsigned long long>(__double_as_longlong(sq));
}

template <Profile P>
__global__ void initialParticles(const KERNEL_CONSTANT Initial load,
                                 const KERNEL_CONSTANT Nodes nodes,
                                 const KERNEL_CONSTANT ParticleSoADevice dst,
                                 ParticleIDGenerator ids, LoadError* error,
                                 int first) {
  const uint32_t out = blockIdx.x * blockDim.x + threadIdx.x;
  if (out >= dst.getNOP())
    return;
  const int p = first + out;
  const auto& lattice = load.source.lattice;
  const Site site = lattice.site(p, load.ny, load.nz);
  const Vector pos = load.position(site);
  const double rho = nodes.cellDensity(site.cell);
  auto reject = [&](double sq, bool thermal) {
    if (thermal)
      atomicMax(&error->invalidThermal, p + 1);
    else
      atomicMax(&error->driftBits, driftBits(sq));
  };
  Distribution d;
  if (!prepareDistribution(P, load, nodes, site, pos.y, d, reject))
    return;
  RNG rng;
  curand_init(load.species, kInitialStream | lattice.slot(site), 0, &rng);
  // Convert (0,1] to [0,1) for the startup sampler.
  auto draw = [&] { return 1. - curand_uniform_double(&rng); };
  const Vector vel = load.velocity(P, d, draw);
  storeParticle(dst, out, pos, vel, load.chargeFactor * rho, ids,
                load.base + p);
}

// Only run on bad input. Resolve a position for the final maximum without
// racing an index store against a subsequent update of the maximum.
__global__ void locateDrift(const KERNEL_CONSTANT Initial load,
                            const KERNEL_CONSTANT Nodes nodes,
                            LoadError* error) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= load.count)
    return;
  const auto site = load.source.lattice.site(p, load.ny, load.nz);
  const double sq =
      currentDistribution(load, nodes, site, false).driftSquared();
  if (driftBits(sq) == error->driftBits)
    atomicMax(&error->slot, p);
}
} // namespace

namespace iPic3D::loading {

void launchInitialLoad(const Initial& load, const Nodes& nodes,
                       ParticleSoADevice particles, ParticleIDGenerator ids,
                       LoadError* error, cudaStream_t stream, int first) {
  if (!particles.getNOP())
    return;
  const int blocks = getGridSize(int(particles.getNOP()), DEFAULT_BLOCK_SIZE);
  // Uniform and double Harris differ only in the sign of the prescribed drift.
  auto kernel = initialParticles<Profile::Uniform>;
  if (load.profile == Profile::Current)
    kernel = initialParticles<Profile::Current>;
  else if (load.profile == Profile::LocalThermal)
    kernel = initialParticles<Profile::LocalThermal>;
  else if (load.profile == Profile::Pitch)
    kernel = initialParticles<Profile::Pitch>;
  kernel<<<blocks, DEFAULT_BLOCK_SIZE, 0, stream>>>(load, nodes, particles, ids,
                                                    error, first);
  cudaErrChk(cudaGetLastError());
}

void checkInitialLoad(const Initial& load, const Nodes& nodes,
                      const ParticleSoAHost& host, LoadError* error,
                      cudaStream_t stream) {
  if (!usesCurrent(load.profile)) {
    cudaErrChk(cudaStreamSynchronize(stream));
    return;
  }
  LoadError result{};
  auto read = [&] {
    cudaErrChk(cudaMemcpyAsync(&result, error, sizeof(result),
                               cudaMemcpyDeviceToHost, stream));
    cudaErrChk(cudaStreamSynchronize(stream));
  };
  read();
  if (result.driftBits) {
    locateDrift<<<getGridSize(load.count, DEFAULT_BLOCK_SIZE),
                  DEFAULT_BLOCK_SIZE, 0, stream>>>(load, nodes, error);
    cudaErrChk(cudaGetLastError());
    read();
  }
  double sq = 0.;
  std::memcpy(&sq, &result.driftBits, sizeof(sq));
  if (result.invalidThermal && !result.driftBits)
    host.checkLoading(load, INFINITY, result.invalidThermal - 1, true);
  else
    host.checkLoading(load, sq, result.slot);
}

} // namespace iPic3D::loading

/** The GPU injection (see injectionKernel.cuh). */
__global__ void injectionKernel(const KERNEL_CONSTANT ParticleSoADevice dst,
                                const KERNEL_CONSTANT injectionParameter param,
                                uint32_t soaWriteOffset,
                                unsigned long long rngSeed) {
  const int globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
  const bool trackParticleID = dst.tracksParticleID();
  __shared__ ParticleIDGenerator::counter_type blockBaseSequence;
  if (trackParticleID) {
    if (threadIdx.x == 0) {
      const auto remaining = param.totalInjected - blockIdx.x * blockDim.x;
      blockBaseSequence = param.particleIDGenerator.reserveSequenceBlock(
          remaining < blockDim.x ? remaining : blockDim.x);
    }
    __syncthreads();
  }

  if (globalIdx >= param.totalInjected)
    return;

  // --- 1. The face of this thread: the last one that starts at or before
  // it (pclOffset[0] = 0); unrolled, so that param is indexed by constants
  // only (see KERNEL_CONSTANT).
  int localIdx = globalIdx;
  InjectionFaceRange fr = param.faces[0];
#pragma unroll
  for (int f = 1; f < kFaces; f++) {
    if (globalIdx >= param.pclOffset[f]) {
      localIdx = globalIdx - param.pclOffset[f];
      fr = param.faces[f];
    }
  }

  const auto& source = param.source;
  const auto& lattice = source.lattice;
  const Site site =
      lattice.site(localIdx, fr.nY, fr.nZ, {fr.ixBeg, fr.iyBeg, fr.izBeg});
  const auto g = lattice.global(site.cell);
  const Vector corner{g.x * lattice.spacing.x, g.y * lattice.spacing.y,
                      g.z * lattice.spacing.z};
  RNG rng;
  curand_init(rngSeed, lattice.slot(site), 0, &rng);
  // Preserve the inflow normal generator, draw order and joint redraw.
  Vector pos, vel;
  bool haveSpare = false;
  double spare = 0.;
  do {
    // Philox produces pairs. Carry the unused normal across position draws
    // so a rejection consumes exactly the same sequence as three scalar calls.
    const auto pair = curand_normal2_double(&rng);
    Vector draws;
    if (haveSpare) {
      draws = {spare, pair.x, pair.y};
    } else {
      const auto next = curand_normal2_double(&rng);
      draws = {pair.x, pair.y, next.x};
      spare = next.y;
    }
    haveSpare = !haveSpare;
    vel = source.distribution.velocity(draws);
    pos = lattice.position(site.sub, corner,
                           {curand_uniform_double(&rng),
                            curand_uniform_double(&rng),
                            curand_uniform_double(&rng)});
  } while (pos.x < 0. || pos.x > param.domainLengthX || pos.y < 0. ||
           pos.y > param.domainLengthY || pos.z < 0. ||
           pos.z > param.domainLengthZ ||
           !subluminal(vel.squared(), source.cSq));

  storeParticle(dst, soaWriteOffset + globalIdx, pos, vel,
                param.chargePerParticle, param.particleIDGenerator,
                trackParticleID ? blockBaseSequence + threadIdx.x : 0);
}
