#include "particleExchange.cuh"

__global__ void compactParticles1(uint32_t stayedCount,
                                  const departureArrayElementType* departures,
                                  int* fillers, const hashedSum* fillerCounts,
                                  int rearCount) {
  const uint32_t tail = blockIdx.x * blockDim.x + threadIdx.x;
  if (tail >= rearCount)
    return;
  const uint32_t pidx = stayedCount + tail;
  const auto departure = departures[pidx];
  if (departure.dest == departureArrayElementType::STAY)
    fillers[fillerCounts->getIndex(pidx, departure.hashedId)] = pidx;
}

__global__ void
compactParticles2(const KERNEL_CONSTANT ParticleSoADevice particles,
                  const departureArrayElementType* departures,
                  const int* fillers, const hashedSum* holeCounts,
                  uint32_t stayedCount) {
  const uint32_t pidx = blockIdx.x * blockDim.x + threadIdx.x;
  if (pidx >= stayedCount)
    return;
  const auto departure = departures[pidx];
  if (departure.dest == departureArrayElementType::STAY)
    return;

  const uint32_t src = fillers[holeCounts->getIndex(pidx, departure.hashedId)];
  particles.x[pidx] = particles.x[src];
  particles.y[pidx] = particles.y[src];
  particles.z[pidx] = particles.z[src];
  particles.u[pidx] = particles.u[src];
  particles.v[pidx] = particles.v[src];
  particles.w[pidx] = particles.w[src];
  particles.q[pidx] = particles.q[src];
  if (particles.id)
    particles.id[pidx] = particles.id[src];
}
