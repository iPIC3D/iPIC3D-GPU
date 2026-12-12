#ifndef PARTICLE_ARRAY_CUDA_CUH
#define PARTICLE_ARRAY_CUDA_CUH

#include "OutputTagConfig.h"
#include "Particle.h"
#include "ParticleArrayConfig.h"
#include "ParticleIDGenerator.cuh"
#include "ParticleSoADevice.cuh"
#include "ParticleSoAHost.h"
#include "arrayCUDA.cuh"
#include "cudaTypeDef.cuh"
#include <cmath>
#include <initializer_list>
#include <tuple>

/** Capacity in particles, rounded to the 64-element allocation quantum. */
inline uint32_t particleCapacity(double requested) {
  const double capacity = ParticleArrayConfig::roundedCapacity(requested);
  if (!(requested >= 0 && capacity <= UINT32_MAX))
    throw std::length_error("Particle count exceeds device indexing range");
  return static_cast<uint32_t>(capacity);
}

/** One live allocation per SoA field. Cell sorting rotates these pointers with
 *  its scratch buffer. Only the plain ParticleSoADevice base is mirrored to
 * kernels. */
class particleArrayCUDA final : public ParticleSoADevice {
  particleArrayCUDA() : ParticleSoADevice{} {}

  template <class T>
  DeviceArray<T> copyField(const T* source, uint32_t capacity,
                           cudaStream_t copyStream) const {
    DeviceArray<T> next(capacity);
    if (nop)
      cudaErrChk(cudaMemcpyAsync(next.devPtr(), source, nop * sizeof(T),
                                 cudaMemcpyDefault, copyStream));
    return next;
  }

  // One mapping for initial uploads, full or selected output, and test batches.
  template <class Copy>
  void particleArrays(ParticleSoAHost& host, const ParticleOutputArrays& arrays,
                      Copy copy) const {
    if (!nop)
      return;
    if (arrays.velocity) {
      copy(u, host.getUallMut());
      copy(v, host.getVallMut());
      copy(w, host.getWallMut());
    }
    if (arrays.charge)
      copy(q, host.getQallMut());
    if (arrays.position) {
      copy(x, host.getXallMut());
      copy(y, host.getYallMut());
      copy(z, host.getZallMut());
    }
    if (arrays.id && trackParticleID && host.tracksParticleID())
      copy(id, host.getIDallMut());
  }

public:
  // The initializer will fill [0, count) directly. No host particle
  // storage or transfers are needed, including for initially empty species.
  particleArrayCUDA(uint32_t count, bool tracked, double headroom)
      : particleArrayCUDA() {
    nop = count;
    capacity = particleCapacity(nop * headroom);
    if (capacity < nop)
      throw std::length_error("Particle capacity below initial count");
    trackParticleID = tracked;
    for (auto** array : {&u, &v, &w, &q, &x, &y, &z})
      *array = DeviceArray<cudaParticleType>(capacity).exchangeAllocation();
    if (tracked)
      id = DeviceArray<cudaPclType_ID>(capacity).exchangeAllocation();
  }

  // Checkpoints and the compatibility loader own a complete host snapshot.
  particleArrayCUDA(ParticleSoAHost* host, double headroom,
                    cudaStream_t deviceStream = 0)
      : particleArrayCUDA(host->getNOP(), host->tracksParticleID(), headroom) {
    particleArrays(
        *host, ParticleOutputArrays::all(), [&](auto* dst, const auto* src) {
          cudaErrChk(cudaMemcpyAsync(dst, src, nop * sizeof(*dst),
                                     cudaMemcpyHostToDevice, deviceStream));
        });
    if (nop)
      cudaErrChk(cudaStreamSynchronize(deviceStream));
  }

  void copyParticleArraysToHostAsync(ParticleSoAHost& host,
                                     const ParticleOutputArrays& arrays,
                                     cudaStream_t stream,
                                     int offset = 0) const {
    particleArrays(host, arrays, [&](const auto* src, auto* dst) {
      cudaErrChk(cudaMemcpyAsync(dst + offset, src, nop * sizeof(*src),
                                 cudaMemcpyDeviceToHost, stream));
    });
  }

  particleArrayCUDA(const particleArrayCUDA&) = delete;
  particleArrayCUDA& operator=(const particleArrayCUDA&) = delete;
  ~particleArrayCUDA() {
    for (void* field : std::initializer_list<void*>{u, v, w, q, x, y, z, id})
      if (field)
        (void)cudaFree(field);
  }

  /** Publish the final device pointers and population count. */
  ParticleSoADevice* copyToDevice(cudaStream_t stream) {
    DeviceArray<ParticleSoADevice> device(1);
    copyToDeviceAsync(device.devPtr(), stream);
    cudaErrChk(cudaStreamSynchronize(stream));
    return device.exchangeAllocation();
  }

  void copyToDeviceAsync(ParticleSoADevice* device, cudaStream_t stream) const {
    cudaErrChk(
        cudaMemcpyAsync(device, static_cast<const ParticleSoADevice*>(this),
                        sizeof(*device), cudaMemcpyHostToDevice, stream));
  }

  void setNOP(uint32_t count) { nop = count; }

  /**
   * @brief Expand the SoA capacity while preserving the existing particles.
   * @param targetSize Requested capacity in elements.
   * @param deviceStream CUDA stream used for the staged field copies.
   * @return Final allocated SoA capacity.
   */
  __host__ uint32_t expand(double targetSize, cudaStream_t deviceStream) {
    const uint32_t newCap = particleCapacity(targetSize);
    if (newCap <= capacity)
      return capacity;
    // Keep at most two extra fields live and synchronize once per batch.
    auto grow = [&](auto*&... fields) {
      auto next = std::make_tuple(copyField(fields, newCap, deviceStream)...);
      cudaErrChk(cudaStreamSynchronize(deviceStream));
      std::apply(
          [&](auto&... buffers) {
            ((fields = buffers.exchangeAllocation(fields, capacity)), ...);
          },
          next);
    };
    grow(u, v);
    grow(w, q);
    grow(x, y);
    if (trackParticleID)
      grow(z, id);
    else
      grow(z);

    capacity = newCap;
    return capacity;
  }
};

/**
 * @brief Device kernel: scatter AoS particles from a staging buffer into the
 *        main SoA arrays of a particleArrayCUDA at a given offset.
 *
 * Used after H→D AoS copies (incoming MPI particles, repopulated, exosphere)
 * to populate the SoA arrays that all GPU compute kernels read from.
 *
 * @param aosStagingBuf  device pointer to AoS staging buffer (source)
 * @param pclsArray      destination particle SoA view
 * @param destOffset     first particle index in SoA to write to
 * @param count          number of particles to scatter
 * @param particleIDGenerator Shared species-local ID generator
 */
__global__ void
scatterAoSToSoAKernel(const SpeciesParticle* __restrict__ aosStagingBuf,
                      const KERNEL_CONSTANT ParticleSoADevice pclsArray,
                      uint32_t destOffset, uint32_t count,
                      ParticleIDGenerator particleIDGenerator);

#endif // PARTICLE_ARRAY_CUDA_CUH
