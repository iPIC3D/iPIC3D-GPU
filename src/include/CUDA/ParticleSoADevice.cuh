#ifndef PARTICLE_SOA_DEVICE_CUH
#define PARTICLE_SOA_DEVICE_CUH

#include "cudaTypeDef.cuh"
#include <array>

/**
 * @brief Lightweight POD descriptor for SoA particle data on the GPU.
 *
 * Holds device pointers for particle fields plus count and capacity.
 * The ID pointer is null when particle tracking is disabled for this species.
 * Kernels take the descriptor by value or read its device mirror.
 * No ownership semantics: the owning container (particleArrayCUDA) manages
 * allocation.
 */
struct ParticleSoADevice {
  cudaPclType_U* u;   // velocity x
  cudaPclType_V* v;   // velocity y
  cudaPclType_W* w;   // velocity z
  cudaPclType_Q* q;   // charge
  cudaPclType_X* x;   // position x
  cudaPclType_Y* y;   // position y
  cudaPclType_Z* z;   // position z
  cudaPclType_ID* id; // particle ID, null when tracking is disabled
  uint32_t nop;       // current number of particles
  uint32_t capacity;  // allocated capacity (elements per field)
  bool trackParticleID;

  __host__ __device__ __forceinline__ uint32_t getNOP() const { return nop; }

  /** Allocated capacity per SoA field (in elements). */
  __host__ __device__ __forceinline__ uint32_t getCapacity() const {
    return capacity;
  }
  __host__ __device__ __forceinline__ bool tracksParticleID() const {
    return trackParticleID;
  }

  // Compaction and splitting transfer charge and identity differently.
  __device__ __forceinline__ void copyPhaseSpace(uint32_t dst,
                                                 uint32_t src) const {
    x[dst] = x[src];
    y[dst] = y[src];
    z[dst] = z[src];
    u[dst] = u[src];
    v[dst] = v[src];
    w[dst] = w[src];
  }

  __host__ __device__ __forceinline__ cudaPclType_U* getU() const { return u; }
  __host__ __device__ __forceinline__ cudaPclType_V* getV() const { return v; }
  __host__ __device__ __forceinline__ cudaPclType_W* getW() const { return w; }
  __host__ __device__ __forceinline__ cudaPclType_Q* getQ() const { return q; }
  __host__ __device__ __forceinline__ cudaPclType_X* getX() const { return x; }
  __host__ __device__ __forceinline__ cudaPclType_Y* getY() const { return y; }
  __host__ __device__ __forceinline__ cudaPclType_Z* getZ() const { return z; }
  __host__ __device__ __forceinline__ cudaPclType_ID* getID() const {
    return id;
  }
};

static_assert(std::is_trivially_copyable_v<ParticleSoADevice>);

namespace ParticleStorage {
// The floating-point arrays are allocated together on both host and device.
// The optional integer ID is separate and has its own element type.
template <class SoA> constexpr auto values(SoA& a) {
  return std::array{&a.u, &a.v, &a.w, &a.q, &a.x, &a.y, &a.z};
}

constexpr size_t bytes(size_t capacity, bool tracked) {
  constexpr ParticleSoADevice view{};
  return capacity * (values(view).size() * sizeof(cudaParticleType) +
                     (tracked ? sizeof(cudaPclType_ID) : 0));
}
} // namespace ParticleStorage

#endif // PARTICLE_SOA_DEVICE_CUH
