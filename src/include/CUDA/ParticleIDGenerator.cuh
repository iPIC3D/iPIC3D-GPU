#ifndef PARTICLE_ID_GENERATOR_CUH
#define PARTICLE_ID_GENERATOR_CUH

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include <mpi.h>

#include "cudaTypeDef.cuh"

/**
 * @brief Copyable host/device handle for particle-ID allocation.
 *
 * IDs are rank/species-striped:
 *
 *   id = (sequence * mpiSize + mpiRank) * speciesCount + speciesIndex
 *
 * UINT64_MAX is reserved as the invalid/missing-ID sentinel.
 */
struct ParticleIDGenerator {
  using counter_type = unsigned long long;

  counter_type* nextSequence = nullptr;
  int mpiRank = 0;
  int mpiSize = 1;
  int speciesIndex = 0;
  int speciesCount = 1;

  __host__ __device__ cudaPclType_ID
  idFromSequence(counter_type sequence) const {
    return static_cast<cudaPclType_ID>(
        (sequence * static_cast<counter_type>(mpiSize) +
         static_cast<counter_type>(mpiRank)) *
            static_cast<counter_type>(speciesCount) +
        static_cast<counter_type>(speciesIndex));
  }

#if defined(__CUDACC__) || defined(__HIPCC__)
  __device__ __forceinline__ counter_type
  reserveSequenceBlock(counter_type count) const {
    return atomicAdd(nextSequence, count);
  }

  __device__ __forceinline__ cudaPclType_ID generateID() const {
    return idFromSequence(reserveSequenceBlock(1));
  }
#endif
};

/**
 * @brief Host-side owner for one species' device-visible ID counter.
 */
class ParticleIDGeneratorState {
public:
  using counter_type = ParticleIDGenerator::counter_type;

  ParticleIDGeneratorState() = default;

  ParticleIDGeneratorState(const ParticleIDGeneratorState&) = delete;
  ParticleIDGeneratorState& operator=(const ParticleIDGeneratorState&) = delete;

  ParticleIDGeneratorState(ParticleIDGeneratorState&& other) noexcept {
    moveFrom(other);
  }

  ParticleIDGeneratorState&
  operator=(ParticleIDGeneratorState&& other) noexcept {
    if (this != &other) {
      release();
      moveFrom(other);
    }
    return *this;
  }

  ~ParticleIDGeneratorState() { release(); }

  void initialize(int mpiRank, int mpiSize, int speciesIndex,
                  int speciesCount) {
    mpiRank_ = mpiRank;
    mpiSize_ = mpiSize > 0 ? mpiSize : 1;
    speciesCount_ = speciesCount > 0 ? speciesCount : 1;
    if (speciesIndex < 0 || speciesIndex >= speciesCount_)
      throw std::runtime_error(
          "Particle ID generator received invalid species index");
    speciesIndex_ = speciesIndex;
    hostNextSequence() = 0;
  }

  void ensureDeviceCounter(cudaStream_t stream = 0) {
    if (deviceNextSequence_ == nullptr)
      cudaErrChk(cudaMalloc(&deviceNextSequence_, sizeof(counter_type)));
    syncDeviceCounter(stream);
  }

  /** Restore the counter and replace missing checkpoint IDs in particle order.
   *  Every rank advances by the largest number of repairs on any rank. */
  void restoreIDs(cudaPclType_ID* ids, int count, MPI_Comm comm) {
    // Valid IDs exclude UINT64_MAX, so max(id + 1) distinguishes an empty
    // checkpoint from one containing just ID zero.
    std::uint64_t local[2]{}, global[2];
    for (int i = 0; i < count; ++i) {
      if (ids[i] == PARTICLE_ID_INVALID)
        ++local[1];
      else
        local[0] = std::max(local[0], ids[i] + 1);
    }
    MPI_Allreduce(local, global, 2, MPI_UINT64_T, MPI_MAX, comm);

    if (global[0]) {
      const auto maxID = global[0] - 1;
      const counter_type next =
          (maxID - speciesIndex_) / speciesCount_ / mpiSize_ + 1;
      hostNextSequence() = std::max(hostNextSequence(), next);
    }
    auto sequence = reserveHostSequenceBlock(global[1]);
    if (local[1])
      for (int i = 0; i < count; ++i)
        if (ids[i] == PARTICLE_ID_INVALID)
          ids[i] = idFromSequence(sequence++);
  }

  counter_type reserveHostSequenceBlock(counter_type count,
                                        cudaStream_t stream = 0) {
    const counter_type base = hostNextSequence();
    const counter_type capacity = sequenceCapacity();
    if (base > capacity || count > capacity - base)
      throw std::runtime_error(
          "Particle ID generator exhausted uint64 ID range");
    hostNextSequence() += count;
    if (deviceNextSequence_ != nullptr)
      syncDeviceCounter(stream);
    return base;
  }

  cudaPclType_ID generateHostID(cudaStream_t stream = 0) {
    return idFromSequence(reserveHostSequenceBlock(1, stream));
  }

  __host__ cudaPclType_ID idFromSequence(counter_type sequence) const {
    return handle().idFromSequence(sequence);
  }

  ParticleIDGenerator handle() const {
    ParticleIDGenerator h;
    h.nextSequence = deviceNextSequence_;
    h.mpiRank = mpiRank_;
    h.mpiSize = mpiSize_;
    h.speciesIndex = speciesIndex_;
    h.speciesCount = speciesCount_;
    return h;
  }

private:
  counter_type& hostNextSequence() { return hostNextSequence_[0]; }

  static constexpr cudaPclType_ID maxValidID() {
    return PARTICLE_ID_INVALID - static_cast<cudaPclType_ID>(1);
  }

  counter_type sequenceCapacity() const {
    const cudaPclType_ID species = static_cast<cudaPclType_ID>(speciesIndex_);
    if (species > maxValidID())
      return 0;
    const cudaPclType_ID maxRankSequence =
        (maxValidID() - species) / static_cast<cudaPclType_ID>(speciesCount_);
    const cudaPclType_ID rank = static_cast<cudaPclType_ID>(mpiRank_);
    if (rank > maxRankSequence)
      return 0;
    return static_cast<counter_type>((maxRankSequence - rank) /
                                     static_cast<cudaPclType_ID>(mpiSize_)) +
           1;
  }

  void syncDeviceCounter(cudaStream_t stream) {
    cudaErrChk(cudaMemcpyAsync(deviceNextSequence_, hostNextSequence_.data(),
                               sizeof(counter_type), cudaMemcpyHostToDevice,
                               stream));
    cudaErrChk(cudaStreamSynchronize(stream));
  }

  void release() {
    if (deviceNextSequence_ != nullptr) {
      cudaFree(deviceNextSequence_);
      deviceNextSequence_ = nullptr;
    }
  }

  void moveFrom(ParticleIDGeneratorState& other) {
    deviceNextSequence_ = other.deviceNextSequence_;
    hostNextSequence() = other.hostNextSequence();
    mpiRank_ = other.mpiRank_;
    mpiSize_ = other.mpiSize_;
    speciesIndex_ = other.speciesIndex_;
    speciesCount_ = other.speciesCount_;
    other.deviceNextSequence_ = nullptr;
    other.hostNextSequence() = 0;
    other.mpiRank_ = 0;
    other.mpiSize_ = 1;
    other.speciesIndex_ = 0;
    other.speciesCount_ = 1;
  }

  counter_type* deviceNextSequence_ = nullptr;
  // the host counter, page-locked (copied to the device counter)
  PinnedVector<counter_type> hostNextSequence_ =
      PinnedVector<counter_type>(1, 0);
  int mpiRank_ = 0;
  int mpiSize_ = 1;
  int speciesIndex_ = 0;
  int speciesCount_ = 1;
};

#endif // PARTICLE_ID_GENERATOR_CUH
