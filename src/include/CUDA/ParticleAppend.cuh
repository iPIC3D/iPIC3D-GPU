#ifndef IPIC3D_PARTICLE_APPEND_CUH
#define IPIC3D_PARTICLE_APPEND_CUH

#include "CellSortLayout.cuh"
#include "particleExchange.cuh"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace ParticleStorage {
// Snapshot after MPI exchange. The SoA and departure flags grow together.
// The sorter can still have an older capacity, or await its first use.
struct Append {
  int sortCells = 0;
  int maxInjection = 0; // zero for non-producing species
  uint32_t resident = 0, capacity = 0;
  bool tracked = false;
  int incoming = 0;
  size_t staging = 0, sortAllocated = 0;

  // Debit incremental allocations only. Each growth discards old scratch
  // first, except for the live SoA which copies a batch of fields at a time.
  bool fits(int limit, size_t& available, size_t& overlap) const {
    const int extra = std::min(maxInjection, limit);
    if (incoming < 0 || incoming > Larray<SpeciesParticle>::maxCapacity - extra)
      return false;
    const int arrivals = incoming + extra;
    // Full output and restart use aligned host arrays for the whole species.
    const uint64_t total = uint64_t(resident) + arrivals;
    if (total > Larray<cudaParticleType>::maxCapacity)
      return false;
    const auto target = ParticleArrayConfig::growthTarget(
        capacity, static_cast<uint32_t>(total));
    const double rounded = target > capacity
                               ? ParticleArrayConfig::roundedCapacity(target)
                               : capacity;
    if (rounded > UINT32_MAX)
      return false;
    const auto next = static_cast<uint32_t>(rounded);
    const auto growth = next - capacity;
    size_t required =
        bytes(growth, tracked) + growth * sizeof(departureArrayElementType);
    if (growth)
      overlap = std::max(overlap, particleArrayCUDA::growthBatch *
                                      sizeof(cudaParticleType) * capacity);
    if (size_t(arrivals) > staging) {
      const auto records = DeviceArray<SpeciesParticle>::allocationSize(
          arrivals, ParticleArrayConfig::RESIZE_FACTOR);
      if (!records || records - staging > available / sizeof(SpeciesParticle))
        return false;
      available -= (records - staging) * sizeof(SpeciesParticle);
    }
    if (sortCells && (resident || arrivals))
      required += CellSort::bytes(sortCells, next) - sortAllocated;
    if (required > available)
      return false;
    available -= required;
    return true;
  }
};

// All producing species get the same ceiling to preserve neutral pairs.
// Include mandatory arrivals for every species and leave 20% free. Typically
// the entire source fits and only one pass over the species is needed.
inline int injectionLimit(const std::vector<Append>& plans, size_t freeBytes) {
  const size_t budget = freeBytes - freeBytes / 5 - (freeBytes % 5 != 0);
  if (!budget)
    return 0;
  const auto fits = [&](int limit) {
    size_t available = budget, overlap = 0;
    for (const auto& plan : plans)
      if (!plan.fits(limit, available, overlap))
        return false;
    // Species expand serially so at most one copy batch overlaps.
    return overlap <= available;
  };
  int high = 0;
  for (const auto& plan : plans)
    high = std::max(high, plan.maxInjection);
  if (fits(high))
    return high;
  int low = 0;
  while (high - low > 1) {
    const int mid = low + (high - low) / 2;
    if (fits(mid))
      low = mid;
    else
      high = mid;
  }
  return low;
}
} // namespace ParticleStorage

#endif
