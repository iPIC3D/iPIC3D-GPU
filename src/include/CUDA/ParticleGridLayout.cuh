#ifndef IPIC3D_PARTICLE_GRID_LAYOUT_CUH
#define IPIC3D_PARTICLE_GRID_LAYOUT_CUH

#include "HeatFluxComponents.h"
#include "MomentComponents.h"
#include "cudaTypeDef.cuh"
#include <climits>

// The checked local node count bounds the number of records and the size of
// each scalar plane. Only the offsets into multi-component buffers need
// widening.
namespace PackedField {
enum Component { Bx, By, Bz, Ex, Ey, Ez, Components };
inline constexpr int Corners = 4;
inline constexpr int Stride = Corners * Components;

// k runs fastest. The four corners at k+1 start at the next record.
__host__ __device__ constexpr int records(int nxn, int nyn, int nzn) {
  return (nxn - 1) * (nyn - 1) * nzn;
}
__host__ __device__ constexpr int record(int x, int y, int z, int nyn,
                                         int nzn) {
  return (x * (nyn - 1) + y) * nzn + z;
}
template <class Index = size_t>
__host__ __device__ constexpr Index offset(int record, int corner = 0,
                                           int component = 0) {
  return Index(record) * Stride + corner * Components + component;
}
constexpr size_t bytes(int count) {
  static_assert(SIZE_MAX / sizeof(cudaFieldType) / Stride >= INT_MAX);
  return offset(count) * sizeof(cudaFieldType);
}
} // namespace PackedField

namespace Moments {
// Per species. One plane per component, each with the same guarded nodes.
struct Layout {
  size_t nodes;
  // A component plane and its last node must fit in the index together.
  __host__ __device__ constexpr bool fits32(int planes = Count) const {
    return nodes <= (size_t(UINT32_MAX) + 1) / planes;
  }
  template <typename Index = size_t>
  __host__ __device__ constexpr Index offset(int component) const {
    return Index(nodes) * component;
  }
  constexpr size_t bytes(int planes = Count) const {
    static_assert(SIZE_MAX / sizeof(cudaMomentType) / Count >= INT_MAX);
    static_assert(SIZE_MAX / sizeof(cudaMomentType) /
                      HeatFlux::ComponentCount >=
                  INT_MAX);
    return offset(planes) * sizeof(cudaMomentType);
  }
};
} // namespace Moments
#endif
