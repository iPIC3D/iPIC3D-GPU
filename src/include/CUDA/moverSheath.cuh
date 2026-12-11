#ifndef MOVER_SHEATH_CUH
#define MOVER_SHEATH_CUH

#include "Collective.h"
#include "Grid3DCU.h"
#include "VCtopology3D.h"
#include "moverKernel.cuh"

#include <algorithm>

/** Own the device state of the sheath patches on this rank. All species
 *  share the same potential and accumulate charge into the same arrays. */
class MoverSheath {
public:
  SheathLayout layout;
  SheathArrays arrays;

  MoverSheath() = default;
  MoverSheath(const Collective& col, const Grid3DCU& grid) {
    for (int f = 0; f < kFaces; f++)
      if (col.getOpenFaceSheath(f) &&
          grid.get_vct().neighbourP(f) == MPI_PROC_NULL)
        layout.faces |= 1 << f;

    if (layout.faces == 0)
      return;

    const int cellStart[] = {grid.getCellOffsetX(), grid.getCellOffsetY(),
                             grid.getCellOffsetZ()};
    const int cells[] = {grid.getNXC() - 2, grid.getNYC() - 2,
                         grid.getNZC() - 2};
    const int domainCells[] = {col.getNxc(), col.getNyc(), col.getNzc()};
    for (int a = 0; a < 3; a++) {
      layout.cellStart[a] = cellStart[a];
      layout.cells[a] = cells[a];
      layout.boxStart[a] = col.openInflowLayerCells(2 * a);
      const int interior = domainCells[a] - layout.boxStart[a] -
                           col.openInflowLayerCells(2 * a + 1);
      layout.boxPatches[a] = std::max(1, interior / kSheathPatchCells);
      layout.patchStart[a] =
          sheathPatchOf(cellStart[a], layout.boxStart[a], layout.boxPatches[a]);
      layout.patches[a] =
          sheathPatchOf(cellStart[a] + cells[a] - 1, layout.boxStart[a],
                        layout.boxPatches[a]) -
          layout.patchStart[a] + 1;
    }
    arrays.count = layout.count();
    const std::size_t n = arrays.count;
    storage_ = DeviceArray<double>::zeroed(std::size(arrays.planes) * n);
    for (std::size_t plane = 0; plane < std::size(arrays.planes); ++plane)
      arrays.planes[plane] = storage_.devPtr() + plane * n;
  }

  /** Restore the fresh-run state before replaying a mover launch. */
  void reset(cudaStream_t stream) { storage_.setZero(stream); }

  /** Bind this rank's patch offsets and shared buffers to its species. */
  void bind(moverParameter* movers, std::size_t count) const {
    int first[kFaces];
    for (int f = 0; f < kFaces; ++f)
      first[f] = layout.first(f);
    for (std::size_t i = 0; i < count; ++i) {
      auto& mover = movers[i];
      mover.sheath = layout;
      std::copy_n(first, kFaces, mover.sheathFirst);
      mover.sheathPotential = arrays[SheathField::Potential];
      mover.sheathGain = arrays[SheathField::Gain];
      mover.sheathExchange = arrays[SheathField::Exchange];
    }
  }

private:
  DeviceArray<double> storage_;
};

#endif // MOVER_SHEATH_CUH
