#ifndef MOVER_SHEATH_CUH
#define MOVER_SHEATH_CUH

#include "moverKernel.cuh"
#include "patchState.cuh"

#include <algorithm>

/** Own the device state of the sheath patches on this rank. All species
 *  share the same potential and accumulate charge into the same arrays. */
class MoverSheath
    : public PatchState<SheathLayout, kSheathCheckpointFields, kSheathRecord> {
public:
  MoverSheath() = default;
  MoverSheath(const Collective& col, const Grid3DCU& grid)
      : PatchState(rankPatches<SheathLayout>(col.getOpenFaceSheathFaces(), col,
                                             grid)) {}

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
};

#endif // MOVER_SHEATH_CUH
