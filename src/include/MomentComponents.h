#ifndef IPIC3D_MOMENT_COMPONENTS_H
#define IPIC3D_MOMENT_COMPONENTS_H

#include <array>

namespace Moments {
// Ordinary species moments. Heat flux has a separate component order.
enum Component { Rho, Jx, Jy, Jz, Pxx, Pxy, Pxz, Pyy, Pyz, Pzz, Count };
inline constexpr int BulkCount = Pxx;
inline constexpr int PressureCount = Count - BulkCount;

// Diagnostic and output spellings in Component order. Output tags and
// probes use uppercase tensor indices.
struct ComponentNames {
  std::array<const char*, Count> diagnostic{"rho", "Jx", "Jy", "Jz"};
  std::array<const char*, PressureCount> pressure{};

  constexpr ComponentNames() {
    constexpr const char* labels[][2] = {{"Pxx", "PXX"}, {"Pxy", "PXY"},
                                         {"Pxz", "PXZ"}, {"Pyy", "PYY"},
                                         {"Pyz", "PYZ"}, {"Pzz", "PZZ"}};
    static_assert(BulkCount == 4 && std::size(labels) == PressureCount);
    for (int c = 0; c < PressureCount; ++c) {
      diagnostic[BulkCount + c] = labels[c][0];
      pressure[c] = labels[c][1];
    }
  }
};
inline constexpr ComponentNames Names{};
} // namespace Moments
#endif
