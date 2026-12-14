#ifndef IPIC3D_LOCAL_GRID_H
#define IPIC3D_LOCAL_GRID_H

#include <array>
#include <climits>
#include <stdexcept>

namespace iPic3D {

// All scalar stencil indices and Krylov lengths are signed ints. Check the
// largest node volume before adding guards or multiplying any int extents.
// Smaller volumes (including both cleanings) then fit by construction.
struct LocalGrid {
  int nxc, nyc, nzc, nxn, nyn, nzn;

  explicit LocalGrid(std::array<int, 3> interior) {
    const auto [x, y, z] = interior;
    if (x < 1 || y < 1 || z < 1 || x + 3LL > INT_MAX / (y + 3LL) / (z + 3LL))
      throw std::length_error(
          "local node count exceeds the supported index range");
    nxc = x + 2;
    nyc = y + 2;
    nzc = z + 2;
    nxn = nxc + 1;
    nyn = nyc + 1;
    nzn = nzc + 1;
    if (interiorNodes() > INT_MAX / 3)
      throw std::length_error("local Maxwell Krylov length exceeds INT_MAX");
  }

  int cells() const { return nxc * nyc * nzc; }
  int nodes() const { return nxn * nyn * nzn; }
  int interiorCells() const { return (nxc - 2) * (nyc - 2) * (nzc - 2); }
  int maxwellRows() const { return 3 * interiorNodes(); }

  // Along a flat axis div(B) identifies the two interior node planes.
  // Maxwell still keeps both. Extents here include ghosts.
  std::array<int, 3> divBExtents(const bool* flat) const {
    return {flat[0] ? nxc : nxn, flat[1] ? nyc : nyn, flat[2] ? nzc : nzn};
  }
  int divBRows(const bool* flat) const {
    const auto [x, y, z] = divBExtents(flat);
    return (x - 2) * (y - 2) * (z - 2);
  }
  int cleanLinesSlots() const { return 1 + nxn + nyn + nzn; }

private:
  int interiorNodes() const { return (nxn - 2) * (nyn - 2) * (nzn - 2); }
};

} // namespace iPic3D
#endif
