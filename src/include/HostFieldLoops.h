#ifndef HOST_FIELD_LOOPS_H
#define HOST_FIELD_LOOPS_H

/**
 * @file HostFieldLoops.h
 * @brief Pack host fields in VTK (x fastest) or HDF5 (z fastest) order.
 */

#include <algorithm>
#include <cstddef>

/** Fill out[((iz*ly + iy)*lx + ix)*NC + c], 0 <= ix < lx (and so on), with
 *  store(v[c]), where sample(ix + 1, iy + 1, iz + 1, v) writes the NC values
 *  at that local node (index 0 is the ghost layer).
 *
 *  The source is contiguous along k, the output along x.  z therefore runs
 *  innermost in tiles of kNodeTileZ nodes: a thread reads kNodeTileZ
 *  consecutive k of one (i, j), a cache line of doubles, and writes
 *  kNodeTileZ sequential output rows.  The threads share the (z tile, y)
 *  pairs. */
template <int NC, typename T, typename Sample, typename Store>
void fillNodesXFastest(T* out, int lx, int ly, int lz, Sample&& sample,
                       Store&& store) {
  constexpr int kNodeTileZ = 8;
  const int tilesZ = (lz + kNodeTileZ - 1) / kNodeTileZ;
#pragma omp parallel for collapse(2) schedule(static)
  for (int tz = 0; tz < tilesZ; tz++)
    for (int iy = 0; iy < ly; iy++) {
      const int z0 = tz * kNodeTileZ;
      const int z1 = std::min(lz, z0 + kNodeTileZ);
      for (int ix = 0; ix < lx; ix++)
        for (int iz = z0; iz < z1; iz++) {
          double v[NC];
          sample(ix + 1, iy + 1, iz + 1, v);
          T* const o = out + (((size_t)iz * ly + iy) * lx + ix) * NC;
          for (int c = 0; c < NC; c++)
            o[c] = store(v[c]);
        }
    }
}

/** Z-contiguous rows. A two-dimensional slab has one plane. */
template <class T, class Fill>
void fillRows(T* packed, int planes, int rows, int cols, Fill fill) {
  if (!cols)
    return;
#pragma omp parallel for collapse(2) schedule(static)
  for (int i = 0; i < planes; ++i)
    for (int j = 0; j < rows; ++j)
      fill(packed + (std::size_t(i) * rows + j) * cols, i, j);
}

template <class T, class Row>
void packRows(T* packed, int planes, int rows, int cols, Row row,
              double scale = 1.0) {
  fillRows(packed, planes, rows, cols, [&](T* dst, int i, int j) {
    const T* src = row(i, j);
    if (scale == 1.0)
      std::copy_n(src, cols, dst);
    else
      for (int k = 0; k < cols; ++k)
        dst[k] = src[k] * scale;
  });
}

#endif // HOST_FIELD_LOOPS_H
