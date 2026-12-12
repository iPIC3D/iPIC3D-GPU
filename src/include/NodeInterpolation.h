#ifndef IPIC3D_NODE_INTERPOLATION_H
#define IPIC3D_NODE_INTERPOLATION_H

#include "cudaTypeDef.cuh"

/** Row-major [i][j][k] index of an array with extents (., ny, nz). */
__host__ __device__ inline int stencilIdx(int i, int j, int k, int ny, int nz) {
  return (i * ny + j) * nz + k;
}

/** The conductor face planes among the node planes of cell (i, j, k):
 *  on[e][s] for its low (s = 0) and high (s = 1) node plane along axis e.
 *  The default has none: the stencils below are then the plain ones (the
 *  compiler folds the constant selects). */
struct ImagePlanes {
  bool on[3][2] = {};
};
/** interpN2C, the mean of the 8 nodes, at centre (i, j, k); on the
 *  conductor planes p a charge-like scalar is read through the image, as
 *  0. */
template <typename T>
__host__ __device__ inline T interpN2CAt(const T* __restrict__ N, int i, int j,
                                         int k, int nyn, int nzn,
                                         ImagePlanes p = {}) {
  const auto n = [&](int a, int b, int c) {
    return p.on[0][a] || p.on[1][b] || p.on[2][c]
               ? T(0)
               : N[stencilIdx(i + a, j + b, k + c, nyn, nzn)];
  };
  return 0.125 * (n(0, 0, 0) + n(1, 0, 0) + n(0, 1, 0) + n(0, 0, 1) +
                  n(1, 1, 0) + n(1, 0, 1) + n(0, 1, 1) + n(1, 1, 1));
}

#endif
