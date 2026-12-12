/* iPIC3D was originally developed by Stefano Markidis and Giovanni Lapenta.
 * This release was contributed by Alec Johnson and Ivy Bo Peng.
 * Publications that use results from iPIC3D need to properly cite
 * 'S. Markidis, G. Lapenta, and Rizwan-uddin. "Multi-scale simulations of
 * plasma with iPIC3D." Mathematics and Computers in Simulation 80.7 (2010):
 * 1509-1519.'
 *
 *        Copyright 2015 KTH Royal Institute of Technology
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/***************************************************************************
  BcFields3D.h  -  Library to manage boundary conditions for fields
  -------------------
begin                : Fri Jan 2009
developers           : Stefano Markidis, Giovanni Lapenta
 ***************************************************************************/

#include "BcFields3D.h"

#include <cstddef>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
// Fix the indexing and boundary rule at compile time so the compiler can
// vectorize the contiguous inner loops on X and Y faces.
template <int axis, HostGhostCode rule>
void fillPlane(double*** field, const int n[3], int ghost, int inside) {
  const int rows = n[slowAxis(axis)];
  const int cols = n[fastAxis(axis)];
  const auto fillRow = [&](int i) {
    for (int j = 0; j < cols; ++j) {
      const auto cell = [=](int layer) -> double& {
        if constexpr (axis == 0)
          return field[layer][i][j];
        else if constexpr (axis == 1)
          return field[i][layer][j];
        else
          return field[i][j][layer];
      };
      double& dest = cell(ghost);
      if constexpr (rule == kHostGhostZero) {
        dest = 0.0;
      } else {
        const double src = cell(inside);
        dest = rule == kHostGhostNegate ? -src : src;
      }
    }
  };

#ifdef _OPENMP
  // Z faces touch one value per row. X and Y stream contiguous doubles
  // and need more cells per thread to pay for starting a team.
  constexpr std::size_t cellsPerThread = axis == 2 ? 1024 : 4096;
  const std::size_t cells = static_cast<std::size_t>(rows) * cols;
  const int threads = cells >= 2 * cellsPerThread ? omp_get_max_threads() : 1;
  if (threads > 1 && rows >= threads && cells >= threads * cellsPerThread &&
      !omp_in_parallel()) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < rows; ++i)
      fillRow(i);
    return;
  }
#endif
  for (int i = 0; i < rows; ++i)
    fillRow(i);
}

template <Face F, auto Neighbour>
void fillFace(double*** field, const int n[3], int code,
              const VirtualTopology3D* vct) {
  if ((vct->*Neighbour)(F) != MPI_PROC_NULL)
    return;

  constexpr int axis = faceAxis(F);
  const int ghost = faceHigh(F) ? n[axis] - 1 : 0;
  const int inside = faceHigh(F) ? n[axis] - 2 : 1;
  switch (code) {
  case kHostGhostNegate:
    fillPlane<axis, kHostGhostNegate>(field, n, ghost, inside);
    break;
  case kHostGhostZero:
    fillPlane<axis, kHostGhostZero>(field, n, ghost, inside);
    break;
  case kHostGhostCopy:
    fillPlane<axis, kHostGhostCopy>(field, n, ghost, inside);
    break;
  }
}

template <auto Neighbour>
void fillFaces(int nx, int ny, int nz, double*** field, int xr, int xl, int yr,
               int yl, int zr, int zl, const VirtualTopology3D* vct) {
  const int n[] = {nx, ny, nz};
  // Later faces include the edges and corners filled by earlier ones.
  fillFace<FACE_XL, Neighbour>(field, n, xl, vct);
  fillFace<FACE_XR, Neighbour>(field, n, xr, vct);
  fillFace<FACE_YL, Neighbour>(field, n, yl, vct);
  fillFace<FACE_YR, Neighbour>(field, n, yr, vct);
  fillFace<FACE_ZL, Neighbour>(field, n, zl, vct);
  fillFace<FACE_ZR, Neighbour>(field, n, zr, vct);
}
} // namespace

void BCface(int nx, int ny, int nz, double*** field, int xr, int xl, int yr,
            int yl, int zr, int zl, const VirtualTopology3D* vct) {
  fillFaces<&VirtualTopology3D::neighbour>(nx, ny, nz, field, xr, xl, yr, yl,
                                           zr, zl, vct);
}

void BCface_P(int nx, int ny, int nz, double*** field, int xr, int xl, int yr,
              int yl, int zr, int zl, const VirtualTopology3D* vct) {
  fillFaces<&VirtualTopology3D::neighbourP>(nx, ny, nz, field, xr, xl, yr, yl,
                                            zr, zl, vct);
}

void BCface(int nx, int ny, int nz, int ns, double**** field, int xr, int xl,
            int yr, int yl, int zr, int zl, const VirtualTopology3D* vct) {
  BCface(nx, ny, nz, field[ns], xr, xl, yr, yl, zr, zl, vct);
}

void BCface_P(int nx, int ny, int nz, int ns, double**** field, int xr, int xl,
              int yr, int yl, int zr, int zl, const VirtualTopology3D* vct) {
  BCface_P(nx, ny, nz, field[ns], xr, xl, yr, yl, zr, zl, vct);
}
