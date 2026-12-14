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

#include "Com3DNonblk.h"
#include "BcFields3D.h"
#include "BoundaryFaces.h"
#include "EMfields3D.h"
#include "Grid3DCU.h"
#include "MPIdata.h"
#include "VCtopology3D.h"
#include <cassert>
#include <iterator>

namespace {
// At most one receive and one send per face. Edges and corners sharing a
// neighbour are combined by the derived datatypes. Each wait ends one stage.
class HaloRequests {
public:
  explicit HaloRequests(MPI_Comm comm) : comm_(comm) {
#ifndef NDEBUG
    assert(MPIdata::onMainThread());
    // Diagnostic builds want individual request errors. The Cartesian
    // communicator is shared with the solver, so restore its handler below.
    check(MPI_Comm_get_errhandler(comm_, &previous_),
          "MPI_Comm_get_errhandler");
    check(MPI_Comm_set_errhandler(comm_, MPI_ERRORS_RETURN),
          "MPI_Comm_set_errhandler");
#endif
  }

  HaloRequests(const HaloRequests&) = delete;
  HaloRequests& operator=(const HaloRequests&) = delete;

#ifndef NDEBUG
  ~HaloRequests() {
    check(MPI_Comm_set_errhandler(comm_, previous_), "MPI_Comm_set_errhandler");
    check(MPI_Errhandler_free(&previous_), "MPI_Errhandler_free");
  }
#endif

  // Describe each transfer once. Post all receives before any sends.
  // Tags identify the sender's face, including when both peers are the same
  // rank. Face order pairs each low face with its high face.
  template <class Transfers>
  void post(const int (&peer)[kFaces], Transfers transfers) {
    assert(count_ == 0);
    transfers([&](Face f, MPI_Datatype type, double* ghost, const double*) {
      check(MPI_Irecv(ghost, 1, type, peer[f], tag[f ^ 1], comm_, next()),
            "MPI_Irecv");
    });
    transfers([&](Face f, MPI_Datatype type, double*, const double* source) {
      check(MPI_Isend(source, 1, type, peer[f], tag[f], comm_, next()),
            "MPI_Isend");
    });
  }

  void wait(const char* stage) {
    MPI_Status statuses[capacity];
    MPIdata::waitAll(comm_, stage, count_, requests_, statuses);
    count_ = 0;
  }

private:
  MPI_Request* next() {
    assert(count_ < capacity);
    return &requests_[count_++];
  }

  void check(int error, const char* operation) {
    MPIdata::checkMPI(comm_, error, "host halo", operation);
  }

  static constexpr int tag[kFaces] = {1, 4, 2, 5, 3, 6};
  static constexpr int capacity = 2 * kFaces;
  MPI_Comm comm_;
  MPI_Request requests_[capacity];
  int count_ = 0;
#ifndef NDEBUG
  MPI_Errhandler previous_;
#endif
};

void checkType(int status, const char* operation) {
  MPIdata::checkMPI(MPI_COMM_WORLD, status, "host halo types", operation);
}
} // namespace

std::array<int, 3> halo::Geometry::extents(const Grid& grid) const {
  if (cells)
    return {grid.getNXC(), grid.getNYC(), grid.getNZC()};
  return {grid.getNXN(), grid.getNYN(), grid.getNZN()};
}

// All arrays have one ghost plane per side and contiguous Z rows.
// Use MPI_Aint before multiplying dimensions, even for large byte strides.
halo::HostExchange::Types::Types(const std::array<int, 3>& extents) {
  const auto [nx, ny, nz] = extents;
  constexpr MPI_Aint cell = sizeof(double);
  const MPI_Aint row = nz * cell;
  const MPI_Aint plane = ny * row;
  const auto vector = [&](Type type, int count, int block, MPI_Aint stride,
                          MPI_Datatype base = MPI_DOUBLE) {
    checkType(
        MPI_Type_create_hvector(count, block, stride, base, &handle[type]),
        "MPI_Type_create_hvector");
  };

  vector(EdgeX, nx - 2, 1, plane);
  vector(EdgeY, ny - 2, 1, row);
  checkType(MPI_Type_contiguous(nz - 2, MPI_DOUBLE, &handle[EdgeZ]),
            "MPI_Type_contiguous");

  vector(FaceX, ny - 2, nz - 2, row);
  vector(FaceY, nx - 2, nz - 2, plane);
  vector(FaceZ, nx - 2, 1, plane, handle[EdgeY]);

  // A pair spans the low and high ghost planes of the transverse axis.
  vector(PairX, 2, 1, (ny - 1) * row, handle[EdgeX]);
  vector(PairY, 2, 1, (nz - 1) * cell, handle[EdgeY]);
  vector(PairZ, 2, nz - 2, (nx - 1) * plane);
  const MPI_Aint offsets[] = {0, row - cell, plane - row, plane - cell};
  checkType(MPI_Type_create_hindexed_block(std::size(offsets), 1, offsets,
                                           MPI_DOUBLE, &handle[Corners]),
            "MPI_Type_create_hindexed_block");
  for (auto& type : handle)
    checkType(MPI_Type_commit(&type), "MPI_Type_commit");
}

halo::HostExchange::Types::~Types() {
  for (auto& type : handle)
    checkType(MPI_Type_free(&type), "MPI_Type_free");
}

halo::HostExchange::HostExchange(const Grid& grid)
    : centers_(Centers.extents(grid)), nodes_(Nodes.extents(grid)) {}

// Each stage posts remote transfers, copies periodic ghosts on this rank,
// then waits before the next stage reads those ghosts.
void halo::HostExchange::exchange(int nx, int ny, int nz, double*** vector,
                                  const VirtualTopology3D& topology,
                                  Geometry geometry, Stencil stencil,
                                  GridKind kind) const {
  const auto grid = topology.cartesian(kind == GridKind::Particle);
  HaloRequests requests(grid.comm);
  const auto& peer = grid.neighbours;
  const auto remote = [&](Face f) {
    return peer[f] != MPI_PROC_NULL && peer[f] != grid.rank;
  };
  const bool xLo = remote(FACE_XL), xHi = remote(FACE_XR);
  const bool yLo = remote(FACE_YL), yHi = remote(FACE_YR);
  const bool zLo = remote(FACE_ZL), zHi = remote(FACE_ZR);
  const bool localX = peer[FACE_XL] == grid.rank && peer[FACE_XR] == grid.rank;
  const bool localY = peer[FACE_YL] == grid.rank && peer[FACE_YR] == grid.rank;
  const bool localZ = peer[FACE_ZL] == grid.rank && peer[FACE_ZR] == grid.rank;

  const auto& types = (geometry.cells ? centers_ : nodes_).handle;
  const int loSrc = geometry.lowSource();
  const int xHiSrc = geometry.highSource(nx);
  const int yHiSrc = geometry.highSource(ny);
  const int zHiSrc = geometry.highSource(nz);

  // Copy both periodic ghosts from the opposite interior planes. The same
  // rule applies to faces, edges and corners.
  const auto copyX = [&](int y, int z) {
    vector[0][y][z] = vector[xHiSrc][y][z];
    vector[nx - 1][y][z] = vector[loSrc][y][z];
  };
  const auto copyY = [&](int x, int z) {
    vector[x][0][z] = vector[x][yHiSrc][z];
    vector[x][ny - 1][z] = vector[x][loSrc][z];
  };
  const auto copyZ = [&](int x, int y) {
    vector[x][y][0] = vector[x][y][zHiSrc];
    vector[x][y][nz - 1] = vector[x][y][loSrc];
  };

  requests.post(peer, [&](auto transfer) {
    if (xLo)
      transfer(FACE_XL, types[FaceX], &vector[0][1][1], &vector[loSrc][1][1]);
    if (xHi)
      transfer(FACE_XR, types[FaceX], &vector[nx - 1][1][1],
               &vector[xHiSrc][1][1]);
    if (yLo)
      transfer(FACE_YL, types[FaceY], &vector[1][0][1], &vector[1][loSrc][1]);
    if (yHi)
      transfer(FACE_YR, types[FaceY], &vector[1][ny - 1][1],
               &vector[1][yHiSrc][1]);
    if (zLo)
      transfer(FACE_ZL, types[FaceZ], &vector[1][1][0], &vector[1][1][loSrc]);
    if (zHi)
      transfer(FACE_ZR, types[FaceZ], &vector[1][1][nz - 1],
               &vector[1][1][zHiSrc]);
  });

  if (localX)
    for (int y = 1; y < ny - 1; ++y)
      for (int z = 1; z < nz - 1; ++z)
        copyX(y, z);
  if (localY)
    for (int x = 1; x < nx - 1; ++x)
      for (int z = 1; z < nz - 1; ++z)
        copyY(x, z);
  if (localZ)
    for (int x = 1; x < nx - 1; ++x)
      for (int y = 1; y < ny - 1; ++y)
        copyZ(x, y);

  requests.wait("host halo faces");

  if (stencil == Stencil::Full) {
    // Each neighbour carries one or two parallel edges. A pair starts
    // at the low plane and the derived type spans both transverse planes.
    const int x = xLo ? 0 : nx - 1;
    const int y = yLo ? 0 : ny - 1;
    const int z = zLo ? 0 : nz - 1;
    const auto alongY = types[zLo && zHi ? PairY : EdgeY];
    const auto alongZ = types[xLo && xHi ? PairZ : EdgeZ];
    const auto alongX = types[yLo && yHi ? PairX : EdgeX];
    requests.post(peer, [&](auto transfer) {
      if (zLo || zHi) {
        if (xLo)
          transfer(FACE_XL, alongY, &vector[0][1][z], &vector[loSrc][1][z]);
        if (xHi)
          transfer(FACE_XR, alongY, &vector[nx - 1][1][z],
                   &vector[xHiSrc][1][z]);
      }
      if (xLo || xHi) {
        if (yLo)
          transfer(FACE_YL, alongZ, &vector[x][0][1], &vector[x][loSrc][1]);
        if (yHi)
          transfer(FACE_YR, alongZ, &vector[x][ny - 1][1],
                   &vector[x][yHiSrc][1]);
      }
      if (yLo || yHi) {
        if (zLo)
          transfer(FACE_ZL, alongX, &vector[1][y][0], &vector[1][y][loSrc]);
        if (zHi)
          transfer(FACE_ZR, alongX, &vector[1][y][nz - 1],
                   &vector[1][y][zHiSrc]);
      }
    });

    // A transverse plane may belong to a physical boundary. Only copy
    // planes populated by the preceding exchange.
    const auto forSides = [&](Face low, int n, auto visit) {
      if (peer[low] != MPI_PROC_NULL)
        visit(0);
      if (peer[low + 1] != MPI_PROC_NULL)
        visit(n - 1);
    };
    const auto copyEdges = [&](Face first, int m, Face second, int n,
                               auto copy) {
      forSides(second, n, [&](int j) {
        for (int i = 1; i < m - 1; ++i)
          copy(i, j);
      });
      forSides(first, m, [&](int i) {
        for (int j = 1; j < n - 1; ++j)
          copy(i, j);
      });
    };
    if (localX)
      copyEdges(FACE_YL, ny, FACE_ZL, nz, copyX);
    if (localY)
      copyEdges(FACE_XL, nx, FACE_ZL, nz, copyY);
    if (localZ)
      copyEdges(FACE_XL, nx, FACE_YL, ny, copyZ);
    requests.wait("host halo edges");

    // One X transfer covers all four corners of a plane.
    if ((yLo || yHi) && (zLo || zHi)) {
      const auto corners = types[Corners];
      requests.post(peer, [&](auto transfer) {
        if (xLo)
          transfer(FACE_XL, corners, &vector[0][0][0], &vector[loSrc][0][0]);
        if (xHi)
          transfer(FACE_XR, corners, &vector[nx - 1][0][0],
                   &vector[xHiSrc][0][0]);
      });
    }

    // One periodic axis suffices. Its source edges already include any
    // other periodic axes.
    const auto copyCorners = [&](Face first, int m, Face second, int n,
                                 auto copy) {
      forSides(first, m,
               [&](int i) { forSides(second, n, [&](int j) { copy(i, j); }); });
    };
    if (localX)
      copyCorners(FACE_YL, ny, FACE_ZL, nz, copyX);
    else if (localY)
      copyCorners(FACE_XL, nx, FACE_ZL, nz, copyY);
    else if (localZ)
      copyCorners(FACE_XL, nx, FACE_YL, ny, copyZ);

    requests.wait("host halo corners");
  }
}

namespace {
using halo::GridKind;
using halo::Stencil;

void exchangeWithBC(int nx, int ny, int nz, double*** field, int xr, int xl,
                    int yr, int yl, int zr, int zl,
                    const VirtualTopology3D* vct, EMfields3D* fields,
                    halo::Geometry geometry, Stencil stencil, GridKind kind) {
  fields->hostHalo().exchange(nx, ny, nz, field, *vct, geometry, stencil, kind);
  if (kind == GridKind::Particle)
    BCface_P(nx, ny, nz, field, xr, xl, yr, yl, zr, zl, vct);
  else
    BCface(nx, ny, nz, field, xr, xl, yr, yl, zr, zl, vct);
}
} // namespace

void communicateNodeBC(int nx, int ny, int nz, arr3_double field, int xr,
                       int xl, int yr, int yl, int zr, int zl,
                       const VirtualTopology3D* vct, EMfields3D* fields) {
  exchangeWithBC(nx, ny, nz, field.fetch_arr3(), xr, xl, yr, yl, zr, zl, vct,
                 fields, halo::Nodes, Stencil::Full, GridKind::Field);
}

void communicateNodeBC_P(int nx, int ny, int nz, arr3_double field, int xr,
                         int xl, int yr, int yl, int zr, int zl,
                         const VirtualTopology3D* vct, EMfields3D* fields) {
  exchangeWithBC(nx, ny, nz, field.fetch_arr3(), xr, xl, yr, yl, zr, zl, vct,
                 fields, halo::Nodes, Stencil::Full, GridKind::Particle);
}

void communicateNodeBoxStencilBC(int nx, int ny, int nz, arr3_double field,
                                 int xr, int xl, int yr, int yl, int zr, int zl,
                                 const VirtualTopology3D* vct,
                                 EMfields3D* fields) {
  exchangeWithBC(nx, ny, nz, field.fetch_arr3(), xr, xl, yr, yl, zr, zl, vct,
                 fields, halo::Nodes, Stencil::Faces, GridKind::Field);
}

void communicateNodeBoxStencilBC_P(int nx, int ny, int nz, arr3_double field,
                                   int xr, int xl, int yr, int yl, int zr,
                                   int zl, const VirtualTopology3D* vct,
                                   EMfields3D* fields) {
  exchangeWithBC(nx, ny, nz, field.fetch_arr3(), xr, xl, yr, yl, zr, zl, vct,
                 fields, halo::Nodes, Stencil::Faces, GridKind::Particle);
}

void communicateCenterBC(int nx, int ny, int nz, arr3_double field, int xr,
                         int xl, int yr, int yl, int zr, int zl,
                         const VirtualTopology3D* vct, EMfields3D* fields) {
  exchangeWithBC(nx, ny, nz, field.fetch_arr3(), xr, xl, yr, yl, zr, zl, vct,
                 fields, halo::Centers, Stencil::Full, GridKind::Field);
}

void communicateCenterBC_P(int nx, int ny, int nz, arr3_double field, int xr,
                           int xl, int yr, int yl, int zr, int zl,
                           const VirtualTopology3D* vct, EMfields3D* fields) {
  exchangeWithBC(nx, ny, nz, field.fetch_arr3(), xr, xl, yr, yl, zr, zl, vct,
                 fields, halo::Centers, Stencil::Full, GridKind::Particle);
}

void communicateCenterBoxStencilBC(int nx, int ny, int nz, arr3_double field,
                                   int xr, int xl, int yr, int yl, int zr,
                                   int zl, const VirtualTopology3D* vct,
                                   EMfields3D* fields) {
  exchangeWithBC(nx, ny, nz, field.fetch_arr3(), xr, xl, yr, yl, zr, zl, vct,
                 fields, halo::Centers, Stencil::Faces, GridKind::Field);
}

void communicateCenterBoxStencilBC_P(int nx, int ny, int nz, arr3_double field,
                                     int xr, int xl, int yr, int yl, int zr,
                                     int zl, const VirtualTopology3D* vct,
                                     EMfields3D* fields) {
  exchangeWithBC(nx, ny, nz, field.fetch_arr3(), xr, xl, yr, yl, zr, zl, vct,
                 fields, halo::Centers, Stencil::Faces, GridKind::Particle);
}

void communicateNode_P(int nx, int ny, int nz, double*** vector,
                       const VirtualTopology3D* vct, EMfields3D* fields) {
  fields->hostHalo().exchange(nx, ny, nz, vector, *vct, halo::Nodes,
                              Stencil::Full, GridKind::Particle);
}

/** add the values of ghost cells faces to the 3D physical vector */
void addFace(int nx, int ny, int nz, double*** vector,
             const VirtualTopology3D* vct) {
  const int nxr = nx - 2;
  const int nyr = ny - 2;
  const int nzr = nz - 2;

  // Xright
  if (vct->hasXrghtNeighbor_P()) {
    for (int j = 1; j <= nyr; j++)
      for (int k = 1; k <= nzr; k++)
        vector[nx - 2][j][k] += vector[nx - 1][j][k];
  }
  // XLEFT
  if (vct->hasXleftNeighbor_P()) {
    for (int j = 1; j <= nyr; j++)
      for (int k = 1; k <= nzr; k++)
        vector[1][j][k] += vector[0][j][k];
  }

  // Yright
  if (vct->hasYrghtNeighbor_P()) {
    for (int i = 1; i <= nxr; i++)
      for (int k = 1; k <= nzr; k++)
        vector[i][ny - 2][k] += vector[i][ny - 1][k];
  }
  // Yleft
  if (vct->hasYleftNeighbor_P()) {
    for (int i = 1; i <= nxr; i++)
      for (int k = 1; k <= nzr; k++)
        vector[i][1][k] += vector[i][0][k];
  }
  // Zright
  if (vct->hasZrghtNeighbor_P()) {
    for (int i = 1; i <= nxr; i++)
      for (int j = 1; j <= nyr; j++)
        vector[i][j][nz - 2] += vector[i][j][nz - 1];
  }
  // ZLEFT
  if (vct->hasZleftNeighbor_P()) {
    for (int i = 1; i <= nxr; i++)
      for (int j = 1; j <= nyr; j++)
        vector[i][j][1] += vector[i][j][0];
  }
}
/** insert the ghost cells Edge Z in the 3D physical vector */
void addEdgeZ(int nx, int ny, int nz, double*** vector,
              const VirtualTopology3D* vct) {
  if (vct->hasXrghtNeighbor_P() && vct->hasYrghtNeighbor_P()) {
    for (int i = 1; i < (nz - 1); i++)
      vector[nx - 2][ny - 2][i] += vector[nx - 1][ny - 1][i];
  }
  if (vct->hasXleftNeighbor_P() && vct->hasYleftNeighbor_P()) {
    for (int i = 1; i < (nz - 1); i++)
      vector[1][1][i] += vector[0][0][i];
  }
  if (vct->hasXrghtNeighbor_P() && vct->hasYleftNeighbor_P()) {
    for (int i = 1; i < (nz - 1); i++)
      vector[nx - 2][1][i] += vector[nx - 1][0][i];
  }
  if (vct->hasXleftNeighbor_P() && vct->hasYrghtNeighbor_P()) {
    for (int i = 1; i < (nz - 1); i++)
      vector[1][ny - 2][i] += vector[0][ny - 1][i];
  }
}
/** add the ghost cell values Edge Y to the 3D physical vector */
void addEdgeY(int nx, int ny, int nz, double*** vector,
              const VirtualTopology3D* vct) {
  if (vct->hasXrghtNeighbor_P() && vct->hasZrghtNeighbor_P()) {
    for (int i = 1; i < (ny - 1); i++)
      vector[nx - 2][i][nz - 2] += vector[nx - 1][i][nz - 1];
  }
  if (vct->hasXleftNeighbor_P() && vct->hasZleftNeighbor_P()) {
    for (int i = 1; i < (ny - 1); i++)
      vector[1][i][1] += vector[0][i][0];
  }
  if (vct->hasXleftNeighbor_P() && vct->hasZrghtNeighbor_P()) {
    for (int i = 1; i < (ny - 1); i++)
      vector[1][i][nz - 2] += vector[0][i][nz - 1];
  }
  if (vct->hasXrghtNeighbor_P() && vct->hasZleftNeighbor_P()) {
    for (int i = 1; i < (ny - 1); i++)
      vector[nx - 2][i][1] += vector[nx - 1][i][0];
  }
}
/** add the ghost values Edge X to the 3D physical vector */
void addEdgeX(int nx, int ny, int nz, double*** vector,
              const VirtualTopology3D* vct) {
  if (vct->hasYrghtNeighbor_P() && vct->hasZrghtNeighbor_P()) {
    for (int i = 1; i < (nx - 1); i++)
      vector[i][ny - 2][nz - 2] += vector[i][ny - 1][nz - 1];
  }
  if (vct->hasYleftNeighbor_P() && vct->hasZleftNeighbor_P()) {
    for (int i = 1; i < (nx - 1); i++)
      vector[i][1][1] += vector[i][0][0];
  }
  if (vct->hasYleftNeighbor_P() && vct->hasZrghtNeighbor_P()) {
    for (int i = 1; i < (nx - 1); i++)
      vector[i][1][nz - 2] += vector[i][0][nz - 1];
  }
  if (vct->hasYrghtNeighbor_P() && vct->hasZleftNeighbor_P()) {
    for (int i = 1; i < (nx - 1); i++)
      vector[i][ny - 2][1] += vector[i][ny - 1][0];
  }
}
/** add ghost cells values Corners in the 3D physical vector */
void addCorner(int nx, int ny, int nz, double*** vector,
               const VirtualTopology3D* vct) {
  if (vct->hasXrghtNeighbor_P() && vct->hasYrghtNeighbor_P() &&
      vct->hasZrghtNeighbor_P())
    vector[nx - 2][ny - 2][nz - 2] += vector[nx - 1][ny - 1][nz - 1];
  if (vct->hasXleftNeighbor_P() && vct->hasYrghtNeighbor_P() &&
      vct->hasZrghtNeighbor_P())
    vector[1][ny - 2][nz - 2] += vector[0][ny - 1][nz - 1];
  if (vct->hasXrghtNeighbor_P() && vct->hasYleftNeighbor_P() &&
      vct->hasZrghtNeighbor_P())
    vector[nx - 2][1][nz - 2] += vector[nx - 1][0][nz - 1];
  if (vct->hasXleftNeighbor_P() && vct->hasYleftNeighbor_P() &&
      vct->hasZrghtNeighbor_P())
    vector[1][1][nz - 2] += vector[0][0][nz - 1];
  if (vct->hasXrghtNeighbor_P() && vct->hasYrghtNeighbor_P() &&
      vct->hasZleftNeighbor_P())
    vector[nx - 2][ny - 2][1] += vector[nx - 1][ny - 1][0];
  if (vct->hasXleftNeighbor_P() && vct->hasYrghtNeighbor_P() &&
      vct->hasZleftNeighbor_P())
    vector[1][ny - 2][1] += vector[0][ny - 1][0];
  if (vct->hasXrghtNeighbor_P() && vct->hasYleftNeighbor_P() &&
      vct->hasZleftNeighbor_P())
    vector[nx - 2][1][1] += vector[nx - 1][0][0];
  if (vct->hasXleftNeighbor_P() && vct->hasYleftNeighbor_P() &&
      vct->hasZleftNeighbor_P())
    vector[1][1][1] += vector[0][0][0];
}
/** communicate and sum shared ghost cells */
void communicateInterp(int nx, int ny, int nz, double*** vector,
                       const VirtualTopology3D* vct, EMfields3D* EMf) {
  EMf->hostHalo().exchange(nx, ny, nz, vector, *vct, halo::SharedNodes,
                           Stencil::Full, GridKind::Particle);
  addFace(nx, ny, nz, vector, vct);
  addEdgeZ(nx, ny, nz, vector, vct);
  addEdgeY(nx, ny, nz, vector, vct);
  addEdgeX(nx, ny, nz, vector, vct);
  addCorner(nx, ny, nz, vector, vct);
}
