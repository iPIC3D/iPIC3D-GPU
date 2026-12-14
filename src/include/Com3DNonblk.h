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
  Library for Nonblocking Halo Exchange
  -------------------
begin                : Feb 2015
copyright            : KTH
developers           : Stefano Markidis, Ivy Bo Peng

 ***************************************************************************/

#ifndef COM_3D_NONBLK_H
#define COM_3D_NONBLK_H

#include "arraysfwd.h"
#include "ipicfwd.h"

#include <array>
#include <mpi.h>

namespace halo {
// Host copies and GPU packing use the same source planes. Ordinary node
// exchange skips the shared plane, while moment sums exchange that plane.
struct Geometry {
  bool cells;
  int offset;

  std::array<int, 3> extents(const Grid& grid) const;
  constexpr bool offsetZero() const { return offset == 0; }
  constexpr int lowSource() const { return 1 + offset; }
  constexpr int highSource(int n) const { return n - 1 - lowSource(); }
};
inline constexpr Geometry Centers{true, 0};
inline constexpr Geometry Nodes{false, 1};
inline constexpr Geometry SharedNodes{false, 0};

enum class Stencil { Full, Faces };
enum class GridKind { Field, Particle };

// One set of committed types per mesh. Both node exchanges share a set.
class HostExchange {
public:
  explicit HostExchange(const Grid& grid);
  void exchange(int nx, int ny, int nz, double*** data,
                const VirtualTopology3D& topology, Geometry geometry,
                Stencil stencil, GridKind kind) const;

private:
  // Faces are named by their normal, edges by the axis along the edge.
  enum Type {
    FaceX,
    FaceY,
    FaceZ,
    EdgeX,
    EdgeY,
    EdgeZ,
    PairX,
    PairY,
    PairZ,
    Corners,
    TypeCount
  };
  struct Types {
    explicit Types(const std::array<int, 3>& extents);
    ~Types();
    Types(const Types&) = delete;
    Types& operator=(const Types&) = delete;

    MPI_Datatype handle[TypeCount];
  };
  Types centers_, nodes_;
};
} // namespace halo

// BoxStencil exchanges faces only. The _P variants use particle neighbours
// for both the exchange and the boundary rules. Codes are high side first.
using HaloBoundaryExchange = void(int nx, int ny, int nz, arr3_double field,
                                  int xr, int xl, int yr, int yl, int zr,
                                  int zl, const VirtualTopology3D* vct,
                                  EMfields3D* fields);
HaloBoundaryExchange communicateNodeBC;
HaloBoundaryExchange communicateNodeBC_P;
HaloBoundaryExchange communicateNodeBoxStencilBC;
HaloBoundaryExchange communicateNodeBoxStencilBC_P;
HaloBoundaryExchange communicateCenterBC;
HaloBoundaryExchange communicateCenterBC_P;
HaloBoundaryExchange communicateCenterBoxStencilBC;
HaloBoundaryExchange communicateCenterBoxStencilBC_P;

// Particle halos without physical boundary rules. Interpolation also sums
// contributions to shared nodes in face, edge and corner order.
void communicateNode_P(int nx, int ny, int nz, double*** vector,
                       const VirtualTopology3D* vct, EMfields3D* EMf);
void communicateInterp(int nx, int ny, int nz, double*** vector,
                       const VirtualTopology3D* vct, EMfields3D* EMf);
void addCorner(int nx, int ny, int nz, double*** vector,
               const VirtualTopology3D* vct);
void addEdgeX(int nx, int ny, int nz, double*** vector,
              const VirtualTopology3D* vct);
void addEdgeY(int nx, int ny, int nz, double*** vector,
              const VirtualTopology3D* vct);
void addEdgeZ(int nx, int ny, int nz, double*** vector,
              const VirtualTopology3D* vct);
void addFace(int nx, int ny, int nz, double*** vector,
             const VirtualTopology3D* vct);

#endif // COM_3D_NONBLK_H
