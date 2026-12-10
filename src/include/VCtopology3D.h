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
  VCtopology3D.h  -  a 3D Virtual cartesian topology
  A virtual topology is a mechanism for naming the processes
  in a communicator in a way that fits the communication
  pattern better. Since our processes will communicate mainly
  with the nearest neighbours after the fashion of a two-dimensional
  grid, we create a virtual topology to reflect this fact
  -------------------
begin                : May 2008
copyright            : (C) 2008 KUL Luveun
developers           : Stefano Markidis, Giovanni Lapenta
 ***************************************************************************/

#ifndef VC_TOPOLOGY_3D_H
#define VC_TOPOLOGY_3D_H

#include "BoundaryFaces.h"
#include "mpi.h"

/**
 *
 * Virtual cartesian topology
 * A virtual topology is a mechanism for naming the processes
 * in a communicator in a way that fits the communication
 * pattern better. Since our processes will communicate mainly
 * with the nearest neighbours after the fashion of a two-dimensional
 * grid, we create a virtual topology to reflect this fact
 * @version 2.0
 */

class Collective;

class VCtopology3D //: public VirtualTopology3D
{
public:
  /** constructor: Define topology parameters: dimension, domain
   * decomposition,... */
  VCtopology3D(const Collective& col);
  VCtopology3D(const VCtopology3D&) = delete;
  VCtopology3D& operator=(const VCtopology3D&) = delete;
  /** destructor */
  ~VCtopology3D();
  /** Create the fixed communicators and cache their ranks/neighbors once. */
  void setup_vctopology(MPI_Comm comm_old);
  /** Print topology info */
  void Print();
  /** Print the mapping of topology */
  void PrintMapping();

  int getXLEN() const { return dims[0]; }
  int getYLEN() const { return dims[1]; }
  int getZLEN() const { return dims[2]; }
  int getNprocs() const { return dims[0] * dims[1] * dims[2]; }

  bool getPERIODICX() const { return periods[0]; }
  bool getPERIODICY() const { return periods[1]; }
  bool getPERIODICZ() const { return periods[2]; }

  bool getPERIODICX_P() const { return periods_P[0]; }
  bool getPERIODICY_P() const { return periods_P[1]; }
  bool getPERIODICZ_P() const { return periods_P[2]; }

  int getCartesian_rank() const { return cartesian_rank; }
  int getParticleCartesian_rank() const { return particle_cartesian_rank; }
  int neighbour(int f) const { return fieldNeighbours[f]; }
  int neighbourP(int f) const { return particleNeighbours[f]; }
  bool particlePeriodic(int axis) const { return periods_P[axis]; }
  bool wrapsParticles(int f) const {
    const int a = faceAxis(f);
    return particlePeriodic(a) &&
           coordinates[a] == (faceHigh(f) ? dims[a] - 1 : 0);
  }

  int getXleft_neighbor() const { return neighbour(FACE_XL); }
  int getXright_neighbor() const { return neighbour(FACE_XR); }
  int getYleft_neighbor() const { return neighbour(FACE_YL); }
  int getYright_neighbor() const { return neighbour(FACE_YR); }
  int getZleft_neighbor() const { return neighbour(FACE_ZL); }
  int getZright_neighbor() const { return neighbour(FACE_ZR); }

  int getXleft_neighbor_P() const { return neighbourP(FACE_XL); }
  int getXright_neighbor_P() const { return neighbourP(FACE_XR); }
  int getYleft_neighbor_P() const { return neighbourP(FACE_YL); }
  int getYright_neighbor_P() const { return neighbourP(FACE_YR); }
  int getZleft_neighbor_P() const { return neighbourP(FACE_ZL); }
  int getZright_neighbor_P() const { return neighbourP(FACE_ZR); }
  bool hasXleftNeighbor_P() const {
    return neighbourP(FACE_XL) != MPI_PROC_NULL;
  }
  bool hasXrghtNeighbor_P() const {
    return neighbourP(FACE_XR) != MPI_PROC_NULL;
  }
  bool hasYleftNeighbor_P() const {
    return neighbourP(FACE_YL) != MPI_PROC_NULL;
  }
  bool hasYrghtNeighbor_P() const {
    return neighbourP(FACE_YR) != MPI_PROC_NULL;
  }
  bool hasZleftNeighbor_P() const {
    return neighbourP(FACE_ZL) != MPI_PROC_NULL;
  }
  bool hasZrghtNeighbor_P() const {
    return neighbourP(FACE_ZR) != MPI_PROC_NULL;
  }

  bool isXupper() const { return coordinates[0] == dims[0] - 1; }
  bool isYupper() const { return coordinates[1] == dims[1] - 1; }
  bool isZupper() const { return coordinates[2] == dims[2] - 1; }

  int getCoordinates(int dir) const { return (coordinates[dir]); }
  const int* getCoordinates() const { return (coordinates); }
  const int* getDims() const { return dims; }
  int getPeriods(int dir) const { return (periods[dir]); }
  MPI_Comm getFieldComm() const { return (CART_COMM); }
  MPI_Comm getParticleComm() const { return (CART_COMM_P); }

private:
  /** New communicator with virtual cartesian topology */
  MPI_Comm CART_COMM = MPI_COMM_NULL;
  /** New communicator with virtual cartesian topology for Particles*/
  MPI_Comm CART_COMM_P = MPI_COMM_NULL;
  /** setup_vctopology is a one-shot operation for a simulation topology. */
  bool topology_initialized = false;
  /** arrays for Create_Cart_create  */
  int dims[3]; // i.e. divisions
  /** periodicity */
  int periods[3];
  int periods_P[3];
  /** coordinates on processors grid */
  int coordinates[3] = {};
  /** cartesian rank */
  int cartesian_rank = MPI_PROC_NULL;
  /** Cartesian rank in the particle communicator. */
  int particle_cartesian_rank = MPI_PROC_NULL;
  int fieldNeighbours[kFaces];
  int particleNeighbours[kFaces];
};

typedef VCtopology3D VirtualTopology3D;

#endif // VC_TOPOLOGY_3D_H
