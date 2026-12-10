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

#include "VCtopology3D.h"
#include "Alloc.h"
#include "Collective.h"
#include "MPIdata.h"
#include "debug.h"
#include "mpi.h"
#include <algorithm>
#include <iostream>

using std::cout;
using std::endl;

/** DEFINE THE Topology HERE, setting XLEN,YLEN,ZLEN */
VCtopology3D::VCtopology3D(const Collective& col)
    : dims{col.getXLEN(), col.getYLEN(), col.getZLEN()},
      periods{col.getPERIODICX(), col.getPERIODICY(), col.getPERIODICZ()},
      periods_P{col.getPERIODICX_P(), col.getPERIODICY_P(),
                col.getPERIODICZ_P()} {
  std::fill_n(fieldNeighbours, kFaces, MPI_PROC_NULL);
  std::fill_n(particleNeighbours, kFaces, MPI_PROC_NULL);
}

/** Within CART_COMM, processes find about their new rank numbers, their
  cartesian coordinates, and their neighbors  */
void VCtopology3D::setup_vctopology(MPI_Comm old_comm) {
  if (topology_initialized)
    eprintf("The Cartesian topology has already been initialized.");
  topology_initialized = true;

  // Keep the rank and coordinate order identical in both communicators.
  MPI_Cart_create(old_comm, 3, dims, periods, 0, &CART_COMM);
  MPI_Cart_create(old_comm, 3, dims, periods_P, 0, &CART_COMM_P);
  if (CART_COMM == MPI_COMM_NULL || CART_COMM_P == MPI_COMM_NULL)
    eprintf("A process is outside the configured Cartesian topology.");
  MPI_Comm_rank(CART_COMM, &cartesian_rank);
  MPI_Comm_rank(CART_COMM_P, &particle_cartesian_rank);
  MPI_Cart_coords(CART_COMM, cartesian_rank, 3, coordinates);
  assert_eq(cartesian_rank, MPIdata::get_rank());
  for (int a = 0; a < 3; ++a) {
    MPI_Cart_shift(CART_COMM, a, 1, &fieldNeighbours[2 * a],
                   &fieldNeighbours[2 * a + 1]);
    MPI_Cart_shift(CART_COMM_P, a, 1, &particleNeighbours[2 * a],
                   &particleNeighbours[2 * a + 1]);
  }
}
/** destructor */
VCtopology3D::~VCtopology3D() {
  if (CART_COMM == MPI_COMM_NULL && CART_COMM_P == MPI_COMM_NULL)
    return;

  int finalized = 0;
  MPI_Finalized(&finalized);
  if (finalized)
    return;

  if (CART_COMM_P != MPI_COMM_NULL)
    MPI_Comm_free(&CART_COMM_P);
  if (CART_COMM != MPI_COMM_NULL)
    MPI_Comm_free(&CART_COMM);
}
/** print topology info */
void VCtopology3D::Print() {
  cout << endl;
  cout << "Virtual Cartesian Processors Topology" << endl;
  cout << "-------------------------------------" << endl;
  cout << "Processors grid: " << dims[0] << "x" << dims[1] << "x" << dims[2]
       << endl;
  cout << "Periodicity X: " << periods[0] << endl;
  cout << "Periodicity Y: " << periods[1] << endl;
  cout << "Periodicity Z: " << periods[2] << endl;
  cout << endl;
}
/** print cartesian rank of neighbors and coordinate of process */
void VCtopology3D::PrintMapping() {
  cout << endl;
  cout << "Mapping of process " << cartesian_rank << endl;
  cout << "----------------------" << endl;
  cout << "Coordinates: X = " << coordinates[0] << "; Y = " << coordinates[1]
       << "; Z = " << coordinates[2] << endl;
  cout << "Neighbors: xLeft = " << neighbour(FACE_XL)
       << "; xRight = " << neighbour(FACE_XR)
       << "; yLeft = " << neighbour(FACE_YL)
       << "; yRight = " << neighbour(FACE_YR)
       << "; zLeft = " << neighbour(FACE_ZL)
       << "; zRight = " << neighbour(FACE_ZR) << endl;
  cout << endl;
}
