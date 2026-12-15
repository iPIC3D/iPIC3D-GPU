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

// =========================================================================
//  EMfields3DGPU.cpp  –  field solver of EMfields3D, on the GPU: device
//  arrays, host <-> device sync, Maxwell operators and solvers, the div(E)
//  and div(B) cleanings, moment post-processing and the field boundary
//  conditions.
// =========================================================================

#include "Collective.h"
#include "Com3DNonblk.h"
#include "EMfields3D.h"
#include "Grid3DCU.h"
#include "OutputTagConfig.h" // FieldOutputArrays
#include "Parameters.h"
#include "Profiler.h"
#include "SolverConfig.h"
#include "VCtopology3D.h"
#include "errors.h"
#include "ipicmath.h"
#include <mpi.h>

#include "GPUBlas.cuh"
#include "GPUChebyshev.cuh"
#include "GPUMaxwellLocal.cuh"
#include "GPUPhysicsKernels.cuh"
#include "GPUSolverMPITypes.h"
#include "GPUStencils.cuh"
#include "cudaTypeDef.cuh"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

using iPic3D::FourPI;

// =========================================================================
//  The reduction of the Krylov solvers
// =========================================================================

/** Wait for the stream, whose copies fill local on the host, then sum the
 *  count values over the ranks of comm into global. */
static void krylovSum(const cudaSolverType* local, cudaSolverType* global,
                      int count, cudaStream_t stream, MPI_Comm comm) {
  profiling::Range range(profiling::Region::KrylovReduce);
  cudaErrChk(cudaStreamSynchronize(stream));
  MPI_Allreduce(local, global, count, mpiTypeOf<cudaSolverType>(), MPI_SUM,
                comm);
}

double EMfields3D::krylovNorm(const cudaSolverType* v, int n, MPI_Comm comm) {
  gpuNorm2_async(v, n, d_blasScratch, h_gmresReduceLocal, solverStream_);
  double sum;
  krylovSum(h_gmresReduceLocal, &sum, 1, solverStream_, comm);
  return sqrt(sum);
}

// Dot products of w with V[0..k], followed by ||w||², in one reduction.
void EMfields3D::krylovDotNorm(const cudaSolverType* w, const cudaSolverType* V,
                               int n, int k, double* global, MPI_Comm comm) {
  gpuBatchedDotNorm(w, V, n, k, n, d_blasScratch, solverStream_);
  cudaErrChk(cudaMemcpyAsync(h_gmresReduceLocal, d_blasScratch,
                             (k + 2) * sizeof(*global), cudaMemcpyDeviceToHost,
                             solverStream_));
  krylovSum(h_gmresReduceLocal, global, k + 2, solverStream_, comm);
}

double EMfields3D::trueResidual(cudaSolverType* r, const cudaSolverType* b,
                                cudaSolverType* x, cudaSolverType* tmp, int n,
                                MPI_Comm comm, GpuImageFn image) {
  (this->*image)(tmp, x);
  gpuSubRes(r, b, tmp, n, solverStream_);
  return krylovNorm(r, n, comm);
}

// =========================================================================
//  GPU Solver: allocation / deallocation / synchronisation
// =========================================================================

// Group the actual members by dimensions and lifetime. The first flag
// marks shapes also allocated on the host by the field constructor.
template <class Visit>
void EMfields3D::fieldArrays(const iPic3D::LocalGrid& g, int species,
                             const iPic3D::SolverConfig& solver, Visit visit) {
  using F = EMfields3D;
  static constexpr std::array nodes{
      &F::d_Ex,     &F::d_Ey,     &F::d_Ez,     &F::d_Bxn,
      &F::d_Byn,    &F::d_Bzn,    &F::d_rhon,   &F::d_Jx,
      &F::d_Jy,     &F::d_Jz,     &F::d_tempXN, &F::d_tempYN,
      &F::d_tempZN, &F::d_Bx_ext, &F::d_By_ext, &F::d_Bz_ext};
  static constexpr std::array centers{&F::d_PHI, &F::d_Bxc, &F::d_Byc,
                                      &F::d_Bzc};
  static constexpr std::array nodeWork{
      &F::d_Exth,   &F::d_Eyth,   &F::d_Ezth,  &F::d_Jxh,   &F::d_Jyh,
      &F::d_Jzh,    &F::d_tempX,  &F::d_tempY, &F::d_tempZ, &F::d_temp2X,
      &F::d_temp2Y, &F::d_temp2Z, &F::d_Dx,    &F::d_Dy,    &F::d_Dz,
      &F::d_vectX,  &F::d_vectY,  &F::d_vectZ};
  static constexpr std::array centerWork{
      &F::d_rhoc,     &F::d_rhoh,      &F::d_tempXC,      &F::d_tempYC,
      &F::d_tempZC,   &F::d_tempC,     &F::d_divD,        &F::d_divC,
      &F::d_divBwork, &F::d_divE_work, &F::d_poissonTemp, &F::d_poissonIm};
  visit(true, nodes, g.nxn, g.nyn, g.nzn);
  visit(true, centers, g.nxc, g.nyc, g.nzc);
  for (const auto& field : momentFields_)
    visit(true, std::array{field.device}, species, g.nxn, g.nyn, g.nzn);
  visit(false, nodeWork, g.nxn, g.nyn, g.nzn);
  visit(false, centerWork, g.nxc, g.nyc, g.nzc);
  if (solver.smoothing.enabled())
    visit(false,
          std::array{&F::d_ExthSmooth, &F::d_EythSmooth, &F::d_EzthSmooth},
          g.nxn, g.nyn, g.nzn);
  if (solver.divB.enabled)
    visit(false, std::array{&F::d_PSI}, g.nxn, g.nyn, g.nzn);
}

EMfields3D::Storage EMfields3D::storage(const iPic3D::LocalGrid& g,
                                        const bool* flat, int species,
                                        const iPic3D::SolverConfig& solver) {
  const size_t maxwell = g.maxwellRows();
  const size_t divE = solver.divE.enabled ? g.interiorCells() : 0;
  const size_t divB = solver.divB.enabled ? g.divBRows(flat) : 0;
  const auto workspace = solver.workspace(maxwell, divE, divB, species);
  const size_t lines = solver.cleaningEnabled() ? g.cleanLinesSlots() : 0;
  // q/m, cleaning lines and the reduction slots have host and device copies.
  size_t host = species + lines + workspace.reductionSlots;
  size_t device = host;
  fieldArrays(g, species, solver,
              [&](bool mirrored, const auto& group, auto... dims) {
                const size_t words = (group.size() * ... * dims);
                device += words;
                if (mirrored)
                  host += words;
              });
  host += workspace.arnoldiSlots();
  device += 2 * (maxwell + divE + divB) + workspace.v + workspace.w;
  size_t lazy = workspace.z;
  if (solver.method == iPic3D::MaxwellSolver::Chebyshev)
    lazy += std::tuple_size_v<decltype(cheb_)> * maxwell;
  if (solver.method == iPic3D::MaxwellSolver::FGMRESBlockJacobi)
    lazy += kJacobiEntries * g.nodes();
  const size_t coeffBytes =
      mudotBatchCount(species) * sizeof(MUdotSets::value_type);
  return {host * sizeof(double) + coeffBytes, device * sizeof(cudaSolverType),
          lazy * sizeof(cudaSolverType)};
}

template <size_t N>
static auto reserveVectors(std::array<DeviceArray<cudaSolverType>, N>& vectors,
                           int n) {
  std::array<cudaSolverType*, N> ptrs;
  for (size_t i = 0; i < N; ++i) {
    vectors[i].reserveDiscard(n);
    ptrs[i] = vectors[i].devPtr();
  }
  return ptrs;
}

static std::array<cudaSolverType, 3> inverseSpacing(const Grid& grid) {
  return {grid.get_invdx(), grid.get_invdy(), grid.get_invdz()};
}

void EMfields3D::gpuSolverAllocate() {
  if (gpuSolverAllocated_)
    return;

  const VirtualTopology3D* vct = &get_vct();
  const Collective* col = &get_col();
  const auto& sizes = _grid.sizes();

  // Raw CUDA workspaces below coexist with RAII field wrappers.  Mark the
  // aggregate live up front so an allocation exception rolls all completed
  // pieces back through the normal teardown path.
  gpuSolverAllocated_ = true;
  struct AllocationRollback {
    EMfields3D* fields;
    ~AllocationRollback() {
      if (fields)
        fields->gpuSolverFree();
    }
  } rollback{this};

  fieldArrays(sizes, ns, solver_, [&](bool, const auto& group, auto... dims) {
    for (auto field : group) {
      auto& array = this->*field;
      array = std::decay_t<decltype(array)>(dims...);
    }
  });

  // ---- Krylov vectors ----
  const int nMaxwellKrylov = sizes.maxwellRows();
  const int nDivE = sizes.interiorCells();
  const int nDivB = sizes.divBRows(bc_.spec().flat);
  d_xkrylovMaxwell = GPUKrylovVector(nMaxwellKrylov);
  d_bkrylovMaxwell = GPUKrylovVector(nMaxwellKrylov);

  // Fixed for the lifetime of these field arrays, including local images.
  mudotSets_ = makeMUdotSets(qom, ns, dt, c, FourPI, delt);
  cudaErrChk(cudaMalloc(&d_qom, ns * sizeof(cudaSolverType)));
  cudaErrChk(cudaMemcpy(d_qom, qom, ns * sizeof(cudaSolverType),
                        cudaMemcpyHostToDevice));

  // Both masks are persistent lists of flat device indices.
  if (get_col().hasPlanet())
    d_planetNodes_ = DeviceArray<int>::fromHost(planetNodes());

  // The longest basis in elements can differ from the largest restart
  // length: Maxwell has three components and each cleaning has one.
  krylov_ = solver_.workspace(nMaxwellKrylov, nDivE, nDivB, ns);
  constexpr size_t word = sizeof(cudaSolverType);
  cudaErrChk(cudaMalloc(&d_blasScratch, krylov_.reductionSlots * word));
  cudaErrChk(cudaHostAlloc(&h_gmresReduceLocal, krylov_.reductionSlots * word,
                           cudaHostAllocDefault));
  if (krylov_.maxLength > 0) {
    arnoldi_.resize(krylov_.arnoldiSlots());
    // V and w are persistent. Z is allocated on first preconditioner use.
    cudaErrChk(cudaMalloc(&d_gmresV, krylov_.v * word));
    cudaErrChk(cudaMalloc(&d_gmresW, krylov_.w * word));
  }

  // ---- Dedicated non-blocking solver stream, above the particle and
  // analysis streams ----
  solverStream_ = createPriorityStream(StreamPriority::FieldSolver);

  // ---- Persistent batched halo-exchange buffers ----
  gpuAllocateHaloBuffers();

  // ---- The boundary plan: rules, rows and layer lists, once ----
  bc_.buildPlan();

  // ---- Launch sets of the Maxwell image and the cleaning solves ----
  {
    const FieldBoundarySpec& bs = bc_.spec();
    const int* nCell = bs.cells;
    const bool* flat = bs.flat;
    int cellStart[3], cellEnd[3];
    bs.operatorCells(cellStart, cellEnd);
    imageBoxes_ =
        maxwellImageBoxes(nCell, cellStart, cellEnd, flat, solver_.haloOverlap);

    // Diagnostics need the packed cell rows even when Poisson correction is
    // disabled. Only an enabled solve needs vectors and a correction mask.
    const Grid* grid = &get_grid();
    const auto invd = inverseSpacing(*grid);
    const double invh2[3] = {invd[0] * invd[0], invd[1] * invd[1],
                             invd[2] * invd[2]};
    const bool noFaces[6] = {};
    const int cellRows[3] = {nxc - 2, nyc - 2, nzc - 2};
    divE_.op = lap27Op(cellRows, invh2, flat, noFaces, noFaces, false);

    // The cleaning solves (GPUCleaning.cuh), when on.  Null spaces: the
    // constants for div(E) with every axis periodic and for div(B) when every
    // face is periodic or a perfect conductor; the checkerboards of two axes
    // each periodic with an even cell count or, for div(E), between two
    // perfect conductors (the odd ghosts of phi).
    if (solver_.cleaningEnabled()) {
      const bool* periodic = bs.periodic;
      const int N[3] = {col->getNxc(), col->getNyc(), col->getNzc()};
      const int offset[3] = {grid->getCellOffsetX(), grid->getCellOffsetY(),
                             grid->getCellOffsetZ()};
      if (solver_.divE.enabled) {
        const bool notShared[3] = {};
        CleaningSolve& s = divE_;
        s.rows = lap27Rows(nCell, flat, solver_.haloOverlap);
        s.null = cleaningNullSpace(s.op, false, N, offset, periodic, notShared,
                                   bs.conductorAxis,
                                   periodic[0] && periodic[1] && periodic[2]);
        s.cheb = cleaningChebBounds(s.op, "div(E)");
        s.buf = &d_PHI;
        s.ghosts = GhostSet::Phi;
        s.name = "div(E)";
        s.label = "FGMRES+div(E)";
        s.x = GPUKrylovVector(nDivE);
        s.b = GPUKrylovVector(nDivE);
        d_correctionMaskRows_ =
            DeviceArray<int>::fromHost(correctionMaskRows());
      }
      if (solver_.divB.enabled) {
        const auto nB = sizes.divBExtents(flat);
        const int nodeRows[3] = {nB[0] - 2, nB[1] - 2, nB[2] - 2};
        bool faceRow[kFaces], conductor[kFaces], meanNull = true,
                                                 sharedRight[3];
        const bool none[3] = {};
        for (int f = 0; f < kFaces; f++) {
          faceRow[f] = bs.face[f].physical();
          conductor[f] = bs.face[f].conductor();
        }
        for (int a = 0; a < 3; a++) {
          meanNull = meanNull && (periodic[a] || bs.conductorAxis[a]);
          // the last node row is the right neighbour's (a twin axis: one row)
          sharedRight[a] = !bs.face[2 * a + 1].physical() && !flat[a];
        }
        CleaningSolve& s = divB_;
        s.op = lap27Op(nodeRows, invh2, flat, faceRow, conductor, true);
        s.rows = lap27Rows(nB.data(), flat, solver_.haloOverlap);
        s.null = cleaningNullSpace(s.op, true, N, offset, periodic, sharedRight,
                                   none, meanNull);
        s.cheb = cleaningChebBounds(s.op, "div(B)");
        s.buf = &d_PSI;
        s.ghosts = GhostSet::Psi;
        s.name = "div(B)";
        s.label = "FGMRES+div(B)";
        s.x = GPUKrylovVector(nDivB);
        s.b = GPUKrylovVector(nDivB);
      }
      h_cleanLines_.resize(sizes.cleanLinesSlots());
      d_cleanLines_.reserveDiscard(h_cleanLines_.size());
      cleanGlobal_.resize(
          std::max(divE_.null.globalSize, divB_.null.globalSize));
    }
  }

  // The arrays are zeroed at allocation on the default stream, which the
  // non-blocking solver stream does not wait for: finish before first use.
  cudaErrChk(cudaDeviceSynchronize());

  rollback.fields = nullptr;
}

void EMfields3D::gpuSolverFree() {
  // Standalone exchanges may own buffers without a full solver allocation.
  if (gpuSolverAllocated_ && solverStream_)
    cudaErrChk(cudaStreamSynchronize(solverStream_));
  gpuFreeHaloBuffers();
  if (!gpuSolverAllocated_)
    return;

  fieldArrays(_grid.sizes(), ns, solver_,
              [&](bool, const auto& group, auto...) {
                for (auto field : group)
                  (this->*field).free();
              });
  bc_.releaseDevice();

  // Krylov
  d_xkrylovMaxwell.free();
  d_bkrylovMaxwell.free();
  divE_.x.free();
  divE_.b.free();
  divB_.x.free();
  divB_.b.free();

  MUdotSets().swap(mudotSets_);
  if (d_qom) {
    cudaFree(d_qom);
    d_qom = nullptr;
  }
  d_planetNodes_.free();
  d_correctionMaskRows_.free();
  if (d_blasScratch) {
    cudaFree(d_blasScratch);
    d_blasScratch = nullptr;
  }
  if (d_gmresV) {
    cudaFree(d_gmresV);
    d_gmresV = nullptr;
  }
  if (d_gmresW) {
    cudaFree(d_gmresW);
    d_gmresW = nullptr;
  }
  krylov_ = {};

  d_cleanLines_.free();
  PinnedVector<cudaSolverType>().swap(h_cleanLines_);
  std::vector<cudaSolverType>().swap(cleanGlobal_);

  for (auto& vector : cheb_)
    vector.free();

  // Free FGMRES workspace
  if (d_fgmresZ) {
    cudaFree(d_fgmresZ);
    d_fgmresZ = nullptr;
  }

  blockJacobiInverse_.free();

  if (h_gmresReduceLocal) {
    cudaFreeHost(h_gmresReduceLocal);
    h_gmresReduceLocal = nullptr;
  }
  std::vector<double>().swap(arnoldi_);

  // Destroy solver stream
  if (solverStream_) {
    cudaErrChk(cudaStreamDestroy(solverStream_));
    solverStream_ = 0;
  }

  gpuSolverAllocated_ = false;
}

void EMfields3D::gpuSolverSyncH2D(cudaStream_t stream) {
  // Electric field
  d_Ex.copyFromHostAsync(Ex.fetch_arr(), stream);
  d_Ey.copyFromHostAsync(Ey.fetch_arr(), stream);
  d_Ez.copyFromHostAsync(Ez.fetch_arr(), stream);

  // Magnetic field
  d_Bxc.copyFromHostAsync(Bxc.fetch_arr(), stream);
  d_Byc.copyFromHostAsync(Byc.fetch_arr(), stream);
  d_Bzc.copyFromHostAsync(Bzc.fetch_arr(), stream);
  d_Bxn.copyFromHostAsync(Bxn.fetch_arr(), stream);
  d_Byn.copyFromHostAsync(Byn.fetch_arr(), stream);
  d_Bzn.copyFromHostAsync(Bzn.fetch_arr(), stream);

  // Charge / current densities
  d_rhon.copyFromHostAsync(rhon.fetch_arr(), stream);
  d_Jx.copyFromHostAsync(Jx.fetch_arr(), stream);
  d_Jy.copyFromHostAsync(Jy.fetch_arr(), stream);
  d_Jz.copyFromHostAsync(Jz.fetch_arr(), stream);

  for (auto [host, device] : momentFields_)
    (this->*device).copyFromHostAsync((this->*host).fetch_arr(), stream);

  // Potential
  d_PHI.copyFromHostAsync(PHI.fetch_arr(), stream);

  // External B
  d_Bx_ext.copyFromHostAsync(Bx_ext.fetch_arr(), stream);
  d_By_ext.copyFromHostAsync(By_ext.fetch_arr(), stream);
  d_Bz_ext.copyFromHostAsync(Bz_ext.fetch_arr(), stream);

  cudaErrChk(cudaStreamSynchronize(stream));

  // The boundary of the initial fields, whatever the initialisation of the
  // case left there: the values of the identity rows in E^n too, E_t = 0 on
  // a conductor and E0 on an inflow face (for th < 1 E(n+1) is formed from
  // it), and the ghost nodes of E and B (the image in a conductor), which
  // the mover reads before the first field update.
  // Then the wall value W of the normal B from this node B (the case's
  // initial field, or the restart file): after the node images, so that at
  // an edge the face nodes of the next face's ghost row are its even image
  // and W there continues W of the face evenly.  Last the ghost cells of
  // the cell B, the codes and the conductor wall (gpuMaxwellSource reads
  // them as they are, and gpuCalculateB keeps them current from then on).
  cudaSolverType* const E[3] = {d_Ex.devPtr(), d_Ey.devPtr(), d_Ez.devPtr()};
  cudaSolverType* const Bn[3] = {d_Bxn.devPtr(), d_Byn.devPtr(),
                                 d_Bzn.devPtr()};
  cudaSolverType* const Bc[3] = {d_Bxc.devPtr(), d_Byc.devPtr(),
                                 d_Bzc.devPtr()};
  bc_.rowValues(E, solverStream_);
  exchangeAndFill(GhostSet::ENode, E, 3);
  exchangeAndFill(GhostSet::BNode, Bn, 3);
  bc_.initWall(Bn, solverStream_);
  exchangeAndFill(GhostSet::BCellStart, Bc, 3);
  cudaErrChk(cudaStreamSynchronize(solverStream_));
}

void EMfields3D::gpuSolverSyncD2H(const FieldOutputArrays& arrays,
                                  cudaStream_t stream) {
  profiling::Range range(profiling::Region::FieldCopyD2H);
  // the groups that the host consumers of the cycle read (output,
  // diagnostics, checkpoints, Catalyst); the other host arrays keep older
  // values, read by none of them
  if (arrays.E) {
    d_Ex.copyToHostAsync(Ex.fetch_arr(), stream);
    d_Ey.copyToHostAsync(Ey.fetch_arr(), stream);
    d_Ez.copyToHostAsync(Ez.fetch_arr(), stream);
  }
  if (arrays.cellB) {
    d_Bxc.copyToHostAsync(Bxc.fetch_arr(), stream);
    d_Byc.copyToHostAsync(Byc.fetch_arr(), stream);
    d_Bzc.copyToHostAsync(Bzc.fetch_arr(), stream);
  }
  if (arrays.nodeB) {
    d_Bxn.copyToHostAsync(Bxn.fetch_arr(), stream);
    d_Byn.copyToHostAsync(Byn.fetch_arr(), stream);
    d_Bzn.copyToHostAsync(Bzn.fetch_arr(), stream);
  }
  if (arrays.rho)
    d_rhon.copyToHostAsync(rhon.fetch_arr(), stream);
  if (arrays.J) {
    d_Jx.copyToHostAsync(Jx.fetch_arr(), stream);
    d_Jy.copyToHostAsync(Jy.fetch_arr(), stream);
    d_Jz.copyToHostAsync(Jz.fetch_arr(), stream);
  }

  for (int c = 0; c < Moments::Count; ++c) {
    const bool copy = c == Moments::Rho        ? arrays.speciesRho
                      : c < Moments::BulkCount ? arrays.speciesJ
                                               : arrays.pressure;
    if (copy) {
      const auto [host, device] = momentFields_[c];
      (this->*device).copyToHostAsync((this->*host).fetch_arr(), stream);
    }
  }
  if (arrays.phi)
    d_PHI.copyToHostAsync(PHI.fetch_arr(), stream);

  cudaErrChk(cudaStreamSynchronize(stream));
}

// =========================================================================
//  GPU Solver: physics method implementations
// =========================================================================

void EMfields3D::gpuMUdot(GPUFieldArray3& MUdotX, GPUFieldArray3& MUdotY,
                          GPUFieldArray3& MUdotZ, GPUFieldArray3& vX,
                          GPUFieldArray3& vY, GPUFieldArray3& vZ) {
  gpuMUdot(MUdotX, MUdotY, MUdotZ, vX, vY, vZ, imageBoxes_.mudot);
}

template <typename Points>
void EMfields3D::gpuMUdot(GPUFieldArray3& MUdotX, GPUFieldArray3& MUdotY,
                          GPUFieldArray3& MUdotZ, GPUFieldArray3& vX,
                          GPUFieldArray3& vY, GPUFieldArray3& vZ,
                          const Points& points) {
  ::gpuMUdot(MUdotX.devPtr(), MUdotY.devPtr(), MUdotZ.devPtr(), vX.devPtr(),
             vY.devPtr(), vZ.devPtr(), d_Bxn.devPtr(), d_Byn.devPtr(),
             d_Bzn.devPtr(), d_Bx_ext.devPtr(), d_By_ext.devPtr(),
             d_Bz_ext.devPtr(), d_rhons.devPtr(), mudotSets_, nxn, nyn, nzn,
             points, solverStream_);
}

template void EMfields3D::gpuMUdot<PointBox>(GPUFieldArray3&, GPUFieldArray3&,
                                             GPUFieldArray3&, GPUFieldArray3&,
                                             GPUFieldArray3&, GPUFieldArray3&,
                                             const PointBox&);
template void EMfields3D::gpuMUdot<PointList>(GPUFieldArray3&, GPUFieldArray3&,
                                              GPUFieldArray3&, GPUFieldArray3&,
                                              GPUFieldArray3&, GPUFieldArray3&,
                                              const PointList&);

void EMfields3D::gpuPIdot(GPUFieldArray3& PIX, GPUFieldArray3& PIY,
                          GPUFieldArray3& PIZ, GPUFieldArray3& vX,
                          GPUFieldArray3& vY, GPUFieldArray3& vZ, int is) {
  const double beta =
      mudotSets_[is / kMUdotMaxSpecies].beta[is % kMUdotMaxSpecies];
  gpuPIdotSpecies(PIX.devPtr(), PIY.devPtr(), PIZ.devPtr(), vX.devPtr(),
                  vY.devPtr(), vZ.devPtr(), d_Bxn.devPtr(), d_Byn.devPtr(),
                  d_Bzn.devPtr(), d_Bx_ext.devPtr(), d_By_ext.devPtr(),
                  d_Bz_ext.devPtr(), beta, nxn, nyn, nzn, solverStream_);
}

// =========================================================================
//  Smoothing passes for rhoc, Jhat and E
// =========================================================================

template <EMfields3D::HaloMode M, GhostSet G, int N>
void EMfields3D::gpuSmoothPasses(GPUFieldArray3* const (&src)[N],
                                 GPUFieldArray3* const (&dst)[N],
                                 GPUFieldArray3* const (&scratch)[N]) {
  const auto& smoothing = solver_.smoothing;
  const double alpha = smoothing.alpha;
  const double beta3D = (1.0 - alpha) / 6.0;
  const int* e = bc_.extents(G);
  const int nx = e[0], ny = e[1], nz = e[2];
  // In place, always start in scratch. For a separate destination choose
  // the first output so the last pass lands in dst.
  auto* in = src;
  const bool inPlace = src[0] == dst[0];
  auto* out = inPlace || smoothing.passes % 2 == 0 ? scratch : dst;
  for (int p = 0; p < smoothing.passes; p++) {
    cudaSolverType* pin[N];
    SmoothFields<N> f;
    for (int c = 0; c < N; c++) {
      f.in[c] = pin[c] = in[c]->devPtr();
      f.out[c] = out[c]->devPtr();
    }
    if constexpr (M == HaloMode::Overlap) {
      beginExchange(G, pin, N, true);
      gpuSmoothFields<N>(f, nx, ny, nz, alpha, beta3D, SmoothRegion::Interior,
                         solverStream_);
      endExchangeAndFill(G, pin, N);
      gpuSmoothFields<N>(f, nx, ny, nz, alpha, beta3D, SmoothRegion::Shell,
                         solverStream_);
    } else {
      exchangeAndFill(G, pin, N, true);
      gpuSmoothFields<N>(f, nx, ny, nz, alpha, beta3D, SmoothRegion::All,
                         solverStream_);
    }
    if constexpr (G == GhostSet::ENodeSmooth)
      bc_.rowValues(f.out, solverStream_);
    in = out;
    out = in == scratch ? dst : scratch;
  }
  // An odd in-place pass ended in scratch. The queued work holds the device
  // addresses, so exchanging the two owners needs no stream synchronisation.
  if (in == scratch)
    for (int c = 0; c < N; c++)
      dst[c]->swap(*scratch[c]);
}

// =========================================================================
//  gpuMaxwellImage:  im = A * vector  (Krylov ↔ Krylov)
//
//    im = delt² (-lap E - grad div(μ·E)) + μ·E + E on every node, the normal
//    rows of the conductor faces included (the interior row of the conductor
//    image: the ghost cells of OpCells, div(μ·E) read through ImageWalls),
//    then the identity rows (a conductor's E_t, open inflow faces).
//  D = μ·E on the nodes (gpuMUdot).  Cell level: the 9 gradients of E and
//  div D in one kernel (gpuMaxwellLocalCenterOps), the outflow faces' ghost
//  cell planes included, exchanged between ranks in one halo exchange that
//  also fills the ghost cells of the physical faces (GhostSet::OpCells).  Node
//  level: gpuMaxwellLocalNodeFused (divC2N of the gradients, gradC2N of the
//  divergence, the arithmetic and the Krylov packing in one pass), the kernel
//  of the local operator too.  Every value read is written first, so no work
//  array is zeroed.
//
//  Split operator (HaloMode::Overlap, needs MaxwellImageBoxes::split): D and
//  the cell arrays on the boundary layers (with a flat axis: whole), the
//  exchange started, then D, the cell arrays and the image on the interior
//  while it is in flight (they read no value it writes), and the image on
//  the nodes next to the faces once it is complete.  Same values as the
//  blocking exchange.
// =========================================================================

EMfields3D::GpuImageFn EMfields3D::gpuMaxwellImageFn() const {
  return imageBoxes_.split ? &EMfields3D::gpuMaxwellImage<HaloMode::Overlap>
                           : &EMfields3D::gpuMaxwellImage<HaloMode::Blocking>;
}

void EMfields3D::gpuMaxwellImage(cudaSolverType* d_im,
                                 cudaSolverType* d_vector) {
  (this->*gpuMaxwellImageFn())(d_im, d_vector);
}

template <EMfields3D::HaloMode M>
void EMfields3D::gpuMaxwellImage(cudaSolverType* d_im,
                                 cudaSolverType* d_vector) {
  profiling::Range range(profiling::Region::MaxwellImage);
  applyMaxwellImage<M, false>(d_im, d_vector);
}

void EMfields3D::gpuMaxwellImageLocal(cudaSolverType* d_im,
                                      cudaSolverType* d_vector) {
  applyMaxwellImage<HaloMode::Blocking, true>(d_im, d_vector);
}

template <EMfields3D::HaloMode M, bool Local>
void EMfields3D::applyMaxwellImage(cudaSolverType* d_im,
                                   cudaSolverType* d_vector) {
  const auto inv = inverseSpacing(get_grid());
  const MaxwellImageBoxes& box = imageBoxes_;
  if constexpr (M == HaloMode::Overlap) {
    // without split the shell and interior lists are empty
    if (!box.split) {
      std::fputs("ERROR: gpuMaxwellImage<Overlap> on a subdomain that does "
                 "not split (see MaxwellImageBoxes::split)\n",
                 stderr);
      MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
      std::abort();
    }
  }

  MaxwellImageFields fields{
      {d_tempXC.devPtr(), d_tempYC.devPtr(), d_tempZC.devPtr(), d_divC.devPtr(),
       d_poissonTemp.devPtr(), d_poissonIm.devPtr(), d_divBwork.devPtr(),
       d_divE_work.devPtr(), d_tempC.devPtr(), d_divD.devPtr()},
      {d_vectX.devPtr(), d_vectY.devPtr(), d_vectZ.devPtr()},
      {d_Dx.devPtr(), d_Dy.devPtr(), d_Dz.devPtr()},
      nyn,
      nzn,
      diffScale(inv[0], inv[1], inv[2])};
  auto& cp = fields.cells;
  constexpr int count = MaxwellCells::count;
  auto outflowGhostNodes = [&](cudaSolverType* const a[3]) {
    bc_.layers(LayerSet::OutflowNodes, a[0], a[1], a[2], solverStream_);
  };
  // each stage launches a PointList of imageBoxes_ (built once)
  auto mudot = [&](const PointList& points) {
    gpuMUdot(d_Dx, d_Dy, d_Dz, d_vectX, d_vectY, d_vectZ, points);
  };
  auto cellOps = [&](const PointList& points) {
    gpuMaxwellLocalCenterOps(fields, bc_.imageWalls(), points, solverStream_);
  };
  auto nodeOps = [&](const PointList& points, const CellIndex& index) {
    gpuMaxwellLocalNodeFused(d_im, fields, delt * delt, points, index,
                             solverStream_);
  };
  // Krylov → physical space; outflow faces: zero-gradient ghost nodes (the
  // cell stencils include their ghost cell planes)
  gpuSolver2Phys3(fields.E[0], fields.E[1], fields.E[2], d_vector, nxn, nyn,
                  nzn, solverStream_);
  outflowGhostNodes(fields.E);

  // The exchange of the cell arrays fills the ghost cells of the physical
  // faces too (GhostSet::OpCells): the gradients 0 and div D a copy, an
  // outflow plane kept, and on a conductor the image of the
  // gradients and of div D, which the conductor's normal row reads
  if constexpr (M == HaloMode::Overlap) {
    // The D the cell shells read, then the cell arrays the exchange sends,
    // one launch each (with a flat axis: both whole)
    mudot(box.mudotShells);
    outflowGhostNodes(fields.D);
    cellOps(box.cellShells);
    bc_.outflowGhostRows(cp, count, solverStream_);
    beginExchange(GhostSet::OpCells, cp, count);
    // The interior, queued before the host completes the MPI in
    // EndExchange: it runs while the exchange is in flight
    mudot(box.mudotInterior);
    cellOps(box.cellInterior);
    nodeOps(box.nodeInterior, box.splitCellIndex);
    // The nodes next to the faces read the exchanged ghost cells
    endExchangeAndFill(GhostSet::OpCells, cp, count);
    nodeOps(box.nodeShells, box.splitCellIndex);
  } else {
    mudot(box.mudot);
    outflowGhostNodes(fields.D);
    cellOps(box.cells);
    if constexpr (Local) {
      // Zero neighbour ghosts, keeping the conductor image for normal rows.
      bc_.fill(GhostSet::OpCellsLocal, cp, count, solverStream_);
    } else {
      bc_.outflowGhostRows(cp, count, solverStream_);
      exchangeAndFill(GhostSet::OpCells, cp, count);
    }
    nodeOps(box.nodes, box.cellIndex);
  }
  // the identity rows of the face nodes (one launch): a conductor's E_t, the
  // inflow faces
  gpuBoundaryRows(d_im);
}

template void
EMfields3D::gpuMaxwellImage<EMfields3D::HaloMode::Blocking>(cudaSolverType*,
                                                            cudaSolverType*);
template void
EMfields3D::gpuMaxwellImage<EMfields3D::HaloMode::Overlap>(cudaSolverType*,
                                                           cudaSolverType*);

void EMfields3D::gpuBoundaryRows(cudaSolverType* d_im) {
  const cudaSolverType* const v[3] = {d_vectX.devPtr(), d_vectY.devPtr(),
                                      d_vectZ.devPtr()};
  bc_.imageRows(d_im, v, solverStream_);
}

// =========================================================================
//  GPU Chebyshev: estimate λ_max via power iteration (Rayleigh quotient)
// =========================================================================

cudaSolverType EMfields3D::gpuEstimateMaxEigenvalue(GpuImageFn GpuImage, int n,
                                                    int nIter,
                                                    MPI_Comm fieldcomm) {
  const auto work = reserveVectors(cheb_, n);
  auto* v = work[0];
  auto* w = work[1];

  profiling::Range range(profiling::Region::EigenvalueEstimate);
  // Give each rank equal weight, including with unequal local row counts.
  int ranks;
  MPI_Comm_size(fieldcomm, &ranks);
  gpuEqValue(v, 1.0 / sqrt(double(n) * ranks), n, solverStream_);

  double lambda = 0.0;
  for (int iter = 0; iter < nIter; ++iter) {
    (this->*GpuImage)(w, v);
    double global[2];
    krylovDotNorm(w, v, n, 0, global, fieldcomm);
    if (global[1] < 1e-30)
      break;
    lambda = global[0]; // (v, A v), with (v, v) = 1 globally
    if (iter + 1 < nIter)
      gpuScaleCopy(v, w, 1.0 / sqrt(global[1]), n, solverStream_);
  }
  return lambda;
}

// =========================================================================
//  GPU Chebyshev Solve: full solver (with MPI communication)
//
//  Solves  A·x = b  via Chebyshev semi-iteration with initial guess x₀.
//  The recurrence operates on the residual  r₀ = b - A·x₀  and produces
//  a correction  δx ≈ A⁻¹·r₀.  Final result: x = x₀ + δx.
//
//  The recurrence applies A itself, whose eigenvalues lie in
//  [eigMin, eigMax] > 0.  (The cleaning preconditioner, gpuChebyshevCleaning,
//  instead uses -L and negates its result.)
// =========================================================================

void EMfields3D::gpuChebyshevSolve(cudaSolverType* d_x, int n,
                                   cudaSolverType* d_b, GpuImageFn image,
                                   int maxIter, cudaSolverType eigMin,
                                   cudaSolverType eigMax, MPI_Comm fieldcomm) {
  // The upper bound may have just been estimated with the current fields.
  const iPic3D::ChebyshevInterval interval(eigMin, eigMax);
  if (maxIter < 1 || !(eigMin > 0) || !interval.usable()) {
    if (get_vct().getCartesian_rank() == 0)
      cerr << "ERROR: invalid Maxwell Chebyshev interval [" << eigMin << ", "
           << eigMax << "] or step count " << maxIter << endl;
    MPI_Abort(fieldcomm, EXIT_FAILURE);
    std::abort();
  }
  auto [y, r0, z, tmp] = reserveVectors(cheb_, n);
  const double initial_error =
      trueResidual(r0, d_b, d_x, tmp, n, fieldcomm, image);
  const VirtualTopology3D* vct = &get_vct();
  if (vct->getCartesian_rank() == 0)
    printf("  [Chebyshev] Initial residual: %g  (eigMin=%.4g, eigMax=%.4g, %d "
           "steps)\n",
           initial_error, eigMin, eigMax, maxIter);

  if (interval.single()) {
    gpuAddscale(1.0 / interval.theta, d_x, r0, n, solverStream_);
  } else {
    ChebyshevIteration it(interval);
    {
      profiling::Range iteration(profiling::Region::KrylovIteration, 0);
      (this->*image)(tmp, r0);
      gpuChebyshevStep1(y, z, r0, tmp, interval.theta, interval.delta, it.rho,
                        n, solverStream_);
    }
    for (int step = 1; step < maxIter; ++step) {
      profiling::Range iteration(profiling::Region::KrylovIteration, step);
      it.advance();
      (this->*image)(tmp, y);
      // Overwrite the previous iterate, then rotate the two buffers.
      gpuChebyshevStepN(z, y, z, r0, tmp, interval.delta, it.sigma, it.rho,
                        it.previous, n, solverStream_);
      std::swap(z, y);
    }
    gpuAddscale(1.0, d_x, y, n, solverStream_);
  }
  const double final_error =
      trueResidual(r0, d_b, d_x, tmp, n, fieldcomm, image);
  if (vct->getCartesian_rank() == 0)
    printf("  [Chebyshev] Final residual: %g  (reduction: %.2e)\n", final_error,
           final_error / (initial_error + 1e-30));
}

// =========================================================================
//  gpuMaxwellSource:  build RHS of Maxwell system
// =========================================================================

void EMfields3D::gpuMaxwellSource(cudaSolverType* d_bkrylov, int cycle) {
  profiling::Range range(profiling::Region::MaxwellSource);
  const Grid* grid = &get_grid();
  const double _invdx = grid->get_invdx();
  const double _invdy = grid->get_invdy();
  const double _invdz = grid->get_invdz();
  const size_t nodeSize = _grid.sizes().nodes();

  // Curl and gradient only write interior nodes. The current scale-copy
  // overwrites all of temp2.
  cudaSolverType* stencilFields[] = {d_tempX.devPtr(),  d_tempY.devPtr(),
                                     d_tempZ.devPtr(),  d_tempXN.devPtr(),
                                     d_tempYN.devPtr(), d_tempZN.devPtr()};
  gpuSetAll0_N(stencilFields, std::size(stencilFields), nodeSize,
               solverStream_);

  // No halo exchange of Bc: its ghost cells hold the neighbours' final values
  // (gpuCalculateB exchanges the treated cells, gpuSolverSyncH2D once at
  // start-up).  The case layers and the open-face ghost layers below change
  // values only on the first cycle, after a div(B) cleaning cycle (which
  // leaves the case layers cleaned) and, with ForceFree and open faces, in
  // the order of the two; otherwise they rewrite the same values.

  // The ghosts of the cell B before the curl (FieldBoundary::sourceCellB:
  // the case walls, the ghost layers of the open faces).  The open-face
  // layers themselves were treated once, after Faraday's law
  // (gpuCalculateB).
  {
    cudaSolverType* const Bc[3] = {d_Bxc.devPtr(), d_Byc.devPtr(),
                                   d_Bzc.devPtr()};
    bc_.sourceCellB(Bc, solverStream_);
  }

  // curl(Bc) → tempXN/YN/ZN
  gpuCurlC2N(d_tempXN.devPtr(), d_tempYN.devPtr(), d_tempZN.devPtr(),
             d_Bxc.devPtr(), d_Byc.devPtr(), d_Bzc.devPtr(), nxn, nyn, nzn,
             _invdx, _invdy, _invdz, solverStream_);

  // temp2 = -4π/c * Jhat  (fused triple)
  gpuScaleCopy3(d_temp2X.devPtr(), d_Jxh.devPtr(), d_temp2Y.devPtr(),
                d_Jyh.devPtr(), d_temp2Z.devPtr(), d_Jzh.devPtr(), -FourPI / c,
                nodeSize, solverStream_);

  // temp2 += curl(B)  (fused triple)
  gpuSum3(d_temp2X.devPtr(), d_tempXN.devPtr(), d_temp2Y.devPtr(),
          d_tempYN.devPtr(), d_temp2Z.devPtr(), d_tempZN.devPtr(), nodeSize,
          solverStream_);

  // temp2 *= delt  (fused triple)
  gpuScale3(d_temp2X.devPtr(), d_temp2Y.devPtr(), d_temp2Z.devPtr(), delt,
            nodeSize, solverStream_);

  // Communicate rhoh, its only exchange (gpuCalculateHatFunctions does not
  // exchange it; on an outflow face rhohat is already 0 from the
  // reference node to the ghost cell, FieldBoundary::zeroOutflowCharge).  On a
  // conductor its ghost is the image, odd: the face nodes' grad rhohat is the
  // Gauss term of their normal row, the interior row of the conductor image.
  {
    cudaSolverType* const rhoh[1] = {d_rhoh.devPtr()};
    exchangeAndFill(GhostSet::CellChargeP, rhoh, 1);
  }

  // grad(rhoh) → tempX/Y/Z
  gpuGradC2N(d_tempX.devPtr(), d_tempY.devPtr(), d_tempZ.devPtr(),
             d_rhoh.devPtr(), nxn, nyn, nzn, _invdx, _invdy, _invdz,
             solverStream_);

#if defined(IPIC3D_GPU_CYCLE_DIAGNOSTICS)
  if (gpuCycleDiagnosticsSourceCycle(cycle)) {
    const auto* vct = &get_vct();
    // Only interior nodes enter the Krylov RHS.  Scratch ghost layers from
    // curl/grad stencils are intentionally excluded from this comparison.
    const GPUCycleDiagnosticRegion rhsRegion = {
        nxn,
        nyn,
        nzn,
        {1, 1, 1},
        {nxn - 1, nyn - 1, nzn - 1},
        {grid->getXN(0), grid->getYN(0), grid->getZN(0)},
        {grid->getDX(), grid->getDY(), grid->getDZ()}};
    static const char* const xyzNames[3] = {"x", "y", "z"};
    const cudaSolverType* electric[3] = {d_Ex.devPtr(), d_Ey.devPtr(),
                                         d_Ez.devPtr()};
    const cudaSolverType* curlB[3] = {d_tempXN.devPtr(), d_tempYN.devPtr(),
                                      d_tempZN.devPtr()};
    const cudaSolverType* jhat[3] = {d_Jxh.devPtr(), d_Jyh.devPtr(),
                                     d_Jzh.devPtr()};
    const cudaSolverType* gradRhohat[3] = {d_tempX.devPtr(), d_tempY.devPtr(),
                                           d_tempZ.devPtr()};
    const double electricScale[3] = {1.0, 1.0, 1.0};
    const double curlScale[3] = {delt, delt, delt};
    const double jhatScale[3] = {-delt * FourPI / c, -delt * FourPI / c,
                                 -delt * FourPI / c};
    const double gradScale[3] = {-delt * delt * FourPI, -delt * delt * FourPI,
                                 -delt * delt * FourPI};
    gpuCycleDiagnostics_.reportArraySet(
        "maxwell_source_E_contribution", cycle, -1, xyzNames, electric,
        electricScale, 3, rhsRegion, solverStream_, vct->getFieldComm());
    gpuCycleDiagnostics_.reportArraySet(
        "maxwell_source_curlB_contribution", cycle, -1, xyzNames, curlB,
        curlScale, 3, rhsRegion, solverStream_, vct->getFieldComm());
    gpuCycleDiagnostics_.reportArraySet(
        "maxwell_source_Jhat_contribution", cycle, -1, xyzNames, jhat,
        jhatScale, 3, rhsRegion, solverStream_, vct->getFieldComm());
    gpuCycleDiagnostics_.reportArraySet(
        "maxwell_source_grad_rhohat_contribution", cycle, -1, xyzNames,
        gradRhohat, gradScale, 3, rhsRegion, solverStream_,
        vct->getFieldComm());
  }
#endif

  // temp *= -delt² * 4π  (fused triple)
  gpuScale3(d_tempX.devPtr(), d_tempY.devPtr(), d_tempZ.devPtr(),
            -delt * delt * FourPI, nodeSize, solverStream_);

  // Add E and curl+current parts  (fused: 6 gpuSum → 1 gpuSumAddTwo3)
  gpuSumAddTwo3(d_tempX.devPtr(), d_Ex.devPtr(), d_temp2X.devPtr(),
                d_tempY.devPtr(), d_Ey.devPtr(), d_temp2Y.devPtr(),
                d_tempZ.devPtr(), d_Ez.devPtr(), d_temp2Z.devPtr(), nodeSize,
                solverStream_);

  // The right-hand sides of the identity rows: the conductor's E_t = 0, E0
  // on the inflow faces
  cudaSolverType* const rhs[3] = {d_tempX.devPtr(), d_tempY.devPtr(),
                                  d_tempZ.devPtr()};
  bc_.rowValues(rhs, solverStream_);

  // Physical → Krylov space
  gpuPhys2Solver3(d_bkrylov, d_tempX.devPtr(), d_tempY.devPtr(),
                  d_tempZ.devPtr(), nxn, nyn, nzn, solverStream_);
}

// A NaN or Inf residual means the field or the operator is no longer finite:
// stop instead of iterating to max_iter and applying the result.
static void gmresCheckFinite(double err, const char* label, int restart) {
  if (!std::isfinite(err)) {
    eprintf("%s: non-finite residual (%g) at restart %d", label, err, restart);
    abort();
  }
}

// =========================================================================
//  Field-solver guard
//
//  The values tested are global (reduced over the field communicator), so
//  every rank takes the same decision.  The run stops with MPI_Abort, not a
//  normal finalize: the final checkpoint of CallFinalize would otherwise
//  overwrite a good restart slot with the corrupted state.
// =========================================================================

void EMfields3D::checkMaxwellSource(double normB, int cycle) {
  if (normB < 0.0) // not computed (Chebyshev iteration)
    return;
  const double limit = solver_.sourceGrowthLimit;
  const double previous = previousMaxwellSourceNorm_;
  previousMaxwellSourceNorm_ = normB;
  const bool finite = std::isfinite(normB);
  // previous == 0: first solve of the run, or a zero source
  const bool jump = limit > 0.0 && previous > 0.0 && normB > limit * previous;
  if (finite && !jump)
    return;
  std::ostringstream reason;
  reason << "the Maxwell right-hand side norm ||b|| is " << normB
         << " at cycle " << cycle;
  if (finite)
    reason << ", " << normB / previous << " times the " << previous
           << " of the previous cycle (SolverSourceGrowthLimit = " << limit
           << ")";
  stopForSolverFailure(reason.str());
}

void EMfields3D::checkSolverConverged(bool converged, const char* solve,
                                      int cycle) {
  if (converged || !solver_.stopOnNonConvergence)
    return;
  std::ostringstream reason;
  reason << "the " << solve << " solve did not converge at cycle " << cycle
         << " (SolverStopOnNonConvergence = 1)";
  stopForSolverFailure(reason.str());
}

void EMfields3D::stopForSolverFailure(const std::string& reason) const {
  const VirtualTopology3D* vct = &get_vct();
  if (vct->getCartesian_rank() == 0) {
    std::cout
        << "\n"
        << "==============================================================="
           "==========\n"
        << "  SOLVER GUARD: " << reason << ".\n"
        << "  Stopping before this solution is used. No further output "
           "or checkpoint\n"
        << "  is written; the restart slots keep the checkpoints written "
           "before.\n"
        << "==============================================================="
           "==========\n"
        << std::flush;
  }
  // Let rank 0 print before any rank aborts the job.
  MPI_Barrier(vct->getFieldComm());
  MPI_Abort(vct->getFieldComm(), EXIT_FAILURE);
  std::abort(); // not reached
}

// Restarted GMRES, with optional right preconditioning (FGMRES).
// Arnoldi always projects onto V. Only the image and solution update use Z.
EMfields3D::KrylovSolveStatus
EMfields3D::gpuKrylovSolve(cudaSolverType* x, int n, const cudaSolverType* b,
                           const iPic3D::KrylovOptions& options, MPI_Comm comm,
                           GpuImageFn image, PreconditionFn precondition,
                           const char* label, const double* cleaningNorm) {
  const int m = options.restartLength, maxRestarts = options.maxRestarts;
  const double tol = options.tolerance;
  if (!d_gmresV || !d_gmresW || m < 1 || m > krylov_.maxLength || n < 1 ||
      static_cast<size_t>(n) > krylov_.w ||
      static_cast<size_t>(m + 1) * n > krylov_.v ||
      (precondition && static_cast<size_t>(m) * n > krylov_.z)) {
    eprintf("Persistent GPU GMRES workspace too small for m=%d n=%d", m, n);
    abort();
  }
  const bool cleaning = cleaningNorm != nullptr;
  // Identity cleaning still uses the FGMRES tolerance and reporting rules.
  const bool flexible = cleaning || precondition != nullptr;
  const auto region = cleaning ? profiling::Region::CleaningIteration
                               : profiling::Region::KrylovIteration;
  const auto stream = solverStream_;
  auto* V = d_gmresV;
  auto* w = d_gmresW;
  auto* local = h_gmresReduceLocal;
  // Pack the active restart length into the persistent host workspace.
  // The largest reduction writes m dot products and one squared norm.
  auto* H = arnoldi_.data();
  auto* g = H + m * m;
  auto* cs = g + (m + 1);
  auto* sn = cs + m;
  auto* global = sn + m;

  // Cleaning starts at zero. Its projected RHS was just measured by
  // the round-off check, so r₀ = b needs neither an image nor a reduction.
  if (cleaning)
    cudaErrChk(cudaMemsetAsync(x, 0, n * sizeof(*x), stream));
  const double initial =
      cleaning ? *cleaningNorm : trueResidual(V, b, x, w, n, comm, image);
  gmresCheckFinite(initial, label, 0);
  KrylovSolveStatus status;
  status.normB = cleaning ? initial : krylovNorm(b, n, comm);
  if (initial < 1e-30)
    return status;

  int rank;
  MPI_Comm_rank(comm, &rank);
  if (rank == 0) {
    if (flexible)
      printf("  [%s] Initial residual: %g  norm(b) = %g\n", label, initial,
             status.normB);
    else
      printf("Initial residual: %g norm b vector (source) = %g\n", initial,
             status.normB);
  }
  // An accurate warm start need not improve on round-off.
  if (initial <= tol * status.normB) {
    if (rank == 0) {
      if (flexible)
        printf("  [%s] Converged without iterations: initial residual / "
               "norm(b) = %g\n",
               label, initial / status.normB);
      else
        printf("GMRES converged without iterations: initial residual / norm b "
               "= %g\n",
               initial / status.normB);
    }
    return status;
  }

  // Warm starts can finish without a flexible basis or a Jacobi inverse.
  if (precondition && !d_fgmresZ)
    cudaErrChk(cudaMalloc(&d_fgmresZ, krylov_.z * sizeof(cudaSolverType)));
  auto* basis = precondition ? d_fgmresZ : V;
  if (precondition == &EMfields3D::applyBlockJacobi)
    prepareBlockJacobi();

  // Keep the original strict ratio and inclusive product tests, including
  // their different rounding at the tolerance boundary.
  auto converged = [&](double r) {
    return flexible ? r <= initial * tol : r / initial < tol;
  };

  double error = initial;
  for (int restart = 0; restart < maxRestarts; ++restart) {
    if (cleaning && restart == 0)
      gpuScaleCopy(V, b, 1.0 / error, n, stream);
    else
      gpuScale(V, 1.0 / error, n, stream);
    // Each column of H and rotation is written before use. g grows by one
    // entry per rotation, then holds the triangular solution in place.
    g[0] = error;
    int last = m - 1;
    for (int k = 0; k < m; ++k) {
      profiling::Range iteration(region, restart * m + k);
      const size_t offset = static_cast<size_t>(k) * n;
      // Before A writes w and Arnoldi writes V[k+1], both are free for
      // preconditioning. All three stages run in order on the solver stream.
      auto* next = V + offset + n;
      if (precondition)
        (this->*precondition)(basis + offset, V + offset, w, next);
      (this->*image)(w, basis + offset);

      krylovDotNorm(w, V, n, k, global, comm);
      for (int j = 0; j <= k; ++j)
        H[j * m + k] = global[j];
      gpuAccumulateBasis(BasisOp::Subtract, w, V, n, k + 1, n, global, stream);
      double subdiag = krylovNorm(w, n, comm);

      // Reorthogonalise in basis order when projection cancelled the norm.
      const double av = sqrt(global[k + 1]);
      if (av + 0.001 * subdiag == av) {
        for (int j = 0; j <= k; ++j) {
          auto* v = V + static_cast<size_t>(j) * n;
          gpuDot_async(w, v, n, d_blasScratch, local, stream);
          double correction;
          krylovSum(local, &correction, 1, stream, comm);
          H[j * m + k] += correction;
          gpuAddscale(-correction, w, v, n, stream);
        }
        subdiag = krylovNorm(w, n, comm);
      }

      // Apply previous Givens rotations, then eliminate the subdiagonal.
      for (int j = 0; j < k; ++j) {
        const double a = H[j * m + k], b0 = H[(j + 1) * m + k];
        H[j * m + k] = cs[j] * a + sn[j] * b0;
        H[(j + 1) * m + k] = -sn[j] * a + cs[j] * b0;
      }
      const double diag = H[k * m + k];
      const double r = sqrt(diag * diag + subdiag * subdiag);
      if (r == 0.0) {
        // A singular projected column has no triangular solution. Keep
        // the last verified iterate and let the normal solver guard decide.
        if (rank == 0)
          printf("  [%s] Arnoldi breakdown at restart %d, iteration %d\n",
                 label, restart, k);
        status.converged = false;
        return status;
      }
      cs[k] = diag / r;
      sn[k] = subdiag / r;
      H[k * m + k] = r;
      g[k + 1] = -sn[k] * g[k];
      g[k] *= cs[k];
      if (k + 1 == m || converged(fabs(g[k + 1]))) {
        last = k;
        break;
      }
      // Only a further Arnoldi step consumes the normalised vector.
      if (subdiag > 1e-30)
        gpuScaleCopy(next, w, 1.0 / subdiag, n, stream);
      else
        gpuEq(next, w, n, stream);
    }

    for (int i = last; i >= 0; --i) {
      for (int j = i + 1; j <= last; ++j)
        g[i] -= H[i * m + j] * g[j];
      g[i] /= H[i * m + i];
    }
    gpuAccumulateBasis(BasisOp::Add, x, basis, n, last + 1, n, g, stream);

    // Verify with the true residual even when the estimate passed.
    error = trueResidual(V, b, x, w, n, comm, image);
    gmresCheckFinite(error, label, restart);
    if (converged(error)) {
      if (rank == 0) {
        if (flexible)
          printf("  [%s] Converged at restart #%d, iteration #%d, error: %g\n",
                 label, restart, last, error / initial);
        else
          printf(
              "GMRES converged at restart # %d; iteration #%d with error: %g\n",
              restart, last, error / initial);
      }
      return status;
    }
  }
  if (rank == 0)
    printf("  [%s] WARNING: did not converge after %d restarts, error: %g\n",
           label, maxRestarts, error / initial);
  status.converged = false;
  return status;
}

// =========================================================================
//  GPU Block-Jacobi preconditioner (communication-free)
//
//  Approximately solves  A·x ≈ b  using a 3×3 block-diagonal D and the
//  communication-free local operator A_local.
//
//  • sweeps == 1  →  x = ω D⁻¹ b  (damped Jacobi)
//  • sweeps > 1   →  x = D⁻¹ b, then sweeps − 1 Richardson (weighted Jacobi)
//                    steps x += ω D⁻¹ (b − A_local x)
//
//  D^{-1} is precomputed once per field solve (9 doubles/node) and applied
//  via a fused Krylov kernel (no pack/unpack overhead).
// =========================================================================

static double jacobiDiagonal(const std::array<double, 3>& h, double delt) {
  return 1.0 + delt * delt * 0.5 * (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]);
}

void EMfields3D::prepareBlockJacobi() {
  blockJacobiInverse_.reserveDiscard(kJacobiEntries * _grid.sizes().nodes());

  const auto inv = inverseSpacing(get_grid());
  const double diagScalar = jacobiDiagonal(inv, delt);
  const double delt2h = delt * delt * 0.5;
  const double wx = 1.0 + delt2h * inv[0] * inv[0];
  const double wy = 1.0 + delt2h * inv[1] * inv[1];
  const double wz = 1.0 + delt2h * inv[2] * inv[2];
  gpuPrecomputeBlockJacobiInv(
      blockJacobiInverse_.devPtr(), d_Bxn.devPtr(), d_Byn.devPtr(),
      d_Bzn.devPtr(), d_Bx_ext.devPtr(), d_By_ext.devPtr(), d_Bz_ext.devPtr(),
      d_rhons.devPtr(), d_qom, ns, dt, c, delt, FourPI, diagScalar, wx, wy, wz,
      nxn, nyn, nzn, solverStream_);
}

// Outside FGMRES the fields may have changed since the last solve.
void EMfields3D::gpuBlockJacobiPrecond(cudaSolverType* x, cudaSolverType* b) {
  prepareBlockJacobi();
  // Standalone calls have no active Maxwell solution or RHS.
  applyBlockJacobi(x, b, d_xkrylovMaxwell.devPtr(), d_bkrylovMaxwell.devPtr());
}

void EMfields3D::applyBlockJacobi(cudaSolverType* x, const cudaSolverType* b,
                                  cudaSolverType* correction,
                                  cudaSolverType* residual) {
  profiling::Range range(profiling::Region::Preconditioner);
  const auto* inverse = blockJacobiInverse_.devPtr();
  const int n = _grid.sizes().maxwellRows();
  const double omega = solver_.blockJacobiOmega;
  const int sweeps = solver_.blockJacobiSweeps;
  gpuApplyBlockJacobiInvKrylov(x, b, inverse, nxn, nyn, nzn, solverStream_);
  if (sweeps == 1) {
    if (omega != 1.0)
      gpuScale(x, omega, n, solverStream_);
    return;
  }

  if (omega == 0.0)
    return;
  for (int step = 1; step < sweeps; ++step) {
    gpuMaxwellImageLocal(correction, x);
    gpuSubRes(residual, b, correction, n, solverStream_);
    gpuApplyBlockJacobiInvKrylov(correction, residual, inverse, nxn, nyn, nzn,
                                 solverStream_);
    gpuAddscale(omega, x, correction, n, solverStream_);
  }
}

// =========================================================================
//  GPU FGMRES(m) with Block-Jacobi preconditioner
// =========================================================================

EMfields3D::KrylovSolveStatus EMfields3D::gpuFGMRES_BlockJacobiPrecond(
    cudaSolverType* d_x, int n, cudaSolverType* d_b, int m, int max_iter,
    cudaSolverType tol, MPI_Comm fieldcomm) {
  if (n != _grid.sizes().maxwellRows()) {
    eprintf("Block-Jacobi requires one Maxwell vector, got %d entries", n);
    abort();
  }
  // Diagnostic: print diagScalar so user can evaluate regime
  {
    int rank;
    MPI_Comm_rank(fieldcomm, &rank);
    if (rank == 0)
      printf("  [BlockJacobi] diagScalar=%.2f  sweeps=%d  (preconditioner "
             "helps when diagScalar >> 10)\n",
             jacobiDiagonal(inverseSpacing(get_grid()), delt),
             solver_.blockJacobiSweeps);
  }

  return gpuKrylovSolve(d_x, n, d_b, {m, max_iter, tol}, fieldcomm,
                        gpuMaxwellImageFn(), &EMfields3D::applyBlockJacobi,
                        "FGMRES+BlockJacobi");
}

// =========================================================================
//  Solver steps: the instantiation of the run's halo mode (HaloOverlap)
// =========================================================================

void EMfields3D::gpuCalculateE(int cycle) {
  if (solver_.haloOverlap)
    gpuCalculateE<HaloMode::Overlap>(cycle);
  else
    gpuCalculateE<HaloMode::Blocking>(cycle);
}

void EMfields3D::gpuCalculateB(int cycle) {
  // A cleaning cycle changes the whole cell B before the interpolation to
  // the nodes, which the overlapped variant starts early: it runs blocking
  // (both variants give the same values)
  if (solver_.haloOverlap && !solver_.divB.due(cycle))
    gpuCalculateB<HaloMode::Overlap>(cycle);
  else
    gpuCalculateB<HaloMode::Blocking>(cycle);
  // E^n is kept through the mover and the output of this cycle (checkpoints,
  // field files and diagnostics see E^n with B^n and the particles at n);
  // after Faraday's law Exth is free, so theta = 1 is a buffer swap
  gpuAdvanceE();
}

void EMfields3D::gpuCalculateHatFunctions(int cycle) {
  profiling::Range range(profiling::Region::HatFunctions);
  if (solver_.haloOverlap)
    gpuCalculateHatFunctions<HaloMode::Overlap>(cycle);
  else
    gpuCalculateHatFunctions<HaloMode::Blocking>(cycle);
}

// =========================================================================
//  gpuCalculateE: full E-field solver
// =========================================================================

template <EMfields3D::HaloMode M> void EMfields3D::gpuCalculateE(int cycle) {
  const Collective* col = &get_col();
  const VirtualTopology3D* vct = &get_vct();

  if (vct->getCartesian_rank() == 0)
    cout << "*** E CALCULATION [GPU] ***" << endl;

  const int nMaxwell = _grid.sizes().maxwellRows();

#if defined(IPIC3D_GPU_CYCLE_DIAGNOSTICS)
  auto reportElectricField = [&](const char* stage, bool includeGhosts) {
    if (!gpuCycleDiagnosticsStateCycle(cycle))
      return;
    const Grid& grid = get_grid();
    const GPUCycleDiagnosticRegion region = {
        nxn,
        nyn,
        nzn,
        {includeGhosts ? 0 : 1, includeGhosts ? 0 : 1, includeGhosts ? 0 : 1},
        {includeGhosts ? nxn : nxn - 1, includeGhosts ? nyn : nyn - 1,
         includeGhosts ? nzn : nzn - 1},
        {grid.getXN(0), grid.getYN(0), grid.getZN(0)},
        {grid.getDX(), grid.getDY(), grid.getDZ()}};
    // E(n+theta) as the mover samples it (smoothed when smoothing is on)
    static const char* const names[3] = {"ExForPcls", "EyForPcls", "EzForPcls"};
    const cudaSolverType* arrays[3] = {gpuExForPcls().devPtr(),
                                       gpuEyForPcls().devPtr(),
                                       gpuEzForPcls().devPtr()};
    const double scales[3] = {1.0, 1.0, 1.0};
    gpuCycleDiagnostics_.reportArraySet(stage, cycle, -1, names, arrays, scales,
                                        3, region, solverStream_,
                                        vct->getFieldComm());
  };
#endif

  // Divergence cleaning on E (Poisson correction)
  gpuPoissonCorrection(cycle);

  if (vct->getCartesian_rank() == 0)
    cout << "*** MAXWELL SOLVER [GPU] ***" << endl;

  // Build RHS
  gpuMaxwellSource(d_bkrylovMaxwell.devPtr(), cycle);

  // Initial guess: pack current E into x
  gpuPhys2Solver3(d_xkrylovMaxwell.devPtr(), d_Ex.devPtr(), d_Ey.devPtr(),
                  d_Ez.devPtr(), nxn, nyn, nzn, solverStream_);

  MPI_Comm fieldcomm = vct->getFieldComm();

  // The guard reads the status of the Krylov solvers after the solve, so it
  // adds no work to it; the Chebyshev iteration reports nothing (unchecked).
  KrylovSolveStatus status;
  const char* solve = "Maxwell GMRES";
  {
    profiling::Range maxwellSolve(profiling::Region::MaxwellSolve);
    const auto& gmres = solver_.maxwell;
    if (solver_.method == iPic3D::MaxwellSolver::Chebyshev) {
      // Chebyshev semi-iterative solver
      const double eigMin = solver_.maxwellEigMin();
      double eigMax = solver_.chebEigMax;
      if (eigMax <= 0.0) {
        eigMax = gpuEstimateMaxEigenvalue(gpuMaxwellImageFn(), nMaxwell,
                                          iPic3D::kEigenvaluePowerIterations,
                                          fieldcomm);
      }
      gpuChebyshevSolve(d_xkrylovMaxwell.devPtr(), nMaxwell,
                        d_bkrylovMaxwell.devPtr(), gpuMaxwellImageFn(),
                        solver_.chebMaxIter, eigMin, eigMax, fieldcomm);
    } else if (solver_.method == iPic3D::MaxwellSolver::FGMRESBlockJacobi) {
      if (vct->getCartesian_rank() == 0)
        cout << "*** MAXWELL SOLVER [GPU FGMRES+BlockJacobi] ***" << endl;
      status = gpuFGMRES_BlockJacobiPrecond(
          d_xkrylovMaxwell.devPtr(), nMaxwell, d_bkrylovMaxwell.devPtr(),
          gmres.restartLength, gmres.maxRestarts, gmres.tolerance, fieldcomm);
      solve = "Maxwell FGMRES+BlockJacobi";
    } else {
      status = gpuKrylovSolve(d_xkrylovMaxwell.devPtr(), nMaxwell,
                              d_bkrylovMaxwell.devPtr(), gmres, fieldcomm,
                              gpuMaxwellImageFn(), nullptr, "GMRES");
    }
  }
  // Before the solution is unpacked: a ||b|| jump explains a failed solve,
  // so it is tested first.
  checkMaxwellSource(status.normB, cycle);
  checkSolverConverged(status.converged, solve, cycle);

  // Krylov → physical: Exth, Eyth, Ezth
  gpuSolver2Phys3(d_Exth.devPtr(), d_Eyth.devPtr(), d_Ezth.devPtr(),
                  d_xkrylovMaxwell.devPtr(), nxn, nyn, nzn, solverStream_);
  // Faraday's law reads the prescribed E values, including E0 at a shared
  // inflow/conductor edge. The Krylov solve enforces them only to GMREStol.
  cudaSolverType* const Eth[3] = {d_Exth.devPtr(), d_Eyth.devPtr(),
                                  d_Ezth.devPtr()};
  bc_.rowValues(Eth, solverStream_);

#if defined(IPIC3D_GPU_CYCLE_DIAGNOSTICS)
  if (gpuCycleDiagnosticsStateCycle(cycle)) {
    const Grid& grid = get_grid();
    const GPUCycleDiagnosticRegion activeNodes = {
        nxn,
        nyn,
        nzn,
        {1, 1, 1},
        {nxn - 1, nyn - 1, nzn - 1},
        {grid.getXN(0), grid.getYN(0), grid.getZN(0)},
        {grid.getDX(), grid.getDY(), grid.getDZ()}};
    static const char* const names[3] = {"Exth", "Eyth", "Ezth"};
    const cudaSolverType* arrays[3] = {d_Exth.devPtr(), d_Eyth.devPtr(),
                                       d_Ezth.devPtr()};
    const double scales[3] = {1.0, 1.0, 1.0};
    gpuCycleDiagnostics_.reportArraySet("Eth_after_solver_unpack", cycle, -1,
                                        names, arrays, scales, 3, activeNodes,
                                        solverStream_, vct->getFieldComm());
  }
#endif

  // The mover samples E(n+theta), the push the implicit moments assume:
  // smoothed into ExthSmooth when smoothing is on, Exth itself otherwise.
  // Faraday's law uses the unsmoothed Exth.  E (d_Ex) stays E^n until
  // gpuAdvanceE.
  if (smoothingOn()) {
    {
      profiling::Range range(profiling::Region::SmoothE);
      GPUFieldArray3* const solved[] = {&d_Exth, &d_Eyth, &d_Ezth};
      GPUFieldArray3* const smoothed[] = {&d_ExthSmooth, &d_EythSmooth,
                                          &d_EzthSmooth};
      GPUFieldArray3* const scratch[] = {&d_tempX, &d_tempY, &d_tempZ};
      gpuSmoothPasses<M, GhostSet::ENodeSmooth>(solved, smoothed, scratch);
    }

#if defined(IPIC3D_GPU_CYCLE_DIAGNOSTICS)
    reportElectricField("Eth_after_smoothing", false);
#endif

    // Exth and ExthSmooth in one MPI round: the ghost nodes (the image of E
    // in a conductor wall), then the layers of the open faces
    cudaSolverType* const both[6] = {Eth[0],
                                     Eth[1],
                                     Eth[2],
                                     d_ExthSmooth.devPtr(),
                                     d_EythSmooth.devPtr(),
                                     d_EzthSmooth.devPtr()};
    finishE(both, 6);
  } else {
    finishE(Eth, 3);
  }

#if defined(IPIC3D_GPU_CYCLE_DIAGNOSTICS)
  reportElectricField("Eth_after_inflow_boundary", true);
#endif
}

// =========================================================================
//  gpuAdvanceE: E^n -> E(n+1)
// =========================================================================

void EMfields3D::gpuAdvanceE() {
  GPUFieldArray3& sx = gpuExForPcls();
  GPUFieldArray3& sy = gpuEyForPcls();
  GPUFieldArray3& sz = gpuEzForPcls();
  if (th == 1.0) {
    // E(n+1) = S(E(n+theta)): swap the storage; E^n's becomes the work array
    // the next solve (or smoothing) overwrites before any read
    d_Ex.swap(sx);
    d_Ey.swap(sy);
    d_Ez.swap(sz);
  } else {
    // E(n+1) = (S(E(n+theta)) - (1-theta) E^n) / theta on every node: the
    // source carries its halo and open-boundary values, and the ghost and
    // layer values of E^n are those of the previous step
    gpuAddscale2_3(1.0 / th, -(1.0 - th) / th, d_Ex.devPtr(), sx.devPtr(),
                   d_Ey.devPtr(), sy.devPtr(), d_Ez.devPtr(), sz.devPtr(),
                   _grid.sizes().nodes(), solverStream_);
  }
}

// =========================================================================
//  gpuCalculateB: Faraday update
// =========================================================================

template <EMfields3D::HaloMode M> void EMfields3D::gpuCalculateB(int cycle) {
  const Collective* col = &get_col();
  const VirtualTopology3D* vct = &get_vct();
  const Grid* grid = &get_grid();
  double _invdx = grid->get_invdx();
  double _invdy = grid->get_invdy();
  double _invdz = grid->get_invdz();

  if (vct->getCartesian_rank() == 0)
    cout << "*** B CALCULATION [GPU] ***" << endl;

  size_t centSize = _grid.sizes().cells();

#if defined(IPIC3D_GPU_CYCLE_DIAGNOSTICS)
  auto reportMagneticField = [&](const char* stage) {
    if (!gpuCycleDiagnosticsStateCycle(cycle))
      return;
    const GPUCycleDiagnosticRegion activeCenters = {
        nxc,
        nyc,
        nzc,
        {1, 1, 1},
        {nxc - 1, nyc - 1, nzc - 1},
        {grid->getXC(0), grid->getYC(0), grid->getZC(0)},
        {grid->getDX(), grid->getDY(), grid->getDZ()}};
    static const char* const names[3] = {"Bx", "By", "Bz"};
    const cudaSolverType* arrays[3] = {d_Bxc.devPtr(), d_Byc.devPtr(),
                                       d_Bzc.devPtr()};
    const double scales[3] = {1.0, 1.0, 1.0};
    gpuCycleDiagnostics_.reportArraySet(stage, cycle, -1, names, arrays, scales,
                                        3, activeCenters, solverStream_,
                                        vct->getFieldComm());
  };
  reportMagneticField("B_before_faraday_update");
#endif

  {
    profiling::Range faraday(profiling::Region::Faraday);
    // curl(Eth) → tempXC/YC/ZC
    gpuCurlN2C(d_tempXC.devPtr(), d_tempYC.devPtr(), d_tempZC.devPtr(),
               d_Exth.devPtr(), d_Eyth.devPtr(), d_Ezth.devPtr(), nxc, nyc, nzc,
               _invdx, _invdy, _invdz, solverStream_);

    // B^{n+1} = B^n - c*dt * curl(Eth)
    gpuAddscale3(-c * dt, d_Bxc.devPtr(), d_tempXC.devPtr(), d_Byc.devPtr(),
                 d_tempYC.devPtr(), d_Bzc.devPtr(), d_tempZC.devPtr(), centSize,
                 solverStream_);
  }

#if defined(IPIC3D_GPU_CYCLE_DIAGNOSTICS)
  reportMagneticField("B_after_faraday_update");
#endif

  // The open-face layers are treated before the halo exchange, so that it
  // sends the treated cells: every ghost cell then holds its neighbour's
  // final value, as the interpolation below and the curl of gpuMaxwellSource
  // (which has no exchange of its own) read it.
  cudaSolverType* const Bc[3] = {d_Bxc.devPtr(), d_Byc.devPtr(),
                                 d_Bzc.devPtr()};
  cudaSolverType* const Bn[3] = {d_Bxn.devPtr(), d_Byn.devPtr(),
                                 d_Bzn.devPtr()};
  bc_.layers(LayerSet::B, Bc[0], Bc[1], Bc[2], solverStream_);
  // After the exchange, the ghost cells (GhostSet::BCell: the codes, the
  // ghost layers of the open faces and of the case walls, the conductor
  // wall), then the interior case-wall layers and, with a case wall, the
  // conductor wall after them (FieldBoundary::caseWallCells)

  if constexpr (M == HaloMode::Overlap) {
    // the interior nodes read the case layers before the ghosts are filled;
    // caseWallCells sets them again after the fill, for the cells of the
    // layers in the x and z ghost columns, as in the blocking order
    bc_.layers(LayerSet::CaseCells, Bc[0], Bc[1], Bc[2], solverStream_);
    beginExchange(GhostSet::BCell, Bc, 3);

    // C2N at node (i,j,k) reads centers (i-1..i, j-1..j, k-1..k): the nodes
    // [2, n-3] read no ghost cell, and their cells are final already
    gpuInterpC2N_interior(d_Bxn.devPtr(), d_Bxc.devPtr(), nxn, nyn, nzn,
                          solverStream_);
    gpuInterpC2N_interior(d_Byn.devPtr(), d_Byc.devPtr(), nxn, nyn, nzn,
                          solverStream_);
    gpuInterpC2N_interior(d_Bzn.devPtr(), d_Bzc.devPtr(), nxn, nyn, nzn,
                          solverStream_);

    endExchangeAndFill(GhostSet::BCell, Bc, 3);
    bc_.caseWallCells(Bc, solverStream_);

    // The nodes next to the faces, which read the ghost cells
    gpuInterpC2N_boundary(d_Bxn.devPtr(), d_Bxc.devPtr(), nxn, nyn, nzn,
                          solverStream_);
    gpuInterpC2N_boundary(d_Byn.devPtr(), d_Byc.devPtr(), nxn, nyn, nzn,
                          solverStream_);
    gpuInterpC2N_boundary(d_Bzn.devPtr(), d_Bzc.devPtr(), nxn, nyn, nzn,
                          solverStream_);
  } else {
    exchangeAndFill(GhostSet::BCell, Bc, 3);
    bc_.caseWallCells(Bc, solverStream_);

    // div(B) cleaning of the cell B, before its interpolation to the nodes
    // (gpuCalculateB(int) runs every cleaning cycle Blocking)
    if (solver_.divB.due(cycle))
      gpuApplyDivBCleaning(cycle);

    // Interpolate center → node
    gpuInterpC2N(d_Bxn.devPtr(), d_Bxc.devPtr(), nxn, nyn, nzn, solverStream_);
    gpuInterpC2N(d_Byn.devPtr(), d_Byc.devPtr(), nxn, nyn, nzn, solverStream_);
    gpuInterpC2N(d_Bzn.devPtr(), d_Bzc.devPtr(), nxn, nyn, nzn, solverStream_);
  }

  // Communicate node B ghost cells (batched: 3 fields in 1 MPI round); the
  // ghost nodes of a conductor face are the image of B in the wall
  // (GhostSet::BNode), the interpolation of the image cells.  Then the GEM
  // wall planes and the conductor images again.
  exchangeAndFill(GhostSet::BNode, Bn, 3);
  bc_.caseWallNodes(Bn, solverStream_);
}

// =========================================================================
//  gpuCalculateHatFunctions: compute Jhat and rhohat
// =========================================================================

template <EMfields3D::HaloMode M>
void EMfields3D::gpuCalculateHatFunctions(int cycle) {
  const Grid* grid = &get_grid();
  double _invdx = grid->get_invdx();
  double _invdy = grid->get_invdy();
  double _invdz = grid->get_invdz();

  size_t nodeSize = _grid.sizes().nodes();
  size_t centSize = _grid.sizes().cells();

  // Smooth rhoc, the charge of the field solve: odd on the conductors.
  if (smoothingOn()) {
    GPUFieldArray3* const rhoc[] = {&d_rhoc};
    GPUFieldArray3* const scratch[] = {&d_tempXC};
    gpuSmoothPasses<M, GhostSet::CellChargeP>(rhoc, rhoc, scratch);
  }

  // Initialise Jxh/Jyh/Jzh = 0
  cudaSolverType* jptrs[] = {d_Jxh.devPtr(), d_Jyh.devPtr(), d_Jzh.devPtr()};
  gpuSetAll0_N(jptrs, std::size(jptrs), nodeSize, solverStream_);

  for (int is = 0; is < ns; is++) {
    // divSymmTensorN2C for this species
    gpuDivSymmTensorN2C(d_tempXC.devPtr(), d_tempYC.devPtr(), d_tempZC.devPtr(),
                        d_pXXsn.speciesPtr(is), d_pXYsn.speciesPtr(is),
                        d_pXZsn.speciesPtr(is), d_pYYsn.speciesPtr(is),
                        d_pYZsn.speciesPtr(is), d_pZZsn.speciesPtr(is), nxc,
                        nyc, nzc, _invdx, _invdy, _invdz, solverStream_);

    // Scale by -dt/2 (fused triple)
    gpuScale3(d_tempXC.devPtr(), d_tempYC.devPtr(), d_tempZC.devPtr(),
              -dt / 2.0, centSize, solverStream_);

    // its ghosts: the conductor image of a current (tangential components
    // odd, so 0 on the face node after the interpolation), even on the other
    // particle-physical faces
    cudaSolverType* const divPi[3] = {d_tempXC.devPtr(), d_tempYC.devPtr(),
                                      d_tempZC.devPtr()};
    if constexpr (M == HaloMode::Overlap) {
      // --- overlap: begin halo exchange for 3 centre fields ---
      beginExchange(GhostSet::CellCurrentP, divPi, 3);
      // --- interior interpC2N while the exchange is in flight ---
      gpuInterpC2N_interior(d_tempXN.devPtr(), d_tempXC.devPtr(), nxn, nyn, nzn,
                            solverStream_);
      gpuInterpC2N_interior(d_tempYN.devPtr(), d_tempYC.devPtr(), nxn, nyn, nzn,
                            solverStream_);
      gpuInterpC2N_interior(d_tempZN.devPtr(), d_tempZC.devPtr(), nxn, nyn, nzn,
                            solverStream_);
      // --- end exchange: MPI of all ghost boxes + unpack, then the ghosts
      // of the physical faces ---
      endExchangeAndFill(GhostSet::CellCurrentP, divPi, 3);
      // --- boundary interpC2N ---
      gpuInterpC2N_boundary(d_tempXN.devPtr(), d_tempXC.devPtr(), nxn, nyn, nzn,
                            solverStream_);
      gpuInterpC2N_boundary(d_tempYN.devPtr(), d_tempYC.devPtr(), nxn, nyn, nzn,
                            solverStream_);
      gpuInterpC2N_boundary(d_tempZN.devPtr(), d_tempZC.devPtr(), nxn, nyn, nzn,
                            solverStream_);
    } else {
      // Communicate (batched: 3 fields in 1 MPI round)
      exchangeAndFill(GhostSet::CellCurrentP, divPi, 3);

      // Interpolate C → N
      gpuInterpC2N(d_tempXN.devPtr(), d_tempXC.devPtr(), nxn, nyn, nzn,
                   solverStream_);
      gpuInterpC2N(d_tempYN.devPtr(), d_tempYC.devPtr(), nxn, nyn, nzn,
                   solverStream_);
      gpuInterpC2N(d_tempZN.devPtr(), d_tempZC.devPtr(), nxn, nyn, nzn,
                   solverStream_);
    }

    // Add species current: tempN += Jxs[is] (fused triple)
    gpuSum3(d_tempXN.devPtr(), d_Jxs.speciesPtr(is), d_tempYN.devPtr(),
            d_Jys.speciesPtr(is), d_tempZN.devPtr(), d_Jzs.speciesPtr(is),
            nodeSize, solverStream_);

    // PIdot: Jhat += π(tempN)
    gpuPIdot(d_Jxh, d_Jyh, d_Jzh, d_tempXN, d_tempYN, d_tempZN, is);
  }

#if defined(IPIC3D_GPU_CYCLE_DIAGNOSTICS)
  auto reportJhat = [&](const char* stage) {
    if (!gpuCycleDiagnosticsStateCycle(cycle))
      return;
    static const char* const jhatNames[3] = {"Jhat_x", "Jhat_y", "Jhat_z"};
    const cudaSolverType* jhatArrays[3] = {d_Jxh.devPtr(), d_Jyh.devPtr(),
                                           d_Jzh.devPtr()};
    const double scales[3] = {1.0, 1.0, 1.0};
    const GPUCycleDiagnosticRegion activeNodes = {
        nxn,
        nyn,
        nzn,
        {1, 1, 1},
        {nxn - 1, nyn - 1, nzn - 1},
        {grid->getXN(0), grid->getYN(0), grid->getZN(0)},
        {grid->getDX(), grid->getDY(), grid->getDZ()}};
    gpuCycleDiagnostics_.reportArraySet(stage, cycle, -1, jhatNames, jhatArrays,
                                        scales, 3, activeNodes, solverStream_,
                                        get_vct().getParticleComm());
  };
  reportJhat("Jhat_after_forming");
#endif

  // The conductor image of Jhat on the face planes: Jhat_t = 0, Jhat_n the
  // folded current (real plus image).  The smoothing keeps it (odd ghosts of
  // Jhat_t), and div(Jhat) below reads it.
  bc_.zeroTangential(jptrs, solverStream_);

  // Smooth Jhat together, one MPI round per pass. Do not reuse jptrs
  // after this point: an odd pass swaps the three current arrays.
  if (smoothingOn()) {
    GPUFieldArray3* const jh[] = {&d_Jxh, &d_Jyh, &d_Jzh};
    GPUFieldArray3* const scratch[] = {&d_temp2X, &d_temp2Y, &d_temp2Z};
    gpuSmoothPasses<M, GhostSet::NodeCurrentP>(jh, jh, scratch);
  }

#if defined(IPIC3D_GPU_CYCLE_DIAGNOSTICS)
  reportJhat("Jhat_after_smoothing");
#endif

  // rhohat = rhoc - dt*theta*div(Jhat): with the conductor image of rhoc
  // and Jhat, the face current is the image current (the change of the
  // induced wall charge)
  auto* rhohat = d_rhoh.devPtr();
  gpuDivN2C(rhohat, d_Jxh.devPtr(), d_Jyh.devPtr(), d_Jzh.devPtr(), nxc, nyc,
            nzc, _invdx, _invdy, _invdz, solverStream_);
  gpuScale(rhohat, -dt * th, centSize, solverStream_);
  gpuSum(rhohat, d_rhoc.devPtr(), centSize, solverStream_);

  // Outflow faces: no predicted charge beyond the reference node
  bc_.zeroOutflowCharge(rhohat, solverStream_);

#if defined(IPIC3D_GPU_CYCLE_DIAGNOSTICS)
  if (gpuCycleDiagnosticsStateCycle(cycle)) {
    static const char* const rhohatName[1] = {"rhohat"};
    const cudaSolverType* rhohatArray[1] = {rhohat};
    const double scale[1] = {1.0};
    const GPUCycleDiagnosticRegion activeCenters = {
        nxc,
        nyc,
        nzc,
        {1, 1, 1},
        {nxc - 1, nyc - 1, nzc - 1},
        {grid->getXC(0), grid->getYC(0), grid->getZC(0)},
        {grid->getDX(), grid->getDY(), grid->getDZ()}};
    gpuCycleDiagnostics_.reportArraySet(
        "rhohat_after_forming", cycle, -1, rhohatName, rhohatArray, scale, 1,
        activeCenters, solverStream_, get_vct().getParticleComm());
  }
#endif

  // No halo exchange of rhohat: its one reader, the gradient in
  // gpuMaxwellSource, exchanges it first, and that exchange and its face BCs
  // rewrite every ghost cell from the interior, so the ghost values left
  // here are never read.
}

// =========================================================================
//  GPU moment-processing: D2D scatter from packed moment buffer
// =========================================================================

#if defined(IPIC3D_GPU_CYCLE_DIAGNOSTICS)
void EMfields3D::gpuDiagnosticReportSpeciesMoments(const char* stage, int cycle,
                                                   int species,
                                                   cudaStream_t stream) {
  const auto momentArrays = speciesMoments(species);
  const Grid& grid = get_grid();
  const GPUCycleDiagnosticRegion nodeRegion = {
      nxn,
      nyn,
      nzn,
      {0, 0, 0},
      {nxn, nyn, nzn},
      {grid.getXN(0), grid.getYN(0), grid.getZN(0)},
      {grid.getDX(), grid.getDY(), grid.getDZ()}};
  gpuCycleDiagnostics_.reportArraySet(
      stage, cycle, species, Moments::Names.diagnostic.data(),
      momentArrays.data(), nullptr, Moments::Count, nodeRegion, stream,
      get_vct().getParticleComm());
}
#endif

std::array<cudaSolverType*, Moments::Count>
EMfields3D::speciesMoments(int species) {
  std::array<cudaSolverType*, Moments::Count> fields;
  for (int c = 0; c < Moments::Count; ++c)
    fields[c] = (this->*momentFields_[c].device).speciesPtr(species);
  return fields;
}

void EMfields3D::gpuScatterMomentsD2D(cudaMomentType* momentsSrc, int species,
                                      cudaStream_t stream) {
  const Moments::Layout layout{size_t(_grid.sizes().nodes())};
  const auto fields = speciesMoments(species);
  for (int c = 0; c < Moments::Count; ++c)
    cudaErrChk(cudaMemcpyAsync(fields[c], momentsSrc + layout.offset(c),
                               layout.bytes(1), cudaMemcpyDeviceToDevice,
                               stream));
}

// =========================================================================
//  gpuCommunicateGhostP2G_AllSpecies – ALL species batched
//  Processes species in chunks of iPic3D::kHaloMaxBatch / 10 . Each chunk runs
//  the full 3-phase sequence (additive halo → boundary adjust → copy halo)
//  independently.
// =========================================================================

void EMfields3D::gpuCommunicateGhostP2G_AllSpecies(int cycle) {
  profiling::Range range(profiling::Region::MomentHalo);
  const VirtualTopology3D* vct = &get_vct();
  constexpr int nFieldsPerSpecies = Moments::Count;
  static_assert(iPic3D::kHaloMaxBatch >= nFieldsPerSpecies);
  const int speciesPerBatch =
      iPic3D::kHaloMaxBatch / nFieldsPerSpecies; // floor

  for (int isStart = 0; isStart < ns; isStart += speciesPerBatch) {
    const int isEnd = std::min(isStart + speciesPerBatch, ns);
    const int nsBatch = isEnd - isStart;
    const int nFields = nsBatch * nFieldsPerSpecies;

    // Gather device pointers for this chunk
    cudaSolverType* ptrs[iPic3D::kHaloMaxBatch];
    for (int is = 0; is < nsBatch; is++) {
      const auto fields = speciesMoments(isStart + is);
      std::copy(fields.begin(), fields.end(), ptrs + is * nFieldsPerSpecies);
    }

    // Sum shared nodes, fold physical faces, then copy the updated nodes.
    const auto exchangeMoments = [&](bool additive) {
      const auto geometry = additive ? halo::SharedNodes : halo::Nodes;
      gpuHalo_.exchange({ptrs, nFields, nxn, nyn, nzn, geometry.offsetZero(),
                         /*facesOnly=*/false, /*particle=*/true},
                        additive, solverStream_);
    };
    exchangeMoments(true);

#if defined(IPIC3D_GPU_CYCLE_DIAGNOSTICS)
    if (gpuCycleDiagnosticsStateCycle(cycle)) {
      // This is deliberately before boundary-density adjustment and the
      // copy-style halo: it isolates the additive ghost-to-shared operation.
      for (int is = isStart; is < isEnd; ++is)
        gpuDiagnosticReportSpeciesMoments("moments_after_additive_halo", cycle,
                                          is, solverStream_);
    }
#endif

    bc_.foldMoments(gpuHalo_.deviceFields(), nFields, solverStream_);
    exchangeMoments(false);
  }
}

// =========================================================================
//  gpuSetZeroDerivedMoments
// =========================================================================

void EMfields3D::gpuSetZeroDerivedMoments() {
  // gpuSumOverSpeciesJ() clears the total current when output requests it.
  // Jhat is cleared before accumulation. Interpolation and divergence
  // overwrite the interiors of rhoc and rhohat. Their exchanges refresh
  // the ghosts before smoothing and the Maxwell gradient, respectively.
  // Only rhon needs clearing before gpuSumOverSpecies accumulates it.
  d_rhon.setAll(0.0, solverStream_);
}

// =========================================================================
//  gpuNeutralizeOutflowLayer: neutral rhons on the outflow layers
// =========================================================================

void EMfields3D::gpuNeutralizeOutflowLayer() {
  bc_.neutralizeOutflow(d_rhons.devPtr(), d_qom, ns, solverStream_);
}

// =========================================================================
//  gpuCopyOutflowLayerMoments: J_s, P_s on the outflow layers
// =========================================================================

void EMfields3D::gpuCopyOutflowLayerMoments() {
  for (int is = 0; is < ns; is++) {
    const auto m = speciesMoments(is);
    for (int c = Moments::Jx; c < Moments::Count; c += 3)
      bc_.layers(LayerSet::OutflowMoments, m[c], m[c + 1], m[c + 2],
                 solverStream_);
  }
}

// =========================================================================
//  gpuSumOverSpecies: rhon = Σ_s rhons_s
// =========================================================================

void EMfields3D::gpuSumOverSpecies() {
  size_t nodeSize = _grid.sizes().nodes();
  for (int is = 0; is < ns; is++)
    gpuSum(d_rhon.devPtr(), d_rhons.speciesPtr(is), nodeSize, solverStream_);
}

// =========================================================================
//  gpuSumOverSpeciesJ: J = sum_s(J_s)
// =========================================================================

void EMfields3D::gpuSumOverSpeciesJ() {
  size_t nodeSize = _grid.sizes().nodes();

  d_Jx.setAll(0.0, solverStream_);
  d_Jy.setAll(0.0, solverStream_);
  d_Jz.setAll(0.0, solverStream_);

  for (int is = 0; is < ns; is++) {
    gpuSum3(d_Jx.devPtr(), d_Jxs.speciesPtr(is), d_Jy.devPtr(),
            d_Jys.speciesPtr(is), d_Jz.devPtr(), d_Jzs.speciesPtr(is), nodeSize,
            solverStream_);
  }
}

// =========================================================================
//  gpuInterpDensitiesN2C: rhoc = interp(rhon)
// =========================================================================

void EMfields3D::gpuInterpDensitiesN2C() {
  // the charge of the field solve: the conductor image, 0 on the face planes
  // (rhon keeps the folded face charge, the plasma's density)
  gpuInterpN2C(d_rhoc.devPtr(), d_rhon.devPtr(), nxc, nyc, nzc, solverStream_,
               bc_.imageWalls());
}

// =========================================================================
//  gpuConstantChargePlanet
// =========================================================================

void EMfields3D::gpuConstantChargePlanet() {
  // the nodes and values of the host ConstantChargePlanet
  for (int is = 0; is < ns; is++)
    gpuSetNodesKernel(d_rhons.speciesPtr(is), d_planetNodes_.devPtr(),
                      d_planetNodes_.size(), fixedChargeDensity(is),
                      solverStream_);
}

// =========================================================================
//  gpuPoissonImage (not used currently)
// =========================================================================

void EMfields3D::gpuPoissonImage(cudaSolverType* d_im, cudaSolverType* d_vec) {
  const Grid* grid = &get_grid();
  double _invdx = grid->get_invdx();
  double _invdy = grid->get_invdy();
  double _invdz = grid->get_invdz();

  // Krylov → physical (interior; the 7-point stencil reads only the face
  // ghosts, which the exchange or the face BCs set)
  gpuSolver2Phys1(d_poissonTemp.devPtr(), d_vec, nxc, nyc, nzc, solverStream_);

  // Communicate ghost cells (center box stencil)
  {
    cudaSolverType* const p[1] = {d_poissonTemp.devPtr()};
    exchangeAndFill(GhostSet::Phi, p, 1, true);
  }

  // Laplacian, written straight into the Krylov image
  gpuLapC2CToKrylov(d_im, d_poissonTemp.devPtr(), nxc, nyc, nzc,
                    _invdx * _invdx, _invdy * _invdy, _invdz * _invdz,
                    solverStream_);
}

// =========================================================================
//  Ghost rules of the communication-free 7-point operator (of
//  gpuPoissonImageLocal, not used currently)
//
//  The local operator is the Laplacian of gpuPoissonImage restricted to this
//  rank.  Beyond each face the value is factor × (adjacent interior cell),
//  chosen to match the real operator wherever that is known locally:
//    • a flat axis (EMfields3D::flatAxis: one cell, periodic onto this
//      rank): the real ghost is the cell itself, factor +1 on both faces,
//      so the axis contributes nothing (e.g. y of a 2D x-z run);
//    • otherwise the rule of GhostSet::Phi: -1 for its odd ghost (a perfect
//      conductor), 0 for its zero ghost (another physical face) and for a
//      neighbour face (the block-Jacobi zero-Dirichlet cut).
// =========================================================================

struct PoissonLocalGhostRules {
  int nCell[3];  // interior cells per direction on this rank
  int factor[6]; // ghost = factor * cell: Xleft, Xright, Yleft, Yright, ...
};

/** The communication-free 7-point -∇² on the packed interior cells (not
 *  used currently: the cleaning preconditioners use Lap27Op). */
[[maybe_unused]] static PoissonLocalOperator
poissonLocalOperator(const Grid* grid, const PoissonLocalGhostRules& r) {
  PoissonLocalOperator op;
  op.ni = r.nCell[0];
  op.nj = r.nCell[1];
  op.nk = r.nCell[2];
  op.invdx2 = grid->get_invdx() * grid->get_invdx();
  op.invdy2 = grid->get_invdy() * grid->get_invdy();
  op.invdz2 = grid->get_invdz() * grid->get_invdz();
  for (int f = 0; f < 6; f++)
    op.g[f] = r.factor[f];
  return op;
}

// =========================================================================
//  gpuPoissonImageLocal: -∇²·x (positive eigenvalues, NO communication)
//  The ghost layer is never read: gpuLapC2CLocalKernel applies the face
//  rules of PoissonLocalGhostRules instead.  Not used currently.
// =========================================================================

void EMfields3D::gpuPoissonImageLocal(cudaSolverType* d_im,
                                      cudaSolverType* d_vec) {
  const Grid* grid = &get_grid();
  double _invdx = grid->get_invdx();
  double _invdy = grid->get_invdy();
  double _invdz = grid->get_invdz();

  const int nPoisson = _grid.sizes().interiorCells();
  PoissonLocalGhostRules rules;
  const int nc[3] = {nxc, nyc, nzc};
  for (int f = 0; f < kFaces; f++) {
    rules.nCell[faceAxis(f)] = nc[faceAxis(f)] - 2;
    rules.factor[f] = flatAxis(faceAxis(f)) ? 1
                      : bc_.rule(GhostSet::Phi, 0, f).kind == GHOST_ODD_CELL
                          ? -1
                          : 0;
  }

  // Krylov → physical (interior only; no communication, ghosts unused)
  gpuSolver2Phys1(d_poissonTemp.devPtr(), d_vec, nxc, nyc, nzc, solverStream_);

  // Laplacian with the local face rules: d_poissonIm = ∇²·x (interior)
  gpuLapC2CLocalKernel(d_poissonIm.devPtr(), d_poissonTemp.devPtr(), nxc, nyc,
                       nzc, _invdx * _invdx, _invdy * _invdy, _invdz * _invdz,
                       rules.factor, solverStream_);

  // Physical → Krylov, then negate to get -∇²·x (positive eigenvalues)
  gpuPhys2Solver1(d_im, d_poissonIm.devPtr(), nxc, nyc, nzc, solverStream_);
  gpuScale(d_im, -1.0, nPoisson, solverStream_);
}

// =========================================================================
//  The cleaning solves (GPUCleaning.cuh): image, preconditioner and FGMRES
//  of the solve cleaning_ points to
// =========================================================================

template <EMfields3D::HaloMode M>
void EMfields3D::gpuCleaningImage(cudaSolverType* d_im, cudaSolverType* d_vec) {
  profiling::Range range(profiling::Region::CleaningImage);
  const CleaningSolve& s = *cleaning_;
  cudaSolverType* const f[1] = {s.buf->devPtr()};
  const int* e = bc_.extents(s.ghosts);
  // Unpack only the rows the image reads from f (it reads the others from
  // d_vec); the face planes of the div(B) rows take their rules here, before
  // the exchange carries them into the edge ghosts.  The ghosts of the set
  // follow the exchange: the conductor ghosts of phi are the image of the
  // iterate, and an edge ghost of a wall and a neighbour face reads the
  // exchanged row.
  gpuSolver2PhysLap27(f[0], d_vec, e[1], e[2], s.op, solverStream_, true);
  if constexpr (M == HaloMode::Overlap) {
    beginExchange(s.ghosts, f, 1);
    // the rows that read no ghost, while the exchange is in flight
    gpuLap27ToKrylov(d_im, f[0], d_vec, e[1], e[2], s.op, s.rows.interior,
                     solverStream_);
    endExchangeAndFill(s.ghosts, f, 1);
    gpuLap27ToKrylov(d_im, f[0], d_vec, e[1], e[2], s.op, s.rows.shells,
                     solverStream_);
  } else {
    exchangeAndFill(s.ghosts, f, 1);
    gpuLap27ToKrylov(d_im, f[0], d_vec, e[1], e[2], s.op, s.rows.all,
                     solverStream_);
  }
}

void EMfields3D::gpuCleaningPrecond(cudaSolverType* x, const cudaSolverType* b,
                                    cudaSolverType* y, cudaSolverType* z) {
  profiling::Range range(profiling::Region::Preconditioner);
  const CleaningSolve& s = *cleaning_;
  gpuChebyshevCleaning(x, b, s.op, s.cheb.min, s.cheb.max,
                       solver_.poissonChebMaxIter, y, z, solverStream_);
}

// The interval of the preconditioner (gpuChebyshevCleaning): the exact bounds
// of the local operator (lap27EigBounds), eigMin floored at eigMax /
// PoissonChebEigRatio, then the rescale factors.  The floor: on [eigMin,
// eigMax] the residual of the polynomial is about 1/cosh(2k sqrt(eigMin /
// eigMax)), so with the exact minimum of a large block it does almost
// nothing; with the floor it clusters the upper spectrum, and FGMRES takes the
// modes below it (Documentation/field-solver.md, "Solves of the ∇·E and ∇·B
// corrections").
EMfields3D::ChebBounds EMfields3D::cleaningChebBounds(const Lap27Op& op,
                                                      const char* label) {
  const Lap27Eig e = lap27EigBounds(op);
  double eigMin = e.min;
  if (solver_.poissonChebEigRatio > 0.0)
    eigMin = std::max(eigMin, e.max / solver_.poissonChebEigRatio);
  ChebBounds cb;
  cb.min = eigMin * solver_.poissonChebRescaleEigMin;
  cb.max = e.max * solver_.poissonChebRescaleEigMax;
  if (!(cb.min <= cb.max) ||
      (solver_.cleaningPreconditioned() && e.max > 0 &&
       (cb.min < 0 || !iPic3D::ChebyshevInterval(cb.min, cb.max).usable()))) {
    cerr << "ERROR: the " << label << " Chebyshev interval [" << cb.min << ", "
         << cb.max << "] is invalid, check PoissonChebRescaleEigMin "
         << "and PoissonChebRescaleEigMax" << endl;
    MPI_Abort(get_vct().getFieldComm(), EXIT_FAILURE);
    std::abort();
  }
  // the bounds differ between ranks (rows, physical faces): their range
  double range[4] = {eigMin, -eigMin, e.max, -e.max};
  MPI_Allreduce(MPI_IN_PLACE, range, 4, MPI_DOUBLE, MPI_MIN,
                get_vct().getFieldComm());
  if (get_vct().getCartesian_rank() == 0)
    printf("  [%s Chebyshev] exact eigenvalue bounds of the local operator "
           "(rows %d x %d x %d): min %.6g%s, max %.6g; eigMin floor "
           "eigMax/%g, rescaled [%.6g, %.6g]; over all ranks floored min in "
           "[%.6g, %.6g], max in [%.6g, %.6g]\n",
           label, op.ni, op.nj, op.nk, e.min,
           e.singular ? " (non-zero; singular)" : "", e.max,
           solver_.poissonChebEigRatio, cb.min, cb.max, range[0], -range[1],
           range[2], -range[3]);
  return cb;
}

bool EMfields3D::gpuCleaningSolve(CleaningSolve& s,
                                  cudaSolverType* const fields[3], int cycle) {
  const int n = (int)s.b.size();
  cudaSolverType* b = s.b.devPtr();
  gpuRemoveCleaningNullSpace(b, s.null);
  const bool master = get_vct().getCartesian_rank() == 0;
  const double norm = cleaningRhsNorm(s, fields);
  if (norm == 0.0) {
    if (master)
      cout << "*** DIVERGENCE CLEANING " << s.name
           << ": at round-off, skipped ***" << endl;
    return false;
  }
  const auto precondition = solver_.cleaningPreconditioned()
                                ? &EMfields3D::gpuCleaningPrecond
                                : nullptr;
  if (master)
    cout << "*** DIVERGENCE CLEANING " << s.name << " using FGMRES+"
         << (precondition ? "Chebyshev" : "identity") << " [GPU] ***" << endl;
  cleaning_ = &s;
  const auto image = s.rows.split
                         ? &EMfields3D::gpuCleaningImage<HaloMode::Overlap>
                         : &EMfields3D::gpuCleaningImage<HaloMode::Blocking>;
  const auto status = gpuKrylovSolve(s.x.devPtr(), n, b, solver_.cleaning,
                                     get_vct().getFieldComm(), image,
                                     precondition, s.label, &norm);
  if (!status.converged)
    checkSolverConverged(
        false, (std::string(s.name) + " cleaning FGMRES").c_str(), cycle);
  return true;
}

// The null space (CleaningNullSpace): per pass, the signed sums on the GPU,
// one copy to the host and one MPI_Allreduce, then the terms.  Two passes:
// the first leaves eps times the removed components, which can be most of
// what remains (a quiet start with a net charge and E = 0).
void EMfields3D::gpuRemoveCleaningNullSpace(cudaSolverType* d_b,
                                            const CleaningNullSpace& ns) {
  if (ns.nSums == 0)
    return;
  auto* lines = d_cleanLines_.devPtr();
  auto* host = h_cleanLines_.data();
  auto* global = cleanGlobal_.data();
  for (int pass = 0; pass < 2; pass++) {
    gpuCleaningNullSums(d_b, ns, lines, host, global, solverStream_);
    MPI_Allreduce(MPI_IN_PLACE, global, ns.globalSize,
                  mpiTypeOf<cudaSolverType>(), MPI_SUM,
                  get_vct().getFieldComm());
    // The next sums (or the final RHS norm) wait on this same stream
    // before the CPU can reuse the pinned coefficient slots.
    gpuCleaningNullSubtract_async(d_b, ns, global, lines, host, solverStream_);
  }
}

double EMfields3D::cleaningRhsNorm(const CleaningSolve& s,
                                   cudaSolverType* const fields[3]) {
  const bool electric = s.ghosts == GhostSet::Phi;
  const size_t length =
      electric ? _grid.sizes().nodes() : _grid.sizes().cells();
  const size_t count = 3 + (electric ? ns : 0);
  if (count + 1 > krylov_.reductionSlots) {
    cerr << "ERROR: cleaningRhsNorm takes at most "
         << krylov_.reductionSlots - 1 << " fields" << endl;
    MPI_Abort(get_vct().getFieldComm(), EXIT_FAILURE);
    std::abort();
  }
  // Slot 0 holds the projected RHS, then the three current field components
  // and, for Gauss' law, each species charge. Never cache swappable pointers.
  const size_t bytes = (count + 1) * sizeof(*d_blasScratch);
  cudaErrChk(cudaMemsetAsync(d_blasScratch, 0, bytes, solverStream_));
  gpuAddNorm2(s.b.devPtr(), s.b.size(), d_blasScratch, solverStream_);
  for (size_t f = 0; f < count; ++f) {
    const auto* data = f < 3 ? fields[f] : d_rhons.speciesPtr(f - 3);
    gpuAddNorm2(data, length, d_blasScratch + 1 + f, solverStream_);
  }
  auto* sums = h_gmresReduceLocal;
  cudaErrChk(cudaMemcpyAsync(sums, d_blasScratch, bytes, cudaMemcpyDeviceToHost,
                             solverStream_));
  cudaErrChk(cudaStreamSynchronize(solverStream_));
  const double invh2 = s.op.invh2[0] + s.op.invh2[1] + s.op.invh2[2];
  double norm2[2] = {sums[0], 0.0};
  for (size_t f = 0; f < count; ++f)
    norm2[1] += (f < 3 ? invh2 : FourPI * FourPI) * sums[1 + f];
  MPI_Allreduce(MPI_IN_PLACE, norm2, 2, MPI_DOUBLE, MPI_SUM,
                get_vct().getFieldComm());
  const double floor = 1e3 * std::numeric_limits<cudaSolverType>::epsilon();
  if (std::isfinite(norm2[0]) && norm2[0] <= floor * floor * norm2[1])
    return 0.0;
  return sqrt(norm2[0]);
}

void EMfields3D::gpuGaussResidual(cudaSolverType* residual,
                                  const cudaSolverType invd[3]) {
  gpuDivN2CRhoToKrylov(residual, d_Ex.devPtr(), d_Ey.devPtr(), d_Ez.devPtr(),
                       d_rhoc.devPtr(), -FourPI, nyn, nzn, invd, divE_.op,
                       solverStream_);
}

EMfields3D::FieldDiagnostics EMfields3D::getFieldDiagnostics() {
  // The Maxwell solve has finished. Reuse its cell and reduction scratch
  // while the CPU sums the energies of the same output cycle.
  gpuGaussResidual(d_divE_work.devPtr(), inverseSpacing(get_grid()).data());
  gpuNorm2_async(d_divE_work.devPtr(), _grid.sizes().interiorCells(),
                 d_blasScratch, h_gmresReduceLocal, solverStream_);
  double* const bulk = fieldSums_.data();
  double* const sums = bulk + ns;
  sums[0] = getLocalEenergy();
  sums[1] = getLocalBenergy();
  for (int s = 0; s < ns; ++s)
    bulk[s] = localBulkTerm(s);
  cudaErrChk(cudaStreamSynchronize(solverStream_));
  sums[2] = h_gmresReduceLocal[0];
  MPI_Allreduce(MPI_IN_PLACE, fieldSums_.data(), int(fieldSums_.size()),
                MPI_DOUBLE, MPI_SUM, get_vct().getFieldComm());
  for (int s = 0; s < ns; ++s)
    bulk[s] /= qom[s];

  // A rank can own fewer cells than its neighbours.
  const auto& col = get_col();
  const double cells = double(col.getNxc()) * col.getNyc() * col.getNzc();
  return {sums[0], sums[1], std::sqrt(sums[2] / cells), bulk};
}

// =========================================================================
//  gpuPoissonCorrection (div(E) cleaning)
// =========================================================================

void EMfields3D::gpuPoissonCorrection(int cycle) {
  if (!solver_.divE.due(cycle))
    return;
  profiling::Range range(profiling::Region::PoissonCorrection);

  const auto invd = inverseSpacing(get_grid());

  // b = divN2C(E) - 4π rho on the centres; a b at the round-off of div(E)
  // and of the species charge leaves nothing to clean
  gpuGaussResidual(divE_.b.devPtr(), invd.data());
  // Omit these source terms before the null-space projection.
  gpuSetNodesKernel(divE_.b.devPtr(), d_correctionMaskRows_.devPtr(),
                    d_correctionMaskRows_.size(), 0.0, solverStream_);
  cudaSolverType* const E[3] = {d_Ex.devPtr(), d_Ey.devPtr(), d_Ez.devPtr()};
  if (!gpuCleaningSolve(divE_, E, cycle)) {
    d_PHI.setAll(0.0, solverStream_); // no correction (phi is written out)
    return;
  }

  // phi on the centres with its ghosts (GhostSet::Phi), then
  // E -= gradC2N phi on the nodes
  cudaSolverType* const phi[1] = {d_PHI.devPtr()};
  gpuSolver2PhysLap27(d_PHI.devPtr(), divE_.x.devPtr(), nyc, nzc, divE_.op,
                      solverStream_);
  exchangeAndFill(GhostSet::Phi, phi, 1);
  gpuSubGradC2N(d_Ex.devPtr(), d_Ey.devPtr(), d_Ez.devPtr(), d_PHI.devPtr(),
                nxn, nyn, nzn, invd.data(), solverStream_);
  // The values of the identity rows: on a wall the correction leaves E_t at
  // round-off (the odd ghost cancels the tangential differences only to the
  // rounding of their sum), on an inflow face it changes E0.  Then the
  // boundary of E^n as after a solve (ghost nodes, open-face layers), which
  // gpuAdvanceE combines into that of E(n+1) (th < 1).
  bc_.rowValues(E, solverStream_);
  finishE(E, 3);
}

// =========================================================================
//  gpuApplyDivBCleaning (div(B) cleaning)
//
//  Faraday's law keeps divC2N(Bc) at round-off (divC2N∘curlN2C = 0), so the
//  cleaning removes what the boundary treatments of Bc create.  It projects
//  the cell B, the field Faraday's law advances: the node B is its
//  interpolation (gpuCalculateB interpolates after this), and a field without
//  divergence is left alone.  The GEM and ForceFree wall layers are the
//  exception: the case walls reset them (here their ghost layers; the GEM
//  node planes, LayerSet::CaseNodes, after the interpolation; the next
//  gpuMaxwellSource the cell layers of both; the next gpuCalculateB, after
//  Faraday's law, the cell layers of both).
// =========================================================================

void EMfields3D::gpuApplyDivBCleaning(int cycle) {
  profiling::Range range(profiling::Region::DivBCleaning);
  const auto invd = inverseSpacing(get_grid());

  // b = divC2N(Bc) on the nodes (0 on the face rows); at round-off, about
  // eps |Bc| / h, there is nothing to clean
  gpuDivC2NToKrylov(divB_.b.devPtr(), d_Bxc.devPtr(), d_Byc.devPtr(),
                    d_Bzc.devPtr(), nyc, nzc, invd.data(), divB_.op,
                    solverStream_);
  cudaSolverType* const Bc[3] = {d_Bxc.devPtr(), d_Byc.devPtr(),
                                 d_Bzc.devPtr()};
  if (!gpuCleaningSolve(divB_, Bc, cycle))
    return;

  // psi on the nodes with the face rules (Bc -= gradN2C psi reads no ghost
  // node), then the ghost cells as after Faraday's law: exchange and face
  // rules, the ghost layers of the open faces and of the case fixes (only
  // the ghosts, so that the cleaned layers reach the interpolation)
  gpuSolver2PhysLap27(d_PSI.devPtr(), divB_.x.devPtr(), nyn, nzn, divB_.op,
                      solverStream_);
  gpuSubGradN2C(d_Bxc.devPtr(), d_Byc.devPtr(), d_Bzc.devPtr(), d_PSI.devPtr(),
                nxc, nyc, nzc, invd.data(), solverStream_);
  // (GhostSet::BCell, and BCellWall with a case wall; the cleaning keeps B_n
  // of the wall cells, zero normal gradient of psi on a conductor, so the
  // conductor ghosts keep the wall value)
  exchangeAndFill(GhostSet::BCell, Bc, 3);
  bc_.fill(GhostSet::BCellWall, Bc, 3, solverStream_);
}
