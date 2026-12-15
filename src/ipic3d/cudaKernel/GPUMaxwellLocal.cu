/**
 * @file GPUMaxwellLocal.cu
 * @brief Fused CUDA kernels of the Maxwell image operator.
 *
 * Two kernels that together compute  A·E  on the interior nodes, both for
 * the full and the communication-free image:
 *
 *   k_maxwellLocalCenterOps  — fuses 3×gradN2C + divN2C  (center-level)
 *   k_maxwellLocalNodeFused  — fuses 3×divC2N + gradC2N + arithmetic
 *                               + Krylov packing          (node-level)
 *
 * Each launch covers a PointBox (3D launch) or a PointList (1D launch); the
 * images launch the PointLists of maxwellImageBoxes, for the whole and the
 * split operator.  The ghost cells the node kernel reads
 * are set by the caller (zero, or the halo exchange and face BCs).  Boundary
 * rows are written by the caller into the Krylov image afterwards.
 *
 * See GPUMaxwellLocal.cuh for API documentation.
 */

#include "GPUMaxwellLocal.cuh"
#include "GPUPointLaunch.cuh"
#include "GPUStencils.cuh" // stencilIdx, divN2CAt, imagePlanes

// =========================================================================
//  Kernel 1:  Fused center-level operations
//
//  Combines 3× gradN2C(Ex,Ey,Ez) + divN2C(Dx,Dy,Dz) into ONE kernel,
//  with the expressions of k_gradN2C and k_divN2C.
//  Each thread processes one center cell (i,j,k) of points.
//
//  Stencil: reads 8 corner nodes  (i..i+1) × (j..j+1) × (k..k+1)
//           for each of 6 input node arrays.
//  Output:  10 center-sized arrays.
// =========================================================================

template <typename Points>
__global__ void
k_maxwellLocalCenterOps(const KERNEL_CONSTANT MaxwellImageFields f,
                        ImageWalls walls, Points points) {
  int i, j, k;
  if (!pointOf(points, i, j, k))
    return;
  const int ci = stencilIdx(i, j, k, f.nyn - 1, f.nzn - 1);
#pragma unroll
  for (int c = 0; c < 3; ++c)
    gradN2CAt(f.E[c], i, j, k, f.nyn, f.nzn, f.q,
              f.cells[MaxwellCells::gradient(c, 0)][ci],
              f.cells[MaxwellCells::gradient(c, 1)][ci],
              f.cells[MaxwellCells::gradient(c, 2)][ci]);
  f.cells[MaxwellCells::divergence][ci] =
      divN2CAt(f.D[0], f.D[1], f.D[2], i, j, k, f.nyn, f.nzn, f.q,
               imagePlanes(walls, i, j, k));
}

// =========================================================================
//  Kernel 2:  Fused node-level operations + Krylov packing
//
//  Combines:
//    3× divC2N  (Laplacians from 9 center gradient arrays)
//    1× gradC2N (gradient of divD)
//    negate, subtract, scale(dt²), add D, add E
//    Krylov packing (directly into the Krylov vector)
//
//  Each thread processes one interior node (i,j,k) of points.
//
//  Stencil: reads 8 surrounding center cells (i-1..i) × (j-1..j) × (k-1..k)
//           for each of 10 center arrays (indexed by cell, see CellIndex),
//           plus 6 node values at (i,j,k).
//  Output:  3 interleaved doubles in the Krylov vector d_im.
//  kUnitK: cell.sk == 1 at compile time, so the k-1 cells are immediate
//  offsets of the k cells (cell.sk == 0 only along a flat z axis).
// =========================================================================

template <bool kUnitK, typename Points>
__global__ void
k_maxwellLocalNodeFused(cudaSolverType* __restrict__ d_im,
                        const KERNEL_CONSTANT MaxwellImageFields f,
                        cudaSolverType dt2, Points points, CellIndex cell) {
  int i, j, k;
  if (!pointOf(points, i, j, k))
    return;

  const int sk = kUnitK ? 1 : cell.sk;
  const int high = cell.base + i * cell.si + j * cell.sj + k * sk;
  const NodeCells cells(high, cell.si, cell.sj, sk);
  cudaSolverType gx, gy, gz;
  cells.gradient(f.cells[MaxwellCells::divergence], f.q, gx, gy, gz);
  const cudaSolverType gdiv[] = {gx, gy, gz};
  const int nidx = stencilIdx(i, j, k, f.nyn, f.nzn);
  const int row = krylovNode(i, j, k, f.nyn, f.nzn);
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const auto lap = cells.divergence<ZOrder::Gradient>(
        f.cells[MaxwellCells::gradient(c, 0)],
        f.cells[MaxwellCells::gradient(c, 1)],
        f.cells[MaxwellCells::gradient(c, 2)], f.q);
    d_im[3 * row + c] = dt2 * (-lap - gdiv[c]) + f.D[c][nidx] + f.E[c][nidx];
  }
}

// =========================================================================
//  Host wrappers
// =========================================================================

template <typename Points>
void gpuMaxwellLocalCenterOps(const MaxwellImageFields& fields,
                              const ImageWalls& walls, const Points& points,
                              cudaStream_t stream) {
  if (points.empty())
    return;
  const PointLaunch L = pointLaunch(points);
  k_maxwellLocalCenterOps<<<L.grid, L.block, 0, stream>>>(fields, walls,
                                                          points);
  cudaErrChk(cudaGetLastError());
}

template <typename Points>
void gpuMaxwellLocalNodeFused(cudaSolverType* d_im,
                              const MaxwellImageFields& fields,
                              cudaSolverType dt2, const Points& points,
                              const CellIndex& cell, cudaStream_t stream) {
  if (points.empty())
    return;
  const PointLaunch L = pointLaunch(points);
  if (cell.sk == 1)
    k_maxwellLocalNodeFused<true>
        <<<L.grid, L.block, 0, stream>>>(d_im, fields, dt2, points, cell);
  else
    k_maxwellLocalNodeFused<false>
        <<<L.grid, L.block, 0, stream>>>(d_im, fields, dt2, points, cell);
  cudaErrChk(cudaGetLastError());
}

template void gpuMaxwellLocalCenterOps<PointBox>(const MaxwellImageFields&,
                                                 const ImageWalls&,
                                                 const PointBox&, cudaStream_t);
template void gpuMaxwellLocalCenterOps<PointList>(const MaxwellImageFields&,
                                                  const ImageWalls&,
                                                  const PointList&,
                                                  cudaStream_t);
template void
gpuMaxwellLocalNodeFused<PointBox>(cudaSolverType*, const MaxwellImageFields&,
                                   cudaSolverType, const PointBox&,
                                   const CellIndex&, cudaStream_t);
template void
gpuMaxwellLocalNodeFused<PointList>(cudaSolverType*, const MaxwellImageFields&,
                                    cudaSolverType, const PointList&,
                                    const CellIndex&, cudaStream_t);

// =========================================================================
//  Launch sets
// =========================================================================

MaxwellImageBoxes maxwellImageBoxes(const int nCell[3], const int cellStart[3],
                                    const int cellEnd[3], const bool flat[3],
                                    bool overlap) {
  MaxwellImageBoxes b{};
  int nc[3], nn[3];
  PointSpan mudot[3], cells[3], nodes[3];
  for (int a = 0; a < 3; a++) {
    nc[a] = nCell[a];
    nn[a] = nCell[a] + 1;
    mudot[a] = pointRange(1, nn[a] - 2);
    cells[a] = pointRange(cellStart[a], cellEnd[a]);
    nodes[a] = pointRange(1, nn[a] - 2);
  }
  const PointBox mudotBox = {mudot[0], mudot[1], mudot[2]};
  const PointBox cellBox = {cells[0], cells[1], cells[2]};
  const PointBox nodeBox = {nodes[0], nodes[1], nodes[2]};
  b.mudot = pointList(&mudotBox, 1);
  b.cells = pointList(&cellBox, 1);
  b.nodes = pointList(&nodeBox, 1);
  const int stride[3] = {nc[1] * nc[2], nc[2], 1};
  b.cellIndex = {0, stride[0], stride[1], stride[2]};
  if (!overlap)
    return b;

  int nSplit = 0;
  for (int a = 0; a < 3; a++) {
    if (flat[a])
      continue;
    if (nc[a] - 2 < 3)
      return b;
    nSplit++;
  }
  if (nSplit == 0)
    return b;
  b.split = true;

  // a flat axis reads its single cell (index 1) for both neighbours
  int base = 0, s[3];
  for (int a = 0; a < 3; a++) {
    s[a] = flat[a] ? 0 : stride[a];
    base += flat[a] ? stride[a] : 0;
  }
  b.splitCellIndex = {base, s[0], s[1], s[2]};

  PointSpan mudotIn[3], cellIn[3], nodeIn[3], mudotSh[3], cellSh[3], nodeSh[3];
  for (int a = 0; a < 3; a++) {
    if (flat[a]) {
      mudotIn[a] = mudot[a];
      cellIn[a] = cells[a];
      nodeIn[a] = nodes[a];
      continue;
    }
    mudotIn[a] = pointRange(3, nn[a] - 4);
    cellIn[a] = pointRange(2, nc[a] - 3);
    nodeIn[a] = pointRange(2, nn[a] - 3);
    mudotSh[a] = pointRuns(1, 2, nn[a] - 3, nn[a] - 2);
    cellSh[a] = pointRuns(cellStart[a], 1, nc[a] - 2, cellEnd[a]);
    nodeSh[a] = pointRuns(1, 1, nn[a] - 2, nn[a] - 2);
  }
  const PointBox mudotInBox = {mudotIn[0], mudotIn[1], mudotIn[2]};
  const PointBox cellInBox = {cellIn[0], cellIn[1], cellIn[2]};
  const PointBox nodeInBox = {nodeIn[0], nodeIn[1], nodeIn[2]};
  b.nodeInterior = pointList(&nodeInBox, 1);

  // shell of split axis a: interior along the split axes before it, the
  // whole range along the others; the shells of a stage form one list
  PointBox mudotShell[3], cellShell[3], nodeShell[3];
  int nShell = 0;
  for (int a = 0; a < 3; a++) {
    if (flat[a])
      continue;
    PointSpan m[3], c[3], n[3];
    for (int d = 0; d < 3; d++) {
      const bool before = d < a && !flat[d];
      m[d] = d == a ? mudotSh[d] : before ? mudotIn[d] : mudot[d];
      c[d] = d == a ? cellSh[d] : before ? cellIn[d] : cells[d];
      n[d] = d == a ? nodeSh[d] : before ? nodeIn[d] : nodes[d];
    }
    mudotShell[nShell] = {m[0], m[1], m[2]};
    cellShell[nShell] = {c[0], c[1], c[2]};
    nodeShell[nShell] = {n[0], n[1], n[2]};
    nShell++;
  }
  b.nodeShells = pointList(nodeShell, nShell);

  // The exchange copies the cell of a flat axis into its ghosts for every
  // cell of the other axes: D and the cell arrays are then computed whole
  // before it starts, and only the image is split.
  if (flat[0] || flat[1] || flat[2]) {
    b.mudotShells = pointList(&mudotBox, 1);
    b.cellShells = pointList(&cellBox, 1);
  } else {
    b.mudotShells = pointList(mudotShell, nShell);
    b.cellShells = pointList(cellShell, nShell);
    b.mudotInterior = pointList(&mudotInBox, 1);
    b.cellInterior = pointList(&cellInBox, 1);
  }
  return b;
}
