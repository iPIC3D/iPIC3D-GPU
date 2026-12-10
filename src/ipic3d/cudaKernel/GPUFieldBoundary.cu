/**
 * @file GPUFieldBoundary.cu
 * @brief Kernels of the field boundary conditions (GPUFieldBoundary.cuh):
 *        ghost fill, boundary rows, layer operations, moment fold, the
 *        conductor wall values and the outflow faces.
 *
 * The face kernels are launch-bound (a face is a small fraction of a
 * subdomain), so each mechanism is one launch for all faces and all arrays
 * of a call.  Threads run along k on x and y faces (FaceSlabs), the
 * contiguous axis; on z faces the k-fastest layout makes the access strided.
 * Per-array ghost rules are in device memory. Each block of a layer kernel
 * handles one component.
 */

#include "GPUFieldBoundary.cuh"
#include "GPUPointLaunch.cuh"
#include "GPUStencils.cuh"

#include <algorithm>

using T = cudaSolverType;

namespace {

/** Threads per block of the face kernels: small blocks spread a plane over
 *  more SMs (a face-plane kernel measured as fast with 64 as with 2D
 *  blocks). */
constexpr int kFaceBlock = 64;

int blocks(int points) { return getGridSize(points, kFaceBlock); }

/** Array a (blockIdx.y) of a batch: an unrolled select, so that no kernel
 *  argument is indexed by a run-time value (no stack frame). */
__device__ __forceinline__ T* batchArray(const GhostBatch& b, int a) {
  T* p = nullptr;
#pragma unroll
  for (int x = 0; x < kGhostBatchMax; x++)
    if (x == a)
      p = b.p[x];
  return p;
}

/** Point t of the slabs: the coordinates (i, j, k); false past the last
 *  slab. */
__device__ __forceinline__ bool slabPoint(const FaceSlabs& s, int t, int& i,
                                          int& j, int& k) {
  if (t >= s.start[kFaces])
    return false;
  int f = 0;
#pragma unroll
  for (int g = 1; g < kFaces; ++g)
    f += t >= s.start[g];
  const int plane = s.plane[f], slowLo = s.slowLo[f], fastLo = s.fastLo[f];
  const int fastN = s.fastN[f], q = t - s.start[f];
  const int qs = q / fastN, qf = q - qs * fastN;
  // the plane along the face's axis, its slow and fast axes (slowAxis,
  // fastAxis) by selects
  const int a = faceAxis(f);
  i = a == 0 ? plane : slowLo + qs;
  j = a == 1 ? plane : (a == 0 ? slowLo + qs : fastLo + qf);
  k = a == 2 ? plane : fastLo + qf;
  return true;
}

// -------------------------------------------------------------------------
//  Ghost fill
// -------------------------------------------------------------------------

/** Single-source rules compose by adding their inward offsets and multiplying
 *  their signs. A zero face takes precedence at every edge and corner, as
 *  +0 (the plan fills a set with both zero and odd rules by expressions). */
__global__ void k_fillSingleSource(GhostBatch b,
                                   const KERNEL_CONSTANT FaceSlabs s) {
  int i, j, k;
  if (!slabPoint(s, blockIdx.x * blockDim.x + threadIdx.x, i, j, k))
    return;
  const auto* rules = b.rules[blockIdx.y % b.slots].face;
  const int at[] = {i, j, k};
  int from[3];
  bool odd = false, zero = false;
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    const bool low = (at[a] == 0) & s.active[2 * a];
    const bool high = (at[a] == s.n[a] - 1) & s.active[2 * a + 1];
    const auto& rule = rules[2 * a + int(high)];
    const int kind = rule.kind;
    odd ^= (low | high) & (kind == GHOST_ODD_CELL);
    zero |= (low | high) & (kind == GHOST_ZERO);
    from[a] = at[a] + (int(low) - int(high)) * rule.copy;
  }
  T* const arr = batchArray(b, blockIdx.y);
  const T value = arr[stencilIdx(from[0], from[1], from[2], s.n[1], s.n[2])];
  arr[stencilIdx(i, j, k, s.n[1], s.n[2])] =
      zero ? T(0) : (odd ? -value : value);
}

/** One ghost point of one array (blockIdx.y) per thread. */
__global__ void k_fillGhosts(GhostBatch b, const KERNEL_CONSTANT FaceSlabs s) {
  const int a = blockIdx.y;
  int i, j, k;
  if (!slabPoint(s, blockIdx.x * blockDim.x + threadIdx.x, i, j, k))
    return;
  T* const arr = batchArray(b, a);
  const auto& slot = b.rules[a % b.slots];
  const auto side = [](int coordinate, int extent) {
    return int(coordinate == 0) + 2 * int(coordinate == extent - 1);
  };
  const int region =
      side(i, s.n[0]) + 3 * side(j, s.n[1]) + 9 * side(k, s.n[2]);
  const auto& expr = slot.region[region];
  if (!expr.reads)
    return; // this slot keeps the point
  T values[2 * kGhostLeaves - 1];
  T result;
  // The byte counts bound short, variable-length lists; keep the two loops
  // rolled.
#pragma unroll 1
  for (int r = 0; r < expr.reads; ++r) {
    const auto& read = b.reads[expr.firstRead + r];
    const T* source = read.source ? read.source : arr;
    const int idx = i * read.stride[0] + j * read.stride[1] +
                    k * read.stride[2] + read.offset;
    values[r] = result = source[idx];
  }
#pragma unroll 1
  for (int d = 0; d < expr.differences; ++d) {
    const auto step = b.differences[expr.firstDifference + d];
    result = step.scale * values[step.lhs] - values[step.rhs];
    values[kGhostLeaves + d] = result;
  }
  arr[stencilIdx(i, j, k, s.n[1], s.n[2])] = result;
}

// -------------------------------------------------------------------------
//  Boundary rows
// -------------------------------------------------------------------------

/** The special faces holding node (i, j, k): inflow, and the axes of the
 *  conductor faces (bit e). */
__device__ __forceinline__ void rowFacesAt(const RowFaces& rf, int i, int j,
                                           int k, bool& inflow, int& cond) {
  inflow = false;
  cond = 0;
#pragma unroll
  for (int e = 0; e < 3; e++) {
    const int c = e == 0 ? i : (e == 1 ? j : k);
    const bool lo = c == 1, hi = c == rf.planes.n[e] - 2;
    inflow |= (lo & (rf.kind[2 * e] == ROW_INFLOW)) |
              (hi & (rf.kind[2 * e + 1] == ROW_INFLOW));
    const bool wall = (lo & (rf.kind[2 * e] == ROW_CONDUCTOR)) |
                      (hi & (rf.kind[2 * e + 1] == ROW_CONDUCTOR));
    cond |= int(wall) << e;
  }
}

/** Packed Krylov index of node (i, j, k) (layout of gpuPhys2Solver3). */
__device__ __forceinline__ int krylovNode(int i, int j, int k, int nyn,
                                          int nzn) {
  return ((i - 1) * (nyn - 2) + (j - 1)) * (nzn - 2) + (k - 1);
}

/** The identity rows (image = v) where an inflow face or a conductor face
 *  tangential to the component holds the node.  A conductor's normal row is
 *  the interior row the node kernel wrote, read through the conductor image
 *  (its ghosts): it is not touched. */
__global__ void k_boundaryImageRows(const KERNEL_CONSTANT RowFaces rf,
                                    T* __restrict__ im,
                                    const T* __restrict__ vx,
                                    const T* __restrict__ vy,
                                    const T* __restrict__ vz) {
  int i, j, k;
  if (!slabPoint(rf.planes, blockIdx.x * blockDim.x + threadIdx.x, i, j, k))
    return;
  bool inflow;
  int cond;
  rowFacesAt(rf, i, j, k, inflow, cond);
  const int nyn = rf.planes.n[1], nzn = rf.planes.n[2];
  const int idx = stencilIdx(i, j, k, nyn, nzn);
  T* const row = im + 3 * krylovNode(i, j, k, nyn, nzn);
  if (inflow || (cond & ~1) != 0)
    row[0] = vx[idx];
  if (inflow || (cond & ~2) != 0)
    row[1] = vy[idx];
  if (inflow || (cond & ~4) != 0)
    row[2] = vz[idx];
}

/** Face values of the node vector (ex, ey, ez): E0 on inflow faces (with
 *  kInflow), 0 on the remaining conductor tangential rows. */
template <bool kInflow>
__global__ void k_boundaryFaceValues(const KERNEL_CONSTANT RowFaces rf,
                                     T* __restrict__ ex, T* __restrict__ ey,
                                     T* __restrict__ ez) {
  int i, j, k;
  if (!slabPoint(rf.planes, blockIdx.x * blockDim.x + threadIdx.x, i, j, k))
    return;
  bool inflow;
  int cond;
  rowFacesAt(rf, i, j, k, inflow, cond);
  const int idx = stencilIdx(i, j, k, rf.planes.n[1], rf.planes.n[2]);
  T* const E[3] = {ex, ey, ez};
#pragma unroll
  for (int c = 0; c < 3; c++) {
    if (kInflow && inflow)
      E[c][idx] = rf.E0[c];
    else if ((cond & ~(1 << c)) != 0)
      E[c][idx] = 0.0;
  }
}

// -------------------------------------------------------------------------
//  Layer operations
// -------------------------------------------------------------------------

/** The three arrays of a layer operation. */
struct LayerFields {
  T* p[3];
};

/** Operation K of op on point t of its slab, for the component of the
 *  block row (blockIdx.y). */
template <int K>
__global__ void k_layerOp(const KERNEL_CONSTANT PlannedLayer op,
                          const KERNEL_CONSTANT LayerFields fields) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= op.points)
    return;
  const int outer = op.slabWidth.div(t);
  const int idx = t + op.first * op.stride.d + outer * op.gap;
  const int c = op.component[blockIdx.y];
  T* const field = fields.p[c];
  const T target = op.target[c];
  if constexpr (K == LAYER_SET) {
    field[idx] = target;
  } else {
    const int layer = op.stride.div(t - outer * op.slabWidth.d);
    if constexpr (K == LAYER_COPY) {
      field[idx] = field[idx + (op.ref - op.first - layer) * op.stride.d];
    } else {
      const T sal =
          (op.ascending ? layer : op.last - op.first - layer) * op.invLayers;
      field[idx] = field[idx] * sal + target * (1.0 - sal);
    }
  }
}

// -------------------------------------------------------------------------
//  Moment fold, wall values, outflow face
// -------------------------------------------------------------------------

/** 2 per active face whose node plane holds the point. */
__global__ void k_foldMoments(const KERNEL_CONSTANT FaceSlabs s,
                              T* const* __restrict__ ptrs) {
  int i, j, k;
  if (!slabPoint(s, blockIdx.x * blockDim.x + threadIdx.x, i, j, k))
    return;
  T factor = 1.0;
#pragma unroll
  for (int e = 0; e < 3; e++) {
    const int c = e == 0 ? i : (e == 1 ? j : k);
    const bool onFace = ((c == 1) & s.active[2 * e]) |
                        ((c == s.n[e] - 2) & s.active[2 * e + 1]);
    factor *= onFace ? 2.0 : 1.0;
  }
  ptrs[blockIdx.y][stencilIdx(i, j, k, s.n[1], s.n[2])] *= factor;
}

/** One cell (s, f) of the face plane per thread: the sum of the 4 face
 *  nodes of the cell face, halved (2 W). */
__global__ void k_conductorWallSum(T* __restrict__ sum,
                                   const T* __restrict__ Bn, int base,
                                   int strideSlow, int strideFast, int nFast,
                                   int points) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= points)
    return;
  const int s = t / nFast;
  const int n = base + s * strideSlow + (t - s * nFast) * strideFast;
  sum[t] = 0.5 * ((Bn[n] + Bn[n + strideSlow]) +
                  (Bn[n + strideFast] + Bn[n + strideSlow + strideFast]));
}

/** One thread per line along the layers' axis a: rescale the
 *  reference-plane species densities to a neutral pair and write them on
 *  every layer.  A line where one sign is missing is emptied, which is the
 *  only neutral choice left.  Thread t is the line (t / n[w], t % n[w]) of
 *  the two other axes u < w; stride[a] steps along the line. */
__global__ void k_neutralizeLayers(T* rhons, const T* qom, int ns, int first,
                                   int last, int ref, int nw, size_t strideA,
                                   size_t strideU, size_t strideW,
                                   size_t nodeSize, int lines) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= lines)
    return;
  const size_t line = (tid / nw) * strideU + (tid % nw) * strideW;
  const size_t refPoint = line + ref * strideA;
  T pos = 0, neg = 0;
  for (int is = 0; is < ns; is++) {
    T r = rhons[is * nodeSize + refPoint];
    const bool positive = qom[is] > 0;
    pos += positive ? r : T(0);
    neg -= positive ? T(0) : r;
  }
  T target = (T)0.5 * (pos + neg);
  bool both = pos > 0 && neg > 0;
  T scalePos = both ? target / pos : (T)0;
  T scaleNeg = both ? target / neg : (T)0;
  for (int is = 0; is < ns; is++) {
    T r = rhons[is * nodeSize + refPoint] * (qom[is] > 0 ? scalePos : scaleNeg);
    for (int i = first; i <= last; i++)
      rhons[is * nodeSize + line + i * strideA] = r;
  }
}

/** Copy one preselected row per grid.z slice; t runs along the row. */
__global__ void k_ghostRows(GhostBatch batch, int stride, int count, int dst0,
                            int src0, int dst1, int src1) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= count)
    return;
  T* const line = batchArray(batch, blockIdx.y) + t * stride;
  const int dst = blockIdx.z ? dst1 : dst0;
  const int src = blockIdx.z ? src1 : src0;
  line[dst] = line[src];
}

/** Slabs of the planes of the active faces: ghost planes (whole) or face
 *  node planes (interior). */
FaceSlabs makeSlabs(const int n[3], const bool active[kFaces], bool ghost) {
  FaceSlabs s;
  int lo[3], hi[3];
  for (int e = 0; e < 3; e++) {
    s.n[e] = n[e];
    lo[e] = ghost ? 0 : 1;
    hi[e] = ghost ? n[e] - 1 : n[e] - 2;
  }
  int count = 0;
  for (int f = 0; f < kFaces; f++) {
    const int a = faceAxis(f);
    s.active[f] = active[f];
    s.plane[f] =
        ghost ? (faceHigh(f) ? n[a] - 1 : 0) : (faceHigh(f) ? n[a] - 2 : 1);
    s.start[f] = count;
    s.fastN[f] = 1;
    if (active[f]) {
      const int slow = slowAxis(a), fast = fastAxis(a);
      s.slowLo[f] = lo[slow];
      s.fastLo[f] = lo[fast];
      const int ns = std::max(0, hi[slow] - lo[slow] + 1);
      const int nf = std::max(0, hi[fast] - lo[fast] + 1);
      s.fastN[f] = std::max(1, nf);
      count += ns * nf;
    }
    // the later axes leave out the planes of this axis's active faces
    if (faceHigh(f)) {
      if (active[f - 1])
        lo[a] = s.plane[f - 1] + 1;
      if (active[f])
        hi[a] = s.plane[f] - 1;
    }
  }
  s.start[kFaces] = count;
  return s;
}

} // namespace

// =========================================================================
//  Launchers
// =========================================================================

FaceSlabs ghostShell(const int n[3], const bool active[kFaces]) {
  return makeSlabs(n, active, true);
}

FaceSlabs nodePlanes(const int n[3], const bool active[kFaces]) {
  return makeSlabs(n, active, false);
}

void gpuFillGhosts(const GhostBatch& batch, const FaceSlabs& shell,
                   cudaStream_t stream, bool singleSource) {
  if (shell.count() == 0 || batch.n == 0)
    return;
  const dim3 grid(blocks(shell.count()), batch.n);
  if (singleSource)
    k_fillSingleSource<<<grid, kFaceBlock, 0, stream>>>(batch, shell);
  else
    k_fillGhosts<<<grid, kFaceBlock, 0, stream>>>(batch, shell);
  cudaErrChk(cudaGetLastError());
}

void gpuBoundaryImageRows(const RowFaces& rows, cudaSolverType* im,
                          const cudaSolverType* const v[3],
                          cudaStream_t stream) {
  if (rows.planes.count() == 0)
    return;
  k_boundaryImageRows<<<blocks(rows.planes.count()), kFaceBlock, 0, stream>>>(
      rows, im, v[0], v[1], v[2]);
  cudaErrChk(cudaGetLastError());
}

void gpuBoundaryFaceValues(const RowFaces& rows, cudaSolverType* const v[3],
                           bool inflow, cudaStream_t stream) {
  if (rows.planes.count() == 0)
    return;
  const auto launch = [&](auto kernel) {
    kernel<<<blocks(rows.planes.count()), kFaceBlock, 0, stream>>>(rows, v[0],
                                                                   v[1], v[2]);
  };
  if (inflow)
    launch(k_boundaryFaceValues<true>);
  else
    launch(k_boundaryFaceValues<false>);
  cudaErrChk(cudaGetLastError());
}

PlannedLayer::PlannedLayer(const LayerOp& op, const int n[3]) : LayerOp(op) {
  const int strides[] = {n[1] * n[2], n[2], 1};
  const int depth = last - first + 1;
  stride = FastDiv(strides[axis]);
  slabWidth = FastDiv(depth * stride.d);
  gap = (n[axis] - depth) * stride.d;
  points = depth * n[slowAxis(axis)] * n[fastAxis(axis)];
  for (int c = 0; c < 3; ++c)
    if (mask & (1 << c))
      component[components++] = c;
}

void gpuLayerOp(const PlannedLayer& op, cudaSolverType* X, cudaSolverType* Y,
                cudaSolverType* Z, cudaStream_t stream) {
  if (op.points <= 0 || !op.components)
    return;
  const auto launch = [&](auto kernel) {
    kernel<<<dim3(blocks(op.points), op.components), kFaceBlock, 0, stream>>>(
        op, LayerFields{{X, Y, Z}});
  };
  switch (op.kind) {
  case LAYER_BLEND:
    launch(k_layerOp<LAYER_BLEND>);
    break;
  case LAYER_SET:
    launch(k_layerOp<LAYER_SET>);
    break;
  default:
    launch(k_layerOp<LAYER_COPY>);
    break;
  }
  cudaErrChk(cudaGetLastError());
}

void gpuFoldMoments(const FaceSlabs& planes, cudaSolverType* const* d_ptrs,
                    int nFields, cudaStream_t stream) {
  if (planes.count() == 0 || nFields == 0)
    return;
  k_foldMoments<<<dim3(blocks(planes.count()), nFields), kFaceBlock, 0,
                  stream>>>(planes, d_ptrs);
  cudaErrChk(cudaGetLastError());
}

void gpuConductorWallSum(cudaSolverType* sum, const cudaSolverType* Bn,
                         const int nodes[3], int f, cudaStream_t stream) {
  const int dir = faceAxis(f);
  const int stride[3] = {nodes[1] * nodes[2], nodes[2], 1};
  const int slow = slowAxis(dir), fast = fastAxis(dir);
  const int nFast = nodes[fast] - 1; // cells along the fast axis
  const int points = (nodes[slow] - 1) * nFast;
  if (points <= 0)
    return;
  const int face = faceHigh(f) ? nodes[dir] - 2 : 1; // the face node plane
  k_conductorWallSum<<<blocks(points), kFaceBlock, 0, stream>>>(
      sum, Bn, face * stride[dir], stride[slow], stride[fast], nFast, points);
  cudaErrChk(cudaGetLastError());
}

void gpuNeutralizeLayers(cudaSolverType* rhons, const cudaSolverType* qom,
                         int ns, const LayerOp& op, const int n[3],
                         cudaStream_t stream) {
  // the two other axes, u < w
  const int a = op.axis, u = slowAxis(a), w = fastAxis(a);
  const size_t stride[3] = {(size_t)n[1] * n[2], (size_t)n[2], 1};
  const int lines = n[u] * n[w];
  if (lines <= 0 || op.last < op.first)
    return;
  k_neutralizeLayers<<<blocks(lines), kFaceBlock, 0, stream>>>(
      rhons, qom, ns, op.first, op.last, op.ref, n[w], stride[a], stride[u],
      stride[w], (size_t)n[0] * n[1] * n[2], lines);
  cudaErrChk(cudaGetLastError());
}

void gpuGhostRows(const GhostBatch& batch, const GhostRows& r,
                  cudaStream_t stream) {
  k_ghostRows<<<dim3(blocks(r.count), batch.n, r.rows), kFaceBlock, 0,
                stream>>>(batch, r.stride, r.count, r.dst[0], r.src[0],
                          r.dst[1], r.src[1]);
  cudaErrChk(cudaGetLastError());
}
