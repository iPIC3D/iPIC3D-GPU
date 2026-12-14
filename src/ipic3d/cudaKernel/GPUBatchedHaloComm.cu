/**
 * @file GPUBatchedHaloComm.cu
 * @brief Batched GPU halo exchange: the 26 neighbour directions in one round.
 *
 * Every ghost box (6 faces, 12 edges, 8 corners) comes straight from the
 * neighbour across it.  The boxes for one neighbour rank travel as one
 * contiguous message for all batched fields; the receives are posted before
 * packing, then all sends, and one MPI_Waitall completes the exchange.
 * Along an axis that is periodic on one process the ghost boxes are copies
 * within the array.  The plans (HaloPlan) are built once, when the halo
 * buffers are allocated; an exchange selects one, and one pack, one unpack
 * and one self-copy launch move the boxes of all its fields.
 */

#include "GPUHaloComm.cuh" // HaloPlan
#include "GPUSolverMPITypes.h"
#include "MPIdata.h"
#include "SolverConfig.h"
#include "VCtopology3D.h"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

// =========================================================================
//  Helper: linear index into a flat (nx, ny, nz) row-major array
// =========================================================================
__device__ __forceinline__ int bidx3(int i, int j, int k, int ny, int nz) {
  return (i * ny + j) * nz + k;
}

static constexpr int HALO_BLOCK = 256; // copy and accumulation kernels

static inline int haloBlocks(int threads) {
  return 1 + (threads - 1) / HALO_BLOCK;
}

// =========================================================================
//  HALO BOX COPY: one launch packs (or unpacks) every box of every field
// =========================================================================

/** PACK: the send boxes into the send buffer, and the self copies; otherwise
 *  the receive buffer into the ghost boxes.  A block reads one box, the last
 *  one starting at or before blockIdx.x; blockIdx.y selects the field. */
template <bool PACK>
__global__ void
k_haloCopy(const HaloCopyTable t, cudaSolverType* __restrict__ buf,
           cudaSolverType* const* __restrict__ fields, int nFields) {
  int lo = 0, hi = t.boxes - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (t.box[mid].block <= (int)blockIdx.x)
      lo = mid;
    else
      hi = mid - 1;
  }
  const HaloBox& b = t.box[lo];
  const int e = ((int)blockIdx.x - b.block) * HALO_BLOCK + (int)threadIdx.x;
  if (e >= b.points)
    return;
  const int line = e / b.lk; // (i, j) line of the box, k = e - line lk
  const int i = line / b.lj;
  const int at = (i * t.ny + line - i * b.lj) * t.nz + e - line * b.lk;
  cudaSolverType* const f = fields[blockIdx.y];
  if constexpr (PACK) {
    if (b.self >= 0) {
      f[b.self + at] = f[b.field + at];
      return;
    }
  }
  const int m = b.message * nFields + (int)blockIdx.y * b.length + b.offset + e;
  if constexpr (PACK)
    buf[m] = f[b.field + at];
  else
    f[b.field + at] = buf[m];
}

template <bool PACK>
static void launchHaloCopy(const HaloCopyTable& t, cudaSolverType* buf,
                           cudaSolverType* const* fields, int nFields,
                           cudaStream_t stream) {
  if (t.boxes == 0)
    return;
  k_haloCopy<PACK><<<dim3(t.blocks, nFields), HALO_BLOCK, 0, stream>>>(
      t, buf, fields, nFields);
}

/** The device pointers of the batched fields, passed by value: the launch
 *  copies them, so the host table is free at once. */
struct HaloFieldPointers {
  cudaSolverType* p[iPic3D::kHaloMaxBatch];
};

/** One thread per field. */
__global__ void k_haloSetPointers(const HaloFieldPointers h,
                                  cudaSolverType** __restrict__ table) {
  table[threadIdx.x] = h.p[threadIdx.x];
}

// Faces and edges share the node layout. The field index is a separate
// grid dimension so even a large batch never multiplies a face size by
// the number of fields in a signed index.
struct AddGrid {
  int inner[3];
  int stride[3];

  __host__ __device__ int faceSize(int axis) const {
    return inner[slowAxis(axis)] * inner[fastAxis(axis)];
  }
};

template <int Axis>
__global__ void k_batchAddFace(cudaSolverType* const* __restrict__ fields,
                               AddGrid grid, bool high, bool low) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= grid.faceSize(Axis))
    return;
  constexpr int a = slowAxis(Axis), b = fastAxis(Axis);
  const int base = (p / grid.inner[b] + 1) * grid.stride[a] +
                   (p % grid.inner[b] + 1) * grid.stride[b];
  auto* line = fields[blockIdx.y] + base;
  const int step = grid.stride[Axis];
  const int last = grid.inner[Axis] * step;
  if (high)
    line[last] += line[last + step];
  if (low)
    line[step] += line[0];
}

template <int Axis>
__global__ void k_batchAddEdge(cudaSolverType* const* __restrict__ fields,
                               AddGrid grid, bool highA, bool lowA, bool highB,
                               bool lowB) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= grid.inner[Axis])
    return;
  auto* plane = fields[blockIdx.y] + (p + 1) * grid.stride[Axis];
  constexpr int a = slowAxis(Axis), b = fastAxis(Axis);
  const int da = grid.stride[a], db = grid.stride[b];
  const int lastA = grid.inner[a] * da, lastB = grid.inner[b] * db;
  if (highA && highB)
    plane[lastA + lastB] += plane[lastA + da + lastB + db];
  if (lowA && lowB)
    plane[da + db] += plane[0];
  if (lowA && highB)
    plane[da + lastB] += plane[lastB + db];
  if (highA && lowB)
    plane[lastA + db] += plane[lastA + da];
}

__global__ void k_batchAddCorner(cudaSolverType* const* __restrict__ fields,
                                 int nFields, int nx, int ny, int nz,
                                 bool hasXR, bool hasXL, bool hasYR, bool hasYL,
                                 bool hasZR, bool hasZL) {
  int f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f >= nFields)
    return;

  if (hasXR && hasYR && hasZR)
    fields[f][bidx3(nx - 2, ny - 2, nz - 2, ny, nz)] +=
        fields[f][bidx3(nx - 1, ny - 1, nz - 1, ny, nz)];
  if (hasXL && hasYR && hasZR)
    fields[f][bidx3(1, ny - 2, nz - 2, ny, nz)] +=
        fields[f][bidx3(0, ny - 1, nz - 1, ny, nz)];
  if (hasXR && hasYL && hasZR)
    fields[f][bidx3(nx - 2, 1, nz - 2, ny, nz)] +=
        fields[f][bidx3(nx - 1, 0, nz - 1, ny, nz)];
  if (hasXL && hasYL && hasZR)
    fields[f][bidx3(1, 1, nz - 2, ny, nz)] +=
        fields[f][bidx3(0, 0, nz - 1, ny, nz)];
  if (hasXR && hasYR && hasZL)
    fields[f][bidx3(nx - 2, ny - 2, 1, ny, nz)] +=
        fields[f][bidx3(nx - 1, ny - 1, 0, ny, nz)];
  if (hasXL && hasYR && hasZL)
    fields[f][bidx3(1, ny - 2, 1, ny, nz)] +=
        fields[f][bidx3(0, ny - 1, 0, ny, nz)];
  if (hasXR && hasYL && hasZL)
    fields[f][bidx3(nx - 2, 1, 1, ny, nz)] +=
        fields[f][bidx3(nx - 1, 0, 0, ny, nz)];
  if (hasXL && hasYL && hasZL)
    fields[f][bidx3(1, 1, 1, ny, nz)] += fields[f][bidx3(0, 0, 0, ny, nz)];
}

/** Add the ghosts of the faces, edges and corners with a neighbour (present:
 *  XL XR YL YR ZL ZR) into the nodes they share with it. */
static void launchHaloAdd(const bool present[kFaces],
                          cudaSolverType* const* fields, int nFields, int nx,
                          int ny, int nz, cudaStream_t stream) {
  const bool xl = present[FACE_XL], xr = present[FACE_XR];
  const bool yl = present[FACE_YL], yr = present[FACE_YR];
  const bool zl = present[FACE_ZL], zr = present[FACE_ZR];
  const AddGrid grid{{nx - 2, ny - 2, nz - 2}, {ny * nz, nz, 1}};
  const auto blocks = [nFields](int points) {
    return dim3(haloBlocks(points), nFields);
  };
  k_batchAddFace<0><<<blocks(grid.faceSize(0)), HALO_BLOCK, 0, stream>>>(
      fields, grid, xr, xl);
  k_batchAddFace<1><<<blocks(grid.faceSize(1)), HALO_BLOCK, 0, stream>>>(
      fields, grid, yr, yl);
  k_batchAddFace<2><<<blocks(grid.faceSize(2)), HALO_BLOCK, 0, stream>>>(
      fields, grid, zr, zl);
  k_batchAddEdge<2><<<blocks(grid.inner[2]), HALO_BLOCK, 0, stream>>>(
      fields, grid, xr, xl, yr, yl);
  k_batchAddEdge<1><<<blocks(grid.inner[1]), HALO_BLOCK, 0, stream>>>(
      fields, grid, xr, xl, zr, zl);
  k_batchAddEdge<0><<<blocks(grid.inner[0]), HALO_BLOCK, 0, stream>>>(
      fields, grid, yr, yl, zr, zl);
  k_batchAddCorner<<<haloBlocks(nFields), HALO_BLOCK, 0, stream>>>(
      fields, nFields, nx, ny, nz, xr, xl, yr, yl, zr, zl);
  cudaErrChk(cudaGetLastError());
}

// =========================================================================
//  EXCHANGE PLANS
//
//  Direction d = 9 (dx + 1) + 3 (dy + 1) + (dz + 1) holds the neighbour at
//  offset (dx, dy, dz) in the process grid, 13 = HALO_SELF this rank, and
//  26 - d is the opposite direction.  Along an axis with step s, the send box
//  of d is the point 1 + offset (s = -1), the points 1..n-2 (s = 0) or the
//  point n-2-offset (s = +1), and its ghost box the point 0, the points
//  1..n-2 or the point n-1.  The ghost boxes tile the ghost shell, and every
//  send box lies in the points 1..n-2, so the sends read no ghost and all
//  boxes travel in one round.  Along an axis with s = 0 the two ranks share
//  the coordinate, hence the extent n-2, also when the cells do not divide
//  evenly among the processes.
// =========================================================================

static constexpr char HALO_CONTEXT[] = "GPU batched-halo";
static constexpr int HALO_SELF = kHaloDirections / 2;
static constexpr int HALO_STRIDE[3] = {9, 3, 1}; // of a step along x, y, z
static constexpr int haloFaceIndex(int f) {
  return HALO_SELF + (faceHigh(f) ? 1 : -1) * HALO_STRIDE[faceAxis(f)];
}
// One tag: an exchange sends one message per neighbour pair and completes
// before the next one starts, and MPI keeps the order of the messages
// between two ranks
static constexpr int HALO_TAG = 2626;
static constexpr bool HALO_SEND[3] = {true, true, true};
static constexpr bool HALO_GHOST[3] = {false, false, false};

static inline int haloStep(int d, int axis) {
  return d / HALO_STRIDE[axis] % 3 - 1;
}

static inline bool haloFaceDirection(int d) {
  return std::abs(haloStep(d, 0)) + std::abs(haloStep(d, 1)) +
             std::abs(haloStep(d, 2)) ==
         1;
}

[[noreturn]] static void batchedHaloContractFailure(const char* reason) {
  std::fprintf(stderr, "%s contract failure: %s\n", HALO_CONTEXT, reason);
  MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  std::abort();
}

/** The neighbour rank of every direction on a Cartesian communicator:
 *  periodic axes wrap, a step beyond a non-periodic edge is MPI_PROC_NULL. */
static void haloNeighbors(MPI_Comm comm, int neighbor[kHaloDirections]) {
  int dims[3], periods[3], coords[3];
  MPIdata::checkMPI(comm, MPI_Cart_get(comm, 3, dims, periods, coords),
                    HALO_CONTEXT, "MPI_Cart_get");
  for (int d = 0; d < kHaloDirections; ++d) {
    int c[3];
    bool outside = false;
    for (int a = 0; a < 3; ++a) {
      c[a] = coords[a] + haloStep(d, a);
      if (c[a] < 0 || c[a] >= dims[a]) {
        if (periods[a])
          c[a] = (c[a] + dims[a]) % dims[a];
        else
          outside = true;
      }
    }
    neighbor[d] = MPI_PROC_NULL;
    if (!outside)
      MPIdata::checkMPI(comm, MPI_Cart_rank(comm, c, &neighbor[d]),
                        HALO_CONTEXT, "MPI_Cart_rank");
  }
}

/** Append a box of extents ext from the array index origin to t. */
static HaloBox& haloAddBox(HaloCopyTable& t, const int ext[3], int origin) {
  if (t.boxes >= kHaloMaxPeers)
    batchedHaloContractFailure("halo box table overflow");
  HaloBox& b = t.box[t.boxes++];
  b = HaloBox{};
  b.block = t.blocks;
  b.points = ext[0] * ext[1] * ext[2];
  b.lj = ext[1];
  b.lk = ext[2];
  b.field = origin;
  b.self = -1;
  t.blocks += haloBlocks(b.points);
  return b;
}

/** Builds the plan of one communicator, array geometry and extent. */
class HaloPlanBuilder {
public:
  HaloPlanBuilder(const int neighbor[kHaloDirections], int rank, const int n[3],
                  halo::Geometry geometry, bool faceOnly)
      : neighbor_(neighbor), geometry_(geometry), faceOnly_(faceOnly) {
    const int minExtent = 3 + geometry.offset;
    for (int a = 0; a < 3; ++a) {
      if (n[a] < minExtent)
        batchedHaloContractFailure("invalid canonical halo geometry");
      n_[a] = n[a];
      // periodic on one process: this rank on both sides
      selfAxis_[a] = neighbor[HALO_SELF - HALO_STRIDE[a]] == rank &&
                     neighbor[HALO_SELF + HALO_STRIDE[a]] == rank;
    }
    if ((size_t)n[0] * n[1] * n[2] > INT_MAX)
      batchedHaloContractFailure("halo array exceeds INT_MAX points");
  }

  HaloPlan build(MPI_Comm comm) const {
    HaloPlan plan;
    plan.comm = comm;
    for (int f = 0; f < kFaces; ++f)
      plan.present[f] = neighbor_[haloFaceIndex(f)] != MPI_PROC_NULL;
    for (HaloCopyTable* t : {&plan.pack, &plan.unpack, &plan.fill}) {
      t->ny = n_[1];
      t->nz = n_[2];
    }
    // one message per distinct remote neighbour, in the order of its first
    // direction
    for (int d = 0; d < kHaloDirections; ++d) {
      if (!sent(d) || hasPeer(plan, neighbor_[d]))
        continue;
      HaloPeer& peer = plan.peer[plan.peers++];
      peer.rank = neighbor_[d];
      peer.offset = plan.bufferPoints;
      peer.length = addMessage(plan.pack, peer, true);
      addMessage(plan.unpack, peer, false); // the same boxes and length
      if ((size_t)plan.bufferPoints + peer.length > INT_MAX)
        batchedHaloContractFailure("halo buffer exceeds INT_MAX");
      plan.bufferPoints += peer.length;
    }
    // A box with a step along a self axis is a copy within the array: along
    // the self axes from the send point of the opposite step, along the
    // other axes from the same ghost box.  With steps along self axes only
    // it reads interior points (pack launch); otherwise it reads the ghost
    // box of the direction without the self steps, which the unpack writes
    // (fill launch, after it).  No copy reads a ghost box that another copy
    // of its launch writes.
    for (int d = 0; d < kHaloDirections; ++d) {
      if (!exchanged(d) || !stepsAlong(d, true))
        continue;
      int ext[3];
      const int ghost = boxOrigin(d, HALO_GHOST, ext);
      const int source = boxOrigin(selfMirror(d), selfAxis_, ext);
      haloAddBox(stepsAlong(d, false) ? plan.fill : plan.pack, ext, source)
          .self = ghost;
    }
    return plan;
  }

private:
  const int* neighbor_; // indexed by direction
  int n_[3];
  halo::Geometry geometry_;
  bool faceOnly_;
  bool selfAxis_[3];

  /** d steps along a self axis (self) or along another axis (!self). */
  bool stepsAlong(int d, bool self) const {
    for (int a = 0; a < 3; ++a)
      if (selfAxis_[a] == self && haloStep(d, a) != 0)
        return true;
    return false;
  }
  /** The ghost box of d has a neighbour and belongs to the exchange. */
  bool exchanged(int d) const {
    return d != HALO_SELF && neighbor_[d] != MPI_PROC_NULL &&
           (!faceOnly_ || haloFaceDirection(d));
  }
  /** It travels over MPI: with no step along a self axis the neighbour is
   *  remote. */
  bool sent(int d) const { return exchanged(d) && !stepsAlong(d, true); }

  /** d with its steps along the self axes reversed. */
  int selfMirror(int d) const {
    for (int a = 0; a < 3; ++a)
      if (selfAxis_[a])
        d -= 2 * haloStep(d, a) * HALO_STRIDE[a];
    return d;
  }

  /** The box of d: along an axis with step -1 (+1) the send point 1 + offset
   *  (n-2-offset) where send[a], else the ghost point 0 (n-1); with step 0
   *  the points 1..n-2.  Sets its extents and returns its origin. */
  int boxOrigin(int d, const bool send[3], int ext[3]) const {
    int o[3];
    for (int a = 0; a < 3; ++a) {
      const int s = haloStep(d, a);
      ext[a] = s == 0 ? n_[a] - 2 : 1;
      o[a] = s == 0  ? 1
             : s < 0 ? (send[a] ? geometry_.lowSource() : 0)
                     : (send[a] ? geometry_.highSource(n_[a]) : n_[a] - 1);
    }
    return (o[0] * n_[1] + o[1]) * n_[2] + o[2];
  }

  static bool hasPeer(const HaloPlan& plan, int rank) {
    for (int p = 0; p < plan.peers; ++p)
      if (plan.peer[p].rank == rank)
        return true;
    return false;
  }

  /** Append the boxes of the message of peer to t, the send boxes (send) or
   *  the ghost boxes, at consecutive offsets; returns its length.  Both
   *  sides list the boxes in ascending direction of the sender: d on the
   *  send side, 26 - d on the receive side. */
  int addMessage(HaloCopyTable& t, const HaloPeer& peer, bool send) const {
    const int first = t.boxes;
    int length = 0;
    for (int i = 0; i < kHaloDirections; ++i) {
      const int d = send ? i : kHaloDirections - 1 - i;
      if (!sent(d) || neighbor_[d] != peer.rank)
        continue;
      int ext[3];
      const int origin = boxOrigin(d, send ? HALO_SEND : HALO_GHOST, ext);
      HaloBox& b = haloAddBox(t, ext, origin);
      b.message = peer.offset;
      b.offset = length;
      length += b.points;
    }
    for (int b = first; b < t.boxes; ++b)
      t.box[b].length = length;
    return length;
  }
};

void GPUHalo::allocate(const Grid& grid, const VirtualTopology3D& topology,
                       bool overlap) {
  if (fields_.devPtr())
    return;

  size_t points = 0;
  for (size_t g = 0; g < std::size(geometries); ++g)
    layouts_[g].n = geometries[g].extents(grid);
  for (bool particle : {false, true}) {
    const auto cart = topology.cartesian(particle);
    if (cart.comm == MPI_COMM_NULL)
      batchedHaloContractFailure("halo topology is not initialized");
    int neighbor[kHaloDirections];
    haloNeighbors(cart.comm, neighbor);
    for (int f = 0; f < kFaces; ++f)
      if (neighbor[haloFaceIndex(f)] != cart.neighbours[f])
        batchedHaloContractFailure("halo neighbours disagree with topology");
    for (size_t g = 0; g < std::size(geometries); ++g) {
      auto& layout = layouts_[g];
      for (bool facesOnly : {false, true}) {
        auto& plan = layout.plans[particle][facesOnly];
        plan = HaloPlanBuilder(neighbor, cart.rank, layout.n.data(),
                               geometries[g], facesOnly)
                   .build(cart.comm);
        points = std::max(points, static_cast<size_t>(plan.bufferPoints));
      }
    }
  }

  points *= iPic3D::kHaloMaxBatch;
  if (points > INT_MAX)
    batchedHaloContractFailure("halo messages exceed INT_MAX elements");

  // Keep the buffers local until all allocations and stream creation succeed.
  DeviceArray<cudaSolverType*> fields(iPic3D::kHaloMaxBatch);
  DeviceArray<cudaSolverType> send(points), recv(2 * points);
  haloStream_ = overlap ? createPriorityStream(StreamPriority::Halo) : nullptr;
  fields_ = std::move(fields);
  send_ = std::move(send);
  recv_ = std::move(recv);

  if (!haloStream_)
    return;
  for (auto& event : events_) {
    cudaEvent_t next;
    const auto status = cudaEventCreateWithFlags(&next, cudaEventDisableTiming);
    if (status != cudaSuccess) {
      (void)release();
      cudaErrChk(status);
    }
    event = next;
  }
}

cudaError_t GPUHalo::release() noexcept {
  if (!fields_.devPtr())
    return cudaSuccess;
  if (pending_.plan)
    batchedHaloContractFailure("freeing buffers during an active exchange");

  // Teardown must also work during rollback. Preserve the first failure
  // while releasing every handle, even after an asynchronous device error.
  cudaError_t status = cudaSuccess;
  const auto record = [&](cudaError_t result) {
    if (status == cudaSuccess)
      status = result;
  };
  // Wait for the last queued unpack before freeing its buffers.
  if (events_[BuffersReady])
    record(cudaEventSynchronize(events_[BuffersReady]));

  record(send_.clear());
  record(recv_.clear());
  recvSlot_ = 0;
  for (auto& event : events_)
    if (event)
      record(cudaEventDestroy(std::exchange(event, nullptr)));
  if (haloStream_)
    record(cudaStreamDestroy(std::exchange(haloStream_, nullptr)));
  record(fields_.clear());
  return status;
}

const HaloPlan& GPUHalo::select(const Batch& batch) const {
  if (!fields_.devPtr())
    batchedHaloContractFailure("halo buffers and plans are not initialized");
  if (pending_.plan)
    batchedHaloContractFailure("overlapping use of shared GPU halo buffers");
  if (!batch.fields)
    batchedHaloContractFailure("null halo field table");
  if (batch.count <= 0 || batch.count > iPic3D::kHaloMaxBatch)
    batchedHaloContractFailure("invalid halo field count");

  for (size_t g = 0; g < std::size(geometries); ++g) {
    const auto& layout = layouts_[g];
    if (batch.offsetZero == geometries[g].offsetZero() &&
        batch.nx == layout.n[0] && batch.ny == layout.n[1] &&
        batch.nz == layout.n[2])
      return layout.plans[batch.particle][batch.facesOnly];
  }
  batchedHaloContractFailure("exchange does not match a cached halo geometry");
}

// =========================================================================
//  ONE EXCHANGE ROUND: receives, pack, sends, one MPI_Waitall, unpack
// =========================================================================

cudaSolverType* GPUHalo::postReceives(const HaloPlan& plan, int nFields,
                                      MPI_Request* requests) {
  if (plan.peers == 0)
    return nullptr;
  cudaSolverType* const recv = recv_.devPtr() + recvSlot_ * send_.size();
  recvSlot_ ^= 1;
  for (int p = 0; p < plan.peers; ++p) {
    const HaloPeer& peer = plan.peer[p];
    const int error =
        MPI_Irecv(recv + (size_t)peer.offset * nFields, peer.length * nFields,
                  mpiTypeOf<cudaSolverType>(), peer.rank, HALO_TAG, plan.comm,
                  &requests[p]);
    MPIdata::checkMPI(plan.comm, error, HALO_CONTEXT, "MPI_Irecv");
  }
  return recv;
}

void GPUHalo::pack(const HaloPlan& plan, const Batch& batch,
                   cudaStream_t stream) {
  const int nFields = batch.count;
  HaloFieldPointers h;
  std::memcpy(h.p, batch.fields, nFields * sizeof(cudaSolverType*));
  k_haloSetPointers<<<1, nFields, 0, stream>>>(h, fields_.devPtr());
  launchHaloCopy<true>(plan.pack, send_.devPtr(), fields_.devPtr(), nFields,
                       stream);
  cudaErrChk(cudaGetLastError());
}

void GPUHalo::sendAndWait(const HaloPlan& plan, int nFields,
                          MPI_Request* requests) {
  if (plan.peers == 0)
    return;
  for (int p = 0; p < plan.peers; ++p) {
    const HaloPeer& peer = plan.peer[p];
    const int error =
        MPI_Isend(send_.devPtr() + (size_t)peer.offset * nFields,
                  peer.length * nFields, mpiTypeOf<cudaSolverType>(), peer.rank,
                  HALO_TAG, plan.comm, &requests[plan.peers + p]);
    MPIdata::checkMPI(plan.comm, error, HALO_CONTEXT, "MPI_Isend");
  }
  MPI_Status statuses[kHaloMaxRequests];
  MPIdata::waitAll(plan.comm, HALO_CONTEXT, 2 * plan.peers, requests, statuses);
  // a longer message fails in MPI; a shorter one would leave stale ghosts
  for (int p = 0; p < plan.peers; ++p) {
    int count = -1;
    const int error =
        MPI_Get_count(&statuses[p], mpiTypeOf<cudaSolverType>(), &count);
    MPIdata::checkMPI(plan.comm, error, HALO_CONTEXT, "MPI_Get_count");
    if (count != plan.peer[p].length * nFields)
      batchedHaloContractFailure("halo message shorter than its plan");
  }
}

void GPUHalo::unpack(const HaloPlan& plan, cudaSolverType* recv, int nFields,
                     cudaStream_t stream) {
  launchHaloCopy<false>(plan.unpack, recv, fields_.devPtr(), nFields, stream);
  // the fill holds self copies only, which the PACK variant runs
  launchHaloCopy<true>(plan.fill, nullptr, fields_.devPtr(), nFields, stream);
  cudaErrChk(cudaGetLastError());
}

void GPUHalo::exchange(const Batch& batch, bool additive, cudaStream_t stream) {
  const HaloPlan& plan = select(batch);
  const int nFields = batch.count;
  if (additive && (!batch.offsetZero || batch.facesOnly))
    batchedHaloContractFailure("additive exchange needs every box, offset 0");

  MPI_Request requests[kHaloMaxRequests];
  cudaSolverType* const recv = postReceives(plan, nFields, requests);
  // With the split exchange resources (HaloOverlap), this orders a blocking
  // exchange on an arbitrary CUDA stream after the final buffer consumer of
  // the preceding blocking or split exchange.
  if (events_[BuffersReady])
    cudaErrChk(cudaStreamWaitEvent(stream, events_[BuffersReady], 0));
  pack(plan, batch, stream);
  // CUDA-aware MPI may read the send buffer only once packed; without a
  // remote neighbour the exchange stays asynchronous
  if (plan.peers > 0)
    cudaErrChk(cudaStreamSynchronize(stream));
  sendAndWait(plan, nFields, requests);
  unpack(plan, recv, nFields, stream);
  // moments: the ghosts now hold the neighbours' values of the shared nodes
  if (additive)
    launchHaloAdd(plan.present, fields_.devPtr(), nFields, batch.nx, batch.ny,
                  batch.nz, stream);

  if (events_[BuffersReady])
    cudaErrChk(cudaEventRecord(events_[BuffersReady], stream));
}

// =========================================================================
//  Split exchange (HaloOverlap): receives and packing in Begin, sends,
//  completion and unpacking in End
// =========================================================================

void GPUHalo::begin(const Batch& batch, cudaStream_t computeStream) {
  const HaloPlan& plan = select(batch);
  if (!haloStream_)
    batchedHaloContractFailure("split halo stream/events are not initialized");

  pending_.plan = &plan;
  pending_.nFields = batch.count;
  pending_.computeStream = computeStream;
  // receives first: a neighbour that packs sooner can deliver at once
  pending_.recv = postReceives(plan, batch.count, pending_.requests);

  // Capture the producer tail before the caller queues dependency-free work.
  cudaErrChk(cudaEventRecord(events_[InputReady], computeStream));
  cudaErrChk(cudaStreamWaitEvent(haloStream_, events_[InputReady], 0));
  cudaErrChk(cudaStreamWaitEvent(haloStream_, events_[BuffersReady], 0));
  pack(plan, batch, haloStream_);
  // End waits at this exact point before CUDA-aware MPI reads send buffers.
  cudaErrChk(cudaEventRecord(events_[Packed], haloStream_));
}

void GPUHalo::end() {
  if (!pending_.plan)
    batchedHaloContractFailure("EndExchange without a matching BeginExchange");

  const HaloPlan& plan = *pending_.plan;
  const int nFields = pending_.nFields;
  if (plan.peers > 0)
    cudaErrChk(cudaEventSynchronize(events_[Packed]));
  sendAndWait(plan, nFields, pending_.requests);
  unpack(plan, pending_.recv, nFields, haloStream_);
  cudaErrChk(cudaEventRecord(events_[BuffersReady], haloStream_));
  cudaErrChk(
      cudaStreamWaitEvent(pending_.computeStream, events_[BuffersReady], 0));
  pending_.plan = nullptr;
}
