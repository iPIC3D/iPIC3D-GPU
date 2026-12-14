#ifndef GPU_HALO_COMM_CUH
#define GPU_HALO_COMM_CUH

/**
 * @file GPUHaloComm.cuh
 * @brief GPU-aware MPI halo communication for iPIC3D GPU field solver.
 *
 * Each exchange packs the selected faces, edges and corners into one
 * device message per remote rank. After exchange, exchangeAndFill applies
 * the physical boundary rules to cells and nodes.
 */

#include "BoundaryFaces.h"
#include "Com3DNonblk.h"
#include "arrayCUDA.cuh"
#include <iterator>
#include <mpi.h>

// =========================================================================
//  Halo exchange plan (GPUBatchedHaloComm.cu)
// =========================================================================

// Each axis has a negative, zero and positive step. The centre has no box.
inline constexpr int kHaloDirections = 3 * 3 * 3;
inline constexpr int kHaloMaxPeers = kHaloDirections - 1;
inline constexpr int kHaloMaxRequests = 2 * kHaloMaxPeers;

/** One box of a halo exchange in an (nx, ny, nz) array: li x lj x lk points
 *  from the linear index field, k fastest.  Pack copies the send box of a
 *  remote neighbour into the neighbour's message, unpack the message into
 *  the ghost box at field; point e of field f is element
 *  message * nFields + f * length + offset + e of the buffer.  A self copy
 *  (self >= 0, a ghost box along an axis periodic on one process) copies the
 *  box at field into the ghost box at self. */
struct HaloBox {
  int block;   // first block of the box in the launch
  int points;  // li * lj * lk
  int lj, lk;  // extents along j and k
  int field;   // origin: send box (pack), ghost box (unpack), source (self)
  int self;    // ghost box origin of a self copy, -1 for the buffer
  int message; // per-field offset of the neighbour's message in the buffer
  int length;  // per-field length of that message
  int offset;  // per-field offset of the box in that message
};

/** The boxes of one copy launch, passed by value: blockIdx.x walks the
 *  boxes, blockIdx.y the fields. */
struct HaloCopyTable {
  int boxes = 0;
  int blocks = 0;
  int ny = 0, nz = 0;
  HaloBox box[kHaloMaxPeers] = {};
};

/** A remote neighbour of an exchange: one message for all its boxes. */
struct HaloPeer {
  int rank = MPI_PROC_NULL;
  int offset = 0; // per-field offset of the message in the buffers
  int length = 0; // per-field length of the message
};

/** The exchange of one communicator, array geometry and extent, built once
 *  when the halo buffers are allocated. */
struct HaloPlan {
  MPI_Comm comm = MPI_COMM_NULL;
  bool present[kFaces] = {}; // face neighbours XL XR YL YR ZL ZR exist
  int peers = 0;             // distinct remote neighbours
  HaloPeer peer[kHaloMaxPeers] = {};
  int bufferPoints = 0; // per field: the length of all messages
  HaloCopyTable pack;   // remote send boxes, self copies of interior boxes
  HaloCopyTable unpack; // remote ghost boxes
  HaloCopyTable fill;   // self copies reading ghost boxes the unpack writes
};

// Own the plans, buffers and stream dependencies of one solver's exchanges.
// Resources are allocated independently of the rest of the GPU solver.
class GPUHalo {
public:
  GPUHalo() = default;
  size_t deviceBytes() const {
    return fields_.bytes() + send_.bytes() + recv_.bytes();
  }
  ~GPUHalo() { (void)release(); }
  GPUHalo(const GPUHalo&) = delete;
  GPUHalo& operator=(const GPUHalo&) = delete;

  struct Batch {
    cudaSolverType* const* fields;
    int count, nx, ny, nz;
    bool offsetZero, facesOnly, particle;
  };

  void allocate(const Grid& grid, const VirtualTopology3D& topology,
                bool overlap);
  [[nodiscard]] cudaError_t release() noexcept;
  void exchange(const Batch& batch, bool additive, cudaStream_t stream);
  void begin(const Batch& batch, cudaStream_t computeStream);
  void end();
  cudaSolverType* const* deviceFields() const { return fields_.devPtr(); }

private:
  // Build and look up plans with the same geometry order.
  static constexpr halo::Geometry geometries[] = {halo::Centers, halo::Nodes,
                                                  halo::SharedNodes};
  struct Layout {
    std::array<int, 3> n;
    HaloPlan plans[2][2]; // particle, faces only
  };
  Layout layouts_[std::size(geometries)] = {};

  const HaloPlan& select(const Batch& batch) const;
  cudaSolverType* postReceives(const HaloPlan& plan, int nFields,
                               MPI_Request* requests);
  void pack(const HaloPlan& plan, const Batch& batch, cudaStream_t stream);
  void sendAndWait(const HaloPlan& plan, int nFields, MPI_Request* requests);
  void unpack(const HaloPlan& plan, cudaSolverType* recv, int nFields,
              cudaStream_t stream);

  DeviceArray<cudaSolverType*> fields_;
  DeviceArray<cudaSolverType> send_;
  // Alternate receive buffers so the previous unpack may still be queued
  // when MPI starts writing the next batch.
  DeviceArray<cudaSolverType> recv_;
  int recvSlot_ = 0;

  // With overlap enabled, the halo stream packs and unpacks while the
  // compute stream works on the interior. A non-null plan marks a pending end.
  cudaStream_t haloStream_ = 0;
  enum Event { InputReady, Packed, BuffersReady, EventCount };
  cudaEvent_t events_[EventCount] = {};
  struct {
    const HaloPlan* plan = nullptr;
    int nFields = 0;
    cudaStream_t computeStream = 0;
    cudaSolverType* recv = nullptr;
    MPI_Request requests[kHaloMaxRequests]; // receives, then sends
  } pending_;
};

#endif // GPU_HALO_COMM_CUH
