/**
 * @file GPUHaloComm.cu
 * @brief Connect field boundary rules and solver streams to GPU halo batches.
 */

#include "EMfields3D.h"
#include "Profiler.h"

void EMfields3D::gpuAllocateHaloBuffers() {
  gpuHalo_.allocate(get_grid(), get_vct(), solver_.haloOverlap);
}

void EMfields3D::gpuFreeHaloBuffers() { cudaErrChk(gpuHalo_.release()); }

void EMfields3D::gpuBatchedHaloExchange(cudaSolverType* const* fields,
                                        int count, int nx, int ny, int nz,
                                        bool offsetZero, bool facesOnly,
                                        bool additive, bool particle,
                                        cudaStream_t stream) {
  gpuHalo_.exchange(
      {fields, count, nx, ny, nz, offsetZero, facesOnly, particle}, additive,
      stream);
}

void EMfields3D::gpuBatchedHaloBeginExchange(cudaSolverType* const* fields,
                                             int count, int nx, int ny, int nz,
                                             bool offsetZero, bool facesOnly,
                                             bool particle,
                                             cudaStream_t stream) {
  gpuHalo_.begin({fields, count, nx, ny, nz, offsetZero, facesOnly, particle},
                 stream);
}

void EMfields3D::gpuBatchedHaloEndExchange() { gpuHalo_.end(); }

namespace {
GPUHalo::Batch fieldBatch(const FieldBoundary& bc, GhostSet set,
                          cudaSolverType* const* fields, int count,
                          bool facesOnly) {
  const auto geometry = bc.setOnCells(set) ? halo::Centers : halo::Nodes;
  const auto* n = bc.extents(set);
  return {fields,    count,
          n[0],      n[1],
          n[2],      geometry.offsetZero(),
          facesOnly, bc.setParticle(set)};
}
} // namespace

void EMfields3D::exchangeAndFill(GhostSet s, cudaSolverType* const* p, int n,
                                 bool facesOnly) {
  profiling::Range range(profiling::Region::HaloExchange);
  gpuHalo_.exchange(fieldBatch(bc_, s, p, n, facesOnly), false, solverStream_);
  bc_.fill(s, p, n, solverStream_);
}

void EMfields3D::beginExchange(GhostSet s, cudaSolverType* const* p, int n,
                               bool facesOnly) {
  profiling::Range range(profiling::Region::HaloBegin);
  gpuHalo_.begin(fieldBatch(bc_, s, p, n, facesOnly), solverStream_);
}

void EMfields3D::endExchangeAndFill(GhostSet s, cudaSolverType* const* p,
                                    int n) {
  profiling::Range range(profiling::Region::HaloEnd);
  gpuHalo_.end();
  bc_.fill(s, p, n, solverStream_);
}

void EMfields3D::finishE(cudaSolverType* const* E, int n) {
  profiling::Range range(profiling::Region::FinishE);
  exchangeAndFill(GhostSet::ENode, E, n);
  for (int i = 0; i + 2 < n; i += 3)
    bc_.layers(LayerSet::E, E[i], E[i + 1], E[i + 2], solverStream_);
}
