#ifndef PATCH_STATE_CUH
#define PATCH_STATE_CUH

#include "Collective.h"
#include "Grid3DCU.h"
#include "OpenFacePatches.h"
#include "RestartReader.h"
#include "VCtopology3D.h"
#include "arrayCUDA.cuh"

/** The patches that the rank holds of the selected faces (bit f: face f): the
 *  faces of the domain among them that the rank touches. */
template <class Layout>
Layout rankPatches(unsigned selected, const Collective& col,
                   const Grid3DCU& grid) {
  Layout layout;
  for (int f = 0; f < kFaces; f++)
    if ((selected >> f & 1) && grid.get_vct().neighbourP(f) == MPI_PROC_NULL)
      layout.faces |= 1 << f;
  if (layout.faces == 0)
    return layout;

  const int cellStart[] = {grid.getCellOffsetX(), grid.getCellOffsetY(),
                           grid.getCellOffsetZ()};
  const int cells[] = {grid.getNXC() - 2, grid.getNYC() - 2, grid.getNZC() - 2};
  const int domainCells[] = {col.getNxc(), col.getNyc(), col.getNzc()};
  for (int a = 0; a < 3; a++) {
    layout.cellStart[a] = cellStart[a];
    layout.cells[a] = cells[a];
    layout.boxStart[a] = col.openInflowLayerCells(2 * a);
    layout.boxPatches[a] =
        Layout::patchesOf(domainCells[a] - layout.boxStart[a] -
                          col.openInflowLayerCells(2 * a + 1));
    layout.patchStart[a] =
        Layout::patchOf(cellStart[a], layout.boxStart[a], layout.boxPatches[a]);
    layout.patches[a] =
        Layout::patchOf(cellStart[a] + cells[a] - 1, layout.boxStart[a],
                        layout.boxPatches[a]) -
        layout.patchStart[a] + 1;
  }
  return layout;
}

/** The state of a control with one value of each Field per patch of the rank:
 *  its device planes, the age of its means, its host copy and its record in
 *  the checkpoints. */
template <class Layout, const auto& CheckpointFields,
          const PatchRecordFormat& Format>
class PatchState {
  using Field = decltype(CheckpointFields.first);
  static_assert(CheckpointFields.size(1) == Format.planes);

public:
  Layout layout;
  PatchArrays<Field> arrays;
  int cycles = 0; ///< the cycles in the running means

  PatchState() = default;
  explicit PatchState(const Layout& patches) : layout(patches) {
    const int n = layout.count();
    if (!n)
      return;
    constexpr auto planes = std::size_t(Field::Count);
    storage_ = DeviceArray<double>::zeroed(planes * n);
    arrays = PatchArrays<Field>::view(storage_.devPtr(), n,
                                      {Field{}, Field(planes - 1)});
    // Room for any planes, pinned here so that no report stalls a cycle on it
    host_.resize(planes * n);
  }

  /** The rank has patches with this control. */
  bool active() const { return arrays.count > 0; }
  /** Return to the state after construction, from which profileMover replays
   *  a launch. */
  void reset(cudaStream_t stream) {
    storage_.setZero(stream);
    cycles = 0;
  }

  /** Copy planes to the host, and wait for the copy. */
  PatchArrays<Field> toHost(PatchFieldRange<Field> fields,
                            cudaStream_t stream) {
    if (!active())
      return {};
    cudaErrChk(cudaMemcpyAsync(host_.data(), arrays[fields.first],
                               fields.size(arrays.count) * sizeof(double),
                               cudaMemcpyDeviceToHost, stream));
    cudaErrChk(cudaStreamSynchronize(stream));
    return PatchArrays<Field>::view(host_.data(), arrays.count, fields);
  }

  /** Snapshot the checkpoint planes after the work queued on `stream`. */
  PatchRecord record(cudaStream_t stream) {
    if (!active())
      return {};
    const double* const first =
        toHost(CheckpointFields, stream)[CheckpointFields.first];
    return {&Format,
            patchLayoutInts(Format, layout, cycles),
            {first, first + CheckpointFields.size(arrays.count)}};
  }
  /** Restore the planes and the age of the means from the checkpoint
   *  of the restart, queued on `stream`.  False, and the fresh-run state, if
   *  it does not hold every patch of the rank (RestartReader::readPatches). */
  bool restore(const Collective& col, const VCtopology3D& topology,
               cudaStream_t stream) {
    if (!col.restartReader()->readPatches(&topology, Format, layout,
                                          host_.data(), cycles))
      return false;
    cudaErrChk(
        cudaMemcpyAsync(arrays[CheckpointFields.first], host_.data(),
                        CheckpointFields.size(arrays.count) * sizeof(double),
                        cudaMemcpyHostToDevice, stream));
    return true;
  }

private:
  DeviceArray<double> storage_;
  PinnedVector<double> host_;
};

#endif // PATCH_STATE_CUH
