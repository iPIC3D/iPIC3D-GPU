#ifndef OPEN_FACE_PATCHES_H
#define OPEN_FACE_PATCHES_H

/**
 * @file OpenFacePatches.h
 * @brief What the controls with one state per patch of an open face share
 * (the sheath of the open-inflow faces, OpenFaceSheath.h, and the neutral
 * bands of the open outflow faces, OpenFaceNeutralBand.h): the patches of the
 * faces of a rank (FacePatches), the device arrays of the state (PatchArrays),
 * its running means (runningMean), and its record in a checkpoint
 * (PatchRecordFormat, PatchRecord).  The kernels, the solver, the checkpoint
 * writers and the restart reader share them.
 */

#include "BoundaryFaces.h" // kFaces, faceAxis, slowAxis, fastAxis
#include "cudaTypeDef.cuh" // __host__, __device__

#include <array>
#include <climits>
#include <cstddef>
#include <iterator>
#include <math.h>
#include <type_traits>
#include <vector>

// =========================================================================
//  Patches
// =========================================================================

/**
 * @brief The patches of kPatchCells x kPatchCells face cells, on the faces of
 * a rank that have a control.
 *
 * Along each axis the patches are those of the domain (patchOf, with boxStart
 * and boxPatches), whatever the ranks: the rank, which holds the cells
 * cellStart ... cellStart + cells - 1, holds the patches patchStart ...
 * patchStart + patches - 1.  Face f (bit f of faces) has the patches of its
 * two axes b < c, and its patch (p_b, p_c) of the rank is one entry of the
 * state arrays (entry), the faces in Face order.
 */
template <int kPatchCells> struct FacePatches {
  // Extra domain-wide masks needed to identify the controlled cells on
  // restart. The sheath uses all face cells, including those in layers.
  static constexpr std::array<int, 0> boundaryMasks{};
  int faces = 0; ///< bit f: face f of the rank has the control
  int cellStart[3] = {};
  int cells[3] = {};
  int boxStart[3] = {};
  int boxPatches[3] = {1, 1, 1};
  int patchStart[3] = {};
  int patches[3] = {};

  /** The patch, along one axis, of cell `cell` of the domain.  The patches
   *  cover the cells of the box, kPatchCells each from `boxStart` (the cells
   *  of an open-inflow layer at the low face of the axis, or 0); the last of
   *  the `boxPatches` takes the cells left over.  A cell of a layer counts
   *  for the patch next to it. */
  __host__ __device__ static int patchOf(int cell, int boxStart,
                                         int boxPatches) {
    const int patch = (cell > boxStart ? cell - boxStart : 0) / kPatchCells;
    return patch < boxPatches ? patch : boxPatches - 1;
  }
  /** The patches of a box of `interior` cells between the layers. */
  static int patchesOf(int interior) {
    return interior < kPatchCells ? 1 : interior / kPatchCells;
  }
  /** The rank's cell along axis a that holds a point `at` cells from the
   *  start of the rank; for a point beyond the rank, its nearest cell. */
  __host__ __device__ int cellAt(int a, double at) const {
    // a maximum, then a minimum: one instruction each
    const int cell = int(floor(at)), inside = cell > 0 ? cell : 0;
    const int last = cells[a] - 1;
    return inside < last ? inside : last;
  }
  /** The rank's patch along axis a that holds its cell `cell` (0 ...
   *  cells[a] - 1). */
  __host__ __device__ int localPatch(int a, int cell) const {
    return patchOf(cellStart[a] + cell, boxStart[a], boxPatches[a]) -
           patchStart[a];
  }

  /** The patches of the rank on face f (0 without the control). */
  int facePatches(int f) const {
    if (!((faces >> f) & 1))
      return 0;
    const int a = faceAxis(f);
    // The two axes other than a.  Not patches[slowAxis(a)]: summed in the
    // loop of first(), that index crashes the vectorizer of nvc++ 26.5.
    return patches[(a + 1) % 3] * patches[(a + 2) % 3];
  }
  /** The entry of the first patch of face f in the state arrays (a sum over
   *  the faces before it: the kernels read a table of it). */
  int first(int f) const {
    int entry = 0;
    for (int g = 0; g < f; ++g)
      entry += facePatches(g);
    return entry;
  }
  /** The entry in the state arrays of patch (pb, pc) of the rank on face f,
   *  along the face's axes b < c, from the face's first entry (first(f), or
   *  the kernels' table): the one rule of the kernels and of the restart,
   *  which the checkpoints store. */
  __host__ __device__ int entry(int faceFirst, int f, int pb, int pc) const {
    return faceFirst + pb + pc * patches[slowAxis(faceAxis(f))];
  }
  /** The patches of the rank. */
  int count() const { return first(kFaces); }
  /** The cells [begin, end) of the rank in patch k of the domain along axis
   *  a (empty if the rank has none): the first and the last patch also take
   *  the layer cells beyond them. */
  __host__ __device__ void patchCells(int /*face*/, int a, int k, int& begin,
                                      int& end) const {
    const int low = k == 0 ? INT_MIN : boxStart[a] + k * kPatchCells;
    const int high =
        k == boxPatches[a] - 1 ? INT_MAX : boxStart[a] + (k + 1) * kPatchCells;
    begin = low > cellStart[a] ? low : cellStart[a];
    end = high < cellStart[a] + cells[a] ? high : cellStart[a] + cells[a];
  }
};

// =========================================================================
//  State
// =========================================================================

/** Contiguous planes of a state in a packed, field-major buffer, including
 *  both ends.  Field: an enum of the planes, in memory order, that ends with
 *  Count. */
template <class Field> struct PatchFieldRange {
  Field first, last;

  constexpr std::size_t offset(Field field, std::size_t patches) const {
    return (static_cast<std::size_t>(field) - static_cast<std::size_t>(first)) *
           patches;
  }
  constexpr std::size_t size(std::size_t patches) const {
    return offset(last, patches) + patches;
  }
};

/** Pointers into a packed buffer, resolved on the host. A kernel's named
 *  field access is a fixed offset in its launch parameters. */
template <class Field> struct PatchArrays {
  double* planes[static_cast<std::size_t>(Field::Count)] = {};
  int count = 0;

  static PatchArrays view(double* data, int count,
                          PatchFieldRange<Field> fields) {
    PatchArrays result;
    result.count = count;
    for (auto i = std::size_t(fields.first); i <= std::size_t(fields.last); ++i)
      result.planes[i] = data + fields.offset(Field(i), count);
    return result;
  }

  __host__ __device__ double* operator[](Field field) const {
    return planes[static_cast<std::size_t>(field)];
  }
};

/** The mean of a quantity of each cycle after one more value: the plain mean
 *  of the first 1 / weight cycles, then the running mean.
 *  @param cycles The cycles already in the mean. */
__host__ __device__ inline double runningMean(double mean, double value,
                                              int cycles, double weight) {
  return mean + fmax(weight, 1.0 / (cycles + 1)) * (value - mean);
}

// =========================================================================
//  Checkpoints
// =========================================================================

/** How a control stores its state in a checkpoint rank file: the dataset of
 *  its layout (patchLayoutInts) and that of `planes` values per patch, plane
 *  after plane. */
struct PatchRecordFormat {
  const char* layoutName;
  const char* stateName;
  int version; ///< the last value of the layout dataset
  int planes;
  int meanPlane; ///< index of the nonnegative running mean in the record
  /** Bit p: plane p is a level, which a remap averages over the face cells of
   *  a patch.  The other planes are sums over a patch, which its cells
   *  share. */
  unsigned levels;
  /** The cycles after which means of different ages count as alike. */
  int settleCycles;
  /** The planes before those of today in a record without a version; -1: no
   *  such record exists. */
  int legacyPlanes;
};

/** The state of a rank in its checkpoint file.  Without patches the layout is
 *  empty, and nothing is written. */
struct PatchRecord {
  const PatchRecordFormat* format;
  std::vector<int> layout;
  std::vector<double> state;
};
using PatchRecords = std::array<PatchRecord, 2>; // sheath, neutral bands

/** Order in the layout dataset after the cycle count and the face mask.  Each
 *  member is one three-axis group.  Packing and unpacking traverse this same
 *  table. */
template <class Layout>
inline constexpr std::array kPatchLayoutGroups{
    &Layout::cellStart,  &Layout::cells,      &Layout::boxStart,
    &Layout::boxPatches, &Layout::patchStart, &Layout::patches};
/** The fixed part of the layout, before any boundary masks and version. */
template <class Layout>
inline constexpr std::size_t kPatchLayoutInts =
    2 +
    kPatchLayoutGroups<Layout>.size() * std::extent_v<decltype(Layout::cells)>;

template <class Layout>
std::vector<int> patchLayoutInts(const PatchRecordFormat& format,
                                 const Layout& layout, int cycles) {
  std::vector<int> ints;
  ints.reserve(kPatchLayoutInts<Layout> + layout.boundaryMasks.size() + 1);
  ints.push_back(cycles);
  ints.push_back(layout.faces);
  for (auto member : kPatchLayoutGroups<Layout>) {
    const auto& group = layout.*member;
    ints.insert(ints.end(), std::begin(group), std::end(group));
  }
  for (int mask : layout.boundaryMasks)
    ints.push_back(mask);
  ints.push_back(format.version);
  return ints;
}

/** Read a stored layout.  The boundary masks of `layout` stay as they are: the
 *  restart compares them with the stored ones.
 *  @param skipped Out: the planes before those of today in the state. */
template <class Layout>
bool patchLayoutFromInts(const PatchRecordFormat& format,
                         const std::vector<int>& ints, Layout& layout,
                         int& cycles, int& skipped) {
  if (ints.size() == kPatchLayoutInts<Layout> && format.legacyPlanes >= 0)
    skipped = format.legacyPlanes;
  else if (ints.size() ==
               kPatchLayoutInts<Layout> + layout.boundaryMasks.size() + 1 &&
           ints.back() == format.version)
    skipped = 0;
  else
    return false;
  auto next = ints.begin();
  cycles = *next++;
  layout.faces = *next++;
  if (cycles < 0 || layout.faces <= 0 || layout.faces >= (1 << kFaces))
    return false;
  for (auto member : kPatchLayoutGroups<Layout>)
    for (int& cell : layout.*member)
      cell = *next++;
  // Validate the stored extents before using them as strides or indices.
  for (int a = 0; a < 3; ++a)
    if (layout.cells[a] <= 0 || layout.cellStart[a] < 0 ||
        layout.cellStart[a] > INT_MAX - layout.cells[a] ||
        layout.boxStart[a] < 0 || layout.boxPatches[a] <= 0 ||
        layout.patchStart[a] < 0 || layout.patches[a] <= 0 ||
        layout.localPatch(a, 0) != 0 ||
        layout.localPatch(a, layout.cells[a] - 1) != layout.patches[a] - 1)
      return false;
  return true;
}

#endif // OPEN_FACE_PATCHES_H
