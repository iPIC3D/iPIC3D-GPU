#ifndef OPEN_FACE_SHEATH_H
#define OPEN_FACE_SHEATH_H

/**
 * @file OpenFaceSheath.h
 * @brief The sheath of the open-inflow faces (OpenFaceSheath): the constants
 * of the update of its potential steps (sheathUpdateKernel), the patches of
 * the faces of a rank (SheathLayout), the device arrays of their state
 * (SheathArrays), and that state in a checkpoint (SheathCheckpoint).  The
 * mover, the solver, the checkpoint writers and the restart reader share
 * them.
 */

#include "BoundaryFaces.h" // kFaces, faceAxis, slowAxis, fastAxis
#include "cudaTypeDef.cuh" // cudaCommonType, __host__, __device__

#include <array>
#include <climits>
#include <iterator>
#include <type_traits>
#include <vector>

// =========================================================================
//  Constants
// =========================================================================

// The signed gain and the cumulative ledger drive the level; the mean charge
// exchanged in the earlier cycles sets the response scale.
/** Cells of a patch along each axis of a face. */
inline constexpr int kSheathPatchCells = 4;
/** Gain of the level on the net charge of the cycle. */
inline constexpr double kSheathGain = 0.1;
/** Gain on the charge gained in all, over kSheathGain. */
inline constexpr double kSheathLedgerGain = 0.01;
/** Largest move of a level in a cycle. */
inline constexpr double kSheathMaxMove = 0.5;
/** Number of cycles in the initial arithmetic mean, before levels move. */
inline constexpr int kSheathSettleCycles = 20;
/** Weight of one cycle in the subsequent running mean. */
inline constexpr double kSheathMeanWeight = 1.0 / kSheathSettleCycles;
/** Largest |level|: a step of sinh(4.4), about 40 potential scales (10
 *  thermal energies of the reference species).  A larger step turns back
 *  no more electrons, and would act on the ions alone. */
inline constexpr double kSheathMaxLevel = 4.4;
/** The potential scale over the thermal energy per charge of the reference
 *  species: the step answers the level linearly below it. */
inline constexpr double kSheathPotentialScale = 0.25;
/** The datasets of the layout and of the state in a checkpoint rank file. */
inline constexpr const char* kSheathLayoutName = "sheath_layout";
inline constexpr const char* kSheathStateName = "sheath_state";

// =========================================================================
//  Patches
// =========================================================================

/** The patch, along one axis, of cell `cell` of the domain.  The patches
 *  cover the cells of the box, kSheathPatchCells each from `boxStart` (the
 *  cells of an open-inflow layer at the low face of the axis, or 0); the
 *  last of the `boxPatches` takes the cells left over.  A cell of a layer
 *  counts for the patch next to it. */
__host__ __device__ inline int sheathPatchOf(int cell, int boxStart,
                                             int boxPatches) {
  const int patch = (cell > boxStart ? cell - boxStart : 0) / kSheathPatchCells;
  return patch < boxPatches ? patch : boxPatches - 1;
}

/**
 * @brief The patches of the faces of a rank that have a sheath.
 *
 * Along each axis the patches are those of the domain (sheathPatchOf, with
 * boxStart and boxPatches), whatever the ranks: the rank, which holds the
 * cells cellStart ... cellStart + cells - 1, holds the patches patchStart ...
 * patchStart + patches - 1.  Face f (bit f of faces) has the patches of its
 * two axes b < c, and its patch (p_b, p_c) of the rank is one entry of the
 * state arrays (entry), the faces in Face order.
 */
struct SheathLayout {
  int faces = 0; ///< bit f: face f of the rank has a sheath
  int cellStart[3] = {};
  int cells[3] = {};
  int boxStart[3] = {};
  int boxPatches[3] = {1, 1, 1};
  int patchStart[3] = {};
  int patches[3] = {};

  /** The patches of the rank on face f (0 without its sheath). */
  int facePatches(int f) const {
    if (!((faces >> f) & 1))
      return 0;
    const int a = faceAxis(f);
    // The two axes other than a.  Not patches[slowAxis(a)]: summed in the
    // loop of first(), that index crashes the vectorizer of nvc++ 26.5.
    return patches[(a + 1) % 3] * patches[(a + 2) % 3];
  }
  /** The entry of the first patch of face f in the state arrays (a sum over
   *  the faces before it: the mover reads moverParameter::sheathFirst). */
  int first(int f) const {
    int entry = 0;
    for (int g = 0; g < f; ++g)
      entry += facePatches(g);
    return entry;
  }
  /** The entry in the state arrays of patch (pb, pc) of the rank on face f,
   *  along the face's axes b < c, from the face's first entry (first(f);
   *  the mover passes moverParameter::sheathFirst): the one rule of the
   *  mover and of the restart, which the checkpoints store. */
  __host__ __device__ int entry(int faceFirst, int f, int pb, int pc) const {
    return faceFirst + pb + pc * patches[slowAxis(faceAxis(f))];
  }
  /** The patches of the rank. */
  int count() const { return first(kFaces); }
  /** The cells [begin, end) of the rank in patch k of the domain along axis
   *  a (empty if the rank has none): the first and the last patch also take
   *  the layer cells beyond them. */
  void patchCells(int a, int k, int& begin, int& end) const {
    const int low = k == 0 ? INT_MIN : boxStart[a] + k * kSheathPatchCells;
    const int high = k == boxPatches[a] - 1
                         ? INT_MAX
                         : boxStart[a] + (k + 1) * kSheathPatchCells;
    begin = low > cellStart[a] ? low : cellStart[a];
    end = high < cellStart[a] + cells[a] ? high : cellStart[a] + cells[a];
  }
};

/** Plane order in device memory and on disk. Keep existing wire positions
 *  stable. The potential is a cache for the mover. */
enum class SheathField : std::size_t {
  Gain,
  Exchange,
  Potential,
  Ledger,
  Mean,
  Level,
  Count
};

/** Contiguous planes in a packed, field-major buffer, including both ends. */
struct SheathFieldRange {
  SheathField first, last;

  constexpr std::size_t offset(SheathField field, std::size_t patches) const {
    return (static_cast<std::size_t>(field) - static_cast<std::size_t>(first)) *
           patches;
  }
  constexpr std::size_t size(std::size_t patches) const {
    return offset(last, patches) + patches;
  }
};

inline constexpr SheathFieldRange kSheathCheckpointFields{SheathField::Ledger,
                                                          SheathField::Level};
inline constexpr SheathFieldRange kSheathReportFields{SheathField::Potential,
                                                      SheathField::Ledger};
// Older checkpoints also stored the derived potential before the controller
// fields.
inline constexpr SheathFieldRange kSheathLegacyFields{SheathField::Potential,
                                                      SheathField::Level};

/** Resolve the six device pointers on the host. A kernel's named field
 *  access is a fixed offset in its launch parameters. */
struct SheathArrays {
  double* planes[static_cast<std::size_t>(SheathField::Count)] = {};
  int count = 0;

  __host__ __device__ double* operator[](SheathField field) const {
    return planes[static_cast<std::size_t>(field)];
  }
};

// =========================================================================
//  Checkpoints
// =========================================================================

/** Layout and packed controller fields. A rank without patches leaves both
 * empty. */
struct SheathCheckpoint {
  std::vector<int> layout;
  std::vector<double> state;
};

/** Wire order after the cycle count and face mask. Each member is one
 *  three-axis group. Packing and unpacking traverse this same table. */
inline constexpr std::array kSheathLayoutGroups{
    &SheathLayout::cellStart,  &SheathLayout::cells,
    &SheathLayout::boxStart,   &SheathLayout::boxPatches,
    &SheathLayout::patchStart, &SheathLayout::patches};
// The original layout has two scalars followed by the axis groups.
inline constexpr std::size_t kSheathLegacyLayoutInts =
    2 +
    kSheathLayoutGroups.size() * std::extent_v<decltype(SheathLayout::cells)>;

// The trailing version distinguishes a compact checkpoint from a truncated
// legacy state, even when both contain three planes.
inline constexpr int kSheathCheckpointVersion = 2;
inline constexpr std::size_t kSheathLayoutInts = kSheathLegacyLayoutInts + 1;

inline std::vector<int> sheathLayoutInts(const SheathLayout& layout,
                                         int cycles) {
  std::vector<int> ints;
  ints.reserve(kSheathLayoutInts);
  ints.push_back(cycles);
  ints.push_back(layout.faces);
  for (auto member : kSheathLayoutGroups) {
    const auto& group = layout.*member;
    ints.insert(ints.end(), std::begin(group), std::end(group));
  }
  ints.push_back(kSheathCheckpointVersion);
  return ints;
}

inline bool sheathLayoutFromInts(const std::vector<int>& ints,
                                 SheathLayout& layout, int& cycles,
                                 SheathFieldRange& fields) {
  if (ints.size() == kSheathLegacyLayoutInts)
    fields = kSheathLegacyFields;
  else if (ints.size() == kSheathLayoutInts &&
           ints.back() == kSheathCheckpointVersion)
    fields = kSheathCheckpointFields;
  else
    return false;
  auto next = ints.begin();
  cycles = *next++;
  layout.faces = *next++;
  for (auto member : kSheathLayoutGroups)
    for (int& cell : layout.*member)
      cell = *next++;
  return true;
}

#endif // OPEN_FACE_SHEATH_H
