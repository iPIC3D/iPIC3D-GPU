#ifndef OPEN_FACE_SHEATH_H
#define OPEN_FACE_SHEATH_H

/**
 * @file OpenFaceSheath.h
 * @brief The sheath of the open-inflow faces (OpenFaceSheath): the constants
 * of the update of its potential steps (sheathUpdateKernel), and the types of
 * its patches, of their state on the device and of that state in a checkpoint
 * (OpenFacePatches.h).  The mover, the solver, the checkpoint writers and the
 * restart reader share them.
 */

#include "OpenFacePatches.h"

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

// =========================================================================
//  Patches and state
// =========================================================================

using SheathLayout = FacePatches<kSheathPatchCells>;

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
using SheathArrays = PatchArrays<SheathField>;
using SheathFieldRange = PatchFieldRange<SheathField>;

inline constexpr SheathFieldRange kSheathCheckpointFields{SheathField::Ledger,
                                                          SheathField::Level};
inline constexpr SheathFieldRange kSheathReportFields{SheathField::Potential,
                                                      SheathField::Ledger};

/** Older checkpoints, without a version, also stored the derived potential
 *  before the controller fields. The version distinguishes a compact state
 *  from a truncated older one, even when both contain three planes. */
inline constexpr PatchRecordFormat kSheathRecord{
    "sheath_layout",
    "sheath_state",
    2, // version
    int(kSheathCheckpointFields.size(1)),
    int(kSheathCheckpointFields.offset(SheathField::Mean, 1)),
    1u << kSheathCheckpointFields.offset(SheathField::Level, 1),
    kSheathSettleCycles,
    1}; // the potential

#endif // OPEN_FACE_SHEATH_H
