#ifndef OPEN_FACE_NEUTRAL_BAND_H
#define OPEN_FACE_NEUTRAL_BAND_H

/**
 * @file OpenFaceNeutralBand.h
 * @brief The neutral bands of the open outflow faces (OpenFaceNeutralBand).
 *
 * The band of an open outflow face is its last BCparticles::kOpenFaceLayers
 * cells, where the copies of the mover refill the plasma.  The field solve
 * takes the band as neutral, so no field removes a net charge that the
 * particles build up there.  This control does: each cycle it reads the net
 * charge of every patch of the band from the node densities, and multiplies
 * the number of the negative copies that land in the patch in the next cycle
 * by a factor g (neutralBandFactor).  The current through the patch stays
 * free.
 *
 * It changes the number of the copies, not their charge: a copy that moves in
 * and crosses the edge of the band makes a copy in turn, so charges scaled by
 * g would compound.  With a fraction r of the electrons returning, their mean
 * stays finite for r g < 1, but their variance only for r g^2 < 1: in slow
 * plasma a few macro-particles would grow to the charge of whole cells.
 *
 * Here: the patches, the cells of the bands, the planes of the state and its
 * record in a checkpoint (OpenFacePatches.h).  The kernels and the owner of
 * the device state: neutralBand.cuh.
 */

#include "OpenFacePatches.h"

/** Cells of a patch along each axis of a face.  Large enough that the noise
 *  of its net charge stays small against the charge that its copies can
 *  change within the relaxation time, small enough to follow the net charge
 *  along the face (structures of about 16 cells in a magnetotail). */
inline constexpr int kBandPatchCells = 16;

/** Limits of the factor g of the number of copies: none, or two for one. */
inline constexpr double kBandMinFactor = 0.0;
inline constexpr double kBandMaxFactor = 2.0;
static_assert(kBandMinFactor >= 0.0 && kBandMaxFactor <= 2.0,
              "neutralBandCopiesKernel drops, keeps or doubles a copy");
/** Weight of one cycle in the running mean of the copied charge. */
inline constexpr double kBandMeanWeight = 0.01;
/** Gain of the integral on the charge, over the relaxation time. */
inline constexpr double kBandIntegralGain = 0.25;

/** Plane order in device memory.  The checkpointed planes keep their order on
 *  disk.  Copied: the charge, unsigned, of the cycle's negative copies before
 *  the control changes their number (the kernels add to it, the update zeroes
 *  it); Charge: the net charge of the patch; Factor: g of the next push. */
enum class BandField : std::size_t {
  Copied,
  Charge,
  Factor,
  Integral,
  Mean,
  Count
};
using BandArrays = PatchArrays<BandField>;
inline constexpr PatchFieldRange<BandField> kBandReportFields{
    BandField::Charge, BandField::Factor};
/** The charge of the patches comes from the densities of the restart, and g
 *  from it and these. */
inline constexpr PatchFieldRange<BandField> kBandCheckpointFields{
    BandField::Integral, BandField::Mean};
inline constexpr PatchRecordFormat kBandRecord{
    "neutral_band_layout",
    "neutral_band_state",
    1, // version
    int(kBandCheckpointFields.size(1)),
    int(kBandCheckpointFields.offset(BandField::Mean, 1)),
    0u, // no levels: both planes are charges
    int(1.0 / kBandMeanWeight),
    -1}; // no older record

/**
 * @brief The factor g of the number of negative copies of a patch in the next
 * cycle: a proportional and integral control of its charge, g = 1 + (charge +
 * integral) / (copied tau) within its limits.
 *
 * Without leakage the charge returns with an e-folding time of 2 tau
 * (critically damped).  Where it leaves the band by itself in T cycles, most
 * of it goes in about T tau / (T + tau) cycles, and the rest, which the
 * integral takes over, with an e-folding time of 4 tau (1 + tau / T).
 *
 * The integral stays within the limits of g by itself, whatever the charge:
 * the particle noise of the charge takes g to a limit much more often on the
 * side nearer to it, and an integral that stopped there would leave a charge
 * of that sign in the patch.
 *
 * @param charge The net charge of the patch.
 * @param copied The mean charge, unsigned, of the negative copies per cycle
 * before the control; without any, g = 1.
 * @param tau Relaxation time in cycles.
 * @param advance Advance the integral by one cycle; false to evaluate a
 * restored state.
 * @param integral In-out: the integral of the charge.
 */
__host__ __device__ inline double neutralBandFactor(double charge,
                                                    double copied, double tau,
                                                    bool advance,
                                                    double& integral) {
  if (copied == 0)
    return 1.0;
  const double response = copied * tau;
  if (advance)
    integral = fmin(fmax(integral + (kBandIntegralGain / tau) * charge,
                         (kBandMinFactor - 1.0) * response),
                    (kBandMaxFactor - 1.0) * response);
  return fmin(fmax(1.0 + (charge + integral) / response, kBandMinFactor),
              kBandMaxFactor);
}

/** The cells [begin, end) of the domain, per axis, of a band. */
struct BandCells {
  int begin[3] = {}, end[3] = {};
};

/**
 * @brief The bounds of each band are global. Intersect them with each
 * rank's patch so the mover, charge integral and restart all exclude the
 * same inflow cells and corners owned by earlier bands.
 */
struct BandPatches : FacePatches<kBandPatchCells> {
  std::array<int, 2> boundaryMasks{}; ///< selected bands and inflows
  int offsets[kFaces + 1] = {};       ///< first(f) for the kernels
  BandCells bands[kFaces];

  __host__ __device__ void patchCells(int f, int a, int k, int& begin,
                                      int& end) const {
    FacePatches::patchCells(f, a, k, begin, end);
    if (begin < bands[f].begin[a])
      begin = bands[f].begin[a];
    if (end > bands[f].end[a])
      end = bands[f].end[a];
  }
};
static_assert(std::is_trivially_copyable_v<BandPatches>,
              "a kernel parameter (KERNEL_CONSTANT) is copied bytewise");

#endif // OPEN_FACE_NEUTRAL_BAND_H
