#ifndef BOUNDARY_FACES_H
#define BOUNDARY_FACES_H

/**
 * @file BoundaryFaces.h
 * @brief The faces of the box and what each face is: the one face order and
 * the one rule for the field boundary of a face, for the inputs (Collective),
 * the topology, the field boundaries (FieldBoundary.h) and the particle
 * boundaries (ParticleSoAHost, ParticleCommInjection).
 *
 * Every face takes a field code (bcEMface*, BCfields) and a particle code
 * (bcPface*, BCparticles).  The field boundary of an open face follows its
 * particle code, by the same rule on every face (fieldKindOf).
 */

#include "cudaTypeDef.cuh" // __host__, __device__

#include <iterator> // std::size

// =========================================================================
//  Faces and codes
// =========================================================================

/** Faces, axis by axis, low side first. */
enum Face : int {
  FACE_XL,
  FACE_XR,
  FACE_YL,
  FACE_YR,
  FACE_ZL,
  FACE_ZR,
  kFaces
};

/** The particle boundary conditions of a face (bcPface* in the input file). */
namespace BCparticles {
enum Enum {
  EXIT = 0,
  PERFECT_MIRROR = 1,
  OPEN_INFLOW = 2,
  OPEN_OUTFLOW = 3,
};
} // namespace BCparticles

/** The field boundary code of a face (bcEMface* in the input file). */
namespace BCfields {
enum Enum {
  CONDUCTOR = 0,       // perfect electric conductor at rest
  MAGNETIC_MIRROR = 1, // first-order perfect magnetic conductor
  OPEN = 2,            // open: the treatment follows the particle code
};
} // namespace BCfields

/** What a face is for the fields. */
enum class FaceKind : int {
  Neighbour, ///< an MPI neighbour or a periodic image: the halo fills it
  Conductor, ///< BCfields::CONDUCTOR
  Mirror,    ///< BCfields::MAGNETIC_MIRROR: base field ghost rules
  Inflow,    ///< open, open-inflow particles: held at the wind state E0, B0
  Outflow,   ///< open, open-outflow particles: zero-gradient closure with a
             ///< neutral layer
  Lateral,   ///< open, exiting or mirrored particles: no rows, no closure
};

// =========================================================================
//  Constants
// =========================================================================

/** The faces in Face order: the suffixes of their input keys. */
inline constexpr const char* kFaceNames[kFaces] = {
    "Xleft", "Xright", "Yleft", "Yright", "Zleft", "Zright"};
/** The field codes and the particle codes, by code. */
inline constexpr const char* kFieldCodeNames[] = {
    "perfect conductor", "perfect magnetic conductor (first order)", "open"};
inline constexpr const char* kParticleCodeNames[] = {
    "exit", "perfect mirror", "open inflow", "open outflow"};
/** The field kind of an open face, by its particle code. */
inline constexpr FaceKind kOpenFieldKinds[] = {
    FaceKind::Lateral, FaceKind::Lateral, FaceKind::Inflow, FaceKind::Outflow};

/** Minimum local interior extent for magnetic open-face layers. */
inline constexpr int kOpenBLayersMinCells = 9;

namespace BCparticles {
/** Width in cells used by MoverBoundaries::build for inflow deletion and
 *  outflow copying. ParticleCommInjection::makeInjectionParameter refills
 *  the inflow layer. FieldBoundarySpec::outflowLayers covers the outflow
 *  particle layer. */
inline constexpr int kOpenFaceLayers = 3;
} // namespace BCparticles

/** The defaults of the optional boundary keys of the input file, by key. */
namespace BoundaryDefaults {
inline constexpr bool periodic = true;
inline constexpr int bcPface = 1;
inline constexpr int bcPHIface = 1;
inline constexpr int yes_sal = 1;
inline constexpr int n_layers_sal = 3;
inline constexpr int sal_tangential_B = 1;
inline constexpr int ApplyInflowBcsEImage = 1;
inline constexpr int ForceWallB = 0;
inline constexpr double OpenFaceZeroCurrentCycles = 50;
inline constexpr double OpenFaceNeutralBandCycles = 50;
inline constexpr int OpenFaceReportCycle = 300;
inline constexpr const char* OutflowLayerFields[] = {"solved",
                                                     "copy"}; // default first
} // namespace BoundaryDefaults

static_assert(std::size(kFieldCodeNames) == BCfields::OPEN + 1 &&
                  std::size(kParticleCodeNames) ==
                      BCparticles::OPEN_OUTFLOW + 1 &&
                  std::size(kOpenFieldKinds) == std::size(kParticleCodeNames),
              "one name per code, one open field kind per particle code");
static_assert(BoundaryDefaults::bcPface == BCparticles::PERFECT_MIRROR,
              "particles are mirrored by default");

// =========================================================================
//  Rules
// =========================================================================

/** Axis of face f (0 x, 1 y, 2 z). */
__host__ __device__ constexpr int faceAxis(int f) { return f / 2; }
/** True for the high face of its axis. */
__host__ __device__ constexpr bool faceHigh(int f) { return f % 2 == 1; }
/** The two axes in the plane of a face normal to axis a: the slow one (the
 *  lower) and the fast one (the higher; the arrays are k-fastest). */
__host__ __device__ constexpr int slowAxis(int a) { return a == 0 ? 1 : 0; }
__host__ __device__ constexpr int fastAxis(int a) { return a == 2 ? 1 : 2; }

/** The field kind of a physical face from its field and particle codes: the
 *  same rule on every face. */
constexpr FaceKind fieldKindOf(int bcEM, int bcP) {
  if (bcEM == BCfields::OPEN)
    return kOpenFieldKinds[bcP];
  return bcEM == BCfields::CONDUCTOR ? FaceKind::Conductor : FaceKind::Mirror;
}

/** An open face: inflow, outflow or lateral. */
constexpr bool openKind(FaceKind k) {
  return k == FaceKind::Inflow || k == FaceKind::Outflow ||
         k == FaceKind::Lateral;
}

/** The base ghost code of the cell B, for the host start-up and the GPU
 *  plan: a copy of the first cell or 0.  The normal component copies on a
 *  mirror or open face, the tangential ones on a conductor. */
constexpr bool copyMagneticGhost(bool conductor, int component, int axis) {
  return conductor != (component == axis);
}

#endif // BOUNDARY_FACES_H
