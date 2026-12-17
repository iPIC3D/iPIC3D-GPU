/**
 * The field solver on 8 ranks.  mpirun -n 8 ./gpuMaxwellSolverTest --case all
 * runs every case. Repeat --case <name> to run a subset in one MPI job.
 *
 *   image-reference (x-right open and lateral, which keeps its operator
 *     rows; conductor walls on the non-periodic y and z faces; outflow faces
 *     on any of the six faces, per layout), on the
 *     layouts of kImageLayouts (3D and 2D, flat and self-periodic axes,
 *     odd and minimal subdomains): gpuMaxwellImage of a random vector against
 *     the image assembled step by step: the cell gradients exchanged,
 *     divC2N, MUdot, div D exchanged, gradC2N, delt^2 (-lap - grad div D) +
 *     D + E with the vector kernels, the packing and the identity rows, with
 *     the face rules and rows of the test (not the solver's plan): on a
 *     conductor the image of E and of div D (odd), and D through the image
 *     (D_t = 0 on the wall) before its divergence.  The conductor's normal
 *     row is also checked against an independent form, the interior row
 *     E_n + D_n - delt^2 (lap E_n + d_n div D) from the node values of the
 *     image of E and of D in the wall, on a vector with E_t = 0 on the
 *     walls.  With HaloOverlap = 1 the image overlaps its exchange where the
 *     layout says so, and equals gpuMaxwellImage<HaloMode::Blocking> bitwise.
 *     The outflow layers of the plan, the node planes copied from the
 *     reference plane and the cells without predicted charge, equal their
 *     rule on every outflow face (checkOutflowLayers).
 *   manufactured: the right-hand side built from a known E through the image
 *     and the source; the solve gives that E back.  A uniform E without charge
 *     or B is the exact solution: the solve returns at a zero residual.
 *   oblique-wave: the convergence of a plane wave at th = 1, second order in
 *     space against the backward-Euler reference, first order in time; the
 *     interpolation of B by a range and its complement, and the node B of the
 *     step equal to that interpolation of its cell B, bitwise.
 *   inflow-layers (open inflow faces at x-left, y-left and y-right, a
 *     conductor at x-right, no SAL, Smooth < 1, a drift u0 so that
 *     E0 = -(u0 x B0) / c is not zero): every inflow face must hold E0 on its
 *     node layers 0..n_layers_sal after gpuCalculateE, in the E Faraday's law
 *     uses and in the smoothed E, and B0 on its cell layers 0..n_layers_sal
 *     after gpuCalculateB, bitwise.
 *   conductor-wall (conductor walls on the non-periodic x, the manufactured
 *     fields, whose B_x varies along the walls, Smooth < 1 and a drift u0
 *     whose E0 is tangential to the walls): over three E and B updates
 *     - the face nodes keep the wall value of B_x, the initial node B_x
 *       averaged to the cell faces and back, and divC2N(B) on the face nodes
 *       its initial value, while B_x of the first cells changes;
 *     - E_t = 0 on the face nodes, in the E Faraday's law uses and in the
 *       smoothed E the mover samples;
 *     - the ghost nodes hold the image of the fields in the wall: E_n and
 *       B_t even (the value of node 2), E_t and B_n odd about the face
 *       value (2 face - node 2);
 *     - with the div(E) cleaning every cycle (odd phi ghosts on the
 *       walls): the stored E^n keeps E_t = 0 on the face
 *       nodes and the image in its ghost nodes, and its Gauss residual
 *       divN2C(E^n) - 4 pi rho_c drops to the cleaning tolerance.
 *   closed-box (all six faces perfect conductors, the manufactured fields and
 *     moments):
 *     - every component tangential to a wall has an identity row with source
 *       0, in the image and in the row pass.  On the nodes of two or three
 *       walls (edges, corners) every component is tangential to a wall, so
 *       all three are; on the nodes of one wall the normal row is the
 *       operator's (the interior row of the conductor image): the row pass
 *       does not write it, nor its source;
 *     - the local operator of the block-Jacobi preconditioner equals the full
 *       image bitwise on every row whose stencils read no neighbour rank's
 *       ghost cell, the conductor rows included.
 *   conductor-modes (vacuum, theta = 1/2, conductor walls at x = 0 and Lx,
 *     y and z periodic, 32 x 32 x 8 cells, two periods): a TM standing wave,
 *     B_z = cos(pi x) cos(2 pi y) cos(w t), whose E_x on the walls is the
 *     largest E_x of the mode (the wall charge, from c curl(B)_n in the
 *     normal row), and a TE one (E_z, no normal E).  The wall E_n must follow
 *     the mode, div E stay at the solver's tolerance and the energy be
 *     conserved, as the theta = 1/2 scheme does in vacuum.
 *   ghost-fill (layouts: a closed GEM box, open faces with and without the
 *     SAL, a ForceFree box with walls and open faces; the two cases with
 *     ForceWallB = 1, so that their wall layers are in the plan): every ghost
 *     set of the solver's plan, filled in one launch, equals the face-by-face
 *     passes of its rules on random arrays, bitwise, edges and corners
 *     included; the moment fold equals the face-by-face doubling.  The rules
 *     themselves are checked against the input face codes and the
 *     conductor image for the sets without open-face or case-wall passes
 *     (checkRuleTable).
 *   particle-faces (a 4 x 1 x 2 decomposition whose last rank along x has
 *     one cell, open-inflow bands that overlap in y): every cell of the
 *     inflow bands is injected once, by the rank that holds it and for the
 *     first of its faces; the host exchange drops a particle beyond an
 *     outflow face and wraps one across a periodic face; a push that crosses
 *     both y outflow faces deletes the particle and keeps its copies
 *     (launchMover); with y periodic on its one rank, the mover wraps a push
 *     across y and keeps the particle, or sends it on through its other
 *     face, and wraps an outflow copy too; the neutral outflow bands drop,
 *     keep or double the copies by the factor of their patch and take its
 *     charge from the node densities, cell by cell (checkNeutralBand).
 *
 * image-reference and closed-box also check that the operator, boundary rows
 * included, is linear and not affine: for the full and the local image A 0 = 0
 * bitwise and A(a u + b v) = a A u + b A v to round-off, each image applied
 * right after one of other data (a stale value read before it is written
 * would show).
 *
 * The cases whose steps differ in HaloMode::Overlap (image-reference,
 * oblique-wave, inflow-layers, conductor-wall) run with HaloOverlap = 0 and 1,
 * and check that the Maxwell image then overlaps its exchange.
 */

#include <mpi.h>
#ifdef HIPIFLY
#include <hiprand/hiprand_kernel.h>
#else
#include <curand_kernel.h>
#endif

#include "Collective.h"
#include "ConfigFile.h"
#include "EMfields3D.h"
#include "FieldOutput.h"
#include "GPUBlas.cuh"
#include "GPUStencils.cuh"
#include "Grid3DCU.h"
#include "MPIdata.h"
#include "OutflowCurrent.h"
#include "Parameters.h"
#include "ParticleCommInjection.h"
#include "VCtopology3D.h"
#include "cellSortBuffers.cuh"
#include "cudaTypeDef.cuh"
#include "moverKernel.cuh"
#include "neutralBand.cuh"
#include "particleArrayCUDA.cuh"

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
// At th=1 the coupled Maxwell update is backward Euler.  The two references
// below separate its second-order spatial error from the first-order temporal
// error of a fixed-final-time dt ~ h refinement.
constexpr std::array<int, 3> kObliqueWaveCells = {16, 32, 64};
constexpr double kObliqueWaveLength = 1.0;
constexpr double kObliqueWaveFinalTime = 0.05;
constexpr double kObliqueWaveCourant = 0.2;
constexpr double kMinimumSpatialOrder = 1.8;
constexpr double kMaximumSpatialOrder = 2.2;
constexpr double kMaximumFineSpatialL2 = 0.005;
constexpr double kMaximumFineSpatialLinf = 0.005;
constexpr double kMinimumSpaceTimeOrder = 0.8;
constexpr double kMaximumSpaceTimeOrder = 1.2;
constexpr double kMaximumFineSpaceTimeL2 = 0.02;
constexpr double kMaximumFineSpaceTimeLinf = 0.02;

constexpr size_t kComponentCount = 3;

using Vec3 = std::array<double, kComponentCount>;
using FieldArray = std::array<arr3_double, kComponentCount>;
using FieldLabels = std::array<const char*, kComponentCount>;
using GpuFieldPtrs = std::array<GPUFieldArray3*, kComponentCount>;
using ConstGpuFieldPtrs = std::array<const GPUFieldArray3*, kComponentCount>;

constexpr FieldLabels kManufacturedLabels = {
    "manufactured Ex", "manufactured Ey", "manufactured Ez"};
constexpr FieldLabels kUniformLabels = {"uniform Ex", "uniform Ey",
                                        "uniform Ez"};
constexpr Vec3 kUniformElectric = {1.25, -0.5, 0.75};

constexpr std::array<const char*, 4> kAlwaysPeriodicKeys = {
    "PERIODICY", "PERIODICZ", "PERIODICY_P", "PERIODICZ_P"};
constexpr std::array<const char*, 8> kZeroSpeciesKeys = {
    "rhoINIT", "rhoINJECT", "uth", "vth", "wth", "u0", "v0", "w0"};
constexpr std::array<const char*, 3> kUnitParticleKeys = {"npcelx", "npcely",
                                                          "npcelz"};
constexpr std::array<const char*, 4> kDisabledOutputCycleKeys = {
    "FieldOutputCycle", "ParticlesOutputCycle", "RestartOutputCycle",
    "DiagnosticsOutputCycle"};

enum class TestCase {
  ImageReference,
  Manufactured,
  ObliqueWave,
  InflowLayers,
  ConductorWall,
  ClosedBox,
  ConductorModes,
  GhostFill,
  ParticleFaces
};

struct NamedCase {
  TestCase id;
  const char* name;
};

constexpr std::array<NamedCase, 9> kCases = {
    {{TestCase::ImageReference, "image-reference"},
     {TestCase::Manufactured, "manufactured"},
     {TestCase::ObliqueWave, "oblique-wave"},
     {TestCase::InflowLayers, "inflow-layers"},
     {TestCase::ConductorWall, "conductor-wall"},
     {TestCase::ClosedBox, "closed-box"},
     {TestCase::ConductorModes, "conductor-modes"},
     {TestCase::GhostFill, "ghost-fill"},
     {TestCase::ParticleFaces, "particle-faces"}}};

// conductor-modes acceptance.  Measured (2026-11-16): TM wall E_n / exact
// 1.0005 (the discrete mode), div E 5e-14 and energy 6e-15 relative for TM
// and TE.  The normal row without curl B kept the wall E_n at 0, and lost
// 54 % of the energy with div E of 10-22 in the wall cells.
constexpr double kModeWallMin = 0.98;
constexpr double kModeWallMax = 1.02;
constexpr double kModeDivMax = 1.0e-9;
constexpr double kModeEnergyDev = 1.0e-9;

struct FieldBounds {
  size_t iBegin;
  size_t iEnd;
  size_t jBegin;
  size_t jEnd;
  size_t kBegin;
  size_t kEnd;
};

struct GridPoint {
  double x;
  double y;
  double z;
};

struct WaveNumbers {
  double x;
  double y;
  double z;
};

struct ObliqueWave {
  WaveNumbers waveVector;
  Vec3 electricPolarization;
  Vec3 magneticPolarization;
  double angularFrequency;
};

struct WaveState {
  double amplitude;
  double phaseAdvance;
};

struct WaveError {
  double electricL2;
  double magneticL2;
  double combinedL2;
  double electricLinf;
  double magneticLinf;
  unsigned long long nodeCount;
  unsigned long long centerCount;
};

struct WaveLevelResult {
  int cells = 0;
  int steps = 0;
  double dt = 0.0;
  WaveError spatialError = {};
  WaveError spaceTimeError = {};
  long nodeBMismatches = 0; // active nodes whose B is not C2N of the cell B
};

struct WaveStudyCriteria {
  const char* name;
  const char* reference;
  double expectedOrder;
  double minimumOrder;
  double maximumOrder;
  double maximumFineL2;
  double maximumFineLinf;
  WaveError WaveLevelResult::* errorMember;
};

/** The input key of face f (Face order) of a per-face boundary option. */
std::string faceKey(const char* option, int f) {
  return std::string(option) + kFaceNames[f];
}

template <size_t N, typename Value>
void addConfigValues(ConfigFile& cfg, const std::array<const char*, N>& keys,
                     const Value& value) {
  for (const char* key : keys) {
    cfg.add(key, value);
  }
}

struct TestInput {
  double Lx = 16.0;
  double Ly = 4.0;
  double Lz = 4.0;
  int nxc = 48;
  int nyc = 62;
  int nzc = 48;
  int xlen = 2;
  int ylen = 2;
  int zlen = 2;

  double dt = 0.05;
  double c = 1.0;
  double th = 1.0;
  double delta = 0.5;
  double gmresTolerance = 1.0e-11;
  double comparisonTolerance = 1.0e-9;
  int cycles = 1;
  int haloOverlap = 0; // input HaloOverlap

  double qom = -1.0;
  double density = 0.35;
  Vec3 backgroundB = {0.31, -0.17, 0.23};
  // inflow-layers and conductor-wall: drift of species 0 along x, and the
  // smoothing
  double driftX = 0.1;
  double smooth = 0.5;
  int smoothPasses = 3;
  // inflow-layers: n_layers_sal
  int inflowLayers = 3;

  /** E0 = -(u0 x B0) / c with u0 = (driftX, 0, 0) (inflow-layers). */
  Vec3 driftElectric() const {
    return {0.0, driftX * backgroundB[2] / c, -driftX * backgroundB[1] / c};
  }

  int mpiRanks() const { return xlen * ylen * zlen; }

  ConfigFile config(TestCase testCase) const {
    const bool openInflowXleft = testCase == TestCase::InflowLayers ||
                                 testCase == TestCase::ImageReference;
    const bool periodicX = testCase != TestCase::ConductorWall &&
                           testCase != TestCase::ClosedBox &&
                           testCase != TestCase::ConductorModes &&
                           !openInflowXleft;
    const bool driftAndSmoothing = testCase == TestCase::InflowLayers ||
                                   testCase == TestCase::ConductorWall;

    ConfigFile cfg;
    cfg.add("SaveDirName", ".");
    cfg.add("RestartDirName", ".");
    cfg.add("Case", "Default");
    // conductor-wall: the div(E) cleaning on every cycle
    cfg.add("PoissonCorrection",
            testCase == TestCase::ConductorWall ? "yes" : "no");
    cfg.add("PoissonCorrectionCycle", 1);
    cfg.add("divBCorrection", "no");
    cfg.add("FieldWriteMethod", "pvtk");
    cfg.add("SimulationName", "gpu_maxwell_solver");

    cfg.add("B0x", 0.0);
    cfg.add("B0y", 0.0);
    cfg.add("B0z", 0.0);
    cfg.add("delta", delta);
    cfg.add("dt", dt);
    cfg.add("ncycles", cycles);
    cfg.add("th", th);
    cfg.add("c", c);
    cfg.add("Smooth", 1.0);
    cfg.add("SmoothNiter", 1);

    cfg.add("Lx", Lx);
    cfg.add("Ly", Ly);
    cfg.add("Lz", Lz);
    cfg.add("nxc", nxc);
    cfg.add("nyc", nyc);
    cfg.add("nzc", nzc);
    cfg.add("XLEN", xlen);
    cfg.add("YLEN", ylen);
    cfg.add("ZLEN", zlen);
    cfg.add("PERIODICX", periodicX ? 1 : 0);
    cfg.add("PERIODICX_P", periodicX ? 1 : 0);
    addConfigValues(cfg, kAlwaysPeriodicKeys, 1);

    cfg.add("NiterMover", 1);
    cfg.add("ns", 1);
    cfg.add("qom", qom);
    // one species: one value in each per-species list
    addConfigValues(cfg, kZeroSpeciesKeys, 0);
    addConfigValues(cfg, kUnitParticleKeys, 1);

    for (int f = 0; f < kFaces; f++) {
      cfg.add(faceKey("bcPHIface", f), 1);
      cfg.add(faceKey("bcEMface", f), 0);
      cfg.add(faceKey("bcPface", f), 1);
    }
    // the open faces of these cases without the SAL (on by default)
    cfg.add("yes_sal", 0);
    cfg.add("ApplyInflowBcsEImage", 0);
    if (openInflowXleft) {
      // open inflow face at x-left
      cfg.add("bcEMfaceXleft", 2);
      cfg.add("bcPfaceXleft", 2);
      cfg.add("ApplyInflowBcsEImage", 1);
    }
    if (testCase == TestCase::ImageReference) {
      // x-right open and lateral (mirrored particles): it keeps its operator
      // rows, so the image reads the face-BC ghost cells there; conductor
      // walls in y
      cfg.add("bcEMfaceXright", 2);
      cfg.add("bcPfaceXright", 1);
      cfg.add("PERIODICY", 0);
      cfg.add("PERIODICY_P", 0);
    }
    if (testCase == TestCase::InflowLayers) {
      // open inflow faces at y-left and y-right too, without the SAL
      cfg.add("bcEMfaceYleft", 2);
      cfg.add("bcEMfaceYright", 2);
      cfg.add("bcPfaceYleft", 2);
      cfg.add("bcPfaceYright", 2);
      cfg.add("PERIODICY", 0);
      cfg.add("PERIODICY_P", 0);
      cfg.add("n_layers_sal", inflowLayers);
    }
    if (testCase == TestCase::ClosedBox) {
      // a closed box: conductors on every face (x from periodicX)
      cfg.add("PERIODICY", 0);
      cfg.add("PERIODICY_P", 0);
      cfg.add("PERIODICZ", 0);
      cfg.add("PERIODICZ_P", 0);
    }
    if (driftAndSmoothing) {
      cfg.add("Smooth", smooth);
      cfg.add("SmoothNiter", smoothPasses);
      cfg.add("B0x", backgroundB[0]);
      cfg.add("B0y", backgroundB[1]);
      cfg.add("B0z", backgroundB[2]);
      cfg.add("u0", driftX);
    }

    cfg.add("CGtol", gmresTolerance);
    cfg.add("GMREStol", gmresTolerance);
    cfg.add("SolverType", "GMRES");
    addConfigValues(cfg, kDisabledOutputCycleKeys, 0);
    cfg.add("CallFinalize", 0);
    cfg.add("HaloOverlap", haloOverlap);
    return cfg;
  }
};

/** A layout of the image-reference case (8 ranks).  Non-periodic x: open
 *  inflow face at x-left, open lateral x-right face; non-periodic y, z:
 *  conductor walls.  The faces of the mask outflow are open outflow faces
 *  instead (bcEMface = 2, bcPface = 3: the outflow closure). */
struct ImageLayout {
  const char* name;
  int cells[3];         // global cells
  int ranks[3];         // ranks per axis
  const char* periodic; // periodic axes: letters of "xyz"
  int outflow;          // outflow faces: bit f for face f (Face order)
  bool split;           // with HaloOverlap = 1 the image overlaps its exchange
};

constexpr int kImageLayoutRanks = 8;
constexpr ImageLayout kImageLayouts[] = {
    {"3D, conductor y", {48, 62, 48}, {2, 2, 2}, "z", 0, true},
    {"3D, outflow", {64, 40, 48}, {2, 2, 2}, "z", 1 << FACE_XR, true},
    // y flat (one periodic cell)
    {"2D x-z, outflow", {96, 1, 64}, {4, 1, 2}, "yz", 1 << FACE_XR, true},
    // z flat
    {"2D x-y, conductor y", {64, 48, 1}, {2, 4, 1}, "xz", 0, true},
    // y and z periodic onto the rank itself
    {"3D, y z on the rank", {64, 20, 24}, {8, 1, 1}, "xyz", 0, true},
    {"3D, 37x23x29 per rank", {74, 46, 58}, {2, 2, 2}, "xyz", 0, true},
    // the fewest cells that split (y), and beside the inflow face the fewest
    // its n_layers_sal = 3 E layers allow (x)
    {"3D, 3 cells in y", {8, 6, 14}, {2, 2, 2}, "y", 1 << FACE_XR, true},
    // too few: the blocking exchange
    {"3D, 2 cells in z", {32, 20, 4}, {2, 2, 2}, "z", 0, false},
    // outflow on the other faces: a low face, the y and z axes, edges and
    // corners between outflow faces, and between outflow and conductor faces
    {"3D, outflow x-left", {64, 40, 48}, {2, 2, 2}, "z", 1 << FACE_XL, true},
    {"3D, outflow y-right z-left",
     {48, 40, 48},
     {2, 2, 2},
     "",
     (1 << FACE_YR) | (1 << FACE_ZL),
     true},
    {"2D x-z, outflow z",
     {96, 1, 64},
     {4, 1, 2},
     "y",
     (1 << FACE_ZL) | (1 << FACE_ZR),
     true},
    {"3D, outflow everywhere", {48, 40, 32}, {2, 2, 2}, "", 63, true},
    {"3D, outflow y on the rank",
     {64, 20, 24},
     {8, 1, 1},
     "xz",
     (1 << FACE_YL) | (1 << FACE_YR),
     true},
};

struct Check {
  int rank = 0;
  int failures = 0;
  double tolerance = 0.0;

  void near(const char* label, double actual, double expected, size_t i,
            size_t j, size_t k) {
    if (std::fabs(actual - expected) <= tolerance)
      return;
    fail();
    if (failures <= 12) {
      std::cerr << "[rank " << rank << "] " << label << "(" << i << "," << j
                << "," << k << ") = " << actual << ", expected " << expected
                << "\n";
    }
  }

  void fail(const char* message = nullptr) {
    failures++;
    if (message != nullptr && failures <= 12) {
      std::cerr << "[rank " << rank << "] " << message << "\n";
    }
  }
};

struct InterpolationBox {
  const char* name;
  int iLo;
  int iHi;
  int jLo;
  int jHi;
  int kLo;
  int kHi;
};

int runInterpolationRangeComplementRegression(int rank) {
  constexpr int nxn = 7;
  constexpr int nyn = 8;
  constexpr int nzn = 9;
  constexpr int nxc = nxn - 1;
  constexpr int nyc = nyn - 1;
  constexpr int nzc = nzn - 1;
  constexpr cudaSolverType sentinel = -1234567.0;
  constexpr std::array<InterpolationBox, 4> boxes = {{
      {"default", 2, nxn - 3, 2, nyn - 3, 2, nzn - 3},
      {"asymmetric", 2, 3, 4, 5, 3, 6},
      {"full", 1, nxn - 2, 1, nyn - 2, 1, nzn - 2},
      {"empty", 4, 3, 2, nyn - 3, 2, nzn - 3},
  }};

  const size_t centerSize = static_cast<size_t>(nxc) * nyc * nzc;
  const size_t nodeSize = static_cast<size_t>(nxn) * nyn * nzn;
  PinnedVector<cudaSolverType> oldCenterHost(centerSize);
  PinnedVector<cudaSolverType> newCenterHost(centerSize);
  PinnedVector<cudaSolverType> oldReference(nodeSize);
  PinnedVector<cudaSolverType> newReference(nodeSize);
  PinnedVector<cudaSolverType> resultHost(nodeSize);

  for (int i = 0; i < nxc; ++i) {
    for (int j = 0; j < nyc; ++j) {
      for (int k = 0; k < nzc; ++k) {
        const size_t idx = (static_cast<size_t>(i) * nyc + j) * nzc + k;
        oldCenterHost[idx] = 1000.0 + 100.0 * i + 10.0 * j + k;
        newCenterHost[idx] = -2000.0 - 80.0 * i - 7.0 * j - 0.5 * k;
      }
    }
  }

  GPUFieldArray3 oldCenter(nxc, nyc, nzc);
  GPUFieldArray3 newCenter(nxc, nyc, nzc);
  GPUFieldArray3 reference(nxn, nyn, nzn);
  GPUFieldArray3 result(nxn, nyn, nzn);
  oldCenter.copyFromHost(oldCenterHost.data());
  newCenter.copyFromHost(newCenterHost.data());

  gpuInterpC2N(reference.devPtr(), oldCenter.devPtr(), nxn, nyn, nzn);
  reference.copyToHost(oldReference.data());
  gpuInterpC2N(reference.devPtr(), newCenter.devPtr(), nxn, nyn, nzn);
  reference.copyToHost(newReference.data());

  Check check;
  check.rank = rank;
  check.tolerance = 0.0;
  for (const InterpolationBox& box : boxes) {
    result.setAll(sentinel);
    gpuInterpC2N_range(result.devPtr(), oldCenter.devPtr(), nxn, nyn, nzn,
                       box.iLo, box.iHi, box.jLo, box.jHi, box.kLo, box.kHi);
    gpuInterpC2N_complement(result.devPtr(), newCenter.devPtr(), nxn, nyn, nzn,
                            box.iLo, box.iHi, box.jLo, box.jHi, box.kLo,
                            box.kHi);
    result.copyToHost(resultHost.data());

    const int iLo = std::max(1, box.iLo);
    const int iHi = std::min(nxn - 2, box.iHi);
    const int jLo = std::max(1, box.jLo);
    const int jHi = std::min(nyn - 2, box.jHi);
    const int kLo = std::max(1, box.kLo);
    const int kHi = std::min(nzn - 2, box.kHi);
    const bool boxIsEmpty = iLo > iHi || jLo > jHi || kLo > kHi;
    const std::string label = std::string("interpC2N ") + box.name;

    for (int i = 0; i < nxn; ++i) {
      for (int j = 0; j < nyn; ++j) {
        for (int k = 0; k < nzn; ++k) {
          const size_t idx = (static_cast<size_t>(i) * nyn + j) * nzn + k;
          const bool active = i >= 1 && i <= nxn - 2 && j >= 1 &&
                              j <= nyn - 2 && k >= 1 && k <= nzn - 2;
          const bool inSafeBox = !boxIsEmpty && i >= iLo && i <= iHi &&
                                 j >= jLo && j <= jHi && k >= kLo && k <= kHi;
          const cudaSolverType expected =
              !active ? sentinel
                      : (inSafeBox ? oldReference[idx] : newReference[idx]);
          check.near(label.c_str(), resultHost[idx], expected, i, j, k);
        }
      }
    }
  }
  return check.failures;
}

std::bitset<kCases.size()> selectedCases(int argc, char** argv) {
  std::bitset<kCases.size()> selected;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--case") != 0)
      continue;
    if (++i == argc)
      throw std::runtime_error("--case requires a name");
    const std::string name = argv[i];
    if (name == "all") {
      selected.set();
      continue;
    }
    const auto it =
        std::find_if(kCases.begin(), kCases.end(),
                     [&](const NamedCase& c) { return name == c.name; });
    if (it == kCases.end()) {
      std::string known = "all";
      for (const NamedCase& c : kCases)
        known += std::string(", ") + c.name;
      throw std::runtime_error("unknown --case '" + name + "'; expected " +
                               known);
    }
    selected.set(it - kCases.begin());
  }
  if (selected.none())
    selected.set();
  return selected;
}

void reportCaseResult(const char* name, int failures) {
  if (failures == 0) {
    std::cout << "gpuMaxwellSolverTest " << name << " PASS\n";
  } else {
    std::cerr << "gpuMaxwellSolverTest " << name << " FAIL: " << failures
              << " mismatches\n";
  }
}

bool selectDeviceForRank(int rank) {
  MPI_Comm sharedComm = MPI_COMM_NULL;
  MPI_Comm_split_type(MPIdata::get_PicGlobalComm(), MPI_COMM_TYPE_SHARED, 0,
                      MPI_INFO_NULL, &sharedComm);

  int sharedRank = 0;
  MPI_Comm_rank(sharedComm, &sharedRank);

  int deviceCount = 0;
  cudaError_t err = cudaGetDeviceCount(&deviceCount);
  if (err != cudaSuccess || deviceCount == 0) {
    if (rank == 0) {
      std::cerr
          << "GPU Maxwell solver test requires a visible CUDA/HIP device.\n";
    }
    MPI_Comm_free(&sharedComm);
    return false;
  }

  cudaErrChk(cudaSetDevice(sharedRank % deviceCount));
  MPI_Comm_free(&sharedComm);
  return true;
}

template <size_t N>
void setAll(std::array<arr3_double, N> fields, double value) {
  for (arr3_double& field : fields) {
    field.setall(value);
  }
}

void zeroFields(EMfields3D& fields) {
  fields.setZeroDensities();
  setAll(
      std::array<arr3_double, 13>{
          fields.getEx(), fields.getEy(), fields.getEz(), fields.getBx(),
          fields.getBy(), fields.getBz(), fields.getBxc(), fields.getByc(),
          fields.getBzc(), fields.getBx_ext(), fields.getBy_ext(),
          fields.getBz_ext(), fields.getPHI()},
      0.0);
}

FieldArray electricFields(EMfields3D& fields) {
  return {fields.getEx(), fields.getEy(), fields.getEz()};
}

FieldArray magneticNodeFields(EMfields3D& fields) {
  return {fields.getBx(), fields.getBy(), fields.getBz()};
}

FieldArray magneticCenterFields(EMfields3D& fields) {
  return {fields.getBxc(), fields.getByc(), fields.getBzc()};
}

GpuFieldPtrs gpuElectricFields(EMfields3D& fields) {
  return {&fields.gpuEx(), &fields.gpuEy(), &fields.gpuEz()};
}

GpuFieldPtrs gpuThetaElectricFields(EMfields3D& fields) {
  return {&fields.gpuExth(), &fields.gpuEyth(), &fields.gpuEzth()};
}

GpuFieldPtrs gpuMoverElectricFields(EMfields3D& fields) {
  return {&fields.gpuExForPcls(), &fields.gpuEyForPcls(),
          &fields.gpuEzForPcls()};
}

GpuFieldPtrs gpuMagneticNodeFields(EMfields3D& fields) {
  return {&fields.gpuBxn(), &fields.gpuByn(), &fields.gpuBzn()};
}

GpuFieldPtrs gpuMagneticCenterFields(EMfields3D& fields) {
  return {&fields.gpuBxc(), &fields.gpuByc(), &fields.gpuBzc()};
}

FieldBounds fullBounds(const arr3_double& field) {
  return {0, field.dim1(), 0, field.dim2(), 0, field.dim3()};
}

FieldBounds interiorBounds(const arr3_double& field) {
  return {1, field.dim1() - 1, 1, field.dim2() - 1, 1, field.dim3() - 1};
}

FieldBounds ownedPeriodicNodeBounds(const arr3_double& field) {
  // The high proper node of each subdomain is the low proper node of its
  // periodic neighbor.  Excluding all local high faces counts each global node
  // exactly once, including edges and corners.
  return {1, field.dim1() - 2, 1, field.dim2() - 2, 1, field.dim3() - 2};
}

template <typename Func>
void forEachIndex(const FieldBounds& bounds, Func func) {
  for (size_t i = bounds.iBegin; i < bounds.iEnd; i++) {
    for (size_t j = bounds.jBegin; j < bounds.jEnd; j++) {
      for (size_t k = bounds.kBegin; k < bounds.kEnd; k++) {
        func(i, j, k);
      }
    }
  }
}

void setFieldPoint(FieldArray& fields, size_t i, size_t j, size_t k,
                   const Vec3& values) {
  for (size_t component = 0; component < fields.size(); component++) {
    fields[component].fetch(i, j, k) = values[component];
  }
}

template <typename ExpectedValues>
void checkElectric(const FieldArray& fields, Check& check,
                   const FieldBounds& bounds, const FieldLabels& labels,
                   ExpectedValues expectedValues) {
  forEachIndex(bounds, [&](size_t i, size_t j, size_t k) {
    const Vec3 expected = expectedValues(i, j, k);
    for (size_t component = 0; component < fields.size(); component++) {
      check.near(labels[component], fields[component].get(i, j, k),
                 expected[component], i, j, k);
    }
  });
}

Vec3 manufacturedE(const GridPoint& point, const WaveNumbers& wave) {
  const double x = wave.x * point.x;
  const double y = wave.y * point.y;
  const double z = wave.z * point.z;
  return {0.70 + 0.17 * std::sin(x) * std::cos(y) + 0.11 * std::cos(z) +
              0.07 * std::sin(x + y + z),
          -0.35 + 0.13 * std::cos(x) * std::sin(y) + 0.09 * std::sin(z) +
              0.05 * std::cos(x - 2.0 * z),
          0.22 + 0.15 * std::sin(z) * std::cos(x) +
              0.06 * std::sin(y + 2.0 * x)};
}

Vec3 manufacturedB(const GridPoint& point, const WaveNumbers& wave,
                   const TestInput& input) {
  const double x = wave.x * point.x;
  const double y = wave.y * point.y;
  const double z = wave.z * point.z;
  return {input.backgroundB[0] + 0.08 * std::cos(x) * std::sin(y) * std::sin(z),
          input.backgroundB[1] + 0.06 * std::sin(x + y) * std::cos(z),
          input.backgroundB[2] + 0.07 * std::sin(x) * std::cos(y - z)};
}

double manufacturedDensity(const GridPoint& point, const WaveNumbers& wave,
                           const TestInput& input) {
  const double x = wave.x * point.x;
  const double y = wave.y * point.y;
  const double z = wave.z * point.z;
  return input.density *
         (1.0 + 0.12 * std::sin(x) * std::cos(y) + 0.07 * std::cos(z));
}

WaveNumbers waveNumbers(const TestInput& input) {
  return {2.0 * kPi / input.Lx, 2.0 * kPi / input.Ly, 2.0 * kPi / input.Lz};
}

GridPoint nodePoint(const Grid3DCU& grid, size_t i, size_t j, size_t k) {
  return {grid.getXN(static_cast<int>(i)), grid.getYN(static_cast<int>(j)),
          grid.getZN(static_cast<int>(k))};
}

GridPoint centerPoint(const Grid3DCU& grid, size_t i, size_t j, size_t k) {
  return {grid.getXC(static_cast<int>(i)), grid.getYC(static_cast<int>(j)),
          grid.getZC(static_cast<int>(k))};
}

ObliqueWave makeObliqueWave(const TestInput& input) {
  const WaveNumbers waveVector = {2.0 * kPi / input.Lx, 2.0 * kPi / input.Ly,
                                  2.0 * kPi / input.Lz};
  const double magnitude =
      std::sqrt(waveVector.x * waveVector.x + waveVector.y * waveVector.y +
                waveVector.z * waveVector.z);

  // For a cubic domain k is parallel to (1,1,1).  Both polarization vectors
  // are unit length, perpendicular to k, and have no zero component.  The
  // magnetic polarization is khat x electricPolarization, matching the
  // production signs dE/dt = c curl(B), dB/dt = -c curl(E).
  return {
      waveVector,
      {1.0 / std::sqrt(14.0), 2.0 / std::sqrt(14.0), -3.0 / std::sqrt(14.0)},
      {-5.0 / std::sqrt(42.0), 4.0 / std::sqrt(42.0), 1.0 / std::sqrt(42.0)},
      input.c * magnitude};
}

WaveState continuumWaveState(const ObliqueWave& wave, double time) {
  return {1.0, wave.angularFrequency * time};
}

WaveState backwardEulerWaveState(const ObliqueWave& wave, double dt,
                                 int steps) {
  // Exact continuous-space backward-Euler amplification
  // (1 + i*omega*dt)^(-steps), expressed as decay and phase advance.
  const double scaledFrequency = wave.angularFrequency * dt;
  return {
      std::exp(-0.5 * steps * std::log1p(scaledFrequency * scaledFrequency)),
      steps * std::atan(scaledFrequency)};
}

Vec3 obliqueWaveField(const GridPoint& point, const ObliqueWave& wave,
                      const WaveState& state, const Vec3& polarization) {
  const double phase = wave.waveVector.x * point.x +
                       wave.waveVector.y * point.y +
                       wave.waveVector.z * point.z - state.phaseAdvance;
  const double value = state.amplitude * std::cos(phase);
  return {polarization[0] * value, polarization[1] * value,
          polarization[2] * value};
}

Vec3 obliqueElectric(const GridPoint& point, const ObliqueWave& wave,
                     const WaveState& state) {
  return obliqueWaveField(point, wave, state, wave.electricPolarization);
}

Vec3 obliqueMagnetic(const GridPoint& point, const ObliqueWave& wave,
                     const WaveState& state) {
  return obliqueWaveField(point, wave, state, wave.magneticPolarization);
}

void initializeObliqueWave(EMfields3D& fields, const Grid3DCU& grid,
                           const ObliqueWave& wave) {
  zeroFields(fields);

  constexpr WaveState initialState = {1.0, 0.0};
  FieldArray electric = electricFields(fields);
  FieldArray magneticNode = magneticNodeFields(fields);
  forEachIndex(fullBounds(electric[0]), [&](size_t i, size_t j, size_t k) {
    const GridPoint point = nodePoint(grid, i, j, k);
    setFieldPoint(electric, i, j, k,
                  obliqueElectric(point, wave, initialState));
    setFieldPoint(magneticNode, i, j, k,
                  obliqueMagnetic(point, wave, initialState));
  });

  FieldArray magneticCenter = magneticCenterFields(fields);
  forEachIndex(fullBounds(magneticCenter[0]),
               [&](size_t i, size_t j, size_t k) {
                 setFieldPoint(magneticCenter, i, j, k,
                               obliqueMagnetic(centerPoint(grid, i, j, k), wave,
                                               initialState));
               });
}

void accumulatePointError(const FieldArray& numerical, const Vec3& exact,
                          size_t i, size_t j, size_t k, double& error2,
                          double& reference2, double& maxError) {
  for (size_t component = 0; component < kComponentCount; component++) {
    const double difference =
        numerical[component].get(i, j, k) - exact[component];
    error2 += difference * difference;
    reference2 += exact[component] * exact[component];
    maxError = std::max(maxError, std::fabs(difference));
  }
}

WaveError measureObliqueWaveError(EMfields3D& fields, const Grid3DCU& grid,
                                  const ObliqueWave& wave,
                                  const WaveState& reference) {
  const FieldArray electric = electricFields(fields);
  const FieldArray magneticCenter = magneticCenterFields(fields);

  std::array<double, 4> localSums = {0.0, 0.0, 0.0, 0.0};
  std::array<double, 2> localMaxima = {0.0, 0.0};
  std::array<unsigned long long, 2> localCounts = {0, 0};

  forEachIndex(ownedPeriodicNodeBounds(electric[0]), [&](size_t i, size_t j,
                                                         size_t k) {
    accumulatePointError(
        electric, obliqueElectric(nodePoint(grid, i, j, k), wave, reference), i,
        j, k, localSums[0], localSums[1], localMaxima[0]);
    localCounts[0]++;
  });

  forEachIndex(
      interiorBounds(magneticCenter[0]), [&](size_t i, size_t j, size_t k) {
        accumulatePointError(
            magneticCenter,
            obliqueMagnetic(centerPoint(grid, i, j, k), wave, reference), i, j,
            k, localSums[2], localSums[3], localMaxima[1]);
        localCounts[1]++;
      });

  std::array<double, 4> globalSums = {};
  std::array<double, 2> globalMaxima = {};
  std::array<unsigned long long, 2> globalCounts = {};
  MPI_Allreduce(localSums.data(), globalSums.data(),
                static_cast<int>(localSums.size()), MPI_DOUBLE, MPI_SUM,
                MPIdata::get_PicGlobalComm());
  MPI_Allreduce(localMaxima.data(), globalMaxima.data(),
                static_cast<int>(localMaxima.size()), MPI_DOUBLE, MPI_MAX,
                MPIdata::get_PicGlobalComm());
  MPI_Allreduce(localCounts.data(), globalCounts.data(),
                static_cast<int>(localCounts.size()), MPI_UNSIGNED_LONG_LONG,
                MPI_SUM, MPIdata::get_PicGlobalComm());

  const double electricL2 = std::sqrt(globalSums[0] / globalSums[1]);
  const double magneticL2 = std::sqrt(globalSums[2] / globalSums[3]);
  const double combinedL2 = std::sqrt((globalSums[0] + globalSums[2]) /
                                      (globalSums[1] + globalSums[3]));
  return {electricL2,      magneticL2,      combinedL2,     globalMaxima[0],
          globalMaxima[1], globalCounts[0], globalCounts[1]};
}

void initializeManufacturedFields(EMfields3D& fields, const Grid3DCU& grid,
                                  const TestInput& input) {
  zeroFields(fields);

  FieldArray electric = electricFields(fields);
  FieldArray magneticNode = magneticNodeFields(fields);
  arr3_double density = fields.getRHOns(0);

  const WaveNumbers wave = waveNumbers(input);
  forEachIndex(fullBounds(electric[0]), [&](size_t i, size_t j, size_t k) {
    const GridPoint point = nodePoint(grid, i, j, k);
    const Vec3 e = manufacturedE(point, wave);
    const Vec3 b = manufacturedB(point, wave, input);
    setFieldPoint(electric, i, j, k, e);
    setFieldPoint(magneticNode, i, j, k, b);
    density.fetch(i, j, k) = manufacturedDensity(point, wave, input);
  });

  FieldArray magneticCenter = magneticCenterFields(fields);
  forEachIndex(
      fullBounds(magneticCenter[0]), [&](size_t i, size_t j, size_t k) {
        setFieldPoint(magneticCenter, i, j, k,
                      manufacturedB(centerPoint(grid, i, j, k), wave, input));
      });
}

void checkManufactured(EMfields3D& fields, Check& check, const Grid3DCU& grid,
                       const TestInput& input) {
  const FieldArray electric = electricFields(fields);
  const WaveNumbers wave = waveNumbers(input);

  checkElectric(electric, check, interiorBounds(electric[0]),
                kManufacturedLabels, [&](size_t i, size_t j, size_t k) {
                  return manufacturedE(nodePoint(grid, i, j, k), wave);
                });
}

struct GpuReductionScratch {
  GpuReductionScratch() { gpuBlasAllocScratch(&ptr); }
  ~GpuReductionScratch() { gpuBlasFreeScratch(ptr); }

  GpuReductionScratch(const GpuReductionScratch&) = delete;
  GpuReductionScratch& operator=(const GpuReductionScratch&) = delete;

  cudaSolverType* ptr = nullptr;
  // the page-locked host slot of the result
  PinnedVector<cudaSolverType> result = PinnedVector<cudaSolverType>(1);
};

double localNorm2(const GPUKrylovVector& values, GpuReductionScratch& scratch,
                  cudaStream_t stream) {
  return gpuNorm2(values.devPtr(), values.size(), scratch.ptr,
                  scratch.result.data(), stream);
}

double localNorm2Sum(const ConstGpuFieldPtrs& fields,
                     GpuReductionScratch& scratch, cudaStream_t stream) {
  double sum = 0.0;
  for (const GPUFieldArray3* field : fields) {
    sum += gpuNorm2(field->devPtr(), field->size(), scratch.ptr,
                    scratch.result.data(), stream);
  }
  return sum;
}

void checkNonZeroGlobalNorm(Check& check, int rank, double localSquaredNorm,
                            double tolerance, const char* message) {
  double globalNorm2 = 0.0;
  MPI_Allreduce(&localSquaredNorm, &globalNorm2, 1, MPI_DOUBLE, MPI_SUM,
                MPIdata::get_PicGlobalComm());
  if (rank == 0 && globalNorm2 <= tolerance * tolerance) {
    check.fail(message);
  }
}

void prepareManufacturedMoments(EMfields3D& fields) {
  fields.gpuCommunicateGhostP2G_AllSpecies();
  fields.gpuSetZeroDerivedMoments();
  fields.gpuSumOverSpecies();
  fields.gpuInterpDensitiesN2C();
  fields.gpuCalculateHatFunctions();
}

void zeroGpuFields(GpuFieldPtrs fields, cudaStream_t stream) {
  for (GPUFieldArray3* field : fields) {
    field->setAll(0.0, stream);
  }
}

/** The size values of the device array d, once the work queued on stream
 *  is done. */
PinnedVector<cudaSolverType> toHost(const cudaSolverType* d, size_t size,
                                    cudaStream_t stream) {
  PinnedVector<cudaSolverType> h(size);
  cudaErrChk(cudaStreamSynchronize(stream));
  cudaErrChk(cudaMemcpy(h.data(), d, size * sizeof(cudaSolverType),
                        cudaMemcpyDeviceToHost));
  return h;
}

/** n values uniform in [-1, 1), from a generator seeded with seed. */
PinnedVector<cudaSolverType> randomValues(size_t n, unsigned seed) {
  std::mt19937_64 gen(seed);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  PinnedVector<cudaSolverType> v(n);
  for (auto& value : v)
    value = uniform(gen);
  return v;
}

int maxwellVectorSize(const Grid3DCU& grid) {
  return static_cast<int>(kComponentCount) * (grid.getNXN() - 2) *
         (grid.getNYN() - 2) * (grid.getNZN() - 2);
}

void electricToSolver(GPUKrylovVector& target, EMfields3D& fields,
                      const Grid3DCU& grid, cudaStream_t stream) {
  gpuPhys2Solver3(target.devPtr(), fields.gpuEx().devPtr(),
                  fields.gpuEy().devPtr(), fields.gpuEz().devPtr(),
                  grid.getNXN(), grid.getNYN(), grid.getNZN(), stream);
}

void solverToElectric(EMfields3D& fields, const GPUKrylovVector& source,
                      const Grid3DCU& grid, cudaStream_t stream) {
  gpuSolver2Phys3(fields.gpuEx().devPtr(), fields.gpuEy().devPtr(),
                  fields.gpuEz().devPtr(), source.devPtr(), grid.getNXN(),
                  grid.getNYN(), grid.getNZN(), stream);
}

/** A uniform E in a periodic box without charge or B solves the step exactly:
 *  the solve starts at a zero residual and returns it. */
void checkUniformElectric(EMfields3D& fields, Check& check) {
  const cudaStream_t stream = fields.gpuSolverStream();
  zeroFields(fields);
  FieldArray electric = electricFields(fields);
  for (size_t c = 0; c < kComponentCount; c++)
    electric[c].setall(kUniformElectric[c]);
  fields.gpuSolverSyncH2D(stream);
  fields.gpuCalculateE(0);
  fields.gpuAdvanceE(); // E^n -> E(n+1), normally done by gpuCalculateB
  fields.gpuSolverSyncD2H(FieldOutputArrays::all(), stream);
  checkElectric(electric, check, fullBounds(electric[0]), kUniformLabels,
                [](size_t, size_t, size_t) { return kUniformElectric; });

  // No Poisson solve in this case. A uniform E has zero divergence, so
  // a constant charge tests the absolute scale and the unprojected mean.
  fields.gpuRhoc().setAll(0.25, stream);
  check.near("Gauss RMS without cleaning",
             fields.getFieldDiagnostics().gaussRms, M_PI, 0, 0, 0);
  fields.gpuRhoc().setAll(0.0, stream);
  check.near("neutral Gauss RMS", fields.getFieldDiagnostics().gaussRms, 0.0, 0,
             0, 0);
}

// Use the physical order independently of the production mapping. A swapped
// pair can otherwise survive a host-to-device-to-host round trip.
void checkMomentComponents(EMfields3D& fields, Check& check) {
  const auto stream = fields.gpuSolverStream();
  std::array host{fields.getRHOns(), fields.getJxs(),   fields.getJys(),
                  fields.getJzs(),   fields.getpXXsn(), fields.getpXYsn(),
                  fields.getpXZsn(), fields.getpYYsn(), fields.getpYZsn(),
                  fields.getpZZsn()};
  const std::array device{
      fields.gpuRhons().devPtr(), fields.gpuJxs().devPtr(),
      fields.gpuJys().devPtr(),   fields.gpuJzs().devPtr(),
      fields.gpuPXXsn().devPtr(), fields.gpuPXYsn().devPtr(),
      fields.gpuPXZsn().devPtr(), fields.gpuPYYsn().devPtr(),
      fields.gpuPYZsn().devPtr(), fields.gpuPZZsn().devPtr()};
  if (device != fields.speciesMoments(0))
    check.fail("device moment plane order");
  zeroFields(fields);
  for (size_t c = 0; c < host.size(); ++c)
    host[c].set(0, 1, 1, 1, c + 1);
  fields.gpuSolverSyncH2D(stream);
  fields.setZeroPrimaryMoments();
  FieldOutputArrays mask;
  mask.pressure = true;
  fields.gpuSolverSyncD2H(mask, stream);
  for (int c = 0; c < 4; ++c)
    check.near("unselected bulk", host[c].get(0, 1, 1, 1), 0, c, 0, 0);

  const char* tags[] = {"PXX", "PXY", "PXZ", "PYY", "PYZ", "PZZ"};
  const char* labels[] = {"Pxx", "Pxy", "Pxz", "Pyy", "Pyz", "Pzz"};
  for (int c = 0; c < 6; ++c) {
    const OutputVariable v{Quantity::Pressure, 0, c};
    if (std::strcmp(v.name(), tags[c]) ||
        std::strcmp(Moments::Names.diagnostic[4 + c], labels[c]))
      check.fail("pressure output or diagnostic label");
    check.near(tags[c], *fieldOutput::tensor(fields, v).row(0, 1, 1, 1), 5 + c,
               c, 0, 0);
  }
  mask = {};
  mask.speciesRho = mask.speciesJ = true;
  fields.gpuSolverSyncD2H(mask, stream);
  for (size_t c = 0; c < host.size(); ++c)
    check.near("host moment", host[c].get(0, 1, 1, 1), c + 1, c, 0, 0);
}

void runManufacturedCase(EMfields3D& fields, Grid3DCU& grid,
                         const TestInput& input, int rank, Check& check) {
  checkMomentComponents(fields, check);
  checkUniformElectric(fields, check);
  const cudaStream_t stream = fields.gpuSolverStream();
  initializeManufacturedFields(fields, grid, input);
  fields.gpuSolverSyncH2D(stream);
  prepareManufacturedMoments(fields);

  const int nMaxwell = maxwellVectorSize(grid);
  GPUKrylovVector exact(nMaxwell);
  GPUKrylovVector rhs(nMaxwell);
  GPUKrylovVector sourceOnly(nMaxwell);
  GPUKrylovVector oldElectric(nMaxwell);

  electricToSolver(exact, fields, grid, stream);

  GPUFieldArray3 muX(grid.getNXN(), grid.getNYN(), grid.getNZN());
  GPUFieldArray3 muY(grid.getNXN(), grid.getNYN(), grid.getNZN());
  GPUFieldArray3 muZ(grid.getNXN(), grid.getNYN(), grid.getNZN());
  fields.gpuMUdot(muX, muY, muZ, fields.gpuEx(), fields.gpuEy(),
                  fields.gpuEz());

  GpuReductionScratch reductionScratch;
  checkNonZeroGlobalNorm(
      check, rank, localNorm2Sum({&muX, &muY, &muZ}, reductionScratch, stream),
      input.comparisonTolerance,
      "manufactured MUdot is zero; density/B setup is not exercising the "
      "full Maxwell operator");

  // Check the first power step against (v, A v) / (v, v) over all ranks.
  const auto comm = fields.get_vct().getFieldComm();
  const double v = 1.0 / std::sqrt(double(nMaxwell));
  gpuEqValue(sourceOnly.devPtr(), v, nMaxwell, stream);
  fields.gpuMaxwellImage(rhs.devPtr(), sourceOnly.devPtr());
  double dot[2] = {0, nMaxwell * v * v};
  for (double av : toHost(rhs.devPtr(), nMaxwell, stream))
    dot[0] += v * av;
  MPI_Allreduce(MPI_IN_PLACE, dot, 2, MPI_DOUBLE, MPI_SUM, comm);
  const auto image = fields.gpuMaxwellImageFn();
  check.near("global Rayleigh quotient",
             fields.gpuEstimateMaxEigenvalue(image, nMaxwell, 1, comm),
             dot[0] / dot[1], 0, 0, 0);

  fields.gpuMaxwellImage(rhs.devPtr(), exact.devPtr());

  // A collapsed Chebyshev interval gives x = x0 + (b - A*x0)/theta.
  // Reuse the temporary vector before building the physical source below.
  sourceOnly.setZero(stream);
  fields.gpuChebyshevSolve(sourceOnly.devPtr(), nMaxwell, rhs.devPtr(), image,
                           3, 2.0, 2.0, comm);
  PinnedVector<cudaSolverType> correction(nMaxwell), b(nMaxwell);
  sourceOnly.copyToHost(correction.data(), stream);
  rhs.copyToHost(b.data(), stream);
  cudaErrChk(cudaStreamSynchronize(stream));
  for (int i = 0; i < nMaxwell; ++i)
    check.near("single eigenvalue correction", correction[i], b[i] / 2, i, 0,
               0);

  zeroGpuFields(gpuElectricFields(fields), stream);
  fields.gpuMaxwellSource(sourceOnly.devPtr());

  checkNonZeroGlobalNorm(
      check, rank, localNorm2(sourceOnly, reductionScratch, stream),
      input.comparisonTolerance,
      "manufactured Maxwell source contribution is zero; gpuMaxwellSource is "
      "not exercising the real RHS path");

  gpuSubRes(oldElectric.devPtr(), rhs.devPtr(), sourceOnly.devPtr(),
            oldElectric.size(), stream);

  solverToElectric(fields, oldElectric, grid, stream);
  fields.gpuCalculateE(0);
  fields.gpuAdvanceE(); // E^n -> E(n+1), normally done by gpuCalculateB
  fields.gpuSolverSyncD2H(FieldOutputArrays::all(), stream);
  checkManufactured(fields, check, grid, input);
}

void runInflowLayersCase(EMfields3D& fields, Grid3DCU& grid,
                         const TestInput& input, int rank, Check& check) {
  const cudaStream_t stream = fields.gpuSolverStream();
  initializeManufacturedFields(fields, grid, input);
  fields.gpuSolverSyncH2D(stream);
  // Check startup separately: later layer fills can hide a wrong edge row.
  const VirtualTopology3D& vct = fields.get_vct();
  const bool owns[kFaces] = {vct.neighbour(FACE_XL) == MPI_PROC_NULL,
                             false,
                             vct.neighbour(FACE_YL) == MPI_PROC_NULL,
                             vct.neighbour(FACE_YR) == MPI_PROC_NULL,
                             false,
                             false};
  const int L = input.inflowLayers;
  auto layerDeviation = [&](const PinnedVector<cudaSolverType>& a,
                            const int n[3], int f, double value,
                            bool faceOnly) {
    const int dir = f / 2;
    const int first = f % 2 ? n[dir] - L - 1 : 0;
    const int last = f % 2 ? n[dir] - 1 : L;
    int lo[3] = {1, 1, 1}, hi[3] = {n[0] - 2, n[1] - 2, n[2] - 2};
    lo[dir] = faceOnly ? (f % 2 ? n[dir] - 2 : 1) : first;
    hi[dir] = faceOnly ? lo[dir] : last;
    double dev = 0.0;
    for (int i = lo[0]; i <= hi[0]; i++)
      for (int j = lo[1]; j <= hi[1]; j++)
        for (int k = lo[2]; k <= hi[2]; k++)
          dev = std::max(
              dev, std::fabs(a[((size_t)i * n[1] + j) * n[2] + k] - value));
    return dev;
  };
  // the deviation of three field components from a uniform value over the
  // layers of every inflow face this rank owns
  auto inflowDeviation = [&](const GpuFieldPtrs& a, const int n[3],
                             const Vec3& value, bool faceOnly) {
    const size_t size = (size_t)n[0] * n[1] * n[2];
    double dev = 0.0;
    for (int c = 0; c < 3; c++) {
      const PinnedVector<cudaSolverType> h =
          toHost(a[c]->devPtr(), size, stream);
      for (int f = 0; f < 6; f++)
        if (owns[f])
          dev = std::max(dev, layerDeviation(h, n, f, value[c], faceOnly));
    }
    return dev;
  };

  const int nodes[3] = {grid.getNXN(), grid.getNYN(), grid.getNZN()};
  const int cells[3] = {grid.getNXC(), grid.getNYC(), grid.getNZC()};
  const Vec3 e0 = input.driftElectric();
  if (inflowDeviation(gpuElectricFields(fields), nodes, e0, true) != 0.0)
    check.fail("initial inflow E differs from E0 on a face or shared edge");
  prepareManufacturedMoments(fields);
  fields.gpuCalculateE(0);
  double local[3];
  local[0] = inflowDeviation(gpuThetaElectricFields(fields), nodes, e0, false);
  local[1] = inflowDeviation(gpuMoverElectricFields(fields), nodes, e0, false);

  fields.gpuCalculateB(0);
  local[2] = inflowDeviation(gpuMagneticCenterFields(fields), cells,
                             input.backgroundB, false);

  double global[3];
  MPI_Allreduce(local, global, 3, MPI_DOUBLE, MPI_MAX,
                MPIdata::get_PicGlobalComm());
  if (rank == 0) {
    std::cout << "inflow-layers: on the layers 0.." << L
              << " of the inflow faces, max |E - E0| = " << global[0]
              << " (solved), " << global[1]
              << " (smoothed), max |B - B0| = " << global[2] << "\n";
    if (!fields.smoothingOn())
      check.fail("the case runs without smoothing");
    if (global[0] != 0.0 || global[1] != 0.0)
      check.fail("E on the inflow layers is not E0");
    if (global[2] != 0.0)
      check.fail("B on the inflow layers is not B0");
  }
}

void runConductorWallCase(EMfields3D& fields, Grid3DCU& grid,
                          const TestInput& input, int rank, Check& check) {
  const cudaStream_t stream = fields.gpuSolverStream();
  initializeManufacturedFields(fields, grid, input);
  fields.gpuSolverSyncH2D(stream);
  prepareManufacturedMoments(fields);

  const int nxn = grid.getNXN(), nyn = grid.getNYN(), nzn = grid.getNZN();
  const int nxc = grid.getNXC(), nyc = grid.getNYC(), nzc = grid.getNZC();
  const size_t nodes = (size_t)nxn * nyn * nzn;
  const size_t cells = (size_t)nxc * nyc * nzc;
  auto node = [&](int i, int j, int k) {
    return ((size_t)i * nyn + j) * nzn + k;
  };
  auto cell = [&](int i, int j, int k) {
    return ((size_t)i * nyc + j) * nzc + k;
  };
  GPUFieldArray3 div(nxn, nyn, nzn);
  cudaErrChk(cudaDeviceSynchronize());
  auto divergence = [&]() {
    gpuDivC2N(div.devPtr(), fields.gpuBxc().devPtr(), fields.gpuByc().devPtr(),
              fields.gpuBzc().devPtr(), nxn, nyn, nzn, grid.get_invdx(),
              grid.get_invdy(), grid.get_invdz(), stream);
    return toHost(div.devPtr(), nodes, stream);
  };

  // the wall faces of this rank: (face node plane, first cell plane)
  const VirtualTopology3D& vct = fields.get_vct();
  std::vector<std::array<int, 2>> walls;
  if (vct.getXleft_neighbor() == MPI_PROC_NULL)
    walls.push_back({1, 1});
  if (vct.getXright_neighbor() == MPI_PROC_NULL)
    walls.push_back({nxn - 2, nxc - 2});

  // the wall value on the face nodes: W, the mean of the 4 face nodes of a
  // cell face, from the initial node B_x, averaged over the 4 cells of the
  // node
  const PinnedVector<cudaSolverType> bx0 =
      toHost(fields.gpuBxn().devPtr(), nodes, stream);
  auto wallValue = [&](int i, int j, int k) { // W of the cell face (j, k)
    return 0.25 * (bx0[node(i, j, k)] + bx0[node(i, j + 1, k)] +
                   bx0[node(i, j, k + 1)] + bx0[node(i, j + 1, k + 1)]);
  };
  std::vector<double> expected(nodes, 0.0);
  for (const auto& w : walls)
    for (int j = 1; j < nyn - 1; j++)
      for (int k = 1; k < nzn - 1; k++)
        expected[node(w[0], j, k)] =
            0.25 * (wallValue(w[0], j - 1, k - 1) + wallValue(w[0], j, k - 1) +
                    wallValue(w[0], j - 1, k) + wallValue(w[0], j, k));
  const PinnedVector<cudaSolverType> div0 = divergence();
  const PinnedVector<cudaSolverType> bxc0 =
      toHost(fields.gpuBxc().devPtr(), cells, stream);

  // the deviation of the ghost nodes of a node field from its image in the
  // wall: odd about the face value (2 face - node 2) or even (node 2)
  auto imageDeviation = [&](const PinnedVector<cudaSolverType>& a, bool odd) {
    double dev = 0.0;
    for (const auto& w : walls) {
      const int face = w[0];
      const int ghost = face == 1 ? 0 : nxn - 1;
      const int second = face == 1 ? 2 : nxn - 3;
      for (int j = 1; j < nyn - 1; j++)
        for (int k = 1; k < nzn - 1; k++) {
          const double image =
              odd ? 2.0 * a[node(face, j, k)] - a[node(second, j, k)]
                  : a[node(second, j, k)];
          dev = std::max(dev, std::fabs(a[node(ghost, j, k)] - image));
        }
    }
    return dev;
  };
  // max |value| over the face nodes of the walls
  auto wallMax = [&](const PinnedVector<cudaSolverType>& a) {
    double m = 0.0;
    for (const auto& w : walls)
      for (int j = 1; j < nyn - 1; j++)
        for (int k = 1; k < nzn - 1; k++)
          m = std::max(m, std::fabs(a[node(w[0], j, k)]));
    return m;
  };
  if (!fields.smoothingOn())
    check.fail("the case runs without smoothing");
  const GpuFieldPtrs electric[] = {gpuThetaElectricFields(fields),
                                   gpuMoverElectricFields(fields)};
  const auto nodeB = gpuMagneticNodeFields(fields);

  // the Gauss residual divN2C(E^n) - 4 pi rho_c on the interior cells
  GPUFieldArray3 gauss(nxc, nyc, nzc);
  cudaErrChk(cudaDeviceSynchronize());
  auto gaussResidual = [&]() {
    gpuDivN2C(gauss.devPtr(), fields.gpuEx().devPtr(), fields.gpuEy().devPtr(),
              fields.gpuEz().devPtr(), nxc, nyc, nzc, grid.get_invdx(),
              grid.get_invdy(), grid.get_invdz(), stream);
    const PinnedVector<cudaSolverType> d =
        toHost(gauss.devPtr(), cells, stream);
    const PinnedVector<cudaSolverType> rho =
        toHost(fields.gpuRhoc().devPtr(), cells, stream);
    double r = 0.0, sum = 0.0;
    for (int i = 1; i < nxc - 1; i++)
      for (int j = 1; j < nyc - 1; j++)
        for (int k = 1; k < nzc - 1; k++) {
          const auto p = cell(i, j, k);
          const double residual = d[p] - 4.0 * M_PI * rho[p];
          r = std::max(r, std::fabs(residual));
          sum += residual * residual;
        }
    MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM,
                  vct.getFieldComm());
    const double count = double(input.nxc) * input.nyc * input.nzc;
    FieldOutputArrays mask;
    mask.E = mask.cellB = mask.speciesRho = mask.speciesJ = true;
    fields.gpuSolverSyncD2H(mask, stream);
    check.near("Gauss RMS", fields.getFieldDiagnostics().gaussRms,
               std::sqrt(sum / count), 0, 0, 0);
    return r;
  };
  const auto storedE = gpuElectricFields(fields);

  // max over the cycles of |B_x - wall value| and |div - div0| on the face
  // nodes, of the change of B_x in the first cells, of |E_t| on the face
  // nodes, of the ghost nodes' deviation from the image (x is normal); of
  // E^n after its cleaning: |E_t| on the face nodes and the deviation of its
  // ghost nodes; the Gauss residual of E^n before the first cleaning and
  // after each
  double local[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  local[7] = gaussResidual();
  for (int cycle = 0; cycle < 3; cycle++) {
    fields.gpuCalculateE(cycle);
    for (int c = 0; c < 3; c++) {
      const PinnedVector<cudaSolverType> h =
          toHost(storedE[c]->devPtr(), nodes, stream);
      if (c != 0)
        local[5] = std::max(local[5], wallMax(h));
      local[6] = std::max(local[6], imageDeviation(h, c != 0));
    }
    local[8] = std::max(local[8], gaussResidual());
    for (const auto& E : electric)
      for (int c = 0; c < 3; c++) {
        const PinnedVector<cudaSolverType> h =
            toHost(E[c]->devPtr(), nodes, stream);
        if (c != 0)
          local[3] = std::max(local[3], wallMax(h));
        local[4] = std::max(local[4], imageDeviation(h, c != 0));
      }
    fields.gpuCalculateB(cycle);
    for (int c = 0; c < 3; c++)
      local[4] = std::max(
          local[4],
          imageDeviation(toHost(nodeB[c]->devPtr(), nodes, stream), c == 0));
    const PinnedVector<cudaSolverType> bx =
        toHost(fields.gpuBxn().devPtr(), nodes, stream);
    const PinnedVector<cudaSolverType> d = divergence();
    const PinnedVector<cudaSolverType> bxc =
        toHost(fields.gpuBxc().devPtr(), cells, stream);
    for (const auto& w : walls)
      for (int j = 1; j < nyn - 1; j++)
        for (int k = 1; k < nzn - 1; k++) {
          const size_t n = node(w[0], j, k);
          local[0] = std::max(local[0], std::fabs(bx[n] - expected[n]));
          local[1] = std::max(local[1], std::fabs(d[n] - div0[n]));
          if (j < nyc - 1 && k < nzc - 1)
            local[2] = std::max(local[2], std::fabs(bxc[cell(w[1], j, k)] -
                                                    bxc0[cell(w[1], j, k)]));
        }
  }
  double global[9];
  MPI_Allreduce(local, global, 9, MPI_DOUBLE, MPI_MAX,
                MPIdata::get_PicGlobalComm());
  if (rank == 0) {
    std::cout << "conductor-wall: over 3 cycles, on the face nodes max |B_x - "
                 "wall value| = "
              << global[0] << ", max |div(B) - initial| = " << global[1]
              << ", max |E_t| = " << global[3]
              << "; max change of B_x in the first cells = " << global[2]
              << "; ghost nodes of E and B, max deviation from the image = "
              << global[4] << "\n";
    if (global[3] != 0.0)
      check.fail("E_t on the conductor face nodes is not 0");
    if (global[4] != 0.0)
      check.fail("the ghost nodes on the conductor faces are not the image "
                 "of the fields");
    if (global[0] > 1.0e-12)
      check.fail("B_x on the conductor face nodes left its wall value");
    if (global[1] > 1.0e-7)
      check.fail("div(B) on the conductor face nodes changed");
    if (global[2] < 1.0e-6)
      check.fail("B_x of the first cells did not change: the case tests "
                 "nothing");
    std::cout << "conductor-wall: div(E) cleaning of E^n, max |E_t| on the "
                 "face nodes = "
              << global[5]
              << ", ghost nodes' max deviation from the image = " << global[6]
              << "; max |div E - 4 pi rho_c| before = " << global[7]
              << ", after = " << global[8] << "\n";
    if (global[5] != 0.0)
      check.fail("the cleaning left E_t on the conductor face nodes of E^n");
    if (global[6] != 0.0)
      check.fail("the ghost nodes of the cleaned E^n are not its image");
    if (!(global[8] < 1.0e-5 * global[7]))
      check.fail("the cleaning did not remove the Gauss residual of E^n");
  }
}

void runConductorEdgesCase(EMfields3D& fields, Grid3DCU& grid,
                           const TestInput& input, int rank, Check& check) {
  const cudaStream_t stream = fields.gpuSolverStream();
  initializeManufacturedFields(fields, grid, input);
  fields.gpuSolverSyncH2D(stream);
  prepareManufacturedMoments(fields);

  const int n[3] = {grid.getNXN(), grid.getNYN(), grid.getNZN()};
  const size_t nodes = (size_t)n[0] * n[1] * n[2];
  auto node = [&](int i, int j, int k) {
    return ((size_t)i * n[1] + j) * n[2] + k;
  };
  const VirtualTopology3D& vct = fields.get_vct();
  const bool lo[3] = {vct.getXleft_neighbor() == MPI_PROC_NULL,
                      vct.getYleft_neighbor() == MPI_PROC_NULL,
                      vct.getZleft_neighbor() == MPI_PROC_NULL};
  const bool hi[3] = {vct.getXright_neighbor() == MPI_PROC_NULL,
                      vct.getYright_neighbor() == MPI_PROC_NULL,
                      vct.getZright_neighbor() == MPI_PROC_NULL};

  // the image of a random vector, the boundary rows of that image on a zero
  // vector, and the values of the identity rows written over a sentinel,
  // all back on the nodes
  const int nK = maxwellVectorSize(grid);
  const PinnedVector<cudaSolverType> hx = randomValues(nK, 777 + rank);
  std::vector<GPUFieldArray3> v, im, rows, src;
  for (int c = 0; c < 3; c++) {
    v.emplace_back(n[0], n[1], n[2]);
    im.emplace_back(n[0], n[1], n[2]);
    rows.emplace_back(n[0], n[1], n[2]);
    src.emplace_back(n[0], n[1], n[2]);
  }
  GPUKrylovVector x(nK), image(nK), rowsOnly(nK);
  // the allocations zero the arrays outside the solver stream
  cudaErrChk(cudaDeviceSynchronize());
  x.copyFromHost(hx.data(), stream);
  PinnedVector<cudaSolverType> sentinel(nodes, 7.0);
  for (int c = 0; c < 3; c++)
    src[c].copyFromHost(sentinel.data());
  // the uploads ran on the default stream, which the non-blocking solver
  // stream does not wait for
  cudaErrChk(cudaDeviceSynchronize());
  fields.gpuMaxwellImage(image.devPtr(), x.devPtr());
  // zeroed on the solver stream, which the row kernels use
  cudaErrChk(cudaMemsetAsync(rowsOnly.devPtr(), 0,
                             rowsOnly.size() * sizeof(cudaSolverType), stream));
  fields.gpuBoundaryRows(rowsOnly.devPtr());
  gpuSolver2Phys3(v[0].devPtr(), v[1].devPtr(), v[2].devPtr(), x.devPtr(), n[0],
                  n[1], n[2], stream);
  gpuSolver2Phys3(im[0].devPtr(), im[1].devPtr(), im[2].devPtr(),
                  image.devPtr(), n[0], n[1], n[2], stream);
  gpuSolver2Phys3(rows[0].devPtr(), rows[1].devPtr(), rows[2].devPtr(),
                  rowsOnly.devPtr(), n[0], n[1], n[2], stream);
  cudaSolverType* const srcPtr[3] = {src[0].devPtr(), src[1].devPtr(),
                                     src[2].devPtr()};
  fields.gpuBoundary().rowValues(srcPtr, stream);
  cudaErrChk(cudaStreamSynchronize(stream));
  std::array<PinnedVector<cudaSolverType>, 3> hv, him, hrows, hs;
  for (int c = 0; c < 3; c++) {
    hv[c] = toHost(v[c].devPtr(), nodes, stream);
    him[c] = toHost(im[c].devPtr(), nodes, stream);
    hrows[c] = toHost(rows[c].devPtr(), nodes, stream);
    hs[c] = toHost(src[c].devPtr(), nodes, stream);
  }

  // [0] tangential rows that are not identity rows with source 0, in the
  // image or in the row pass (edges, corners, faces); [1] edge and corner
  // nodes; [2] normal rows of single walls that the row pass or the identity
  // rows' values wrote (the interior row of the image is the operator's);
  // [3] normal rows of single walls
  long local[4] = {0, 0, 0, 0};
  for (int i = 1; i < n[0] - 1; i++)
    for (int j = 1; j < n[1] - 1; j++)
      for (int k = 1; k < n[2] - 1; k++) {
        const int idx[3] = {i, j, k};
        bool on[3];
        int walls = 0;
        for (int a = 0; a < 3; a++) {
          on[a] = (lo[a] && idx[a] == 1) || (hi[a] && idx[a] == n[a] - 2);
          walls += on[a];
        }
        if (walls == 0)
          continue;
        if (walls >= 2)
          local[1]++;
        const size_t q = node(i, j, k);
        for (int c = 0; c < 3; c++) {
          bool tangential = false;
          for (int a = 0; a < 3; a++)
            tangential = tangential || (on[a] && a != c);
          if (tangential) {
            if (him[c][q] != hv[c][q] || hrows[c][q] != hv[c][q] ||
                hs[c][q] != 0.0)
              local[0]++;
          } else {
            local[2] += hrows[c][q] != 0.0 || hs[c][q] != 7.0;
            local[3]++;
          }
        }
      }
  long global[4];
  MPI_Allreduce(local, global, 4, MPI_LONG, MPI_SUM,
                MPIdata::get_PicGlobalComm());
  if (rank == 0) {
    std::cout << "conductor-edges: " << global[1]
              << " edge and corner nodes; tangential rows that are not "
                 "identity rows with source 0: "
              << global[0] << "; normal rows on single walls: " << global[3]
              << ", written by the row pass: " << global[2] << "\n";
    if (global[0] != 0)
      check.fail("a component tangential to a wall has a non-identity row");
    if (global[1] == 0 || global[3] == 0)
      check.fail("the box has no edge, corner or single-wall node");
    if (global[2] != 0)
      check.fail("the row pass wrote a single wall's normal row");
  }
}

// One vacuum standing wave between the conductor walls at x = 0 and Lx (see
// conductor-modes), two periods. Check the maximum over time of the
// wall E_n relative to its exact amplitude (TM; 0 for TE), max |div E| on the
// cells relative to max |E| / dx, and max |energy / initial - 1|.
void runConductorMode(EMfields3D& fields, Grid3DCU& grid,
                      const TestInput& input, Check& check, bool tm) {
  const cudaStream_t stream = fields.gpuSolverStream();
  zeroFields(fields);
  const double kx = M_PI / input.Lx, ky = 2.0 * M_PI / input.Ly, c = input.c;
  const double w = c * std::sqrt(kx * kx + ky * ky);
  // t = 0: E = 0; TM B_z = cos(kx x) cos(ky y), TE the B of E_z = sin(kx x)
  // cos(ky y) sin(w t)
  auto mode = [&](const GridPoint& p) -> Vec3 {
    if (tm)
      return {0.0, 0.0, std::cos(kx * p.x) * std::cos(ky * p.y)};
    return {-(c * ky / w) * std::sin(kx * p.x) * std::sin(ky * p.y),
            -(c * kx / w) * std::cos(kx * p.x) * std::cos(ky * p.y), 0.0};
  };
  FieldArray Bn = magneticNodeFields(fields), Bc = magneticCenterFields(fields);
  forEachIndex(fullBounds(Bn[0]), [&](size_t i, size_t j, size_t k) {
    setFieldPoint(Bn, i, j, k, mode(nodePoint(grid, i, j, k)));
  });
  forEachIndex(fullBounds(Bc[0]), [&](size_t i, size_t j, size_t k) {
    setFieldPoint(Bc, i, j, k, mode(centerPoint(grid, i, j, k)));
  });
  fields.gpuSolverSyncH2D(stream);
  prepareManufacturedMoments(fields);

  const int nn[3] = {grid.getNXN(), grid.getNYN(), grid.getNZN()};
  const int nc[3] = {grid.getNXC(), grid.getNYC(), grid.getNZC()};
  const size_t nodes = (size_t)nn[0] * nn[1] * nn[2];
  const size_t cells = (size_t)nc[0] * nc[1] * nc[2];
  auto N = [&](int i, int j, int k) {
    return ((size_t)i * nn[1] + j) * nn[2] + k;
  };
  auto C = [&](int i, int j, int k) {
    return ((size_t)i * nc[1] + j) * nc[2] + k;
  };
  const VirtualTopology3D& vct = fields.get_vct();
  const bool lo = vct.getXleft_neighbor() == MPI_PROC_NULL;
  const bool hi = vct.getXright_neighbor() == MPI_PROC_NULL;
  GPUFieldArray3 div(nc[0], nc[1], nc[2]);
  std::array<PinnedVector<cudaSolverType>, 3> e, b;
  for (int a = 0; a < 3; a++) {
    e[a].resize(nodes);
    b[a].resize(cells);
  }
  PinnedVector<cudaSolverType> d(cells);
  cudaErrChk(cudaDeviceSynchronize());

  const auto E = gpuElectricFields(fields);
  const auto B = gpuMagneticCenterFields(fields);
  // Neither std::max nor MPI_MAX reliably propagates NaNs.
  auto magnitude = [](double x) {
    return std::isfinite(x) ? std::fabs(x)
                            : std::numeric_limits<double>::infinity();
  };
  double energy0 = 0.0, wallMax = 0.0, divMax = 0.0, energyDev = 0.0;
  const int steps = (int)std::lround(2.0 * 2.0 * M_PI / w / input.dt);
  for (int cycle = 0; cycle <= steps; cycle++) {
    if (cycle > 0) {
      fields.gpuCalculateE(cycle);
      fields.gpuCalculateB(cycle);
    }
    gpuDivN2C(div.devPtr(), E[0]->devPtr(), E[1]->devPtr(), E[2]->devPtr(),
              nc[0], nc[1], nc[2], grid.get_invdx(), grid.get_invdy(),
              grid.get_invdz(), stream);
    for (int a = 0; a < 3; a++) {
      E[a]->copyToHostAsync(e[a].data(), stream);
      B[a]->copyToHostAsync(b[a].data(), stream);
    }
    div.copyToHostAsync(d.data(), stream);
    cudaErrChk(cudaStreamSynchronize(stream));
    // [0] max |E_x| on the walls, [1] max |div E|, [2] max |E|; energy:
    // the cells' B^2 and the owned nodes' E^2 (trapezoidal on the walls)
    double mx[3] = {0.0, 0.0, 0.0}, sum = 0.0;
    for (int j = 1; j < nn[1] - 1; j++)
      for (int k = 1; k < nn[2] - 1; k++) {
        if (lo)
          mx[0] = std::max(mx[0], magnitude(e[0][N(1, j, k)]));
        if (hi)
          mx[0] = std::max(mx[0], magnitude(e[0][N(nn[0] - 2, j, k)]));
      }
    for (int i = 1; i < nc[0] - 1; i++)
      for (int j = 1; j < nc[1] - 1; j++)
        for (int k = 1; k < nc[2] - 1; k++) {
          mx[1] = std::max(mx[1], magnitude(d[C(i, j, k)]));
          for (int a = 0; a < 3; a++)
            sum += b[a][C(i, j, k)] * b[a][C(i, j, k)];
        }
    for (int i = 1; i <= (hi ? nn[0] - 2 : nn[0] - 3); i++)
      for (int j = 1; j <= nn[1] - 3; j++)
        for (int k = 1; k <= nn[2] - 3; k++) {
          const double wgt =
              ((lo && i == 1) || (hi && i == nn[0] - 2)) ? 0.5 : 1.0;
          for (int a = 0; a < 3; a++) {
            sum += wgt * e[a][N(i, j, k)] * e[a][N(i, j, k)];
            mx[2] = std::max(mx[2], magnitude(e[a][N(i, j, k)]));
          }
        }
    double gmx[3], gsum;
    MPI_Allreduce(mx, gmx, 3, MPI_DOUBLE, MPI_MAX,
                  MPIdata::get_PicGlobalComm());
    MPI_Allreduce(&sum, &gsum, 1, MPI_DOUBLE, MPI_SUM,
                  MPIdata::get_PicGlobalComm());
    if (cycle == 0)
      energy0 = gsum;
    if (!std::isfinite(gmx[0]) || !std::isfinite(gmx[1]) ||
        !std::isfinite(gsum) || energy0 <= 0.0) {
      if (check.rank == 0)
        check.fail("conductor mode has non-finite fields or invalid energy");
      return;
    }
    if (tm)
      wallMax = std::max(wallMax, gmx[0] / (c * ky / w));
    if (gmx[2] > 0.0)
      divMax = std::max(divMax, gmx[1] / (gmx[2] * grid.get_invdx()));
    energyDev = std::max(energyDev, std::fabs(gsum / energy0 - 1.0));
  }
  if (check.rank == 0) {
    std::cout << "conductor-modes " << (tm ? "TM" : "TE")
              << ": max wall E_n / exact amplitude = " << wallMax
              << ", max |div E| / (max |E| / dx) = " << divMax
              << ", max |energy / initial - 1| = " << energyDev << "\n";
    if (tm && (wallMax < kModeWallMin || wallMax > kModeWallMax))
      check.fail("TM: the wall E_n does not follow the mode");
    if (divMax > kModeDivMax)
      check.fail("div E left the solver's tolerance");
    if (energyDev > kModeEnergyDev)
      check.fail("the vacuum energy is not conserved");
  }
}

/** The Maxwell operator is linear, boundary rows included: for the full and
 *  the local image, A 0 = 0 bitwise and A(a u + b v) = a A u + b A v to
 *  round-off.  Each image follows one of different data, so a value the
 *  image read before writing it (a stale ghost of its scratch arrays, shared
 *  with the cleaning solves) would make it affine and show here.  Prints
 *  the global maxima and fails the check above round-off. */
void checkImageLinearity(EMfields3D& fields, const Grid3DCU& grid, int rank,
                         const char* label, Check& check) {
  const cudaStream_t stream = fields.gpuSolverStream();
  const int n = maxwellVectorSize(grid);
  const double a = 0.7, b = -1.3;
  const PinnedVector<cudaSolverType> hu = randomValues(n, 5151 + rank);
  const PinnedVector<cudaSolverType> hv = randomValues(n, 6262 + rank);
  PinnedVector<cudaSolverType> hw(n);
  for (int q = 0; q < n; q++)
    hw[q] = a * hu[q] + b * hv[q];
  GPUKrylovVector u(n), v(n), w(n), zero(n), image(n);
  // the allocations zero the vectors outside the solver stream
  cudaErrChk(cudaDeviceSynchronize());
  u.copyFromHost(hu.data(), stream);
  v.copyFromHost(hv.data(), stream);
  w.copyFromHost(hw.data(), stream);
  zero.setZero(stream);
  // [image][0]: max |A 0|, [image][1]: max |A w - (a A u + b A v)| relative
  // to max |a A u + b A v|; image 0 the full, 1 the local operator
  double local[4] = {0.0, 0.0, 0.0, 0.0};
  for (int op = 0; op < 2; op++) {
    auto apply = [&](GPUKrylovVector& x) {
      if (op == 0)
        fields.gpuMaxwellImage(image.devPtr(), x.devPtr());
      else
        fields.gpuMaxwellImageLocal(image.devPtr(), x.devPtr());
      return toHost(image.devPtr(), n, stream);
    };
    const PinnedVector<cudaSolverType> Au = apply(u), A0 = apply(zero),
                                       Av = apply(v), Aw = apply(w);
    double err = 0.0, scale = 0.0;
    for (int q = 0; q < n; q++) {
      const double expected = a * Au[q] + b * Av[q];
      scale = std::max(scale, std::fabs(expected));
      err = std::max(err, std::fabs(Aw[q] - expected));
      local[2 * op] = std::max(local[2 * op], (double)std::fabs(A0[q]));
    }
    local[2 * op + 1] = scale > 0.0 ? err / scale : 0.0;
  }
  double global[4];
  MPI_Allreduce(local, global, 4, MPI_DOUBLE, MPI_MAX,
                MPIdata::get_PicGlobalComm());
  if (rank == 0) {
    std::cout << label << " linearity: max |A 0| = " << global[0] << " (full), "
              << global[2]
              << " (local); max |A(au+bv) - (aAu+bAv)| / max |aAu+bAv| = "
              << global[1] << " (full), " << global[3] << " (local)\n";
    if (global[0] != 0.0 || global[2] != 0.0)
      check.fail("the image of the zero vector is not 0: the operator is "
                 "affine");
    if (global[1] > 1.0e-12 || global[3] > 1.0e-12)
      check.fail("the image is not linear to round-off");
  }
}

void runImageReferenceCase(EMfields3D& fields, Grid3DCU& grid,
                           const TestInput& input, const ImageLayout& layout,
                           int rank, Check& check) {
  const cudaStream_t stream = fields.gpuSolverStream();
  initializeManufacturedFields(fields, grid, input);
  fields.gpuSolverSyncH2D(stream);
  prepareManufacturedMoments(fields);

  const int n = maxwellVectorSize(grid);
  const int nxn = grid.getNXN(), nyn = grid.getNYN(), nzn = grid.getNZN();
  const int nxc = grid.getNXC(), nyc = grid.getNYC(), nzc = grid.getNZC();
  const double ix = grid.get_invdx(), iy = grid.get_invdy(),
               iz = grid.get_invdz();
  const double delt = input.c * input.th * input.dt;
  const size_t nodes = (size_t)nxn * nyn * nzn;
  // The reference is assembled from the stencils, the halo exchange and
  // the boundary rules of this test, written from the physics here (not
  // read from the solver's plan).  Faces f in Face order (XL, XR, YL, YR,
  // ZL, ZR).
  const VirtualTopology3D& vct = fields.get_vct();
  const Collective& col = fields.get_col();
  auto physical = [&](int f) { return vct.neighbour(f) == MPI_PROC_NULL; };
  auto conductor = [&](int f) {
    return physical(f) && col.getBcEMface(f) == 0;
  };
  auto open = [&](int f, int particleCode) {
    return physical(f) && col.getBcEMface(f) == 2 &&
           col.getBcPface(f) == particleCode;
  };
  // inflow rows: open, bcPface = 2, with ApplyInflowBcsEImage
  auto inflow = [&](int f) {
    return open(f, 2) && col.getApplyInflowBcsEImage();
  };
  // outflow faces (open, bcPface = 3): the cell stencils fill the ghost cell
  // plane, whose face rule keeps it
  auto outflow = [&](int f) { return open(f, 3); };
  const int nc3[3] = {nxc, nyc, nzc};
  PointSpan cellSpan[3];
  for (int a = 0; a < 3; a++)
    cellSpan[a] = pointRange(outflow(2 * a) ? 0 : 1,
                             outflow(2 * a + 1) ? nc3[a] - 1 : nc3[a] - 2);
  const PointBox cellBox = {cellSpan[0], cellSpan[1], cellSpan[2]};
  // The face rules of the operator's cell arrays (codes: 0 odd, 1 zero, 2
  // even; kKeep leaves the plane): zero gradients and copied
  // div D on the open faces, the outflow plane kept, and on a conductor the
  // image in the wall (E_n even, E_t odd about the face node; the image
  // charge opposite): grad_d E_c odd when (c == n) == (d == n), even
  // otherwise, and div D odd.
  constexpr int kKeep = -1;
  auto opCode = [&](int a, int f) {
    if (outflow(f))
      return kKeep;
    const bool wall = col.getBcEMface(f) == 0;
    if (a == 9)
      return wall ? 0 : 2;
    if (!wall)
      return 1;
    const int c = a / 3, d = a % 3, axis = f / 2;
    return (c == axis) == (d == axis) ? 0 : 2;
  };
  // applied on the host, face by face over the whole ghost planes in the
  // order XL, XR, YL, YR, ZL, ZR (a later face overwrites the edges)
  auto faceRules = [&](GPUFieldArray3& a, int array) {
    const int n[3] = {nxc, nyc, nzc};
    PinnedVector<cudaSolverType> h =
        toHost(a.devPtr(), (size_t)nxc * nyc * nzc, stream);
    auto at = [&](const int c[3]) {
      return ((size_t)c[0] * nyc + c[1]) * nzc + c[2];
    };
    for (int f = 0; f < 6; f++) {
      const int code = opCode(array, f);
      if (!physical(f) || code == kKeep)
        continue;
      const int axis = f / 2, u = (axis + 1) % 3, w = (axis + 2) % 3;
      int c[3], first[3];
      c[axis] = f % 2 ? n[axis] - 1 : 0;
      for (c[u] = 0; c[u] < n[u]; c[u]++)
        for (c[w] = 0; c[w] < n[w]; c[w]++) {
          for (int e = 0; e < 3; e++)
            first[e] = c[e];
          first[axis] += f % 2 ? -1 : 1;
          h[at(c)] = code == 0 ? -h[at(first)] : code == 1 ? 0.0 : h[at(first)];
        }
    }
    cudaErrChk(cudaMemcpy(a.devPtr(), h.data(),
                          h.size() * sizeof(cudaSolverType),
                          cudaMemcpyHostToDevice));
    // before the solver stream reads it
    cudaErrChk(cudaDeviceSynchronize());
  };
  // the outflow faces' ghost node planes: copies of their face planes, whole,
  // face by face in the order XL, XR, YL, YR, ZL, ZR (a later face writes
  // the shared edges)
  auto outflowGhostNodes = [&](std::vector<GPUFieldArray3>& arrays) {
    const int nn3[3] = {nxn, nyn, nzn};
    for (GPUFieldArray3& arr : arrays) {
      PinnedVector<cudaSolverType> h = toHost(arr.devPtr(), nodes, stream);
      for (int f = 0; f < 6; f++) {
        const int axis = f / 2;
        if (!outflow(f))
          continue;
        const int u = (axis + 1) % 3, w = (axis + 2) % 3;
        int c[3], d[3];
        c[axis] = f % 2 ? nn3[axis] - 1 : 0;
        d[axis] = f % 2 ? nn3[axis] - 2 : 1;
        for (c[u] = 0; c[u] < nn3[u]; c[u]++)
          for (c[w] = 0; c[w] < nn3[w]; c[w]++) {
            d[u] = c[u];
            d[w] = c[w];
            h[((size_t)c[0] * nyn + c[1]) * nzn + c[2]] =
                h[((size_t)d[0] * nyn + d[1]) * nzn + d[2]];
          }
      }
      cudaErrChk(cudaMemcpy(arr.devPtr(), h.data(),
                            h.size() * sizeof(cudaSolverType),
                            cudaMemcpyHostToDevice));
    }
    // before the solver stream reads them
    cudaErrChk(cudaDeviceSynchronize());
  };
  // the ghost rows of the outflow faces' ghost cell planes: a physical face
  // keeps its rule, a periodic image on this rank gives the partner row, a
  // neighbour rank's row is stood in for by the adjacent row; with u < w the
  // two other axes, the rows along u over the interior of w first, then the
  // rows along w over the whole of u
  auto outflowGhostRows = [&](cudaSolverType* const* arrays, int count) {
    const int self = vct.getCartesian_rank();
    const size_t cellCount = (size_t)nxc * nyc * nzc;
    for (int f = 0; f < 6; f++) {
      const int axis = f / 2;
      if (!outflow(f))
        continue;
      const int u = axis == 0 ? 1 : 0, w = axis == 2 ? 1 : 2;
      for (int a = 0; a < count; a++) {
        PinnedVector<cudaSolverType> h = toHost(arrays[a], cellCount, stream);
        auto at = [&](const int c[3]) {
          return ((size_t)c[0] * nyc + c[1]) * nzc + c[2];
        };
        auto rows = [&](int r, int span, int first, int last) {
          for (int side = 0; side < 2; side++) {
            const int nb = vct.neighbour(2 * r + side);
            if (nb == MPI_PROC_NULL)
              continue;
            const int ghost = side ? nc3[r] - 1 : 0;
            const int source =
                nb == self ? (side ? 1 : nc3[r] - 2) : (side ? nc3[r] - 2 : 1);
            int c[3], d[3];
            c[axis] = d[axis] = f % 2 ? nc3[axis] - 1 : 0;
            c[r] = ghost;
            d[r] = source;
            for (c[span] = first; c[span] <= last; c[span]++) {
              d[span] = c[span];
              h[at(c)] = h[at(d)];
            }
          }
        };
        rows(u, w, 1, nc3[w] - 2);
        rows(w, u, 0, nc3[u] - 1);
        cudaErrChk(cudaMemcpy(arrays[a], h.data(),
                              cellCount * sizeof(cudaSolverType),
                              cudaMemcpyHostToDevice));
      }
    }
    // before the solver stream reads them
    cudaErrChk(cudaDeviceSynchronize());
  };

  GPUKrylovVector x(n), image(n), ref(n);
  std::vector<GPUFieldArray3> v, D, lap, gd, g;
  for (int c = 0; c < 3; c++) {
    v.emplace_back(nxn, nyn, nzn);
    D.emplace_back(nxn, nyn, nzn);
    lap.emplace_back(nxn, nyn, nzn);
    gd.emplace_back(nxn, nyn, nzn);
  }
  for (int a = 0; a < 9; a++)
    g.emplace_back(nxc, nyc, nzc);
  GPUFieldArray3 divD(nxc, nyc, nzc);
  // the allocations zero the arrays outside the solver stream
  cudaErrChk(cudaDeviceSynchronize());

  // a random vector with E_t = 0 on the conductor walls, as the solution
  // has: then the image of E in the wall is odd about 0 for E_t, and the
  // normal row can be checked against the image row (below)
  auto krylov = [&](int i, int j, int k) {
    return ((i - 1) * (nyn - 2) + (j - 1)) * (nzn - 2) + (k - 1);
  };
  auto onWall = [&](int axis, int i, int j, int k) {
    const int c[3] = {i, j, k}, nn[3] = {nxn, nyn, nzn};
    return (c[axis] == 1 && conductor(2 * axis)) ||
           (c[axis] == nn[axis] - 2 && conductor(2 * axis + 1));
  };
  PinnedVector<cudaSolverType> hx = randomValues(n, 4321 + rank);
  for (int i = 1; i < nxn - 1; i++)
    for (int j = 1; j < nyn - 1; j++)
      for (int k = 1; k < nzn - 1; k++)
        for (int axis = 0; axis < 3; axis++)
          if (onWall(axis, i, j, k))
            for (int c = 0; c < 3; c++)
              if (c != axis)
                hx[3 * krylov(i, j, k) + c] = 0.0;
  x.copyFromHost(hx.data(), stream);
  fields.gpuMaxwellImage(image.devPtr(), x.devPtr());

  // reference: lap E from the exchanged cell gradients, grad div(μ·E) from the
  // exchanged divergence, then delt² (-lap - grad div D) + D + E
  gpuSolver2Phys3(v[0].devPtr(), v[1].devPtr(), v[2].devPtr(), x.devPtr(), nxn,
                  nyn, nzn, stream);
  outflowGhostNodes(v);
  for (int c = 0; c < 3; c++)
    gpuGradN2C(g[3 * c].devPtr(), g[3 * c + 1].devPtr(), g[3 * c + 2].devPtr(),
               v[c].devPtr(), nxc, nyc, nzc, ix, iy, iz, stream, &cellBox);
  fields.gpuMUdot(D[0], D[1], D[2], v[0], v[1], v[2]);
  // D through the conductor image, independently of the operator's selects
  // (ImageWalls): its components tangential to a wall written 0 on the face
  // plane (before the outflow copy, which then carries them), then the plain
  // divergence
  {
    cudaSolverType* const Dp[3] = {D[0].devPtr(), D[1].devPtr(), D[2].devPtr()};
    fields.gpuBoundary().zeroTangential(Dp, stream);
  }
  outflowGhostNodes(D);
  gpuDivN2C(divD.devPtr(), D[0].devPtr(), D[1].devPtr(), D[2].devPtr(), nxc,
            nyc, nzc, ix, iy, iz, stream, &cellBox);
  cudaSolverType* cellPtr[10];
  for (int a = 0; a < 9; a++)
    cellPtr[a] = g[a].devPtr();
  cellPtr[9] = divD.devPtr();
  outflowGhostRows(cellPtr, 10);
  fields.gpuBatchedHaloExchange(cellPtr, 9, nxc, nyc, nzc, true, false, false,
                                false, stream);
  for (int a = 0; a < 9; a++)
    faceRules(g[a], a);
  for (int c = 0; c < 3; c++)
    gpuDivC2N(lap[c].devPtr(), g[3 * c].devPtr(), g[3 * c + 1].devPtr(),
              g[3 * c + 2].devPtr(), nxn, nyn, nzn, ix, iy, iz, stream);
  fields.gpuBatchedHaloExchange(&cellPtr[9], 1, nxc, nyc, nzc, true, false,
                                false, false, stream);
  faceRules(divD, 9);
  gpuGradC2N(gd[0].devPtr(), gd[1].devPtr(), gd[2].devPtr(), divD.devPtr(), nxn,
             nyn, nzn, ix, iy, iz, stream);
  gpuNeg3(lap[0].devPtr(), lap[1].devPtr(), lap[2].devPtr(), nodes, stream);
  gpuSub3(lap[0].devPtr(), gd[0].devPtr(), lap[1].devPtr(), gd[1].devPtr(),
          lap[2].devPtr(), gd[2].devPtr(), nodes, stream);
  gpuScale3(lap[0].devPtr(), lap[1].devPtr(), lap[2].devPtr(), delt * delt,
            nodes, stream);
  gpuSumAddTwo3(lap[0].devPtr(), D[0].devPtr(), v[0].devPtr(), lap[1].devPtr(),
                D[1].devPtr(), v[1].devPtr(), lap[2].devPtr(), D[2].devPtr(),
                v[2].devPtr(), nodes, stream);
  gpuPhys2Solver3(ref.devPtr(), lap[0].devPtr(), lap[1].devPtr(),
                  lap[2].devPtr(), nxn, nyn, nzn, stream);

  // the operator data on the host, for the face rows
  std::array<PinnedVector<cudaSolverType>, 3> hv, hD;
  for (int c = 0; c < 3; c++) {
    hv[c] = toHost(v[c].devPtr(), nodes, stream);
    hD[c] = toHost(D[c].devPtr(), nodes, stream);
  }
  auto nodeAt = [&](int i, int j, int k) {
    return ((size_t)i * nyn + j) * nzn + k;
  };
  const double q[3] = {0.25 * ix, 0.25 * iy, 0.25 * iz};
  PinnedVector<cudaSolverType> hImage(n), hRef(n);
  image.copyToHost(hImage.data(), stream);
  ref.copyToHost(hRef.data(), stream);
  cudaErrChk(cudaStreamSynchronize(stream));

  // The identity rows of the reference, node by node, where an inflow face,
  // or a conductor tangential to the component, holds the node.  A
  // conductor's normal row keeps the row assembled above.
  const int nn[3] = {nxn, nyn, nzn};
  for (int i = 1; i < nxn - 1; i++)
    for (int j = 1; j < nyn - 1; j++)
      for (int k = 1; k < nzn - 1; k++) {
        const int c3[3] = {i, j, k};
        bool inflowNode = false;
        int cond = 0;
        for (int axis = 0; axis < 3; axis++) {
          const int f = c3[axis] == 1              ? 2 * axis
                        : c3[axis] == nn[axis] - 2 ? 2 * axis + 1
                                                   : -1;
          if (f < 0)
            continue;
          inflowNode = inflowNode || inflow(f);
          if (conductor(f))
            cond |= 1 << axis;
        }
        for (int c = 0; c < 3; c++)
          if (inflowNode || (cond & ~(1 << c)) != 0)
            hRef[3 * krylov(i, j, k) + c] = hv[c][nodeAt(i, j, k)];
      }

  // The conductor's normal row against an independent form, the interior
  // row of the conductor image, E_n + D_n - delt^2 (lap E_n + d_n div D),
  // with every difference taken on the host from the node values of the
  // image of E and of D = mu E in the wall (ghost node: the normal component
  // even, the tangential ones odd; on the wall E_t = 0 and D_t read as 0),
  // on the wall nodes whose stencils read no other face or rank's ghost
  // (in-plane coordinates in [2, n-3]).
  double independent[2] = {0.0, 0.0}; // max |image - image row|, max |row|
  long wallNodes = 0;
  for (int axis = 0; axis < 3; axis++)
    for (int low = 0; low < 2; low++) {
      if (!conductor(2 * axis + (low ? 0 : 1)))
        continue;
      const int plane = low ? 1 : nn[axis] - 2;
      const int out = low ? -1 : 1; // the ghost side
      // component c of the node field F at (i, j, k) through the image
      auto img = [&](const std::array<PinnedVector<cudaSolverType>, 3>& F,
                     int c, int i, int j, int k) {
        int p3[3] = {i, j, k};
        if (p3[axis] == plane && c != axis)
          return 0.0;
        double sign = 1.0;
        if (p3[axis] == plane + out) {
          p3[axis] = plane - out;
          sign = c == axis ? 1.0 : -1.0;
        }
        return sign * F[c][nodeAt(p3[0], p3[1], p3[2])];
      };
      // d/d(e) of component c of F at the cell (ci, cj, ck): nodes ci..ci+1
      auto dN2C = [&](const std::array<PinnedVector<cudaSolverType>, 3>& F,
                      int c, int e, int ci, int cj, int ck) {
        double sum = 0.0;
        for (int a = 0; a < 2; a++)
          for (int b = 0; b < 2; b++) {
            int lo3[3] = {ci, cj, ck}, hi3[3] = {ci, cj, ck};
            const int u = (e + 1) % 3, w = (e + 2) % 3;
            lo3[u] += a;
            hi3[u] += a;
            lo3[w] += b;
            hi3[w] += b;
            hi3[e] += 1;
            sum += img(F, c, hi3[0], hi3[1], hi3[2]) -
                   img(F, c, lo3[0], lo3[1], lo3[2]);
          }
        return q[e] * sum;
      };
      // d/d(e) at the node (i, j, k) of the cell function f: cells i-1..i
      auto dC2N = [&](const auto& f, int e, int i, int j, int k) {
        double sum = 0.0;
        for (int a = 0; a < 2; a++)
          for (int b = 0; b < 2; b++) {
            int hi3[3] = {i, j, k}, lo3[3] = {i, j, k};
            const int s1 = (e + 1) % 3, s2 = (e + 2) % 3;
            hi3[s1] -= a;
            lo3[s1] -= a;
            hi3[s2] -= b;
            lo3[s2] -= b;
            lo3[e] -= 1;
            sum += f(hi3[0], hi3[1], hi3[2]) - f(lo3[0], lo3[1], lo3[2]);
          }
        return q[e] * sum;
      };
      const auto divD = [&](int ci, int cj, int ck) {
        return dN2C(hD, 0, 0, ci, cj, ck) + dN2C(hD, 1, 1, ci, cj, ck) +
               dN2C(hD, 2, 2, ci, cj, ck);
      };
      for (int i = 1; i < nxn - 1; i++)
        for (int j = 1; j < nyn - 1; j++)
          for (int k = 1; k < nzn - 1; k++) {
            const int p3[3] = {i, j, k};
            bool inside = p3[axis] == plane;
            for (int e = 0; e < 3; e++)
              if (e != axis)
                inside = inside && p3[e] >= 2 && p3[e] <= nn[e] - 3;
            if (!inside)
              continue;
            double lapN = 0.0;
            for (int e = 0; e < 3; e++)
              lapN +=
                  dC2N([&](int ci, int cj,
                           int ck) { return dN2C(hv, axis, e, ci, cj, ck); },
                       e, i, j, k);
            const size_t m = nodeAt(i, j, k);
            const double row = hv[axis][m] + hD[axis][m] -
                               delt * delt * (lapN + dC2N(divD, axis, i, j, k));
            const double got = hImage[3 * krylov(i, j, k) + axis];
            independent[0] = std::max(independent[0], std::fabs(got - row));
            independent[1] = std::max(independent[1], std::fabs(row));
            wallNodes++;
          }
    }

  // max |image - ref|, max |ref|, max |image - blocking image|, split ranks
  double local[4] = {0.0, 0.0, 0.0, 0.0};
  for (int q = 0; q < n; q++) {
    local[0] = std::max(local[0], std::fabs(hImage[q] - hRef[q]));
    local[1] = std::max(local[1], std::fabs(hRef[q]));
  }
  GPUKrylovVector blocking(n);
  fields.gpuMaxwellImage<EMfields3D::HaloMode::Blocking>(blocking.devPtr(),
                                                         x.devPtr());
  PinnedVector<cudaSolverType> hBlocking(n);
  blocking.copyToHost(hBlocking.data(), stream);
  cudaErrChk(cudaStreamSynchronize(stream));
  for (int q = 0; q < n; q++)
    local[2] = std::max(local[2], std::fabs(hImage[q] - hBlocking[q]));
  local[3] = fields.gpuMaxwellImageBoxes().split ? 1.0 : 0.0;
  double globalMax[3], splitRanks = 0.0;
  MPI_Allreduce(local, globalMax, 3, MPI_DOUBLE, MPI_MAX,
                MPIdata::get_PicGlobalComm());
  MPI_Allreduce(&local[3], &splitRanks, 1, MPI_DOUBLE, MPI_SUM,
                MPIdata::get_PicGlobalComm());
  double independentMax[2];
  MPI_Allreduce(independent, independentMax, 2, MPI_DOUBLE, MPI_MAX,
                MPIdata::get_PicGlobalComm());
  long wallNodesAll = 0;
  MPI_Allreduce(&wallNodes, &wallNodesAll, 1, MPI_LONG, MPI_SUM,
                MPIdata::get_PicGlobalComm());
  // a conductor wall with room for the check: 5 nodes or more along both of
  // its in-plane axes (not a flat axis)
  int localWalls = 0, walls = 0;
  for (int f = 0; f < kFaces; f++) {
    bool room = conductor(f);
    for (int e = 0; e < 3; e++)
      room = room && (e == f / 2 || nn[e] >= 5);
    localWalls = localWalls || room;
  }
  MPI_Allreduce(&localWalls, &walls, 1, MPI_INT, MPI_MAX,
                MPIdata::get_PicGlobalComm());
  if (rank == 0) {
    const double rel = globalMax[0] / globalMax[1];
    const double relWall =
        independentMax[1] > 0.0 ? independentMax[0] / independentMax[1] : 0.0;
    std::cout << "image-reference [" << layout.name << ", HaloOverlap "
              << input.haloOverlap
              << "]: max |image - reference| / max |reference| = " << rel
              << "; split on " << splitRanks
              << " ranks, max |image - blocking image| = " << globalMax[2]
              << "; conductor normal rows against the interior row of the "
                 "conductor image: "
              << relWall << " on " << wallNodesAll << " nodes\n";
    if (!(rel < 1e-13))
      check.fail("gpuMaxwellImage differs from the step-by-step image");
    if (walls && wallNodesAll == 0)
      check.fail("no conductor wall node was checked against the image row");
    if (!(relWall < 1e-11))
      check.fail("the conductor's normal row is not the interior row of the "
                 "conductor image of E and mu E");
    const double expected =
        input.haloOverlap && layout.split ? kImageLayoutRanks : 0.0;
    if (splitRanks != expected)
      check.fail("the image does not overlap its exchange as expected");
    if (globalMax[2] != 0.0)
      check.fail("the image differs from the blocking image");
  }
  const std::string label = std::string("image-reference [") + layout.name +
                            ", HaloOverlap " +
                            std::to_string(input.haloOverlap) + "]";
  checkImageLinearity(fields, grid, rank, label.c_str(), check);
}

// local-image (a closed box on 8 ranks, the manufactured fields and
// moments): the local operator of the block-Jacobi preconditioner against the
// full image of a random vector.  The local operator has no exchange: its
// ghost cells are 0 except on the conductor walls, where they are the image
// of E as in the full image.  So the two images are equal bitwise on every
// row whose stencils read no ghost cell of a neighbour rank, the conductor
// rows (identity and normal) included.
void runLocalImageCase(EMfields3D& fields, Grid3DCU& grid,
                       const TestInput& input, int rank, Check& check) {
  const cudaStream_t stream = fields.gpuSolverStream();
  initializeManufacturedFields(fields, grid, input);
  fields.gpuSolverSyncH2D(stream);
  prepareManufacturedMoments(fields);

  const int n = maxwellVectorSize(grid);
  const int nn[3] = {grid.getNXN(), grid.getNYN(), grid.getNZN()};
  const PinnedVector<cudaSolverType> hx = randomValues(n, 2468 + rank);
  GPUKrylovVector x(n), full(n), local(n);
  cudaErrChk(cudaDeviceSynchronize());
  x.copyFromHost(hx.data(), stream);
  fields.gpuMaxwellImage(full.devPtr(), x.devPtr());
  fields.gpuMaxwellImageLocal(local.devPtr(), x.devPtr());
  PinnedVector<cudaSolverType> hFull(n), hLocal(n);
  full.copyToHost(hFull.data(), stream);
  local.copyToHost(hLocal.data(), stream);
  cudaErrChk(cudaStreamSynchronize(stream));

  const VirtualTopology3D& vct = fields.get_vct();
  const bool neighbourLo[3] = {vct.getXleft_neighbor() != MPI_PROC_NULL,
                               vct.getYleft_neighbor() != MPI_PROC_NULL,
                               vct.getZleft_neighbor() != MPI_PROC_NULL};
  const bool neighbourHi[3] = {vct.getXright_neighbor() != MPI_PROC_NULL,
                               vct.getYright_neighbor() != MPI_PROC_NULL,
                               vct.getZright_neighbor() != MPI_PROC_NULL};
  // [0] rows compared, [1] of them on a wall, [2] rows that differ
  long counts[3] = {0, 0, 0};
  for (int i = 1; i < nn[0] - 1; i++)
    for (int j = 1; j < nn[1] - 1; j++)
      for (int k = 1; k < nn[2] - 1; k++) {
        const int c3[3] = {i, j, k};
        bool interface = false, wall = false;
        for (int a = 0; a < 3; a++) {
          interface = interface || (neighbourLo[a] && c3[a] == 1) ||
                      (neighbourHi[a] && c3[a] == nn[a] - 2);
          wall = wall || (!neighbourLo[a] && c3[a] == 1) ||
                 (!neighbourHi[a] && c3[a] == nn[a] - 2);
        }
        if (interface)
          continue;
        const int q =
            3 * (((i - 1) * (nn[1] - 2) + (j - 1)) * (nn[2] - 2) + (k - 1));
        counts[0]++;
        counts[1] += wall;
        for (int c = 0; c < 3; c++)
          counts[2] += hFull[q + c] != hLocal[q + c];
      }
  long global[3];
  MPI_Allreduce(counts, global, 3, MPI_LONG, MPI_SUM,
                MPIdata::get_PicGlobalComm());
  if (rank == 0) {
    std::cout << "local-image: " << global[0] << " rows compared (" << global[1]
              << " on the walls), " << global[2]
              << " differ from the full image\n";
    if (global[0] == 0 || global[1] == 0)
      check.fail("no interior or wall row was compared");
    if (global[2] != 0)
      check.fail("the local operator differs from the full image away from "
                 "the rank interfaces");
  }
  checkImageLinearity(fields, grid, rank, "local-image", check);
}

// ghost-fill: the one-launch ghost fill (FieldBoundary::fill) against the
// sequence of whole-plane passes it replaces, on random arrays, for every
// ghost set of several boundary layouts.  The reference applies, pass by
// pass (the rank of the rules) and face by face (XL ... ZR), each face's
// rule over its whole ghost plane, with the expressions of the former face
// kernels; the fill composes the rules of a point's faces in one launch.
// Also the moment fold against face-by-face doubling.
struct FillLayout {
  const char* name;
  int bcEM[kFaces]; // Face order
  int bcP[kFaces];
  int sal;
  const char* simCase;
  int forceWallB; // the case's B forced on the wall layers (case-wall passes)
};
constexpr FillLayout kFillLayouts[] = {
    {"closed box, GEM", {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1, 1}, 0, "GEM", 1},
    {"open, no SAL", {2, 2, 2, 2, 2, 2}, {2, 3, 3, 3, 3, 3}, 0, "Default", 0},
    {"open, SAL, y inflow",
     {2, 2, 2, 2, 2, 2},
     {2, 3, 2, 2, 3, 3},
     1,
     "Default",
     0},
    {"ForceFree, x y walls, z open",
     {0, 0, 0, 0, 2, 2},
     {1, 1, 1, 1, 3, 3},
     0,
     "ForceFree",
     1},
};

/** The rules of the plan against a reference written here from the input
 *  field and particle codes and the physics of the faces, not from the plan:
 *  the codes on the physical faces, the image of the fields on a conductor (E_n
 * and B_t even, E_t and B_n odd about the face node; the cell B_n odd about the
 * wall value), even moments on the particle-physical faces, the charge and Jhat
 * of the field solve as the image on a conductor, phi the image (odd) on a
 *  conductor and 0 beyond the other faces, psi no rule.  The sets whose
 *  rules also hold open-face and case-wall passes are checked by the decks
 *  and image-reference (OpCells).  Mismatches of this rank. */
long checkRuleTable(const EMfields3D& fields, const char* layout, int rank) {
  const FieldBoundary& bc = fields.gpuBoundary();
  const Collective& col = fields.get_col();
  const VirtualTopology3D& vct = fields.get_vct();
  const int nb[6] = {vct.getXleft_neighbor(), vct.getXright_neighbor(),
                     vct.getYleft_neighbor(), vct.getYright_neighbor(),
                     vct.getZleft_neighbor(), vct.getZright_neighbor()};
  const int nbP[6] = {vct.getXleft_neighbor_P(), vct.getXright_neighbor_P(),
                      vct.getYleft_neighbor_P(), vct.getYright_neighbor_P(),
                      vct.getZleft_neighbor_P(), vct.getZright_neighbor_P()};
  int bcEM[6];
  for (int f = 0; f < 6; f++)
    bcEM[f] = col.getBcEMface(f);
  long bad = 0;
  // Independent PEC/PMC component parities of the input codes.
  const auto bCopies = [&](int c, int f) {
    return bcEM[f] == 0 ? c != f / 2 : c == f / 2;
  };
  auto expect = [&](GhostSet set, const char* name, auto rule) {
    for (int a = 0; a < bc.slots(set); a++)
      for (int f = 0; f < 6; f++) {
        const int axis = f / 2;
        const bool physical = nb[f] == MPI_PROC_NULL;
        const bool conductor = physical && bcEM[f] == 0;
        const int want =
            rule(a, axis, f, physical, conductor, nbP[f] == MPI_PROC_NULL);
        const GhostRuleDev& r = bc.rule(set, a, f);
        const bool ok =
            r.kind == want && (r.kind != GHOST_WALL || r.wall != nullptr);
        if (!ok && bad++ < 8)
          std::cerr << "ghost-fill [" << layout << "] rank " << rank
                    << " rule table " << name << " slot " << a << " face " << f
                    << ": " << r.kind << ", expected " << want << "\n";
      }
  };
  const auto eImage = [](int c, int axis) {
    return c == axis ? GHOST_EVEN_NODE : GHOST_ODD_NODE;
  };
  const auto bImage = [](int c, int axis) {
    return c == axis ? GHOST_ODD_NODE : GHOST_EVEN_NODE;
  };
  expect(GhostSet::ENode, "ENode",
         [&](int c, int axis, int face, bool phys, bool cond, bool) {
           return !phys  ? GHOST_KEEP
                  : cond ? eImage(c, axis)
                         : (bCopies(c, face) ? GHOST_ZERO : GHOST_EVEN_CELL);
         });
  expect(GhostSet::ENodeSmooth, "ENodeSmooth",
         [&](int, int, int, bool phys, bool, bool) {
           return phys ? GHOST_EVEN_NODE : GHOST_KEEP;
         });
  expect(GhostSet::BNode, "BNode",
         [&](int c, int axis, int face, bool phys, bool cond, bool) {
           return !phys  ? GHOST_KEEP
                  : cond ? bImage(c, axis)
                         : (bCopies(c, face) ? GHOST_EVEN_CELL : GHOST_ZERO);
         });
  expect(GhostSet::BNodeConductor, "BNodeConductor",
         [&](int c, int axis, int, bool, bool cond, bool) {
           return cond ? bImage(c, axis) : GHOST_KEEP;
         });
  expect(GhostSet::BCellStart, "BCellStart",
         [&](int c, int axis, int face, bool phys, bool cond, bool) {
           return !phys ? GHOST_KEEP
                  : cond && c == axis
                      ? GHOST_WALL
                      : (bCopies(c, face) ? GHOST_EVEN_CELL : GHOST_ZERO);
         });
  // the charge of the field solve: the image charge is opposite
  expect(GhostSet::CellChargeP, "CellChargeP",
         [&](int, int, int, bool, bool cond, bool physP) {
           return cond ? GHOST_ODD_CELL : physP ? GHOST_EVEN_CELL : GHOST_KEEP;
         });
  // div(Pi), a current: the image of E on a conductor, even elsewhere
  expect(GhostSet::CellCurrentP, "CellCurrentP",
         [&](int c, int axis, int, bool, bool cond, bool physP) {
           return cond    ? (c == axis ? GHOST_EVEN_CELL : GHOST_ODD_CELL)
                  : physP ? GHOST_EVEN_CELL
                          : GHOST_KEEP;
         });
  // Jhat smoothing: the image of E on a conductor, elsewhere the node mirror
  // of the E smoothing
  expect(GhostSet::NodeCurrentP, "NodeCurrentP",
         [&](int c, int axis, int, bool, bool cond, bool physP) {
           return cond ? eImage(c, axis) : physP ? GHOST_EVEN_NODE : GHOST_KEEP;
         });
  // the div(E) cleaning potential: the conductor image (odd), 0 beyond the
  // other faces; the div(B) one: no rule
  expect(GhostSet::Phi, "Phi", [&](int, int, int, bool phys, bool cond, bool) {
    return cond ? GHOST_ODD_CELL : phys ? GHOST_ZERO : GHOST_KEEP;
  });
  expect(GhostSet::Psi, "Psi",
         [&](int, int, int, bool, bool, bool) { return GHOST_KEEP; });
  return bad;
}

/** Failures of this rank on one layout. */
long runGhostFillLayout(const FillLayout& layout, const TestInput& baseInput,
                        int rank, int nprocs) {
  TestInput input = baseInput;
  input.nxc = 36;
  input.nyc = 32;
  input.nzc = 28;
  ConfigFile config = input.config(TestCase::GhostFill);
  for (const char* key : {"PERIODICX", "PERIODICX_P", "PERIODICY",
                          "PERIODICY_P", "PERIODICZ", "PERIODICZ_P"})
    config.add(key, 0);
  for (int f = 0; f < kFaces; f++) {
    config.add(faceKey("bcEMface", f), layout.bcEM[f]);
    config.add(faceKey("bcPface", f), layout.bcP[f]);
  }
  config.add("yes_sal", layout.sal);
  config.add("n_layers_sal", 3);
  config.add("ApplyInflowBcsEImage", 1);
  config.add("Case", layout.simCase);
  config.add("ForceWallB", layout.forceWallB);
  config.add("B0x", 0.3);
  config.add("B0y", -0.2);
  config.add("B0z", 0.25);

  Collective col(config, "gpuMaxwellSolverTest");
  VCtopology3D vct(col);
  if (nprocs != vct.getNprocs())
    throw std::runtime_error("MPI size does not match generated topology");
  vct.setup_vctopology(MPIdata::get_PicGlobalComm());
  Grid3DCU grid(&col, &vct);
  EMfields3D fields(&col, &grid, &vct);
  fields.gpuSolverAllocate();
  // the conductor wall values from a non-uniform node B
  initializeManufacturedFields(fields, grid, input);
  const cudaStream_t stream = fields.gpuSolverStream();
  fields.gpuSolverSyncH2D(stream);
  const FieldBoundary& bc = fields.gpuBoundary();

  std::mt19937_64 gen(97 + rank);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  long filled = 0;
  long failures = checkRuleTable(fields, layout.name, rank);
  for (int id = 0; id < static_cast<int>(GhostSet::Count); id++) {
    const GhostSet set = static_cast<GhostSet>(id);
    const FaceSlabs& shell = bc.shell(set);
    const int* e = shell.n;
    const size_t size = (size_t)e[0] * e[1] * e[2];
    const int slots = bc.slots(set);
    std::vector<GPUFieldArray3> arrays;
    std::vector<PinnedVector<cudaSolverType>> host(slots);
    for (int a = 0; a < slots; a++)
      arrays.emplace_back(e[0], e[1], e[2]);
    cudaErrChk(cudaDeviceSynchronize());
    cudaSolverType* p[kGhostBatchMax];
    for (int a = 0; a < slots; a++) {
      host[a].resize(size);
      for (auto& value : host[a])
        value = uniform(gen);
      arrays[a].copyFromHost(host[a].data());
      p[a] = arrays[a].devPtr();
    }
    // the uploads ran on the default stream, which the non-blocking solver
    // stream does not wait for
    cudaErrChk(cudaDeviceSynchronize());
    bc.fill(set, p, slots, stream);
    cudaErrChk(cudaStreamSynchronize(stream));

    auto at = [&](int i, int j, int k) {
      return ((size_t)i * e[1] + j) * e[2] + k;
    };
    int maxRank = 0;
    for (int a = 0; a < slots; a++)
      for (int f = 0; f < 6; f++)
        maxRank = std::max(maxRank, bc.rule(set, a, f).rank);
    for (int a = 0; a < slots; a++) {
      PinnedVector<cudaSolverType>& h = host[a];
      for (int pass = 0; pass <= maxRank; pass++)
        for (int f = 0; f < 6; f++) {
          const GhostRuleDev& r = bc.rule(set, a, f);
          if (!shell.active[f] || r.kind == GHOST_KEEP || r.rank != pass)
            continue;
          const int axis = f / 2, ghost = f % 2 ? e[axis] - 1 : 0;
          const int inward = f % 2 ? -1 : 1;
          const int slow = axis == 0 ? 1 : 0, fast = axis == 2 ? 1 : 2;
          const PinnedVector<cudaSolverType> wall =
              r.kind == GHOST_WALL
                  ? toHost(r.wall, (size_t)e[slow] * e[fast], stream)
                  : PinnedVector<cudaSolverType>();
          for (int u = 0; u < e[slow]; u++)
            for (int w = 0; w < e[fast]; w++) {
              int c3[3];
              c3[axis] = ghost;
              c3[slow] = u;
              c3[fast] = w;
              auto in = [&](int m) {
                int d3[3] = {c3[0], c3[1], c3[2]};
                d3[axis] += inward * m;
                return h[at(d3[0], d3[1], d3[2])];
              };
              double value = 0.0;
              switch (r.kind) {
              case GHOST_ZERO:
                value = 0.0;
                break;
              case GHOST_EVEN_CELL:
                value = in(1);
                break;
              case GHOST_ODD_CELL:
                value = -in(1);
                break;
              case GHOST_EVEN_NODE:
                value = in(2);
                break;
              case GHOST_ODD_NODE:
                value = 2.0 * in(1) - in(2);
                break;
              case GHOST_WALL:
                value = wall[(size_t)u * e[fast] + w] - in(1);
                break;
              case GHOST_CONST:
                value = r.value;
                break;
              case GHOST_COPY:
                value = in(r.copy);
                break;
              }
              h[at(c3[0], c3[1], c3[2])] = value;
              filled++;
            }
        }
      const PinnedVector<cudaSolverType> device =
          toHost(arrays[a].devPtr(), size, stream);
      long setFailures = 0;
      for (size_t m = 0; m < size; m++)
        // bitwise: the sign of a zero too
        if (std::memcmp(&device[m], &h[m], sizeof(cudaSolverType)) != 0 &&
            setFailures++ == 0) {
          const int i = (int)(m / ((size_t)e[1] * e[2]));
          const int j = (int)((m / e[2]) % e[1]), k = (int)(m % e[2]);
          std::cerr << "ghost-fill [" << layout.name << "] rank " << rank
                    << " set " << id << " array " << a << " at (" << i << ", "
                    << j << ", " << k << ") of (" << e[0] << ", " << e[1]
                    << ", " << e[2] << "): fill " << device[m] << ", passes "
                    << h[m] << "; rules (kind/rank)";
          for (int f = 0; f < 6; f++)
            std::cerr << " " << bc.rule(set, a, f).kind << "/"
                      << bc.rule(set, a, f).rank
                      << (shell.active[f] ? "" : "(inactive)");
          std::cerr << "\n";
        }
      failures += setFailures;
    }
  }

  // the moment fold: 2 per particle-physical face plane holding the node
  {
    const FaceSlabs& planes = bc.momentPlanes();
    const int* e = planes.n;
    const size_t size = (size_t)e[0] * e[1] * e[2];
    constexpr int kArrays = 4;
    std::vector<GPUFieldArray3> arrays;
    for (int a = 0; a < kArrays; a++)
      arrays.emplace_back(e[0], e[1], e[2]);
    cudaErrChk(cudaDeviceSynchronize());
    std::vector<PinnedVector<cudaSolverType>> host(kArrays);
    PinnedVector<cudaSolverType*> p(kArrays); // copied to the device
    for (int a = 0; a < kArrays; a++) {
      host[a].resize(size);
      for (auto& value : host[a])
        value = uniform(gen);
      arrays[a].copyFromHost(host[a].data());
      p[a] = arrays[a].devPtr();
    }
    cudaSolverType** d_p = nullptr;
    cudaErrChk(cudaMalloc(&d_p, kArrays * sizeof(cudaSolverType*)));
    cudaErrChk(cudaMemcpy(d_p, p.data(), kArrays * sizeof(cudaSolverType*),
                          cudaMemcpyHostToDevice));
    cudaErrChk(cudaDeviceSynchronize()); // as above
    bc.foldMoments(d_p, kArrays, stream);
    cudaErrChk(cudaStreamSynchronize(stream));
    cudaErrChk(cudaFree(d_p));
    for (int a = 0; a < kArrays; a++) {
      PinnedVector<cudaSolverType>& h = host[a];
      for (int f = 0; f < 6; f++) {
        if (!planes.active[f])
          continue;
        const int axis = f / 2, plane = f % 2 ? e[axis] - 2 : 1;
        for (int i = 1; i < e[0] - 1; i++)
          for (int j = 1; j < e[1] - 1; j++)
            for (int k = 1; k < e[2] - 1; k++) {
              const int c3[3] = {i, j, k};
              if (c3[axis] == plane)
                h[((size_t)i * e[1] + j) * e[2] + k] *= 2.0;
            }
      }
      const PinnedVector<cudaSolverType> device =
          toHost(arrays[a].devPtr(), size, stream);
      for (size_t m = 0; m < size; m++)
        failures += device[m] != h[m];
    }
  }

  long global[2], local[2] = {failures, filled};
  MPI_Allreduce(local, global, 2, MPI_LONG, MPI_SUM,
                MPIdata::get_PicGlobalComm());
  if (rank == 0)
    std::cout << "ghost-fill [" << layout.name << "]: " << global[1]
              << " ghost points of the passes, " << global[0]
              << " values differ from the passes\n";
  if (global[1] == 0)
    return rank == 0 ? 1 : 0;
  return rank == 0 ? (global[0] != 0) : 0;
}

/** The image-reference case on one layout and halo mode; failures of this
 *  rank. */
// The outflow layers of the plan against their rule, written here: on every
// outflow face of this rank, in Face order, the node planes from the ghost
// plane to L planes inside the face plane take the values of the reference
// plane next to them (LayerSet::OutflowMoments), and the cells from the
// ghost cell to L cells inside it lose the predicted charge
// (FieldBoundary::zeroOutflowCharge).
void checkOutflowLayers(const EMfields3D& fields, const Grid3DCU& grid,
                        Check& check) {
  const FieldBoundary& bc = fields.gpuBoundary();
  const VirtualTopology3D& vct = fields.get_vct();
  const Collective& col = fields.get_col();
  const cudaStream_t stream = fields.gpuSolverStream();
  const int L = std::max(3, col.getN_layers_sal());
  // the node array (or the cell array) with every point its index, after
  // the plan's layers and after the rule
  const auto differs = [&](bool onNodes) {
    const int n[3] = {onNodes ? grid.getNXN() : grid.getNXC(),
                      onNodes ? grid.getNYN() : grid.getNYC(),
                      onNodes ? grid.getNZN() : grid.getNZC()};
    const size_t size = (size_t)n[0] * n[1] * n[2];
    PinnedVector<cudaSolverType> h(size);
    for (size_t m = 0; m < size; m++)
      h[m] = 1.0 + m;
    GPUFieldArray3 device(n[0], n[1], n[2]);
    device.copyFromHost(h.data());
    cudaErrChk(cudaDeviceSynchronize()); // before the solver stream reads it
    if (onNodes)
      bc.layers(LayerSet::OutflowMoments, device.devPtr(), device.devPtr(),
                device.devPtr(), stream);
    else
      bc.zeroOutflowCharge(device.devPtr(), stream);
    for (int f = 0; f < kFaces; f++) {
      if (vct.neighbour(f) != MPI_PROC_NULL || col.getBcEMface(f) != 2 ||
          col.getBcPface(f) != 3)
        continue;
      const int a = f / 2, last = n[a] - 1;
      const int from = f % 2 ? last - L : 0, to = f % 2 ? last : L;
      const int reference = f % 2 ? from - 1 : to + 1;
      int c[3], r[3];
      for (c[0] = 0; c[0] < n[0]; c[0]++)
        for (c[1] = 0; c[1] < n[1]; c[1]++)
          for (c[2] = 0; c[2] < n[2]; c[2]++) {
            if (c[a] < from || c[a] > to)
              continue;
            for (int e = 0; e < 3; e++)
              r[e] = e == a ? reference : c[e];
            h[((size_t)c[0] * n[1] + c[1]) * n[2] + c[2]] =
                onNodes ? h[((size_t)r[0] * n[1] + r[1]) * n[2] + r[2]] : 0.0;
          }
    }
    const PinnedVector<cudaSolverType> got =
        toHost(device.devPtr(), size, stream);
    return !std::equal(h.begin(), h.end(), got.begin());
  };
  if (differs(true))
    check.fail("the outflow layers of the node moments differ from the rule");
  if (differs(false))
    check.fail("the cells without predicted charge differ from the rule");
}

int runImageLayout(const ImageLayout& layout, const TestInput& baseInput,
                   int haloOverlap, int rank, int nprocs) {
  if (layout.ranks[0] * layout.ranks[1] * layout.ranks[2] != kImageLayoutRanks)
    throw std::logic_error("an image layout must have 8 ranks");
  TestInput input = baseInput;
  input.nxc = layout.cells[0];
  input.nyc = layout.cells[1];
  input.nzc = layout.cells[2];
  input.xlen = layout.ranks[0];
  input.ylen = layout.ranks[1];
  input.zlen = layout.ranks[2];
  input.haloOverlap = haloOverlap;
  ConfigFile config = input.config(TestCase::ImageReference);
  const char* periodicKeys[3][2] = {{"PERIODICX", "PERIODICX_P"},
                                    {"PERIODICY", "PERIODICY_P"},
                                    {"PERIODICZ", "PERIODICZ_P"}};
  for (int a = 0; a < 3; a++)
    for (const char* key : periodicKeys[a])
      config.add(key, std::strchr(layout.periodic, "xyz"[a]) ? 1 : 0);
  for (int f = 0; f < kFaces; f++)
    if (layout.outflow & (1 << f)) {
      config.add(faceKey("bcEMface", f), 2);
      config.add(faceKey("bcPface", f), 3);
    }

  Collective col(config, "gpuMaxwellSolverTest");
  VCtopology3D vct(col);
  if (nprocs != vct.getNprocs())
    throw std::runtime_error("MPI size does not match generated topology");
  vct.setup_vctopology(MPIdata::get_PicGlobalComm());
  Grid3DCU grid(&col, &vct);
  EMfields3D fields(&col, &grid, &vct);
  fields.gpuSolverAllocate();

  Check check;
  check.rank = rank;
  check.tolerance = input.comparisonTolerance;
  runImageReferenceCase(fields, grid, input, layout, rank, check);
  checkOutflowLayers(fields, grid, check);
  return check.failures;
}

bool imageSplitsEverywhere(const EMfields3D& fields);

/** The active nodes, over all ranks and components, whose B differs from the
 *  interpolation of the cell B: in HaloMode::Overlap the step interpolates the
 *  nodes next to the faces after the exchange, the others before it. */
long countNodeBMismatches(EMfields3D& fields, const Grid3DCU& grid) {
  const cudaStream_t stream = fields.gpuSolverStream();
  const int nxn = grid.getNXN(), nyn = grid.getNYN(), nzn = grid.getNZN();
  const size_t nodes = (size_t)nxn * nyn * nzn;
  GPUFieldArray3 interpolated(nxn, nyn, nzn);
  // the allocation zeroes the array outside the solver stream
  cudaErrChk(cudaDeviceSynchronize());
  const auto cell = gpuMagneticCenterFields(fields);
  const auto node = gpuMagneticNodeFields(fields);
  long local = 0;
  for (int c = 0; c < 3; c++) {
    gpuInterpC2N(interpolated.devPtr(), cell[c]->devPtr(), nxn, nyn, nzn,
                 stream);
    const PinnedVector<cudaSolverType> expected =
        toHost(interpolated.devPtr(), nodes, stream);
    const PinnedVector<cudaSolverType> actual =
        toHost(node[c]->devPtr(), nodes, stream);
    for (int i = 1; i < nxn - 1; i++)
      for (int j = 1; j < nyn - 1; j++)
        for (int k = 1; k < nzn - 1; k++) {
          const size_t q = ((size_t)i * nyn + j) * nzn + k;
          local += actual[q] != expected[q];
        }
  }
  long global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_LONG, MPI_SUM,
                MPIdata::get_PicGlobalComm());
  return global;
}

WaveLevelResult runObliqueWaveLevel(int cells, const TestInput& baseInput,
                                    int nprocs) {
  TestInput input = baseInput;
  input.Lx = kObliqueWaveLength;
  input.Ly = kObliqueWaveLength;
  input.Lz = kObliqueWaveLength;
  input.nxc = cells;
  input.nyc = cells;
  input.nzc = cells;
  input.th = 1.0;
  input.gmresTolerance = 1.0e-12;

  const double spacing = kObliqueWaveLength / cells;
  const int steps = static_cast<int>(std::lround(
      kObliqueWaveFinalTime * input.c / (kObliqueWaveCourant * spacing)));
  if (steps <= 0) {
    throw std::runtime_error("oblique-wave refinement produced no time steps");
  }
  input.dt = kObliqueWaveFinalTime / steps;
  input.cycles = steps;

  ConfigFile config = input.config(TestCase::ObliqueWave);
  Collective col(config, "gpuMaxwellSolverTest");
  VCtopology3D vct(col);
  if (nprocs != vct.getNprocs()) {
    throw std::runtime_error("MPI size does not match generated topology");
  }
  vct.setup_vctopology(MPIdata::get_PicGlobalComm());

  Grid3DCU grid(&col, &vct);
  EMfields3D fields(&col, &grid, &vct);
  fields.gpuSolverAllocate();
  if (input.haloOverlap && !imageSplitsEverywhere(fields))
    throw std::runtime_error("oblique-wave: HaloOverlap = 1, but the Maxwell "
                             "image does not split");

  const ObliqueWave wave = makeObliqueWave(input);
  initializeObliqueWave(fields, grid, wave);
  const cudaStream_t stream = fields.gpuSolverStream();
  fields.gpuSolverSyncH2D(stream);

  for (int cycle = 0; cycle < steps; cycle++) {
    fields.gpuCalculateE(cycle);
    fields.gpuCalculateB(cycle);
  }

  fields.gpuSolverSyncD2H(FieldOutputArrays::all(), stream);
  const WaveState backwardEulerReference =
      backwardEulerWaveState(wave, input.dt, steps);
  const WaveState continuumReference =
      continuumWaveState(wave, kObliqueWaveFinalTime);
  return {cells,
          steps,
          input.dt,
          measureObliqueWaveError(fields, grid, wave, backwardEulerReference),
          measureObliqueWaveError(fields, grid, wave, continuumReference),
          countNodeBMismatches(fields, grid)};
}

double observedOrder(double coarseError, double fineError, int coarseCells,
                     int fineCells) {
  return std::log(coarseError / fineError) /
         std::log(static_cast<double>(fineCells) / coarseCells);
}

void requireWaveCondition(Check& check, bool condition,
                          const std::string& message) {
  if (!condition) {
    check.fail(message.c_str());
  }
}

int assessWaveStudy(
    int rank,
    const std::array<WaveLevelResult, kObliqueWaveCells.size()>& levels,
    const WaveStudyCriteria& study) {
  Check check;
  check.rank = rank;
  std::array<double, kObliqueWaveCells.size() - 1> electricOrders = {};
  std::array<double, kObliqueWaveCells.size() - 1> magneticOrders = {};
  std::array<double, kObliqueWaveCells.size() - 1> combinedOrders = {};

  for (size_t level = 0; level < levels.size(); level++) {
    const WaveLevelResult& result = levels[level];
    const WaveError& error = result.*study.errorMember;
    const unsigned long long expectedCount =
        static_cast<unsigned long long>(result.cells) * result.cells *
        result.cells;

    std::ostringstream countMessage;
    countMessage << "oblique-wave " << study.name << " N=" << result.cells
                 << " ownership count mismatch: nodes=" << error.nodeCount
                 << ", centers=" << error.centerCount
                 << ", expected=" << expectedCount;
    requireWaveCondition(check,
                         error.nodeCount == expectedCount &&
                             error.centerCount == expectedCount,
                         countMessage.str());

    const bool validErrors =
        std::isfinite(error.electricL2) && error.electricL2 > 0.0 &&
        std::isfinite(error.magneticL2) && error.magneticL2 > 0.0 &&
        std::isfinite(error.combinedL2) && error.combinedL2 > 0.0 &&
        std::isfinite(error.electricLinf) && error.electricLinf > 0.0 &&
        std::isfinite(error.magneticLinf) && error.magneticLinf > 0.0;
    std::ostringstream validityMessage;
    validityMessage << "oblique-wave " << study.name << " N=" << result.cells
                    << " produced a non-finite or non-positive error";
    requireWaveCondition(check, validErrors, validityMessage.str());

    if (level == 0) {
      continue;
    }

    const WaveLevelResult& coarse = levels[level - 1];
    const WaveError& coarseError = coarse.*study.errorMember;
    electricOrders[level - 1] = observedOrder(
        coarseError.electricL2, error.electricL2, coarse.cells, result.cells);
    magneticOrders[level - 1] = observedOrder(
        coarseError.magneticL2, error.magneticL2, coarse.cells, result.cells);
    combinedOrders[level - 1] = observedOrder(
        coarseError.combinedL2, error.combinedL2, coarse.cells, result.cells);

    std::ostringstream monotonicityMessage;
    monotonicityMessage << "oblique-wave " << study.name
                        << " errors did not all decrease from N="
                        << coarse.cells << " to N=" << result.cells;
    requireWaveCondition(check,
                         error.electricL2 < coarseError.electricL2 &&
                             error.magneticL2 < coarseError.magneticL2 &&
                             error.combinedL2 < coarseError.combinedL2 &&
                             error.electricLinf < coarseError.electricLinf &&
                             error.magneticLinf < coarseError.magneticLinf,
                         monotonicityMessage.str());

    std::ostringstream orderMessage;
    orderMessage << "oblique-wave " << study.name
                 << " orders from N=" << coarse.cells
                 << " to N=" << result.cells
                 << " are E=" << electricOrders[level - 1]
                 << ", B=" << magneticOrders[level - 1]
                 << ", combined=" << combinedOrders[level - 1]
                 << "; expected each in [" << study.minimumOrder << ", "
                 << study.maximumOrder << "] for th=1";
    requireWaveCondition(check,
                         std::isfinite(electricOrders[level - 1]) &&
                             std::isfinite(magneticOrders[level - 1]) &&
                             std::isfinite(combinedOrders[level - 1]) &&
                             electricOrders[level - 1] >= study.minimumOrder &&
                             electricOrders[level - 1] <= study.maximumOrder &&
                             magneticOrders[level - 1] >= study.minimumOrder &&
                             magneticOrders[level - 1] <= study.maximumOrder &&
                             combinedOrders[level - 1] >= study.minimumOrder &&
                             combinedOrders[level - 1] <= study.maximumOrder,
                         orderMessage.str());
  }

  const WaveError& fineError = levels.back().*study.errorMember;
  std::ostringstream fineMessage;
  fineMessage << "oblique-wave " << study.name << " finest combined error "
              << fineError.combinedL2 << " exceeds " << study.maximumFineL2;
  requireWaveCondition(check, fineError.combinedL2 < study.maximumFineL2,
                       fineMessage.str());

  std::ostringstream fineMaxMessage;
  fineMaxMessage << "oblique-wave " << study.name
                 << " finest Linf errors E=" << fineError.electricLinf
                 << ", B=" << fineError.magneticLinf << " exceed "
                 << study.maximumFineLinf;
  requireWaveCondition(check,
                       fineError.electricLinf < study.maximumFineLinf &&
                           fineError.magneticLinf < study.maximumFineLinf,
                       fineMaxMessage.str());

  std::cout << "Oblique-wave " << study.name << " convergence ("
            << study.reference << ", th=1, expected order "
            << study.expectedOrder << "):\n"
            << "  N      dt  steps       relL2(E)       relL2(B)"
               "    relL2(E,B)      p(E)      p(B)    p(E,B)"
               "     Linf(E)     Linf(B)\n";
  for (size_t level = 0; level < levels.size(); level++) {
    const WaveLevelResult& result = levels[level];
    const WaveError& error = result.*study.errorMember;
    std::cout << std::scientific << std::setprecision(6) << std::setw(4)
              << result.cells << "  " << std::setw(10) << result.dt << "  "
              << std::setw(5) << result.steps << "  " << std::setw(13)
              << error.electricL2 << "  " << std::setw(13) << error.magneticL2
              << "  " << std::setw(13) << error.combinedL2 << "  ";
    if (level == 0) {
      std::cout << "         -         -         -";
    } else {
      std::cout << std::setw(10) << electricOrders[level - 1] << "  "
                << std::setw(8) << magneticOrders[level - 1] << "  "
                << std::setw(8) << combinedOrders[level - 1];
    }
    std::cout << "  " << std::setw(11) << error.electricLinf << "  "
              << std::setw(11) << error.magneticLinf << "\n";
  }
  std::cout << std::defaultfloat;

  return check.failures;
}

int runObliqueWaveConvergence(int rank, int nprocs,
                              const TestInput& baseInput) {
  std::array<WaveLevelResult, kObliqueWaveCells.size()> levels;
  for (size_t level = 0; level < levels.size(); level++) {
    levels[level] =
        runObliqueWaveLevel(kObliqueWaveCells[level], baseInput, nprocs);
  }

  if (rank != 0) {
    return 0;
  }

  long nodeBMismatches = 0;
  for (const WaveLevelResult& level : levels)
    nodeBMismatches += level.nodeBMismatches;
  if (nodeBMismatches != 0)
    std::cerr << "oblique-wave: " << nodeBMismatches
              << " node B values differ from C2N of the cell B\n";

  const WaveStudyCriteria spatialStudy = {
      "spatial-only",
      "continuous-space backward-Euler reference",
      2.0,
      kMinimumSpatialOrder,
      kMaximumSpatialOrder,
      kMaximumFineSpatialL2,
      kMaximumFineSpatialLinf,
      &WaveLevelResult::spatialError};
  const WaveStudyCriteria spaceTimeStudy = {"space-time",
                                            "continuous Maxwell reference",
                                            1.0,
                                            kMinimumSpaceTimeOrder,
                                            kMaximumSpaceTimeOrder,
                                            kMaximumFineSpaceTimeL2,
                                            kMaximumFineSpaceTimeLinf,
                                            &WaveLevelResult::spaceTimeError};

  return (nodeBMismatches != 0 ? 1 : 0) +
         assessWaveStudy(rank, levels, spatialStudy) +
         assessWaveStudy(rank, levels, spaceTimeStudy);
}

/** With HaloOverlap = 1 the Maxwell image has to overlap its exchange on
 *  every rank (MaxwellImageBoxes::split): an overlap variant that fell back
 *  to the blocking image would test nothing more than the blocking one. */
bool imageSplitsEverywhere(const EMfields3D& fields) {
  int local = fields.gpuMaxwellImageBoxes().split ? 1 : 0, global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN,
                MPIdata::get_PicGlobalComm());
  return global == 1;
}

void checkOverlapSplit(const EMfields3D& fields, const TestInput& input,
                       int rank, Check& check) {
  if (input.haloOverlap && !imageSplitsEverywhere(fields) && rank == 0)
    check.fail("HaloOverlap = 1, but the Maxwell image does not split: the "
               "overlap variant would run the blocking image");
}

int runOnFields(TestCase testCase, EMfields3D& fields, Grid3DCU& grid,
                const TestInput& input, int rank) {
  Check check;
  check.rank = rank;
  check.tolerance = input.comparisonTolerance;

  fields.gpuSolverAllocate();
  checkOverlapSplit(fields, input, rank, check);

  switch (testCase) {
  case TestCase::Manufactured:
    runManufacturedCase(fields, grid, input, rank, check);
    break;

  case TestCase::InflowLayers:
    runInflowLayersCase(fields, grid, input, rank, check);
    break;

  case TestCase::ConductorWall:
    runConductorWallCase(fields, grid, input, rank, check);
    break;

  case TestCase::ClosedBox:
    runConductorEdgesCase(fields, grid, input, rank, check);
    runLocalImageCase(fields, grid, input, rank, check);
    break;

  case TestCase::ConductorModes:
    runConductorMode(fields, grid, input, check, true);
    runConductorMode(fields, grid, input, check, false);
    break;

  case TestCase::ObliqueWave:
  case TestCase::ImageReference:
  case TestCase::GhostFill:
  case TestCase::ParticleFaces:
    throw std::logic_error("this case runs through its own layouts or levels");
  }

  return check.failures;
}

/** One push of the particles of a species in zero fields (launchMover): the
 *  positions and departures of the particles and, after them, of the outflow
 *  copies; the counters of the mover and its wrap axes. */
struct ZeroFieldPush {
  PinnedVector<cudaSolverType> x, y, z, q;
  std::vector<departureArrayElementType> departure;
  MoverCounters count;
  unsigned wrapAxes;
};

ZeroFieldPush pushInZeroFields(ParticleSoAHost& species, Grid3DCU& grid,
                               double copyFactor = 1.0) {
  particleArrayCUDA particles(&species, 4);
  DeviceArray<ParticleSoADevice> view(1);
  particles.copyToDeviceAsync(view.devPtr(), 0);
  auto counters = DeviceArray<MoverCounters>::zeroed(1);
  auto sums =
      DeviceArray<hashedSum>::zeroed(departureArrayElementType::HASHED_SUM_NUM);
  auto departures =
      DeviceArray<departureArrayElementType>::zeroed(particles.getCapacity());
  const auto boundaries =
      MoverBoundaries::build(*species.getCollective(), grid);
  moverParameter mover(boundaries, &species, view.devPtr(), sums.devPtr(),
                       counters.devPtr());
  mover.departureArray = departures.devPtr();
  mover.copyChargeFactor = copyFactor;
  const grid3DCUDA mesh(&grid);
  auto fields =
      DeviceArray<cudaFieldType>::zeroed(24 * mesh.nxc * mesh.nyc * mesh.nzn);
  launchMover(mover, fields.devPtr(), mesh, particles.getNOP(), false, 0);

  ZeroFieldPush push;
  counters.copyToHost(&push.count);
  const size_t n =
      particles.getNOP() + push.count.openBCAppendCounters.accepted;
  push.x = toHost(particles.getX(), n, 0);
  push.y = toHost(particles.getY(), n, 0);
  push.z = toHost(particles.getZ(), n, 0);
  push.q = toHost(particles.getQ(), n, 0);
  push.departure.resize(n);
  cudaErrChk(cudaMemcpy(push.departure.data(), departures.devPtr(),
                        n * sizeof(departureArrayElementType),
                        cudaMemcpyDeviceToHost));
  push.wrapAxes = mover.wrapAxes;
  return push;
}

// A zero-field push crosses both Y outflows. The original exits, but the
// shifted copy is inside. On the X band seam a second copy crosses X and Y.
int checkOutflowPush(ConfigFile config, VCtopology3D& topology,
                     Grid3DCU& grid) {
  config.add("bcPfaceXright", BCparticles::EXIT);
  config.add("bcPfaceYleft", BCparticles::OPEN_OUTFLOW);
  config.add("bcPfaceYright", BCparticles::OPEN_OUTFLOW);
  config.add("dt", 8.0);
  Collective col(config, "outflow-push");
  ParticleSoAHost species(0, &col, &topology, &grid);
  const int rankX = topology.getCoordinates(0);
  const double midX = (grid.getXstart() + grid.getXend()) / 2;
  const double x = rankX == 1 ? grid.getXstart() : midX;
  const double z = (grid.getZstart() + grid.getZend()) / 2;
  const SpeciesParticle p(rankX == 1 ? 0.125 : 0., 0.5, 0., -1, x, 0.75, z, 0);
  species.appendFromAoS(&p, 1);
  const ZeroFieldPush push = pushInZeroFields(species, grid);
  const int copies = rankX == 1 ? 2 : 1;
  if (push.count.openBCAppendCounters.accepted != copies ||
      push.count.openBCAppendCounters.rejected)
    return 1;
  int bad = push.departure[0].dest != departureArrayElementType::DELETE;
  for (int i = 1; i < 1 + copies; ++i)
    bad += std::abs(push.y[i] - (4.75 - 3 * grid.getDY())) > 1.e-12;
  if (copies == 2)
    bad += std::abs(std::min(push.x[1], push.x[2]) - 1.) > 1.e-12 ||
           std::abs(std::max(push.x[1], push.x[2]) - (x + 1.)) > 1.e-12;
  // Y owns the pure Y copy. X owns the diagonal copy even when X is
  // unselected. The physical loss through Y-right counts once.
  bad += push.count.openBCAppendCounters.copiedCharge != 0 ||
         push.count.openBCAppendCounters.lostCharge != 0;
  config.add("OpenFaceZeroCurrent", "0 0 1 1 0 0");
  Collective controlled(config, "controlled-outflow-push");
  ParticleSoAHost beam(0, &controlled, &topology, &grid);
  beam.appendFromAoS(&p, 1);
  const auto counted = pushInZeroFields(beam, grid, 1.5);
  const auto& flux = counted.count.openBCAppendCounters;
  bad += flux.accepted != copies || flux.rejected != 0 ||
         flux.copiedCharge != -1.5 || flux.lostCharge != -1;
  if (flux.accepted == copies) {
    bad += counted.q[0] != -1;
    bad += std::count(counted.q.begin() + 1, counted.q.end(), -1.5) != 1;
    bad +=
        std::count(counted.q.begin() + 1, counted.q.end(), -1.0) != copies - 1;
  }
  // A single integral step can cross either limit. The next cycle must
  // recover as soon as the error recedes, including after a checkpoint.
  OutflowCurrent feedback;
  const unsigned bands = 1;
  for (const double sign : {-1.0, 1.0}) {
    const double limit =
        sign > 0 ? kOutflowCurrentMaxFactor : kOutflowCurrentMinFactor;
    feedback.integral = -10 * sign;
    bad += feedback.copyFactor(10 * sign, 1, 1, true) != limit;
    OutflowCurrent resumed;
    bad += !resumed.restore(feedback.record(bands), bands);
    bad += resumed.restore(feedback.record(bands), bands + 1);
    bad += resumed.copyFactor(10 * sign - (limit - 1), 1, 1, false) != 1;
  }
  return bad;
}

// Y periodic on its one rank: the mover wraps a zero-field push across it
// and keeps the particle; with another face crossed, the particle leaves
// through it already wrapped in y.  On X-left (outflow) a push out of the
// band also wraps its copy.  Z is periodic over two ranks: exchanged.
int checkPeriodicWrap(ConfigFile config) {
  config.add("PERIODICY_P", 1);
  config.add("bcPfaceXleft", BCparticles::OPEN_OUTFLOW);
  config.add("bcPfaceXright", BCparticles::EXIT);
  config.add("dt", 4.0);
  Collective col(config, "periodic-wrap");
  VCtopology3D vct(col);
  vct.setup_vctopology(MPIdata::get_PicGlobalComm());
  Grid3DCU grid(&col, &vct);
  ParticleSoAHost species(0, &col, &vct, &grid);
  const int rankX = vct.getCoordinates(0);
  const double Ly = col.getLy();
  const double xm = (grid.getXstart() + grid.getXend()) / 2;
  const double zm = (grid.getZstart() + grid.getZend()) / 2;
  const double xe = grid.getXend(), ze = grid.getZend();
  const double band = BCparticles::kOpenFaceLayers * grid.getDX();
  // (u, v, w, q, x, y, z, id); dy = 4 v = 1.5 across the y faces
  std::vector<SpeciesParticle> p = {
      {0, 0.375, 0, -1, xm, Ly - 0.5, zm, 0},            // y-high: stays
      {0, -0.375, 0, -1, xm, 0.5, zm, 1},                // y-low: stays
      {0, 0.375, 0.075, -1, xm, Ly - 0.5, ze - 0.1, 2}}; // and z-high
  if (rankX == 0) // y-high and out of the X-left band: a wrapped copy
    p.push_back({0.15, 0.375, 0, -1, band - 0.3, Ly - 0.5, zm, 3});
  else // y-low and x-high: the neighbour, or deleted by the EXIT face
    p.push_back({0.075, -0.375, 0, -1, xe - 0.1, 0.5, zm, 3});
  const int n = (int)p.size();
  species.appendFromAoS(p.data(), n);
  const ZeroFieldPush push = pushInZeroFields(species, grid);
  if (push.wrapAxes != 1u << 1 ||
      push.count.openBCAppendCounters.accepted != (rankX == 0 ? 1u : 0u))
    return 1;
  const auto wrapped = [&](double y) { return modulo(y, Ly, 1. / Ly); };
  const auto off = [](double a, double b) { return std::abs(a - b) > 1.e-12; };
  const auto& to = push.departure;
  const uint32_t toZ = 1 + FACE_ZR, toX = 1 + FACE_XR;
  int bad = to[0].dest != 0 || off(push.y[0], wrapped(Ly + 1.));
  bad += to[1].dest != 0 || off(push.y[1], wrapped(-1.));
  bad += to[2].dest != toZ || off(push.y[2], wrapped(Ly + 1.)) ||
         off(push.z[2], ze + 0.2);
  if (rankX == 0)
    bad += to[3].dest != toX || off(push.y[3], wrapped(Ly + 1.)) ||
           to[n].dest != 0 || off(push.x[n], 0.3) ||
           off(push.y[n], wrapped(Ly + 1.));
  else
    bad += to[3].dest != (rankX == vct.getXLEN() - 1
                              ? departureArrayElementType::DELETE
                              : toX) ||
           off(push.y[3], wrapped(-1.));
  return bad;
}

// Independent reference for the original scalar Philox draw order. A hot
// distribution exercises retries with and without a cached fourth normal.
__global__ void checkScalarRefill(ParticleSoADevice particles, int* errors) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= particles.getNOP())
    return;
  curandStatePhilox4_32_10_t rng;
  curand_init(13, p, 0, &rng);
  double u, v, w, x, y, z;
  do {
    u = .75 * curand_normal_double(&rng);
    v = .75 * curand_normal_double(&rng);
    w = .75 * curand_normal_double(&rng);
    x = curand_uniform_double(&rng);
    y = curand_uniform_double(&rng);
    z = p + curand_uniform_double(&rng);
  } while (u * u + v * v + w * w >= 1.);
  if (particles.u[p] != u || particles.v[p] != v || particles.w[p] != w ||
      particles.x[p] != x || particles.y[p] != y || particles.z[p] != z)
    atomicAdd(errors, 1);
}

int checkHotRefill() {
  constexpr int n = DEFAULT_BLOCK_SIZE + 1;
  injectionParameter param{};
  param.source.lattice = {{1, 1, 1}, {}, 1, 1, n, {1, 1, 1}, {1, 1, 1}};
  param.source.distribution.thermal = {.75, .75, .75};
  param.source.cSq = 1.;
  param.domainLengthX = param.domainLengthY = 1.;
  param.domainLengthZ = n;
  param.totalInjected = n;
  param.faces[0] = {1, 1, 1, 1, n, n};
  for (int i = 1; i < kFaces; ++i)
    param.pclOffset[i] = n;
  particleArrayCUDA particles(n, false, 1.);
  auto errors = DeviceArray<int>::zeroed(1);
  injectionKernel<<<2, DEFAULT_BLOCK_SIZE>>>(particles, param, 0, 13);
  cudaErrChk(cudaGetLastError());
  checkScalarRefill<<<2, DEFAULT_BLOCK_SIZE>>>(particles, errors.devPtr());
  cudaErrChk(cudaGetLastError());
  int bad;
  errors.copyToHost(&bad);
  return bad;
}

// All ranks must resume at the same sequence even if only one repaired IDs.
int checkRestoredIDs(VCtopology3D& vct) {
  const int rank = vct.getCartesian_rank();
  const auto comm = vct.getParticleComm();
  ParticleIDGeneratorState state;
  state.initialize(rank, vct.getNprocs(), 0, 2);
  cudaPclType_ID ids[]{0, PARTICLE_ID_INVALID, PARTICLE_ID_INVALID};
  // The only valid ID is zero. The other ranks have no particles.
  state.restoreIDs(ids, rank == 0 ? 3 : 0, comm);
  int bad = ids[0] != 0 || state.reserveHostSequenceBlock(0) != 3;
  if (rank == 0)
    bad +=
        ids[1] != state.idFromSequence(1) || ids[2] != state.idFromSequence(2);

  // A checkpoint with no IDs starts at sequence zero.
  state.initialize(rank, vct.getNprocs(), 1, 2);
  ids[0] = PARTICLE_ID_INVALID;
  state.restoreIDs(ids, 1, comm);
  bad += ids[0] != state.idFromSequence(0) ||
         state.generateHostID() != state.idFromSequence(1);
  return bad;
}

// Exercise the staged periodic sort and the on-demand sort on the same data.
int checkCellOrder(particleArrayCUDA& particles, Grid3DCU& grid) {
  const grid3DCUDA mesh(&grid);
  const uint32_t count = particles.getNOP();
  const uint32_t prefix = count / 2;
  CellSorter sorter;
  sorter.init(grid.sizes().cells(), particles.getCapacity());
  int bad = sorter.fullySorted(count);
  sorter.sort(&particles, mesh, prefix, 0);
  bad += !sorter.fullySorted(prefix) || sorter.fullySorted(count);

  sorter.enqueueSortAsync(&particles, mesh, count, 0);
  bad += sorter.fullySorted(prefix) || sorter.fullySorted(count);
  sorter.finishSort(0);
  bad += !sorter.fullySorted(count) || sorter.fullySorted(count + 1);
  sorter.invalidateOrder();
  bad += sorter.fullySorted(count);

  sorter.sort(&particles, mesh, count, 0);
  sorter.sort(&particles, mesh, 0, 0);
  bad += sorter.fullySorted(count) || sorter.fullySorted(0);
  cudaErrChk(cudaStreamSynchronize(0));
  return bad;
}

// Use the uneven face decomposition for both initialization and refill.
// Each cell belongs to exactly one inflow face in this fixture.
int checkFreshLoad(ConfigFile config, VCtopology3D& vct, Grid3DCU& grid) {
  namespace load = iPic3D::loading;
  config.add("TrackParticleID", "1 0");
  config.add("npcelx", "4 2");
  config.add("npcely", "5 2");
  config.add("npcelz", "4 2");
  config.add("w0", .125);
  config.add("pitch_angle", .4);
  config.add("Case", "GEMDoubleHarris");
  Collective col(config);
  ParticleSoAHost species(0, &col, &vct, &grid);
  auto plan = species.planInitialLoad(load::profile(col, 0));
  const int count = plan.count;
  int bad = species.getNOP() != 0 || !count;
  species.initializeParticleIDDeviceCounter();
  const auto ids = species.getParticleIDGenerator();
  EMfields3D fields(&col, &grid, &vct);
  const int n = grid.getNXN() * grid.getNYN() * grid.getNZN();
  auto rho = fields.getRHOns(0);
  for (int i = 0; i < grid.getNXN(); ++i)
    for (int j = 0; j < grid.getNYN(); ++j)
      for (int k = 0; k < grid.getNZN(); ++k)
        rho[i][j][k] = 1. + i + .25 * j + .125 * k;
  DeviceArray<double> density(n);
  density.copyFromHost(rho.get_arr());
  auto zero = DeviceArray<double>::zeroed(n);
  const auto* z = zero.devPtr();
  load::Nodes nodes{density.devPtr(), z, z, z, z, z, z, grid.getNYN(),
                    grid.getNZN()};
  particleArrayCUDA particles(count, true, 2.);
  auto errors = DeviceArray<load::LoadError>::zeroed(1);
  load::launchInitialLoad(plan, nodes, particles, ids, errors.devPtr(), 0);
  load::checkInitialLoad(plan, nodes, species, errors.devPtr(), 0);
  // A cold sheet has the same result with either sampler.
  ParticleSoAHost reference(0, &col, &vct, &grid);
  reference.loadOnHost(reference.planInitialLoad(plan.profile), fields);
  const auto compare = [&](const double* device, const double* expected) {
    const auto values = toHost(device, count, 0);
    for (int i = 0; i < count; ++i)
      bad += !(std::abs(values[i] - expected[i]) < 1e-12);
  };
  compare(particles.x, reference.getXall());
  compare(particles.y, reference.getYall());
  compare(particles.z, reference.getZall());
  compare(particles.q, reference.getQall());
  compare(particles.w, reference.getWall());

  ParticleCommInjection exchange(species);
  const auto refill = exchange.makeInjectionParameter();
  if (refill.totalInjected != count)
    return bad + 1;
  injectionKernel<<<getGridSize(count, DEFAULT_BLOCK_SIZE),
                    DEFAULT_BLOCK_SIZE>>>(particles, refill, count, 0);
  cudaErrChk(cudaGetLastError());
  std::vector<cudaPclType_ID> values(2 * count);
  cudaErrChk(cudaMemcpy(values.data(), particles.id,
                        values.size() * sizeof(values[0]),
                        cudaMemcpyDeviceToHost));
  std::sort(values.begin() + count, values.end());
  const auto q = toHost(particles.q, 2 * count, 0);
  for (int i = 0; i < count; ++i) {
    bad +=
        values[i] != reference.getParticleIDall()[i] ||
        values[i + count] != ids.idFromSequence(col.maxInitialParticles(0) + i);
    bad += q[i] != reference.getQall()[i] ||
           q[count + i] != refill.chargePerParticle;
  }

  // With qom < 0 and Jx = rho / 8, the mean is -1/8. Only x is hot.
  plan.profile = load::Profile::LocalThermal;
  std::vector<double> current(n), pressure(n);
  for (int i = 0; i < n; ++i) {
    current[i] = .125 * rho.get_arr()[i];
    pressure[i] = .01 * rho.get_arr()[i];
  }
  DeviceArray<double> jx(n), pxx(n);
  jx.copyFromHost(current.data());
  pxx.copyFromHost(pressure.data());
  nodes.jx = jx.devPtr();
  nodes.pxx = pxx.devPtr();
  load::launchInitialLoad(plan, nodes, particles, ids, errors.devPtr(), 0);
  load::checkInitialLoad(plan, nodes, species, errors.devPtr(), 0);
  const auto u = toHost(particles.u, count, 0),
             w = toHost(particles.w, count, 0);
  double sum = 0., squares = 0.;
  for (int i = 0; i < count; ++i) {
    bad += !(std::abs(u[i]) < col.getC()) || w[i] != 0.;
    sum += u[i] + .125;
    squares += (u[i] + .125) * (u[i] + .125);
  }
  bad += std::abs(sum / count) > .015 || std::abs(squares / count - .01) > .003;
  bad += checkCellOrder(particles, grid);

  // A batch must reproduce the corresponding slots of the complete launch.
  ParticleSoAHost tracer(1, &col, &vct, &grid);
  const auto pitch = tracer.planInitialLoad(load::profile(col, 1));
  particleArrayCUDA full(pitch.count, false, 1.);
  const int first = pitch.count / 3;
  particleArrayCUDA tail(pitch.count - first, false, 1.);
  load::launchInitialLoad(pitch, nodes, full, {}, nullptr, 0);
  load::launchInitialLoad(pitch, nodes, tail, {}, nullptr, 0, first);
  const auto all = toHost(full.u, full.nop, 0),
             part = toHost(tail.u, tail.nop, 0);
  bad += full.id != nullptr ||
         !std::equal(part.begin(), part.end(), all.begin() + first);
  return bad;
}

// Neutral bands on three outflow faces that meet at corners, next to two
// open-inflow layers and an unselected outflow, on ranks that cut the
// patches.  One copy in every cell of the rank, and some that leave it: the
// factor of the patch that the ownership rule, restated here cell by cell,
// gives a cell must drop, keep or double its copy.  Random node densities
// then give the charge of every patch, cell by cell, and the state of the
// control.
int checkNeutralBand(TestInput input) {
  constexpr int width = BCparticles::kOpenFaceLayers, side = kBandPatchCells;
  const int domain[] = {40, 47, 38};
  input.nxc = domain[0], input.nyc = domain[1], input.nzc = domain[2];
  input.xlen = input.ylen = input.zlen = 2;
  ConfigFile config = input.config(TestCase::ParticleFaces);
  for (const char* key : {"PERIODICX_P", "PERIODICY_P", "PERIODICZ_P"})
    config.add(key, 0);
  const int codes[kFaces] = {
      BCparticles::OPEN_INFLOW,  BCparticles::OPEN_OUTFLOW,
      BCparticles::OPEN_OUTFLOW, BCparticles::OPEN_INFLOW,
      BCparticles::OPEN_OUTFLOW, BCparticles::OPEN_OUTFLOW};
  for (int f = 0; f < kFaces; ++f)
    config.add(std::string("bcPface") + kFaceNames[f], codes[f]);
  config.add("OpenFaceNeutralBand", "0 1 1 0 0 1");
  const unsigned selected = 0b100110;

  Collective col(config, "neutral-band");
  VCtopology3D vct(col);
  vct.setup_vctopology(MPIdata::get_PicGlobalComm());
  Grid3DCU grid(&col, &vct);
  const grid3DCUDA mesh(&grid);
  NeutralBand band(col, grid);
  const int patches = band.arrays.count;
  const int cells[] = {grid.getNXC() - 2, grid.getNYC() - 2, grid.getNZC() - 2};
  const int offset[] = {grid.getCellOffsetX(), grid.getCellOffsetY(),
                        grid.getCellOffsetZ()};

  // The patch of a cell of the rank: face, then its two patches of the domain
  using Patch = std::array<int, 3>;
  const auto layer = [&](int f) {
    return codes[f] == BCparticles::OPEN_INFLOW ? width : 0;
  };
  const auto patchOf = [&](const int cell[3]) {
    int at[3];
    for (int a = 0; a < 3; ++a) {
      at[a] = offset[a] + cell[a];
      if (at[a] < layer(2 * a) || at[a] >= domain[a] - layer(2 * a + 1))
        return Patch{-1, 0, 0};
    }
    for (int f = 0; f < kFaces; ++f) {
      const int a = f / 2;
      if (!(selected >> f & 1) ||
          (f % 2 ? at[a] < domain[a] - width : at[a] >= width))
        continue;
      const auto along = [&](int b) {
        const int whole = (domain[b] - layer(2 * b) - layer(2 * b + 1)) / side;
        return std::min((at[b] - layer(2 * b)) / side, whole - 1);
      };
      return Patch{f, along(a == 0 ? 1 : 0), along(a == 2 ? 1 : 2)};
    }
    return Patch{-1, 0, 0};
  };
  const auto entryOf = [&](const Patch& p) {
    const auto& layout = band.layout;
    const int a = faceAxis(p[0]);
    return layout.entry(layout.first(p[0]), p[0],
                        p[1] - layout.patchStart[slowAxis(a)],
                        p[2] - layout.patchStart[fastAxis(a)]);
  };

  // ---- the copies: after `resident` particles that stay as they are ----
  // Factors 0, 1 and 2 decide the fate of a copy; 0.5 and 1.5 its odds
  constexpr std::array<double, 5> factors{0.0, 1.0, 2.0, 0.5, 1.5};
  constexpr int resident = 7;
  ParticleSoAHost species(0, &col, &vct, &grid);
  std::vector<SpeciesParticle> p;
  const double start[] = {grid.getXstart(), grid.getYstart(), grid.getZstart()};
  const double spacing[] = {grid.getDX(), grid.getDY(), grid.getDZ()};
  const auto place = [&](double i, double j, double k) {
    // a velocity and a charge that tell the copies apart
    const double tag = p.size();
    p.emplace_back(tag, -tag, 2 * tag, -1 - tag, start[0] + i * spacing[0],
                   start[1] + j * spacing[1], start[2] + k * spacing[2], 0);
  };
  for (int i = 0; i < resident; ++i)
    place(cells[0] - 0.5, cells[1] - 0.5, cells[2] - 0.5);
  for (int i = 0; i < cells[0]; ++i)
    for (int j = 0; j < cells[1]; ++j)
      for (int k = 0; k < cells[2]; ++k)
        place(i + 0.25, j + 0.5, k + 0.75);
  const int total = p.size(), leaving = cells[1];
  for (int j = 0; j < leaving; ++j) // to the neighbour or out, in z
    place(cells[0] - 0.5, j + 0.5, cells[2] + 0.5);
  const int appended = p.size() - resident;
  species.appendFromAoS(p.data(), p.size());
  particleArrayCUDA particles(&species, 3);
  particles.setNOP(resident);
  DeviceArray<ParticleSoADevice> view(1);
  particles.copyToDeviceAsync(view.devPtr(), 0);

  PinnedVector<departureArrayElementType> departure(particles.getCapacity());
  for (int n = 0; n < leaving; ++n)
    departure[total + n].dest = departureArrayElementType::ZHIGH;
  auto departures = DeviceArray<departureArrayElementType>::fromHost(departure);
  auto sums =
      DeviceArray<hashedSum>::zeroed(departureArrayElementType::HASHED_SUM_NUM);
  PinnedVector<MoverCounters> count(1);
  count[0].openBCAppendCounters.accepted = appended;
  auto counters = DeviceArray<MoverCounters>::fromHost(count);
  moverParameter mover(MoverBoundaries::build(col, grid), &species,
                       view.devPtr(), sums.devPtr(), counters.devPtr());
  mover.departureArray = departures.devPtr();

  int bad = 0;
  std::vector<double> copied(patches, 0.0);
  if (patches) {
    PinnedVector<double> factor(patches);
    for (int i = 0; i < patches; ++i)
      factor[i] = factors[i % factors.size()];
    cudaErrChk(cudaMemcpy(band.arrays[BandField::Factor], factor.data(),
                          patches * sizeof(double), cudaMemcpyHostToDevice));
    // a launch far smaller than the copies: every thread takes many
    band.controlCopies(0, mover, 1, mesh, 0);
  }
  counters.copyToHost(count.data());
  const auto& flux = count[0].openBCAppendCounters;
  bad += flux.rejected != 0;
  const int after = resident + flux.accepted;
  const auto x = toHost(particles.getX(), after, 0),
             y = toHost(particles.getY(), after, 0),
             z = toHost(particles.getZ(), after, 0),
             u = toHost(particles.getU(), after, 0),
             v = toHost(particles.getV(), after, 0),
             w = toHost(particles.getW(), after, 0),
             q = toHost(particles.getQ(), after, 0);
  departures.copyToHost(departure.data());
  const auto entryAt = [&](int n) {
    const int cell[] = {int(std::floor((x[n] - start[0]) / spacing[0])),
                        int(std::floor((y[n] - start[1]) / spacing[1])),
                        int(std::floor((z[n] - start[2]) / spacing[2]))};
    const Patch patch = patchOf(cell);
    return patch[0] < 0 ? -1 : entryOf(patch);
  };
  // the second copies: one at most per copy, with its velocity and charge, in
  // its patch, at its depth under the face
  std::vector<int> second(p.size(), -1);
  for (int n = p.size(); n < after; ++n) {
    const int of = int(u[n]);
    if (of < resident || of >= total || second[of] >= 0) {
      ++bad;
      continue;
    }
    second[of] = n;
    const int entry = entryAt(n);
    bad += v[n] != -u[n] || w[n] != 2 * u[n] || q[n] != q[of] ||
           departure[n].dest != 0 || entry < 0 || entry != entryAt(of);
    if (entry >= 0) {
      int f = 0;
      while (entry >= band.layout.first(f + 1))
        ++f;
      const auto& depth = f / 2 == 0 ? x : f / 2 == 1 ? y : z;
      bad += depth[n] != depth[of];
    }
  }
  double odds = 0, variance = 0; // of the copies with an uncertain fate
  int dropped = 0;
  for (int n = 0; n < int(p.size()); ++n) {
    const bool deleted = departure[n].dest == departureArrayElementType::DELETE;
    dropped += deleted;
    bad += u[n] != n || q[n] != -1.0 - n; // nothing else changes
    const int entry = n < resident || n >= total ? -1 : entryAt(n);
    if (entry < 0) {
      bad += deleted || second[n] >= 0;
      continue;
    }
    copied[entry] += 1.0 + n;
    const double g = factors[entry % factors.size()];
    const bool doubled = second[n] >= 0;
    if (g == int(g)) {
      bad += deleted != (g == 0) || doubled != (g == 2);
    } else {
      bad += (g < 1 ? doubled : deleted);
      odds += (g < 1 ? deleted : doubled) - 0.5;
      variance += 0.25;
    }
  }
  bad += std::abs(odds) > 5 * std::sqrt(variance);
  PinnedVector<hashedSum> buckets(sums.size());
  sums.copyToHost(buckets.data());
  bad += buckets[departureArrayElementType::DELETE_HASHEDSUM_INDEX].getSum() !=
         dropped;

  // ---- the charge of the patches and the state ----
  const int ns = 2;
  const int nodes = mesh.nxn * mesh.nyn * mesh.nzn;
  PinnedVector<cudaSolverType> density(ns * nodes);
  std::mt19937 random(17 + vct.getCartesian_rank());
  std::uniform_real_distribution<double> uniform(-1.0, 1.5);
  for (double& value : density)
    value = uniform(random);
  const auto rhons = DeviceArray<cudaSolverType>::fromHost(density);
  std::vector<double> charge(patches, 0.0);
  for (int i = 0; i < cells[0]; ++i)
    for (int j = 0; j < cells[1]; ++j)
      for (int k = 0; k < cells[2]; ++k) {
        const int cell[] = {i, j, k};
        const Patch patch = patchOf(cell);
        if (patch[0] < 0)
          continue;
        double sum = 0;
        for (int n = 0; n < 8 * ns; ++n)
          sum += density[n / 8 * nodes +
                         ((i + 1 + (n >> 2 & 1)) * mesh.nyn +
                          (j + 1 + (n >> 1 & 1))) *
                             mesh.nzn +
                         (k + 1 + (n & 1))];
        charge[entryOf(patch)] +=
            sum / 8 * spacing[0] * spacing[1] * spacing[2];
      }
  if (patches) {
    const PatchFieldRange<BandField> all{BandField::Copied, BandField::Mean};
    const double tau = 5;
    std::vector<double> integral(patches, 0.0);
    // two cycles, the second without copies, then an evaluation
    for (int cycle = 0; cycle < 3; ++cycle) {
      band.update(rhons.devPtr(), ns, mesh, tau, cycle < 2, 0);
      const auto host = band.toHost(all, 0);
      for (int i = 0; i < patches; ++i) {
        const double mean = cycle == 0 ? copied[i] : copied[i] / 2;
        const double g =
            neutralBandFactor(charge[i], mean, tau, cycle < 2, integral[i]);
        const auto off = [&](BandField field, double value) {
          return !(std::abs(host[field][i] - value) <=
                   1e-11 * std::max(1.0, std::abs(value)));
        };
        bad += host[BandField::Copied][i] != 0;
        bad += off(BandField::Charge, charge[i]) ||
               off(BandField::Mean, mean) || off(BandField::Factor, g) ||
               off(BandField::Integral, integral[i]);
      }
    }
    bad += band.cycles != 2;
  }
  // The law, with the integral near one end of the range: noise that takes g
  // to both limits must not shift it, and a lasting charge takes it to the
  // end of the range and no further.
  double steady = -0.5, wound = 0;
  for (int cycle = 0; cycle < 1000; ++cycle) {
    neutralBandFactor(cycle % 2 ? 3 : -3, 1, 10, true, steady);
    neutralBandFactor(1e3, 1, 10, true, wound);
  }
  bad += std::abs(steady + 0.5) > 1e-12 || wound != 10;
  bad += neutralBandFactor(-10, 1, 10, false, wound) != 1 || wound != 10;
  bad += neutralBandFactor(-1, 0, 10, true, wound) != 1;
  bad += neutralBandFactor(-30, 1, 10, false, wound) != kBandMinFactor;
  // ranks with no band, one band and corners; every band somewhere
  int held[2] = {patches > 0, band.layout.faces}, all[2];
  MPI_Allreduce(&held[0], &all[0], 1, MPI_INT, MPI_SUM, vct.getParticleComm());
  MPI_Allreduce(&held[1], &all[1], 1, MPI_INT, MPI_BOR, vct.getParticleComm());
  bad += all[0] != 7 || all[1] != int(selected);
  return bad;
}

// A one-cell last rank cuts the X-right band across an MPI interface.
// Both Y bands overlap. Check ownership cell by cell, including the corners.
int checkParticleFaces(TestInput input) {
  input.nxc = 10;
  input.nyc = 5;
  input.nzc = 8;
  input.xlen = 4;
  input.ylen = 1;
  input.zlen = 2;
  ConfigFile config = input.config(TestCase::ParticleFaces);
  config.add("PERIODICX_P", 0);
  config.add("PERIODICY_P", 0);
  config.add("bcPfaceXleft", 3);
  config.add("bcPfaceXright", 2);
  config.add("bcPfaceYleft", 2);
  config.add("bcPfaceYright", 2);
  config.add("rhoINJECT", 1);
  config.add("nsTestPart", 1);
  config.add("pitch_angle", 0);
  config.add("energy", 0.1);
  config.add("qom", "-1 -1");
  for (const char* key : {"npcelx", "npcely", "npcelz"})
    config.add(key, "1 1");

  Collective col(config, "particle-faces");
  VCtopology3D vct(col);
  vct.setup_vctopology(MPIdata::get_PicGlobalComm());
  Grid3DCU grid(&col, &vct);
  ParticleSoAHost species(0, &col, &vct, &grid);
  ParticleCommInjection exchange(species);
  const auto injection = exchange.makeInjectionParameter();
  const int nx = grid.getNXC() - 2, ny = grid.getNYC() - 2,
            nz = grid.getNZC() - 2;
  std::vector<int> visits(nx * ny * nz);
  int bad = checkOutflowPush(config, vct, grid) + checkPeriodicWrap(config);
  bad += checkHotRefill();
  bad += checkRestoredIDs(vct);
  bad += checkFreshLoad(config, vct, grid);
  bad += checkNeutralBand(input);
  // The last X rank lies entirely inside the X-right inflow. It has no
  // active cells to contribute to the Y-left band or its reported factors.
  ConfigFile thin = config;
  thin.add("bcPfaceYleft", BCparticles::OPEN_OUTFLOW);
  thin.add("OpenFaceNeutralBand", "0 0 1 0 0 0");
  Collective clipped(thin, "clipped-band");
  bad += NeutralBand(clipped, grid).active() !=
         (grid.getCellOffsetX() < input.nxc - BCparticles::kOpenFaceLayers);
  for (int f = 0; f < kFaces; ++f) {
    const auto& r = injection.faces[f];
    for (int cell = 0; cell < r.nCells; ++cell) {
      const int i = r.ixBeg - 1 + cell / (r.nY.d * r.nZ.d);
      const int j = r.iyBeg - 1 + (cell / r.nZ.d) % r.nY.d;
      const int k = r.izBeg - 1 + cell % r.nZ.d;
      if (i < 0 || i >= nx || j < 0 || j >= ny || k < 0 || k >= nz) {
        ++bad;
        continue;
      }
      ++visits[(i * ny + j) * nz + k];
      const int expected = grid.getCellOffsetX() + i >= input.nxc - 3
                               ? FACE_XR
                               : (j < 3 ? FACE_YL : FACE_YR);
      bad += f != expected;
    }
  }
  bad += injection.totalInjected != nx * ny * nz;
  bad +=
      std::count_if(visits.begin(), visits.end(), [](int n) { return n != 1; });

  // One particle escapes through outflow, the other wraps through Z.
  // Some escaping particles begin several MPI hops away from X-left.
  const double x = (grid.getXstart() + grid.getXend()) / 2;
  const double z = (grid.getZstart() + grid.getZend()) / 2;
  const SpeciesParticle p[] = {{0, 0, 0, -1, -0.5, 1, z, 0},
                               {0, 0, 0, -1, x, 1, z + input.Lz, 1}};
  exchange.appendFromAoS(p, 2);
  exchange.separateAndSendParticles();
  exchange.recommunicateParticlesUntilDone(1);
  if (exchange.getCommNOP() != 1)
    ++bad;
  else {
    const auto& kept = exchange.getCommPclsData()[0];
    bad += kept.get_id() != 1 || kept.get_x() != x || kept.get_z() != z;
  }
  // Every X rank sends a long flight past X-left. Even the global boundary
  // fallback must deliver its loss to the one owner along this rank line.
  ConfigFile longFlight = config;
  longFlight.add("nxc", 4 * input.xlen);
  longFlight.add("bcPfaceYright", BCparticles::EXIT);
  longFlight.add("bcPfaceYleft", BCparticles::OPEN_OUTFLOW);
  longFlight.add("OpenFaceZeroCurrent", "1 0 1 0 0 0");
  longFlight.add("dt", 0.5);
  Collective selected(longFlight, "outflow-exchange");
  Grid3DCU selectedGrid(&selected, &vct);
  ParticleSoAHost selectedSpecies(0, &selected, &vct, &selectedGrid);
  ParticleCommInjection selectedExchange(selectedSpecies);
  const SpeciesParticle corner(0, 0, 0, -2, -0.5, input.Ly + 1, z, 2);
  selectedExchange.appendFromAoS(p, 1);
  selectedExchange.appendFromAoS(&corner, 1);
  selectedExchange.separateAndSendParticles();
  const double lost = selectedExchange.recommunicateParticlesUntilDone(1);
  bad += lost != (vct.getCoordinates(0) == 0 ? -3 * input.xlen : 0);
  bad += selectedExchange.getCommNOP() != 0;
  selectedExchange.separateAndSendParticles();
  bad += selectedExchange.recommunicateParticlesUntilDone(1) != 0;
  if (vct.getCoordinates(0) == 0) {
    // At two selected band edges the X, Y and diagonal copies all contribute.
    const int layers = BCparticles::kOpenFaceLayers;
    const SpeciesParticle source(0.25, 0.25, 0, -1,
                                 layers * selectedGrid.getDX(),
                                 layers * selectedGrid.getDY(), z, 0);
    selectedSpecies.appendFromAoS(&source, 1);
    const auto pushed = pushInZeroFields(selectedSpecies, selectedGrid, 1.5);
    const auto& flux = pushed.count.openBCAppendCounters;
    bad += flux.accepted != 3 || flux.rejected != 0 ||
           flux.copiedCharge != -4.5 || flux.lostCharge != 0;
  }
  ParticleSoAHost tracer(1, &col, &vct, &grid);
  ParticleCommInjection tracerExchange(tracer);
  bad += tracerExchange.makeInjectionParameter().totalInjected != 0;

  // The reference species follows each read of the deck on the same object.
  config.add("bcPfaceYright", BCparticles::EXIT);
  config.add("uth", 0.1);
  config.add("OpenFaceSheath", "0 0 1 0 0 0");
  col.ReadInput(config);
  bad += col.getOpenFaceSheathSpecies() != 0;
  config.add("OpenFaceSheath", "0 0 0 0 0 0");
  col.ReadInput(config);
  bad += col.getOpenFaceSheathSpecies() != -1;
  int global;
  MPI_Allreduce(&bad, &global, 1, MPI_INT, MPI_SUM, vct.getParticleComm());
  return global;
}

// Compare the cleaning potential against an ordinary solve with the buffer
// charge removed explicitly. Xright spans two ranks (5 cells split 3+2);
// Yleft meets it at a corner. Zleft's outflow code is on a periodic axis.
int checkOpenLayerCleaning(TestInput input, int rank, int steps) {
  input.Lx = input.nxc = 5;
  input.Ly = input.nyc = 22;
  input.Lz = input.nzc = 6;
  ConfigFile config = input.config(TestCase::Manufactured);
  config.add("PoissonCorrection", "yes");
  config.add("PoissonChebMaxIter", steps);
  config.add("PERIODICX_P", 0);
  config.add("bcPfaceXright", BCparticles::OPEN_OUTFLOW);
  config.add("PERIODICY", 0);
  config.add("PERIODICY_P", 0);
  config.add("bcPfaceYleft", BCparticles::OPEN_INFLOW);
  config.add("bcEMfaceYleft", BCfields::OPEN);
  config.add("n_layers_sal", 4);
  config.add("bcPfaceZleft", BCparticles::OPEN_OUTFLOW);

  Check check;
  check.rank = rank;
  check.tolerance = input.comparisonTolerance;
  std::vector<double> reference;
  for (bool mask : {false, true}) {
    if (mask)
      config.add("PoissonCorrectionExcludeOpenLayers", 1);
    Collective col(config);
    VCtopology3D vct(col);
    vct.setup_vctopology(MPIdata::get_PicGlobalComm());
    Grid3DCU grid(&col, &vct);
    EMfields3D fields(&col, &grid, &vct);
    fields.gpuSolverAllocate();
    zeroFields(fields);
    const auto stream = fields.gpuSolverStream();
    fields.gpuSolverSyncH2D(stream);
    const auto phi = fields.getPHI();
    PinnedVector<cudaSolverType> rho(fields.gpuRhoc().size(), 0.0);
    forEachIndex(interiorBounds(phi), [&](int i, int j, int k) {
      const int x = grid.getCellOffsetX() + i - 1;
      const int y = grid.getCellOffsetY() + j - 1;
      if (mask || (x < input.nxc - BCparticles::kOpenFaceLayers &&
                   y >= BCparticles::kOpenFaceLayers))
        rho[(i * grid.getNYC() + j) * grid.getNZC() + k] = 1.0 + x + y;
    });
    fields.gpuRhoc().copyFromHostAsync(rho.data(), stream);
    fields.gpuCalculateE(0);
    FieldOutputArrays output;
    output.phi = true;
    fields.gpuSolverSyncD2H(output, stream);
    size_t row = 0;
    forEachIndex(interiorBounds(phi), [&](int i, int j, int k) {
      if (!mask)
        reference.push_back(phi.get(i, j, k));
      else
        check.near("open-layer cleaning potential", phi.get(i, j, k),
                   reference[row++], i, j, k);
    });
  }
  if (std::none_of(reference.begin(), reference.end(),
                   [](double p) { return std::abs(p) > 1e-8; }))
    check.fail("retained interior charge produced no cleaning potential");
  int failures;
  MPI_Allreduce(&check.failures, &failures, 1, MPI_INT, MPI_SUM,
                MPIdata::get_PicGlobalComm());
  return failures;
}

int runCase(TestCase testCase, int rank, int nprocs, const TestInput& input) {
  if (testCase == TestCase::ParticleFaces)
    return checkParticleFaces(input);
  if (testCase == TestCase::ObliqueWave ||
      testCase == TestCase::ImageReference || testCase == TestCase::GhostFill) {
    int localFailures = 0;
    if (testCase == TestCase::ObliqueWave)
      localFailures = runObliqueWaveConvergence(rank, nprocs, input);
    else if (testCase == TestCase::GhostFill)
      for (const FillLayout& layout : kFillLayouts)
        localFailures +=
            static_cast<int>(runGhostFillLayout(layout, input, rank, nprocs));
    else
      for (const ImageLayout& layout : kImageLayouts)
        localFailures +=
            runImageLayout(layout, input, input.haloOverlap, rank, nprocs);
    int globalFailures = 0;
    MPI_Allreduce(&localFailures, &globalFailures, 1, MPI_INT, MPI_SUM,
                  MPIdata::get_PicGlobalComm());
    return globalFailures;
  }

  TestInput caseInput = input;
  if (testCase == TestCase::ConductorWall) {
    // Keep an odd local y extent and both halo paths on a smaller grid.
    caseInput.nxc = 32;
    caseInput.nyc = 30;
    caseInput.nzc = 32;
  }
  // conductor-modes: a small vacuum box, theta = 1/2
  if (testCase == TestCase::ConductorModes) {
    caseInput.Lx = 1.0;
    caseInput.Ly = 1.0;
    caseInput.Lz = 0.25;
    caseInput.nxc = 32;
    caseInput.nyc = 32;
    caseInput.nzc = 8;   // 4 cells per rank: the overlap variant splits
    caseInput.dt = 0.02; // about 45 steps per period for each polarization
    caseInput.th = 0.5;
  }
  ConfigFile config = caseInput.config(testCase);
  Collective col(config, "gpuMaxwellSolverTest");
  VCtopology3D vct(col);
  if (nprocs != vct.getNprocs()) {
    throw std::runtime_error("MPI size does not match generated topology");
  }
  vct.setup_vctopology(MPIdata::get_PicGlobalComm());

  Grid3DCU grid(&col, &vct);
  EMfields3D fields(&col, &grid, &vct);

  const int localFailures =
      runOnFields(testCase, fields, grid, caseInput, rank);
  int globalFailures = 0;
  MPI_Allreduce(&localFailures, &globalFailures, 1, MPI_INT, MPI_SUM,
                MPIdata::get_PicGlobalComm());
  return globalFailures;
}

/** The failures of a case, in both halo modes where its steps differ between
 *  them; oblique-wave also checks the split interpolation of B. */
int runCaseInModes(TestCase testCase, int rank, int nprocs, TestInput input) {
  int failures = 0;
  if (testCase == TestCase::InflowLayers)
    for (int steps : {iPic3D::kDefaultSolverConfig.poissonChebMaxIter, 0})
      failures += checkOpenLayerCleaning(input, rank, steps);
  if (testCase == TestCase::ObliqueWave) {
    const int local = runInterpolationRangeComplementRegression(rank);
    MPI_Allreduce(&local, &failures, 1, MPI_INT, MPI_SUM,
                  MPIdata::get_PicGlobalComm());
  }
  const bool bothModes = testCase == TestCase::ImageReference ||
                         testCase == TestCase::ObliqueWave ||
                         testCase == TestCase::InflowLayers ||
                         testCase == TestCase::ConductorWall;
  for (int overlap = 0; overlap <= (bothModes ? 1 : 0); overlap++) {
    input.haloOverlap = overlap;
    failures += runCase(testCase, rank, nprocs, input);
  }
  return failures;
}

} // namespace

int main(int argc, char** argv) {
  MPIdata::init(&argc, &argv);

  int exitCode = 0;
  try {
    const int rank = MPIdata::get_rank();
    const int nprocs = MPIdata::get_nprocs();
    TestInput input;

    if (nprocs != input.mpiRanks()) {
      if (rank == 0) {
        std::cerr << "GPU Maxwell solver test requires " << input.mpiRanks()
                  << " MPI ranks for the configured " << input.xlen << "x"
                  << input.ylen << "x" << input.zlen
                  << " subdomains, but it was launched with " << nprocs
                  << ".\n";
      }
      MPIdata::finalize_mpi();
      return EXIT_FAILURE;
    }

    const int localDeviceReady = selectDeviceForRank(rank) ? 1 : 0;
    int allDeviceReady = 0;
    MPI_Allreduce(&localDeviceReady, &allDeviceReady, 1, MPI_INT, MPI_MIN,
                  MPIdata::get_PicGlobalComm());
    if (!allDeviceReady) {
      if (rank == 0) {
        std::cerr << "GPU Maxwell solver test requires every MPI rank to have "
                  << "a visible CUDA/HIP device.\n";
      }
      MPIdata::finalize_mpi();
      return EXIT_FAILURE;
    }

    Parameters::init_parameters();

    const auto selected = selectedCases(argc, argv);
    int failures = 0;
    for (size_t i = 0; i < kCases.size(); ++i) {
      if (!selected[i])
        continue;
      const NamedCase& c = kCases[i];
      const int caseFailures = runCaseInModes(c.id, rank, nprocs, input);
      failures += caseFailures;
      if (rank == 0)
        reportCaseResult(c.name, caseFailures);
    }
    if (rank == 0 && selected.all() && failures == 0)
      std::cout << "gpuMaxwellSolverTest all PASS\n";
    exitCode = failures == 0 ? 0 : 1;
  } catch (const std::exception& ex) {
    std::cerr << "[rank " << MPIdata::get_rank() << "] " << ex.what() << "\n";
    MPI_Abort(MPIdata::get_PicGlobalComm(), 1);
  } catch (...) {
    std::cerr << "[rank " << MPIdata::get_rank() << "] unknown exception\n";
    MPI_Abort(MPIdata::get_PicGlobalComm(), 1);
  }

  MPIdata::finalize_mpi();
  return exitCode;
}
