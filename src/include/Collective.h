/* iPIC3D was originally developed by Stefano Markidis and Giovanni Lapenta.
 * This release was contributed by Alec Johnson and Ivy Bo Peng.
 * Publications that use results from iPIC3D need to properly cite
 * 'S. Markidis, G. Lapenta, and Rizwan-uddin. "Multi-scale simulations of
 * plasma with iPIC3D." Mathematics and Computers in Simulation 80.7 (2010):
 * 1509-1519.'
 *
 *        Copyright 2015 KTH Royal Institute of Technology
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/***************************************************************************
  Collective.h  -  Stefano Markidis, Giovanni Lapenta
  -------------------------------------------------------------------------- */

/*! Collective properties. Input physical parameters for the simulation.  Use
 * ConfigFile to parse the input file @date Wed Jun 8 2011 @par Copyright: (C)
 * 2011 K.U. LEUVEN @author Pierre Henri, Stefano Markidis @version 1.0 */

#ifndef COLLECTIVE_H
#define COLLECTIVE_H

#ifdef BATSRUS
#include "InterfaceFluid.h"
#endif
#include "BoundaryFaces.h"
#include "DataAnalysisInput.h"
#include "Grid3DCU.h"
#include "OutputTagConfig.h"
#include "ProbePlan.h"
#include "ProbesInput.h"
#include "VCtopology3D.h"
#include "aligned_vector.h"
#include <array>
#include <memory>
#include <string>
#include <vector>

namespace iPic3D {
/** Simulation case selected by the input key Case. */
enum class CaseType {
  GEMnoPert,
  ForceFree,
  GEM,
  GEMDoubleHarris,
  Batsrus,
  Dipole,
  Dipole2D,
  NullPoints,
  TaylorGreen,
  HumpPert,
  RandomCase,
  GEMHarris,
  Default // unknown string → default initialisation
};
} // namespace iPic3D

class ConfigFile;
using namespace std;

class Collective
#ifdef BATSRUS
    : public InterfaceFluid
#endif
{
private:
  enum Enum {
    thedefault = 0,
    initial,
    final,
    // used by ImplSusceptMode
    explPredict,
    implPredict,
    NUMBER_OF_ENUMS, // this must be last
    INVALID_ENUM
  };
  int read_enum_parameter(const char* option_name, const char* default_value,
                          const ConfigFile& config);
  /** Stops the run on every rank unless ok; rank 0 prints "ERROR: in input
   *  file <name> <fmt...>". */
  void requireInput(bool ok, const char* fmt, ...) const;
  /** Reads the on/off option key into value, which holds its default: 0 or
   *  1 (read<bool> takes any other word for true). */
  void readSwitch(const ConfigFile& config, const char* key, bool& value) const;
  /** Reads and checks the data-analysis options (after ns, qom, the cells
   *  and XLEN, YLEN, ZLEN). */
  void readDataAnalysisInput(const ConfigFile& config);
  /** The 0/1 flags of key, one per face (Xleft Xright Yleft Yright Zleft
   *  Zright), as a mask (bit f: face f); 0 without the key. */
  unsigned readFaceMask(const ConfigFile& config, const char* key) const;
  /** Reads and checks OpenFaceSheath and OpenFaceZeroCurrent, and chooses
   *  the reference species of the sheath (after the species, the cells, the
   *  lengths, XLEN, YLEN, ZLEN, c, dt and the particle boundary codes). */
  void readOpenFaceControls(const ConfigFile& config);
  /** Reads and checks the options of the two sets of probes (after Lx, Ly,
   *  Lz, the cells and XLEN, YLEN, ZLEN; before dx, dy, dz are set). */
  void readProbesInput(const ConfigFile& config);
  /** The trajectory of a moving probe from a file of
   *  MovingProbeTrajectories: lines of "t x y z" in increasing time, '#'
   *  starts a comment. */
  ProbeTrajectory readProbeTrajectory(const std::string& file) const;
  /** The `count` orbits of moving probes, of the MovingProbeOrbit options:
   *  Mu and Center of the body (the centre of the planet by default), then
   *  for each orbit, or one for all, Periapsis, Apoapsis, Inclination, Node,
   *  PeriapsisArgument, PeriapsisTime and Speedup. */
  std::vector<ProbeOrbit> readProbeOrbits(const ConfigFile& config,
                                          size_t count) const;
  /** A set of probes of the run (Print): what they sample, a warning of the
   *  stationary ones that give the same values, and the trajectories. */
  void printProbes(const ProbesInput& probes) const;

public:
  static const char* get_name_of_enum(int in);

public:
  /*! constructor: initialize physical parameters with values */
  Collective(int argc, char** argv);
  Collective(const ConfigFile& config,
             const std::string& input_name = "in-memory", bool restart = false);
  /*! read input file */
  void ReadInput(string inputfile);
  void ReadInput(const ConfigFile& config);
  void read_field_restart(const VCtopology3D* vct, const Grid* grid,
                          arr3_double Bxn, arr3_double Byn, arr3_double Bzn,
                          arr3_double Ex, arr3_double Ey, arr3_double Ez,
                          arr4_double* rhons_, int ns) const;

  void read_particles_restart(const VCtopology3D* vct, int species_number,
                              vector_double& u, vector_double& v,
                              vector_double& w, vector_double& q,
                              vector_double& x, vector_double& y,
                              vector_double& z,
                              vector_cudaPclType_ID& id) const;

  void init_derived_parameters();
  /*! Print physical parameters */
  void Print();
  /*! save settings in SaveDirName/SimulationData.txt, after header (the
   * build and run report of c_Solver::Init) */
  void save(const std::string& header = "");

  // accessors
  //
  int getDim() const { return (dim); }
  double getLx() const { return (Lx); }
  double getLy() const { return (Ly); }
  double getLz() const { return (Lz); }
  double getx_center_dipole() const { return (x_center_dipole); }
  double gety_center_dipole() const { return (y_center_dipole); }
  double getz_center_dipole() const { return (z_center_dipole); }
  double getx_center_planet() const { return (x_center_planet); }
  double gety_center_planet() const { return (y_center_planet); }
  double getz_center_planet() const { return (z_center_planet); }
  double getPlanet_radius() const { return (Planet_radius); }

  // ── Planet reflection model ──
  // 0 = specular (mirror) reflection,  1 = diffuse (Lambert cosine law)
  int getPlanetReflectionType() const { return (planetReflectionType); }
  // the closest to the planet centre a reflected particle is placed, in
  // planet radii
  double getPlanetReflectMinRadius() const { return PlanetReflectMinRadius; }

  // ── Exosphere / planet species parameters ──
  int getNumSolarWindSpecies() const { return (numSolarWindSpecies); }
  int getNumPlanetarySpecies() const { return (numPlanetarySpecies); }
  int getEnableExosphereInjection() const { return (enableExosphereInjection); }
  double getMaxInjectionRadius() const { return (maxInjectionRadius); }
  int getMaxExosphereParticlesPerSpecies() const {
    return (maxExosphereParticlesPerSpecies);
  }
  double getNeutralSurfaceDensity(int neutralSpecies) const {
    return (neutralSurfaceDensity[neutralSpecies]);
  }
  double getExosphericScaleHeight(int neutralSpecies) const {
    return (exosphericScaleHeight[neutralSpecies]);
  }
  double getPhotoionizationFrequency(int neutralSpecies) const {
    return (photoionizationFrequency[neutralSpecies]);
  }
  double getMacroParticleWeightRatio(int neutralSpecies) const {
    return (macroParticleWeightRatio[neutralSpecies]);
  }

  int getNxc() const { return (nxc); }
  int getNyc() const { return (nyc); }
  int getNzc() const { return (nzc); }
  int getXLEN() const { return (XLEN); }
  int getYLEN() const { return (YLEN); }
  int getZLEN() const { return (ZLEN); }

  /*! Data-analysis options (histograms, GMM, macrocell spectra) */
  const DataAnalysisInput& getDataAnalysis() const { return dataAnalysis_; }
  /*! The options of the stationary probes, then of the moving ones
   *  (Probes.h) */
  const std::array<ProbesInput, 2>& getProbes() const { return probes_; }
  /*! The grid of the probes on the rank at coords in the decomposition */
  ProbeGrid getProbeGrid(const std::array<int, 3>& coords) const {
    return {{nxc, nyc, nzc},
            {XLEN, YLEN, ZLEN},
            coords,
            {Lx, Ly, Lz},
            periodicAxis};
  }
  bool getPERIODICX() const { return periodicAxis[0]; }
  bool getPERIODICY() const { return periodicAxis[1]; }
  bool getPERIODICZ() const { return periodicAxis[2]; }
  bool getPERIODICX_P() const { return periodicP[0]; }
  bool getPERIODICY_P() const { return periodicP[1]; }
  bool getPERIODICZ_P() const { return periodicP[2]; }
  double getDx() const { return (dx); }
  double getDy() const { return (dy); }
  double getDz() const { return (dz); }
  double getC() const { return (c); }
  double getDt() const { return (dt); }
  double getTh() const { return (th); }
  double getPushWithBatTime() const { return PushWithBatTime; }
  double getPushWithEatTime() const { return PushWithEatTime; }
  double getImplSusceptTime() const { return ImplSusceptTime; }
  int getImplSusceptMode() const { return ImplSusceptMode; }
  double getSmooth() const { return (Smooth); }
  int getSmoothNiter() const { return SmoothNiter; }
  /*! The Smooth below which the filter's response to the shortest grid modes
   *  is negative, so that every pass flips their sign: 1/2 in 3D, 1/4 in 2D
   *  (directions of one periodic cell do not count), 0 in 1D. */
  double smoothFlipBound() const;
  bool getHaloOverlap() const { return haloOverlap; }
  double getSolverSourceGrowthLimit() const { return solverSourceGrowthLimit; }
  bool getSolverStopOnNonConvergence() const {
    return solverStopOnNonConvergence;
  }
  int getNcycles() const { return (ncycles); }
  int getNs() const { return (ns); }
  int getNsTestPart() const { return (nstestpart); }
  int getNpcel(int nspecies) const { return (npcel[nspecies]); }
  int getNpcelx(int nspecies) const { return (npcelx[nspecies]); }
  int getNpcely(int nspecies) const { return (npcely[nspecies]); }
  int getNpcelz(int nspecies) const { return (npcelz[nspecies]); }
  // int getNp(int nspecies)const{ return (np[nspecies]); }
  // int getNpMax(int nspecies)const{ return (npMax[nspecies]); }
  double getNpMaxNpRatio() const { return (NpMaxNpRatio); }
  double getQOM(int nspecies) const { return (qom[nspecies]); }
  double getRHOinit(int nspecies) const { return (rhoINIT[nspecies]); }
  double getRHOinject(int nspecies) const { return (rhoINJECT[nspecies]); }
  double getUth(int nspecies) const { return (uth[nspecies]); }
  double getVth(int nspecies) const { return (vth[nspecies]); }
  double getWth(int nspecies) const { return (wth[nspecies]); }
  double getU0(int nspecies) const { return (u0[nspecies]); }
  double getV0(int nspecies) const { return (v0[nspecies]); }
  double getW0(int nspecies) const { return (w0[nspecies]); }

  double getPitchAngle(int nspecies) const { return (pitch_angle[nspecies]); }
  double getEnergy(int nspecies) const { return (energy[nspecies]); }
  int getTestPartFlushCycle() const { return (testPartFlushCycle); }

  /** The particle code of face f (Face order; BCparticles). */
  int getBcPface(int f) const { return bcPface[f]; }
  /** The field code of face f (Face order; BCfields). */
  int getBcEMface(int f) const { return bcEMface[f]; }
  /** The electrostatic-potential code of face f (only copied into the
   *  output). */
  int getBcPHIface(int f) const { return bcPHIface[f]; }
  /** The field kind of face f where it is physical, from its two codes
   *  (fieldKindOf: the same rule on every face). */
  FaceKind getFieldKind(int f) const {
    return fieldKindOf(bcEMface[f], bcPface[f]);
  }
  /** The particle code of face f as a boundary of the domain: bcPface, or
   *  -1 on an axis periodic for the particles, where the domain has none.
   *  The one rule of the input checks, the injection and the mover. */
  int particleFaceCode(int f) const {
    return periodicP[faceAxis(f)] ? -1 : bcPface[f];
  }
  /** Whether face f is an open-inflow face of the particles: bcPface = 2 on
   *  an axis not periodic for them. */
  bool isOpenInflowFace(int f) const {
    return particleFaceCode(f) == BCparticles::OPEN_INFLOW;
  }
  bool isOpenParticleFace(int f) const {
    const int code = particleFaceCode(f);
    return code == BCparticles::OPEN_INFLOW ||
           code == BCparticles::OPEN_OUTFLOW;
  }
  /** Number of this rank's interior cells along the face normal that belong
   *  to the global open particle layer. Zero on closed or periodic faces. */
  int localOpenLayerCells(int f, const Grid& grid) const;
  /** The cells of the domain in the layer of face f: those of an open-inflow
   *  layer on an open-inflow face, else 0. */
  int openInflowLayerCells(int f) const {
    return isOpenInflowFace(f) ? BCparticles::kOpenFaceLayers : 0;
  }
  /** Whether open-inflow face f has a sheath at the inner edge of its layer
   *  (OpenFaceSheath). */
  bool getOpenFaceSheath(int f) const { return openFaceSheath & (1u << f); }
  /** The species whose thermal energy per charge sets the potential scale of
   *  the sheath of the open-inflow faces, and one of whose macro-particles
   *  is its least charge exchanged per cycle: the first refilled species
   *  with q < 0 and a thermal spread, else the first refilled one with a
   *  thermal spread; -1 without OpenFaceSheath. */
  int getOpenFaceSheathSpecies() const { return openFaceSheathSpecies; }
  /** The faces selected by OpenFaceZeroCurrent (bit f: face f), open
   *  particle outflows, and the relaxation time of their control in cycles
   *  (OpenFaceZeroCurrentCycles). */
  unsigned getZeroCurrentOutflowFaces() const {
    return zeroCurrentOutflowFaces;
  }
  double getOpenFaceZeroCurrentCycles() const {
    return openFaceZeroCurrentCycles;
  }
  /** Cycles between the log reports of the sheath and of the zero-current
   *  outflows (OpenFaceReportCycle); <= 0: none. */
  int getOpenFaceReportCycle() const { return openFaceReportCycle; }
  bool getApplyInflowBcsEImage() const { return applyInflowBcsEImage; }
  bool getForceWallB() const { return forceWallB; }
  bool getOutflowLayerSolved() const { return outflowLayerSolved; }
  int getYes_sal() const { return (yes_sal); }
  int getN_layers_sal() const { return (n_layers_sal); }
  int getSal_tangential_B() const { return (sal_tangential_B); }
  double getDelta() const { return (delta); }
  double getB0x() const { return (B0x); }
  double getB0y() const { return (B0y); }
  double getB0z() const { return (B0z); }
  double getB1x() const { return (B1x); }
  double getB1y() const { return (B1y); }
  double getB1z() const { return (B1z); }
  double getPertGEM() const { return pertGEM; }
  double getPertHump() const { return pertHump; }
  double getDeltaxHump() const { return deltaxHump; }
  double getDeltayHump() const { return deltayHump; }
  double getKxHump() const { return kxHump; }
  double getKyHump() const { return kyHump; }
  int getCurrentFromAmpere() const { return currentFromAmpere; }
  int getSpatiallyVaryingThermal() const { return spatiallyVaryingThermal; }
  // bool getVerbose()const{ return (verbose); }
  int getRestart_status() const { return (restart_status); }
  string getSaveDirName() const { return (SaveDirName); }
  string getRestartDirName() const { return (RestartDirName); }
  string getRestartReadDirName() const { return (RestartReadDirName); }
  /** Slot the restart reads ("A" or "B"); "" for a fresh run. */
  string getRestartReadSlot() const { return (RestartReadSlot); }
  /** On rank 0: slots passed over during the selection and why, or "". */
  string getRestartSelectionReport() const { return (RestartSelectionReport); }
  string getinputfile() const { return (inputfile); }
  string getCase() const { return (Case); }
  iPic3D::CaseType getCaseType() const { return caseType_; }
  /** Planet cases use the relativistic mover and its kinetic diagnostics. */
  bool hasPlanet() const {
    return caseType_ == iPic3D::CaseType::Dipole ||
           caseType_ == iPic3D::CaseType::Dipole2D;
  }
  /** The farthest one push moves a particle, c dt, with either mover: the
   *  relativistic push moves it with its mean velocity, below c; the
   *  standard push with the mean of its start velocity, below c
   *  (subluminal at every source of particles, capped by every push), and
   *  of its capped end velocity.  The ranks within it of a face apply the
   *  rules of that face to the pushes. */
  double pushReach() const { return c * dt; }
  string getSimName() const { return (SimName); }
  /** FieldWriteMethod: the field output backend. */
  string getFieldWriteMethod() const { return fieldWriteMethod; }
  string getFieldOutputTag() const { return FieldOutputTag; }
  string getMomentsOutputTag() const { return MomentsOutputTag; }
  const OutputTagConfig& getOutputConfig() const { return outputConfig_; }
  string getPclOutputTag() const { return ParticlesOutputTag; }
  /** The arrays that ParticlesOutputTag names. */
  const ParticleOutputArrays& getParticlesOutputArrays() const {
    return ParticlesOutputArrays;
  }
  /** ParticlesWriteMethod, RestartWriteMethod: the backend of the particle
   *  output and of the checkpoints, adios2 or shdf5, "" for the first of
   *  them in the build (IOManager). */
  string getParticlesWriteMethod() const { return ParticlesWriteMethod; }
  string getRestartWriteMethod() const { return RestartWriteMethod; }
  /** AsyncOutput: the particle outputs, the checkpoints and the serial-HDF5
   *  field outputs are written on writer threads while the run goes on
   *  (AsyncOutput.h). */
  bool getAsyncOutput() const { return asyncOutput; }
  /** ParticlesOutputSpecies: the species whose particles are written,
   *  increasing. */
  const std::vector<int>& getParticlesOutputSpecies() const {
    return ParticlesOutputSpecies;
  }
  /** ParticlesOutputTrackedFraction selects the particles of species that
   *  the particle output writes: a value from 0 to 1 for a species with IDs
   *  (TrackParticleID). -1 is off; a species without IDs ignores it. */
  bool particleOutputFractionOn(int species) const {
    return getTrackParticleID(species) &&
           ParticlesOutputTrackedFraction[species] >= 0.0;
  }
  /** The fraction of the particles of species that the particle output
   *  writes, those of u < fraction (particleOutputSelect.cuh), with
   *  particleOutputFractionOn; else 1. */
  double particleOutputFraction(int species) const {
    return particleOutputFractionOn(species)
               ? ParticlesOutputTrackedFraction[species]
               : 1.0;
  }
  /** The most particles of species the particle output writes in a cell,
   *  0: no cap. ParticlesOutputMaxPerCell, ignored (0) with
   *  particleOutputFractionOn. */
  int particleOutputMaxPerCell(int species) const {
    return particleOutputFractionOn(species)
               ? 0
               : ParticlesOutputMaxPerCell[species];
  }
  /** The particle output writes some of the particles of species only
   *  (particleOutputFraction below 1 or particleOutputMaxPerCell). */
  bool particleOutputSelected(int species) const {
    return particleOutputFraction(species) < 1.0 ||
           particleOutputMaxPerCell(species) > 0;
  }
  /** Every species, 0, ..., ns - 1: those of a checkpoint. */
  const std::vector<int>& getAllSpecies() const { return AllSpecies; }
  bool getTrackParticleID(int species) const {
    return species >= 0 && species < static_cast<int>(TrackParticleID.size())
               ? TrackParticleID[species] != 0
               : false;
  }
  string getPoissonCorrection() const { return (PoissonCorrection); }
  int getPoissonCorrectionCycle() const { return (PoissonCorrectionCycle); }
  /** Shell thickness in dx around the planet excluded from the div(E)
   *  correction source. A negative value disables the mask. */
  double getPoissonCorrectionPlanetCells() const {
    return PoissonCorrectionPlanetCells;
  }
  bool getPoissonCorrectionExcludeOpenLayers() const {
    return poissonCorrectionExcludeOpenLayers;
  }
  string getdivBCorrection() const { return (divBCorrection); }
  int getdivBCorrectionCycle() const { return (divBCorrectionCycle); }
  int getLast_cycle() const { return (last_cycle); }
  double getVinj() const { return (Vinj); }
  double getCGtol() const { return (CGtol); }
  double getGMREStol() const { return (GMREStol); }
  double getDivCleaningTol() const { return (DivCleaningTol); }
  int getNiterMover() const { return (NiterMover); }
  string getSolverType() const { return (SolverType); }
  int getChebyshevMaxIter() const { return (ChebyshevMaxIter); }
  double getChebyshevEigMin() const { return (ChebyshevEigMin); }
  double getChebyshevEigMax() const { return (ChebyshevEigMax); }
  int getBlockJacobiSweeps() const { return (BlockJacobiSweeps); }
  double getBlockJacobiOmega() const { return (BlockJacobiOmega); }
  int getPoissonChebMaxIter() const { return (PoissonChebMaxIter); }
  double getPoissonChebRescaleEigMin() const {
    return (PoissonChebRescaleEigMin);
  }
  double getPoissonChebRescaleEigMax() const {
    return (PoissonChebRescaleEigMax);
  }
  double getPoissonChebEigRatio() const { return (PoissonChebEigRatio); }
  int getFieldOutputCycle() const { return (FieldOutputCycle); }
  int getParticlesOutputCycle() const { return (ParticlesOutputCycle); }
  int getTestParticlesOutputCycle() const { return (TestParticlesOutputCycle); }
  int getRestartOutputCycle() const { return (RestartOutputCycle); }
  int getDiagnosticsOutputCycle() const { return (DiagnosticsOutputCycle); }
  int getPlanetDiagnosticsCycle() const { return (PlanetDiagnosticsCycle); }
  int getSortingCycle() const { return (SortingCycle); }
  bool getParticleSplitting() const { return (ParticleSplitting); }
  bool getParticleMerging() const { return (ParticleMerging); }
  double getParticleSplittingThreshold() const {
    return (ParticleSplittingThreshold);
  }
  double getParticleMergingThreshold() const {
    return (ParticleMergingThreshold);
  }
  bool getCallFinalize() const { return (CallFinalize); }
  bool particle_output_is_off() const;
  /** Whether the particles are written: an output cycle and an array. */
  bool particle_output_requested() const;
  /** Whether the conserved-quantity diagnostics run at a cycle
   *  (DiagnosticsOutputCycle). */
  bool diagnostics_due(int cycle) const;
  bool testparticle_output_is_off() const;
  bool field_output_is_off() const;

  string getParaviewScriptPath() const { return ParaviewScriptPath; }

private:
  /*! inputfile */
  string inputfile;
  string ParaviewScriptPath;
  /*! light speed */
  double c;
  /*! 4 pi */
  double fourpi;
  /*! time step */
  double dt;
  //
  // parameters used to support second order accuracy in time
  //
  /*! decentering parameter */
  double th; // second-order for th=1/2, stable for 1/2 <= th <= 1
  /*! time of magnetic field used in particle push (0=initial, 1=final) */
  double PushWithBatTime; // 0=initial (default), 1=final
  /*! time of electric field used in particle push */
  double PushWithEatTime; // 0=initial, 1=final (default)
  /*! means of estimating time-advanced implicit susceptibility */
  int ImplSusceptMode; // "initial" (default), "explPredict", "implPredict"
  /*! time of implicit susceptibility used in field advance */
  double ImplSusceptTime; // 0=initial (default), 1=final
  //
  /*! Smoothing value */
  double Smooth;
  int SmoothNiter;
  /*! Field solver: overlap the halo exchanges of the Maxwell image, the
   *  smoothing and the B / hat-moment interpolation with the computation that
   *  does not read the exchanged values (HaloOverlap, default 0) */
  bool haloOverlap;
  /*! Field-solver guard: stop the run when the 2-norm of the Maxwell
   *  right-hand side grows by more than this factor from one cycle to the
   *  next, or is not finite; <= 0 disables the growth test
   *  (SolverSourceGrowthLimit, default 100) */
  double solverSourceGrowthLimit;
  /*! Field-solver guard: stop the run when a Krylov field solve (Maxwell
   *  GMRES/FGMRES, div(E)/div(B) cleaning) ends without converging; false
   *  only warns (SolverStopOnNonConvergence, default 1) */
  bool solverStopOnNonConvergence;
  /*! number of time cycles */
  int ncycles;
  /*! data-analysis options */
  DataAnalysisInput dataAnalysis_;
  /*! probe options: the stationary probes, then the moving ones */
  std::array<ProbesInput, 2> probes_;
  /*! physical space dimensions */
  int dim;
  /*! simulation box length - X direction */
  double Lx;
  /*! simulation box length - Y direction */
  double Ly;
  /*! simulation box length - Z direction */
  double Lz;
  /*! dipole center - X direction */
  double x_center_dipole;
  /*! dipole center - Y direction */
  double y_center_dipole;
  /*! dipole center - Z direction */
  double z_center_dipole;
  /*! object center - X direction */
  double x_center_planet;
  /*! object center - Y direction */
  double y_center_planet;
  /*! object center - Z direction */
  double z_center_planet;
  /*! planet radius */
  double Planet_radius;

  /*! planet reflection type: 0=specular, 1=diffuse (Lambert cosine law,
   *  default) */
  int planetReflectionType;
  /*! a particle reflected at the planet is placed at max(m R, 2R - r) from
   *  the centre, r being where its push ended: m (>= 1, default 1.05) */
  double PlanetReflectMinRadius;

  // ── Exosphere / planet species parameters ──
  /*! number of solar wind species */
  int numSolarWindSpecies;
  /*! number of planetary species (exosphere) */
  int numPlanetarySpecies;
  /*! flag to enable exosphere ionization injection (0=off, 1=on) */
  int enableExosphereInjection;
  /*! maximum radial distance from planet for exosphere injection */
  double maxInjectionRadius;
  /*! max exosphere particles per species per timestep (0 = unlimited) */
  int maxExosphereParticlesPerSpecies;
  /*! neutral surface density per planetary neutral species [n_sw] */
  std::unique_ptr<double[]> neutralSurfaceDensity;
  /*! exospheric scale height per neutral species [d_i] */
  std::unique_ptr<double[]> exosphericScaleHeight;
  /*! photoionization frequency per neutral species [wpi] */
  std::unique_ptr<double[]> photoionizationFrequency;
  /*! weight factor (planet-to-SW macro-particle weight ratio) per neutral
   * species */
  std::unique_ptr<double[]> macroParticleWeightRatio;
  // number of cells per direction of problem domain
  int nxc;
  int nyc;
  int nzc;
  /*! grid spacing - X direction */
  double dx;
  /*! grid spacing - Y direction */
  double dy;
  /*! grid spacing - Z direction */
  double dz;
  /*! number of MPI subdomains in each direction */
  int XLEN;
  int YLEN;
  int ZLEN;
  /*! periodicity in each direction */
  std::array<bool, 3> periodicAxis;
  /*! Particle periodicity in each direction */
  std::array<bool, 3> periodicP;

  /*! number of species */
  int ns;
  /*! number of test particle species */
  int nstestpart;
  /*! Per-species particle ID tracking mask. Includes test-particle species. */
  std::vector<unsigned char> TrackParticleID;
  /*! number of particles per cell */
  std::unique_ptr<int[]> npcel;
  /*! number of particles per cell - X direction */
  std::unique_ptr<int[]> npcelx;
  /*! number of particles per cell - Y direction */
  std::unique_ptr<int[]> npcely;
  /*! number of particles per cell - Z direction */
  std::unique_ptr<int[]> npcelz;
  // either make these of longid type or do not declare them.
  // int *np; /*! number of particles array for different species */
  // int *npMax; /*! maximum number of particles array for different species */
  /*! max number of particles */
  double NpMaxNpRatio;
  /*! charge to mass ratio array for different species */
  std::unique_ptr<double[]> qom;
  /*! charge to mass ratio array for different species */
  std::unique_ptr<double[]> rhoINIT;
  /*! density of injection */
  std::unique_ptr<double[]> rhoINJECT;
  /*! thermal velocity - Direction X */
  std::unique_ptr<double[]> uth;
  /*! thermal velocity - Direction Y */
  std::unique_ptr<double[]> vth;
  /*! thermal velocity - Direction Z */
  std::unique_ptr<double[]> wth;
  /*! Drift velocity - Direction X */
  std::unique_ptr<double[]> u0;
  /*! Drift velocity - Direction Y */
  std::unique_ptr<double[]> v0;
  /*! Drift velocity - Direction Z */
  std::unique_ptr<double[]> w0;

  /*! Pitch Angle for Test Particles */
  std::unique_ptr<double[]> pitch_angle;
  /*! Energy for Test Particles */
  std::unique_ptr<double[]> energy;

  /*! Original case name and its resolved simulation case. */
  string Case;
  iPic3D::CaseType caseType_ = iPic3D::CaseType::Default;
  /*! Field output backend */
  string fieldWriteMethod;
  /*! Simulation name */
  string SimName;
  /*! Poisson correction flag */
  string PoissonCorrection;
  int PoissonCorrectionCycle;
  /*! cells within Planet_radius + this many dx of the planet centre are left
   *  out of the div(E) correction's source; negative (default -1): none */
  double PoissonCorrectionPlanetCells;
  bool poissonCorrectionExcludeOpenLayers;
  string divBCorrection;
  int divBCorrectionCycle;
  /*! Sort particles every SortingCycle cycles (0=disabled) */
  int SortingCycle;
  /*! Split particles on a rank that lost particles of a species */
  bool ParticleSplitting;
  /*! Merge particles on a rank that gained particles of a species */
  bool ParticleMerging;
  /*! Split a species on a rank below this fraction of its reference count */
  double ParticleSplittingThreshold;
  /*! Merge a species on a rank above this fraction of its reference count */
  double ParticleMergingThreshold;
  /*! SaveDirName */
  string SaveDirName;
  /*! RestartDirName */
  string RestartDirName;
  /*! directory containing the rank-local files selected for restart input */
  string RestartReadDirName;
  /*! restart slot requested on the command line ("A", "B"; "" = latest) */
  string RestartSlotRequest;
  /*! restart slot actually read ("A" or "B"; "" for a fresh run) */
  string RestartReadSlot;
  /*! rank 0: why slots were passed over while selecting the restart */
  string RestartSelectionReport;
  /*! restart_status 0 --> no restart; 1 --> restart */
  int restart_status;
  /*! last cycle */
  int last_cycle;

  // The boundary codes of the faces, in Face order (BoundaryFaces.h): field
  // (BCfields), particle (BCparticles) and electrostatic potential (unused,
  // only copied into the HDF5 output settings)
  int bcEMface[kFaces];
  int bcPface[kFaces];
  int bcPHIface[kFaces];
  /*! Open-inflow faces with a sheath at the inner edge of their layer
   *  (OpenFaceSheath, bit f: face f), and the species that sets its scale */
  unsigned openFaceSheath = 0;
  int openFaceSheathSpecies = -1;
  /*! Open outflow faces with the zero-current control (OpenFaceZeroCurrent,
   *  bit f: face f), its relaxation time in cycles, and the cycles between
   *  the log reports of the sheath and of this control */
  unsigned zeroCurrentOutflowFaces = 0;
  double openFaceZeroCurrentCycles = 0.0;
  int openFaceReportCycle = 0;

  /*! Inflow rows in the Maxwell image (default true), on the field inflow
   *  faces (FaceKind::Inflow) */
  bool applyInflowBcsEImage;

  /*! ForceWallB (default false): with Case GEM, GEMnoPert, GEMDoubleHarris or
   *  ForceFree, reset B on the y-wall layers to the case's equilibrium
   *  profile every cycle.  Off: the conductor walls evolve B by their own
   *  boundary conditions only. */
  bool forceWallB;

  /*! Fields on the open outflow layers (OutflowLayerFields): true =
   *  "solved" (default), the solver's E and B kept, only the ghost node and
   *  ghost cell beyond the face copied from the face; false = "copy", E and B
   *  copied from the reference plane after every solve. */
  bool outflowLayerSolved;

  /*! Absorbing Boundary Condition EM Field: yes or no */
  int yes_sal;
  /*! Absorbing Boundary Condition EM Field: number of layers */
  int n_layers_sal;
  /*! Absorbing layer blends only the B components tangential to the face
   * (default 1; 0 blends all three) */
  int sal_tangential_B;

  /*! GEM Challenge parameters */
  /*! current sheet thickness */
  double delta;
  /* Amplitude of the field */
  double B0x;
  double B0y;
  double B0z;
  double B1x;
  double B1y;
  double B1z;

  /*! GEMHarris perturbation parameters */
  double pertGEM;        ///< GEM perturbation amplitude [fraction of B0x]
  double pertHump;       ///< hump perturbation amplitude [fraction of B0x]
  double deltaxHump;     ///< hump x-width [units of delta]
  double deltayHump;     ///< hump y-width [units of delta]
  double kxHump;         ///< hump x-wavenumber (<0 = 2*PI/Lx)
  double kyHump;         ///< hump y-wavenumber (<0 = PI/Ly)
  int currentFromAmpere; ///< 1 = J from curl(B) with u0 weights, 0 = J from u0
                         ///< drift
  int spatiallyVaryingThermal; ///< 1 = sheet temperature from the Harris
                               ///< p(A) of the perturbed flux, 0 = uth

  /*! boolean value for verbose results */
  // bool verbose;
  /*! RESTART */
  bool RESTART1;

  /*! Vinj: read, unused */
  double Vinj;

  /*! CG solver stopping criterium tolerance */
  double CGtol;
  /*! GMRES solver stopping criterium tolerance */
  double GMREStol;
  /*! tolerance of the div(E) and div(B) cleaning solves (FGMRES) */
  double DivCleaningTol;
  /*! mover predictor correcto iteration */
  int NiterMover;

  /*! Maxwell solver: "GMRES" (default), "FGMRESBlockJacobi" or "Chebyshev" */
  string SolverType;
  /*! Chebyshev solver: max iterations (polynomial degree) */
  int ChebyshevMaxIter;
  /*! Chebyshev solver: min eigenvalue estimate (0 = use default 1.0) */
  double ChebyshevEigMin;
  /*! Chebyshev solver: max eigenvalue estimate (0 = power iteration) */
  double ChebyshevEigMax;

  /*! Block-Jacobi preconditioner: number of Richardson sweeps (default 1) */
  int BlockJacobiSweeps;
  /*! Block-Jacobi preconditioner: damping factor omega (default 1.0) */
  double BlockJacobiOmega;

  /*! Chebyshev preconditioner of the cleanings: operator applications
   *  (default 20) */
  int PoissonChebMaxIter;
  /*! Poisson Chebyshev preconditioner: rescale factor for min eigenvalue
   * (default 1.0) */
  double PoissonChebRescaleEigMin;
  /*! Poisson Chebyshev preconditioner: rescale factor for max eigenvalue
   * (default 1.0) */
  double PoissonChebRescaleEigMax;
  /*! Poisson Chebyshev preconditioner: eigMin is at least eigMax / this ratio
   * (default 300; <= 0 keeps the exact minimum) */
  double PoissonChebEigRatio;

  /*! Output for field */
  int FieldOutputCycle;
  string FieldOutputTag;
  string MomentsOutputTag;
  OutputTagConfig outputConfig_;
  /*! Output for particles */
  int ParticlesOutputCycle;
  string ParticlesOutputTag;
  ParticleOutputArrays ParticlesOutputArrays;
  string ParticlesWriteMethod;
  std::vector<int> ParticlesOutputSpecies;
  /*! ParticlesOutputMaxPerCell, per species */
  std::vector<int> ParticlesOutputMaxPerCell;
  /*! ParticlesOutputTrackedFraction, per species */
  std::vector<double> ParticlesOutputTrackedFraction;
  std::vector<int> AllSpecies;
  /*! Output for test particles */
  int TestParticlesOutputCycle;
  /*! TestParticlesOutputCycle: read, unused */
  int testPartFlushCycle;
  /*! restart cycle */
  int RestartOutputCycle;
  /*! Checkpoint backend */
  string RestartWriteMethod;
  /*! Deferred writing of the outputs (AsyncOutput) */
  bool asyncOutput = true;
  /*! Output for diagnostics */
  int DiagnosticsOutputCycle;
  /*! planet boundary diagnostics cycle (0 disables) */
  int PlanetDiagnosticsCycle;
  /*! Call Finalize() at end of program execution (true by default) */
  bool CallFinalize;
};
typedef Collective CollectiveIO;

#endif // COLLECTIVE_H
