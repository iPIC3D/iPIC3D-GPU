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
  iPic3D.h  -  c_Solver, the top-level solver
  -------------------
 ************************************************************************** */

#ifndef IPIC3D_H
#define IPIC3D_H

#ifndef NO_MPI
#include "mpi.h"
#endif
#include "assert.h"
#include "ipicfwd.h"
#include <string>
using std::string;

#include "ExosphereIonization.h"
#include "HeatFluxComponents.h"
#include "OutputTagConfig.h" // ParticleOutputArrays
#include "ParticleCommInjection.h"
#include "ParticleSoAHost.h"
#include "RestartParticleCellMetadata.h"
#include "cellSortBuffers.cuh"
#include "cudaTypeDef.cuh"
#include "gridCUDA.cuh"
#include "injectionKernel.cuh"
#include "moverKernel.cuh"
#include "particleArrayCUDA.cuh"
#include "particleControlKernel.cuh"
#include "particleExchange.cuh"
#include "particleOutputSelect.cuh"
#include "planetKernel.cuh"
#include "threadPool.hpp"
#if defined(IPIC3D_GPU_CYCLE_DIAGNOSTICS)
#include "GPUCycleDiagnostics.cuh"
#endif

#include <array>
#include <fstream>
#include <future>
#include <memory>
#include <vector>

class IOManager;     // modular I/O manager (see IOManager.h)
class Probes;        // samples at points of the domain (see Probes.h)
struct ParticleSums; // energy-diagnostics sums (particleSums.cuh)

namespace iPic3D {
class c_Solver;

/**
 * @brief Simulation case identifiers resolved once during solver
 * initialization.
 */
enum class CaseType {
  GEMnoPert,
  ForceFree,
  GEM,
  GEMDoubleHarris,
  BATSRUS,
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

namespace dataAnalysis {
class dataAnalysisPipelineImpl;
}

namespace iPic3D {

/**
 * @brief Top-level iPIC3D solver orchestrator.
 *
 * The solver owns MPI/topology state, fields, particle containers, CUDA
 * runtime objects, and output backends. Runtime control flows through the
 * methods declared here and implemented in `iPIC3Dlib.cu`.
 */
class c_Solver {

  friend dataAnalysis::dataAnalysisPipelineImpl;

public:
  ~c_Solver();
  /** An empty solver; Init() creates its state. Defined with the destructor
   *  in the library, which links the CUDA runtime that the page-locked
   *  members need. */
  c_Solver();

  // ======= Initialization and lifecycle =======
  /**
   * @brief Initialize the full solver state from input arguments.
   *
   * @param argc Command-line argument count.
   * @param argv Command-line argument vector.
   * @return Zero on success; non-zero on failure.
   */
  int Init(int argc, char** argv);
  /**
   * @brief Allocate and initialize all CUDA-side solver resources.
   *
   * @return Zero on success; non-zero on failure.
   */
  int initCUDA();
  /**
   * @brief Release all CUDA-side solver resources.
   *
   * @return Zero on success; non-zero on failure.
   */
  int deInitCUDA();

  // ======= Particle and field advance =======
  void CalculateMoments();
  /**
   * @brief Advance the electric field solve for one cycle.
   *
   * @param cycle Current simulation cycle.
   */
  void CalculateField(int cycle);
  /**
   * @brief Launch the GPU mover pipeline for one species.
   *
   * @param species Species index.
   * @param cycle Current simulation cycle.
   * @param doMomentsInLauncher True when moments are deposited in the same
   * async path.
   * @param waitForHeatFlux Wait until the heat-flux kernel has read this
   * species' particles.
   * @return Number of particles removed from the stayed prefix (MPI exiting
   * + deleted + planet).
   */
  int cudaLauncherAsync(int species, int cycle, bool doMomentsInLauncher,
                        bool waitForHeatFlux);
  /**
   * @brief Launch mover and moment work for all species asynchronously.
   *
   * @param cycle Current simulation cycle.
   * @return Always false.
   */
  bool ParticlesMoverMomentAsync(int cycle);
  /**
   * @brief Wait for mover completion, exchange particles, and handle
   * injections.
   *
   * @param cycle Current simulation cycle.
   * @return Always false.
   */
  bool MoverAwaitAndPclExchange(int cycle);
  void processPlanetParticles();
  void injectExosphereParticles();
  /** Sort by cell, on the GPU, the species with a nonzero entry in mask
   *  (synchronous). */
  void sortSpecies(const std::vector<int>& mask);
  /**
   * @brief Advance the magnetic field for one cycle.
   *
   * @param cycle Current simulation cycle.
   */
  void CalculateB(int cycle);
  /**
   * @brief Finish moment communication and form the derived hat quantities.
   * @param cycle Current simulation cycle, or -1 for pre-loop initialization.
   */
  void MomentsAwait(int cycle = -1);

  // ======= Output and diagnostics =======
  /**
   * @brief Write per-species particle counts for one cycle.
   *
   * @param cycle Current simulation cycle.
   */
  void writeParticleNum(int cycle);
  /**
   * @brief Write conserved-quantity diagnostics for one cycle.
   *
   * @param cycle Current simulation cycle.
   */
  void WriteConserved(int cycle);
  /**
   * @brief Write planet boundary-condition diagnostics for one cycle.
   *
   * @param cycle Current simulation cycle, or the resume label of the run
   * (last cycle + 1) at the end of the run.
   * @param endOfRun Write the hits not yet reported whatever the cadence
   * (called from Finalize()).
   */
  void WritePlanetDiagnostics(int cycle, bool endOfRun = false);
  /**
   * @brief Write the velocity-distribution diagnostic for one cycle.
   *
   * @param cycle Current simulation cycle.
   */
  void WriteVelocityDistribution(int cycle);
  /**
   * @brief Schedule heat-flux tensor computation for an output cycle.
   *
   * No-ops unless the current output configuration requests heat flux for
   * this cycle. The mover waits only until the heat-flux kernel has finished
   * reading particle data; host copy and MPI halo summation remain overlapped.
   *
   * @param cycle Current simulation cycle.
   */
  void ScheduleHeatFlux(int cycle);
  /**
   * @brief Schedule the GPU-to-host copies of the next cycle's outputs, and
   * the particle sums of its energy diagnostics.
   *
   * @param cycle Current simulation cycle (not read with finalCheckpoint).
   * @param finalCheckpoint Only the copy of the final checkpoint (Finalize).
   */
  void outputCopyAsync(int cycle, bool finalCheckpoint = false);
  /**
   * @brief Write configured outputs for one cycle.
   *
   * @param cycle Current simulation cycle.
   */
  void WriteOutput(int cycle);

  // ======= Probes (Probes.h) =======
  // Three steps of a cycle, of the stationary probes and of the moving ones;
  // they do nothing at a cycle without a sample.
  /** @brief Queue the sample of a cycle on the GPU: after CalculateField
   * (E^n as corrected, with B^n and the moments at n) and before the movers.
   * The moving probes are first put where they are; at a sample where one
   * comes to other ranks, the ranks check their new messages together. */
  void SampleProbes(int cycle);
  /** @brief Wait for the GPU part of the sample: before
   * MoverAwaitAndPclExchange, which overwrites the moments. The values go to
   * the files, or the sums to the ranks that own the probes. */
  void SyncProbes(int cycle);
  /** @brief Only with moving probes, or where boxes of stationary ones lie
   * on several ranks: receive the sums of the other ranks. After the particle
   * exchange, whose global reductions follow the SyncProbes of every rank, so
   * that no rank waits here for another to start its sends. */
  void CollectProbes(int cycle);

  void Finalize();

  int FirstCycle() { return (first_cycle); }
  int get_myrank() { return (myrank); }
  int LastCycle();

private:
  void pad_particle_capacities();
  void sortParticles(); // host cell sort (not used)
  /**
   * @brief Pack the current fields into the mover's device buffer.
   *
   * @param synchronize Wait for the packing kernel before returning.
   */
  void refreshFieldForPclsDeviceBuffer(bool synchronize);
  /**
   * @brief Sort a species by cell on its stream, creating its sorter on first
   * use. No kernel of the species may be in flight (the sorter may
   * reallocate), and readers on other streams must be done.
   */
  void sortSpeciesByCell(int species);
  // Particle count control (inputs ParticleSplitting, ParticleMerging)
  /** @brief Reference counts and split geometry of the species. */
  void initParticleControl();
  /** @brief Split particles of a species below the band (before its mover). */
  void splitParticles(int species, int cycle);
  /** @brief Choose the species to merge before the next mover. */
  void scheduleMerging();
  /** @brief Sort a species by cell and merge particles in its full cells. */
  void mergeParticles(int species, bool waitForHeatFlux);
  /** @brief Copy one species' rho/J bulk moments device→device from the
   * field solver's arrays. */
  void copyHeatFluxBulkD2D(int species, cudaStream_t stream);
  /** @brief Copy one species' heat-flux tensor from device to host storage. */
  void copyHeatFluxD2H(int species, cudaStream_t stream);
  /** @brief Complete heat-flux D2H, halo communication, and make data writable.
   */
  void finishHeatFluxForOutput(int cycle);
  /** @brief Return true when this cycle requests the optional heat-flux
   * calculation. */
  bool needsHeatFluxCalculation(int cycle) const;
  /** @brief Ensure restart particle cell metadata buffers match the local grid.
   */
  void ensureRestartParticleCellMetadataBuffers();
  /** @brief Copy guarded sorter cell metadata for one species to host staging.
   */
  void copyRestartParticleCellMetadataFromDevice(int species,
                                                 cudaStream_t stream);
  /** @brief Convert guarded sorter cell metadata to active-cell restart
   * metadata. */
  void prepareActiveRestartParticleCellMetadata();
  /** @brief Wait on the host for the copies and sums of the last
   * outputCopyAsync (eventOutputCopy). */
  void awaitOutputCopy();
  /** Creates the two sets of probes that are on (StationaryProbeOutputCycle,
   *  MovingProbeOutputCycle), after initCUDA. */
  void initProbes();
  /** Selects the GPU of this rank (cudaDeviceOnNode), before the first
   *  page-locked host allocation; nonzero when a rank of the run cannot be
   *  mapped to a device. */
  int selectDevice();
  /** The steps of outputCopyAsync, on outputStream, ready with
   *  eventOutputCopy: the particle sums of every species into
   *  particleSumsHostPtr; the copies of the arrays (per species) of every
   *  particle to the host particle arrays; and those of the particles that
   *  ParticlesOutputTrackedFraction or ParticlesOutputMaxPerCell selects (the
   *  cap from the species sorted by cell) to the IOManager's samples: their
   *  count per species on its stream (countSampledParticlesAsync), which
   *  copySampledParticlesAsync waits for on the host. */
  void sumParticlesAsync();
  void copyParticlesToHostAsync(const std::vector<ParticleOutputArrays>& host);
  void countSampledParticlesAsync(int species);
  void
  copySampledParticlesAsync(const std::vector<ParticleOutputArrays>& sampled);

private:
  // static MPIdata * mpi;
  Collective* col;   // the input parameters
  VCtopology3D* vct; // mpi topology
  Grid3DCU* grid;    // 3d cartesion grid, local grid
  EMfields3D* EMf;   //
  ParticleCommInjection**
      particlesCommInj; // MPI exchange + injection engine (per species)
  ParticleSoAHost**
      particlesHost; // lightweight SoA host mirror (no communicator)
  ParticleSoAHost** testpart;
  ExosphereIonization*
      exosphereIonization; // exosphere photoionization source (CPU sampling)
  int numSolarWindSpecies; // cached: col->getNumSolarWindSpecies()
  int numPlanetarySpecies; // cached: ns - numSolarWindSpecies
  std::vector<std::future<void>>
      exosphereTaskFutures; // persistent future buffer (avoids
                            // per-call allocation)
  double* Ke; // kinetic energy of each species (relativistic in the Dipole
              // cases, particleSums.cuh)
  double* BulkEnergy; // bulk kinetic energy of each species, consider the bulk
                      // motion
  double* momentum;   // |momentum vector| of each species
  double* Qtot;       // total charge per species (sum of particle weights)
  double* Qremoved;   // array of double, with species length, removed charges
                      // from the depopulation area
  std::ofstream pclNumCSV;

  IOManager* ioManager; // modular I/O manager (owns backends)
  // the stationary probes and the moving ones; null without them
  std::array<std::unique_ptr<Probes>, 2> probes_;

  RestartParticleCellMetadata restartParticleCellMetadata_;
  // per species, page-locked: copied from the device
  std::vector<PinnedVector<int>> restartGuardedCellOffsets_;
  std::vector<PinnedVector<int>> restartGuardedCellCounts_;

  int cudaDeviceOnNode; // the device this rank should use
  cudaStream_t* streams;
  cudaStream_t planetStream; // dedicated stream for planet BC processing
  cudaStream_t outputStream; // dedicated stream for the output D->H copies
                             // and the particle sums

  std::future<int>* exitingResults;
  int* stayedParticle; // stayed particles for each species

  // ======= Host-side metadata objects mirrored to the device =======
  particleArrayCUDA**
      pclsArrayHostPtr; // array of pointers to host-resident metadata objects
  departureArrayType** departureArrayHostPtr; // for every species
  hashedSum** hashedSumArrayHostPtr;          // [ns][HASHED_SUM_NUM]
  exitingArray** exitingArrayHostPtr;         // species
  arrayCUDA<SpeciesParticle>**
      incomingStagingHostPtr;              // per-species AoS staging for H→D
                                           // incoming particles
  fillerBuffer** fillerBufferArrayHostPtr; // species
  MoverCounters* moverCountersHostPtr;     // [ns] pinned: zero at init,
                                           // then the OpenBC counts read back

  // ======= Kernel parameters, which the kernels take by value =======
  grid3DCUDA gridCUDA{};                           // all species
  std::vector<moverParameter> moverParams;         // [ns]
  std::vector<injectionParameter> injectionParams; // [ns] (GPU injection)

  CellSorter* cellSorters; // per-species GPU cell sorter (counting sort)

  int sortingCycle_;   // cached from col->getSortingCycle() (0=disabled)
  bool sortThisCycle_; // true when this cycle uses the sorted pipeline

  CaseType caseType_; // resolved once in Init() from col->getCase()
  bool doPlanet_;     // true when caseType_ is Dipole or Dipole2D

  // ======= Device-side metadata objects =======
  particleArrayCUDA** pclsArrayCUDAPtr; // array of pointers to device-resident
                                        // particle metadata
  departureArrayType** departureArrayCUDAPtr; // for every species
  hashedSum** hashedSumArrayCUDAPtr;          // [ns][HASHED_SUM_NUM]
  exitingArray** exitingArrayCUDAPtr;         // species
  arrayCUDA<SpeciesParticle>**
      incomingStagingCUDAPtr; // per-species device copy of staging metadata
  fillerBuffer** fillerBufferArrayCUDAPtr; // species
  MoverCounters* moverCountersCUDAPtr;     // [ns], written by the movers

  // ======= Shared device buffers =======
  // [10][nxn][nyn][nzn] packed moment storage per species.
  cudaTypeArray1<cudaMomentType>* momentsCUDAPtr; // for every species
  // [10][nxn][nyn][nzn] packed heat-flux storage per species.
  cudaTypeArray1<cudaMomentType>* heatFluxCUDAPtr; // for every species
  // [rho,Jx,Jy,Jz][nxn][nyn][nzn] communicated lower moments per species.
  cudaTypeArray1<cudaMomentType>* heatFluxBulkCUDAPtr; // for every species
  // Packed field-interpolation buffer for the mover kernels, filled on the
  // device by gpuPackFieldForPclsToCenter.
  cudaTypeArray1<cudaFieldType> fieldForPclCUDAPtr; // for all species

#if defined(IPIC3D_GPU_CYCLE_DIAGNOSTICS)
  // Lazily allocated, persistent bounded buffers for opt-in cycle tracing.
  GPUCycleDiagnostics gpuCycleDiagnostics_;
#endif

  ThreadPool* threadPoolPtr;

  cudaEvent_t event0, eventOutputCopy;
  // The particle sums of the energy diagnostics, per species, on the GPU and
  // in pinned host memory: computed on outputStream by outputCopyAsync before
  // a diagnostics cycle, ready with eventOutputCopy (sumParticlesAsync).
  ParticleSums* particleSumsCUDAPtr = nullptr; // [ns]
  ParticleSums* particleSumsHostPtr = nullptr; // [ns]
  // The numbers of particles that ParticlesOutputTrackedFraction or
  // ParticlesOutputMaxPerCell selects, per species, on the GPU and in pinned
  // host memory (countSampledParticlesAsync, read by
  // copySampledParticlesAsync)
  int* particleSampleCountCUDAPtr = nullptr; // [ns]
  int* particleSampleCountHostPtr = nullptr; // [ns]
  // ParticlesOutputTrackedFraction (no sort): the block counts
  // of each species, from its count to its selection; the indices and one
  // array of the particles written, for every species (they run in turn on
  // outputStream). They grow at need.
  std::vector<GrowingDeviceArray<int>> particleFractionBlockSums; // [ns]
  GrowingDeviceArray<std::uint32_t> particleFractionIdx;
  GrowingDeviceArray<double> particleFractionStage;
  cudaEvent_t solverDoneEvent; ///< recorded on solverStream_ after field solve
  cudaEvent_t momentsPipelineDoneEvt; ///< recorded on solverStream_ at end of
                                      ///< the MomentsAwait() pipeline (after
                                      ///< gpuCalculateHatFunctions); guards
                                      ///< heatFluxStream D2D reads of
                                      ///< d_rhons/d_Jxs/d_Jys/d_Jzs. Heat
                                      ///< flux only.
  // Per-species end-of-cycle event, recorded on streams[i] right after the
  // moment scatter (gpuScatterMomentsD2D) at the end of
  // MoverAwaitAndPclExchange. Captures both: (a) all in-place SoA writes for
  // cycle i are complete, and (b) the species' moments are in the field
  // solver's arrays. Used by:
  //   - MomentsAwait()        (host-side cudaEventSynchronize)
  //   - outputCopyAsync()     (cudaStreamWaitEvent on outputStream)
  //   - ScheduleHeatFlux() and the data analysis (startAnalysis):
  //     cudaStreamWaitEvent on their streams (outputCopyAsync records it
  //     again after the sort of a checkpoint or of a capped particle output
  //     and after the count of the particles a species writes)
  cudaEvent_t* cycleEndEvent; // [ns]
  // Per-species events of cudaLauncherAsync, created once in initCUDA.
  cudaEvent_t* moverHashedReadyEvt; // [ns] : recorded on streams[i]   after
                                    // mover writes hashedSums
  cudaEvent_t* auxHashedReadyEvt;   // [ns] : recorded on streams[i+ns] after
                                    // exitingKernel completes
  // Per-species event recorded on streams[i] right AFTER momentKernelStayed
  // (unsorted pipeline only). Used by the OpenBC append-count handling on
  // streams[i+ns] to ensure the device-side counter reset and H->D rewrite of
  // particleArrayCUDA metadata happen-after the kernel that reads them.
  // Without this edge, momentKernelStayed can observe a reset accepted count
  // or a torn nop_ value, dropping or double-counting OpenBC-appended particles
  // in the moment deposition.
  cudaEvent_t* stayedMomentsDoneEvt; // [ns]
  cudaEvent_t*
      heatFluxReadDoneEvt; // [ns] : heat kernel has finished reading particles
  cudaEvent_t*
      heatFluxHostDoneEvt;     // [ns] : heat D2H copy into EMfields is complete
  cudaStream_t heatFluxStream; // dedicated stream for heat-flux calculation
  bool heatFluxCalculationEnabled_;
  bool heatFluxOutputEnabled_;
  int heatFluxScheduledCycle_;

  // bool verbose;
  string SaveDirName;
  string RestartDirName;
  string cq;
  string ds;
  string num_proc_str;
  int restart_cycle;
  int restart_status;
  int first_cycle;
  int ns;
  int nstestpart;
  int nprocs;
  int myrank;
  int nDistributionBins;
  double Eenergy;
  double Benergy;
  double TOTenergy;
  double TOTmomentum; // |total momentum vector|

  // ======= Particle count control (splitting and merging) =======
  // Per species: the reference count of this rank (particles per cell times
  // the cells outside the planet); 0 for a species that is not controlled.
  std::vector<uint32_t> pclControlReference_;
  std::vector<SplitGeometry> splitGeometry_; // per species
  std::vector<int> cyclesSinceMerge_;        // per species
  // The species merged at the start of the next mover, or -1. Chosen in
  // MomentsAwait, it stays set through that mover, whose launchers read it.
  int mergeSpecies_ = -1;

  // ======= Planet quasi-neutral boundary-condition state =======
  planetArray** planetArrayHostPtr; // per species, host-pinned metadata
  planetArray** planetArrayCUDAPtr; // per species, device metadata
  int* planetPclCount; // per species, planet particle count this cycle

  // Cross-species planet processing buffers (device)
  cudaParticleType* planetEnergyBuf;     // merged electron energies
  uint32_t* planetGlobalIdxBuf;          // encodes species + local index
  cudaParticleType* planetWarpChargeBuf; // |q| sums per warp of the sorted
                                         // electrons and electron species
  PlanetBCState* planetBCStateDevice;    // carried charge + scalar diagnostics
  cudaEvent_t planetDoneEvent; // recorded on planetStream when its work is not
                               // followed by a host sync
  int* planetCutoffDevice;     // single-element device buffer for cutoff index
                               // output
  planetArray** planetArrayCUDAPtrDevice; // device array of the electron
                                          // species' device pointers, set once
  int* planetElecOffsetsDevice; // device array of per-electron-species offsets
  int planetBufCapacity;        // current allocation size of merged buffers
  int planetElecSpeciesCount;   // number of electron species
  int* planetElecSpeciesMap; // maps electron index [0..nElec-1] → species index

  // Persistent host buffers for processPlanetParticles (avoid per-call
  // allocation)
  int* planetElecOffsets;   // [planetElecSpeciesCount] species offsets into
                            // merged buffers
  int* planetSurvivorCount; // [planetElecSpeciesCount] survivor counts per
                            // electron species (host)
  int* planetSurvivorCountDevice; // [planetElecSpeciesCount] per-species atomic
                                  // counters (device)
  SpeciesParticle*
      planetReflectedBuf; // device buffer for compact reflected particles
  int planetReflectedBufCapacity; // capacity (in particles) of
                                  // planetReflectedBuf
  uint32_t planetRngCycleCounter; // incremented each cycle for diffuse-scatter
                                  // RNG seed

  // Planet BC diagnostics, accumulated between writes (WritePlanetDiagnostics)
  int planetDiagCycle; // write cadence in cycles, 0 disables accumulation
  cudaParticleType* planetDiagChargeDevice; // [ns + planetElecSpeciesCount]:
                                            // cumulative hit |Q| per species,
                                            // then absorbed |Q| per electron
                                            // species
  cudaParticleType* planetDiagChargeHost;   // pinned mirror of the above
  PlanetBCState* planetBCStateHost; // pinned mirror of planetBCStateDevice
  std::vector<double> planetDiagChargePrev; // previous snapshot of the
                                            // cumulative device charges
  PlanetBCState planetBCStatePrev; // previous snapshot of the device state
  std::vector<double> planetDiagHitCount;      // [ns] particles that hit
  std::vector<double> planetDiagAbsorbedCount; // [ns] particles absorbed
  double planetDiagRankCycles;     // cycles with planet hits on this rank
  int planetDiagCyclesAccumulated; // cycles since the last write
  string planetDiagFile;
};

} // namespace iPic3D

#endif // IPIC3D_H
