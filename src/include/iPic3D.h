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

#include "BenchmarkMode.h"
#include "ExosphereIonization.h"
#include "OutflowCurrent.h"
#include "OutputTagConfig.h" // ParticleOutputArrays
#include "ParticleCommInjection.h"
#include "ParticleGridLayout.cuh"
#include "ParticleSoAHost.h"
#include "RestartParticleCellMetadata.h"
#include "arrayCUDA.cuh"
#include "cellSortBuffers.cuh"
#include "cudaTypeDef.cuh"
#include "gridCUDA.cuh"
#include "injectionKernel.cuh"
#include "moverSheath.cuh"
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
struct FieldOutputArrays;

namespace dataAnalysis {
class dataAnalysisPipelineImpl;
}

namespace iPic3D {

/** Validate the input and restart arguments on an initialized MPI communicator.
 */
void checkInput(int argc, char** argv);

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
  void processPlanetParticles(int cycle);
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

  // ======= Sheath of the open-inflow faces (OpenFaceSheath) =======
  /** The patches of the faces of this rank that have a sheath, their device
   *  arrays and the mover's view of them; on a restart the state of the
   *  checkpoint (RestartReader::readOpenFaceSheath, with a warning when it
   *  does not restore every patch of a rank).  Every rank calls it, after the
   *  mover parameters exist. */
  void initOpenFaceSheath();
#if IPIC3D_COMPILE_DISK_OUTPUT
  /** The net charge each face gained through its sheath, and the mean,
   *  least and largest step in thermal energies, over all ranks to the log
   *  of rank 0 (every rank calls it). */
  void reportOpenFaceSheath(int cycle);
  /** The sheath of this rank for its checkpoint file, after the update of
   *  the last cycle: empty without patches. */
  SheathCheckpoint sheathCheckpoint();
#endif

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
  /** Report a due planet interval. Closing the interval at a checkpoint or
   *  run end also returns the surface charge at the start of cycle. */
  double WritePlanetDiagnostics(int cycle, bool closeInterval = false);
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
  bool outputCopyAsync(int cycle, bool finalCheckpoint = false);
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

  const std::string& getSaveDirName() const { return SaveDirName; }
  int FirstCycle() { return (first_cycle); }
  int get_myrank() { return (myrank); }
  int LastCycle();

private:
  // Plans exist only during Init. Physical species precede test species.
  std::vector<loading::Initial> prepareParticleLoads();
  void initCUDA(const std::vector<loading::Initial>& loads);
  void loadDeviceParticles(const std::vector<loading::Initial>& loads);

  // All ranks participate in restart and reporting. Only face owners update
  // the ledger and the per-species factors consumed by the next mover.
  void initOutflowCurrent();
  void updateOutflowCurrent(const OpenBCAppendCounters* flux);
#if IPIC3D_COMPILE_DISK_OUTPUT
  void reportOutflowCurrent(int cycle) const;
#endif

  void copyOutputFields(const FieldOutputArrays& fields);
  void pad_particle_capacities();
  void reserveParticleCapacity(int species, uint32_t needed);
  void sortParticles(); // host cell sort (not used)
  /**
   * @brief Pack the current fields into the mover's device buffer.
   *
   * @param synchronize Wait for the packing kernel before returning.
   */
  void refreshFieldForPclsDeviceBuffer(bool synchronize);
  void initCellSorter(int species);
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
  void clearMoments(int species);
  /** @brief Copy one species' heat-flux tensor from device to host storage. */
  void copyHeatFluxD2H(int species, cudaStream_t stream);
  /** @brief Complete heat-flux D2H, halo communication, and make data writable.
   */
  void finishHeatFluxForOutput(int cycle);
  /** @brief Return true when this cycle requests the optional heat-flux
   * calculation. */
  bool needsHeatFluxCalculation(int cycle) const;
#if IPIC3D_COMPILE_DISK_OUTPUT
  /** @brief Ensure restart particle cell metadata buffers match the local grid.
   */
  void ensureRestartParticleCellMetadataBuffers();
  /** @brief Copy guarded sorter cell metadata for one species to host staging.
   */
  void copyRestartParticleCellMetadataFromDevice(int species,
                                                 cudaStream_t stream);
  /** @brief Convert guarded sorter cell metadata to active-cell restart
   * metadata. */
  void submitCheckpoint(int cycle, double planetCharge);
#endif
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

#if IPIC3D_COMPILE_DISK_OUTPUT
  RestartParticleCellMetadata restartParticleCellMetadata_;
  // per species, page-locked: copied from the device
  std::vector<PinnedVector<int>> restartGuardedCellOffsets_;
  std::vector<PinnedVector<int>> restartGuardedCellCounts_;
#endif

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
  PinnedVector<std::array<
      hashedSum, departureArrayElementType::PLANET_HASHEDSUM_INDEX + 1>>
      departureCountsHost_;
  std::vector<DeviceArray<hashedSum>> departureCounts_;
  // Per-species exchange storage. Kernels receive the current device pointers.
  std::vector<DeviceArray<departureArrayElementType>> departures_;
  // Outbound packing completes before incoming records use the same allocation.
  std::vector<DeviceArray<SpeciesParticle>> exchangeRecords_;
  std::vector<DeviceArray<int>> fillers_;
  PinnedVector<OpenBCAppendCounters> openBCCountsHost_;
  OutflowCurrent outflowCurrent_;

  // ======= Kernel parameters, which the kernels take by value =======
  MoverBoundaries moverBoundaries_;
  grid3DCUDA gridCUDA{};                           // all species
  std::vector<moverParameter> moverParams;         // [ns]
  std::vector<injectionParameter> injectionParams; // [ns] (GPU injection)

  CellSorter* cellSorters; // per-species GPU cell sorter (counting sort)

  int sortingCycle_;   // cached from col->getSortingCycle() (0=disabled)
  bool sortThisCycle_; // true when this cycle uses the sorted pipeline

  // ======= Device-side metadata objects =======
  ParticleSoADevice** pclsArrayCUDAPtr; // array of pointers to device-resident
                                        // particle metadata
  DeviceArray<MoverCounters> moverCounters_; // one per species

  // ======= Shared device buffers =======
  // [10][nxn][nyn][nzn] packed moment storage per species.
  Moments::Layout momentLayout_{};
  int packedRecords_ = 0;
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
  std::vector<DeviceArray<int>> particleFractionBlockSums; // [ns]
  DeviceArray<std::uint32_t> particleFractionIdx;
  DeviceArray<double> particleFractionStage;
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
  // On open-boundary cycles, reset the accepted count on the auxiliary
  // stream only after the unsorted moment deposit has read it.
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
  std::vector<DeviceArray<SpeciesParticle>> planetParticles_;
  std::vector<int>
      planetPclCount; // per species, planet particle count this cycle

  // One set of species of one charge sign (planetSets_[0] the electrons, [1]
  // the ions), whose particles that hit the planet are ranked by energy and
  // cut together (chargeCutoffKernel), with its buffers
  struct PlanetSetBuffers {
    // set index -> species index
    std::vector<int> species;

    // Current particle pointers and merged offsets, refreshed together at
    // ranking.
    PinnedVector<PlanetSpeciesHits> ranges;
    DeviceArray<PlanetSpeciesHits> precedingRanges;
    PinnedVector<int> survivors;
    DeviceArray<int> survivorsDevice;
    // the set's section of planetDiagChargeDevice, or nullptr without the
    // diagnostics: interval hit |Q| per species, then absorbed |Q|
    cudaParticleType* diagCharge = nullptr;

    // Scratch sized on demand. Only the sort buffers need power-of-two padding.
    DeviceArray<cudaParticleType> energy;
    DeviceArray<uint32_t> globalIdx;
    DeviceArray<PlanetCharge> blockCharge;
    DeviceArray<SpeciesParticle> reflected;
  };
  PlanetSetBuffers planetSets_[2];
  DeviceArray<PlanetBCState> planetBCStateDevice;
  PinnedVector<PlanetBCState> planetBCStateHost;
  DeviceArray<int> planetCutoffDevice; // electrons, then ions
  /** Build the merged offsets, rank this cycle's hits by energy and sum
   *  each block's charge on planetStream. */
  PlanetHits rankPlanetSet(PlanetSetBuffers& set);
  // Planet BC diagnostics, accumulated between writes (WritePlanetDiagnostics)
  int planetDiagCycle; // write cadence in cycles, 0 disables accumulation
  // One transfer for both charge signs, in the order of planetSets_.
  DeviceArray<cudaParticleType> planetDiagChargeDevice;
  PinnedVector<cudaParticleType> planetDiagChargeHost;
  std::vector<double> planetDiagHitCount;      // [ns] particles that hit
  std::vector<double> planetDiagAbsorbedCount; // [ns] particles absorbed
  double planetDiagRankCycles;     // cycles with planet hits on this rank
  int planetDiagCyclesAccumulated; // cycles since the last write
  string planetDiagFile;

  // ======= Sheath of the open-inflow faces (OpenFaceSheath) =======
  // One potential step per patch of the faces of this rank, on the device,
  // saved in the rank's checkpoint file
  MoverSheath sheath_;
#if IPIC3D_COMPILE_DISK_OUTPUT
  /** Copy the requested planes into sheathHost_ and return the number of values
   * copied. */
  std::size_t sheathStateD2H(SheathFieldRange fields, cudaStream_t stream);
#endif
  PinnedVector<double> sheathHost_;   // host copy of the state
  int sheathCycles_ = 0;              // cycles in the mean charge exchanged
  double sheathPotentialScale_ = 0.0; // potential scale of the steps
  // thermal energy per charge of the reference species, the unit of the
  // reported steps, and the charge of one of its macro-particles
  double sheathThermalPotential_ = 0.0;
  double sheathChargeFloor_ = 0.0;
};

} // namespace iPic3D

#endif // IPIC3D_H
