/**
 * @file IOManager.h
 * @brief Modular I/O manager for iPIC3D.
 *
 * Decouples field, particle, and restart I/O so each concern can select its
 * backend independently.
 */

#ifndef IO_MANAGER_H
#define IO_MANAGER_H

#include "OpenFaceSheath.h"
#include "OutputTagConfig.h"
#include "ParticleSample.h"
#include "RestartSlotManager.h"
#include "ipicfwd.h"
#include <memory>
#include <vector>

class AsyncOutput;
struct RestartParticleCellMetadata;

#ifndef NO_MPI
#include "mpi.h"
#endif

// Forward declarations; keep backend headers out of this translation unit.
#ifndef NO_HDF5
class OutputWrapperFPP;
#endif

#ifdef USE_ADIOS2
namespace ADIOS2IO {
class ADIOS2Manager;
}
#endif

class IOManager {
public:
  // ======= Backend enums =======
  enum class FieldBackend { NONE, SHDF5, PVTK, NBCVTK, PARALLEL_HDF5, ADIOS2 };
  enum class ParticleBackend { NONE, SHDF5, ADIOS2 };
  enum class RestartBackend { NONE, SHDF5, ADIOS2 };

  IOManager();
  ~IOManager();

  // Non-copyable, non-movable.
  IOManager(const IOManager&) = delete;
  IOManager& operator=(const IOManager&) = delete;

  /**
   * @brief Initialise the backends of FieldWriteMethod, ParticlesWriteMethod
   * and RestartWriteMethod, among those of the build.
   *
   * Must be called once, after Collective/Grid/EMfields/Particles are ready.
   * The pointers are stored but not owned; the caller (`c_Solver`) keeps
   * ownership.
   *
   * @param col Collective input/configuration object.
   * @param vct MPI topology descriptor.
   * @param grid Local grid descriptor.
   * @param EMf Electromagnetic-field container.
   * @param outputPart Array of per-species host particle containers.
   * @param ns Number of particle species.
   * @param testpart Array of host test-particle containers.
   * @param nstestpart Number of test-particle species.
   * @param first_cycle First simulation cycle: for output scheduling, and
   * on a restart the cycle from which the serial-HDF5 rank files are cut.
   */
  void init(Collective* col, VCtopology3D* vct, Grid3DCU* grid, EMfields3D* EMf,
            ParticleSoAHost** outputPart, int ns, ParticleSoAHost** testpart,
            int nstestpart, int first_cycle);

  // ======= Write methods =======

  /**
   * @brief Write field data (E, B, J, rho, moments).
   *
   * @param cycle Simulation cycle being written.
   */
  void writeFields(int cycle);

  /**
   * @brief Write particle data (position, velocity, charge, optional ID).
   *
   * @param cycle Simulation cycle being written.
   */
  void writeParticles(int cycle);

  /**
   * @brief Write test-particle data.
   *
   * @param cycle Simulation cycle being written.
   */
  void writeTestParticles(int cycle);

  /**
   * @brief Write a restart checkpoint containing fields and particles.
   *
   * @param cycle Restart label stored in the checkpoint. This is the loop
   *              cycle that a restart will execute first.
   * @param planetCarriedCharge This rank's carried planet charge at the
   *              start of the cycle, stored in the rank's checkpoint file;
   *              0 without a planet.
   * @param sheath This rank's sheath of the open-inflow faces, stored in
   *              the rank's checkpoint file; empty without one.
   * @param outflowCurrent The record of this rank's zero-current outflow
   *              control (OutflowCurrent::record), stored in the rank's
   *              checkpoint file; empty without one.
   */
  void writeRestart(int cycle, double planetCarriedCharge,
                    SheathCheckpoint sheath,
                    std::vector<double> outflowCurrent);

  /**
   * @brief Wait for the deferred outputs, complete them (the last checkpoint
   * is published here), then close output files and release backend
   * resources.
   *
   * Called from c_Solver::Finalize() after the last checkpoint has been
   * submitted.
   */
  void finalize();

  // ======= Deferred output (AsyncOutput.h) =======

  /** Once a cycle, on the main thread: completes the written outputs (the
   *  barrier and manifest of a checkpoint). */
  void poll();

  /** Before the copies into the host particle buffers and the particle
   *  samples (outputCopyAsync): waits for the outputs still writing from
   *  them. */
  void beforeParticleCopy();

  /** Before the copies into the host field arrays (gpuSolverSyncD2H) or heat
   *  flux (ScheduleHeatFlux): waits for the outputs still writing from them. */
  void beforeFieldCopy();

  // ======= GPU-host copy scheduling queries =======

  /**
   * @brief Will the given cycle require particle data on the host?
   *
   * Used by `c_Solver::outputCopyAsync()` to decide whether to schedule
   * a GPU-to-host memcpy for the next cycle.
   *
   * @param cycle Simulation cycle to query.
   */
  bool needsParticleSync(int cycle) const;

  /** The arrays of each species that the host outputs of a cycle read from
   *  the host copy of all the particles (needsParticleSync), which
   *  outputCopyAsync copies: every array for a checkpoint, else the arrays of
   *  ParticlesOutputTag of the species of ParticlesOutputSpecies that write
   *  all their particles (Collective::particleOutputSelected) for the
   *  particle output, no ID for a species without IDs. The energy
   *  diagnostics read none: they sum the particles on the GPU
   *  (particleSums.cuh). */
  std::vector<ParticleOutputArrays> hostParticles(int cycle) const;

  /** The arrays of each species that the particle output of a cycle writes
   *  from the particles ParticlesOutputTrackedFraction or
   *  ParticlesOutputMaxPerCell selects, which outputCopyAsync selects on the
   *  GPU into particleSample: the arrays of ParticlesOutputTag of the
   *  species of ParticlesOutputSpecies that write some of their particles
   *  only (Collective::particleOutputSelected), no ID for a species without
   *  IDs, at a particle output cycle. */
  std::vector<ParticleOutputArrays> sampledParticles(int cycle) const;

  /** The particles of species that the particle output writes
   *  (sampledParticles), which outputCopyAsync fills after
   *  beforeParticleCopy. */
  ParticleSample& particleSample(int species) { return samples_[species]; }

  /** The field arrays that the outputs of a cycle read on the host
   *  (gpuSolverSyncD2H): every array for a checkpoint, else those of the
   *  tags of the field output (fieldOutputArraysOf). */
  FieldOutputArrays hostFields(int cycle) const;

  /** @brief Will this cycle write at least one configured field or moment
   * quantity through an available backend? */
  bool needsFieldOutput(int cycle) const;

  /** @brief Will this cycle write particle data through an available backend?
   */
  bool needsParticleOutput(int cycle) const;

  /**
   * @brief Will the given cycle write a restart checkpoint containing
   * particles?
   *
   * Used by the solver to decide whether particle data must be GPU-sorted
   * before the host mirror is populated for restart output.
   */
  bool needsRestartParticleSync(int cycle) const;

  /**
   * @brief Register solver-owned active-cell particle metadata for restart I/O.
   */
  void
  setRestartParticleCellMetadata(const RestartParticleCellMetadata* metadata);

  // ======= Accessor helpers =======
  FieldBackend getFieldBackend() const { return fieldBackend_; }
  ParticleBackend getParticleBackend() const { return particleBackend_; }
  RestartBackend getRestartBackend() const { return restartBackend_; }

private:
  /** The arrays of ParticlesOutputTag of each species of
   *  ParticlesOutputSpecies at a particle output cycle (no ID for a species
   *  without IDs): of those that write all their particles, or (selected)
   *  of those that write some only (Collective::particleOutputSelected). */
  std::vector<ParticleOutputArrays> particleOutputArrays(int cycle,
                                                         bool selected) const;

  // ======= Backend selection =======
  FieldBackend fieldBackend_ = FieldBackend::NONE;
  ParticleBackend particleBackend_ = ParticleBackend::NONE;
  RestartBackend restartBackend_ = RestartBackend::NONE;
  RestartSlotManager restartSlots_;

  // ======= Deferred output =======
  std::unique_ptr<AsyncOutput> async_;
  /** Duplicate of the global communicator, for the barriers that complete
   *  the checkpoints only: each rank reaches them at another point of its
   *  calls, so they may not share a communicator with other collectives. */
  MPI_Comm checkpointComm_ = MPI_COMM_NULL;

  // ======= Owned backend objects =======
#ifndef NO_HDF5
  OutputWrapperFPP* outputWrapperFPP_ = nullptr;
#endif
#ifdef USE_ADIOS2
  ADIOS2IO::ADIOS2Manager* adiosManager_ = nullptr;
#endif

  // ======= Owned VTK write buffers =======
  float**** fieldwritebuffer_ = nullptr;
  float*** momentwritebuffer_ = nullptr;

  // Local write sizes (interior nodes + boundary node for upper processes)
  int localWriteNx_ = 0;
  int localWriteNy_ = 0;
  int localWriteNz_ = 0;

  // Allocated first-dimension sizes for VTK write buffers (for deallocation)
  int fieldBufDim0_ = 0;
  int momentBufDim0_ = 0;

  // NBCVTK non-blocking state (dynamically sized based on OutputTagConfig)
  std::vector<MPI_Request> fieldreqArr_;
  std::vector<MPI_File> fieldfhArr_;
  std::vector<MPI_Status> fieldstsArr_;
  int fieldreqcounter_ = 0;

  std::vector<MPI_Request> momentreqArr_;
  std::vector<MPI_File> momentfhArr_;
  std::vector<MPI_Status> momentstsArr_;
  int momentreqcounter_ = 0;

  /**
   * @brief Complete any in-flight NBCVTK split-collective writes and close
   * their files.
   *
   * Safe to call when the field backend is not NBCVTK (no-op)
   * (resets the per-buffer counters after draining).
   */
  void drainNBCVTKPending();

  // ======= Registered non-owning pointers =======
  Collective* col_ = nullptr;
  VCtopology3D* vct_ = nullptr;
  Grid3DCU* grid_ = nullptr;
  EMfields3D* EMf_ = nullptr;
  ParticleSoAHost** outputPart_ = nullptr;
  ParticleSoAHost** testpart_ = nullptr;
  // the particles selected for the particle output, per species
  std::vector<ParticleSample> samples_;
  int ns_ = 0;
  int nstestpart_ = 0;
  int first_cycle_ = 0;
  int restart_cycle_ = 0;
};

#endif // IO_MANAGER_H
