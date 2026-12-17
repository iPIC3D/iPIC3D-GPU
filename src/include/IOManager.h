/**
 * @file IOManager.h
 * @brief Modular I/O manager for iPIC3D.
 *
 * Decouples field, particle, and restart I/O so each concern can select its
 * backend independently.
 */

#ifndef IO_MANAGER_H
#define IO_MANAGER_H

#include "OpenFacePatches.h"
#include "OutputBackend.h"
#include "OutputTagConfig.h"
#include "ParticleSample.h"
#include "RestartSlotManager.h"
#include "ipicfwd.h"
#include <memory>
#include <vector>

class AsyncOutput;
class VTKWriter;
class ParallelHdf5Writer;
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
   * @param testpart Array of host test-particle containers.
   * @param first_cycle First simulation cycle: for output scheduling, and
   * on a restart the cycle from which the serial-HDF5 rank files are cut.
   */
  void init(Collective* col, VCtopology3D* vct, Grid3DCU* grid, EMfields3D* EMf,
            ParticleSoAHost** outputPart, ParticleSoAHost** testpart,
            int first_cycle);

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
   * @param cells Active cell offsets and counts for all species.
   * @param openFaces The records of this rank's controls of the open faces
   *              with a state per patch (the sheath, the neutral bands),
   *              stored in the rank's checkpoint file.
   * @param outflowCurrent The record of this rank's zero-current outflow
   *              control (OutflowCurrent::record), stored in the rank's
   *              checkpoint file; empty without one.
   */
  void writeRestart(int cycle, double planetCarriedCharge,
                    const RestartParticleCellMetadata& cells,
                    PatchRecords openFaces, std::vector<double> outflowCurrent);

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

  // Immutable selections, built once. A checkpoint also needs the full
  // arrays of sampled species when the two outputs coincide.
  const std::vector<ParticleOutputArrays>&
  hostParticles(bool checkpoint) const {
    return checkpoint ? checkpointArrays_ : hostArrays_;
  }
  const std::vector<ParticleOutputArrays>& sampledParticles() const {
    return sampleArrays_;
  }

  /** The particles of species that the particle output writes
   *  (sampledParticles), which outputCopyAsync fills after
   *  beforeParticleCopy. */
  ParticleSample& particleSample(int species) { return samples_[species]; }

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
  bool needsRestartOutput(int cycle) const;
  bool needsFinalCheckpoint() const;

private:
  std::vector<ParticleOutputArrays> hostArrays_, sampleArrays_,
      checkpointArrays_;

  // ======= Backend selection =======
  FileBackend particleBackend_ = FileBackend::NONE;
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

  std::unique_ptr<VTKWriter> vtk_;
#ifdef PHDF5
  std::unique_ptr<ParallelHdf5Writer> parallelHdf5_;
#endif

  // ======= Registered non-owning pointers =======
  Collective* col_ = nullptr;
  ParticleSoAHost** outputPart_ = nullptr;
  // the particles selected for the particle output, per species
  std::vector<ParticleSample> samples_;
  std::vector<ParticleView> particleViews_, checkpointViews_;
  int first_cycle_ = 0;
};

#endif // IO_MANAGER_H
