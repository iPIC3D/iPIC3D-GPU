/**
 * @file IOManager.cpp
 * @brief Modular I/O manager implementation for iPIC3D.
 */

#include "IOManager.h"
#include "AsyncOutput.h"
#include "BenchmarkMode.h"
#include "CheckpointOutput.h"
#include "Collective.h"
#include "EMfields3D.h"
#include "Grid3DCU.h"
#include "MPIdata.h"
#include "OutputTagConfig.h"
#include "ParallelIO.h"
#include "ParticleSoAHost.h"
#include "Profiler.h"
#include "RestartMeshMetadata.h"
#include "VCtopology3D.h"
#include "debug.h" // eprintf, warning_printf
#include "outputPrepare.h"
#include "restartOutputFiles.h"

#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#ifndef NO_HDF5
#include "OutputWrapperFPP.h"
#include "phdf5.h"
#endif

#ifdef USE_ADIOS2
#include "ADIOS2IO.hpp"
#endif

using std::string;

namespace {

// The host buffers that the deferred outputs read (AsyncOutput.h): the next
// GPU copy into them waits for those outputs.
/** The host particle buffers, the particle samples and the cell metadata of
 *  a checkpoint (outputCopyAsync). */
constexpr HostBuffers kParticleBuffers = 1u << 0;
/** The host field arrays of EMfields3D (gpuSolverSyncD2H) and its heat flux
 *  (ScheduleHeatFlux). */
constexpr HostBuffers kFieldBuffers = 1u << 1;

/** The lane of the writes of a particle or checkpoint backend. */
OutputLane laneOf(bool adios2) {
  return adios2 ? OutputLane::Adios2 : OutputLane::Hdf5;
}

/** An output that one function writes, complete once written. */
class WriteJob final : public OutputJob {
public:
  WriteJob(const char* kind, int cycle, std::function<void()> write)
      : kind_(kind), cycle_(cycle), write_(std::move(write)) {}
  string name() const override { return kind_ + std::to_string(cycle_); }
  void write() override { write_(); }

private:
  const char* kind_;
  int cycle_;
  std::function<void()> write_;
};

/** A checkpoint: each rank writes its rank file on a lane; once every rank
 *  has (a barrier on the checkpoints' communicator, tested at the polls),
 *  rank 0 publishes the slot, its manifest and latest_restart.json. Until
 *  then the slot has no manifest, and the previous checkpoint, in the other
 *  slot, stays the one a restart reads. */
class CheckpointJob final : public OutputJob {
public:
  CheckpointJob(RestartSlotManager& slots, RestartCheckpoint target,
                MPI_Comm comm, std::function<void()> write)
      : slots_(slots), target_(std::move(target)), comm_(comm),
        write_(std::move(write)) {}
  string name() const override {
    return "checkpoint of cycle " + std::to_string(target_.cycle);
  }
  void write() override { write_(); }
  bool finish(bool wait) override {
    if (barrier_ == MPI_REQUEST_NULL) // not started
      MPI_Ibarrier(comm_, &barrier_);
    int done = 0;
    if (wait) {
      MPI_Wait(&barrier_, MPI_STATUS_IGNORE);
      done = 1;
    } else {
      MPI_Test(&barrier_, &done, MPI_STATUS_IGNORE);
    }
    if (!done)
      return false;
    slots_.completeWrite(std::move(target_));
    return true;
  }

private:
  RestartSlotManager& slots_;
  RestartCheckpoint target_;
  MPI_Comm comm_;
  std::function<void()> write_;
  MPI_Request barrier_ = MPI_REQUEST_NULL;
};

// Only particle output and checkpoints permit fallback to another backend.
const FileBackendInfo* chooseFileBackend(const char* key,
                                         const FileBackendInfo* requested,
                                         bool warn, const char* what) {
  if (requested && requested->built)
    return requested;
  const auto* fallback = defaultFileBackend();
  if (warn && !fallback) {
    warning_printf("this build has neither ADIOS2 nor HDF5 (compile with "
                   "USE_ADIOS2=ON or USE_HDF5=ON): no %s are written",
                   what);
  } else if (warn && requested) {
    warning_printf("%s = %s is not in this build (compile with %s=ON): the %s "
                   "are written with %s",
                   key, requested->input, requested->buildOption, what,
                   fallback->input);
  }
  return fallback;
}

} // namespace

// ======= Construction and destruction =======

IOManager::IOManager() = default;

IOManager::~IOManager() {
  // the writers finish their jobs before the backends they use go
  async_.reset();
#ifndef NO_HDF5
  delete outputWrapperFPP_;
#endif
#ifdef USE_ADIOS2
  delete adiosManager_;
#endif
}

// ======= Initialization =======

void IOManager::init(Collective* col, VCtopology3D* vct, Grid3DCU* grid,
                     EMfields3D* EMf, ParticleSoAHost** outputPart,
                     ParticleSoAHost** testpart) {
  if constexpr (!BenchmarkConfig::DISK_OUTPUT_ENABLED)
    return;

  // Store non-owning pointers
  col_ = col;
  outputPart_ = outputPart;
  const int ns = col->getNs();
  async_ = std::make_unique<AsyncOutput>(col->getAsyncOutput());

  const auto fields = col->getFieldBackend();
  const bool rank0 = vct->getCartesian_rank() == 0;
  if (col->particle_output_requested()) {
    if (const auto* particles = chooseFileBackend(
            "ParticlesWriteMethod", col->getParticlesWriteMethod(), rank0,
            "particles")) {
      particleBackend_ = particles->backend;
      particleViews_.resize(ns);
      for (int s : col->getParticlesOutputSpecies()) {
        auto& arrays =
            col->particleOutputSelected(s) ? sampleArrays_ : hostArrays_;
        if (arrays.empty())
          arrays.resize(ns);
        arrays[s] = col->particleOutputArrays(s);
      }
      if (!sampleArrays_.empty())
        samples_.resize(ns);
    }
  }

  const auto* restart = col->restartOutputRequested()
                            ? chooseFileBackend("RestartWriteMethod",
                                                col->getRestartWriteMethod(),
                                                rank0, "checkpoints")
                            : nullptr;
  if (restart) {
    checkpointViews_.resize(ns);
    checkpointArrays_.assign(ns, ParticleOutputArrays::all());
    const RestartMeshMetadata restartMesh = RestartMeshMetadata::from(*col);
    // Continue from the slot the restart read ("" for a fresh run): the next
    // checkpoint goes to the other slot.
    const auto* reader = col->restartReader();
    restartSlots_.init(col->getRestartDirName(), restart,
                       vct->getCartesian_rank(), restartMesh,
                       reader ? &reader->checkpoint : nullptr);
    MPI_Comm_dup(MPIdata::get_PicGlobalComm(), &checkpointComm_);
  }

  // ======= HDF5 backend setup =======
  // test particles are written with serial HDF5 only, into the rank files
  const bool testParticleOutput = col->testParticleOutputRequested();
  // The files of the run that a restart continues: each writer cuts the
  // files it opens, rank 0 those that no rank opens (lastCycleKept)
  const bool cutUnopened = rank0 && col->getRestart_status() != 0;
  const std::string& folder = col->getSaveDirName();
  const int firstCycle = col->firstCycle();
#ifndef NO_HDF5
  {
    // the groups of the rank files that the run writes: serial-HDF5 fields,
    // particles or test particles
    std::vector<std::string> rankGroups;
    if (fields == FieldBackend::SHDF5) {
      const auto& tags = col->getOutputConfig();
      if (tags.writeB || tags.writeE)
        rankGroups.push_back(kHdf5FieldsGroup);
      if (tags.anyMoments())
        rankGroups.push_back(kHdf5MomentsGroup);
    }
    if (particleBackend_ == FileBackend::SHDF5)
      rankGroups.push_back(kHdf5ParticlesGroup);
    if (testParticleOutput)
      rankGroups.push_back(kHdf5TestParticlesGroup);
    if (!rankGroups.empty() || restartSlots_.backend() == FileBackend::SHDF5) {
      outputWrapperFPP_ = new OutputWrapperFPP;
      outputWrapperFPP_->init_output_files(
          col, vct, grid, EMf, outputPart, testpart, rankGroups,
          restartSlots_.backend() == FileBackend::SHDF5);
    }
    if (cutUnopened && rankGroups.empty())
      for (const auto& [rank, path] : kRankOutputFiles.in(folder))
        if (outputFileExists(path) &&
            removeCyclesAfter(path, firstCycle, {}) < 0)
          eprintf("cannot remove the datasets after cycle %d from %s",
                  firstCycle, path.c_str());
  }
#else
  if (rank0 && testParticleOutput)
    warning_printf("test particles are written with serial HDF5 only, which "
                   "this build lacks (compile with USE_HDF5=ON): they are not "
                   "written");
#endif

  // ======= ADIOS2 backend setup =======
#ifdef USE_ADIOS2
  const bool adiosParticles = particleBackend_ == FileBackend::ADIOS2;
  if (adiosParticles || restartSlots_.backend() == FileBackend::ADIOS2) {
    adiosManager_ = new ADIOS2IO::ADIOS2Manager();
    adiosManager_->initOutputFiles(adiosParticles, col, vct, grid, EMf);
  }
  // the particle files of ranks that this run lacks, or all of them when it
  // writes none
  if (cutUnopened)
    ADIOS2IO::cutParticleSteps(folder, adiosParticles ? vct->getNprocs() : 0,
                               lastCycleKept(firstCycle, adiosParticles));
#endif

  // the files of the later cycles: that of the first one is written over
  if (cutUnopened)
    removeCycleFilesAfter(cycleFilePrefix(folder, col->getSimName()),
                          firstCycle);

  if (fields == FieldBackend::PVTK || fields == FieldBackend::NBCVTK)
    vtk_ = std::make_unique<VTKWriter>(*grid, *EMf, *col, *vct);
#ifdef PHDF5
  if (fields == FieldBackend::PARALLEL_HDF5)
    parallelHdf5_ =
        std::make_unique<ParallelHdf5Writer>(*grid, *EMf, *col, *vct);
#endif
}

// ======= Field output =======

void IOManager::writeFields(int cycle) {
  if constexpr (!BenchmarkConfig::DISK_OUTPUT_ENABLED)
    return;
  profiling::Range range(profiling::Region::WriteFields);

  switch (col_->getFieldBackend()) {

  // Serial HDF5 (one file per process).
  case FieldBackend::SHDF5:
#ifndef NO_HDF5
    // from the host field arrays (and heat flux), which keep the data until
    // written
    async_->submit(OutputLane::Hdf5,
                   std::make_unique<WriteJob>(
                       "field output of cycle ", cycle,
                       [this, cycle] {
                         outputWrapperFPP_->append_field_moment_output(
                             col_->getOutputConfig(), cycle);
                       }),
                   kFieldBuffers);
#endif
    break;

  case FieldBackend::PVTK:
  case FieldBackend::NBCVTK:
    if (vtk_)
      vtk_->write(cycle);
    break;

  // Parallel HDF5.
  case FieldBackend::PARALLEL_HDF5:
#ifdef PHDF5
    async_->waitLane(OutputLane::Hdf5); // HDF5 is used by one thread
    parallelHdf5_->write(cycle);
#endif
    break;

  case FieldBackend::NONE:
    break;
  }
}

// ======= Particle output =======

void IOManager::writeParticles(int cycle) {
  if constexpr (!BenchmarkConfig::DISK_OUTPUT_ENABLED)
    return;
  profiling::Range range(profiling::Region::WriteParticles);

  // beforeParticleCopy waits for the previous writer before the next
  // output reuses these views and the underlying host buffers.
  for (const int s : col_->getParticlesOutputSpecies())
    particleViews_[s] = col_->particleOutputSelected(s)
                            ? samples_[s].view()
                            : viewOf(*outputPart_[s]);
  std::function<void()> write;
  switch (particleBackend_) {

  case FileBackend::ADIOS2:
#ifdef USE_ADIOS2
    write = [this, cycle] {
      adiosManager_->appendParticleOutput(cycle, particleViews_);
    };
#endif
    break;

  case FileBackend::SHDF5:
#ifndef NO_HDF5
    if (outputWrapperFPP_)
      write = [this, cycle] {
        outputWrapperFPP_->append_particles(
            col_->getParticlesOutputArrays(), cycle,
            col_->getParticlesOutputSpecies(), particleViews_);
      };
#endif
    break;

  case FileBackend::NONE:
    break;
  }
  // from the host particle buffers (and samples), which keep the data until
  // written
  if (write)
    async_->submit(laneOf(particleBackend_ == FileBackend::ADIOS2),
                   std::make_unique<WriteJob>("particle output of cycle ",
                                              cycle, std::move(write)),
                   kParticleBuffers);
}

// ======= Test-particle output =======

void IOManager::writeTestParticles(int cycle) {
  if constexpr (!BenchmarkConfig::DISK_OUTPUT_ENABLED)
    return;
  profiling::Range range(profiling::Region::WriteTestParticles);

#ifndef NO_HDF5
  if (outputWrapperFPP_) {
    async_->waitLane(OutputLane::Hdf5); // HDF5 is used by one thread
    // positions, velocities and IDs (the species with IDs)
    ParticleOutputArrays arrays = ParticleOutputArrays::all();
    arrays.charge = false;
    outputWrapperFPP_->append_test_particles(arrays, cycle);
  }
#endif
}

// ======= Restart output =======

void IOManager::writeRestart(int cycle, double planetCarriedCharge,
                             const RestartParticleCellMetadata& cells,
                             PatchRecords openFaces,
                             std::vector<double> outflowCurrent) {
  if constexpr (!BenchmarkConfig::DISK_OUTPUT_ENABLED)
    return;
  profiling::Range range(profiling::Region::WriteRestart);

  if (restartSlots_.backend() == FileBackend::NONE)
    return;

  if (!cells.valid || cells.species.size() != checkpointViews_.size())
    eprintf("Incomplete restart particle cell metadata");

  // One checkpoint at a time: a checkpoint goes to the slot the run's
  // previous one is not in, known once that one is published.
  async_->drain();

  // Rank 0 removes the slot's manifest; only then may the ranks replace
  // their files, so an interrupted write leaves a slot marked incomplete.
  RestartCheckpoint target = restartSlots_.beginWrite(cycle);
#ifndef NO_MPI
  MPI_Barrier(MPIdata::get_PicGlobalComm());
#endif
  const auto path = restartSlots_.prepareRankFile(target);
  for (const int s : col_->getAllSpecies())
    checkpointViews_[s] = viewOf(*outputPart_[s]);
  auto write = [this, path,
                data = CheckpointOutput{
                    cycle, planetCarriedCharge, checkpointViews_, cells,
                    std::move(openFaces), std::move(outflowCurrent)}] {
#ifdef USE_ADIOS2
    if (restartSlots_.backend() == FileBackend::ADIOS2) {
      adiosManager_->writeRestartOutput(path, data);
      return;
    }
#endif
#ifndef NO_HDF5
    if (restartSlots_.backend() == FileBackend::SHDF5) {
      outputWrapperFPP_->append_restart(path, data);
      return;
    }
#endif
    eprintf("No checkpoint writer for %s", path.c_str());
  };

  // From the host particle buffers (and cell metadata) and field arrays,
  // which keep the data until written; published once every rank has
  // closed its new rank file (CheckpointJob).
  async_->submit(
      laneOf(restartSlots_.backend() == FileBackend::ADIOS2),
      std::make_unique<CheckpointJob>(restartSlots_, std::move(target),
                                      checkpointComm_, std::move(write)),
      kParticleBuffers | kFieldBuffers);
}

// ======= Finalization =======

void IOManager::finalize() {
  if constexpr (!BenchmarkConfig::DISK_OUTPUT_ENABLED)
    return;

  // The deferred outputs: written and completed (the final checkpoint
  // published) before the files close and MPI ends.
  if (async_)
    async_->drain();
  if (checkpointComm_ != MPI_COMM_NULL)
    MPI_Comm_free(&checkpointComm_);
  if (async_ && async_->deferred()) {
    const double waited = async_->waitedSeconds();
    double most = 0.0;
    MPI_Reduce(&waited, &most, 1, MPI_DOUBLE, MPI_MAX, 0,
               MPIdata::get_PicGlobalComm());
    // 0 without a deferred output in the run
    if (MPIdata::get_rank() == 0 && most > 0.0)
      printf("[*] Deferred output: the main thread waited %.3f s for the "
             "writers (the most of a rank)\n",
             most);
  }

  // Drain any in-flight NBCVTK split-collective writes from the last output
  // cycle. Must run before MPI_Finalize and is collective on the file's
  // communicator; c_Solver::Finalize() guarantees both.
  if (vtk_)
    vtk_->finalize();
#ifdef USE_ADIOS2
  if (adiosManager_)
    adiosManager_->closeOutputFiles();
#endif
  // OutputWrapperFPP has no explicit close; the destructor handles cleanup.
}

void IOManager::poll() {
  if (async_)
    async_->poll();
}

void IOManager::beforeParticleCopy() {
  if (async_)
    async_->waitForReaders(kParticleBuffers);
}

void IOManager::beforeFieldCopy() {
  if (async_)
    async_->waitForReaders(kFieldBuffers);
}

// ======= Scheduling query =======

IOManager::ParticleOutputs IOManager::particleOutputs(int cycle) const {
  if constexpr (!BenchmarkConfig::DISK_OUTPUT_ENABLED)
    return {};
  return {col_->diagnostics_due(cycle),
          restartSlots_.backend() != FileBackend::NONE &&
              col_->checkpointDue(cycle),
          particleBackend_ != FileBackend::NONE &&
              col_->particleOutputDue(cycle)};
}
