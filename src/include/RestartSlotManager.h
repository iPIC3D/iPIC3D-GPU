#ifndef RESTART_SLOT_MANAGER_H
#define RESTART_SLOT_MANAGER_H

#include "OutputBackend.h"
#include "RestartMeshMetadata.h"

#include <string>

struct RestartCheckpoint {
  static constexpr const char* adiosCycleName = "cycle";
  static constexpr const char* hdf5CycleName = "/last_cycle";
  static constexpr const char* planetChargeName = "planet_carried_charge";
  bool found = false;
  std::string rootDir;
  std::string dataDir;
  std::string slot;
  const FileBackendInfo* format = nullptr;
  int cycle = -1;
  long long generation = 0;
  RestartMeshMetadata mesh;
  /** Build that wrote the checkpoint (BuildInfo.h); empty if not recorded. */
  std::string buildVersion;
  std::string buildSignature;

  std::string rankPath(int rank) const {
    return dataDir + "/" + format->rankFileName(rank);
  }
};

/**
 * @brief The two checkpoint slots (restart_A, restart_B) under a restart root.
 *
 * Writing: each checkpoint goes to the slot that does not hold the checkpoint
 * the run continues from. Rank 0 first removes that slot's manifest.json, so
 * a slot whose rewrite was cut off is never taken for a complete checkpoint;
 * after every rank has closed its new rank file, rank 0 writes the manifest
 * and latest_restart.json.
 *
 * Reading: a slot is usable when its manifest.json belongs to it, names a
 * backend of this build,
 * has a valid cycle, rank count and mesh, and each rank has nonempty data
 * and (for BP5) metadata.
 */
class RestartSlotManager {
public:
  /**
   * @param format entry in kFileBackends selected for this run
   * @param previous checkpoint selected for this run, or null for a fresh run.
   */
  void init(const std::string& rootDir, const FileBackendInfo* format, int rank,
            const RestartMeshMetadata& mesh, const RestartCheckpoint* previous);
  FileBackend backend() const {
    return format_ ? format_->backend : FileBackend::NONE;
  }

  /** Choose the slot and generation of a new checkpoint; rank 0 removes the
   *  slot's manifest. Call on every rank, then barrier before
   *  prepareRankFile(). */
  RestartCheckpoint beginWrite(int cycle);
  /** Clear both possible old files and return this rank's new path. */
  std::string prepareRankFile(const RestartCheckpoint& target) const;
  /** Publish on rank zero after all ranks finish. Advance the slot locally. */
  void completeWrite(RestartCheckpoint target);

  /**
   * @brief Collectively select the checkpoint to restart from. Rank zero
   * validates the slot files and broadcasts the selected manifest.
   *
   * requestedSlot "A" or "B" tries that slot, then the other. "" tries the
   * slot latest_restart.json names as latest, then the other; without that
   * file, the slot whose manifest has the higher generation first. The first
   * usable slot is returned; `report` explains every slot that was passed
   * over and, when the other slot holds a newer usable checkpoint, that the
   * next checkpoint will overwrite it. Returns found == false if no slot is
   * usable.
   */
  static RestartCheckpoint resolve(const std::string& rootDir,
                                   const std::string& requestedSlot,
                                   std::string& report);
  /** "A"/"a" -> "A", "B"/"b" -> "B", "latest" or "" -> ""; false otherwise. */
  static bool parseSlotName(const std::string& text, std::string& slot);
  static std::string slotDir(const std::string& rootDir,
                             const std::string& slot);

private:
  std::string rootDir_;
  const FileBackendInfo* format_ = nullptr;
  int rank_ = 0;
  RestartCheckpoint latest_;
  /** Highest generation found in the restart root; new ones exceed it. */
  long long maxGeneration_ = 0;
  RestartMeshMetadata mesh_;
};

#endif // RESTART_SLOT_MANAGER_H
