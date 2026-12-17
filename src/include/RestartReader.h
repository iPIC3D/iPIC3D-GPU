/*
 * RestartReader.h - Modular restart-file reader for iPIC3D
 *
 * One resolved checkpoint and one lazily built remap plan per run.
 */

#ifndef RESTART_READER_H
#define RESTART_READER_H

#include "RestartSlotManager.h"
#include "aligned_vector.h" // vector_double, vector_cudaPclType_ID
#include "arraysfwd.h"      // arr3_double, array4_double
#include <memory>
#include <string>
#include <vector>

// Forward declarations
class VCtopology3D;
class Grid3DCU;
struct PatchRecordFormat;
struct OutflowCurrent;
struct RestartReadContext;
typedef Grid3DCU Grid;

class RestartReader {
public:
  RestartReader(const std::string& rootDir, const std::string& slot,
                std::string& report, const RestartMeshMetadata& destination);
  ~RestartReader();
  /** Release the remap buffers after all initial conditions are restored. */
  void releaseBuffers();
  const RestartCheckpoint checkpoint;

  /**
   * @brief Resolve the checkpoint directory and cycle label to read.
   *
   * Restart layouts use RestartDirName/restart_A or restart_B plus
   * latest_restart.json metadata. Older flat restart layouts are not
   * supported. Rank 0 selects the slot (RestartSlotManager::resolve) and
   * broadcasts it, so every rank reads the same checkpoint; the run stops
   * if no slot is usable.
   *
   * @param restartDir    User-provided restart root directory.
   * @param requestedSlot "A" or "B" from the command line, "" for the latest.
   * @param report        On rank 0: the slots passed over and why, or "".
   * @return              Checkpoint metadata, including the directory that
   *                      contains rank-local restart files.
   */
  static RestartCheckpoint resolveCheckpoint(const std::string& restartDir,
                                             const std::string& requestedSlot,
                                             std::string& report);

  // ---------------------------------------------------------------
  // Field restart
  // ---------------------------------------------------------------

  /**
   * @brief Read EM fields (B, E) and species densities from a restart file.
   *
   * ADIOS2 and HDF5 backends both store active-node data only and place it
   * into the guarded node arrays at offset [1][1][1]. Ghost nodes are
   * rebuilt by the field communication step after restart loading.
   *
   * @param vct         Cartesian topology (provides rank).
   * @param grid        Local grid (provides NXN, NYN, NZN).
   * @param Bxn,Byn,Bzn Magnetic field node arrays (output).
   * @param Ex,Ey,Ez    Electric field node arrays (output).
   * @param rhons       Species density array (output).
   */
  void readFields(const VCtopology3D* vct, const Grid* grid, arr3_double Bxn,
                  arr3_double Byn, arr3_double Bzn, arr3_double Ex,
                  arr3_double Ey, arr3_double Ez, arr4_double* rhons);

  // ---------------------------------------------------------------
  // Particle restart
  // ---------------------------------------------------------------

  /**
   * @brief Read particle data (position, velocity, charge, optional ID) from
   *        a restart file.
   *
   * ADIOS2 backend: reads from restart_<rank>.bp (variables named
   *   part<i>PositionX, etc.).
   * HDF5 backend: reads from restart<rank>.hdf (datasets under
   *   /particles/species_<i>/{x,y,z,u,v,w,q[,ID]}/cycle_N).
   *
   * Vectors are resized to the particle count found in the file,
   * with capacity rounded up to DVECWIDTH.
   *
   * @param vct             Cartesian topology (provides rank).
   * @param species_number  Species index.
   * @param u,v,w           Velocity components (output).
   * @param q               Charge per particle (output).
   * @param x,y,z           Position components (output).
   * @param id              Particle ID field (output when trackParticleID).
   * @param trackParticleID Read particle IDs from the checkpoint.
   */
  void readParticles(const VCtopology3D* vct, int species_number,
                     vector_double& u, vector_double& v, vector_double& w,
                     vector_double& q, vector_double& x, vector_double& y,
                     vector_double& z, vector_cudaPclType_ID& id,
                     bool trackParticleID);

  /** Restore the carried planet charge, weighting each source rank by the
   *  fraction of its active cells assigned to this rank. Older source files
   *  contribute zero. Rank zero warns once if any value is missing. */
  double readPlanetCharge(const VCtopology3D* vct);

  /**
   * @brief Restore the state that a control of the open faces keeps per patch
   * (OpenFacePatches.h: the sheath, the neutral bands) from the records of
   * the source ranks this rank overlaps (its own file without a remap).
   *
   * The patches are those of the domain, so a patch of this rank takes from
   * the pieces of the same patch the source ranks hold: a level
   * (PatchRecordFormat::levels) weighted by the share of its face cells each
   * piece gives it, the other values in proportion to the share of each piece
   * it takes.  Without a remap every patch takes its own values exactly.
   *
   * @param destination The patches of this rank.
   * @param state Out: the planes of the format for destination.count()
   * patches, zero on false.
   * @param cycles Out: the cycles in the running means; 0 on false.
   * @return False for incomplete patch coverage or for contributing pieces
   *         with different averaging ages while any is still settling.
   */
  template <class Layout>
  bool readPatches(const VCtopology3D* vct, const PatchRecordFormat& format,
                   const Layout& destination, double* state, int& cycles);

  /**
   * @brief Read the record of the zero-current outflow control
   * (kOutflowCurrentName, OutflowCurrent::record) of the source rank whose
   * box is this rank's: the control belongs to the bands of that box.
   *
   * @param faces This rank's selected bands
   * (MoverBoundaries::countOutflowFaces).
   * @param state The initialized local controller. Updated on a matching
   * record.
   * @return False when a remap changed this rank's box or that rank wrote
   *         no matching record. Nonfinite values and negative means are errors.
   */
  bool readOutflowCurrent(const VCtopology3D* vct, unsigned faces,
                          OutflowCurrent& state);

private:
  const RestartMeshMetadata destination_;
  std::unique_ptr<RestartReadContext> context_;
  RestartReadContext& contextFor(const VCtopology3D* vct);
};

#endif // RESTART_READER_H
