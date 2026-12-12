/**
 * ParticleSoAHost — Unified SoA host container for particle data.
 *
 * This is the single authoritative host-side particle storage class.
 * Holds pinned-memory SoA arrays for velocity, charge, and position.
 * When TrackParticleID is enabled for this species, it also holds an ID array.
 * All species metadata is extracted from Collective, Grid, and VCtopology3D.
 *
 * Provides:
 *  - Startup metadata, restart and optional legacy host loading
 *  - Diagnostics (getLocalKinetic, getMaxVelocity,
 * getVelocityDistribution)
 *  - Cell-sorted reorder (serial + parallel)
 *  - Accessor interface for IO backends (PSKOutput, ParallelIO, ADIOS2IO)
 *  - Direct target for cudaMemcpyAsync D→H / H→D (pinned memory)
 *
 * No AoS storage, no BlockCommunicator, no MPI_Comm_dup.
 * Communication is handled by the companion ParticleCommInjection class.
 */

#ifndef PARTICLE_SOA_HOST_H
#define PARTICLE_SOA_HOST_H

#include <cassert>
#include <cstdint>
#include <mpi.h>
#include <vector>

#include "Alloc.h" // array3_int
#include "ParticleLoading.h"
#include "aligned_vector.h" // vector_cudaParticleType_registered (pinned Larray)
#include "cudaTypeDef.cuh"  // cudaParticleType, cudaCommonType
#include "ipicdefs.h"       // DVECWIDTH
#include "ipicfwd.h"        // Grid, Field, CollectiveIO, VirtualTopology3D
#include "ipicmath.h"       // roundup_to_multiple

// Forward declarations
class moverParameter;

/**
 * @brief Pinned-memory SoA host container for all particle data on a single
 *        MPI rank, for one species.
 *
 * Stores 8 SoA arrays in CUDA-registered (pinned) host memory.
 * Contains all species parameters needed for particle generation,
 * GPU mover configuration, diagnostics, and IO.
 *
 * The borrowed MPI communicator is only used for MPI_Allreduce diagnostics.
 */
class ParticleSoAHost {
  friend class moverParameter;
  friend class ParticleCommInjection;

public:
  // ===== Construction / Destruction =====

  ParticleSoAHost() = default;

  /**
   * @brief Construct a container for the given species, extracting all
   *        parameters from Collective, Grid and VCtopology3D.
   *
   * @param speciesNum  Species index (0-based, includes test particles).
   * @param col         Collective input parameters (borrowed, NOT owned).
   * @param vct         MPI topology (borrowed, NOT owned).
   * @param grid        Grid pointer (borrowed, NOT owned).
   */
  ParticleSoAHost(int speciesNum, CollectiveIO* col, VirtualTopology3D* vct,
                  Grid* grid);

  ~ParticleSoAHost() = default;

  /** Non-copyable (pinned memory). */
  ParticleSoAHost(const ParticleSoAHost&) = delete;
  ParticleSoAHost& operator=(const ParticleSoAHost&) = delete;

  /** Movable. */
  ParticleSoAHost(ParticleSoAHost&&) = default;
  ParticleSoAHost& operator=(ParticleSoAHost&&) = default;

  // ===== Particle count =====

  int getNOP() const { return static_cast<int>(u.size()); }

  // ===== Read-only SoA bulk accessors =====

  const cudaPclType_U* getUall() const { return &u[0]; }
  const cudaPclType_V* getVall() const { return &v[0]; }
  const cudaPclType_W* getWall() const { return &w[0]; }
  const cudaPclType_Q* getQall() const { return &q[0]; }
  const cudaPclType_X* getXall() const { return &x[0]; }
  const cudaPclType_Y* getYall() const { return &y[0]; }
  const cudaPclType_Z* getZall() const { return &z[0]; }
  const cudaPclType_ID* getParticleIDall() const {
    return trackParticleID_ && getNOP() > 0 ? &id[0] : nullptr;
  }

  // ===== Mutable SoA bulk pointers (targets for cudaMemcpyAsync D->H) =====

  cudaPclType_U* getUallMut() { return &u[0]; }
  cudaPclType_V* getVallMut() { return &v[0]; }
  cudaPclType_W* getWallMut() { return &w[0]; }
  cudaPclType_Q* getQallMut() { return &q[0]; }
  cudaPclType_X* getXallMut() { return &x[0]; }
  cudaPclType_Y* getYallMut() { return &y[0]; }
  cudaPclType_Z* getZallMut() { return &z[0]; }
  cudaPclType_ID* getIDallMut() {
    return trackParticleID_ && getNOP() > 0 ? &id[0] : nullptr;
  }

  // ===== Per-element accessors (used by PSKOutput / IO backends) =====

  double getU(int index) const { return u[index]; }
  double getV(int index) const { return v[index]; }
  double getW(int index) const { return w[index]; }
  double getQ(int index) const { return q[index]; }
  double getX(int index) const { return x[index]; }
  double getY(int index) const { return y[index]; }
  double getZ(int index) const { return z[index]; }
  cudaPclType_ID getID(int index) const {
    return trackParticleID_ ? id[index] : PARTICLE_ID_INVALID;
  }

  // ===== Species metadata =====

  int get_species_num() const { return speciesNumber_; }
  double getQOM() const { return chargeOverMass_; }
  bool tracksParticleID() const { return trackParticleID_; }

  // ===== Grid / domain geometry accessors =====

  double get_dx() const { return source_.lattice.spacing.x; }
  double get_dy() const { return source_.lattice.spacing.y; }
  double get_dz() const { return source_.lattice.spacing.z; }
  double get_invdx() const { return invGridSpacingX_; }
  double get_invdy() const { return invGridSpacingY_; }
  double get_invdz() const { return invGridSpacingZ_; }
  double get_xstart() const { return subdomainXstart_; }
  double get_ystart() const { return subdomainYstart_; }
  double get_zstart() const { return subdomainZstart_; }

  // ===== Resize / Prepare =====

  /** Resize all SoA vectors to hold exactly @p numParticles.
   *  Capacity is padded to DVECWIDTH alignment. */
  void prepareSoAForNOP(int numParticles) {
    reserveSpace(numParticles);
    for (auto* a : {&u, &v, &w, &q, &x, &y, &z})
      a->resize(numParticles);
    id.resize(trackParticleID_ ? numParticles : 0);
  }

  void reserveSpace(int numParticles) {
    const int padded = roundup_to_multiple(numParticles, DVECWIDTH);
    for (auto* a : {&u, &v, &w, &q, &x, &y, &z})
      a->reserve(padded);
    if (trackParticleID_)
      id.reserve(padded);
  }

  void clearParticles() { prepareSoAForNOP(0); }
  void padCapacities() { reserveSpace(getNOP()); }

  // ===== Particle creation =====

  /** Push a single particle into SoA storage with auto-generated ID. */
  void create_new_particle(double velocityX, double velocityY, double velocityZ,
                           double charge, double positionX, double positionY,
                           double positionZ) {
    add_new_particle(velocityX, velocityY, velocityZ, charge, positionX,
                     positionY, positionZ, generateParticleID());
  }

  /** Push a single particle with an explicit ID. */
  void add_new_particle(double velocityX, double velocityY, double velocityZ,
                        double charge, double positionX, double positionY,
                        double positionZ, cudaPclType_ID particleID) {
    u.push_back(velocityX);
    v.push_back(velocityY);
    w.push_back(velocityZ);
    q.push_back(charge);
    x.push_back(positionX);
    y.push_back(positionY);
    z.push_back(positionZ);
    if (trackParticleID_)
      id.push_back(particleID);
  }

  /** Swap-remove particle at index. O(1). */
  void delete_particle(int particleIndex) {
    for (auto* a : {&u, &v, &w, &q, &x, &y, &z})
      a->delete_element(particleIndex);
    if (trackParticleID_)
      id.delete_element(particleIndex);
  }

  void initializeParticleIDDeviceCounter(cudaStream_t stream = 0) {
    if (!trackParticleID_)
      return;
    particleIDGenerator_.ensureDeviceCounter(stream);
  }

  ParticleIDGenerator::counter_type
  reserveParticleIDSequenceBlock(ParticleIDGenerator::counter_type count,
                                 cudaStream_t stream = 0) {
    if (!trackParticleID_)
      return 0;
    return particleIDGenerator_.reserveHostSequenceBlock(count, stream);
  }

  cudaPclType_ID
  particleIDFromSequence(ParticleIDGenerator::counter_type sequence) const {
    if (!trackParticleID_)
      return PARTICLE_ID_INVALID;
    return particleIDGenerator_.idFromSequence(sequence);
  }

  cudaPclType_ID generateParticleID(cudaStream_t stream = 0) {
    if (!trackParticleID_)
      return PARTICLE_ID_INVALID;
    return particleIDGenerator_.generateHostID(stream);
  }

  ParticleIDGenerator getParticleIDGenerator() const {
    return particleIDGenerator_.handle();
  }

  const iPic3D::loading::Source& source() const { return source_; }
  /** Call once per fresh species, before initializing the device ID counter. */
  iPic3D::loading::Initial planInitialLoad(iPic3D::loading::Profile profile);
  void loadOnHost(const iPic3D::loading::Initial& load, Field& fields);
  void checkLoading(const iPic3D::loading::Initial& load, double invalidSq,
                    int slot, bool invalidThermal = false) const;

  /** @brief Load particle data for this species from a restart file. */
  void restartLoad();

  // ===== Diagnostics =====

  /** Kinetic energy and momentum vector of a set of particles. */
  struct KineticSums {
    double energy = 0.0;
    double momentum[3] = {0.0, 0.0, 0.0};
  };

  /** Kinetic energy and momentum of this species on this rank.  With the
   *  relativistic push (Collective::hasPlanet) they are
   *  (gamma - 1) m c^2 and gamma m v, gamma = 1 / sqrt(1 - v^2 / c^2);
   *  otherwise 1/2 m v^2 and m v.  m = q / (q/m) is the particle mass.  In
   *  the relativistic case a particle with |v| >= c is left out:
   *  the mover deletes it before the push.
   *  Not used: the energy diagnostics sum the particles on the GPU
   *  (particleSums.cuh), and no output requests the k_energy tag of the
   *  serial-HDF5 writer, which calls it. */
  KineticSums getLocalKinetic() const;

  /** Maximum velocity magnitude (MPI-reduced across all ranks). */
  double getMaxVelocity() const;

  /**
   * @brief Compute a velocity-distribution histogram reduced over MPI ranks.
   *
   * @param numBins Number of histogram bins.
   * @param maxVelocity Upper velocity bound used to map particles into bins.
   * @return Newly allocated histogram owned by the caller.
   */
  long long* getVelocityDistribution(int numBins, double maxVelocity) const;

  // ===== Cell-sorted reorder (implemented in ParticleSoAHost.cpp) =====

  /** @brief Reorder particles by cell index on the host using a serial counting
   * sort (not used: the GPU cell sort orders the particles). */
  void sort_particles_serial();
  /** @brief Host cell sort with given per-cell counts and offsets (not used).
   */
  void sort_particles_parallel(int* cellCount, int* cellOffset);

  // ===== Append from external AoS (for exosphere / planet injection) =====

  /**
   * @brief Scatter AoS particles into the host SoA arrays.
   *
   * @param buffer Input AoS particle buffer.
   * @param count Number of particles to append from @p buffer.
   */
  void appendFromAoS(const SpeciesParticle* buffer, int count);

  // ===== Raw borrowed-pointer accessors (for ParticleCommInjection etc.) =====

  const CollectiveIO* getCollective() const { return col_; }
  const VirtualTopology3D* getVirtualTopology() const { return vct_; }
  const Grid* getGrid() const { return grid_; }
  MPI_Comm getMpiComm() const { return mpiComm_; }

  // ===== SoA data arrays (pinned host memory) — public for direct D→H memcpy
  // ===== Each field uses its own per-field type from cudaTypeDef.cuh so that
  // host and device storage types match for direct memcpy.

  LarrayRegistered<cudaPclType_U> u;
  LarrayRegistered<cudaPclType_V> v;
  LarrayRegistered<cudaPclType_W> w;
  LarrayRegistered<cudaPclType_Q> q;
  LarrayRegistered<cudaPclType_X> x;
  LarrayRegistered<cudaPclType_Y> y;
  LarrayRegistered<cudaPclType_Z> z;
  LarrayRegistered<cudaPclType_ID> id;

private:
  // Used only by nonempty loaders and inflows, validated by Collective.
  double chargeSign() const { return chargeOverMass_ < 0. ? -1. : 1.; }
  double domainLength(int a) const {
    return a == 0 ? domainLengthX_ : a == 1 ? domainLengthY_ : domainLengthZ_;
  }

  // ===== Species identity =====
  int speciesNumber_ = 0;
  double chargeOverMass_ = 0.0; // qom
  bool trackParticleID_ = false;

  // ===== Borrowed references (NOT owned, NOT freed) =====
  const CollectiveIO* col_ = nullptr;
  const VirtualTopology3D* vct_ = nullptr;
  const Grid* grid_ = nullptr;
  MPI_Comm mpiComm_ = MPI_COMM_NULL;

  iPic3D::loading::Source source_{};

  // ===== Grid / domain geometry =====
  double invGridSpacingX_ = 0.0; // 1/dx
  double invGridSpacingY_ = 0.0; // 1/dy
  double invGridSpacingZ_ = 0.0; // 1/dz
  double domainLengthX_ = 0.0;   // Lx
  double domainLengthY_ = 0.0;   // Ly
  double domainLengthZ_ = 0.0;   // Lz
  double subdomainXstart_ = 0.0;
  double subdomainXend_ = 0.0;
  double subdomainYstart_ = 0.0;
  double subdomainYend_ = 0.0;
  double subdomainZstart_ = 0.0;
  double subdomainZend_ = 0.0;
  int numCellsX_ = 0; // nxc
  int numCellsY_ = 0; // nyc
  int numCellsZ_ = 0; // nzc

  // ===== Physics / mover parameters (read by moverParameter via friend) =====
  double timeStep_ = 0.0;      // dt
  double speedOfLight_ = 0.0;  // c
  int numMoverIterations_ = 0; // NiterMover

  // ===== Unique particle-ID generator =====
  ParticleIDGeneratorState particleIDGenerator_;
};

// Convenience typedef used by PSKOutput and I/O code.
typedef ParticleSoAHost Particles;

#endif // PARTICLE_SOA_HOST_H
