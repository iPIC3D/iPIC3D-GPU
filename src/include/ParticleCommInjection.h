/**
 * ParticleCommInjection — MPI particle exchange and boundary injection engine.
 *
 * Owns:
 *  - 12 BlockCommunicators (6 send + 6 recv) for MPI AoS block exchange
 *  - AoS comm buffer (expandable pinned vector of SpeciesParticle) for
 *    particles that arrive from neighbour processes or are injected at
 * boundaries
 *
 * Data flow each cycle:
 *  1. GPU compacts exiting particles into AoS → single D→H memcpy into commPcls
 *  2. separateAndSendParticles(): iterates AoS comm buffer, sends via
 * BlockCommunicator
 *  3. recommunicateParticlesUntilDone(): iterative flush/recv/Allreduce loop
 *  4. handleReceivedParticles(): receives AoS blocks, applies BCs, appends
 *     surviving particles to AoS comm buffer
 *  5. GPU injection uses makeInjectionParameter() to append
 *     boundary-injected particles directly into the device SoA
 *  6. Caller reads commPcls for single H→D upload + scatterAoSToSoAKernel
 *
 * No persistent storage of "all" particles — only transient exchange buffer.
 */

#ifndef PARTICLE_COMM_INJECTION_H
#define PARTICLE_COMM_INJECTION_H

#include "BlockCommunicator.h"
#include "Particle.h"
#include "ParticleSoAHost.h"
#include "aligned_vector.h"
#include "cudaTypeDef.cuh"
#include "injectionKernel.cuh"
#include "ipicdefs.h"
#include "ipicfwd.h"
#include "ipicmath.h"
#include <random>

/**
 * @brief MPI particle exchange engine with expandable AoS comm buffer.
 *
 * This class does NOT own the main particle data. It owns a temporary
 * AoS buffer for particles entering/leaving the subdomain and the
 * BlockCommunicators that handle MPI messaging.
 */
class ParticleCommInjection {
public:
  // ===== Construction / Destruction =====

  /**
   * @brief Construct for the species of a ParticleSoAHost, whose species
   * constants and geometry it reads (no copies).
   *
   * @param hostParticles  The main particle container (borrowed reference).
   */
  ParticleCommInjection(ParticleSoAHost& hostParticles);

  ~ParticleCommInjection();

  /** Non-copyable (MPI state). */
  ParticleCommInjection(const ParticleCommInjection&) = delete;
  ParticleCommInjection& operator=(const ParticleCommInjection&) = delete;

  // ===== AoS comm buffer access =====

  /** Number of particles currently in the comm buffer. */
  int getCommNOP() const { return static_cast<int>(commPcls.size()); }

  /** Set logical size of comm buffer; only grows capacity, never shrinks
   *  (avoids expensive pinned-memory realloc every cycle). */
  void prepareCommBufferForNOP(int numParticles) {
    if (numParticles > commPcls.capacity()) {
      const int padded =
          roundup_to_multiple(static_cast<int>(numParticles * 1.5), DVECWIDTH);
      commPcls.reserve(padded);
    }
    commPcls.setSize(numParticles);
  }

  /** Clear the comm buffer (before a new cycle). Capacity is retained. */
  void clearCommBuffer() { commPcls.resize(0); }

  /** Reserve space in the comm buffer (grow-only). */
  void reserveCommBuffer(int capacity) {
    const int padded = roundup_to_multiple(capacity, DVECWIDTH);
    commPcls.reserve(padded);
  }

  // ===== AoS comm buffer pointers (for H↔D transfer) =====

  /** Read-only AoS data pointer (for H→D upload). */
  const SpeciesParticle* getCommPclsData() const {
    return const_cast<vector_SpeciesParticle_registered&>(commPcls).getList();
  }

  /** Mutable AoS data pointer (for D→H download of exiting particles). */
  SpeciesParticle* getCommPclsDataMut() { return commPcls.getList(); }

  /** Direct access to the AoS comm buffer vector. */
  const vector_SpeciesParticle_registered& getCommPclsVec() const {
    return commPcls;
  }
  vector_SpeciesParticle_registered& getCommPclsVec() { return commPcls; }

  // ===== MPI exchange engine =====

  /**
   * @brief Iterate the comm buffer, send exiting particles to neighbours.
   * Removes sent particles from the buffer (swap-remove) and returns the
   * number of particles sent.
   *
   * @return Number of particles sent out of the local comm buffer.
   */
  int separateAndSendParticles();

  /**
   * @brief Iterative MPI exchange until all particles are in correct subdomain.
   * @param minNumIterations  Minimum number of flush/recv iterations.
   * @return Signed charge removed on this rank at selected outflow faces.
   */
  double recommunicateParticlesUntilDone(int minNumIterations = 3);

  // ===== Boundary injection =====

  /** The parameters of the GPU injection kernel for this species, all
   *  constant: built once at init. */
  injectionParameter makeInjectionParameter() const;

  // ===== Append from external AoS (CPU-side: exosphere injection) =====

  /**
   * @brief Append AoS particles to the AoS comm buffer.
   *
   * @param buffer Pointer to the input AoS particle array.
   * @param count Number of particles to append from @p buffer.
   */
  void appendFromAoS(const SpeciesParticle* buffer, int count);

  // ===== AoS comm buffer (pinned host memory) — public for direct D→H memcpy
  // =====

  vector_SpeciesParticle_registered commPcls;

private:
  // --- Internal helpers ---
  void flushSend();
  bool sendParticleToAppropriateBuffer(SpeciesParticle& pcl);
  int handleReceivedParticles(bool globalBCs = false);
  void applyBCsGlobally(vector_SpeciesParticle& pcls);
  /** Apply the particle boundary of face f (Face order; Collective's
   *  bcPface) to pcls[start..], the particles beyond the face. */
  void applyFaceBC(vector_SpeciesParticle& pcls, int start, int f);
  /** Swap-remove particle at index from comm buffer. */
  void deleteCommParticle(int particleIndex) {
    const int lastIndex = getCommNOP() - 1;
    if (particleIndex != lastIndex) {
      commPcls[particleIndex] = commPcls[lastIndex];
    }
    commPcls.pop_back();
  }

  /** Velocity of a particle sent back into the domain by an open-inflow face
   *  normal to axis (0, 1, 2): Maxwellian tangential components, the
   *  flux-weighted normal speed, directed into the domain (inward = +1 on a
   *  left face, -1 on a right face), drawn again until it is below c
   *  (subluminal).  A fallback: the mover deletes the
   *  particles before they reach such a face (the open-inflow layers of
   *  prepareDepartureArray). */
  void openInflowVelocity(double vel[3], int axis, double inward);

  const ParticleSoAHost& hostParticles_;
  double lostOutflowCharge_ = 0; // reset for each exchange
  MPI_Comm mpiComm_;
  BlockCommunicator<SpeciesParticle> send_[kFaces], recv_[kFaces];

  // --- RNG of the open-inflow BC (single-thread, few particles) ---
  std::mt19937_64 bcRng_;
};

#endif // PARTICLE_COMM_INJECTION_H
