/**
 * ParticleCommInjection.cpp — MPI particle exchange engine implementation.
 *
 * Particle communication, BC and injection methods, operating on an AoS comm
 * buffer and AoS BlockCommunicator blocks.
 */

#include "ParticleCommInjection.h"
#include "BCparticles.h"
#include "Collective.h"
#include "Grid3DCU.h"
#include "MPIdata.h"
#include "Parameters.h"
#include "Particle.h"
#include "ParticleSoAHost.h"
#include "VCtopology3D.h"
#include "asserts.h"
#include "debug.h"
#include "parallel.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mpi.h>
#include <random>

namespace {

/** Move the particles pcls[start..] for which outside(particle) holds to
 *  the end of the list, keeping the others before them; returns the index
 *  of the first moved particle. */
template <class Outside>
int moveToEnd(vector_SpeciesParticle& pcls, int start, Outside outside) {
  assert(0 <= start);
  int end = pcls.size();
  for (int pidx = end - 1; pidx >= start; pidx--) {
    assert(pidx < end);
    if (outside(pcls[pidx])) {
      --end;
      std::swap(pcls[pidx], pcls[end]);
    }
  }
  return end;
}

} // namespace

// ========================================================================
// Constructor / Destructor
// ========================================================================

ParticleCommInjection::ParticleCommInjection(ParticleSoAHost& hostParticles)
    : hostParticles_(hostParticles) {
  const auto& vct = *hostParticles.getVirtualTopology();
  MPI_Comm_dup(vct.getParticleComm(), &mpiComm_);
  // The message tag of a block is the face it left through: a neighbour's
  // block arrives with the tag of the opposite face, a block this rank
  // sends to itself across a physical face with the tag of that face.
  for (int f = 0; f < kFaces; ++f) {
    const int peer = vct.neighbourP(f);
    send_[f].init(Connection::null2self(peer, f, f, mpiComm_));
    recv_[f].init(Connection::null2self(peer, f ^ 1, f, mpiComm_));
    recv_[f].post_recvs();
  }

  // Seed the open-inflow BC RNG (single-thread, few particles per cycle)
  bcRng_.seed(static_cast<uint64_t>(MPIdata::get_rank()) * 31 +
              static_cast<uint64_t>(hostParticles_.get_species_num()) * 127 +
              9973);
}

ParticleCommInjection::~ParticleCommInjection() { MPI_Comm_free(&mpiComm_); }

// ========================================================================
// Internal helpers
// ========================================================================

inline bool
ParticleCommInjection::sendParticleToAppropriateBuffer(SpeciesParticle& pcl) {
  const auto& h = hostParticles_;
  const int f = BCparticles::departureFace(
      pcl.get_x(), pcl.get_y(), pcl.get_z(), h.subdomainXstart_,
      h.subdomainXend_, h.subdomainYstart_, h.subdomainYend_,
      h.subdomainZstart_, h.subdomainZend_);
  if (f < 0)
    return false;
  send_[f].send(pcl);
  return true;
}

void ParticleCommInjection::flushSend() {
  for (auto& comm : send_)
    comm.send_complete();
}

// A long jump can cross several physical faces before its next MPI hop.
void ParticleCommInjection::applyBCsGlobally(vector_SpeciesParticle& pcls) {
  const auto& h = hostParticles_;
  const auto& topology = *h.getVirtualTopology();
  const unsigned controlled = h.getCollective()->getZeroCurrentOutflowFaces();
  double low[3], high[3];
  for (int a = 0; a < 3; ++a) {
    const bool periodic = topology.particlePeriodic(a);
    low[a] = periodic ? -std::numeric_limits<double>::infinity() : 0.;
    high[a] =
        periodic ? std::numeric_limits<double>::infinity() : h.domainLength(a);
  }
  const auto outside = [&](const SpeciesParticle& p) {
    return p.get_x() < low[0] || p.get_x() > high[0] || p.get_y() < low[1] ||
           p.get_y() > high[1] || p.get_z() < low[2] || p.get_z() > high[2];
  };
  int start = moveToEnd(pcls, 0, outside);
  for (int iteration = 0; start < (int)pcls.size(); ++iteration) {
    for (int f = 0; f < kFaces; ++f) {
      const int a = faceAxis(f);
      if (topology.particlePeriodic(a))
        continue;
      const auto beyondFace = [&](const SpeciesParticle& p) {
        return faceHigh(f) ? p.get_x(a) > high[a] : p.get_x(a) < low[a];
      };
      if ((controlled & (1u << f)) && topology.neighbourP(f) != MPI_PROC_NULL) {
        // Leave these for forwarding to the face owner, before a later
        // face in the same corner can claim them.
        start = moveToEnd(pcls, start, [&](const SpeciesParticle& p) {
          return !beyondFace(p);
        });
      } else {
        applyFaceBC(pcls, moveToEnd(pcls, start, beyondFace), f);
      }
    }
    start = moveToEnd(pcls, start, outside);
    if (iteration >= 100 && start < (int)pcls.size()) {
      dprintf("WARNING: removing %d unrecoverable particles (species %d)",
              (int)pcls.size() - start, h.get_species_num());
      pcls.resize(start);
    }
  }
}

// ========================================================================
// Face boundary of the particles (AoS blocks from BlockCommunicator)
// ========================================================================

void ParticleCommInjection::openInflowVelocity(double vel[3], int axis,
                                               double inward) {
  const double vth[] = {hostParticles_.thermalVelocityX_,
                        hostParticles_.thermalVelocityY_,
                        hostParticles_.thermalVelocityZ_};
  const double c = hostParticles_.speedOfLight_;
  do {
    sample_maxwellian(vel[0], vel[1], vel[2], vth[0], vth[1], vth[2], bcRng_);
    // Rayleigh-distributed normal speed for the flux through a thermal wall.
    vel[axis] =
        inward * vth[axis] * sqrt(-2.0 * log(sample_clopen_u_double(bcRng_)));
  } while (
      !subluminal(vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2], c * c));
}

void ParticleCommInjection::applyFaceBC(vector_SpeciesParticle& pcls, int start,
                                        int f) {
  if (start == (int)pcls.size())
    return;
  const int a = faceAxis(f);
  const bool high = faceHigh(f);
  const double twiceWall = high ? 2 * hostParticles_.domainLength(a) : 0.;
  const int code = hostParticles_.getCollective()->getBcPface(f);
  switch (code) {
  case BCparticles::PERFECT_MIRROR:
    for (int i = start; i < (int)pcls.size(); ++i) {
      auto& p = pcls[i];
      p.set_x(a, twiceWall - p.get_x(a));
      p.set_u(a, -p.get_u(a));
    }
    break;
  case BCparticles::OPEN_INFLOW: {
    const double inward = high ? -1. : 1.;
    for (int i = start; i < (int)pcls.size(); ++i) {
      auto& p = pcls[i];
      double vel[3];
      p.set_x(a, twiceWall - p.get_x(a));
      openInflowVelocity(vel, a, inward);
      p.set_u(vel);
    }
    break;
  }
  case BCparticles::OPEN_OUTFLOW:
    if (hostParticles_.getCollective()->getZeroCurrentOutflowFaces() &
        (1u << f))
      for (int i = start; i < (int)pcls.size(); ++i)
        lostOutflowCharge_ += pcls[i].get_q();
    [[fallthrough]];
  case BCparticles::EXIT:
    pcls.resize(start);
    break;
  default:
    unsupported_value_error(code);
  }
}

/**
 * @brief Send exiting particles from the AoS communication buffer to
 * neighbours.
 *
 * The method iterates the current communication buffer, forwards particles to
 * the appropriate `BlockCommunicator`, and swap-removes the particles that
 * were successfully queued for sending.
 *
 * @return Number of particles removed from the local communication buffer.
 */
int ParticleCommInjection::separateAndSendParticles() {
  for (auto& comm : recv_)
    comm.recv_start();
  for (auto& comm : send_)
    comm.send_start();

  const int numPclsInitially = getCommNOP();
  int currentIndex = 0;

  while (currentIndex < getCommNOP()) {
    SpeciesParticle& pcl = commPcls[currentIndex];

    bool wasSent = sendParticleToAppropriateBuffer(pcl);

    if (__builtin_expect(wasSent, true)) {
      // In the GPU version, all particles in the comm buffer are exiting
      deleteCommParticle(currentIndex);
    } else {
      currentIndex++;
    }
  }

  return numPclsInitially - getCommNOP();
}

int ParticleCommInjection::handleReceivedParticles(bool globalBCs) {
  const auto& vct = *hostParticles_.getVirtualTopology();
  MPI_Request requests[kFaces];
  for (int f = 0; f < kFaces; ++f) {
    recv_[f].recv_start();
    send_[f].send_start();
    requests[f] = recv_[f].get_curr_request();
  }

  int resent = 0;
  for (int remaining = kFaces; remaining > 0;) {
    int f;
    MPI_Status status;
    MPI_Waitany(kFaces, requests, &f, &status);
    if (f == MPI_UNDEFINED)
      eprintf("No active receive before all particle faces finished");

    auto& recv = recv_[f];
    auto& pcls = recv.fetch_received_block(status).fetch_block();
    if (vct.wrapsParticles(f)) {
      const int a = faceAxis(f);
      const double length = hostParticles_.domainLength(a),
                   inverse = 1. / length;
      for (int i = 0; i < (int)pcls.size(); ++i)
        pcls[i].set_x(a, modulo(pcls[i].get_x(a), length, inverse));
    }
    if (globalBCs)
      applyBCsGlobally(pcls);
    else if (vct.neighbourP(f) == MPI_PROC_NULL)
      applyFaceBC(pcls, 0, f);

    for (int i = 0; i < (int)pcls.size(); ++i) {
      if (sendParticleToAppropriateBuffer(pcls[i]))
        ++resent;
      else
        commPcls.push_back(pcls[i]);
    }
    recv.release_received_block();
    requests[f] = recv.get_curr_request();
    if (recv.comm_finished())
      --remaining;
  }
  return resent;
}

/**
 * @brief Iterate particle exchange until no particles remain in transit.
 *
 * The first `minNumIterations` iterations run unconditionally. After that, the
 * method switches to a global-allreduce termination check and stops once every
 * rank reports zero forwarded particles.
 *
 * @param minNumIterations Minimum number of exchange iterations before
 * convergence checks.
 */
double
ParticleCommInjection::recommunicateParticlesUntilDone(int minNumIterations) {
  assert_gt(minNumIterations, 0);
  lostOutflowCharge_ = 0;

  long long numPclsSent;
  for (int iteration = 0; iteration < minNumIterations; iteration++) {
    flushSend();
    numPclsSent = handleReceivedParticles();
  }

  // Apply BCs globally to remaining incoming particles
  flushSend();
  numPclsSent = handleReceivedParticles(true);

  // Continue until global all-reduce confirms no more particles in transit
  long long totalNumPclsSent;
  MPI_Allreduce(&numPclsSent, &totalNumPclsSent, 1, MPI_LONG_LONG, MPI_SUM,
                mpiComm_);

  const auto& vct = *hostParticles_.getVirtualTopology();
  const int commMaxTimes = 2 * (vct.getXLEN() + vct.getYLEN() + vct.getZLEN());
  int commCount = 0;

  while (totalNumPclsSent) {
    if (commCount >= commMaxTimes) {
      dprintf("spec %d particles still uncommunicated:",
              hostParticles_.get_species_num());
      eprintf("failed to finish up particle communication"
              " within %d communications",
              commMaxTimes);
    }
    flushSend();
    numPclsSent = handleReceivedParticles();
    MPI_Allreduce(&numPclsSent, &totalNumPclsSent, 1, MPI_LONG_LONG, MPI_SUM,
                  mpiComm_);
    commCount++;
  }
  return lostOutflowCharge_;
}

/**
 * @brief Append externally generated AoS particles to the communication buffer.
 *
 * @param buffer Pointer to the input AoS particle buffer.
 * @param count Number of particles to append from @p buffer.
 */
void ParticleCommInjection::appendFromAoS(const SpeciesParticle* buffer,
                                          int count) {
  if (count <= 0)
    return;
  const int newTotalNOP = getCommNOP() + count;
  const int padded = roundup_to_multiple(newTotalNOP, DVECWIDTH);
  commPcls.reserve(padded);
  const int oldSize = commPcls.size();
  commPcls.resize(oldSize + count);
  memcpy(commPcls.getList() + oldSize, buffer, count * sizeof(SpeciesParticle));
}

// ======= GPU injection parameters (built once at init) =======

injectionParameter ParticleCommInjection::makeInjectionParameter() const {
  injectionParameter param{};
  const auto& h = hostParticles_;
  if (h.tracksParticleID())
    param.particleIDGenerator = h.getParticleIDGenerator();
  if (h.injectionDensity_ <= 0.)
    return param;

  // Carve each injecting slab from the remaining local interior. This
  // assigns edges and overlapping opposite bands to exactly one face.
  int lo[3] = {1, 1, 1};
  int hi[3] = {h.numCellsX_ - 1, h.numCellsY_ - 1, h.numCellsZ_ - 1};
  for (int f = 0; f < kFaces; ++f) {
    param.pclOffset[f] = param.totalInjected;
    if (!h.getCollective()->isOpenInflowFace(f))
      continue;
    const int a = faceAxis(f);
    int size[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
    size[a] = std::min(size[a],
                       h.getCollective()->localOpenLayerCells(f, *h.getGrid()));
    int first[3] = {lo[0], lo[1], lo[2]};
    if (faceHigh(f)) {
      hi[a] -= size[a];
      first[a] = hi[a];
    } else {
      lo[a] += size[a];
    }
    const int64_t cells = int64_t(size[0]) * size[1] * size[2];
    if (cells > (std::numeric_limits<int>::max() - param.totalInjected) /
                    h.numParticlesPerCell_)
      eprintf("Particle injection exceeds the supported count on this rank");
    param.faces[f] = {first[0], first[1], first[2],
                      size[1],  size[2],  int(cells)};
    param.totalInjected += int(cells) * h.numParticlesPerCell_;
  }
  if (param.totalInjected == 0)
    return param;

  // --- Physics ---
  param.thermalVelX = h.thermalVelocityX_;
  param.thermalVelY = h.thermalVelocityY_;
  param.thermalVelZ = h.thermalVelocityZ_;
  param.driftVelX = h.driftVelocityX_;
  param.driftVelY = h.driftVelocityY_;
  param.driftVelZ = h.driftVelocityZ_;
  param.speedOfLightSq = h.speedOfLight_ * h.speedOfLight_;

  const double FourPI = 16.0 * atan(1.0);
  param.chargePerParticle =
      (h.chargeOverMass_ / fabs(h.chargeOverMass_)) *
      (h.injectionDensity_ / FourPI / h.numParticlesPerCell_) *
      (1.0 / h.inverseVolume_);

  // --- Subcell grid ---
  param.dxPerPcl = h.gridSpacingX_ / h.numPclPerCellX_;
  param.dyPerPcl = h.gridSpacingY_ / h.numPclPerCellY_;
  param.dzPerPcl = h.gridSpacingZ_ / h.numPclPerCellZ_;
  param.numPclPerCellY = h.numPclPerCellY_;
  param.numPclPerCellZ = h.numPclPerCellZ_;
  param.numParticlesPerCell = h.numParticlesPerCell_;

  // --- Domain bounds ---
  param.domainLengthX = h.domainLengthX_;
  param.domainLengthY = h.domainLengthY_;
  param.domainLengthZ = h.domainLengthZ_;

  // --- Global cell indexing (cell corner = global cell * dx; RNG stream) ---
  param.globalCellOffX = h.getGrid()->getCellOffsetX();
  param.globalCellOffY = h.getGrid()->getCellOffsetY();
  param.globalCellOffZ = h.getGrid()->getCellOffsetZ();
  param.globalNumCellsY = h.getCollective()->getNyc();
  param.globalNumCellsZ = h.getCollective()->getNzc();

  param.gridDx = h.gridSpacingX_;
  param.gridDy = h.gridSpacingY_;
  param.gridDz = h.gridSpacingZ_;
  return param;
}
