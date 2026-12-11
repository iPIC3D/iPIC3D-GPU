/**
 * ParticleSoAHost.cpp — SoA host container implementation: particle
 * initialisation, diagnostics, sorting and AoS append.
 */

#include "ParticleSoAHost.h"
#include "Collective.h"
#include "EMfields3D.h"
#include "Grid3DCU.h"
#include "Larray.h"
#include "MPIdata.h"
#include "Particle.h"
#include "VCtopology3D.h"
#include "asserts.h"
#include "errors.h"
#include "ompdefs.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>

using std::cout;
using std::endl;

// ========================================================================
// Constructor
// ========================================================================

ParticleSoAHost::ParticleSoAHost(int speciesNum, CollectiveIO* col,
                                 VirtualTopology3D* vct, Grid* grid)
    : speciesNumber_(speciesNum), col_(col), vct_(vct), grid_(grid),
      mpiComm_(vct->getParticleComm()) {
  // --- Species identity ---
  isTestParticle_ = (speciesNum >= col->getNs());
  trackParticleID_ = col->getTrackParticleID(speciesNum);
  chargeOverMass_ = col->getQOM(speciesNum);
  numParticlesPerCell_ = col->getNpcel(speciesNum);
  numPclPerCellX_ = col->getNpcelx(speciesNum);
  numPclPerCellY_ = col->getNpcely(speciesNum);
  numPclPerCellZ_ = col->getNpcelz(speciesNum);

  if (!isTestParticle_) {
    thermalVelocityX_ = col->getUth(speciesNum);
    thermalVelocityY_ = col->getVth(speciesNum);
    thermalVelocityZ_ = col->getWth(speciesNum);
    driftVelocityX_ = col->getU0(speciesNum);
    driftVelocityY_ = col->getV0(speciesNum);
    driftVelocityZ_ = col->getW0(speciesNum);
    injectionDensity_ = col->getRHOinject(speciesNum);
  } else {
    pitchAngle_ = col->getPitchAngle(speciesNum - col->getNs());
    energy_ = col->getEnergy(speciesNum - col->getNs());
  }

  // --- Time step and physics ---
  timeStep_ = col->getDt();
  speedOfLight_ = col->getC();
  numMoverIterations_ = col->getNiterMover();
  reconThickness_ = col->getDelta();

  // --- Domain geometry ---
  domainLengthX_ = col->getLx();
  domainLengthY_ = col->getLy();
  domainLengthZ_ = col->getLz();

  gridSpacingX_ = grid->getDX();
  gridSpacingY_ = grid->getDY();
  gridSpacingZ_ = grid->getDZ();
  invGridSpacingX_ = 1.0 / gridSpacingX_;
  invGridSpacingY_ = 1.0 / gridSpacingY_;
  invGridSpacingZ_ = 1.0 / gridSpacingZ_;

  subdomainXstart_ = grid->getXstart();
  subdomainXend_ = grid->getXend();
  subdomainYstart_ = grid->getYstart();
  subdomainYend_ = grid->getYend();
  subdomainZstart_ = grid->getZstart();
  subdomainZend_ = grid->getZend();

  numNodesX_ = grid->getNXN();
  numNodesY_ = grid->getNYN();
  numNodesZ_ = grid->getNZN();
  numCellsX_ = grid->getNXC();
  numCellsY_ = grid->getNYC();
  numCellsZ_ = grid->getNZC();
  inverseVolume_ = grid->getInvVOL();

  // --- Particle ID generator ---
  if (trackParticleID_) {
    particleIDGenerator_.initialize(vct_->getCartesian_rank(),
                                    vct_->getNprocs(), speciesNumber_,
                                    col_->getNs() + col_->getNsTestPart());
  }

  // --- Sorting arrays ---
  numParticlesInBucket_ = new array3_int(numCellsX_, numCellsY_, numCellsZ_);
  numParticlesInBucketNow_ = new array3_int(numCellsX_, numCellsY_, numCellsZ_);
  bucketOffset_ = new array3_int(numCellsX_, numCellsY_, numCellsZ_);
}

// ======= Destruction =======

ParticleSoAHost::~ParticleSoAHost() {
  delete numParticlesInBucket_;
  delete numParticlesInBucketNow_;
  delete bucketOffset_;
}

// ======= Particle generation =======

uint64_t ParticleSoAHost::loadingSeed(int i, int j, int k) const {
  // the key: the global cell, with the species above all cells
  const uint64_t gi = grid_->getCellOffsetX() + i - 1,
                 gj = grid_->getCellOffsetY() + j - 1,
                 gk = grid_->getCellOffsetZ() + k - 1;
  uint64_t z =
      (((uint64_t)speciesNumber_ * col_->getNxc() + gi) * col_->getNyc() + gj) *
          col_->getNzc() +
      gk;
  // SplitMix64 (Steele, Lea & Flood 2014): a bijection that spreads
  // neighbouring keys over all 64 bits
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

void ParticleSoAHost::requireSubluminalDrift(double maxDriftSq,
                                             const double* pos) const {
  int rank;
  MPI_Comm_rank(mpiComm_, &rank);
  struct {
    double speedSq;
    int rank;
  } local{maxDriftSq, rank}, global;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE_INT, MPI_MAXLOC, mpiComm_);
  if (subluminal(global.speedSq, speedOfLight_ * speedOfLight_))
    return;
  if (rank == global.rank) {
    const double speedOverC = std::sqrt(global.speedSq) / speedOfLight_;
    if (pos)
      printf("ERROR: species %d: the initial state needs a drift speed of "
             "%g c at (%g, %g, %g); a drift must stay below c\n",
             speciesNumber_, speedOverC, pos[0], pos[1], pos[2]);
    else
      printf("ERROR: species %d: the drift (u0, v0, w0) has the speed %g c; "
             "a drift must stay below c\n",
             speciesNumber_, speedOverC);
    fflush(stdout);
  }
  MPI_Barrier(mpiComm_);
  MPIdata::exit(1);
}

/**
 * @brief Populate the species with the default Maxwellian initialization.
 *
 * @param EMf Field object used to sample equilibrium density.
 */
void ParticleSoAHost::maxwellian(Field* EMf) {
  assert_eq(getNOP(), 0);
  requireSubluminalDrift();

  const int nxr = numCellsX_ - 2;
  const int nyr = numCellsY_ - 2;
  const int nzr = numCellsZ_ - 2;
  const int nop = nxr * nyr * nzr * numParticlesPerCell_;
  const auto baseSequence =
      trackParticleID_ ? particleIDGenerator_.reserveHostSequenceBlock(nop)
                       : ParticleIDGenerator::counter_type{0};
  const double chargeFactor = (chargeOverMass_ / fabs(chargeOverMass_)) *
                              grid_->getVOL() / numParticlesPerCell_;

  prepareSoAForNOP(nop);

#pragma omp parallel
  {
    std::mt19937_64 rng; // seeded per cell (loadingSeed)

#pragma omp for collapse(3) schedule(static)
    for (int i = 1; i < numCellsX_ - 1; ++i)
      for (int j = 1; j < numCellsY_ - 1; ++j)
        for (int k = 1; k < numCellsZ_ - 1; ++k) {
          rng.seed(loadingSeed(i, j, k));
          const int cellIdx = ((i - 1) * nyr + (j - 1)) * nzr + (k - 1);
          const int idxBase = cellIdx * numParticlesPerCell_;
          const double chargePerParticle =
              chargeFactor * EMf->getRHOcs(i, j, k, speciesNumber_);

          for (int ii = 0; ii < numPclPerCellX_; ++ii)
            for (int jj = 0; jj < numPclPerCellY_; ++jj)
              for (int kk = 0; kk < numPclPerCellZ_; ++kk) {
                const int subIdx =
                    (ii * numPclPerCellY_ + jj) * numPclPerCellZ_ + kk;
                const int idx = idxBase + subIdx;

                double velX, velY, velZ;
                sample_subluminal_maxwellian(
                    velX, velY, velZ, thermalVelocityX_, thermalVelocityY_,
                    thermalVelocityZ_, driftVelocityX_, driftVelocityY_,
                    driftVelocityZ_, speedOfLight_, rng);

                u[idx] = velX;
                v[idx] = velY;
                w[idx] = velZ;
                q[idx] = chargePerParticle;
                x[idx] = (ii + .5) * (gridSpacingX_ / numPclPerCellX_) +
                         grid_->getXN(i, j, k);
                y[idx] = (jj + .5) * (gridSpacingY_ / numPclPerCellY_) +
                         grid_->getYN(i, j, k);
                z[idx] = (kk + .5) * (gridSpacingZ_ / numPclPerCellZ_) +
                         grid_->getZN(i, j, k);
                if (trackParticleID_)
                  id[idx] =
                      particleIDGenerator_.idFromSequence(baseSequence + idx);
              }
        }
  }
}

namespace {
/** Node values of field f at the 8 nodes of cell (i, j, k):
 *  c[a][b][d] = f(i + a, j + b, k + d). */
void cellNodeValues(const const_arr3_double& f, int i, int j, int k,
                    double c[2][2][2]) {
  for (int a = 0; a < 2; a++)
    for (int b = 0; b < 2; b++)
      for (int d = 0; d < 2; d++)
        c[a][b][d] = f.get(i + a, j + b, k + d);
}

/** Trilinear interpolation of the 8 node values c of a cell at the
 *  fractional position (fx, fy, fz) in [0, 1]^3 within the cell. */
inline double trilinear(const double c[2][2][2], double fx, double fy,
                        double fz) {
  const double gx = 1.0 - fx, gy = 1.0 - fy, gz = 1.0 - fz;
  return gx * (gy * (gz * c[0][0][0] + fz * c[0][0][1]) +
               fy * (gz * c[0][1][0] + fz * c[0][1][1])) +
         fx * (gy * (gz * c[1][0][0] + fz * c[1][0][1]) +
               fy * (gz * c[1][1][0] + fz * c[1][1][1]));
}
} // namespace

/**
 * @brief Populate with a Maxwellian whose drift is the local drift of the
 * species currents set by the field initialisation.
 *
 * The drift of each particle is J_s / (sign(q) rho_s), with rho_s and J_s
 * interpolated trilinearly from the 8 nodes of its cell to its position.
 * With varyingThermal, the thermal speed is sqrt(p_ii,s / rho_s), with the
 * thermal pressure p_ii,s = rho_s vth_i^2 interpolated the same way;
 * otherwise it is the species uth/vth/wth.  The run stops when a drift
 * reaches c (requireSubluminalDrift).
 *
 * @param EMf Field object providing the species density, current and, with
 * varyingThermal, pressure.
 * @param varyingThermal Take the thermal speed from the species pressure.
 */
void ParticleSoAHost::maxwellianFromSpeciesCurrents(Field* EMf,
                                                    bool varyingThermal) {
  assert_eq(getNOP(), 0);

  const int nxr = numCellsX_ - 2;
  const int nyr = numCellsY_ - 2;
  const int nzr = numCellsZ_ - 2;
  const int nop = nxr * nyr * nzr * numParticlesPerCell_;
  const auto baseSequence =
      trackParticleID_ ? particleIDGenerator_.reserveHostSequenceBlock(nop)
                       : ParticleIDGenerator::counter_type{0};
  const double chargeSign = chargeOverMass_ / fabs(chargeOverMass_);
  const double chargeFactor =
      chargeSign * grid_->getVOL() / numParticlesPerCell_;

  // The field initialisation (initSpeciesCurrents for GEMHarris and
  // ForceFree, initNullPoints, initTaylorGreen) stores J_s in the field
  // convention, with unsigned rhons.  The moment kernel deposits
  // sign(q)*rhons*v, so the drift is J_s / (sign(q)*rhons).
  const int s = speciesNumber_;
  const arr3_double rho = EMf->getRHOns(s);
  const arr3_double jx = EMf->getJxs(s), jy = EMf->getJys(s),
                    jz = EMf->getJzs(s);
  const arr3_double pxx = EMf->getpXXsn(s), pyy = EMf->getpYYsn(s),
                    pzz = EMf->getpZZsn(s);

  prepareSoAForNOP(nop);

  const double cSq = speedOfLight_ * speedOfLight_;
  double maxDriftSq = 0.0, maxDriftPos[3] = {};
#pragma omp parallel
  {
    std::mt19937_64 rng; // seeded per cell (loadingSeed)
    double threadMaxSq = 0.0, threadPos[3] = {};

#pragma omp for collapse(3) schedule(static)
    for (int i = 1; i < numCellsX_ - 1; i++)
      for (int j = 1; j < numCellsY_ - 1; j++)
        for (int k = 1; k < numCellsZ_ - 1; k++) {
          rng.seed(loadingSeed(i, j, k));
          const int cellIdx = ((i - 1) * nyr + (j - 1)) * nzr + (k - 1);
          const int idxBase = cellIdx * numParticlesPerCell_;
          const double chargePerParticle =
              chargeFactor * EMf->getRHOcs(i, j, k, s);

          double cRho[2][2][2], cJx[2][2][2], cJy[2][2][2], cJz[2][2][2];
          double cPxx[2][2][2], cPyy[2][2][2], cPzz[2][2][2];
          cellNodeValues(rho, i, j, k, cRho);
          cellNodeValues(jx, i, j, k, cJx);
          cellNodeValues(jy, i, j, k, cJy);
          cellNodeValues(jz, i, j, k, cJz);
          if (varyingThermal) {
            cellNodeValues(pxx, i, j, k, cPxx);
            cellNodeValues(pyy, i, j, k, cPyy);
            cellNodeValues(pzz, i, j, k, cPzz);
          }

          for (int ii = 0; ii < numPclPerCellX_; ++ii)
            for (int jj = 0; jj < numPclPerCellY_; ++jj)
              for (int kk = 0; kk < numPclPerCellZ_; ++kk) {
                const int subIdx =
                    (ii * numPclPerCellY_ + jj) * numPclPerCellZ_ + kk;
                const int idx = idxBase + subIdx;

                const double fx = (ii + .5) / numPclPerCellX_;
                const double fy = (jj + .5) / numPclPerCellY_;
                const double fz = (kk + .5) / numPclPerCellZ_;
                const double rhoP = trilinear(cRho, fx, fy, fz);
                const double signedRho = chargeSign * rhoP;
                // no current, no drift (also at rho = 0: an empty species);
                // a current at rho = 0 is an infinite drift, which
                // requireSubluminalDrift refuses
                const auto driftOf = [signedRho](double j) {
                  return j == 0.0 ? 0.0 : j / signedRho;
                };
                const double driftX = driftOf(trilinear(cJx, fx, fy, fz));
                const double driftY = driftOf(trilinear(cJy, fx, fy, fz));
                const double driftZ = driftOf(trilinear(cJz, fx, fy, fz));

                x[idx] = (ii + .5) * (gridSpacingX_ / numPclPerCellX_) +
                         grid_->getXN(i, j, k);
                y[idx] = (jj + .5) * (gridSpacingY_ / numPclPerCellY_) +
                         grid_->getYN(i, j, k);
                z[idx] = (kk + .5) * (gridSpacingZ_ / numPclPerCellZ_) +
                         grid_->getZN(i, j, k);
                const double driftSq =
                    driftX * driftX + driftY * driftY + driftZ * driftZ;
                if (!subluminal(driftSq, cSq)) {
                  // Skip the draw so every rank reaches the collective error
                  // report, even when a cold distribution has no valid draw.
                  const double invalidSq =
                      std::isnan(driftSq)
                          ? std::numeric_limits<double>::infinity()
                          : driftSq;
                  if (invalidSq > threadMaxSq) {
                    threadMaxSq = invalidSq;
                    threadPos[0] = x[idx];
                    threadPos[1] = y[idx];
                    threadPos[2] = z[idx];
                  }
                  continue;
                }

                double vthX = thermalVelocityX_, vthY = thermalVelocityY_,
                       vthZ = thermalVelocityZ_;
                if (varyingThermal && rhoP > 0.0) { // p**sn = rho vth^2
                  vthX = sqrt(trilinear(cPxx, fx, fy, fz) / rhoP);
                  vthY = sqrt(trilinear(cPyy, fx, fy, fz) / rhoP);
                  vthZ = sqrt(trilinear(cPzz, fx, fy, fz) / rhoP);
                }

                double velX, velY, velZ;
                sample_subluminal_maxwellian(velX, velY, velZ, vthX, vthY, vthZ,
                                             driftX, driftY, driftZ,
                                             speedOfLight_, rng);

                u[idx] = velX;
                v[idx] = velY;
                w[idx] = velZ;
                q[idx] = chargePerParticle;
                if (trackParticleID_)
                  id[idx] =
                      particleIDGenerator_.idFromSequence(baseSequence + idx);
              }
        }
#pragma omp critical
    if (threadMaxSq > maxDriftSq) {
      maxDriftSq = threadMaxSq;
      std::copy(threadPos, threadPos + 3, maxDriftPos);
    }
  }
  requireSubluminalDrift(maxDriftSq, maxDriftPos);
}

/**
 * @brief Populate the double-Harris configuration.
 *
 * @param EMf Field object used to sample equilibrium density.
 */
void ParticleSoAHost::maxwellianDoubleHarris(Field* EMf) {
  assert_eq(getNOP(), 0);
  requireSubluminalDrift();

  const int nxr = numCellsX_ - 2;
  const int nyr = numCellsY_ - 2;
  const int nzr = numCellsZ_ - 2;
  const int nop = nxr * nyr * nzr * numParticlesPerCell_;
  const auto baseSequence =
      trackParticleID_ ? particleIDGenerator_.reserveHostSequenceBlock(nop)
                       : ParticleIDGenerator::counter_type{0};
  const double chargeFactor = (chargeOverMass_ / fabs(chargeOverMass_)) *
                              grid_->getVOL() / numParticlesPerCell_;
  const double domainYUpper = domainLengthY_ / 2.0;

  prepareSoAForNOP(nop);

#pragma omp parallel
  {
    std::mt19937_64 rng; // seeded per cell (loadingSeed)

#pragma omp for collapse(3) schedule(static)
    for (int i = 1; i < numCellsX_ - 1; i++)
      for (int j = 1; j < numCellsY_ - 1; j++)
        for (int k = 1; k < numCellsZ_ - 1; k++) {
          rng.seed(loadingSeed(i, j, k));
          const int cellIdx = ((i - 1) * nyr + (j - 1)) * nzr + (k - 1);
          const int idxBase = cellIdx * numParticlesPerCell_;
          const double chargePerParticle =
              chargeFactor * EMf->getRHOcs(i, j, k, speciesNumber_);

          for (int ii = 0; ii < numPclPerCellX_; ++ii)
            for (int jj = 0; jj < numPclPerCellY_; ++jj)
              for (int kk = 0; kk < numPclPerCellZ_; ++kk) {
                const int subIdx =
                    (ii * numPclPerCellY_ + jj) * numPclPerCellZ_ + kk;
                const int idx = idxBase + subIdx;

                const double posX =
                    (ii + .5) * (gridSpacingX_ / numPclPerCellX_) +
                    grid_->getXN(i, j, k);
                const double posY =
                    (jj + .5) * (gridSpacingY_ / numPclPerCellY_) +
                    grid_->getYN(i, j, k);
                const double posZ =
                    (kk + .5) * (gridSpacingZ_ / numPclPerCellZ_) +
                    grid_->getZN(i, j, k);

                // the upper sheet carries the opposite current
                const double driftZ =
                    posY > domainYUpper ? -driftVelocityZ_ : driftVelocityZ_;
                double velX, velY, velZ;
                sample_subluminal_maxwellian(
                    velX, velY, velZ, thermalVelocityX_, thermalVelocityY_,
                    thermalVelocityZ_, driftVelocityX_, driftVelocityY_, driftZ,
                    speedOfLight_, rng);

                u[idx] = velX;
                v[idx] = velY;
                w[idx] = velZ;
                q[idx] = chargePerParticle;
                x[idx] = posX;
                y[idx] = posY;
                z[idx] = posZ;
                if (trackParticleID_)
                  id[idx] =
                      particleIDGenerator_.idFromSequence(baseSequence + idx);
              }
        }
  }
}

/**
 * @brief Populate the hump-perturbation configuration.
 *
 * @param EMf Field object used to sample equilibrium density.
 */
void ParticleSoAHost::maxwellianHumpPerturbation(Field* EMf) {
  assert_eq(getNOP(), 0);
  requireSubluminalDrift();

  const int nxr = numCellsX_ - 2;
  const int nyr = numCellsY_ - 2;
  const int nzr = numCellsZ_ - 2;
  const int nop = nxr * nyr * nzr * numParticlesPerCell_;
  const auto baseSequence =
      trackParticleID_ ? particleIDGenerator_.reserveHostSequenceBlock(nop)
                       : ParticleIDGenerator::counter_type{0};
  const double chargeFactor = (chargeOverMass_ / fabs(chargeOverMass_)) *
                              grid_->getVOL() / numParticlesPerCell_;

  prepareSoAForNOP(nop);

#pragma omp parallel
  {
    std::mt19937_64 rng; // seeded per cell (loadingSeed)

#pragma omp for collapse(3) schedule(static)
    for (int i = 1; i < numCellsX_ - 1; i++)
      for (int j = 1; j < numCellsY_ - 1; j++)
        for (int k = 1; k < numCellsZ_ - 1; k++) {
          rng.seed(loadingSeed(i, j, k));
          const int cellIdx = ((i - 1) * nyr + (j - 1)) * nzr + (k - 1);
          const int idxBase = cellIdx * numParticlesPerCell_;
          const double chargePerParticle =
              chargeFactor * EMf->getRHOcs(i, j, k, speciesNumber_);

          for (int ii = 0; ii < numPclPerCellX_; ++ii)
            for (int jj = 0; jj < numPclPerCellY_; ++jj)
              for (int kk = 0; kk < numPclPerCellZ_; ++kk) {
                const int subIdx =
                    (ii * numPclPerCellY_ + jj) * numPclPerCellZ_ + kk;
                const int idx = idxBase + subIdx;

                const double posX =
                    (ii + .5) * (gridSpacingX_ / numPclPerCellX_) +
                    grid_->getXN(i, j, k);
                const double posY =
                    (jj + .5) * (gridSpacingY_ / numPclPerCellY_) +
                    grid_->getYN(i, j, k);
                const double posZ =
                    (kk + .5) * (gridSpacingZ_ / numPclPerCellZ_) +
                    grid_->getZN(i, j, k);

                double velX, velY, velZ;
                sample_subluminal_maxwellian(
                    velX, velY, velZ, thermalVelocityX_, thermalVelocityY_,
                    thermalVelocityZ_, driftVelocityX_, driftVelocityY_,
                    driftVelocityZ_, speedOfLight_, rng);

                u[idx] = velX;
                v[idx] = velY;
                w[idx] = velZ;
                q[idx] = chargePerParticle;
                x[idx] = posX;
                y[idx] = posY;
                z[idx] = posZ;
                if (trackParticleID_)
                  id[idx] =
                      particleIDGenerator_.idFromSequence(baseSequence + idx);
              }
        }
  }
}

/**
 * @brief Initialize test particles from pitch angle and energy.
 *
 * @param EMf Field object providing the species-0 density for the particle
 * charge (B is assumed along z).
 */
void ParticleSoAHost::pitch_angle_energy(Field* EMf) {
  assert_eq(getNOP(), 0);

  const int nxr = numCellsX_ - 2;
  const int nyr = numCellsY_ - 2;
  const int nzr = numCellsZ_ - 2;
  const int nop = nxr * nyr * nzr * numParticlesPerCell_;
  const auto baseSequence =
      trackParticleID_ ? particleIDGenerator_.reserveHostSequenceBlock(nop)
                       : ParticleIDGenerator::counter_type{0};
  const double chargeFactor = (chargeOverMass_ / fabs(chargeOverMass_)) *
                              grid_->getVOL() / numParticlesPerCell_;

  prepareSoAForNOP(nop);

#pragma omp parallel
  {
    std::mt19937_64 rng; // seeded per cell (loadingSeed)

#pragma omp for collapse(3) schedule(static)
    for (int i = 1; i < numCellsX_ - 1; i++)
      for (int j = 1; j < numCellsY_ - 1; j++)
        for (int k = 1; k < numCellsZ_ - 1; k++) {
          rng.seed(loadingSeed(i, j, k));
          const int cellIdx = ((i - 1) * nyr + (j - 1)) * nzr + (k - 1);
          const int idxBase = cellIdx * numParticlesPerCell_;
          // charge following electron (species 0)
          const double chargePerParticle =
              chargeFactor * EMf->getRHOcs(i, j, k, 0);

          for (int ii = 0; ii < numPclPerCellX_; ii++)
            for (int jj = 0; jj < numPclPerCellY_; jj++)
              for (int kk = 0; kk < numPclPerCellZ_; kk++) {
                const int subIdx =
                    (ii * numPclPerCellY_ + jj) * numPclPerCellZ_ + kk;
                const int idx = idxBase + subIdx;

                // velocity — assumes B is along z.  energy_ is the kinetic
                // energy in units of m c^2: gamma = 1 + energy_ and
                // |v| = c sqrt(1 - 1 / gamma^2)
                const double gamma = 1.0 + energy_;
                const double speed =
                    speedOfLight_ * sqrt(1.0 - 1.0 / (gamma * gamma));
                const double parallelVelocity = speed * cos(pitchAngle_);
                const double perpVelocity = speed * sin(pitchAngle_);
                const double gyroPhase = 2 * M_PI * sample_u_double(rng);
                const double velX = perpVelocity * cos(gyroPhase);
                const double velY = perpVelocity * sin(gyroPhase);

                u[idx] = velX;
                v[idx] = velY;
                w[idx] = parallelVelocity;
                q[idx] = chargePerParticle;
                x[idx] = (ii + .5) * (gridSpacingX_ / numPclPerCellX_) +
                         grid_->getXN(i, j, k);
                y[idx] = (jj + .5) * (gridSpacingY_ / numPclPerCellY_) +
                         grid_->getYN(i, j, k);
                z[idx] = (kk + .5) * (gridSpacingZ_ / numPclPerCellZ_) +
                         grid_->getZN(i, j, k);
                if (trackParticleID_)
                  id[idx] =
                      particleIDGenerator_.idFromSequence(baseSequence + idx);
              }
        }
  }

  if (vct_->getCartesian_rank() == 0) {
    cout << "------------------------------------------" << endl;
    cout << "Initialize Test Particle " << speciesNumber_
         << " with pitch angle " << pitchAngle_ << ", energy " << energy_
         << ", qom " << chargeOverMass_ << ", npcel " << nop << endl;
    cout << "------------------------------------------" << endl;
  }
}

/**
 * @brief Load this species from the restart file into the host SoA arrays.
 */
void ParticleSoAHost::restartLoad() {
  col_->read_particles_restart(vct_, speciesNumber_, u, v, w, q, x, y, z, id);
  if (!trackParticleID_) {
    id.clear();
    return;
  }

  const int nop = getNOP();
  if (static_cast<int>(id.size()) != nop) {
    const int oldSize = id.size();
    id.resize(nop);
    for (int i = oldSize; i < nop; ++i) {
      id[i] = PARTICLE_ID_INVALID;
    }
  }

  particleIDGenerator_.seedFromExistingIDs(nop > 0 ? id.getList() : nullptr,
                                           nop, mpiComm_);
  for (int i = 0; i < nop; ++i) {
    if (id[i] == PARTICLE_ID_INVALID) {
      id[i] = particleIDGenerator_.generateHostID();
    }
  }
}

// ======= Diagnostics =======

ParticleSoAHost::KineticSums ParticleSoAHost::getLocalKinetic() const {
  const int numParticles = getNOP();
  if (numParticles == 0)
    return {};
  double ke = 0.0, px = 0.0, py = 0.0, pz = 0.0;
  const double invC2 = 1.0 / (speedOfLight_ * speedOfLight_);
  const bool relativistic = col_->hasPlanet();
#pragma omp parallel for reduction(+ : ke, px, py, pz)
  for (int idx = 0; idx < numParticles; idx++) {
    const double velX = u[idx], velY = v[idx], velZ = w[idx];
    const double mass = q[idx] / chargeOverMass_;
    const double v2 = velX * velX + velY * velY + velZ * velZ;
    // (gamma - 1) m c^2 = gamma^2 / (gamma + 1) m v^2, free of the
    // cancellation of gamma - 1 at small v
    double gamma = 1.0, keFactor = 0.5;
    if (relativistic) {
      if (!(v2 * invC2 < 1.0))
        continue;
      gamma = 1.0 / std::sqrt(1.0 - v2 * invC2);
      keFactor = gamma * gamma / (gamma + 1.0);
    }
    ke += keFactor * mass * v2;
    px += gamma * mass * velX;
    py += gamma * mass * velY;
    pz += gamma * mass * velZ;
  }
  KineticSums local;
  local.energy = ke;
  local.momentum[0] = px;
  local.momentum[1] = py;
  local.momentum[2] = pz;
  return local;
}

/**
 * @brief Compute the MPI-reduced maximum particle speed for this species.
 */
double ParticleSoAHost::getMaxVelocity() const {
  double localMaxVel = 0.0;
  const int numParticles = getNOP();
#pragma omp parallel for reduction(max : localMaxVel)
  for (int idx = 0; idx < numParticles; idx++) {
    const double velX = u[idx], velY = v[idx], velZ = w[idx];
    localMaxVel =
        std::max(localMaxVel, sqrt(velX * velX + velY * velY + velZ * velZ));
  }
  double globalMaxVel = 0.0;
  MPI_Allreduce(&localMaxVel, &globalMaxVel, 1, MPI_DOUBLE, MPI_MAX, mpiComm_);
  return globalMaxVel;
}

/**
 * @brief Compute an MPI-reduced speed histogram for this species.
 *
 * The caller owns the returned histogram buffer.
 *
 * @param numBins Number of histogram bins.
 * @param maxVelocity Maximum speed represented by the histogram.
 * @return Newly allocated histogram buffer owned by the caller.
 */
long long* ParticleSoAHost::getVelocityDistribution(int numBins,
                                                    double maxVelocity) const {
  long long* histogram = new long long[numBins];
  for (int bin = 0; bin < numBins; bin++)
    histogram[bin] = 0;

  const double binWidth = maxVelocity / numBins;
  const int numParticles = getNOP();

#pragma omp parallel
  {
    long long* localHistogram = new long long[numBins]();
#pragma omp for nowait
    for (int idx = 0; idx < numParticles; idx++) {
      const double velX = u[idx], velY = v[idx], velZ = w[idx];
      const double speed = sqrt(velX * velX + velY * velY + velZ * velZ);
      int bin = static_cast<int>(floor(speed / binWidth));
      if (bin >= numBins)
        localHistogram[numBins - 1] += 1;
      else
        localHistogram[bin] += 1;
    }
#pragma omp critical
    {
      for (int bin = 0; bin < numBins; bin++)
        histogram[bin] += localHistogram[bin];
    }
    delete[] localHistogram;
  }
  MPI_Allreduce(MPI_IN_PLACE, histogram, numBins, MPI_LONG_LONG, MPI_SUM,
                mpiComm_);
  return histogram;
}

// ======= Cell-sorted reorder =======

/**
 * @brief Reorder particles by cell index using a serial counting sort.
 */
void ParticleSoAHost::sort_particles_serial() {
  const int numParticles = getNOP();
  if (numParticles == 0)
    return;

  Larray<double> uSorted(numParticles), vSorted(numParticles),
      wSorted(numParticles), qSorted(numParticles);
  Larray<double> xSorted(numParticles), ySorted(numParticles),
      zSorted(numParticles);
  Larray<cudaPclType_ID> idSorted;
  uSorted.resize(numParticles);
  vSorted.resize(numParticles);
  wSorted.resize(numParticles);
  qSorted.resize(numParticles);
  xSorted.resize(numParticles);
  ySorted.resize(numParticles);
  zSorted.resize(numParticles);
  if (trackParticleID_)
    idSorted.resize(numParticles);

  numParticlesInBucket_->setall(0);

  // Pass 1: count particles per cell
  for (int pidx = 0; pidx < numParticles; pidx++) {
    int cellX, cellY, cellZ;
    grid_->get_safe_cell_coordinates(cellX, cellY, cellZ, x[pidx], y[pidx],
                                     z[pidx]);
    (*numParticlesInBucket_)[cellX][cellY][cellZ]++;
  }

  // Prefix sum → bucket offsets
  int accumulator = 0;
  for (int cellX = 0; cellX < numCellsX_; cellX++)
    for (int cellY = 0; cellY < numCellsY_; cellY++)
      for (int cellZ = 0; cellZ < numCellsZ_; cellZ++) {
        (*bucketOffset_)[cellX][cellY][cellZ] = accumulator;
        accumulator += (*numParticlesInBucket_)[cellX][cellY][cellZ];
      }
  assert(accumulator == numParticles);

  numParticlesInBucketNow_->setall(0);

  // Pass 2: scatter into sorted order
  for (int pidx = 0; pidx < numParticles; pidx++) {
    int cellX, cellY, cellZ;
    grid_->get_safe_cell_coordinates(cellX, cellY, cellZ, x[pidx], y[pidx],
                                     z[pidx]);
    const int destIndex = (*bucketOffset_)[cellX][cellY][cellZ] +
                          (*numParticlesInBucketNow_)[cellX][cellY][cellZ]++;
    uSorted[destIndex] = u[pidx];
    vSorted[destIndex] = v[pidx];
    wSorted[destIndex] = w[pidx];
    qSorted[destIndex] = q[pidx];
    xSorted[destIndex] = x[pidx];
    ySorted[destIndex] = y[pidx];
    zSorted[destIndex] = z[pidx];
    if (trackParticleID_)
      idSorted[destIndex] = id[pidx];
  }

  u.swap(uSorted);
  v.swap(vSorted);
  w.swap(wSorted);
  q.swap(qSorted);
  x.swap(xSorted);
  y.swap(ySorted);
  z.swap(zSorted);
  if (trackParticleID_)
    id.swap(idSorted);
}

void ParticleSoAHost::sort_particles_parallel(int* cellCount, int* cellOffset) {
  const int numParticles = getNOP();
  if (numParticles == 0)
    return;
  assert(grid_ && "sort_particles_parallel requires a grid pointer");

  const int totalCells = numCellsX_ * numCellsY_ * numCellsZ_;
  const int numThreads = omp_get_max_threads();

  Larray<double> uSorted(numParticles), vSorted(numParticles),
      wSorted(numParticles), qSorted(numParticles);
  Larray<double> xSorted(numParticles), ySorted(numParticles),
      zSorted(numParticles);
  Larray<cudaPclType_ID> idSorted;
  uSorted.resize(numParticles);
  vSorted.resize(numParticles);
  wSorted.resize(numParticles);
  qSorted.resize(numParticles);
  xSorted.resize(numParticles);
  ySorted.resize(numParticles);
  zSorted.resize(numParticles);
  if (trackParticleID_)
    idSorted.resize(numParticles);

  std::vector<std::vector<int>> threadLocalCounts(
      numThreads, std::vector<int>(totalCells, 0));
  std::vector<std::vector<int>> threadLocalOffsets(
      numThreads, std::vector<int>(totalCells, 0));

  std::fill(cellCount, cellCount + totalCells, 0);
  std::fill(cellOffset, cellOffset + totalCells, 0);

#pragma omp parallel
  {
    const int threadID = omp_get_thread_num();
    const int blockSize = numParticles / numThreads;
    const int remainder = numParticles % numThreads;
    const int rangeStart =
        threadID * blockSize + (threadID < remainder ? threadID : remainder);
    const int rangeEnd =
        rangeStart + blockSize + (threadID < remainder ? 1 : 0);

    for (int pidx = rangeStart; pidx < rangeEnd; pidx++) {
      int cellX, cellY, cellZ;
      grid_->get_safe_cell_coordinates(cellX, cellY, cellZ, x[pidx], y[pidx],
                                       z[pidx]);
      int cellIndex =
          cellX * (numCellsY_ * numCellsZ_) + cellY * numCellsZ_ + cellZ;
      threadLocalCounts[threadID][cellIndex]++;
    }
#pragma omp barrier
#pragma omp single
    {
      int accumulator = 0;
      for (int cell = 0; cell < totalCells; cell++) {
        int localSum = 0;
        for (int tid = 0; tid < numThreads; tid++) {
          threadLocalOffsets[tid][cell] = accumulator + localSum;
          localSum += threadLocalCounts[tid][cell];
        }
        cellCount[cell] = localSum;
        cellOffset[cell] = accumulator;
        accumulator += localSum;
      }
      assert(accumulator == numParticles);
    }
#pragma omp barrier
    for (int pidx = rangeStart; pidx < rangeEnd; pidx++) {
      int cellX, cellY, cellZ;
      grid_->get_safe_cell_coordinates(cellX, cellY, cellZ, x[pidx], y[pidx],
                                       z[pidx]);
      int cellIndex =
          cellX * (numCellsY_ * numCellsZ_) + cellY * numCellsZ_ + cellZ;
      int destIndex = threadLocalOffsets[threadID][cellIndex]++;
      uSorted[destIndex] = u[pidx];
      vSorted[destIndex] = v[pidx];
      wSorted[destIndex] = w[pidx];
      qSorted[destIndex] = q[pidx];
      xSorted[destIndex] = x[pidx];
      ySorted[destIndex] = y[pidx];
      zSorted[destIndex] = z[pidx];
      if (trackParticleID_)
        idSorted[destIndex] = id[pidx];
    }
  }

  u.swap(uSorted);
  v.swap(vSorted);
  w.swap(wSorted);
  q.swap(qSorted);
  x.swap(xSorted);
  y.swap(ySorted);
  z.swap(zSorted);
  if (trackParticleID_)
    id.swap(idSorted);
}

// ======= AoS append path =======

/**
 * @brief Append externally produced AoS particles into the host SoA arrays.
 *
 * @param buffer Input AoS particle buffer.
 * @param count Number of particles to append from @p buffer.
 */
void ParticleSoAHost::appendFromAoS(const SpeciesParticle* buffer, int count) {
  if (count <= 0)
    return;
  const int oldNOP = getNOP();
  const int newNOP = oldNOP + count;
  const int padded = roundup_to_multiple(newNOP, DVECWIDTH);
  u.reserve(padded);
  v.reserve(padded);
  w.reserve(padded);
  q.reserve(padded);
  x.reserve(padded);
  y.reserve(padded);
  z.reserve(padded);
  if (trackParticleID_)
    id.reserve(padded);
  for (int idx = 0; idx < count; idx++) {
    u.push_back(buffer[idx].get_u());
    v.push_back(buffer[idx].get_v());
    w.push_back(buffer[idx].get_w());
    q.push_back(buffer[idx].get_q());
    x.push_back(buffer[idx].get_x());
    y.push_back(buffer[idx].get_y());
    z.push_back(buffer[idx].get_z());
    if (trackParticleID_)
      id.push_back(buffer[idx].get_id());
  }
}
