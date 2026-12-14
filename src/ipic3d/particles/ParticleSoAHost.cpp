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
  trackParticleID_ = col->getTrackParticleID(speciesNum);
  chargeOverMass_ = col->getQOM(speciesNum);
  auto& lattice = source_.lattice;
  lattice.count = col->getNpcel(speciesNum);
  lattice.perCell = {col->getNpcelx(speciesNum), col->getNpcely(speciesNum),
                     col->getNpcelz(speciesNum)};
  lattice.offset = {grid->getCellOffsetX(), grid->getCellOffsetY(),
                    grid->getCellOffsetZ()};
  lattice.globalY = col->getNyc();
  lattice.globalZ = col->getNzc();
  lattice.spacing = {grid->getDX(), grid->getDY(), grid->getDZ()};
  if (lattice.count.d)
    lattice.step = {lattice.spacing.x / lattice.perCell.x,
                    lattice.spacing.y / lattice.perCell.y.d,
                    lattice.spacing.z / lattice.perCell.z.d};
  if (speciesNum < col->getNs()) {
    source_.distribution.thermal = {col->getUth(speciesNum),
                                    col->getVth(speciesNum),
                                    col->getWth(speciesNum)};
    source_.distribution.drift = {
        col->getU0(speciesNum), col->getV0(speciesNum), col->getW0(speciesNum)};
  }

  // --- Time step and physics ---
  timeStep_ = col->getDt();
  speedOfLight_ = col->getC();
  numMoverIterations_ = col->getNiterMover();
  source_.cSq = speedOfLight_ * speedOfLight_;

  // --- Domain geometry ---
  domainLengthX_ = col->getLx();
  domainLengthY_ = col->getLy();
  domainLengthZ_ = col->getLz();

  invGridSpacingX_ = 1.0 / source_.lattice.spacing.x;
  invGridSpacingY_ = 1.0 / source_.lattice.spacing.y;
  invGridSpacingZ_ = 1.0 / source_.lattice.spacing.z;

  subdomainXstart_ = grid->getXstart();
  subdomainXend_ = grid->getXend();
  subdomainYstart_ = grid->getYstart();
  subdomainYend_ = grid->getYend();
  subdomainZstart_ = grid->getZstart();
  subdomainZend_ = grid->getZend();

  numCellsX_ = grid->getNXC();
  numCellsY_ = grid->getNYC();
  numCellsZ_ = grid->getNZC();

  // --- Particle ID generator ---
  if (trackParticleID_) {
    particleIDGenerator_.initialize(vct_->getCartesian_rank(),
                                    vct_->getNprocs(), speciesNumber_,
                                    col_->getNs() + col_->getNsTestPart());
  }
}

namespace loading = iPic3D::loading;

loading::Profile loading::profile(const Collective& col, int species) {
  if (species >= col.getNs())
    return Profile::Pitch;
  switch (col.getCaseType()) {
  case CaseType::ForceFree:
  case CaseType::NullPoints:
  case CaseType::TaylorGreen:
    return Profile::Current;
  case CaseType::GEMDoubleHarris:
    return Profile::DoubleHarris;
  case CaseType::GEMHarris:
    if (col.getCurrentFromAmpere())
      return col.getSpatiallyVaryingThermal() ? Profile::LocalThermal
                                              : Profile::Current;
    break;
#ifdef BATSRUS
  case CaseType::Batsrus:
    eprintf("BATSRUS particle loading is unsupported");
    break;
#endif
  default:
    break;
  }
  return Profile::Uniform;
}

loading::Initial ParticleSoAHost::planInitialLoad(loading::Profile profile) {
  const int s = speciesNumber_;
  loading::Initial load{};
  load.profile = profile;
  load.source = source_;
  load.species = s;
  load.ny = numCellsY_ - 2;
  load.nz = numCellsZ_ - 2;
  load.start = {subdomainXstart_, subdomainYstart_, subdomainZstart_};
  load.count =
      (numCellsX_ - 2) * load.ny.d * load.nz.d * source_.lattice.count.d;
  if (!load.count)
    return load;
  // Match the global maximum ID without building or scanning a host array.
  // Reserve before initializing the device counter shared by runtime sources.
  load.base = reserveParticleIDSequenceBlock(col_->maxInitialParticles(s));
  load.chargeSign = chargeSign();
  load.chargeFactor =
      load.chargeSign * grid_->getVOL() / source_.lattice.count.d;
  load.halfLy = domainLengthY_ / 2.;
  if (load.profile == loading::Profile::Pitch) {
    const int t = s - col_->getNs();
    const double gamma = 1. + col_->getEnergy(t);
    const double speed = speedOfLight_ * sqrt(1. - 1. / (gamma * gamma));
    load.parallel = speed * cos(col_->getPitchAngle(t));
    load.perpendicular = speed * sin(col_->getPitchAngle(t));
  } else if (!loading::usesCurrent(load.profile)) {
    const auto driftSq = source_.distribution.driftSquared();
    if (!subluminal(driftSq, source_.cSq))
      checkLoading(load, driftSq, 0);
  }
  return load;
}

// The same uniform drift is checked by every rank. Spatial drifts are
// reduced after sampling, including ranks with no local error.
void ParticleSoAHost::checkLoading(const loading::Initial& load,
                                   double invalidSq, int slot,
                                   bool invalidThermal) const {
  int rank;
  MPI_Comm_rank(mpiComm_, &rank);
  struct {
    double speedSq;
    int rank;
  } local{invalidSq, rank}, global;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE_INT, MPI_MAXLOC, mpiComm_);
  if (global.speedSq == 0.)
    return;
  if (rank == global.rank) {
    const auto pos =
        load.position(load.source.lattice.site(slot, load.ny, load.nz));
    if (invalidThermal)
      printf("ERROR: species %d: invalid thermal pressure at (%g, %g, %g)\n",
             speciesNumber_, pos.x, pos.y, pos.z);
    else if (!loading::usesCurrent(load.profile))
      printf("ERROR: species %d: the drift (u0, v0, w0) has the speed %g c; a "
             "drift must stay below c\n",
             speciesNumber_, sqrt(global.speedSq) / speedOfLight_);
    else
      printf("ERROR: species %d: the initial state needs a drift speed of %g c "
             "at (%g, %g, %g); a drift must stay below c\n",
             speciesNumber_, sqrt(global.speedSq) / speedOfLight_, pos.x, pos.y,
             pos.z);
    fflush(stdout);
  }
  MPI_Barrier(mpiComm_);
  MPIdata::exit(1);
}

void ParticleSoAHost::loadOnHost(const loading::Initial& load, Field& fields) {
  const int n = load.count;
  if (!n)
    return;
  prepareSoAForNOP(n);
  const auto ids = getParticleIDGenerator();
  const int s = load.profile == loading::Profile::Pitch ? 0 : speciesNumber_;
  const loading::Nodes nodes{fields.getRHOns(s).get_arr(),
                             fields.getJxs(s).get_arr(),
                             fields.getJys(s).get_arr(),
                             fields.getJzs(s).get_arr(),
                             fields.getpXXsn(s).get_arr(),
                             fields.getpYYsn(s).get_arr(),
                             fields.getpZZsn(s).get_arr(),
                             grid_->getNYN(),
                             grid_->getNZN()};
  const auto& lattice = load.source.lattice;
  // Legacy MT seed per global cell, draws in z-fastest order.
  const auto seedBase = uint64_t(load.species) * col_->getNxc() *
                            lattice.globalY * lattice.globalZ +
                        0x9e3779b97f4a7c15ULL;
  struct Failure {
    double sq;
    int slot;
    bool thermal;
  } invalid{};
#pragma omp parallel
  {
    std::mt19937_64 rng;
    std::uniform_real_distribution<double> uniform;
    auto draw = [&] { return uniform(rng); };
    Failure worst{};
#pragma omp for schedule(static)
    for (int cell = 0; cell < n / lattice.count.d; ++cell) {
      const int first = cell * lattice.count.d;
      const auto c = loading::decode(cell, load.ny, load.nz, {1, 1, 1});
      rng.seed(iPic3D::mix64(seedBase + lattice.cellKey(c)));
      const double weight = load.chargeFactor * nodes.cellDensity(c);
      for (int p = first; p < first + lattice.count.d; ++p) {
        const auto site = lattice.subcell(c, p - first);
        const auto pos = load.position(site);
        auto reject = [&](double sq, bool thermal) {
          if (sq > worst.sq)
            worst = {sq, p, thermal};
        };
        loading::Distribution d;
        if (!loading::prepareDistribution(load.profile, load, nodes, site,
                                          pos.y, d, reject))
          continue;
        const auto vel = load.velocity(load.profile, d, draw);
        loading::storeParticle(*this, p, pos, vel, weight, ids, load.base + p);
      }
    }
#pragma omp critical
    if (worst.sq > invalid.sq)
      invalid = worst;
  }
  if (loading::usesCurrent(load.profile))
    checkLoading(load, invalid.sq, invalid.slot, invalid.thermal);
}

/**
 * @brief Load this species from the restart file into the host SoA arrays.
 */
void ParticleSoAHost::restartLoad() {
  col_->restartReader()->readParticles(vct_, speciesNumber_, u, v, w, q, x, y,
                                       z, id, trackParticleID_);
  // The reader fills missing ID columns with PARTICLE_ID_INVALID.
  if (trackParticleID_)
    particleIDGenerator_.restoreIDs(id.getList(), getNOP(), mpiComm_);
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

  // These buckets belong only to the optional serial CPU sort.
  array3_int counts(numCellsX_, numCellsY_, numCellsZ_);
  array3_int offsets(numCellsX_, numCellsY_, numCellsZ_);
  counts.setall(0);

  // Pass 1: count particles per cell
  for (int pidx = 0; pidx < numParticles; pidx++) {
    int cellX, cellY, cellZ;
    grid_->get_safe_cell_coordinates(cellX, cellY, cellZ, x[pidx], y[pidx],
                                     z[pidx]);
    counts[cellX][cellY][cellZ]++;
  }

  // Prefix sum → bucket offsets
  int accumulator = 0;
  for (int cellX = 0; cellX < numCellsX_; cellX++)
    for (int cellY = 0; cellY < numCellsY_; cellY++)
      for (int cellZ = 0; cellZ < numCellsZ_; cellZ++) {
        offsets[cellX][cellY][cellZ] = accumulator;
        accumulator += counts[cellX][cellY][cellZ];
      }
  assert(accumulator == numParticles);

  counts.setall(0);

  // Pass 2: scatter into sorted order
  for (int pidx = 0; pidx < numParticles; pidx++) {
    int cellX, cellY, cellZ;
    grid_->get_safe_cell_coordinates(cellX, cellY, cellZ, x[pidx], y[pidx],
                                     z[pidx]);
    const int destIndex =
        offsets[cellX][cellY][cellZ] + counts[cellX][cellY][cellZ]++;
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
  if (count > u.maxCapacity - getNOP())
    eprintf("Host particle count exceeds the supported capacity");
  reserveSpace(getNOP() + count);
  for (int i = 0; i < count; ++i) {
    const auto& p = buffer[i];
    add_new_particle(p.get_u(), p.get_v(), p.get_w(), p.get_q(), p.get_x(),
                     p.get_y(), p.get_z(),
                     trackParticleID_ ? p.get_id() : PARTICLE_ID_INVALID);
  }
}
