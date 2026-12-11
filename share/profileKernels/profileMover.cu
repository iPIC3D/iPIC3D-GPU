/**
 * @file profileMover.cu
 * @brief Profile of moverSubcyclesKernel, the relativistic mover with
 * subcycles that the solver runs in the planet cases (Dipole, Dipole2D), on
 * particles sorted by cell: the order in which the solver's mover reads them
 * after the sort of the previous cycle.
 *
 * The fields are uniform (EMfields3D::init): the E of the input file, and a B
 * along z whose |B| makes every particle take N subcycles (--subcycles N,
 * default 4; 0 keeps the B of the input file), moved to the device and packed
 * for the mover as the solver does (gpuSolverSyncH2D,
 * gpuPackFieldForPclsToCenter).  Every timed launch pushes the same
 * particles: their positions and velocities are put back, and the departure
 * flags cleared, before each launch.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

#include "BCparticles.h"
#include "GPUFieldPacking.cuh"
#include "KernelProfile.cuh"
#include "ParticleArrayConfig.h"
#include "moverSheath.cuh"

namespace {

/** Six field components at the four x-y corners of one z plane. The mover
 *  reads two adjacent planes for trilinear interpolation. */
constexpr int kFieldValuesPerCell = 24;
/** The particle fields the mover writes: the position and the velocity. */
constexpr int kWrittenFields = 6;

/** The positions and velocities before the timed launches, put back before
 *  each launch so that every launch pushes the same particles. */
class MoverInput {
public:
  explicit MoverInput(profileKernels::KernelProfile& profile)
      : stream_(profile.stream()), count_(profile.particleCount()),
        saved_(kWrittenFields * count_) {
    auto* p = profile.pclsArrayHost();
    live_ = {p->getX(), p->getY(), p->getZ(), p->getU(), p->getV(), p->getW()};
    for (std::size_t f = 0; f < live_.size(); ++f)
      copy(saved_.devPtr() + f * count_, live_[f]);
  }

  void restore() {
    for (std::size_t f = 0; f < live_.size(); ++f)
      copy(live_[f], saved_.devPtr() + f * count_);
  }

private:
  void copy(cudaParticleType* to, const cudaParticleType* from) const {
    cudaErrChk(cudaMemcpyAsync(to, from, count_ * sizeof(*from),
                               cudaMemcpyDeviceToDevice, stream_));
  }

  cudaStream_t stream_;
  std::size_t count_;
  DeviceArray<cudaParticleType> saved_;
  std::array<cudaParticleType*, kWrittenFields> live_;
};

/** On this one-rank profile the initial sheath potential is zero. Every
 *  original particle ending outside the physical box or in an inflow layer
 *  is deleted. Outflow copies are only appended inside those bounds. */
int expectedBoundaryDeletes(profileKernels::KernelProfile& profile,
                            const MoverBoundaries& mover) {
  if (!mover.doInflow && !mover.outflowFaces && !mover.exitDestinations)
    return 0;

  auto& host = profile.particlesHost();
  const auto* device = profile.pclsArrayHost();
  const auto copy = [&](auto* to, const auto* from) {
    cudaErrChk(cudaMemcpyAsync(to, from, profile.particleCount() * sizeof(*to),
                               cudaMemcpyDeviceToHost, profile.stream()));
  };
  copy(host.getXallMut(), device->getX());
  copy(host.getYallMut(), device->getY());
  copy(host.getZallMut(), device->getZ());
  cudaErrChk(cudaStreamSynchronize(profile.stream()));

  double bounds[kFaces];
  for (int f = 0; f < kFaces; ++f) {
    const auto box = mover.deleteBoundary[f],
               layer = mover.repopulateBoundary[f];
    bounds[f] = faceHigh(f) ? std::min(box, layer) : std::max(box, layer);
  }
  int deleted = 0;
  for (int i = 0; i < host.getNOP(); ++i) {
    const auto x = host.getX(i), y = host.getY(i), z = host.getZ(i);
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
      profileKernels::fail("non-finite position after the mover");
    deleted += BCparticles::departureFace(
                   x, y, z, bounds[FACE_XL], bounds[FACE_XR], bounds[FACE_YL],
                   bounds[FACE_YR], bounds[FACE_ZL], bounds[FACE_ZR]) >= 0;
  }
  return deleted;
}

} // namespace

int main(int argc, char** argv) {
  using namespace profileKernels;
  KernelProfile profile(argc, argv, "moverSubcyclesKernel", Order::CellSorted,
                        "--subcycles",
                        sizeof(departureArrayElementType) +
                            kWrittenFields * sizeof(cudaParticleType));
  // the mover needs the sorted particles, not the sorter
  profile.releaseCellSorter();
  const cudaStream_t stream = profile.stream();
  const std::uint32_t n = profile.particleCount();

  // the fields of the mover, as the solver moves and packs them (initCUDA,
  // refreshFieldForPclsDeviceBuffer)
  EMfields3D& fields = profile.fields();
  fields.gpuSolverAllocate();
  fields.gpuSolverSyncH2D(stream);
  const Grid3DCU& grid = profile.grid();
  const int cells = (grid.getNXN() - 1) * (grid.getNYN() - 1) * grid.getNZN();
  const std::size_t fieldValues = std::size_t(cells) * kFieldValuesPerCell;
  profile.requireDeviceMemory(fieldValues * sizeof(cudaFieldType),
                              "the mover fields");
  DeviceArray<cudaFieldType> fieldForPcls(fieldValues);
  gpuPackFieldForPclsToCenter<<<getGridSize(cells, kPackFieldBlock),
                                kPackFieldBlock, 0, stream>>>(
      fieldForPcls.devPtr(), fields.gpuExForPcls().devPtr(),
      fields.gpuEyForPcls().devPtr(), fields.gpuEzForPcls().devPtr(),
      fields.gpuBxn().devPtr(), fields.gpuByn().devPtr(),
      fields.gpuBzn().devPtr(), fields.gpuBx_ext().devPtr(),
      fields.gpuBy_ext().devPtr(), fields.gpuBz_ext().devPtr(), grid.getNXN(),
      grid.getNYN(), grid.getNZN());
  cudaErrChk(cudaGetLastError());

  // The profile uses one species and no wall list.
  DeviceArray<MoverCounters> counters(1);
  DeviceArray<hashedSum> counts(departureArrayElementType::HASHED_SUM_NUM);
  auto& host = profile.particlesHost();
  host.initializeParticleIDDeviceCounter(stream);
  auto boundaries = MoverBoundaries::build(profile.collective(), grid);
  boundaries.doSphere = 0; // Profile the push away from the planet.
  moverParameter mover(boundaries, &host, profile.pclsArrayDevice(),
                       counts.devPtr(), counters.devPtr());
  if (mover.doReflect)
    fail("profileMover requires an input without reflecting particle walls");

  auto* particles = profile.pclsArrayHost();
  if (mover.outflowFaces) {
    particles->expand(n * ParticleArrayConfig::HEADROOM, stream);
    particles->copyToDeviceAsync(profile.pclsArrayDevice(), stream);
  }
  DeviceArray<departureArrayElementType> departures(particles->getCapacity());
  mover.departureArray = departures.devPtr();
  MoverSheath sheath(profile.collective(), grid);
  sheath.bind(&mover, 1);

  MoverInput input(profile);
  const int subcycles =
      moverSubcycles(profile.collective(), profile.options().species);
  std::string parameter = "subcycles=" + std::to_string(subcycles);
  if (mover.countOutflowFaces)
    parameter +=
        " zero_current_outflow_mask=" + std::to_string(mover.countOutflowFaces);
  if (mover.sheath.faces)
    parameter += " sheath_patches=" + std::to_string(mover.sheath.count());
  profile.time(
      parameter, n, profiling::Region::Mover,
      [&] {
        input.restore();
        counts.setZero(stream);
        counters.setZero(stream);
        departures.setZero(stream);
        sheath.reset(stream);
      },
      [&] {
        launchMover(mover, fieldForPcls.devPtr(), profile.gridCUDA(), n, true,
                    stream);
      });

  // Check the final launch after the timed region.
  PinnedVector<hashedSum> sums(counts.size());
  counts.copyToHostAsync(sums.data(), stream);
  MoverCounters last;
  counters.copyToHostAsync(&last, stream);
  cudaErrChk(cudaStreamSynchronize(stream));
  int leaving = 0;
  for (int j = departureArrayElementType::XLOW_HASHEDSUM_INDEX;
       j <= departureArrayElementType::ZHIGH_HASHEDSUM_INDEX; j++)
    leaving += sums[j].getSum();
  const int deleted =
      sums[departureArrayElementType::DELETE_HASHEDSUM_INDEX].getSum();
  const int expected = expectedBoundaryDeletes(profile, mover);
  const auto& copies = last.openBCAppendCounters;
  const bool valid = deleted == expected && copies.rejected == 0;
  std::printf("  departure check: %d particles leave the box (%.3f %%), "
              "%d deleted (%d expected), outflow copies %u accepted, "
              "%u rejected: %s\n",
              leaving, 100.0 * leaving / n, deleted, expected, copies.accepted,
              copies.rejected, valid ? "pass" : "FAIL");
  return profile.finish(valid);
}
