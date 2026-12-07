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

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

#include "GPUFieldPacking.cuh"
#include "KernelProfile.cuh"
#include "moverKernel.cuh"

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

  // the mover parameters of the species (initCUDA), no planet in the box and
  // no wall list
  DeviceArray<MoverCounters> counters(1);
  DeviceArray<hashedSum> counts(departureArrayElementType::HASHED_SUM_NUM);
  DeviceArray<departureArrayElementType> departures(
      profile.pclsArrayHost()->getCapacity());
  moverParameter mover(&profile.particlesHost(), profile.pclsArrayDevice(),
                       counts.devPtr(), counters.devPtr());
  mover.departureArray = departures.devPtr();
  if (mover.doReflect)
    fail("the input file has reflecting walls, whose pass "
         "(moverSubcyclesWallsKernel) is not profiled: make the box periodic");

  MoverInput input(profile);
  const int subcycles =
      moverSubcycles(profile.collective(), profile.options().species);
  profile.time(
      "subcycles=" + std::to_string(subcycles), n, profiling::Region::Mover,
      [&] {
        input.restore();
        counts.setZero(stream);
        counters.setZero(stream);
        departures.setZero(stream);
      },
      [&] {
        moverSubcyclesKernel<<<getGridSize((int)n, kMoverBlockSize),
                               kMoverBlockSize, 0, stream>>>(
            mover, fieldForPcls.devPtr(), profile.gridCUDA());
      });

  // the departures of the last launch: a particle the mover deleted had a
  // speed at or beyond c, or not finite
  PinnedVector<hashedSum> sums(counts.size());
  counts.copyToHostAsync(sums.data(), stream);
  cudaErrChk(cudaStreamSynchronize(stream));
  int leaving = 0;
  for (int j = departureArrayElementType::XLOW_HASHEDSUM_INDEX;
       j <= departureArrayElementType::ZHIGH_HASHEDSUM_INDEX; j++)
    leaving += sums[j].getSum();
  const int deleted =
      sums[departureArrayElementType::DELETE_HASHEDSUM_INDEX].getSum();
  std::printf("  departure check: %d particles leave the box (%.3f %%), %d "
              "deleted: %s\n",
              leaving, 100.0 * leaving / n, deleted,
              deleted == 0 ? "pass" : "FAIL");

  return profile.finish(deleted == 0);
}
