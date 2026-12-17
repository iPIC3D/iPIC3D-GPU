/*
 * RestartReader.cpp - Restart-file reader implementation for iPIC3D
 *
 * Contains all checkpoint-reading logic, extracted from Collective.cpp.
 * Reads a checkpoint with the backend that wrote it, ADIOS2 (BP5) or HDF5,
 * which its manifest names; the build must have that backend.
 */

#include "RestartReader.h"
#include "BuildInfo.h"

#include "CUDA/cudaTypeDef.cuh"  // cudaCommonType, cudaPclType_ID
#include "CUDA/planetKernel.cuh" // PlanetCharge
#include "Grid3DCU.h"
#include "MPIdata.h"
#include "OpenFaceNeutralBand.h"
#include "OpenFaceSheath.h"
#include "OutflowCurrent.h"
#include "OutputBackend.h"
#include "OutputTagConfig.h"
#include "RestartRemapPlan.h"
#include "VCtopology3D.h"
#include "debug.h"    // eprintf
#include "ipichdf5.h" // HDF5 headers (guarded by NO_HDF5)
#include "restartOutputFiles.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef USE_ADIOS2
#include "adios2.h"
#endif

using std::string;

namespace {

void validateDestinationGrid(const RestartRemapPlan& plan, const Grid* grid) {
  const RestartRankBox& destination = plan.destinationBox();
  if (destination.activeNodes.nx() != grid->getNXN() - 2 ||
      destination.activeNodes.ny() != grid->getNYN() - 2 ||
      destination.activeNodes.nz() != grid->getNZN() - 2) {
    eprintf("ERROR: restart remap destination active-node box does not "
            "match the current local grid");
  }
  if (destination.activeCells.nx() != grid->getNXC() - 2 ||
      destination.activeCells.ny() != grid->getNYC() - 2 ||
      destination.activeCells.nz() != grid->getNZC() - 2) {
    eprintf("ERROR: restart remap destination active-cell box does not "
            "match the current local grid");
  }
}

void printRestartReadSignature(const char* objectName,
                               const FileBackendInfo* format,
                               const char* remapKind, int cycle) {
  std::cout << "[*] " << objectName << " Restarting (" << format->label
            << ") with " << remapKind << " remap from cycle label: " << cycle
            << std::endl;
}

size_t boxValueCount(const RestartBox3D& box) {
  return static_cast<size_t>(box.nx()) * static_cast<size_t>(box.ny()) *
         static_cast<size_t>(box.nz());
}

template <typename T>
void scatterActiveNodeBufferToGuardedArray(const RestartCopy& copy,
                                           const T* src, arr3_double dst) {
  size_t index = 0;
  const auto nx_ = copy.destinationLocal.nx();
  const auto ny_ = copy.destinationLocal.ny();
  const auto nz_ = copy.destinationLocal.nz();
  const auto x_begin = copy.destinationLocal.x.begin;
  const auto y_begin = copy.destinationLocal.y.begin;
  const auto z_begin = copy.destinationLocal.z.begin;

  for (int ix = 0; ix < nx_; ++ix) {
    for (int iy = 0; iy < ny_; ++iy) {
      for (int iz = 0; iz < nz_; ++iz) {
        dst[x_begin + ix + 1][y_begin + iy + 1][z_begin + iz + 1] =
            static_cast<double>(src[index++]);
      }
    }
  }
}

struct ParticleReadSpan {
  int sourceRank = 0;
  size_t offset = 0;
  size_t count = 0;
  size_t sourceSize = 0;
};

// Open and validate each column once per source. A refined X split can
// produce a separate span for every Y/Z row of that source.
struct ParticleReadGroup {
  const ParticleReadSpan *first, *end;
  size_t count = 0;

  template <class Read> void forEachChunk(Read read) const {
    constexpr size_t limit = 1u << 20;
    size_t dst = 0;
    for (auto span = first; span != end; ++span) {
      for (size_t i = 0; i < span->count;) {
        const auto n = std::min(limit, span->count - i);
        read(dst, span->offset + i, n);
        dst += n;
        i += n;
      }
    }
  }

  // A hyperslab may fit even when a column belongs to a different
  // particle population. Validate the full extent of every column read.
  template <class Shape>
  void checkColumn(const std::string& name, const Shape& dims) const {
    if (dims.size() != 1 || dims[0] != first->sourceSize)
      eprintf("Incorrect particle column size for %s on restart rank %d "
              "(expected %zu)",
              name.c_str(), first->sourceRank, first->sourceSize);
  }
};

// The readers issue synchronous selections directly into the aligned host
// arrays. Only legacy floating-point IDs need a temporary conversion buffer.
struct ParticleDestination {
  vector_double &u, &v, &w, &q, &x, &y, &z;
  vector_cudaPclType_ID& id;
  bool trackIDs;
  size_t begin = 0;

  void resize(long long total) {
    if (total < 0 || total > vector_double::maxCapacity)
      eprintf("ERROR: restart particle count exceeds int-supported "
              "ParticleSoAHost size");
    const int count = static_cast<int>(total);
    ParticleOutputArrays::all().forEach(
        *this, trackIDs,
        [&](const char*, const char*, auto& column) { column.resize(count); });
    if (!trackIDs)
      id.clear();
  }

  template <class Read> void readColumns(size_t count, Read read) {
    ParticleOutputArrays::all().forEach(
        *this, trackIDs,
        [&](const char* hdf5, const char* adios, auto& column) {
          read(hdf5, adios, &column[begin]);
        });
    begin += count;
  }
};

int activeCellLinearIndex(int ix, int iy, int iz,
                          const std::array<int, 3>& dims) {
  return ix + iy * dims[0] + iz * dims[0] * dims[1];
}

void appendMergedSpan(std::vector<ParticleReadSpan>& spans,
                      const ParticleReadSpan& span) {
  if (span.count == 0)
    return;

  if (!spans.empty()) {
    ParticleReadSpan& last = spans.back();
    if (last.sourceRank == span.sourceRank &&
        last.offset + last.count == span.offset) {
      last.count += span.count;
      return;
    }
  }

  spans.push_back(span);
}

struct RestartParticleCellLayout {
  std::array<int, 3> activeCellDims = {{0, 0, 0}};
  std::vector<int> offsets;
  std::vector<int> counts;
  size_t sourceSize = 0;

  template <class Source>
  void read(Source& source, const RestartRankBox& box,
            const ParticleDatasets& names, FileBackend backend) {
    source.readInts(ParticleDatasets::dimensions(backend), activeCellDims);
    const auto& cellsBox = box.activeCells;
    if (activeCellDims !=
        std::array<int, 3>{cellsBox.nx(), cellsBox.ny(), cellsBox.nz()})
      eprintf("Restart cell dimensions do not match source rank %d", box.rank);
    const size_t cells = static_cast<size_t>(activeCellDims[0]) *
                         activeCellDims[1] * activeCellDims[2];
    offsets.resize(cells);
    counts.resize(cells);
    source.readInts(names.path(names.offsets), offsets);
    source.readInts(names.path(names.counts), counts);
    // Each X row is read as one contiguous span. Validate all cells before
    // using the endpoints, or a corrupt count can silently discard a row.
    long long expected = 0;
    for (size_t i = 0; i < cells; ++i) {
      if (counts[i] < 0 || offsets[i] != expected)
        eprintf(
            "Invalid particle offset or count on restart rank %d at cell %zu",
            box.rank, i);
      expected += counts[i];
    }
    // No next offset exists for the last cell. Check the column extent
    // before allocating storage from the reported count.
    sourceSize = static_cast<size_t>(expected);
    if (!source.matchesSize(names, sourceSize))
      eprintf("Particle count disagrees with X column on restart rank %d",
              box.rank);
  }

  void appendSpans(const RestartCopy& copy,
                   std::vector<ParticleReadSpan>& spans) const {
    for (int iz = copy.sourceLocal.z.begin; iz < copy.sourceLocal.z.end; ++iz) {
      for (int iy = copy.sourceLocal.y.begin; iy < copy.sourceLocal.y.end;
           ++iy) {
        const int firstCell = activeCellLinearIndex(copy.sourceLocal.x.begin,
                                                    iy, iz, activeCellDims);
        const int lastCell = activeCellLinearIndex(copy.sourceLocal.x.end - 1,
                                                   iy, iz, activeCellDims);

        const size_t begin = offsets[firstCell];
        const size_t end =
            static_cast<size_t>(offsets[lastCell]) + counts[lastCell];

        appendMergedSpan(spans,
                         {copy.sourceRank, begin, end - begin, sourceSize});
      }
    }
  }
};

long long totalParticleSpanCount(const std::vector<ParticleReadSpan>& spans) {
  long long total = 0;
  for (const ParticleReadSpan& span : spans)
    total += span.count;
  return total;
}

// Selection geometry and storage order are identical for both formats.
template <class Shape> struct FieldSelection {
  using Size = typename Shape::value_type;
  Shape shape, start, count;

  FieldSelection(const RestartBox3D& nodes, const RestartBox3D& local)
      : shape{Size(nodes.nx()), Size(nodes.ny()), Size(nodes.nz())},
        start{Size(local.x.begin), Size(local.y.begin), Size(local.z.begin)},
        count{Size(local.nx()), Size(local.ny()), Size(local.nz())} {}
};

template <class Read>
void readLegacyIDs(const std::string& key, const ParticleReadGroup& group,
                   cudaPclType_ID* column, Read read) {
  std::vector<double> legacy;
  group.forEachChunk([&](size_t dst, size_t offset, size_t n) {
    legacy.resize(n);
    read(legacy.data(), offset, n);
    for (size_t i = 0; i < n; ++i) {
      const auto id = legacy[i];
      if (!(id >= 0 && id < static_cast<double>(PARTICLE_ID_INVALID)) ||
          std::trunc(id) != id)
        eprintf("Invalid legacy particle ID in %s", key.c_str());
      column[dst + i] = static_cast<cudaPclType_ID>(id);
    }
  });
}

#ifdef USE_ADIOS2
class AdiosRankFile {
  adios2::ADIOS adios_;
  adios2::IO io_;
  adios2::Engine engine_;

public:
  using Shape = adios2::Dims;
  static constexpr bool adios = true;
  static constexpr auto cycleName = RestartCheckpoint::adiosCycleName;

  explicit AdiosRankFile(const std::string& file)
      : io_(adios_.DeclareIO("Restart")) {
    io_.SetEngine(kAdiosEngine);
    engine_ = io_.Open(file, adios2::Mode::Read);
    const auto steps = engine_.Steps();
    if (!steps)
      eprintf("No readable ADIOS2 restart step in %s", file.c_str());
    for (size_t step = 0; step < steps; ++step) {
      if (engine_.BeginStep() != adios2::StepStatus::OK)
        eprintf("Cannot read ADIOS2 restart step in %s", file.c_str());
      if (step + 1 < steps)
        engine_.EndStep();
    }
  }

  ~AdiosRankFile() {
    engine_.EndStep();
    engine_.Close();
  }

  template <class T> bool scalar(const char* name, T& value) {
    if (io_.VariableType(name).empty())
      return false;
    auto var = io_.InquireVariable<T>(name);
    if (!var || var.ShapeID() != adios2::ShapeID::GlobalValue)
      eprintf("Expected a scalar of the correct type for %s", name);
    engine_.Get(var, value, adios2::Mode::Sync);
    return true;
  }

  template <class T> bool array(const char* name, std::vector<T>& values) {
    if (io_.VariableType(name).empty())
      return false;
    auto var = io_.InquireVariable<T>(name);
    if (!var || var.ShapeID() != adios2::ShapeID::GlobalArray ||
        var.Shape().size() != 1)
      eprintf("Expected a one-dimensional array for %s", name);
    values.resize(var.Shape()[0]);
    if (!values.empty())
      engine_.Get(var, values.data(), adios2::Mode::Sync);
    return true;
  }

  template <class Values>
  void readInts(const std::string& name, Values& values) {
    auto var = io_.InquireVariable<int>(name);
    if (!var || var.Shape() != Shape{values.size()})
      eprintf("Missing or incorrectly sized ADIOS2 restart variable %s",
              name.c_str());
    engine_.Get(var, values.data(), adios2::Mode::Sync);
  }

  bool matchesSize(const ParticleDatasets& names, size_t count) {
    const auto key = names.path(names.adiosX);
    auto var = io_.InquireVariable<double>(key);
    // BP files can omit an empty array.
    return var ? var.Shape() == Shape{count}
               : count == 0 && io_.VariableType(key).empty();
  }

  void readField(OutputVariable field, int axis, int,
                 const FieldSelection<Shape>& region, double* data) {
    const auto name = field.adiosName(axis);
    auto var = io_.InquireVariable<double>(name);
    if (!var || var.Shape() != region.shape)
      eprintf("Missing or incorrectly shaped ADIOS2 restart field %s",
              name.c_str());
    var.SetSelection({region.start, region.count});
    engine_.Get(var, data, adios2::Mode::Sync);
  }

  bool contains(const std::string& key) {
    return !io_.VariableType(key).empty();
  }

  template <class T>
  void readColumn(const std::string& key, const ParticleReadGroup& group,
                  T* column) {
    auto read = [&](auto& variable, auto* data, size_t offset, size_t count) {
      variable.SetSelection({{offset}, {count}});
      engine_.Get(variable, data, adios2::Mode::Sync);
    };
    auto var = io_.InquireVariable<T>(key);
    if constexpr (std::is_same_v<T, cudaPclType_ID>) {
      if (!var) {
        auto legacy = io_.InquireVariable<double>(key);
        if (legacy) {
          group.checkColumn(key, legacy.Shape());
          readLegacyIDs(key, group, column,
                        [&](double* data, size_t offset, size_t n) {
                          read(legacy, data, offset, n);
                        });
          return;
        }
      }
    }
    if (!var)
      eprintf("Missing or incorrectly typed ADIOS2 variable %s", key.c_str());
    group.checkColumn(key, var.Shape());
    group.forEachChunk([&](size_t dst, size_t offset, size_t n) {
      read(var, column + dst, offset, n);
    });
  }
};
#endif

#ifndef NO_HDF5
// HDF5 converts between numeric types implicitly. Check the stored type
// before reading to prevent truncation of IDs, offsets or particle counts.
template <class T> hid_t hdf5Type() {
  if constexpr (std::is_same_v<T, int>)
    return H5T_NATIVE_INT;
  else if constexpr (std::is_same_v<T, double>)
    return H5T_NATIVE_DOUBLE;
  else {
    static_assert(std::is_same_v<T, cudaPclType_ID>);
    return H5T_NATIVE_UINT64;
  }
}

template <size_t N> class Hdf5RestartDataset {
public:
  using Shape = std::array<hsize_t, N>;

  Hdf5RestartDataset(hid_t file, const std::string& name, bool scalar = false)
      : dataset_(H5Dopen2(file, name.c_str(), H5P_DEFAULT)) {
    if (dataset_ < 0)
      eprintf("Could not open HDF5 restart dataset %s", name.c_str());
    space_ = H5Dget_space(dataset_);
    type_ = H5Dget_type(dataset_);
    if (space_ < 0 || type_ < 0)
      eprintf("Could not inspect HDF5 restart dataset %s", name.c_str());
    const int rank = H5Sget_simple_extent_ndims(space_);
    // HDF5 writes one extent per dimension. Verify the rank first.
    if (scalar) {
      if ((rank != 0 && rank != 1) || H5Sget_simple_extent_npoints(space_) != 1)
        eprintf("Expected a scalar for %s", name.c_str());
    } else if (rank != int(N) ||
               H5Sget_simple_extent_dims(space_, dims_.data(), nullptr) < 0)
      eprintf("Expected a rank-%zu HDF5 restart dataset at %s", N,
              name.c_str());
  }
  Hdf5RestartDataset(const Hdf5RestartDataset&) = delete;
  Hdf5RestartDataset& operator=(const Hdf5RestartDataset&) = delete;
  ~Hdf5RestartDataset() {
    H5Tclose(type_);
    H5Sclose(space_);
    H5Dclose(dataset_);
  }

  const Shape& shape() const { return dims_; }

  template <class T> bool hasType() const {
    // Permit the opposite byte order.
    if (H5Tget_size(type_) != sizeof(T))
      return false;
    if constexpr (std::is_floating_point_v<T>)
      return H5Tget_class(type_) == H5T_FLOAT;
    return H5Tget_class(type_) == H5T_INTEGER &&
           H5Tget_sign(type_) ==
               (std::is_signed_v<T> ? H5T_SGN_2 : H5T_SGN_NONE);
  }

  template <class T>
  void readAll(const std::string& name, T* dst, hid_t memory = H5S_ALL) const {
    if (!hasType<T>())
      eprintf("Incorrect HDF5 restart type for %s", name.c_str());
    if (H5Dread(dataset_, hdf5Type<T>(), memory, space_, H5P_DEFAULT, dst) < 0)
      eprintf("Could not read HDF5 restart dataset %s", name.c_str());
  }

  template <class T>
  void read(const std::string& name, T* dst, const Shape& start,
            const Shape& count) const {
    if (count == dims_ && start == Shape{}) {
      readAll(name, dst);
      return;
    }
    for (size_t i = 0; i < N; ++i)
      if (start[i] > dims_[i] || count[i] > dims_[i] - start[i])
        eprintf("Selection outside HDF5 restart dataset %s", name.c_str());
    const hid_t memory = H5Screate_simple(N, count.data(), nullptr);
    if (memory < 0 || H5Sselect_hyperslab(space_, H5S_SELECT_SET, start.data(),
                                          nullptr, count.data(), nullptr) < 0)
      eprintf("Could not select HDF5 restart dataset %s", name.c_str());
    readAll(name, dst, memory);
    H5Sclose(memory);
  }

private:
  hid_t dataset_, space_, type_;
  Shape dims_{};
};

class Hdf5RankFile {
  hid_t file_;

public:
  bool contains(const std::string& key) const {
    const htri_t found = H5Lexists(file_, key.c_str(), H5P_DEFAULT);
    if (found < 0)
      eprintf("Could not check for HDF5 restart dataset %s", key.c_str());
    return found > 0;
  }

  using Shape = Hdf5RestartDataset<3>::Shape;
  static constexpr bool adios = false;
  static constexpr auto cycleName = RestartCheckpoint::hdf5CycleName;

  explicit Hdf5RankFile(const std::string& file)
      : file_(H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)) {
    if (file_ < 0)
      eprintf("Could not open HDF5 restart file %s", file.c_str());
  }
  ~Hdf5RankFile() {
    if (H5Fclose(file_) < 0)
      eprintf("Could not close HDF5 restart file");
  }
  Hdf5RankFile(const Hdf5RankFile&) = delete;
  Hdf5RankFile& operator=(const Hdf5RankFile&) = delete;

  template <class T> bool scalar(const char* name, T& value) {
    if (!contains(name))
      return false;
    Hdf5RestartDataset<1>(file_, name, true).readAll(name, &value);
    return true;
  }

  template <class T> bool array(const char* name, std::vector<T>& values) {
    if (!contains(name))
      return false;
    const Hdf5RestartDataset<1> dataset(file_, name);
    values.resize(dataset.shape()[0]);
    if (!values.empty())
      dataset.readAll(name, values.data());
    return true;
  }

  template <class Values>
  void readInts(const std::string& name, Values& values) {
    const Hdf5RestartDataset<1> dataset(file_, name);
    if (dataset.shape()[0] != values.size())
      eprintf("Incorrectly sized HDF5 restart dataset %s", name.c_str());
    dataset.readAll(name, values.data());
  }

  bool matchesSize(const ParticleDatasets& names, size_t count) {
    const Hdf5RestartDataset<1> x(file_, names.path(names.hdf5X));
    return x.hasType<double>() && x.shape()[0] == count;
  }

  void readField(OutputVariable field, int axis, int cycle,
                 const FieldSelection<Shape>& region, double* data) {
    const auto name = field.serialPath(axis, cycle);
    const Hdf5RestartDataset<3> dataset(file_, name);
    if (dataset.shape() != region.shape)
      eprintf("Incorrectly shaped HDF5 restart field %s", name.c_str());
    dataset.read(name, data, region.start, region.count);
  }

  template <class T>
  void readColumn(const std::string& key, const ParticleReadGroup& group,
                  T* column) {
    const Hdf5RestartDataset<1> dataset(file_, key);
    group.checkColumn(key, dataset.shape());
    auto read = [&](auto* data, size_t offset, size_t n) {
      dataset.read(key, data, {offset}, {n});
    };
    if constexpr (std::is_same_v<T, cudaPclType_ID>) {
      if (dataset.hasType<double>()) {
        readLegacyIDs(key, group, column, read);
        return;
      }
    }
    group.forEachChunk([&](size_t dst, size_t offset, size_t n) {
      read(column + dst, offset, n);
    });
  }
};

#endif

// Both writers record rank identity. Matching dimensions alone cannot
// distinguish neighbouring files on an evenly divided mesh.
template <class Source>
void checkIdentity(Source& source, const std::string& path, int cycle,
                   const RestartRankBox& box) {
  auto topology = [](const char* name) {
    return Source::adios ? std::string(name) : RankTopology::hdf5Path(name);
  };
  int storedCycle = -1, storedRank = -1;
  if (!source.scalar(Source::cycleName, storedCycle) || storedCycle != cycle)
    eprintf("Restart cycle mismatch in %s (expected %d, got %d)", path.c_str(),
            cycle, storedCycle);
  if (!source.scalar(topology(RankTopology::rankName).c_str(), storedRank) ||
      storedRank != box.rank)
    eprintf("Restart rank mismatch in %s (expected %d, got %d)", path.c_str(),
            box.rank, storedRank);
  std::array<int, 3> coordinates;
  source.readInts(topology(RankTopology::coordinatesName), coordinates);
  if (coordinates != box.coord)
    eprintf("Restart coordinates mismatch in %s", path.c_str());
}
} // namespace

struct RestartReadContext {
  RestartReadContext(const VCtopology3D& vct, const RestartCheckpoint& source,
                     const RestartMeshMetadata& destination)
      : checkpoint(source),
        plan(source.mesh, destination, vct.getCartesian_rank()) {}

  const RestartCheckpoint& checkpoint;
  RestartRemapPlan plan;
  RestartParticleCellLayout particleCellLayout;
  std::vector<ParticleReadSpan> particleSpans;
  std::vector<double> fieldBuffer;

  // One open source at most. In the common same-layout case this serves
  // all fields, species and controller records until releaseBuffers().
  template <class Read> void withSource(int rank, Read read) {
#ifdef USE_ADIOS2
    if (checkpoint.format->backend == FileBackend::ADIOS2)
      return visit(adios_, rank, read);
#endif
#ifndef NO_HDF5
    if (checkpoint.format->backend == FileBackend::SHDF5)
      return visit(hdf5_, rank, read);
#endif
    eprintf("No reader of %s restarts in this build", checkpoint.format->label);
  }

private:
  template <class Source, class Read>
  void visit(std::unique_ptr<Source>& file, int rank, Read& read) {
    if (!file || box_.rank != rank) {
      file.reset();
      box_ = restartRankBoxFor(plan.sourceMesh(), rank);
      const auto path = checkpoint.rankPath(rank);
      file = std::make_unique<Source>(path);
      checkIdentity(*file, path, checkpoint.cycle, box_);
    }
    read(*file, box_);
  }
  RestartRankBox box_;
#ifdef USE_ADIOS2
  std::unique_ptr<AdiosRankFile> adios_;
#endif
#ifndef NO_HDF5
  std::unique_ptr<Hdf5RankFile> hdf5_;
#endif
};

RestartReader::RestartReader(const std::string& rootDir,
                             const std::string& slot, std::string& report,
                             const RestartMeshMetadata& destination)
    : checkpoint(resolveCheckpoint(rootDir, slot, report)),
      destination_(destination) {}

RestartReader::~RestartReader() = default;

void RestartReader::releaseBuffers() { context_.reset(); }

RestartReadContext& RestartReader::contextFor(const VCtopology3D* vct) {
  if (!context_)
    context_ =
        std::make_unique<RestartReadContext>(*vct, checkpoint, destination_);
  return *context_;
}

namespace {

void validatePatchState(const PatchRecordFormat& format, const double* state,
                        size_t patches, const std::string& file) {
  for (size_t i = 0; i < format.planes * patches; ++i)
    if (!std::isfinite(state[i]))
      eprintf("Non-finite %s in %s (controller plane %zu, patch %zu)",
              format.stateName, file.c_str(), i / patches, i % patches);
  const double* mean = state + format.meanPlane * patches;
  for (size_t i = 0; i < patches; ++i)
    if (mean[i] < 0)
      eprintf("Negative mean charge in %s in %s (patch %zu)", format.stateName,
              file.c_str(), i);
}

/** Call visit(f, b, c, kb, kc, entry) for every patch of the layout: its
 *  face f, the face's axes b < c, its patches kb, kc of the domain along
 *  them and its entry in the state arrays. */
template <class Layout, class Visit>
void forEachPatch(const Layout& layout, Visit visit) {
  for (int f = 0; f < kFaces; ++f) {
    if (layout.facePatches(f) == 0)
      continue;
    const int b = slowAxis(faceAxis(f)), c = fastAxis(faceAxis(f));
    for (int pc = 0; pc < layout.patches[c]; ++pc)
      for (int pb = 0; pb < layout.patches[b]; ++pb)
        visit(f, b, c, layout.patchStart[b] + pb, layout.patchStart[c] + pc,
              layout.entry(layout.first(f), f, pb, pc));
  }
}

/** Face cells of a patch, as an interval along each of the face's axes. */
struct PatchPiece {
  int begin[2], end[2];
  long long area() const {
    return static_cast<long long>(std::max(0, end[0] - begin[0])) *
           std::max(0, end[1] - begin[1]);
  }
};
/** The face cells the rank of `layout` holds of patch (kb, kc) along the
 *  axes b, c of a face. */
template <class Layout>
PatchPiece patchPiece(const Layout& layout, int f, int b, int c, int kb,
                      int kc) {
  PatchPiece piece;
  layout.patchCells(f, b, kb, piece.begin[0], piece.end[0]);
  layout.patchCells(f, c, kc, piece.begin[1], piece.end[1]);
  return piece;
}
PatchPiece intersect(PatchPiece p, const PatchPiece& q) {
  for (int i = 0; i < 2; ++i) {
    p.begin[i] = std::max(p.begin[i], q.begin[i]);
    p.end[i] = std::min(p.end[i], q.end[i]);
  }
  return p;
}

/** Add to `state` (of the patches of `destination`) what the source rank of
 *  `source` holds of them, by the rules of RestartReader::readPatches;
 *  `covered` counts the face cells of each destination patch restored.
 *  Returns true if the source contributed any face cells. */
template <class Layout>
bool addPatches(const PatchRecordFormat& format, const Layout& source,
                const double* sourceState, const Layout& destination,
                double* state, std::vector<long long>& covered) {
  const size_t n = destination.count(), m = source.count();
  bool contributed = false;
  forEachPatch(destination, [&](int f, int b, int c, int kb, int kc, int d) {
    const int sb = kb - source.patchStart[b], sc = kc - source.patchStart[c];
    if (source.facePatches(f) == 0 || sb < 0 || sb >= source.patches[b] ||
        sc < 0 || sc >= source.patches[c])
      return;
    const PatchPiece mine = patchPiece(destination, f, b, c, kb, kc);
    const PatchPiece theirs = patchPiece(source, f, b, c, kb, kc);
    const long long overlap = intersect(mine, theirs).area();
    if (overlap == 0)
      return;
    const double ofMine = static_cast<double>(overlap) / mine.area();
    const double ofTheirs = static_cast<double>(overlap) / theirs.area();
    const size_t s = source.entry(source.first(f), f, sb, sc);
    for (int plane = 0; plane < format.planes; ++plane)
      state[plane * n + d] += sourceState[plane * m + s] *
                              (format.levels >> plane & 1u ? ofMine : ofTheirs);
    covered[d] += overlap;
    contributed = true;
  });
  return contributed;
}

} // namespace

namespace {

/** Restarting with a binary other than the one that wrote the checkpoint is
 *  allowed but breaks reproducibility, so say so (rank 0, no abort). */
void warnIfDifferentBuild(const RestartCheckpoint& checkpoint) {
  const std::string current = iPic3D::build::signature();
  if (checkpoint.buildSignature == current)
    return;
  std::cout
      << "\n"
      << "=================================================================="
         "=======\n";
  if (checkpoint.buildSignature.empty()) {
    std::cout << "  WARNING: the restart checkpoint does not record the build "
                 "that wrote it\n"
              << "  (older iPIC3D); cannot check that this binary is the "
                 "same.\n";
  } else {
    std::cout << "  WARNING: restarting with a different iPIC3D build than "
                 "the one that wrote\n"
              << "  the checkpoint; the continued run is not reproducible with "
                 "a single binary.\n"
              << "  checkpoint  : " << checkpoint.buildVersion << "\n"
              << "                " << checkpoint.buildSignature << "\n"
              << "  this binary : " << iPic3D::build::version() << "\n"
              << "                " << current << "\n";
  }
  std::cout
      << "=================================================================="
         "=======\n"
      << std::endl;
}

} // namespace

RestartCheckpoint
RestartReader::resolveCheckpoint(const std::string& restartDir,
                                 const std::string& requestedSlot,
                                 std::string& report) {
  if (!defaultFileBackend()) {
    eprintf("Restart requires compiling with USE_ADIOS2 or HDF5 (without "
            "NO_HDF5).");
  }
  const bool root = MPIdata::get_rank() == 0;

  auto checkpoint =
      RestartSlotManager::resolve(restartDir, requestedSlot, report);
  if (!checkpoint.found) {
    if (root) {
      std::cout << "ERROR: no usable restart checkpoint in " << restartDir
                << " (legacy flat restarts are unsupported).\n"
                << report << std::flush;
    }
    MPIdata::exit(1);
  }

  if (!root)
    return checkpoint;

  if (checkpoint.format->backend == FileBackend::SHDF5) {
    printf("\n");
    printf("==================================================================="
           "======\n");
    printf("  WARNING: HDF5 restart is a Beta feature. Use with caution!\n");
    printf("==================================================================="
           "======\n");
    printf("\n");
  }
  std::cout << "[*] Restart checkpoint (" << checkpoint.format->label
            << ") = restart_" << checkpoint.slot
            << ", cycle label = " << checkpoint.cycle << " (requested: "
            << (requestedSlot.empty() ? std::string("latest")
                                      : "restart_" + requestedSlot)
            << ")" << std::endl;
  std::istringstream lines(report);
  for (std::string line; std::getline(lines, line);)
    std::cout << "    WARNING: " << line << "\n";
  std::cout << std::flush;
  warnIfDifferentBuild(checkpoint);
  return checkpoint;
}

// ===========================================================================
// readFields  —  EM fields + species charge densities
// ===========================================================================

void RestartReader::readFields(const VCtopology3D* vct, const Grid* grid,
                               arr3_double Bxn, arr3_double Byn,
                               arr3_double Bzn, arr3_double Ex, arr3_double Ey,
                               arr3_double Ez, arr4_double* rhons_) {
  RestartReadContext& context = contextFor(vct);
  validateDestinationGrid(context.plan, grid);
  if (vct->getCartesian_rank() == 0) {
    printRestartReadSignature("Fields", checkpoint.format, "active-node",
                              checkpoint.cycle);
  }

  const std::array<arr3_double, 3> magnetic{Bxn, Byn, Bzn},
      electric{Ex, Ey, Ez};
  for (const auto& copy : context.plan.nodeCopies()) {
    context.withSource(copy.sourceRank, [&](auto& source,
                                            const RestartRankBox& box) {
      using Source = std::decay_t<decltype(source)>;
      const FieldSelection<typename Source::Shape> region(box.activeNodes,
                                                          copy.sourceLocal);
      auto& buffer = context.fieldBuffer;
      buffer.resize(boxValueCount(copy.sourceLocal));
      auto read = [&](OutputVariable field, int axis, arr3_double dst) {
        source.readField(field, axis, checkpoint.cycle, region, buffer.data());
        scatterActiveNodeBufferToGuardedArray(copy, buffer.data(), dst);
      };
      for (int c = 0; c < 3; ++c)
        read({Quantity::B}, c, magnetic[c]);
      for (int c = 0; c < 3; ++c)
        read({Quantity::E}, c, electric[c]);
      for (int s = 0; s < destination_.ns; ++s) {
        arr3_double rho(rhons_->fetch_arr4()[s], grid->getNXN(), grid->getNYN(),
                        grid->getNZN());
        read({Quantity::Rho, s}, 0, rho);
      }
    });
  }
}

double RestartReader::readPlanetCharge(const VCtopology3D* vct) {
  auto& context = contextFor(vct);
  PlanetCharge share{};
  int missing = 0;
  for (const RestartCopy& copy : context.plan.cellCopies()) {
    const std::string file = checkpoint.rankPath(copy.sourceRank);
    double value = 0.0;
    bool found = false;
    context.withSource(
        copy.sourceRank, [&](auto& source, const RestartRankBox& box) {
          found = source.scalar(RestartCheckpoint::planetChargeName, value);
          if (found) {
            if (!std::isfinite(value))
              eprintf("Non-finite %s in %s",
                      RestartCheckpoint::planetChargeName, file.c_str());
            const double fraction =
                static_cast<double>(boxValueCount(copy.global)) /
                boxValueCount(box.activeCells);
            share.add(value * fraction);
          }
        });
    if (!found)
      missing = 1;
  }
#ifndef NO_MPI
  MPI_Allreduce(MPI_IN_PLACE, &missing, 1, MPI_INT, MPI_MAX,
                MPIdata::get_PicGlobalComm());
#endif
  if (missing && vct->getCartesian_rank() == 0)
    std::cerr << "WARNING: missing " << RestartCheckpoint::planetChargeName
              << " in " << checkpoint.dataDir
              << ". Source ranks without it contribute zero.\n";
  return share.value();
}

template <class Layout>
bool RestartReader::readPatches(const VCtopology3D* vct,
                                const PatchRecordFormat& format,
                                const Layout& destination, double* state,
                                int& cycles) {
  auto& context = contextFor(vct);
  const size_t n = destination.count(), values = format.planes * n;
  std::fill_n(state, values, 0.0);
  std::vector<long long> covered(n, 0);
  cycles = 0;
  int youngest = std::numeric_limits<int>::max();
  for (const RestartCopy& copy : context.plan.cellCopies()) {
    const std::string file = checkpoint.rankPath(copy.sourceRank);
    PatchRecord record{&format, {}, {}};
    RestartBox3D cells;
    bool found = false;
    context.withSource(copy.sourceRank, [&](auto& source, const auto& box) {
      cells = box.activeCells;
      const bool layout = source.array(format.layoutName, record.layout);
      const bool statePresent = source.array(format.stateName, record.state);
      if (layout != statePresent)
        eprintf("Incomplete record of the open faces in %s: missing %s",
                file.c_str(), layout ? format.stateName : format.layoutName);
      found = layout;
    });
    if (!found)
      continue;
    // Keep the domain-wide band bounds when replacing the rank geometry.
    Layout source = destination;
    int sourceCycles = 0, skipped = 0;
    if (!patchLayoutFromInts(format, record.layout, source, sourceCycles,
                             skipped) ||
        source.cellStart[0] != cells.x.begin || source.cells[0] != cells.nx() ||
        source.cellStart[1] != cells.y.begin || source.cells[1] != cells.ny() ||
        source.cellStart[2] != cells.z.begin || source.cells[2] != cells.nz())
      eprintf("Malformed or unsupported %s in %s", format.layoutName,
              file.c_str());
    const size_t m = source.count();
    if (record.state.size() != (skipped + format.planes) * m)
      eprintf("Malformed %s in %s", format.stateName, file.c_str());
    const double* sourceState = record.state.data() + skipped * m;
    validatePatchState(format, sourceState, m, file);
    // The same patches of the domain, with the same cells in them (the masks:
    // a changed upper inflow can leave the number of patches as it was), or
    // none of them is restored
    if (!std::equal(destination.boundaryMasks.begin(),
                    destination.boundaryMasks.end(),
                    record.layout.begin() + kPatchLayoutInts<Layout>) ||
        !std::equal(source.boxStart, source.boxStart + 3,
                    destination.boxStart) ||
        !std::equal(source.boxPatches, source.boxPatches + 3,
                    destination.boxPatches))
      continue;
    if (addPatches(format, source, sourceState, destination, state, covered)) {
      youngest = std::min(youngest, sourceCycles);
      cycles = std::max(cycles, sourceCycles);
    }
  }
  // A rank has one averaging age. All settled ages use the same weight
  // and enable feedback. During warm-up the contributing ages must agree.
  bool whole = youngest == cycles || youngest >= format.settleCycles;
  forEachPatch(destination, [&](int f, int b, int c, int kb, int kc, int d) {
    whole =
        whole && covered[d] == patchPiece(destination, f, b, c, kb, kc).area();
  });
  if (!whole) {
    std::fill_n(state, values, 0.0);
    cycles = 0;
  } else {
    validatePatchState(format, state, n, checkpoint.dataDir);
  }
  return whole;
}
template bool RestartReader::readPatches(const VCtopology3D*,
                                         const PatchRecordFormat&,
                                         const SheathLayout&, double*, int&);
template bool RestartReader::readPatches(const VCtopology3D*,
                                         const PatchRecordFormat&,
                                         const BandPatches&, double*, int&);

bool RestartReader::readOutflowCurrent(const VCtopology3D* vct, unsigned faces,
                                       OutflowCurrent& state) {
  std::vector<double> record;
  auto& context = contextFor(vct);
  // One source rank, all of whose cells this rank takes: the same box
  const auto& copies = context.plan.cellCopies();
  if (copies.size() != 1)
    return false;
  const RestartCopy& copy = copies.front();
  const RestartRankBox source =
      restartRankBoxFor(context.plan.sourceMesh(), copy.sourceRank);
  if (boxValueCount(copy.global) != boxValueCount(source.activeCells))
    return false;
  const std::string file = checkpoint.rankPath(copy.sourceRank);
  bool found = false;
  context.withSource(copy.sourceRank, [&](auto& input, const auto&) {
    found = input.array(kOutflowCurrentName, record);
  });
  for (const double value : record)
    if (!std::isfinite(value))
      eprintf("Non-finite %s in %s", kOutflowCurrentName, file.c_str());
  if (!found || !state.restore(record, faces))
    return false;
  for (const auto& species : state.species)
    if (species.meanCopyCharge < 0)
      eprintf("Negative mean copy charge in %s in %s", kOutflowCurrentName,
              file.c_str());
  return true;
}

// ===========================================================================
// readParticles  —  position, velocity, charge, and optional ID for one species
// ===========================================================================

void RestartReader::readParticles(const VCtopology3D* vct, int species_number,
                                  vector_double& u, vector_double& v,
                                  vector_double& w, vector_double& q,
                                  vector_double& x, vector_double& y,
                                  vector_double& z, vector_cudaPclType_ID& id,
                                  bool trackParticleID) {
  RestartReadContext& context = contextFor(vct);
  if (species_number < 0 || species_number >= destination_.ns) {
    eprintf("ERROR: requested restart species outside destination range");
  }

  if (vct->getCartesian_rank() == 0 && species_number == 0) {
    printRestartReadSignature("Particle", checkpoint.format, "active-cell",
                              checkpoint.cycle);
  }

  const auto backend = checkpoint.format->backend;
  const auto names =
      ParticleDatasets::checkpoint(backend, species_number, checkpoint.cycle);
  auto& spans = context.particleSpans;
  spans.clear();
  auto& layout = context.particleCellLayout;
  for (const auto& copy : context.plan.cellCopies()) {
    context.withSource(copy.sourceRank, [&](auto& source, const auto& box) {
      layout.read(source, box, names, backend);
    });
    layout.appendSpans(copy, spans);
  }
  ParticleDestination dst{u, v, w, q, x, y, z, id, trackParticleID};
  dst.resize(totalParticleSpanCount(spans));
  for (size_t i = 0; i < spans.size();) {
    const auto rank = spans[i].sourceRank;
    const auto first = i;
    size_t count = 0;
    do {
      count += spans[i++].count;
    } while (i < spans.size() && spans[i].sourceRank == rank);
    const ParticleReadGroup group{spans.data() + first, spans.data() + i,
                                  count};
    context.withSource(rank, [&](auto& source, const auto&) {
      dst.readColumns(
          group.count, [&](const char* hdf5, const char* adios, auto* column) {
            const auto key =
                names.path(backend == FileBackend::ADIOS2 ? adios : hdf5);
            if constexpr (std::is_same_v<decltype(column), cudaPclType_ID*>) {
              if (!source.contains(key)) {
                std::fill_n(column, group.count, PARTICLE_ID_INVALID);
                return;
              }
            }
            source.readColumn(key, group, column);
          });
    });
  }
}
