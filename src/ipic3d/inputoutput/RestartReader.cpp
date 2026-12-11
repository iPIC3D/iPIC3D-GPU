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
#include "OpenFaceSheath.h"
#include "OutflowCurrent.h"
#include "RestartRemapPlan.h"
#include "VCtopology3D.h"
#include "debug.h"    // eprintf
#include "ipicdefs.h" // DVECWIDTH
#include "ipichdf5.h" // HDF5 headers (guarded by NO_HDF5)
#include "ipicmath.h" // roundup_to_multiple

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef USE_ADIOS2
#include "adios2.h"
#endif

using std::string;

namespace {

RestartMeshMetadata
makeDestinationMeshForRestart(const RestartMeshMetadata& source,
                              const VCtopology3D* vct) {
  RestartMeshMetadata destination = source;
  destination.xlen = vct->getXLEN();
  destination.ylen = vct->getYLEN();
  destination.zlen = vct->getZLEN();
  destination.nranks = vct->getNprocs();
  destination.periodicX = vct->getPERIODICX();
  destination.periodicY = vct->getPERIODICY();
  destination.periodicZ = vct->getPERIODICZ();
  destination.periodicParticleX = vct->getPERIODICX_P();
  destination.periodicParticleY = vct->getPERIODICY_P();
  destination.periodicParticleZ = vct->getPERIODICZ_P();
  destination.valid = true;
  return destination;
}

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

std::string restartRankFilePath(const std::string& restartDir,
                                const std::string& backend, int rank) {
  return restartDir + "/" + RestartSlotManager::rankFileName(backend, rank);
}

std::string restartBackendLabel(const std::string& backend) {
  if (backend == "adios2")
    return "ADIOS2";
  if (backend == "hdf5")
    return "HDF5";
  return backend;
}

void printRestartReadSignature(const char* objectName,
                               const std::string& backend,
                               const char* remapKind, int cycle) {
  std::cout << "[*] " << objectName << " Restarting ("
            << restartBackendLabel(backend) << ") with " << remapKind
            << " remap from cycle label: " << cycle << std::endl;
}

size_t boxValueCount(const RestartBox3D& box) {
  return static_cast<size_t>(box.nx()) * static_cast<size_t>(box.ny()) *
         static_cast<size_t>(box.nz());
}

template <typename T>
void scatterActiveNodeBufferToGuardedArray(const RestartNodeCopy& copy,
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
  long long offset = 0;
  long long count = 0;
};

struct RestartParticleChunkBuffers {
  std::vector<double> u;
  std::vector<double> v;
  std::vector<double> w;
  std::vector<double> q;
  std::vector<double> x;
  std::vector<double> y;
  std::vector<double> z;
  std::vector<cudaPclType_ID> id;

  void resize(size_t count, bool trackParticleID) {
    u.resize(count);
    v.resize(count);
    w.resize(count);
    q.resize(count);
    x.resize(count);
    y.resize(count);
    z.resize(count);
    if (trackParticleID) {
      id.resize(count);
      std::fill(id.begin(), id.end(), PARTICLE_ID_INVALID);
    } else {
      id.clear();
    }
  }
};

int activeCellLinearIndex(int ix, int iy, int iz,
                          const std::array<int, 3>& dims) {
  return ix + iy * dims[0] + iz * dims[0] * dims[1];
}

void validateSourceActiveCellDims(const RestartCellCopy& copy,
                                  const RestartMeshMetadata& sourceMesh,
                                  const std::array<int, 3>& dims) {
  const RestartRankBox sourceBox =
      restartRankBoxFor(sourceMesh, copy.sourceRank);
  if (dims[0] != sourceBox.activeCells.nx() ||
      dims[1] != sourceBox.activeCells.ny() ||
      dims[2] != sourceBox.activeCells.nz()) {
    eprintf("ERROR: restart particle active-cell metadata dimensions "
            "do not match the source rank active-cell box");
  }
}

void appendMergedSpan(std::vector<ParticleReadSpan>& spans,
                      const ParticleReadSpan& span) {
  if (span.count <= 0)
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

void appendParticleSpansForCopy(const RestartCellCopy& copy,
                                const std::array<int, 3>& activeCellDims,
                                const std::vector<int>& cellOffsets,
                                const std::vector<int>& cellCounts,
                                std::vector<ParticleReadSpan>& spans) {
  const int expectedCells =
      activeCellDims[0] * activeCellDims[1] * activeCellDims[2];
  if (static_cast<int>(cellOffsets.size()) != expectedCells ||
      static_cast<int>(cellCounts.size()) != expectedCells) {
    eprintf("ERROR: restart particle cell metadata size mismatch");
  }

  for (int iz = copy.sourceLocal.z.begin; iz < copy.sourceLocal.z.end; ++iz) {
    for (int iy = copy.sourceLocal.y.begin; iy < copy.sourceLocal.y.end; ++iy) {
      const int firstCell = activeCellLinearIndex(copy.sourceLocal.x.begin, iy,
                                                  iz, activeCellDims);
      const int lastCell = activeCellLinearIndex(copy.sourceLocal.x.end - 1, iy,
                                                 iz, activeCellDims);

      const long long begin = cellOffsets[firstCell];
      const long long end =
          static_cast<long long>(cellOffsets[lastCell]) + cellCounts[lastCell];

      ParticleReadSpan span;
      span.sourceRank = copy.sourceRank;
      span.offset = begin;
      span.count = end - begin;
      appendMergedSpan(spans, span);
    }
  }
}

struct RestartParticleCellLayout {
  std::array<int, 3> activeCellDims = {{0, 0, 0}};
  std::vector<int> offsets;
  std::vector<int> counts;

  size_t activeCellCount() const {
    return static_cast<size_t>(activeCellDims[0]) *
           static_cast<size_t>(activeCellDims[1]) *
           static_cast<size_t>(activeCellDims[2]);
  }
};

long long totalParticleSpanCount(const std::vector<ParticleReadSpan>& spans) {
  long long total = 0;
  for (const ParticleReadSpan& span : spans)
    total += span.count;
  return total;
}

void resizeParticleVectors(long long totalParticles, vector_double& u,
                           vector_double& v, vector_double& w, vector_double& q,
                           vector_double& x, vector_double& y, vector_double& z,
                           vector_cudaPclType_ID& id, bool trackParticleID) {
  if (totalParticles > std::numeric_limits<int>::max()) {
    eprintf("ERROR: restart particle count exceeds int-supported "
            "ParticleSoAHost size");
  }

  const int nop = static_cast<int>(totalParticles);
  const int padded_nop = roundup_to_multiple(nop, DVECWIDTH);

  u.reserve(padded_nop);
  v.reserve(padded_nop);
  w.reserve(padded_nop);
  q.reserve(padded_nop);
  x.reserve(padded_nop);
  y.reserve(padded_nop);
  z.reserve(padded_nop);
  if (trackParticleID)
    id.reserve(padded_nop);

  u.resize(nop);
  v.resize(nop);
  w.resize(nop);
  q.resize(nop);
  x.resize(nop);
  y.resize(nop);
  z.resize(nop);
  if (trackParticleID) {
    id.resize(nop);
  } else {
    id.clear();
  }
}

void copyChunkToParticleVectors(const RestartParticleChunkBuffers& buffers,
                                size_t count, long long destinationOffset,
                                vector_double& u, vector_double& v,
                                vector_double& w, vector_double& q,
                                vector_double& x, vector_double& y,
                                vector_double& z, vector_cudaPclType_ID& id,
                                bool trackParticleID) {
  const size_t dst = static_cast<size_t>(destinationOffset);
  std::copy_n(buffers.u.data(), count, &u[dst]);
  std::copy_n(buffers.v.data(), count, &v[dst]);
  std::copy_n(buffers.w.data(), count, &w[dst]);
  std::copy_n(buffers.q.data(), count, &q[dst]);
  std::copy_n(buffers.x.data(), count, &x[dst]);
  std::copy_n(buffers.y.data(), count, &y[dst]);
  std::copy_n(buffers.z.data(), count, &z[dst]);
  if (trackParticleID) {
    std::copy_n(buffers.id.data(), count, &id[dst]);
  }
}

constexpr long long kRestartParticleChunkSize = 1LL << 20;

template <typename ReadChunk>
void readParticleSpanChunks(const ParticleReadSpan& span,
                            RestartParticleChunkBuffers& buffers,
                            long long& destinationOffset, vector_double& u,
                            vector_double& v, vector_double& w,
                            vector_double& q, vector_double& x,
                            vector_double& y, vector_double& z,
                            vector_cudaPclType_ID& id, bool trackParticleID,
                            ReadChunk readChunk) {
  long long remaining = span.count;
  long long sourceOffset = span.offset;
  while (remaining > 0) {
    const size_t chunk = static_cast<size_t>(
        std::min<long long>(remaining, kRestartParticleChunkSize));

    readChunk(sourceOffset, chunk, buffers);
    copyChunkToParticleVectors(buffers, chunk, destinationOffset, u, v, w, q, x,
                               y, z, id, trackParticleID);

    sourceOffset += static_cast<long long>(chunk);
    destinationOffset += static_cast<long long>(chunk);
    remaining -= static_cast<long long>(chunk);
  }
}

#ifdef USE_ADIOS2

std::string dimsToString(const adios2::Dims& dims) {
  std::stringstream ss;
  ss << "{";
  for (size_t i = 0; i < dims.size(); ++i) {
    if (i > 0)
      ss << ", ";
    ss << dims[i];
  }
  ss << "}";
  return ss.str();
}

bool beginLastAdiosStep(adios2::Engine& engine, int last_cycle) {
  const auto stepNum = engine.Steps();
  for (unsigned int step = 0; engine.BeginStep() == adios2::StepStatus::OK;
       ++step) {
    if (step < stepNum - 1) {
      engine.EndStep();
      continue;
    }

    int fileCycle = -1;
    engine.Get<int>("cycle", fileCycle, adios2::Mode::Sync);
    if (fileCycle != last_cycle) {
      engine.EndStep();
      eprintf("restart cycle label in source rank file does not "
              "match the selected checkpoint label");
    }
    return true;
  }
  return false;
}

class AdiosActiveNodeRemapReader {
public:
  void readInto(adios2::IO& io, adios2::Engine& engine,
                const std::string& variableName, const RestartNodeCopy& copy,
                const RestartMeshMetadata& sourceMesh, arr3_double dst) {
    auto var = io.InquireVariable<cudaCommonType>(variableName);
    if (!var) {
      eprintf("ERROR: ADIOS2 restart variable %s is missing",
              variableName.c_str());
    }

    const RestartRankBox sourceBox =
        restartRankBoxFor(sourceMesh, copy.sourceRank);
    const adios2::Dims expectedShape = {
        static_cast<size_t>(sourceBox.activeNodes.nx()),
        static_cast<size_t>(sourceBox.activeNodes.ny()),
        static_cast<size_t>(sourceBox.activeNodes.nz())};
    const adios2::Dims actualShape = var.Shape();
    if (actualShape != expectedShape) {
      const std::string expected = dimsToString(expectedShape);
      const std::string actual = dimsToString(actualShape);
      eprintf("ERROR: ADIOS2 restart variable %s has shape %s, "
              "expected source active-node shape %s",
              variableName.c_str(), actual.c_str(), expected.c_str());
    }

    const adios2::Dims start = {static_cast<size_t>(copy.sourceLocal.x.begin),
                                static_cast<size_t>(copy.sourceLocal.y.begin),
                                static_cast<size_t>(copy.sourceLocal.z.begin)};
    const adios2::Dims count = {static_cast<size_t>(copy.sourceLocal.nx()),
                                static_cast<size_t>(copy.sourceLocal.ny()),
                                static_cast<size_t>(copy.sourceLocal.nz())};

    buffer_.resize(boxValueCount(copy.sourceLocal));
    var.SetSelection({start, count});
    engine.Get<cudaCommonType>(var, buffer_.data(), adios2::Mode::Sync);

    scatterActiveNodeBufferToGuardedArray(copy, buffer_.data(), dst);
  }

private:
  std::vector<cudaCommonType> buffer_;
};

class AdiosParticleRemapReader {
public:
  void readMetadata(adios2::IO& io, adios2::Engine& engine, int species,
                    const RestartCellCopy& copy,
                    const RestartMeshMetadata& sourceMesh,
                    RestartParticleCellLayout& layout) {
    auto dimsVar = io.InquireVariable<int>("activeCellDims");
    if (!dimsVar) {
      eprintf("ERROR: ADIOS2 restart activeCellDims variable is missing");
    }
    int dimsRaw[3] = {0, 0, 0};
    dimsVar.SetSelection({{0}, {3}});
    engine.Get<int>(dimsVar, dimsRaw, adios2::Mode::Sync);

    layout.activeCellDims = {{dimsRaw[0], dimsRaw[1], dimsRaw[2]}};
    validateSourceActiveCellDims(copy, sourceMesh, layout.activeCellDims);

    const std::string spec = std::to_string(species);
    auto offsetsVar = io.InquireVariable<int>("part" + spec + "CellOffsets");
    auto countsVar = io.InquireVariable<int>("part" + spec + "CellCounts");
    if (!offsetsVar || !countsVar) {
      eprintf("ERROR: ADIOS2 restart particle cell metadata is missing");
    }

    const size_t activeCells = layout.activeCellCount();
    layout.offsets.resize(activeCells);
    layout.counts.resize(activeCells);
    offsetsVar.SetSelection({{0}, {activeCells}});
    countsVar.SetSelection({{0}, {activeCells}});
    engine.Get<int>(offsetsVar, layout.offsets.data(), adios2::Mode::Sync);
    engine.Get<int>(countsVar, layout.counts.data(), adios2::Mode::Sync);
  }

  void readChunk(adios2::IO& io, adios2::Engine& engine, int species,
                 long long offset, size_t count,
                 RestartParticleChunkBuffers& buffers, bool trackParticleID) {
    buffers.resize(count, trackParticleID);
    const std::string prefix = "part" + std::to_string(species);

    readDoubleVariable(io, engine, prefix + "VelocityU", offset, count,
                       buffers.u.data());
    readDoubleVariable(io, engine, prefix + "VelocityV", offset, count,
                       buffers.v.data());
    readDoubleVariable(io, engine, prefix + "VelocityW", offset, count,
                       buffers.w.data());
    readDoubleVariable(io, engine, prefix + "charge", offset, count,
                       buffers.q.data());
    readDoubleVariable(io, engine, prefix + "PositionX", offset, count,
                       buffers.x.data());
    readDoubleVariable(io, engine, prefix + "PositionY", offset, count,
                       buffers.y.data());
    readDoubleVariable(io, engine, prefix + "PositionZ", offset, count,
                       buffers.z.data());
    if (trackParticleID)
      readIDVariableIfPresent(io, engine, prefix + "ID", offset, count,
                              buffers.id.data());
  }

private:
  void readDoubleVariable(adios2::IO& io, adios2::Engine& engine,
                          const std::string& variableName, long long offset,
                          size_t count, double* dst) {
    auto var = io.InquireVariable<cudaCommonType>(variableName);
    if (!var) {
      eprintf("ERROR: ADIOS2 restart variable %s is missing",
              variableName.c_str());
    }

    var.SetSelection({{static_cast<size_t>(offset)}, {count}});
    engine.Get<cudaCommonType>(var, dst, adios2::Mode::Sync);
  }

  void readIDVariableIfPresent(adios2::IO& io, adios2::Engine& engine,
                               const std::string& variableName,
                               long long offset, size_t count,
                               cudaPclType_ID* dst) {
    auto var = io.InquireVariable<cudaPclType_ID>(variableName);
    if (!var) {
      auto legacyVar = io.InquireVariable<cudaCommonType>(variableName);
      if (!legacyVar)
        return;

      std::vector<cudaCommonType> legacy(count);
      legacyVar.SetSelection({{static_cast<size_t>(offset)}, {count}});
      engine.Get<cudaCommonType>(legacyVar, legacy.data(), adios2::Mode::Sync);
      for (size_t i = 0; i < count; ++i) {
        dst[i] = static_cast<cudaPclType_ID>(legacy[i]);
      }
      return;
    }

    var.SetSelection({{static_cast<size_t>(offset)}, {count}});
    engine.Get<cudaPclType_ID>(var, dst, adios2::Mode::Sync);
  }
};

#endif

#ifndef NO_HDF5

class Hdf5ActiveNodeRemapReader {
public:
  void readInto(hid_t file_id, const std::string& datasetPath,
                const RestartNodeCopy& copy,
                const RestartMeshMetadata& sourceMesh, arr3_double dst) {
    hid_t dataset_id = H5Dopen2(file_id, datasetPath.c_str(), H5P_DEFAULT);
    if (dataset_id < 0) {
      eprintf("ERROR: could not open dataset %s", datasetPath.c_str());
    }

    hid_t file_space = H5Dget_space(dataset_id);
    hsize_t dims[3] = {0, 0, 0};
    const int ndims = H5Sget_simple_extent_dims(file_space, dims, NULL);
    if (ndims != 3) {
      H5Sclose(file_space);
      H5Dclose(dataset_id);
      eprintf("ERROR: HDF5 restart dataset %s is not rank-3",
              datasetPath.c_str());
    }

    const RestartRankBox sourceBox =
        restartRankBoxFor(sourceMesh, copy.sourceRank);
    const hsize_t expected[3] = {
        static_cast<hsize_t>(sourceBox.activeNodes.nx()),
        static_cast<hsize_t>(sourceBox.activeNodes.ny()),
        static_cast<hsize_t>(sourceBox.activeNodes.nz())};
    if (dims[0] != expected[0] || dims[1] != expected[1] ||
        dims[2] != expected[2]) {
      H5Sclose(file_space);
      H5Dclose(dataset_id);
      eprintf("ERROR: HDF5 restart dataset %s has unexpected "
              "source active-node shape",
              datasetPath.c_str());
    }

    const hsize_t start[3] = {static_cast<hsize_t>(copy.sourceLocal.x.begin),
                              static_cast<hsize_t>(copy.sourceLocal.y.begin),
                              static_cast<hsize_t>(copy.sourceLocal.z.begin)};
    const hsize_t count[3] = {static_cast<hsize_t>(copy.sourceLocal.nx()),
                              static_cast<hsize_t>(copy.sourceLocal.ny()),
                              static_cast<hsize_t>(copy.sourceLocal.nz())};

    H5Sselect_hyperslab(file_space, H5S_SELECT_SET, start, NULL, count, NULL);
    hid_t mem_space = H5Screate_simple(3, count, NULL);

    buffer_.resize(boxValueCount(copy.sourceLocal));
    const herr_t status = H5Dread(dataset_id, H5T_NATIVE_DOUBLE, mem_space,
                                  file_space, H5P_DEFAULT, buffer_.data());

    H5Sclose(mem_space);
    H5Sclose(file_space);
    H5Dclose(dataset_id);

    if (status < 0) {
      eprintf("ERROR: could not read hyperslab from HDF5 restart "
              "dataset %s",
              datasetPath.c_str());
    }

    scatterActiveNodeBufferToGuardedArray(copy, buffer_.data(), dst);
  }

private:
  std::vector<double> buffer_;
};

class Hdf5ParticleRemapReader {
public:
  void readMetadata(hid_t file_id, int species, int last_cycle,
                    const RestartCellCopy& copy,
                    const RestartMeshMetadata& sourceMesh,
                    RestartParticleCellLayout& layout) {
    readIntDataset(file_id, "/particles/active_cell_dims", dimsBuffer_);
    if (dimsBuffer_.size() != 3) {
      eprintf("ERROR: HDF5 restart active_cell_dims has invalid size");
    }
    layout.activeCellDims = {{dimsBuffer_[0], dimsBuffer_[1], dimsBuffer_[2]}};
    validateSourceActiveCellDims(copy, sourceMesh, layout.activeCellDims);

    const std::string cycle = "cycle_" + std::to_string(last_cycle);
    const std::string speciesPath =
        "/particles/species_" + std::to_string(species);

    readIntDataset(file_id, speciesPath + "/cell_offsets/" + cycle,
                   layout.offsets);
    readIntDataset(file_id, speciesPath + "/cell_counts/" + cycle,
                   layout.counts);
  }

  void readChunk(hid_t file_id, int species, int last_cycle, long long offset,
                 size_t count, RestartParticleChunkBuffers& buffers,
                 bool trackParticleID) {
    buffers.resize(count, trackParticleID);
    const std::string cycle = "cycle_" + std::to_string(last_cycle);
    const std::string speciesPath =
        "/particles/species_" + std::to_string(species);

    readDoubleSelection(file_id, speciesPath + "/u/" + cycle, offset, count,
                        buffers.u.data());
    readDoubleSelection(file_id, speciesPath + "/v/" + cycle, offset, count,
                        buffers.v.data());
    readDoubleSelection(file_id, speciesPath + "/w/" + cycle, offset, count,
                        buffers.w.data());
    readDoubleSelection(file_id, speciesPath + "/q/" + cycle, offset, count,
                        buffers.q.data());
    readDoubleSelection(file_id, speciesPath + "/x/" + cycle, offset, count,
                        buffers.x.data());
    readDoubleSelection(file_id, speciesPath + "/y/" + cycle, offset, count,
                        buffers.y.data());
    readDoubleSelection(file_id, speciesPath + "/z/" + cycle, offset, count,
                        buffers.z.data());
    if (trackParticleID)
      readIDSelectionIfPresent(file_id, speciesPath + "/ID/" + cycle, offset,
                               count, buffers.id.data());
  }

private:
  void readIntDataset(hid_t file_id, const std::string& datasetPath,
                      std::vector<int>& dst) {
    hid_t dataset_id = H5Dopen2(file_id, datasetPath.c_str(), H5P_DEFAULT);
    if (dataset_id < 0) {
      eprintf("ERROR: could not open HDF5 restart dataset %s",
              datasetPath.c_str());
    }

    hid_t space_id = H5Dget_space(dataset_id);
    hsize_t dims[1] = {0};
    const int ndims = H5Sget_simple_extent_dims(space_id, dims, NULL);
    if (ndims != 1) {
      H5Sclose(space_id);
      H5Dclose(dataset_id);
      eprintf("ERROR: HDF5 restart dataset %s is not rank-1",
              datasetPath.c_str());
    }

    dst.resize(static_cast<size_t>(dims[0]));
    const herr_t status = H5Dread(dataset_id, H5T_NATIVE_INT, H5S_ALL, H5S_ALL,
                                  H5P_DEFAULT, dst.data());
    H5Sclose(space_id);
    H5Dclose(dataset_id);

    if (status < 0) {
      eprintf("ERROR: could not read HDF5 restart dataset %s",
              datasetPath.c_str());
    }
  }

  template <typename T>
  void readSelection(hid_t file_id, const std::string& datasetPath,
                     hid_t nativeType, long long offset, size_t count, T* dst) {
    hid_t dataset_id = H5Dopen2(file_id, datasetPath.c_str(), H5P_DEFAULT);
    if (dataset_id < 0) {
      eprintf("ERROR: could not open HDF5 restart dataset %s",
              datasetPath.c_str());
    }

    hid_t file_space = H5Dget_space(dataset_id);
    hsize_t dims[1] = {0};
    const int ndims = H5Sget_simple_extent_dims(file_space, dims, NULL);
    if (ndims != 1) {
      H5Sclose(file_space);
      H5Dclose(dataset_id);
      eprintf("ERROR: HDF5 restart dataset %s is not rank-1",
              datasetPath.c_str());
    }
    if (offset < 0 || offset + static_cast<long long>(count) >
                          static_cast<long long>(dims[0])) {
      H5Sclose(file_space);
      H5Dclose(dataset_id);
      eprintf("ERROR: HDF5 restart particle selection is outside "
              "dataset %s",
              datasetPath.c_str());
    }

    const hsize_t start[1] = {static_cast<hsize_t>(offset)};
    const hsize_t selectedCount[1] = {static_cast<hsize_t>(count)};
    H5Sselect_hyperslab(file_space, H5S_SELECT_SET, start, NULL, selectedCount,
                        NULL);
    hid_t mem_space = H5Screate_simple(1, selectedCount, NULL);

    const herr_t status = H5Dread(dataset_id, nativeType, mem_space, file_space,
                                  H5P_DEFAULT, dst);

    H5Sclose(mem_space);
    H5Sclose(file_space);
    H5Dclose(dataset_id);

    if (status < 0) {
      eprintf("ERROR: could not read HDF5 restart particle selection "
              "from %s",
              datasetPath.c_str());
    }
  }

  void readDoubleSelection(hid_t file_id, const std::string& datasetPath,
                           long long offset, size_t count, double* dst) {
    readSelection(file_id, datasetPath, H5T_NATIVE_DOUBLE, offset, count, dst);
  }

  void readIDSelectionIfPresent(hid_t file_id, const std::string& datasetPath,
                                long long offset, size_t count,
                                cudaPclType_ID* dst) {
    const htri_t exists = H5Lexists(file_id, datasetPath.c_str(), H5P_DEFAULT);
    if (exists <= 0)
      return;

    readSelection(file_id, datasetPath, H5T_NATIVE_UINT64, offset, count, dst);
  }

  std::vector<int> dimsBuffer_;
};

#endif

struct RestartReadContext {
  RestartReadContext(const std::string& restartDir_, int lastCycle_,
                     const VCtopology3D* vct, RestartCheckpoint checkpoint_)
      : checkpoint(std::move(checkpoint_)),
        destinationMesh(makeDestinationMeshForRestart(checkpoint.mesh, vct)),
        plan(checkpoint.mesh, destinationMesh, vct->getCartesian_rank()),
        restartDir(restartDir_), lastCycle(lastCycle_),
        rank(vct->getCartesian_rank()), xlen(vct->getXLEN()),
        ylen(vct->getYLEN()), zlen(vct->getZLEN()), nranks(vct->getNprocs()) {}

  bool matches(const std::string& restartDir_, int lastCycle_,
               const VCtopology3D* vct) const {
    return restartDir == restartDir_ && lastCycle == lastCycle_ &&
           rank == vct->getCartesian_rank() && xlen == vct->getXLEN() &&
           ylen == vct->getYLEN() && zlen == vct->getZLEN() &&
           nranks == vct->getNprocs();
  }

  void validateGridOnce(const Grid* grid) {
    if (!gridValidated) {
      validateDestinationGrid(plan, grid);
      gridValidated = true;
    }
  }

  RestartCheckpoint checkpoint;
  RestartMeshMetadata destinationMesh;
  RestartRemapPlan plan;
  std::string restartDir;
  int lastCycle = -1;
  int rank = 0;
  int xlen = 0;
  int ylen = 0;
  int zlen = 0;
  int nranks = 0;
  bool gridValidated = false;
  RestartParticleCellLayout particleCellLayout;
  RestartParticleChunkBuffers particleBuffers;
  std::vector<ParticleReadSpan> particleSpans;
#ifdef USE_ADIOS2
  AdiosActiveNodeRemapReader adiosFieldReader;
  AdiosParticleRemapReader adiosParticleReader;
#endif
#ifndef NO_HDF5
  Hdf5ActiveNodeRemapReader hdf5FieldReader;
  Hdf5ParticleRemapReader hdf5ParticleReader;
#endif
};

std::unique_ptr<RestartReadContext> restartReadContext;

RestartReadContext& contextForRestartRead(const std::string& restartDir,
                                          int lastCycle,
                                          const VCtopology3D* vct,
                                          const Grid* grid) {
  if (restartReadContext &&
      restartReadContext->matches(restartDir, lastCycle, vct)) {
    if (grid)
      restartReadContext->validateGridOnce(grid);
    return *restartReadContext;
  }

  RestartCheckpoint checkpoint = RestartSlotManager::readManifest(restartDir);
  if (!checkpoint.found) {
    eprintf("ERROR: restart directory %s does not contain a restart "
            "manifest",
            restartDir.c_str());
  }
  if (!checkpoint.mesh.valid) {
    eprintf("ERROR: restart manifest is missing source mesh metadata");
  }
  if (checkpoint.cycle != lastCycle) {
    eprintf("ERROR: selected restart cycle label %d does not match "
            "manifest cycle label %d",
            lastCycle, checkpoint.cycle);
  }

  std::unique_ptr<RestartReadContext> newContext(new RestartReadContext(
      restartDir, lastCycle, vct, std::move(checkpoint)));
  if (grid)
    newContext->validateGridOnce(grid);
  restartReadContext = std::move(newContext);
  return *restartReadContext;
}

#ifdef USE_ADIOS2

void readAdiosFieldsRemapped(RestartReadContext& context, arr3_double Bxn,
                             arr3_double Byn, arr3_double Bzn, arr3_double Ex,
                             arr3_double Ey, arr3_double Ez, arr4_double* rhons,
                             int ns, const Grid* grid) {
  const RestartRemapPlan& plan = context.plan;

  for (const RestartNodeCopy& copy : plan.nodeCopies()) {
    const std::string name_file = restartRankFilePath(
        context.restartDir, context.checkpoint.backend, copy.sourceRank);

    adios2::ADIOS adios;
    adios2::IO ioField =
        adios.DeclareIO("FieldRestartRemap" + std::to_string(copy.sourceRank));
    ioField.SetEngine("BP5");
    adios2::Engine engineField = ioField.Open(name_file, adios2::Mode::Read);

    if (!beginLastAdiosStep(engineField, context.lastCycle)) {
      engineField.Close();
      eprintf("ERROR: ADIOS2 restart file did not contain a readable step");
    }

    context.adiosFieldReader.readInto(ioField, engineField, "Bx", copy,
                                      plan.sourceMesh(), Bxn);
    context.adiosFieldReader.readInto(ioField, engineField, "By", copy,
                                      plan.sourceMesh(), Byn);
    context.adiosFieldReader.readInto(ioField, engineField, "Bz", copy,
                                      plan.sourceMesh(), Bzn);
    context.adiosFieldReader.readInto(ioField, engineField, "Ex", copy,
                                      plan.sourceMesh(), Ex);
    context.adiosFieldReader.readInto(ioField, engineField, "Ey", copy,
                                      plan.sourceMesh(), Ey);
    context.adiosFieldReader.readInto(ioField, engineField, "Ez", copy,
                                      plan.sourceMesh(), Ez);

    for (int i = 0; i < ns; i++) {
      arr3_double rhoSpecies(rhons->fetch_arr4()[i], grid->getNXN(),
                             grid->getNYN(), grid->getNZN());
      context.adiosFieldReader.readInto(ioField, engineField,
                                        "rhosSpecies" + std::to_string(i), copy,
                                        plan.sourceMesh(), rhoSpecies);
    }

    engineField.EndStep();
    engineField.Close();
  }
}

void collectAdiosParticleSpans(RestartReadContext& context, int species,
                               std::vector<ParticleReadSpan>& spans) {
  const RestartRemapPlan& plan = context.plan;

  for (const RestartCellCopy& copy : plan.cellCopies()) {
    const std::string name_file = restartRankFilePath(
        context.restartDir, context.checkpoint.backend, copy.sourceRank);

    adios2::ADIOS adios;
    adios2::IO ioParticle = adios.DeclareIO("ParticleRestartMetadata" +
                                            std::to_string(copy.sourceRank));
    ioParticle.SetEngine("BP5");
    adios2::Engine engineParticle =
        ioParticle.Open(name_file, adios2::Mode::Read);

    if (!beginLastAdiosStep(engineParticle, context.lastCycle)) {
      engineParticle.Close();
      eprintf("ERROR: ADIOS2 restart particle file did not contain "
              "a readable step");
    }

    context.adiosParticleReader.readMetadata(ioParticle, engineParticle,
                                             species, copy, plan.sourceMesh(),
                                             context.particleCellLayout);
    appendParticleSpansForCopy(copy, context.particleCellLayout.activeCellDims,
                               context.particleCellLayout.offsets,
                               context.particleCellLayout.counts, spans);

    engineParticle.EndStep();
    engineParticle.Close();
  }
}

void readAdiosParticlesRemapped(RestartReadContext& context, int species,
                                vector_double& u, vector_double& v,
                                vector_double& w, vector_double& q,
                                vector_double& x, vector_double& y,
                                vector_double& z, vector_cudaPclType_ID& id,
                                bool trackParticleID) {
  std::vector<ParticleReadSpan>& spans = context.particleSpans;
  spans.clear();
  collectAdiosParticleSpans(context, species, spans);

  const long long totalParticles = totalParticleSpanCount(spans);
  resizeParticleVectors(totalParticles, u, v, w, q, x, y, z, id,
                        trackParticleID);
  if (totalParticles == 0)
    return;

  long long destinationOffset = 0;
  size_t spanIndex = 0;
  while (spanIndex < spans.size()) {
    const int sourceRank = spans[spanIndex].sourceRank;
    const std::string name_file = restartRankFilePath(
        context.restartDir, context.checkpoint.backend, sourceRank);

    adios2::ADIOS adios;
    adios2::IO ioParticle =
        adios.DeclareIO("ParticleRestartRead" + std::to_string(sourceRank));
    ioParticle.SetEngine("BP5");
    adios2::Engine engineParticle =
        ioParticle.Open(name_file, adios2::Mode::Read);

    if (!beginLastAdiosStep(engineParticle, context.lastCycle)) {
      engineParticle.Close();
      eprintf("ERROR: ADIOS2 restart particle file did not contain "
              "a readable step");
    }

    while (spanIndex < spans.size() &&
           spans[spanIndex].sourceRank == sourceRank) {
      const ParticleReadSpan& span = spans[spanIndex];
      readParticleSpanChunks(span, context.particleBuffers, destinationOffset,
                             u, v, w, q, x, y, z, id, trackParticleID,
                             [&](long long sourceOffset, size_t chunk,
                                 RestartParticleChunkBuffers& buffers) {
                               context.adiosParticleReader.readChunk(
                                   ioParticle, engineParticle, species,
                                   sourceOffset, chunk, buffers,
                                   trackParticleID);
                             });
      ++spanIndex;
    }

    engineParticle.EndStep();
    engineParticle.Close();
  }
}

#endif

#ifndef NO_HDF5

void readHdf5FieldsRemapped(RestartReadContext& context, arr3_double Bxn,
                            arr3_double Byn, arr3_double Bzn, arr3_double Ex,
                            arr3_double Ey, arr3_double Ez, arr4_double* rhons,
                            int ns, const Grid* grid) {
  const RestartRemapPlan& plan = context.plan;
  const std::string cycle_str = "cycle_" + std::to_string(context.lastCycle);

  for (const RestartNodeCopy& copy : plan.nodeCopies()) {
    const std::string name_file = restartRankFilePath(
        context.restartDir, context.checkpoint.backend, copy.sourceRank);

    hid_t file_id = H5Fopen(name_file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file_id < 0) {
      eprintf("ERROR: could not open HDF5 restart file: %s", name_file.c_str());
    }

    context.hdf5FieldReader.readInto(file_id, "/fields/Bx/" + cycle_str, copy,
                                     plan.sourceMesh(), Bxn);
    context.hdf5FieldReader.readInto(file_id, "/fields/By/" + cycle_str, copy,
                                     plan.sourceMesh(), Byn);
    context.hdf5FieldReader.readInto(file_id, "/fields/Bz/" + cycle_str, copy,
                                     plan.sourceMesh(), Bzn);
    context.hdf5FieldReader.readInto(file_id, "/fields/Ex/" + cycle_str, copy,
                                     plan.sourceMesh(), Ex);
    context.hdf5FieldReader.readInto(file_id, "/fields/Ey/" + cycle_str, copy,
                                     plan.sourceMesh(), Ey);
    context.hdf5FieldReader.readInto(file_id, "/fields/Ez/" + cycle_str, copy,
                                     plan.sourceMesh(), Ez);

    for (int i = 0; i < ns; i++) {
      arr3_double rhoSpecies(rhons->fetch_arr4()[i], grid->getNXN(),
                             grid->getNYN(), grid->getNZN());
      const string dsPath =
          "/moments/species_" + std::to_string(i) + "/rho/" + cycle_str;
      context.hdf5FieldReader.readInto(file_id, dsPath, copy, plan.sourceMesh(),
                                       rhoSpecies);
    }

    H5Fclose(file_id);
  }
}

void collectHdf5ParticleSpans(RestartReadContext& context, int species,
                              std::vector<ParticleReadSpan>& spans) {
  const RestartRemapPlan& plan = context.plan;

  for (const RestartCellCopy& copy : plan.cellCopies()) {
    const std::string name_file = restartRankFilePath(
        context.restartDir, context.checkpoint.backend, copy.sourceRank);

    hid_t file_id = H5Fopen(name_file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file_id < 0) {
      eprintf("ERROR: could not open HDF5 restart file: %s", name_file.c_str());
    }

    context.hdf5ParticleReader.readMetadata(file_id, species, context.lastCycle,
                                            copy, plan.sourceMesh(),
                                            context.particleCellLayout);
    appendParticleSpansForCopy(copy, context.particleCellLayout.activeCellDims,
                               context.particleCellLayout.offsets,
                               context.particleCellLayout.counts, spans);
    H5Fclose(file_id);
  }
}

void readHdf5ParticlesRemapped(RestartReadContext& context, int species,
                               vector_double& u, vector_double& v,
                               vector_double& w, vector_double& q,
                               vector_double& x, vector_double& y,
                               vector_double& z, vector_cudaPclType_ID& id,
                               bool trackParticleID) {
  std::vector<ParticleReadSpan>& spans = context.particleSpans;
  spans.clear();
  collectHdf5ParticleSpans(context, species, spans);

  const long long totalParticles = totalParticleSpanCount(spans);
  resizeParticleVectors(totalParticles, u, v, w, q, x, y, z, id,
                        trackParticleID);
  if (totalParticles == 0)
    return;

  long long destinationOffset = 0;
  size_t spanIndex = 0;
  while (spanIndex < spans.size()) {
    const int sourceRank = spans[spanIndex].sourceRank;
    const std::string name_file = restartRankFilePath(
        context.restartDir, context.checkpoint.backend, sourceRank);

    hid_t file_id = H5Fopen(name_file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file_id < 0) {
      eprintf("ERROR: could not open HDF5 restart file: %s", name_file.c_str());
    }

    while (spanIndex < spans.size() &&
           spans[spanIndex].sourceRank == sourceRank) {
      const ParticleReadSpan& span = spans[spanIndex];
      readParticleSpanChunks(span, context.particleBuffers, destinationOffset,
                             u, v, w, q, x, y, z, id, trackParticleID,
                             [&](long long sourceOffset, size_t chunk,
                                 RestartParticleChunkBuffers& buffers) {
                               context.hdf5ParticleReader.readChunk(
                                   file_id, species, context.lastCycle,
                                   sourceOffset, chunk, buffers,
                                   trackParticleID);
                             });
      ++spanIndex;
    }

    H5Fclose(file_id);
  }
}

#endif

// A missing scalar identifies an older checkpoint. Type, shape and read
// errors in a present scalar are checkpoint errors.
#ifdef USE_ADIOS2
template <class Read>
bool readAdiosRankState(const std::string& file, int cycle, Read read) {
  adios2::ADIOS adios;
  auto io = adios.DeclareIO("RankStateRestart");
  io.SetEngine("BP5");
  auto engine = io.Open(file, adios2::Mode::Read);
  if (!beginLastAdiosStep(engine, cycle))
    eprintf("No readable ADIOS2 restart step in %s", file.c_str());
  const bool found = read(io, engine);
  engine.EndStep();
  engine.Close();
  return found;
}

bool readAdiosPlanetCharge(const std::string& file, int cycle, double& value) {
  return readAdiosRankState(file, cycle, [&](auto& io, auto& engine) {
    const char* name = RestartCheckpoint::planetChargeName;
    if (io.VariableType(name).empty())
      return false;
    auto var = io.template InquireVariable<double>(name);
    if (!var || var.ShapeID() != adios2::ShapeID::GlobalValue)
      eprintf("Expected a scalar double for %s in %s", name, file.c_str());
    engine.Get(var, value, adios2::Mode::Sync);
    return true;
  });
}
#endif

#ifndef NO_HDF5
bool readHdf5PlanetCharge(const std::string& path, double& value) {
  const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  const char* name = RestartCheckpoint::planetChargeName;
  const htri_t found = H5Lexists(file, name, H5P_DEFAULT);
  if (found < 0) {
    eprintf("Could not look up %s in %s", name, path.c_str());
  }
  if (found) {
    const hid_t dataset = H5Dopen2(file, name, H5P_DEFAULT);
    const hid_t space = H5Dget_space(dataset);
    const hid_t type = H5Dget_type(dataset);
    if (space < 0 || type < 0 || H5Tget_class(type) != H5T_FLOAT ||
        H5Tget_size(type) != sizeof(double) ||
        H5Sget_simple_extent_ndims(space) > 1 ||
        H5Sget_simple_extent_npoints(space) != 1 ||
        H5Dread(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT,
                &value) < 0) {
      eprintf("Expected a scalar double for %s in %s", name, path.c_str());
    }
    H5Tclose(type);
    H5Sclose(space);
    H5Dclose(dataset);
  }
  H5Fclose(file);
  return found > 0;
}
#endif

// The sheath of the open-inflow faces of a source rank: false if its file
// has none.  A present array of another type or shape is a checkpoint error.
#if defined(USE_ADIOS2) || !defined(NO_HDF5)
bool hasSheathRecord(bool layout, bool state, const std::string& file) {
  if (layout != state)
    eprintf("Incomplete sheath checkpoint in %s: missing %s", file.c_str(),
            layout ? kSheathStateName : kSheathLayoutName);
  return layout;
}
#endif

#ifdef USE_ADIOS2
template <class T>
bool getAdiosArray(adios2::IO& io, adios2::Engine& engine, const char* name,
                   const std::string& file, std::vector<T>& values) {
  if (io.VariableType(name).empty())
    return false;
  auto var = io.InquireVariable<T>(name);
  if (!var || var.ShapeID() != adios2::ShapeID::GlobalArray ||
      var.Shape().size() != 1) {
    eprintf("Expected a one-dimensional array for %s in %s", name,
            file.c_str());
  }
  values.resize(var.Shape()[0]);
  var.SetSelection({adios2::Dims{0}, adios2::Dims{values.size()}});
  engine.Get(var, values.data(), adios2::Mode::Sync);
  return true;
}

bool readAdiosSheath(const std::string& file, int cycle,
                     SheathCheckpoint& sheath) {
  return readAdiosRankState(file, cycle, [&](auto& io, auto& engine) {
    const bool layout =
        getAdiosArray(io, engine, kSheathLayoutName, file, sheath.layout);
    const bool state =
        getAdiosArray(io, engine, kSheathStateName, file, sheath.state);
    return hasSheathRecord(layout, state, file);
  });
}
#endif

#ifndef NO_HDF5
template <class T>
bool readHdf5Array(hid_t file, const char* name, hid_t memoryType,
                   H5T_class_t typeClass, const std::string& path,
                   std::vector<T>& values) {
  const htri_t found = H5Lexists(file, name, H5P_DEFAULT);
  if (found < 0) {
    eprintf("Could not look up %s in %s", name, path.c_str());
  }
  if (!found)
    return false;
  const hid_t dataset = H5Dopen2(file, name, H5P_DEFAULT);
  const hid_t space = H5Dget_space(dataset);
  const hid_t type = H5Dget_type(dataset);
  if (space < 0 || type < 0 || H5Tget_class(type) != typeClass ||
      H5Tget_size(type) != sizeof(T) ||
      H5Sget_simple_extent_ndims(space) != 1) {
    eprintf("Expected a one-dimensional array for %s in %s", name,
            path.c_str());
  }
  values.resize(H5Sget_simple_extent_npoints(space));
  if (!values.empty() && H5Dread(dataset, memoryType, H5S_ALL, H5S_ALL,
                                 H5P_DEFAULT, values.data()) < 0) {
    eprintf("Could not read %s in %s", name, path.c_str());
  }
  H5Tclose(type);
  H5Sclose(space);
  H5Dclose(dataset);
  return true;
}

bool readHdf5Sheath(const std::string& path, SheathCheckpoint& sheath) {
  const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  const bool layout = readHdf5Array(file, kSheathLayoutName, H5T_NATIVE_INT,
                                    H5T_INTEGER, path, sheath.layout);
  const bool state = readHdf5Array(file, kSheathStateName, H5T_NATIVE_DOUBLE,
                                   H5T_FLOAT, path, sheath.state);
  H5Fclose(file);
  return hasSheathRecord(layout, state, path);
}
#endif

void checkFiniteSheathState(const double* state, size_t patches,
                            const std::string& file) {
  for (size_t i = 0; i < kSheathCheckpointFields.size(patches); ++i)
    if (!std::isfinite(state[i]))
      eprintf("Non-finite %s in %s (controller plane %zu, patch %zu)",
              kSheathStateName, file.c_str(), i / patches, i % patches);
}

/** Call visit(f, b, c, kb, kc, entry) for every patch of the layout: its
 *  face f, the face's axes b < c, its patches kb, kc of the domain along
 *  them and its entry in the state arrays. */
template <class Visit>
void forEachSheathPatch(const SheathLayout& layout, Visit visit) {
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
PatchPiece patchPiece(const SheathLayout& layout, int b, int c, int kb,
                      int kc) {
  PatchPiece piece;
  layout.patchCells(b, kb, piece.begin[0], piece.end[0]);
  layout.patchCells(c, kc, piece.begin[1], piece.end[1]);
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
 *  `source` holds of them, by the rules of RestartReader::readOpenFaceSheath;
 *  `covered` counts the face cells of each destination patch restored.
 *  Returns true if the source contributed any face cells. */
bool addSheathPatches(const SheathLayout& source, const double* sourceState,
                      const SheathLayout& destination,
                      std::vector<double>& state,
                      std::vector<long long>& covered) {
  const size_t n = destination.count(), m = source.count();
  bool contributed = false;
  forEachSheathPatch(destination, [&](int f, int b, int c, int kb, int kc,
                                      int d) {
    const int sb = kb - source.patchStart[b], sc = kc - source.patchStart[c];
    if (source.facePatches(f) == 0 || sb < 0 || sb >= source.patches[b] ||
        sc < 0 || sc >= source.patches[c])
      return;
    const PatchPiece mine = patchPiece(destination, b, c, kb, kc);
    const PatchPiece theirs = patchPiece(source, b, c, kb, kc);
    const long long overlap = intersect(mine, theirs).area();
    if (overlap == 0)
      return;
    const double ofMine = static_cast<double>(overlap) / mine.area();
    const double ofTheirs = static_cast<double>(overlap) / theirs.area();
    const size_t s = source.entry(source.first(f), f, sb, sc);
    const auto add = [&](SheathField field, double weight) {
      state[kSheathCheckpointFields.offset(field, n) + d] +=
          sourceState[kSheathCheckpointFields.offset(field, m) + s] * weight;
    };
    add(SheathField::Ledger, ofTheirs);
    add(SheathField::Mean, ofTheirs);
    add(SheathField::Level, ofMine);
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
  if (RestartSlotManager::defaultBackend().empty()) {
    eprintf("Restart requires compiling with USE_ADIOS2 or HDF5 (without "
            "NO_HDF5).");
  }
  const bool root = MPIdata::get_rank() == 0;

  // Rank 0 checks the slots (manifests and every rank file) and chooses;
  // the other ranks load the chosen slot, so a file system that shows the
  // ranks different states cannot split the run between two checkpoints.
  report.clear();
  RestartCheckpoint checkpoint;
  char chosen = 0;
  if (root) {
    checkpoint = RestartSlotManager::resolve(restartDir, requestedSlot, report);
    if (checkpoint.found)
      chosen = checkpoint.slot[0];
  }
#ifndef NO_MPI
  MPI_Bcast(&chosen, 1, MPI_CHAR, 0, MPIdata::get_PicGlobalComm());
#endif

  if (chosen == 0) {
    if (root) {
      std::cout << "ERROR: no usable restart checkpoint in " << restartDir
                << " (legacy flat restarts are unsupported).\n"
                << report << std::flush;
    }
    MPIdata::exit(1);
  }

  if (!root) {
    std::string reason;
    checkpoint = RestartSlotManager::loadSlot(
        restartDir, std::string(1, chosen), false, reason);
    if (!checkpoint.found) {
      eprintf("ERROR: cannot read restart_%c selected by rank 0: %s", chosen,
              reason.c_str());
    }
    return checkpoint;
  }

  if (checkpoint.backend == "hdf5") {
    printf("\n");
    printf("==================================================================="
           "======\n");
    printf("  WARNING: HDF5 restart is a Beta feature. Use with caution!\n");
    printf("==================================================================="
           "======\n");
    printf("\n");
  }
  std::cout << "[*] Restart checkpoint ("
            << restartBackendLabel(checkpoint.backend) << ") = restart_"
            << checkpoint.slot << ", cycle label = " << checkpoint.cycle
            << " (requested: "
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
                               arr3_double Ez, arr4_double* rhons_, int ns,
                               const std::string& restartDir, int last_cycle) {
  RestartReadContext& context =
      contextForRestartRead(restartDir, last_cycle, vct, grid);
  if (context.checkpoint.mesh.ns < ns) {
    eprintf("ERROR: restart manifest has fewer species than this run");
  }

  if (vct->getCartesian_rank() == 0) {
    printRestartReadSignature("Fields", context.checkpoint.backend,
                              "active-node", last_cycle);
  }

  // the reader of the backend that wrote the checkpoint, one of this build
  // (RestartSlotManager::isBuilt)
#ifdef USE_ADIOS2
  if (context.checkpoint.backend == "adios2")
    return readAdiosFieldsRemapped(context, Bxn, Byn, Bzn, Ex, Ey, Ez, rhons_,
                                   ns, grid);
#endif
#ifndef NO_HDF5
  if (context.checkpoint.backend == "hdf5")
    return readHdf5FieldsRemapped(context, Bxn, Byn, Bzn, Ex, Ey, Ez, rhons_,
                                  ns, grid);
#endif
  eprintf("ERROR: no reader of %s restarts in this build",
          context.checkpoint.backend.c_str());
}

double RestartReader::readPlanetCharge(const VCtopology3D* vct,
                                       const std::string& restartDir,
                                       int last_cycle) {
  const auto& context =
      contextForRestartRead(restartDir, last_cycle, vct, nullptr);
  PlanetCharge share{};
  int missing = 0;
  for (const RestartCellCopy& copy : context.plan.cellCopies()) {
    const std::string file = restartRankFilePath(
        restartDir, context.checkpoint.backend, copy.sourceRank);
    double value = 0.0;
    bool found = false;
#ifdef USE_ADIOS2
    if (context.checkpoint.backend == "adios2")
      found = readAdiosPlanetCharge(file, last_cycle, value);
#endif
#ifndef NO_HDF5
    if (context.checkpoint.backend == "hdf5")
      found = readHdf5PlanetCharge(file, value);
#endif
    if (!found) {
      missing = 1;
      continue;
    }
    if (!std::isfinite(value)) {
      eprintf("Non-finite %s in %s", RestartCheckpoint::planetChargeName,
              file.c_str());
    }
    const auto source =
        restartRankBoxFor(context.plan.sourceMesh(), copy.sourceRank);
    const double fraction = static_cast<double>(boxValueCount(copy.global)) /
                            boxValueCount(source.activeCells);
    share.add(value * fraction);
  }
#ifndef NO_MPI
  MPI_Allreduce(MPI_IN_PLACE, &missing, 1, MPI_INT, MPI_MAX,
                MPIdata::get_PicGlobalComm());
#endif
  if (missing && vct->getCartesian_rank() == 0)
    std::cerr << "WARNING: missing " << RestartCheckpoint::planetChargeName
              << " in " << restartDir
              << ". Source ranks without it contribute zero.\n";
  return share.value();
}

bool RestartReader::readOpenFaceSheath(
    const VCtopology3D* vct, const std::string& restartDir, int last_cycle,
    const SheathLayout& destination, std::vector<double>& state, int& cycles) {
  const auto& context =
      contextForRestartRead(restartDir, last_cycle, vct, nullptr);
  const size_t n = destination.count();
  state.assign(kSheathCheckpointFields.size(n), 0.0);
  std::vector<long long> covered(n, 0);
  cycles = 0;
  int youngest = std::numeric_limits<int>::max();
  for (const RestartCellCopy& copy : context.plan.cellCopies()) {
    const std::string file = restartRankFilePath(
        restartDir, context.checkpoint.backend, copy.sourceRank);
    SheathCheckpoint sheath;
    bool found = false;
#ifdef USE_ADIOS2
    if (context.checkpoint.backend == "adios2")
      found = readAdiosSheath(file, last_cycle, sheath);
#endif
#ifndef NO_HDF5
    if (context.checkpoint.backend == "hdf5")
      found = readHdf5Sheath(file, sheath);
#endif
    if (!found)
      continue;
    SheathLayout source;
    int sourceCycles = 0;
    SheathFieldRange sourceFields{};
    if (!sheathLayoutFromInts(sheath.layout, source, sourceCycles,
                              sourceFields) ||
        sourceCycles < 0)
      eprintf("Malformed or unsupported %s in %s", kSheathLayoutName,
              file.c_str());
    const size_t m = source.count();
    if (sheath.state.size() != sourceFields.size(m))
      eprintf("Malformed %s in %s", kSheathStateName, file.c_str());
    if (m == 0)
      continue;
    const double* sourceState =
        sheath.state.data() +
        sourceFields.offset(kSheathCheckpointFields.first, m);
    checkFiniteSheathState(sourceState, m, file);
    // the same patches of the domain, or none of them is restored
    if (!std::equal(source.boxStart, source.boxStart + 3,
                    destination.boxStart) ||
        !std::equal(source.boxPatches, source.boxPatches + 3,
                    destination.boxPatches))
      continue;
    if (addSheathPatches(source, sourceState, destination, state, covered)) {
      youngest = std::min(youngest, sourceCycles);
      cycles = std::max(cycles, sourceCycles);
    }
  }
  // A rank has one averaging age. All settled ages use the same weight
  // and enable feedback. During warm-up the contributing ages must agree.
  bool whole = youngest == cycles || youngest >= kSheathSettleCycles;
  forEachSheathPatch(destination, [&](int, int b, int c, int kb, int kc,
                                      int d) {
    whole = whole && covered[d] == patchPiece(destination, b, c, kb, kc).area();
  });
  if (!whole) {
    state.assign(kSheathCheckpointFields.size(n), 0.0);
    cycles = 0;
  } else {
    checkFiniteSheathState(state.data(), n, restartDir);
  }
  return whole;
}

bool RestartReader::readOutflowCurrent(const VCtopology3D* vct,
                                       const std::string& restartDir,
                                       int last_cycle, unsigned faces,
                                       OutflowCurrent& state) {
  std::vector<double> record;
  const auto& context =
      contextForRestartRead(restartDir, last_cycle, vct, nullptr);
  // One source rank, all of whose cells this rank takes: the same box
  const auto& copies = context.plan.cellCopies();
  if (copies.size() != 1)
    return false;
  const RestartCellCopy& copy = copies.front();
  const RestartRankBox source =
      restartRankBoxFor(context.plan.sourceMesh(), copy.sourceRank);
  if (boxValueCount(copy.global) != boxValueCount(source.activeCells))
    return false;
  const std::string file = restartRankFilePath(
      restartDir, context.checkpoint.backend, copy.sourceRank);
  bool found = false;
#ifdef USE_ADIOS2
  if (context.checkpoint.backend == "adios2") {
    found = readAdiosRankState(file, last_cycle, [&](auto& io, auto& engine) {
      return getAdiosArray(io, engine, kOutflowCurrentName, file, record);
    });
  }
#endif
#ifndef NO_HDF5
  if (context.checkpoint.backend == "hdf5") {
    const hid_t h5 = H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    found = readHdf5Array(h5, kOutflowCurrentName, H5T_NATIVE_DOUBLE, H5T_FLOAT,
                          file, record);
    H5Fclose(h5);
  }
#endif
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

void RestartReader::readParticles(
    const VCtopology3D* vct, int species_number, vector_double& u,
    vector_double& v, vector_double& w, vector_double& q, vector_double& x,
    vector_double& y, vector_double& z, vector_cudaPclType_ID& id,
    bool trackParticleID, const std::string& restartDir, int last_cycle) {
  RestartReadContext& context =
      contextForRestartRead(restartDir, last_cycle, vct, nullptr);
  if (species_number >= context.checkpoint.mesh.ns) {
    eprintf("ERROR: requested restart species is not present in checkpoint");
  }

  if (vct->getCartesian_rank() == 0 && species_number == 0) {
    printRestartReadSignature("Particle", context.checkpoint.backend,
                              "active-cell", last_cycle);
  }

#ifdef USE_ADIOS2
  if (context.checkpoint.backend == "adios2")
    return readAdiosParticlesRemapped(context, species_number, u, v, w, q, x, y,
                                      z, id, trackParticleID);
#endif
#ifndef NO_HDF5
  if (context.checkpoint.backend == "hdf5")
    return readHdf5ParticlesRemapped(context, species_number, u, v, w, q, x, y,
                                     z, id, trackParticleID);
#endif
  eprintf("ERROR: no reader of %s restarts in this build",
          context.checkpoint.backend.c_str());
}
