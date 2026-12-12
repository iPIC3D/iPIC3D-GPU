/* iPIC3D was originally developed by Stefano Markidis and Giovanni Lapenta.
 * This release was contributed by Alec Johnson and Ivy Bo Peng.
 * Publications that use results from iPIC3D need to properly cite
 * 'S. Markidis, G. Lapenta, and Rizwan-uddin. "Multi-scale simulations of
 * plasma with iPIC3D." Mathematics and Computers in Simulation 80.7 (2010):
 * 1509-1519.'
 *
 *        Copyright 2015 KTH Royal Institute of Technology
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "ParallelIO.h"
#include "BuildInfo.h"
#include "Collective.h"
#include "FieldOutput.h"
#include "VCtopology3D.h"
#include "debug.h"
#include "errors.h"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>

OwnedNodes::OwnedNodes(const Grid3DCU& grid, const CollectiveIO& col,
                       const VCtopology3D& topology)
    : global{col.getNxc() + 1, col.getNyc() + 1, col.getNzc() + 1},
      local{grid.get_nxc_r() + topology.isXupper(),
            grid.get_nyc_r() + topology.isYupper(),
            grid.get_nzc_r() + topology.isZupper()},
      offset{grid.getCellOffsetX(), grid.getCellOffsetY(),
             grid.getCellOffsetZ()} {}

// A failed split collective cannot safely be retried with a reused buffer.
void checkOutputMPI(int error, const char* operation, const std::string& path) {
  if (error == MPI_SUCCESS)
    return;
  char message[MPI_MAX_ERROR_STRING];
  int length = 0;
  MPI_Error_string(error, message, &length);
  eprintf("%s failed for %s: %.*s", operation, path.c_str(), length, message);
}

namespace {
/**
 * @brief Header of a BINARY STRUCTURED_POINTS legacy VTK file, with the build
 *        identity as dataset field data (BuildInfo.h) between the geometry and
 *        POINT_DATA. The binary strings can contain any byte, so callers use
 *        size() as the data offset, not strlen().
 * @param pointData The lines after POINT_DATA (VECTORS/SCALARS ...).
 */
static std::string vtkHeader(const std::string& description,
                             const std::array<int, 3>& dims,
                             const CollectiveIO& col,
                             const std::string& pointData) {
  // A distributed mesh can exceed INT_MAX nodes even when each rank fits
  // in one MPI count.
  const std::uint64_t points = std::uint64_t(dims[0]) * dims[1] * dims[2];
  char geometry[512];
  snprintf(geometry, sizeof(geometry),
           "# vtk DataFile Version 2.0\n"
           "%s from iPIC3D\n"
           "BINARY\n"
           "DATASET STRUCTURED_POINTS\n"
           "DIMENSIONS %d %d %d\n"
           "ORIGIN 0 0 0\n"
           "SPACING %f %f %f\n",
           description.c_str(), dims[0], dims[1], dims[2], col.getDx(),
           col.getDy(), col.getDz());
  return std::string(geometry) + iPic3D::build::vtkFieldData() + "POINT_DATA " +
         std::to_string(points) + "\n" + pointData;
}

/** Store of fillNodesXFastest for the VTK files: float32, big-endian (the
 *  legacy VTK binary order) on a little-endian machine. */
struct vtkFloat {
  const std::uint16_t one = 1;
  const bool swap = *reinterpret_cast<const unsigned char*>(&one) != 0;
  float operator()(double x) const {
    float f = (float)x;
    if (swap) {
      uint32_t u;
      std::memcpy(&u, &f, sizeof u);
      u = __builtin_bswap32(u);
      std::memcpy(&f, &u, sizeof f);
    }
    return f;
  }
};

std::string vtkDescription(OutputVariable v) {
  const std::string prefix =
      v.species < 0 ? "Total " : "Species " + std::to_string(v.species) + " ";
  switch (v.kind) {
  case Quantity::B:
    return "Magnetic Field";
  case Quantity::E:
    return "Electric Field";
  case Quantity::J:
    return prefix + "current";
  case Quantity::Rho:
    return prefix + (v.species < 0 ? "charge density" : "density");
  case Quantity::Pressure:
    return prefix + "pressure " + v.name();
  case Quantity::HeatFlux:
    return prefix + "heat flux " + v.name();
  }
  return "";
}
} // namespace

VTKWriter::VTKWriter(Grid3DCU& grid, EMfields3D& fields, CollectiveIO& col,
                     VCtopology3D& topology)
    : fields_(fields), topology_(topology),
      nonblocking_(col.getFieldBackend() == FieldBackend::NBCVTK),
      ns_(col.getNs()), nodes_(grid, col, topology) {
  const std::string prefix =
      col.getSaveDirName() + "/" + col.getSimName() + "_";
  std::size_t components = 0;
  col.getOutputConfig().forEach([&](OutputVariable v) {
    const std::string tag = v.name() + v.suffix();
    const std::string pointData =
        v.isVector() ? "VECTORS " + tag + " float\n"
                     : "SCALARS " + tag + " float\nLOOKUP_TABLE default\n";
    datasets_.push_back(
        {v, prefix + tag + "_",
         vtkHeader(vtkDescription(v), nodes_.global, col, pointData)});
    const std::size_t width = v.components();
    components =
        nonblocking_ ? components + width : std::max(components, width);
  });

  if (datasets_.empty())
    return;
  const auto& n = nodes_.local;
  const std::size_t nodes = std::size_t(n[0]) * n[1] * n[2];
  if (nodes > INT_MAX || components > SIZE_MAX / sizeof(float) / nodes)
    eprintf("VTK output exceeds the MPI count or buffer size limit for %s",
            prefix.c_str());
  count_ = static_cast<int>(nodes);

  checkOutputMPI(MPI_Type_contiguous(3, MPI_FLOAT, &xyz_),
                 "MPI_Type_contiguous", prefix);
  checkOutputMPI(MPI_Type_commit(&xyz_), "MPI_Type_commit", prefix);
  auto makeView = [&](MPI_Datatype element, MPI_Datatype& view) {
    // MPI_ORDER_FORTRAN makes the first (X) index vary fastest.
    checkOutputMPI(MPI_Type_create_subarray(3, nodes_.global.data(), n.data(),
                                            nodes_.offset.data(),
                                            MPI_ORDER_FORTRAN, element, &view),
                   "MPI_Type_create_subarray", prefix);
    checkOutputMPI(MPI_Type_commit(&view), "MPI_Type_commit", prefix);
  };
  makeView(xyz_, vectorView_);
  makeView(MPI_FLOAT, scalarView_);
  storage_.reset(new float[components * nodes]);
  float* next = storage_.get();
  for (auto& dataset : datasets_) {
    const bool vector = dataset.variable.isVector();
    dataset.element = vector ? xyz_ : MPI_FLOAT;
    dataset.view = vector ? vectorView_ : scalarView_;
    dataset.buffer = next;
    if (nonblocking_)
      next += nodes * dataset.variable.components();
  }
}

VTKWriter::~VTKWriter() {
  // Destruction may follow MPI_Finalize. Only explicit completion is
  // collective.
  for (const auto& dataset : datasets_)
    if (dataset.file != MPI_FILE_NULL) {
      dprintf(
          "Pending VTK writes at shutdown. IOManager::finalize was missed.\n");
      break;
    }
}

template <int Components, typename Sample>
void VTKWriter::writeVTK(Dataset& dataset, int cycle, Sample&& sample) {
  static_assert(Components == 1 || Components == 3);
  const auto& n = nodes_.local;
  fillNodesXFastest<Components>(dataset.buffer, n[0], n[1], n[2], sample,
                                vtkFloat{});
  prepareFile(dataset, cycle);
  if (!nonblocking_) {
    checkOutputMPI(MPI_File_write_all(dataset.file, dataset.buffer, count_,
                                      dataset.element, MPI_STATUS_IGNORE),
                   "MPI_File_write_all", dataset.prefix);
    checkOutputMPI(MPI_File_close(&dataset.file), "MPI_File_close",
                   dataset.prefix);
  }
}

void VTKWriter::prepareFile(Dataset& d, int cycle) {
  const std::string path = d.prefix + std::to_string(cycle) + ".vtk";
  checkOutputMPI(MPI_File_open(topology_.getFieldComm(), path.c_str(),
                               MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL,
                               &d.file),
                 "MPI_File_open", path);
  // A previous run's build header may be longer.
  checkOutputMPI(MPI_File_set_size(d.file, 0), "MPI_File_set_size", path);
  // Finish truncating on every rank before rank zero writes the header.
  checkOutputMPI(MPI_Barrier(topology_.getFieldComm()), "MPI_Barrier", path);
  const int bytes = static_cast<int>(d.header.size());
  if (topology_.getCartesian_rank() == 0)
    checkOutputMPI(MPI_File_write(d.file, d.header.data(), bytes, MPI_BYTE,
                                  MPI_STATUS_IGNORE),
                   "MPI_File_write", path);
  checkOutputMPI(MPI_File_set_view(d.file, bytes, d.element, d.view, "native",
                                   MPI_INFO_NULL),
                 "MPI_File_set_view", path);
}

void VTKWriter::complete() {
  for (auto& d : datasets_) {
    if (d.file == MPI_FILE_NULL)
      continue;
    checkOutputMPI(MPI_File_write_all_end(d.file, d.buffer, MPI_STATUS_IGNORE),
                   "MPI_File_write_all_end", d.prefix);
    // MPI_File_close resets the handle to MPI_FILE_NULL.
    checkOutputMPI(MPI_File_close(&d.file), "MPI_File_close", d.prefix);
  }
}

void VTKWriter::finalize() {
  complete();
  for (auto* type : {&vectorView_, &scalarView_, &xyz_})
    if (*type != MPI_DATATYPE_NULL)
      checkOutputMPI(MPI_Type_free(type), "MPI_Type_free", "VTK file view");
}

void VTKWriter::write(int cycle) {
  complete();
  for (auto& d : datasets_) {
    const auto v = d.variable;
    if (v.isVector()) {
      const auto xyz = fieldOutput::vectorComponents(fields_, v);
      if (v.kind == Quantity::B) {
        const auto ext = fieldOutput::externalB(fields_);
        writeVTK<3>(d, cycle, [&](int i, int j, int k, double* out) {
          for (int c = 0; c < 3; ++c)
            out[c] = xyz[c].get(i, j, k) + ext[c].get(i, j, k);
        });
      } else {
        writeVTK<3>(d, cycle, [&](int i, int j, int k, double* out) {
          for (int c = 0; c < 3; ++c)
            out[c] = xyz[c].get(i, j, k);
        });
      }
    } else if (v.kind == Quantity::Rho) {
      const auto rho = fieldOutput::density(fields_, v);
      writeVTK<1>(d, cycle, [&](int i, int j, int k, double* out) {
        out[0] = rho.get(i, j, k) * kOutputDensityScale;
      });
    } else {
      const auto data = fieldOutput::tensor(fields_, v);
      if (v.species >= 0) {
        writeVTK<1>(d, cycle, [&](int i, int j, int k, double* out) {
          out[0] = *data.row(v.species, i, j, k);
        });
      } else {
        writeVTK<1>(d, cycle, [&](int i, int j, int k, double* out) {
          double sum = 0.0;
          for (int s = 0; s < ns_; ++s)
            sum += *data.row(s, i, j, k);
          out[0] = sum;
        });
      }
    }
  }

  // Finish all collective opens and file views before starting the split
  // writes. Interleaving them can stall later opens behind pending I/O.
  // Each dataset keeps its own buffer until complete() on the next cycle.
  if (nonblocking_)
    for (auto& d : datasets_)
      checkOutputMPI(
          MPI_File_write_all_begin(d.file, d.buffer, count_, d.element),
          "MPI_File_write_all_begin", d.prefix);
}
