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

#include "phdf5.h"

#ifdef PHDF5
#include "BuildInfoHDF5.h"
#include "Collective.h"
#include "VCtopology3D.h"
#include "errors.h"
#include "ipichdf5.h"
#include <iomanip>
#include <sstream>

namespace {
std::array<hsize_t, 3> h5shape(const std::array<int, 3>& shape) {
  return {hsize_t(shape[0]), hsize_t(shape[1]), hsize_t(shape[2])};
}
} // namespace

void ParallelHdf5Writer::write(int cycle) {
  std::ostringstream path;
  path << cycleFilePrefix(col_.getSaveDirName(), col_.getSimName())
       << std::setfill('0') << std::setw(kParallelHdf5CycleWidth) << cycle
       << kParallelHdf5Extension;
  const auto filename = path.str();
  auto check = [&](auto result, const char* operation) {
    if (result < 0)
      eprintf("Parallel HDF5 failed for %s in %s", operation, filename.c_str());
    return result;
  };

  const hid_t access = check(H5Pcreate(H5P_FILE_ACCESS), "file access");
  MPI_Info info;
  checkOutputMPI(MPI_Info_create(&info), "MPI_Info_create", filename);
  auto hint = [&](const char* key, const char* value) {
    checkOutputMPI(MPI_Info_set(info, key, value), key, filename);
  };
  hint("striping_factor", "16");
  hint("striping_unit", "262144");
  hint("cb_buffer_size", "2097152");
  hint("romio_cb_write", "enable");
  check(H5Pset_fapl_mpio(access, topology_.getFieldComm(), info),
        "MPI file access");
  checkOutputMPI(MPI_Info_free(&info), "MPI_Info_free", filename);
  const hid_t file =
      check(H5Fcreate(filename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, access),
            "create file");
  check(H5Pclose(access), "close access properties");
  iPic3D::build::writeHDF5Attributes(file);

  for (const char* name : {"Fields", "Particles", "Parameters"}) {
    if (std::string_view(name) == "Particles" &&
        col_.getParticlesOutputCycle() <= 0)
      continue;
    const hid_t group = check(
        H5Gcreate2(file, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), name);
    check(H5Gclose(group), name);
  }
  const hsize_t axes = 3;
  const double lengths[] = {col_.getLx(), col_.getLy(), col_.getLz()};
  const int cells[] = {col_.getNxc(), col_.getNyc(), col_.getNzc()};
  check(H5LTmake_dataset_double(file, "/Parameters/LxLyLz", 1, &axes, lengths),
        "LxLyLz");
  check(H5LTmake_dataset_int(file, "/Parameters/ncell", 1, &axes, cells),
        "ncell");

  // Chunk dimensions are collective metadata. Only the hyperslab extent and
  // offset vary by rank, including when the last rank has fewer cells.
  const auto global = h5shape(nodes_.global);
  const auto local = h5shape(nodes_.local);
  const auto offset = h5shape(nodes_.offset);
  const auto chunk = h5shape(col_.largestRankCells());
  const hid_t space =
      check(H5Screate_simple(3, global.data(), nullptr), "file space");
  const hid_t memory =
      check(H5Screate_simple(3, local.data(), nullptr), "memory space");
  check(H5Sselect_hyperslab(space, H5S_SELECT_SET, offset.data(), nullptr,
                            local.data(), nullptr),
        "node selection");
  const hid_t creation =
      check(H5Pcreate(H5P_DATASET_CREATE), "dataset properties");
  check(H5Pset_chunk(creation, 3, chunk.data()), "chunk shape");
  const hid_t transfer =
      check(H5Pcreate(H5P_DATASET_XFER), "transfer properties");
  check(H5Pset_dxpl_mpio(transfer, H5FD_MPIO_COLLECTIVE),
        "collective transfer");

  packed_.forEach(
      col_.getOutputConfig(), fields_, col_.getNs(), nodes_.local,
      [&](OutputVariable var, int axis, const double* data) {
        const auto key = "/Fields/" + var.componentName(axis) + var.suffix("_");
        const hid_t dataset =
            check(H5Dcreate2(file, key.c_str(), H5T_NATIVE_DOUBLE, space,
                             H5P_DEFAULT, creation, H5P_DEFAULT),
                  key.c_str());
        check(
            H5Dwrite(dataset, H5T_NATIVE_DOUBLE, memory, space, transfer, data),
            key.c_str());
        check(H5Dclose(dataset), key.c_str());
      });

  check(H5Pclose(transfer), "close transfer properties");
  check(H5Pclose(creation), "close dataset properties");
  check(H5Sclose(memory), "close memory space");
  check(H5Sclose(space), "close file space");
  check(H5Fclose(file), "close file");
}
#endif
