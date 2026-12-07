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

#ifndef NO_HDF5
#include "PSKhdf5adaptor.h"
#include "BuildInfoHDF5.h"
#include "errors.h"
#include <algorithm>
#include <array>
#include <memory>

using namespace PSK;

void HDF5OutputAdaptor::open(const std::string& name) {
  _hdf5_file_id =
      H5Fcreate(name.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  if (_hdf5_file_id < 0) {
    eprintf("Could not create %s", name.c_str());
  }
  iPic3D::build::writeHDF5Attributes(_hdf5_file_id);
}

void HDF5OutputAdaptor::open_append(const std::string& name) {
  H5E_BEGIN_TRY {
    _hdf5_file_id =
        H5Fcreate(name.c_str(), H5F_ACC_EXCL, H5P_DEFAULT, H5P_DEFAULT);
  }
  H5E_END_TRY;
  if (_hdf5_file_id >= 0) {
    iPic3D::build::writeHDF5Attributes(_hdf5_file_id);
    return;
  }
  _hdf5_file_id = H5Fopen(name.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
  if (_hdf5_file_id < 0) {
    eprintf("Could not open %s for append", name.c_str());
  }
}

void HDF5OutputAdaptor::close() {
  if (H5Fclose(_hdf5_file_id) < 0) {
    eprintf("H5Fclose failed");
  }
  _hdf5_file_id = -1;
}

/** The sizes of a Dimens as HDF5 takes them. */
static std::vector<hsize_t> hdf5Dims(const Dimens& dimens) {
  std::vector<hsize_t> dims(dimens.size());
  for (int i = 0; i < dimens.size(); ++i)
    dims[i] = dimens[i];
  return dims;
}

void HDF5OutputAdaptor::write_dataset(const std::string& tag, hid_t type,
                                      const std::vector<hsize_t>& dims,
                                      const void* data, bool overwrite) {
  if (tag.empty() || dims.empty()) {
    eprintf("Missing HDF5 dataset name or dimensions");
  }
  const hid_t space = H5Screate_simple(dims.size(), dims.data(), nullptr);
  const htri_t exists =
      overwrite ? H5LTpath_valid(_hdf5_file_id, tag.c_str(), false) : 0;
  if (space < 0 || exists < 0) {
    eprintf("Could not prepare HDF5 dataset %s", tag.c_str());
  }

  hid_t dataset;
  if (exists) {
    dataset = H5Dopen2(_hdf5_file_id, tag.c_str(), H5P_DEFAULT);
    const hid_t stored = H5Dget_space(dataset);
    if (stored < 0 || H5Sextent_equal(stored, space) <= 0) {
      eprintf("Cannot overwrite HDF5 dataset %s with different dimensions",
              tag.c_str());
    }
    H5Sclose(stored);
  } else {
    const hid_t links = H5Pcreate(H5P_LINK_CREATE);
    if (H5Pset_create_intermediate_group(links, 1) < 0) {
      eprintf("Could not configure HDF5 groups for %s", tag.c_str());
    }
    dataset = H5Dcreate2(_hdf5_file_id, tag.c_str(), type, space, links,
                         H5P_DEFAULT, H5P_DEFAULT);
    H5Pclose(links);
  }
  if (dataset < 0 ||
      H5Dwrite(dataset, type, space, H5S_ALL, H5P_DEFAULT, data) < 0 ||
      H5Dclose(dataset) < 0 || H5Sclose(space) < 0) {
    eprintf("Writing HDF5 dataset %s failed", tag.c_str());
  }
}

void HDF5OutputAdaptor::write(const std::string& tag, int i_value) {
  write_dataset(tag, H5T_NATIVE_INT, {1}, &i_value, true);
}

void HDF5OutputAdaptor::write(const std::string& tag, long i_value) {
  write_dataset(tag, H5T_NATIVE_LONG, {1}, &i_value, true);
}

void HDF5OutputAdaptor::write(const std::string& tag, const Dimens dimens,
                              const int* i_array) {
  write_dataset(tag, H5T_NATIVE_INT, hdf5Dims(dimens), i_array, true);
}

void HDF5OutputAdaptor::write(const std::string& tag, const Dimens dimens,
                              const long* i_array) {
  write_dataset(tag, H5T_NATIVE_LONG, hdf5Dims(dimens), i_array, false);
}

void HDF5OutputAdaptor::write(const std::string& tag, const Dimens dimens,
                              const longid* i_array) {
  write_dataset(tag, H5T_NATIVE_UINT64, hdf5Dims(dimens), i_array, false);
}

namespace {
template <class T>
void writeVector(HDF5OutputAdaptor& out, const std::string& tag,
                 const Dimens& dims, const std::vector<T>& values) {
  if (dims.nels() > values.size()) {
    eprintf("Too few values for HDF5 dataset %s", tag.c_str());
  }
  out.write(tag, dims, values.data());
}

// Pack one contiguous row at a time. A 2D input has one plane.
template <class T, class Row>
void writeRows(HDF5OutputAdaptor& out, const std::string& tag,
               const Dimens& dims, int rank, Row row, double scale = 1.0) {
  if (dims.size() != rank) {
    eprintf("Expected %d dimensions for %s", rank, tag.c_str());
  }
  const int planes = rank == 3 ? dims[0] : 1;
  const int rows = dims[rank - 2], cols = dims[rank - 1];
  std::unique_ptr<T[]> packed(new T[dims.nels()]);
  if (cols) {
#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < planes; ++i)
      for (int j = 0; j < rows; ++j) {
        const T* src = row(i, j);
        T* dst = packed.get() + (size_t(i) * rows + j) * cols;
        if (scale == 1.0)
          std::copy_n(src, cols, dst);
        else
          for (int k = 0; k < cols; ++k)
            dst[k] = src[k] * scale;
      }
  }
  out.write(tag, dims, packed.get());
}

template <class Row>
void writeField(HDF5OutputAdaptor& out, const std::string& tag,
                const Dimens& dims, std::array<size_t, 3> shape, Row row,
                double scale) {
  if (dims.size() != 3) {
    eprintf("Expected three field dimensions for %s", tag.c_str());
  }
  std::array<int, 3> start;
  for (int axis = 0; axis < 3; ++axis) {
    const size_t count = dims[axis];
    if (count > shape[axis]) {
      eprintf("Field extent exceeds source for %s", tag.c_str());
    }
    // A one-cell interior still has a guard when its source extent is three.
    start[axis] = shape[axis] > count;
  }
  writeRows<double>(
      out, tag, dims, 3,
      [&](int i, int j) { return row(i + start[0], j + start[1], start[2]); },
      scale);
}
} // namespace

void HDF5OutputAdaptor::write(const std::string& tag, const Dimens dims,
                              const std::vector<int>& values) {
  writeVector(*this, tag, dims, values);
}

void HDF5OutputAdaptor::write(const std::string& tag, const Dimens dims,
                              const int*** values) {
  writeRows<int>(*this, tag, dims, 3,
                 [&](int i, int j) { return values[i][j]; });
}

void HDF5OutputAdaptor::write(const std::string& tag, float value) {
  write_dataset(tag, H5T_NATIVE_FLOAT, {1}, &value, false);
}

void HDF5OutputAdaptor::write(const std::string& tag, const Dimens dims,
                              const float* values) {
  write_dataset(tag, H5T_NATIVE_FLOAT, hdf5Dims(dims), values, false);
}

void HDF5OutputAdaptor::write(const std::string& tag, const Dimens dims,
                              const std::vector<float>& values) {
  writeVector(*this, tag, dims, values);
}

void HDF5OutputAdaptor::write(const std::string& tag, const Dimens dims,
                              const float*** values) {
  writeRows<float>(*this, tag, dims, 3,
                   [&](int i, int j) { return values[i][j]; });
}

void HDF5OutputAdaptor::write(const std::string& tag, double value) {
  write_dataset(tag, H5T_NATIVE_DOUBLE, {1}, &value, true);
}

void HDF5OutputAdaptor::write(const std::string& tag, const Dimens dims,
                              const double* values) {
  write_dataset(tag, H5T_NATIVE_DOUBLE, hdf5Dims(dims), values, true);
}

void HDF5OutputAdaptor::write(const std::string& tag, const Dimens dims,
                              const std::vector<double>& values) {
  writeVector(*this, tag, dims, values);
}

void HDF5OutputAdaptor::write(const std::string& tag, const Dimens dims,
                              const_arr3_double field, double scale) {
  writeField(
      *this, tag, dims, {field.dim1(), field.dim2(), field.dim3()},
      [&](int i, int j, int k) { return &field.get(i, j, k); }, scale);
}

void HDF5OutputAdaptor::write(const std::string& tag, const Dimens dims,
                              int species, const_arr4_double field,
                              double scale) {
  if (species < 0 || size_t(species) >= field.dim1()) {
    eprintf("Species index out of range for %s", tag.c_str());
  }
  writeField(
      *this, tag, dims, {field.dim2(), field.dim3(), field.dim4()},
      [&](int i, int j, int k) { return &field.get(species, i, j, k); }, scale);
}

void HDF5OutputAdaptor::write(const std::string& tag, const Dimens dims,
                              double** values) {
  writeRows<double>(*this, tag, dims, 2,
                    [&](int, int j) { return values[j + 1] + 1; });
}

void HDF5OutputAdaptor::write(const std::string& tag, const Dimens dims,
                              int slice, const_arr3_double field) {
  if (dims.size() != 2 || size_t(dims[0]) + 1 > field.dim1() ||
      size_t(dims[1]) + 1 > field.dim2() || slice < 0 ||
      size_t(slice) >= field.dim3()) {
    eprintf("Invalid field slice for %s", tag.c_str());
  }
  std::unique_ptr<double[]> packed(new double[dims.nels()]);
  for (int i = 0; i < dims[0]; ++i)
    for (int j = 0; j < dims[1]; ++j)
      packed[size_t(i) * dims[1] + j] = field.get(i + 1, j + 1, slice);
  write(tag, dims, packed.get());
}
#endif
