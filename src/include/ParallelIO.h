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

#ifndef PARALLEL_IO_H
#define PARALLEL_IO_H

#include "OutputTagConfig.h"
#include "ipicfwd.h"
#include <array>
#include <memory>
#include <mpi.h>
#include <string>
#include <vector>

void checkOutputMPI(int error, const char* operation, const std::string& path);

// XYZ order. The uppermost rank writes the final node even on periodic axes.
struct OwnedNodes {
  std::array<int, 3> global, local, offset;
  OwnedNodes(const Grid3DCU& grid, const CollectiveIO& col,
             const VCtopology3D& topology);
};

/** One stable buffer per outstanding split collective. Blocking writes
 *  share a single buffer since they finish before the next dataset starts. */
class VTKWriter {
public:
  VTKWriter(Grid3DCU& grid, EMfields3D& fields, CollectiveIO& col,
            VCtopology3D& topology);
  ~VTKWriter();
  void write(int cycle);
  void finalize();

private:
  void complete();
  struct Dataset {
    OutputVariable variable;
    std::string prefix, header;
    float* buffer = nullptr;
    MPI_File file = MPI_FILE_NULL;
    MPI_Datatype element = MPI_DATATYPE_NULL, view = MPI_DATATYPE_NULL;
  };

  template <int Components, typename Sample>
  void writeVTK(Dataset& dataset, int cycle, Sample&& sample);
  void prepareFile(Dataset& dataset, int cycle);

  EMfields3D& fields_;
  VCtopology3D& topology_;
  const bool nonblocking_;
  const int ns_;
  const OwnedNodes nodes_;
  int count_ = 0;
  MPI_Datatype xyz_ = MPI_DATATYPE_NULL;
  MPI_Datatype vectorView_ = MPI_DATATYPE_NULL, scalarView_ = MPI_DATATYPE_NULL;
  std::unique_ptr<float[]> storage_;
  std::vector<Dataset> datasets_;
};

#endif // PARALLEL_IO_H
