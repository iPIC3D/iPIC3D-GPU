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

#ifndef PHDF5_H
#define PHDF5_H

#ifdef PHDF5
#include "FieldOutput.h"
#include "ParallelIO.h"

/** Each output cycle gets a new collective file. All datasets in it use
 *  the same local slab, chunk dimensions and selection in global nodes. */
class ParallelHdf5Writer {
  const OwnedNodes nodes_;
  CollectiveIO& col_;
  EMfields3D& fields_;
  VCtopology3D& topology_;
  fieldOutput::PackedFields packed_;

public:
  ParallelHdf5Writer(Grid3DCU& grid, EMfields3D& fields, CollectiveIO& col,
                     VCtopology3D& topology)
      : nodes_(grid, col, topology), col_(col), fields_(fields),
        topology_(topology) {}
  void write(int cycle);
};
#endif
#endif
