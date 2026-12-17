#ifndef CHECKPOINT_OUTPUT_H
#define CHECKPOINT_OUTPUT_H

#include "OpenFacePatches.h"
#include "OutflowCurrent.h"
#include "OutputBackend.h"
#include "OutputTagConfig.h"
#include "ParticleSample.h"
#include "RestartParticleCellMetadata.h"

/** A single checkpoint job. The output lane owns the controller records.
 *  IOManager keeps the views and solver-owned host arrays alive until the
 *  job finishes, independently of any simultaneous sampled particle output. */
struct CheckpointOutput {
  int cycle;
  double planetCharge;
  const std::vector<ParticleView>& particles;
  const RestartParticleCellMetadata& cells;
  PatchRecords openFaces;
  std::vector<double> outflowCurrent;

  // Both writers consume these same arrays. Only the particle paths vary.
  template <class Write>
  void forEachArray(FileBackend backend, Write write) const {
    write(ParticleDatasets::dimensions(backend), cells.activeCellDims);
    for (size_t s = 0; s < cells.species.size(); ++s) {
      const auto names = ParticleDatasets::checkpoint(backend, s, cycle);
      const auto& layout = cells.species[s];
      write(names.path(names.offsets), layout.cellOffsets);
      write(names.path(names.counts), layout.cellCounts);
    }
    for (const PatchRecord& control : openFaces) {
      if (control.layout.empty())
        continue;
      write(control.format->layoutName, control.layout);
      write(control.format->stateName, control.state);
    }
    if (!outflowCurrent.empty())
      write(kOutflowCurrentName, outflowCurrent);
  }
};

#endif
