#ifndef ADIOS2_IO_HPP
#define ADIOS2_IO_HPP

#include <string>
#include <vector>

#include "Collective.h"
#include "FieldOutput.h"
#include "Grid3DCU.h"
#include "ParticleSample.h"
#include "VCtopology3D.h"
#include "ipicfwd.h"

#include "adios2.h"

struct CheckpointOutput;

namespace ADIOS2IO {

class ADIOS2Manager {
  // Serial engines. They run on the ADIOS2 output lane without MPI calls.
  adios2::ADIOS adios;
  adios2::IO ioParticle;
  adios2::Engine engineParticle;
  bool particleOpen = false;
  fieldOutput::PackedFields packed_;
  Collective* col;
  VCtopology3D* vct;
  Grid3DCU* grid;
  EMfields3D* EMf;

public:
  void initOutputFiles(bool writeParticles, Collective* col, VCtopology3D* vct,
                       Grid3DCU* grid, EMfields3D* EMf);
  void closeOutputFiles();

  /**
   * @brief Append one particle-output step to the ADIOS2 stream.
   * @param cycle Simulation cycle being written.
   * @param views The particles written of each species (of every species,
   * those of ParticlesOutputSpecies read).
   */
  void appendParticleOutput(int cycle, const std::vector<ParticleView>& views);

  /** Write one complete checkpoint to this rank's slot file. */
  void writeRestartOutput(const std::string& filePath,
                          const CheckpointOutput& data);
};

} // namespace ADIOS2IO

#endif // ADIOS2_IO_HPP
