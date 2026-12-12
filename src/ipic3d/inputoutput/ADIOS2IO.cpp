#ifdef USE_ADIOS2

#include "ADIOS2IO.hpp"
#include "BuildInfo.h"
#include "CheckpointOutput.h"
#include "Collective.h"
#include "EMfields3D.h"
#include "Grid3DCU.h"
#include "OutputBackend.h"
#include "OutputTagConfig.h"
#include "RestartSlotManager.h"
#include "VCtopology3D.h"
#include "restartOutputFiles.h"

#include "adios2.h"

#include <stdexcept>
#include <type_traits>

namespace ADIOS2IO {

using namespace std;

namespace {

/** Build identity (BuildInfo.h) as attributes of every file written by io. */
adios2::IO createOutput(adios2::ADIOS& adios, const string& name) {
  auto io = adios.DeclareIO(name);
  io.SetEngine(kAdiosEngine);
  io.DefineAttribute<string>("ipic3d_version", iPic3D::build::version());
  io.DefineAttribute<string>("ipic3d_build", iPic3D::build::signature());
  return io;
}

// Every BP5 object here belongs to one rank. A variable spans its whole
// array, so its shape determines both the origin and count. The particle
// stream reuses its definitions across steps, including zero-length samples.
template <class T>
adios2::Variable<T> variableFor(adios2::IO& io, const string& name,
                                const adios2::Dims& shape = {}) {
  auto var = io.InquireVariable<T>(name);
  if (!var) {
    var = shape.empty()
              ? io.DefineVariable<T>(name)
              : io.DefineVariable<T>(name, shape, adios2::Dims(shape.size(), 0),
                                     shape);
    if (!var)
      throw std::runtime_error("Failed to define variable: " + name);
  } else if (!shape.empty() && var.Shape() != shape) {
    var.SetShape(shape);
    var.SetSelection({adios2::Dims(shape.size(), 0), shape});
  }
  return var;
}

void beginStep(adios2::IO& io, adios2::Engine& engine, int cycle) {
  engine.BeginStep();
  auto label = variableFor<int>(io, RestartCheckpoint::adiosCycleName);
  engine.Put(label, cycle, adios2::Mode::Sync);
}

void putTopology(adios2::IO& io, adios2::Engine& engine,
                 const VCtopology3D& vct) {
  const auto topology = RankTopology::from(vct);
  auto coord = variableFor<int>(io, RankTopology::coordinatesName, {3});
  engine.Put<int>(coord, topology.coordinates.data(), adios2::Mode::Sync);
  auto scalar = [&](const char* name, int value) {
    auto variable = variableFor<int>(io, name);
    engine.Put<int>(variable, value, adios2::Mode::Sync);
  };
  scalar(RankTopology::rankName, vct.getCartesian_rank());
  topology.forEachNeighbour(scalar);
}

// RestartReader reads these variables of a checkpoint as cudaCommonType
static_assert(std::is_same_v<cudaPclType_X, cudaCommonType> &&
                  std::is_same_v<cudaPclType_Y, cudaCommonType> &&
                  std::is_same_v<cudaPclType_Z, cudaCommonType> &&
                  std::is_same_v<cudaPclType_U, cudaCommonType> &&
                  std::is_same_v<cudaPclType_V, cudaCommonType> &&
                  std::is_same_v<cudaPclType_W, cudaCommonType> &&
                  std::is_same_v<cudaPclType_Q, cudaCommonType>,
              "the particle variables have the type the restart reads");

void putParticles(adios2::IO& io, adios2::Engine& engine,
                  const ParticleOutputArrays& arrays,
                  const std::vector<int>& species,
                  const std::vector<ParticleView>& views) {
  for (const int s : species) {
    const auto& p = views[s];
    const adios2::Dims n = {p.nop};
    const auto names = ParticleDatasets::adios(s);
    arrays.forEach(
        p, p.hasID, [&](const char*, const char* name, const auto* data) {
          using T = std::remove_cv_t<std::remove_pointer_t<decltype(data)>>;
          auto var = variableFor<T>(io, names.path(name), n);
          engine.Put(var, nonNull(data, p.nop), adios2::Mode::Deferred);
        });
  }
}

} // namespace

void ADIOS2Manager::initOutputFiles(bool writeParticles, Collective* col_in,
                                    VCtopology3D* vct_in, Grid3DCU* grid_in,
                                    EMfields3D* EMf_in) {
  col = col_in;
  vct = vct_in;
  grid = grid_in;
  EMf = EMf_in;
  if (!writeParticles)
    return;
  ioParticle = createOutput(adios, "ParticleOutput");
  const auto path = col->getSaveDirName() + "/particle_" +
                    to_string(vct->getCartesian_rank()) + ".bp";
  engineParticle = ioParticle.Open(path, col->getRestart_status() == 0
                                             ? adios2::Mode::Write
                                             : adios2::Mode::Append);
  particleOpen = true;
}

void ADIOS2Manager::appendParticleOutput(
    int cycle, const std::vector<ParticleView>& views) {
  beginStep(ioParticle, engineParticle, cycle);
  putParticles(ioParticle, engineParticle, col->getParticlesOutputArrays(),
               col->getParticlesOutputSpecies(), views);
  engineParticle.EndStep();
}

void ADIOS2Manager::writeRestartOutput(const string& filePath,
                                       const CheckpointOutput& data) {
  const string ioName = "RestartOutput";
  auto ioRestart = createOutput(adios, ioName);

  adios2::Engine engineRestart = ioRestart.Open(filePath, adios2::Mode::Write);
  beginStep(ioRestart, engineRestart, data.cycle);
  putTopology(ioRestart, engineRestart, *vct);
  const auto extent = fieldOutput::activeNodes(*grid);
  const adios2::Dims shape(extent.begin(), extent.end());
  const int ns = col->getNs();
  packed_.forEach(
      col->getCheckpointConfig(), *EMf, ns, extent,
      [&](OutputVariable var, int axis, const double* component) {
        auto field = variableFor<double>(ioRestart, var.adiosName(axis), shape);
        // Consume this component before the next one reuses the buffer.
        engineRestart.Put(field, component, adios2::Mode::Sync);
      },
      fieldOutput::checkpointValues);

  putParticles(ioRestart, engineRestart, ParticleOutputArrays::all(),
               col->getAllSpecies(), data.particles);
  engineRestart.Put<double>(
      variableFor<double>(ioRestart, RestartCheckpoint::planetChargeName),
      data.planetCharge);
  // All array storage belongs to the checkpoint until EndStep returns.
  data.forEachArray(
      FileBackend::ADIOS2, [&](const string& name, const auto& array) {
        using T = typename std::decay_t<decltype(array)>::value_type;
        const size_t n = array.size();
        auto variable = variableFor<T>(ioRestart, name, {n});
        engineRestart.Put(variable, array.data(), adios2::Mode::Deferred);
      });

  engineRestart.EndStep();
  engineRestart.Close();
  adios.RemoveIO(ioName);
}

void ADIOS2Manager::closeOutputFiles() {
  if (particleOpen) {
    engineParticle.Close();
    particleOpen = false;
  }
}

} // end namespace ADIOS2IO

#endif
