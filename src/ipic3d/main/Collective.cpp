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

#include "Collective.h"
#include "BenchmarkMode.h"
#include "CellSortLayout.cuh"
#include "ConfigFile.h"
#include "EMfields3D.h"
#include "MPIdata.h"
#include "Particle.h"
#include "ParticleArrayConfig.h"
#include "ParticleGridLayout.cuh"
#include "ParticleSoADevice.cuh"
#include "RankSplit.h"
#include "RestartReader.h"
#include "aligned_vector.h"
#include "asserts.h" // for assert_ge
#include "dataAnalysisConfig.cuh"
#include "debug.h"
#include "ipicmath.h" // subluminal
#include "limits.h"   // for INT_MAX
#include "particleExchange.cuh"
#include "string.h"
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <fstream>
#include <math.h>
#include <mpi.h>
#include <numeric>
#include <sstream>
#include <stdio.h>
#include <stdlib.h>
#include <type_traits>
#include <vector>

// The points round the orbit of a probe at which Print looks whether it
// leaves the domain.
constexpr int kOrbitPrintPoints = 360;

// order must agree with Enum in Collective.h
static const char* enumNames[] = {
    "default", "initial", "final",
    // used by ImplSusceptMode
    "explPredict", "implPredict",
    // marker for last enumerated symbol of this class
    "NUMBER_OF_ENUMS", "INVALID_ENUM"};

namespace {

using iPic3D::CaseType;
using iPic3D::MaxwellSolver;

CaseType parseCaseType(const std::string& s) {
  if (s == "GEMnoPert")
    return CaseType::GEMnoPert;
  if (s == "ForceFree")
    return CaseType::ForceFree;
  if (s == "GEM")
    return CaseType::GEM;
  if (s == "GEMDoubleHarris")
    return CaseType::GEMDoubleHarris;
  if (s == "BATSRUS")
    return CaseType::Batsrus;
  if (s == "Dipole")
    return CaseType::Dipole;
  if (s == "Dipole2D")
    return CaseType::Dipole2D;
  if (s == "NullPoints")
    return CaseType::NullPoints;
  if (s == "TaylorGreen")
    return CaseType::TaylorGreen;
  if (s == "HumpPert")
    return CaseType::HumpPert;
  if (s == "RandomCase")
    return CaseType::RandomCase;
  if (s == "GEMHarris")
    return CaseType::GEMHarris;
  return CaseType::Default;
}

std::vector<unsigned char> parseTrackParticleIDMask(const ConfigFile& config,
                                                    int count) {
  std::vector<unsigned char> mask(count, 0);
  const string key = "TrackParticleID";
  std::istringstream in(config.read<string>(key, ""));
  int n = 0;
  string token;
  while (n < count && in >> token)
    mask[n++] = ConfigFile::parseBool(key, token, ConfigFile::BoolFormat::Flag);
  // One flag broadcasts. A partial list leaves the other species off.
  if (n == 1)
    std::fill(mask.begin() + 1, mask.end(), mask.front());
  return mask;
}

// Keep typed defaults when absent. A supplied list has one value for all
// items or one per species, probe orbit or axis.
template <typename Container>
bool readListPerItem(const ConfigFile& config, const string& key,
                     Container& values) {
  string text;
  if (!config.readInto(text, key))
    return true;
  std::vector<typename Container::value_type> read;
  if (!ConfigFile::readList(text, read) || read.empty())
    return false;
  if (read.size() == 1)
    std::fill(values.begin(), values.end(), read.front());
  else if (read.size() == values.size())
    std::copy(read.begin(), read.end(), values.begin());
  else
    return false;
  return true;
}

} // namespace

int Collective::read_enum_parameter(const char* option_name,
                                    const char* default_value,
                                    const ConfigFile& config) {
  string enum_name = config.read<string>(option_name, default_value);
  // search the list (could use std::map)
  //
  for (int i = 0; i < NUMBER_OF_ENUMS; i++) {
    if (!strcmp(enum_name.c_str(), enumNames[i]))
      return i;
  }
  requireInput(false, "there is an invalid option %s", enum_name.c_str());
  return INVALID_ENUM;
}

const char* Collective::get_name_of_enum(int in) {
  assert_ge(in, 0);
  assert_lt(in, NUMBER_OF_ENUMS);
  return enumNames[in];
}

// The Smooth filter, a f + (1-a)/6 (sum of the 6 neighbours), has the
// response a + (1-a)/3 (cos kx + cos ky + cos kz).  Along a single periodic
// cell the cos stays 1, so with d other directions the lowest response is
// a - (1-a)(2d-3)/3, negative below a = (2d-3)/(2d): 1/2 in 3D, 1/4 in 2D,
// never in 1D.
double Collective::smoothFlipBound() const {
  const auto flat = flatFieldAxes();
  const int d = std::count(flat.begin(), flat.end(), false);
  return d > 1 ? (2.0 * d - 3.0) / (2.0 * d) : 0.0;
}

// Every rank reads the same input and stops together (eprintf would abort
// rank 0 and leave the others in MPI_Finalize).
void Collective::requireInput(bool ok, const char* fmt, ...) const {
  if (ok)
    return;
  if (!MPIdata::get_rank()) {
    char msg[512];
    va_list args;
    va_start(args, fmt);
    vsnprintf(msg, sizeof(msg), fmt, args);
    va_end(args);
    printf("ERROR: in input file %s %s\n", inputfile.c_str(), msg);
    fflush(stdout);
  }
  MPIdata::exit(1);
}

template <class T>
std::vector<T> Collective::speciesList(const ConfigFile& config,
                                       const char* key, int count,
                                       const char* whose) const {
  const auto text = config.read<std::string>(key, "");
  std::vector<T> values;
  requireInput(ConfigFile::readList(text, values) &&
                   values.size() == size_t(count),
               "%s needs %d value%s, one per %s, not \"%s\"", key, count,
               count == 1 ? "" : "s", whose, text.c_str());
  return values;
}

// Called once grid spacing, species counts and qom are known, including for
// --check. Only the species partition is needed with injection switched off.
void Collective::readExosphere(const ConfigFile& config) {
  auto& source = exosphere_;
  source = {};
  source.firstSpecies = config.read<int>("ns_solar_wind", ns);
  const int count = config.read<int>("ns_planetary", 0);
  bool enabled = false;
  config.readSwitch("AddExosphereInjection", enabled);
  source.maxRadius = config.read<double>("RmaxExosphereInjection", 3.);
  const int cap = config.read<int>("MaxExosphereParticlesPerSpecies", 0);
  requireInput(cap >= 0, "MaxExosphereParticlesPerSpecies must be nonnegative");
  source.limit = cap ? cap : INT_MAX;
  requireInput(source.firstSpecies >= 0 && source.firstSpecies <= ns &&
                   count >= 0,
               "ns_solar_wind must be from 0 to ns (%d) and ns_planetary at "
               "least 0, not %d and %d",
               ns, source.firstSpecies, count);
  requireInput(!enabled || count == ns - source.firstSpecies,
               "AddExosphereInjection = 1 needs ns_planetary = ns - "
               "ns_solar_wind = %d, not %d",
               ns - source.firstSpecies, count);
  if (!count)
    return;

  const auto read = [&](const char* key) {
    auto values = speciesList<double>(config, key, count, "planetary species");
    if (enabled)
      for (int i = 1; i < count; i += 2)
        requireInput(values[i] == values[i - 1],
                     "%s must match for paired species %d and %d", key,
                     source.firstSpecies + i - 1, source.firstSpecies + i);
    return values;
  };
  const auto density = read("NeutralSurfaceDensity");
  const auto height = read("ExosphericScaleHeight");
  const auto frequency = read("PhotoionizationFrequency");
  const auto weight = read("MacroParticleWeightRatio");
  if (!enabled)
    return;

  requireInput(count == 1 || count % 2 == 0,
               "exosphere injection needs one species or adjacent pairs");
  source.count = count;
  source.parents.reserve(source.parentIndex(count - 1) + 1);
  source.innerSquared = Planet_radius * Planet_radius;
  source.outerSquared = source.maxRadius * source.maxRadius;
  requireInput(Planet_radius >= 0. && source.maxRadius > Planet_radius &&
                   std::isfinite(source.outerSquared) &&
                   source.outerSquared > source.innerSquared,
               "exosphere needs 0 <= Planet_radius < RmaxExosphereInjection "
               "with finite, distinct squared radii");
  const int ppc = getNpcel(0);
  requireInput(ppc > 0,
               "AddExosphereInjection needs particles per cell for species 0");
  const double volume = cellVolume();
  // Two reversed axes give a positive volume but invalid sampling bounds.
  requireInput(dx > 0. && dy > 0. && dz > 0. && volume > 0. &&
                   std::isfinite(volume),
               "exosphere needs positive grid spacings and finite positive "
               "cell volume");
  for (int i = 0; i < count; i += 2) {
    const int s = source.firstSpecies + i;
    if (count > 1)
      requireInput(iPic3D::chargeSign(qom[s]) != iPic3D::chargeSign(qom[s + 1]),
                   "paired species %d and %d need opposite qom signs", s,
                   s + 1);
    source.parents.push_back({density[i], height[i], frequency[i], weight[i]});
    auto& parent = source.parents.back();
    requireInput(parent.density >= 0. && parent.frequency >= 0.,
                 "NeutralSurfaceDensity and PhotoionizationFrequency must be "
                 "nonnegative for species %d",
                 s);
    if (!parent.density || !parent.frequency)
      continue;
    requireInput(parent.height > 0. && parent.weight > 0.,
                 "ExosphericScaleHeight and MacroParticleWeightRatio must be "
                 "positive for active species %d",
                 s);
    parent.chargeMagnitude = volume / (ppc * iPic3D::FourPI * parent.weight);
    parent.rate = ppc * parent.weight * dt * parent.frequency;
    // The exponential is at most one everywhere outside the planet.
    const double peak = parent.peak();
    requireInput(parent.chargeMagnitude > 0. &&
                     std::isfinite(parent.chargeMagnitude) && peak > 0. &&
                     std::isfinite(peak),
                 "exosphere charge and peak rate must be positive and finite "
                 "for species %d",
                 s);
    requireInput(cap || peak <= INT_MAX,
                 "exosphere rate exceeds the particle count range for species "
                 "%d, set MaxExosphereParticlesPerSpecies",
                 s);
  }
}

/*! Read the input before deriving grid spacing and selecting a checkpoint. */
void Collective::ReadInput(string inputfile) {
  ConfigFile config(inputfile);
  ReadInput(config);
}

void Collective::ReadInput(const ConfigFile& config) try {
  using namespace std;
  const auto readExactList = [&](const char* key, int count, const char* whose,
                                 auto& values) {
    using T = typename std::decay_t<decltype(values)>::element_type;
    const auto read = speciesList<T>(config, key, count, whose);
    values = std::make_unique<T[]>(count);
    std::copy(read.begin(), read.end(), values.get());
  };
  // the following variables are ALWAYS taken from inputfile, even if restarting
  {

#ifdef BATSRUS
    if (RESTART1) {
      cout << " The fluid interface can not handle RESTART yet, aborting!\n"
           << flush;
      abort();
    }
#endif

    dt = config.read<double>("dt");
    requireInput(dt > 0.0, "dt must be positive, got %g", dt);
    ncycles = config.read<int>("ncycles");
    requireInput(ncycles >= 0, "ncycles must be nonnegative, got %d", ncycles);
    th = config.read<double>("th", 1.0);
    // the theta scheme is unconditionally stable only for th >= 1/2
    requireInput(th >= 0.5, "th must be at least 0.5, not %g", th);

    solver_ = iPic3D::kDefaultSolverConfig;
    auto& smoothing = solver_.smoothing;
    config.readInto(smoothing.alpha, "Smooth");
    config.readInto(smoothing.passes, "SmoothNiter");
    // Outside [0, 1] the filter amplifies some modes.
    requireInput(smoothing.alpha >= 0.0 && smoothing.alpha <= 1.0,
                 "Smooth must be in [0, 1], not %g", smoothing.alpha);
    requireInput(smoothing.passes >= 0,
                 "SmoothNiter must be nonnegative, got %d", smoothing.passes);
    config.readSwitch("HaloOverlap", solver_.haloOverlap);
    config.readInto(solver_.sourceGrowthLimit, "SolverSourceGrowthLimit");
    config.readSwitch("SolverStopOnNonConvergence",
                      solver_.stopOnNonConvergence);

    SaveDirName = config.read<string>("SaveDirName", "data");
    RestartDirName = config.read<string>("RestartDirName", "data");
    ns = config.read<int>("ns");
    nstestpart = config.read<int>("nsTestPart", 0);
    requireInput(ns >= 1 && nstestpart >= 0 && nstestpart <= INT_MAX - ns,
                 "ns must be at least 1, nsTestPart at least 0 and their sum "
                 "must fit in an int, got %d "
                 "and %d",
                 ns, nstestpart);
    const auto loading =
        config.read<string>("ParticleInitialization", deviceLoader);
    requireInput(loading == deviceLoader || loading == hostLoader,
                 "ParticleInitialization must be device or host, got '%s'",
                 loading.c_str());
    deviceLoading_ = loading == deviceLoader;
    TrackParticleID = parseTrackParticleIDMask(config, ns + nstestpart);
    NpMaxNpRatio = config.read<double>("NpMaxNpRatio", 1.5);
    assert_ge(NpMaxNpRatio, 1.);
    // mode parameters for second order in time
    PushWithBatTime = config.read<double>("PushWithBatTime", 0);
    PushWithEatTime = config.read<double>("PushWithEatTime", 1);
    ImplSusceptTime = config.read<double>("ImplSusceptTime", 0);
    ImplSusceptMode = read_enum_parameter("ImplSusceptMode", "initial", config);
    switch (ImplSusceptMode) {
    // values not yet supported:
    case explPredict:
    case implPredict:
    default:
      unsupported_value_error(ImplSusceptMode);
    // supported values:
    case initial:;
    }
    // GEM Challenge
    B0x = config.read<double>("B0x", 0.0);
    B0y = config.read<double>("B0y", 0.0);
    B0z = config.read<double>("B0z", 0.0);

    // Earth parameters
    B1x = 0.0;
    B1y = 0.0;
    B1z = 0.0;
    B1x = config.read<double>("B1x", 0.0);
    B1y = config.read<double>("B1y", 0.0);
    B1z = config.read<double>("B1z", 0.0);

    delta = config.read<double>("delta", 0.5);

    pertGEM = config.read<double>("pertGEM", 0.0);
    pertHump = config.read<double>("pertHump", 0.0);
    deltaxHump = config.read<double>("deltaxHump", 8.0);
    deltayHump = config.read<double>("deltayHump", 4.0);
    kxHump = config.read<double>("kxHump", -1.0);
    kyHump = config.read<double>("kyHump", -1.0);
    currentFromAmpere = config.read<int>("currentFromAmpere", 0);
    spatiallyVaryingThermal = config.read<int>("spatiallyVaryingThermal", 0);

    Case = config.read<string>("Case");
    caseType_ = parseCaseType(Case);
    // the Harris pressure law on the perturbed flux function needs the Harris
    // sheet, a periodic flux function (no uniform B_y) and the Ampere loader
    requireInput(!spatiallyVaryingThermal ||
                     (caseType_ == CaseType::GEMHarris && currentFromAmpere &&
                      B0x != 0.0 && B0y == 0.0),
                 "spatiallyVaryingThermal = 1 needs Case = GEMHarris, "
                 "currentFromAmpere = 1, B0x != 0 and B0y = 0");
    // the GEM perturbation current fills the box, where the sheet electrons
    // that carry the perturbation currents have no density
    requireInput(caseType_ != CaseType::GEMHarris || !currentFromAmpere ||
                     pertGEM == 0.0,
                 "pertGEM needs currentFromAmpere = 0: its current fills the "
                 "box, where the sheet electrons that would carry it have no "
                 "density");
    // the field output backend. WriteMethod, the old single key, stops
    // every rank before anything runs: it names none of the three now.
    requireInput(!config.keyExists("WriteMethod"),
                 "WriteMethod is no longer read: remove it and set the three "
                 "write methods, FieldWriteMethod (fields: shdf5, phdf5, pvtk "
                 "or nbcvtk; required), ParticlesWriteMethod (particles: "
                 "adios2 or shdf5) and RestartWriteMethod (checkpoints: adios2 "
                 "or shdf5)");
    const auto fieldWriteMethod = config.read<string>("FieldWriteMethod");
    const auto fields = parseFieldBackend(fieldWriteMethod);
    // one of this build, also with the field output off (the key is
    // required): an output would otherwise stop the run at its first cycle
    requireInput(fields != FieldBackend::NONE,
                 "FieldWriteMethod must be shdf5, phdf5, pvtk or nbcvtk, not "
                 "%s",
                 fieldWriteMethod.c_str());
    requireInput((fields != FieldBackend::SHDF5 &&
                  fields != FieldBackend::PARALLEL_HDF5) ||
                     kBuildHasHDF5,
                 "FieldWriteMethod = %s needs a build with HDF5 "
                 "(USE_HDF5=ON); pvtk and nbcvtk write VTK files",
                 fieldWriteMethod.c_str());
    requireInput(fields != FieldBackend::PARALLEL_HDF5 || kBuildHasParallelHDF5,
                 "FieldWriteMethod = phdf5 needs a build with parallel HDF5 "
                 "(USE_PHDF5=ON); shdf5 writes the fields with serial HDF5, "
                 "one file per rank");
    SimName = config.read<string>("SimulationName");
    // Both the field writers and restart cleanup use this as a file prefix.
    requireInput(!SimName.empty() &&
                     SimName.find_first_of("/\\") == string::npos,
                 "SimulationName must be a nonempty filename prefix without "
                 "directory separators. Use SaveDirName for the directory");
    const auto readCleaning = [&](const string& key,
                                  iPic3D::CleaningSchedule& schedule) {
      config.readSwitch(key, schedule.enabled, ConfigFile::BoolFormat::YesNo);
      const string cycleKey = key + "Cycle";
      config.readInto(schedule.interval, cycleKey);
      requireInput(!schedule.enabled || schedule.interval >= 1,
                   "%s must be at least 1, not %d", cycleKey.c_str(),
                   schedule.interval);
    };
    readCleaning("PoissonCorrection", solver_.divE);
    readCleaning("divBCorrection", solver_.divB);
    PoissonCorrectionPlanetCells =
        config.read<double>("PoissonCorrectionPlanetCells", -1);
    poissonCorrectionExcludeOpenLayers = false;
    config.readSwitch("PoissonCorrectionExcludeOpenLayers",
                      poissonCorrectionExcludeOpenLayers);

    readExactList("rhoINIT", ns, "species", rhoINIT);
    readExactList("rhoINJECT", ns, "species", rhoINJECT);

    // solver tolerances (CGtol: host CG, not used currently)
    CGtol = config.read<double>("CGtol", 1e-3);
    const auto method = config.read<string>("SolverType", solver_.name());
    for (const auto& entry : iPic3D::kMaxwellSolvers)
      if (method == entry.name)
        solver_.method = entry.method;
    requireInput(method == solver_.name(),
                 "SolverType must be GMRES, FGMRESBlockJacobi or Chebyshev, "
                 "not %s",
                 method.c_str());

    const auto readKrylov = [&](iPic3D::KrylovOptions& opts, const char* length,
                                const char* restarts, const char* tolerance,
                                bool active) {
      config.readInto(opts.restartLength, length);
      config.readInto(opts.maxRestarts, restarts);
      config.readInto(opts.tolerance, tolerance);
      requireInput(opts.restartLength >= 1 &&
                       opts.restartLength <= iPic3D::kMaxRestartLength,
                   "%s must be in [1, %d], not %d", length,
                   iPic3D::kMaxRestartLength, opts.restartLength);
      // The profiler numbers the steps as restart * restartLength + k.
      requireInput(opts.maxRestarts >= 1 &&
                       opts.maxRestarts <= INT_MAX / opts.restartLength,
                   "%s must be in [1, %d], not %d", restarts,
                   INT_MAX / opts.restartLength, opts.maxRestarts);
      requireInput(!active || (opts.tolerance > 0.0 && opts.tolerance < 1.0),
                   "%s must be in (0, 1), not %g", tolerance, opts.tolerance);
    };
    readKrylov(solver_.maxwell, "GMRESRestartLength", "GMRESMaxRestarts",
               "GMREStol", solver_.method != MaxwellSolver::Chebyshev);
    readKrylov(solver_.cleaning, "DivCleaningRestartLength",
               "DivCleaningMaxRestarts", "DivCleaningTol",
               solver_.cleaningEnabled());
    NiterMover = config.read<int>("NiterMover", 3);
    // the movers take the average velocity from the first iteration
    requireInput(NiterMover >= 1, "NiterMover must be at least 1, not %d",
                 NiterMover);
    config.readInto(solver_.chebMaxIter, "ChebyshevMaxIter");
    config.readInto(solver_.chebEigMin, "ChebyshevEigMin");
    config.readInto(solver_.chebEigMax, "ChebyshevEigMax");
    config.readInto(solver_.blockJacobiSweeps, "BlockJacobiSweeps");
    config.readInto(solver_.blockJacobiOmega, "BlockJacobiOmega");
    config.readInto(solver_.poissonChebMaxIter, "PoissonChebMaxIter");
    config.readInto(solver_.poissonChebRescaleEigMin,
                    "PoissonChebRescaleEigMin");
    config.readInto(solver_.poissonChebRescaleEigMax,
                    "PoissonChebRescaleEigMax");
    config.readInto(solver_.poissonChebEigRatio, "PoissonChebEigRatio");
    if (solver_.method == MaxwellSolver::Chebyshev) {
      requireInput(solver_.chebMaxIter >= 1,
                   "ChebyshevMaxIter must be at least 1");
      requireInput(
          solver_.chebEigMax <= 0 ||
              iPic3D::ChebyshevInterval(solver_.maxwellEigMin(),
                                        solver_.chebEigMax)
                  .usable(),
          "invalid Chebyshev interval [%g, %g] after applying defaults",
          solver_.maxwellEigMin(), solver_.chebEigMax);
    }
    if (solver_.method == MaxwellSolver::FGMRESBlockJacobi) {
      requireInput(solver_.blockJacobiSweeps >= 1,
                   "BlockJacobiSweeps must be at least 1");
      requireInput(solver_.blockJacobiSweeps > 1 ||
                       solver_.blockJacobiOmega != 0,
                   "BlockJacobiOmega must be nonzero for one sweep");
    }
    // take the injection of the particless
    Vinj = config.read<double>("Vinj", 0.0);

    // take the output cycles
    FieldOutputCycle = config.read<int>("FieldOutputCycle", 100);
    ParticlesOutputCycle = config.read<int>("ParticlesOutputCycle", 0);
    outputConfig_ =
        parseOutputTags(config.read<string>("FieldOutputTag", ""),
                        config.read<string>("MomentsOutputTag", ""), ns);
    // Resolve the effective backend once for scheduling and file setup.
    fieldBackend_ = FieldOutputCycle > 0 && outputConfig_.any()
                        ? fields
                        : FieldBackend::NONE;
    // an unknown token: refused here, as the HDF5 writer would ignore it.
    // Parsed before the call that prints the token: the arguments of a call
    // are evaluated in no set order.
    string unknownToken;
    const bool particleTagValid =
        parseParticleTag(config.read<string>("ParticlesOutputTag", ""),
                         ParticlesOutputArrays, unknownToken);
    requireInput(particleTagValid,
                 "ParticlesOutputTag: %s is not position, velocity, q or ID",
                 unknownToken.c_str());
    // the backends of the particle output and of the checkpoints; another
    // one of the build if it lacks the one asked for (IOManager)
    auto readFileBackend = [&](const char* key) -> const FileBackendInfo* {
      const auto method = config.read<string>(key, "");
      for (const auto& entry : kFileBackends)
        if (method == entry.input)
          return &entry;
      requireInput(method.empty(), "%s must be adios2 or shdf5, not %s", key,
                   method.c_str());
      return nullptr;
    };
    particlesMethod_ = readFileBackend("ParticlesWriteMethod");
    restartMethod_ = readFileBackend("RestartWriteMethod");
    // outputs written on writer threads while the run goes on
    // (AsyncOutput.h), or at their cycle on the main thread
    config.readSwitch("AsyncOutput", asyncOutput);
    // the species whose particles are written, nonzero = on, every species
    // by default
    std::vector<int> particleSpecies(ns, 1);
    requireInput(
        readListPerItem(config, "ParticlesOutputSpecies", particleSpecies),
        "ParticlesOutputSpecies needs one number, or one per species (%d)", ns);
    AllSpecies.resize(ns);
    std::iota(AllSpecies.begin(), AllSpecies.end(), 0);
    ParticlesOutputSpecies.clear();
    for (int s = 0; s < ns; s++)
      if (particleSpecies[s] != 0)
        ParticlesOutputSpecies.push_back(s);
    requireInput(!particle_output_requested() ||
                     !ParticlesOutputSpecies.empty(),
                 "ParticlesOutputSpecies has no species: ParticlesOutputCycle "
                 "= 0 writes no particles");
    // the particle output writes at most this many particles of each
    // species in a cell, 0: all of them (particleOutputSelect.cuh)
    ParticlesOutputMaxPerCell.assign(ns, 0);
    requireInput(readListPerItem(config, "ParticlesOutputMaxPerCell",
                                 ParticlesOutputMaxPerCell) &&
                     std::all_of(ParticlesOutputMaxPerCell.begin(),
                                 ParticlesOutputMaxPerCell.end(),
                                 [](int k) { return k >= 0; }),
                 "ParticlesOutputMaxPerCell needs one number, or one per "
                 "species (%d), at least 0",
                 ns);
    // of a species with IDs, the particle output writes the particles of
    // u < this fraction (particleOutputSelect.cuh), ParticlesOutputMaxPerCell
    // then ignored: 1 all, 0 none; -1 off
    ParticlesOutputTrackedFraction.assign(ns, -1.0);
    requireInput(readListPerItem(config, "ParticlesOutputTrackedFraction",
                                 ParticlesOutputTrackedFraction) &&
                     std::all_of(ParticlesOutputTrackedFraction.begin(),
                                 ParticlesOutputTrackedFraction.end(),
                                 [](double f) {
                                   return f == -1.0 || (f >= 0.0 && f <= 1.0);
                                 }),
                 "ParticlesOutputTrackedFraction needs one number, or one per "
                 "species (%d), each -1 (off) or from 0 to 1",
                 ns);
    TestParticlesOutputCycle = config.read<int>("TestPartOutputCycle", 0);
    testPartFlushCycle = config.read<int>("TestParticlesOutputCycle", 10);
    RestartOutputCycle = config.read<int>("RestartOutputCycle", 5000);
    if (restartOutputRequested())
      checkpointConfig_ = OutputTagConfig::checkpoint(ns);
    DiagnosticsOutputCycle =
        config.read<int>("DiagnosticsOutputCycle", FieldOutputCycle);
    PlanetDiagnosticsCycle =
        config.read<int>("PlanetDiagnosticsCycle", DiagnosticsOutputCycle);
    SortingCycle = config.read<int>("SortingCycle", 0);
    ParticleSplitting = config.read<bool>("ParticleSplitting", false);
    ParticleMerging = config.read<bool>("ParticleMerging", false);
    ParticleSplittingThreshold =
        config.read<double>("ParticleSplittingThreshold", 0.95);
    ParticleMergingThreshold =
        config.read<double>("ParticleMergingThreshold", 1.05);
    ParaviewScriptPath = config.read<string>("ParaviewScriptPath", "");
    CallFinalize = config.read<bool>("CallFinalize", true);
  }

  c = config.read<double>("c", 1.0);
  // the Gaussian equations divide by c
  requireInput(c > 0.0, "the speed of light c must be positive, not %g", c);
  requireInput(c * c > 0. && std::isfinite(c * c),
               "c squared must be finite and positive");

#ifdef BATSRUS
  // set grid size and resolution based on the initial file from fluid code
  Lx = getFluidLx();
  Ly = getFluidLy();
  Lz = getFluidLz();
  nxc = getFluidNxc();
  nyc = getFluidNyc();
  nzc = getFluidNzc();
#else
  Lx = config.read<double>("Lx", 10.0);
  Ly = config.read<double>("Ly", 10.0);
  Lz = config.read<double>("Lz", 10.0);
  nxc = config.read<int>("nxc", 64);
  nyc = config.read<int>("nyc", 64);
  nzc = config.read<int>("nzc", 64);
#endif
  XLEN = config.read<int>("XLEN", 1);
  YLEN = config.read<int>("YLEN", 1);
  ZLEN = config.read<int>("ZLEN", 1);
  // the last rank along an axis has the cells that the others leave
  // (RankSplit), which must be at least one
  auto requireSplit = [&](const char* cellKey, const char* rankKey,
                          RankSplit split) {
    const auto [cells, ranks] = split;
    requireInput(cells >= 1 && ranks >= 1,
                 "%s and %s must be positive, not %d and %d", cellKey, rankKey,
                 cells, ranks);
    requireInput(split.valid(),
                 "%s = %d over %s = %d ranks of %d cells each leaves the last "
                 "rank no cells; choose values that leave it at least one, "
                 "for example with %s dividing %s",
                 cellKey, cells, rankKey, ranks, split.regularCells(), rankKey,
                 cellKey);
  };
  const auto splits = rankSplits();
  requireSplit("nxc", "XLEN", splits[0]);
  requireSplit("nyc", "YLEN", splits[1]);
  requireSplit("nzc", "ZLEN", splits[2]);
  requireInput(XLEN <= INT_MAX / YLEN / ZLEN,
               "XLEN * YLEN * ZLEN exceeds the maximum MPI rank count (%d)",
               INT_MAX);
  for (int a = 0; a < 3; ++a) {
    const string key = string("PERIODIC") + "XYZ"[a];
    periodicAxis[a] = config.read<bool>(key, BoundaryDefaults::periodic);
    periodicP[a] = config.read<bool>(key + "_P", periodicAxis[a]);
  }

  // the div(B) face rules take the next inner node: a non-periodic direction
  // needs 2 cells
  requireInput(!solver_.divB.enabled || ((nxc > 1 || periodicAxis[0]) &&
                                         (nyc > 1 || periodicAxis[1]) &&
                                         (nzc > 1 || periodicAxis[2])),
               "divBCorrection needs at least 2 cells along every non-periodic "
               "direction (a single-cell direction must be periodic)");

  x_center_dipole = config.read<double>("x_center_dipole", 5.0);
  y_center_dipole = config.read<double>("y_center_dipole", 5.0);
  z_center_dipole = config.read<double>("z_center_dipole", 5.0);
  x_center_planet = config.read<double>("x_center_planet", 5.0);
  y_center_planet = config.read<double>("y_center_planet", 5.0);
  z_center_planet = config.read<double>("z_center_planet", 5.0);
  Planet_radius = config.read<double>("Planet_radius", 5.0);
  if (config.keyExists("L_square")) {
    const bool hasPlanetRadius = config.keyExists("Planet_radius");
    if (!hasPlanetRadius)
      Planet_radius = config.read<double>("L_square");

    if (MPIdata::get_rank() == 0) {
      cerr << "WARNING: input parameter 'L_square' is deprecated; use "
           << "'Planet_radius' instead";
      if (hasPlanetRadius)
        cerr << ". The 'L_square' value is ignored";
      cerr << "." << endl;
    }
  }

  // ── Planet reflection model: 0=specular, 1=diffuse (Lambert, default) ──
  planetReflectionType = config.read<int>("planetReflectionType", 1);
  requireInput(planetReflectionType == 0 || planetReflectionType == 1,
               "planetReflectionType must be 0 (specular) or 1 (diffuse), "
               "not %d",
               planetReflectionType);
  PlanetReflectMinRadius = config.read<double>("PlanetReflectMinRadius", 1.05);
  requireInput(PlanetReflectMinRadius >= 1.0,
               "PlanetReflectMinRadius must be at least 1, not %g",
               PlanetReflectMinRadius);

  readExactList("uth", ns, "species", uth);
  readExactList("vth", ns, "species", vth);
  readExactList("wth", ns, "species", wth);
  readExactList("u0", ns, "species", u0);
  readExactList("v0", ns, "species", v0);
  readExactList("w0", ns, "species", w0);

  if (nstestpart > 0) {
    readExactList("pitch_angle", nstestpart, "test-particle species",
                  pitch_angle);
    readExactList("energy", nstestpart, "test-particle species", energy);
  }

  const char* all = "species and test-particle species";
  readExactList("npcelx", ns + nstestpart, all, npcelx);
  readExactList("npcely", ns + nstestpart, all, npcely);
  readExactList("npcelz", ns + nstestpart, all, npcelz);
  readExactList("qom", ns + nstestpart, all, qom);
  // The largest rank has the regular extent on each axis. Cell and
  // particle indices in the stencils, sorter and exchange are signed ints.
  const auto [nx, ny, nz] = largestRankCells();
  const iPic3D::LocalGrid grid({nx, ny, nz});
  const Moments::Layout layout{size_t(grid.nodes())};
  requireInput(size_t(ns) <= SIZE_MAX / layout.bytes(),
               "species moments exceed addressable memory");
  if (writeHeatFlux())
    requireInput(ns <= INT_MAX / HeatFlux::ComponentCount &&
                     size_t(ns) <=
                         SIZE_MAX / layout.bytes(HeatFlux::ComponentCount),
                 "species heat flux exceeds the supported range");
  // A zero per-cell count is allowed for species that start empty.
  for (int is = 0; is < ns + nstestpart; is++) {
    requireInput(npcelx[is] >= 0 && npcely[is] >= 0 && npcelz[is] >= 0,
                 "npcelx, npcely and npcelz of species %d must be at least 0, "
                 "not %d %d %d",
                 is, npcelx[is], npcely[is], npcelz[is]);
    requireInput(npcely[is] == 0 || npcelz[is] == 0 ||
                     npcelx[is] <= INT_MAX / npcely[is] / npcelz[is],
                 "particles per cell of species %d exceed the supported count",
                 is);
    const int ppc = getNpcel(is);
    // Bulk diagnostics include empty physical species. Restart and injection
    // can populate them independently of the initial particles per cell.
    if (is < ns || ppc)
      requireInput(
          qom[is] != 0. && std::isfinite(1. / qom[is]),
          "species %d needs nonzero qom with a finite reciprocal, got %g", is,
          qom[is]);
    if (!ppc)
      continue;
    // Leave room for host vector alignment before converting to int.
    requireInput(
        ppc <= Larray<cudaParticleType>::maxCapacity / grid.interiorCells() &&
            ParticleArrayConfig::roundedCapacity(
                maxInitialParticles(is) * ParticleArrayConfig::HEADROOM) <=
                UINT32_MAX,
        "initial particle count of species %d exceeds the supported count per "
        "rank",
        is);
    if (is >= ns)
      requireInput(energy[is - ns] >= 0.,
                   "test-particle energy must be nonnegative for species %d",
                   is);
  }
  for (int is = 0; is < ns; is++) {
    requireInput(rhoINIT[is] >= 0.0 && rhoINJECT[is] >= 0.0,
                 "rhoINIT and rhoINJECT of species %d must be at least 0, "
                 "not %g and %g",
                 is, rhoINIT[is], rhoINJECT[is]);
    requireInput((rhoINIT[is] == 0.0 && rhoINJECT[is] == 0.0) ||
                     getNpcel(is) > 0,
                 "species %d has rhoINIT = %g and rhoINJECT = %g but "
                 "npcelx * npcely * npcelz = 0: it would load or inject no "
                 "particles",
                 is, rhoINIT[is], rhoINJECT[is]);
  }
  const auto validateCode = [&](const std::string& key, int code,
                                const auto& names) {
    if (code >= 0 && static_cast<size_t>(code) < std::size(names))
      return;
    std::ostringstream choices;
    for (size_t i = 0; i < std::size(names); ++i)
      choices << (i ? ", " : "") << i << " (" << names[i] << ")";
    requireInput(false, "%s must be one of %s, got %d", key.c_str(),
                 choices.str().c_str(), code);
  };
  bool hasInflow = false;
  for (int f = 0; f < kFaces; ++f) {
    const string suffix = kFaceNames[f];
    bcPHIface[f] =
        config.read<int>("bcPHIface" + suffix, BoundaryDefaults::bcPHIface);
    bcEMface[f] = config.read<int>("bcEMface" + suffix);
    bcPface[f] =
        config.read<int>("bcPface" + suffix, BoundaryDefaults::bcPface);
    validateCode("bcEMface" + suffix, bcEMface[f], kFieldCodeNames);
    validateCode("bcPface" + suffix, bcPface[f], kParticleCodeNames);
    hasInflow |= isOpenInflowFace(f);
  }
  if (hasInflow) {
    for (int is = 0; is < ns; ++is) {
      if (rhoINJECT[is] == 0.)
        continue;
      // Components with zero thermal spread are fixed in the velocity sampler.
      const double u = uth[is] == 0. ? u0[is] : 0.;
      const double v = vth[is] == 0. ? v0[is] : 0.;
      const double w = wth[is] == 0. ? w0[is] : 0.;
      requireInput(
          subluminal(iPic3D::speedSquared(u, v, w), c * c),
          "open inflow cannot sample a velocity below c for species %d", is);
    }
  }
  readOpenFaceControls(config);
  const auto relaxationCycles = [&](const char* key, double byDefault) {
    const double cycles = config.read<double>(key, byDefault);
    requireInput(cycles >= 1.0, "%s must be at least 1, not %g", key, cycles);
    return cycles;
  };
  openFaceZeroCurrentCycles = relaxationCycles(
      "OpenFaceZeroCurrentCycles", BoundaryDefaults::OpenFaceZeroCurrentCycles);
  neutralBandCycles = relaxationCycles(
      "OpenFaceNeutralBandCycles", BoundaryDefaults::OpenFaceNeutralBandCycles);
  openFaceReportCycle = config.read<int>("OpenFaceReportCycle",
                                         BoundaryDefaults::OpenFaceReportCycle);

  // EM field absorbing boundary condition parameters (SAL on by default; it
  // acts only on open faces, bcEMface = 2)
  yes_sal = config.read<int>("yes_sal", BoundaryDefaults::yes_sal);
  n_layers_sal =
      config.read<int>("n_layers_sal", BoundaryDefaults::n_layers_sal);
  // B SAL on the components tangential to the face only: the global div(B)
  // correction is consistent only with this choice (see
  // Documentation/boundary-conditions.md)
  sal_tangential_B =
      config.read<int>("sal_tangential_B", BoundaryDefaults::sal_tangential_B);

  // E field inflow BC: master switch for the inflow rows of the Maxwell image
  applyInflowBcsEImage = config.read<int>(
      "ApplyInflowBcsEImage", BoundaryDefaults::ApplyInflowBcsEImage);

  // The equilibrium B forced on the y-wall layers of the GEM and ForceFree
  // cases every cycle: off by default (only the conductor walls' BCs)
  forceWallB = config.read<int>("ForceWallB", BoundaryDefaults::ForceWallB);

  // Fields on the outflow layers: kept as solved (default), or copied from
  // the reference plane
  const string outflowLayerFields = config.read<string>(
      "OutflowLayerFields", BoundaryDefaults::OutflowLayerFields[0]);
  const auto& modes = BoundaryDefaults::OutflowLayerFields;
  outflowLayerSolved = outflowLayerFields == modes[0];
  requireInput(outflowLayerSolved || outflowLayerFields == modes[1],
               "OutflowLayerFields must be %s or %s, got %s", modes[0],
               modes[1], outflowLayerFields.c_str());

  readDataAnalysisInput(config);
  readProbesInput(config);

  /*! dx = space step - X direction */
  dx = Lx / (double)nxc;
  /*! dy = space step - Y direction */
  dy = Ly / (double)nyc;
  /*! dz = space step - Z direction */
  dz = Lz / (double)nzc;
  readExosphere(config);

  if (RESTART1) {
    restart_ = std::make_unique<RestartReader>(
        RestartDirName, RestartSlotRequest, RestartSelectionReport,
        RestartMeshMetadata::from(*this));
    requireInput(ncycles <= INT_MAX - restart_->checkpoint.cycle,
                 "Restart cycle plus ncycles exceeds the supported range");
  }

  if (MPIdata::get_rank() == 0) {
    if (nxc % XLEN)
      warning_printf("XLEN=%d does not divide nxc=%d\n", XLEN, nxc);
    if (nyc % YLEN)
      warning_printf("YLEN=%d does not divide nyc=%d\n", YLEN, nyc);
    if (nzc % ZLEN)
      warning_printf("ZLEN=%d does not divide nzc=%d\n", ZLEN, nzc);
  }
} catch (const std::length_error& error) {
  requireInput(false, "%s", error.what());
} catch (const ConfigFile::InputError& error) {
  requireInput(false, "%s", error.what());
}

int Collective::localOpenLayerCells(int f, const Grid& grid) const {
  if (!isOpenParticleFace(f))
    return 0;
  const int a = faceAxis(f);
  const int local[] = {grid.get_nxc_r(), grid.get_nyc_r(), grid.get_nzc_r()};
  const int global[] = {nxc, nyc, nzc};
  const int offset[] = {grid.getCellOffsetX(), grid.getCellOffsetY(),
                        grid.getCellOffsetZ()};
  const int distance =
      faceHigh(f) ? global[a] - offset[a] - local[a] : offset[a];
  return std::clamp(BCparticles::kOpenFaceLayers - distance, 0, local[a]);
}

unsigned Collective::readFaceMask(const ConfigFile& config,
                                  const char* key) const {
  if (!config.keyExists(key))
    return 0;
  const string text = config.read<string>(key);
  std::vector<int> values;
  requireInput(
      ConfigFile::readList(text, values) && values.size() == kFaces,
      "%s needs 6 values (Xleft Xright Yleft Yright Zleft Zright), got '%s'",
      key, text.c_str());
  unsigned mask = 0;
  for (int f = 0; f < kFaces; ++f) {
    requireInput(values[f] == 0 || values[f] == 1,
                 "%s takes 0 or 1 per face, got %d", key, values[f]);
    mask |= unsigned(values[f]) << f;
  }
  return mask;
}

void Collective::readOpenFaceControls(const ConfigFile& config) {
  openFaceSheath = readFaceMask(config, "OpenFaceSheath");
  zeroCurrentOutflowFaces = readFaceMask(config, "OpenFaceZeroCurrent");
  neutralBandFaces = readFaceMask(config, "OpenFaceNeutralBand");
  requireInput(!zeroCurrentOutflowFaces || !neutralBandFaces,
               "OpenFaceZeroCurrent and OpenFaceNeutralBand both control the "
               "negative outflow copies: select faces with one of them");
  const char* const outflowKey =
      neutralBandFaces ? "OpenFaceNeutralBand" : "OpenFaceZeroCurrent";
  openFaceSheathSpecies = -1;
  const auto splits = rankSplits();
  const double length[] = {Lx, Ly, Lz};
  for (int f = 0; f < kFaces; ++f) {
    const bool sheath = getOpenFaceSheath(f);
    const bool zeroCurrent = zeroCurrentOutflowFaces & (1u << f);
    const bool outflow =
        (zeroCurrentOutflowFaces | neutralBandFaces) & (1u << f);
    if (!sheath && !outflow)
      continue;
    requireInput(!sheath || isOpenInflowFace(f),
                 "OpenFaceSheath: the %s face is not an open-inflow face "
                 "(bcPface%s = %d, on an axis not periodic for the particles)",
                 kFaceNames[f], kFaceNames[f], BCparticles::OPEN_INFLOW);
    requireInput(!outflow || particleFaceCode(f) == BCparticles::OPEN_OUTFLOW,
                 "%s: %s must be an open particle outflow", outflowKey,
                 kFaceNames[f]);
    const int a = faceAxis(f);
    const auto split = splits[a];
    if (split.ranks == 1)
      continue;
    const int own = split.cellsOf(faceHigh(f) ? split.ranks - 1 : 0);
    if (outflow)
      requireInput(own > BCparticles::kOpenFaceLayers,
                   "%s: the ranks on the %s face have %d cells "
                   "along %c; they need more than the %d cells of its band",
                   outflowKey, kFaceNames[f], own, "xyz"[a],
                   BCparticles::kOpenFaceLayers);
    // The zero-current control counts the losses. A transverse sheath must
    // see the selected band at its hit point.
    // An ordinary transverse inflow can delete a particle before MPI sees
    // it, so it only needs the physical outflow plane on its owning rank.
    int ownerLayers = sheath ? openInflowLayerCells(f) : -1;
    if (zeroCurrent)
      for (int other = 0; other < kFaces; ++other) {
        if (faceAxis(other) == a || !isOpenInflowFace(other))
          continue;
        ownerLayers = std::max(ownerLayers, getOpenFaceSheath(other)
                                                ? BCparticles::kOpenFaceLayers
                                                : 0);
      }
    if (ownerLayers >= 0) {
      const double beyond = (own - ownerLayers) * length[a] / split.cells;
      // A sheath hit exactly on the inner edge belongs to the band. An
      // ordinary outflow loss requires going strictly beyond the face.
      requireInput(ownerLayers ? beyond > pushReach() : beyond >= pushReach(),
                   "%s: the ranks on the %s face have %d cells along %c; "
                   "with the transverse or local inflow they need the %d "
                   "cells of the layer and %s c dt = %g beyond it: use "
                   "fewer ranks along %c",
                   sheath ? "OpenFaceSheath" : "OpenFaceZeroCurrent",
                   kFaceNames[f], own, "xyz"[a], ownerLayers,
                   ownerLayers ? "more than" : "at least", pushReach(),
                   "xyz"[a]);
    }
  }
  if (!openFaceSheath && !neutralBandFaces)
    return;

  // The patches of both controls cover the cells of the box between the
  // layers of the open-inflow faces, along every axis
  for (int a = 0; a < 3; ++a) {
    const int layers =
        openInflowLayerCells(2 * a) + openInflowLayerCells(2 * a + 1);
    requireInput(splits[a].cells > layers,
                 "%s needs cells between the layers of the "
                 "open-inflow faces along %c, which has %d cells, %d of them "
                 "in the layers",
                 openFaceSheath ? "OpenFaceSheath" : outflowKey, "xyz"[a],
                 splits[a].cells, layers);
  }
  if (!openFaceSheath)
    return;

  // The reference species: refilled (with qom != 0 and particles per cell,
  // checked above) and with a thermal spread, q < 0 first
  for (int priority : {0, 1}) {
    for (int is = 0; is < ns && openFaceSheathSpecies < 0; ++is) {
      const double spread =
          uth[is] * uth[is] + vth[is] * vth[is] + wth[is] * wth[is];
      if (rhoINJECT[is] > 0.0 && (qom[is] < 0.0) == (priority == 0) &&
          spread > 0.0 && std::isfinite(spread))
        openFaceSheathSpecies = is;
    }
  }
  requireInput(openFaceSheathSpecies >= 0,
               "OpenFaceSheath needs a refilled species (rhoINJECT > 0) with "
               "a thermal spread (uth, vth, wth) to set the scale of its "
               "potential steps");
}

void Collective::readDataAnalysisInput(const ConfigFile& config) {
  DataAnalysisInput& in = dataAnalysis_;
  config.readInto(in.cycle, "DataAnalysisCycle");
  requireInput(in.cycle >= 0, "DataAnalysisCycle must be >= 0, not %d",
               in.cycle);
  config.readInto(in.outputDir, "DataAnalysisOutputDir");
  if (in.outputDir.empty())
    in.outputDir = "./";
  else if (in.outputDir.back() != '/')
    in.outputDir += '/';
  auto requireSpeciesList = [&](bool ok, const char* key) {
    requireInput(ok, "%s needs one number, or one per species (%d)", key, ns);
  };
  // a per-species mask, nonzero = on, of every species `all` by default: the
  // analysis of switchKey, when on, needs a species in it
  auto readSpeciesMask = [&](const char* key, int all, const char* switchKey,
                             bool on, std::vector<int>& mask) {
    mask.assign(ns, all);
    requireSpeciesList(readListPerItem(config, key, mask), key);
    requireInput(!on || std::any_of(mask.begin(), mask.end(),
                                    [](int s) { return s != 0; }),
                 "%s = 1 needs a species in %s", switchKey, key);
  };

  config.readSwitch("VelocityHistogram", in.velocityHistogram);
  readSpeciesMask("VelocityHistGMMSpecies", 1, "VelocityHistogram",
                  in.velocityHistogram, in.histogramSpecies);
  config.readSwitch("VelocityHistogramMacrocells", in.histogramMacrocells);
  requireInput(!in.histogramMacrocells || in.velocityHistogram,
               "VelocityHistogramMacrocells = 1 needs VelocityHistogram = 1");
  config.readSwitch("VelocityHistogramFixedRange", in.histogramFixedRange);
  // the default range depends on the sign of the charge; Min defaults to -Max
  in.histogramMax.resize(ns);
  for (int s = 0; s < ns; s++)
    in.histogramMax[s] =
        qom[s] < 0 ? kHistogramVmaxElectrons : kHistogramVmaxIons;
  requireSpeciesList(
      readListPerItem(config, "VelocityHistogramMax", in.histogramMax),
      "VelocityHistogramMax");
  in.histogramMin.resize(ns);
  for (int s = 0; s < ns; s++)
    in.histogramMin[s] = -in.histogramMax[s];
  requireSpeciesList(
      readListPerItem(config, "VelocityHistogramMin", in.histogramMin),
      "VelocityHistogramMin");
  for (int s = 0; s < ns; s++)
    requireInput(in.histogramMax[s] > 0 &&
                     in.histogramMin[s] < in.histogramMax[s] &&
                     std::isfinite(in.histogramMax[s] - in.histogramMin[s]),
                 "VelocityHistogramMax of species %d (%g) must be positive "
                 "and above its VelocityHistogramMin (%g), by a finite width",
                 s, in.histogramMax[s], in.histogramMin[s]);

  config.readSwitch("VelocityGMM", in.gmm);
  requireInput(!in.gmm || in.velocityHistogram,
               "VelocityGMM = 1 needs VelocityHistogram = 1");
  config.readInto(in.gmmComponents, "GMMComponents");
  config.readInto(in.gmmMaxIterations, "GMMMaxIterations");
  config.readInto(in.gmmConvergenceThreshold, "GMMConvergenceThreshold");
  config.readSwitch("GMMWarmStart", in.gmmWarmStart);
  config.readSwitch("GMMNormalize", in.gmmNormalize);
  config.readSwitch("GMMCheckCovariance", in.gmmCheckCovariance);
  config.readInto(in.gmmCovarianceTolerance, "GMMCovarianceTolerance");
  config.readInto(in.gmmMinVariance, "GMMMinVariance");
  config.readSwitch("GMMPruneComponents", in.gmmPruneComponents);
  config.readInto(in.gmmPruneThreshold, "GMMPruneThreshold");
  requireInput(in.gmmComponents >= 1 && in.gmmComponents <= kGMMMaxComponents,
               "GMMComponents must be in [1, %d], not %d", kGMMMaxComponents,
               in.gmmComponents);
  requireInput(in.gmmMaxIterations >= 1,
               "GMMMaxIterations must be >= 1, not %d", in.gmmMaxIterations);
  requireInput(in.gmmConvergenceThreshold > 0 &&
                   in.gmmCovarianceTolerance > 0 && in.gmmMinVariance > 0,
               "GMMConvergenceThreshold, GMMCovarianceTolerance and "
               "GMMMinVariance must be positive");
  requireInput(in.gmmPruneThreshold > 0 && in.gmmPruneThreshold < 1,
               "GMMPruneThreshold must be in (0, 1), not %g",
               in.gmmPruneThreshold);
  requireInput(!in.gmm || !in.gmmPruneComponents ||
                   in.gmmPruneThreshold * in.gmmComponents < 1,
               "GMMPruneThreshold (%g) must be below 1 / GMMComponents (%g) "
               "with GMMPruneComponents = 1: the cold start gives each "
               "component the weight 1 / GMMComponents",
               in.gmmPruneThreshold, 1.0 / in.gmmComponents);

  // the macrocell sizes of the spectra and of the macrocell histograms: each
  // has its own keys, which default, axis by axis, to the common MacrocellNx,
  // Ny, Nz; an analysis that is on needs its sizes, at most the cells of a
  // rank (the regular ones; along an axis where a truncated last rank has
  // fewer cells, its one macrocell has all of them); the spectra need a
  // species too
  config.readSwitch("VelocitySpectra", in.velocitySpectra);
  const char* axes[3] = {"Nx", "Ny", "Nz"};
  const auto cells = largestRankCells();
  for (int a = 0; a < 3; a++) {
    const std::string commonKey = std::string("Macrocell") + axes[a];
    const int common = config.read<int>(commonKey, 0);
    // the size of the analysis of this switch, given by <analysis>Macrocell
    auto readSize = [&](const char* analysis, const char* switchKey, bool on,
                        int& size) {
      const std::string key = std::string(analysis) + commonKey;
      size = config.read<int>(key, common);
      requireInput(!on || (size > 0 && size <= cells[a]),
                   "%s = 1 needs %s (default: %s) in [1, %d] (the cells of a "
                   "rank), not %d",
                   switchKey, key.c_str(), commonKey.c_str(), cells[a], size);
    };
    readSize("VelocitySpectra", "VelocitySpectra", in.velocitySpectra,
             in.spectraMacrocellSize[a]);
    readSize("VelocityHistogram", "VelocityHistogramMacrocells",
             in.histogramMacrocells, in.histogramMacrocellSize[a]);
  }
  // and at most `most` macrocells on a rank (a regular one has the most)
  auto requireMacrocells = [&](const char* analysis, const char* switchKey,
                               bool on, const int size[3], int most) {
    if (!on)
      return;
    long long macrocells = 1;
    for (int a = 0; a < 3; a++)
      macrocells *= (cells[a] + size[a] - 1) / size[a];
    requireInput(macrocells <= most,
                 "%s = 1 with macrocells of %dx%dx%d cells gives a rank of "
                 "%dx%dx%d cells %lld macrocells, more than the %d it can "
                 "hold: give larger %sMacrocellNx, Ny, Nz (default: "
                 "MacrocellNx, Ny, Nz)",
                 switchKey, size[0], size[1], size[2], cells[0], cells[1],
                 cells[2], macrocells, most, analysis);
  };
  requireMacrocells("VelocitySpectra", "VelocitySpectra", in.velocitySpectra,
                    in.spectraMacrocellSize, DAConfig::MAX_SPECTRA_MACROCELLS);
  requireMacrocells("VelocityHistogram", "VelocityHistogramMacrocells",
                    in.histogramMacrocells, in.histogramMacrocellSize,
                    DAConfig::MAX_HISTOGRAM_MACROCELLS);
  readSpeciesMask("VelocitySpectraSpecies", 0, "VelocitySpectra",
                  in.velocitySpectra, in.spectraSpecies);
}

void Collective::readProbesInput(const ConfigFile& config) {
  for (const bool moving : {false, true}) {
    ProbesInput& in = probes_[moving];
    in = ProbesInput();
    in.moving = moving;
    const string keys = moving ? "MovingProbe" : "StationaryProbe";
    const string cycleKey = keys + "OutputCycle",
                 widthKey = keys + "AverageCells", numberKey = keys + "Number";
    config.readInto(in.cycle, cycleKey);
    if (!in.on())
      continue;

    requireInput(readListPerItem(config, widthKey, in.halfWidth) &&
                     std::all_of(in.halfWidth.begin(), in.halfWidth.end(),
                                 [](int c) { return c >= 0; }),
                 "%s needs one number, or three (cx cy cz), at least 0",
                 widthKey.c_str());

    // The number of probes is required: a blank line ends a list
    // (ConfigFile), and would otherwise drop the others unnoticed
    const int number = config.read<int>(numberKey);
    requireInput(number >= 1,
                 "%s = %d needs %s, the number of probes, at least 1",
                 cycleKey.c_str(), in.cycle, numberKey.c_str());
    if (moving) {
      std::istringstream names(
          config.read<string>("MovingProbeTrajectories", ""));
      std::vector<string> files;
      for (string file; names >> file;)
        files.push_back(file);
      requireInput(files.size() == (size_t)number,
                   "MovingProbeTrajectories needs the file of each of the "
                   "MovingProbeNumber = %d probes, or the word %s for a probe "
                   "on an orbit, not %zu of them (a blank line ends the list)",
                   number, kProbeOrbitName, files.size());
      // the orbits, in the order of their probes
      const std::vector<ProbeOrbit> orbits = readProbeOrbits(
          config, std::count(files.begin(), files.end(), kProbeOrbitName));
      size_t orbit = 0;
      for (const string& file : files) {
        if (file == kProbeOrbitName) {
          in.trajectories.emplace_back();
          in.trajectories.back().orbit = orbits[orbit++];
        } else {
          in.trajectories.push_back(readProbeTrajectory(file));
        }
      }
      continue;
    }
    std::vector<double> positions;
    requireInput(
        ConfigFile::readList(config.read<string>("StationaryProbePositions"),
                             positions),
        "StationaryProbePositions needs numbers separated by spaces");
    requireInput(positions.size() == 3 * (size_t)number,
                 "StationaryProbePositions needs x y z of each of the "
                 "StationaryProbeNumber = %d probes, %zu numbers, not %zu (a "
                 "blank line ends the list)",
                 number, 3 * (size_t)number, positions.size());
    const char* axes = "xyz";
    const ProbeGrid grid = getProbeGrid({0, 0, 0});
    in.positions.resize(number);
    for (int p = 0; p < number; p++)
      for (int a = 0; a < 3; a++) {
        const double x = positions[3 * (size_t)p + a];
        requireInput(grid.holds(a, x),
                     "StationaryProbePositions: %c = %g of probe %d (they "
                     "count from 0) is not in [0, L%c] = [0, %g]",
                     axes[a], x, p, axes[a], grid.length[a]);
        in.positions[p][a] = x;
      }
  }
}

ProbeTrajectory Collective::readProbeTrajectory(const string& file) const {
  const char* key = "MovingProbeTrajectories";
  ProbeTrajectory trajectory;
  trajectory.file = file;
  // its name is written in the JSON descriptions as it is
  requireInput(file.find_first_of("\"\\") == string::npos,
               "%s: the file name %s has a quote or a backslash", key,
               file.c_str());
  std::ifstream in(file);
  requireInput(in.good(), "%s: cannot read the trajectory %s", key,
               file.c_str());
  string line;
  for (int number = 1; std::getline(in, line); number++) {
    std::vector<double> point;
    const bool numbers =
        ConfigFile::readList(line.substr(0, line.find('#')), point);
    if (numbers && point.empty())
      continue;
    requireInput(numbers && point.size() == 4,
                 "%s: line %d of %s needs t x y z, four numbers, not \"%s\"",
                 key, number, file.c_str(), line.c_str());
    requireInput(trajectory.time.empty() || point[0] > trajectory.time.back(),
                 "%s: line %d of %s has the time %g, not after that of the "
                 "point before it",
                 key, number, file.c_str(), point[0]);
    trajectory.time.push_back(point[0]);
    trajectory.position.push_back({point[1], point[2], point[3]});
  }
  // a read that fails ends the lines as the end of the file does
  requireInput(in.eof() && !in.bad(),
               "%s: the trajectory %s cannot be read to its end", key,
               file.c_str());
  requireInput(!trajectory.time.empty(), "%s: the trajectory %s has no point",
               key, file.c_str());
  return trajectory;
}

std::vector<ProbeOrbit> Collective::readProbeOrbits(const ConfigFile& config,
                                                    size_t count) const {
  std::vector<ProbeOrbit> orbits(count);
  if (count == 0)
    return orbits;
  // of the body, for every orbit
  const double mu = config.read<double>("MovingProbeOrbitMu");
  requireInput(mu > 0.0,
               "MovingProbeOrbitMu needs one number above 0: G M of the body "
               "that the probes orbit, in the units of the code");
  std::vector<double> centre;
  requireInput(ConfigFile::readList(
                   config.read<string>("MovingProbeOrbitCenter", ""), centre) &&
                   (centre.empty() || centre.size() == 3),
               "MovingProbeOrbitCenter needs x y z, three numbers");
  if (centre.empty())
    centre = {x_center_planet, y_center_planet, z_center_planet};

  // of each orbit: one value for all of them, or one each
  const struct {
    const char* key;
    double ProbeOrbit::* value;
  } lists[] = {
      {"MovingProbeOrbitPeriapsis", &ProbeOrbit::periapsis},
      {"MovingProbeOrbitApoapsis", &ProbeOrbit::apoapsis},
      {"MovingProbeOrbitInclination", &ProbeOrbit::inclination},
      {"MovingProbeOrbitNode", &ProbeOrbit::node},
      {"MovingProbeOrbitPeriapsisArgument", &ProbeOrbit::periapsisArgument},
      {"MovingProbeOrbitPeriapsisTime", &ProbeOrbit::periapsisTime},
      {"MovingProbeOrbitSpeedup", &ProbeOrbit::speedup}};
  for (const auto& list : lists) {
    std::vector<double> values(count, ProbeOrbit().*list.value);
    requireInput(readListPerItem(config, list.key, values),
                 "%s needs one number, or one for each of the %zu probes on "
                 "an orbit",
                 list.key, count);
    for (size_t k = 0; k < count; k++)
      orbits[k].*list.value = values[k];
  }
  for (size_t k = 0; k < count; k++) {
    ProbeOrbit& orbit = orbits[k];
    orbit.mu = mu;
    orbit.centre = {centre[0], centre[1], centre[2]};
    // an ellipse, which a probe goes round in some time: not so thin, small
    // or large that the doubles cannot tell
    requireInput(orbit.periapsis > 0.0 && orbit.apoapsis >= orbit.periapsis &&
                     orbit.eccentricity() < 1.0 && orbit.period() > 0.0 &&
                     std::isfinite(orbit.period()),
                 "MovingProbeOrbitPeriapsis = %g and MovingProbeOrbitApoapsis "
                 "= %g of orbit %zu (they count from 0): the radii of an "
                 "ellipse need 0 < periapsis <= apoapsis",
                 orbit.periapsis, orbit.apoapsis, k);
    requireInput(orbit.inclination >= 0.0 && orbit.inclination <= 180.0,
                 "MovingProbeOrbitInclination = %g of orbit %zu (they count "
                 "from 0) is not in [0, 180] degrees",
                 orbit.inclination, k);
    requireInput(orbit.speedup > 0.0,
                 "MovingProbeOrbitSpeedup = %g of orbit %zu (they count from "
                 "0) is not above 0",
                 orbit.speedup, k);
  }
  return orbits;
}

/*! constructor: parse the command line, then read the input file.
 *
 * Arguments, in any order: the input file (default "inputfile") and, for a
 * restart, one of
 *   restart | restart=latest | restart=A | restart=B | restart A | restart B
 * where A and B are the checkpoint slots restart_A and restart_B. */
Collective::Collective(int argc, char** argv) {
  RESTART1 = false;
  std::vector<std::string> inputs;
  std::string error;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const bool bare = arg == "restart";
    const bool withValue = arg.rfind("restart=", 0) == 0;
    if (!bare && !withValue) {
      inputs.push_back(arg);
      continue;
    }
    if (RESTART1) {
      error = "the restart option is given more than once";
      break;
    }
    RESTART1 = true;
    if (withValue) {
      const std::string value = arg.substr(std::string("restart=").size());
      if (!RestartSlotManager::parseSlotName(value, RestartSlotRequest)) {
        error = "unknown restart slot '" + value + "' (use A, B or latest)";
        break;
      }
    } else if (i + 1 < argc) {
      // "restart A": take the next argument when it names a slot
      std::string slot;
      const std::string next = argv[i + 1];
      if (!next.empty() && RestartSlotManager::parseSlotName(next, slot)) {
        RestartSlotRequest = slot;
        ++i;
      }
    }
  }
  if (error.empty() && inputs.size() > 1)
    error = "more than one input file given ('" + inputs[0] + "', '" +
            inputs[1] + "')";
  if (!error.empty()) {
    if (MPIdata::get_rank() == 0)
      std::cout << "Error in the command line: " << error << ".\n"
                << "Usage: iPIC3D <input file> [restart | restart=A | "
                   "restart=B | restart=latest] [--check]"
                << std::endl;
    MPIdata::exit(1);
  }
  inputfile = inputs.empty() ? std::string("inputfile") : inputs[0];

  if (RESTART1 && MPIdata::get_rank() == 0)
    std::cout << "Restarting..." << endl;
  ReadInput(inputfile);

  // Only a simulation (including --check) runs the output and analysis
  // schedules. Standalone kernel profiles select their own particle order.
  const iPic3D::LocalGrid grid(largestRankCells());
  if (!CellSort::supports(grid.cells())) {
    bool conditional = false;
    for (int s = 0; s < ns; ++s) {
      const auto demand = sortDemand(s);
      requireInput(
          demand != SortDemand::Eager && demand != SortDemand::Scheduled,
          "cell sort for species %d needs %d guarded cells on the "
          "largest rank (%dx%dx%d), limit %d",
          s, grid.cells(), grid.nxc, grid.nyc, grid.nzc, CellSort::MaxCells);
      conditional |= demand == SortDemand::Conditional;
    }
    if (conditional && MPIdata::get_rank() == 0)
      warning_printf("A population-dependent sort may exceed the limit of %d "
                     "guarded cells per rank (largest rank %d)\n",
                     CellSort::MaxCells, grid.cells());
  }
}

Collective::Collective(const ConfigFile& config, const std::string& input_name,
                       bool restart) {
  inputfile = input_name;
  RESTART1 = restart;
  ReadInput(config);
}

bool Collective::calculateHeatFlux() const {
  return BenchmarkConfig::DIAGNOSTIC_CALCULATIONS_ENABLED &&
         fieldOutputRequested() && outputConfig_.needsAnyHeatFlux();
}

bool Collective::writeHeatFlux() const {
  return BenchmarkConfig::DISK_OUTPUT_ENABLED && calculateHeatFlux();
}

// The final checkpoint, or one at a loop cycle: a multiple of the interval
// before the last cycle. Never add to the cycle number, which can be close
// to INT_MAX on restart.
bool Collective::checkpointInRun() const {
  if (!BenchmarkConfig::DISK_OUTPUT_ENABLED || !defaultFileBackend() ||
      !restartOutputRequested())
    return false;
  const int remainder = firstCycle() % RestartOutputCycle;
  return checkpointDue(lastCycle()) ||
         (ncycles > 0 &&
          (remainder == 0 || RestartOutputCycle - remainder < ncycles));
}

Collective::SortDemand Collective::sortDemand(int s) const {
  if (SortingCycle > 0)
    return SortDemand::Eager;
  // A diagnostic-only benchmark skips the post-loop output pass.
  const bool analysis = BenchmarkConfig::DIAGNOSTIC_CALCULATIONS_ENABLED &&
                        (ncycles > 0 || BenchmarkConfig::DISK_OUTPUT_ENABLED) &&
                        dataAnalysis_.any() &&
                        dataAnalysis_.forSpecies(s).requiresSort;
  const bool capped = BenchmarkConfig::DISK_OUTPUT_ENABLED &&
                      defaultFileBackend() && particle_output_requested() &&
                      particleOutputMaxPerCell(s) > 0 &&
                      particleOutputArrays(s).any() &&
                      std::binary_search(ParticlesOutputSpecies.begin(),
                                         ParticlesOutputSpecies.end(), s);
  if (analysis || checkpointInRun() || capped) {
    // On-demand sorts skip empty species. They may fill later, and restart
    // populations are unknown until the particle data are read.
    if (!restart_ && getNpcel(s) > 0)
      return SortDemand::Scheduled;
    return SortDemand::Conditional;
  }
  // The first decision follows a completed cycle, for the next mover.
  if (ParticleMerging && ncycles > 1 && s < exosphere_.firstSpecies &&
      getNpcel(s))
    return SortDemand::Conditional;
  return SortDemand::None;
}

std::array<int, 3> Collective::rankCells(std::array<int, 3> coords) const {
  const auto [x, y, z] = rankSplits();
  return {x.cellsOf(coords[0]), y.cellsOf(coords[1]), z.cellsOf(coords[2])};
}

std::array<bool, 3> Collective::flatFieldAxes() const {
  return {nxc == 1 && periodicAxis[0], nyc == 1 && periodicAxis[1],
          nzc == 1 && periodicAxis[2]};
}

// On a fresh load the next sequence after a global maximum-ID scan is
// the number of particles on the largest rank. Rank (0,0,0) has that size.
int Collective::maxInitialParticles(int species) const {
  const auto [nx, ny, nz] = largestRankCells();
  return getNpcel(species) * nx * ny * nz;
}

void Collective::printProbes(const ProbesInput& input) const {
  const std::array<int, 3>& width = input.halfWidth;
  const ProbeGrid grid = getProbeGrid({0, 0, 0});
  cout << input.count() << " every " << input.cycle << " cycles, ";
  if (!input.averages())
    cout << "CIC interpolation in their cells";
  else
    cout << "average over " << width[0] << " " << width[1] << " " << width[2]
         << " cells on each side (0: CIC on that axis)";
  if (input.moving) {
    cout << ", written by subdomain " << kMovingProbeOwner << endl;
    // whether a place is beyond a face through which no probe comes back
    const auto outside = [&grid](std::array<double, 3> x) {
      return !grid.wrap(x);
    };
    for (size_t p = 0; p < input.count(); p++) {
      const ProbeTrajectory& trajectory = input.trajectories[p];
      const ProbeOrbit& orbit = trajectory.orbit;
      cout << "  probe " << p << ": ";
      // between two points in the domain a probe is in it; an orbit is
      // looked at all round, at even steps of the eccentric anomaly
      bool leaves = std::any_of(trajectory.position.begin(),
                                trajectory.position.end(), outside);
      if (trajectory.orbits()) {
        for (int k = 0; k < kOrbitPrintPoints; k++)
          leaves =
              leaves ||
              outside(
                  orbit.atAnomaly(2.0 * M_PI * k / kOrbitPrintPoints).position);
        const double round = orbit.period() / orbit.speedup;
        cout << "orbit around " << orbit.centre[0] << " " << orbit.centre[1]
             << " " << orbit.centre[2] << " of periapsis " << orbit.periapsis
             << " and apoapsis " << orbit.apoapsis << " (eccentricity "
             << orbit.eccentricity() << "), the probe goes round in " << round
             << " (" << round / dt << " cycles, speed-up " << orbit.speedup
             << ")";
      } else {
        cout << trajectory.file << ", " << trajectory.time.size()
             << " point(s) from t = " << trajectory.time.front() << " to "
             << trajectory.time.back();
      }
      cout << (leaves ? ", leaves the domain (no values there)" : "") << endl;
    }
    return;
  }
  const std::vector<Probe> probes = locateProbes(input, grid);
  if (input.averages())
    cout << ", "
         << std::count_if(probes.begin(), probes.end(),
                          [](const Probe& p) { return p.cutAtDomain(); })
         << " cut at the domain, "
         << std::count_if(probes.begin(), probes.end(),
                          [](const Probe& p) { return p.onSeveralRanks(); })
         << " on several ranks";
  cout << endl;
  // the probes of the same values as one before them
  const std::vector<int> first = firstOfSameValues(probes);
  std::vector<int> repeated;
  for (int p = 0; p < (int)probes.size(); p++)
    if (first[p] != p)
      repeated.push_back(p);
  if (!repeated.empty())
    cout << "WARNING: probe " << repeated[0] << " gives the values of probe "
         << first[repeated[0]]
         << ", at the same place (the same cell on an averaged axis). Probes "
            "that repeat another one: "
         << repeated.size() << endl;
}

/*! Print Simulation Parameters */
void Collective::Print() {
  cout << endl;
  cout << "Simulation Parameters" << endl;
  cout << "---------------------" << endl;
  cout << "Number of species    = " << ns << endl;
  for (int i = 0; i < ns; i++)
    cout << "qom[" << i << "] = " << qom[i] << endl;
  cout << "x-Length                 = " << Lx << endl;
  cout << "y-Length                 = " << Ly << endl;
  cout << "z-Length                 = " << Lz << endl;
  cout << "Number of cells (x)      = " << nxc << endl;
  cout << "Number of cells (y)      = " << nyc << endl;
  cout << "Number of cells (z)      = " << nzc << endl;
  cout << "Time step                = " << dt << endl;
  cout << "Number of cycles         = " << ncycles << endl;
  cout << "Results saved in  : " << SaveDirName << endl;
  cout << "Case type         : " << Case << endl;
  cout << "Simulation name   : " << SimName << endl;
  cout << "Particle loading  : " << particleInitialization() << " ("
       << particleSampler() << ", fresh particles only)" << endl;
  cout << "Maxwell solver    : " << solver_.name() << endl;
  if (solver_.method != MaxwellSolver::GMRES)
    cout << "WARNING: SolverType = " << solver_.name()
         << " is experimental; GMRES is the tested Maxwell solver" << endl;
  const auto printKrylov = [](const char* label,
                              const iPic3D::KrylovOptions& k) {
    cout << label << "restart length " << k.restartLength << ", max restarts "
         << k.maxRestarts << ", tolerance " << k.tolerance << endl;
  };
  if (solver_.method != MaxwellSolver::Chebyshev)
    printKrylov("Maxwell Krylov    : ", solver_.maxwell);
  if (solver_.cleaningEnabled())
    printKrylov("Cleaning FGMRES   : ", solver_.cleaning);
  const auto& smoothing = solver_.smoothing;
  cout << "Smoothing         : " << (smoothing.enabled() ? "on" : "off")
       << " (alpha=" << smoothing.alpha << ", Niter=" << smoothing.passes << ")"
       << endl;
  if (smoothing.enabled() && smoothing.passes % 2 == 1 &&
      smoothing.alpha < smoothFlipBound())
    cout << "WARNING: Smooth = " << smoothing.alpha << " is below "
         << smoothFlipBound()
         << " on this grid: the filter's response to the shortest grid modes "
            "is negative, so every pass flips their sign, and the odd "
            "SmoothNiter = "
         << smoothing.passes
         << " leaves them inverted in the smoothed E and Jhat; use an even "
            "SmoothNiter"
         << endl;
  cout << "Halo overlap      : " << (solver_.haloOverlap ? "on" : "off")
       << " (field solver)" << endl;
  cout << "Solver guard      : ||b|| growth limit " << solver_.sourceGrowthLimit
       << " per cycle (0 = off), non-converged solve "
       << (solver_.stopOnNonConvergence ? "stops" : "warns") << endl;
  cout << "Particle control  : splitting "
       << (ParticleSplitting ? "on" : "off");
  if (ParticleSplitting)
    cout << " (below " << ParticleSplittingThreshold
         << " of the reference count)";
  cout << ", merging " << (ParticleMerging ? "on" : "off");
  if (ParticleMerging)
    cout << " (above " << ParticleMergingThreshold << ")";
  cout << endl;
  if (ParticleSplitting != ParticleMerging)
    cout << "WARNING: particle "
         << (ParticleSplitting ? "splitting" : "merging") << " is on without "
         << (ParticleSplitting ? "merging" : "splitting")
         << ": the number of particles of a rank is bounded only "
         << (ParticleSplitting ? "from below" : "from above") << endl;
  if (ParticleSplitting && ParticleMerging &&
      ParticleSplittingThreshold >= ParticleMergingThreshold)
    cout << "WARNING: ParticleSplittingThreshold = "
         << ParticleSplittingThreshold
         << " is not below ParticleMergingThreshold = "
         << ParticleMergingThreshold
         << ": splitting and merging undo each other" << endl;
  // the particles written per species (ParticlesOutputTrackedFraction,
  // ParticlesOutputMaxPerCell)
  bool anySet = false;
  for (const int s : ParticlesOutputSpecies)
    anySet = anySet || ParticlesOutputTrackedFraction[s] >= 0.0 ||
             ParticlesOutputMaxPerCell[s] > 0;
  if (particle_output_requested() && anySet) {
    cout << "Particle output   :";
    for (const int s : ParticlesOutputSpecies) {
      cout << " species " << s << ":";
      if (particleOutputFractionOn(s))
        cout << " fraction " << particleOutputFraction(s);
      else if (particleOutputMaxPerCell(s) > 0)
        cout << " at most " << particleOutputMaxPerCell(s) << " per cell";
      else
        cout << " all";
      cout << ";";
    }
    cout << endl;
    for (const int s : ParticlesOutputSpecies) {
      if (ParticlesOutputTrackedFraction[s] >= 0.0 && !getTrackParticleID(s))
        cout << "WARNING: ParticlesOutputTrackedFraction = "
             << ParticlesOutputTrackedFraction[s] << " of species " << s
             << " has no effect: the species has no particle IDs "
                "(TrackParticleID)"
             << endl;
      if (particleOutputFractionOn(s) && ParticlesOutputMaxPerCell[s] > 0)
        cout << "WARNING: ParticlesOutputMaxPerCell = "
             << ParticlesOutputMaxPerCell[s] << " of species " << s
             << " has no effect: ParticlesOutputTrackedFraction = "
             << ParticlesOutputTrackedFraction[s] << " selects its particles"
             << endl;
    }
  }
  const DataAnalysisInput& da = dataAnalysis_;
  // the macrocells of an analysis: " of Nx x Ny x Nz cells"
  auto macrocellsOf = [](const int size[3]) {
    return " of " + std::to_string(size[0]) + " x " + std::to_string(size[1]) +
           " x " + std::to_string(size[2]) + " cells";
  };
  cout << "Data analysis     : ";
  if (!BenchmarkConfig::DIAGNOSTIC_CALCULATIONS_ENABLED)
    cout << "not in this build (BENCHMARK_MODE = 2)" << endl;
  else if (da.any())
    cout << "every " << da.cycle << " cycles in " << da.outputDir
         << ", histograms "
         << (!da.velocityHistogram ? std::string("off")
             : da.histogramMacrocells
                 ? "per macrocell" + macrocellsOf(da.histogramMacrocellSize)
                 : std::string("per rank"))
         << ", GMM "
         << (da.gmm ? "on (" + std::to_string(da.gmmComponents) + " components)"
                    : std::string("off"))
         << ", macrocell spectra "
         << (da.velocitySpectra
                 ? "on (macrocells" + macrocellsOf(da.spectraMacrocellSize) +
                       ")"
                 : std::string("off"))
         << (BenchmarkConfig::DISK_OUTPUT_ENABLED
                 ? ""
                 : " (not written, BENCHMARK_MODE = 1)")
         << endl;
  else
    cout << "off" << endl;
  for (const ProbesInput& probes : probes_) {
    cout << (probes.moving ? "Moving probes     : " : "Stationary probes : ");
    if (!probes.on())
      cout << "off" << endl;
    else if (!BenchmarkConfig::DISK_OUTPUT_ENABLED)
      cout << "not in this build (BENCHMARK_MODE > 0)" << endl;
    else
      printProbes(probes);
  }
  cout << "---------------------" << endl;
  cout << "EM Field Boundary Conditions" << endl;
  cout << "---------------------" << endl;
  for (int f = 0; f < kFaces; f++) {
    cout << kFaceNames[f] << (faceHigh(f) ? " : " : "  : ") << bcEMface[f]
         << " (" << kFieldCodeNames[bcEMface[f]];
    if (bcEMface[f] == BCfields::OPEN) {
      switch (getFieldKind(f)) {
      case FaceKind::Inflow:
        cout << ", inflow";
        break;
      case FaceKind::Outflow:
        cout << ", outflow";
        break;
      case FaceKind::Lateral:
        cout << ", lateral";
        break;
      default:
        break;
      }
    }
    cout << (periodicAxis[faceAxis(f)] ? ", periodic axis: unused" : "") << ")"
         << endl;
  }
  cout << "SAL (absorbing layer): " << (yes_sal ? "yes" : "no");
  if (yes_sal)
    cout << ", n_layers=" << n_layers_sal
         << (sal_tangential_B ? ", B tangential only" : ", all B components");
  cout << endl;
  cout << "---------------------" << endl;
  cout << "Particle Boundary Conditions" << endl;
  cout << "---------------------" << endl;
  for (int f = 0; f < kFaces; f++)
    cout << kFaceNames[f] << (faceHigh(f) ? " : " : "  : ") << bcPface[f]
         << " (" << kParticleCodeNames[bcPface[f]] << ")" << endl;
  const int domainCells[] = {nxc, nyc, nzc};
  constexpr int twoOpenLayers = 2 * BCparticles::kOpenFaceLayers;
  bool hasOpenParticleFace = false;
  for (int a = 0; a < 3; ++a) {
    if (!isOpenParticleFace(2 * a) && !isOpenParticleFace(2 * a + 1))
      continue;
    hasOpenParticleFace = true;
    if (domainCells[a] <= twoOpenLayers)
      cout << "WARNING: open particle boundary along " << "xyz"[a]
           << " with only " << domainCells[a] << " global cells ("
           << twoOpenLayers << " or fewer). Each open face uses "
           << BCparticles::kOpenFaceLayers << " cell layers." << endl;
  }
  const auto printOutflowControl = [](const char* title, unsigned faces,
                                      double cycles) {
    if (!faces)
      return;
    cout << title;
    for (int f = 0; f < kFaces; ++f)
      if (faces & (1u << f))
        cout << " " << kFaceNames[f];
    cout << " (relaxation time " << cycles << " cycles)" << endl;
  };
  printOutflowControl("Zero-current particle outflows :",
                      zeroCurrentOutflowFaces, openFaceZeroCurrentCycles);
  printOutflowControl("Neutral particle outflow bands :", neutralBandFaces,
                      neutralBandCycles);
  if (openFaceSheathSpecies >= 0) {
    cout << "Open-inflow faces with a sheath :";
    for (int f = 0; f < kFaces; f++)
      if (getOpenFaceSheath(f))
        cout << " " << kFaceNames[f];
    cout << " (potential scale from species " << openFaceSheathSpecies << ")"
         << endl;
  }
  if (zeroCurrentOutflowFaces || neutralBandFaces ||
      openFaceSheathSpecies >= 0) {
    cout << "Open-face report : ";
    if (openFaceReportCycle > 0)
      cout << "every " << openFaceReportCycle << " cycles" << endl;
    else
      cout << "disabled" << endl;
  }
  cout << "E inflow BCs in Maxwell image : "
       << (applyInflowBcsEImage ? "yes" : "no")
       << " (on the open faces with bcPface = " << BCparticles::OPEN_INFLOW
       << ")" << endl;
  cout << "B forced on the y walls (ForceWallB) : "
       << (forceWallB ? "yes (GEM/ForceFree equilibrium layers)" : "no")
       << endl;
  bool outflowFace = false;
  for (int f = 0; f < kFaces; f++)
    outflowFace = outflowFace || (!periodicAxis[faceAxis(f)] &&
                                  getFieldKind(f) == FaceKind::Outflow);
  if (outflowFace)
    cout << "Outflow layer fields : "
         << (outflowLayerSolved
                 ? "solved (only the ghost node and ghost cell copied)"
                 : "copy (E and B copied from the reference plane)")
         << endl;
  cout << "---------------------" << endl;
  cout << "Field Corrections" << endl;
  cout << "---------------------" << endl;
  const auto printCleaning = [](const char* label,
                                const iPic3D::CleaningSchedule& schedule,
                                const char* stage) {
    cout << label << (schedule.enabled ? "yes" : "no");
    if (schedule.enabled)
      cout << ", every " << schedule.interval << " cycles (in " << stage << ")";
    cout << endl;
  };
  printCleaning("Poisson div(E) correction  : ", solver_.divE, "gpuCalculateE");
  if (solver_.divE.enabled && PoissonCorrectionPlanetCells >= 0.0 &&
      hasPlanet())
    cout << "  source left out          : the planet and "
         << PoissonCorrectionPlanetCells << " cells beyond its surface" << endl;
  if (solver_.divE.enabled && poissonCorrectionExcludeOpenLayers &&
      hasOpenParticleFace)
    cout << "  source left out          : the outer "
         << BCparticles::kOpenFaceLayers
         << " cells on each open particle inflow or outflow" << endl;
  printCleaning("div(B) cleaning            : ", solver_.divB, "gpuCalculateB");
  if (solver_.divB.enabled && yes_sal && !sal_tangential_B)
    cout << "WARNING: full B SAL with the global div(B) cleaning: the cleaning "
            "carries the SAL's B_n = B0_n at the faces into the whole box; use "
            "sal_tangential_B = 1"
         << endl;
  if (solver_.divB.enabled && !yes_sal) {
    // Without the SAL the inflow faces set the whole B to B0
    string faces;
    int count = 0;
    for (int f = 0; f < kFaces; f++)
      if (!periodicAxis[faceAxis(f)] && getFieldKind(f) == FaceKind::Inflow)
        faces += count++ ? string(", ") + kFaceNames[f] : string(kFaceNames[f]);
    if (!faces.empty())
      cout << "WARNING: open " << faces << (count > 1 ? " faces" : " face")
           << " without SAL and the global div(B) cleaning: "
           << (count > 1 ? "these faces set" : "the face sets")
           << " the whole B, B_n included, to B0 every cycle and the cleaning "
              "carries that face flux into the whole box; use yes_sal = 1 with "
              "sal_tangential_B = 1"
           << endl;
  }
  cout << "---------------------" << endl;
  cout << "Planet Boundary" << endl;
  cout << "---------------------" << endl;
  cout << "Reflection type            : " << planetReflectionType
       << (planetReflectionType == 0 ? " (specular)"
                                     : " (diffuse, Lambert cosine law)")
       << endl;
  cout << "Reflected placement        : max(" << PlanetReflectMinRadius
       << " R, 2R - r)" << endl;
  cout << "Diagnostics cycle          : " << PlanetDiagnosticsCycle
       << (PlanetDiagnosticsCycle > 0 ? " (PlanetBC.txt)" : " (disabled)")
       << endl;
  cout << "---------------------" << endl;
  cout << "Exosphere Ionization" << endl;
  cout << "---------------------" << endl;
  if (exosphere_.count > 0) {
    cout << "Status                     : enabled" << endl;
    cout << "Solar wind species         : " << exosphere_.firstSpecies;
    if (exosphere_.firstSpecies)
      cout << " (indices 0.." << exosphere_.firstSpecies - 1 << ")";
    cout << endl;
    cout << "Planetary species          : " << exosphere_.count << " (indices "
         << exosphere_.firstSpecies << ".." << ns - 1 << ")" << endl;
    cout << "Max injection radius       : " << exosphere_.maxRadius << " d_i"
         << endl;
    cout << "Planet radius              : " << Planet_radius << " d_i" << endl;
    for (int i = 0; i < exosphere_.count; i++) {
      const int globalIdx = exosphere_.firstSpecies + i;
      const auto& neutral = exosphere_.source(globalIdx);
      cout << "  Species " << globalIdx << " (neutral "
           << exosphere_.parentIndex(i) << "):" << endl;
      cout << "    NeutralSurfaceDensity    = " << neutral.density << " n_sw"
           << endl;
      cout << "    ExosphericScaleHeight    = " << neutral.height << " d_i"
           << endl;
      cout << "    PhotoionizationFrequency = " << neutral.frequency << " wci"
           << endl;
      cout << "    MacroParticleWeightRatio = " << neutral.weight << endl;
      cout << "    qom                      = " << qom[globalIdx] << endl;
      cout << "    uth/vth/wth              = " << uth[globalIdx] << " / "
           << vth[globalIdx] << " / " << wth[globalIdx] << endl;
    }
  } else {
    cout << "Status                     : disabled" << endl;
  }
  cout << "---------------------" << endl;
  cout << "Check Simulation Constraints" << endl;
  cout << "---------------------" << endl;
  cout << "Accuracy Constraint:  " << endl;
  for (int i = 0; i < ns; i++) {
    cout << "u_th < dx/dt species " << i << ".....";
    if (uth[i] < (dx / dt))
      cout << "OK" << endl;
    else
      cout << "NOT SATISFIED. STOP THE SIMULATION." << endl;

    cout << "v_th < dy/dt species " << i << "......";
    if (vth[i] < (dy / dt))
      cout << "OK" << endl;
    else
      cout << "NOT SATISFIED. STOP THE SIMULATION." << endl;
  }
  cout << endl;
  cout << "Finite Grid Stability Constraint:  ";
  cout << endl;
  for (int is = 0; is < ns; is++) {
    if (uth[is] * dt / dx > .1)
      cout << "OK u_th*dt/dx (species " << is << ") = " << uth[is] * dt / dx
           << " > .1" << endl;
    else
      cout << "WARNING. u_th*dt/dx (species " << is
           << ") = " << uth[is] * dt / dx << " < .1" << endl;

    if (vth[is] * dt / dy > .1)
      cout << "OK v_th*dt/dy (species " << is << ") = " << vth[is] * dt / dy
           << " > .1" << endl;
    else
      cout << "WARNING. v_th*dt/dy (species " << is
           << ") = " << vth[is] * dt / dy << " < .1" << endl;
  }

  cout << endl;
  cout << "CFL Condition (c*dt/dx < 1):  " << endl;
  cout << "---------------------" << endl;
  cout << "Speed of light c     = " << c << endl;
  cout << "Time step dt         = " << dt << endl;
  cout << "Grid spacing dx      = " << dx << endl;
  cout << "Grid spacing dy      = " << dy << endl;
  cout << "Grid spacing dz      = " << dz << endl;
  double cfl_x = c * dt / dx;
  double cfl_y = c * dt / dy;
  double cfl_z = c * dt / dz;
  double cfl_max = cfl_x;
  if (cfl_y > cfl_max)
    cfl_max = cfl_y;
  if (nzc > 1 && cfl_z > cfl_max)
    cfl_max = cfl_z;
  cout << "c*dt/dx              = " << cfl_x;
  if (cfl_x < 1.0)
    cout << "  OK" << endl;
  else
    cout << "  WARNING: CFL VIOLATED!" << endl;
  cout << "c*dt/dy              = " << cfl_y;
  if (cfl_y < 1.0)
    cout << "  OK" << endl;
  else
    cout << "  WARNING: CFL VIOLATED!" << endl;
  if (nzc > 1) {
    cout << "c*dt/dz              = " << cfl_z;
    if (cfl_z < 1.0)
      cout << "  OK" << endl;
    else
      cout << "  WARNING: CFL VIOLATED!" << endl;
  }
  // Multi-dimensional CFL: c*dt * sqrt(1/dx^2 + 1/dy^2 + 1/dz^2) < 1
  double cfl_multi = c * dt *
                     sqrt(1.0 / (dx * dx) + 1.0 / (dy * dy) +
                          (nzc > 1 ? 1.0 / (dz * dz) : 0.0));
  cout << "c*dt*|1/dx|          = " << cfl_multi;
  if (cfl_multi < 1.0)
    cout << "  OK" << endl;
  else
    cout << "  WARNING: multi-dim CFL VIOLATED!" << endl;

  cout << endl;
  cout << "Numerical Resolution Parameters:  " << endl;
  cout << "---------------------" << endl;
  // Larmor radius / grid spacing (using thermal velocity and B0)
  // In Gaussian CGS: Omega_s = |q/m|_s * B0 / c, so r_L = v_th * c / (|q/m| *
  // B0)
  double B0 = sqrt(B0x * B0x + B0y * B0y + B0z * B0z);
  if (B0 > 0.0) {
    for (int is = 0; is < ns; is++) {
      // Use single-component thermal speed as proxy for perpendicular v_th
      double rL = uth[is] * c / (fabs(qom[is]) * B0);
      cout << "Larmor radius / dx (species " << is << ") = " << rL / dx
           << "  (rL = " << rL
           << ", Omega_c*dt = " << fabs(qom[is]) * B0 / c * dt << ")" << endl;
    }
  }
  // Plasma frequency: omega_ps^2 = 4*pi * n_s * |q/m|_s  (CGS)
  // Since rhoINIT = 4*pi * n_s: omega_ps = sqrt(|qom| * rhoINIT)
  for (int is = 0; is < ns; is++) {
    double omega_p = sqrt(fabs(qom[is]) * rhoINIT[is]);
    double skin_depth = c / omega_p;
    double omega_p_dt = omega_p * dt;
    cout << "Species " << is << " (qom=" << qom[is]
         << "): omega_p = " << omega_p << ", d_s/dx = " << skin_depth / dx
         << ", omega_p*dt = " << omega_p_dt;
    if (omega_p_dt < 2.0)
      cout << "  OK" << endl;
    else
      cout << "  WARNING: plasma oscillations under-resolved!" << endl;
  }

  // ======= Estimated Memory Usage Per Rank =======
  cout << endl;
  cout << "Estimated Memory Per Rank" << endl;
  cout << "---------------------" << endl;

  const iPic3D::LocalGrid grid(largestRankCells());
  const Moments::Layout moments{size_t(grid.nodes())};
  const auto fields =
      EMfields3D::storage(grid, flatFieldAxes().data(), ns, solver_);
  constexpr double MB = 1024.0 * 1024.0;

  cout << "Local grid (with ghosts): " << grid.nxc << "x" << grid.nyc << "x"
       << grid.nzc << " cells, " << grid.nxn << "x" << grid.nyn << "x"
       << grid.nzn << " nodes" << endl;

  const double hostHeatFlux =
      writeHeatFlux() ? double(ns) * moments.bytes(HeatFlux::ComponentCount)
                      : 0.;
  // Offsets and counts of guarded and active cells, per species.
  const double hostRestart =
      checkpointInRun()
          ? ns * 2.0 * (double(grid.cells()) + grid.interiorCells()) *
                sizeof(int)
          : 0.;
  double lazySort = 0;
  double hostPcl = 0, hostComm = 0;
  double devPcl = 0, devBuf = 0, devSort = 0, devPlanet = 0;

  for (int i = 0; i < ns; i++) {
    const int nop_i = maxInitialParticles(i);
    const bool tracked = getTrackParticleID(i);
    hostPcl += ParticleStorage::bytes(
        Larray<cudaParticleType>::roundedCapacity(nop_i), tracked);
    const double exchange = ParticleArrayConfig::AUX_BUFFER_FRACTION * nop_i;
    hostComm +=
        Larray<SpeciesParticle>::roundedCapacity(static_cast<int>(exchange)) *
        sizeof(SpeciesParticle);
    const auto cap_i =
        ParticleArrayConfig::capacity(nop_i * ParticleArrayConfig::HEADROOM);
    const auto aux = ParticleArrayConfig::capacity(exchange);

    devPcl += ParticleStorage::bytes(cap_i, tracked);
    // Departure flags, shared exchange records, and filler indices.
    devBuf += cap_i * sizeof(departureArrayElementType) +
              aux * (sizeof(SpeciesParticle) + sizeof(int));

    const auto sort = sortDemand(i);
    if (sort != SortDemand::None) {
      auto& bytes = sort == SortDemand::Eager ? devSort : lazySort;
      bytes += CellSort::bytes(grid.cells(), cap_i);
    }

    if (hasPlanet())
      devPlanet += ParticleArrayConfig::capacity(
                       nop_i * ParticleArrayConfig::PLANET_BUFFER_FRACTION) *
                   sizeof(SpeciesParticle);
  }
  // Fresh device loads allocate physical host mirrors only when output
  // requests them. A checkpoint or full output may need them on cycle 0.
  const bool deferred = loadPhysicalParticlesOnDevice();
  size_t hostTest = 0, deviceTest = 0;
  for (int i = ns; i < ns + nstestpart; ++i) {
    const int count = maxInitialParticles(i);
    const bool tracked = getTrackParticleID(i);
    hostTest += ParticleStorage::bytes(
        Larray<cudaParticleType>::roundedCapacity(count), tracked);
    if (deviceLoading_) {
      const auto batch = ParticleArrayConfig::testBatchCount(count);
      deviceTest = std::max(deviceTest,
                            ParticleStorage::bytes(
                                ParticleArrayConfig::capacity(batch), tracked));
    }
  }
  const double resident = (deferred ? 0. : hostPcl) + hostTest;
  const double hostTotal =
      (fields.host + hostHeatFlux + hostRestart + resident + hostComm) / MB;

  cout << "HOST:   EMfields = " << fields.host / MB << " MB"
       << ", particles = " << resident / MB << " MB"
       << ", comm = " << hostComm / MB << " MB";
  if (hostHeatFlux > 0)
    cout << ", heat flux = " << hostHeatFlux / MB << " MB";
  if (hostRestart > 0)
    cout << ", restart metadata = " << hostRestart / MB << " MB";
  cout << endl;
  cout << "        TOTAL = " << hostTotal << " MB (" << hostTotal / 1024
       << " GB)  (+ ~250 MB runtime and libraries)" << endl;

  if (deviceTest)
    cout << "        Temporary device storage for test particles = "
         << deviceTest / MB << " MB" << endl;
  if (deferred)
    cout << "        Full particle output mirror on demand = " << hostPcl / MB
         << " MB at initial counts (possibly cycle 0)" << endl;
  // --- DEVICE ---
  // Approximate initial populations from particles per interior cell.

  const double devFieldBuf =
      PackedField::bytes(PackedField::records(grid.nxn, grid.nyn, grid.nzn));
  const double devMoments = double(ns) * moments.bytes();
  const double devHeatFlux =
      calculateHeatFlux()
          ? double(ns) *
                moments.bytes(HeatFlux::ComponentCount + Moments::BulkCount)
          : 0.;
  // Approximate remote faces until the halo and boundary plans are built.
  const double halo = 3.0 * iPic3D::kHaloMaxBatch * 2 * sizeof(cudaSolverType) *
                      ((XLEN > 1 ? double(grid.nyn) * grid.nzn : 0.) +
                       (YLEN > 1 ? double(grid.nxn) * grid.nzn : 0.) +
                       (ZLEN > 1 ? double(grid.nxn) * grid.nyn : 0.));
  const double devTotal =
      (devFieldBuf + devMoments + devPcl + devBuf + devSort + devPlanet +
       fields.device + halo + devHeatFlux) /
      MB;

  cout << "DEVICE: particles = " << devPcl / MB << " MB"
       << ", buffers = " << devBuf / MB << " MB"
       << ", moments = " << devMoments / MB << " MB"
       << ", field = " << devFieldBuf / MB << " MB"
       << ", field solver = " << fields.device / MB << " MB"
       << ", halo (approx.) = " << halo / MB << " MB";
  if (devSort > 0)
    cout << ", sort = " << devSort / MB << " MB";
  if (devPlanet > 0)
    cout << ", planet hit buffers = " << devPlanet / MB << " MB";
  if (devHeatFlux > 0)
    cout << ", heat flux = " << devHeatFlux / MB << " MB";
  cout << endl;
  cout << "        TOTAL = " << devTotal << " MB (" << devTotal / 1024 << " GB)"
       << "  (+ 500 MB CUDA context)" << endl;

  if (fields.lazy || lazySort)
    cout << "        Additional device storage on demand at initial capacity: "
         << "field solver = " << fields.lazy / MB
         << " MB, sort = " << lazySort / MB << " MB" << endl;

  cout << "COMBINED = " << (hostTotal + devTotal) << " MB ("
       << (hostTotal + devTotal) / 1024 << " GB)" << endl;
  cout << "---------------------" << endl;
}
/*! Write the build record and simulation parameters to SimulationData.txt */
void Collective::save(const std::string& header) {
  string temp;
  temp = SaveDirName + "/SimulationData.txt";
  ofstream my_file(temp.c_str());
  my_file << header;
  my_file << "---------------------------" << endl;
  my_file << "-  Simulation Parameters  -" << endl;
  my_file << "---------------------------" << endl;

  my_file << "Number of species    = " << ns << endl;
  for (int i = 0; i < ns; i++)
    my_file << "qom[" << i << "] = " << qom[i] << endl;
  my_file << "---------------------------" << endl;
  my_file << "x-Length                 = " << Lx << endl;
  my_file << "y-Length                 = " << Ly << endl;
  my_file << "z-Length                 = " << Lz << endl;
  my_file << "Number of cells (x)      = " << nxc << endl;
  my_file << "Number of cells (y)      = " << nyc << endl;
  my_file << "Number of cells (z)      = " << nzc << endl;
  my_file << "---------------------------" << endl;
  my_file << "Time step                = " << dt << endl;
  my_file << "Number of cycles         = " << ncycles << endl;
  my_file << "---------------------------" << endl;
  for (int is = 0; is < ns; is++) {
    my_file << "rho init species   " << is << " = " << rhoINIT[is] << endl;
    my_file << "rho inject species " << is << " = " << rhoINJECT[is] << endl;
  }
  my_file << "current sheet thickness  = " << delta << endl;
  my_file << "B0x                      = " << B0x << endl;
  my_file << "BOy                      = " << B0y << endl;
  my_file << "B0z                      = " << B0z << endl;
  my_file << "---------------------------" << endl;
  my_file << "Smooth                   = " << solver_.smoothing.alpha << endl;
  my_file << "SmoothNiter              = " << solver_.smoothing.passes << endl;
  my_file << "HaloOverlap              = " << solver_.haloOverlap << endl;
  my_file << "SolverSourceGrowthLimit  = " << solver_.sourceGrowthLimit << endl;
  my_file << "SolverStopOnNonConvergence = " << solver_.stopOnNonConvergence
          << endl;
  my_file << "ParticleInitialization   = " << particleInitialization() << endl;
  my_file << "Particle sampler         = " << particleSampler() << endl;
  my_file << "SolverType               = " << solver_.name() << endl;
  my_file << "GMRESRestartLength       = " << solver_.maxwell.restartLength
          << endl;
  my_file << "GMRESMaxRestarts         = " << solver_.maxwell.maxRestarts
          << endl;
  my_file << "GMRES error tolerance    = " << solver_.maxwell.tolerance << endl;
  my_file << "DivCleaningRestartLength = " << solver_.cleaning.restartLength
          << endl;
  my_file << "DivCleaningMaxRestarts   = " << solver_.cleaning.maxRestarts
          << endl;
  my_file << "DivCleaningTol           = " << solver_.cleaning.tolerance
          << endl;
  my_file << "CG error tolerance       = " << CGtol << endl;
  my_file << "Mover iterations         = " << NiterMover << endl;
  // the particles the particle output writes, as applied: a fraction only of
  // a species with IDs, no cap with the fraction on
  my_file << "ParticlesOutputTrackedFraction =";
  for (int s = 0; s < ns; s++)
    my_file << " "
            << (particleOutputFractionOn(s) ? particleOutputFraction(s) : -1.0);
  my_file << " (-1: off)" << endl;
  my_file << "ParticlesOutputMaxPerCell =";
  for (int s = 0; s < ns; s++)
    my_file << " " << particleOutputMaxPerCell(s);
  my_file << " (0: every particle)" << endl;
  my_file << "---------------------------" << endl;
  my_file << "Results saved in: " << SaveDirName << endl;
  my_file << "Restart saved in: " << RestartDirName << endl;
  my_file << "---------------------" << endl;
  my_file.close();
}
