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
#include "ConfigFile.h"
#include "HeatFluxComponents.h"
#include "MPIdata.h"
#include "ParticleArrayConfig.h"
#include "RankSplit.h"
#include "RestartReader.h"
#include "asserts.h" // for assert_ge
#include "dataAnalysisConfig.cuh"
#include "debug.h"
#include "ipicmath.h" // subluminal
#include "limits.h"   // for INT_MAX
#include "string.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <fstream>
#include <math.h>
#include <mpi.h>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdio.h>
#include <stdlib.h>
#include <type_traits>
#include <vector>

// The HDF5 field backends of this build (FieldWriteMethod): shdf5 needs
// HDF5, phdf5 parallel HDF5.
#ifdef NO_HDF5
constexpr bool kBuildHasHDF5 = false;
#else
constexpr bool kBuildHasHDF5 = true;
#endif
#ifdef PHDF5
constexpr bool kBuildHasParallelHDF5 = true;
#else
constexpr bool kBuildHasParallelHDF5 = false;
#endif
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

bool parseTrackParticleIDToken(const std::string& token) {
  std::string lower;
  lower.reserve(token.size());
  for (char ch : token)
    lower.push_back(
        static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));

  if (lower == "0" || lower == "false" || lower == "f" || lower == "no" ||
      lower == "n" || lower == "none")
    return false;
  return true;
}

std::vector<unsigned char> parseTrackParticleIDMask(const ConfigFile& config,
                                                    int count) {
  std::vector<unsigned char> mask(static_cast<size_t>(count), 0);
  const std::string raw =
      config.read<std::string>("TrackParticleID", std::string());
  std::istringstream iss(raw);
  std::vector<unsigned char> values;
  std::string token;
  while (iss >> token)
    values.push_back(parseTrackParticleIDToken(token) ? 1 : 0);

  if (values.empty())
    return mask;
  if (values.size() == 1) {
    std::fill(mask.begin(), mask.end(), values[0]);
    return mask;
  }

  const size_t ncopy = std::min(mask.size(), values.size());
  std::copy(values.begin(), values.begin() + ncopy, mask.begin());
  return mask;
}

/** The values of the input list text, "a b c ..." (none if empty), into
 *  read. @return false for a value that is not a number of the type (out of
 *  its range too), or not followed by a space or the end ("1.0.5" and "3+4"
 *  are no lists of two). */
template <typename T>
bool readList(const std::string& text, std::vector<T>& read) {
  std::istringstream iss(text);
  read.clear();
  while (!(iss >> std::ws).eof()) {
    T value;
    if (!(iss >> value) || !(iss.eof() || std::isspace(iss.peek())))
      return false;
    // some C++ libraries read "inf" and "nan" as numbers
    if constexpr (std::is_floating_point_v<T>)
      if (!std::isfinite(value))
        return false;
    read.push_back(value);
  }
  return true;
}

/** The values of an optional input list "a b c ..." for the items of
 *  `values` (the species, the orbits of the probes): absent, it keeps them;
 *  one value goes to every item, otherwise one value per item. @return false
 *  for another number of values or a value that is not a number of the type
 *  (out of its range too). */
template <typename T>
bool readListPerItem(const ConfigFile& config, const char* key,
                     std::vector<T>& values) {
  std::vector<T> read;
  if (!readList(config.read<std::string>(key, std::string()), read))
    return false;
  if (read.size() > 1 && read.size() != values.size())
    return false;
  for (size_t s = 0; s < values.size() && !read.empty(); s++)
    values[s] = read[read.size() == 1 ? 0 : s];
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
  const int d = !(nxc == 1 && periodicAxis[0]) +
                !(nyc == 1 && periodicAxis[1]) + !(nzc == 1 && periodicAxis[2]);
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

void Collective::readSwitch(const ConfigFile& config, const char* key,
                            bool& value) const {
  const string text = config.read<string>(key, value ? "1" : "0");
  requireInput(text == "0" || text == "1", "%s must be 0 or 1, not \"%s\"", key,
               text.c_str());
  value = text == "1";
}

/*! Read the input file; on a restart also select the checkpoint to load (the
 * fields and particles are loaded later) */
void Collective::ReadInput(string inputfile) {
  ConfigFile config(inputfile);
  ReadInput(config);
}

void Collective::ReadInput(const ConfigFile& config) {
  using namespace std;
  int test_verbose;
  // A list of a required key of exactly count values, one per species in
  // order (of `whose`: species, test-particle species, ...), into values; a
  // missing key, another number of values, or a value that is not a number
  // of the type stops the run.
  const auto readExactList = [&](const char* key, int count, const char* whose,
                                 auto& values) {
    using T = typename std::decay_t<decltype(values)>::element_type;
    // a missing key reads as an empty list (count is at least 1)
    const string text = config.read<string>(key, "");
    std::vector<T> read;
    requireInput(readList(text, read) && (int)read.size() == count,
                 "%s needs %d value%s, one per %s, not \"%s\"", key, count,
                 count == 1 ? "" : "s", whose, text.c_str());
    values = std::make_unique<T[]>(count);
    std::copy(read.begin(), read.end(), values.get());
  };
  const auto readInt = [&](const string& key,
                           std::optional<int> fallback = {}) {
    const string text =
        fallback ? config.read<string>(key, std::to_string(*fallback))
                 : config.read<string>(key);
    std::vector<int> values;
    requireInput(readList(text, values) && values.size() == 1,
                 "%s needs one integer, got '%s'", key.c_str(), text.c_str());
    return values.front();
  };
  const auto readFiniteReal = [&](const char* key, double fallback) {
    if (!config.keyExists(key))
      return fallback;
    std::vector<double> values;
    const auto text = config.read<string>(key);
    requireInput(readList(text, values) && values.size() == 1,
                 "%s needs one finite number, got '%s'", key, text.c_str());
    return values.front();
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
    ncycles = config.read<int>("ncycles");
    th = config.read<double>("th", 1.0);
    // the theta scheme is unconditionally stable only for th >= 1/2
    requireInput(th >= 0.5, "th must be at least 0.5, not %g", th);

    Smooth = config.read<double>("Smooth", 1.0);
    SmoothNiter = config.read<int>("SmoothNiter", 6);
    solver_ = iPic3D::kDefaultSolverConfig;
    readSwitch(config, "HaloOverlap", solver_.haloOverlap);
    solver_.sourceGrowthLimit =
        readFiniteReal("SolverSourceGrowthLimit", solver_.sourceGrowthLimit);
    readSwitch(config, "SolverStopOnNonConvergence",
               solver_.stopOnNonConvergence);

    SaveDirName = config.read<string>("SaveDirName", "data");
    RestartDirName = config.read<string>("RestartDirName", "data");
    RestartReadDirName = RestartDirName;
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
    fieldWriteMethod = config.read<string>("FieldWriteMethod");
    // one of this build, also with the field output off (the key is
    // required): an output would otherwise stop the run at its first cycle
    const bool hdf5Fields =
        fieldWriteMethod == "shdf5" || fieldWriteMethod == "phdf5";
    requireInput(hdf5Fields || fieldWriteMethod == "pvtk" ||
                     fieldWriteMethod == "nbcvtk",
                 "FieldWriteMethod must be shdf5, phdf5, pvtk or nbcvtk, not "
                 "%s",
                 fieldWriteMethod.c_str());
    requireInput(!hdf5Fields || kBuildHasHDF5,
                 "FieldWriteMethod = %s needs a build with HDF5 "
                 "(USE_HDF5=ON); pvtk and nbcvtk write VTK files",
                 fieldWriteMethod.c_str());
    requireInput(fieldWriteMethod != "phdf5" || kBuildHasParallelHDF5,
                 "FieldWriteMethod = phdf5 needs a build with parallel HDF5 "
                 "(USE_PHDF5=ON); shdf5 writes the fields with serial HDF5, "
                 "one file per rank");
    SimName = config.read<string>("SimulationName");
    PoissonCorrection = config.read<string>("PoissonCorrection", "no");
    PoissonCorrectionCycle = config.read<int>("PoissonCorrectionCycle", 10);
    PoissonCorrectionPlanetCells =
        readFiniteReal("PoissonCorrectionPlanetCells", -1);
    poissonCorrectionExcludeOpenLayers = false;
    readSwitch(config, "PoissonCorrectionExcludeOpenLayers",
               poissonCorrectionExcludeOpenLayers);
    divBCorrection = config.read<string>("divBCorrection", "no");
    divBCorrectionCycle = config.read<int>("divBCorrectionCycle", 10);
    // the field solver takes cycle % <name>Cycle
    requireInput(PoissonCorrection != "yes" || PoissonCorrectionCycle >= 1,
                 "PoissonCorrectionCycle must be at least 1, not %d",
                 PoissonCorrectionCycle);
    requireInput(divBCorrection != "yes" || divBCorrectionCycle >= 1,
                 "divBCorrectionCycle must be at least 1, not %d",
                 divBCorrectionCycle);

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
      opts.restartLength = readInt(length, opts.restartLength);
      opts.maxRestarts = readInt(restarts, opts.maxRestarts);
      opts.tolerance = readFiniteReal(tolerance, opts.tolerance);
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
               PoissonCorrection == "yes" || divBCorrection == "yes");
    NiterMover = config.read<int>("NiterMover", 3);
    // the movers take the average velocity from the first iteration
    requireInput(NiterMover >= 1, "NiterMover must be at least 1, not %d",
                 NiterMover);
    solver_.chebMaxIter = readInt("ChebyshevMaxIter", solver_.chebMaxIter);
    solver_.chebEigMin = readFiniteReal("ChebyshevEigMin", solver_.chebEigMin);
    solver_.chebEigMax = readFiniteReal("ChebyshevEigMax", solver_.chebEigMax);
    solver_.blockJacobiSweeps =
        readInt("BlockJacobiSweeps", solver_.blockJacobiSweeps);
    solver_.blockJacobiOmega =
        readFiniteReal("BlockJacobiOmega", solver_.blockJacobiOmega);
    solver_.poissonChebMaxIter =
        readInt("PoissonChebMaxIter", solver_.poissonChebMaxIter);
    solver_.poissonChebRescaleEigMin = readFiniteReal(
        "PoissonChebRescaleEigMin", solver_.poissonChebRescaleEigMin);
    solver_.poissonChebRescaleEigMax = readFiniteReal(
        "PoissonChebRescaleEigMax", solver_.poissonChebRescaleEigMax);
    solver_.poissonChebEigRatio =
        readFiniteReal("PoissonChebEigRatio", solver_.poissonChebEigRatio);
    // take the injection of the particless
    Vinj = config.read<double>("Vinj", 0.0);

    // take the output cycles
    FieldOutputCycle = config.read<int>("FieldOutputCycle", 100);
    ParticlesOutputCycle = config.read<int>("ParticlesOutputCycle", 0);
    FieldOutputTag = config.read<string>("FieldOutputTag", "");
    ParticlesOutputTag = config.read<string>("ParticlesOutputTag", "");
    // an unknown token: refused here, as the HDF5 writer would ignore it.
    // Parsed before the call that prints the token: the arguments of a call
    // are evaluated in no set order.
    string unknownToken;
    const bool particleTagValid = parseParticleTag(
        ParticlesOutputTag, ParticlesOutputArrays, unknownToken);
    requireInput(particleTagValid,
                 "ParticlesOutputTag: %s is not position, velocity, q or ID",
                 unknownToken.c_str());
    // the backends of the particle output and of the checkpoints; another
    // one of the build if it lacks the one asked for (IOManager)
    auto readFileBackend = [&](const char* key) {
      const string method = config.read<string>(key, "");
      requireInput(method.empty() || method == "adios2" || method == "shdf5",
                   "%s must be adios2 or shdf5, not %s", key, method.c_str());
      return method;
    };
    ParticlesWriteMethod = readFileBackend("ParticlesWriteMethod");
    RestartWriteMethod = readFileBackend("RestartWriteMethod");
    // outputs written on writer threads while the run goes on
    // (AsyncOutput.h), or at their cycle on the main thread
    readSwitch(config, "AsyncOutput", asyncOutput);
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
    MomentsOutputTag = config.read<string>("MomentsOutputTag", "");
    outputConfig_ = parseOutputTags(FieldOutputTag, MomentsOutputTag, ns);
    TestParticlesOutputCycle = config.read<int>("TestPartOutputCycle", 0);
    testPartFlushCycle = config.read<int>("TestParticlesOutputCycle", 10);
    RestartOutputCycle = config.read<int>("RestartOutputCycle", 5000);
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

  // read everything from input file, if restart is true, overwrite the setting

  restart_status = 0;
  last_cycle = -1;
  c = readFiniteReal("c", 1.0);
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
  auto requireSplit = [&](const char* cellKey, int cells, const char* rankKey,
                          int ranks) {
    requireInput(cells >= 1 && ranks >= 1,
                 "%s and %s must be positive, not %d and %d", cellKey, rankKey,
                 cells, ranks);
    const RankSplit split{cells, ranks};
    requireInput(1LL * (ranks - 1) * split.regularCells() < cells,
                 "%s = %d over %s = %d ranks of %d cells each leaves the last "
                 "rank no cells; choose values that leave it at least one, "
                 "for example with %s dividing %s",
                 cellKey, cells, rankKey, ranks, split.regularCells(), rankKey,
                 cellKey);
  };
  requireSplit("nxc", nxc, "XLEN", XLEN);
  requireSplit("nyc", nyc, "YLEN", YLEN);
  requireSplit("nzc", nzc, "ZLEN", ZLEN);
  requireInput(XLEN <= INT_MAX / YLEN / ZLEN,
               "XLEN * YLEN * ZLEN exceeds the maximum MPI rank count (%d)",
               INT_MAX);
  for (int a = 0; a < 3; ++a) {
    const string key = string("PERIODIC") + "XYZ"[a];
    periodicAxis[a] = config.read<bool>(key, BoundaryDefaults::periodic);
    periodicP[a] = config.read<bool>(key + "_P", periodicAxis[a]);
  }

  // The Smooth filter damps every mode but k = 0 only for Smooth in [0, 1]:
  // above 1 every other mode grows, below 0 the shortest ones do.  Below
  // smoothFlipBound() it flips the shortest modes (a warning in Print).
  requireInput(Smooth >= 0.0 && Smooth <= 1.0,
               "Smooth must be in [0, 1], not %g", Smooth);
  // the div(B) face rules take the next inner node: a non-periodic direction
  // needs 2 cells
  requireInput(divBCorrection != "yes" || ((nxc > 1 || periodicAxis[0]) &&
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
  PlanetReflectMinRadius = readFiniteReal("PlanetReflectMinRadius", 1.05);
  requireInput(PlanetReflectMinRadius >= 1.0,
               "PlanetReflectMinRadius must be at least 1, not %g",
               PlanetReflectMinRadius);

  // ── Exosphere / planet species parameters ──
  numSolarWindSpecies =
      config.read<int>("ns_solar_wind", ns); // default: all species are SW
  numPlanetarySpecies =
      config.read<int>("ns_planetary", 0); // default: no planetary species
  enableExosphereInjection =
      config.read<int>("AddExosphereInjection", 0); // 0=off, 1=on
  maxInjectionRadius = config.read<double>("RmaxExosphereInjection", 3.0);
  maxExosphereParticlesPerSpecies =
      config.read<int>("MaxExosphereParticlesPerSpecies", 0); // 0 = unlimited
  // the solver injects into the species from ns_solar_wind on, whose
  // neutral parameters (below) are ns_planetary
  requireInput(numSolarWindSpecies >= 0 && numSolarWindSpecies <= ns &&
                   numPlanetarySpecies >= 0,
               "ns_solar_wind must be from 0 to ns (%d) and ns_planetary at "
               "least 0, not %d and %d",
               ns, numSolarWindSpecies, numPlanetarySpecies);
  requireInput(!enableExosphereInjection ||
                   numPlanetarySpecies == ns - numSolarWindSpecies,
               "AddExosphereInjection = 1 needs ns_planetary = ns - "
               "ns_solar_wind = %d, not %d",
               ns - numSolarWindSpecies, numPlanetarySpecies);

  // the neutral parameters of the planetary species, one value each; without
  // planetary species one entry of defaults (the arrays are never null)
  if (numPlanetarySpecies == 0) {
    neutralSurfaceDensity = std::make_unique<double[]>(1);
    exosphericScaleHeight = std::make_unique<double[]>(1);
    photoionizationFrequency = std::make_unique<double[]>(1);
    macroParticleWeightRatio = std::make_unique<double[]>(1);
    exosphericScaleHeight[0] = 1.0;
    macroParticleWeightRatio[0] = 1.0;
  } else {
    const char* planetary = "planetary species";
    readExactList("NeutralSurfaceDensity", numPlanetarySpecies, planetary,
                  neutralSurfaceDensity);
    readExactList("ExosphericScaleHeight", numPlanetarySpecies, planetary,
                  exosphericScaleHeight);
    readExactList("PhotoionizationFrequency", numPlanetarySpecies, planetary,
                  photoionizationFrequency);
    readExactList("MacroParticleWeightRatio", numPlanetarySpecies, planetary,
                  macroParticleWeightRatio);
  }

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
  requireInput(nx + 3LL <= INT_MAX / (ny + 3LL) / (nz + 3LL),
               "local node count exceeds the supported index range");
  // A zero per-cell count is allowed for species that start empty.
  // Nonempty fresh species also need a charge sign (checked below).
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
    if (!ppc)
      continue;
    // Leave room for host vector alignment before converting to int.
    requireInput(
        ppc <= (INT_MAX - std::max(8, int(DVECWIDTH))) / nx / ny / nz &&
            ParticleArrayConfig::roundedCapacity(
                maxInitialParticles(is) * ParticleArrayConfig::HEADROOM) <=
                UINT32_MAX,
        "initial particle count of species %d exceeds the supported count per "
        "rank",
        is);
    if (!RESTART1 || is >= ns)
      requireInput(qom[is] != 0.,
                   "particle loading needs nonzero qom for species %d", is);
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
  // the exosphere sizes its particles by those per cell of species 0
  // (ExosphereIonization)
  requireInput(!enableExosphereInjection || numPlanetarySpecies == 0 ||
                   getNpcel(0) > 0,
               "AddExosphereInjection = 1 sizes the injected particles by "
               "npcelx * npcely * npcelz of species 0, which is 0: it would "
               "inject none");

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
    bcPHIface[f] = readInt("bcPHIface" + suffix, BoundaryDefaults::bcPHIface);
    bcEMface[f] = readInt("bcEMface" + suffix);
    bcPface[f] = readInt("bcPface" + suffix, BoundaryDefaults::bcPface);
    validateCode("bcEMface" + suffix, bcEMface[f], kFieldCodeNames);
    validateCode("bcPface" + suffix, bcPface[f], kParticleCodeNames);
    hasInflow |= isOpenInflowFace(f);
  }
  if (hasInflow) {
    for (int is = 0; is < ns; ++is) {
      if (rhoINJECT[is] == 0.)
        continue;
      requireInput(qom[is] != 0.,
                   "open inflow needs nonzero qom for injected species %d", is);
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
  openFaceZeroCurrentCycles = readFiniteReal(
      "OpenFaceZeroCurrentCycles", BoundaryDefaults::OpenFaceZeroCurrentCycles);
  requireInput(openFaceZeroCurrentCycles >= 1.0,
               "OpenFaceZeroCurrentCycles must be at least 1, not %g",
               openFaceZeroCurrentCycles);
  openFaceReportCycle =
      readInt("OpenFaceReportCycle", BoundaryDefaults::OpenFaceReportCycle);

  // EM field absorbing boundary condition parameters (SAL on by default; it
  // acts only on open faces, bcEMface = 2)
  yes_sal = readInt("yes_sal", BoundaryDefaults::yes_sal);
  n_layers_sal = readInt("n_layers_sal", BoundaryDefaults::n_layers_sal);
  // B SAL on the components tangential to the face only: the global div(B)
  // correction is consistent only with this choice (see
  // Documentation/boundary-conditions.md)
  sal_tangential_B =
      readInt("sal_tangential_B", BoundaryDefaults::sal_tangential_B);

  // E field inflow BC: master switch for the inflow rows of the Maxwell image
  applyInflowBcsEImage =
      readInt("ApplyInflowBcsEImage", BoundaryDefaults::ApplyInflowBcsEImage);

  // The equilibrium B forced on the y-wall layers of the GEM and ForceFree
  // cases every cycle: off by default (only the conductor walls' BCs)
  forceWallB = readInt("ForceWallB", BoundaryDefaults::ForceWallB);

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

  if (RESTART1) { // you are restarting
    RestartDirName = config.read<string>("RestartDirName", "data");
    RestartReadDirName = RestartDirName;
    restart_status = 1;

    // Resolve the A/B restart checkpoint: the requested slot, or the latest,
    // falling back to the other slot when it is not usable.
    RestartCheckpoint checkpoint = RestartReader::resolveCheckpoint(
        RestartDirName, RestartSlotRequest, RestartSelectionReport);
    RestartReadDirName = checkpoint.dataDir;
    RestartReadSlot = checkpoint.slot;
    last_cycle = checkpoint.cycle;
  }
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
      readList(text, values) && values.size() == kFaces,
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
  openFaceSheathSpecies = -1;
  const int cells[] = {nxc, nyc, nzc}, ranks[] = {XLEN, YLEN, ZLEN};
  const double length[] = {Lx, Ly, Lz};
  for (int f = 0; f < kFaces; ++f) {
    const bool sheath = getOpenFaceSheath(f);
    const bool outflow = zeroCurrentOutflowFaces & (1u << f);
    if (!sheath && !outflow)
      continue;
    requireInput(!sheath || isOpenInflowFace(f),
                 "OpenFaceSheath: the %s face is not an open-inflow face "
                 "(bcPface%s = %d, on an axis not periodic for the particles)",
                 kFaceNames[f], kFaceNames[f], BCparticles::OPEN_INFLOW);
    requireInput(!outflow || particleFaceCode(f) == BCparticles::OPEN_OUTFLOW,
                 "OpenFaceZeroCurrent: %s must be an open particle outflow",
                 kFaceNames[f]);
    const int a = faceAxis(f);
    if (ranks[a] == 1)
      continue;
    const RankSplit split{cells[a], ranks[a]};
    const int own = split.cellsOf(faceHigh(f) ? ranks[a] - 1 : 0);
    if (outflow)
      requireInput(
          own > BCparticles::kOpenFaceLayers,
          "OpenFaceZeroCurrent: the ranks on the %s face have %d cells "
          "along %c; they need more than the %d cells of its band",
          kFaceNames[f], own, "xyz"[a], BCparticles::kOpenFaceLayers);
    // A transverse sheath must see the selected band at its hit point.
    // An ordinary transverse inflow can delete a particle before MPI sees
    // it, so it only needs the physical outflow plane on its owning rank.
    int ownerLayers = sheath ? openInflowLayerCells(f) : -1;
    if (outflow)
      for (int other = 0; other < kFaces; ++other) {
        if (faceAxis(other) == a || !isOpenInflowFace(other))
          continue;
        ownerLayers = std::max(ownerLayers, getOpenFaceSheath(other)
                                                ? BCparticles::kOpenFaceLayers
                                                : 0);
      }
    if (ownerLayers >= 0) {
      const double beyond = (own - ownerLayers) * length[a] / cells[a];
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
  if (!openFaceSheath)
    return;

  // The patches cover the cells of the box between the layers of the
  // open-inflow faces, along every axis
  for (int a = 0; a < 3; ++a) {
    const int layers =
        openInflowLayerCells(2 * a) + openInflowLayerCells(2 * a + 1);
    requireInput(cells[a] > layers,
                 "OpenFaceSheath needs cells between the layers of the "
                 "open-inflow faces along %c, which has %d cells, %d of them "
                 "in the layers",
                 "xyz"[a], cells[a], layers);
  }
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
  in.cycle = config.read<int>("DataAnalysisCycle", in.cycle);
  requireInput(in.cycle >= 0, "DataAnalysisCycle must be >= 0, not %d",
               in.cycle);
  in.outputDir = config.read<string>("DataAnalysisOutputDir", in.outputDir);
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

  readSwitch(config, "VelocityHistogram", in.velocityHistogram);
  readSpeciesMask("VelocityHistGMMSpecies", 1, "VelocityHistogram",
                  in.velocityHistogram, in.histogramSpecies);
  readSwitch(config, "VelocityHistogramMacrocells", in.histogramMacrocells);
  requireInput(!in.histogramMacrocells || in.velocityHistogram,
               "VelocityHistogramMacrocells = 1 needs VelocityHistogram = 1");
  readSwitch(config, "VelocityHistogramFixedRange", in.histogramFixedRange);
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

  readSwitch(config, "VelocityGMM", in.gmm);
  requireInput(!in.gmm || in.velocityHistogram,
               "VelocityGMM = 1 needs VelocityHistogram = 1");
  in.gmmComponents = config.read<int>("GMMComponents", in.gmmComponents);
  in.gmmMaxIterations =
      config.read<int>("GMMMaxIterations", in.gmmMaxIterations);
  in.gmmConvergenceThreshold = config.read<double>("GMMConvergenceThreshold",
                                                   in.gmmConvergenceThreshold);
  readSwitch(config, "GMMWarmStart", in.gmmWarmStart);
  readSwitch(config, "GMMNormalize", in.gmmNormalize);
  readSwitch(config, "GMMCheckCovariance", in.gmmCheckCovariance);
  in.gmmCovarianceTolerance =
      config.read<double>("GMMCovarianceTolerance", in.gmmCovarianceTolerance);
  in.gmmMinVariance = config.read<double>("GMMMinVariance", in.gmmMinVariance);
  readSwitch(config, "GMMPruneComponents", in.gmmPruneComponents);
  in.gmmPruneThreshold =
      config.read<double>("GMMPruneThreshold", in.gmmPruneThreshold);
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
  readSwitch(config, "VelocitySpectra", in.velocitySpectra);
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

bool Collective::field_output_is_off() const { return (FieldOutputCycle <= 0); }

bool Collective::particle_output_is_off() const {
  return getParticlesOutputCycle() <= 0;
}
bool Collective::particle_output_requested() const {
  return !particle_output_is_off() && ParticlesOutputArrays.any();
}
void Collective::readProbesInput(const ConfigFile& config) {
  // the numbers of an optional list
  const auto readNumbers = [&](const string& key, const char* absent,
                               auto& values) {
    using T = typename std::decay_t<decltype(values)>::value_type;
    const string text = config.read<string>(key, absent);
    requireInput(readList(text, values),
                 "%s needs %s separated by spaces, not \"%s\"", key.c_str(),
                 std::is_integral_v<T> ? "integers" : "numbers", text.c_str());
  };
  for (const bool moving : {false, true}) {
    ProbesInput& in = probes_[moving];
    in = ProbesInput();
    in.moving = moving;
    const string keys = moving ? "MovingProbe" : "StationaryProbe";
    const string cycleKey = keys + "OutputCycle",
                 widthKey = keys + "AverageCells", numberKey = keys + "Number";
    std::vector<int> cycle, number, halfWidth;
    readNumbers(cycleKey, "0", cycle);
    requireInput(cycle.size() == 1,
                 "%s needs one number, the interval in cycles (0: off)",
                 cycleKey.c_str());
    in.cycle = cycle[0];
    if (!in.on())
      continue;

    readNumbers(widthKey, "0", halfWidth);
    requireInput((halfWidth.size() == 1 || halfWidth.size() == 3) &&
                     std::all_of(halfWidth.begin(), halfWidth.end(),
                                 [](int c) { return c >= 0; }),
                 "%s needs one number, or three (cx cy cz), at least 0",
                 widthKey.c_str());
    for (int a = 0; a < 3; a++)
      in.halfWidth[a] = halfWidth[halfWidth.size() == 1 ? 0 : a];

    // The number of probes is required: a blank line ends a list
    // (ConfigFile), and would otherwise drop the others unnoticed
    readNumbers(numberKey, "0", number);
    requireInput(number.size() == 1 && number[0] >= 1,
                 "%s = %d needs %s, the number of probes, at least 1",
                 cycleKey.c_str(), in.cycle, numberKey.c_str());
    if (moving) {
      std::istringstream names(
          config.read<string>("MovingProbeTrajectories", ""));
      std::vector<string> files;
      for (string file; names >> file;)
        files.push_back(file);
      requireInput(files.size() == (size_t)number[0],
                   "MovingProbeTrajectories needs the file of each of the "
                   "MovingProbeNumber = %d probes, or the word %s for a probe "
                   "on an orbit, not %zu of them (a blank line ends the list)",
                   number[0], kProbeOrbitName, files.size());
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
    readNumbers("StationaryProbePositions", "", positions);
    requireInput(positions.size() == 3 * (size_t)number[0],
                 "StationaryProbePositions needs x y z of each of the "
                 "StationaryProbeNumber = %d probes, %zu numbers, not %zu (a "
                 "blank line ends the list)",
                 number[0], 3 * (size_t)number[0], positions.size());
    const char* axes = "xyz";
    const ProbeGrid grid = getProbeGrid({0, 0, 0});
    in.positions.resize(number[0]);
    for (int p = 0; p < number[0]; p++)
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
    const bool numbers = readList(line.substr(0, line.find('#')), point);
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
  std::vector<double> mu, centre;
  requireInput(readList(config.read<string>("MovingProbeOrbitMu", ""), mu) &&
                   mu.size() == 1 && mu[0] > 0.0,
               "MovingProbeOrbitMu needs one number above 0: G M of the body "
               "that the probes orbit, in the units of the code");
  requireInput(
      readList(config.read<string>("MovingProbeOrbitCenter", ""), centre) &&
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
    orbit.mu = mu[0];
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

bool Collective::diagnostics_due(int cycle) const {
  return DiagnosticsOutputCycle > 0 && cycle % DiagnosticsOutputCycle == 0;
}
bool Collective::testparticle_output_is_off() const {
  return getTestParticlesOutputCycle() <= 0;
}

void Collective::read_field_restart(const VCtopology3D* vct, const Grid* grid,
                                    arr3_double Bxn, arr3_double Byn,
                                    arr3_double Bzn, arr3_double Ex,
                                    arr3_double Ey, arr3_double Ez,
                                    arr4_double* rhons_, int ns) const {
  // Delegate to RestartReader (implementation in inputoutput/RestartReader.cpp)
  RestartReader::readFields(vct, grid, Bxn, Byn, Bzn, Ex, Ey, Ez, rhons_, ns,
                            getRestartReadDirName(), last_cycle);
}

void Collective::read_particles_restart(const VCtopology3D* vct,
                                        int species_number, vector_double& u,
                                        vector_double& v, vector_double& w,
                                        vector_double& q, vector_double& x,
                                        vector_double& y, vector_double& z,
                                        vector_cudaPclType_ID& id) const {
  // Delegate to RestartReader (implementation in inputoutput/RestartReader.cpp)
  RestartReader::readParticles(vct, species_number, u, v, w, q, x, y, z, id,
                               getTrackParticleID(species_number),
                               getRestartReadDirName(), last_cycle);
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
  init_derived_parameters();
}

Collective::Collective(const ConfigFile& config, const std::string& input_name,
                       bool restart) {
  inputfile = input_name;
  RESTART1 = restart;
  ReadInput(config);
  init_derived_parameters();
}

void Collective::init_derived_parameters() {
  /*! dx = space step - X direction */
  dx = Lx / (double)nxc;
  /*! dy = space step - Y direction */
  dy = Ly / (double)nyc;
  /*! dz = space step - Z direction */
  dz = Lz / (double)nzc;

  if (MPIdata::get_rank() == 0) {
    if (nxc % XLEN)
      warning_printf("XLEN=%d does not divide nxc=%d\n", XLEN, nxc);
    if (nyc % YLEN)
      warning_printf("YLEN=%d does not divide nyc=%d\n", YLEN, nyc);
    if (nzc % ZLEN)
      warning_printf("ZLEN=%d does not divide nzc=%d\n", ZLEN, nzc);
  }
}

std::array<int, 3> Collective::largestRankCells() const {
  return {RankSplit{nxc, XLEN}.regularCells(),
          RankSplit{nyc, YLEN}.regularCells(),
          RankSplit{nzc, ZLEN}.regularCells()};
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
  if (PoissonCorrection == "yes" || divBCorrection == "yes")
    printKrylov("Cleaning FGMRES   : ", solver_.cleaning);
  cout << "Smoothing         : " << (Smooth == 1.0 ? "off" : "on")
       << " (alpha=" << Smooth << ", Niter=" << SmoothNiter << ")" << endl;
  if (Smooth != 1.0 && SmoothNiter % 2 == 1 && Smooth < smoothFlipBound())
    cout << "WARNING: Smooth = " << Smooth << " is below " << smoothFlipBound()
         << " on this grid: the filter's response to the shortest grid modes "
            "is negative, so every pass flips their sign, and the odd "
            "SmoothNiter = "
         << SmoothNiter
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
  // Empty and restored physical species can still have qom = 0.
  for (int is = 0; is < ns; is++) {
    if (qom[is] == 0.0)
      cout << "WARNING: qom of species " << is
           << " is 0: its charge sign and mass (q/qom) are not defined: its "
              "particles, or a charge held fixed for it (a Dipole or Dipole2D "
              "planet, the open faces of a TaylorGreen restart), make the "
              "field solve non-finite; with neither, its bulk-flow energy in "
              "ConservedQuantities.txt is nan"
           << endl;
  }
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
  if (zeroCurrentOutflowFaces) {
    cout << "Zero-current particle outflows :";
    for (int f = 0; f < kFaces; ++f)
      if (zeroCurrentOutflowFaces & (1u << f))
        cout << " " << kFaceNames[f];
    cout << " (relaxation time " << openFaceZeroCurrentCycles << " cycles)"
         << endl;
  }
  if (openFaceSheathSpecies >= 0) {
    cout << "Open-inflow faces with a sheath :";
    for (int f = 0; f < kFaces; f++)
      if (getOpenFaceSheath(f))
        cout << " " << kFaceNames[f];
    cout << " (potential scale from species " << openFaceSheathSpecies << ")"
         << endl;
  }
  if (zeroCurrentOutflowFaces || openFaceSheathSpecies >= 0) {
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
  cout << "Poisson div(E) correction  : " << PoissonCorrection;
  if (PoissonCorrection == "yes")
    cout << ", every " << PoissonCorrectionCycle
         << " cycles (in gpuCalculateE)";
  cout << endl;
  if (PoissonCorrection == "yes" && PoissonCorrectionPlanetCells >= 0.0 &&
      hasPlanet())
    cout << "  source left out          : the planet and "
         << PoissonCorrectionPlanetCells << " cells beyond its surface" << endl;
  if (PoissonCorrection == "yes" && poissonCorrectionExcludeOpenLayers &&
      hasOpenParticleFace)
    cout << "  source left out          : the outer "
         << BCparticles::kOpenFaceLayers
         << " cells on each open particle inflow or outflow" << endl;
  cout << "div(B) cleaning            : " << divBCorrection;
  if (divBCorrection == "yes")
    cout << ", every " << divBCorrectionCycle << " cycles (in gpuCalculateB)";
  cout << endl;
  if (divBCorrection == "yes" && yes_sal && !sal_tangential_B)
    cout << "WARNING: full B SAL with the global div(B) cleaning: the cleaning "
            "carries the SAL's B_n = B0_n at the faces into the whole box; use "
            "sal_tangential_B = 1"
         << endl;
  if (divBCorrection == "yes" && !yes_sal) {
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
  if (enableExosphereInjection && numPlanetarySpecies > 0) {
    cout << "Status                     : enabled" << endl;
    cout << "Solar wind species         : " << numSolarWindSpecies
         << " (indices 0.." << numSolarWindSpecies - 1 << ")" << endl;
    cout << "Planetary species          : " << numPlanetarySpecies
         << " (indices " << numSolarWindSpecies << ".." << ns - 1 << ")"
         << endl;
    cout << "Max injection radius       : " << maxInjectionRadius << " d_i"
         << endl;
    cout << "Planet radius              : " << Planet_radius << " d_i" << endl;
    for (int i = 0; i < numPlanetarySpecies; i++) {
      int globalIdx = numSolarWindSpecies + i;
      cout << "  Species " << globalIdx << " (neutral " << i << "):" << endl;
      cout << "    NeutralSurfaceDensity    = " << neutralSurfaceDensity[i]
           << " n_sw" << endl;
      cout << "    ExosphericScaleHeight    = " << exosphericScaleHeight[i]
           << " d_i" << endl;
      cout << "    PhotoionizationFrequency = " << photoionizationFrequency[i]
           << " wci" << endl;
      cout << "    MacroParticleWeightRatio = " << macroParticleWeightRatio[i]
           << endl;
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

  const auto [nxc_r, nyc_r, nzc_r] = largestRankCells();
  const int nxc_loc = nxc_r + 2, nyc_loc = nyc_r + 2, nzc_loc = nzc_r + 2;
  const int nxn_loc = nxc_loc + 1;
  const int nyn_loc = nyc_loc + 1;
  const int nzn_loc = nzc_loc + 1;
  const long long gridN = (long long)nxn_loc * nyn_loc * nzn_loc;
  const long long gridC = (long long)nxc_loc * nyc_loc * nzc_loc;
  const long long fieldSize =
      (long long)nzn_loc * (nyn_loc - 1) * (nxn_loc - 1);
  const double MB = 1024.0 * 1024.0;

  cout << "Local grid (with ghosts): " << nxc_loc << "x" << nyc_loc << "x"
       << nzc_loc << " cells, " << nxn_loc << "x" << nyn_loc << "x" << nzn_loc
       << " nodes" << endl;

  // Interior cell counts (no ghost layers) — used for particle estimates
  const double intC = (double)nxc_r * nyc_r * nzc_r;

  // Particle SoA arrays (host and device): x, y, z, u, v, w, q, and the ID of
  // the species with TrackParticleID, 8 bytes each
  auto soaArrays = [&](int species) {
    return 7.0 + (getTrackParticleID(species) ? 1.0 : 0.0);
  };

  // Heat flux is computed only when field output writes it (as in
  // c_Solver::initCUDA)
  const bool heatFlux =
      !field_output_is_off() && outputConfig_.needsAnyHeatFlux();

  // --- HOST ---
  // EMfields3D (its constructor): 19 node arrays (E, B, rhon, J, the 3
  // initialization temporaries, B_ext, B_tot) and 4 cell arrays (PHI, Bc);
  // plus the 10 node moments per species.
  double hostEMf = ((19.0 + 10.0 * ns) * gridN + 4.0 * gridC) * 8;
  // The HeatFlux::ComponentCount node heat-flux arrays of each species are
  // allocated only when the output writes the heat flux
  const double hostHeatFlux =
      heatFlux ? ns * HeatFlux::ComponentCount * gridN * 8.0 : 0.0;
  // Restart cell metadata when checkpoints are written: offsets and counts
  // (int) of the guarded and of the active cells, per species
  const double hostRestart =
      RestartOutputCycle > 0 ? ns * 2.0 * (gridC + intC) * 4 : 0.0;
  double hostPcl = 0, hostComm = 0;
  double devPcl = 0, devBuf = 0, devSort = 0, devPlanet = 0;

  for (int i = 0; i < ns; i++) {
    const long long nop_i = maxInitialParticles(i);
    hostPcl += nop_i * soaArrays(i) * 8;
    hostComm += ParticleArrayConfig::AUX_BUFFER_FRACTION * nop_i * 64.0;
    const double cap_i = ParticleArrayConfig::roundedCapacity(
        nop_i * ParticleArrayConfig::HEADROOM);
    const double aux = ParticleArrayConfig::roundedCapacity(
        nop_i * ParticleArrayConfig::AUX_BUFFER_FRACTION);

    devPcl += cap_i * soaArrays(i) * 8;
    // Departure flags, shared exchange records, and filler indices.
    devBuf += cap_i * 8.0 + aux * (64.0 + 4.0);

    if (SortingCycle > 0 || ParticleMerging) // merging sorts by cell
      devSort += 3.0 * gridC * 4 +
                 cap_i * (4.0 + 8.0); // histograms + indices + scratch

    if (hasPlanet())
      devPlanet += ParticleArrayConfig::roundedCapacity(
                       nop_i * ParticleArrayConfig::PLANET_BUFFER_FRACTION) *
                   64.0;
  }
  // Fresh device loads allocate physical host mirrors only when output
  // requests them. A checkpoint or full output may need them on cycle 0.
  const bool deferred = loadPhysicalParticlesOnDevice();
  double hostTest = 0, deviceTest = 0;
  for (int i = ns; i < ns + nstestpart; ++i) {
    const int count = maxInitialParticles(i);
    hostTest += count * soaArrays(i) * 8;
    if (deviceLoading_) {
      const auto batch = ParticleArrayConfig::testBatchCount(count);
      deviceTest =
          std::max(deviceTest, ParticleArrayConfig::roundedCapacity(batch) *
                                   soaArrays(i) * 8);
    }
  }
  const double resident = (deferred ? 0. : hostPcl) + hostTest;
  const double hostTotal =
      (hostEMf + hostHeatFlux + hostRestart + resident + hostComm) / MB;

  cout << "HOST:   EMfields = " << hostEMf / MB << " MB"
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

  double devFieldBuf = fieldSize * 24.0 * 8;
  double devMoments = ns * gridN * 10.0 * 8;
  // GPU field solver (EMfields3D::gpuSolverAllocate): 35 node arrays (and PSI
  // with the div(B) cleaning), plus the smoothed E(n+theta) the mover samples
  // when E is smoothed, the 10 node moments of each species, 16 cell arrays,
  // the Krylov vectors (Maxwell x and b, x and b of each cleaning that is
  // on), the shared Krylov basis V and w, the lazily allocated
  // FGMRES basis Z and Chebyshev-solver / block-Jacobi vectors, the two
  // Chebyshev iterates of the cleaning preconditioner, and the halo send and
  // receive buffers (an estimate from the rank faces, before plan creation).
  const bool smoothE = Smooth != 1.0 && SmoothNiter > 0; // smoothingOn()
  const double intN = (double)(nxn_loc - 2) * (nyn_loc - 2) * (nzn_loc - 2);
  const double nMaxwell = 3.0 * intN;
  const bool divE = PoissonCorrection == "yes", divB = divBCorrection == "yes";
  const bool cleaning = divE || divB;
  // the div(B) rows: the interior nodes, one row plane along a flat axis
  // (EMfields3D::divBExtent)
  const double intB =
      (double)(nxc == 1 && periodicAxis[0] ? nxc_r : nxn_loc - 2) *
      (nyc == 1 && periodicAxis[1] ? nyc_r : nyn_loc - 2) *
      (nzc == 1 && periodicAxis[2] ? nzc_r : nzn_loc - 2);
  const auto krylov =
      solver_.workspace(nMaxwell, divE ? intC : 0, divB ? intB : 0, ns);
  double devSolver =
      (35.0 + (divB ? 1.0 : 0.0) + (smoothE ? 3.0 : 0.0) + 10.0 * ns) * gridN +
      16.0 * gridC + 2.0 * nMaxwell + (divE ? 2.0 * intC : 0.0) +
      (divB ? 2.0 * intB : 0.0) + krylov.v + krylov.w + krylov.z +
      krylov.reductionSlots;
  if (solver_.method == MaxwellSolver::Chebyshev)
    devSolver += 4.0 * nMaxwell;
  if (cleaning)
    devSolver += 2.0 * std::max(divE ? intC : 0.0, divB ? intB : 0.0);
  if (solver_.method == MaxwellSolver::FGMRESBlockJacobi) {
    devSolver += 9.0 * gridN;
    if (solver_.blockJacobiSweeps > 1)
      devSolver += 2.0 * nMaxwell;
  }
  // One send and two receive regions. Self copies use no message buffer.
  devSolver += 3.0 * iPic3D::kHaloMaxBatch * 2.0 *
               ((XLEN > 1 ? (double)nyn_loc * nzn_loc : 0.0) +
                (YLEN > 1 ? (double)nxn_loc * nzn_loc : 0.0) +
                (ZLEN > 1 ? (double)nxn_loc * nyn_loc : 0.0));
  devSolver *= 8;

  // Heat flux (c_Solver::initCUDA): the components and the 4 bulk moments of
  // each species, when computed
  const double devHeatFlux =
      heatFlux ? ns * (HeatFlux::ComponentCount + 4.0) * gridN * 8 : 0.0;

  double devTotal = (devFieldBuf + devMoments + devPcl + devBuf + devSort +
                     devPlanet + devSolver + devHeatFlux) /
                    MB;

  cout << "DEVICE: particles = " << devPcl / MB << " MB"
       << ", buffers = " << devBuf / MB << " MB"
       << ", moments = " << devMoments / MB << " MB"
       << ", field = " << devFieldBuf / MB << " MB"
       << ", field solver = " << devSolver / MB << " MB";
  if (devSort > 0)
    cout << ", sort = " << devSort / MB << " MB";
  if (devPlanet > 0)
    cout << ", planet hit buffers = " << devPlanet / MB << " MB";
  if (devHeatFlux > 0)
    cout << ", heat flux = " << devHeatFlux / MB << " MB";
  cout << endl;
  cout << "        TOTAL = " << devTotal << " MB (" << devTotal / 1024 << " GB)"
       << "  (+ 500 MB CUDA context)" << endl;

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
  my_file << "Smooth                   = " << Smooth << endl;
  my_file << "SmoothNiter              = " << SmoothNiter << endl;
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
