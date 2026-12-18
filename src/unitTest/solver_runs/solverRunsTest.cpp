/**
 * @file solverRunsTest.cpp
 * @brief The whole solver: short runs of the iPIC3D executable on the shipped
 *        decks, reduced, each started through the launcher of the unit tests.
 *
 *   reconnection    GEM with every output, the data analysis, both cleanings
 *                   and particle control: the energy stays bounded, every
 *                   output is written; a restart continues the diagnostics.
 *   restart         a run cut in two by a restart against the same run
 *                   without one, at the cycle of the restart: the same E and
 *                   particle energies, B within what its rebuild changes.
 *   analysis sort   cycle-zero histograms with startup and on-demand sorting.
 *   deposit         a cold drifting plasma, sorted by cell and not: the bulk
 *                   energy of the deposited moments is the kinetic energy of
 *                   the particles, and the two deposits give the same run.
 *   decomposition   the same run on 1 and on 4 ranks, in a closed box, which
 *                   keeps every particle, and with injection on open faces.
 *   magnetosphere   a planet, open faces, injection and the exosphere, on the
 *                   other particle and restart backend; a restart in place,
 *                   which reads the planet's carried charge.
 *   field writers   each field backend of the build writes its files.
 *   cases           every initial condition runs and stays finite, and a
 *                   probe has the values of the field output, all of them, at
 *                   every cycle: a stationary one, a moving one that
 *                   comes to other ranks and through the stationary one,
 *                   where the two have the same values, and one on an orbit
 *                   around it, sped up.
 *   probes          the same with the other ways the solver advances E: no
 *                   smoothing, an odd number of its passes, theta below 1.
 *   test particles  the test species of a deck are written.
 *
 * Usage: solverRunsTest <iPIC3D> <launch.sh> <share/inputfiles> <HDF5 0|1>
 *                       <parallel HDF5 0|1> <ADIOS2 0|1> [group [--smoke]]
 * Without a group, run all checks. CTest requests a smoke test with at most
 * four MPI launches per group. Each group keeps its own logs on failure.
 */

#include "probeReference.h"

#ifdef TEST_ADIOS2
#include <adios2.h>
#endif
#ifdef TEST_SHDF5
#include <hdf5.h>
#include <hdf5_hl.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

constexpr int kRanks = 4;
/** Host threads of a rank: the ranks share the node. */
constexpr const char* kThreads = "2";
/** Largest change of the total energy of the closed reconnection runs, over
 *  their few cycles. */
constexpr double kMaxEnergyDrift = 0.05;
/** At the cycle of the restart, against the same run without it: the largest
 *  relative difference of the electric and kinetic energies (the digits of the
 *  diagnostics file), and of the magnetic one: a checkpoint holds the node B,
 *  from which the restart rebuilds the cell B. */
constexpr double kMaxRestartDifference = 1e-6;
constexpr double kMaxRestartBDifference = 0.05;
/** The same energies between 1 and 4 ranks: a few units of the seven digits
 *  the diagnostics file keeps. */
constexpr double kMaxDecompositionDifference = 1e-5;
/** Bulk over kinetic energy of a cold plasma, minus 1: the digits of the
 *  diagnostics file. */
constexpr double kMaxDepositDifference = 1e-5;
/** A probe against the field output, a few units of its float32, and
 *  against a run without a restart, relative to the largest value. */
constexpr double kMaxProbeDifference = 2e-7;
constexpr double kMaxProbeRestartDifference = 1e-6;
/** The place of the stationary probe along each axis, in the box: in x and
 *  y, the corner of the subdomains of 2 x 2 ranks. */
constexpr std::array<double, 3> kProbePlace = {0.5, 0.5, 0.37};
/** The points of the trajectory of the moving probe: the cycle at which it
 *  is at each, and the place in the box. It starts on a rank, is at
 *  kProbePlace at kMeetCycle, and ends on a third rank. */
struct MovingPoint {
  int cycle;
  std::array<double, 3> place;
};
constexpr int kMeetCycle = 1;
constexpr MovingPoint kMovingPoints[] = {
    {0, {0.2, 0.3, 0.37}}, {kMeetCycle, kProbePlace}, {3, {0.8, 0.2, 0.37}}};
constexpr const char* kTrajectoryFile = "trajectory.txt";
/** The orbit of the second moving probe, around kProbePlace, through the
 *  four subdomains: its radii over the shorter of Lx and Ly, its node angle
 *  in degrees, the cycles of a revolution without the speed-up, the cycle of
 *  a periapsis, and the speed-up. */
constexpr double kOrbitPeriapsis = 0.1, kOrbitApoapsis = 0.3;
constexpr double kOrbitNode = 30.0;
constexpr double kOrbitCycles = 18.0, kOrbitPeriapsisCycle = -1.5;
constexpr double kOrbitSpeedup = 3.0;
/** The halvings that solve Kepler's equation, from an interval of 2. */
constexpr int kKeplerHalvings = 60;
/** The bytes of the header of a probe record, and of its cycle in it. */
constexpr size_t kProbeHeaderBytes = 32, kProbeCycleOffset = 4;
/** The columns of the probes: of the fields, and of each species; before
 *  them, of a moving probe, x, y, z, its velocity and the cells of its
 *  box. */
constexpr int kProbeFieldColumns = 6, kProbeSpeciesColumns = 10;
constexpr int kProbePlaceColumns = 7;
/** Largest distance of a moving probe from its trajectory, over the length
 *  of the box, and of its velocity from that of its orbit, over the speed:
 *  the round-off of the line between two points, and of the orbit. */
constexpr double kMaxPlaceDifference = 1e-12;
/** Lines of a failed run's log that are printed. */
constexpr size_t kLogTail = 25;
using Keys = std::vector<std::pair<std::string, std::string>>;

struct Build {
  std::string binary, launch;
  fs::path decks, work;
  bool hdf5, phdf5, adios2, smoke;
};

int failures = 0;

void check(bool ok, const std::string& what) {
  std::cout << "  [" << (ok ? "ok" : "FAIL") << "] " << what << std::endl;
  failures += !ok;
}

Keys operator+(Keys a, const Keys& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

std::string quoted(const std::string& text) {
  std::string out = "'";
  for (const char c : text)
    out += c == '\'' ? std::string("'\\''") : std::string(1, c);
  return out + "'";
}

/** The shipped deck with the keys replaced, or added. */
std::string deckText(const fs::path& deck, const Keys& keys) {
  std::ifstream in(deck);
  if (!in)
    throw std::runtime_error("cannot read " + deck.string());
  std::vector<std::string> lines;
  for (std::string line; std::getline(in, line);)
    lines.push_back(line);
  for (const auto& [key, value] : keys) {
    const std::string entry = key + " = " + value;
    const auto holds = [&, &name = key](const std::string& line) {
      if (line.compare(0, name.size(), name) != 0)
        return false;
      const size_t next = line.find_first_not_of(" \t", name.size());
      return next != std::string::npos && line[next] == '=';
    };
    const auto it = std::find_if(lines.begin(), lines.end(), holds);
    if (it != lines.end())
      *it = entry;
    else
      lines.push_back(entry);
  }
  std::string text;
  for (const std::string& line : lines)
    text += line + "\n";
  return text;
}

/** The first line of the text file that holds the text, or "". */
std::string lineWith(const fs::path& file, const std::string& text) {
  std::ifstream in(file);
  for (std::string line; std::getline(in, line);)
    if (line.find(text) != std::string::npos)
      return line;
  return "";
}

/** Run the deck and check for successful completion or the requested error. */
bool runSolver(const Build& build, const fs::path& dir, const std::string& deck,
               const Keys& keys, int ranks, bool restart = false,
               const char* expectedError = nullptr) {
  fs::create_directories(dir);
  std::ofstream(dir / "deck.inp") << deckText(build.decks / deck, keys);
  const std::string log = restart ? "restart.log" : "run.log";
  const std::string command =
      "cd " + quoted(dir.string()) + " && sh " + quoted(build.launch) + " " +
      std::to_string(ranks) + " " + quoted(build.binary) + " deck.inp" +
      (restart ? " restart" : "") + " > " + log + " 2>&1";
  const int status = std::system(command.c_str());
  if (expectedError) {
    const bool rejected =
        status != 0 && !lineWith(dir / log, expectedError).empty();
    check(rejected, dir.filename().string() + ": " + expectedError);
    return rejected;
  }
  const bool ok = status == 0;
  check(ok,
        dir.filename().string() + (restart ? ": restart ends" : ": run ends"));
  if (!ok) {
    std::ifstream in(dir / log);
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);)
      lines.push_back(line);
    const size_t first = lines.size() > kLogTail ? lines.size() - kLogTail : 0;
    for (size_t i = first; i < lines.size(); i++)
      std::cout << "    " << lines[i] << "\n";
  }
  return ok;
}

/** A table of the diagnostics: a header, then one row per cycle. */
struct Table {
  std::vector<std::string> names;
  std::vector<std::vector<double>> rows;

  size_t column(const std::string& name) const {
    const auto it = std::find(names.begin(), names.end(), name);
    if (it == names.end())
      throw std::runtime_error("no column " + name);
    return it - names.begin();
  }
  const std::vector<double>* rowAt(int cycle) const {
    const std::vector<double>* found = nullptr;
    for (const auto& row : rows)
      if (static_cast<int>(row[0]) == cycle)
        found = &row; // the last one written for that cycle
    return found;
  }
  int lastCycle() const {
    return rows.empty() ? -1 : static_cast<int>(rows.back()[0]);
  }
  /** Whether the cycles of the rows increase: each one once. */
  bool increasing() const {
    return std::adjacent_find(rows.begin(), rows.end(),
                              [](const auto& a, const auto& b) {
                                return a[0] >= b[0];
                              }) == rows.end();
  }
  bool finite() const {
    for (const auto& row : rows)
      for (const double value : row)
        if (!std::isfinite(value))
          return false;
    return !rows.empty();
  }
};

Table readTable(const fs::path& file) {
  Table table;
  std::ifstream in(file);
  std::string line;
  if (!std::getline(in, line))
    return table;
  std::istringstream header(line);
  for (std::string name; header >> name;)
    table.names.push_back(name);
  while (std::getline(in, line)) {
    std::istringstream row(line);
    std::vector<double> values;
    for (std::string token; row >> token;)
      values.push_back(std::strtod(token.c_str(), nullptr));
    if (values.size() == table.names.size())
      table.rows.push_back(std::move(values));
  }
  return table;
}

Table readConserved(const fs::path& dir) {
  return readTable(dir / "data" / "ConservedQuantities.txt");
}

/** The largest difference at the cycle of the named energies, each relative
 *  to its value in a. */
double energyDifference(const Table& a, const Table& b, int cycle,
                        const std::vector<std::string>& names) {
  const std::vector<double>* const ra = a.rowAt(cycle);
  const std::vector<double>* const rb = b.rowAt(cycle);
  if (!ra || !rb)
    return HUGE_VAL;
  double worst = 0;
  for (const std::string& name : names) {
    const double value = (*ra)[a.column(name)];
    worst = std::max(worst, std::fabs(value - (*rb)[b.column(name)]) /
                                std::fabs(value));
  }
  return worst;
}

/** A non-empty file of the folder whose name holds the text. */
bool holdsFile(const fs::path& dir, const std::string& text) {
  std::error_code error;
  for (const auto& entry : fs::directory_iterator(dir, error))
    if (entry.path().filename().string().find(text) != std::string::npos &&
        (entry.is_directory() || entry.file_size() > 0))
      return true;
  return false;
}

/** The value of a key in the text of a deck, without its comment. */
std::string deckValue(const std::string& text, const std::string& key) {
  std::istringstream in(text);
  std::string found;
  for (std::string line; std::getline(in, line);) {
    std::istringstream words(line.substr(0, line.find('#')));
    std::string name, equals, value;
    if (words >> name >> equals && name == key && equals == "=" &&
        words >> value)
      found = value;
  }
  return found;
}

/** The size of the box of a deck. */
std::array<double, 3> boxOf(const std::string& text) {
  return {std::stod(deckValue(text, "Lx")), std::stod(deckValue(text, "Ly")),
          std::stod(deckValue(text, "Lz"))};
}

/** A number of an input list or of a trajectory, to the last bit. */
std::string number(double value) {
  std::ostringstream out;
  out.precision(17);
  out << value;
  return out.str();
}

/** A place in the box of a deck, as the numbers of an input list. */
std::string placeText(const std::string& text,
                      const std::array<double, 3>& place) {
  const std::array<double, 3> box = boxOf(text);
  std::string at;
  for (int a = 0; a < 3; a++)
    at += number(place[a] * box[a]) + " ";
  return at;
}

/** The orbit of the second moving probe in a run of a deck, in the plane
 *  z of its centre. */
struct Orbit {
  std::array<double, 3> centre;
  double periapsis, apoapsis, mu, periapsisTime;
};

Orbit orbitOf(const std::string& text) {
  const std::array<double, 3> box = boxOf(text);
  const double length = std::min(box[0], box[1]);
  const double dt = std::stod(deckValue(text, "dt"));
  Orbit orbit;
  for (int a = 0; a < 3; a++)
    orbit.centre[a] = kProbePlace[a] * box[a];
  orbit.periapsis = kOrbitPeriapsis * length;
  orbit.apoapsis = kOrbitApoapsis * length;
  const double a = 0.5 * (orbit.periapsis + orbit.apoapsis);
  const double period = kOrbitCycles * dt;
  orbit.mu = 4 * M_PI * M_PI * a * a * a / (period * period);
  orbit.periapsisTime = kOrbitPeriapsisCycle * dt;
  return orbit;
}

/** Where that orbit has the probe at a cycle, and its velocity, from
 *  Kepler's equation solved by halving. */
struct OrbitState {
  std::array<double, 3> position, velocity;
};

OrbitState orbitState(const std::string& text, int cycle) {
  const Orbit orbit = orbitOf(text);
  const double a = 0.5 * (orbit.periapsis + orbit.apoapsis);
  const double e =
      (orbit.apoapsis - orbit.periapsis) / (orbit.apoapsis + orbit.periapsis);
  const double b = a * std::sqrt(1 - e * e);
  const double motion = std::sqrt(orbit.mu / (a * a * a));
  const double time = cycle * std::stod(deckValue(text, "dt"));
  const double M = kOrbitSpeedup * motion * (time - orbit.periapsisTime);
  // E - e sin E grows with E, and E is within e of M
  double low = M - 1, high = M + 1;
  for (int half = 0; half < kKeplerHalvings; half++) {
    const double E = 0.5 * (low + high);
    (E - e * std::sin(E) < M ? low : high) = E;
  }
  const double E = 0.5 * (low + high);
  const double rate = motion / (1 - e * std::cos(E));
  // in the plane of the orbit, then turned by the node angle about z
  const double x = a * (std::cos(E) - e), y = b * std::sin(E);
  const double u = -rate * a * std::sin(E), v = rate * b * std::cos(E);
  const double c = std::cos(kOrbitNode * M_PI / 180);
  const double s = std::sin(kOrbitNode * M_PI / 180);
  return {{orbit.centre[0] + c * x - s * y, orbit.centre[1] + s * x + c * y,
           orbit.centre[2]},
          {c * u - s * v, s * u + c * v, 0.0}};
}

/** A stationary probe at kProbePlace and two moving ones, on the trajectory
 *  of writeTrajectory and on the orbit of orbitOf, all sampled at every
 *  cycle. */
Keys probeKeys(const std::string& text, const std::string& halfWidths) {
  const Orbit orbit = orbitOf(text);
  return {{"StationaryProbeOutputCycle", "1"},
          {"StationaryProbeNumber", "1"},
          {"StationaryProbePositions", placeText(text, kProbePlace)},
          {"StationaryProbeAverageCells", halfWidths},
          {"MovingProbeOutputCycle", "1"},
          {"MovingProbeNumber", "2"},
          {"MovingProbeTrajectories", std::string(kTrajectoryFile) + " orbit"},
          {"MovingProbeAverageCells", halfWidths},
          {"MovingProbeOrbitMu", number(orbit.mu)},
          {"MovingProbeOrbitCenter", placeText(text, kProbePlace)},
          {"MovingProbeOrbitPeriapsis", number(orbit.periapsis)},
          {"MovingProbeOrbitApoapsis", number(orbit.apoapsis)},
          {"MovingProbeOrbitNode", number(kOrbitNode)},
          {"MovingProbeOrbitPeriapsisTime", number(orbit.periapsisTime)},
          {"MovingProbeOrbitSpeedup", number(kOrbitSpeedup)}};
}

/** The trajectory of the moving probe of a run of a deck, in its folder:
 *  kMovingPoints, with a comment and a blank line. */
void writeTrajectory(const fs::path& dir, const std::string& text) {
  fs::create_directories(dir);
  const double dt = std::stod(deckValue(text, "dt"));
  std::ofstream out(dir / kTrajectoryFile);
  out << "# t x y z\n\n";
  for (const MovingPoint& point : kMovingPoints)
    out << number(point.cycle * dt) << " " << placeText(text, point.place)
        << "# cycle " << point.cycle << "\n";
}

/** Where that trajectory has the probe at a cycle, along an axis, as a part
 *  of the box. */
double movingPlace(int cycle, int a) {
  const MovingPoint* to = std::begin(kMovingPoints) + 1;
  while (to + 1 < std::end(kMovingPoints) && to->cycle <= cycle)
    to++;
  const MovingPoint& from = to[-1];
  const double part =
      std::min(1.0, (double)(cycle - from.cycle) / (to->cycle - from.cycle));
  return (1 - part) * from.place[a] + part * to->place[a];
}

/** The samples of a probe of a set of a run (stationary or moving): cycle
 *  and values. */
using ProbeSamples = std::vector<std::pair<int, std::vector<double>>>;

ProbeSamples readProbe(const fs::path& dir, const char* set, int id,
                       int values) {
  ProbeSamples samples;
  std::ifstream in(dir / "data" / "probes" / set /
                       ("probe" + std::to_string(id) + ".bin"),
                   std::ios::binary);
  std::vector<double> data(values);
  for (char header[kProbeHeaderBytes]; in.read(header, sizeof(header));) {
    std::int32_t cycle;
    std::memcpy(&cycle, header + kProbeCycleOffset, sizeof(cycle));
    if (in.read(reinterpret_cast<char*>(data.data()),
                data.size() * sizeof(double)))
      samples.push_back({cycle, data});
  }
  return samples;
}

/** Whether the samples are those of the cycles [0, end), once and in order. */
bool holdsCycles(const ProbeSamples& samples, int end) {
  bool ok = (int)samples.size() == end;
  for (int cycle = 0; ok && cycle < end; cycle++)
    ok = samples[cycle].first == cycle;
  return ok;
}

/** A field of a legacy binary VTK file: components values per node, x
 *  fastest, big-endian float32. */
struct VtkField {
  int nodes[3] = {0, 0, 0}, components = 1;
  std::string bytes; // of the values
  double at(int i, int j, int k, int component) const {
    const size_t node = ((size_t)k * nodes[1] + j) * nodes[0] + i;
    const char* big = bytes.data() + 4 * (node * components + component);
    const char little[4] = {big[3], big[2], big[1], big[0]};
    float value;
    std::memcpy(&value, little, sizeof(value));
    return value;
  }
};

VtkField readVtk(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  const std::string file((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
  VtkField field;
  // the header of the build before the data holds binary strings: the last
  // of each keyword starts the data
  size_t data = file.rfind("\nVECTORS");
  if (data != std::string::npos)
    field.components = 3;
  else
    data = file.rfind("\nLOOKUP_TABLE");
  const size_t size = file.find("DIMENSIONS");
  if (data == std::string::npos || size == std::string::npos)
    throw std::runtime_error("not a VTK field: " + path.string());
  std::istringstream dimensions(file.substr(size + 10, 100));
  dimensions >> field.nodes[0] >> field.nodes[1] >> field.nodes[2];
  field.bytes = file.substr(file.find('\n', data + 1) + 1);
  if (field.bytes.size() < (size_t)4 * field.nodes[0] * field.nodes[1] *
                               field.nodes[2] * field.components)
    throw std::runtime_error("a VTK field cut short: " + path.string());
  return field;
}

// The four-species GEM runs exercise both tensor layouts. Read the stored
// species independently of the solver's tag parser and check every node.
template <class Read> bool tensorTotals(Read read, double tolerance) {
  for (const std::string name : {"PXY", "Qxyz"}) {
    const auto total = read(name, -1);
    if (total.empty())
      return false;
    std::vector<double> sum(total.size()), magnitude(total.size());
    for (int species = 0; species < 4; ++species) {
      const auto values = read(name, species);
      if (values.size() != total.size())
        return false;
      for (size_t i = 0; i < total.size(); ++i) {
        sum[i] += values[i];
        magnitude[i] += std::abs(values[i]);
      }
    }
    for (size_t i = 0; i < total.size(); ++i)
      if (!std::isfinite(total[i]) || !std::isfinite(sum[i]) ||
          std::abs(total[i] - sum[i]) > tolerance * magnitude[i])
        return false;
  }
  return true;
}

#ifdef TEST_SHDF5
std::vector<double> readHdf5Field(hid_t file, const std::string& key,
                                  std::array<hsize_t, 3>* shape = nullptr) {
  int rank = 0;
  std::array<hsize_t, 3> dims{};
  if (H5LTget_dataset_ndims(file, key.c_str(), &rank) < 0 || rank != 3 ||
      H5LTget_dataset_info(file, key.c_str(), dims.data(), nullptr, nullptr) <
          0)
    return {};
  if (shape)
    *shape = dims;
  std::vector<double> data(dims[0] * dims[1] * dims[2]);
  if (H5LTread_dataset_double(file, key.c_str(), data.data()) < 0)
    return {};
  return data;
}

bool hdf5TensorTotals(const fs::path& path, bool parallel) {
  const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  if (file < 0)
    return false;
  const bool ok = tensorTotals(
      [&](std::string name, int species) {
        if (name == "PXY")
          name = "pXY";
        std::string key = parallel ? "/Fields/" : "/moments/";
        if (!parallel && species >= 0)
          key += "species_" + std::to_string(species) + "/";
        key += name;
        if (species < 0)
          key += "_tot";
        else if (parallel)
          key += "_" + std::to_string(species);
        if (!parallel)
          key += "/cycle_8";
        return readHdf5Field(file, key);
      },
      1e-14);
  H5Fclose(file);
  return ok;
}

/** The serial-HDF5 rank file holds the field output of these cycles and,
 *  with serial-HDF5 particles, their particle output (the datasets
 *  <group>/cycle_<N>). */
void checkOutputCycles(const fs::path& data, const std::string& store,
                       std::initializer_list<int> cycles,
                       const std::string& what) {
  const hid_t file =
      H5Fopen((data / "proc0.hdf").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  const auto holds = [&](const std::string& group) {
    bool all = file >= 0;
    for (const int cycle : cycles)
      all = all &&
            H5Lexists(file, (group + "/cycle_" + std::to_string(cycle)).c_str(),
                      H5P_DEFAULT) > 0;
    return all;
  };
  check(holds("/fields/Bx"), "field output " + what);
  if (store == "shdf5")
    check(holds("/particles/species_0/x"), "particle output " + what);
  if (file >= 0)
    H5Fclose(file);
}
#endif

/** The largest difference at a cycle between the values of a probe at x and
 *  those of its definition in the field output, over the largest value of
 *  each field; the column in name. */
double probeDifference(const fs::path& dir, const std::string& text,
                       const std::array<int, 3>& halfWidth, int cycle,
                       const std::array<double, 3>& x,
                       const std::vector<double>& values, std::string& name) {
  const std::string prefix = deckValue(text, "SimulationName") + "_";
  const std::string suffix = "_" + std::to_string(cycle) + ".vtk";
  const std::array<double, 3> box = boxOf(text);
  // the files and components of the columns
  std::vector<std::pair<std::string, int>> columns;
  for (const char* vector : {"E", "B"})
    for (int c = 0; c < 3; c++)
      columns.push_back({vector, c});
  for (int s = 0; s < std::stoi(deckValue(text, "ns")); s++) {
    const std::string species = std::to_string(s);
    columns.push_back({"rho" + species, 0});
    for (int c = 0; c < 3; c++)
      columns.push_back({"J" + species, c});
    for (const char* tensor : {"PXX", "PXY", "PXZ", "PYY", "PYZ", "PZZ"})
      columns.push_back({tensor + species, 0});
  }
  if (columns.size() != values.size())
    return HUGE_VAL;
  double worst = 0;
  for (size_t v = 0; v < columns.size(); v++) {
    const auto& [quantity, component] = columns[v];
    const VtkField field = readVtk(dir / "data" / (prefix + quantity + suffix));
    const std::array<int, 3> cells = {field.nodes[0] - 1, field.nodes[1] - 1,
                                      field.nodes[2] - 1};
    double largest = 0;
    for (int i = 0; i <= cells[0]; i++)
      for (int j = 0; j <= cells[1]; j++)
        for (int k = 0; k <= cells[2]; k++)
          largest = std::max(largest, std::fabs(field.at(i, j, k, component)));
    const double reference = probeReference(
        cells, box, halfWidth, x, [&, &c = component](int i, int j, int k) {
          return field.at(i, j, k, c);
        });
    const double difference =
        std::fabs(values[v] - reference) / (largest > 0 ? largest : 1);
    if (!(difference <= worst)) { // also a NaN
      worst = difference;
      name = quantity + "[" + std::to_string(component) + "]";
    }
  }
  return worst;
}

std::string sci(double value) {
  char text[32];
  std::snprintf(text, sizeof(text), "%.2e", value);
  return text;
}

// The reduced decks
const char* const kGem2D = "magneticReconnection/testGEM2Dsmall.inp";
const char* const kExosphere =
    "magnetosphere/testMagnetosphere3DsmallExosphereIonization.inp";

/** GEM on 32 x 16 cells, two particles per cell and axis. */
Keys gemKeys(int xlen, int ylen, int cycles) {
  return {{"nxc", "32"},
          {"nyc", "16"},
          {"XLEN", std::to_string(xlen)},
          {"YLEN", std::to_string(ylen)},
          {"ZLEN", "1"},
          {"ncycles", std::to_string(cycles)},
          {"npcelx", "2 2 2 2"},
          {"npcely", "2 2 2 2"},
          {"npcelz", "2 2 2 2"}};
}

/** No output but the diagnostics of every other cycle. */
const Keys kQuiet = {{"FieldWriteMethod", "pvtk"},
                     {"FieldOutputCycle", "0"},
                     {"DiagnosticsOutputCycle", "2"},
                     {"ParticlesOutputCycle", "0"},
                     {"RestartOutputCycle", "0"},
                     {"DataAnalysisCycle", "0"},
                     {"CallFinalize", "0"}};

/** The particle and restart backend: the first the build has. */
std::string storeBackend(const Build& build) {
  return build.adios2 ? "adios2" : build.hdf5 ? "shdf5" : "";
}

#ifdef TEST_TIME_RANKS
void checkRankTimers(const fs::path& data, int firstCycle, int cycles) {
  for (int rank = 0; rank < kRanks; ++rank) {
    const auto path = data / ("timing-from-" + std::to_string(firstCycle) +
                              "-rank-" + std::to_string(rank) + ".csv");
    std::ifstream in(path);
    std::string line;
    std::getline(in, line);
    std::string header = "rank,window,region,calls,host_ns,compute_other_ns,"
                         "mpi_ns,mpi_wait_ns,gpu_wait_ns,task_wait_ns,steps";
    for (const std::string suffix : {"", "_call"})
      for (const std::string metric : {"host", "compute_other", "mpi",
                                       "mpi_wait", "gpu_wait", "task_wait"})
        header +=
            "," + metric + suffix + "_mean_ns," + metric + suffix + "_std_ns";
    bool valid = line == header;
    std::map<std::string, long long> cycleCalls, run;
    bool splitReduction = false, skipped = false, repeated = false;
    while (std::getline(in, line)) {
      std::replace(line.begin(), line.end(), ',', ' ');
      std::istringstream row(line);
      std::string window, region;
      int id, steps;
      long long calls, wall, other, mpi, mpiWait, gpuWait, taskWait;
      if (!(row >> id >> window >> region >> calls >> wall >> other >> mpi >>
            mpiWait >> gpuWait >> taskWait >> steps)) {
        valid = false;
        break;
      }
      valid &= id == rank && calls >= 0 &&
               (window == "run" || window == "loop" || window == "steady") &&
               wall == other + mpi + mpiWait + gpuWait + taskWait;
      const int expected = window == "run" || region == "SteadyState"
                               ? 0
                               : cycles - (window == "steady");
      valid &= steps == expected;
      const std::array totals{wall, other, mpi, mpiWait, gpuWait, taskWait};
      auto checkStats = [&](long long count) {
        double hostStd = 0;
        for (std::size_t i = 0; i < totals.size(); ++i) {
          const auto total = totals[i];
          double mean = 0, deviation = 0;
          valid &= (row >> mean >> deviation) && total >= 0 &&
                   std::isfinite(deviation) && deviation >= 0 &&
                   (count > 1 || deviation == 0) &&
                   std::abs(mean - (count ? double(total) / count : 0)) < 0.01;
          if (i == 0)
            hostStd = deviation;
        }
        return hostStd;
      };
      const double stepStd = checkStats(steps);
      const double callStd = checkStats(calls);
      if (window == "loop" && region == "OutputCopy" && steps > 1) {
        // The last step skips the copy. Add its zero to the call samples.
        const double mean = double(wall) / (steps - 1);
        const double variance =
            callStd * callStd * (steps - 2) / (steps - 1) + mean * mean / steps;
        skipped = calls == steps - 1 &&
                  std::abs(stepStd - std::sqrt(variance)) < 0.01;
      }
      if (window == "loop" && region == "Mover")
        repeated = calls > steps && callStd > 0;
      if (window == "run")
        run[region] = wall;
      if (region == "Cycle")
        valid &= cycleCalls.emplace(window, calls).second;
      if (region == "KrylovReduce" && window == "steady")
        splitReduction = mpi > 0 && gpuWait > 0;
    }
    check(valid && splitReduction && skipped && repeated &&
              cycleCalls["run"] == cycles && cycleCalls["loop"] == cycles &&
              cycleCalls["steady"] == cycles - 1 && run["Startup"] > 0 &&
              run["Finalization"] > 0 && run["CycleLoop"] >= run["Cycle"] &&
              run["Program"] ==
                  run["Startup"] + run["CycleLoop"] + run["Finalization"],
          "rank activity and cycle totals in " + path.filename().string());
  }
}
#endif

#ifdef TEST_ADIOS2
void checkParticleSteps(const fs::path& data,
                        const std::vector<int>& expected) {
  adios2::ADIOS adios;
  auto io = adios.DeclareIO("particle history");
  auto reader = io.Open((data / "particle_0.bp").string(),
                        adios2::Mode::ReadRandomAccess);
  auto cycle = io.InquireVariable<int>("cycle");
  std::vector<int> labels;
  if (cycle) {
    cycle.SetStepSelection({0, cycle.Steps()});
    reader.Get(cycle, labels, adios2::Mode::Sync);
  }
  check(labels == expected && reader.Steps() == expected.size(),
        "ADIOS2 has exactly one step per expected output cycle");
  reader.Close();
}
#endif

void testReconnection(const Build& build) {
  std::cout << "reconnection\n";
  const fs::path dir = build.work / "reconnection";
  const std::string store = storeBackend(build);
  const Keys keys =
      gemKeys(2, 2, 12) +
      Keys{{"PoissonCorrection", "yes"},
           {"PoissonCorrectionCycle", "3"},
           {"divBCorrection", "yes"},
           {"divBCorrectionCycle", "3"},
           {"FieldWriteMethod", build.hdf5 ? "shdf5" : "pvtk"},
           {"FieldOutputCycle", "4"},
           {"FieldOutputTag", "B+E+Je+Ji+rho"},
           {"MomentsOutputTag", "rho+J+P+Q+rho_tot+J_tot+P_tot+Q_tot"},
           {"ParticlesOutputCycle", store.empty() ? "0" : "4"},
           {"ParticlesOutputTag", "position+velocity+q+ID"},
           {"RestartOutputCycle", store.empty() ? "0" : "6"},
           {"DiagnosticsOutputCycle", "2"},
           {"DataAnalysisCycle", "4"},
           {"VelocityHistogram", "1"},
           {"VelocityGMM", "1"},
           {"GMMComponents", "3"},
           {"VelocitySpectra", "1"},
           {"MacrocellNx", "4"},
           {"MacrocellNy", "4"},
           {"MacrocellNz", "1"},
           {"VelocitySpectraSpecies", "1 1 0 0"},
           {"ParticleSplitting", "1"},
           {"ParticleSplittingThreshold", "1.5"},
           {"ParticleMerging", "1"},
           {"ParticleMergingThreshold", "1.2"}} +
      (store.empty() ? Keys{{"CallFinalize", "0"}}
                     : Keys{{"ParticlesWriteMethod", store},
                            {"RestartWriteMethod", store}});
  if (!runSolver(build, dir, kGem2D, keys, kRanks))
    return;
  const Table first = readConserved(dir);
  check(first.finite() && first.lastCycle() == 12,
        "diagnostics finite up to the last cycle, 12, last " +
            std::to_string(first.lastCycle()));
  if (first.finite()) {
    const size_t gauss = first.column("Gauss_RMS");
    check(
        gauss == first.column("Pz") + 1 &&
            std::all_of(first.rows.begin(), first.rows.end(),
                        [gauss](const auto& row) { return row[gauss] >= 0; }) &&
            first.rows.back()[gauss] > 0,
        "conserved output includes the Gauss RMS after Pz");
    const size_t total = first.column("Total_Energy");
    const double drift =
        std::fabs(first.rows.back()[total] / first.rows[0][total] - 1);
    check(drift < kMaxEnergyDrift,
          "total energy bounded: change " + sci(drift));
  }
  const fs::path data = dir / "data";
#ifdef TEST_TIME_RANKS
  checkRankTimers(data, 0, 12);
#endif
#ifdef TEST_SHDF5
  if (build.hdf5) {
    check(hdf5TensorTotals(data / "proc0.hdf", false),
          "serial HDF5 tensor totals");
    checkOutputCycles(data, store, {0, 4, 8, 12},
                      "at the multiples of 4 and the last cycle, 12");
  }
#endif
  if (build.adios2)
    check(holdsFile(data, "particle_0.bp"), "ADIOS2 particle file");
  for (const char* folder :
       {"velocityHistogram", "velocityGMM", "macrocellSpectra"})
    check(holdsFile(dir / folder, "subDomain0"),
          std::string(folder) + " records");
  if (store.empty())
    return;
  check(holdsFile(data, "latest_restart.json"), "checkpoint manifest");
  if (!runSolver(build, dir, kGem2D, keys + Keys{{"ncycles", "6"}}, kRanks,
                 true))
    return;
#ifdef TEST_TIME_RANKS
  checkRankTimers(data, 12, 6);
#endif
#ifdef TEST_SHDF5
  if (build.hdf5)
    checkOutputCycles(data, store, {0, 4, 8, 12, 16, 18},
                      "of the restart: its first cycle 12 again, 16 and its "
                      "last cycle, 18");
#endif
  const Table next = readConserved(dir);
#ifdef TEST_ADIOS2
  if (build.adios2)
    checkParticleSteps(data, {0, 4, 8, 12, 16, 18});
#endif
  check(next.finite() && next.lastCycle() == 18 && next.increasing(),
        "the restart continues the diagnostics to cycle 18, each cycle once, "
        "last " +
            std::to_string(next.lastCycle()));
  // a header, then the cycles 0 to 18
  std::ifstream counts(data / "particleNum0.csv");
  const auto lines = std::count(std::istreambuf_iterator<char>(counts),
                                std::istreambuf_iterator<char>(), '\n');
  check(lines == 20, "the restart continues the particle counts, each cycle "
                     "once: " +
                         std::to_string(lines) + " lines");
}

void testRestart(const Build& build) {
  const std::string store = storeBackend(build);
  if (store.empty())
    return;
  std::cout << "restart\n";
  const std::string text = deckText(build.decks / kGem2D, gemKeys(2, 2, 8));
  const Keys common = kQuiet + probeKeys(text, "0") +
                      Keys{{"RestartWriteMethod", store},
                           {"RestartOutputCycle", "4"},
                           {"CallFinalize", "1"}};
  const fs::path whole = build.work / "restart_whole";
  const fs::path cut = build.work / "restart_cut";
  writeTrajectory(whole, text);
  writeTrajectory(cut, text);
  if (!runSolver(build, whole, kGem2D, gemKeys(2, 2, 8) + common, kRanks) ||
      !runSolver(build, cut, kGem2D, gemKeys(2, 2, 4) + common, kRanks))
    return;

  runSolver(build, cut, kGem2D,
            gemKeys(2, 2, 4) + common + Keys{{"qom", "-64 0 -64 1"}}, kRanks,
            true, "species 1 needs nonzero qom");

  // A checkpoint from a version without Gauss_RMS can have an older
  // conserved table and a backup from a previous restart at this cycle.
  const auto data = cut / "data";
  const auto backup = data / "ConservedQuantities_before_cycle4.txt";
  std::ofstream(data / "ConservedQuantities.txt") << "Cycle Pz\n0 0\n";
  std::ofstream(backup) << "earlier backup\n";
  if (!runSolver(build, cut, kGem2D, gemKeys(2, 2, 4) + common, kRanks, true))
    return;
  const Table a = readConserved(whole), b = readConserved(cut);
  check(
      a.names == b.names && b.rowAt(4) && !b.rowAt(0) &&
          lineWith(backup, "earlier backup") == "earlier backup" &&
          readTable(data / "ConservedQuantities_before_cycle4_2.txt").rowAt(0),
      "restart preserves both older tables and writes the new columns");
  const double exact = energyDifference(a, b, 4, {"Eenergy", "Kenergy"});
  check(exact < kMaxRestartDifference,
        "E and particle energies at the restart cycle: " + sci(exact));
  const double magnetic = energyDifference(a, b, 4, {"Benergy"});
  check(magnetic < kMaxRestartBDifference,
        "B energy at the restart cycle, rebuilt from node B: " + sci(magnetic));
  // the probes: node B, as it is in the checkpoint
  for (const char* set : {"stationary", "moving"}) {
    const int values = (set[0] == 'm' ? kProbePlaceColumns : 0) +
                       kProbeFieldColumns + 4 * kProbeSpeciesColumns;
    const ProbeSamples pa = readProbe(whole, set, 0, values),
                       pb = readProbe(cut, set, 0, values);
    // the cycles 0 to 8, the last one included
    const bool cycles = holdsCycles(pa, 9) && holdsCycles(pb, 9);
    check(cycles, std::string("the restart continues the ") + set +
                      " probe, each cycle once");
    double probes = cycles ? 0 : HUGE_VAL;
    for (int v = 0; cycles && v < values; v++) {
      double largest = 0;
      for (const auto& sample : pa)
        largest = std::max(largest, std::fabs(sample.second[v]));
      probes = std::max(probes, std::fabs(pa[4].second[v] - pb[4].second[v]) /
                                    (largest > 0 ? largest : 1));
    }
    check(probes < kMaxProbeRestartDifference,
          std::string("the ") + set +
              " probe at the restart cycle: " + sci(probes));
  }
}

void testAnalysisSort(const Build& build) {
  // At cycle zero the same particles reach analysis in both runs. Disable
  // spectra so field packing cannot hide a missing sort dependency.
  const Keys keys = gemKeys(1, 1, 1) + kQuiet +
                    Keys{{"DataAnalysisCycle", "1"},
                         {"VelocityHistogram", "1"},
                         {"VelocityHistogramMacrocells", "1"},
                         {"VelocityHistGMMSpecies", "0 1 0 1"},
                         {"VelocitySpectra", "0"},
                         {"MacrocellNx", "4"},
                         {"MacrocellNy", "4"},
                         {"MacrocellNz", "1"}};
  const auto early = build.work / "sort_startup";
  const auto late = build.work / "sort_analysis";
  if (!runSolver(build, early, kGem2D, keys + Keys{{"SortingCycle", "1"}}, 1) ||
      !runSolver(build, late, kGem2D, keys + Keys{{"SortingCycle", "0"}}, 1))
    return;

  const auto file = "velocityHistogram/subDomain0_histograms.bin";
  std::ifstream a(early / file, std::ios::binary);
  std::ifstream b(late / file, std::ios::binary);
  using Bytes = std::istreambuf_iterator<char>;
  check(a && b && a.peek() != std::char_traits<char>::eof() &&
            std::equal(Bytes(a), Bytes{}, Bytes(b), Bytes{}),
        "macrocell histograms agree for reused and on-demand sorts");
}

void testDeposit(const Build& build) {
  std::cout << "deposit\n";
  const Keys cold = gemKeys(2, 2, 5) + kQuiet +
                    Keys{{"uth", "0 0 0 0"},
                         {"vth", "0 0 0 0"},
                         {"wth", "0 0 0 0"},
                         {"u0", "0.02 0.01 0.03 0.015"},
                         {"v0", "-0.01 0.02 0.01 -0.02"},
                         {"w0", "0.015 -0.01 -0.02 0.01"}};
  // the deposit of the particles sorted by cell, and of the unsorted ones
  std::vector<Table> tables;
  for (const char* sorting : {"1", "0"}) {
    const std::string label = sorting[0] == '1' ? "sorted" : "unsorted";
    const fs::path dir = build.work / ("deposit_" + label);
    if (!runSolver(build, dir, kGem2D, cold + Keys{{"SortingCycle", sorting}},
                   kRanks))
      continue;
    tables.push_back(readConserved(dir));
    const Table& table = tables.back();
    const std::vector<double>* const row = table.rowAt(0);
    if (!row) {
      check(false, label + ": no diagnostics at cycle 0");
      continue;
    }
    double worst = 0;
    for (int is = 0; is < 4; is++) {
      const std::string index = "[" + std::to_string(is) + "]";
      const double kinetic = (*row)[table.column("Ke" + index)];
      const double bulk = (*row)[table.column("BulkE" + index)];
      worst = std::max(worst, std::fabs(bulk / kinetic - 1));
    }
    check(worst < kMaxDepositDifference,
          label +
              ": bulk energy of the moments = kinetic energy: " + sci(worst));
  }
  if (tables.size() == 2) {
    const double paths = energyDifference(
        tables[0], tables[1], 4, {"Total_Energy", "Benergy", "Kenergy"});
    check(paths < kMaxDecompositionDifference,
          "the two deposits give the same run at cycle 4: " + sci(paths));
  }
}

/** Per cycle, the particles of every species summed over the rank files
 *  data/particleNum<rank>.csv. */
std::map<int, std::vector<long long>> particleCounts(const fs::path& dir) {
  std::map<int, std::vector<long long>> counts;
  for (const auto& entry : fs::directory_iterator(dir / "data")) {
    const std::string name = entry.path().filename().string();
    if (name.rfind("particleNum", 0) != 0)
      continue;
    std::ifstream in(entry.path());
    std::string line;
    std::getline(in, line); // the header
    while (std::getline(in, line)) {
      std::replace(line.begin(), line.end(), ',', ' ');
      std::istringstream row(line);
      int cycle;
      row >> cycle;
      std::vector<long long>& total = counts[cycle];
      size_t species = 0;
      for (long long value; row >> value; species++) {
        if (total.size() <= species)
          total.push_back(0);
        total[species] += value;
      }
    }
  }
  return counts;
}

// Short restarts exercise the triangular solve and reuse of the basis.
// The flexible run also exercises the local image between Jacobi sweeps.
void testKrylov(const Build& build) {
  const auto gmres = build.work / "restarted_gmres";
  const auto flexible = build.work / "restarted_fgmres";
  const Keys keys = gemKeys(2, 2, 3) + kQuiet +
                    Keys{{"GMRESRestartLength", "2"}, {"GMREStol", "1e-10"}};
  if (!runSolver(build, gmres, kGem2D,
                 keys + Keys{{"SolverType", "GMRES"}, {"HaloOverlap", "0"}},
                 kRanks) ||
      !runSolver(build, flexible, kGem2D,
                 keys + Keys{{"SolverType", "FGMRESBlockJacobi"},
                             {"BlockJacobiSweeps", "3"},
                             {"BlockJacobiOmega", "0.8"},
                             {"HaloOverlap", "1"}},
                 kRanks))
    return;
  const auto a = readConserved(gmres), b = readConserved(flexible);
  const double diff =
      energyDifference(a, b, 2, {"Eenergy", "Benergy", "Kenergy"});
  check(a.finite() && b.finite() && diff < 2e-6,
        "restarted GMRES and FGMRES agree at cycle 2: " + sci(diff));
}

void testDecomposition(const Build& build) {
  std::cout << "decomposition\n";
  const fs::path one = build.work / "decomposition_1";
  const fs::path four = build.work / "decomposition_4";
  // a small hot box: many particles cross the rank faces every cycle
  const Keys crossing = kQuiet + Keys{{"Lx", "4"},
                                      {"Ly", "2"},
                                      {"uth", "0.1 0.05 0.1 0.05"},
                                      {"vth", "0.1 0.05 0.1 0.05"},
                                      {"wth", "0.1 0.05 0.1 0.05"}};
  if (!runSolver(build, one, kGem2D, gemKeys(1, 1, 7) + crossing, 1) ||
      !runSolver(build, four, kGem2D, gemKeys(2, 2, 7) + crossing, kRanks))
    return;
  const double closed =
      energyDifference(readConserved(one), readConserved(four), 6,
                       {"Total_Energy", "Benergy", "Kenergy"});
  check(closed < kMaxDecompositionDifference,
        "closed box, 1 and 4 ranks agree at cycle 6: " + sci(closed));
  const auto counts = particleCounts(four);
  bool kept = counts.size() == 8; // the cycles 0 to 7, the last included
  for (const auto& [cycle, total] : counts)
    kept = kept && total == counts.begin()->second;
  check(kept, "closed box: every particle kept over the " +
                  std::to_string(counts.size()) + " cycles");

  // open faces: the injected plasma does not depend on the decomposition
  const Keys open = kQuiet + Keys{{"nxc", "24"},
                                  {"nyc", "24"},
                                  {"nzc", "24"},
                                  {"ZLEN", "1"},
                                  {"ncycles", "5"},
                                  {"npcelx", "2 2 0 0 0 0"},
                                  {"npcely", "2 2 0 0 0 0"},
                                  {"npcelz", "2 2 0 0 0 0"},
                                  {"AddExosphereInjection", "0"},
                                  {"VelocitySpectra", "0"}};
  const fs::path openOne = build.work / "open_1";
  const fs::path openFour = build.work / "open_4";
  if (!runSolver(build, openOne, kExosphere,
                 open + Keys{{"XLEN", "1"}, {"YLEN", "1"}}, 1) ||
      !runSolver(build, openFour, kExosphere,
                 open + Keys{{"XLEN", "2"}, {"YLEN", "2"}}, kRanks))
    return;
  const double injected =
      energyDifference(readConserved(openOne), readConserved(openFour), 4,
                       {"Total_Energy", "Benergy", "Kenergy"});
  check(injected < kMaxDecompositionDifference,
        "open faces, 1 and 4 ranks agree at cycle 4: " + sci(injected));
}

#ifdef TEST_SHDF5
enum class SheathRestartCase { Settled, MixedAges, NonFinite };

/** Merge the two pieces of an X-face patch without advancing a cycle.
 *  The old four-plane input deliberately has a stale cached potential. */
void testSheathCheckpointRemap(const Build& build, const Keys& keys,
                               const fs::path& checkpoint,
                               SheathRestartCase scenario) {
  const bool mixed = scenario == SheathRestartCase::MixedAges;
  const bool nonFinite = scenario == SheathRestartCase::NonFinite;
  const fs::path dir = build.work / (mixed       ? "sheath_mixed_ages"
                                     : nonFinite ? "sheath_nonfinite"
                                                 : "sheath_checkpoint_remap");
  fs::create_directories(dir);
  // Each scenario rewrites the legacy records in place.
  fs::copy(checkpoint / "data", dir / "data", fs::copy_options::recursive);
  fs::path source;
  for (const auto& entry : fs::recursive_directory_iterator(dir / "data"))
    if (entry.path().filename() == "restart1.hdf")
      source = entry.path().parent_path();
  if (source.empty())
    throw std::runtime_error("missing two-rank sheath checkpoint");
  for (int rank = 0; rank < 2; ++rank) {
    const auto path = source / ("restart" + std::to_string(rank) + ".hdf");
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    if (file < 0)
      throw std::runtime_error("cannot open " + path.string());
    // Four patches along y. The z patch [11,15) straddles the cut at 13.
    constexpr size_t n = 4 * 3;
    hsize_t size = 0;
    bool ok = H5LTget_dataset_info(file, "sheath_state", &size, nullptr,
                                   nullptr) >= 0 &&
              size == 3 * n;
    std::array<int, 21> layout{};
    ok = ok &&
         H5LTget_dataset_info(file, "sheath_layout", &size, nullptr, nullptr) >=
             0 &&
         size == layout.size() &&
         H5LTread_dataset_int(file, "sheath_layout", layout.data()) >= 0 &&
         layout.back() == 2;
    layout[0] = rank == 0 ? (mixed ? 0 : 20) : 21;
    size = layout.size() - 1;
    ok = ok && H5Ldelete(file, "sheath_layout", H5P_DEFAULT) >= 0 &&
         H5LTmake_dataset_int(file, "sheath_layout", 1, &size, layout.data()) >=
             0;
    std::vector<double> legacy(4 * n, 99.0);
    std::fill_n(legacy.begin() + n, n, rank + 1.0);     // ledger
    std::fill_n(legacy.begin() + 2 * n, n, rank + 3.0); // mean
    std::fill_n(legacy.begin() + 3 * n, n, 2.0 * rank); // level
    if (rank == 0 && mixed)
      std::fill(legacy.begin() + n, legacy.end(), 0.0);
    if (rank == 0 && nonFinite)
      legacy[3 * n] = std::numeric_limits<double>::quiet_NaN();
    size = legacy.size();
    ok = ok && H5Ldelete(file, "sheath_state", H5P_DEFAULT) >= 0 &&
         H5LTmake_dataset_double(file, "sheath_state", 1, &size,
                                 legacy.data()) >= 0;
    H5Fclose(file);
    if (!ok)
      throw std::runtime_error("unexpected sheath state in " + path.string());
  }
  if (!runSolver(build, dir, kExosphere, keys + Keys{{"ZLEN", "4"}}, 4, true,
                 nonFinite ? "Non-finite sheath_state" : nullptr) ||
      nonFinite)
    return;
  for (const auto& entry : fs::recursive_directory_iterator(dir / "data")) {
    if (entry.path().filename() != "restart1.hdf" ||
        entry.path().parent_path() == source)
      continue;
    const hid_t file =
        H5Fopen(entry.path().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file < 0)
      throw std::runtime_error("cannot open " + entry.path().string());
    constexpr int n = 4 * 2;
    std::array<double, 3 * n> state{};
    hsize_t size = 0;
    bool ok = H5LTget_dataset_info(file, "sheath_state", &size, nullptr,
                                   nullptr) >= 0 &&
              size == state.size() &&
              H5LTread_dataset_double(file, "sheath_state", state.data()) >= 0;
    std::array<int, 21> layout{};
    ok = ok && H5LTread_dataset_int(file, "sheath_layout", layout.data()) >= 0;
    H5Fclose(file);
    if (mixed) {
      check(
          ok && layout[0] == 0 &&
              std::all_of(state.begin(), state.end(),
                          [](double v) { return v == 0; }) &&
              !lineWith(dir / "restart.log", "incompatible averaging ages")
                   .empty(),
          "a rank combining fresh and settled patches restarts its controller");
      return;
    }
    ok = ok && layout[0] == 21;
    // Rank 1 now spans [7,14). Its second z patch has two level-zero
    // cells and one level-two cell. It receives all of source 0's ledger
    // and mean for that patch and half of source 1's.
    for (int y = 0; y < 4; ++y) {
      const int patch = y + 4;
      ok = ok && state[patch] == 2.0 && state[n + patch] == 5.0 &&
           state[2 * n + patch] == 2.0 / 3.0;
    }
    check(ok, "legacy sheath remap conserves charge and averages the "
              "controller level");
    return;
  }
  check(false, "missing remapped sheath checkpoint");
}

void testSheathCheckpoints(const Build& build, const Keys& setup) {
  const fs::path checkpoint = build.work / "sheath_checkpoint";
  const Keys keys = setup + Keys{{"OpenFaceSheath", "1 0 0 0 0 0"},
                                 {"RestartWriteMethod", "shdf5"},
                                 {"nzc", "26"},
                                 {"RestartOutputCycle", "100"},
                                 {"CallFinalize", "1"},
                                 {"ncycles", "0"}};
  if (!runSolver(build, checkpoint, kExosphere, keys, 2))
    return;
  for (auto scenario :
       {SheathRestartCase::Settled, SheathRestartCase::MixedAges,
        SheathRestartCase::NonFinite})
    testSheathCheckpointRemap(build, keys, checkpoint, scenario);

  // The checkpoint has already served the valid remap cases. Break an
  // interior particle count that a row-end-only reader would overlook.
  const auto path = checkpoint / "data/restart_A/restart0.hdf";
  const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
  const char* counts = "/particles/species_0/cell_counts/cycle_0";
  const hid_t dataset = H5Dopen2(file, counts, H5P_DEFAULT);
  const hid_t space = H5Dget_space(dataset);
  const hsize_t first = 0, one = 1;
  const hid_t memory = H5Screate_simple(1, &one, nullptr);
  const int invalid = -1;
  const bool changed = H5Sget_simple_extent_ndims(space) == 1 &&
                       H5Sselect_hyperslab(space, H5S_SELECT_SET, &first,
                                           nullptr, &one, nullptr) >= 0 &&
                       H5Dwrite(dataset, H5T_NATIVE_INT, memory, space,
                                H5P_DEFAULT, &invalid) >= 0;
  H5Sclose(memory);
  H5Sclose(space);
  H5Dclose(dataset);
  H5Fclose(file);
  check(changed, "corrupt a checkpoint particle count");
  if (changed)
    runSolver(build, checkpoint, kExosphere, keys, 2, true,
              "Invalid particle offset or count");
}
#endif

/** The sheath of the open-inflow faces on ranks that cut its faces, past the
 *  cycles in which its steps settle: the log reports the steps of every face
 *  that has one; a restart restores the state from the checkpoint, also
 *  onto more ranks (remapped), and warns where the checkpoint has no sheath
 *  of a face.  With a cold first species the potential scale comes from the
 *  warm second one. */
void testOpenFaceSheath(const Build& build) {
  std::cout << "open-face sheath\n";
  const fs::path dir = build.work / "open_face_sheath";
  const std::string store = storeBackend(build);
  const Keys keys = kQuiet +
                    Keys{{"nxc", "24"},
                         {"nyc", "24"},
                         {"nzc", "24"},
                         {"XLEN", "1"},
                         {"YLEN", "1"},
                         {"ZLEN", "2"},
                         {"ncycles", "24"},
                         {"npcelx", "2 2 0 0 0 0"},
                         {"npcely", "2 2 0 0 0 0"},
                         {"npcelz", "2 2 0 0 0 0"},
                         {"AddExosphereInjection", "0"},
                         {"VelocitySpectra", "0"},
                         {"OpenFaceSheath", "1 0 1 1 0 0"}} +
                    (store.empty() ? Keys{}
                                   : Keys{{"RestartOutputCycle", "100"},
                                          {"RestartWriteMethod", store},
                                          {"CallFinalize", "1"}});
  if (!runSolver(build, dir, kExosphere, keys, 2))
    return;
  const std::string report =
      lineWith(dir / "run.log", "Sheath of the open-inflow faces at cycle 0");
  bool faces = !report.empty();
  for (const char* face : {"Xleft", "Yleft", "Yright"})
    faces = faces && report.find(face) != std::string::npos;
  for (const char* face : {"Xright", "Zleft", "Zright"})
    faces = faces && report.find(face) == std::string::npos;
  check(faces, "the steps of the three faces with a sheath are reported");
  check(lineWith(dir / "run.log", "potential scale from species 0") != "",
        "the first species sets the potential scale");
  if (!store.empty()) {
    const std::string warning = "does not hold the sheath";
    const Keys more = keys + Keys{{"ncycles", "2"}};
    if (!runSolver(build, dir, kExosphere, more, 2, true))
      return;
    check(lineWith(dir / "restart.log", warning).empty(),
          "the restart restores the sheath of every rank");
    const Keys remapped = more + Keys{{"YLEN", "2"}};
    if (!runSolver(build, dir, kExosphere, remapped, kRanks, true))
      return;
    check(lineWith(dir / "restart.log", warning).empty(),
          "a restart onto more ranks restores the sheath of every rank");
    if (build.smoke)
      return;
    if (!runSolver(build, dir, kExosphere,
                   remapped + Keys{{"OpenFaceSheath", "1 0 1 1 1 1"}}, kRanks,
                   true))
      return;
    check(lineWith(dir / "restart.log", warning).find("of 4 ranks") !=
              std::string::npos,
          "a restart warns where the checkpoint has no sheath of a face");
  }
#ifdef TEST_SHDF5
  testSheathCheckpoints(build, keys);
#endif
  const fs::path cold = build.work / "open_face_sheath_cold";
  if (runSolver(build, cold, kExosphere,
                keys + Keys{{"ncycles", "1"},
                            {"uth", "0 0.0063 0.045 0.0005 0.045 0.0005"},
                            {"vth", "0 0.0063 0.045 0.0005 0.045 0.0005"},
                            {"wth", "0 0.0063 0.045 0.0005 0.045 0.0005"}},
                2))
    check(lineWith(cold / "run.log", "potential scale from species 1") != "",
          "a warm second species sets the potential scale");
}

#ifdef TEST_SHDF5
/** A dataset of a rank file of a checkpoint, as doubles; empty if absent. */
std::vector<double> checkpointValues(const fs::path& path, const char* name) {
  std::vector<double> values;
  const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  int rank = 0;
  hsize_t size = 0;
  if (file >= 0 && H5LTfind_dataset(file, name) > 0 &&
      H5LTget_dataset_ndims(file, name, &rank) >= 0 && rank == 1 &&
      H5LTget_dataset_info(file, name, &size, nullptr, nullptr) >= 0) {
    values.resize(size);
    if (H5LTread_dataset_double(file, name, values.data()) < 0)
      values.clear();
  }
  if (file >= 0)
    H5Fclose(file);
  return values;
}
#endif

std::vector<std::string> checkpointBackends(const Build& build) {
  std::vector<std::string> stores;
  if (build.adios2)
    stores.push_back("adios2");
  if (build.hdf5)
    stores.push_back("shdf5");
  return stores;
}

/** A neutral cold beam that crosses x+ and makes return copies at x-. Both
 *  species carry a measurable current separately. Nothing crosses y+. The
 *  neutral bands of the deck are off. */
Keys outflowBeam() {
  return kQuiet + Keys{{"ncycles", "1"},
                       {"dt", "0.2"},
                       {"XLEN", "1"},
                       {"YLEN", "1"},
                       {"ZLEN", "1"},
                       {"Lx", "1.6"},
                       {"Ly", "1.6"},
                       {"Lz", "1.6"},
                       {"nxc", "16"},
                       {"nyc", "16"},
                       {"nzc", "16"},
                       {"PERIODICX", "1"},
                       {"PERIODICX_P", "0"},
                       {"PERIODICZ", "1"},
                       {"bcPfaceXleft", "3"},
                       {"OpenFaceNeutralBand", "0 0 0 0 0 0"},
                       {"B0z", "0"},
                       {"B1z", "0"},
                       {"x_center_planet", "-100"},
                       {"x_center_dipole", "-100"},
                       {"qom", "-1 1"},
                       {"rhoINIT", "0.0001 0.0001"},
                       {"u0", "0.6 0.6"},
                       {"uth", "0 0"},
                       {"vth", "0 0"},
                       {"wth", "0 0"},
                       {"SortingCycle", "0"}};
}

void testOutflowZeroCurrent(const Build& build) {
  const Keys beam = outflowBeam();
  for (bool axial : {false, true}) {
    const fs::path dir = build.work / (axial ? "control_x" : "control_y");
    const Keys flags{
        {"OpenFaceZeroCurrent", axial ? "0 1 0 0 0 0" : "0 0 0 1 0 0"}};
    if (!runSolver(build, dir, "magnetosphere/testMagnetosphere3Dsmall.inp",
                   beam + flags, 1))
      continue;
    std::ifstream log(dir / "run.log");
    bool matched = false;
    for (std::string line; std::getline(log, line);) {
      const std::string ledger = "net charge gained per species: ";
      const std::string copies = "copy charge per cycle: ";
      const auto q = line.find(ledger), c = line.find(copies);
      if (q == std::string::npos || c == std::string::npos)
        continue;
      std::istringstream charges(line.substr(q + ledger.size()));
      std::istringstream copied(line.substr(c + copies.size()));
      double qe, qi, ce, ci;
      matched = (charges >> qe >> qi) && (copied >> ce >> ci) && ce == 0 &&
                ci == 0 &&
                (axial ? (qe > 0 && qi == -qe) : (qe == 0 && qi == 0));
      break;
    }
    check(matched, axial ? "only x+ losses count, x- copies stay uncounted"
                         : "y+ controller ignores both x faces");
  }
  if (build.smoke)
    return;

  // Only the inflowing copies at the left outflow carry the correction.
  // Unequal source charges drive the electron factor below one on the first
  // push.  Cycle zero writes slot A before the push, Finalize the updated
  // state to B, and a zero-cycle restart from B writes it again to A.
  const std::string deck = "magnetosphere/testMagnetosphere3Dsmall.inp";
  const std::string warning = "does not hold the zero-current";
  for (const std::string& store : checkpointBackends(build)) {
    const auto dir = build.work / ("outflow_feedback_restart_" + store);
    const Keys control = beam + Keys{{"OpenFaceZeroCurrent", "1 0 0 0 0 0"},
                                     {"OpenFaceZeroCurrentCycles", "2"},
                                     {"rhoINIT", "0.0002 0.0001"},
                                     {"RestartWriteMethod", store},
                                     {"RestartOutputCycle", "20"},
                                     {"CallFinalize", "1"}};
    if (!runSolver(build, dir, deck, control, 1))
      continue;
    const std::string line = lineWith(dir / "run.log", "copy factors:");
    const auto pos = line.find("copy factors:");
    double electron = 0, ion = 0;
    if (pos != std::string::npos) {
      std::istringstream factors(
          line.substr(pos + std::string("copy factors:").size()));
      factors >> electron >> ion;
    }
    check(electron >= 0.5 && electron < 1 && ion == 1,
          "an excess of negative copy charge reduces only the electron "
          "weight");
    if (!runSolver(build, dir, deck, control + Keys{{"ncycles", "0"}}, 1, true))
      continue;
    check(lineWith(dir / "restart.log", warning).empty(),
          store + ": a restart restores the zero-current outflow control");
#ifdef TEST_SHDF5
    if (store == "shdf5") {
      std::array<std::vector<double>, 2> records;
      for (int slot = 0; slot < 2; ++slot)
        records[slot] =
            checkpointValues(dir / (slot ? "data/restart_A/restart0.hdf"
                                         : "data/restart_B/restart0.hdf"),
                             "outflow_current");
      check(records[0].size() == 6 && records[0] == records[1] &&
                records[0][0] == 1 && records[0][3] > 0,
            "a zero-cycle restart writes the same outflow_current record");
    }
#endif
    if (runSolver(build, dir, deck,
                  control + Keys{{"ncycles", "0"},
                                 {"OpenFaceZeroCurrent", "1 1 0 0 0 0"}},
                  1, true))
      check(lineWith(dir / "restart.log", warning).find("of 1 rank") !=
                std::string::npos,
            store + ": a restart with other bands starts their control "
                    "from 0");
  }
  runSolver(build, build.work / "invalid_outflow_selection", deck,
            beam + Keys{{"bcPfaceXleft", "2"},
                        {"OpenFaceZeroCurrent", "1 0 0 0 0 0"}},
            1, false, "must be an open particle outflow");
  runSolver(build, build.work / "invalid_open_face_report", deck,
            beam + Keys{{"OpenFaceReportCycle", "3.5"}}, 1, false,
            "OpenFaceReportCycle needs one integer");
  // Two ranks of 3 cells along x: the band of Xleft reaches the second rank
  runSolver(build, build.work / "thin_outflow_rank", deck,
            beam + Keys{{"OpenFaceZeroCurrent", "1 0 0 0 0 0"},
                        {"nxc", "6"},
                        {"XLEN", "2"}},
            2, false, "they need more than the 3 cells of its band");
  // The X rank spans 4 cells (0.4). A Y sheath crossing can reach the
  // selected band from the next X rank in a flight of 0.2.
  runSolver(build, build.work / "outflow_transverse_sheath", deck,
            beam + Keys{{"OpenFaceZeroCurrent", "1 0 0 0 0 0"},
                        {"OpenFaceSheath", "0 0 1 0 0 0"},
                        {"PERIODICY_P", "0"},
                        {"bcPfaceYleft", "2"},
                        {"XLEN", "2"},
                        {"nxc", "8"},
                        {"Lx", "0.8"}},
            2, false, "cells of the layer and more than c dt");
}

/** The numbers after `marker` in the log lines that hold it, line by line. */
std::vector<std::vector<double>> reported(const fs::path& log,
                                          const std::string& marker) {
  std::vector<std::vector<double>> lines;
  std::ifstream in(log);
  for (std::string line; std::getline(in, line);) {
    const auto at = line.find(marker);
    if (at == std::string::npos)
      continue;
    std::istringstream values(line.substr(at + marker.size()));
    lines.emplace_back();
    for (double v; values >> v;)
      lines.back().push_back(v);
  }
  return lines;
}

// The beam enters through the band of x- with more electron than ion charge.
// The control must empty the band of net charge by the number of the electron
// copies alone, whatever current the beam carries.
void testOutflowNeutralBand(const Build& build) {
  const std::string deck = "magnetosphere/testMagnetosphere3Dsmall.inp";
  const std::string marker = "least, largest): Xleft ";
  const Keys beam = outflowBeam() + Keys{{"rhoINIT", "0.00013 0.0001"},
                                         {"OpenFaceReportCycle", "1"},
                                         {"nyc", "40"},
                                         {"Ly", "4"},
                                         {"ncycles", "80"}};
  const Keys control = beam + Keys{{"OpenFaceNeutralBand", "1 0 0 0 0 0"},
                                   {"OpenFaceNeutralBandCycles", "5"}};
  const fs::path dir = build.work / "neutral_band";
  if (runSolver(build, dir, deck, control, 1)) {
    const auto lines = reported(dir / "run.log", marker);
    bool ok = lines.size() == 80;
    double late = 0; // the mean over the last half, below the sampling noise
    for (size_t i = 0; i < lines.size(); ++i) {
      ok = ok && lines[i].size() == 4 && lines[i][2] >= 0.0 &&
           lines[i][3] <= 2.0;
      if (ok && i >= 40)
        late += lines[i][0] / 40;
    }
    check(ok && lines.front()[0] < 0 && lines[0][1] < 1 &&
              std::abs(late) < 0.05 * std::abs(lines.front()[0]) &&
              std::abs(lines.back()[0]) < 0.2 * std::abs(lines.front()[0]),
          "the control empties the band of net charge within 80 cycles");
    // After the first push, at g = 1, the copies have refilled the band: the
    // two charge densities over its 3 x 40 x 16 cells of 0.1. The lattice of
    // 3 particles per cell moved by 1.2 cells, so the half weight of the node
    // at the inner edge sees 3.4 of them instead of 3: 9.4 / 9.
    const double expected =
        (0.0001 - 0.00013) / (4 * M_PI) * (0.3 * 4 * 1.6) * 9.4 / 9;
    check(ok && std::abs(lines.front()[0] / expected - 1) < 1e-4,
          "the charge of the band follows from the densities of the beam");
    check(lineWith(dir / "run.log", "Neutral particle outflow bands : Xleft")
                  .find("5 cycles") != std::string::npos,
          "the startup report names the face and the relaxation time");
  }
  if (build.smoke)
    return;

  // Cycle zero writes slot A, Finalize the final state to B. A zero-cycle
  // restart from B writes the same state to A; onto two ranks that cut a
  // patch along y, the sums over the patches stay the same.
  const std::string warning = "does not hold the neutral bands";
  for (const std::string& store : checkpointBackends(build)) {
    const auto saved = build.work / ("neutral_band_restart_" + store);
    const Keys stored = control + Keys{{"ncycles", "6"},
                                       {"bcPfaceYright", "2"},
                                       {"rhoINJECT", "0.00013 0.0001"},
                                       {"RestartWriteMethod", store},
                                       {"RestartOutputCycle", "20"},
                                       {"CallFinalize", "1"}};
    if (!runSolver(build, saved, deck, stored, 1) ||
        !runSolver(build, saved, deck, stored + Keys{{"ncycles", "0"}}, 1,
                   true))
      continue;
    check(lineWith(saved / "restart.log", warning).empty(),
          store + ": a restart restores the neutral bands");
#ifdef TEST_SHDF5
    std::array<std::vector<double>, 2> states;
    if (store == "shdf5") {
      for (int slot = 0; slot < 2; ++slot)
        states[slot] =
            checkpointValues(saved / (slot ? "data/restart_A/restart0.hdf"
                                           : "data/restart_B/restart0.hdf"),
                             "neutral_band_state");
      // The three inflow cells at y+ leave 16 + 21 cells along y.
      check(states[0].size() == 4 && states[0] == states[1] &&
                states[0][2] > 0 && states[0][3] > states[0][2],
            "a zero-cycle restart writes the same state of the patches");
    }
#endif
    if (!runSolver(build, saved, deck,
                   stored + Keys{{"ncycles", "0"}, {"YLEN", "2"}}, 2, true))
      continue;
    check(lineWith(saved / "restart.log", warning).empty(),
          store + ": a restart onto two ranks restores the neutral bands");
#ifdef TEST_SHDF5
    if (store == "shdf5" && states[0].size() == 4) {
      double sums[2] = {};
      for (int rank = 0; rank < 2; ++rank) {
        const auto state =
            checkpointValues(saved / "data/restart_B" /
                                 ("restart" + std::to_string(rank) + ".hdf"),
                             "neutral_band_state");
        // The cut at y = 20 splits [16, 37) into 4 and 17 cells.
        const size_t n = rank == 0 ? 2 : 1;
        const double share = (rank == 0 ? 4.0 : 17.0) / 21.0;
        check(state.size() == 2 * n &&
                  std::abs(state[n - 1] - share * states[0][1]) <=
                      1e-12 * std::abs(states[0][1]) &&
                  std::abs(state.back() - share * states[0][3]) <=
                      1e-12 * states[0][3],
              "each rank receives its share of the active band cells");
        for (size_t i = 0; i < state.size(); ++i)
          sums[2 * i / state.size()] += state[i];
      }
      const auto& one = states[0];
      check(std::abs(sums[0] - (one[0] + one[1])) <=
                    1e-12 * std::abs(one[0] + one[1]) &&
                std::abs(sums[1] - (one[2] + one[3])) <=
                    1e-12 * (one[2] + one[3]),
            "the remap conserves the sums over the patches");
    }
#endif
    // Removing the upper inflow grows the last patch from 21 to 24
    // cells without changing the number of patches or their first cells.
    const Keys changed =
        stored + Keys{{"ncycles", "0"}, {"YLEN", "2"}, {"bcPfaceYright", "3"}};
    if (runSolver(build, saved, deck, changed, 2, true))
      check(lineWith(saved / "restart.log", warning).find("of 2 ranks") !=
                std::string::npos,
            store + ": changing the active band cells resets the controller");
    if (runSolver(build, saved, deck,
                  changed + Keys{{"OpenFaceNeutralBand", "1 1 0 0 0 0"}}, 2,
                  true))
      check(lineWith(saved / "restart.log", warning).find("of 2 ranks") !=
                std::string::npos,
            store + ": a restart with another band starts the control from 0");
  }

  const auto refused = [&](const char* name, const Keys& keys, int ranks,
                           const char* message) {
    runSolver(build, build.work / name, deck, beam + keys, ranks, false,
              message);
  };
  refused("neutral_band_and_zero_current",
          {{"OpenFaceNeutralBand", "1 0 0 0 0 0"},
           {"OpenFaceZeroCurrent", "0 1 0 0 0 0"}},
          1, "select faces with one of them");
  refused("neutral_band_on_inflow",
          {{"bcPfaceXleft", "2"}, {"OpenFaceNeutralBand", "1 0 0 0 0 0"}}, 1,
          "OpenFaceNeutralBand: Xleft must be an open particle outflow");
  refused("neutral_band_cycles", {{"OpenFaceNeutralBandCycles", "0.5"}}, 1,
          "OpenFaceNeutralBandCycles must be at least 1");
  refused("neutral_band_thin_rank",
          {{"OpenFaceNeutralBand", "1 0 0 0 0 0"}, {"nxc", "6"}, {"XLEN", "2"}},
          2, "they need more than the 3 cells of its band");
}

void testMagnetosphere(const Build& build) {
  std::cout << "magnetosphere\n";
  const fs::path dir = build.work / "magnetosphere";
  // the other backend than the reconnection run where the build has it
  const std::string store = build.hdf5 ? "shdf5" : storeBackend(build);
  const Keys keys = Keys{{"nxc", "24"},
                         {"nyc", "24"},
                         {"nzc", "24"},
                         {"XLEN", "1"},
                         {"YLEN", "2"},
                         {"ZLEN", "2"},
                         {"ncycles", "6"},
                         {"npcelx", "2 2 0 0 0 0"},
                         {"npcely", "2 2 0 0 0 0"},
                         {"npcelz", "2 2 0 0 0 0"},
                         {"TrackParticleID", "1 1 1 1 1 1"},
                         {"rhoINIT", "1.03 1 0 0 0 0"},
                         {"PoissonCorrection", "yes"},
                         {"PoissonCorrectionCycle", "2"},
                         {"PoissonCorrectionPlanetCells", "1"},
                         {"PoissonCorrectionExcludeOpenLayers", "1"},
                         {"FieldWriteMethod", build.hdf5 ? "shdf5" : "pvtk"},
                         {"FieldOutputCycle", "2"},
                         {"DiagnosticsOutputCycle", "2"},
                         {"PlanetDiagnosticsCycle", "2"},
                         {"divBCorrectionCycle", "2"},
                         {"DataAnalysisCycle", "2"},
                         {"MacrocellNx", "4"},
                         {"MacrocellNy", "4"},
                         {"MacrocellNz", "4"},
                         {"ParticlesOutputCycle", store.empty() ? "0" : "2"},
                         {"RestartOutputCycle", store.empty() ? "0" : "3"}} +
                    (store.empty() ? Keys{{"CallFinalize", "0"}}
                                   : Keys{{"ParticlesWriteMethod", store},
                                          {"RestartWriteMethod", store}});
  if (!runSolver(build, dir, kExosphere, keys, kRanks))
    return;
#ifdef TEST_SHDF5
  const hid_t fields =
      H5Fopen((dir / "data/proc0.hdf").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  for (const char* path :
       {"/fields/Bx/cycle_2", "/moments/species_0/rho/cycle_2"}) {
    int rank = 0;
    std::array<hsize_t, 3> shape{};
    check(fields >= 0 && H5LTget_dataset_ndims(fields, path, &rank) >= 0 &&
              rank == 3 &&
              H5LTget_dataset_info(fields, path, shape.data(), nullptr,
                                   nullptr) >= 0 &&
              shape == std::array<hsize_t, 3>{25, 13, 13},
          std::string(path) +
              " contains the 24 x 12 x 12 local cells' physical nodes");
  }
  if (fields >= 0)
    H5Fclose(fields);
#endif
  const Table table = readConserved(dir);
  check(table.finite() && table.lastCycle() == 6,
        "diagnostics finite up to the last cycle, 6, last " +
            std::to_string(table.lastCycle()));
  const Table planet = readTable(dir / "data" / "PlanetBC.txt");
  double hits = 0;
  for (const auto& row : planet.rows)
    for (size_t c = 0; c < planet.names.size(); c++)
      if (planet.names[c].rfind("Nhit", 0) == 0)
        hits += row[c];
  check(hits > 0, "particles reach the planet: " + sci(hits));
  // Species alternate electrons and ions in this six-species deck. Charge
  // columns report one interval, while Qres_sum carries to the next row.
  auto checkBalances = [](const Table& table, double previous) {
    for (const auto& row : table.rows) {
      double expected = previous, scale = std::abs(previous);
      for (int s = 0; s < 6; ++s) {
        const double absorbed =
            row[table.column("Qabs[" + std::to_string(s) + "]")];
        expected += s % 2 ? absorbed : -absorbed;
        scale += absorbed;
      }
      previous = row[table.column("Qres_sum")];
      check(std::abs(previous - expected) <= 2e-6 * scale + 1e-14,
            "carried charge plus interval absorption at cycle " +
                std::to_string(int(row[table.column("Cycle")])));
    }
  };
  checkBalances(planet, 0.0);
  if (store.empty())
    return;
  const auto* partial = planet.rowAt(3);
  const auto* following = planet.rowAt(4);
  check(partial && following && (*partial)[planet.column("NCycles")] == 1 &&
            (*following)[planet.column("NCycles")] == 1,
        "an off-cadence checkpoint closes the interval before the next row");
  if (build.smoke)
    return;

  // Continue a legacy diagnostics file at the checkpoint boundary.
  const fs::path balance = dir / "data" / "PlanetBC.txt";
  std::ofstream(balance) << "Cycle NCycles Ecut_mean\n";
  if (!runSolver(build, dir, kExosphere, keys + Keys{{"ncycles", "3"}}, kRanks,
                 true))
    return;
  check(fs::exists(balance.parent_path() / "PlanetBC_before_cycle6.txt"),
        "restart preserves the previous diagnostics format");
  const Table resumed = readTable(balance);
  const auto* before = planet.rowAt(6);
  const auto* after = resumed.rowAt(8);
  check(before && after, "planet charge reported on both sides of the restart");
  if (before && after)
    checkBalances(resumed, (*before)[planet.column("Qres_sum")]);
  const Table next = readConserved(dir);
  check(next.finite() && next.lastCycle() == 9,
        "the restart in place continues to its last cycle, 9, last " +
            std::to_string(next.lastCycle()));
  // Simulate diagnostic output produced after the checkpoint being resumed.
  std::ofstream(balance, std::ios::app) << "8 1\n999999 1\n";
  if (runSolver(build, dir, kExosphere, keys + Keys{{"ncycles", "1"}}, kRanks,
                true)) {
    std::ifstream in(balance);
    bool partialRow = false;
    for (std::string line; std::getline(in, line);)
      partialRow |= line == "8 1" || line == "999999 1";
    const Table rolledBack = readTable(balance);
    check(
        rolledBack.rowAt(8) && !partialRow && rolledBack.lastCycle() == 10,
        "restart retains completed diagnostic intervals and drops later rows");
  }
}

void testParallelHdf5(const Build& build) {
  if (!build.phdf5)
    return;
  const fs::path dir = build.work / "writer_phdf5";
  const Keys keys =
      gemKeys(2, 2, 3) + kQuiet +
      Keys{{"nxc", "31"},
           {"nyc", "15"},
           {"nzc", "4"},
           {"FieldWriteMethod", "phdf5"},
           {"FieldOutputCycle", "2"},
           {"FieldOutputTag", "B+E"},
           {"MomentsOutputTag", "J_tot+rho+PXY+P_tot+Qxyz+Qxyz_tot"}};
  if (!runSolver(build, dir, kGem2D, keys, kRanks))
    return;
#ifdef TEST_SHDF5
  const auto text = deckText(build.decks / kGem2D, keys);
  const auto name = deckValue(text, "SimulationName");
  // The shortened upper ranks have different local sizes. A hole in the
  // collective file could pass a totals test (zero equals a sum of zeros).
  const auto initial = dir / "data" / (name + "_00000.h5");
  const auto file = H5Fopen(initial.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  check(file >= 0, "parallel HDF5 initial file");
  if (file >= 0) {
    std::array<hsize_t, 3> shape{};
    const auto bz = readHdf5Field(file, "/Fields/Bz", &shape);
    const auto guide = std::stod(deckValue(text, "B0z"));
    check(shape == std::array<hsize_t, 3>{32, 16, 5} && !bz.empty() &&
              std::all_of(
                  bz.begin(), bz.end(),
                  [guide](double b) { return std::abs(b - guide) < 1e-14; }),
          "parallel HDF5 covers every node on an uneven grid");
    const auto jz = readHdf5Field(file, "/Fields/Jz_tot");
    check(jz.size() == bz.size() &&
              std::all_of(jz.begin(), jz.end(),
                          [](double j) { return std::isfinite(j); }) &&
              std::any_of(jz.begin(), jz.end(),
                          [](double j) { return j != 0; }) &&
              H5Lexists(file, "/Fields/Jz_0", H5P_DEFAULT) == 0,
          "parallel HDF5 total current without individual currents");
    H5Fclose(file);
  }
  check(hdf5TensorTotals(dir / "data" / (name + "_00003.h5"), true),
        "parallel HDF5 tensor totals at the off-interval final cycle");
#endif
}

/**
 * Runs the deck with a stationary probe and two moving ones, with points
 * and on an orbit, interpolated or averaged, and compares all their values
 * with the field output at every cycle, those of the moving ones where their
 * records have them. These are consecutive: the solver can swap E between
 * two arrays at each step, so a wrong one would be the right one at every
 * second cycle. Some cycles correct div(E), and the probes and the output
 * then have the corrected E. At kMeetCycle the probe with points is where
 * the stationary one is: interpolated, the two have the same values.
 */
void runWithProbe(const Build& build, const std::string& name,
                  const std::string& deck, const Keys& setup, bool average,
                  const char* vtkWriter = nullptr) {
  const fs::path dir = build.work / name;
  const std::string text = deckText(build.decks / deck, setup);
  const std::array<int, 3> halfWidth = {average ? 2 : 0, average ? 1 : 0, 0};
  std::string widths;
  for (const int width : halfWidth)
    widths += std::to_string(width) + " ";
  const Keys output = {{"FieldOutputCycle", "1"},
                       {"FieldWriteMethod", vtkWriter ? vtkWriter : "pvtk"},
                       {"FieldOutputTag", "B+E"},
                       {"MomentsOutputTag",
                        vtkWriter ? "rho+J+P+P_tot+Qxyz+Qxyz_tot" : "rho+J+P"},
                       {"PoissonCorrection", "yes"},
                       {"PoissonCorrectionCycle", "2"}};
  writeTrajectory(dir, text);
  if (!runSolver(build, dir, deck, setup + output + probeKeys(text, widths),
                 kRanks))
    return;
  if (vtkWriter) {
    const auto prefix = deckValue(text, "SimulationName") + "_";
    const auto last = std::stoi(deckValue(text, "ncycles"));
    const bool ok = tensorTotals(
        [&](const std::string& tag, int species) {
          const std::string id = species < 0 ? "_tot" : std::to_string(species);
          const auto file =
              prefix + tag + id + "_" + std::to_string(last) + ".vtk";
          const auto field = readVtk(dir / "data" / file);
          std::vector<double> data;
          for (int k = 0; k < field.nodes[2]; ++k)
            for (int j = 0; j < field.nodes[1]; ++j)
              for (int i = 0; i < field.nodes[0]; ++i)
                data.push_back(field.at(i, j, k, 0));
          return data;
        },
        3e-7);
    check(ok, std::string(vtkWriter) + " last-cycle tensor totals");
  }
  check(readConserved(dir).finite(), name + ": diagnostics finite");
  const int ns = std::stoi(deckValue(text, "ns"));
  const int cycles = std::stoi(deckValue(text, "ncycles"));
  const int values = kProbeFieldColumns + ns * kProbeSpeciesColumns;
  const std::array<double, 3> box = boxOf(text);
  // the stationary probe, the moving one with points, the one on the orbit
  const struct {
    const char* name;
    const char* set;
    int id;
  } probes[] = {{"stationary", "stationary", 0},
                {"moving", "moving", 0},
                {"orbiting", "moving", 1}};
  std::vector<double> met[2]; // the values of the first two at kMeetCycle
  bool onTrajectory = true;
  for (int p = 0; p < 3; p++) {
    const int place = p > 0 ? kProbePlaceColumns : 0;
    const ProbeSamples samples =
        readProbe(dir, probes[p].set, probes[p].id, place + values);
    // the cycles 0 to ncycles, the last one included
    double worst = holdsCycles(samples, cycles + 1) ? 0 : HUGE_VAL;
    std::string where = "no samples of the cycles";
    for (int cycle = 0; worst < HUGE_VAL && cycle <= cycles; cycle++) {
      const std::vector<double>& row = samples[cycle].second;
      // the stationary probe is at its place; a moving one is where its
      // record has it, which is on its trajectory: its points, or its
      // orbit, then with the velocity of the orbit
      std::array<double, 3> x;
      const OrbitState orbit = orbitState(text, cycle);
      const double speed = std::hypot(orbit.velocity[0], orbit.velocity[1]);
      for (int a = 0; a < 3; a++) {
        x[a] = p == 0 ? kProbePlace[a] * box[a] : row[a];
        if (p == 1)
          onTrajectory = onTrajectory &&
                         std::fabs(x[a] - movingPlace(cycle, a) * box[a]) <=
                             kMaxPlaceDifference * box[a];
        if (p == 2)
          onTrajectory = onTrajectory &&
                         std::fabs(x[a] - orbit.position[a]) <=
                             kMaxPlaceDifference * box[a] &&
                         std::fabs(row[3 + a] - orbit.velocity[a]) <=
                             kMaxPlaceDifference * speed;
      }
      const std::vector<double> sampled(row.begin() + place, row.end());
      if (p < 2 && cycle == kMeetCycle)
        met[p] = sampled;
      std::string column;
      const double difference =
          probeDifference(dir, text, halfWidth, cycle, x, sampled, column);
      if (!(difference < worst)) { // also a NaN
        worst = difference;
        where = column + " at cycle " + std::to_string(cycle);
      }
    }
    check(worst < kMaxProbeDifference,
          name + ": the " + probes[p].name + " probe, half-widths " + widths +
              "has the values of the field output: " + sci(worst) + " (" +
              where + ")");
  }
  check(onTrajectory,
        name + ": the moving probes are on their trajectories at every "
               "cycle, the orbiting one with the velocity of its orbit");
  // interpolated: the same sum of the same nodes, to the last bit (the
  // owners of the two add the sums of an average in another order)
  if (!average)
    check(!met[0].empty() && met[0] == met[1],
          name + ": the moving probe has the values of the stationary one "
                 "where they meet");
}

void testCases2D(const Build& build) {
  std::cout << "2D cases\n";
  const Keys tiny2D = gemKeys(2, 2, 3) + kQuiet;
  const struct {
    const char* name;
    const char* deck;
    Keys keys;
    bool smoke = false;
  } runs[] = {
      {"GEMnoPert", kGem2D, tiny2D + Keys{{"Case", "GEMnoPert"}}},
      {"GEMhost", kGem2D, tiny2D + Keys{{"ParticleInitialization", "host"}},
       true},
      {"GEMDoubleHarris", kGem2D, tiny2D + Keys{{"Case", "GEMDoubleHarris"}}},
      {"GEMHarris", kGem2D, tiny2D + Keys{{"Case", "GEMHarris"}}},
      {"HumpPert", kGem2D, tiny2D + Keys{{"Case", "HumpPert"}}},
      {"RandomCase", kGem2D, tiny2D + Keys{{"Case", "RandomCase"}}},
      {"Default", kGem2D, tiny2D + Keys{{"Case", "NoSuchCase"}}},
      {"ForceFree", "magneticReconnection/testForceFree2D.inp",
       tiny2D + Keys{{"npcelx", "2 2"}, {"npcely", "2 2"}, {"npcelz", "2 2"}}},
      {"Dipole2D", "magnetosphere/testMagnetosphere2Dsmall.inp",
       kQuiet + Keys{{"nxc", "32"},
                     {"nyc", "32"},
                     {"XLEN", "2"},
                     {"YLEN", "2"},
                     {"ZLEN", "1"},
                     {"ncycles", "3"}},
       true}};
  // Keep the same interpolation for each case in both suites.
  bool average = false;
  for (const auto& run : runs) {
    if (!build.smoke || run.smoke)
      runWithProbe(build, std::string("case_") + run.name, run.deck, run.keys,
                   average);
    average = !average;
  }

  // Species 0 carries the whole Harris current. With B0x = 1, delta = 0.5
  // and unit sheet density its derived drift is 2c, even with a small w0.
  runSolver(build, build.work / "cold_superluminal_drift", kGem2D,
            tiny2D + Keys{{"Case", "GEMHarris"},
                          {"currentFromAmpere", "1"},
                          {"B0x", "1"},
                          {"w0", "0.1 0 0 0"},
                          {"uth", "0 0 0 0"},
                          {"vth", "0 0 0 0"},
                          {"wth", "0 0 0 0"}},
            kRanks, false,
            "species 0: the initial state needs a drift speed of 2 c at (");
}

void testEmptyParticleRestart(const Build& build) {
#ifdef TEST_ADIOS2
  if (!build.adios2)
    return;
  const auto dir = build.work / "empty_particle_restart";
  const auto data = dir / "data";
  const Keys keys = gemKeys(1, 1, 1) + kQuiet +
                    Keys{{"ParticlesWriteMethod", "adios2"},
                         {"ParticlesOutputCycle", "3"},
                         {"ParticlesOutputTag", "position"},
                         {"RestartOutputCycle", "3"}};
  if (!runSolver(build, dir, kGem2D, keys, 1))
    return;
  checkParticleSteps(data, {0, 1});
  // Simulate an extra rank of an earlier run. The first restart cuts its
  // BP5 file to zero steps. The next restart must accept that empty file.
  fs::rename(data / "particle_0.bp", data / "particle_1.bp");
  for (int pass = 0; pass < 2; ++pass) {
    if (!runSolver(build, dir, kGem2D, keys + Keys{{"ncycles", "0"}}, 1, true))
      return;
    checkParticleSteps(data, {0});
  }
#endif
}

void testSerialHdf5Restart(const Build& build) {
#ifdef TEST_SHDF5
  if (!build.hdf5)
    return;
  const auto dir = build.work / "disabled_hdf5";
  const auto data = dir / "data";
  const auto file = data / "proc0.hdf";
  const Keys off =
      gemKeys(1, 1, 1) + kQuiet + Keys{{"FieldWriteMethod", "shdf5"}};
  if (!runSolver(build, dir, kGem2D, off, 1))
    return;
  check(!fs::exists(file) && !fs::exists(data / "settings.hdf"),
        "disabled output creates no serial HDF5 files");
  // Cycle 1 is both a checkpoint and a field sample. Restarting with
  // no active HDF5 writers must leave the previous samples in place.
  const Keys on = off + Keys{{"ncycles", "2"},
                             {"FieldOutputCycle", "1"},
                             {"FieldOutputTag", "E"},
                             {"RestartOutputCycle", "1"},
                             {"RestartWriteMethod", "shdf5"}};
  if (!runSolver(build, dir, kGem2D, on, 1) ||
      !runSolver(build, dir, kGem2D, off, 1, true))
    return;
  const hid_t h = H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  check(h >= 0 && H5Lexists(h, "/fields/Ex/cycle_1", H5P_DEFAULT) > 0 &&
            H5Lexists(h, "/fields/Ex/cycle_2", H5P_DEFAULT) == 0,
        "disabled HDF5 output keeps the restart cycle and drops later data");
  if (h >= 0)
    H5Fclose(h);

  runSolver(build, dir, kGem2D, off + Keys{{"Lx", "17.125"}}, 1, true,
            "Restart requires the original domain lengths");

  // A file from another rank of an evenly divided mesh has the right shape.
  const auto checkpoint = data / "restart_B/restart0.hdf";
  auto setRank = [&](int value) {
    const hid_t h5 = H5Fopen(checkpoint.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    const hid_t record =
        h5 < 0 ? -1 : H5Dopen2(h5, "/topology/cartesian_rank", H5P_DEFAULT);
    const bool ok = record >= 0 && H5Dwrite(record, H5T_NATIVE_INT, H5S_ALL,
                                            H5S_ALL, H5P_DEFAULT, &value) >= 0;
    if (record >= 0)
      H5Dclose(record);
    if (h5 >= 0)
      H5Fclose(h5);
    check(ok, "set checkpoint source rank");
    return ok;
  };
  if (!setRank(1))
    return;
  runSolver(build, dir, kGem2D, off, 1, true, "Restart rank mismatch");
  if (!setRank(0))
    return;

  // The selected span still fits a column with a trailing particle.
  // Check that the reader compares the full extent with the cell table.
  const hid_t rank = H5Fopen(checkpoint.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
  const char* y = "/particles/species_0/y/cycle_1";
  hsize_t length = 0;
  int ndim = 0;
  bool changed =
      rank >= 0 && H5LTget_dataset_ndims(rank, y, &ndim) >= 0 && ndim == 1 &&
      H5LTget_dataset_info(rank, y, &length, nullptr, nullptr) >= 0 &&
      H5Ldelete(rank, y, H5P_DEFAULT) >= 0;
  if (changed) {
    ++length;
    const std::vector<double> dataY(length);
    changed = H5LTmake_dataset_double(rank, y, 1, &length, dataY.data()) >= 0;
  }
  if (rank >= 0)
    H5Fclose(rank);
  check(changed, "extend a checkpoint particle column");
  if (changed)
    runSolver(build, dir, kGem2D, off, 1, true,
              "Incorrect particle column size");
#endif
}

void testCases3D(const Build& build) {
  std::cout << "3D cases\n";
  const Keys tiny3D =
      kQuiet + Keys{{"nxc", "16"},   {"nyc", "16"}, {"nzc", "16"},
                    {"XLEN", "2"},   {"YLEN", "2"}, {"ZLEN", "1"},
                    {"ncycles", "3"}};
  runWithProbe(build, "case_NullPoints", "NullPoints.inp", tiny3D, false);
  runWithProbe(build, "case_TaylorGreen", "turbulence/TaylorGreen.inp", tiny3D,
               true);
  // Open faces need at least nine cells per rank along the normal.
  runWithProbe(build, "case_Dipole",
               "magnetosphere/testMagnetosphere3Dsmall.inp",
               tiny3D + Keys{{"nxc", "24"}, {"nyc", "24"}}, true);
}

/** The E that the probes read: with theta = 1 the solver swaps it at each step
 *  with the E of the mover, the smoothed one if smoothing is on (as in the
 *  decks of the cases, with an even number of passes) and else that of the
 *  solve; below 1 it does not. */
void testProbes(const Build& build) {
  std::cout << "probes\n";
  const Keys setup = gemKeys(2, 2, 4) + kQuiet;
  // Validate both VTK writers against the probe samples in the same runs.
  runWithProbe(build, "probes_smoothing_off", kGem2D,
               setup + Keys{{"Smooth", "1.0"}}, false, "pvtk");
  runWithProbe(build, "probes_odd_smoothing", kGem2D,
               setup + Keys{{"SmoothNiter", "5"}}, true, "nbcvtk");
  if (!build.smoke)
    runWithProbe(build, "probes_theta", kGem2D, setup + Keys{{"th", "0.5"}},
                 false);
}

void testParticlesOfTestSpecies(const Build& build) {
  if (!build.hdf5)
    return; // written with serial HDF5 only
  std::cout << "test particles\n";
  const fs::path dir = build.work / "test_particles";
  const Keys keys =
      kQuiet + Keys{{"nxc", "16"},    {"nyc", "16"},
                    {"nzc", "8"},     {"XLEN", "2"},
                    {"YLEN", "2"},    {"ZLEN", "1"},
                    {"ncycles", "3"}, {"TestPartOutputCycle", "1"}};
  if (runSolver(build, dir, "Ram1TestParticle.inp", keys, kRanks))
    check(holdsFile(dir / "data", "proc0.hdf"), "test particles written");
}

using Tests = std::initializer_list<void (*)(const Build&)>;
const struct {
  const char* name;
  Tests tests;
  Tests extended;
} groups[] = {
    {"reconnection",
     {testReconnection},
     {testRestart, testAnalysisSort, testDeposit, testKrylov,
      testDecomposition}},
    {"sheath", {testOpenFaceSheath}, {}},
    {"outflow",
     {testOutflowZeroCurrent, testOutflowNeutralBand, testMagnetosphere},
     {}},
    {"cases_2d", {testCases2D}, {}},
    {"output",
     {testProbes, testParallelHdf5},
     {testCases3D, testSerialHdf5Restart, testEmptyParticleRestart,
      testParticlesOfTestSpecies}},
};

} // namespace

int main(int argc, char** argv) {
  const bool smoke = argc == 9 && std::strcmp(argv[8], "--smoke") == 0;
  if (argc != 7 && argc != 8 && !smoke) {
    std::cerr
        << "usage: solverRunsTest <iPIC3D> <launch.sh> <share/inputfiles>"
           " <HDF5 0|1> <parallel HDF5 0|1> <ADIOS2 0|1> [group [--smoke]]\n";
    return 2;
  }
  try {
    Build build = {argv[1],
                   argv[2],
                   argv[3],
                   {},
                   std::string(argv[4]) == "1",
                   std::string(argv[5]) == "1",
                   std::string(argv[6]) == "1",
                   smoke};
    setenv("OMP_NUM_THREADS", kThreads, 0);
    for (const auto& [name, tests, extended] : groups) {
      if (argc >= 8 && std::strcmp(argv[7], name) != 0)
        continue;
      build.work = fs::absolute("solver_runs_work") / name;
      fs::remove_all(build.work);
      const int before = failures;
      for (const auto test : tests)
        test(build);
      if (!smoke)
        for (const auto test : extended)
          test(build);
      if (failures == before)
        fs::remove_all(build.work);
    }
    if (build.work.empty()) {
      std::cerr << "solverRunsTest: unknown group " << argv[7] << "\n";
      return 2;
    }
  } catch (const std::exception& error) {
    std::cerr << "solverRunsTest: " << error.what() << "\n";
    return 1;
  }
  std::cout << (failures == 0 ? "PASSED" : "FAILED") << " (" << failures
            << " failure" << (failures == 1 ? "" : "s") << ")\n";
  return failures == 0 ? 0 : 1;
}
