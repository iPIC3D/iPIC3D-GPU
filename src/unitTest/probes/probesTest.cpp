/**
 * @file probesTest.cpp
 * @brief Unit test of the probes (Probes) on the GPU and 8 ranks.
 *
 *   samples   the values in the files, from arrays of the test, against
 *             their definition: any numbers (probeReference), and a linear
 *             function, which is that of the point sampledAt. On one rank and
 *             several decompositions, uneven ones too, for CIC, averages (cut
 *             at the domain, across ranks, over whole subdomains) and both.
 *             Also with ranks that have no probe and no message. Probes
 *             without a column are refused.
 *             The ghost nodes are NaN; the arrays are still being filled when
 *             sample() is called, NaN before; they are NaN again after
 *             sync(), and others at every sample.
 *   moving    the same for probes that are elsewhere at each sample, on
 *             other ranks too, beyond the domain (no value) and back through
 *             a periodic face: each record has where the probe is and the
 *             cells of its box, all in the files of one rank. The messages
 *             are set up again, and checked, only when a probe comes to
 *             another rank.
 *   files     probes.json and the description of a probe, stationary or
 *             moving, and the folders of the two sets; a restart with
 *             the same probes keeps the files, also on another decomposition,
 *             another one keeps them aside, one without probes cuts them.
 *   messages  counted through the MPI profiling interface: none without
 *             averaging or without a box on several ranks, from the
 *             constructor to the destructor.
 *   check     a wrong plan is found at the start, by every rank: sums sent in
 *             another order, also those of two probes of the same box, and a
 *             wrong box.
 *   input     the keys of probes on orbits, read from an input file: each
 *             to its value, of its orbit, among probes with points.
 *   weights   those of CIC are the ones the mover takes from the grid
 *             (grid3DCUDA::get_safe_cell_and_weights).
 *
 * Usage: probesTest <input file>, of which the weights take the keys other
 * than the grid.
 */

#include "Probes.h"
#include "Collective.h"
#include "ConfigFile.h"
#include "Grid3DCU.h"
#include "MPIdata.h"
#include "ProbeExchange.h"
#include "VCtopology3D.h"
#include "gridCUDA.cuh"
#include "probeReference.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <mpi.h>

namespace fs = std::filesystem;

namespace {

constexpr int kRanks = 8;
/** Largest relative difference of a value from its definition, and of a
 *  weight from that of the mover: round-off, of other sums, and of positions
 *  from the edge of the subdomain. */
constexpr double kRoundOff = 1e-12;
/** Samples of each run, every kCycle cycles, and the time step. */
constexpr int kSamples = 3, kCycle = 5;
constexpr double kDt = 0.25;
/** The scale of the last column. */
constexpr double kScale = 12.5;
/** Columns of the source: linear, numbers, their sum (main and background),
 *  numbers times kScale; and its device arrays: linear, numbers, the squares
 *  of the numbers. */
constexpr int kColumns = 4;
constexpr int kArrays = 3;
/** The columns of a moving probe before those: x, y, z, its velocity and
 *  the cells of its box. */
constexpr int kPlaceColumns = 7;
/** Random probes of a run and of the weights, besides those at the faces. */
constexpr int kRandomProbes = 30;
constexpr unsigned kPositionSeed = 3;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr std::array<double, 3> kLength = {7.3, 4.9, 2.1};
/** The node of each weight of the mover, from the first node of its cell
 *  (grid3DCUDA::get_safe_cell_and_weights). */
constexpr int kMoverNodes[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
                                   {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};

/** MPI calls made while countCalls is set, and those of them that reduce
 *  over the ranks, one per check of the messages. */
bool countCalls = false;
int calls = 0, reductions = 0;

int failures = 0;
int worldRank = 0;

/** A check of every rank: rank 0 prints it. */
void check(bool ok, const std::string& what) {
  const int mine = ok;
  int all = 0;
  MPI_Allreduce(&mine, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (worldRank == 0)
    std::cout << "Test " << (all ? "passed" : "failed") << ": " << what
              << std::endl;
  failures += !all;
}

struct Case {
  const char* name;
  std::array<int, 3> cells, ranks, halfWidth;
  bool exchanges;
  bool oneProbe = false; // one, near the corner of the domain, else many
  bool moving = false;   // each probe elsewhere at each sample
  std::array<bool, 3> periodic = {false, false, false};
};

// =========================================================================
//  The source
// =========================================================================

double linear(const std::array<double, 3>& x, int sample) {
  return 1.0 + sample + 2.0 * x[0] - 0.7 * x[1] + 0.3 * x[2];
}

/** Numbers of a global node that change from node to node and sample. */
double number(int i, int j, int k, int sample) {
  std::uint64_t h = 1 + i + 1000003ULL * (j + 1000003ULL * (k + 97 * sample));
  h = (h ^ (h >> 31)) * 0x7fb5d329728ea185ULL;
  h = (h ^ (h >> 27)) * 0x81dadef4bc2dd44dULL;
  return 1.0 + (double)(h >> 11) / (double)(1ULL << 53);
}

/** Two sets of device arrays, of NaN until they are filled; the samples take
 *  them in turn. */
class TestSource {
public:
  explicit TestSource(const ProbeGrid& grid)
      : grid_(grid),
        size_((size_t)grid.nodes(0) * grid.nodes(1) * grid.nodes(2)) {
    cudaErrChk(cudaStreamCreate(&stream_));
    cudaErrChk(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
    nan_.assign(kArrays * size_, kNaN);
    for (int set = 0; set < 2; set++) {
      host_[set].resize(kArrays * size_);
      cudaErrChk(cudaMalloc(&device_[set], kArrays * size_ * sizeof(double)));
    }
    clear();
  }
  ~TestSource() {
    (void)cudaStreamSynchronize(stream_);
    for (double* arrays : device_)
      (void)cudaFree(arrays);
    (void)cudaEventDestroy(ready_);
    (void)cudaStreamDestroy(stream_);
  }

  std::vector<ProbeColumn> columns() const {
    return {{"linear", 1.0}, {"number", 1.0}, {"sum", 1.0}, {"scaled", kScale}};
  }
  /** The arrays of the columns in the set of the last fill(). */
  void currentArrays(ProbeArrays* arrays) const {
    const double* const at = device_[set_];
    arrays[0] = {at, nullptr};
    arrays[1] = {at + size_, nullptr};
    arrays[2] = {at + size_, at};
    arrays[3] = {at + 2 * size_, nullptr};
  }

  /** Queues the copy of the arrays of a sample to the GPU, behind copies of
   *  NaN that take a while.
   *  @return the event after it */
  cudaEvent_t fill(int sample) {
    set_ = sample % 2;
    double* const to = host_[set_].data();
    for (int i = 0; i < grid_.nodes(0); i++)
      for (int j = 0; j < grid_.nodes(1); j++)
        for (int k = 0; k < grid_.nodes(2); k++) {
          const std::array<int, 3> local = {i, j, k};
          std::array<int, 3> node;
          std::array<double, 3> x;
          bool ghost = false;
          for (int a = 0; a < 3; a++) {
            node[a] = grid_.globalOf(a, local[a]);
            x[a] = node[a] * grid_.spacing(a);
            ghost = ghost || local[a] == 0 || local[a] == grid_.nodes(a) - 1;
          }
          const size_t at =
              ((size_t)i * grid_.nodes(1) + j) * grid_.nodes(2) + k;
          const double n = number(node[0], node[1], node[2], sample);
          to[at] = ghost ? kNaN : linear(x, sample);
          to[at + size_] = ghost ? kNaN : n;
          to[at + 2 * size_] = ghost ? kNaN : n * n;
        }
    for (int repeat = 0; repeat < 50; repeat++)
      copyAsync(device_[set_], nan_);
    copyAsync(device_[set_], host_[set_]);
    cudaErrChk(cudaEventRecord(ready_, stream_));
    return ready_;
  }

  /** NaN in every array. */
  void clear() {
    for (double* arrays : device_)
      copyAsync(arrays, nan_);
    cudaErrChk(cudaStreamSynchronize(stream_));
  }

private:
  void copyAsync(double* to, const PinnedVector<double>& from) {
    cudaErrChk(cudaMemcpyAsync(to, from.data(), from.size() * sizeof(double),
                               cudaMemcpyHostToDevice, stream_));
  }

  const ProbeGrid grid_;
  const size_t size_; // of an array
  cudaStream_t stream_ = nullptr;
  cudaEvent_t ready_ = nullptr;
  PinnedVector<double> nan_, host_[2];
  double* device_[2] = {};
  int set_ = 0;
};

/** The value of a column at a probe, from its definition. */
double expected(const Case& test, const std::array<double, 3>& x, int column,
                int sample) {
  return probeReference(test.cells, kLength, test.halfWidth, x,
                        [&](int i, int j, int k) {
                          const std::array<int, 3> node = {i, j, k};
                          std::array<double, 3> at;
                          for (int a = 0; a < 3; a++)
                            at[a] = node[a] * kLength[a] / test.cells[a];
                          const double n = number(i, j, k, sample);
                          return column == 0   ? linear(at, sample)
                                 : column == 1 ? n
                                 : column == 2 ? n + linear(at, sample)
                                               : kScale * n * n;
                        });
}

// =========================================================================
//  samples and messages
// =========================================================================

ProbeGrid gridOf(const Case& test, int rank) {
  ProbeGrid grid{test.cells, test.ranks, {}, kLength, test.periodic};
  grid.coords = {rank / (test.ranks[1] * test.ranks[2]),
                 rank / test.ranks[2] % test.ranks[1], rank % test.ranks[2]};
  return grid;
}

/** The time of a sample. */
double timeOf(int sample) { return sample * kCycle * kDt; }

/** Makes the probes of input moving ones: at each sample a probe is where
 *  another one was, three probes on; every third one is beyond the domain at
 *  the second sample; the last of several is on an orbit. */
void moveProbes(ProbesInput& input, const ProbeGrid& grid) {
  const std::vector<std::array<double, 3>> places = std::move(input.positions);
  input.positions.clear();
  input.moving = true;
  for (size_t p = 0; p < places.size(); p++) {
    ProbeTrajectory trajectory;
    trajectory.file = "trajectory" + std::to_string(p) + ".txt";
    for (int sample = 0; sample < kSamples; sample++) {
      const std::array<double, 3> x = places[(p + 3 * sample) % places.size()];
      trajectory.time.push_back(timeOf(sample));
      trajectory.position.push_back(
          p % 3 == 2 && sample == 1 ? beyondDomain(grid, x) : x);
    }
    input.trajectories.push_back(std::move(trajectory));
  }
  if (places.size() > 1) {
    input.trajectories.back() = ProbeTrajectory();
    input.trajectories.back().orbit =
        domainOrbit<ProbeOrbit>(grid, 1.3 * timeOf(kSamples - 1));
  }
}

/** Compares the records of the file of each probe of this rank, in folder,
 *  with the samples: of a moving probe, where it is at each of them. */
void checkRecords(const std::string& folder, const Case& test,
                  const ProbesInput& input, const ProbeGrid& grid, bool& format,
                  bool& values, bool& points) {
  const int place = input.moving ? kPlaceColumns : 0;
  const size_t record =
      sizeof(ProbeRecordHeader) + (place + kColumns) * sizeof(double);
  for (const int id : planProbes(locateProbes(input, grid), grid).owned) {
    const std::string file = readTextFile(probeStem(folder, id) + ".bin");
    if (file.size() != kSamples * record) {
      format = false;
      continue;
    }
    for (int sample = 0; sample < kSamples; sample++) {
      const Probe probe = locateProbes(input, grid, timeOf(sample))[id];
      ProbeRecordHeader header;
      double row[kPlaceColumns + kColumns];
      const double* const data = row + place;
      const char* const at = file.data() + sample * record;
      std::memcpy(&header, at, sizeof(header));
      std::memcpy(row, at + sizeof(header), record - sizeof(header));
      format = format && header.magic == kProbeRecordMagic &&
               header.cycle == sample * kCycle &&
               header.time == timeOf(sample) && (int)header.probe == id &&
               (int)header.values == place + kColumns && header.bytes == record;
      for (int a = 0; input.moving && a < 3; a++)
        format = format && row[a] == probe.position[a] &&
                 row[3 + a] == probe.velocity[a] &&
                 row[6] == (double)probe.cells();
      for (int column = 0; column < kColumns; column++) {
        if (!probe.inDomain()) { // no value there
          values = values && std::isnan(data[column]);
          continue;
        }
        const double reference = expected(test, probe.position, column, sample);
        // also false for NaN
        values = values && std::abs(data[column] - reference) <=
                               kRoundOff * (10.0 + std::abs(reference));
      }
      const double atPoint = linear(probe.sampledAt, sample);
      points = points && (!probe.inDomain() ||
                          std::abs(data[0] - atPoint) <=
                              kRoundOff * (10.0 + std::abs(atPoint)));
    }
  }
}

void testSamples(const Case& test, const std::string& folder) {
  const int ranks = test.ranks[0] * test.ranks[1] * test.ranks[2];
  // the ranks of the case; each of the others repeats the case of one rank
  MPI_Comm comm;
  MPI_Comm_split(MPI_COMM_WORLD, ranks == 1 ? worldRank : 0, worldRank, &comm);
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  const ProbeGrid grid = gridOf(test, rank);
  ProbesInput input;
  input.cycle = kCycle;
  input.halfWidth = test.halfWidth;
  input.positions = probePositions(grid, kRandomProbes, kPositionSeed);
  if (test.oneProbe)
    input.positions = {{0.1 * kLength[0], 0.1 * kLength[1], 0.1 * kLength[2]}};
  if (test.moving)
    moveProbes(input, grid);
  const std::string own =
      folder + (ranks == 1 ? "/" + std::to_string(worldRank) : "/all");
  if (rank == 0) {
    fs::remove_all(own);
    fs::create_directories(own);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  bool exchangesOk = true;
  calls = 0;
  countCalls = true;
  {
    TestSource source(grid);
    Probes sampler(input, grid, comm, source.columns(),
                   {own, "", false, true, 0});
    exchangesOk = sampler.exchanges() == test.exchanges;
    for (int sample = 0; sample < kSamples; sample++) {
      const int cycle = sample * kCycle;
      const cudaEvent_t ready = source.fill(sample);
      source.currentArrays(sampler.arrays());
      sampler.sample(cycle, cycle * kDt, ready);
      sampler.sync();
      source.clear();
      if (sampler.exchanges())
        sampler.collect();
    }
    sampler.flush();
  }
  countCalls = false;
  const bool silent = calls == 0;

  // every rank has written the files of its probes
  MPI_Barrier(MPI_COMM_WORLD);
  bool format = true, values = true, points = true;
  checkRecords(own, test, input, grid, format, values, points);
  for (size_t id = 0; id < input.count(); id++)
    format = format && fs::exists(probeStem(own, (int)id) + ".bin") &&
             fs::exists(probeStem(own, (int)id) + ".json");
  const std::string name = std::string(" (") + test.name + ")";
  check(format,
        std::string("a file per probe, a record per sample") +
            (test.moving ? ", with where the probe is and its velocity" : "") +
            name);
  check(values, std::string("the values are those of their definition") +
                    (test.moving ? ", none beyond the domain" : "") + name);
  check(points, "a linear function is that of sampledAt" + name);
  check(exchangesOk && silent != test.exchanges,
        (test.exchanges ? "the ranks exchange sums" : "no MPI call") + name);
  MPI_Comm_free(&comm);
}

/** A probe that starts outside the domain, comes to a rank, stays on it,
 *  comes to another one, stays there, then leaves the domain: the messages
 *  are checked at the start and when its rank changes. */
void testMoves(const std::string& folder) {
  const Case layout = {"", {12, 10, 8}, {2, 2, 2}, {0, 0, 0}, true};
  const ProbeGrid grid = gridOf(layout, worldRank);
  const std::array<double, 3> places[] = {{-0.5, 0.2, 0.2}, {0.2, 0.2, 0.2},
                                          {0.3, 0.25, 0.3}, {0.7, 0.7, 0.7},
                                          {0.8, 0.7, 0.6},  {1.5, 0.7, 0.6}};
  const int checked[] = {1, 2, 2, 3, 3, 4}; // after each sample
  ProbesInput input;
  input.moving = true;
  input.cycle = kCycle;
  input.trajectories.resize(1);
  int sample = 0;
  for (const std::array<double, 3>& place : places) {
    input.trajectories[0].time.push_back(timeOf(sample++));
    input.trajectories[0].position.push_back(
        {place[0] * kLength[0], place[1] * kLength[1], place[2] * kLength[2]});
  }
  const std::string own = folder + "/moves";
  if (worldRank == 0)
    fs::create_directories(own);
  MPI_Barrier(MPI_COMM_WORLD);

  bool checksOk = true;
  reductions = 0;
  countCalls = true;
  {
    TestSource source(grid);
    Probes sampler(input, grid, MPI_COMM_WORLD, source.columns(),
                   {own, "", false, true, 0});
    checksOk = sampler.exchanges() && reductions == 1;
    for (sample = 0; sample < (int)std::size(places); sample++) {
      const cudaEvent_t ready = source.fill(sample);
      source.currentArrays(sampler.arrays());
      sampler.sample(sample * kCycle, timeOf(sample), ready);
      sampler.sync();
      sampler.collect();
      checksOk = checksOk && reductions == checked[sample];
    }
    sampler.flush();
  }
  countCalls = false;
  check(checksOk, "the messages of a moving probe are set up again and "
                  "checked only when it comes to another rank");
}

void testNoColumn(const std::string& folder) {
  const Case layout = {"", {12, 10, 8}, {2, 2, 2}, {0, 0, 0}, false};
  ProbesInput input;
  input.cycle = 1;
  input.positions = {{1.0, 1.0, 1.0}};
  bool refused = false;
  try {
    Probes sampler(input, gridOf(layout, worldRank), MPI_COMM_WORLD, {},
                   {folder, "", false, true, 0});
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  check(refused, "probes without a column are refused");
}

// =========================================================================
//  files
// =========================================================================

/** The descriptions of the files and their folder on a restart: host work,
 *  by every rank in a folder of its own. */
void testFiles(const std::string& work) {
  const std::string folder =
      work + "/files" + std::to_string(worldRank) + "/probes";
  const ProbeGrid grid{{8, 8, 1}, {2, 1, 1}, {1, 0, 0}, {8.0, 8.0, 1.0}};
  ProbesInput input;
  input.cycle = 2;
  input.halfWidth = {1, 2, 0};
  input.positions = {{0.1, 3.3, 0.5}, {4.2, 7.9, 0.5}, {6.5, 2.0, 0.5}};
  const std::vector<ProbeColumn> columns = {{"Ex", 1.0}, {"rho_0", 12.5}};
  const std::string manifest = describeProbes(input, grid, columns);
  const auto has = [](const std::string& text, const char* part) {
    return text.find(part) != std::string::npos;
  };
  const auto read = [](const fs::path& path) {
    return readTextFile(path.string());
  };
  ProbeGrid otherGrid = grid;
  otherGrid.ranks = {1, 2, 1};
  otherGrid.coords = {0, 1, 0};
  check(has(manifest, "\"position\": [0.10000000000000001, 3.2999999999999998, "
                      "0.5], \"file\": \"probe0.bin\"") &&
            has(manifest, "\"file\": \"probe2.bin\"") &&
            has(manifest, "\"average_cells\": [1, 2, 0]") &&
            has(manifest, "\"columns\": [\"Ex\", \"rho_0\"]") &&
            describeProbes(input, otherGrid, columns) == manifest,
        "probes.json: every probe and its file, to the last bit, the same on "
        "another decomposition");

  // the moving probes: their trajectories, and where they are in a record
  ProbesInput moving;
  moving.moving = true;
  moving.cycle = 2;
  moving.halfWidth = input.halfWidth;
  moving.trajectories.resize(3);
  moving.trajectories[0] = {"a.txt", {0.0}, {{1.0, 1.0, 0.5}}, {}};
  moving.trajectories[1] = {"orbits/b.txt",
                            {0.5, 2.0, 4.25},
                            {{1.0, 1.0, 0.5}, {2.0, 1.0, 0.5}, {9.0, 1.0, 0.5}},
                            {}};
  ProbeOrbit& orbit = moving.trajectories[2].orbit;
  orbit.mu = 0.25;
  orbit.centre = {4.0, 4.0, 0.5};
  orbit.periapsis = 2.0;
  orbit.apoapsis = 3.0;
  orbit.node = 45.0;
  orbit.speedup = 8.0;
  const std::string movingManifest = describeProbes(moving, grid, columns);
  const std::string movingJson =
      describeProbeRecords("  \"dt\": 0.5,\n", locateProbes(moving, grid)[1], 1,
                           moving, grid, columns);
  check(has(movingManifest, "{\"id\": 1, \"trajectory\": \"orbits/b.txt\", "
                            "\"file\": \"probe1.bin\"}") &&
            has(movingManifest, "{\"id\": 2, \"trajectory\": \"orbit\", "
                                "\"file\": \"probe2.bin\"}") &&
            has(movingManifest,
                "\"columns\": [\"x\", \"y\", \"z\", \"vx\", \"vy\", "
                "\"vz\", \"cells\", \"Ex\", \"rho_0\"]") &&
            has(movingManifest,
                "\"column_scales\": [1, 1, 1, 1, 1, 1, 1, 1, 12.5]") &&
            describeProbes(moving, otherGrid, columns) == movingManifest &&
            has(movingJson, "\"probe\": {\"id\": 1, \"trajectory\": "
                            "\"orbits/b.txt\", \"points\": 3, \"time\": "
                            "[0.5, 4.25]},") &&
            !has(movingJson, "\"subdomains\"") &&
            has(movingJson, "\"data\", \"float64\", [\"values\"]"),
        "moving probes: their trajectories, and where they are as columns");
  const std::string orbitJson = describeProbeRecords(
      "", locateProbes(moving, grid)[2], 2, moving, grid, columns);
  std::ostringstream period; // of the orbit, not of the probe 8 times faster
  period.precision(17);
  period << 2.0 * M_PI * std::sqrt(2.5 * 2.5 * 2.5 / 0.25);
  check(has(orbitJson, "\"probe\": {\"id\": 2, \"trajectory\": \"orbit\",") &&
            has(orbitJson, "\"mu\": 0.25, \"center\": [4, 4, 0.5], "
                           "\"periapsis\": 2, \"apoapsis\": 3,") &&
            has(orbitJson, "\"inclination\": 0, \"node\": 45, "
                           "\"periapsis_argument\": 0, \"periapsis_time\": "
                           "0, \"speedup\": 8,") &&
            has(orbitJson, ("\"semi_major_axis\": 2.5, \"eccentricity\": "
                            "0.20000000000000001, \"period\": " +
                            period.str() + "}")
                               .c_str()),
        "a probe on an orbit: its values, its shape and its period");
  check(probesFolder("data", input) == "data/probes/stationary" &&
            probesFolder("data", moving) == "data/probes/moving",
        "a folder for the stationary probes, another for the moving ones");

  const std::string json =
      describeProbeRecords("  \"dt\": 0.5,\n", locateProbes(input, grid)[1], 1,
                           input, grid, columns);
  check(has(json, "\"probe\": {\"id\": 1, \"position\": [4.2000000000000002") &&
            has(json, "\"box_first_cell\": [3, 5, 0], \"box_cells\": [3, 3, "
                      "1], \"cells\": 9, \"cut\": [[0, 0], [0, 1], [0, 0]]}") &&
            has(json, "\"subdomains\": [0, 1],") &&
            has(json, "  \"dt\": 0.5,\n") &&
            has(json, "\"average_cells\": [1, 2, 0]") &&
            has(json, "[\"probe\", \"uint32\"]") &&
            has(json, "[\"record_bytes\", \"uint64\"]") &&
            has(json, "\"data\", \"float64\", [\"values\"]"),
        "description of a probe: its place, box, cuts and subdomains");

  // rank 0 prepares the folder, and the files of the probes (here of 0 and 1)
  const fs::path files(folder);
  check(prepareProbeFiles(folder, manifest, false, 0) == 0 &&
            read(files / "probes.json") == manifest &&
            !fs::exists(files / "probes.json.tmp"),
        "a fresh start writes probes.json");
  const auto put = [&](const char* name) {
    std::ofstream(files / name) << name;
  };
  for (const char* name :
       {"probe0.bin", "probe0.json", "probe1.bin", "probe1.json"})
    put(name);
  check(prepareProbeFiles(folder, manifest, true, 6) == 0 &&
            read(files / "probe1.bin") == "probe1.bin",
        "a restart with the same probes keeps the files");
  for (int change = 0; change < 4; change++) {
    ProbesInput other = input;
    std::vector<ProbeColumn> otherColumns = columns;
    const char* what[4] = {"position", "half-width", "number of probes",
                           "column"};
    if (change == 0)
      other.positions[1][0] = std::nextafter(other.positions[1][0], 9.0);
    else if (change == 1)
      other.halfWidth[0] = 2;
    else if (change == 2)
      other.positions.pop_back();
    else
      otherColumns.push_back({"Jx_0", 1.0});
    const std::string changed = describeProbes(other, grid, otherColumns);
    prepareProbeFiles(folder, manifest, false, 0);
    put("probe0.bin");
    put("probe1.json");
    const int aside = prepareProbeFiles(folder, changed, true, 10 + change);
    const std::string suffix = "_before_cycle" + std::to_string(10 + change);
    check(aside == 2 && read(files / "probes.json") == changed &&
              read(files / ("probes" + suffix + ".json")) == manifest &&
              fs::exists(files / ("probe0" + suffix + ".bin")) &&
              fs::exists(files / ("probe1" + suffix + ".json")) &&
              !fs::exists(files / "probe0.bin") &&
              !fs::exists(files / "probe1.json"),
          std::string("another ") + what[change] +
              ": the files of every probe kept aside");
  }
  // records whose probes.json is missing: not known to match
  put("probe0.bin");
  fs::remove(files / "probes.json");
  check(prepareProbeFiles(folder, manifest, true, 30) == 1 &&
            !fs::exists(files / "probe0.bin") &&
            read(files / "probes.json") == manifest,
        "records without probes.json are kept aside");

  // a restart without probes: the samples after its first cycle are cut
  {
    ProbeWriter writer(false, {0, 2}, 2);
    for (int index = 0; index < 2; index++)
      writer.open(index, probeStem(folder, 2 * index), "{}", false, 0);
    const double data[4] = {1.0, 2.0, 3.0, 4.0};
    for (int cycle = 0; cycle < 6; cycle++)
      writer.add(cycle, 0.5 * cycle, data);
    writer.flush();
  }
  fs::copy_file(files / "probe0.bin", files / "probe00.bin");
  cutProbeFiles(folder, 4);
  cutProbeFiles(work + "/none", 4); // no folder: nothing to cut
  const size_t record = sizeof(ProbeRecordHeader) + 2 * sizeof(double);
  check(fs::file_size(files / "probe0.bin") == 5 * record &&
            fs::file_size(files / "probe00.bin") == 6 * record &&
            fs::file_size(files / "probe2.bin") == 5 * record,
        "a restart without probes cuts the files of every probe");
}

// =========================================================================
//  check
// =========================================================================

/** What the last rank gets wrong: nothing, the order in which it sends the
 *  sums of the two probes, or the box of the first one. */
enum class Fault { None, Order, Box };

/** Two probes at places in the box, owned by the same rank, not the last one,
 *  which has cells of both. */
struct PlanCase {
  const char* name;
  std::array<int, 3> halfWidth;
  std::array<double, 3> place[2];
  bool sameBox;
  Fault fault;
  const char* error; // a part of it; "": none
};

void testCheck(const PlanCase& test) {
  const Case layout = {"", {12, 10, 8}, {2, 2, 2}, test.halfWidth, true};
  const ProbeGrid grid = gridOf(layout, worldRank);
  const bool last = worldRank == kRanks - 1;
  ProbesInput input;
  input.cycle = 1;
  input.halfWidth = test.halfWidth;
  for (const std::array<double, 3>& place : test.place)
    input.positions.push_back(
        {place[0] * kLength[0], place[1] * kLength[1], place[2] * kLength[2]});
  std::vector<Probe> probes = locateProbes(input, grid);
  ProbePlan plan = planProbes(probes, grid);
  // the probes of the same box have other values: they are CIC along z
  const bool sameBox = probes[0].boxFirst == probes[1].boxFirst &&
                       probes[0].boxCells == probes[1].boxCells;
  const bool ready = sameBox == test.sameBox && probes[0].xi != probes[1].xi &&
                     probes[0].owner == probes[1].owner &&
                     probes[0].owner != kRanks - 1 &&
                     (!last || plan.pieceProbe == std::vector<int>{0, 1});
  if (last && test.fault == Fault::Order)
    std::swap(plan.pieceProbe.at(0), plan.pieceProbe.at(1));
  if (last && test.fault == Fault::Box)
    probes[0].boxCells[0]--;

  std::vector<double> sums(plan.pieceProbe.size() * kColumns);
  std::string error;
  ProbeExchange exchange(MPI_COMM_WORLD, plan, kColumns, sums.data());
  try {
    exchange.check(probes, grid, plan);
  } catch (const std::runtime_error& e) {
    error = e.what();
  }
  const std::string expectedError = test.error;
  check(ready && (expectedError.empty()
                      ? error.empty()
                      : error.find(expectedError) != std::string::npos),
        std::string(test.name) + " (" + (error.empty() ? "no error" : error) +
            ")");
}

void testChecks() {
  const std::array<double, 3> a = {0.45, 0.45, 0.4}, b = {0.35, 0.45, 0.4};
  // in the same cell, at other z
  const std::array<double, 3> c = {0.45, 0.45, 0.76}, d = {0.45, 0.45, 0.86};
  const char* mixedUp = "mix up the sums of probe 0";
  const char* notCovered = "do not cover the box of probe 0 once";
  const PlanCase cases[] = {
      {"the right plan passes", {3, 2, 2}, {a, b}, false, Fault::None, ""},
      {"and with two probes of the same box",
       {3, 2, 0},
       {c, d},
       true,
       Fault::None,
       ""},
      {"sums sent in another order stop every rank",
       {3, 2, 2},
       {a, b},
       false,
       Fault::Order,
       mixedUp},
      {"and those of two probes of the same box, with other values",
       {3, 2, 0},
       {c, d},
       true,
       Fault::Order,
       mixedUp},
      {"a wrong box stops every rank",
       {3, 2, 2},
       {a, b},
       false,
       Fault::Box,
       notCovered},
  };
  for (const PlanCase& test : cases)
    testCheck(test);
}

// =========================================================================
//  input
// =========================================================================

/** The deck with the grid and the subdomains of a case. */
ConfigFile deckOf(const char* deck, const Case& test) {
  ConfigFile config(deck);
  const char* axes = "xyz";
  const char* ranks[3] = {"XLEN", "YLEN", "ZLEN"};
  for (int a = 0; a < 3; a++) {
    config.add(std::string("n") + axes[a] + "c", test.cells[a]);
    config.add(std::string("L") + axes[a], kLength[a]);
    config.add(ranks[a], test.ranks[a]);
  }
  return config;
}

/** Three moving probes, the second with points: the keys of the two orbits,
 *  with one value each or one for both, and the centre of the planet. */
void testInput(const char* deck, const Case& test, const std::string& folder) {
  const std::string points = folder + "/input_points.txt";
  if (worldRank == 0) {
    fs::create_directories(folder);
    std::ofstream(points) << "0 1 1 1\n2 2 2 2\n";
  }
  MPI_Barrier(MPI_COMM_WORLD);
  ConfigFile config = deckOf(deck, test);
  const std::pair<const char*, std::string> keys[] = {
      {"MovingProbeOutputCycle", "3"},
      {"MovingProbeNumber", "3"},
      {"MovingProbeTrajectories", "orbit " + points + " orbit"},
      {"MovingProbeOrbitMu", "0.5"},
      {"MovingProbeOrbitPeriapsis", "1 2"},
      {"MovingProbeOrbitApoapsis", "3 4"},
      {"MovingProbeOrbitInclination", "10"},
      {"MovingProbeOrbitNode", "20 30"},
      {"MovingProbeOrbitPeriapsisArgument", "40 50"},
      {"MovingProbeOrbitPeriapsisTime", "-1 6"},
      {"MovingProbeOrbitSpeedup", "7 8"}};
  for (const auto& [key, value] : keys)
    config.add(key, value);
  const Collective col(config, "probesTest");
  const ProbesInput& moving = col.getProbes()[1];
  const std::array<double, 3> planet = {col.getx_center_planet(),
                                        col.gety_center_planet(),
                                        col.getz_center_planet()};
  // an orbit as its values, in the order of the keys above
  using Values = std::array<double, 8>;
  const auto values = [](const ProbeOrbit& orbit) {
    return Values{orbit.mu,
                  orbit.periapsis,
                  orbit.apoapsis,
                  orbit.inclination,
                  orbit.node,
                  orbit.periapsisArgument,
                  orbit.periapsisTime,
                  orbit.speedup};
  };
  check(!col.getProbes()[0].on() && moving.moving && moving.cycle == 3 &&
            moving.count() == 3 && moving.trajectories[0].orbits() &&
            !moving.trajectories[1].orbits() &&
            moving.trajectories[1].file == points &&
            moving.trajectories[1].time == std::vector<double>{0.0, 2.0} &&
            moving.trajectories[2].orbits() &&
            values(moving.trajectories[0].orbit) ==
                Values{0.5, 1.0, 3.0, 10.0, 20.0, 40.0, -1.0, 7.0} &&
            values(moving.trajectories[2].orbit) ==
                Values{0.5, 2.0, 4.0, 10.0, 30.0, 50.0, 6.0, 8.0} &&
            moving.trajectories[0].orbit.centre == planet &&
            moving.trajectories[2].orbit.centre == planet,
        "the orbit keys of an input file: each to its value, of its orbit, "
        "among probes with points");
}

// =========================================================================
//  weights
// =========================================================================

/** The sum of the weights of the mover at a position times a linear function
 *  of the nodes, defined on the ghost nodes too. */
double moverLinear(const grid3DCUDA& grid, const ProbeGrid& probeGrid,
                   const std::array<double, 3>& x) {
  int cell[3];
  double weights[8];
  grid.get_safe_cell_and_weights(x[0], x[1], x[2], cell[0], cell[1], cell[2],
                                 weights);
  double sum = 0.0;
  for (int c = 0; c < 8; c++) {
    std::array<double, 3> node;
    for (int a = 0; a < 3; a++)
      node[a] = probeGrid.globalOf(a, cell[a] + kMoverNodes[c][a]) *
                probeGrid.spacing(a);
    sum += weights[c] * linear(node, 0);
  }
  return sum;
}

void testWeights(const char* deck, const Case& test) {
  ConfigFile config = deckOf(deck, test);
  Collective col(config, "probesTest");
  VCtopology3D vct(col);
  vct.setup_vctopology(MPIdata::get_PicGlobalComm());
  Grid3DCU grid(&col, &vct);
  const grid3DCUDA moverGrid(&grid);
  const ProbeGrid probeGrid = col.getProbeGrid(
      {vct.getCoordinates(0), vct.getCoordinates(1), vct.getCoordinates(2)});
  const int nodes[3] = {grid.getNXN(), grid.getNYN(), grid.getNZN()};
  const int cells[3] = {grid.getCellOffsetX(), grid.getCellOffsetY(),
                        grid.getCellOffsetZ()};
  bool sameGrid = probeGrid.rank() == vct.getCartesian_rank();
  for (int a = 0; a < 3; a++)
    sameGrid = sameGrid && probeGrid.nodes(a) == nodes[a] &&
               probeGrid.firstCell(a) == cells[a];
  const std::string name = std::string(" (") + test.name + ")";
  check(sameGrid, "the subdomains of the probes are those of the grid" + name);

  ProbesInput input;
  input.cycle = 1;
  input.positions = probePositions(probeGrid, kRandomProbes, kPositionSeed);
  const std::vector<Probe> probes = locateProbes(input, probeGrid);
  const ProbePlan plan = planProbes(probes, probeGrid);
  bool sameWeights = true, sameValues = true;
  for (const int id : plan.owned) {
    const Probe& probe = probes[id];
    const ProbePiece piece = pieceOf(probe, probeGrid);
    const std::array<double, 3>& x = probe.position;
    // at the edge of a cell the mover can take the other one, with the same
    // value
    const double value = linear(x, 0);
    sameValues =
        sameValues && std::abs(moverLinear(moverGrid, probeGrid, x) - value) <=
                          kRoundOff * (10.0 + std::abs(value));
    bool inside = true;
    for (int a = 0; a < 3; a++)
      inside = inside && probe.xi[a] > 1e-9 && probe.xi[a] < 1.0 - 1e-9;
    if (!inside)
      continue;
    int cell[3];
    double weights[8];
    moverGrid.get_safe_cell_and_weights(x[0], x[1], x[2], cell[0], cell[1],
                                        cell[2], weights);
    for (int a = 0; a < 3; a++)
      sameWeights =
          sameWeights && cell[a] == piece.first[a] && piece.cells[a] == 1;
    for (int c = 0; c < 8; c++) {
      double weight = 1.0;
      for (int a = 0; a < 3; a++)
        weight *= kMoverNodes[c][a] ? piece.high[a] : piece.low[a];
      sameWeights = sameWeights && std::abs(weights[c] - weight) <= kRoundOff;
    }
  }
  check(sameWeights, "the CIC weights are those of the mover" + name);
  check(sameValues,
        "the mover has the value of the probes at the faces too" + name);
}

void runTests(const char* deck, const std::string& folder) {
  const Case cases[] = {
      {"CIC, 1 rank", {13, 9, 7}, {1, 1, 1}, {0, 0, 0}, false},
      {"average, 1 rank", {13, 9, 7}, {1, 1, 1}, {2, 1, 3}, false},
      {"CIC, 2x2x2", {13, 9, 7}, {2, 2, 2}, {0, 0, 0}, false},
      {"CIC, uneven 4x2x1", {13, 9, 7}, {4, 2, 1}, {0, 0, 0}, false},
      {"CIC, 1x1x8", {5, 6, 24}, {1, 1, 8}, {0, 0, 0}, false},
      {"average, 2x2x2", {13, 9, 7}, {2, 2, 2}, {1, 1, 1}, true},
      {"2 2 0, uneven 4x2x1", {13, 9, 7}, {4, 2, 1}, {2, 2, 0}, true},
      {"0 0 3, 8x1x1", {24, 6, 7}, {8, 1, 1}, {0, 0, 3}, false},
      {"over the whole domain, 2x2x2",
       {13, 9, 7},
       {2, 2, 2},
       {99, 99, 99},
       true},
      {"over several subdomains, 8x1x1",
       {24, 6, 1},
       {8, 1, 1},
       {7, 1, 1},
       true},
      {"large boxes, 2x2x2", {60, 50, 40}, {2, 2, 2}, {9, 8, 7}, true},
      {"two ranks have messages, 8x1x1",
       {24, 6, 7},
       {8, 1, 1},
       {1, 1, 1},
       true,
       true},
      {"one rank has a probe, 2x2x2",
       {13, 9, 7},
       {2, 2, 2},
       {0, 0, 0},
       false,
       true},
      {"moving, CIC, 1 rank",
       {13, 9, 7},
       {1, 1, 1},
       {0, 0, 0},
       true,
       false,
       true},
      {"moving, CIC, 2x2x2",
       {13, 9, 7},
       {2, 2, 2},
       {0, 0, 0},
       true,
       false,
       true},
      {"moving, 2 1 0, uneven 4x2x1, periodic x",
       {13, 9, 7},
       {4, 2, 1},
       {2, 1, 0},
       true,
       false,
       true,
       {true, false, false}},
      {"one moving probe, average, 8x1x1",
       {24, 6, 7},
       {8, 1, 1},
       {1, 1, 1},
       true,
       true,
       true},
  };
  for (const Case& test : cases)
    testSamples(test, folder);
  testMoves(folder);
  testNoColumn(folder);
  testFiles(folder);
  testChecks();
  testInput(deck, cases[2], folder); // on the subdomains of the 8 ranks
  for (const Case& test : cases)
    if (!test.oneProbe && !test.moving &&
        test.ranks[0] * test.ranks[1] * test.ranks[2] == kRanks &&
        test.halfWidth == std::array<int, 3>{0, 0, 0})
      testWeights(deck, test);
}

} // namespace

// =========================================================================
//  The MPI calls the probes could make, counted (the profiling interface)
// =========================================================================

// Export the MPI symbols that the solver's timing wrappers call.
#if defined(IPIC3D_TIME_RANKS)
#undef MPI_Send_init
#undef MPI_Recv_init
#undef MPI_Startall
#undef MPI_Waitall
#undef MPI_Allreduce
#undef MPI_Barrier
#undef MPI_Bcast
#endif

extern "C" {
int MPI_Comm_dup(MPI_Comm comm, MPI_Comm* newComm) {
  calls += countCalls;
  return PMPI_Comm_dup(comm, newComm);
}
int MPI_Comm_free(MPI_Comm* comm) {
  calls += countCalls;
  return PMPI_Comm_free(comm);
}
int MPI_Send_init(const void* buffer, int count, MPI_Datatype type, int to,
                  int tag, MPI_Comm comm, MPI_Request* request) {
  calls += countCalls;
  return PMPI_Send_init(buffer, count, type, to, tag, comm, request);
}
int MPI_Recv_init(void* buffer, int count, MPI_Datatype type, int from, int tag,
                  MPI_Comm comm, MPI_Request* request) {
  calls += countCalls;
  return PMPI_Recv_init(buffer, count, type, from, tag, comm, request);
}
int MPI_Startall(int count, MPI_Request* requests) {
  calls += countCalls;
  return PMPI_Startall(count, requests);
}
int MPI_Waitall(int count, MPI_Request* requests, MPI_Status* statuses) {
  calls += countCalls;
  return PMPI_Waitall(count, requests, statuses);
}
int MPI_Request_free(MPI_Request* request) {
  calls += countCalls;
  return PMPI_Request_free(request);
}
int MPI_Allreduce(const void* in, void* out, int count, MPI_Datatype type,
                  MPI_Op op, MPI_Comm comm) {
  calls += countCalls;
  reductions += countCalls;
  return PMPI_Allreduce(in, out, count, type, op, comm);
}
int MPI_Barrier(MPI_Comm comm) {
  calls += countCalls;
  return PMPI_Barrier(comm);
}
int MPI_Bcast(void* buffer, int count, MPI_Datatype type, int root,
              MPI_Comm comm) {
  calls += countCalls;
  return PMPI_Bcast(buffer, count, type, root, comm);
}
int MPI_Cart_rank(MPI_Comm comm, const int* coords, int* rank) {
  calls += countCalls;
  return PMPI_Cart_rank(comm, coords, rank);
}
int MPI_Comm_rank(MPI_Comm comm, int* rank) {
  calls += countCalls;
  return PMPI_Comm_rank(comm, rank);
}
int MPI_Finalized(int* flag) {
  calls += countCalls;
  return PMPI_Finalized(flag);
}
}

int main(int argc, char** argv) {
  MPIdata::init(&argc, &argv);
  worldRank = MPIdata::get_rank();
  if (argc != 2 || MPIdata::get_nprocs() != kRanks) {
    if (worldRank == 0)
      std::cerr << "usage: probesTest <input file>, on " << kRanks
                << " ranks\n";
    MPIdata::finalize_mpi();
    return EXIT_FAILURE;
  }

  // the ranks share the GPUs of their node
  MPI_Comm node;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                      &node);
  int local = 0, devices = 0;
  MPI_Comm_rank(node, &local);
  MPI_Comm_free(&node);
  cudaErrChk(cudaGetDeviceCount(&devices));
  cudaErrChk(cudaSetDevice(local % devices));

  const std::string folder = fs::absolute("probes_work").string();
  runTests(argv[1], folder);
  if (worldRank == 0) {
    fs::remove_all(folder);
    std::cout << (failures == 0 ? "All tests passed" : "Some tests failed")
              << std::endl;
  }
  MPIdata::finalize_mpi();
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
