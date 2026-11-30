/**
 * @file probesHostTest.cpp
 * @brief Unit test of the host side of the probes.
 *
 *   split    the cells of the ranks along an axis (RankSplit), for every
 *            number of cells and of ranks that leaves the last rank a cell.
 *   plan     every rank of several decompositions (uneven ones, boxes cut at
 *            the domain, larger than a subdomain, across corners, flat axes,
 *            mixed half-widths): one owner per probe, the rank of its cell;
 *            the pieces of a box tile it, on active nodes only; each send has
 *            its receive, with the same probes in the same order; the sums
 *            that the owner adds, one per rank of the box, give the value
 *            that a loop over the cells of the global grid gives; no
 *            communication without averaging, nor when no box crosses two
 *            ranks; the sides of a box that the domain cuts; the probes of
 *            the same values.
 *   writer   the samples in the file of each probe, read byte by byte, for
 *            full, partly full and single-sample buffers, deferred or not; a
 *            restart that repeats cycles; a failed write, thrown on the main
 *            thread, the samples before it kept.
 *
 * CPU only, no MPI.
 */

#include "ProbePlan.h"
#include "ProbeWriter.h"

#include "probeReference.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <sys/resource.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {

/** Largest relative difference between two sums of the same terms in another
 *  order. */
constexpr double kRoundOff = 1e-13;
/** The random probes of each case, besides those on the faces and corners,
 *  and the seed of their positions. */
constexpr int kRandomProbes = 40;
constexpr unsigned kPositionSeed = 5;
/** The most cells along an axis of the splits tested. */
constexpr int kSplitCells = 40;
/** The longest wait for a write on the thread of the writer. */
constexpr std::chrono::seconds kWaitForWrite{10};
/** The probes of the writer, and their values in a sample. */
constexpr int kProbes = 3, kValues = 5;
constexpr int kDoubles = kProbes * kValues;
/** Their ids. */
const std::vector<int> kIds = {2, 5, 11};

int failures = 0;

void check(bool ok, const std::string& what) {
  std::cout << "Test " << (ok ? "passed" : "failed") << ": " << what << "\n";
  failures += !ok;
}

// =========================================================================
//  split
// =========================================================================

void testSplit() {
  bool tiles = true, coords = true, regular = true;
  for (int cells = 1; cells <= kSplitCells; cells++)
    for (int ranks = 1; ranks <= cells; ranks++) {
      const RankSplit split{cells, ranks};
      if (split.cellsOf(ranks - 1) < 1) // refused by the input
        continue;
      int next = 0;
      for (int coord = 0; coord < ranks; coord++) {
        tiles = tiles && split.firstCell(coord) == next;
        regular =
            regular && split.cellsOf(coord) >= 1 &&
            (coord == ranks - 1 ? split.cellsOf(coord) <= split.regularCells()
                                : split.cellsOf(coord) == split.regularCells());
        for (int c = 0; c < split.cellsOf(coord); c++)
          coords = coords && split.coordOf(next + c) == coord;
        next += split.cellsOf(coord);
      }
      tiles = tiles && next == cells;
    }
  check(tiles, "the cells of the ranks tile an axis");
  check(regular, "every rank has the same cells, the last one no more");
  check(coords, "a cell is on the rank of its coordinate");
}

// =========================================================================
//  plan
// =========================================================================

struct Case {
  const char* name;
  std::array<int, 3> cells, ranks, halfWidth;
};

/** A field on the nodes of the global grid: any numbers. */
struct GlobalField {
  std::array<int, 3> nodes;
  std::vector<double> value;
  explicit GlobalField(const std::array<int, 3>& cells)
      : nodes{cells[0] + 1, cells[1] + 1, cells[2] + 1},
        value((size_t)nodes[0] * nodes[1] * nodes[2]) {
    std::mt19937 random(11);
    std::uniform_real_distribution<double> uniform(1.0, 2.0);
    for (double& v : value)
      v = uniform(random);
  }
  double at(int i, int j, int k) const {
    return value[((size_t)i * nodes[1] + j) * nodes[2] + k];
  }
};

/** The sum of a piece, as the kernels take it, from the nodes of its rank. */
double pieceSum(const ProbePiece& piece, const ProbeGrid& grid,
                const GlobalField& field) {
  int start[3]; // the first node of the piece, global
  for (int a = 0; a < 3; a++)
    start[a] = grid.globalOf(a, piece.first[a]);
  const auto weight = [&](int a, int i) {
    return i == 0 ? piece.low[a] : i == piece.cells[a] ? piece.high[a] : 1.0;
  };
  double sum = 0.0;
  for (int i = 0; i <= piece.cells[0]; i++)
    for (int j = 0; j <= piece.cells[1]; j++)
      for (int k = 0; k <= piece.cells[2]; k++)
        sum += weight(0, i) * weight(1, j) * weight(2, k) *
               field.at(start[0] + i, start[1] + j, start[2] + k);
  return sum;
}

void testPlan(const Case& test) {
  const ProbeGrid global{test.cells, test.ranks, {0, 0, 0}, {7.3, 4.9, 2.1}};
  ProbesInput input;
  input.cycle = 1;
  input.halfWidth = test.halfWidth;
  input.positions = probePositions(global, kRandomProbes, kPositionSeed);
  const GlobalField field(test.cells);
  const std::vector<Probe> probes = locateProbes(input, global);
  const int ranks = test.ranks[0] * test.ranks[1] * test.ranks[2];

  // the plan of every rank, with its sums
  std::vector<ProbeGrid> grids;
  std::vector<ProbePlan> plans;
  std::vector<std::vector<double>> sums(ranks);
  bool ranksOk = true, activeOk = true;
  int cellsCovered = 0;
  for (int cx = 0; cx < test.ranks[0]; cx++)
    for (int cy = 0; cy < test.ranks[1]; cy++)
      for (int cz = 0; cz < test.ranks[2]; cz++) {
        ProbeGrid grid = global;
        grid.coords = {cx, cy, cz};
        ranksOk = ranksOk && grid.rank() == (int)plans.size();
        grids.push_back(grid);
        plans.push_back(planProbes(probes, grid));
        cellsCovered +=
            grid.cellCount(0) * grid.cellCount(1) * grid.cellCount(2);
      }
  ranksOk =
      ranksOk && cellsCovered == test.cells[0] * test.cells[1] * test.cells[2];
  for (int r = 0; r < ranks; r++)
    for (const int p : plans[r].pieceProbe) {
      const ProbePiece piece = pieceOf(probes[p], grids[r]);
      for (int a = 0; a < 3; a++)
        activeOk = activeOk && piece.cells[a] >= 1 && piece.first[a] >= 1 &&
                   piece.first[a] + piece.cells[a] <= grids[r].nodes(a) - 2;
      sums[r].push_back(pieceSum(piece, grids[r], field));
    }

  // one owner per probe, the rank of its cell; every cell of its box in
  // exactly one piece
  bool ownerOk = true, tiledOk = true;
  for (int p = 0; p < (int)probes.size(); p++) {
    int owners = 0, cells = 0;
    for (int r = 0; r < ranks; r++) {
      const ProbePlan& plan = plans[r];
      if (std::count(plan.owned.begin(), plan.owned.end(), p) == 1) {
        owners++;
        for (int a = 0; a < 3; a++) {
          const int offset = probes[p].cell[a] - grids[r].firstCell(a);
          ownerOk = ownerOk && offset >= 0 && offset < grids[r].cellCount(a);
        }
        ownerOk = ownerOk && probes[p].owner == r;
      }
      if (std::count(plan.pieceProbe.begin(), plan.pieceProbe.end(), p) > 0) {
        const ProbePiece piece = pieceOf(probes[p], grids[r]);
        cells += piece.cells[0] * piece.cells[1] * piece.cells[2];
      }
    }
    int expected = 1;
    for (int a = 0; a < 3; a++) {
      int axis = 0;
      for (int c = 0; c < test.cells[a]; c++)
        axis += inProbeBox(test.halfWidth[a], probes[p].cell[a], c);
      expected *= axis;
    }
    ownerOk = ownerOk && owners == 1;
    tiledOk = tiledOk && cells == expected;
  }

  // the messages: what a rank sends is what its receiver expects
  bool messagesOk = true, exchangeOk = true;
  bool crosses = false;
  for (const Probe& probe : probes)
    crosses = crosses || probe.onSeveralRanks();
  std::vector<std::vector<double>> received(ranks);
  for (int r = 0; r < ranks; r++) {
    const ProbePlan& plan = plans[r];
    exchangeOk = exchangeOk && plan.exchange == crosses;
    received[r].resize(plan.receivedOwned.size());
    size_t next = 0;
    for (const ProbeMessage& receive : plan.receives) {
      messagesOk = messagesOk && receive.first == (int)next;
      next += receive.count;
      const ProbePlan& from = plans[receive.rank];
      const auto send =
          std::find_if(from.sends.begin(), from.sends.end(),
                       [&](const ProbeMessage& m) { return m.rank == r; });
      if (send == from.sends.end() || send->count != receive.count) {
        messagesOk = false;
        continue;
      }
      for (int k = 0; k < receive.count; k++) {
        messagesOk =
            messagesOk && from.pieceProbe[send->first + k] ==
                              plan.owned[plan.receivedOwned[receive.first + k]];
        received[r][receive.first + k] = sums[receive.rank][send->first + k];
      }
    }
    messagesOk = messagesOk && next == plan.receivedOwned.size();
    for (const ProbeMessage& send : plan.sends) {
      const std::vector<ProbeMessage>& to = plans[send.rank].receives;
      messagesOk =
          messagesOk && send.rank != r &&
          std::count_if(to.begin(), to.end(), [&](const ProbeMessage& m) {
            return m.rank == r;
          }) == 1;
    }
  }

  // the values of the owners: the sum of their piece and the received ones,
  // one per rank of the box
  bool valuesOk = true, sumsOk = true;
  for (int r = 0; r < ranks; r++) {
    const ProbePlan& plan = plans[r];
    std::vector<int> count(plan.owned.size(), 0);
    for (size_t k = 0; k < plan.pieceProbe.size(); k++) {
      const int o = plan.pieceOwned[k], p = plan.pieceProbe[k];
      sumsOk = sumsOk && (o < 0 ? probes[p].owner != r : plan.owned[o] == p);
      if (o >= 0)
        count[o]++;
    }
    for (const int o : plan.receivedOwned)
      count[o]++;
    std::vector<double> totals(plan.owned.size());
    totalProbeSums(plan, sums[r].data(), received[r].data(), 1, totals.data());
    for (size_t o = 0; o < plan.owned.size(); o++) {
      const int p = plan.owned[o];
      sumsOk = sumsOk && count[o] == (int)probes[p].ranks.size();
      const double expected = probeReference(
          test.cells, global.length, test.halfWidth, input.positions[p],
          [&](int i, int j, int k) { return field.at(i, j, k); });
      valuesOk = valuesOk && std::abs(probes[p].norm * totals[o] - expected) <=
                                 kRoundOff * expected;
    }
  }

  const std::string name = std::string(" (") + test.name + ")";
  check(ranksOk && ownerOk, "one owner per probe, the rank of its cell" + name);
  check(tiledOk && activeOk,
        "the pieces tile the boxes, on active nodes" + name);
  check(messagesOk, "each send has its receive, of the same probes" + name);
  check(sumsOk && valuesOk,
        "a sum per rank of the box gives the value of the definition" + name);
  check(exchangeOk && (input.averages() || !crosses),
        std::string("the ranks ") + (crosses ? "" : "do not ") + "communicate" +
            name);
}

void testPlans() {
  const Case cases[] = {
      {"CIC, 1 rank", {10, 6, 5}, {1, 1, 1}, {0, 0, 0}},
      {"CIC, 10 cells over 4 ranks", {10, 6, 5}, {4, 2, 2}, {0, 0, 0}},
      {"average, 1 rank", {10, 6, 5}, {1, 1, 1}, {2, 1, 1}},
      {"average, 10 cells over 4 ranks", {10, 6, 5}, {4, 2, 2}, {1, 1, 1}},
      {"boxes larger than a subdomain", {12, 8, 6}, {6, 4, 3}, {5, 3, 2}},
      {"boxes larger than the domain",
       {7, 6, 5},
       {2, 2, 2},
       {50, 2000000000, 9}},
      {"2 2 0", {10, 8, 6}, {2, 2, 2}, {2, 2, 0}},
      {"0 0 3", {6, 6, 12}, {2, 1, 4}, {0, 0, 3}},
      {"flat y, average", {16, 1, 12}, {4, 1, 2}, {2, 2, 2}},
      {"flat z, CIC", {16, 12, 1}, {4, 2, 1}, {0, 0, 0}},
  };
  for (const Case& test : cases)
    testPlan(test);

  // averaging inside the subdomains: no communication
  ProbesInput input;
  input.cycle = 1;
  input.halfWidth = {1, 1, 1};
  input.positions = {{2.5, 2.5, 2.5}, {7.5, 2.5, 7.5}};
  const ProbeGrid grid{{10, 10, 10}, {2, 2, 2}, {0, 0, 0}, {10, 10, 10}};
  check(!planProbes(locateProbes(input, grid), grid).exchange,
        "no communication when no box crosses two subdomains");
  // the point a value is at: the position on a CIC axis, else the middle of
  // the box, cut or not
  input.halfWidth = {0, 2, 2};
  input.positions = {{3.2, 0.4, 5.7}};
  const Probe probe = locateProbes(input, grid)[0];
  check(probe.sampledAt[0] == 3.2 && probe.sampledAt[1] == 1.5 &&
            probe.sampledAt[2] == 5.5 && probe.cell[1] == 0 &&
            probe.boxCells[1] == 3 && probe.boxCells[2] == 5,
        "sampledAt: the position, the middle of a cut box and of a whole one");
  using Sides = std::array<bool, 2>;
  check(probe.cut[0] == Sides{false, false} &&
            probe.cut[1] == Sides{true, false} &&
            probe.cut[2] == Sides{false, false} && probe.cutAtDomain() &&
            probe.averaged == std::array<bool, 3>{false, true, true},
        "the sides of a box that the domain cuts, none on a CIC axis");
  input.positions = {{9.9, 9.9, 9.9}};
  const Probe corner = locateProbes(input, grid)[0];
  input.positions = {{3.2, 5.0, 5.7}};
  check(corner.cut[1] == Sides{false, true} &&
            corner.cut[2] == Sides{false, true} &&
            !locateProbes(input, grid)[0].cutAtDomain(),
        "the upper sides of a box at the corner; none inside the domain");
  // CIC along x: the same x; averaged along y and z: the same cell
  input.positions = {{3.2, 0.4, 5.7}, {3.2, 0.9, 5.1}, {3.3, 0.4, 5.7},
                     {3.2, 1.4, 5.7}, {3.3, 0.1, 5.9}, {3.2, 0.4, 5.7}};
  check(firstOfSameValues(locateProbes(input, grid)) ==
            std::vector<int>{0, 0, 2, 3, 2, 0},
        "the probes of the same values: the same position, or cell if "
        "averaged");
}

// =========================================================================
//  writer
// =========================================================================

/** Value v of sample `cycle`: any number that tells them apart. */
double sampleValue(int cycle, int v) { return 1000.0 * cycle + v + 0.25; }

void addSamples(ProbeWriter& writer, int first, int end) {
  for (int cycle = first; cycle < end; cycle++) {
    double data[kDoubles];
    for (int v = 0; v < kDoubles; v++)
      data[v] = sampleValue(cycle, v);
    writer.add(cycle, 0.5 * cycle, data);
  }
}

/** The file of probe p of the writer whose files start with stem, without
 *  its extension. */
std::string probeFile(const std::string& stem, int p) {
  return stem + "_" + std::to_string(kIds[p]);
}

/** Opens the file of every probe. */
void openFiles(ProbeWriter& writer, const std::string& stem,
               const std::string& json, bool isRestart, int firstCycle) {
  for (int p = 0; p < kProbes; p++)
    writer.open(p, probeFile(stem, p), json, isRestart, firstCycle);
}

/** Whether the records of the file of each probe are its samples of cycles
 *  [0, end), read at the offsets of their format: magic, cycle, time, probe,
 *  values, bytes, then the data. */
bool holdsSamples(const std::string& stem, int end) {
  const size_t record = 32 + 8 * kValues;
  for (int p = 0; p < kProbes; p++) {
    const std::string file = readTextFile(probeFile(stem, p) + ".bin");
    if (file.size() != record * end)
      return false;
    for (int cycle = 0; cycle < end; cycle++) {
      const char* at = file.data() + record * cycle;
      std::int32_t writtenCycle;
      std::uint32_t probe, values;
      double time, data[kValues];
      std::uint64_t bytes;
      std::memcpy(&writtenCycle, at + 4, 4);
      std::memcpy(&time, at + 8, 8);
      std::memcpy(&probe, at + 16, 4);
      std::memcpy(&values, at + 20, 4);
      std::memcpy(&bytes, at + 24, 8);
      std::memcpy(data, at + 32, sizeof(data));
      if (std::memcmp(at, "PRB1", 4) != 0 || writtenCycle != cycle ||
          time != 0.5 * cycle || (int)probe != kIds[p] || values != kValues ||
          bytes != record)
        return false;
      for (int v = 0; v < kValues; v++)
        if (data[v] != sampleValue(cycle, p * kValues + v))
          return false;
    }
  }
  return true;
}

void testWriter(const fs::path& dir) {
  const std::string json = "{}";
  struct Setup {
    const char* name;
    bool async;
    size_t bytes;
  };
  const size_t sample = kDoubles * sizeof(double);
  int number = 0;
  for (const Setup& setup :
       {Setup{"deferred, 4 samples in a buffer", true, 4 * sample + 8},
        Setup{"deferred, one sample in a buffer", true, 1},
        Setup{"deferred, never full", true, 1 << 20},
        Setup{"not deferred", false, 4 * sample}}) {
    const std::string stem = (dir / ("w" + std::to_string(number++))).string();
    const std::string name = std::string(" (") + setup.name + ")";
    {
      ProbeWriter writer(setup.async, kIds, kValues, setup.bytes);
      openFiles(writer, stem, json, false, 0);
      addSamples(writer, 0, 10);
      writer.flush();
      check(holdsSamples(stem, 10), "samples written, a file per probe" + name);
      addSamples(writer, 10, 13);
      writer.flush();
      writer.flush(); // nothing left
    }
    check(holdsSamples(stem, 13), "samples appended" + name);
    // a restart from cycle 7 writes cycles 7 to 19 again
    ProbeWriter restart(setup.async, kIds, kValues, setup.bytes);
    openFiles(restart, stem, json, true, 7);
    check(holdsSamples(stem, 7), "a restart cuts the repeated cycles" + name);
    addSamples(restart, 7, 20);
    restart.flush();
    check(holdsSamples(stem, 20),
          "a restart continues, no gap, no repeated cycle" + name);
  }

  // samples not flushed are lost with the writer, those of a full buffer are
  // written
  const std::string stem = (dir / "unflushed").string();
  {
    ProbeWriter writer(true, kIds, kValues, 4 * sample);
    openFiles(writer, stem, json, false, 0);
    addSamples(writer, 0, 6);
  }
  check(holdsSamples(stem, 4),
        "a full buffer is written without a flush, also as the writer ends");

  // a sample of the age to write is in the file soon, without a flush nor a
  // full buffer
  const std::string oldStem = (dir / "old").string();
  ProbeWriter writer(true, kIds, kValues, 1 << 20, 0.0);
  openFiles(writer, oldStem, json, false, 0);
  addSamples(writer, 0, 1);
  const auto start = std::chrono::steady_clock::now();
  while (!holdsSamples(oldStem, 1) &&
         std::chrono::steady_clock::now() - start < kWaitForWrite)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  check(holdsSamples(oldStem, 1),
        "an old sample is written without a flush nor a full buffer");
}

/** A write that cannot grow a file (a full disk): the error reaches the
 *  main thread, and the files hold the samples before. */
void testFailedWrite(const fs::path& dir, bool async) {
  const size_t sample = kDoubles * sizeof(double);
  const std::string stem =
      (dir / (async ? "failed_async" : "failed_sync")).string();
  auto writer = std::make_unique<ProbeWriter>(async, kIds, kValues, 2 * sample);
  openFiles(*writer, stem, "{}", false, 0);
  addSamples(*writer, 0, 4);
  writer->flush();
  struct rlimit before;
  getrlimit(RLIMIT_FSIZE, &before);
  std::signal(SIGXFSZ, SIG_IGN);
  struct rlimit limit = before;
  // of a file: a part of the next record
  limit.rlim_cur = 4 * (32 + kValues * sizeof(double)) + 40;
  setrlimit(RLIMIT_FSIZE, &limit);
  std::string error;
  try {
    addSamples(*writer, 4, 8);
    writer->flush();
  } catch (const std::exception& e) {
    error = e.what();
  }
  // its thread ends the writes still queued, which fail too, before the
  // limit goes
  writer.reset();
  setrlimit(RLIMIT_FSIZE, &before);
  check(error.find("cannot write") != std::string::npos &&
            (!async || error.find("probe samples of cycles 4 to 5") !=
                           std::string::npos) &&
            holdsSamples(stem, 4),
        std::string("a failed write stops the run, the samples before kept (") +
            (async ? "deferred: " : "not deferred: ") + error + ")");
}

} // namespace

int main() {
  const fs::path dir =
      fs::temp_directory_path() / ("probesHostTest" + std::to_string(getpid()));
  fs::create_directories(dir);
  testSplit();
  testPlans();
  testWriter(dir);
  testFailedWrite(dir, true);
  testFailedWrite(dir, false);
  fs::remove_all(dir);
  std::cout << (failures == 0 ? "All tests passed" : "Some tests failed")
            << std::endl;
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
