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
 *   moving   a trajectory, at and between its points, with its velocity; an
 *            orbit: its radii, its period, its energy, angular momentum and
 *            inclination, Kepler's equation and the velocity at every time,
 *            up to an eccentricity of 0.99, the speed-up and the angles;
 *            probes that move through faces, edges and corners of the
 *            subdomains, and out of the domain, one of them on an orbit: at
 *            every time the same holds as for stationary ones, with one
 *            rank that owns them all; a probe comes back
 *            through a periodic face, also from next to a multiple of the
 *            length of the axis, and has no box outside another; the plans
 *            change only when a box comes to other ranks.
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
/** The moving probes of a case, the points of their trajectories, a unit of
 *  time apart, and the samples per unit of time. */
constexpr int kMovingProbes = 30, kMovingPoints = 6, kMovingSteps = 40;
/** The most lengths of a periodic axis that a probe is away from the domain,
 *  and the doubles on each side of such a multiple that it is at. */
constexpr int kPeriodicLengths = 60, kNextDoubles = 4;
/** The times of a revolution at which an orbit is checked; the largest
 *  relative error of its exact quantities; the step of the slope of the
 *  position, as a part of the revolution, and the largest difference of the
 *  velocity from that slope, over the speed at the periapsis. */
constexpr int kOrbitTimes = 200;
constexpr double kOrbitRoundOff = 1e-9;
constexpr double kSlopeStep = 1e-6, kSlopeError = 1e-3;
/** An orbit that is nearly a parabola; the times from its periapsis at which
 *  it is checked, 10^-k of a revolution with k from the first to the second
 *  number; the largest relative error of Kepler's equation there. */
constexpr double kThinOrbit = 0.999999;
constexpr int kThinPowers[2] = {3, 12};
constexpr double kThinError = 1e-6;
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
  std::array<bool, 3> periodic = {false, false, false}; // for moving probes
};

/** The grid of a case, on its first rank. */
ProbeGrid gridOf(const Case& test) {
  return {test.cells, test.ranks, {0, 0, 0}, {7.3, 4.9, 2.1}, test.periodic};
}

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

/** What must hold for the plans of every rank of a decomposition. */
struct PlanChecks {
  bool owner = true, tiled = true, messages = true, values = true,
       exchange = true;
  /** Whether a rank other than its owner has cells of the box of a probe. */
  bool crosses = false;
  std::vector<Probe> probes;
  std::vector<ProbePlan> plans; // of each rank
};

/** Plans the probes of input at a time on every rank of the decomposition
 *  of global, and gives each owner the sums of field that the others would
 *  send. */
PlanChecks checkPlans(const ProbesInput& input, const ProbeGrid& global,
                      const GlobalField& field, double time = 0.0) {
  PlanChecks result;
  std::vector<Probe>& probes = result.probes;
  std::vector<ProbePlan>& plans = result.plans;
  probes = locateProbes(input, global, time);
  const int ranks = global.ranks[0] * global.ranks[1] * global.ranks[2];

  // the plan of every rank, with its sums
  std::vector<ProbeGrid> grids;
  std::vector<std::vector<double>> sums(ranks);
  bool ranksOk = true, activeOk = true;
  int cellsCovered = 0;
  for (int cx = 0; cx < global.ranks[0]; cx++)
    for (int cy = 0; cy < global.ranks[1]; cy++)
      for (int cz = 0; cz < global.ranks[2]; cz++) {
        ProbeGrid grid = global;
        grid.coords = {cx, cy, cz};
        ranksOk = ranksOk && grid.rank() == (int)plans.size();
        grids.push_back(grid);
        plans.push_back(planProbes(probes, grid));
        cellsCovered +=
            grid.cellCount(0) * grid.cellCount(1) * grid.cellCount(2);
      }
  ranksOk = ranksOk &&
            cellsCovered == global.cells[0] * global.cells[1] * global.cells[2];
  for (int r = 0; r < ranks; r++)
    for (const int p : plans[r].pieceProbe) {
      const ProbePiece piece = pieceOf(probes[p], grids[r]);
      for (int a = 0; a < 3; a++)
        activeOk = activeOk && piece.cells[a] >= 1 && piece.first[a] >= 1 &&
                   piece.first[a] + piece.cells[a] <= grids[r].nodes(a) - 2;
      sums[r].push_back(pieceSum(piece, grids[r], field));
    }

  // one owner per probe: the rank of its cell, or that of the moving ones;
  // every cell of its box in exactly one piece
  bool ownerOk = true, tiledOk = true;
  for (int p = 0; p < (int)probes.size(); p++) {
    int owners = 0, cells = 0;
    for (int r = 0; r < ranks; r++) {
      const ProbePlan& plan = plans[r];
      if (std::count(plan.owned.begin(), plan.owned.end(), p) == 1) {
        owners++;
        for (int a = 0; !input.moving && a < 3; a++) {
          const int offset = probes[p].cell[a] - grids[r].firstCell(a);
          ownerOk = ownerOk && offset >= 0 && offset < grids[r].cellCount(a);
        }
        ownerOk = ownerOk && probes[p].owner == r &&
                  (!input.moving || r == kMovingProbeOwner);
      }
      if (std::count(plan.pieceProbe.begin(), plan.pieceProbe.end(), p) > 0) {
        const ProbePiece piece = pieceOf(probes[p], grids[r]);
        cells += piece.cells[0] * piece.cells[1] * piece.cells[2];
      }
    }
    int expected = probes[p].inDomain(); // no cell outside the domain
    for (int a = 0; a < 3; a++) {
      int axis = 0;
      for (int c = 0; c < global.cells[a]; c++)
        axis += inProbeBox(input.halfWidth[a], probes[p].cell[a], c);
      expected *= axis;
    }
    ownerOk = ownerOk && owners == 1;
    tiledOk = tiledOk && cells == expected && probes[p].cells() == expected;
  }

  // the messages: what a rank sends is what its receiver expects
  bool messagesOk = true, exchangeOk = true;
  for (const Probe& probe : probes)
    for (const int r : probe.ranks)
      result.crosses = result.crosses || r != probe.owner;
  std::vector<std::vector<double>> received(ranks);
  for (int r = 0; r < ranks; r++) {
    const ProbePlan& plan = plans[r];
    exchangeOk = exchangeOk && plan.exchange == result.crosses;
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
      const Probe& probe = probes[plan.owned[o]];
      sumsOk = sumsOk && count[o] == (int)probe.ranks.size();
      if (!probe.inDomain()) {
        valuesOk = valuesOk && totals[o] == 0.0;
        continue;
      }
      const double expected = probeReference(
          global.cells, global.length, input.halfWidth, probe.position,
          [&](int i, int j, int k) { return field.at(i, j, k); });
      valuesOk = valuesOk && std::abs(probe.norm * totals[o] - expected) <=
                                 kRoundOff * expected;
    }
  }

  result.owner = ranksOk && ownerOk;
  result.tiled = tiledOk && activeOk;
  result.messages = messagesOk;
  result.values = sumsOk && valuesOk;
  result.exchange = exchangeOk;
  return result;
}

void testPlan(const Case& test) {
  const ProbeGrid global = gridOf(test);
  ProbesInput input;
  input.cycle = 1;
  input.halfWidth = test.halfWidth;
  input.positions = probePositions(global, kRandomProbes, kPositionSeed);
  const PlanChecks plans = checkPlans(input, global, GlobalField(test.cells));
  const std::string name = std::string(" (") + test.name + ")";
  check(plans.owner, "one owner per probe, the rank of its cell" + name);
  check(plans.tiled, "the pieces tile the boxes, on active nodes" + name);
  check(plans.messages, "each send has its receive, of the same probes" + name);
  check(plans.values,
        "a sum per rank of the box gives the value of the definition" + name);
  check(plans.exchange && (input.averages() || !plans.crosses),
        std::string("the ranks ") + (plans.crosses ? "" : "do not ") +
            "communicate" + name);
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
//  moving
// =========================================================================

void testTrajectory() {
  using Point = std::array<double, 3>;
  ProbeTrajectory trajectory;
  trajectory.time = {1.0, 2.0, 4.0};
  trajectory.position = {{0.1, 0.2, 0.3}, {0.5, 0.2, 1.3}, {0.5, 1.2, 0.3}};
  check(trajectory.at(1.0).position == trajectory.position[0] &&
            trajectory.at(2.0).position == trajectory.position[1] &&
            trajectory.at(4.0).position == trajectory.position[2],
        "a trajectory is at its points, to the last bit");
  check(trajectory.at(-3.0).position == trajectory.position.front() &&
            trajectory.at(9.0).position == trajectory.position.back() &&
            trajectory.at(-3.0).velocity == Point{} &&
            trajectory.at(4.0).velocity == Point{},
        "at the first point before them, at the last one after them, at rest");
  const ProbeState between = trajectory.at(3.0);
  check(between.position[0] == 0.5 &&
            std::abs(between.position[1] - 0.7) <= kRoundOff &&
            std::abs(between.position[2] - 0.8) <= kRoundOff &&
            between.velocity == Point{0.0, 0.5, -0.5} &&
            trajectory.at(2.0).velocity == between.velocity,
        "on the line between two points, with its velocity");
  trajectory.time = {5.0};
  trajectory.position = {{1.0, 2.0, 3.0}};
  check(trajectory.at(0.0).position == Point{1.0, 2.0, 3.0} &&
            trajectory.at(7.0).position == Point{1.0, 2.0, 3.0},
        "a trajectory of one point stays there");
}

/** An orbit against what the two-body problem keeps, and against Kepler's
 *  equation with the eccentric anomaly taken from the position and the
 *  velocity. */
void testOrbit() {
  using Vector = std::array<double, 3>;
  const auto dot = [](const Vector& a, const Vector& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  };
  const auto cross = [](const Vector& a, const Vector& b) {
    return Vector{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                  a[0] * b[1] - a[1] * b[0]};
  };
  const auto minus = [](const Vector& a, const Vector& b) {
    return Vector{a[0] - b[0], a[1] - b[1], a[2] - b[2]};
  };
  const auto length = [&](const Vector& a) { return std::sqrt(dot(a, a)); };
  const double degree = M_PI / 180.0;
  // how far Kepler's equation is from holding at a time since the
  // periapsis, with the eccentric anomaly of the position and the velocity
  const auto keplerError = [&](const ProbeOrbit& orbit, double since) {
    const ProbeState state = orbit.at(orbit.periapsisTime + since);
    const Vector r = minus(state.position, orbit.centre);
    const double a = orbit.semiMajorAxis(), e = orbit.eccentricity();
    const double E =
        std::atan2(dot(r, state.velocity) / (e * std::sqrt(orbit.mu * a)),
                   (1.0 - length(r) / a) / e);
    return std::abs(std::remainder(
        E - e * std::sin(E) - 2.0 * M_PI * since / orbit.period(), 2.0 * M_PI));
  };

  bool radii = true, back = true, kept = true, kepler = true, slope = true,
       faster = true;
  for (const double e : {0.0, 0.149, 0.646, 0.9, 0.99}) {
    ProbeOrbit orbit;
    orbit.mu = 2.26e-7;
    orbit.centre = {32.0, 30.0, 28.0};
    orbit.periapsis = 12.0;
    orbit.apoapsis = orbit.periapsis * (1.0 + e) / (1.0 - e);
    orbit.inclination = 63.0;
    orbit.node = 200.0;
    orbit.periapsisArgument = 75.0;
    orbit.periapsisTime = 1.0e4;
    const double a = orbit.semiMajorAxis(), period = orbit.period();
    const double speed = std::sqrt(orbit.mu / a * (1.0 + e) / (1.0 - e));
    const auto from = [&](double time) {
      return minus(orbit.at(time).position, orbit.centre);
    };
    const Vector near = from(orbit.periapsisTime);
    const Vector far = from(orbit.periapsisTime + 0.5 * period);
    radii = radii &&
            std::abs(length(near) - orbit.periapsis) <= kOrbitRoundOff * a &&
            std::abs(length(far) - orbit.apoapsis) <= kOrbitRoundOff * a &&
            std::abs(dot(near, far) + orbit.periapsis * orbit.apoapsis) <=
                kOrbitRoundOff * a * a &&
            std::abs(orbit.eccentricity() - e) <= kOrbitRoundOff;

    ProbeOrbit fast = orbit;
    fast.speedup = 7.0;
    for (int k = 0; k < kOrbitTimes; k++) {
      // from before the periapsis to after it
      const double since = ((k + 0.37) / kOrbitTimes - 0.4) * period;
      const double time = orbit.periapsisTime + since;
      const ProbeState state = orbit.at(time);
      const Vector r = minus(state.position, orbit.centre);
      const Vector& v = state.velocity;
      const Vector h = cross(r, v);
      back =
          back && length(minus(from(time + period), r)) <= kOrbitRoundOff * a;
      kept = kept &&
             std::abs(0.5 * dot(v, v) - orbit.mu / length(r) +
                      orbit.mu / (2.0 * a)) <= kOrbitRoundOff * orbit.mu / a &&
             std::abs(length(h) - std::sqrt(orbit.mu * a * (1.0 - e * e))) <=
                 kOrbitRoundOff * length(h) &&
             std::abs(h[2] / length(h) -
                      std::cos(orbit.inclination * degree)) <= kOrbitRoundOff;
      kepler =
          kepler && (e == 0.0 || keplerError(orbit, since) <= kOrbitRoundOff);
      const double step = kSlopeStep * period;
      const Vector moved = minus(from(time + step), from(time - step));
      for (int axis = 0; axis < 3; axis++)
        slope = slope && std::abs(moved[axis] / (2.0 * step) - v[axis]) <=
                             kSlopeError * speed;
      const ProbeState sped = fast.at(orbit.periapsisTime + since / 7.0);
      faster =
          faster &&
          length(minus(sped.position, state.position)) <= kOrbitRoundOff * a &&
          length(minus(sped.velocity, v)) <= kOrbitRoundOff * speed;
    }
  }
  check(radii, "an orbit: its periapsis and apoapsis, opposite each other");
  check(back, "after a revolution the probe is back");
  check(kept, "energy, angular momentum and inclination, at every time");
  check(kepler, "Kepler's equation at every time, up to an eccentricity of "
                "0.99");
  // nearly a parabola, next to its periapsis: the most Newton steps
  ProbeOrbit thin;
  thin.mu = 1.0;
  thin.periapsis = 1.0;
  thin.apoapsis = (1.0 + kThinOrbit) / (1.0 - kThinOrbit);
  bool thinOk = true;
  for (int power = kThinPowers[0]; power <= kThinPowers[1]; power++)
    for (const double side : {-1.0, 1.0}) {
      const double since = side * std::pow(10.0, -power) * thin.period();
      thinOk = thinOk && keplerError(thin, since) <=
                             kThinError * 2.0 * M_PI * std::pow(10.0, -power);
    }
  check(thinOk, "and next to the periapsis of an orbit that is nearly a "
                "parabola");
  check(slope, "the velocity is the slope of the position");
  check(faster, "sped up: the same ellipse in less time, with the velocity of "
                "the orbit");

  // the angles: a polar orbit has its periapsis at the longitude of the node
  // and the latitude of the argument, and goes north there; without
  // inclination it stays in the plane z of the centre, from +x towards +y
  ProbeOrbit polar;
  polar.mu = 1.0;
  polar.periapsis = 2.0;
  polar.apoapsis = 3.0;
  polar.inclination = 90.0;
  polar.node = 30.0;
  polar.periapsisArgument = 40.0;
  const ProbeState start = polar.at(0.0);
  const Vector expected = {
      2.0 * std::cos(30.0 * degree) * std::cos(40.0 * degree),
      2.0 * std::sin(30.0 * degree) * std::cos(40.0 * degree),
      2.0 * std::sin(40.0 * degree)};
  ProbeOrbit flat = polar;
  flat.inclination = 0.0;
  const ProbeState level = flat.at(0.3 * flat.period());
  check(length(minus(start.position, expected)) <= kOrbitRoundOff &&
            start.velocity[2] > 0.0 && level.position[2] == 0.0 &&
            cross(level.position, level.velocity)[2] > 0.0,
        "the angles of an orbit: node, argument of the periapsis, "
        "inclination");
}

/** Whether two plans have the same probes, pieces and messages. */
bool samePlan(const ProbePlan& a, const ProbePlan& b) {
  const auto sameMessages = [](const std::vector<ProbeMessage>& x,
                               const std::vector<ProbeMessage>& y) {
    return std::equal(x.begin(), x.end(), y.begin(), y.end(),
                      [](const ProbeMessage& m, const ProbeMessage& n) {
                        return m.rank == n.rank && m.first == n.first &&
                               m.count == n.count;
                      });
  };
  return a.owned == b.owned && a.pieceProbe == b.pieceProbe &&
         a.pieceOwned == b.pieceOwned && a.receivedOwned == b.receivedOwned &&
         a.exchange == b.exchange && sameMessages(a.sends, b.sends) &&
         sameMessages(a.receives, b.receives);
}

/** Probes that go from one of the positions of the stationary tests to
 *  another, on the faces and corners of the domain and of the subdomains
 *  too; every third one goes beyond the domain; the first one is on an
 *  orbit. */
void testMoving(const Case& test) {
  const ProbeGrid global = gridOf(test);
  const GlobalField field(test.cells);
  const std::vector<std::array<double, 3>> places =
      probePositions(global, kRandomProbes, kPositionSeed);
  ProbesInput input;
  input.moving = true;
  input.cycle = 1;
  input.halfWidth = test.halfWidth;
  input.trajectories.resize(kMovingProbes);
  for (int p = 0; p < kMovingProbes; p++)
    for (int point = 0; point < kMovingPoints; point++) {
      const std::array<double, 3> x =
          places[(7 * p + 5 * point) % places.size()];
      input.trajectories[p].time.push_back(point);
      input.trajectories[p].position.push_back(
          p % 3 == 2 ? beyondDomain(global, x) : x);
    }
  input.trajectories[0] = ProbeTrajectory();
  input.trajectories[0].orbit =
      domainOrbit<ProbeOrbit>(global, kMovingPoints - 1);

  PlanChecks all, before;
  bool placeOk = true, samePlans = true;
  int moves = 0, outside = 0, back = 0;
  const int steps = (kMovingPoints - 1) * kMovingSteps;
  for (int step = 0; step <= steps; step++) {
    const double time = (double)step / kMovingSteps;
    PlanChecks now = checkPlans(input, global, field, time);
    all.owner = all.owner && now.owner;
    all.tiled = all.tiled && now.tiled;
    all.messages = all.messages && now.messages;
    all.values = all.values && now.values;
    all.exchange = all.exchange && now.exchange;
    all.crosses = all.crosses || now.crosses;

    // where the probes are: on their trajectories, a whole number of
    // lengths away along a periodic axis
    for (int p = 0; p < kMovingProbes; p++) {
      const Probe& probe = now.probes[p];
      const std::array<double, 3> at = input.trajectories[p].at(time).position;
      bool inDomain = true, moved = false;
      for (int a = 0; a < 3; a++) {
        const double length = global.length[a];
        const double lengths = (at[a] - probe.position[a]) / length;
        placeOk =
            placeOk &&
            (global.periodic[a]
                 ? std::abs(lengths - std::round(lengths)) <= kRoundOff &&
                       probe.position[a] >= 0.0 && probe.position[a] <= length
                 : probe.position[a] == at[a]);
        moved = moved || probe.position[a] != at[a];
        inDomain = inDomain &&
                   (global.periodic[a] || (at[a] >= 0.0 && at[a] <= length));
      }
      placeOk = placeOk && probe.inDomain() == inDomain;
      outside += !inDomain;
      back += inDomain && moved;
    }

    // the same ranks of every box: the same plan on every rank
    if (step > 0) {
      const bool sameRanks = onSameRanks(now.probes, before.probes);
      moves += !sameRanks;
      for (size_t r = 0; sameRanks && r < now.plans.size(); r++)
        samePlans = samePlans && samePlan(now.plans[r], before.plans[r]);
    }
    before = std::move(now);
  }

  const bool periodic =
      global.periodic[0] || global.periodic[1] || global.periodic[2];
  const bool open =
      !global.periodic[0] || !global.periodic[1] || !global.periodic[2];
  const std::string name = std::string(" (") + test.name + ")";
  check(all.owner, "one rank owns the moving probes, wherever they are" + name);
  check(all.tiled && all.messages,
        "the pieces tile the boxes, each send has its receive" + name);
  check(all.values && all.exchange,
        "the owner gets the value of the definition where the probe is" + name);
  check(placeOk && (outside > 0) == open && (back > 0) == periodic,
        "back through a periodic face, no box outside another: " +
            std::to_string(back) + " back, " + std::to_string(outside) +
            " outside" + name);
  check(samePlans && moves > 0,
        "the plans change only when a box comes to other ranks: at " +
            std::to_string(moves) + " of " + std::to_string(steps) + " steps" +
            name);
}

/** A probe at and next to the multiples of the length of each axis, all
 *  periodic: it is in the domain, where a rounded remainder could have it
 *  just below 0. */
void testPeriodicFaces() {
  ProbeGrid grid = gridOf({"", {10, 6, 5}, {2, 2, 1}, {0, 0, 0}});
  grid.periodic = {true, true, true};
  ProbesInput input;
  input.moving = true;
  input.cycle = 1;
  input.trajectories.resize(1);
  input.trajectories[0].time = {0.0};
  bool inDomain = true;
  for (int lengths = -kPeriodicLengths; lengths <= kPeriodicLengths; lengths++)
    for (int a = 0; a < 3; a++) {
      double x = lengths * grid.length[a];
      for (int next = 0; next < kNextDoubles; next++)
        x = std::nextafter(x, -HUGE_VAL);
      for (int next = -kNextDoubles; next <= kNextDoubles; next++) {
        std::array<double, 3> at = {1.0, 1.0, 1.0};
        at[a] = x;
        input.trajectories[0].position = {at};
        const Probe probe = locateProbes(input, grid)[0];
        inDomain = inDomain && probe.inDomain() && probe.position[a] >= 0.0 &&
                   probe.position[a] <= grid.length[a];
        x = std::nextafter(x, HUGE_VAL);
      }
    }
  check(inDomain, "a probe next to a multiple of the length of a periodic "
                  "axis is in the domain");
  // a position that is no number is nowhere: outside, on any axis
  bool nowhere = true;
  for (const bool periodic : {true, false})
    for (const double x : {std::nan(""), HUGE_VAL, -HUGE_VAL}) {
      grid.periodic = {periodic, periodic, periodic};
      input.trajectories[0].position = {{1.0, x, 1.0}};
      nowhere = nowhere && !locateProbes(input, grid)[0].inDomain();
    }
  check(nowhere, "a probe whose position is no number is outside the domain");
}

void testMovingPlans() {
  testTrajectory();
  testOrbit();
  testPeriodicFaces();
  const Case cases[] = {
      {"CIC, 1 rank", {10, 6, 5}, {1, 1, 1}, {0, 0, 0}},
      {"CIC, 4x2x2", {10, 6, 5}, {4, 2, 2}, {0, 0, 0}},
      {"average, 4x2x2, periodic x and z",
       {10, 6, 5},
       {4, 2, 2},
       {1, 1, 1},
       {true, false, true}},
      {"boxes larger than a subdomain, periodic",
       {12, 8, 6},
       {6, 4, 3},
       {5, 3, 2},
       {true, true, true}},
      {"2 2 0, 2x2x2", {10, 8, 6}, {2, 2, 2}, {2, 2, 0}},
  };
  for (const Case& test : cases)
    testMoving(test);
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
  testMovingPlans();
  testWriter(dir);
  testFailedWrite(dir, true);
  testFailedWrite(dir, false);
  fs::remove_all(dir);
  std::cout << (failures == 0 ? "All tests passed" : "Some tests failed")
            << std::endl;
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
