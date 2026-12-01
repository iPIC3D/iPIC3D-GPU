/**
 * @file ProbePlan.cpp
 * @brief The cells, weights, boxes and ranks of the probes (ProbePlan.h).
 */

#include "ProbePlan.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <utility>

bool ProbeGrid::wrap(std::array<double, 3>& x) const {
  bool inDomain = true;
  for (int a = 0; a < 3; a++) {
    if (periodic[a]) {
      // the remainder is exact: x - L floor(x / L) rounds, to below 0 next to
      // some multiples of the length, which would be outside
      x[a] = std::fmod(x[a], length[a]);
      if (x[a] < 0.0)
        x[a] += length[a];
    }
    inDomain = inDomain && holds(a, x[a]);
  }
  return inDomain;
}

std::vector<Probe> locateProbes(const ProbesInput& input, const ProbeGrid& grid,
                                double time) {
  std::vector<Probe> probes;
  for (std::size_t p = 0; p < input.count(); p++) {
    Probe probe{};
    if (input.moving) {
      const ProbeState state = input.trajectories[p].at(time);
      probe.position = state.position;
      probe.velocity = state.velocity;
    } else {
      probe.position = input.positions[p];
    }
    probe.norm = 1.0;
    probe.owner = kMovingProbeOwner; // of a stationary one: set below
    // a trajectory can leave the domain: back in through a periodic face,
    // and through any other without a cell, a box or a rank
    const bool inDomain = !input.moving || grid.wrap(probe.position);
    probe.sampledAt = probe.position;
    if (!inDomain) {
      probes.push_back(std::move(probe));
      continue;
    }
    int firstRank[3], lastRank[3], ownerCoords[3]; // of the box, per axis
    for (int a = 0; a < 3; a++) {
      const int last = grid.cells[a] - 1;
      const double x = probe.position[a] / grid.spacing(a);
      // the upper face of the domain belongs to the last cell
      const int cell = std::clamp((int)std::floor(x), 0, last);
      const int width = input.halfWidth[a];
      const bool averaged = width > 0;
      // without overflow, for any width
      const int first = cell - std::min(width, cell);
      const int end = cell + std::min(width, last - cell) + 1;
      probe.cell[a] = cell;
      probe.xi[a] = std::clamp(x - cell, 0.0, 1.0);
      probe.averaged[a] = averaged;
      probe.boxFirst[a] = first;
      probe.boxCells[a] = end - first;
      probe.cut[a] = {cell < width, last - cell < width};
      if (averaged) {
        probe.sampledAt[a] = 0.5 * (first + end) * grid.spacing(a);
        probe.norm /= end - first;
      }
      const RankSplit split = grid.split(a);
      ownerCoords[a] = split.coordOf(cell);
      firstRank[a] = split.coordOf(first);
      lastRank[a] = split.coordOf(end - 1);
    }
    if (!input.moving)
      probe.owner = grid.rankOf(ownerCoords[0], ownerCoords[1], ownerCoords[2]);
    // row-major: increasing ranks
    for (int cx = firstRank[0]; cx <= lastRank[0]; cx++)
      for (int cy = firstRank[1]; cy <= lastRank[1]; cy++)
        for (int cz = firstRank[2]; cz <= lastRank[2]; cz++)
          probe.ranks.push_back(grid.rankOf(cx, cy, cz));
    probes.push_back(std::move(probe));
  }
  return probes;
}

std::vector<int> firstOfSameValues(const std::vector<Probe>& probes) {
  std::vector<int> first(probes.size());
  std::map<std::array<double, 3>, int> firstAt;
  for (int p = 0; p < (int)probes.size(); p++) {
    std::array<double, 3> at;
    for (int a = 0; a < 3; a++)
      at[a] = probes[p].averaged[a] ? probes[p].cell[a] : probes[p].position[a];
    first[p] = firstAt.emplace(at, p).first->second;
  }
  return first;
}

ProbePiece pieceOf(const Probe& probe, const ProbeGrid& grid) {
  ProbePiece piece;
  for (int a = 0; a < 3; a++) {
    // the cells of the box on this rank
    const int first = std::max(probe.boxFirst[a], grid.firstCell(a));
    const int end = std::min(probe.boxFirst[a] + probe.boxCells[a],
                             grid.firstCell(a) + grid.cellCount(a));
    // cell i has the nodes i and i + 1
    piece.first[a] = grid.localOf(a, first);
    piece.cells[a] = end - first;
    piece.low[a] = probe.averaged[a] ? 0.5 : 1.0 - probe.xi[a];
    piece.high[a] = probe.averaged[a] ? 0.5 : probe.xi[a];
  }
  return piece;
}

ProbePlan planProbes(const std::vector<Probe>& probes, const ProbeGrid& grid) {
  ProbePlan plan;
  const int rank = grid.rank();

  // The probes of this rank, and its pieces, by owner, then by probe: the
  // order of the sums in a message, the same for its sender and its
  // receiver, since it does not name the probes
  std::vector<int> ownedIndex(probes.size(), -1); // of a probe in plan.owned
  for (int p = 0; p < (int)probes.size(); p++) {
    const std::vector<int>& ranks = probes[p].ranks;
    const int owner = probes[p].owner;
    plan.exchange =
        plan.exchange || std::any_of(ranks.begin(), ranks.end(),
                                     [owner](int r) { return r != owner; });
    if (owner == rank) {
      ownedIndex[p] = (int)plan.owned.size();
      plan.owned.push_back(p);
    }
    if (std::binary_search(ranks.begin(), ranks.end(), rank))
      plan.pieceProbe.push_back(p);
  }
  std::sort(plan.pieceProbe.begin(), plan.pieceProbe.end(), [&](int p, int q) {
    return std::make_pair(probes[p].owner, p) <
           std::make_pair(probes[q].owner, q);
  });
  for (int piece = 0; piece < (int)plan.pieceProbe.size(); piece++) {
    const int p = plan.pieceProbe[piece];
    const int owner = probes[p].owner;
    plan.pieceOwned.push_back(ownedIndex[p]);
    if (owner == rank)
      continue;
    if (plan.sends.empty() || plan.sends.back().rank != owner)
      plan.sends.push_back({owner, piece, 1});
    else
      plan.sends.back().count++;
  }

  // The sums that the other ranks send for the probes of this one, by rank,
  // then by probe: as each of them orders its pieces
  std::vector<std::array<int, 2>> incoming; // rank, index in plan.owned
  for (int o = 0; o < (int)plan.owned.size(); o++)
    for (const int from : probes[plan.owned[o]].ranks)
      if (from != rank)
        incoming.push_back({from, o});
  std::sort(incoming.begin(), incoming.end());
  for (int k = 0; k < (int)incoming.size(); k++) {
    const auto [from, o] = incoming[k];
    if (plan.receives.empty() || plan.receives.back().rank != from)
      plan.receives.push_back({from, k, 1});
    else
      plan.receives.back().count++;
    plan.receivedOwned.push_back(o);
  }
  return plan;
}

bool onSameRanks(const std::vector<Probe>& a, const std::vector<Probe>& b) {
  return std::equal(
      a.begin(), a.end(), b.begin(), b.end(),
      [](const Probe& p, const Probe& q) { return p.ranks == q.ranks; });
}
