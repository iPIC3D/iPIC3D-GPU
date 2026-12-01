#ifndef PROBE_PLAN_H
#define PROBE_PLAN_H

/**
 * @file ProbePlan.h
 * @brief Where the probes are: the cell, the weights and the box of each,
 * and what each rank computes, sends and receives for them. Host only, no
 * MPI call.
 *
 * Every quantity a probe samples is on the nodes, and its value is a sum over
 * nodes of the product of one weight per axis:
 *
 * - On an axis of half-width 0 (AverageCells of its set), the two nodes of
 *   the cell of the probe have the weights of the particles (CIC): 1 - xi and
 *   xi, xi in [0, 1] being the place of the probe in its cell.
 * - On an axis of half-width c > 0, the probe averages the cells I - c to
 *   I + c around its cell I, cut at the domain (at periodic faces too). A cell
 *   counts as the mean of its two nodes, so the sum over the cells is that
 *   over their nodes with the weight 1/2 at the two ends and 1 between; it is
 *   divided by the number of cells.
 *
 * The cells of a box on one rank are a piece. A piece has its own two ends
 * (1/2 each), so the sums of the pieces of a box add up to that of the box:
 * a cell belongs to one rank, no node is counted twice, and no piece reads
 * a ghost node. One rank owns a probe: it adds the sum of its own piece, if
 * it has one, and those that the other ranks of the box send
 * (totalProbeSums), and writes the value. The owner of a stationary probe is
 * the rank of its cell. A moving probe changes cell, box and ranks from a
 * sample to the next, so kMovingProbeOwner owns it wherever it is, and
 * writes one file for the whole run.
 *
 * The plan follows from the input and the time alone, with integers for the
 * cells and their ranks, so every rank computes the same without
 * communication, and every probe has exactly one owner.
 */

#include "ProbesInput.h"
#include "RankSplit.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

/** The rank that owns the moving probes. */
inline constexpr int kMovingProbeOwner = 0;

/** The global grid, its decomposition, and the place of this rank in it. */
struct ProbeGrid {
  std::array<int, 3> cells;     // global cells (nxc, nyc, nzc)
  std::array<int, 3> ranks;     // XLEN, YLEN, ZLEN
  std::array<int, 3> coords;    // of this rank
  std::array<double, 3> length; // Lx, Ly, Lz
  /** Per axis, whether a moving probe that leaves the domain through a face
   *  comes back through the opposite one. */
  std::array<bool, 3> periodic{false, false, false};

  /** Whether x along an axis is in the domain, its faces included; not if it
   *  is no number. */
  bool holds(int axis, double x) const { return x >= 0.0 && x <= length[axis]; }
  /** Brings the position of a moving probe back into the domain through the
   *  periodic faces. @return whether it is then in the domain: not beyond
   *  another face. */
  bool wrap(std::array<double, 3>& x) const;

  double spacing(int axis) const { return length[axis] / cells[axis]; }
  /** The cells of each rank along an axis. */
  RankSplit split(int axis) const { return {cells[axis], ranks[axis]}; }
  /** The first global cell of this rank along an axis, and its cells. */
  int firstCell(int axis) const { return split(axis).firstCell(coords[axis]); }
  int cellCount(int axis) const { return split(axis).cellsOf(coords[axis]); }
  /** The nodes of this rank along an axis, its ghost nodes included. */
  int nodes(int axis) const { return cellCount(axis) + 3; }
  /** The local index along an axis of a global cell of this rank, or of the
   *  first of its two nodes, and back: local cell 1 is the first one of the
   *  rank, after the ghost cell. */
  int localOf(int axis, int global) const {
    return global - firstCell(axis) + 1;
  }
  int globalOf(int axis, int local) const {
    return local + firstCell(axis) - 1;
  }
  /** The rank at given coordinates: row-major, as MPI numbers a Cartesian
   *  topology (MPI_Cart_rank, without a call). */
  int rankOf(int cx, int cy, int cz) const {
    return (cx * ranks[1] + cy) * ranks[2] + cz;
  }
  /** The rank at coords. */
  int rank() const { return rankOf(coords[0], coords[1], coords[2]); }
};

/** A probe where it is at a sample, the same on every rank. Its id is its
 *  index in the input. A moving probe outside the domain has no cell: its
 *  box and its ranks are empty. */
struct Probe {
  std::array<double, 3> position; // of the input, or of the trajectory
                                  // (back in the domain on a periodic axis)
  std::array<double, 3> velocity; // along the trajectory; 0 if stationary
  std::array<int, 3> cell;        // global
  std::array<double, 3> xi;       // place in the cell, in [0, 1]
  std::array<bool, 3> averaged;   // per axis: half-width > 0, otherwise CIC
  std::array<int, 3> boxFirst;    // first global cell of the box
  std::array<int, 3> boxCells;    // cells of the box (1 on a CIC axis)
  /** Per axis, whether the domain cuts the lower and the upper side of the
   *  box. */
  std::array<std::array<bool, 2>, 3> cut;
  std::array<double, 3> sampledAt; // the point the value is at: the position
                                   // on a CIC axis, the middle of the box on
                                   // an averaged one
  double norm;                     // 1 / cells of the averaged axes
  int owner;                       // rank of the cell, or kMovingProbeOwner
  std::vector<int> ranks;          // of the box, increasing

  /** Whether the probe is in the domain, as every stationary one. */
  bool inDomain() const { return !ranks.empty(); }
  /** The cells of the box; none outside the domain. */
  long long cells() const {
    return (long long)boxCells[0] * boxCells[1] * boxCells[2];
  }
  /** Whether the domain cuts the box. */
  bool cutAtDomain() const {
    for (const std::array<bool, 2>& sides : cut)
      if (sides[0] || sides[1])
        return true;
    return false;
  }
  /** Whether the box lies on several ranks, which then exchange sums. */
  bool onSeveralRanks() const { return ranks.size() > 1; }
};

/** The nodes of a probe on this rank and their weights, read by the kernels
 *  (probeKernel.cuh). */
struct ProbePiece {
  int first[3];           // first local node
  int cells[3];           // the piece has one node more per axis
  double low[3], high[3]; // the weights of the first and the last node;
                          // 1 between
};

/** The sums exchanged with a rank, in one message: count sums from first,
 *  of the pieces of this rank to send, or of the received ones. */
struct ProbeMessage {
  int rank, first, count;
};

/** What a rank does for the probes. */
struct ProbePlan {
  /** The probes that this rank owns (ids, increasing), with a piece on it
   *  or not. */
  std::vector<int> owned;
  /** The probe of each piece that this rank sums (pieceOf), by owner, then
   *  by probe: a message sends the contiguous pieces of its receiver, in
   *  the order in which the receiver expects them. */
  std::vector<int> pieceProbe;
  /** For each piece, the index of its probe in owned; -1 if another rank
   *  owns it, to which the sum is sent. */
  std::vector<int> pieceOwned;
  std::vector<ProbeMessage> sends, receives;
  /** For each received sum, in the order of the receive messages, the index
   *  of its probe in owned. */
  std::vector<int> receivedOwned;
  /** Whether a rank other than its owner has cells of the box of some probe,
   *  so that the ranks communicate: the same on every rank; for stationary
   *  probes never without averaging. */
  bool exchange = false;
};

/** The totals of the probes of a rank (`values` per probe of plan.owned), as
 *  their owner adds them: the sum of its own piece (sums: `values` per piece
 *  of plan.pieceProbe), then the received ones (received: `values` per entry
 *  of plan.receivedOwned, not read without them). */
inline void totalProbeSums(const ProbePlan& plan, const double* sums,
                           const double* received, int values, double* totals) {
  std::fill(totals, totals + plan.owned.size() * values, 0.0);
  const auto add = [&](const std::vector<int>& owned, const double* from) {
    for (std::size_t k = 0; k < owned.size(); k++)
      if (owned[k] >= 0) // -1: the sum of a piece sent to its owner
        for (int v = 0; v < values; v++)
          totals[(std::size_t)owned[k] * values + v] += from[k * values + v];
  };
  add(plan.pieceOwned, sums);
  add(plan.receivedOwned, received);
}

/** The probes of the input where they are at a time, which only the moving
 *  ones depend on. The stationary ones are in the domain of the grid. */
std::vector<Probe> locateProbes(const ProbesInput& input, const ProbeGrid& grid,
                                double time = 0.0);

/** For each probe, the first probe of the same values, itself if none before
 *  it has them: on each axis the same position, or the same cell if the axis
 *  is averaged. */
std::vector<int> firstOfSameValues(const std::vector<Probe>& probes);

/** The piece of a probe on the rank at grid.coords, one of probe.ranks. */
ProbePiece pieceOf(const Probe& probe, const ProbeGrid& grid);

/** The part of the rank at grid.coords in the sampling of the probes
 *  (locateProbes of a ProbesInput on this grid, at a time). */
ProbePlan planProbes(const std::vector<Probe>& probes, const ProbeGrid& grid);

/** Whether the box of every probe is on the same ranks in the two lists,
 *  those of the same moving probes at two times: the plan of every rank is
 *  then the same at both, since the owner of a moving probe does not
 *  change. */
bool onSameRanks(const std::vector<Probe>& a, const std::vector<Probe>& b);

#endif // PROBE_PLAN_H
