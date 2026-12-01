/**
 * @file ProbeExchange.cpp
 * @brief The persistent messages of the probes (ProbeExchange.h).
 */

#include "ProbeExchange.h"

#include <algorithm>
#include <array>
#include <climits>
#include <stdexcept>
#include <string>

namespace {

/** The tag of the messages, one per pair of ranks and sample. */
constexpr int kSumsTag = 0;
/** What check() adds up over the cells of a box: 1, then the global index of
 *  the cell along x, y and z. */
constexpr int kBoxChecks = 4;

/** That sum over the box of count cells from first (global cells). */
double boxSum(int check, const std::array<int, 3>& first,
              const std::array<int, 3>& count) {
  const long long cells = (long long)count[0] * count[1] * count[2];
  if (check == 0 || cells == 0) // no cell: of a probe outside the domain
    return (double)cells;
  const int a = check - 1;
  // the mean index is (2 first + count - 1) / 2; cells has the factor count,
  // and one of the two factors is even
  const long long ends = 2LL * first[a] + count[a] - 1;
  return (double)(cells / count[a] * (count[a] * ends / 2));
}

} // namespace

ProbeExchange::ProbeExchange(MPI_Comm comm, const ProbePlan& plan, int values,
                             double* sums)
    : values_(values), sums_(sums) {
  MPI_Comm_dup(comm, &comm_);
  setPlan(plan);
}

ProbeExchange::~ProbeExchange() {
  int finalized = 0;
  MPI_Finalized(&finalized);
  if (finalized)
    return;
  setPlan(ProbePlan()); // no message: frees the requests
  MPI_Comm_free(&comm_);
}

void ProbeExchange::setPlan(const ProbePlan& plan) {
  for (MPI_Request& request : requests_)
    MPI_Request_free(&request);
  requests_.clear();
  // before the requests, which keep its address
  received_.assign(plan.receivedOwned.size() * values_, 0.0);
  for (const ProbeMessage& m : plan.receives) {
    requests_.emplace_back();
    MPI_Recv_init(received_.data() + (size_t)m.first * values_,
                  m.count * values_, MPI_DOUBLE, m.rank, kSumsTag, comm_,
                  &requests_.back());
  }
  receiveCount_ = (int)requests_.size();
  for (const ProbeMessage& m : plan.sends) {
    requests_.emplace_back();
    MPI_Send_init(sums_ + (size_t)m.first * values_, m.count * values_,
                  MPI_DOUBLE, m.rank, kSumsTag, comm_, &requests_.back());
  }
}

// A rank may have no message: an MPI library can refuse the null pointer of
// an empty array of requests, even with the count 0 (Open MPI does)

void ProbeExchange::startReceives() {
  if (receiveCount_ > 0)
    MPI_Startall(receiveCount_, requests_.data());
}

void ProbeExchange::startSends() {
  const int sendCount = (int)requests_.size() - receiveCount_;
  if (sendCount > 0)
    MPI_Startall(sendCount, requests_.data() + receiveCount_);
}

void ProbeExchange::finish() {
  if (!requests_.empty())
    MPI_Waitall((int)requests_.size(), requests_.data(), MPI_STATUSES_IGNORE);
}

void ProbeExchange::check(const std::vector<Probe>& probes,
                          const ProbeGrid& grid, const ProbePlan& plan) {
  const size_t pieces = plan.pieceProbe.size();
  // valueOf(piece, value) of every piece, sent as the sums of a sample
  const auto exchange = [&](const auto& valueOf) {
    for (size_t k = 0; k < pieces; k++)
      for (int v = 0; v < values_; v++)
        sums_[k * values_ + v] = valueOf(k, v);
    startReceives();
    startSends();
    finish();
  };
  // the first probe whose sums are those of another one, and the first one
  // whose box they do not cover
  int wrong[2] = {INT_MAX, INT_MAX};

  // Each sum must be of the probe that its owner takes it for. The boxes do
  // not tell two probes of the same box apart, which have other values if
  // they are CIC along an axis. Every value has a number of its own.
  const auto numberOf = [&](int probe, int v) {
    return (double)probe * values_ + v;
  };
  const auto checkNumbers = [&](const std::vector<int>& owned,
                                const double* sums) {
    for (size_t k = 0; k < owned.size(); k++)
      for (int v = 0; owned[k] >= 0 && v < values_; v++)
        if (sums[k * values_ + v] != numberOf(plan.owned[owned[k]], v))
          wrong[0] = std::min(wrong[0], plan.owned[owned[k]]);
  };
  exchange([&](size_t k, int v) { return numberOf(plan.pieceProbe[k], v); });
  checkNumbers(plan.pieceOwned, sums_);
  checkNumbers(plan.receivedOwned, received_.data());

  // The pieces must cover the box once: their cells as the kernels take
  // them, back on the global grid
  std::vector<std::array<int, 3>> pieceFirst(pieces), pieceCells(pieces);
  for (size_t k = 0; k < pieces; k++) {
    const ProbePiece piece = pieceOf(probes[plan.pieceProbe[k]], grid);
    for (int a = 0; a < 3; a++) {
      pieceFirst[k][a] = grid.globalOf(a, piece.first[a]);
      pieceCells[k][a] = piece.cells[a];
    }
  }
  std::vector<double> totals(plan.owned.size() * values_);
  for (int c = 0; c < kBoxChecks; c++) {
    exchange(
        [&](size_t k, int) { return boxSum(c, pieceFirst[k], pieceCells[k]); });
    // as the owners add the sums of a sample
    totalProbeSums(plan, sums_, received_.data(), values_, totals.data());
    for (size_t o = 0; o < plan.owned.size(); o++) {
      const Probe& probe = probes[plan.owned[o]];
      for (int v = 0; v < values_; v++)
        if (totals[o * values_ + v] !=
            boxSum(c, probe.boxFirst, probe.boxCells))
          wrong[1] = std::min(wrong[1], plan.owned[o]);
    }
  }

  int first[2];
  MPI_Allreduce(wrong, first, 2, MPI_INT, MPI_MIN, comm_);
  if (first[0] != INT_MAX)
    throw std::runtime_error("probes: the ranks mix up the sums of probe " +
                             std::to_string(first[0]) +
                             " with those of another one");
  if (first[1] != INT_MAX)
    throw std::runtime_error(
        "probes: the sums of the subdomains do not cover the box of probe " +
        std::to_string(first[1]) + " once");
}
