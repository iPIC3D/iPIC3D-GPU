#ifndef PROBE_EXCHANGE_H
#define PROBE_EXCHANGE_H

/**
 * @file ProbeExchange.h
 * @brief The messages of the probes whose boxes lie on several ranks: each
 * rank sends the sums of its pieces to the owners of the probes
 * (ProbePlan.h). Probes creates one only with such probes.
 *
 * The buffers and the persistent requests are set up once, with a
 * communicator of its own, so that no other message is mixed up with them:
 * one message per pair of ranks with the sums of all their probes, of a size
 * that does not depend on the boxes. The main thread makes every MPI call
 * (MPI_THREAD_FUNNELED).
 */

#include "ProbePlan.h"

#include <mpi.h>
#include <vector>

class ProbeExchange {
public:
  /** Collective over comm, whose ranks are those of the plan. The sends read
   *  sums, the host copy of the sums of this rank (values per piece of
   *  plan.pieceProbe), which must stay where it is. */
  ProbeExchange(MPI_Comm comm, const ProbePlan& plan, int values, double* sums);
  /** Frees the requests and the communicator, unless MPI has ended. */
  ~ProbeExchange();
  ProbeExchange(const ProbeExchange&) = delete;
  ProbeExchange& operator=(const ProbeExchange&) = delete;

  /** Collective, before the first sample: sends with the messages of the
   *  samples the probe of each piece, then what adds up to the number of
   *  cells of each box and to the sums of their indices. Throws runtime_error
   *  on every rank, with the first probe, if an owner takes the sums of
   *  another probe for those of one of its own, or if those of a probe do not
   *  cover its box once. Overwrites sums. */
  void check(const std::vector<Probe>& probes, const ProbeGrid& grid,
             const ProbePlan& plan);

  /** A sample, in this order, on every rank: the receives are posted before
   *  any rank sends; the sends start once sums is complete; finish() waits
   *  for all of them. */
  void startReceives();
  void startSends();
  void finish();

  /** The sums of the other ranks, values per entry of plan.receivedOwned,
   *  after finish(). */
  const double* received() const { return received_.data(); }

private:
  MPI_Comm comm_ = MPI_COMM_NULL;
  const int values_;
  double* const sums_;
  std::vector<double> received_;
  std::vector<MPI_Request> requests_; // the receives, then the sends
  int receiveCount_ = 0;
};

#endif // PROBE_EXCHANGE_H
