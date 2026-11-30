#ifndef PROBES_H
#define PROBES_H

/**
 * @file Probes.h
 * @brief The probes: they sample values on the nodes at fixed points of the
 * domain while the simulation runs. They know a value as a column (its name
 * and scale) and as node arrays on the GPU, both given by the caller: they
 * do not depend on the case, the solver or the species.
 *
 * Where a probe is, and what each rank sums for it: ProbePlan.h. By default
 * (ProbesAverageCells = 0) a probe interpolates between the 8 nodes of its
 * cell with the weights of the particles: these are on the rank of its cell,
 * so the probes make no MPI call. Where they average over cells of several
 * ranks, each rank sums its part and sends it to the owner of the probe.
 *
 * A sample, in the order of the calls of a cycle:
 *
 *   arrays()   the caller sets the node arrays of each column, as they are
 *              at this cycle
 *   sample()   queues on the GPU the sums of this rank (probeKernel.cuh) and
 *              their copy to the host; posts the receives (ProbeExchange.h)
 *   sync()     waits for that copy: the arrays may change after it, not
 *              before. Without messages the values are complete; with them,
 *              the sends start
 *   collect()  only with exchanges(): waits for the sums of the other ranks,
 *              which complete the values
 *
 * Complete values: the owner of a probe adds its own sum and the received
 * ones (totalProbeSums) and hands them to its ProbeWriter, whose thread appends
 * them to the file of the probe. The main thread makes every call.
 *
 * The files, in <SaveDirName>/probes, a pair per probe, written by its owner:
 *
 * - probe<id>.bin: a RecordFile of one record per sample (ProbeRecordHeader),
 *   the values of the probe;
 * - probe<id>.json, its description: the probe (its place and box), the
 *   columns, the format, and the rank that writes it;
 * - probes.json, by rank 0: every probe with its file, and what the values
 *   depend on. A restart continues the files only when it is the same, so it
 *   holds nothing of the build, of the run or of the decomposition: the files
 *   continue on another one, written by other ranks.
 */

#include "ProbeExchange.h"
#include "ProbePlan.h"
#include "ProbeWriter.h"
#include "cudaTypeDef.cuh"
#include "probeKernel.cuh"

#include <array>
#include <memory>
#include <string>
#include <vector>

/** The folder of the files, in SaveDirName, and the name of the records
 *  file of a probe in it, before its id (probeStem). */
inline constexpr const char* kProbesFolder = "probes";
inline constexpr const char* kProbeFileName = "probe";

/** A value sampled at every probe, a column of the records: its name, and
 *  the factor between the value of the code and the one written. */
struct ProbeColumn {
  std::string name;
  double scale;
};

/** The files of the probes of a rank. */
struct ProbeOutput {
  std::string folder;  // prepared on rank 0 (prepareProbeFiles)
  std::string members; // JSON members of the run and of the rank for the
                       // descriptions
  bool restart, async;
  int firstCycle;
};

class Probes {
public:
  /** Sets up this rank, the one at grid.coords, to sample the values of
   *  columns (one at least) at the points of input; the probes need not be
   *  on this rank. comm, whose ranks are those of grid, is used only if the
   *  box of some probe lies on several ranks: the call is then collective,
   *  otherwise it makes no MPI call. */
  Probes(const ProbesInput& input, const ProbeGrid& grid, MPI_Comm comm,
         const std::vector<ProbeColumn>& columns, const ProbeOutput& output);
  /** Releases the resources, the samples not flushed are lost: flush()
   *  first. With exchanges(), before MPI ends. */
  ~Probes();
  Probes(const Probes&) = delete;
  Probes& operator=(const Probes&) = delete;

  /** Whether the probes sample at this cycle (the same on every rank). */
  bool due(int cycle) const { return input_.runsAt(cycle); }

  /** Whether the ranks exchange sums, so that a sample needs collect() (the
   *  same on every rank): never when every half-width is 0. */
  bool exchanges() const { return exchange_ != nullptr; }

  /** The node arrays of the columns, in their order: the caller sets them
   *  before every sample(), as they are then (a solver can swap its
   *  arrays). */
  ProbeArrays* arrays() { return arraysHost_.data(); }

  /** Queues the sums of this rank at a cycle and their copy to the host, to
   *  run after the work recorded in ready (which writes the arrays). With
   *  exchanges(), posts the receives. */
  void sample(int cycle, double time, cudaEvent_t ready);
  /** Waits for the copy: the arrays may then change. Writes the values of
   *  the probes of this rank or, with exchanges(), starts the sends. */
  void sync();
  /** With exchanges() only, after every rank has called sync(), so that it
   *  waits for no other rank but for the messages: writes the values of the
   *  probes of this rank. */
  void collect();

  /** Waits until every sample is in the file: before a checkpoint, and at
   *  the end of the run. */
  void flush();

private:
  /** Adds the sums of the probes of this rank and hands their values to the
   *  writer. */
  void store();

  const ProbesInput input_;
  const std::vector<ProbeColumn> columns_;
  ProbePlan plan_;
  std::vector<double> norms_;      // Probe::norm of each owned probe
  const std::array<int, 3> nodes_; // of the rank, ghosts included
  int cycle_ = 0;                  // of the sample
  double time_ = 0.0;

  // ======= GPU sums, on a rank with pieces =======
  cudaStream_t stream_ = nullptr;
  cudaEvent_t copied_ = nullptr;         // the sums are on the host
  ProbePiece* piecesDevice_ = nullptr;   // plan_.pieceProbe
  ProbeArrays* arraysDevice_ = nullptr;  // of the sample, per column
  double* sumsDevice_ = nullptr;         // per piece and column
  PinnedVector<ProbeArrays> arraysHost_; // copied to the GPU per sample
  PinnedVector<double> sumsHost_;        // copied from the GPU per sample

  /** The messages, which send sumsHost_ (never resized); null without
   *  exchanges(). */
  std::unique_ptr<ProbeExchange> exchange_;

  // ======= Output, on a rank with probes =======
  std::vector<double> values_; // of a sample, per owned probe and column
  std::unique_ptr<ProbeWriter> writer_;
};

// ======= The files =======
/** Their folder for a run that writes in saveDirName. */
inline std::string probesFolder(const std::string& saveDirName) {
  return saveDirName + "/" + kProbesFolder;
}

/** The records file of a probe in folder, without its extension (.json,
 *  .bin): <folder>/probe<id>. */
std::string probeStem(const std::string& folder, int id);

/** probes.json: what the values depend on (the grid, the averaging, the
 *  columns), and every probe of input with its file. Nothing of the record
 *  format, which each file has in its own description. */
std::string describeProbes(const ProbesInput& input, const ProbeGrid& grid,
                           const std::vector<ProbeColumn>& columns);

/** The description of the records of a probe (describeRecords): members
 *  (JSON members, each line ending with ",\n"), the ranks of its box, the
 *  grid, the averaging, the columns and the probe, of the given id. */
std::string describeProbeRecords(const std::string& members, const Probe& probe,
                                 int id, const ProbesInput& input,
                                 const ProbeGrid& grid,
                                 const std::vector<ProbeColumn>& columns);

/** On rank 0, before any rank creates its Probes: creates folder and writes
 *  probes.json (describeProbes) in it. A restart continues the files in
 *  folder only if they have the same probes.json: otherwise all of them are
 *  kept aside first, and start again. @return the probes whose files were. */
int prepareProbeFiles(const std::string& folder, const std::string& manifest,
                      bool isRestart, int firstCycle);

/** On rank 0, on a restart without probes: cuts the records of the files of
 *  the probes in folder from firstCycle on, which the restart would have
 *  written again (RecordFile::cut). */
void cutProbeFiles(const std::string& folder, int firstCycle);

#endif // PROBES_H
