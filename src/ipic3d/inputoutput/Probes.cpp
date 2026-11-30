/**
 * @file Probes.cpp
 * @brief The probes (Probes.h): their sampling, then the descriptions of
 * their files.
 */

#include "Probes.h"

#include <climits>
#include <filesystem>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace {

/** The file that lists the probes, in their folder. */
constexpr const char* kManifestName = "probes.json";

/** The kernels and MPI count the sums of the pieces of a rank, or of those
 *  it receives, with int. */
void requireCountable(size_t pieces, size_t values) {
  if (pieces * values > INT_MAX)
    throw std::runtime_error("probes: too many probes on a rank");
}

} // namespace

Probes::Probes(const ProbesInput& input, const ProbeGrid& grid, MPI_Comm comm,
               const std::vector<ProbeColumn>& columns,
               const ProbeOutput& output)
    : input_(input), columns_(columns),
      nodes_{grid.nodes(0), grid.nodes(1), grid.nodes(2)} {
  if (columns_.empty())
    throw std::invalid_argument("probes: no value to sample");
  const int values = (int)columns_.size();
  const std::vector<Probe> probes = locateProbes(input_, grid);
  plan_ = planProbes(probes, grid);
  const size_t pieces = plan_.pieceProbe.size();
  requireCountable(pieces, values);
  requireCountable(plan_.receivedOwned.size(), values);
  arraysHost_.resize(values);
  sumsHost_.resize(pieces * values);

  // 1. The messages, if the box of some probe lies on several ranks
  if (plan_.exchange) {
    exchange_ =
        std::make_unique<ProbeExchange>(comm, plan_, values, sumsHost_.data());
    exchange_->check(probes, grid, plan_);
  }

  // 2. The files, one per probe of this rank
  if (!plan_.owned.empty()) {
    values_.resize(plan_.owned.size() * values);
    writer_ = std::make_unique<ProbeWriter>(output.async, plan_.owned, values);
    // of the same probes on a restart: rank 0 has kept the files of other
    // ones aside (prepareProbeFiles)
    for (size_t o = 0; o < plan_.owned.size(); o++) {
      const int id = plan_.owned[o];
      norms_.push_back(probes[id].norm);
      writer_->open((int)o, probeStem(output.folder, id),
                    describeProbeRecords(output.members, probes[id], id, input_,
                                         grid, columns_),
                    output.restart, output.firstCycle);
    }
  }

  // 3. The GPU side, if this rank has pieces. Last: an error of the check of
  // the messages or of the file, which ends the constructor, leaves no
  // stream or device memory
  if (pieces > 0) {
    // before the movers: the sums are short, and the host waits for them
    stream_ = createPriorityStream(StreamPriority::FieldSolver);
    cudaErrChk(cudaEventCreateWithFlags(&copied_, cudaEventDisableTiming));
    PinnedVector<ProbePiece> piecesHost;
    piecesHost.reserve(pieces);
    for (const int p : plan_.pieceProbe)
      piecesHost.push_back(pieceOf(probes[p], grid));
    piecesDevice_ = copyArrayToDevice(piecesHost.data(), (int)pieces);
    cudaErrChk(cudaMalloc(&arraysDevice_, values * sizeof(ProbeArrays)));
    cudaErrChk(cudaMalloc(&sumsDevice_, sumsHost_.size() * sizeof(double)));
  }
}

Probes::~Probes() {
  // the copies in flight end before their buffers go; no error is thrown
  if (stream_) {
    (void)cudaStreamSynchronize(stream_);
    (void)cudaStreamDestroy(stream_);
  }
  if (copied_)
    (void)cudaEventDestroy(copied_);
  (void)cudaFree(piecesDevice_);
  (void)cudaFree(arraysDevice_);
  (void)cudaFree(sumsDevice_);
}

void Probes::sample(int cycle, double time, cudaEvent_t ready) {
  cycle_ = cycle;
  time_ = time;
  if (exchange_)
    exchange_->startReceives();
  if (plan_.pieceProbe.empty())
    return;
  // on the stream of the probes, after the work that writes the arrays: the
  // pointers of arrays() to the GPU, the sums, and these back to the host
  cudaErrChk(cudaStreamWaitEvent(stream_, ready, 0));
  cudaErrChk(cudaMemcpyAsync(arraysDevice_, arraysHost_.data(),
                             arraysHost_.size() * sizeof(ProbeArrays),
                             cudaMemcpyHostToDevice, stream_));
  const ProbeKernelInput kernel = {piecesDevice_,
                                   arraysDevice_,
                                   (int)plan_.pieceProbe.size(),
                                   (int)columns_.size(),
                                   nodes_[0],
                                   nodes_[1],
                                   nodes_[2]};
  if (input_.averages())
    launchProbeBoxes(kernel, sumsDevice_, stream_);
  else
    launchProbePoints(kernel, sumsDevice_, stream_);
  cudaErrChk(cudaMemcpyAsync(sumsHost_.data(), sumsDevice_,
                             sumsHost_.size() * sizeof(double),
                             cudaMemcpyDeviceToHost, stream_));
  cudaErrChk(cudaEventRecord(copied_, stream_));
}

void Probes::sync() {
  if (!plan_.pieceProbe.empty())
    cudaErrChk(cudaEventSynchronize(copied_));
  if (exchange_)
    exchange_->startSends();
  else
    store();
}

void Probes::collect() {
  exchange_->finish();
  store();
}

void Probes::store() {
  if (!writer_)
    return;
  const int values = (int)columns_.size();
  totalProbeSums(plan_, sumsHost_.data(),
                 exchange_ ? exchange_->received() : nullptr, values,
                 values_.data());
  for (size_t o = 0; o < norms_.size(); o++)
    for (int v = 0; v < values; v++)
      values_[o * values + v] *= columns_[v].scale * norms_[o];
  writer_->add(cycle_, time_, values_.data());
}

void Probes::flush() {
  if (writer_)
    writer_->flush();
}

// =========================================================================
//  The files
// =========================================================================

namespace {

/** values as a JSON array; the doubles as they are, to the last bit. */
template <typename Values> std::string jsonArray(const Values& values) {
  std::ostringstream out;
  out.precision(std::numeric_limits<double>::max_digits10);
  const char* separator = "[";
  for (const auto& value : values) {
    out << separator << value;
    separator = ", ";
  }
  return out.str() + (values.size() == 0 ? "[]" : "]");
}

/** What the values of every probe depend on, as JSON members. */
std::string samplingMembers(const ProbesInput& input, const ProbeGrid& grid,
                            const std::vector<ProbeColumn>& columns) {
  std::vector<std::string> names;
  std::vector<double> scales;
  for (const ProbeColumn& column : columns) {
    names.push_back("\"" + column.name + "\"");
    scales.push_back(column.scale);
  }
  const std::array<double, 3> spacing = {grid.spacing(0), grid.spacing(1),
                                         grid.spacing(2)};
  return "  \"domain_cells\": " + jsonArray(grid.cells) + ",\n" +
         "  \"domain_length\": " + jsonArray(grid.length) + ",\n" +
         "  \"cell_size\": " + jsonArray(spacing) + ",\n" +
         "  \"average_cells\": " + jsonArray(input.halfWidth) + ",\n" +
         "  \"columns\": " + jsonArray(names) + ",\n" +
         "  \"column_scales\": " + jsonArray(scales) + ",\n";
}

/** The start of the JSON object of a probe, in every description. */
std::string probeStart(const std::array<double, 3>& position, int id) {
  return "{\"id\": " + std::to_string(id) +
         ", \"position\": " + jsonArray(position);
}

/** A probe, as a JSON object: its place and its box, nothing of the ranks. */
std::string probeObject(const Probe& probe, int id) {
  std::vector<std::string> cut;
  int cells = 1;
  for (int a = 0; a < 3; a++) {
    cut.push_back(jsonArray(probe.cut[a]));
    cells *= probe.boxCells[a];
  }
  return probeStart(probe.position, id) +
         ", \"sampled_at\": " + jsonArray(probe.sampledAt) +
         ",\n    \"cell\": " + jsonArray(probe.cell) +
         ", \"xi\": " + jsonArray(probe.xi) +
         ",\n    \"box_first_cell\": " + jsonArray(probe.boxFirst) +
         ", \"box_cells\": " + jsonArray(probe.boxCells) +
         ", \"cells\": " + std::to_string(cells) +
         ", \"cut\": " + jsonArray(cut) + "}";
}

/** The files of the probes in folder, without their extensions (probeStem),
 *  by id. */
std::vector<std::string> probeStemsIn(const std::string& folder) {
  return recordsStemsIn(folder, std::string(kProbeFileName) + "([0-9]{1,9})");
}

} // namespace

std::string probeStem(const std::string& folder, int id) {
  return (fs::path(folder) / (kProbeFileName + std::to_string(id))).string();
}

std::string describeProbes(const ProbesInput& input, const ProbeGrid& grid,
                           const std::vector<ProbeColumn>& columns) {
  std::string probes;
  for (size_t p = 0; p < input.positions.size(); p++)
    probes += (p == 0 ? "\n    " : ",\n    ") +
              probeStart(input.positions[p], (int)p) + ", \"file\": \"" +
              probeStem("", (int)p) + ".bin\"}";
  return "{\n" + samplingMembers(input, grid, columns) + "  \"probes\": [" +
         probes + "]\n}\n";
}

std::string describeProbeRecords(const std::string& members, const Probe& probe,
                                 int id, const ProbesInput& input,
                                 const ProbeGrid& grid,
                                 const std::vector<ProbeColumn>& columns) {
  return describeRecords(
      members + "  \"subdomains\": " + jsonArray(probe.ranks) + ",\n" +
          samplingMembers(input, grid, columns) +
          "  \"probe\": " + probeObject(probe, id) + ",\n",
      kProbeRecordMagic,
      {{"magic", dtypeName<std::uint32_t>(), ""},
       {"cycle", dtypeName<std::int32_t>(), ""},
       {"time", dtypeName<double>(), ""},
       {"probe", dtypeName<std::uint32_t>(), ""},
       {"values", dtypeName<std::uint32_t>(), ""},
       {"record_bytes", dtypeName<std::uint64_t>(), ""}},
      {{"data", dtypeName<double>(), "\"values\""}},
      "data[v]: at time (cycle dt), column v (columns) of the probe (its id "
      "in every record), the value of the code times its column_scales. E, B "
      "and the moments are at the same time; a species moment P is the second "
      "moment of its charge density, the bulk flow included. A value is at "
      "sampled_at: interpolated (CIC) on the axes where average_cells is 0, "
      "the mean over the cells of the box on the others. subdomains: the "
      "ranks of the box in the run that wrote this description");
}

int prepareProbeFiles(const std::string& folder, const std::string& manifest,
                      bool isRestart, int firstCycle) {
  ensureOutputFolder(folder);
  const std::string path = (fs::path(folder) / kManifestName).string();
  int aside = 0;
  if (isRestart && readTextFile(path) != manifest) {
    aside = keepAsideRecords(probeStemsIn(folder), firstCycle);
    keepAside({path}, firstCycle);
  }
  replaceTextFile(path, manifest);
  return aside;
}

void cutProbeFiles(const std::string& folder, int firstCycle) {
  for (const std::string& stem : probeStemsIn(folder))
    RecordFile(kProbeRecordMagic).cut(stem, firstCycle);
}
