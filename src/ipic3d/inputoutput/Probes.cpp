/**
 * @file Probes.cpp
 * @brief A set of probes (Probes.h): their sampling, then the descriptions
 * of their files.
 */

#include "Probes.h"

#include <algorithm>
#include <climits>
#include <filesystem>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace {

/** The file that lists the probes, in their folder. */
constexpr const char* kManifestName = "probes.json";
/** The columns of a moving probe before its values: where it is at the
 *  sample, its velocity, and the cells of its box (none outside the
 *  domain). */
constexpr std::array<const char*, 7> kPlaceColumns = {"x",  "y",  "z",    "vx",
                                                      "vy", "vz", "cells"};
/** The values of a moving probe outside the domain. */
constexpr double kNoValue = std::numeric_limits<double>::quiet_NaN();

/** The columns of a record of a probe of input before its values. */
size_t placeColumns(const ProbesInput& input) {
  return input.moving ? kPlaceColumns.size() : 0;
}

} // namespace

Probes::Probes(const ProbesInput& input, const ProbeGrid& grid, MPI_Comm comm,
               const std::vector<ProbeColumn>& columns,
               const ProbeOutput& output)
    : input_(input), columns_(columns), grid_(grid),
      // the moving ones where they are at time 0, until the first sample
      probes_(locateProbes(input_, grid_)), plan_(planProbes(probes_, grid_)) {
  if (columns_.empty())
    throw std::invalid_argument("probes: no value to sample");
  // a rank has one piece of a probe at most, and so has a message: the
  // kernels and MPI count their sums with int
  if (input_.count() * columns_.size() > INT_MAX)
    throw std::runtime_error("probes: too many probes");
  const int values = (int)columns_.size();
  // a moving probe comes to any rank
  const size_t pieces =
      input_.moving ? input_.count() : plan_.pieceProbe.size();
  arraysHost_.resize(values);
  piecesHost_.resize(pieces);
  sumsHost_.resize(pieces * values);

  // 1. The messages: of moving probes always, of stationary ones if the box
  // of some probe lies on several ranks
  if (input_.moving || plan_.exchange) {
    exchange_ =
        std::make_unique<ProbeExchange>(comm, plan_, values, sumsHost_.data());
    exchange_->check(probes_, grid_, plan_);
  }

  // 2. The files, one per probe of this rank, the same for the whole run
  if (!plan_.owned.empty()) {
    const int row = (int)placeColumns(input_) + values;
    totals_.resize(plan_.owned.size() * values);
    rows_.resize(plan_.owned.size() * row);
    writer_ = std::make_unique<ProbeWriter>(output.async, plan_.owned, row);
    // of the same probes on a restart: rank 0 has kept the files of other
    // ones aside (prepareProbeFiles)
    for (size_t o = 0; o < plan_.owned.size(); o++) {
      const int id = plan_.owned[o];
      writer_->open((int)o, probeStem(output.folder, id),
                    describeProbeRecords(output.members, probes_[id], id,
                                         input_, grid_, columns_),
                    output.restart, output.firstCycle);
    }
  }

  // 3. The GPU side, if this rank can have pieces. Last: an error of the
  // check of the messages or of the file, which ends the constructor, leaves
  // no stream or device memory
  if (pieces > 0) {
    // before the movers: the sums are short, and the host waits for them
    stream_ = createPriorityStream(StreamPriority::FieldSolver);
    cudaErrChk(cudaEventCreateWithFlags(&copied_, cudaEventDisableTiming));
    cudaErrChk(cudaMalloc(&piecesDevice_, pieces * sizeof(ProbePiece)));
    cudaErrChk(cudaMalloc(&arraysDevice_, values * sizeof(ProbeArrays)));
    cudaErrChk(cudaMalloc(&sumsDevice_, sumsHost_.size() * sizeof(double)));
    if (!input_.moving) // moving probes are placed at each sample
      placePieces();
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

void Probes::move(double time) {
  std::vector<Probe> probes = locateProbes(input_, grid_, time);
  const bool samePlan = onSameRanks(probes, probes_);
  probes_ = std::move(probes);
  if (!samePlan) {
    // Other ranks sum a box: other pieces and messages, checked as those of
    // the start are. Every rank locates every probe, so they all come here
    // at the same sample
    plan_ = planProbes(probes_, grid_);
    exchange_->setPlan(plan_);
    exchange_->check(probes_, grid_, plan_);
  }
  placePieces();
}

void Probes::placePieces() {
  const size_t pieces = plan_.pieceProbe.size();
  for (size_t k = 0; k < pieces; k++)
    piecesHost_[k] = pieceOf(probes_[plan_.pieceProbe[k]], grid_);
  if (pieces > 0)
    cudaErrChk(cudaMemcpyAsync(piecesDevice_, piecesHost_.data(),
                               pieces * sizeof(ProbePiece),
                               cudaMemcpyHostToDevice, stream_));
}

void Probes::sample(int cycle, double time, cudaEvent_t ready) {
  cycle_ = cycle;
  time_ = time;
  if (input_.moving)
    move(time);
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
  const ProbeKernelInput kernel = {
      piecesDevice_,        arraysDevice_,  (int)plan_.pieceProbe.size(),
      (int)columns_.size(), grid_.nodes(0), grid_.nodes(1),
      grid_.nodes(2)};
  if (input_.averages())
    launchProbeBoxes(kernel, sumsDevice_, stream_);
  else
    launchProbePoints(kernel, sumsDevice_, stream_);
  cudaErrChk(cudaMemcpyAsync(sumsHost_.data(), sumsDevice_,
                             plan_.pieceProbe.size() * columns_.size() *
                                 sizeof(double),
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
                 totals_.data());
  double* row = rows_.data();
  for (size_t o = 0; o < plan_.owned.size(); o++) {
    const Probe& probe = probes_[plan_.owned[o]];
    if (input_.moving) {
      const std::array<double, kPlaceColumns.size()> place = {
          probe.position[0],    probe.position[1], probe.position[2],
          probe.velocity[0],    probe.velocity[1], probe.velocity[2],
          (double)probe.cells()};
      row = std::copy(place.begin(), place.end(), row);
    }
    for (int v = 0; v < values; v++)
      *row++ = probe.inDomain()
                   ? totals_[o * values + v] * (columns_[v].scale * probe.norm)
                   : kNoValue;
  }
  writer_->add(cycle_, time_, rows_.data());
}

void Probes::flush() {
  if (writer_)
    writer_->flush();
}

// =========================================================================
//  The files
// =========================================================================

namespace {

/** A JSON number, or a text that is one already; a double as it is, to the
 *  last bit. */
template <typename Value> std::string jsonValue(const Value& value) {
  std::ostringstream out;
  out.precision(std::numeric_limits<double>::max_digits10);
  out << value;
  return out.str();
}

/** values as a JSON array (jsonValue). */
template <typename Values> std::string jsonArray(const Values& values) {
  std::string array;
  const char* separator = "[";
  for (const auto& value : values) {
    array += separator + jsonValue(value);
    separator = ", ";
  }
  return array.empty() ? "[]" : array + "]";
}

/** What the values of every probe depend on, as JSON members; the columns
 *  are those of a record. */
std::string samplingMembers(const ProbesInput& input, const ProbeGrid& grid,
                            const std::vector<ProbeColumn>& columns) {
  std::vector<std::string> names;
  std::vector<double> scales;
  for (size_t c = 0; c < placeColumns(input); c++) {
    names.push_back(std::string("\"") + kPlaceColumns[c] + "\"");
    scales.push_back(1.0);
  }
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

/** The start of the JSON object of a probe of input, in every description:
 *  what the input file knows it by, its position, or the file of its points
 *  or kProbeOrbitName. */
std::string probeStart(const ProbesInput& input, int id) {
  const std::string start = "{\"id\": " + std::to_string(id);
  if (!input.moving)
    return start + ", \"position\": " + jsonArray(input.positions[id]);
  const ProbeTrajectory& trajectory = input.trajectories[id];
  return start + ", \"trajectory\": \"" +
         (trajectory.orbits() ? kProbeOrbitName : trajectory.file) + "\"";
}

/** A probe, as a JSON object, nothing of the ranks: a stationary one with
 *  its place and its box, a moving one with the points of its trajectory or
 *  with its orbit. */
std::string probeObject(const ProbesInput& input, const Probe& probe, int id) {
  if (input.moving && input.trajectories[id].orbits()) {
    const ProbeOrbit& orbit = input.trajectories[id].orbit;
    return probeStart(input, id) + ",\n    \"mu\": " + jsonValue(orbit.mu) +
           ", \"center\": " + jsonArray(orbit.centre) +
           ", \"periapsis\": " + jsonValue(orbit.periapsis) +
           ", \"apoapsis\": " + jsonValue(orbit.apoapsis) +
           ",\n    \"inclination\": " + jsonValue(orbit.inclination) +
           ", \"node\": " + jsonValue(orbit.node) +
           ", \"periapsis_argument\": " + jsonValue(orbit.periapsisArgument) +
           ", \"periapsis_time\": " + jsonValue(orbit.periapsisTime) +
           ", \"speedup\": " + jsonValue(orbit.speedup) +
           ",\n    \"semi_major_axis\": " + jsonValue(orbit.semiMajorAxis()) +
           ", \"eccentricity\": " + jsonValue(orbit.eccentricity()) +
           ", \"period\": " + jsonValue(orbit.period()) + "}";
  }
  if (input.moving) {
    const std::vector<double>& time = input.trajectories[id].time;
    return probeStart(input, id) +
           ", \"points\": " + std::to_string(time.size()) + ", \"time\": " +
           jsonArray(std::array<double, 2>{time.front(), time.back()}) + "}";
  }
  std::vector<std::string> cut;
  for (int a = 0; a < 3; a++)
    cut.push_back(jsonArray(probe.cut[a]));
  return probeStart(input, id) +
         ", \"sampled_at\": " + jsonArray(probe.sampledAt) +
         ",\n    \"cell\": " + jsonArray(probe.cell) +
         ", \"xi\": " + jsonArray(probe.xi) +
         ",\n    \"box_first_cell\": " + jsonArray(probe.boxFirst) +
         ", \"box_cells\": " + jsonArray(probe.boxCells) +
         ", \"cells\": " + std::to_string(probe.cells()) +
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
  for (size_t p = 0; p < input.count(); p++)
    probes += (p == 0 ? "\n    " : ",\n    ") + probeStart(input, (int)p) +
              ", \"file\": \"" + probeStem("", (int)p) + ".bin\"}";
  return "{\n" + samplingMembers(input, grid, columns) + "  \"probes\": [" +
         probes + "]\n}\n";
}

std::string describeProbeRecords(const std::string& members, const Probe& probe,
                                 int id, const ProbesInput& input,
                                 const ProbeGrid& grid,
                                 const std::vector<ProbeColumn>& columns) {
  const std::string values =
      "data[v]: at time (cycle dt), column v (columns) of the probe (its id "
      "in every record), the value of the code times its column_scales. E, B "
      "and the moments are at the same time; a species moment P is the second "
      "moment of its charge density, the bulk flow included. A value is "
      "interpolated (CIC) on the axes where average_cells is 0, the mean over "
      "the cells of the box on the others. ";
  return describeRecords(
      members +
          (input.moving
               ? ""
               : "  \"subdomains\": " + jsonArray(probe.ranks) + ",\n") +
          samplingMembers(input, grid, columns) +
          "  \"probe\": " + probeObject(input, probe, id) + ",\n",
      kProbeRecordMagic,
      {{"magic", dtypeName<std::uint32_t>(), ""},
       {"cycle", dtypeName<std::int32_t>(), ""},
       {"time", dtypeName<double>(), ""},
       {"probe", dtypeName<std::uint32_t>(), ""},
       {"values", dtypeName<std::uint32_t>(), ""},
       {"record_bytes", dtypeName<std::uint64_t>(), ""}},
      {{"data", dtypeName<double>(), "\"values\""}},
      values +
          (input.moving
               ? "x, y, z are where the probe is at the sample, back in the "
                 "domain through the opposite face along a periodic axis; "
                 "vx, vy, vz its velocity; cells those of its box, cut at the "
                 "domain. Outside the domain cells is 0 and the values are "
                 "NaN. A probe with points is on the line between the two "
                 "around the time, at the first one before them and at the "
                 "last one after, at rest. A probe on an orbit is on the "
                 "ellipse of periapsis, apoapsis and mu around center: "
                 "period is the time of a revolution of the orbit, which the "
                 "probe goes round speedup times faster, with the velocity of "
                 "the orbit, not sped up"
               : "It is at sampled_at. subdomains: the ranks of the box in "
                 "the run that wrote this description"));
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
