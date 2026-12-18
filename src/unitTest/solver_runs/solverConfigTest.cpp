#include "solverConfigTest.h"
#include "CellSortLayout.cuh"
#include "Collective.h"
#include "ConfigFile.h"
#include "EMfields3D.h"
#include "ExosphereIonization.h"
#include "MPIdata.h"
#include "ParticleAppend.cuh"
#include "ParticleArrayConfig.h"
#include "ParticleSoADevice.cuh"
#include "RestartRemapPlan.h"
#include "SolverConfig.h"
#include "aligned_vector.h"
#include <climits>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <unistd.h>

static_assert(stencilIdx(2, 3, 4, 4, 5) == 59);
static_assert(stencilIdx(32767, 255, 255, 256, 256) == INT_MAX);
static_assert(stencilIdx(65535u, 255u, 255u, 256u, 256u) == UINT32_MAX);

void check(bool ok, const char* message) {
  if (!ok) {
    std::fprintf(stderr, "solver_config failed: %s\n", message);
    MPIdata::exit(1);
  }
}

namespace {
void testParticleStorage() {
  using ParticleArrayConfig::capacity;
  check(capacity(0) == 0 && capacity(64) == 64 && capacity(65) == 128 &&
            capacity(33357825) == 33357888,
        "particle capacity uses exact counts past the float precision limit");
  using Host = vector_cudaParticleType_registered;
  static_assert(Host::roundedCapacity(0) == 0 &&
                Host::roundedCapacity(65) == 72);
  static_assert(Host::roundedCapacity(INT_MAX - 7) == INT_MAX - 7);
  try {
    Host::roundedCapacity(INT_MAX - 6);
    check(false, "unrepresentable host capacity must be rejected");
  } catch (const std::length_error&) {
  }
  check(ParticleStorage::bytes(capacity(65), false) == 7168 &&
            ParticleStorage::bytes(capacity(65), true) == 8192 &&
            ParticleStorage::bytes(capacity(134217728), true) == (8ULL << 30),
        "particle payload uses capacity and the optional ID");
}

void testInjectionLimit() {
  using ParticleStorage::Append;
  using ParticleStorage::injectionLimit;
  Append p;
  p.capacity =
      ParticleArrayConfig::capacity(8 * ParticleArrayConfig::RESIZE_THRESHOLD);
  p.maxInjection = 7;
  const size_t one = DeviceArray<SpeciesParticle>::allocationSize(
                         1, ParticleArrayConfig::RESIZE_FACTOR) *
                     sizeof(SpeciesParticle);
  const size_t freeForOne = one * 5 / 4;
  check(injectionLimit({p}, 0) == 0 &&
            injectionLimit({p}, freeForOne - 1) == 0 &&
            injectionLimit({p}, freeForOne) == 1 &&
            injectionLimit({p}, SIZE_MAX) == 7,
        "exhaustion cannot remove the user cap");
  Append mpi = p;
  mpi.maxInjection = 0;
  mpi.incoming = 1;
  check(injectionLimit({mpi, p, p}, 3 * freeForOne - 1) == 0 &&
            injectionLimit({mpi, p, p}, 3 * freeForOne) == 1,
        "reserve MPI arrivals before both members of a pair");
  p.staging = 7;
  check(injectionLimit({p}, 2) == 7, "reuse existing storage");
  const auto threshold = p.capacity / ParticleArrayConfig::RESIZE_THRESHOLD;
  p.resident = static_cast<uint32_t>(std::ceil(threshold)) - 1;
  check(injectionLimit({p}, 2) == 0, "growth at the resize threshold");
  p.resident = Larray<cudaParticleType>::maxCapacity - 1;
  p.capacity = ParticleArrayConfig::capacity(p.resident);
  p.incoming = 1;
  check(injectionLimit({p}, SIZE_MAX) == 0,
        "MPI arrivals fill the last aligned host slot before injection");

  // A tracked, initially empty species needs live storage and its first
  // sort allocation. The independent staging buffer already has space.
  Append tracked;
  tracked.tracked = true;
  tracked.staging = tracked.maxInjection = 1;
  tracked.sortCells = 64;
  const auto cap =
      ParticleArrayConfig::capacity(ParticleArrayConfig::RESIZE_FACTOR);
  const size_t initial = ParticleStorage::bytes(cap, true) +
                         cap * sizeof(departureArrayElementType) +
                         CellSort::bytes(tracked.sortCells, cap);
  const size_t freeForGrowth = initial * 5 / 4;
  check(injectionLimit({tracked}, freeForGrowth - 1) == 0 &&
            injectionLimit({tracked}, freeForGrowth) == 1,
        "first allocation includes IDs, flags and sorting");
}

void testExosphere(ConfigFile input) {
  input.add("AddExosphereInjection", 1);
  input.add("ns_solar_wind", 2);
  input.add("ns_planetary", 2);
  input.add("Planet_radius", 1);
  input.add("RmaxExosphereInjection", 2);
  input.add("NeutralSurfaceDensity", "1e12 1e12");
  input.add("ExosphericScaleHeight", "1 1");
  input.add("MacroParticleWeightRatio", "1 1");
  input.add("PhotoionizationFrequency", "1 1");
  input.add("MaxExosphereParticlesPerSpecies", 7);
  Collective col(input);
  VCtopology3D topology(col);
  topology.setup_vctopology(MPIdata::get_PicGlobalComm());
  Grid3DCU grid(&col, &topology);
  ExosphereIonization source(&col, &grid, &topology);
  // The unbounded count in one cell exceeds INT_MAX. Exhaustion must clear
  // the previous sample and both partners must resume with identical draws.
  for (int cap : {col.exosphere().limit, 0, 1, 7}) {
    const auto& a = source.sampleIonizedParticles(2, cap);
    const auto& b = source.sampleIonizedParticles(3, cap);
    check(a.size() == size_t(cap) && a.size() == b.size() &&
              source.getTotalInjectedCharge() == 0.,
          "bounded paired injection, including zero");
    for (size_t i = 0; i < a.size(); ++i)
      check(a[i].get_x() == b[i].get_x() && a[i].get_y() == b[i].get_y() &&
                a[i].get_z() == b[i].get_z() && a[i].get_q() < 0. &&
                a[i].get_q() == -b[i].get_q(),
            "coincident charges of opposite sign");
  }
}

/** The cycles of the outputs of a run of 7 cycles: the multiples of their
 *  interval and the first and last cycles; a checkpoint at the last cycle
 *  only as the final one (CallFinalize). */
void testOutputCycles(ConfigFile input) {
  input.add("ncycles", 7);
  input.add("DiagnosticsOutputCycle", 5);
  input.add("RestartOutputCycle", 7);
  input.add("CallFinalize", 0);
  const Collective col(input);
  check(col.firstCycle() == 0 && col.lastCycle() == 7 && col.outputDue(0, 5) &&
            col.outputDue(5, 5) && col.outputDue(7, 5) &&
            !col.outputDue(6, 5) && !col.outputDue(7, 0),
        "an output at the multiples of its interval, the first and the last "
        "cycle");
  check(col.diagnostics_due(7) && !col.diagnostics_due(6),
        "energy diagnostics at the last cycle");
  check(col.checkpointDue(0) && !col.checkpointDue(7),
        "no checkpoint at the last cycle without CallFinalize");
}

void testGridStorage() {
  // Exercise the arithmetic without allocating the large grids.
  static_assert(!CellSort::supports(0) && CellSort::supports(4194304) &&
                !CellSort::supports(4194305));
  constexpr int records = PackedField::records(451, 451, 451);
  static_assert(PackedField::bytes(records) ==
                2191860000ULL * sizeof(cudaFieldType));
  static_assert(PackedField::offset(records - 2, 7, 5) == 2191859999ULL);
  // The host chooses the small kernel only if every plane fits.
  constexpr size_t limit = (size_t(UINT32_MAX) + 1) / Moments::Count;
  static_assert(Moments::Layout{limit}.fits32());
  static_assert(!Moments::Layout{limit + 1}.fits32());
  static_assert(Moments::Layout{limit}.offset<uint32_t>(Moments::Pzz) ==
                limit * Moments::Pzz);
  constexpr Moments::Layout moments{755 * 755 * 755};
  static_assert(!moments.fits32());
  static_assert(moments.bytes() == 4303688750ULL * sizeof(cudaMomentType));
  static_assert(moments.offset(Moments::Pzz) + moments.nodes - 1 ==
                4303688749ULL);
  check(CellSort::tiles(511) == 1 && CellSort::tiles(512) == 1 &&
            CellSort::tiles(513) == 2 &&
            CellSort::tiles(CellSort::MaxCells) == 8192,
        "sort tile boundaries");
  const auto extraTile = CellSort::bytes(513, 64) - CellSort::bytes(512, 64);
#if defined(IPIC3D_GPU_CYCLE_DIAGNOSTICS)
  check(extraTile == 5 * sizeof(int), "sort diagnostic tile snapshot");
#else
  check(extraTile == 4 * sizeof(int), "sort tile storage");
#endif

  const iPic3D::LocalGrid grid({5, 3, 1});
  const bool flat[3] = {false, false, true};
  check(grid.cells() == 105 && grid.nodes() == 192 &&
            grid.maxwellRows() == 144 && grid.interiorCells() == 15 &&
            grid.divBRows(flat) == 24,
        "distinct flat-axis row counts");
  iPic3D::SolverConfig config;
  auto storage = [&] { return EMfields3D::storage(grid, flat, 2, config); };
  const auto base = storage();
  const auto k = config.workspace(144, 15, 24, 2);
  const size_t words =
      (34 + 20) * 192 + 16 * 105 + 2 * 144 + 2 + k.v + k.w + k.reductionSlots;
  check(base.device == words * sizeof(cudaSolverType) && base.lazy == 0,
        "persistent field storage");
  const size_t m = k.maxLength;
  const size_t host = (16 + 20) * 192 + 4 * 105 + 2 + k.reductionSlots + m * m +
                      2 * (m + 1) + 2 * m;
  check(base.host == host * sizeof(double) + sizeof(MUdotSets::value_type),
        "host fields and pinned reductions");
  config.smoothing.alpha = 0.5;
  check(storage().device - base.device == 3 * 192 * sizeof(cudaSolverType),
        "three smoothed field arrays");
  config.method = iPic3D::MaxwellSolver::Chebyshev;
  check(storage().lazy == 4 * 144 * sizeof(cudaSolverType),
        "Chebyshev storage");
  config.method = iPic3D::MaxwellSolver::FGMRESBlockJacobi;
  const auto single = storage();
  check(single.lazy == (9 * 192 + 144 * size_t(config.maxwell.restartLength)) *
                           sizeof(cudaSolverType),
        "Jacobi inverse and FGMRES basis");
  config.blockJacobiSweeps = 2;
  check(storage().lazy == single.lazy,
        "additional Jacobi sweeps reuse idle Arnoldi vectors");
  config.divB.enabled = config.divE.enabled = true;
  const auto cleaning = config.workspace(144, 15, 24, 2);
  const size_t delta = 192 + 2 * (24 + 15) + (1 + 8 + 6 + 4) + cleaning.v -
                       k.v + cleaning.w - k.w + cleaning.reductionSlots -
                       k.reductionSlots;
  check(storage().device - single.device == delta * sizeof(cudaSolverType),
        "flat cleaning storage, shared basis and scratch");
}

void testRestartPlan() {
  RestartMeshMetadata source;
  source.xlen = source.nranks = 3;
  source.nxc = 11;
  source.nyc = 5;
  source.nzc = 1;
  source.ns = 2;
  auto destination = source;
  destination.xlen = 6;
  destination.ylen = 2;
  destination.nranks = 12;
  for (int rank = 0; rank < destination.nranks; ++rank) {
    const RestartRemapPlan plan(source, destination, rank);
    // Enumerate each active point independently. The final global node
    // belongs to the last source rank, shared nodes to the upper rank.
    auto verify = [&](const auto& copies, const RestartBox3D& box) {
      for (int i = box.x.begin; i < box.x.end; ++i)
        for (int j = box.y.begin; j < box.y.end; ++j)
          for (int k = box.z.begin; k < box.z.end; ++k) {
            int hits = 0;
            for (const auto& copy : copies) {
              const auto& g = copy.global;
              if (i >= g.x.begin && i < g.x.end && j >= g.y.begin &&
                  j < g.y.end && k >= g.z.begin && k < g.z.end) {
                ++hits;
                check(copy.sourceRank == i / 4, "uneven restart ownership");
              }
            }
            check(hits == 1, "restart covers each local point exactly once");
          }
    };
    verify(plan.nodeCopies(), plan.destinationBox().activeNodes);
    verify(plan.cellCopies(), plan.destinationBox().activeCells);
  }
  source.xlen = source.nranks = 4;
  source.nxc = 5;
  check(!source.valid(), "restart split cannot leave a rank empty");
}

void testCheckpointFallback() {
  namespace fs = std::filesystem;
  const auto dir = fs::temp_directory_path() /
                   ("ipic-checkpoint-" + std::to_string(getpid()));
  check(fs::create_directory(dir), "create private checkpoint folder");
  RestartMeshMetadata mesh;
  mesh.nxc = mesh.nyc = mesh.nzc = mesh.ns = 1;
  for (const auto& backend : kFileBackends) {
    if (!backend.built)
      continue;
    RestartSlotManager slots;
    slots.init(dir.string(), &backend, 0, mesh, nullptr);
    for (int cycle : {1, 2}) {
      auto target = slots.beginWrite(cycle);
      const fs::path file = slots.prepareRankFile(target);
      if (backend.backend == FileBackend::ADIOS2) {
        fs::create_directory(file);
        for (const char* name : kAdiosRankFiles)
          std::ofstream(file / name).put('x');
      } else {
        std::ofstream(file).put('x');
      }
      slots.completeWrite(target);
    }
    std::string report;
    auto latest = [&] {
      return RestartSlotManager::resolve(dir.string(), "", report);
    };
    check(latest().cycle == 2, "select most recent valid checkpoint");
    const auto manifest = dir / "restart_B" / "manifest.json";
    std::ifstream in(manifest);
    const std::string original((std::istreambuf_iterator<char>(in)), {});
    auto corrupt = [&](const std::string& field,
                       const std::string& replacement) {
      auto text = original;
      text.replace(text.find(field), field.size(), replacement);
      std::ofstream(manifest) << text;
      check(latest().cycle == 1 &&
                report.find("Falling back") != std::string::npos,
            "invalid checkpoint falls back to the previous slot");
    };
    corrupt("\"cycle\": 2", "\"cycle\": 2, \"cycle\": 1");
    corrupt("\"cycle\": 2", "\"cycle\": 4294967298");
    corrupt("\"cycle\": 2", "\"cycle\": 999999999999999999999999");
    corrupt("\"nranks\": 1", "\"nranks\": 2");
    corrupt("\"ns\": 1", "\"ns\": 0");
    corrupt("\"particlesSortedByActiveCell\": true",
            "\"particlesSortedByActiveCell\": false");
    std::ofstream(manifest) << original.substr(0, original.rfind('}'));
    check(latest().cycle == 1, "reject a truncated outer manifest");
    std::ofstream(manifest) << original;
    const auto path = manifest.parent_path() / backend.rankFileName(0);
    const auto file = backend.backend == FileBackend::ADIOS2
                          ? path / kAdiosRankFiles[0]
                          : path;
    fs::resize_file(file, 0);
    check(latest().cycle == 1, "reject empty rank data or BP5 index");
    fs::remove(file);
    check(latest().cycle == 1, "reject missing rank data or BP5 index");
    fs::create_directory(file);
    check(latest().cycle == 1, "reject a directory in place of a rank file");
    fs::remove_all(dir / "restart_A");
    fs::remove_all(dir / "restart_B");
  }
  fs::remove_all(dir);
}

void testConversions() {
  ConfigFile config;
  config.add("k", " +42 ");
  check(config.read<int>("k") == 42 && config.read<int>("absent", 7) == 7,
        "integer and absent default");
  int value = 0;
  check(config.readInto(value, "k") && value == 42 &&
            !config.readInto(value, "absent") && value == 42 &&
            !config.readInto(value, "absent", 7) && value == 7,
        "readInto preserves or replaces a missing value as requested");
  const auto rejects = [](const char* key, auto read) {
    try {
      read();
      return false;
    } catch (const ConfigFile::InputError& e) {
      return std::string(e.what()).find(key) != std::string::npos;
    }
  };
  check(rejects("absent", [&] { config.read<int>("absent"); }),
        "missing required input names its key");
  config.add("k", "-1.25e+2");
  check(config.read<double>("k") == -125., "scientific notation");
  for (const char* text : {"", "x", "7.5", "3+4", "1 2", "+-3", "6garbage",
                           "2147483648", "-2147483649"}) {
    config.add("k", text);
    check(rejects("k needs", [&] { config.read("k", 0); }),
          "invalid integer must not select a default");
  }
  for (const char* text : {"", "nan", "-inf", "1e999", "1e-9999", "+-.5", "2e",
                           ".5s", "1.0.5", "1\n2"}) {
    config.add("k", text);
    check(rejects("k needs", [&] { config.read("k", 0.); }),
          "invalid real must not select a default");
  }
  std::vector<int> counts;
  check(ConfigFile::readList("1 +2\n-3", counts) &&
            counts == std::vector<int>{1, 2, -3} &&
            !ConfigFile::readList("1 2.5", counts) &&
            !ConfigFile::readList("3+4", counts),
        "integer tokens in lists");
  std::vector<double> numbers;
  check(ConfigFile::readList(" 1\t+.5\n-3e2 0e-9999 ", numbers) &&
            numbers == std::vector<double>{1., .5, -300., 0.} &&
            !ConfigFile::readList("1.0.5", numbers) &&
            !ConfigFile::readList("1 -2e-9999", numbers) &&
            !ConfigFile::readList("1 2e999", numbers),
        "scalar boundaries and finite values in lists");

  for (const char* text : {"0", "FaLsE", "F", "no", "N", "None"}) {
    config.add("k", text);
    check(!config.read<bool>("k"), "legacy false flag");
  }
  for (const char* text : {"1", "TRUE", "t", "Yes", "y"}) {
    config.add("k", text);
    check(config.read<bool>("k"), "legacy true flag");
  }
  bool enabled = true;
  config.readSwitch("absent", enabled);
  check(enabled, "missing binary flag keeps its default");
  for (const char* text : {"01", "+1", "true", "yes", "1 0", ""}) {
    config.add("k", text);
    check(rejects("k must", [&] { config.readSwitch("k", enabled); }),
          "binary switches require exactly 0 or 1");
  }
}

void testFieldOptions(ConfigFile input) {
  using iPic3D::ChebyshevInterval;
  const ChebyshevInterval almost(1, std::nextafter(1., 2.));
  check(almost.usable() && almost.single() && !ChebyshevInterval(1, 3).single(),
        "single eigenvalue threshold");
  check(ChebyshevInterval(1e308, 1e308).usable(),
        "a representable midpoint even when the sum overflows");
  check(!ChebyshevInterval(2, 1).usable() &&
            !ChebyshevInterval(1e-160, 1.6e-154).usable() &&
            !ChebyshevInterval(1e-200, 2e-200).usable() &&
            !ChebyshevInterval(1e200, 2e200).usable(),
        "inverted and unrepresentable Chebyshev denominators");
  for (const auto* key :
       {"Smooth", "SmoothNiter", "PoissonCorrection", "divBCorrection",
        "PoissonCorrectionCycle", "divBCorrectionCycle", "TrackParticleID"})
    input.remove(key);
  const Collective defaults(input);
  const auto& base = defaults.getSolverConfig();
  check(!base.cleaningEnabled() && base.divE.interval == 10 &&
            base.divB.interval == 10 && !base.smoothing.enabled() &&
            base.smoothing.alpha == 1. && base.smoothing.passes == 6 &&
            !defaults.getTrackParticleID(0),
        "field and ID defaults");

  input.add("PoissonCorrection", "yes");
  input.add("PoissonCorrectionCycle", 3);
  input.add("divBCorrectionCycle", 0);
  input.add("Smooth", 0.5);
  input.add("SmoothNiter", 0);
  input.add("TrackParticleID", "y");
  input.add("ParticleMerging", "NoNe");
  const Collective electric(input);
  const auto& e = electric.getSolverConfig();
  check(e.cleaningEnabled() && e.divE.due(0) && e.divE.due(6) &&
            !e.divE.due(5) && !e.divB.due(0) && !e.smoothing.enabled() &&
            electric.getSmooth() == .5,
        "electric correction and zero passes");
  check(!electric.getParticleMerging() && electric.getTrackParticleID(3),
        "case-insensitive flag and broadcast mask");
  check(e.workspace(300, 72, 100, 4).z == 60 * 72, "inactive magnetic grid");

  input.add("divBCorrection", "yes");
  input.add("divBCorrectionCycle", 2);
  const double alpha = std::nextafter(1., 0.);
  input.add("Smooth", alpha);
  input.add("SmoothNiter", 3);
  input.add("TrackParticleID", "f TrUE");
  const Collective both(input);
  const auto& b = both.getSolverConfig();
  check(b.divE.due(0) && b.divB.due(0) && !b.divE.due(2) && b.divB.due(2) &&
            b.divE.due(3) && !b.divB.due(3) && b.divE.due(6) && b.divB.due(6),
        "independent cleaning schedules");
  check(b.smoothing.alpha == alpha && b.smoothing.enabled(),
        "adding a coefficient just below one must not disable smoothing");
  check(!both.getTrackParticleID(0) && both.getTrackParticleID(1) &&
            !both.getTrackParticleID(2),
        "short mask leaves missing species off");

  input.add("PoissonCorrection", "no");
  input.add("Smooth", 1.);
  input.add("TrackParticleID", "1 n No 1 0");
  const Collective magnetic(input);
  const auto& m = magnetic.getSolverConfig();
  check(!m.divE.enabled && m.divB.enabled && !m.smoothing.enabled() &&
            m.workspace(300, 120, 100, 4).z == 60 * 100,
        "magnetic correction only and identity filter");
  check(magnetic.getTrackParticleID(0) && !magnetic.getTrackParticleID(1) &&
            !magnetic.getTrackParticleID(2) && magnetic.getTrackParticleID(3) &&
            !magnetic.getTrackParticleID(4),
        "extra mask entries ignored");
}

void testConfig(ConfigFile input) {
  for (const char* key :
       {"SolverType", "GMRESRestartLength", "GMRESMaxRestarts",
        "DivCleaningRestartLength", "DivCleaningMaxRestarts"})
    input.remove(key);

  const Collective original(input);
  const auto& defaults = original.getSolverConfig();
  check(defaults.method == iPic3D::MaxwellSolver::GMRES &&
            defaults.maxwell.restartLength == 20 &&
            defaults.maxwell.maxRestarts == 200 &&
            defaults.cleaning.restartLength == 60 &&
            defaults.cleaning.maxRestarts == 66,
        "backwards-compatible defaults");
  auto work = defaults.workspace(300, 72, 100, 4);
  check(work.v == 21 * 300 && work.z == 0 && work.maxLength == 20,
        "unpreconditioned Maxwell without cleaning");

  input.add("SolverType", "FGMRESBlockJacobi");
  input.add("GMRESRestartLength", 1);
  input.add("GMRESMaxRestarts", 7);
  input.add("GMREStol", 1e-5);
  input.add("DivCleaningRestartLength", iPic3D::kMaxRestartLength);
  input.add("DivCleaningMaxRestarts", 11);
  input.add("DivCleaningTol", 1e-8);
  input.add("PoissonCorrection", "yes");
  input.add("divBCorrection", "yes");
  input.add("BlockJacobiSweeps", 3);
  const Collective tuned(input);
  const auto& cfg = tuned.getSolverConfig();
  check(cfg.method == iPic3D::MaxwellSolver::FGMRESBlockJacobi &&
            cfg.blockJacobiSweeps == 3 && cfg.maxwell.restartLength == 1 &&
            cfg.maxwell.maxRestarts == 7 && cfg.maxwell.tolerance == 1e-5 &&
            cfg.cleaning.maxRestarts == 11 && cfg.cleaning.tolerance == 1e-8,
        "independent Maxwell and cleaning settings");
  work = cfg.workspace(300, 72, 100, 4);
  constexpr auto limit = iPic3D::kMaxRestartLength;
  check(work.v == (limit + 1) * 100 && work.z == limit * 100 &&
            work.maxLength == limit,
        "cleaning dominates both bases");
  work = cfg.workspace(300, 0, 0, 4);
  check(work.v == 600 && work.z == 300 && work.maxLength == 1,
        "single-step flexible Maxwell without cleaning");

  for (int steps : {0, -1}) {
    auto identity = cfg;
    identity.poissonChebMaxIter = steps;
    work = identity.workspace(300, 72, 100, 4);
    check(work.v == (limit + 1) * 100 && work.z == 300,
          "identity cleaning leaves Z sized for Block-Jacobi alone");
    identity.method = iPic3D::MaxwellSolver::GMRES;
    work = identity.workspace(300, 72, 100, 4);
    check(work.v == (limit + 1) * 100 && work.z == 0,
          "identity cleaning and GMRES share V without Z");
  }

  input.add("GMRESRestartLength", limit);
  input.add("DivCleaningRestartLength", 1);
  const Collective reversed(input);
  work = reversed.getSolverConfig().workspace(300, 72, 0, 4);
  check(work.v == (limit + 1) * 300 && work.z == limit * 300 &&
            work.maxLength == limit,
        "flexible Maxwell dominates both bases");

  input.add("SolverType", "Chebyshev");
  const Collective cheb(input);
  work = cheb.getSolverConfig().workspace(300, 72, 0, 4);
  check(work.v == 144 && work.w == 72 && work.z == 72 && work.maxLength == 1 &&
            work.reductionSlots == 8,
        "short cleaning basis still has space for all charge norms");
  work = cheb.getSolverConfig().workspace(300, 0, 0, 4);
  check(!work.v && !work.w && !work.z && !work.maxLength &&
            work.reductionSlots >= 2,
        "Chebyshev alone needs power iteration scratch but no Krylov basis");
}
} // namespace

int main(int argc, char** argv) {
  MPIdata::init(&argc, &argv);
  check(argc == 2, "expected one input deck");
  ConfigFile input(argv[1]);
  for (const char* key : {"XLEN", "YLEN", "ZLEN"})
    input.add(key, 1);
  testConversions();
  testFieldOptions(input);
  testConfig(input);
  testParticleStorage();
  testInjectionLimit();
  testExosphere(input);
  testOutputCycles(input);
  testGridStorage();
  testRestartPlan();
  testCheckpointFallback();
  testParticleLoading(input);
  MPIdata::finalize_mpi();
}
