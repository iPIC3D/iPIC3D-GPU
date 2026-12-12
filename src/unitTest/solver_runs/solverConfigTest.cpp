#include "solverConfigTest.h"
#include "Collective.h"
#include "ConfigFile.h"
#include "MPIdata.h"
#include "RestartRemapPlan.h"
#include "SolverConfig.h"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <unistd.h>

void check(bool ok, const char* message) {
  if (!ok) {
    std::fprintf(stderr, "solver_config failed: %s\n", message);
    MPIdata::exit(1);
  }
}

namespace {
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

void testConfig(ConfigFile input) {
  for (const char* key :
       {"SolverType", "GMRESRestartLength", "GMRESMaxRestarts",
        "DivCleaningRestartLength", "DivCleaningMaxRestarts"})
    if (input.keyExists(key))
      input.remove(key);

  const Collective original(input);
  const auto& defaults = original.getSolverConfig();
  check(defaults.method == iPic3D::MaxwellSolver::GMRES &&
            defaults.maxwell.restartLength == 20 &&
            defaults.maxwell.maxRestarts == 200 &&
            defaults.cleaning.restartLength == 60 &&
            defaults.cleaning.maxRestarts == 66,
        "backwards-compatible defaults");
  auto work = defaults.workspace(300, 0, 0, 4);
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
  testConfig(input);
  testRestartPlan();
  testCheckpointFallback();
  testParticleLoading(input);
  MPIdata::finalize_mpi();
}
