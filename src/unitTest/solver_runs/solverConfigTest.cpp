#include "solverConfigTest.h"
#include "Collective.h"
#include "ConfigFile.h"
#include "MPIdata.h"
#include "SolverConfig.h"
#include <cstdio>

void check(bool ok, const char* message) {
  if (!ok) {
    std::fprintf(stderr, "solver_config failed: %s\n", message);
    MPIdata::exit(1);
  }
}

namespace {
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
  testParticleLoading(input);
  MPIdata::finalize_mpi();
}
