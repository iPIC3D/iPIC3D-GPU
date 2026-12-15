#ifndef IPIC3D_SOLVER_CONFIG_H
#define IPIC3D_SOLVER_CONFIG_H

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace iPic3D {

// Independent kernel capacities. The Arnoldi update passes its coefficients
// by value, and a halo launch passes its device pointers by value.
inline constexpr int kMaxRestartLength = 64;
inline constexpr int kHaloMaxBatch = 64;
inline constexpr int kEigenvaluePowerIterations = 20;

enum class MaxwellSolver { GMRES, FGMRESBlockJacobi, Chebyshev };

struct MaxwellSolverName {
  MaxwellSolver method;
  const char* name;
};
inline constexpr MaxwellSolverName kMaxwellSolvers[] = {
    {MaxwellSolver::GMRES, "GMRES"},
    {MaxwellSolver::FGMRESBlockJacobi, "FGMRESBlockJacobi"},
    {MaxwellSolver::Chebyshev, "Chebyshev"}};

struct KrylovOptions {
  int restartLength; // Arnoldi steps per cycle
  int maxRestarts;   // cycles including the first
  double tolerance;
};

struct CleaningSchedule {
  bool enabled = false;
  int interval = 10;

  // The reader validates the interval when enabled. A disabled correction
  // can have a zero interval. Restarts use the absolute simulation cycle.
  constexpr bool due(int cycle) const noexcept {
    return enabled && cycle % interval == 0;
  }
};

struct SmoothingConfig {
  double alpha = 1.0;
  int passes = 6;

  constexpr bool enabled() const noexcept { return alpha != 1.0 && passes > 0; }
};

struct KrylovWorkspace {
  std::size_t v, w, z;        // element counts of the bases and work vector
  int maxLength;              // largest active restart length
  std::size_t reductionSlots; // local dot products and norms

  // Host-only H, g, two Givens arrays and the global reduction result.
  constexpr std::size_t arnoldiSlots() const {
    const std::size_t m = maxLength;
    return m ? m * m + (m + 1) + 2 * m + (m + 1) : 0;
  }
};

// Derived from the effective bounds, after estimation or rescaling.
struct ChebyshevInterval {
  double theta, delta;

  constexpr ChebyshevInterval(double lo, double hi)
      : theta(0.5 * lo + 0.5 * hi), delta(0.5 * (hi - lo)) {}

  constexpr bool single() const { return delta <= 1e-12 * theta; }

  // A single eigenvalue only needs the inverse midpoint. Otherwise the
  // first operator coefficient is -2*rho/(delta*theta), with rho <= 1.
  // Leave room for its numerator even on an interval starting at zero.
  bool usable() const {
    if (!(theta > 0 && delta >= 0 && std::isfinite(theta) &&
          std::isfinite(1.0 / theta)))
      return false;
    if (single())
      return true;
    const double product = delta * theta;
    return product > 0 && std::isfinite(product) &&
           std::isfinite(2.0 / product);
  }
};

struct SolverConfig {
  MaxwellSolver method = MaxwellSolver::GMRES;
  KrylovOptions maxwell{20, 200, 1e-3};
  KrylovOptions cleaning{60, 66, 1e-6};
  CleaningSchedule divE, divB;
  SmoothingConfig smoothing;

  bool haloOverlap = false;
  double sourceGrowthLimit = 100.0;
  bool stopOnNonConvergence = true;

  int chebMaxIter = 20;
  double chebEigMin = 0.0; // non-positive selects 1
  double chebEigMax = 0.0; // non-positive selects power iteration
  int blockJacobiSweeps = 1;
  double blockJacobiOmega = 1.0;
  int poissonChebMaxIter = 20;
  double poissonChebRescaleEigMin = 1.0;
  double poissonChebRescaleEigMax = 1.0;
  double poissonChebEigRatio = 300.0; // non-positive disables the floor

  constexpr double maxwellEigMin() const {
    return chebEigMin > 0.0 ? chebEigMin : 1.0;
  }

  constexpr const char* name() const {
    for (const auto& entry : kMaxwellSolvers)
      if (entry.method == method)
        return entry.name;
    return "unknown";
  }

  constexpr bool cleaningEnabled() const noexcept {
    return divE.enabled || divB.enabled;
  }

  constexpr bool cleaningPreconditioned() const noexcept {
    return poissonChebMaxIter > 0;
  }

  // The solves run sequentially. Size each basis for its largest use, with
  // one extra vector for V. The schedules select the active cleaning grids.
  constexpr KrylovWorkspace workspace(std::size_t nMaxwell, std::size_t nDivE,
                                      std::size_t nDivB,
                                      std::size_t species) const {
    if (method == MaxwellSolver::Chebyshev)
      nMaxwell = 0;
    if (!divE.enabled)
      nDivE = 0;
    if (!divB.enabled)
      nDivB = 0;
    const auto nClean = std::max(nDivE, nDivB);
    const int m = nMaxwell ? maxwell.restartLength : 0;
    const int c = nClean ? cleaning.restartLength : 0;
    const int length = std::max(m, c);
    const auto zMaxwell =
        method == MaxwellSolver::FGMRESBlockJacobi ? m * nMaxwell : 0;
    const auto zCleaning = cleaningPreconditioned() ? c * nClean : 0;
    // Arnoldi uses length dots plus a norm, power iteration needs two slots.
    // The round-off check takes the RHS, three fields and (div E) all charges.
    const std::size_t norms = nClean ? 4 + (nDivE ? species : 0) : 2;
    return {std::max((m + 1) * nMaxwell, (c + 1) * nClean),
            std::max(nMaxwell, nClean), std::max(zMaxwell, zCleaning), length,
            std::max(std::size_t(length) + 1, norms)};
  }
};

inline constexpr SolverConfig kDefaultSolverConfig{};
static_assert(kDefaultSolverConfig.maxwell.restartLength <= kMaxRestartLength &&
              kDefaultSolverConfig.cleaning.restartLength <= kMaxRestartLength);

} // namespace iPic3D

#endif // IPIC3D_SOLVER_CONFIG_H
