#include "ParticleLoading.h"
#include "Collective.h"
#include "ConfigFile.h"
#include "RankSplit.h"
#include "solverConfigTest.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <set>
#include <vector>

namespace {
using namespace iPic3D::loading;

void profiles(ConfigFile input) {
  const Collective defaults(input);
  check(defaults.loadParticlesOnDevice() &&
            profile(defaults, 0) == Profile::Uniform,
        "default GPU GEM");
  input.add("ParticleInitialization", "host");
  input.add("Case", "HumpPert");
  const Collective hump(input);
  check(!hump.loadParticlesOnDevice() && profile(hump, 1) == Profile::Uniform,
        "host and HumpPert");
  input.add("Case", "GEMDoubleHarris");
  check(profile(Collective(input), 1) == Profile::DoubleHarris, "two sheets");
  for (const char* name : {"ForceFree", "NullPoints", "TaylorGreen"}) {
    input.add("Case", name);
    check(profile(Collective(input), 0) == Profile::Current, name);
  }
  input.add("Case", "GEMHarris");
  input.add("pertGEM", 0);
  input.add("currentFromAmpere", 0);
  check(profile(Collective(input), 0) == Profile::Uniform, "explicit drift");
  input.add("currentFromAmpere", 1);
  check(profile(Collective(input), 0) == Profile::Current, "Ampere current");
  input.add("spatiallyVaryingThermal", 1);
  input.add("B0y", 0);
  const Collective local(input);
  check(profile(local, 0) == Profile::LocalThermal &&
            profile(local, local.getNs()) == Profile::Pitch,
        "pressure and pitch");
}

void latticeAndIDs(ConfigFile input) {
  const RankSplit x{10, 4}, y{5, 1}, z{7, 2};
  input.add("nxc", x.cells);
  input.add("XLEN", x.ranks);
  input.add("nyc", y.cells);
  input.add("YLEN", y.ranks);
  input.add("nzc", z.cells);
  input.add("ZLEN", z.ranks);
  input.add("npcelx", "2 1 1 0");
  input.add("npcely", "3 1 1 1");
  input.add("npcelz", "5 1 1 1");
  input.add("rhoINIT", "1 1 1 0");
  input.add("rhoINJECT", "0 0 0 0");
  const Collective col(input);
  const int count = col.getNpcel(0);
  check(count == 30 && col.maxInitialParticles(3) == 0, "empty species");
  std::vector<int> seen(x.cells * y.cells * z.cells * count);
  std::set<cudaPclType_ID> ids;
  int largest = 0;
  for (int a = 0; a < x.ranks; ++a)
    for (int b = 0; b < z.ranks; ++b) {
      const int rank = a * z.ranks + b;
      ParticleIDGenerator generator{nullptr, rank, x.ranks * z.ranks, 0,
                                    col.getNs()};
      const int nx = x.cellsOf(a), ny = y.cells, nz = z.cellsOf(b);
      largest = std::max(largest, nx * ny * nz * count);
      Lattice lattice{{2, 3, 5}, {x.firstCell(a), 0, z.firstCell(b)},
                      count,     y.cells,
                      z.cells,   {},
                      {}};
      for (int p = 0; p < nx * ny * nz * count; ++p) {
        const auto site = lattice.site(p, ny, nz);
        const auto c = site.cell, sub = site.sub;
        const int offset = (sub.x * 3 + sub.y) * 5 + sub.z;
        check((((c.x - 1) * ny + c.y - 1) * nz + c.z - 1) * count + offset == p,
              "z-fastest layout");
        const auto slot = lattice.slot(site);
        check((slot & kInitialStream) == 0 && ++seen.at(slot) == 1,
              "global Philox slot");
        check(ids.insert(generator.idFromSequence(p)).second,
              "initial ID collision");
      }
    }
  check(ids.size() == seen.size() && largest == col.maxInitialParticles(0),
        "all slots on uneven ranks");
  for (int rank = 0; rank < x.ranks * z.ranks; ++rank) {
    ParticleIDGenerator generator{nullptr, rank, x.ranks * z.ranks, 0,
                                  col.getNs()};
    check(
        ids.insert(generator.idFromSequence(col.maxInitialParticles(0))).second,
        "inflow ID after initial range");
  }
}

// A rounded reciprocal alone can move a subcell by one ulp.
void fractions() {
  Lattice lattice{};
  for (int n : {1, 2, 3, 5, 7, 10, 31, 255, 256, 257, 65537, INT_MAX}) {
    lattice.perCell = {n, n, n};
    for (int i : {0, n / 3, n / 2, n - 1}) {
      const auto f = lattice.perCell.fractions({i, i, i});
      const double direct = (i + .5) / n;
      check(f.x == direct && f.y == direct && f.z == direct,
            "subcell fraction");
    }
  }
}

void physics() {
  // Separate multiply and add rounds this cold drift just below c. The GPU
  // rejection loop uses FMA and would reject it on every attempt.
  const Distribution cold{{.0009, 0., .99999959499991797}, {}};
  check(cold.driftSquared() == 1. &&
            !subluminal(cold.velocity({.125, .25, .5}).squared(), 1.),
        "cold drift at the rounded speed cutoff");

  Initial load{};
  load.source.lattice = {{2, 2, 2}, {}, 8, 1, 1, {2, 4, 8}, {1, 2, 4}};
  load.start = {1, 2, 3};
  load.source.distribution = {{.1, .2, .3}, {.4, .5, .6}};
  load.chargeSign = -1.;
  load.profile = Profile::DoubleHarris;
  load.halfLy = 3;
  const auto site = load.source.lattice.site(0, 1, 1);
  const auto pos = load.position(site);
  check(pos.x == 1.5 && pos.y == 3 && pos.z == 5, "centred subcell");
  check(load.prescribed(3).drift.z == .3 && load.prescribed(4).drift.z == -.3,
        "upper sheet sign");
  double rho[64]{}, j[64]{}, zero[64]{}, pressure[64]{};
  const Nodes nodes{rho, j, zero, zero, pressure, zero, zero, 4, 4};
  check(currentDistribution(load, nodes, site, false).drift.x == 0.,
        "empty current");
  for (int i = 0; i < 64; ++i) {
    j[i] = 1;
    rho[i] = i / 16 + (i / 4) % 4 + i % 4;
    pressure[i] = .25 * rho[i];
  }
  const auto d = currentDistribution(load, nodes, site, true);
  check(nodes.cellDensity(site.cell) == 4.5 && d.drift.x == -1. / 3.75 &&
            d.thermal.x == .5 && d.thermal.y == 0.,
        "cell charge vs subcell drift and pressure");
  check(currentDistribution(load, nodes, site, false).thermal.x == .4,
        "fixed temperature");
  std::fill_n(rho, 64, 0.);
  check(!subluminal(
            currentDistribution(load, nodes, site, false).drift.squared(), 1.),
        "current at zero density");
  load.parallel = .3;
  load.perpendicular = .4;
  check(
      std::abs(load.velocity(Profile::Pitch, {}, [] { return .7; }).squared() -
               .25) < 1e-14,
      "pitch energy");
  // Four uniforms per attempt, no sharing of the unused fourth normal.
  const double draws[] = {.9, 0, 0, 0, 0, 0, 0, 0};
  int next = 0;
  const Distribution hot{{}, {1, 1, 1}};
  const auto v = hot.sample(1., [&] {
    check(next < 8, "draw order");
    return draws[next++];
  });
  check(v.squared() == 0 && next == 8 && !subluminal(1., 1.) &&
            std::isfinite(maxwellianRadius(1.)),
        "subluminal rejection and bounded tail");
}
} // namespace

void testParticleLoading(const ConfigFile& input) {
  profiles(input);
  latticeAndIDs(input);
  fractions();
  physics();
}
