#include "ExosphereIonization.h"

#include "Collective.h"
#include "Grid3DCU.h"
#include "VCtopology3D.h"
#include "ipicmath.h"
#include <algorithm>
#include <cassert>
#include <cmath>

ExosphereIonization::ExosphereIonization(const Collective* collective,
                                         const Grid3DCU* localGrid,
                                         const VCtopology3D* topology)
    : col(*collective), grid(*localGrid), states(col.exosphere().count) {
  // Identical draws for each neutral pair give coincident positions. Keep
  // the velocity draw count independent of thermal and drift parameters.
  for (int i = 0; i < col.exosphere().count; ++i) {
    std::seed_seq seed{topology->getCartesian_rank(),
                       iPic3D::ExosphereConfig::parentIndex(i), 0x50494333};
    states[i].rng.seed(seed);
  }
}

int ExosphereIonization::localIndex(int species) const {
  const int local = species - col.exosphere().firstSpecies;
  assert(local >= 0 && local < col.exosphere().count);
  return local;
}

int ExosphereIonization::getLastInjectedCount(int species) const {
  return static_cast<int>(states[localIndex(species)].particles.size());
}

// Sum only on request, preserving the original order of addition.
double ExosphereIonization::getSpeciesInjectedCharge(int species) const {
  double charge = 0.;
  for (const auto& p : states[localIndex(species)].particles)
    charge += p.get_q();
  return charge;
}

double ExosphereIonization::getTotalInjectedCharge() const {
  double total = 0.;
  for (int i = 0; i < col.exosphere().count; ++i)
    total += getSpeciesInjectedCharge(col.exosphere().firstSpecies + i);
  return total;
}

static void sampleMaxwellian(double& u, double& v, double& w, double ut,
                             double vt, double wt, double u0, double v0,
                             double w0, std::mt19937_64& rng,
                             std::uniform_real_distribution<double>& dist) {
  // Box-Muller pair 1 → (u, v)
  // dist(rng) generates [0, 1).  1.0 - dist(rng) gives (0, 1] to avoid log(0).
  const double r1 = std::sqrt(-2.0 * std::log(1.0 - dist(rng)));
  const double theta1 = 2.0 * M_PI * dist(rng);
  u = u0 + ut * r1 * std::cos(theta1);
  v = v0 + vt * r1 * std::sin(theta1);

  // Box-Muller pair 2 → w  (discard the second variate)
  const double r2 = std::sqrt(-2.0 * std::log(1.0 - dist(rng)));
  const double theta2 = 2.0 * M_PI * dist(rng);
  w = w0 + wt * r2 * std::cos(theta2);
}

const std::vector<SpeciesParticle>&
ExosphereIonization::sampleIonizedParticles(int species, int maxToAdd) {
  auto& [rng, buffer] = states[localIndex(species)];
  buffer.clear();
  const auto& config = col.exosphere();
  const auto& parent = config.source(species);
  if (maxToAdd <= 0 || !parent.rate)
    return buffer;

  const double charge =
      iPic3D::chargeSign(col.getQOM(species)) * parent.chargeMagnitude;
  const double radius = col.getPlanet_radius();
  const double ut = col.getUth(species), vt = col.getVth(species),
               wt = col.getWth(species);
  const double u0 = col.getU0(species), v0 = col.getV0(species),
               w0 = col.getW0(species);
  const double dx = grid.getDX(), dy = grid.getDY(), dz = grid.getDZ();

  // Keep the moment stencil inside the local nodes, including roundoff at
  // the domain faces. Limit the inset for very small physical domains.
  const auto inset = [](double spacing) {
    return std::min(1e-12, 0.25 * spacing);
  };
  const double xLo = grid.getXstart() + inset(dx),
               xHi = grid.getXend() - inset(dx);
  const double yLo = grid.getYstart() + inset(dy),
               yHi = grid.getYend() - inset(dy);
  const double zLo = grid.getZstart() + inset(dz),
               zHi = grid.getZend() - inset(dz);
  std::uniform_real_distribution<double> uniform(0., 1.);
  int remaining = maxToAdd;
  for (int ix = 1; ix < grid.getNXC() - 1; ++ix) {
    const double x = grid.getGlobalXC(ix) - col.getx_center_planet();
    for (int iy = 1; iy < grid.getNYC() - 1; ++iy) {
      const double y = grid.getGlobalYC(iy) - col.gety_center_planet();
      const double xySquared = x * x + y * y;
      if (xySquared >= config.outerSquared)
        continue;
      for (int iz = 1; iz < grid.getNZC() - 1; ++iz) {
        const double z = grid.getGlobalZC(iz) - col.getz_center_planet();
        const double squared = xySquared + z * z;
        if (squared <= config.innerSquared || squared >= config.outerSquared)
          continue;
        const double distance = std::sqrt(squared);
        if (distance <= radius)
          continue;
        const double density =
            parent.density * std::exp(-(distance - radius) / parent.height);
        const double expected = parent.rate * density;
        if (expected <= 0.)
          continue;

        // Bound in floating point before narrowing, even for a cap of one.
        // Consume one rounding draw per producing cell for both partners.
        const double bounded = std::min(expected, double(remaining));
        const int base = static_cast<int>(bounded);
        const int count = base + (uniform(rng) < bounded - base);
        if (!count)
          continue;

        const double xc = grid.getXC(ix, iy, iz);
        const double yc = grid.getYC(ix, iy, iz);
        const double zc = grid.getZC(ix, iy, iz);
        for (int i = 0; i < count; ++i) {
          const double px =
              std::clamp(xc + (uniform(rng) - 0.5) * dx, xLo, xHi);
          const double py =
              std::clamp(yc + (uniform(rng) - 0.5) * dy, yLo, yHi);
          const double pz =
              std::clamp(zc + (uniform(rng) - 0.5) * dz, zLo, zHi);
          double u, v, w;
          sampleMaxwellian(u, v, w, ut, vt, wt, u0, v0, w0, rng, uniform);
          buffer.emplace_back(u, v, w, charge, px, py, pz, PARTICLE_ID_INVALID);
        }
        remaining -= count;
        if (!remaining)
          return buffer;
      }
    }
  }
  return buffer;
}
