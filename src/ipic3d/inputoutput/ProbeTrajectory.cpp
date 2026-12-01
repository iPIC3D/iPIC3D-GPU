/**
 * @file ProbeTrajectory.cpp
 * @brief Where a moving probe is at a time (ProbeTrajectory.h): compiled
 * once, so that every rank runs the same operations.
 */

#include "ProbeTrajectory.h"

#include <algorithm>
#include <cmath>

namespace {

/** The most Newton steps of Kepler's equation, and the largest step that
 *  ends them. */
constexpr int kKeplerSteps = 60;
constexpr double kKeplerTolerance = 1e-15;
/** Radians of a degree. */
constexpr double kDegree = M_PI / 180.0;

/** E of Kepler's equation E - e sin E = M, for M in [-pi, pi] and e in
 *  [0, 1). For M >= 0 the left side minus M is convex in E over [0, pi], and
 *  not negative at min(M + e, pi): from there Newton comes down to the root
 *  without passing it, whatever e, so that a step that is not downward is
 *  the round-off at the root. A negative M has the opposite E. */
double eccentricAnomaly(double M, double e) {
  const double m = std::abs(M);
  double E = std::min(m + e, M_PI);
  for (int step = 0; step < kKeplerSteps; step++) {
    const double down = (E - e * std::sin(E) - m) / (1.0 - e * std::cos(E));
    E -= down;
    if (down <= kKeplerTolerance)
      break;
  }
  return std::copysign(E, M);
}

} // namespace

double ProbeOrbit::period() const {
  const double a = semiMajorAxis();
  return 2.0 * M_PI * std::sqrt(a * a * a / mu);
}

ProbeState ProbeOrbit::at(double time) const {
  // the mean anomaly: the remainder of the turns is exact
  const double turns = speedup * (time - periapsisTime) / period();
  return atAnomaly(eccentricAnomaly(
      std::remainder(2.0 * M_PI * turns, 2.0 * M_PI), eccentricity()));
}

ProbeState ProbeOrbit::atAnomaly(double E) const {
  const double a = semiMajorAxis(), e = eccentricity();
  const double b = std::sqrt(periapsis * apoapsis); // a sqrt(1 - e^2)
  const double cosE = std::cos(E), sinE = std::sin(E);
  const double cn = std::cos(node * kDegree), sn = std::sin(node * kDegree);
  const double ci = std::cos(inclination * kDegree),
               si = std::sin(inclination * kDegree);
  const double cw = std::cos(periapsisArgument * kDegree),
               sw = std::sin(periapsisArgument * kDegree);
  const std::array<double, 3> P = {cn * cw - sn * sw * ci,
                                   sn * cw + cn * sw * ci, sw * si};
  const std::array<double, 3> Q = {-cn * sw - sn * cw * ci,
                                   -sn * sw + cn * cw * ci, cw * si};
  // dE/dt of the orbit, without the speed-up
  const double rate = 2.0 * M_PI / (period() * (1.0 - e * cosE));
  ProbeState state;
  for (int k = 0; k < 3; k++) {
    state.position[k] = centre[k] + a * (cosE - e) * P[k] + b * sinE * Q[k];
    state.velocity[k] = rate * (b * cosE * Q[k] - a * sinE * P[k]);
  }
  return state;
}

ProbeState ProbeTrajectory::at(double t) const {
  if (orbits())
    return orbit.at(t);
  const std::size_t next =
      std::upper_bound(time.begin(), time.end(), t) - time.begin();
  if (next == 0)
    return {position.front(), {}};
  if (next == time.size())
    return {position.back(), {}};
  const std::array<double, 3>& from = position[next - 1];
  const double span = time[next] - time[next - 1];
  const double part = (t - time[next - 1]) / span;
  ProbeState state;
  for (int a = 0; a < 3; a++) {
    const double line = position[next][a] - from[a];
    state.position[a] = from[a] + part * line;
    state.velocity[a] = line / span;
  }
  return state;
}
