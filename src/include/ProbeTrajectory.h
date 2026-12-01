#ifndef PROBE_TRAJECTORY_H
#define PROBE_TRAJECTORY_H

/**
 * @file ProbeTrajectory.h
 * @brief Where a moving probe is at a time, and how fast it moves: on the
 * line between the points of a file, or on an orbit around a centre. Host
 * only, no MPI call.
 *
 * Every rank evaluates a trajectory for itself and must get the same
 * position, to the last bit: the ranks plan a sample from it without a
 * message (ProbePlan.h). The points of a file need only sums, products and a
 * division of doubles. An orbit needs the sine and the cosine of the C
 * library, the same on every node of a run whose nodes have the same
 * processors.
 */

#include <array>
#include <string>
#include <vector>

/** A probe on an orbit, in the list of the trajectories of the input file
 *  and in the descriptions. */
inline constexpr const char* kProbeOrbitName = "orbit";

/** A moving probe at a time. */
struct ProbeState {
  std::array<double, 3> position, velocity;
};

/**
 * @brief An orbit around a body: the ellipse of the two-body problem
 * dr/dt = v, dv/dt = -mu r / |r|^3 (r from the centre of the body), which has
 * that centre at a focus.
 *
 * The radii of its periapsis and apoapsis give its shape and the time of a
 * revolution:
 *
 *   a = (rp + ra) / 2    e = (ra - rp) / (ra + rp)    b = a sqrt(1 - e^2)
 *   period = 2 pi sqrt(a^3 / mu)
 *
 * Three angles place it in the axes of the box: P is the direction of the
 * periapsis, Q a quarter of a turn on in the direction of motion, the first
 * two columns of Rz(node) Rx(inclination) Rz(periapsisArgument). At a time t
 * the probe is where the exact solution has it:
 *
 *   M = speedup sqrt(mu / a^3) (t - periapsisTime)   the mean anomaly
 *   E - e sin E = M                                  Kepler's equation
 *   r = centre + a (cos E - e) P + b sin E Q
 *
 * With a speed-up the probe goes round the same ellipse that many times
 * faster. Its velocity stays that of the orbit, without the speed-up: the
 * one of a spacecraft there.
 */
struct ProbeOrbit {
  double mu = 0.0;                        // G M of the body
  std::array<double, 3> centre{};         // of the body, in the box
  double periapsis = 0.0, apoapsis = 0.0; // radii, from the centre
  /** Degrees. The inclination is the angle between the normal of the orbit
   *  (r x v) and +z; the node angle goes from +x towards +y to the ascending
   *  node, where the probe goes up through the plane z of the centre; the
   *  argument goes from that node to the periapsis, in the direction of
   *  motion. */
  double inclination = 0.0, node = 0.0, periapsisArgument = 0.0;
  double periapsisTime = 0.0; // a time at which the probe is at the periapsis
  double speedup = 1.0;

  double semiMajorAxis() const { return 0.5 * (periapsis + apoapsis); }
  double eccentricity() const {
    return (apoapsis - periapsis) / (apoapsis + periapsis);
  }
  /** The time of a revolution, without the speed-up. */
  double period() const;
  /** Where the probe is at a time, with the velocity of the orbit. */
  ProbeState at(double time) const;
  /** The same at an eccentric anomaly E, the angle of Kepler's equation: 0
   *  at the periapsis, pi at the apoapsis. */
  ProbeState atAnomaly(double E) const;
};

/** The trajectory of a moving probe: the points of its file, lines of
 *  "t x y z" in increasing time, or, without points, an orbit. */
struct ProbeTrajectory {
  std::string file;         // of the points
  std::vector<double> time; // increasing
  std::vector<std::array<double, 3>> position;
  ProbeOrbit orbit; // followed without points

  bool orbits() const { return time.empty(); }

  /** Where the probe is at a time. With points: on the line between the two
   *  around the time, with the velocity of that line; at the first point
   *  before them and at the last one after them, at rest. A point of the
   *  file has its position to the last bit. */
  ProbeState at(double t) const;
};

#endif // PROBE_TRAJECTORY_H
