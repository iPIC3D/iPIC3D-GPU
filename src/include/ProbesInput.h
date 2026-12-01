#ifndef PROBES_INPUT_H
#define PROBES_INPUT_H

#include "ProbeTrajectory.h"

#include <array>
#include <cstddef>
#include <vector>

/**
 * @file ProbesInput.h
 * @brief The probe options of the input file, read by Collective.
 *
 * The probes sample E, B and the moments of every species at points of the
 * domain (Probes.h). A run has two sets of them, each with its own keys and
 * files: the stationary probes stay at the positions of the input file, the
 * moving ones follow trajectories. The keys of a set start with <Set>,
 * StationaryProbe or MovingProbe. The member initialisers are the defaults
 * of the input file.
 */

/** A set of probes: the stationary ones, or the moving ones. */
struct ProbesInput {
  /** Which set: its probes have positions, or trajectories. */
  bool moving = false;
  /** <Set>OutputCycle: sample at the multiples of this; <= 0 is off, and
   *  the other options are then not read. */
  int cycle = 0;
  /** <Set>AverageCells: cx cy cz, or one number for the three. On an axis
   *  of 0 the probe interpolates between the two nodes around it, with the
   *  weights of the particles (CIC); on an axis of c > 0 it averages the
   *  cells from c before its cell to c after it, cut at the domain. */
  std::array<int, 3> halfWidth{0, 0, 0};
  /** StationaryProbePositions: x y z of each of the StationaryProbeNumber
   *  probes, in the box (its faces included). */
  std::vector<std::array<double, 3>> positions;
  /** MovingProbeTrajectories: the file of the points of each of the
   *  MovingProbeNumber probes, or kProbeOrbitName for one on an orbit, of
   *  the MovingProbeOrbit keys. */
  std::vector<ProbeTrajectory> trajectories;

  /** Its probes; the id of a probe is its index among them. */
  std::size_t count() const {
    return moving ? trajectories.size() : positions.size();
  }
  bool on() const { return cycle > 0; }
  /** Whether the probes sample at this cycle. */
  bool runsAt(int cycleNumber) const {
    return on() && cycleNumber % cycle == 0;
  }
  /** Whether a probe averages over cells along some axis; otherwise it reads
   *  the 8 nodes of its own cell. */
  bool averages() const {
    return halfWidth[0] > 0 || halfWidth[1] > 0 || halfWidth[2] > 0;
  }
};

#endif // PROBES_INPUT_H
