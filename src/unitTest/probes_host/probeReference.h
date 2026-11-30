#ifndef PROBE_REFERENCE_H
#define PROBE_REFERENCE_H

/**
 * @file probeReference.h
 * @brief For the unit tests of the probes: the value of a probe from its
 * definition, a loop over the cells of the global grid, without the plan; and
 * the positions that the tests sample. Without the headers of the probes.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <random>
#include <vector>

/** Whether cell c along an axis is in the box of a probe in cell `cell`. */
inline bool inProbeBox(int halfWidth, int cell, int c) {
  return halfWidth > 0 ? std::abs((long)c - cell) <= halfWidth : c == cell;
}

/**
 * @brief The mean over the cells of the box of the probe at x, each with its
 * 8 corner values field(i, j, k) (global nodes), weighted 1/2 on an axis of
 * half-width > 0 and by the position of the probe in its cell on the others
 * (the trilinear weights of the particles).
 */
template <typename Field>
double probeReference(const std::array<int, 3>& cells,
                      const std::array<double, 3>& length,
                      const std::array<int, 3>& halfWidth,
                      const std::array<double, 3>& x, const Field& field) {
  int cell[3];
  double upper[3];
  for (int a = 0; a < 3; a++) {
    const double spacing = length[a] / cells[a];
    cell[a] = std::min((int)std::floor(x[a] / spacing), cells[a] - 1);
    upper[a] = halfWidth[a] > 0 ? 0.5 : x[a] / spacing - cell[a];
  }
  double sum = 0.0;
  int count = 0;
  for (int i = 0; i < cells[0]; i++)
    for (int j = 0; j < cells[1]; j++)
      for (int k = 0; k < cells[2]; k++) {
        if (!inProbeBox(halfWidth[0], cell[0], i) ||
            !inProbeBox(halfWidth[1], cell[1], j) ||
            !inProbeBox(halfWidth[2], cell[2], k))
          continue;
        count++;
        for (int c = 0; c < 8; c++) {
          const int d[3] = {c & 1, (c >> 1) & 1, (c >> 2) & 1};
          double weight = 1.0;
          for (int a = 0; a < 3; a++)
            weight *= d[a] ? upper[a] : 1.0 - upper[a];
          sum += weight * field(i + d[0], j + d[1], k + d[2]);
        }
      }
  return sum / count;
}

/** Positions on the corners, the edges, the faces and in the middle of the
 *  domain (0, L / 2 or L on each axis), then `random` random ones, some of
 *  them on the first node of a subdomain along an axis. Grid is a
 *  ProbeGrid. */
template <typename Grid>
std::vector<std::array<double, 3>> probePositions(const Grid& grid, int random,
                                                  unsigned seed) {
  std::vector<std::array<double, 3>> positions;
  for (int c = 0; c < 27; c++)
    positions.push_back({c % 3 * grid.length[0] / 2,
                         c / 3 % 3 * grid.length[1] / 2,
                         c / 9 * grid.length[2] / 2});
  std::mt19937 generator(seed);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  for (int p = 0; p < random; p++) {
    std::array<double, 3> x;
    for (int a = 0; a < 3; a++)
      x[a] = p % 4 == a
                 ? grid.split(a).firstCell(p % grid.ranks[a]) * grid.spacing(a)
                 : uniform(generator) * grid.length[a];
    positions.push_back(x);
  }
  return positions;
}

#endif // PROBE_REFERENCE_H
