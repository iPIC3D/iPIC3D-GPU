#!/usr/bin/env python3
"""
Plot in 3D where the moving probes of an iPIC3D-GPU run went, or will go, in
the simulation domain and around the planet.

Input: the input file of the run, which gives the domain, the planet (cases
Dipole and Dipole2D) and the solar wind, and
  after the run    the records of its moving probes, which give the place of
                   each probe at its samples
  before the run   nothing else: the probes are where the keys of the input
                   file will have them at their samples, as the code computes
                   it, in a run that starts at cycle 0. Trajectory files are
                   paths from the working directory, as in the run. The keys
                   of the trajectories are checked as the run checks them

The three axes have the same scale:
  box     the domain
  planet  a sphere (Dipole2D: a cylinder along y), bright on the side that
          the solar wind, the drift of species 0, comes from
  lines   the probes, from the first sample (open circle) to the last one
          (full circle): one probe has the colour of the time, several have a
          colour each. They are faint behind the planet, also while the plot
          is turned; the circles are always in front
  grey    the projections of the planet and of the probes on the three faces
          at the back of the first view
A line has gaps where the probe is outside the domain and where it goes
through a periodic face.

Examples
--------
# Before the run, on screen (drag to turn the plot):
python plot_probe_trajectories.py run.inp

# The same for 20000 cycles, which the run will reach with restarts:
python plot_probe_trajectories.py run.inp --cycles 20000

# The moving probes of a run:
python plot_probe_trajectories.py run.inp data/probes/moving

# One of them, seen from elevation 10 and azimuth -90 degrees, into a file:
python plot_probe_trajectories.py run.inp data/probes/moving --probe 0 \\
    --view 10 -90 --save trajectory.png
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from read_analysis_records import (Probes, is_probes,  # noqa: E402
                                   read_probes)

AXES = "xyz"
ORBIT = "orbit"  # in MovingProbeTrajectories, instead of a file
# The keys of each orbit, MovingProbeOrbit<key>, their names in probe<id>.json
# and their defaults
ORBIT_KEYS = {"Periapsis": ("periapsis", 0.0),
              "Apoapsis": ("apoapsis", 0.0),
              "Inclination": ("inclination", 0.0),
              "Node": ("node", 0.0),
              "PeriapsisArgument": ("periapsis_argument", 0.0),
              "PeriapsisTime": ("periapsis_time", 0.0),
              "Speedup": ("speedup", 1.0)}
KEPLER_STEPS, KEPLER_TOLERANCE = 60, 1e-15  # those of the code
FALSE_FLAGS = ("FALSE", "F", "NO", "N", "0", "NONE")  # of an input file
VIEW = (22.0, -62.0)    # elevation and azimuth, degrees
MAX_POINTS = 5000       # drawn of a probe, evenly among its samples
TIME_COLORS = ("#84b9f3", "#257de0", "#0e3d7e")  # of one probe, over time
PROBE_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
                "#008a17", "#6a4ce2", "#ec4647")  # of several probes
INK, MUTED, PROJECTION, GRID = "#191919", "#666666", "#b8b8b8", "#e6e6e6"
NIGHT, DAY = 0.30, 0.92  # grey levels of the planet
HIDDEN_ALPHA = 0.25      # of a line behind the planet
THIN = 0.05              # an axis of this part of the longest has no ticks


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class Setup:
    """What the plot needs of the input file."""
    name: str             # SimulationName
    length: np.ndarray    # (3,), of the domain
    periodic: np.ndarray  # (3,)
    radius: float         # of the planet, 0 without one
    centre: np.ndarray    # (3,), of the planet
    cylinder: bool        # the planet is a cylinder along y, not a sphere
    wind: np.ndarray      # (3,), the drift velocity of species 0


def read_keys(path: Path) -> dict[str, str]:
    """The keys of an input file, as the code reads them: a value goes on
    over the next lines, up to a blank line or one with a key."""
    keys, key = {}, None
    for line in path.read_text().splitlines():
        text = line.split("#")[0]
        if "EndConfigFile" in text:
            break
        if "=" in text:
            key, value = text.split("=", 1)
            key = key.strip()
            keys[key] = value
        elif not line.strip():
            key = None
        elif key is not None:
            keys[key] += " " + text
    if "Case" not in keys:
        raise ValueError(f"{path} has no Case: not an input file")
    return keys


def numbers(text: str, what: str, kind=float) -> list:
    """The numbers of a text, separated by spaces."""
    try:
        values = [kind(value) for value in text.split()]
    except ValueError:
        values = [math.nan]
    if not all(map(math.isfinite, values)):
        raise ValueError(f"{what} needs numbers separated by spaces"
                         f"{' (integers)' if kind is int else ''}, not "
                         f"\"{text.strip()}\"")
    return values


def read_setup(path: Path) -> Setup:
    """The setup of an input file, with the defaults of the code."""
    keys = read_keys(path)

    def first(key: str, default) -> str:
        return (keys.get(key, "").split() or [default])[0]

    case = first("Case", "")
    radius = float(first("Planet_radius", first("L_square", 5.0)))
    return Setup(
        first("SimulationName", path.stem),
        np.array([float(first(f"L{a}", 10.0)) for a in AXES]),
        np.array([first(f"PERIODIC{a.upper()}", "1").upper()
                  not in FALSE_FLAGS for a in AXES]),
        radius if case in ("Dipole", "Dipole2D") else 0.0,
        np.array([float(first(f"{a}_center_planet", 5.0)) for a in AXES]),
        case == "Dipole2D",
        np.array([float(first(f"{v}0", 0.0)) for v in "uvw"]))


def orbit_places(orbit: dict, time: np.ndarray) -> np.ndarray:
    """Where a probe on an orbit is at each time, (n, 3): the solution of
    Kepler's equation of ProbeOrbit (ProbeTrajectory.cpp)."""
    rp, ra = orbit["periapsis"], orbit["apoapsis"]
    a, e, b = 0.5 * (rp + ra), (ra - rp) / (ra + rp), math.sqrt(rp * ra)
    turns = orbit["speedup"] * (time - orbit["periapsis_time"]) / \
        orbit["period"]
    M = np.array([math.remainder(2.0 * math.pi * turn, 2.0 * math.pi)
                  for turn in turns])
    E = np.minimum(np.abs(M) + e, math.pi)
    going = np.ones(len(E), bool)
    for _ in range(KEPLER_STEPS):
        down = (E - e * np.sin(E) - np.abs(M)) / (1.0 - e * np.cos(E))
        E = np.where(going, E - down, E)
        going &= down > KEPLER_TOLERANCE
        if not going.any():
            break
    E = np.copysign(E, M)
    node, tilt, argument = np.radians([
        orbit["node"], orbit["inclination"], orbit["periapsis_argument"]])
    cn, sn, ci, si = np.cos(node), np.sin(node), np.cos(tilt), np.sin(tilt)
    cw, sw = np.cos(argument), np.sin(argument)
    P = np.array([cn * cw - sn * sw * ci, sn * cw + cn * sw * ci, sw * si])
    Q = np.array([-cn * sw - sn * cw * ci, -sn * sw + cn * cw * ci, cw * si])
    return np.array(orbit["center"]) + \
        a * (np.cos(E) - e)[:, None] * P + b * np.sin(E)[:, None] * Q


def read_orbits(keys: dict[str, str], setup: Setup, count: int) -> list[dict]:
    """The orbits of the keys, as in probe<id>.json."""
    def of(key: str) -> list[float]:
        key = f"MovingProbeOrbit{key}"
        return numbers(keys.get(key, ""), key)

    if count == 0:
        return []
    mu, centre = of("Mu"), of("Center")
    if len(mu) != 1 or mu[0] <= 0.0:
        raise ValueError("MovingProbeOrbitMu needs one number above 0")
    if len(centre) not in (0, 3):
        raise ValueError("MovingProbeOrbitCenter needs x y z")
    orbits = [{"mu": mu[0], "center": centre or setup.centre.tolist()}
              for _ in range(count)]
    for key, (name, default) in ORBIT_KEYS.items():
        values = of(key) or [default]
        if len(values) not in (1, count):
            raise ValueError(f"MovingProbeOrbit{key} needs one number, or "
                             f"one for each of the {count} orbits")
        for orbit, value in zip(orbits, values * (count // len(values))):
            orbit[name] = value
    for k, orbit in enumerate(orbits):
        rp, ra = orbit["periapsis"], orbit["apoapsis"]
        if not 0.0 < rp <= ra or (ra - rp) / (ra + rp) >= 1.0:
            raise ValueError(f"orbit {k}: MovingProbeOrbitPeriapsis {rp:g} "
                             f"and MovingProbeOrbitApoapsis {ra:g} need "
                             "0 < periapsis <= apoapsis")
        a = 0.5 * (rp + ra)
        orbit["period"] = 2.0 * math.pi * math.sqrt(a * a * a / mu[0])
        if not 0.0 < orbit["period"] < math.inf:
            raise ValueError(f"orbit {k}: too small or too large")
        if not 0.0 <= orbit["inclination"] <= 180.0:
            raise ValueError(f"orbit {k}: MovingProbeOrbitInclination is not "
                             "in [0, 180] degrees")
        if orbit["speedup"] <= 0.0:
            raise ValueError(f"orbit {k}: MovingProbeOrbitSpeedup is not "
                             "above 0")
    return orbits


def read_points(name: str) -> np.ndarray:
    """The points of a trajectory file, (n, 4): t x y z."""
    if '"' in name or "\\" in name:
        raise ValueError(f"{name}: a quote or a backslash in the name")
    points = []
    for k, line in enumerate(Path(name).read_text().splitlines(), 1):
        point = numbers(line.split("#")[0], f"line {k} of {name}")
        if not point:
            continue
        if len(point) != 4:
            raise ValueError(f"line {k} of {name} needs t x y z")
        if points and point[0] <= points[-1][0]:
            raise ValueError(f"line {k} of {name}: the time is not after "
                             "that of the point before it")
        points.append(point)
    if not points:
        raise ValueError(f"{name} has no point")
    return np.array(points)


def predict_probes(path: Path, setup: Setup, cycles: int | None = None,
                   probe: int | None = None) -> Probes:
    """The moving probes of an input file (or one of them) where a run from
    cycle 0 will have them at its samples, in `cycles` cycles (default: its
    ncycles): the places of its records, which cells are 1 in the domain."""
    keys = read_keys(path)
    every = numbers(keys.get("MovingProbeOutputCycle", "0"),
                    "MovingProbeOutputCycle", int)
    if len(every) != 1:
        raise ValueError("MovingProbeOutputCycle needs one number")
    if every[0] <= 0:
        raise ValueError(f"{path} has no moving probes: "
                         "MovingProbeOutputCycle is 0")
    count = numbers(keys.get("MovingProbeNumber", "0"), "MovingProbeNumber",
                    int)
    names = keys.get("MovingProbeTrajectories", "").split()
    if len(count) != 1 or count[0] < 1:
        raise ValueError("MovingProbeNumber needs one number, at least 1")
    if len(names) != count[0]:
        raise ValueError("MovingProbeTrajectories needs a file or the word "
                         f"{ORBIT} for each of the {count[0]} probes, not "
                         f"{len(names)} (a blank line ends the list)")
    if probe is not None and not 0 <= probe < count[0]:
        raise ValueError(f"no probe {probe}, only 0 to {count[0] - 1}")
    try:
        dt = numbers(keys["dt"], "dt")[0]
        if cycles is None:
            cycles = numbers(keys["ncycles"], "ncycles", int)[0]
    except (KeyError, IndexError):
        raise ValueError(f"{path}: dt or ncycles is missing") from None
    if cycles < 1:
        raise ValueError("no cycle to predict")
    cycle = np.arange(0, cycles, every[0])
    time = cycle * dt

    orbits = iter(read_orbits(keys, setup, names.count(ORBIT)))
    flights = [(p, name, next(orbits) if name == ORBIT else read_points(name))
               for p, name in enumerate(names)]
    flights = [f for f in flights if probe in (None, f[0])]
    data = np.empty((len(time), len(flights), 4))
    for k, (_, name, flight) in enumerate(flights):
        if name == ORBIT:
            x = orbit_places(flight, time)
        else:  # on the line between two points, at rest beyond the ends
            x = np.stack([np.interp(time, flight[:, 0], flight[:, 1 + a])
                          for a in range(3)], 1)
        # back in through the periodic faces
        back = np.fmod(x, setup.length)
        back += np.where(back < 0.0, setup.length, 0.0)
        x = np.where(setup.periodic, back, x)
        data[:, k, :3] = x
        data[:, k, 3] = ((x >= 0.0) & (x <= setup.length)).all(1)
    nowhere = np.full((len(flights), 3), np.nan)  # as of recorded ones
    return Probes(np.array([f[0] for f in flights]), nowhere, nowhere,
                  [f[1] for f in flights], np.zeros(len(flights), int),
                  cycle, time, [*AXES, "cells"], data,
                  {"dt": dt, "probe": flights[0][2]
                   if flights[0][1] == ORBIT else {}})


@dataclass
class Path3D:
    """A probe as it is drawn."""
    label: str
    color: str            # with several probes: of its place among them
    points: np.ndarray    # (n, 3), in the domain
    time: np.ndarray      # (n,)
    segments: np.ndarray  # (m, 2, 3), between neighbours without a gap
    segment_time: np.ndarray  # (m,), in the middle of each


def probe_paths(probes: Probes, setup: Setup) -> list[Path3D]:
    """The probes that were in the domain."""
    n = len(probes.time)
    kept = np.unique(np.linspace(0, n - 1, min(n, MAX_POINTS)).astype(int))
    time = probes.time[kept]
    paths = []
    for p, (probe, trajectory) in enumerate(zip(probes.id,
                                                probes.trajectory)):
        x = np.stack([probes[a][kept, p] for a in AXES], 1)
        inside = probes["cells"][kept, p] > 0
        if not inside.any():
            continue
        # through a periodic face the probe comes back at the opposite one
        jump = setup.periodic & (np.abs(np.diff(x, axis=0)) >
                                 0.5 * setup.length)
        joined = inside[:-1] & inside[1:] & ~jump.any(1)
        paths.append(Path3D(
            f"probe {probe} ({trajectory})", PROBE_COLORS[p], x[inside],
            time[inside],
            np.stack([x[:-1], x[1:]], 1)[joined],
            (0.5 * (time[:-1] + time[1:]))[joined]))
    return paths


def summary(probes: Probes, setup: Setup) -> str:
    """A line per probe: its samples, and its distances from the planet."""
    lines = []
    for p, (probe, trajectory) in enumerate(zip(probes.id,
                                                probes.trajectory)):
        inside = probes["cells"][:, p] > 0
        text = (f"probe {probe} ({trajectory}): {len(inside)} samples, "
                f"{(~inside).sum()} outside the domain")
        if setup.radius > 0.0 and inside.any():
            away = np.stack([probes[a][inside, p] for a in AXES], 1) - \
                setup.centre
            if setup.cylinder:
                away[:, 1] = 0.0
            r = np.linalg.norm(away, axis=1)
            text += (f", {r.min():.4g} to {r.max():.4g} from the centre of "
                     f"the planet ({r.min() / setup.radius:.3g} to "
                     f"{r.max() / setup.radius:.3g} radii)")
            if r.min() <= setup.radius:
                text += (f", {(r <= setup.radius).sum()} samples INSIDE THE "
                         "PLANET")
        lines.append(text)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def direction(elevation: float, azimuth: float) -> np.ndarray:
    """The unit vector towards the viewer, of angles in degrees."""
    e, a = np.radians([elevation, azimuth])
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a),
                     np.sin(e)])


def draw_planet(ax, setup: Setup) -> None:
    """The planet, from dark on the night side to bright on the day side:
    circles around y, of a sphere or of a cylinder with its two ends."""
    angle = np.linspace(0.0, 2.0 * np.pi, 121)
    if setup.cylinder:
        out = np.linspace(0.0, 1.0, 16)
        ring, height = np.append(out, out[::-1]), np.zeros(32)
    else:
        polar = np.linspace(0.0, np.pi, 61)
        ring, height = np.sin(polar), np.cos(polar)
    normal = np.stack([np.outer(ring, np.cos(angle)),
                       np.outer(height, np.ones_like(angle)),
                       np.outer(ring, np.sin(angle))], -1)
    surface = setup.centre + setup.radius * normal
    if setup.cylinder:
        surface[:16, :, 1], surface[16:, :, 1] = 0.0, setup.length[1]
    speed = np.linalg.norm(setup.wind)
    sun = -setup.wind / speed if speed > 0.0 else np.array([0.0, 0.0, 1.0])
    grey = NIGHT + (DAY - NIGHT) * 0.5 * (1.0 + normal @ sun)
    ax.plot_surface(*np.moveaxis(surface, -1, 0), rstride=1, cstride=1,
                    facecolors=np.repeat(grey[..., None], 3, -1),
                    shade=False, linewidth=0, antialiased=False, zorder=3)


def draw_wind(ax, setup: Setup) -> None:
    """An arrow along the solar wind, upstream and near the top of the
    domain (near its back in y if the wind is mostly along z)."""
    speed = np.linalg.norm(setup.wind)
    if setup.radius == 0.0 or speed == 0.0:
        return
    along = setup.wind / speed
    start = 0.5 * setup.length * (1.0 - 0.9 * along)
    start[1 if np.argmax(np.abs(along)) == 2 else 2] *= 1.85
    ax.quiver(*start, *(0.18 * setup.length.max() * along), color=MUTED,
              linewidth=1.5, arrow_length_ratio=0.25, zorder=5)
    ax.text(*start, "solar wind\n", color=MUTED, fontsize=9, va="bottom",
            zorder=5)


def plot(probes: Probes, setup: Setup, view: tuple[float, float],
         predicted: bool = False):
    """The figure of the probes, as recorded or as predicted."""
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import (LinearSegmentedColormap, Normalize,
                                   to_rgba_array)
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    class ProbeLine(Line3DCollection):
        """The segments of a probe, faint behind the planet from wherever
        the plot is seen."""

        def __init__(self, segments, colors):
            super().__init__(segments, linewidths=2.2, capstyle="round",
                             zorder=4)
            self.rgba = np.broadcast_to(to_rgba_array(colors),
                                        (len(segments), 4)).copy()
            self.away = segments.mean(1) - setup.centre

        def do_3d_projection(self):
            # the axes have one scale and no perspective
            along = self.away @ direction(self.axes.elev, self.axes.azim)
            across = (self.away ** 2).sum(1) - along ** 2
            hidden = (along < 0.0) & (across < setup.radius ** 2) & \
                (not setup.cylinder)
            self.rgba[:, 3] = np.where(hidden, HIDDEN_ALPHA, 1.0)
            self.set_color(self.rgba)
            return super().do_3d_projection()

    paths = probe_paths(probes, setup)
    single = len(probes.id) == 1
    fig = plt.figure(figsize=(10.5, 8.5))
    fig.subplots_adjust(left=0.0, right=0.97, bottom=0.06, top=0.94)
    # the drawing order is the zorder: faces, box, planet, probes
    with plt.rc_context({"grid.color": GRID, "grid.linewidth": 0.6}):
        ax = fig.add_subplot(projection="3d", proj_type="ortho",
                             computed_zorder=False)
    ax.view_init(*view)
    ax.set(xlim=(0, setup.length[0]), ylim=(0, setup.length[1]),
           zlim=(0, setup.length[2]), xlabel=r"$x$ [$d_i$]",
           ylabel=r"$y$ [$d_i$]", zlabel=r"$z$ [$d_i$]")
    ax.set_box_aspect(tuple(setup.length))  # it would scale an array
    for axis, length in zip((ax.xaxis, ax.yaxis, ax.zaxis), setup.length):
        if length < THIN * setup.length.max():  # the labels would overlap
            axis.set_ticks([])
        axis.set_pane_color((1.0, 1.0, 1.0, 0.0))

    # the 12 edges of the domain
    corners = np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, -1).T
    edges = [(a, b) for a in corners for b in corners
             if (b - a).sum() == 1 and (b >= a).all()]
    ax.add_collection3d(Line3DCollection(
        np.array(edges) * setup.length, colors=MUTED, linewidths=0.9,
        zorder=2))

    # the projections, on the face behind along each axis
    back = np.where(direction(*view) > 0.0, 0.0, setup.length)
    angle = np.linspace(0.0, 2.0 * np.pi, 121)
    for a in range(3):
        for path in paths:
            if not len(path.segments):  # one sample
                continue
            flat = path.segments.copy()
            flat[..., a] = back[a]
            ax.add_collection3d(Line3DCollection(
                flat, colors=PROJECTION, linewidths=1.0, zorder=1))
        if setup.radius > 0.0 and (a == 1 or not setup.cylinder):
            ring = np.tile(setup.centre, (len(angle), 1))
            ring[:, (a + 1) % 3] += setup.radius * np.cos(angle)
            ring[:, (a + 2) % 3] += setup.radius * np.sin(angle)
            ring[:, a] = back[a]
            ax.plot(*ring.T, color=PROJECTION, linewidth=1.0, zorder=1)

    if setup.radius > 0.0:
        draw_planet(ax, setup)
    draw_wind(ax, setup)

    times = Normalize(probes.time[0], probes.time[-1])
    cmap = LinearSegmentedColormap.from_list("time", TIME_COLORS)
    for path in paths:
        colors = cmap(times(path.segment_time)) if single else path.color
        if len(path.segments):
            ax.add_collection3d(ProbeLine(path.segments, colors))
        if not single:
            ax.plot([], [], [], color=path.color, linewidth=2.2,
                    label=path.label)
    # the first one is larger: a closed orbit has both at the same place
    for end, size, fill, name in ((0, 110, "white", "first"),
                                  (-1, 36, INK, "last")):
        at = np.array([path.points[end] for path in paths])
        ax.scatter(*at.T, s=size, facecolors=fill, edgecolors=INK,
                   linewidths=1.4, depthshade=False, zorder=6,
                   label=f"{name} sample in the domain" +
                   (f", t = {paths[0].time[end]:g}" if single else ""))
    if single:
        fig.colorbar(ScalarMappable(times, cmap), ax=ax, shrink=0.6,
                     pad=0.06, label=r"time [$\omega_{pi}^{-1}$]")

    what = paths[0].label if single else f"{len(probes.id)} moving probes"
    title = (f"{setup.name}: {'predicted ' if predicted else ''}{what}, "
             f"cycles {probes.cycle[0]} to {probes.cycle[-1]}")
    orbit = probes.meta["probe"]
    if single and probes.trajectory[0] == ORBIT:
        turn = orbit["period"] / orbit["speedup"] / probes.meta["dt"]
        title += (f"\norbit: periapsis {orbit['periapsis']:g} and apoapsis "
                  f"{orbit['apoapsis']:g} $d_i$, inclination "
                  f"{orbit['inclination']:g}° (90°: over the poles), "
                  f"speed-up {orbit['speedup']:g} ({turn:.0f} cycles a turn)")
    fig.suptitle(title, y=0.98, color=INK, fontsize=11)
    fig.legend(loc="lower center", ncols=4, frameon=False, fontsize=9)
    return fig


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("input", type=Path, help="the input file of the run")
    p.add_argument("probes", type=Path, nargs="?", default=None,
                   help="its moving probes, <SaveDirName>/probes/moving, or "
                        "one of them, its probe<id>.bin (default: predict "
                        "them from the input file)")
    p.add_argument("--probe", type=int, default=None, metavar="ID",
                   help="this probe only, of the folder or of the input file")
    p.add_argument("--cycles", type=int, default=None, metavar="N",
                   help="predict cycles 0 to N - 1 (default: ncycles of the "
                        "input file, without restarts)")
    p.add_argument("--view", type=float, nargs=2, default=VIEW,
                   metavar=("ELEVATION", "AZIMUTH"),
                   help="where the plot is seen from, in degrees (default: "
                        f"{VIEW[0]:g} {VIEW[1]:g})")
    p.add_argument("--save", type=Path, default=None, metavar="FILE",
                   help="write the plot to this file (suppresses display)")
    args = p.parse_args(argv)
    predicted = args.probes is None
    if args.cycles is not None and not predicted:
        p.error("--cycles is for the prediction, without the probes")
    if args.probe is not None and not predicted and not args.probes.is_dir():
        p.error("--probe needs the folder of the probes, or no probes")

    try:
        setup = read_setup(args.input)
        if predicted:
            probes = predict_probes(args.input, setup, args.cycles,
                                    args.probe)
        else:
            path = args.probes if args.probe is None else \
                args.probes / f"probe{args.probe}.bin"
            if not path.exists() or not is_probes(path):
                raise ValueError(f"{path}: no probes there")
            probes = read_probes(path)
            if "cells" not in probes.columns:
                raise ValueError(f"{path}: stationary probes, not moving "
                                 "ones")
            if not np.allclose(probes.meta["domain_length"], setup.length):
                raise ValueError(
                    "the domain of the probes is "
                    f"{probes.meta['domain_length']}, that of {args.input} "
                    f"{setup.length.tolist()}: not of the same run")
        if len(probes.id) > len(PROBE_COLORS):
            raise ValueError(f"{len(probes.id)} probes, at most "
                             f"{len(PROBE_COLORS)} in a plot: choose one "
                             "with --probe")
        if not (probes["cells"] > 0).any():
            raise ValueError("no sample in the domain")
    except (OSError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    print(summary(probes, setup))
    fig = plot(probes, setup, tuple(args.view), predicted)
    if args.save is None:
        import matplotlib.pyplot as plt
        plt.show()
    else:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save, dpi=180)
        print(f"Wrote {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
