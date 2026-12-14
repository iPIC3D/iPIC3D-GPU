# Particles

[Documentation index](../README.md#documentation)

Species keys are in [Input file](input-file.md#species), and face behaviour in [Boundary conditions](boundary-conditions.md).

## Loading

Fresh runs default to `ParticleInitialization = device`. The GPU places particles at the centres of the `npcelx × npcely × npcelz` subcells in each local cell. It computes the charge from the mean of the eight nodal densities and samples the [case](cases.md) velocity distribution. Maxwellian draws at or above c are repeated. The first deposit and any cycle-zero output use the finished arrays.

Set `ParticleInitialization = host` to reproduce the previous per-cell MT19937-64 sequence. The device sampler uses Philox keyed by species and global particle slot. Thermal velocities and test-particle gyrophases therefore change when switching modes. The run report records the selected sampler. Physical particles read from a checkpoint keep their saved state in either mode.

[Open-face refill](boundary-conditions.md#open-inflow-faces) still runs on the GPU. Thermal re-entry during MPI exchange and [exosphere ionisation](#exosphere-ionisation) still run on the host. The [startup sequence](architecture.md#time-loop) shows when the solver reserves IDs, allocates memory and loads particles.

## Mover

| Key | Default | Description |
|---|---|---|
| `NiterMover` | `3` | Most iterations of the implicit predictor-corrector push, at least 1. The push stops earlier when the mean velocity changes by less than 10⁻⁶ of itself |

- The standard mover is the non-relativistic implicit push.
- `Dipole` and `Dipole2D` use a relativistic push, subcycled by |B| at the particle's start so that each subcycle gyrates by at most π/4 there, with at most 1024 subcycles.
- Both movers cap |v| at 0.9999 c. A particle whose velocity or position is not finite after the push is deleted, and so is one that starts a relativistic push at |v| ≥ c.
- A push moves a particle less than c Δt with either mover: the relativistic push moves it with its mean velocity, below c, and the standard push with the mean of its start velocity and its end velocity, after the cap. The rules of the open faces and of the planet are applied on the ranks within c Δt of them, and the [rank checks](boundary-conditions.md#zero-current-particle-outflows) of `OpenFaceSheath` and `OpenFaceZeroCurrent` rely on this bound.
- Reflection on `bcPface* = 1` faces is part of the push, see [Boundary conditions](boundary-conditions.md#particles-on-a-reflecting-face).

## Sorting

| Key | Default | Description |
|---|---|---|
| `SortingCycle` | `0` | Sort the particles by cell every N cycles. `0` disables periodic sorting |

On a sorting cycle the moments of the sorted particles use a cell-aware deposit kernel, and particles appended after the sort use the unsorted one. Other cycles use the unsorted kernel.

Macrocell analyses, capped particle output and checkpoints need the entire species sorted by cell, even with `SortingCycle = 0`. They reuse the cell ranges while the particles are unchanged. A move invalidates the ranges even if the particle count stays the same. If MPI or exosphere particles arrive after a periodic sort, the next full sort includes them.

Species subject to splitting or merging keep a fresh sort at each request. Sorting can change the order within a cell, and particle control uses that order to choose particles.

## MPI exchange

After the mover, departing particles are collected into buffers and exchanged with the neighbouring ranks until none remain in flight. On a periodic axis with a single rank along it, the mover wraps a particle that crosses a face of that axis on the GPU, so it stays out of the exchange; across a periodic axis split over several ranks, the receiving rank wraps it. Particles still in flight after the first two rounds and 2(`XLEN` + `YLEN` + `ZLEN`) more stop the run. The device arrays grow as described in [Architecture](architecture.md#memory).

## Particle IDs

With `TrackParticleID`, each particle of the species has a persistent ID, kept through exchange, sorting and restarts. Injected particles, open-outflow copies, exosphere particles and the second particle of a split get new IDs. A merged particle keeps the ID of one of the pair.

## Particle count control (splitting and merging)

Flows move particles between ranks, and open boundaries and the planet remove them, so a rank's count drifts from its loaded number. Two options, both off by default, keep it in a band, after Lapenta and Brackbill, J. Comput. Phys. 115, 213 (1994).

| Key | Default | Description |
|---|---|---|
| `ParticleSplitting` | `0` | Split particles of a species on a rank holding fewer than `ParticleSplittingThreshold` times its reference count |
| `ParticleMerging` | `0` | Merge particles of a species on a rank holding more than `ParticleMergingThreshold` times its reference count |
| `ParticleSplittingThreshold` | `0.95` | Lower edge of the band |
| `ParticleMergingThreshold` | `1.05` | Upper edge of the band |

The **reference count** of a species on a rank is the number the input loads there and the planet leaves: `npcelx * npcely * npcelz` times the rank's cells, in `Dipole` and `Dipole2D` only those whose centre is outside the planet. It does not depend on the state of the run, so a restart continues with the same reference. A rank that loads another number prints a warning at a fresh start. The [planetary species](#exosphere-ionisation) are not controlled. With only one option on, the run warns that the count is bounded on one side only.

The control acts on the count of a rank, not of a cell: it does not refill depleted cells of a rank whose total is inside the band.

**Splitting.**

- Before the mover, a rank below the band splits as many particles as it misses, each once per cycle at most, so a rank below half its reference at most doubles per cycle.
- A rank that has lost all particles of a species is not refilled.
- Parents are spread evenly over the rank's particles and change from cycle to cycle.
- A parent becomes two particles of half its charge and the same velocity, displaced by ±δ along one grid axis (never an axis with a single cell), inside the parent's cell. δ is half the loading interval of that axis, less for a parent near a cell face.
- Along one axis the node weight is linear, so the pair deposits exactly the parent's charge, current and pressure on every node: the fields do not see the split.
- A species is not split in a cycle in which it is merged. The run warns when `ParticleSplittingThreshold` is not below `ParticleMergingThreshold`: the two would undo each other.

**Merging.**

- After the moments, the species above the band that was merged longest ago is chosen, one per cycle and rank. Before the next mover it is sorted by cell.
- In every cell holding more than `npcelx * npcely * npcelz` particles, each particle looks for the nearest later particle in velocity. The two merge if |v₁ − v₂|² is at most 0.9 % of the cell's velocity variance, taken about its mean velocity so the test is frame-independent.
- The merged particle has the total charge, the centre of charge and the mean velocity of the pair. A particle merges at most once, and a cell stops at `npcelx * npcely * npcelz` particles.
- A merge keeps the charge, the momentum and the centre of charge exactly. It loses the kinetic energy of the relative motion, m₁m₂|v₁ − v₂|² / (2(m₁ + m₂)): at most 0.23 % of the mean thermal energy of a pair of equal particles.
- It keeps the ten node moments only for a pair along a grid axis with equal velocities. Otherwise it moves charge, current and pressure between the eight nodes of the cell, keeping their total charge.
- The search compares all pairs of a cell, so its cost grows with the square of the particles per cell.

## Exosphere ionisation

With `AddExosphereInjection = 1`, each cycle injects photoionised particles into the planetary species, those from index `ns_solar_wind` on.

| Key | Default | Description |
|---|---|---|
| `AddExosphereInjection` | `0` | `0` disables the source and `1` enables it |
| `ns_solar_wind` | `ns` | Number of solar-wind species |
| `ns_planetary` | `0` | Number of planetary species; with the source on, `ns - ns_solar_wind` |
| `RmaxExosphereInjection` | `3.0` | Outer radius of the source, from the planet centre. An enabled source with planetary species requires `0 <= Planet_radius < RmaxExosphereInjection` and distinct finite squared radii. The default `Planet_radius` is `5.0`, so set the radii explicitly |
| `MaxExosphereParticlesPerSpecies` | `0` | Nonnegative maximum per species, rank and cycle. `0` leaves the user limit unset |
| `NeutralSurfaceDensity` | required if `ns_planetary > 0` | N, per planetary species |
| `ExosphericScaleHeight` | required if `ns_planetary > 0` | H, per planetary species |
| `PhotoionizationFrequency` | required if `ns_planetary > 0` | ν, per planetary species |
| `MacroParticleWeightRatio` | required if `ns_planetary > 0` | w, per planetary species |

For one planetary species, injection produces that species alone. For multiple species, list adjacent electron–ion pairs. Each pair requires opposite `qom` signs and identical N, H, ν and w. Charge-to-mass magnitudes, thermal speeds and drifts may differ. The solver stores one neutral parent per pair and gives both partners the same random draws and particle limit. They enter at identical positions with opposite charges.

N and ν must be nonnegative. Either may be zero to disable production. A producing source also requires positive H and w, a finite positive charge magnitude and a finite positive peak rate. Set a positive particle limit if the peak expected count per cell exceeds `INT_MAX`.

In every active cell whose centre lies between `Planet_radius` (R) and `RmaxExosphereInjection`:

- The neutral density follows the Chamberlain profile n(r) = N exp(−(r − R)/H).
- The expected number of new particles is `npcel` · w · Δt · ν · n(r), with `npcel` the particles per cell of species 0. The sampler limits this value to the remaining allowance, injects the integer part and uses the remainder as the probability of one more.
- Each has charge sign(q/m) · V_cell / (`npcel` · 4π · w), a uniform position in the cell and a Maxwellian velocity with the species' thermal and drift speeds.

After MPI exchange the solver estimates how many additional particles fit using up to 80% of currently free GPU memory. It accounts for incoming particles, existing storage, particle IDs, array growth, transfer buffers and sorting. This estimate applies at every memory level. An allowance of zero skips injection. Once a species reaches its allowance, sampling stops immediately. This can change the random sequence of later cycles compared with older capped runs.

## Test particles

`nsTestPart` species are loaded at startup after the `ns` species, with the kinetic energy `energy` in units of m c² (γ = 1 + `energy`), the pitch angle `pitch_angle` (radians) relative to z (B is assumed along z), a random gyrophase, and the charge following the density of species 0. `TestPartOutputCycle` writes them, see [Output](output.md#test-particles).

In device mode, the solver generates up to 1,048,576 test particles at a time and copies each batch back for host output.

> **Limitation.** The time loop does not advance test particles: every output holds their initial state. Serial-HDF5 checkpoints write them, but a restart does not read them back: it loads them again from the input.
