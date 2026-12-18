# Output

[Documentation index](../README.md#documentation)

Physical units and the scaling of written quantities are in [Units](units.md). Checkpoints are in [Restart](restart.md), and the velocity analyses in [Data analysis](data-analysis.md).

## Overview

| Output | Interval | Content | Backend |
|---|---|---|---|
| Fields and moments | `FieldOutputCycle` | `FieldOutputTag`, `MomentsOutputTag` | `FieldWriteMethod` (required) |
| Particles | `ParticlesOutputCycle` | `ParticlesOutputTag`, species of `ParticlesOutputSpecies` | `ParticlesWriteMethod` |
| Checkpoints | `RestartOutputCycle > 0`, also at the end with `CallFinalize` | Fields and all particles (test particles only with `shdf5`) | `RestartWriteMethod` |
| Energy diagnostics | `DiagnosticsOutputCycle` | Energies, momentum, charge | Text |
| [Probes](#probes) | `StationaryProbeOutputCycle`, `MovingProbeOutputCycle` | E, B and the moments of each species at fixed points and along trajectories | Binary records |

These outputs go to `SaveDirName`, the checkpoints to `RestartDirName`, and the [data-analysis](data-analysis.md) records to `DataAnalysisOutputDir`.

## Output keys

Example for four species:

```text
SaveDirName    = data            # output folder
SimulationName = myrun           # nonempty filename prefix without directory separators

FieldWriteMethod = pvtk
FieldOutputCycle = 100
FieldOutputTag   = B+E
MomentsOutputTag = rho+J+P_tot

ParticlesOutputCycle   = 1000
ParticlesOutputTag     = position+velocity+q
ParticlesOutputSpecies = 0 1 0 1 # species 1 and 3 only
TrackParticleID        = 0 1 0 0 # IDs for species 1
ParticlesOutputTrackedFraction = -1 0.1 -1 -1
ParticlesOutputMaxPerCell      = 0 0 0 16
ParticlesWriteMethod   = adios2

DiagnosticsOutputCycle = 100
```

| Key | Default | Description |
|---|---|---|
| `SaveDirName` | `data` | [Output folder](running.md#output-folder) |
| `FieldOutputCycle` | `100` | Field and moment interval |
| `FieldOutputTag`, `MomentsOutputTag` | empty | [Tags](#field-and-moment-tags) |
| `ParticlesOutputCycle` | `0` | Particle interval |
| `ParticlesOutputTag` | empty | [Tags](#particle-tags) |
| `ParticlesOutputSpecies` | all `1` | Per-species mask, nonzero = written. With particle output on, at least one species |
| `ParticlesOutputTrackedFraction` | `-1` | [Fraction](#tracked-fraction) of a species with `TrackParticleID` that is written: 0 to 1, or `-1` for off |
| `ParticlesOutputMaxPerCell` | `0` | [Cap](#cap-per-cell) of written particles per cell and species; `0`: all |
| `ParticlesWriteMethod` | `adios2` if built, else `shdf5` | Particle backend |
| `AsyncOutput` | `1` | [Deferred writing](#deferred-writing) |
| `DiagnosticsOutputCycle` | `FieldOutputCycle` | [Energy diagnostics](#energy-diagnostics) interval |
| `TestPartOutputCycle` | `0` | [Test-particle](#test-particles) interval |
| `ParaviewScriptPath` | empty | ParaView Catalyst script, with `USE_CATALYST` |

**When.** Every output of an interval `N > 0` (fields and moments, particles, energy diagnostics, probes, [data analysis](data-analysis.md), test particles) is written at the multiples of `N`, cycle 0 included, and at the first and last cycles of a run. `N <= 0` switches it off. The last cycle is the state after the last loop cycle, which the final checkpoint also holds: cycle 1000 for a fresh run with `ncycles = 1000`; with `ncycles = 0` the first cycle is the last. At the last cycle E has not had the [∇·E correction](field-solver.md) of that cycle, which the next cycle or a restart applies.

**What.** A tag joins tokens with `+`, and spaces around a token are ignored. An empty tag writes nothing. An unknown field or moment token, or one naming a species at or above `ns`, is ignored with a warning. An unknown particle token stops the run.

**Checked at startup.** The run stops, naming the key, for:

- a missing `FieldWriteMethod`, one other than `shdf5`, `phdf5`, `pvtk` or `nbcvtk`, or an HDF5 one the build lacks;
- a `ParticlesWriteMethod` or `RestartWriteMethod` other than `adios2` or `shdf5`;
- a selection key with neither one nor `ns` values, or a value outside the range given in the table above.

Two settings without effect only warn, for a written species: a fraction other than `-1` on a species without `TrackParticleID`, and a cap on a species whose fraction is on.

## Backends

| `FieldWriteMethod` | Format | Needs |
|---|---|---|
| `pvtk` | VTK, blocking collective MPI-IO | |
| `nbcvtk` | VTK, non-blocking collective MPI-IO, in flight until the next output cycle | |
| `shdf5` | Serial HDF5, one file per rank | `USE_HDF5=ON` |
| `phdf5` | Parallel HDF5, one file per cycle, fields only | `USE_PHDF5=ON` |

`adios2` is not implemented for fields. `FieldWriteMethod` is checked also with the field output off.

| `ParticlesWriteMethod`, `RestartWriteMethod` | Format | Needs |
|---|---|---|
| `adios2` | ADIOS2 BP5, serial, one `.bp` directory per rank | `USE_ADIOS2=ON` |
| `shdf5` | Serial HDF5, one file per rank | `USE_HDF5=ON` |

[The backend table](../src/include/OutputBackend.h) defines input names, build capabilities, fallback order and restart filenames. The three methods are independent. A particle or checkpoint backend the build lacks is replaced by the other, and rank 0 warns once if such data are to be written. A build with neither writes no particles or checkpoints, warns, and runs on.

## Field and moment tags

`FieldOutputTag`, for example `B+E+rho`:

| Token | Data |
|---|---|
| `B`, `E` | Magnetic (including any external field) and electric field |
| `Je`, `Ji`, `Je2`, `Ji3` | Current of species 0, 1, 2, 3 |
| `rho` | Total charge density |

`MomentsOutputTag`, for example `rho+J+PXX+PYY+PZZ`. A bare token writes every species, a token with an index `<s>` one species, and a `_tot` token the sum over species:

| Token | Variants | Data |
|---|---|---|
| `rho` | `rho<s>`, `rho_tot` | Charge density |
| `J` | `J<s>`, `J_tot` | Current density |
| `P` | `P<s>`, `P_tot` | All 6 pressure components |
| `PXX`, `PXY`, `PXZ`, `PYY`, `PYZ`, `PZZ` | `PXX<s>`, `PXX_tot`, ... | One pressure component |
| `Q` | `Q<s>`, `Q_tot` | All 10 heat-flux components |
| `Qxxx`, `Qxxy`, `Qxxz`, `Qxyy`, `Qxyz`, `Qxzz`, `Qyyy`, `Qyyz`, `Qyzz`, `Qzzz` | `Qxyz<s>`, `Qxxx_tot`, ... | One heat-flux component |

Overlapping selections write each quantity once. For example, `Je` in the field tags and `J0` in the moment tags select the same current. A tensor total always includes every species, even if the request selects just one individual species. Unknown tokens and species indices outside the configured range produce a warning and are ignored.

### How the field writers share selections

[`OutputTagConfig::forEach`](../src/include/OutputTagConfig.h#L132) visits B, E, currents, densities, pressure and heat flux in that order. Each component visits selected species in ascending order, then its total. All ranks use this order for collective writes. [FieldOutput.h](../src/include/FieldOutput.h) resolves array views once per quantity.

```text
                   OutputTagConfig
                          │
                  forEach(variable)
                 ┌────────┴────────┐
           Vectors B, E, J    Scalars rho, P, Q
                 └────────┬────────┘
                          │
            ┌─────────────┴──────────────┐
      writeVTK<1 or 3>          PackedFields::forEach
      fillNodesXFastest         packRows or sum into slab
      Header and file view      Dataset name and extent
        ├─ pvtk    write, close   ├─ shdf5  per-rank dataset
        └─ nbcvtk  begin, end     └─ phdf5  collective hyperslab
```

**VTK.** [The writer](../src/ipic3d/inputoutput/ParallelIO.cpp#L122) builds its file list, headers and buffer offsets at initialisation. It stores big-endian float32 values with X fastest. A vector uses three adjacent floats per node and a single MPI vector element. Blocking writes reuse one buffer sized for the widest selected quantity. Split collectives use disjoint regions of one allocation. The nonblocking writer prepares all headers and file views before [launching the writes](../src/ipic3d/inputoutput/ParallelIO.cpp#L282). This keeps later file opens from waiting on pending writes. Each dataset retains its exact buffer pointer and file handle. [Completion](../src/ipic3d/inputoutput/ParallelIO.cpp#L224) ends and closes the outstanding files before the next write and at finalisation. An MPI write or completion failure stops the run before the buffer can be reused.

**HDF5.** [Both backends](../src/include/FieldOutput.h#L80) split vectors into components and reuse a double buffer across components and cycles. Z is contiguous. A tensor total accumulates in species order directly into this buffer. Serial HDF5 includes shared boundary nodes in each rank file. Parallel HDF5 writes each node once, with upper ranks owning the last global node. For example, pressure component `PXY2` becomes `/moments/species_2/pXY/cycle_0` in serial HDF5 at cycle 0 and `/Fields/pXY_2` in parallel HDF5.

**Grid ownership.** VTK and parallel HDF5 both take their [node extents and offsets](../src/ipic3d/inputoutput/ParallelIO.cpp#L35) from the grid. If an axis has 31 cells on two ranks, the ranks write nodes 0–15 and 16–31. Both use the same HDF5 chunk width of 16 cells even though the second rank owns only 15 cells.

**Checkpoints.** [The checkpoint selection](../src/include/OutputTagConfig.h#L107) includes E, evolved B, unscaled species densities, species currents and pressure. Serial HDF5 and ADIOS2 checkpoints use the same packed components. Both writers take the cell layout and the states of the open-face controls from [one checkpoint record](../src/include/CheckpointOutput.h). The sampled particle output has separate views so the checkpoint always gets the full population. The solver regenerates the imposed magnetic field at restart. Ordinary field output adds it while packing. The particle writers and restart readers share the [species paths, cell dimensions, offsets and counts](../src/include/OutputTagConfig.h#L272) and the [column names and selection](../src/include/OutputTagConfig.h#L316), including the optional ID.

**Host transfers.** A cycle copies the union of the arrays needed by its outputs and diagnostics. Heat flux uses a separate transfer. A checkpoint alone skips the cell-centred magnetic field, total charge, total current and potential.

## Particle tags

`ParticlesOutputTag`, for example `position+velocity+q+ID`:

| Token | Data |
|---|---|
| `position` | $x, y, z$ |
| `velocity` | $u, v, w$ |
| `q` | Charge |
| `ID` | Particle ID, for species with `TrackParticleID` |

Only the arrays and species written are copied from the GPU, and the mover waits for that copy, so a smaller particle output takes less time.

## Selecting the particles written

A species uses at most one selection. With `TrackParticleID` and a fraction other than `-1`, it writes its fraction and the cap has no effect. Any other species follows `ParticlesOutputMaxPerCell`.

Both use one number per particle: `u`, a 64-bit hash of the ID divided by `2^64`, uniform on [0, 1) and uncorrelated with position and velocity. Each species has its own hash, so species are selected independently. Since the ID never changes, neither does `u`. A species without IDs hashes the position and first velocity component instead, so each output writes another random sample.

Positions, velocities and IDs are written unchanged. The files hold the same variables and datasets as without a selection, and `particleNum<rank>.csv` keeps counting every particle.

### Tracked fraction

With `ParticlesOutputTrackedFraction = f`, a species with `TrackParticleID` writes the particles with `u < f`. `0` writes none (its variables and datasets are written empty) and `1` writes all.

- **Which.** About `f n` particles, give or take `sqrt(f (1 - f) n)`, each with probability `f` whatever its position or velocity. The same particles are written at every output until they leave the domain, and across restarts. A new particle (injected or split) is written if its `u < f`. With `ID` in the tag, trajectories can be followed from file to file.
- **Charge.** Each written particle has its charge divided by `f`. Densities, currents and pressures computed from them are on average those of the simulation; a cell holding `m` written particles gives its density within about `1 / sqrt(m)`.
- **Cost.** No sort: particles are compacted on the GPU and written in their order there. GPU memory: two buffers of 12 bytes in all per written particle of the largest selected species, plus a quarter for growth.

### Cap per cell

With `ParticlesOutputMaxPerCell = K > 0`, a cell holding `n` particles of a species writes `min(n, K)`: all when `n <= K`, otherwise the `K` with the smallest `u`.

- **Which.** A uniform random sample of the cell: each particle is written with probability `K / n`, and every set of `K` is equally likely, whatever their order on the GPU. With IDs, the same particles are written from one output to the next while the cell's population does not change.
- **Charge.** Each written particle has its charge times `Q / Q_kept`, the charges of all and of the written particles of the cell (`n / K` for equal charges). The charge of each cell is exact: binned by cell, the density is that of the simulation; interpolated to nodes it is close but not exact, because the written particles sit elsewhere in the cell. Currents and pressures are the cell's charge times the charge-weighted means of the written particles.
- **Cost.** Capped output and a checkpoint on the same cycle share one request for [sorted particles](particles.md#sorting). They can reuse an existing full sort. A cell's particles are written together. The sort buffers take 12 bytes per particle of capacity plus three integers per cell. The first sort allocates them for the rest of the run unless periodic sorting already allocated them at startup.

## Files

Fields are written on the global node grid `(nxc+1) × (nyc+1) × (nzc+1)`, except `shdf5`, which holds each rank’s physical nodes (local cell count plus one on each axis). Adjacent rank files both contain their shared boundary nodes. Guard nodes are excluded. Earlier versions also wrote the high-side guard plane on each axis. A file continued across this change can contain both shapes, so readers should use each cycle’s dataset dimensions.

| Output | Backend | Files |
|---|---|---|
| Fields, moments | `pvtk`, `nbcvtk` | `<SimulationName>_<quantity>_<cycle>.vtk`: binary `STRUCTURED_POINTS`, one per quantity and cycle |
| | `phdf5` | `<SimulationName>_<cycle:05d>.h5`, datasets in group `Fields` |
| | `shdf5` | `proc<rank>.hdf` with `settings.hdf`, datasets `/fields/...`, `/moments/...` |
| Particles | `adios2` | `particle_<rank>.bp`: one step per output cycle, variables `cycle`, `part<s>PositionX`, ..., `part<s>VelocityU`, ..., `part<s>charge`, `part<s>ID` |
| | `shdf5` | `proc<rank>.hdf`: `/particles/species_<s>/{x,y,z,u,v,w,q,ID}/cycle_<N>` |
| Test particles | serial HDF5 | `proc<rank>.hdf`: `/testparticles/species_<s>/{x,y,z,u,v,w,ID}/cycle_<N>`, with `s` counting on after the `ns` species |
| Checkpoints | `adios2`, `shdf5` | See [Restart](restart.md#checkpoint-slots) |
| Energy diagnostics | text | `ConservedQuantities.txt` |
| [Probes](#probes) | binary, JSON | In `probes/stationary` and `probes/moving`: `probe<id>.bin` with `.json`, `probes.json` |
| Planet surface balance | text | `PlanetBC.txt`, see [Planet surface](boundary-conditions.md#planet-surface-dipole-dipole2d) |
| Run record | text | `SimulationData.txt`, `particleNum<rank>.csv` (particles of each species at every cycle, the last included) |

A species outside `ParticlesOutputSpecies` has no particle variables or datasets, and `ID` exists only for species with `TrackParticleID`.

All four field writers use the same GPU sum for `J_tot`. Requesting only `J_tot` copies three current components to the host. A simultaneous species-current request, energy diagnostic, or checkpoint can also require the species arrays.

Names of the field datasets:

| Tag | VTK `<quantity>` | `phdf5` dataset | `shdf5` path (with `/cycle_<N>`) |
|---|---|---|---|
| `B` | `B` | `Bx`, `By`, `Bz` | `/fields/B{x,y,z}` |
| `E` | `E` | `Ex`, `Ey`, `Ez` | `/fields/E{x,y,z}` |
| `rho`, `rho<s>` (moments) | `rho<s>` | `rho_<s>` | `/moments/species_<s>/rho` |
| `rho` (fields), `rho_tot` | `rho_tot` | `rho_tot` | `/moments/rho` |
| `J`, `J<s>`, `Je`, ... | `J<s>` | `Jx_<s>`, `Jy_<s>`, `Jz_<s>` | `/moments/species_<s>/J{x,y,z}` |
| `J_tot` | `J_tot` | `Jx_tot`, ... | `/moments/J{x,y,z}` |
| `PXX`, `P`, ... | `PXX<s>`, ... | `pXX_<s>`, ... | `/moments/species_<s>/p{XX,XY,...,ZZ}` |
| `PXX_tot`, ... | `PXX_tot`, ... | `pXX_tot`, ... | `/moments/pXX_tot` |
| `Qxxx`, `Q`, ... | `Qxxx<s>`, ... | `Qxxx_<s>`, ... | `/moments/species_<s>/Qxxx` |
| `Qxxx_tot`, ... | `Qxxx_tot`, ... | `Qxxx_tot`, ... | `/moments/Qxxx_tot` |

## Restarts and existing files

A restart from cycle `N` continues the files of the run it resumes, so that each file holds one history. Before its first cycle it removes from every output file of that run:

- **what belongs to a cycle after `N`:** the remains of a run that went further, whether the restart writes that output or not;
- **what it writes again at `N`:** an output that is on is due at the first cycle (see [When](#output-keys)), so its data of cycle `N` are replaced. An output that is off keeps what the earlier run wrote at `N`.

A file that the restart cannot continue is kept as `*_before_cycle<N>*` (`_2`, `_3`, ... if such a file exists), a new one starts and the run warns. To keep everything the earlier run wrote, restart into another `SaveDirName`.

| Files | Removed | Kept aside when |
|---|---|---|
| `ConservedQuantities.txt`, `particleNum<rank>.csv` | Rows | The columns differ |
| `PlanetBC.txt` | Rows after `N`: the row `N` holds the interval up to `N − 1` and is not written again | The columns differ |
| [Probes](#probes-on-a-restart) and [data-analysis](data-analysis.md#restarts) records | Records | Other probes, layout, record format or decomposition |
| `proc<rank>.hdf` | Datasets `cycle_<N>`, those of `N` only in the groups written again (fields and moments, particles, test particles) | Another decomposition or periodicity, with `settings.hdf` |
| VTK and parallel-HDF5 files, one per cycle | Files of the cycles after `N`; that of `N` is overwritten | |
| `particle_<rank>.bp` | Steps | |

- A file of a rank that the restart lacks is cut like the others.
- A file that the run would continue but cannot read or cut stops the run before the first cycle.
- HDF5 may keep the freed space (`h5repack` reclaims it). `proc<rank>.hdf` is created only when the run writes serial-HDF5 fields, particles or test particles; serial-HDF5 checkpoints write `settings.hdf` in `RestartDirName`.
- `SimulationData.txt` is rewritten with the restart's record.

## Deferred writing

With `AsyncOutput = 1`, the particle outputs, checkpoints, `shdf5` field outputs and [probes](#probes) are written by writer threads while the run goes on. With `0` they are written at their cycle on the main thread.

- A cycle waits only for the copy of its data to host memory, except that a checkpoint first waits for every pending write, and a `phdf5` field or test-particle output for the pending HDF5 writes. One writer thread for HDF5 and one for ADIOS2 then write, at low priority, in cycle order.
- The host buffers keep the data until written, so a later copy into them waits for the writer, and an output may take until the next copy of its data to reach the disk.
- The end of the run waits for the last writes and prints the time the main thread waited for the writers.
- A writer error stops the run: an ADIOS2 one at the next cycle, naming the output; a serial-HDF5 one at once.
- The `pvtk`, `nbcvtk` and `phdf5` outputs (collective MPI writes, which only the main thread may make), the energy diagnostics and the test particles are written at their cycle, on the host while the GPU mover of that cycle runs.

## Energy diagnostics

At the cycles of `DiagnosticsOutputCycle` (see [When](#output-keys)), the last MPI rank appends a row to `ConservedQuantities.txt`, with the columns `Cycle`, `Total_Energy`, `Momentum`, `Eenergy`, `Benergy`, `Kenergy`, `Total_Charge`, then `Ke[0…ns−1]`, `BulkE[0…ns−1]`, `Mom[0…ns−1]`, `Q[0…ns−1]`, then `Px`, `Py`, `Pz` and `Gauss_RMS`. On a restart the table continues with each cycle once, see [Restarts and existing files](#restarts-and-existing-files).

`Gauss_RMS` is the absolute root-mean-square error in Gauss's law over all $N$ physical cells across all ranks.

$$
\mathrm{Gauss\_RMS} =
\sqrt{\frac{1}{N}\sum_c
\left[\mathrm{divN2C}(\mathbf{E}^{n})_c - 4\pi\rho_c^n\right]^2}.
$$

The diagnostic uses the same node-to-cell divergence and cell charge density (including configured smoothing) as the [electric field correction](field-solver.md#e-correction). It samples $E^n$ after any scheduled correction and boundary updates. It includes cells excluded from correction and omits ghost cells. The column is also written with `PoissonCorrection = no`.

- `Total_Energy` is `Eenergy + Benergy + Kenergy`. `Q[s]` is the sum of the particle charges of species s, and `Total_Charge` their sum.
- `Eenergy` is the node sum $\sum w\,\tfrac12\Delta V|\mathbf E|^2/4\pi$.
- `Benergy` is the cell sum $\sum\tfrac12\Delta V|\mathbf B_c+\mathbf B_{\text{ext}}|^2/4\pi$, with the cell B that Faraday's law advances and the node $\mathbf B_{\text{ext}}$ averaged over the 8 corners. E on nodes and B on cells are the pair the discrete energy balance holds for; the node B is an interpolation that filters the grid scale.
- At a restart `Benergy` drops, see [Restart](restart.md#checkpoint-content).
- Node sums count each global node once. The trapezoidal weight $w$ is ½ per non-periodic domain face the node lies on.
- `Ke[s]`, with $m=q/(q/m)$: $\sum(\gamma-1)mc^2$ in `Dipole` and `Dipole2D`, whose mover is relativistic, and $\sum\tfrac12mv^2$ otherwise. `Kenergy` is their sum. In the relativistic cases a particle with $|v|\ge c$, which only loaded data can hold and the mover deletes, is left out of `Ke[s]` and `Mom[s]`.
- `Mom[s]` is the magnitude of $\sum\gamma m\mathbf v$ ($\gamma=1$ in the non-relativistic cases). `Momentum` is the magnitude of the total, with components `Px`, `Py`, `Pz`.
- `BulkE[s]` is the node sum $\sum w\,\tfrac12\Delta V|\mathbf J_s|^2/(\rho_s\,q_s/m_s)$.

## Probes

Probes sample E, B and the moments of every species at points of the domain, in any case. They replace no other output: a sample is small enough to take at every cycle. A run can have two sets of them, each with its own keys, interval, half-widths and files:

- **Stationary probes** stay at the positions of the input file.
- **Moving probes** follow [trajectories](#trajectories-of-the-moving-probes): each the points of a file, or an [orbit](#orbits-of-the-moving-probes) around a body.

```text
StationaryProbeOutputCycle  = 1               # sample at every cycle
StationaryProbeAverageCells = 0               # CIC interpolation
StationaryProbeNumber       = 2
StationaryProbePositions    = 12.5 5.0 0.1    # x y z of probe 0
                              20.0 5.0 0.1    # probe 1

MovingProbeOutputCycle      = 1
MovingProbeAverageCells     = 2 2 0           # mean over 5 x 5 cells, CIC along z
MovingProbeNumber           = 3
MovingProbeTrajectories     = flyby.txt orbit orbit   # a file of points, or an orbit
```

Check the `Stationary probes` and `Moving probes` lines printed at startup: a misspelt key is [ignored](input-file.md#syntax), and a set whose `OutputCycle` key is missing or misspelt is `off`. Each key belongs to one set:

| Key | Default | Description |
|---|---|---|
| `StationaryProbeOutputCycle`, `MovingProbeOutputCycle` | `0` | Interval in cycles, see [When](#output-keys). `<= 0` switches the set off, and its other keys are not read |
| `StationaryProbeAverageCells`, `MovingProbeAverageCells` | `0` | [Half-widths](#values-of-a-probe) `cx cy cz` in cells, or one number for the three |
| `StationaryProbeNumber`, `MovingProbeNumber` | required | Number of probes of the set |
| `StationaryProbePositions` | required | `x y z` of each probe, in the units of `Lx`, inside the box or on its faces |
| `MovingProbeTrajectories` | required | For each probe, separated by spaces, the file of its points, or the word `orbit` for a probe on an [orbit](#orbits-of-the-moving-probes), which has its own keys. The files are paths from the working directory, without spaces, quotes or backslashes |

A required key is needed only when its set is on. A list may take several lines, but **a blank line ends it**: the number of probes then does not match and the run stops. So does a wrong number of values, a value that is not a number, a negative half-width, a stationary position outside the box, a trajectory file that cannot be read and an orbit that is no ellipse. Startup prints, for the stationary probes, how many boxes are cut at the domain or lie on several ranks, and warns of probes that give the same values; for the moving ones, the points of each trajectory, or the eccentricity of its orbit and the cycles in which the probe goes round it, and whether it leaves the domain.

### Trajectories of the moving probes

A trajectory with points is a text file with one point per line, `t x y z`:

```text
# t      x     y    z
  0.0    1.0   3.0  0.1
120.0   45.0   7.0  0.1
```

- **Units.** `t` is the time of the code, `n dt` at cycle `n`. `x y z` are in the units of `Lx` from the corner of the box, like the stationary positions.
- **Format.** The times increase. `#` starts a comment, blank lines are skipped.
- **Between two points** the probe is on the line between them. Before the first point it waits there, and after the last one it stays there: a file of one point is a probe that does not move, and a straight flight needs two.
- **Curves** need points close enough: the line between two points of an arc of radius `R`, a distance `s` apart, is at most `s²/8R` from it.
- **Leaving the domain.** Along a periodic axis (`PERIODICX`, ...) the probe comes back through the opposite face, so a long straight line flies through a periodic box many times. Beyond any other face it has no values until it is back: its records then have `cells = 0` and NaN.

Every rank reads the files at startup, so every node must see them, and computes the same positions from them, to the last bit: no rank is told where a probe is.

### Orbits of the moving probes

A probe on an orbit goes round a body on the ellipse of the two-body problem, which has the centre of the body at a focus. At each sample it is where the exact solution has it, from Kepler's equation:

```text
MovingProbeTrajectories           = orbit orbit
MovingProbeOrbitMu                = 2.26e-7       # G M of the body
MovingProbeOrbitCenter            = 32 32 32      # default: the planet
MovingProbeOrbitPeriapsis         = 11.97 12.42   # one per orbit, or one for all
MovingProbeOrbitApoapsis          = 16.15 57.7
MovingProbeOrbitInclination       = 90
MovingProbeOrbitNode              = 0             # from +x of the box
MovingProbeOrbitPeriapsisArgument = 60 0
MovingProbeOrbitPeriapsisTime     = 0
MovingProbeOrbitSpeedup           = 1000
```

| Key | Default | Description |
|---|---|---|
| `MovingProbeOrbitMu` | required | `G M` of the body, in the units of the code, length³ / time²: `G M T0² / L0³` for a code length of `L0` and a code time of `T0` |
| `MovingProbeOrbitCenter` | `x_center_planet y_center_planet z_center_planet` | Centre of the body, `x y z` in the box |
| `MovingProbeOrbitPeriapsis`, `MovingProbeOrbitApoapsis` | required | Radii from the centre, in the units of `Lx`, with `0 < periapsis <= apoapsis` |
| `MovingProbeOrbitInclination` | `0` | Degrees between the normal of the orbit (`r × v`) and `+z`, from 0 to 180: 90 is a polar orbit, above 90 a retrograde one |
| `MovingProbeOrbitNode` | `0` | Degrees from `+x` towards `+y` to the ascending node, where the probe goes up through the plane `z` of the centre |
| `MovingProbeOrbitPeriapsisArgument` | `0` | Degrees from that node to the periapsis, in the direction of motion |
| `MovingProbeOrbitPeriapsisTime` | `0` | A time of the code at which the probe is at the periapsis; it may be negative |
| `MovingProbeOrbitSpeedup` | `1` | How many times faster the probe goes round, above 0 |

`Mu` and `Center` are those of the body, for every orbit. Each of the other keys takes one value for all the orbits, or one per orbit, in the order of the probes.

- **Shape.** `a = (rp + ra) / 2` and `e = (ra − rp) / (ra + rp)`; a revolution of the orbit takes `2π sqrt(a³ / G M)`, its `period` in the files.
- **Axes.** The angles are in the axes of the box. An orbit known in a frame whose `X` points against the flow of the box along `+x` (for a planet, towards the Sun) has a node angle 180 degrees larger here, plus the angle between the two frames about `z`, if any.
- **Speed-up.** The probe goes round the same ellipse that many times faster, in the period over the speed-up, so that a run samples more of it. `vx vy vz` in its records stay the velocity of the orbit, without the speed-up: that of a spacecraft there, which the [change of frame](#frame-of-the-values) needs.
- **Same processors.** An orbit needs the sine and the cosine of the C library, which every rank evaluates. The nodes of a run must have the same processors, so that every rank gets the same positions.

An orbit can leave the domain as a trajectory with points can, with the same rule.

### Values of a probe

Each axis follows its own rule, so `2 2 0` averages along x and y, and interpolates along z:

| Half-width | Value along that axis |
|---|---|
| `0` | Linear interpolation between the two nodes of the cell of the probe, with the **CIC weights** that the particles use to read the fields and to deposit the moments |
| `c > 0` | Mean over the cells from `c` before the cell of the probe to `c` after it, where each cell counts as the mean of its nodes. The box is cut at the domain, **also at periodic faces**, so the value then belongs to the middle of what is left (`sampled_at` in the files of a stationary probe) |

The cell of a probe at `x` is `floor(x / dx)`, and at `x = Lx` the last one. Rounding can give a position on a cell face to either cell: the file of a stationary probe says which (`cell`), and for a moving one it is `floor(x / cell_size)` of each record. Interpolation gives the same value from both, averages do not. The box of a moving probe is around the cell it is in at the sample: it moves on by a whole cell when the probe does, and `cells` in each record counts those that the domain leaves of it.

- **Time.** The values are those of cycle `n` at the time `n dt`, the same as the field output of that cycle: E (after the ∇·E correction, if any), B and the moments are at the same time. E is that of the solver, not smoothed. The mover reads another one, E at `n + θ`, [smoothed](field-solver.md#smoothing) if smoothing is on. A moving probe is where its trajectory has it at `n dt`.
- **B** is the B of the nodes plus the external field, as in the field output.
- **Moments** are those of each species, never summed over species, in the [written units](units.md#written-quantities): ρ is multiplied by 4π, and P is the second moment, with the bulk flow. It averages exactly; the [thermal pressure](units.md#derived-quantities) does not, so compute it from the averaged ρ, J and P. It then includes the differences of the bulk flow within the box.
- **Planet and outflow layer.** Nodes there have the moments that the solver sets: see [Boundary conditions](boundary-conditions.md).
- **Frame.** The values are those of the simulation frame, also for a moving probe: see [below](#frame-of-the-values).

### Frame of the values

Every value is in the **simulation frame**, where the grid and the planet are at rest, as in the field output. This holds for a moving probe too: its motion only changes where it samples, and E, J and P are **not transformed** to its frame. Its records have what the transformation needs: its velocity $\mathbf V$ = (`vx`, `vy`, `vz`), with E, B and the moments at the same place and time. For a probe much slower than light, as a spacecraft is:

| Value | In the frame of the probe |
|---|---|
| E | $\mathbf E'=\mathbf E+\mathbf V\times\mathbf B/c$, with the `c` of the input file. Only the part of E perpendicular to B changes |
| B, and ρ of a species | Unchanged |
| J of a species | $\mathbf J'=\mathbf J-\rho\mathbf V$ |
| P of a species | $P'_{ij}=P_{ij}-V_iJ_j-J_iV_j+\rho V_iV_j$ |

- **ρ** is here the written one divided by 4π, a factor that J and P do not have.
- The [thermal pressure](units.md#derived-quantities) is the same in both frames.
- The formulas are linear in the sampled values, so they also hold for averages.
- **On an orbit**, use `vx vy vz` as they are: the velocity of the orbit, without the speed-up. Do not multiply it by `MovingProbeOrbitSpeedup`, and do not take the velocity from the recorded positions, which change that many times faster: $\mathbf V\times\mathbf B$ would be too large by the same factor.
- **With points**, `vx vy vz` is the slope of the line between two of them. If the times of the file are compressed, to fly the trajectory some number of times faster, divide `vx vy vz` by that number first.

The [Python reader](#reading-the-probes) gives the values in the simulation frame too, with an example of the transformation of E.

### Communication

- **Stationary probes.** With `StationaryProbeAverageCells = 0` they make **no MPI call**: the 8 nodes of a cell are on the rank of the cell. The same holds for averages whose boxes all lie on one rank. Otherwise each rank sends the sums of its part of a box to the rank of the probe, 8 bytes per value whatever the size of the box, with buffers and messages set up once at startup. A box can reach any number of ranks.
- **Moving probes.** Rank 0 owns them all, wherever they are, so that the file of a probe has one writer for the whole run. Each rank with cells of the box of a probe sends its sums to rank 0, also without averaging: one message per sample from each such rank, 8 bytes per value and probe. What happens when a probe comes to another rank: [Architecture](architecture.md#probes).

### Files of the probes

The stationary probes write in `<SaveDirName>/probes/stationary` and the moving ones in `<SaveDirName>/probes/moving`. Each probe has its own pair of files there, written by the rank of its cell (stationary) or by rank 0 (moving):

- **`probe<id>.bin`**: one record per sample, a 32-byte header (`magic`, `cycle`, `time`, `probe`, `values`, `record_bytes`), then `values` float64. The values are `Ex Ey Ez Bx By Bz`, then for each species `s` `rho_s Jx_s Jy_s Jz_s PXX_s PXY_s PXZ_s PYY_s PYZ_s PZZ_s`. Those of a moving probe start with seven more, `x y z vx vy vz cells`: where it is at the sample, back in the domain along a periodic axis; its velocity, that of the line between two points (at rest before the first and after the last) or that of the orbit, without the speed-up; and the cells of its box (`0` outside the domain). `<id>` is the place of the probe in the list of its set, from 0, and is in every record (`probe`).
- **`probe<id>.json`** describes it: the names of the values (`columns`), `qom` and `dt`, the rank that writes the file, and the `probe`. A stationary one has its `id`, its `position`, the point its values are at (`sampled_at`), its `cell` and place in it (`xi`), its box (`box_first_cell`, `box_cells`, `cells`, the sides that were `cut`) and all the `subdomains` of the box. A moving one has its `id` and its `trajectory`: the file, with the number of `points` and the `time` of the first and the last, or `orbit`, with the values of the orbit keys and its `semi_major_axis`, `eccentricity` and `period`.
- **`probes.json`**, by rank 0: each probe of the set with its file.

A sample of a stationary probe takes `32 + 8 (6 + 10 ns)` bytes: 400 bytes with 4 species, so 100 probes sampled 100 000 times take 4 GB. A moving one takes 56 bytes more. A folder holds two files per probe.

A thread of its own appends the samples of each set, with [`AsyncOutput`](#deferred-writing) `= 1`; with `0` the main thread writes them. A write opens the file of each probe of the rank once, for all the samples it holds. It happens when a 4 MB buffer is full, at the first sample taken 30 s or more after the first one in the buffer (unless the other buffer is still being written), before every checkpoint and at the end of the run. A run that is killed therefore loses only samples that a restart from its last checkpoint takes again (a crash of the node can lose more: nothing forces the files to the disk). The main thread waits only for a disk that falls a full buffer behind. A failed write (a full disk) is taken back, and the run stops.

### Probes on a restart

The two sets restart independently, each by the same rule:

- **The same probes, half-widths and species:** the samples from the restart cycle on are cut, then the files continue, with each cycle once ([the rule](#restarts-and-existing-files)). This holds on another decomposition too: a file belongs to its probe, whatever rank writes it. A moving probe is the same when its trajectory file has the same name, or when it is still on an orbit: the points and the orbit may change, since each record says where the probe was.
- **Anything else:** rank 0 warns and keeps the files of every probe of the set as `*_before_cycle<N>.*`, and new ones start.
- **Set switched off:** rank 0 cuts the samples of every probe of the set after the restart cycle.

A checkpoint holds nothing of the probes: a moving one is where its trajectory has it at the restart cycle. At that cycle the values are those of the run without a restart. Afterwards they can differ, since a checkpoint holds only the B of the nodes, see [Restart](restart.md#checkpoint-content).

### Reading the probes

`postprocessing_tools/python/read_analysis_records.py` reads a set of a run (its folder) or one probe (its `.bin` file):

```python
import numpy as np
from read_analysis_records import read_probes
probes = read_probes("data/probes/stationary")
probes["By"]                 # (samples, probes), with probes.time
probes.sampled_at            # (probes, 3); probes.subdomain: their ranks
probes.thermal_pressure(1)   # species 1: (samples, probes, 3, 3)
moving = read_probes("data/probes/moving")
moving["x"], moving["vx"]    # where each probe is, and its velocity
moving["By"]                 # By there

# E in the frame of each moving probe (c: that of the input file)
def vector(name):            # (samples, probes, 3)
    return np.stack([moving[name + a] for a in "xyz"], -1)
c = 1.0
E_probe = vector("E") + np.cross(vector("v"), vector("B")) / c
```

```shell
python read_analysis_records.py data/probes/moving                             # the probes
python read_analysis_records.py data/probes/moving --probe 3 --text probe3.txt # cycle, time, values
```

### Plotting the trajectories

`postprocessing_tools/python/plot_probe_trajectories.py` plots the moving probes in 3D, in the domain and around the planet. **Before a run** it needs the input file only, and shows where the probes will be at their samples. **After a run** it takes the probes too, and shows where they were:

```shell
python plot_probe_trajectories.py run.inp                                      # before the run
python plot_probe_trajectories.py run.inp --cycles 20000                       # beyond ncycles, for restarts
python plot_probe_trajectories.py run.inp data/probes/moving                   # after the run
python plot_probe_trajectories.py run.inp data/probes/moving --probe 0 --save orbit.png
```

- **The prediction** starts at cycle 0 and has the same positions as the records of the run, up to rounding. Run the script where the run will start, since the trajectory files are paths from there. It refuses the [probe keys](#probes) of the trajectories that the run would refuse.
- **What it prints:** for each probe, its samples, those outside the domain, its distances from the planet and, if any, its samples **inside the planet**, which the run does not check.
- **Options:** `--probe ID` shows one probe (a plot has at most 8), `--view` sets where the plot is seen from, and `--save` writes it to a file. Without `--save` it opens on screen, where it can be turned.

## Test particles

`TestPartOutputCycle` (see [When](#output-keys)) writes their positions, velocities and IDs with the serial-HDF5 writer into `proc<rank>.hdf`, whatever the write methods. A build without HDF5 warns and does not write them. See the [limitation](particles.md#test-particles).
