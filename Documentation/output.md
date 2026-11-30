# Output

[Documentation index](../README.md#documentation)

Physical units and the scaling of written quantities are in [Units](units.md). Checkpoints are in [Restart](restart.md), and the velocity analyses in [Data analysis](data-analysis.md).

## Overview

| Output | Interval | Content | Backend |
|---|---|---|---|
| Fields and moments | `FieldOutputCycle` | `FieldOutputTag`, `MomentsOutputTag` | `FieldWriteMethod` (required) |
| Particles | `ParticlesOutputCycle` | `ParticlesOutputTag`, species of `ParticlesOutputSpecies` | `ParticlesWriteMethod` |
| Checkpoints | `RestartOutputCycle`, and at the end with `CallFinalize` | Fields and all particles (test particles only with `shdf5`) | `RestartWriteMethod` |
| Energy diagnostics | `DiagnosticsOutputCycle` | Energies, momentum, charge | Text |
| [Probes](#probes) | `ProbesOutputCycle` | E, B and the moments of each species at fixed points | Binary records |

These outputs go to `SaveDirName`, the checkpoints to `RestartDirName`, and the [data-analysis](data-analysis.md) records to `DataAnalysisOutputDir`.

## Output keys

Example for four species:

```text
SaveDirName    = data            # output folder
SimulationName = myrun           # prefix of VTK and parallel-HDF5 files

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

**When.** An output of interval `N > 0` is written at the multiples of `N`, cycle 0 included; the field output also at the first cycle of a restart. `N <= 0` switches it off.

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

The three methods are independent. A particle or checkpoint backend the build lacks is replaced by the other, and rank 0 warns once if such data are to be written. A build with neither writes no particles or checkpoints, warns, and runs on.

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
- **Cost.** The species must be sorted by cell, so a particle output cycle sorts it once more, as a checkpoint does (one sort when both fall on the same cycle). A cell's particles are written together. GPU memory: the sort's buffers, 12 bytes per particle of capacity plus three integers per cell, which a run with checkpoints or `SortingCycle` holds already; otherwise the first capped output allocates them for the rest of the run.

## Files

Fields are written on the global node grid `(nxc+1) × (nyc+1) × (nzc+1)`, except `shdf5`, which holds each rank's local nodes.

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
| [Probes](#probes) | binary, JSON | `probes/probe<id>.bin` with `.json`, `probes/probes.json` |
| Planet surface balance | text | `PlanetBC.txt`, see [Planet surface](boundary-conditions.md#planet-surface-dipole-dipole2d) |
| Run record | text | `SimulationData.txt`, `particleNum<rank>.csv` (particles of each species, every cycle) |

A species outside `ParticlesOutputSpecies` has no particle variables or datasets, and `ID` exists only for species with `TrackParticleID`.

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

A restart appends to the files of the run it continues. It runs again from its checkpoint cycle, so it writes the outputs of that cycle and later again.

- **VTK and parallel-HDF5 files**, one per cycle, are overwritten.
- **`particle_<rank>.bp`:** the repeated cycles are appended as further steps. The last step of a cycle is the one of the restart. This also holds on another decomposition, so a rank's file then holds steps of two subdomains.
- **`SimulationData.txt`** is rewritten with the restart's record; `ConservedQuantities.txt` and `particleNum<rank>.csv` are appended to, see [Energy diagnostics](#energy-diagnostics).
- **`proc<rank>.hdf`**, with `FieldWriteMethod = shdf5` or when the restart writes serial-HDF5 particles or test particles:
  - Before the first cycle, each rank removes its datasets `cycle_<N>` with `N` at or after the restart cycle, including those of outputs no longer written, so each file holds one history. To keep the earlier outputs, restart into another `SaveDirName`. HDF5 may keep the freed space (`h5repack` reclaims it).
  - On another decomposition or periodicity, the files of the earlier run, `settings.hdf` included, are kept as `*_before_cycle<N>.hdf` (`_2`, `_3`, ... if such a file exists), new files start and rank 0 warns.
  - A rank file the run would continue but cannot open or rewrite stops the run before the first cycle.

## Deferred writing

With `AsyncOutput = 1`, the particle outputs, checkpoints, `shdf5` field outputs and [probes](#probes) are written by writer threads while the run goes on. With `0` they are written at their cycle on the main thread.

- A cycle waits only for the copy of its data to host memory, except that a checkpoint first waits for every pending write, and a `phdf5` field or test-particle output for the pending HDF5 writes. One writer thread for HDF5 and one for ADIOS2 then write, at low priority, in cycle order.
- The host buffers keep the data until written, so a later copy into them waits for the writer, and an output may take until the next copy of its data to reach the disk.
- The end of the run waits for the last writes and prints the time the main thread waited for the writers.
- A writer error stops the run: an ADIOS2 one at the next cycle, naming the output; a serial-HDF5 one at once.
- The `pvtk`, `nbcvtk` and `phdf5` outputs (collective MPI writes, which only the main thread may make), the energy diagnostics and the test particles are written at their cycle, on the host while the GPU mover of that cycle runs.

## Energy diagnostics

Every `DiagnosticsOutputCycle` cycles, the last MPI rank appends a row to `ConservedQuantities.txt`, with the columns `Cycle`, `Total_Energy`, `Momentum`, `Eenergy`, `Benergy`, `Kenergy`, `Total_Charge`, then `Ke[0…ns−1]`, `BulkE[0…ns−1]`, `Mom[0…ns−1]`, `Q[0…ns−1]`, and `Px`, `Py`, `Pz`. A restart appends, so the rows of the cycles it repeats appear twice; `particleNum<rank>.csv` is appended to the same way, with a header line from each restart. A file with other columns is renamed `ConservedQuantities.txt.before_cycle_<cycle>` and a new one starts.

- `Total_Energy` is `Eenergy + Benergy + Kenergy`. `Q[s]` is the sum of the particle charges of species s, and `Total_Charge` their sum.
- `Eenergy` is the node sum $\sum w\,\tfrac12\Delta V|\mathbf E|^2/4\pi$.
- `Benergy` is the cell sum $\sum\tfrac12\Delta V|\mathbf B_c+\mathbf B_{\text{ext}}|^2/4\pi$, with the cell B that Faraday's law advances and the node $\mathbf B_{\text{ext}}$ averaged over the 8 corners. E on nodes and B on cells are the pair the discrete energy balance holds for; the node B is an interpolation that filters the grid scale.
- At a restart `Benergy` drops, see [Restart](restart.md#checkpoint-content).
- Node sums count each global node once. The trapezoidal weight $w$ is ½ per non-periodic domain face the node lies on.
- `Ke[s]`, with $m=q/(q/m)$: $\sum(\gamma-1)mc^2$ in `Dipole` and `Dipole2D`, whose mover is relativistic, and $\sum\tfrac12mv^2$ otherwise. `Kenergy` is their sum. In the relativistic cases a particle with $|v|\ge c$, which only loaded data can hold and the mover deletes, is left out of `Ke[s]` and `Mom[s]`.
- `Mom[s]` is the magnitude of $\sum\gamma m\mathbf v$ ($\gamma=1$ in the non-relativistic cases). `Momentum` is the magnitude of the total, with components `Px`, `Py`, `Pz`.
- `BulkE[s]` is the node sum $\sum w\,\tfrac12\Delta V|\mathbf J_s|^2/(\rho_s\,q_s/m_s)$.

## Probes

Probes sample E, B and the moments of every species at fixed points, in any case. They replace no other output: a sample is small enough to take at every cycle.

```text
ProbesOutputCycle  = 1               # sample at every cycle
ProbesAverageCells = 0               # CIC interpolation
ProbesNumber       = 2
ProbesPositions    = 12.5 5.0 0.1    # x y z of probe 0
                     20.0 5.0 0.1    # probe 1
```

| Key | Default | Description |
|---|---|---|
| `ProbesOutputCycle` | `0` | Interval in cycles. `<= 0` switches the probes off, and the other keys are not read |
| `ProbesAverageCells` | `0` | [Half-widths](#values-of-a-probe) `cx cy cz` in cells, or one number for the three |
| `ProbesNumber` | required | Number of probes |
| `ProbesPositions` | required | `x y z` of each probe, in the units of `Lx`, inside the box or on its faces. The list may take several lines, but **a blank line ends it**: `ProbesNumber` then does not match and the run stops |

A wrong number of values, a value that is not a number, a negative half-width or a position outside the box stops the run. Startup prints how many boxes are cut at the domain or lie on several ranks, and warns of probes that give the same values.

### Values of a probe

Each axis follows its own rule, so `2 2 0` averages along x and y, and interpolates along z:

| Half-width | Value along that axis |
|---|---|
| `0` | Linear interpolation between the two nodes of the cell of the probe, with the **CIC weights** that the particles use to read the fields and to deposit the moments |
| `c > 0` | Mean over the cells from `c` before the cell of the probe to `c` after it, where each cell counts as the mean of its nodes. The box is cut at the domain, **also at periodic faces**, so the value then belongs to the middle of what is left (`sampled_at` in the files) |

The cell of a probe at `x` is `floor(x / dx)`, and at `x = Lx` the last one. Rounding can give a position on a cell face to either cell; the files say which. Interpolation gives the same value from both, averages do not.

- **Time.** The values are those of cycle `n` at the time `n dt`, the same as the field output of that cycle: E (after the ∇·E correction, if any), B and the moments are at the same time. The mover reads E at `n + θ` instead.
- **B** is the B of the nodes plus the external field, as in the field output.
- **Moments** are those of each species, never summed over species, in the [written units](units.md#written-quantities): ρ is multiplied by 4π, and P is the second moment, with the bulk flow. It averages exactly; the [thermal pressure](units.md#derived-quantities) does not, so compute it from the averaged ρ, J and P. It then includes the differences of the bulk flow within the box.
- **Planet and outflow layer.** Nodes there have the moments that the solver sets: see [Boundary conditions](boundary-conditions.md).

### Communication

With `ProbesAverageCells = 0` the probes make **no MPI call**: the 8 nodes of a cell are on the rank of the cell. The same holds for averages whose boxes all lie on one rank. Otherwise each rank sends the sums of its part of a box to the rank of the probe, 8 bytes per value whatever the size of the box, with buffers and messages set up once at startup. A box can reach any number of ranks.

### Files of the probes

Each probe has its own pair of files, written by the rank of its cell:

- **`probe<id>.bin`**: one record per sample, a 32-byte header (`magic`, `cycle`, `time`, `probe`, `values`, `record_bytes`), then `values` float64. The values are `Ex Ey Ez Bx By Bz`, then for each species `s` `rho_s Jx_s Jy_s Jz_s PXX_s PXY_s PXZ_s PYY_s PYZ_s PZZ_s`. `<id>` is the place of the probe in `ProbesPositions`, from 0, and is in every record (`probe`).
- **`probe<id>.json`** describes it: the names of the values (`columns`), `qom` and `dt`, and the `probe`: its `id`, its `position`, the point its values are at (`sampled_at`), its `cell` and place in it (`xi`), and its box (`box_first_cell`, `box_cells`, `cells`, the sides that were `cut`). It also names the rank that writes the file and all the `subdomains` of the box.
- **`probes.json`**, by rank 0: each probe with its file.

A sample of a probe takes `32 + 8 (6 + 10 ns)` bytes: 400 bytes with 4 species, so 100 probes sampled 100 000 times take 4 GB. The folder holds two files per probe.

A thread of its own appends the samples, with [`AsyncOutput`](#deferred-writing) `= 1`; with `0` the main thread writes them. A write opens the file of each probe of the rank once, for all the samples it holds. It happens when a 4 MB buffer is full, at the first sample taken 30 s or more after the first one in the buffer (unless the other buffer is still being written), before every checkpoint and at the end of the run. A run that is killed therefore loses only samples that a restart from its last checkpoint takes again (a crash of the node can lose more: nothing forces the files to the disk). The main thread waits only for a disk that falls a full buffer behind. A failed write (a full disk) is taken back, and the run stops.

### Probes on a restart

- **The same probes, half-widths and species:** the samples from the restart cycle on are cut, then the files continue, with each cycle once. This holds on another decomposition too: a file belongs to its probe, whatever rank writes it.
- **Anything else:** rank 0 warns and keeps the files of every probe as `*_before_cycle<N>.*`, and new ones start.
- **Probes switched off:** rank 0 cuts the samples of every probe from the restart cycle on.

At the restart cycle the values are those of the run without a restart. Afterwards they can differ, since a checkpoint holds only the B of the nodes, see [Restart](restart.md#checkpoint-content).

### Reading the probes

`postprocessing_tools/python/read_analysis_records.py` reads a run (its folder) or one probe (its `.bin` file):

```python
from read_analysis_records import read_probes
probes = read_probes("data/probes")
probes["By"]                 # (samples, probes), with probes.time
probes.sampled_at            # (probes, 3); probes.subdomain: their ranks
probes.thermal_pressure(1)   # species 1: (samples, probes, 3, 3)
```

```shell
python read_analysis_records.py data/probes                             # the probes
python read_analysis_records.py data/probes --probe 3 --text probe3.txt # cycle, time, values
```

## Test particles

`TestPartOutputCycle` writes their positions, velocities and IDs with the serial-HDF5 writer into `proc<rank>.hdf`, whatever the write methods. A build without HDF5 warns and does not write them. See the [limitation](particles.md#test-particles).
