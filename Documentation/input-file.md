# Input file

[Documentation index](../README.md#documentation)

This page gives the syntax, the keys common to every run, and an index of all other keys. Example input files, called *decks* in these pages, are in [`share/inputfiles`](../share/inputfiles); each lists its keys with their defaults.

## Syntax

```text
# a comment
key = value            # a comment after a value
npcelx = 4 4 4 4       # a list: values separated by spaces
```

- Keys and string values are case-sensitive.
- A repeated key keeps its last value. A value may continue on the following lines, until a blank line or a line with a key.
- A line containing `EndConfigFile` ends the file.
- A missing **required** key stops the run. An **unknown or misspelt key is ignored without a message**.
- Each numeric scalar takes one complete token. In a numeric list, separate tokens with whitespace. Integers must fit in the requested type. Real values must be finite and in range. Decimal exponents such as `1.5e-3` are valid. A nonzero value too small to represent, such as `1e-9999`, is an error. So are `ncycles = 7.5`, `dt = 1s` and `SmoothNiter = 6garbage`. A malformed scalar cannot select the default.
- For optional lists that take one value for all items or one per item, omit the key to keep the defaults. An empty assignment such as `ParticlesOutputSpecies =` is an error. The `TrackParticleID` mask has its own [species rules](#species).

Run `iPIC3D --check <deck>` to check the input and inspect the effective settings before allocating GPU memory.

| Type | Accepted values |
|---|---|
| Flag | `PERIODICX`/`Y`/`Z`, `PERIODICX_P`/`Y_P`/`Z_P`, `ParticleSplitting`, `ParticleMerging`, `CallFinalize` and each value of `TrackParticleID` accept `false`, `f`, `no`, `n`, `0`, `none` for off and `true`, `t`, `yes`, `y`, `1` for on, in any case. Other spellings **warn and stay on** for compatibility |
| Switch | Exactly `0` or `1` for `HaloOverlap`, `SolverStopOnNonConvergence`, `PoissonCorrectionExcludeOpenLayers`, `AsyncOutput` and the data-analysis switches. Even `01` and `true` are errors |
| Boundary integer | The [boundary keys](boundary-conditions.md#boundary-keys) `bcEMface*`, `bcPface*`, `bcPHIface*`, `yes_sal`, `n_layers_sal`, `sal_tangential_B`, `ApplyInflowBcsEImage`, `ForceWallB`: exactly one integer, otherwise an input error. The on/off ones among them are on when nonzero |
| Integer on/off | For keys such as `currentFromAmpere` and `spatiallyVaryingThermal`, a nonzero integer means on. Text such as `yes` or `true` is an error |
| `yes`/`no` | `PoissonCorrection` and `divBCorrection` accept lowercase `yes` and `no`. Other spellings, including `YES`, `true` and `1`, **warn and stay off** for compatibility |
| Species list | One value per species, see [below](#species). The output and data-analysis lists also take one value for all species |

## Run and time

| Key | Default | Description |
|---|---|---|
| `Case` | required | Initial condition, see [Simulation cases](cases.md) |
| `SimulationName` | required | Prefix of the VTK and parallel-HDF5 file names |
| `FieldWriteMethod` | required | Field output backend, see [Output](output.md#backends) |
| `dt` | required | Positive time step, in ω_pi⁻¹ |
| `ncycles` | required | Nonnegative integer number of cycles for this run, also after a restart. Zero requests no time steps |
| `th` | `1.0` | Time-centring θ of the implicit scheme, at least `0.5` |
| `c` | `1.0` | Speed of light in code units, positive, see [Units](units.md#speed-of-light-input-c) |

## Domain and decomposition

| Key | Default | Description |
|---|---|---|
| `Lx`, `Ly`, `Lz` | `10.0` | Box size |
| `nxc`, `nyc`, `nzc` | `64` | Global cells |
| `XLEN`, `YLEN`, `ZLEN` | `1` | MPI ranks along each axis; the split of the cells is in [Running](running.md#ranks-threads-and-gpus) |
| `PERIODICX`, `PERIODICY`, `PERIODICZ` | `true` | Periodicity of the fields |
| `PERIODICX_P`, `PERIODICY_P`, `PERIODICZ_P` | the field value | Periodicity of the particles |

A 2D run uses one periodic cell along the flat axis, such as `nyc = 1`, `PERIODICY = 1`.

## Species

`ns` (required) is the number of species and `nsTestPart` (default `0`) the number of [test-particle](particles.md#test-particles) species, indexed after them. These lists are required and take exactly one value per species, in order (`pitch_angle` and `energy` only with `nsTestPart > 0`, the exosphere lists only with `ns_planetary > 0`):

| Keys | Number of values | Meaning |
|---|---|---|
| `rhoINIT` | `ns` | Initial density magnitude, 4π n, see [Units](units.md#input-parameters) |
| `rhoINJECT` | `ns` | Injected density magnitude on [open inflow faces](boundary-conditions.md#open-inflow-faces) |
| `uth`, `vth`, `wth` | `ns` | Thermal speeds, one component |
| `u0`, `v0`, `w0` | `ns` | Drift speeds. Some cases use them as [current weights](cases.md#case-specific-keys) |
| `npcelx`, `npcely`, `npcelz` | `ns + nsTestPart` | Particles per cell along each axis |
| `qom` | `ns + nsTestPart` | Charge-to-mass ratio |
| `pitch_angle`, `energy` | `nsTestPart` | Test-particle loading |
| `NeutralSurfaceDensity`, `ExosphericScaleHeight`, `PhotoionizationFrequency`, `MacroParticleWeightRatio` | `ns_planetary` | [Exosphere](particles.md#exosphere-ionisation) parameters |

`ParticleInitialization` selects the [fresh particle loader](particles.md#loading). It accepts `device` (default, Philox) or `host` (legacy MT19937-64). It applies to newly generated physical and test species. It leaves runtime sources and physical checkpoint data unchanged.

`TrackParticleID` turns on [particle IDs](particles.md#particle-ids), off by default. It takes one flag for all species, or flags in species order (`ns + nsTestPart`): missing species stay off and extra values are ignored.

The run stops at startup, naming the key, for:

- a list with another number of values, a value that is not a number of the list's type (a whole number for `npcel*`), or values written without a space (`1.0.5`, `3+4`);
- `ns` below 1 or `nsTestPart` below 0;
- `ns_solar_wind` outside 0 to `ns`, or a negative `ns_planetary`;
- with `AddExosphereInjection = 1`: `ns_planetary` other than `ns - ns_solar_wind`, or, with planetary species, `npcelx * npcely * npcelz = 0` for species 0, by which the exosphere sizes its particles;
- a negative `npcel*`, `rhoINIT` or `rhoINJECT`;
- a species with `rhoINIT` or `rhoINJECT` above 0 but `npcelx * npcely * npcelz = 0`. A species with neither density may load none, as planetary species do.

Every physical species requires a finite, nonzero `qom` with a finite reciprocal. This includes initially empty species and restarts. The solver uses the sign for charge and the reciprocal for mass diagnostics. To start a species empty, set its density and particles per cell to zero and keep its physical `qom`. Test species with a positive particle count follow the same `qom` rule and require nonnegative `energy`. The parser also rejects counts exceeding the local index or allocation limits.

## Fields and boundaries

| Key | Default | Description |
|---|---|---|
| `B0x`, `B0y`, `B0z` | `0.0` | Background magnetic field |
| `bcEMfaceXleft`, `bcEMfaceXright`, `bcEMfaceYleft`, `bcEMfaceYright`, `bcEMfaceZleft`, `bcEMfaceZright` | required | [Field boundary code](boundary-conditions.md#boundary-codes) of each face |
| `bcPfaceXleft`, `bcPfaceXright`, `bcPfaceYleft`, `bcPfaceYright`, `bcPfaceZleft`, `bcPfaceZright` | `1` | [Particle boundary code](boundary-conditions.md#boundary-codes) of each face |

## Index of the other keys

| Topic | Keys |
|---|---|
| [Field solver](field-solver.md#parameters) | `SolverType`, `GMRESRestartLength`, `GMRESMaxRestarts`, `GMREStol`, `DivCleaningRestartLength`, `DivCleaningMaxRestarts`, `DivCleaningTol`, `ChebyshevMaxIter`, `ChebyshevEigMin`, `ChebyshevEigMax`, `BlockJacobiSweeps`, `BlockJacobiOmega`, `PoissonCorrection`, `PoissonCorrectionCycle`, `PoissonCorrectionPlanetCells`, `PoissonCorrectionExcludeOpenLayers`, `divBCorrection`, `divBCorrectionCycle`, `PoissonChebMaxIter`, `PoissonChebEigRatio`, `PoissonChebRescaleEigMin`, `PoissonChebRescaleEigMax`, `Smooth`, `SmoothNiter`, `HaloOverlap`, `SolverSourceGrowthLimit`, `SolverStopOnNonConvergence` |
| [Boundary conditions](boundary-conditions.md#boundary-keys) | `yes_sal`, `n_layers_sal`, `sal_tangential_B`, `ApplyInflowBcsEImage`, `OutflowLayerFields`, `ForceWallB`, `OpenFaceSheath`, `OpenFaceZeroCurrent`, `OpenFaceZeroCurrentCycles`, `OpenFaceNeutralBand`, `OpenFaceNeutralBandCycles`, `OpenFaceReportCycle` |
| [Planet](boundary-conditions.md#planet-surface-dipole-dipole2d) | `Planet_radius`, `x_center_planet`, `y_center_planet`, `z_center_planet`, `planetReflectionType`, `PlanetReflectMinRadius`, `PlanetDiagnosticsCycle` |
| [Dipole](cases.md#case-specific-keys) | `x_center_dipole`, `y_center_dipole`, `z_center_dipole`, `B1z` |
| [Simulation cases](cases.md#case-specific-keys) | `delta`, `pertGEM`, `pertHump`, `deltaxHump`, `deltayHump`, `kxHump`, `kyHump`, `currentFromAmpere`, `spatiallyVaryingThermal` |
| [Particles](particles.md) | `NiterMover`, `SortingCycle`, `ParticleSplitting`, `ParticleMerging`, `ParticleSplittingThreshold`, `ParticleMergingThreshold`, `ns_solar_wind`, `ns_planetary`, `AddExosphereInjection`, `RmaxExosphereInjection`, `MaxExosphereParticlesPerSpecies` |
| [Output](output.md#output-keys) | `SaveDirName`, `FieldOutputCycle`, `FieldOutputTag`, `MomentsOutputTag`, `ParticlesOutputCycle`, `ParticlesOutputTag`, `ParticlesOutputSpecies`, `ParticlesOutputTrackedFraction`, `ParticlesOutputMaxPerCell`, `ParticlesWriteMethod`, `AsyncOutput`, `DiagnosticsOutputCycle`, `TestPartOutputCycle`, `ParaviewScriptPath` |
| [Probes](output.md#probes) | `StationaryProbeOutputCycle`, `StationaryProbeAverageCells`, `StationaryProbeNumber`, `StationaryProbePositions`, `MovingProbeOutputCycle`, `MovingProbeAverageCells`, `MovingProbeNumber`, `MovingProbeTrajectories`, `MovingProbeOrbitMu`, `MovingProbeOrbitCenter`, `MovingProbeOrbitPeriapsis`, `MovingProbeOrbitApoapsis`, `MovingProbeOrbitInclination`, `MovingProbeOrbitNode`, `MovingProbeOrbitPeriapsisArgument`, `MovingProbeOrbitPeriapsisTime`, `MovingProbeOrbitSpeedup` |
| [Restart](restart.md#input-keys) | `RestartDirName`, `RestartOutputCycle`, `RestartWriteMethod`, `CallFinalize` |
| [Data analysis](data-analysis.md#keys) | `DataAnalysisCycle`, `DataAnalysisOutputDir`, `VelocityHistogram`, `VelocityHistGMMSpecies`, `VelocityHistogramMacrocells`, `VelocityHistogramMacrocellNx/Ny/Nz`, `VelocityHistogramFixedRange`, `VelocityHistogramMin`, `VelocityHistogramMax`, `VelocityGMM`, `GMMComponents`, `GMMMaxIterations`, `GMMConvergenceThreshold`, `GMMWarmStart`, `GMMNormalize`, `GMMCheckCovariance`, `GMMCovarianceTolerance`, `GMMMinVariance`, `GMMPruneComponents`, `GMMPruneThreshold`, `VelocitySpectra`, `VelocitySpectraSpecies`, `VelocitySpectraMacrocellNx/Ny/Nz`, `MacrocellNx/Ny/Nz` |

## Keys without effect

The code reads these keys, but they have no effect beyond the note:

| Key | Status |
|---|---|
| `CGtol` | Tolerance of the unused host CG solver |
| `NpMaxNpRatio` | Unused. A build without `NDEBUG` (`Debug`, or a type such as `Default`) aborts below 1 |
| `PushWithBatTime`, `PushWithEatTime`, `ImplSusceptTime` | Unused |
| `ImplSusceptMode` | Only `initial` is accepted |
| `Vinj` | Unused |
| `TestParticlesOutputCycle` | Unused. The test-particle output interval is `TestPartOutputCycle` |
| `bcPHIfaceXleft`, `bcPHIfaceXright`, `bcPHIfaceYleft`, `bcPHIfaceYright`, `bcPHIfaceZleft`, `bcPHIfaceZright` | Only copied into the settings of the HDF5 output |
| `B1x`, `B1y` | Only printed. The dipole uses `B1z` |
| `L_square` | Deprecated name of `Planet_radius`: warns, and is ignored if `Planet_radius` is set |
| `WriteMethod` | Removed: **an input error**. Use the three write methods |
