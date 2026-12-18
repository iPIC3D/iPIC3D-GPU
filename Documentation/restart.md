# Restart

[Documentation index](../README.md#documentation)

A checkpoint stores the fields, moments and particles.

## Launching a restart

Add `restart` to the [command line](running.md#command-line):

```shell
mpirun -np 8 ./iPIC3D input.inp restart            # the latest checkpoint
mpirun -np 8 ./iPIC3D input.inp restart=latest     # the same
mpirun -np 8 ./iPIC3D input.inp restart=A          # slot A; also: restart A
mpirun -np 8 ./iPIC3D input.inp restart=B          # slot B; also: restart B
```

## Input keys

| Key | Default | Description |
|---|---|---|
| `RestartDirName` | `data` | Root holding the [checkpoint slots](#checkpoint-slots). A fresh run empties it, see [Running](running.md#output-folder) |
| `RestartOutputCycle` | `5000` | Checkpoint interval. `<= 0` disables checkpoints |
| `RestartWriteMethod` | `adios2` if built, else `shdf5` | [Backend](output.md#backends) of the checkpoints this run writes |
| `CallFinalize` | `1` | Also write a checkpoint at the end. Requires `RestartOutputCycle > 0` |

All simulation parameters are read from the input file, as on a fresh start. `ncycles` counts the cycles of the restarted run, see [Cycle numbering](#cycle-numbering).

## Requirements

- A build with the backend of the checkpoint read: ADIOS2 or HDF5. With neither, a restart stops at startup. The HDF5 path is less tested than ADIOS2.
- The same global cell counts, domain lengths and cell spacing, no more species than the checkpoint, and compatible boundary and input parameters. `--check` validates the mesh against the selected manifest. Older manifests can omit lengths and spacings.
- The same MPI topology, or a [refinement by powers of two](#restart-remapping).
- A checkpoint from another build, or without a build signature, gives a warning, not an error.

## Checkpoint slots

New checkpoints alternate between two reusable slots:

```text
RestartDirName/
  latest_restart.json
  settings.hdf  (serial HDF5 only)
  restart_A/    manifest.json  restart_<rank>.bp  or  restart<rank>.hdf
  restart_B/
```

Each checkpoint goes to the slot not holding the run's previous one: a fresh run starts with `restart_A`, and the first checkpoint after a restart goes to the slot that was not read. Rank 0 removes the slot's `manifest.json` before any rank file is replaced, and writes it, then replaces `latest_restart.json`, only once every rank has closed its file. A write cut off leaves its slot without a manifest and the other slot intact. Each checkpoint gets a `generation` one above the highest in the restart root.

With `AsyncOutput = 1`, writer threads write the rank files while the run goes on, and the manifest is written at a later cycle. Until then, a restart reads the previous checkpoint in the other slot. One checkpoint is written at a time, and the final one is complete when the run ends.

## Slot selection

Rank 0 selects the slot and broadcasts the exact manifest it checked. Every rank uses that copy to plan its reads.

- With `restart=A` or `restart=B`, it tries that slot, then the other.
- With `restart` or `restart=latest`, it tries the slot named by `latest_restart.json`, then the other. Without a usable file, it tries the slot whose manifest has the higher generation first.

Rank 0 checks each candidate before opening the checkpoint.

- The manifest must name its own slot. Duplicate values for a recognised key at the same level invalidate it.
- The backend must be available in this build. Legacy manifests that omit the backend use the build default.
- The cycle must fit the solver’s integer range. The two rank counts must agree. The mesh needs at least one species and one cell per rank on each axis. The reader supports active nodes and particles sorted by active cell.
- Each rank needs a nonempty HDF5 file or a BP5 directory with nonempty `md.idx`, `md.0` and `data.0` files for the single-rank writer.

These checks let the solver try the other slot before it opens an incomplete stream. They do not verify the contents of every dataset.

A restart reads a checkpoint with the backend the manifest records, whatever `RestartWriteMethod` says.

Startup prints the slot read and the one requested, every slot passed over with the reason, and, when the other slot holds a newer checkpoint, that the run's first checkpoint will overwrite it. These notes are also at the top of `SimulationData.txt`. If no slot is usable, the run stops and lists why.

**Restarting from the older slot starts a new branch:** its first checkpoint replaces the newer slot. When the label is a multiple of `RestartOutputCycle`, that checkpoint is written at the restart's first cycle. Copy the newer slot first if you need it.

## Cycle numbering

The loop counter is absolute. On a restart:

```text
first_cycle = checkpoint label
LastCycle   = first_cycle + ncycles
loop:         first_cycle ... LastCycle - 1
```

- A periodic checkpoint triggered at loop cycle `N` is written before cycle `N` completes and is labelled `N`. A restart executes the `N → N+1` update again.
- The final checkpoint, written after the last loop cycle `L`, is labelled `L + 1`.

For example, with `RestartOutputCycle = 100`, a restart from the checkpoint labelled `100` with `ncycles = 500` executes cycles 100 to 599.

## Checkpoint content

For a periodic checkpoint at cycle `N`, the payload is the state needed to execute cycle `N` again:

| Data | State |
|---|---|
| Particles | The particles at the start of cycle `N` |
| B | `B^N`, saved before `CalculateB(N)` |
| E | `E^N`. Checkpoints written by builds up to `a115269` hold `E^{N+1}` instead |
| ρ, J, pressure | The moment arrays at the cycle-`N` boundary, before the cycle-`N` mover and exchange complete |
| Planet carried charge | `planet_carried_charge` stores the signed [surface balance](boundary-conditions.md#planet-surface-dipole-dipole2d) for each rank at the start of cycle `N` (zero without a planet). On a [remapped restart](#restart-remapping), each old rank contributes to each new rank in proportion to the fraction of its active cells transferred. Each new rank uses compensated summation to retain small contributions when larger signed charges cancel. An old rank file missing this value contributes zero and rank 0 issues one warning. A present value must be one finite double. Checkpoints close any pending planet diagnostic interval. On restart, the text table keeps completed rows through cycle `N` and drops later rows from the abandoned run. |
| Zero-current particle outflows | Each rank with [selected outflow bands](boundary-conditions.md#zero-current-particle-outflows) writes `outflow_current`: its face mask, the integral, then per species the net charge and the mean source charge copied per cycle. A restart restores it on a rank whose box and face mask are those of the source rank; the copy factor follows from it. A rank whose box a [remap](#restart-remapping) changed, or whose selected bands or number of species differ, starts its control from zero, and the log gives the number of such ranks. A nonfinite value or a negative mean copy charge stops the restart. |
| Neutral outflow bands | Each rank with [flagged outflow bands](boundary-conditions.md#neutral-outflow-bands) writes `neutral_band_layout` (cycles in the means, face mask, patch geometry, global band and inflow masks, format 1) and `neutral_band_state`, whose two planes hold the integral and the mean source charge copied per cycle, in that order. A [remapped restart](#restart-remapping) apportions both by the fraction of each source piece it takes. The copy factors follow from them and from the charge of the restored particles before the first mover launch. The control starts from zero if either global mask changes, or if coverage or averaging ages fail the sheath checks below. The log reports how many ranks reset. An incomplete pair, a nonfinite value or a negative mean stops the restart. |
| Sheath of the open-inflow faces | Each rank owning an [`OpenFaceSheath` face](boundary-conditions.md#sheath-of-the-open-inflow-faces) writes the averaging-cycle count, face mask and patch geometry to `sheath_layout`. Format 2 appends its version after the six axis groups. The three planes of `sheath_state` hold the net charge ledger, mean exchanged charge and controller level, in that order. A [remapped restart](#restart-remapping) averages the level over the destination patch's face cells and apportions ledger and mean by the fraction of each source piece it takes. Before the first mover launch, the GPU rebuilds each potential as the run's potential scale times the hyperbolic sine of the restored level. The reader also accepts older four-plane files and skips their leading potential plane. Older executables require four-plane checkpoints. A rank restarts its sheath from zero if it lacks patch coverage or combines different averaging ages while any contributing source is still settling. Fully settled sources can have different ages. The log gives the number of reset ranks. Both sheath datasets may be absent from an older checkpoint. An incomplete pair, a nonfinite controller value or a negative mean stops the restart. |

A final checkpoint holds the same quantities at the boundary of cycle `L + 1`, the state the loop ends with, written with the other outputs of that cycle.

Files store only active data: E, B and the species density, current and pressure on active nodes (`NXN - 2`, `NYN - 2`, `NZN - 2`), and particles sorted by active cell with per-species offset and count metadata. A restart reads back E, B and the species densities, and rebuilds the ghost nodes.

> **Known limitation.** Checkpoints hold the node B only. A restart rebuilds the cell B by interpolation, which removes its grid-scale part, so the magnetic energy differs at the restart cycle. It was about 2 % on a 2-particles-per-cell GEM deck. E and the particles are exact.

## Restart remapping

A checkpoint can be loaded onto a different MPI topology when:

- the global cell counts (`nxc`, `nyc`, `nzc`) are unchanged;
- the destination refines the source by powers of two in each direction (no coarsening or arbitrary factors).

Each destination rank reads the fields and the particles of the source boxes it overlaps. For the output files of the old decomposition, see [Output](output.md#restarts-and-existing-files) and [Data analysis](data-analysis.md#restarts).

Before reading particle data, the solver checks that each offset follows the preceding cell, all counts are nonnegative and their sum matches the X column length. Every particle column read must have the full expected length, even when the new rank needs only part of it. Corrupt metadata or a mismatched column stops the run. Slot fallback applies only during selection.

When the solver opens a source file it verifies the saved cycle, Cartesian rank and coordinates before restoring any arrays. The rank must match the source decomposition recorded in the manifest, including when the new decomposition differs. Both backends reject incompatible numeric types.

The reader keeps one source file open until it switches ranks or finishes initialisation. It opens each particle column once for all spans from a source rank and fills the final host arrays in chunks of up to 2²⁰ particles. Legacy IDs stored as doubles require up to 8 MiB of temporary storage. The reader accepts only nonnegative integers within the ID range. When a tracked species lacks an ID column, the solver generates IDs for those particles.

## Restart initialisation

On a restart the case initialiser still sets the external dipole field of `Dipole` and `Dipole2D`. E, B, the species densities and the particles (with their IDs) come from the checkpoint. The planet cases restore the signed surface balance and reset each species’ density on planet nodes to its initial value. `TaylorGreen` resets the charge on its open faces.
