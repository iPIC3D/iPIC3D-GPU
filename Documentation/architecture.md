# Code architecture

[Documentation index](../README.md#documentation)

iPIC3D-GPU is an implicit particle-in-cell code. The field solver, particle mover, moment deposit, sorting and analyses run on the GPU; the host handles setup, the MPI particle exchange, the exosphere source and file output.

## Source tree

| Path | Content |
|---|---|
| `src/ipic3d/iPIC3D.cpp` | `main` and the time loop |
| `src/ipic3d/main/` | `c_Solver` (`iPIC3Dlib.cu`), input parsing (`Collective.cpp`), build record |
| `src/ipic3d/fields/` | `EMfields3D` (case initialisers, GPU solver in `EMfields3DGPU.cpp`), `FieldBoundary` |
| `src/ipic3d/cudaKernel/` | GPU kernels: mover, moments, sort, injection, planet, particle control, Krylov BLAS, stencils, halo exchange, cleaning |
| `src/ipic3d/particles/` | `ParticleSoAHost` (host particle arrays, loaders), `ParticleCommInjection` (MPI exchange, injection), `ExosphereIonization` |
| `src/ipic3d/dataAnalysis/` | Velocity histograms, GMM pipeline, macrocell spectra |
| `src/ipic3d/inputoutput/` | `IOManager`, writers, `AsyncOutput` (deferred output), restart reader and slots, [`Probes`](#probes) |
| `src/ipic3d/communication/`, `grids/` | Cartesian MPI topology and grid |
| `src/ipic3d/solvers/`, `mathlib/`, `bc/` | Host solvers, math library and field boundary routines, mostly unused by the GPU time loop |
| `src/ipic3d/utility/`, `performances/`, `ConfigFile/`, `PSKOutput3D/` | MPI wrapper and helpers, timing and [profiler](profiling.md), input parser, HDF5 adaptor |
| `src/include/` | Headers; `CUDA/` for device code, `dataAnalysis/` for the analyses, `hip/` for the CUDA-to-HIP mapping |
| `src/unitTest/` | [Unit tests](testing.md) |
| `share/`, `scripts/`, `postprocessing_tools/` | Decks, benchmarks and [tools](tools.md) |

## Grid and data placement

Each rank holds a box of the grid with one ghost layer per side. `RankSplit` defines its cells along each axis ([ranks](running.md#ranks-threads-and-gpus)): the grid, the checks of the input and the probes all take them from it.

| Quantity | Location |
|---|---|
| E, species moments (ρ, J, pressure) | Nodes |
| B | Cell centres (advanced by Faraday's law) and nodes (interpolated, read by the mover) |
| ρ_c, ∇·E potential | Cell centres |
| ∇·B potential | Nodes |
| Particles | Structure of arrays on the GPU, with a host mirror for I/O |

## Time loop

Before the loop, `Init` reads the input, builds the topology, selects the GPU, initialises fields and particles, and `CalculateMoments` deposits the first moments. Each cycle then runs:

| Step | Call | Work |
|---|---|---|
| 1 | `writeParticleNum` | Particle counts per species |
| 2 | `DA.prepareAnalysis` | Sort for the macrocell analyses |
| 3 | `ScheduleHeatFlux` | Heat-flux kernels, if an output needs them |
| 4 | `DA.startAnalysis` | Analysis thread, on a low-priority GPU stream |
| 5 | `CalculateField` | ∇·E correction, Maxwell source, Krylov solve for E(n+θ), smoothing, boundary layers |
| 6 | `SampleProbes` | Launch the sums of the [probes](#probes) |
| 7 | `DA.waitForAnalysis` | The mover changes the particles the analysis reads |
| 8 | `ParticlesMoverMomentAsync` | Merge if due; per species, split if due, launch the mover and, except on sorting cycles, the moments |
| 9 | `WriteOutput` | Field copies, then host output, while the GPU mover runs |
| 10 | `SyncProbes` | Wait for the sums of the probes; their values go to the writer, or the messages start |
| 11 | `MoverAwaitAndPclExchange` | Planet, injection, MPI exchange, exosphere, sort, remaining moments |
| 12 | `CalculateB` | Faraday's law, open-face layers, ∇·B cleaning, interpolation to nodes, E(n) → E(n+1) |
| 13 | `MomentsAwait` | Merge scheduling, ghost moment exchange, planet charge, outflow layer, species sums, hat moments |
| 14 | `CollectProbes` | Sums of the probes from the other ranks: of the moving probes, and of stationary ones whose boxes lie on several ranks |
| 15 | `outputCopyAsync` | Particle copies and particle sums for the next cycle's output |

The probe steps run only on their cycles. E(n) stays in its array through steps 5 to 11, so the output of cycle n holds E, B and particles at the same time level. The equations are in [Field solver](field-solver.md).

## GPU execution

- Each species has its own streams, so species advance concurrently. A thread pool launches them.
- Stream priorities: halo exchange ≥ field solver > particle streams ≥ diagnostics (analysis and heat flux). The levels depend on the device's priority range. The halo stream exists only with `HaloOverlap = 1`.
- Separate streams hold planet processing, output copies and the probes (at the priority of the field solver). Events order them against the solver and the mover.
- Halo exchanges pack up to 26 neighbours into one MPI round. `HaloOverlap` [overlaps them](field-solver.md#overlapped-halo-exchange) with computation.
- Kernels take the grid (`grid3DCUDA`) and, per species, the mover and injection parameters (`moverParameter`, `injectionParameter`) by value, built once at initialization: a warp reads a kernel parameter once for all its threads (`KERNEL_CONSTANT` in `src/include/CUDA/cudaTypeDef.cuh`). Kernel parameters are read-only, so the counters the movers update atomically (`MoverCounters`) live in device memory.

## Probes

[`Probes`](output.md#probes) is a set of probes, and does not depend on the case, the solver or the species: it knows a value as a column (name and scale) and as node arrays on the GPU. `c_Solver` holds one for the stationary probes and one for the moving ones, the same class with the same plan, kernels, messages and writer. It gives both the columns once, and the arrays before each sample, since the solver can swap them. Its two tables in `iPIC3Dlib.cu` (`PROBED_FIELDS`, `PROBED_MOMENTS`) list E, B and the moments; a new value is one line there.

A sample is three calls of the time loop, which go through the two sets:

| Call | On the GPU and the host | With messages |
|---|---|---|
| `SampleProbes` | Moves the moving probes; sets the arrays, queues the sums of this rank and their copy to the host | Posts the receives |
| `SyncProbes` | Waits for the copy; adds the sums and hands the values to the writer | Starts the sends instead |
| `CollectProbes` | Nothing | Waits for the sums of the other ranks, adds them and hands the values to the writer |

| Class or file | Role |
|---|---|
| `Probes` | The three steps above, on each rank |
| `ProbesInput` | The options of a set |
| `ProbeTrajectory` | Where a moving probe is at a time, and its velocity: on the line between two points of its file, or on an orbit (`ProbeOrbit`: the exact two-body solution, Kepler's equation by Newton steps). The sampling does not know which of the two a probe follows |
| `ProbePlan` | Cells, weights, boxes and ranks of the probes where they are at a time, with integers from the input alone (`RankSplit`): every rank computes the same plan without communication |
| `probeKernel` | GPU sums: one thread per value for CIC, one block per value and part of a box for averages |
| `ProbeExchange` | Persistent messages of the sums of a plan, on a communicator of its own. Exists for moving probes, and for stationary ones if the box of some probe lies on several ranks, never without averaging |
| `ProbeWriter` | Two buffers and a writer thread, which appends the samples of each probe of the rank to the file of that probe. The thread is that of an `AsyncOutput` of its own: that of the outputs completes its jobs in order, so the samples would wait behind a checkpoint |

The two sets differ in two rules only:

| | Stationary probes | Moving probes |
|---|---|---|
| Plan | Once, at startup | At each sample, from where the trajectories have the probes at its time |
| Owner of a probe, which adds its sums and writes its file | The rank of its cell | Rank 0 (`kMovingProbeOwner`), wherever the probe is |

- **E.** With θ = 1 the solver swaps the arrays of E, at each step, with those of the E the mover reads (smoothed if smoothing is on): E(n) is in the same arrays every second cycle only, so `SampleProbes` sets them at each sample. They always read E(n), never the E of the mover.
- **When.** `SampleProbes` runs after `CalculateField`, whose ∇·E correction changes E(n). `SyncProbes` waits on the host before the particle exchange, whose species streams overwrite the moments.
- **No ghost nodes.** A rank sums only its own cells, and each cell counts as the mean of its corners, so the sums of the ranks add up and no node is counted twice.
- **No added synchronisation in a sample.** The receives are posted in `SampleProbes` and the sends start in `SyncProbes`. Every rank has started its sends when the particle exchange, which reduces over all ranks, ends: `CollectProbes` waits only for messages in flight. The exception is the sample at which a moving probe comes to other ranks, below.
- **Startup check.** With the messages of the samples, the ranks first send the probe of each sum, since the messages do not name it: the run stops if an owner would take it for another one, also when both have the same box. Then they send the number of cells of their parts and the sums of the cell indices: the run stops if those of a box do not add up to it. Either error names the probe.
- **A moving probe on another rank.** Nothing is handed over: the position is a function of the time that every rank evaluates alike (the points of a file with the same sums and products of doubles, or an orbit with the sine and cosine of the C library, the same on nodes of the same processors), so each rank knows at every sample whether it has cells of the box. The pieces go to the GPU at each sample. While every box stays on the same ranks the plan and the messages stay as they are. When one comes to other ranks, every rank sets up the messages of the new plan and the check of the start runs again, inside `SampleProbes`: a few small messages to the owner and one reduction over all ranks, which every rank waits for.

## Memory

- The host side of every GPU transfer is page-locked for the whole run: host field, moment and particle arrays count in the rank's physical memory.
- Device particle arrays start at `PARTICLE_ARRAY_HEADROOM` (default 1.3) times the particle count. When the count times `PARTICLE_ARRAY_RESIZE_THRESHOLD` (1.2) reaches the capacity, at the particle exchange, they grow to `PARTICLE_ARRAY_RESIZE_FACTOR` (1.3) times the count; the exchange buffers grow by that factor too. The factor must exceed the threshold, or the arrays would grow at every exchange; the headroom may be below it, and the arrays then grow at the first exchange. These are [CMake options](building.md#cmake-options).
- The spare room holds the open-outflow copies the mover appends: the headroom minus 1 times the count before the first exchange, more than the threshold minus 1 times it after each one, so both must exceed 1. A mover that finds it full stops the run, naming the two options. A [split](particles.md#particle-count-control-splitting-and-merging) stops at the capacity divided by `PARTICLE_ARRAY_RESIZE_THRESHOLD`.
- The run prints its estimated device and host memory at startup.
