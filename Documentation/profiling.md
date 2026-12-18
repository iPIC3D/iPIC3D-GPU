# Profiling and timing

[Documentation index](../README.md#documentation)

## Timing in the run log

Every run times itself: host wall time on a monotonic clock, always on.

Each cycle, rank 0 prints

```text
Execution time cycle: 12.3148 ms  [ParticleCountLog=0.00514 AnalysisPrepare=0.000421 HeatFlux=0.00019 AnalysisStart=0.000201 FieldSolveE=5.65661 ProbeSample=0 AnalysisWait=0.000541 MoverLaunch=0.334382 Output=0.098907 ProbeSync=0 ParticleExchange=0.640091 FieldSolveB=0.776127 MomentsAwait=4.78559 ProbeCollect=0 OutputCopy=0.016611]
```

The bracket splits the cycle into its stages, the steps of the [time loop](architecture.md#time-loop), in milliseconds of the main thread. Each stage is a [profiler region](#regions) that the cycle timer opens at the start of the step and closes at the start of the next, so the stages add up to the cycle:

| Stage | Step | Work |
|---|---|---|
| `ParticleCountLog` | 1 | Particle counts to `particleNum<rank>.csv` |
| `AnalysisPrepare` | 2 | Sort and field pack for the data analysis |
| `HeatFlux` | 3 | Heat-flux kernels and copies, if an output needs them |
| `AnalysisStart` | 4 | Start of the data-analysis thread |
| `FieldSolveE` | 5 | E solve |
| `ProbeSample` | 6 | Launch of the sums of the [probes](output.md#probes); the check of the messages when a moving probe comes to other ranks |
| `AnalysisWait` | 7 | Wait for the data analysis |
| `MoverLaunch` | 8 | Merging, launch of the movers |
| `Output` | 9 | Output and diagnostics, while the GPU mover runs |
| `ProbeSync` | 10 | Wait for the sums of the probes |
| `ParticleExchange` | 11 | Mover wait, planet, injection, MPI exchange, sort, moments |
| `FieldSolveB` | 12 | B solve |
| `MomentsAwait` | 13 | Moment wait, moment halo, derived moments |
| `ProbeCollect` | 14 | Sums of the probes from the other ranks |
| `OutputCopy` | 15 | Copies for the next cycle's output |

A stage left out of the build (output and data analysis in [benchmark modes](building.md#benchmark-modes) 1 and 2) or of the cycle (the probe stages without a sample, `OutputCopy` of the last cycle) reads 0. The GPU runs asynchronously: a stage holds the GPU time of the work the main thread waits for in it, not that of the work it launches.

At the end, rank 0 prints the summary:

| Line | Interval |
|---|---|
| `Total execution` | Start of the program to the end of `Finalize` |
| `Initialization` | Start of the program to the end of `Init` |
| `Pre-cycle setup` | Data-analysis setup and initial moments |
| `Cycle loop` | All cycles; `avg` and `stddev` of the cycle lines |
| `Steady state` | All cycles but the first; `avg` per cycle, `stddev`, `min`, `max` of the cycle lines, and the mean (maximum) over the ranks of each stage of the cycle line |
| `Finalize` | Outputs of the last cycle with the final checkpoint, release of the data analysis, output close, GPU release |
| `Simulation Time` | End of `Init` to the end of `Finalize` |

The **steady state** leaves out the first cycle, which loads the GPU code, opens the MPI connections and runs the first data analysis. It starts after the first cycle and ends after the last one, each time once every rank has drained its GPU and all ranks have met: its interval holds all of its GPU work and is the same on every rank. A run of one cycle has no steady state. The [profiler](#profiler) records this interval apart.

Durations are the maximum over the ranks; the cycle lines and their statistics are those of rank 0.

## Profiler

The profiler divides the solver into named [regions](#regions), from a whole cycle down to a Krylov iteration, halo exchange or species mover. Combine these options at build time.

| CMake option | Output |
|---|---|
| `PROFILING=ON` | NVTX ranges on CUDA ([Nsight](#nsight-systems-and-nsight-compute-cuda)) or ROCTX ranges on HIP ([rocprofv3](#rocprofv3-hip)) |
| `CRAYPAT=ON` | [CrayPat](#craypat) recording of the steady state |
| `TIME_TASKS=ON` | [Stage statistics](#stage-timers) across ranks, printed by rank 0 |
| `TIME_RANKS=ON` | [Phase totals, per-step and per-call statistics](#per-rank-stage-timers) in one CSV per rank |

All four options default to `OFF`. [Benchmark modes](building.md#benchmark-modes) 1 and 2 enable `TIME_TASKS`. Mode 2 disables `PROFILING` and `CRAYPAT`. The [build signature](running.md#build-and-run-record) records the effective options.

`TIME_RANKS` works alongside `TIME_TASKS`, `PROFILING` and `CRAYPAT`. The CSV keeps all three windows even when an external tool records only the steady state. Compare that capture with the CSV's `steady` rows. For load imbalance measurements, run again without external tools. The timers include time spent tracing, replaying kernels and flushing profiler data.

With all four options off, an optimized build has no profiler calls, counters or API wrappers. The normal [run log](#timing-in-the-run-log) and its timing boundaries remain active.

A region measures the host thread that opens it. The mover of each species runs on its own thread (`iPIC3D mover`), the data analysis on `iPIC3D analysis` and the deferred output on `iPIC3D output`; the tracing tools show these names.

### Nsight Systems and Nsight Compute (CUDA)

```shell
cmake -DPROFILING=ON <other options> ..
mpirun -np 4 nsys profile -t cuda,nvtx -o report.%q{OMPI_COMM_WORLD_RANK} ./iPIC3D input.inp
nsys stats --report nvtx_sum report.0.nsys-rep           # host time of each region
nsys stats --report nvtx_gpu_proj_sum report.0.nsys-rep  # GPU time of the work each region launched
```

With Slurm, name the reports with `%q{SLURM_PROCID}`.

- The ranges belong to the NVTX domain `iPIC3D`. An indexed region carries its index (the cycle, the species, the Krylov iteration) as the NVTX payload.
- For steady-state capture, use `--capture-range=cudaProfilerApi --capture-range-end=stop` together. The default `stop-shutdown` can terminate the solver at `cudaProfilerStop`, before finalization, the `TIME_TASKS` summary and the `TIME_RANKS` CSVs.
- The `CycleLoop` phase includes `cudaProfilerStart`. The `Finalization` phase includes `cudaProfilerStop`, which can take time to flush the trace. The narrower `Finalize` region measures the solver's `Finalize` call alone.
- `ncu --profile-from-start off` profiles only the kernels of the steady state. `ncu --nvtx --nvtx-include "iPIC3D@MaxwellImage/"` profiles only the kernels launched in a region. Add `-c <count>` to limit the number of kernels.

### rocprofv3 (HIP)

```shell
cmake -DHIP_ARCH=gfx90a -DPROFILING=ON <other options> ..
srun ... rocprofv3 --marker-trace --kernel-trace --output-format pftrace -- ./iPIC3D input.inp
```

- The build takes `rocprofiler-sdk-roctx` from the ROCm of the HIP compiler (CMake's `CMAKE_HIP_COMPILER_ROCM_ROOT`). Without it, it falls back to the legacy `roctx64` of roctracer there, read by `rocprof --roctx-trace`, which does not show the thread names.
- It looks in no other ROCm (`ROCM_PATH`, `/opt/rocm`): their include folder holds their own HIP headers, which do not compile with another ROCm's compiler. A ROCTX installed elsewhere for the same ROCm version is given with `-DIPIC3D_ROCTX_SDK_INCLUDE_DIR=<folder> -DIPIC3D_ROCTX_SDK_LIBRARY=<file>` (or the `_LEGACY_` pair).
- ROCTX ranges have no domain, colour or payload. An indexed region leaves its index out, so that it keeps one name the tools sum over its calls.
- The build sets no recording window on HIP. The `SteadyState` range marks the steady state.

### CrayPat

```shell
module load perftools-base
cmake -DCRAYPAT=ON <other options> ..
srun ... pat_run -w -g mpi,hip ./iPIC3D input.inp
pat_report <experiment folder>
```

`main` switches CrayPat's recording off, then on at the start of the steady state and off at its end. The switch is made on the main thread, so it covers every thread, and every table of `pat_report` covers the steady state. A run of one cycle records nothing. Without `pat_run` the executable runs normally. The executable needs the same perftools install at run time.

### Stage timers

With `TIME_TASKS=ON` the run ends with a table of every region that ran:

```text
Stage region               calls/cycle      min ms     mean ms      max ms      std ms   run max s
Stage FieldSolveE                 1.00       9.939       9.942       9.946       6.722       0.124
Stage MaxwellSolve                1.00       4.406       4.407       4.409       1.622       0.057
Stage KrylovIteration             5.00       3.301       3.302       3.304       1.318       0.042
Stage CleaningIteration           5.36       3.056       3.056       3.057       6.903       0.039
```

- The time of a region is its host wall time, the regions it contains included, summed over its calls and over the threads that ran it. The movers of the species run in parallel, so `Mover` can exceed the cycle.
- `calls/cycle`, `min ms`, `mean ms` and `max ms` cover the steady state: calls and milliseconds per cycle, minimum, mean and maximum over the ranks.
- `std ms` is the standard deviation of the milliseconds per cycle over the steady-state cycles, root mean square over the ranks. Skipped cycles contribute zero. The single `SteadyState` interval has no per-cycle samples, so its `std ms` is zero. Use `Cycle` for step variability.
- `run max s` covers the whole run, in seconds, maximum over the ranks.
- A call counts when it ends: one that runs across an edge of the steady state, such as an output job on its writer thread, counts on the side where it ends.

With `TIME_TASKS` alone, each region uses two clock reads, a window lookup and two atomic additions. The main thread reads the steady totals once per cycle. The final report uses seven `MPI_Reduce` calls.

### Per-rank stage timers

Configure with `-DTIME_RANKS=ON`, rebuild and run the usual MPI command. Each rank writes `timing-from-<first-cycle>-rank-<rank>.csv` after solver finalization. Look in `SaveDirName` for normal runs and the launch directory for benchmark modes 1 and 2. Restarting from a different cycle preserves the earlier files. Repeating the same starting cycle overwrites them.

Filter by `window` and `region` to compare ranks. The three windows overlap.

| Window | Scope | Example |
|---|---|---|
| `run` | Whole invocation, totals and per-call statistics | `Program` equals `Startup` + `CycleLoop` + `Finalization` |
| `loop` | All time steps, including the first | `Cycle` gives the mean and standard deviation including warm-up |
| `steady` | Time steps after the first | `FieldSolveE` gives steady-state field solve statistics |

The three **main-thread phases** share the run timer's timestamps. `Startup` includes initialization, analysis setup and initial moments. `CycleLoop` includes the cycles, between-step work and existing GPU drains and MPI barriers. `Finalization` includes the outputs of the last cycle, analysis teardown and the solver's `Finalize` call. The narrower `Init` and `Finalize` regions remain available.

For each duration below, `*_ns` is the integer total on this rank. Each row gives two ways to measure variability.

| Columns | Samples |
|---|---|
| `*_mean_ns`, `*_std_ns` | One sample per time step. Sum the region's calls within a step and count a skipped step as zero. |
| `*_call_mean_ns`, `*_call_std_ns` | One sample per execution of the region. Skipped steps add no samples. Multiple executions in a step count separately. |

For example, if `WriteFields` runs twice in eight steps and takes 6 ms and 10 ms, its host mean is 2 ms per step and 8 ms per call. For `Mover`, each species contributes a separate call. `mpi_wait_call_mean_ns` averages MPI wait time over those region calls, including calls with no MPI wait.

A call counts in the window where it ends. Both standard deviations use the sample formula and are zero with fewer than two samples. A mean with no samples is zero. The `run` rows and the single `SteadyState` span have `steps=0` and still report per-call statistics.

| Column | Host time on the thread running the region |
|---|---|
| `host_ns` | Total elapsed time, including child regions |
| `compute_other_ns` | Remainder after subtracting the four columns below, including CPU work, kernel launches, I/O, implicit stalls and scheduling |
| `mpi_ns` | Sends, receives, request setup, tests and data collectives, including time waiting inside a collective |
| `mpi_wait_ns` | Explicit MPI waits and blocking barriers, which can also advance transfers |
| `gpu_wait_ns` | Host synchronization on a CUDA or HIP stream, event or device |
| `task_wait_ns` | Waiting for futures and joining worker threads |

To compare phases and steady cycle times in milliseconds across ranks, run this from the launch directory. Adjust `data` and the first cycle for your run.

```sh
python3 - <<'PYTHON'
import csv
from pathlib import Path

print("rank startup_ms loop_ms finalization_ms steady_mean_ms steady_std_ms")
for path in sorted(Path("data").glob("timing-from-0-rank-*.csv")):
    with path.open() as f:
        rows = {(r["window"], r["region"]): r for r in csv.DictReader(f)}
    cycle = rows["steady", "Cycle"]
    phases = [rows["run", p]["host_ns"] for p in ("Startup", "CycleLoop", "Finalization")]
    times = phases + [cycle["host_mean_ns"], cycle["host_std_ns"]]
    print(cycle["rank"], *(f"{float(t)/1e6:.3f}" for t in times))
PYTHON
```

Avoid adding parent and child rows or overlapping worker times. **A host wait can overlap useful work** on the GPU, network or another thread. Use a device trace from [Nsight](#nsight-systems-and-nsight-compute-cuda) or [rocprofv3](#rocprofv3-hip) to measure kernel execution and GPU idle intervals.

`TIME_RANKS` reads the clock twice per intercepted call and accumulates the duration on the calling thread. Regions snapshot these counters at entry and exit and update fixed-size totals and sums of squares. The main thread samples totals once per steady cycle. Memory use is independent of the number of cycles. Rank timing adds no MPI calls, GPU events, synchronization points or in-loop file writes. Both reports share the same region totals when enabled together.

To measure the cost on your system, alternate otherwise identical Release builds with `TIME_RANKS` off and on. Use `BENCHMARK_MODE=0` and leave the other three options off. Compare the logged `Steady state` duration divided by the steady cycle count. Also time the full MPI command to include CSV output, which occurs after `Total execution` stops.

Keep normal calls such as `MPI_Allreduce` and `cudaStreamSynchronize` in solver code. With `TIME_RANKS` enabled, CMake pre-includes [RankTimingCalls.h](../src/include/RankTimingCalls.h). This header lists and redirects the timed calls on the host. Unlisted calls such as MPI-IO count toward `compute_other_ns`.

### Regions

`src/include/Profiler.h` defines the regions. An indexed region is followed by its index in italics.

| Group | Regions |
|---|---|
| Run | `Program` (`Startup`, `CycleLoop`, `Finalization` with `TIME_RANKS`), `Init` (`InitInput`, `InitSelectDevice`, `InitFields`, `InitParticles`, `InitOutput`, `InitDevice` with `LoadParticles` for fresh device loads), `InitialMoments`, `SteadyState`, `Cycle` *(cycle)*, `Finalize` (with `FinalizeOutput`, `FinalizeDevice`) |
| Cycle stages | `ParticleCountLog`, `AnalysisPrepare`, `HeatFlux`, `AnalysisStart`, `FieldSolveE`, `ProbeSample`, `AnalysisWait`, `MoverLaunch`, `Output`, `ProbeSync`, `ParticleExchange`, `FieldSolveB`, `MomentsAwait`, `ProbeCollect`, `OutputCopy` |
| Field solver | `PoissonCorrection`, `MaxwellSource`, `MaxwellSolve` with `EigenvalueEstimate` (Chebyshev bounds) and `KrylovIteration` *(iteration)*, `CleaningIteration` *(iteration)* of the ∇·E and ∇·B cleaning solves, `KrylovReduce` (stream wait and `MPI_Allreduce` of the dot products of every solve), `MaxwellImage`, `CleaningImage`, `Preconditioner`, `SmoothE`, `FinishE`, `Faraday`, `DivBCleaning`, `HaloExchange`, `HaloBegin`, `HaloEnd` |
| Moments | `MomentKernelsWait`, `MomentHalo`, `DerivedMoments`, `HatFunctions` |
| Particles | `FieldPack`, `ParticleMerge` *(species)*, `Mover` *(species)* with `ParticleSplit`, `MoverCounts` and `ParticleExtract` *(species)*, `MoverWait`, `PlanetAbsorption`, `ParticleInjection` with `CompactionWait` *(species)*, `SortStart`, `ParticleMPI` *(species)*, `Exosphere` with `ExosphereSample` *(species)* on the mover threads, `SortFinish`, `ParticleSync`, `ParticleAppend` *(species)* with `MomentDeposit` *(species)*, `MomentScatter`, `ParticleSort` *(species)*, `SortWait` |
| Output | `OutputPoll`, `FieldCopyD2H`, `HeatFluxHalo`, `Catalyst`, `Diagnostics`, `OutputCopyWait` (wait for the copies of `OutputCopy`), `WriteRestart`, `WriteFields`, `WriteParticles`, `WriteTestParticles`, `OutputWait`, `OutputJob` on the writer threads, `OutputFinish` (blocking completion, such as the wait for every rank's checkpoint), `ParticleCopyD2H` with `SampleCountWait` *(species)* |
| Data analysis | `AnalysisInit`, then `AnalysisRun` *(cycle)* on the worker with `VelocityHistogram` *(species)*, `GMMFit` *(species)* including `GMMIteration` *(step)*, and `MacrocellSpectra` *(species)*. The worker ends with `AnalysisWrite` for output or `AnalysisSync` *(cycle)* for outstanding GPU work. `AnalysisFinalize` covers shutdown. |

The worker reuses one stream across species. Host timers charge a wait to the region where the CPU first needs the result. With output disabled, the next histogram can therefore include time waiting for the preceding species' spectra. Use `AnalysisRun` for the whole worker and `AnalysisWait` for the time the main thread waits before the mover. Use a GPU trace to time individual kernels.

`SortWait` measures the host wait in `CellSorter::finishSort` before rotating the particle pointers. It appears inside `SortFinish` or `ParticleSort` only when a sort runs. The scatters and descriptor upload follow this wait.

The cycle timer opens `Cycle`, the cycle stages in loop order inside it, and `SteadyState`. A new region is an entry of `profiling::Region` with its name at the same place in `kRegionNames`, opened where it starts by

```cpp
profiling::Range range(profiling::Region::MoverWait);
profiling::Range range(profiling::Region::Mover, species); // indexed
```

and closed when `range` goes out of scope. Where a scope does not fit, a `profiling::Phase` opens a region with `start` (which closes the one it had open) and closes it with `stop`, as the cycle timer does for the stages.
