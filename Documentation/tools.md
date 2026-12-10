# Tools

[Documentation index](../README.md#documentation)

## Input check

`./iPIC3D <input file> --check` checks an input file and stops: one process, without `mpirun` and without a GPU, so it also works on a login node. It runs the checks a run makes before it builds anything, with the run's own code: the keys and their values, and the layer widths of the open faces on every rank of the decomposition, with the warning for open faces too thin for their B layers. It then prints the startup report of the run (build, topology, parameters, boundaries, constraints, memory estimate per rank) and ends with `Input check passed for N ranks`. At the first error it stops with the run's own message (exit status 1). It writes nothing and leaves the output and restart folders alone; with `restart` it also checks that a usable checkpoint exists.

These checks come later in the start-up and stop only a run:

- the drift of the initial particles below c: `u0`, `v0`, `w0` of each species, and the drift fields of the cases;
- the current check of `GEMHarris` (`currentFromAmpere = 1` with a perturbation needs a drifting electron species);
- the size of a rank for the field solver (at most 2^31 points);
- that a restart checkpoint matches the input, for example its species;
- that the run fits the GPU memory: compare the estimate with the GPU.

If the MPI library refuses to start without its launcher, run it as one rank: `mpirun -np 1 ./iPIC3D input.inp --check` (or `srun -n 1`).

The `scripts/` folder holds only unmaintained helpers of the original iPIC3D (`ipic`, `ipic-setinp`, `ipic-setjob`, ...), written for its old build.

## Benchmarks and scaling

| Folder | Purpose |
|---|---|
| [`share/benchmark`](../share/benchmark/readme.md) | Local benchmark of the decks in its folders, with `BENCHMARK_MODE=2` and the [stage timers](profiling.md#stage-timers). Its `build.sh` uses the default `CUDA_ARCH`; set yours |
| [`share/profileKernels`](../share/profileKernels/README.md) | One executable per GPU kernel of the particle step (relativistic mover, cell-aware and unsorted moment deposits) on one GPU, for timings, rooflines and speed of light (Nsight Compute, rocprof-compute) over the particles per cell |
| [`share/scaling`](../share/scaling/README.md) | Strong- and weak-scaling campaigns of the GEM case, with decks and Slurm settings for each GPU system (MI250X on LUMI-G, A100 on MeluXina), and their plots |

## Post-processing

Scripts in `postprocessing_tools/python` (Python 3 with NumPy, and Matplotlib for the plots; `plot_total_particles.py` also needs pandas):

| Script | Purpose |
|---|---|
| `read_analysis_records.py` | Read the [data-analysis](data-analysis.md#files) records and the [probes](output.md#reading-the-probes): time series, thermal pressure, text export |
| `plot_probe_trajectories.py` | Plot in 3D where the [moving probes](output.md#plotting-the-trajectories) went, or before the run where they will go, in the domain and around the planet |
| `plot_velocity_histograms.py` | Plot the velocity histograms with their GMM fits, or the fits alone (`--gmm-only`) |
| `plot_macrocell_spectra.py` | Plot the macrocell spectra |
| `plot_total_particles.py` | Total particles against cycle, from `data/particleNum*.csv` |
| `magnetosphere_rho_vtk.py` | Density slices through the midpoint in y, from VTK files |
| `proc2vtr.py`, `proc2vtr_serial.py`, `h5tovtr.py`, `h5tovtr_v2.py` | Convert `shdf5` (`proc2vtr*`: SciPy, PyTables, VTK; `proc2vtr.py` also mpi4py, run with `mpirun`) or `phdf5` (`h5tovtr*`: h5py, evtk) fields to VTK. Python 2; set the data folder and cycles at the top of the script |

`postprocessing_tools` also holds older C++ HDF5-to-VTK converters and C++/Octave FFT tools.

To inspect HDF5 files, use `h5ls` or `h5dump`; for ADIOS2 files, `bpls`.

## Code formatting

`make format` runs `clang-format` (version 20 or newer, for `ReflowComments: Always`) on the C, C++ and CUDA sources, with the project's `.clang-format`. It takes the first `clang-format` on `PATH`; to use another, configure with `-DIPIC3D_CLANG_FORMAT=<path>`.
