# Tools

[Documentation index](../README.md#documentation)

## Input check

`python3 scripts/ipic_preflight.py <input file>` prints most of the startup report of a run (parameters, memory estimate, warnings) without MPI or a GPU, and stops at the first error among the checks it shares with the run. It does not check the write-method, particle-selection, `AsyncOutput` and data-analysis keys, nor whether the build has the backend asked for. Its memory estimate assumes the default [`PARTICLE_ARRAY_HEADROOM`](building.md#cmake-options).

`scripts/` also holds unmaintained helpers of the original iPIC3D (`ipic`, `ipic-setinp`, `ipic-setjob`, ...), written for its old build.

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
