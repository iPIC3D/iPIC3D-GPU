# Testing

[Documentation index](../README.md#documentation)

## Running the tests

```shell
cmake -DBUILD_UTESTS=ON ..
make -j"$(nproc)"
ctest --output-on-failure
```

Tests that use the GPU run one at a time, also with `ctest -j`, and need about 3 GB of GPU memory. To run a subset, use `ctest -R <regex>`.

With `BENCHMARK_MODE=0`, CTest registers 24 tests, or 25 when the 27-rank halo test is enabled. To keep MPI startup costs low, the five `solver_runs_*` smoke tests launch at most four MPI jobs each. Run them with `ctest -R '^solver_runs_' --output-on-failure`. Failed runs keep their decks and logs in `src/unitTest/solver_runs/solver_runs_work/<group>/` under the build directory until that group runs again.

Run `ctest -R '^solver_(config|input)$' --output-on-failure` for the two host configuration tests. Build both `solverConfigTest` and `iPIC3D` first. The second test launches five separate two-rank jobs with `--check` so a failed parse can terminate every rank.

### Full solver checks

From the build directory, run the complete input and end-to-end checks separately with `BUILD_UTESTS=ON` and `BENCHMARK_MODE=0`.

```shell
cmake --build . --target check_solver_full
```

This target uses the same MPI launcher, Slurm settings and I/O backends as CTest. It runs all applicable input decks (up to 49) followed by all five solver groups. Allow several minutes. It includes the smoke cases plus the following checks.

| Group | Additional coverage |
|---|---|
| Input | Numeric ranges, switches, solver options, exosphere and probe settings, grid sizes and sorting limits |
| Reconnection | Restart equivalence, macrocell sorting, deposits, Krylov solvers, particle conservation and rank-layout comparisons |
| Sheath | Legacy checkpoint remapping, corrupt particle counts, missing sheath state and cold reference species |
| Outflow | Feedback, neutral bands and planet diagnostics across restarts, the bands also on more ranks, invalid outflow settings and thin subdomains |
| 2D cases | Remaining initial conditions, including Harris sheets and ForceFree |
| Output | 3D initial conditions, θ below one, test particles, disabled output on restart and malformed HDF5 checkpoints |

### Building GPU tests

The root build compiles two sets of test objects once. The histogram, planet, Maxwell and halo executables link `ipic3dTestSolver`, which uses MPI and `NO_HDF5`. The cleaning and field-row executables link `ipic3dTestFields`, which contains the two kernel source files they share. Each executable keeps its own test driver and CTest registrations. The production library retains its selected I/O, diagnostics and benchmark settings.

To build and run only the Maxwell tests from an existing root build, run these commands from the repository root.

```shell
cmake --build build --target gpuMaxwellSolverTest --parallel
ctest --test-dir build -R '^(maxwell_.*|particle_faces)$' --output-on-failure
```

Each of the nine GPU test directories also supports a standalone build. For example, on an NVIDIA A100, run the following from the repository root.

```shell
cmake -S src/unitTest/field_rows -B build-field-rows -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH=80
cmake --build build-field-rows --parallel
ctest --test-dir build-field-rows --output-on-failure
```

For AMD, replace `-DCUDA_ARCH=80` with [the appropriate HIP architecture](building.md), for example `-DHIP_ARCH=gfx942`. Separate build directories compile their own dependencies. Use one root build to share objects across executables.

When changing GPU build rules, check a shared build and a static build with `-DBUILD_SHARED_LIBS=OFF -DBUILD_PROFILE_KERNELS=ON`. Reconfigure each with a second architecture for the same backend. Compare the build summary with the compile and device link commands from `cmake --build <build> --verbose`. Inspect the linked image in `libiPIC3Dlib.so` for shared builds and in `iPIC3D` and the profilers for static builds.

* On CUDA, `cuobjdump -res-usage <binary>` should list device functions for the selected SM.
* On HIP, run ROCm's `llvm-objdump --offloading <binary>` in a temporary directory. Verify the target and check that `llvm-readelf -sW <extracted-image>` lists kernel descriptors ending in `.kd`.

### Diagnostics and MPI failures

Run `ctest -R '^thread_errors$' --output-on-failure` to check [host diagnostics](architecture.md#mpi-and-host-diagnostics) on two ranks without a GPU. The test deliberately ends four MPI jobs. A pass requires the expected error from rank 1 and evidence that `MPI_Abort` ended the job.

The [task case](../src/unitTest/thread_errors/threadErrorsTest.cpp#L104-L115) checks that a successful wait skips diagnostic formatting and a failure includes the task name. The remaining cases cover an uncaught thread exception, a batch with successful, failed and pending requests, and a real receive with too little space. The test also checks concurrent records from the thread pool and, with `USE_OPENMP=ON`, an OpenMP team. It checks truncation of both the prefix and body. Debug builds also check divisibility with zero, the minimum signed integer and operands of different signedness.

The [halo tests](../src/unitTest/halo_communication/haloCommunicationTest.cu) use process coordinates to predict the copied values for all eight host variants and twelve GPU plans. They check that face-only exchanges leave edges and corners untouched. Full host exchanges leave physical corners undefined. A boundary test checks the corners after applying the face rules. An independent `MPI_Allreduce` supplies the reference sum for shared nodes. The host checks also verify that the particle communicator keeps its error handler.

The [GPU pipeline test](../src/unitTest/halo_communication/haloCommunicationTest.cu#L791-L815) frees and reallocates halo buffers on the same field object before running six exchanges without host synchronisation between them. It runs once with blocking calls and once with alternating split and blocking calls.

### Local Open MPI startup

MPI transport discovery repeats for each launch. On a single CUDA node with Open MPI 5 where OFI and UCT discovery is slow, try the following from the build directory.

```shell
cmake -DMPIEXEC_PREFLAGS='--mca;pml;ob1;--mca;btl;^ofi,uct' ..
ctest --output-on-failure
```

This selects OB1 and excludes the OFI and UCT transports for local MPI tests. It replaces any existing `MPIEXEC_PREFLAGS` in this build. Restore the default with `cmake -DMPIEXEC_PREFLAGS='' ..`. Slurm steps use `srun` and ignore these flags.

## On Slurm

Run `ctest` inside an allocation. Each run of a test then starts as a job step (`src/unitTest/launch.sh` detects `SLURM_JOB_ID`) with its own number of ranks (1 to 8, 27 for `halo_distributed27`), sharing the CPUs and GPUs of the allocation, so one node with one GPU is enough:

```shell
salloc --nodes=1 --ntasks=8 --gpus=1 --time=00:30:00
ctest --output-on-failure
```

Options your site needs for `srun` go in `IPIC3D_SRUN_FLAGS`, for example `export IPIC3D_SRUN_FLAGS="--mpi=pmix"`. Outside an allocation, the tests use the MPI launcher found by CMake.

## Test suite

| Test | Ranks | Covers |
|---|---|---|
| `reduction` | 1 | GPU block reductions and scans against the CPU |
| `histogram` | 1 | 2D, rank and macrocell velocity histograms against a CPU reference |
| `gmm` | 1 | Gaussian-mixture fit of a synthetic histogram |
| `planet` | 1 | Planet boundary kernels |
| `particle_kernels` | 1 | Mover subcycle limits, reflecting walls, particle splitting and merging, and selection for output |
| `field_kernels` | 1 | Boundary rows, susceptibility, launch sets and layer blends of the Maxwell solve |
| `cleaning` | 1 | ∇·E correction and ∇·B cleaning kernels |
| `maxwell_solver` | 8 | Reference operator, manufactured solutions, oblique wave and node B interpolation |
| `maxwell_boundaries` | 8 | Inflow layers, conductor walls, closed-box edges and ghost fills |
| `maxwell_conductor_modes` | 8 | Energy conservation of a vacuum standing wave between walls |
| `particle_faces` | 8 | Cold host/device parity, thermal statistics, batched pitch samples, refill IDs on uneven ranks, inflow bands, neutral outflow bands that ranks cut, outflow and periodic exchange |
| `halo_distributed` | 8 | CPU and GPU halo exchange, all four host boundary functions, mixed field and particle periodicity, edges, corners and untouched species |
| `halo_self` | 1 | Halo exchange with the same rank and preservation of periodic ghosts by the host boundary functions |
| `halo_distributed27` | 27 | The same on 27 ranks, registered only when `MPIEXEC_MAX_NUMPROCS` is at least 27 at configure time |
| `thread_errors` | 2 | [Concurrent diagnostics and MPI failures](#diagnostics-and-mpi-failures) |
| `output_host` | 1 | Output tags, backend names, checkpoint paths, deduplication, combined host transfers, deferred writes, error handling, analysis records and, when HDF5 is enabled, restart files and topology |
| `probes_host` | 1 | The split of the cells among the ranks; cells, weights, boxes and messages of the probes on every rank of several decompositions, stationary and moving along trajectories; an orbit against what the two-body problem keeps and against Kepler's equation; their writer (CPU only) |
| `probes` | 8 | Stationary and moving probes on the GPU with arrays of the test, their messages (none for stationary ones without averaging) and their check, their files on a restart, and their weights against those of the mover |
| `solver_config` | 1 | Numeric conversion, flag and mask policies, independent cleaning schedules, smoothing, Maxwell settings, Krylov workspaces, loading profiles, lattice indexing, IDs, interpolation, pitch and velocity rejection, checkpoint selection with malformed manifests, unsupported layouts or missing and empty rank files, and uneven restart remapping (CPU only, `BENCHMARK_MODE=0`) |
| `solver_input` | 2 | Chebyshev interval, invalid particle counts, subnormal charge-to-mass ratio, paired species, legacy warnings and zero-pass smoothing (CPU only, `BENCHMARK_MODE=0`) |
| `solver_runs_reconnection` | 4 | GEM energy, cleaning, analysis, serial HDF5 tensor totals, particle control and restart continuity |
| `solver_runs_sheath` | 2, 4 | Open-face sheath steps and restoration on the same and a larger rank layout |
| `solver_runs_outflow` | 1, 4 | Zero-current face selection, charge of a neutral outflow band, injection, planet charge balance and checkpoint intervals |
| `solver_runs_cases_2d` | 4 | GEM host loading, Dipole2D, invalid drift and stationary, moving and orbiting probes |
| `solver_runs_output` | 4 | Probe comparisons with smoothing off and odd passes, tensor totals in both VTK modes and parallel HDF5, uneven-grid coverage and total current without individual currents |

The Maxwell tests share MPI and GPU startup within each group. The `image-reference`, `oblique-wave`, `inflow-layers` and `conductor-wall` cases run with both values of `HaloOverlap`. To isolate individual cases on a workstation, run the binaries from the build directory.

```shell
mpiexec -n 8 src/unitTest/gpu_maxwell_solver/gpuMaxwellSolverTest --case image-reference --case manufactured
src/unitTest/particle_kernels/particleKernelTest --case split-merge
```

The `solver_runs_*` groups run the production executable on reduced input decks and require `BENCHMARK_MODE=0`. Checkpoints stay within the group that creates them. The probe tests compare samples with the field files from the blocking and nonblocking VTK writers. The enabled I/O backends determine which runs apply.
