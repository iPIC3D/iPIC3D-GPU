# Building

[Documentation index](../README.md#documentation)

## Requirements

| Component | Requirement |
|---|---|
| GPU | NVIDIA with CUDA compute capability 7.5 or higher, or AMD with HIP on a wave64 architecture (`gfx90a`, `gfx942`) |
| GPU toolkit | CUDA Toolkit, or ROCm (HIP) for AMD |
| CMake | 3.21 or newer |
| Compiler | C++17. A recent one, such as GCC 12, that your CUDA version supports is recommended |
| MPI | CUDA-aware (ROCm-aware with HIP): the field solver passes device buffers to MPI. MPICH and Open MPI are tested |
| HDF5 | C and high-level libraries. The default `USE_PHDF5=ON` needs an MPI-enabled HDF5; with a serial one, set `USE_PHDF5=OFF`. With both installed, add `-DHDF5_PREFER_PARALLEL=ON`. Not needed with `USE_HDF5=OFF` |
| ADIOS2 | Built with MPI (the build links `adios2::cxx_mpi`). Needed unless `USE_ADIOS2=OFF`. Found, in this order, through `-DADIOS2_DIR=<folder of adios2-config.cmake>`, `-DADIOS2_ROOT=<prefix>`, an install in `thirdparty/adios2`, then `CMAKE_PREFIX_PATH` (`-D` option or environment variable) |
| ParaView | 5.7 or newer with Catalyst and Python, only with `USE_CATALYST=ON` |
| NVTX or ROCTX | Only with `PROFILING=ON`: the NVTX3 headers of the CUDA toolkit, or `rocprofiler-sdk-roctx` (else roctracer's `roctx64`) of the HIP compiler's ROCm ([details](profiling.md#rocprofv3-hip)) |
| CrayPat | Only with `CRAYPAT=ON`: `perftools-base` loaded when configuring and running |

## Configure and compile

The basic commands are in the [README](../README.md#build-and-install). `make install` puts `iPIC3D` in `<prefix>/bin`, the shared library in `<prefix>/lib` (`lib64` on some systems), and the decks listed in `share/inputfiles/CMakeLists.txt`, without their subfolders, in `<prefix>/share/ipic3d/inputfiles`.

Choose one GPU architecture per build directory. The choice selects the backend for the solver, kernel profiles and standalone GPU tests. With the appropriate toolkit loaded, run either command from the repository root.

```shell
cmake -S . -B build-cuda -DCUDA_ARCH=120     # RTX 5080
cmake -S . -B build-hip -DHIP_ARCH=gfx942    # MI300A/X
```

Changing the architecture within a backend updates the compiler and device linker together. The project derives `CMAKE_CUDA_ARCHITECTURES` or `CMAKE_HIP_ARCHITECTURES` and ROCm's `GPU_TARGETS` and `GPU_BUILD_TARGETS` from your selection. Leave those settings to the build. With HIP, CMake uses the HIP compiler for GPU sources and the C++ compiler for host sources.

Older build directories may cache both selectors. To reuse an existing build, clear the inactive entry once with `cmake -S . -B build -UHIP_ARCH` for CUDA or `cmake -S . -B build -UCUDA_ARCH` for HIP. Use a fresh directory when switching backends.

More examples:

```shell
cmake -DCUDA_ARCH=90 -DUSE_ADIOS2=OFF ..            # HDF5 and VTK output only
cmake -DBENCHMARK_MODE=2 ..                         # core solver timing with the stage timers, no output
cmake -DPROFILING=ON ..                             # NVTX/ROCTX ranges for Nsight or rocprofv3
```

## CMake options

| Option | Default | Description |
|---|---|---|
| `CUDA_ARCH` | `75` | Select CUDA and one compute capability of at least `75` (`80` for A100, `90` for H100/GH200). CUDA is the default backend. |
| `HIP_ARCH` | `gfx90a` on HIP | Select HIP and one wave64 architecture (`gfx90a` for MI250X, `gfx942` for MI300A/X). |
| `HIP_ON` | Derived | Legacy switch. `-DHIP_ON=ON` alone selects HIP with its default architecture. An explicit switch must agree with the architecture. |
| `USE_HDF5` | `ON` | Serial-HDF5 backend for fields, particles and checkpoints |
| `USE_PHDF5` | `ON` | Parallel-HDF5 field backend. Needs an MPI-enabled HDF5. `USE_HDF5=OFF` sets it `OFF` in the cache: set it `ON` again after re-enabling HDF5 |
| `HDF5_USE_STATIC_LIBRARIES` | `OFF` | Link the static HDF5 libraries. Independent of `BUILD_SHARED_LIBS`: a static iPIC3D library links the shared HDF5 by default |
| `USE_ADIOS2` | `ON` | ADIOS2 backend for particles and checkpoints |
| `USE_CATALYST` | `OFF` | ParaView Catalyst in-situ visualisation |
| `USE_BATSRUS` | `OFF` | BATS-R-US coupling, see the [`BATSRUS` case](cases.md#supported-cases) |
| `USE_OPENMP` | `ON` | OpenMP in the host loops. **Delete the CMake cache when changing it** |
| `BUILD_UTESTS` | `OFF` | Build the [unit tests](testing.md) |
| `BUILD_PROFILE_KERNELS` | `OFF` | Build the [kernel profiles](../share/profileKernels/README.md); needs `BUILD_SHARED_LIBS=OFF` |
| `PROFILING` | `OFF` | [Profiler](profiling.md#profiler) regions as NVTX ranges (CUDA) or ROCTX ranges (HIP) |
| `CRAYPAT` | `OFF` | CrayPat records only the steady-state cycles; needs `perftools-base` loaded. See [CrayPat](profiling.md#craypat) |
| `TIME_TASKS` | `OFF` | Host [stage timers](profiling.md#stage-timers) of the profiler regions, printed at the end of the run; on in [benchmark modes](#benchmark-modes) 1 and 2 |
| `TIME_RANKS` | `OFF` | [Phase totals, per-step and per-call statistics](profiling.md#per-rank-stage-timers), written once per rank at run end |
| `BENCHMARK_MODE` | `0` | See [below](#benchmark-modes) |
| `PARTICLE_ARRAY_HEADROOM` | `1.3` | Initial capacity of the device particle arrays, times the particle count; above 1, and it may be below `PARTICLE_ARRAY_RESIZE_THRESHOLD`. See [Memory](architecture.md#memory) |
| `PARTICLE_ARRAY_RESIZE_THRESHOLD` | `1.2` | The arrays grow when the particle count times this reaches their capacity; above 1 |
| `PARTICLE_ARRAY_RESIZE_FACTOR` | `1.3` | Capacity of a grown array, times the particle count; above `PARTICLE_ARRAY_RESIZE_THRESHOLD` |
| `GPU_CYCLE_DIAGNOSTICS` | `OFF` | Instrument one GPU timestep and the Maxwell right-hand side that consumes it |
| `GPU_DIAGNOSTIC_CYCLE` | `1` | Cycle instrumented by `GPU_CYCLE_DIAGNOSTICS`; `-1` for every cycle |
| `BUILD_SHARED_LIBS` | `ON` | Shared libraries; `OFF` for static |
| `SITE` | `default` | Include `cmake/sites/<SITE>.cmake` at the start of the configuration |
| `CMAKE_BUILD_TYPE` | `Release` | See [below](#build-types) |

## Build types

| `CMAKE_BUILD_TYPE` | Result |
|---|---|
| `Release` | Optimised, executable `iPIC3D` |
| `Debug` | Assertions and [host halo diagnostics](architecture.md#mpi-and-host-diagnostics), executable `iPIC3D_d` |
| Any value outside the CMake build types, such as `Default` | No optimisation flags |

## OpenMP

The field solver, the mover and the moments run on the GPU. OpenMP parallelises host particle operations, field initialisation, large boundary faces and field output packing. Set the [threads per rank](running.md#ranks-threads-and-gpus) at run time.

The compiler decides whether to vectorise the [host boundary loops](code-redundancy-audit.md#c03-shared-host-boundary-rules) independently of `USE_OPENMP`. To inspect a Release build, repeat the `BcFields3D.cpp` command from `compile_commands.json` with `-fopt-info-vec-all` on GCC or `-Rpass=loop-vectorize -Rpass-missed=loop-vectorize` on Clang. X and Y faces have contiguous inner loops. Z faces follow row pointers and may stay scalar. Contiguous zero fills can compile to `memset`.

## Benchmark modes

`BENCHMARK_MODE` removes output work at compile time; the communication the simulation needs stays.

| Level | Effect |
|---|---|
| `0` | Normal build |
| `1` | No simulation files, no [probes](output.md#probes) and no output copies to the host. Data analysis and heat flux still compute. The [stage timers](profiling.md#stage-timers) are on, whatever `TIME_TASKS` says |
| `2` | Level 1, and no data analysis, macrocell spectra or heat-flux calculation. `PROFILING` and `CRAYPAT` are ignored with a warning |

Both modes allow [`TIME_RANKS=ON`](profiling.md#per-rank-stage-timers). Each rank writes its timing CSV in the launch directory.
