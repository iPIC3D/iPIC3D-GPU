cmake_minimum_required(VERSION 3.21)
project(gpuMaxwellSolverTest LANGUAGES CXX)

include(../unitTestGPU.cmake)
add_solver_gpu_test(gpuMaxwellSolverTest gpuMaxwellSolverTest.cu)

# Keep this default in sync with TestInput::{x,y,z}len.
set(GPU_MAXWELL_MPI_PROCS "8" CACHE STRING "MPI ranks used by CTest")

# Cases in the same MPI job share MPI, device selection and CUDA/HIP startup.
function(add_solver_test name timeout)
  set(args)
  foreach(case IN LISTS ARGN)
    list(APPEND args --case ${case})
  endforeach()
  add_unit_test(${name} TARGET gpuMaxwellSolverTest TIMEOUT ${timeout}
                RANKS ${GPU_MAXWELL_MPI_PROCS} GPU ARGS ${args})
endfunction()

add_solver_test(maxwell_solver 300 image-reference manufactured oblique-wave)
add_solver_test(maxwell_boundaries 180 inflow-layers conductor-wall closed-box ghost-fill)
add_solver_test(maxwell_conductor_modes 120 conductor-modes)
add_solver_test(particle_faces 60 particle-faces)
