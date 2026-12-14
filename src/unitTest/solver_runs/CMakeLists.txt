cmake_minimum_required(VERSION 3.21)
project(solverRunsTest LANGUAGES CXX)

# The whole solver: short runs of the iPIC3D executable on the shipped decks.
# Registered from the main project, which builds that executable.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(${CMAKE_CURRENT_SOURCE_DIR}/../unitTestLaunch.cmake)

add_executable(solverRunsTest ${CMAKE_CURRENT_SOURCE_DIR}/solverRunsTest.cpp)
target_include_directories(
  solverRunsTest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../probes_host)
if(USE_HDF5)
  target_compile_definitions(solverRunsTest PRIVATE TEST_SHDF5)
  target_link_libraries(solverRunsTest PRIVATE ${HDF5_C_HL_TARGET} ${HDF5_C_TARGET} MPI::MPI_CXX)
endif()
if(TIME_RANKS)
  target_compile_definitions(solverRunsTest PRIVATE TEST_TIME_RANKS)
endif()
add_dependencies(solverRunsTest iPIC3D)

enable_testing()

# Both host checks use the same deck and a single MPI initialization.
add_executable(solverConfigTest solverConfigTest.cpp particleLoadingTest.cpp)
target_link_libraries(solverConfigTest PRIVATE iPIC3Dlib MPI::MPI_CXX)
set(config_deck ${CMAKE_CURRENT_SOURCE_DIR}/../../../share/inputfiles/magneticReconnection/testGEM3Dsmall.inp)
add_unit_test(solver_config TARGET solverConfigTest TIMEOUT 30 RANKS 1
              ARGS ${config_deck})

# Exercise fatal input errors in separate jobs, including coordinated MPI exit.
unit_test_environment(launch_environment)
add_test(NAME solver_input
         COMMAND ${CMAKE_COMMAND} -DLAUNCH=${CMAKE_CURRENT_SOURCE_DIR}/../launch.sh
                 -DEXE=$<TARGET_FILE:iPIC3D> -DDECK=${config_deck}
                 -DHDF5=${USE_HDF5} -DADIOS2=${USE_ADIOS2}
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/checkInput.cmake)
set_tests_properties(solver_input PROPERTIES TIMEOUT 90 PROCESSORS 2
                                             ENVIRONMENT "${launch_environment}")

# Keep dependent runs (e.g. creating and reading a checkpoint) together.
# The driver starts each MPI job through launch.sh, including on Slurm.
foreach(group IN ITEMS reconnection sheath outflow cases_2d output)
  add_test(NAME solver_runs_${group}
           COMMAND solverRunsTest $<TARGET_FILE:iPIC3D>
                   ${CMAKE_CURRENT_SOURCE_DIR}/../launch.sh
                   ${CMAKE_CURRENT_SOURCE_DIR}/../../../share/inputfiles
                   $<BOOL:${USE_HDF5}> $<BOOL:${USE_PHDF5}> $<BOOL:${USE_ADIOS2}>
                   ${group})
  set_tests_properties(solver_runs_${group} PROPERTIES
                       TIMEOUT 120 PROCESSORS 4 RESOURCE_LOCK ipic3d_gpu
                       ENVIRONMENT "${launch_environment}")
endforeach()
