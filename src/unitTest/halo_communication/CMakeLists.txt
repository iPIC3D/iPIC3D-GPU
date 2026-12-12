cmake_minimum_required(VERSION 3.21)
project(haloCommunicationTest LANGUAGES CXX)

include(../unitTestGPU.cmake)
add_solver_gpu_test(haloCommunicationTest haloCommunicationTest.cu)

# Both the CPU and GPU exchanges need a device for page-locked host fields.
function(add_halo_communication_test suite mpi_ranks)
  add_unit_test(halo_${suite} TARGET haloCommunicationTest TIMEOUT 90
                RANKS ${mpi_ranks} GPU ARGS --suite ${suite})
  set_tests_properties(halo_${suite} PROPERTIES SKIP_RETURN_CODE 77)
endfunction()

add_halo_communication_test(distributed 8)
add_halo_communication_test(self 1)

# 3x3x3 ranks: 26 distinct neighbours on the centre rank.  Registered only
# where MPI has 27 slots; elsewhere run by hand, e.g. with Open MPI
#   mpirun -np 27 --oversubscribe haloCommunicationTest --suite distributed27
if(MPIEXEC_MAX_NUMPROCS GREATER_EQUAL 27)
  add_halo_communication_test(distributed27 27)
endif()
