cmake_minimum_required(VERSION 3.21)
project(probesTest LANGUAGES CXX)

# The probes (Probes) on the GPU and 8 ranks, with arrays of the test, not
# the solver; their CIC weights against those of the mover. A host program on
# the iPIC3D library, so registered from the main project, which builds it.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(probesTest ${CMAKE_CURRENT_SOURCE_DIR}/probesTest.cpp)
target_include_directories(
  probesTest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../probes_host)
target_link_libraries(probesTest PRIVATE iPIC3Dlib MPI::MPI_CXX)
if(NOT HIP_ON)
  # the library does not export the CUDA runtime it links
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(probesTest PRIVATE CUDA::cudart_static)
endif()

enable_testing()
include(${CMAKE_CURRENT_SOURCE_DIR}/../unitTestLaunch.cmake)
add_unit_test(
  probes TARGET probesTest TIMEOUT 120 RANKS 8 GPU ARGS
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../share/inputfiles/magneticReconnection/testGEM3Dsmall.inp
)
