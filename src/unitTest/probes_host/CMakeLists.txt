cmake_minimum_required(VERSION 3.21)
project(probesHostTest LANGUAGES CXX)

# The host side of the probes: their cells, weights, boxes and messages on
# every rank of a decomposition (ProbePlan) and their writer (ProbeWriter).
# CPU only, no MPI.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

set(PROJECT_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../..)
set(OUTPUT_DIR ${PROJECT_ROOT}/src/ipic3d/inputoutput)

add_executable(probesHostTest
               ${CMAKE_CURRENT_SOURCE_DIR}/probesHostTest.cpp
               ${OUTPUT_DIR}/ProbePlan.cpp
               ${OUTPUT_DIR}/ProbeTrajectory.cpp
               ${OUTPUT_DIR}/ProbeWriter.cpp
               ${OUTPUT_DIR}/AsyncOutput.cpp
               ${OUTPUT_DIR}/outputPrepare.cpp)
target_include_directories(probesHostTest PUBLIC ${PROJECT_ROOT}/src/include)
target_link_libraries(probesHostTest PRIVATE Threads::Threads)

enable_testing()
include(${CMAKE_CURRENT_SOURCE_DIR}/../unitTestLaunch.cmake)
add_unit_test(probes_host TARGET probesHostTest TIMEOUT 60)
