cmake_minimum_required(VERSION 3.21)
project(threadErrorsTest LANGUAGES CXX)

# Concurrent diagnostics and termination of both ranks after a thread or MPI
# error on one rank. CPU only.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT TARGET MPI::MPI_CXX)
  find_package(MPI REQUIRED COMPONENTS CXX)
endif()
if(USE_OPENMP AND NOT TARGET OpenMP::OpenMP_CXX)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
endif()

set(PROJECT_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../..)
set(INCLUDE_CODE_DIR ${PROJECT_ROOT}/src/include)

add_executable(threadErrorsTest
               ${CMAKE_CURRENT_SOURCE_DIR}/threadErrorsTest.cpp
               ${PROJECT_ROOT}/src/ipic3d/utility/MPIdata.cpp
               ${PROJECT_ROOT}/src/ipic3d/utility/asserts.cpp
               ${PROJECT_ROOT}/src/ipic3d/utility/errors.cpp)
if(USE_OPENMP)
  target_link_libraries(threadErrorsTest PRIVATE OpenMP::OpenMP_CXX)
endif()
target_include_directories(threadErrorsTest PUBLIC ${INCLUDE_CODE_DIR})
target_link_libraries(threadErrorsTest PRIVATE MPI::MPI_CXX)

enable_testing()

include(${CMAKE_CURRENT_SOURCE_DIR}/../unitTestLaunch.cmake)
unit_test_environment(launch_environment)
add_test(NAME thread_errors
         COMMAND ${CMAKE_COMMAND}
                 -DLAUNCH=${CMAKE_CURRENT_SOURCE_DIR}/../launch.sh
                 -DEXE=$<TARGET_FILE:threadErrorsTest>
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/runCase.cmake)
set_tests_properties(thread_errors PROPERTIES PROCESSORS 2 TIMEOUT 90
                                              ENVIRONMENT "${launch_environment}")
