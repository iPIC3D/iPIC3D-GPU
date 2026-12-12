cmake_minimum_required(VERSION 3.21) # HIP requires 3.21
project(particleKernelTest LANGUAGES CXX)

# One device context for the mover, splitting, merging and output selection.
# Particle ID generation needs the MPI headers, but these tests use no MPI calls.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(HIP_ON "Use HIP" OFF)
set(CUDA_ARCH "75" CACHE STRING "CUDA compute capability to compile for")
set(HIP_ARCH "gfx90a" CACHE STRING "HIP GPU architecture")

if(NOT HIP_ON)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
else()
  find_package(HIP REQUIRED)
  enable_language(HIP)
endif()

find_package(MPI REQUIRED COMPONENTS CXX)

set(PROJECT_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../..)
set(INCLUDE_CODE_DIR ${PROJECT_ROOT}/src/include)

set(src_files
    moverWallsTest.cu particleControlTest.cu particleOutputSelectTest.cu
    ${PROJECT_ROOT}/src/ipic3d/cudaKernel/particleControlKernel.cu
    ${PROJECT_ROOT}/src/ipic3d/cudaKernel/particleOutputSelect.cu)
if(HIP_ON)
  set_source_files_properties(${src_files} PROPERTIES LANGUAGE HIP)
endif()

add_executable(particleKernelTest particleKernelTest.cpp ${src_files})

set(include_path ${INCLUDE_CODE_DIR} ${INCLUDE_CODE_DIR}/CUDA
                 ${INCLUDE_CODE_DIR}/dataAnalysis)
if(NOT HIP_ON)
  list(APPEND include_path ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
else()
  list(APPEND include_path ${INCLUDE_CODE_DIR}/hip)
endif()
target_include_directories(particleKernelTest PUBLIC ${include_path})
target_link_libraries(particleKernelTest PRIVATE MPI::MPI_CXX)

if(NOT HIP_ON)
  set_property(TARGET particleKernelTest PROPERTY CUDA_ARCHITECTURES ${CUDA_ARCH})
  # The no-wall case compares two inlined pushes bitwise. Contracting just one
  # of their host multiply-adds into an FMA would break that comparison.
  set_property(SOURCE moverWallsTest.cu APPEND PROPERTY COMPILE_OPTIONS
               -Xcompiler=-ffp-contract=off)
else()
  target_link_libraries(particleKernelTest PRIVATE hip::device hip::host)
  set_property(TARGET particleKernelTest PROPERTY HIP_ARCHITECTURES ${HIP_ARCH})
  target_compile_definitions(particleKernelTest PUBLIC HIPIFLY)
endif()

enable_testing()

include(${CMAKE_CURRENT_SOURCE_DIR}/../unitTestLaunch.cmake)
add_unit_test(particle_kernels TARGET particleKernelTest TIMEOUT 120 GPU)
