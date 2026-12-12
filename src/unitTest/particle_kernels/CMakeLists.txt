cmake_minimum_required(VERSION 3.21)
project(particleKernelTest LANGUAGES CXX)

include(../unitTestGPU.cmake)

# Particle IDs need the MPI headers, but these tests use no MPI calls.
if(NOT TARGET MPI::MPI_CXX)
  find_package(MPI REQUIRED COMPONENTS CXX)
endif()
add_executable(particleKernelTest particleKernelTest.cpp moverWallsTest.cu
               particleControlTest.cu particleOutputSelectTest.cu
               ${IPIC3D_KERNELS}/particleControlKernel.cu
               ${IPIC3D_KERNELS}/particleOutputSelect.cu)
ipic3d_configure_gpu(particleKernelTest)
target_include_directories(particleKernelTest PRIVATE ${IPIC3D_HEADERS}
                           ${IPIC3D_HEADERS}/CUDA ${IPIC3D_HEADERS}/dataAnalysis
                           ${IPIC3D_DEVICE_INCLUDES})
target_link_libraries(particleKernelTest PRIVATE MPI::MPI_CXX)

if(NOT HIP_ON)
  # The no-wall case compares two inlined pushes bitwise. Contracting just one
  # of their host multiply-adds into an FMA would break that comparison.
  set_property(SOURCE moverWallsTest.cu APPEND PROPERTY COMPILE_OPTIONS
               -Xcompiler=-ffp-contract=off)
endif()

add_unit_test(particle_kernels TARGET particleKernelTest TIMEOUT 120 GPU)
