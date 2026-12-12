cmake_minimum_required(VERSION 3.21)
project(reductionTest LANGUAGES CXX)

include(../unitTestGPU.cmake)
add_executable(reductionTest reductionTest.cu)
ipic3d_configure_gpu(reductionTest RDC)
target_include_directories(reductionTest PRIVATE ${IPIC3D_SOLVER_INCLUDES})

add_unit_test(reduction TARGET reductionTest TIMEOUT 60 GPU)
