cmake_minimum_required(VERSION 3.21)
project(divbCleaningTest LANGUAGES CXX)

include(../unitTestGPU.cmake)
add_field_gpu_test(divbCleaningTest divbCleaningTest.cu
                   ${IPIC3D_KERNELS}/GPUStencils.cu
                   ${IPIC3D_KERNELS}/GPUBlas.cu
                   ${IPIC3D_KERNELS}/GPUChebyshev.cu
                   ${IPIC3D_KERNELS}/GPUCleaning.cu)

add_unit_test(cleaning TARGET divbCleaningTest TIMEOUT 120 GPU)
