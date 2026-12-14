cmake_minimum_required(VERSION 3.21)
project(fieldRowsTest LANGUAGES CXX)

include(../unitTestGPU.cmake)
add_field_gpu_test(fieldRowsTest fieldRowsTest.cu ${IPIC3D_KERNELS}/GPUMaxwellLocal.cu
                   ${IPIC3D_KERNELS}/GPUFieldPacking.cu)

add_unit_test(field_kernels TARGET fieldRowsTest TIMEOUT 60 GPU)
