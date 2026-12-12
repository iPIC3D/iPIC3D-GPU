cmake_minimum_required(VERSION 3.21)
project(gmmTest LANGUAGES CXX)

include(../unitTestGPU.cmake)
add_executable(gmmTest gmmTest.cu)
ipic3d_configure_gpu(gmmTest)
target_include_directories(gmmTest PRIVATE ${IPIC3D_HEADERS}/CUDA
                           ${IPIC3D_HEADERS}/dataAnalysis/GMM ${IPIC3D_HEADERS}
                           ${IPIC3D_DEVICE_INCLUDES})

add_unit_test(gmm TARGET gmmTest TIMEOUT 300 GPU)
