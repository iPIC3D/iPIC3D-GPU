cmake_minimum_required(VERSION 3.21)
project(histogramTest LANGUAGES CXX)

include(../unitTestGPU.cmake)
add_solver_gpu_test(histogramTest histogramTest.cu)

add_unit_test(histogram TARGET histogramTest TIMEOUT 120 GPU)
