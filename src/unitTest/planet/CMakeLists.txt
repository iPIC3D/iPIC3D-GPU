cmake_minimum_required(VERSION 3.21)
project(planetTest LANGUAGES CXX)

include(../unitTestGPU.cmake)
add_solver_gpu_test(planetTest planetTest.cu)

add_unit_test(planet TARGET planetTest TIMEOUT 60 GPU)
