cmake_minimum_required(VERSION 3.21)
project(outputHostTest LANGUAGES CXX)

find_package(Threads REQUIRED)
set(PROJECT_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../..)
set(OUTPUT_DIR ${PROJECT_ROOT}/src/ipic3d/inputoutput)

add_executable(outputHostTest
               outputHostTest.cpp analysisRecordsTest.cpp asyncOutputTest.cpp
               restartCutsTest.cpp
               ${OUTPUT_DIR}/outputPrepare.cpp ${OUTPUT_DIR}/gmmRecords.cpp
               ${OUTPUT_DIR}/sparseIndex.cpp ${OUTPUT_DIR}/AsyncOutput.cpp)
target_compile_features(outputHostTest PRIVATE cxx_std_17)
target_include_directories(outputHostTest PRIVATE ${PROJECT_ROOT}/src/include)
target_link_libraries(outputHostTest PRIVATE Threads::Threads)

if(USE_HDF5)
  target_sources(outputHostTest PRIVATE restartOutputFilesTest.cpp
                 ${OUTPUT_DIR}/restartOutputFiles.cpp)
  target_compile_definitions(outputHostTest PRIVATE TEST_SHDF5)
  # Parallel HDF5 headers include mpi.h. The test itself makes no MPI calls.
  target_link_libraries(outputHostTest PRIVATE ${HDF5_C_HL_TARGET}
                        ${HDF5_C_TARGET} MPI::MPI_CXX)
endif()

enable_testing()
include(${CMAKE_CURRENT_SOURCE_DIR}/../unitTestLaunch.cmake)
add_unit_test(output_host TARGET outputHostTest TIMEOUT 60)
