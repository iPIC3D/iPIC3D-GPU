# GPU test directories also work as standalone CMake projects. In a root
# build the parent has already enabled the backend and found MPI.
include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/Device.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/ParticleArrayConfig.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/unitTestLaunch.cmake")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_RPATH_USE_ORIGIN TRUE)
set(IPIC3D_KERNELS "${IPIC3D_SRC}/ipic3d/cudaKernel")
enable_testing()

# The first consumer creates the objects. Linking the object library passes
# its headers, MPI and NO_HDF5 to every driver, regardless of directory order.
function(add_solver_gpu_test target driver)
  if(NOT TARGET ipic3dTestSolver)
    if(NOT TARGET MPI::MPI_CXX)
      find_package(MPI REQUIRED COMPONENTS CXX)
    endif()
    include("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../cmake/SolverSources.cmake")
    add_library(ipic3dTestSolver OBJECT ${IPIC3D_SOLVER_CXX_SOURCES}
                ${IPIC3D_SOLVER_GPU_SOURCES} ${IPIC3D_ANALYSIS_SOURCES})
    ipic3d_configure_gpu(ipic3dTestSolver RDC)
    target_include_directories(ipic3dTestSolver PUBLIC ${IPIC3D_SOLVER_INCLUDES})
    target_compile_definitions(ipic3dTestSolver PUBLIC NO_HDF5)
    target_link_libraries(ipic3dTestSolver PUBLIC MPI::MPI_CXX)
  endif()

  add_executable(${target} ${driver})
  ipic3d_configure_gpu(${target} RDC)
  target_link_libraries(${target} PRIVATE ipic3dTestSolver)
endfunction()

# The cleaning and field-row tests use only kernels, without MPI or RDC.
function(add_field_gpu_test target)
  if(NOT TARGET ipic3dTestFields)
    add_library(ipic3dTestFields OBJECT ${IPIC3D_KERNELS}/GPUPhysicsKernels.cu
                ${IPIC3D_KERNELS}/GPUFieldBoundary.cu)
    ipic3d_configure_gpu(ipic3dTestFields)
    target_include_directories(ipic3dTestFields PUBLIC ${IPIC3D_HEADERS}
                               ${IPIC3D_HEADERS}/CUDA ${IPIC3D_DEVICE_INCLUDES})
  endif()

  add_executable(${target} ${ARGN})
  ipic3d_configure_gpu(${target})
  target_link_libraries(${target} PRIVATE ipic3dTestFields)
endfunction()
