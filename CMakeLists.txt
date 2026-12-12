cmake_minimum_required(VERSION 3.21)

project(iPic3D LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)

cmake_policy(SET CMP0042 NEW)
set(CMAKE_BUILD_RPATH_USE_ORIGIN TRUE)
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(NOT CMAKE_CONFIGURATION_TYPES)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
               Debug Release RelWithDebInfo MinSizeRel)
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  add_compile_definitions(DEBUG_MODE)
endif()

macro(DP var)
  message(NOTICE "${var} = '${${var}}'")
endmacro()

# First, do the site configuration

# This function globs for the existing configurations.
function(get_sites OUTVAR)
  file(GLOB site_incs RELATIVE "${CMAKE_SOURCE_DIR}/cmake/sites" "${CMAKE_SOURCE_DIR}/cmake/sites/*.cmake")
  set(sites "")
  foreach(inc "${site_incs}")
    string(REPLACE ".cmake" "" site "${inc}")
    list(APPEND sites "${site}")
  endforeach()
  list(FIND sites "default" def_ind)
  list(REMOVE_ITEM sites "default")
  list(PREPEND sites "default")
  set(${OUTVAR} "${sites}" PARENT_SCOPE)
endfunction()
get_sites(KNOWN_SITES)

# Set up cache var for which we are using
set(SITE "default" CACHE STRING "A predefined site configuration to use")
# Set the options for the UI
set_property(CACHE SITE PROPERTY STRINGS "${KNOWN_SITES}")
# Include it
include("${CMAKE_SOURCE_DIR}/cmake/sites/${SITE}.cmake")

# Use CMake default variable for this so add_library will
# automatically do the right thing.
option(BUILD_SHARED_LIBS "Use shared libraries if ON, static if OFF" ON)
option(USE_CATALYST "Use Catalyst adaptor" OFF)
option(USE_BATSRUS "Use BATSRUS flag" OFF)
option(USE_HDF5 "Use HDF5 library" ON)
option(USE_PHDF5 "Enable parallel HDF5 output (requires HDF5 with MPI support)" ON)
# FindHDF5's own switch, independent of BUILD_SHARED_LIBS: a static iPIC3D
# library links the shared HDF5 libraries too
option(HDF5_USE_STATIC_LIBRARIES "Link the static HDF5 libraries" OFF)
option(USE_ADIOS2 "Use ADIOS2 library" ON)

if(NOT USE_HDF5)
  set(USE_PHDF5 OFF CACHE BOOL "Disabled because USE_HDF5=OFF" FORCE)
endif()

option(HIP_ON "Use HIP" OFF) # Set it to OFF if you want to use CUDA, ON for HIP

set(CUDA_ARCH "75" CACHE STRING "CUDA compute capability to compile for (minimum 75)")
set(HIP_ARCH "gfx90a" CACHE STRING "HIP GPU architecture to compile for, a wave64 one as WARP_SIZE is 64 on HIP (e.g. gfx90a, gfx942)")

# Profiler backends and reports (src/include/Profiler.h, cmake/Profiling.cmake)
option(PROFILING
       "Profiler regions as NVTX ranges (CUDA build) or ROCTX ranges (HIP build)"
       OFF)
option(CRAYPAT "CrayPat records only the steady-state cycles (under pat_run)"
       OFF)
option(TIME_TASKS
       "Host stage timers of the profiler regions, reported at the end of the run"
       OFF)
option(TIME_RANKS
       "Write phase totals, per-step and per-call statistics for each MPI rank" OFF)
set(BENCHMARK_MODE "0" CACHE STRING
  "Benchmark mode: 0=normal, 1=disable disk output and related D2H copies, with the stage timers (TIME_TASKS), 2=also disable data analysis, macrocell spectra, heat flux, and the NVTX/ROCTX ranges and CrayPat (PROFILING, CRAYPAT)"
  )
set_property(CACHE BENCHMARK_MODE PROPERTY STRINGS 0 1 2)
if(NOT "${BENCHMARK_MODE}" MATCHES "^[012]$")
  message(FATAL_ERROR
          "BENCHMARK_MODE must be 0, 1, or 2; got '${BENCHMARK_MODE}'")
endif()
# Both benchmark modes enable TIME_TASKS and leave TIME_RANKS optional.
# Mode 2 disables tracing without changing the cached options.
if(BENCHMARK_MODE GREATER 0)
  set(TIME_TASKS ON)
endif()
if(BENCHMARK_MODE EQUAL 2)
  foreach(opt PROFILING CRAYPAT)
    if(${opt})
      message(WARNING
              "${opt}=ON is ignored: BENCHMARK_MODE=2 builds with the stage timers only")
      set(${opt} OFF)
    endif()
  endforeach()
endif()
# Sizing of the device particle arrays: they start at PARTICLE_ARRAY_HEADROOM
# times the particle count; when the count times
# PARTICLE_ARRAY_RESIZE_THRESHOLD reaches the capacity, they grow to the count
# times PARTICLE_ARRAY_RESIZE_FACTOR (the exchange buffers grow by that factor
# too). The spare room holds the mover's open-outflow copies, and a split stops
# at capacity / PARTICLE_ARRAY_RESIZE_THRESHOLD.
set(PARTICLE_ARRAY_HEADROOM "1.3" CACHE STRING
    "Initial capacity of the device particle arrays, times the particle count (above 1)")
set(PARTICLE_ARRAY_RESIZE_THRESHOLD "1.2" CACHE STRING
    "The particle arrays grow when the particle count times this reaches their capacity (above 1)")
set(PARTICLE_ARRAY_RESIZE_FACTOR "1.3" CACHE STRING
    "Capacity of a grown particle array, times the particle count (above PARTICLE_ARRAY_RESIZE_THRESHOLD)")
foreach(opt PARTICLE_ARRAY_HEADROOM PARTICLE_ARRAY_RESIZE_THRESHOLD
            PARTICLE_ARRAY_RESIZE_FACTOR)
  if(NOT "${${opt}}" MATCHES "^[0-9]+(\\.[0-9]*)?$")
    message(FATAL_ERROR "${opt} must be a decimal number such as 1.5; got '${${opt}}'")
  endif()
endforeach()
# The spare room the mover finds is (headroom - 1) times the particle count
# before the first exchange, and more than (threshold - 1) times it after each
# one: at 1 there can be none, and a deck with an open-outflow face stops at
# the first copy. A factor not above the threshold would grow the arrays again
# at every exchange. The headroom is not tied to the threshold: below it, the
# arrays grow at the first exchange
if(NOT PARTICLE_ARRAY_HEADROOM GREATER 1 OR
   NOT PARTICLE_ARRAY_RESIZE_THRESHOLD GREATER 1 OR
   NOT PARTICLE_ARRAY_RESIZE_FACTOR GREATER PARTICLE_ARRAY_RESIZE_THRESHOLD)
  message(FATAL_ERROR
          "Need PARTICLE_ARRAY_HEADROOM > 1, PARTICLE_ARRAY_RESIZE_THRESHOLD > 1 and PARTICLE_ARRAY_RESIZE_FACTOR > PARTICLE_ARRAY_RESIZE_THRESHOLD; got ${PARTICLE_ARRAY_HEADROOM}, ${PARTICLE_ARRAY_RESIZE_THRESHOLD} and ${PARTICLE_ARRAY_RESIZE_FACTOR}")
endif()
# as constexpr values, for the library and the unit tests that compile its
# sources (hence a directory include, before any target)
set(IPIC3D_CONFIG_DIR "${CMAKE_BINARY_DIR}/config")
configure_file("${CMAKE_SOURCE_DIR}/cmake/ParticleArrayConfig.h.in"
               "${IPIC3D_CONFIG_DIR}/ParticleArrayConfig.h" @ONLY)
include_directories("${IPIC3D_CONFIG_DIR}")
option(USE_OPENMP "Use OpenMP in supported loops" ON) # must delete all cmake cache if you change this option
option(GPU_CYCLE_DIAGNOSTICS
       "Instrument one GPU timestep and the Maxwell RHS that consumes it"
       OFF)
set(GPU_DIAGNOSTIC_CYCLE "1" CACHE STRING
    "Producer cycle instrumented by GPU_CYCLE_DIAGNOSTICS (-1 means every cycle)")
option(BUILD_UTESTS "Build unit tests" OFF)
option(BUILD_PROFILE_KERNELS
       "Build the kernel profiles of share/profileKernels (needs BUILD_SHARED_LIBS=OFF)"
       OFF)

if(NOT "${GPU_DIAGNOSTIC_CYCLE}" MATCHES "^-?[0-9]+$")
  message(FATAL_ERROR
          "GPU_DIAGNOSTIC_CYCLE must be an integer; got '${GPU_DIAGNOSTIC_CYCLE}'")
endif()
if(GPU_DIAGNOSTIC_CYCLE LESS -1 OR GPU_DIAGNOSTIC_CYCLE GREATER 2147483646)
  message(FATAL_ERROR
          "GPU_DIAGNOSTIC_CYCLE must be -1 or in [0,2147483646]; got '${GPU_DIAGNOSTIC_CYCLE}'")
endif()

include(GNUInstallDirs)

# set directories
set(SOURCE_CODE_DIR src/ipic3d)
set(INCLUDE_CODE_DIR src/include)

# Format all project-owned C, C++, and CUDA sources without traversing build
# directories. CONFIGURE_DEPENDS makes CMake regenerate the list when source
# files are added or removed.
find_program(
  IPIC3D_CLANG_FORMAT
  NAMES clang-format clang-format-22
  DOC "clang-format executable used by the format target"
  )

set(
  IPIC3D_FORMAT_SOURCE_DIRS
  "${CMAKE_SOURCE_DIR}/src"
  "${CMAKE_SOURCE_DIR}/share"
  "${CMAKE_SOURCE_DIR}/inSituVisualization"
  "${CMAKE_SOURCE_DIR}/postprocessing_tools"
  )
set(IPIC3D_FORMAT_EXTENSIONS c cc cpp cxx h hh hpp cu cuh)
set(IPIC3D_FORMAT_PATTERNS)
foreach(format_dir IN LISTS IPIC3D_FORMAT_SOURCE_DIRS)
  foreach(format_ext IN LISTS IPIC3D_FORMAT_EXTENSIONS)
    list(APPEND IPIC3D_FORMAT_PATTERNS "${format_dir}/*.${format_ext}")
  endforeach()
endforeach()

file(
  GLOB_RECURSE
  IPIC3D_FORMAT_SOURCES
  CONFIGURE_DEPENDS
  LIST_DIRECTORIES false
  RELATIVE "${CMAKE_SOURCE_DIR}"
  ${IPIC3D_FORMAT_PATTERNS}
  )
list(
  FILTER IPIC3D_FORMAT_SOURCES
  EXCLUDE
  REGEX "(^|/)(\\.git|CMakeFiles|build[^/]*|thirdparty)(/|$)"
  )
list(SORT IPIC3D_FORMAT_SOURCES)
list(LENGTH IPIC3D_FORMAT_SOURCES IPIC3D_FORMAT_SOURCE_COUNT)

if(IPIC3D_CLANG_FORMAT)
  add_custom_target(
    format
    COMMAND "${IPIC3D_CLANG_FORMAT}" --style=file -i ${IPIC3D_FORMAT_SOURCES}
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    COMMENT "Formatting ${IPIC3D_FORMAT_SOURCE_COUNT} C/C++/CUDA source files"
    VERBATIM
    COMMAND_EXPAND_LISTS
    )

else()
  add_custom_target(
    format
    COMMAND "${CMAKE_COMMAND}" -E echo
            "clang-format was not found; set IPIC3D_CLANG_FORMAT to its executable"
    COMMAND "${CMAKE_COMMAND}" -E false
    VERBATIM
    )
endif()


# Find ParaView
if(USE_CATALYST)
  find_package(ParaView 5.7 REQUIRED)

  if (NOT TARGET ParaView::PythonCatalyst)
    message(STATUS
      "${CMAKE_PROJECT_NAME} requires ParaView to be built with Catalyst and "
      "Python support enabled. Please rebuild ParaView (or point to a "
      "different build of ParaView) with PARAVIEW_ENABLE_CATALYST and "
      "PARAVIEW_ENABLE_PYTHON set to TRUE")
  else()
    set(IPIC_CATALYST_DIR "${CMAKE_SOURCE_DIR}/inSituVisualization/catalyst")
    add_library(iPICAdaptor "${IPIC_CATALYST_DIR}/Adaptor.cxx")
    if (BUILD_SHARED_LIBS)
      install(TARGETS iPICAdaptor)
    endif()

    target_link_libraries(iPICAdaptor PRIVATE ParaView::PythonCatalyst VTK::CommonDataModel Python3::Python)
    target_include_directories( iPICAdaptor
      PRIVATE "${CMAKE_SOURCE_DIR}/${INCLUDE_CODE_DIR}"
      INTERFACE "${IPIC_CATALYST_DIR}"
      )
    target_compile_definitions(iPICAdaptor INTERFACE USE_CATALYST)

  endif()
endif()

# Find HDF5
if (USE_HDF5)
  find_package(HDF5 COMPONENTS C HL REQUIRED)


  if (NOT DEFINED HDF5_C_TARGET)
    message(STATUS "Creating a proper target for HDF5")
    #add_library(hdf5::hdf5 INTERFACE IMPORTED)
    set_target_properties(hdf5::hdf5 PROPERTIES
      INTERFACE_COMPILE_DEFINITIONS "${HDF5_C_DEFINITIONS}"
      INTERFACE_INCLUDE_DIRECTORIES "${HDF5_C_INCLUDE_DIRS}"
      INTERFACE_LINK_LIBRARIES "${HDF5_C_LIBRARIES}"
      )
    set(HDF5_C_TARGET hdf5::hdf5)
  endif()

  if (NOT DEFINED HDF5_C_HL_TARGET)
    message(STATUS "Creating a proper target for HDF5 HL")
    #add_library(hdf5::hdf5_hl INTERFACE IMPORTED)
    set_target_properties(hdf5::hdf5_hl PROPERTIES
      INTERFACE_LINK_LIBRARIES "hdf5::hdf5;${HDF5_C_HL_LIBRARIES}"
      )
    set(HDF5_C_HL_TARGET hdf5::hdf5_hl)
  endif()
endif()


# Find MPI and OpenMP
find_package(MPI REQUIRED COMPONENTS CXX)
if(USE_OPENMP)
find_package(OpenMP REQUIRED COMPONENTS CXX)
endif()

if (USE_ADIOS2)
  list(PREPEND CMAKE_PREFIX_PATH "${CMAKE_SOURCE_DIR}/thirdparty/adios2")
  find_package(ADIOS2 REQUIRED)
endif()

#
# Source file list
#
file(
  GLOB
  src_files
  ${SOURCE_CODE_DIR}/ConfigFile/src/*.cpp
  ${SOURCE_CODE_DIR}/PSKOutput3D/*.cpp
  ${SOURCE_CODE_DIR}/bc/*.cpp
  ${SOURCE_CODE_DIR}/communication/*.cpp
  ${SOURCE_CODE_DIR}/fields/*.cpp
  ${SOURCE_CODE_DIR}/grids/*.cpp
  ${SOURCE_CODE_DIR}/inputoutput/*.cpp
  ${SOURCE_CODE_DIR}/mathlib/*.cpp
  ${SOURCE_CODE_DIR}/particles/*.cpp
  ${SOURCE_CODE_DIR}/performances/*.cpp
  ${SOURCE_CODE_DIR}/solvers/*.cpp
  ${SOURCE_CODE_DIR}/utility/*.cpp
  ${SOURCE_CODE_DIR}/main/*.cpp
  mpidata/*.cpp
  processtopology/*.cpp
  )
# CUDA source files
file(GLOB cuda_src_files ${SOURCE_CODE_DIR}/cudaKernel/*.cu ${SOURCE_CODE_DIR}/main/*.cu)
if(NOT GPU_CYCLE_DIAGNOSTICS)
  # Keep even the empty diagnostic CUDA translation unit out of production
  # builds when tracing is disabled.
  list(FILTER cuda_src_files EXCLUDE REGEX "/GPUCycleDiagnostics\\.cu$")
endif()
if(BENCHMARK_MODE LESS 2)
  file(GLOB data_analysis_src_files ${SOURCE_CODE_DIR}/dataAnalysis/*.cu)
  list(APPEND cuda_src_files ${data_analysis_src_files})
endif()

if(HIP_ON)
  set_source_files_properties(${cuda_src_files} PROPERTIES LANGUAGE HIP)
endif()

list(APPEND src_files ${cuda_src_files})

add_library( iPIC3Dlib ${src_files} )

# Define the numeric mode for every library source and propagate the identical
# value to consumers such as the iPIC3D executable.
target_compile_definitions(iPIC3Dlib PUBLIC BENCHMARK_MODE=${BENCHMARK_MODE})


if(HIP_ON)
  find_package(HIP REQUIRED)
  enable_language(HIP)
  message(STATUS "Using HIP environment.")
  set(DEVICE_LANGUAGE HIP)
  set(DEVICE_COMPILER hipcc)
  target_link_libraries(iPIC3Dlib PRIVATE hip::device)
  # PUBLIC: the headers of the library include the HIP headers, so what links
  # it (the iPIC3D executable) needs their include path and platform macro.
  target_link_libraries(iPIC3Dlib PUBLIC hip::host)

  # On Cray systems the MPI wrapper (CC) handles MPI includes implicitly,
  # but HIP files are compiled with amdclang++ which needs explicit paths.
  if(NOT MPI_CXX_INCLUDE_DIRS AND DEFINED ENV{CRAY_MPICH_DIR})
    set(MPI_CXX_INCLUDE_DIRS "$ENV{CRAY_MPICH_DIR}/include")
    message(STATUS "HIP: Using Cray MPICH include dir: ${MPI_CXX_INCLUDE_DIRS}")
  endif()
  if(MPI_CXX_INCLUDE_DIRS)
    target_include_directories(iPIC3Dlib PUBLIC ${MPI_CXX_INCLUDE_DIRS})
  endif()

  target_compile_options(iPIC3Dlib PUBLIC -fgpu-rdc)
  # PRIVATE: HIP RDC linking is resolved inside the shared library;
  # leaking --hip-link to the CXX executable causes the Cray wrapper
  # to inject GPU offload registration code we don't want.
  target_link_options(iPIC3Dlib PRIVATE -fgpu-rdc --hip-link)

  set_property(TARGET iPIC3Dlib PROPERTY HIP_ARCHITECTURES ${HIP_ARCH})
else()
  enable_language(CUDA)

  if(CUDA_ARCH LESS 75)
    message(FATAL_ERROR "CUDA_ARCH=${CUDA_ARCH} is too low. Minimum 75 is required.")
  endif()

  set_target_properties(iPIC3Dlib PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
  set_property(TARGET iPIC3Dlib PROPERTY CUDA_ARCHITECTURES ${CUDA_ARCH})
  set_property(TARGET iPIC3Dlib PROPERTY CUDA_STANDARD 17)
  set_property(TARGET iPIC3Dlib PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)
  set_property(TARGET iPIC3Dlib PROPERTY LINK_OPTIONS "$<$<NOT:$<LINK_LANG_AND_ID:CXX,NVHPC>>:-fno-lto>")

  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
endif()

# PUBLIC: the executable opens profiler regions too (iPIC3D.cpp)
include("${CMAKE_SOURCE_DIR}/cmake/Profiling.cmake")
target_link_libraries(iPIC3Dlib PUBLIC ipic3d_profiling)

set(include_path ${INCLUDE_CODE_DIR})
# CUDA header files
list(APPEND include_path ${INCLUDE_CODE_DIR}/CUDA)
list(APPEND include_path ${INCLUDE_CODE_DIR}/dataAnalysis)
list(APPEND include_path ${INCLUDE_CODE_DIR}/dataAnalysis/GMM)
list(APPEND include_path ${INCLUDE_CODE_DIR}/dataAnalysis/Histogram)
if(NOT HIP_ON)
  list(APPEND include_path ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
else()
  list(APPEND include_path ${INCLUDE_CODE_DIR}/hip)
endif()

target_include_directories(
  iPIC3Dlib
  PUBLIC ${include_path}
  )

if(TARGET iPICAdaptor)
  # The adaptor includes the field containers and therefore needs the same
  # project/GPU headers even though its own source is ordinary C++.
  target_include_directories(iPICAdaptor PRIVATE ${include_path})
  target_link_libraries(iPICAdaptor PRIVATE MPI::MPI_CXX)
endif()

#
# Link external libraries
#
# The HDF5 C library by name: the code calls it, and the high-level target does
# not always pass it on. Without it the library has undefined HDF5 symbols,
# which a linker that checks them (lld) rejects when it links the executable.
set(linkLibraries MPI::MPI_CXX ${HDF5_C_HL_TARGET} ${HDF5_C_TARGET})

if(USE_OPENMP)
    list(APPEND linkLibraries OpenMP::OpenMP_CXX)
endif()

if (USE_CATALYST)
    list(APPEND linkLibraries iPICAdaptor)
endif()

if (USE_ADIOS2)
    list(APPEND linkLibraries adios2::cxx_mpi)
endif()

target_link_libraries(
    iPIC3Dlib
    PUBLIC ${linkLibraries}
)



#
# Macro definitions
#
if(USE_BATSRUS)
  target_compile_definitions(iPIC3Dlib PUBLIC BATSRUS)
  message(" WARNING: BATSRUS flag is active.")
else()
  message(" INFO: BATSRUS is not active.")
endif()

if(NOT USE_HDF5)
  target_compile_definitions(iPIC3Dlib PUBLIC NO_HDF5)
endif()

if(USE_PHDF5)
  if(NOT USE_HDF5)
    message(FATAL_ERROR "USE_PHDF5 requires USE_HDF5=ON")
  endif()
  target_compile_definitions(iPIC3Dlib PUBLIC PHDF5)
  message(STATUS "Parallel HDF5 output enabled")
endif()

if (BUILD_SHARED_LIBS)
  install(TARGETS iPIC3Dlib)
endif()


if(HIP_ON)
target_compile_definitions(iPIC3Dlib PUBLIC HIPIFLY)
endif()

if(USE_ADIOS2)
  target_compile_definitions(iPIC3Dlib PUBLIC USE_ADIOS2)
endif()

if(GPU_CYCLE_DIAGNOSTICS)
  target_compile_definitions(
    iPIC3Dlib PUBLIC
    IPIC3D_GPU_CYCLE_DIAGNOSTICS=1
    IPIC3D_GPU_DIAGNOSTIC_CYCLE=${GPU_DIAGNOSTIC_CYCLE})
  message(STATUS
          "GPU cycle diagnostics enabled for producer cycle ${GPU_DIAGNOSTIC_CYCLE}")
endif()

#
# Build identity (git commit, uncommitted changes, options, compilers), written
# to the run log, SimulationData.txt, restart metadata and output files. The
# header is regenerated before every build; see cmake/GenerateBuildInfo.cmake.
#
set(IPIC3D_BUILD_INFO_DIR "${CMAKE_BINARY_DIR}/generated")
set(IPIC3D_BUILD_INFO_HEADER "${IPIC3D_BUILD_INFO_DIR}/ipic3d_build_info.h")
if(HIP_ON)
  set(ipic3d_device_option "HIP_ARCH=${HIP_ARCH}")
  set(ipic3d_device_compiler
      "HIP ${CMAKE_HIP_COMPILER_ID} ${CMAKE_HIP_COMPILER_VERSION}")
else()
  set(ipic3d_device_option "CUDA_ARCH=${CUDA_ARCH}")
  set(ipic3d_device_compiler
      "CUDA ${CMAKE_CUDA_COMPILER_ID} ${CMAKE_CUDA_COMPILER_VERSION}")
endif()
set(ipic3d_build_options "${ipic3d_device_option}")
foreach(opt BENCHMARK_MODE USE_OPENMP USE_HDF5
            USE_PHDF5 USE_ADIOS2 USE_CATALYST USE_BATSRUS PROFILING CRAYPAT
            TIME_TASKS TIME_RANKS GPU_CYCLE_DIAGNOSTICS PARTICLE_ARRAY_HEADROOM
            PARTICLE_ARRAY_RESIZE_THRESHOLD PARTICLE_ARRAY_RESIZE_FACTOR)
  string(APPEND ipic3d_build_options " ${opt}=${${opt}}")
endforeach()
set(ipic3d_build_info_args
    "-DSOURCE_DIR=${CMAKE_SOURCE_DIR}"
    "-DBINARY_DIR=${CMAKE_BINARY_DIR}"
    "-DOUTPUT=${IPIC3D_BUILD_INFO_HEADER}"
    "-DBUILD_TYPE=${CMAKE_BUILD_TYPE}"
    "-DBUILD_OPTIONS=${ipic3d_build_options}"
    "-DCOMPILERS=CXX ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}, ${ipic3d_device_compiler}")
file(MAKE_DIRECTORY "${IPIC3D_BUILD_INFO_DIR}")
execute_process(
  COMMAND "${CMAKE_COMMAND}" ${ipic3d_build_info_args}
          -P "${CMAKE_SOURCE_DIR}/cmake/GenerateBuildInfo.cmake")
add_custom_target(
  ipic3d_build_info ALL
  COMMAND "${CMAKE_COMMAND}" ${ipic3d_build_info_args}
          -P "${CMAKE_SOURCE_DIR}/cmake/GenerateBuildInfo.cmake"
  BYPRODUCTS "${IPIC3D_BUILD_INFO_HEADER}"
  COMMENT "Recording the iPIC3D build identity"
  VERBATIM)
add_dependencies(iPIC3Dlib ipic3d_build_info)
target_include_directories(iPIC3Dlib PRIVATE "${IPIC3D_BUILD_INFO_DIR}")


#
# Executable declaration
#

# Particle solver
add_executable(
  iPIC3D
  ${SOURCE_CODE_DIR}/iPIC3D.cpp
  )

target_link_libraries(
  iPIC3D
  iPIC3Dlib
  )


## to save the executable in the folder where the CMakeLists.txt file is, i.e. CMAKE_CURRENT_SOURCE_DIR
set_target_properties(iPIC3D PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

## debug releases have a _d appended to the executable
set_target_properties(iPIC3D PROPERTIES DEBUG_POSTFIX "_d")

# Here we do the RPATH stuff so the exe is relocatable.
# Make it a function to avoid variables leaking.
function(add_install_libdir_to_rpath tgt)
  if(BUILD_SHARED_LIBS)
    get_target_property(install_rpaths ${tgt} INSTALL_RPATH)
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
      list(APPEND install_rpaths "\$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
    endif()
    if (CMAKE_SYSTEM_NAME STREQUAL "Darwin")
      list(APPEND install_rpaths "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
    endif()
    list(REMOVE_DUPLICATES install_rpaths)
    set_target_properties(${tgt}
      PROPERTIES INSTALL_RPATH "${install_rpaths}"
      )
  endif()
endfunction()
add_install_libdir_to_rpath(iPIC3D)

install(TARGETS iPIC3D)

if(BUILD_UTESTS)
  enable_testing()
  add_subdirectory(src/unitTest/reduction)
  add_subdirectory(src/unitTest/histogram)
  add_subdirectory(src/unitTest/planet)
  add_subdirectory(src/unitTest/gpu_maxwell_solver)
  add_subdirectory(src/unitTest/halo_communication)
  add_subdirectory(src/unitTest/divb_cleaning)
  add_subdirectory(src/unitTest/field_rows)
  add_subdirectory(src/unitTest/mover_walls)
  add_subdirectory(src/unitTest/particle_control)
  add_subdirectory(src/unitTest/particle_output_select)
  add_subdirectory(src/unitTest/gmm)
  add_subdirectory(src/unitTest/thread_errors)
  add_subdirectory(src/unitTest/analysis_records)
  add_subdirectory(src/unitTest/async_output)
  add_subdirectory(src/unitTest/probes_host)
  add_subdirectory(src/unitTest/probes)
  # the runs read the outputs, which the benchmark modes do not write
  if(BENCHMARK_MODE EQUAL 0)
    add_subdirectory(src/unitTest/solver_runs)
  endif()
  if(USE_HDF5)
    add_subdirectory(src/unitTest/restart_output_files)
  endif()
endif()

add_subdirectory(share/inputfiles)

if(BUILD_PROFILE_KERNELS)
  add_subdirectory(share/profileKernels)
endif()

message(STATUS "")
message(STATUS "========== iPIC3D Configuration ==========")
message("Which system am I compiling for:")
message("MYHOSTNAME is ${myhostname}")
message(STATUS "  Site config                 : ${SITE}  (cmake/sites/${SITE}.cmake)")
message(STATUS "  Build type                  : ${CMAKE_BUILD_TYPE}")
message(STATUS "  Shared libraries            : ${BUILD_SHARED_LIBS}  (ON=shared, OFF=static)")
message(STATUS "  System processor            : ${CMAKE_SYSTEM_PROCESSOR}")
message(STATUS "  Compiler & compiler flags   :")
message(STATUS "  CMAKE_CXX_COMPILER          : ${CMAKE_CXX_COMPILER}")
message(STATUS "  CMAKE_CXX_FLAGS             : ${CMAKE_CXX_FLAGS}")
message(STATUS "  MPI_LIBRARIES               : ${MPI_LIBRARIES}")
if(HIP_ON)
message(STATUS "  GPU backend                 : HIP  (arch=${HIP_ARCH})")
else()
  message(STATUS "  GPU backend                 : CUDA  (arch=sm_${CUDA_ARCH})")
endif()
message(STATUS "  GPU cycle diagnostics       : ${GPU_CYCLE_DIAGNOSTICS}  (producer cycle=${GPU_DIAGNOSTIC_CYCLE})")
message(STATUS "  HDF5 output                 : ${USE_HDF5}")
message(STATUS "  HDF5_INCLUDE_DIRS           : ${HDF5_INCLUDE_DIRS}")
message(STATUS "  HDF5_LIBRARIES              : ${HDF5_LIBRARIES}")
message(STATUS "  HDF5_HL_LIBRARIES           : ${HDF5_HL_LIBRARIES}")
message(STATUS "  Parallel HDF5               : ${USE_PHDF5}  (requires HDF5+MPI; disabled if USE_HDF5=OFF)")
message(STATUS "  ADIOS2 output               : ${USE_ADIOS2} (disabled if USE_ADIOS2=OFF)")
message(STATUS "  OpenMP                      : ${USE_OPENMP} ")
message(STATUS "  Catalyst (in-situ)          : ${USE_CATALYST}")
message(STATUS "  BATSRUS coupling            : ${USE_BATSRUS}")
message(STATUS "  Profiler ranges             : ${PROFILING}  (${IPIC3D_PROFILER_BACKEND})")
message(STATUS "  CrayPat steady-state window : ${CRAYPAT}")
message(STATUS "  Stage timers                : ${TIME_TASKS}")
message(STATUS "  Per-rank timing reports     : ${TIME_RANKS}")
message(STATUS "  Benchmark mode              : ${BENCHMARK_MODE}  (0=normal, 1=no output + stage timers, 2=no output/analysis/heat flux/ranges/CrayPat + stage timers)")
message(STATUS "  Particle arrays             : ${PARTICLE_ARRAY_HEADROOM} x count, grown to ${PARTICLE_ARRAY_RESIZE_FACTOR} x count when ${PARTICLE_ARRAY_RESIZE_THRESHOLD} x count reaches the capacity")
message(STATUS "  Unit tests                  : ${BUILD_UTESTS}")
message(STATUS "  Kernel profiles             : ${BUILD_PROFILE_KERNELS}")
message(STATUS "==========================================")
message(STATUS "")
