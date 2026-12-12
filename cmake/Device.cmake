# Shared by the application and standalone GPU tests.
include_guard(DIRECTORY)

option(HIP_ON "Compile GPU sources with HIP" OFF)
set(CUDA_ARCH "75" CACHE STRING "CUDA compute capability to compile for (minimum 75)")
set(HIP_ARCH "gfx90a" CACHE STRING "HIP wave64 architecture (e.g. gfx90a, gfx942)")

get_filename_component(IPIC3D_SRC "${CMAKE_CURRENT_LIST_DIR}/../src" ABSOLUTE)
set(IPIC3D_HEADERS "${IPIC3D_SRC}/include")
if(HIP_ON)
  find_package(HIP REQUIRED)
  enable_language(HIP)
  set(IPIC3D_DEVICE_INCLUDES "${IPIC3D_HEADERS}/hip")
else()
  enable_language(CUDA)
  if(CUDA_ARCH LESS 75)
    message(FATAL_ERROR "CUDA_ARCH=${CUDA_ARCH} is too low. Minimum 75 is required.")
  endif()
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
  set(IPIC3D_DEVICE_INCLUDES ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
endif()

set(IPIC3D_SOLVER_INCLUDES
    "${IPIC3D_HEADERS}" "${IPIC3D_HEADERS}/CUDA"
    "${IPIC3D_HEADERS}/dataAnalysis" "${IPIC3D_HEADERS}/dataAnalysis/GMM"
    "${IPIC3D_HEADERS}/dataAnalysis/Histogram" ${IPIC3D_DEVICE_INCLUDES})

# RDC enables relocatable device code for targets that link device functions
# across translation units. Each executable still performs its own device link.
function(ipic3d_configure_gpu target)
  if(HIP_ON)
    get_target_property(sources ${target} SOURCES)
    list(FILTER sources INCLUDE REGEX "[.]cu$")
    set_source_files_properties(${sources} PROPERTIES LANGUAGE HIP)
    set_property(TARGET ${target} PROPERTY HIP_ARCHITECTURES "${HIP_ARCH}")
    # C++ consumers of solver headers also need the HIP platform and headers.
    target_compile_definitions(${target} PUBLIC HIPIFLY)
    target_link_libraries(${target} PRIVATE hip::device PUBLIC hip::host)
    if("RDC" IN_LIST ARGN)
      target_compile_options(${target} PUBLIC -fgpu-rdc)
      # Keep device linking off host-only consumers of the shared library.
      target_link_options(${target} PRIVATE -fgpu-rdc --hip-link)
    endif()
  else()
    set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES "${CUDA_ARCH}"
                          CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    if("RDC" IN_LIST ARGN)
      set_target_properties(${target} PROPERTIES CUDA_SEPARABLE_COMPILATION ON
                            INTERPROCEDURAL_OPTIMIZATION OFF)
      target_link_options(${target} PRIVATE "$<$<NOT:$<LINK_LANG_AND_ID:CXX,NVHPC>>:-fno-lto>")
    endif()
  endif()
endfunction()
