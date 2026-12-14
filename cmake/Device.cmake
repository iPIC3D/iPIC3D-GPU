# Shared by the application and standalone GPU tests.
include_guard(DIRECTORY)

# Only the selected backend owns an architecture cache entry.
# Legacy HIP_ON still works when no architecture is supplied.
if(DEFINED HIP_ARCH AND NOT DEFINED HIP_ON)
  set(HIP_ON ON)
endif()
if((HIP_ON AND DEFINED CUDA_ARCH) OR (NOT HIP_ON AND DEFINED HIP_ARCH))
  message(FATAL_ERROR
    "Choose only HIP_ARCH or CUDA_ARCH and omit the legacy HIP_ON switch. "
    "Clear the inactive architecture in older "
    "build directories using -UCUDA_ARCH or -UHIP_ARCH.")
endif()

# Keep CMake and ROCm in sync even when a build directory is reconfigured.
function(ipic3d_derive_arch selector)
  set(arch "${${selector}}")
  foreach(key IN LISTS ARGN)
    get_property(kind CACHE "${key}" PROPERTY TYPE)
    if(DEFINED ${key} AND NOT kind STREQUAL "INTERNAL" AND
       NOT "${${key}}" STREQUAL "${arch}")
      message(WARNING "Ignoring ${key}=${${key}}. Using ${selector}=${arch}.")
    endif()
    set(${key} "${arch}" CACHE INTERNAL "Derived from ${selector}" FORCE)
    if(NOT "${${key}}" STREQUAL "${arch}")
      message(FATAL_ERROR "A toolchain setting for ${key} conflicts with ${selector}=${arch}")
    endif()
  endforeach()
endfunction()

get_filename_component(IPIC3D_SRC "${CMAKE_CURRENT_LIST_DIR}/../src" ABSOLUTE)
set(IPIC3D_HEADERS "${IPIC3D_SRC}/include")
if(HIP_ON)
  set(HIP_ARCH "gfx90a" CACHE STRING "HIP wave64 architecture (e.g. gfx90a, gfx942)")
  if(NOT HIP_ARCH MATCHES "^gfx[0-9][0-9a-f]*(:[a-z0-9]+[+-])*$")
    message(FATAL_ERROR "Expected one HIP_ARCH such as gfx90a or gfx942")
  endif()
  # ROCm caches GPU_BUILD_TARGETS independently of GPU_TARGETS.
  ipic3d_derive_arch(HIP_ARCH CMAKE_HIP_ARCHITECTURES GPU_TARGETS GPU_BUILD_TARGETS)
  enable_language(HIP)
  find_package(hip CONFIG REQUIRED HINTS "${CMAKE_HIP_COMPILER_ROCM_ROOT}")
  set(IPIC3D_DEVICE_INCLUDES "${IPIC3D_HEADERS}/hip")
else()
  set(CUDA_ARCH "75" CACHE STRING "CUDA compute capability (minimum 75)")
  if(NOT CUDA_ARCH MATCHES "^[1-9][0-9]+[af]?$" OR CUDA_ARCH LESS 75)
    message(FATAL_ERROR "Expected one CUDA_ARCH of at least 75")
  endif()
  ipic3d_derive_arch(CUDA_ARCH CMAKE_CUDA_ARCHITECTURES)
  enable_language(CUDA)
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
    # C++ consumers of solver headers also need the HIP platform and headers.
    target_compile_definitions(${target} PUBLIC HIPIFLY)
    target_link_libraries(${target} PUBLIC hip::host)
    if("RDC" IN_LIST ARGN)
      target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:HIP>:-fgpu-rdc>")
      # The final binary owns the device link. Archives pass it to their consumers.
      get_target_property(kind ${target} TYPE)
      if(kind STREQUAL "STATIC_LIBRARY" OR kind STREQUAL "OBJECT_LIBRARY")
        set(scope INTERFACE)
      else()
        set(scope PRIVATE)
      endif()
      target_link_options(${target} ${scope} -fgpu-rdc --hip-link)
    endif()
  else()
    set_target_properties(${target} PROPERTIES CUDA_STANDARD 17
                          CUDA_STANDARD_REQUIRED ON)
    if("RDC" IN_LIST ARGN)
      set_target_properties(${target} PROPERTIES CUDA_SEPARABLE_COMPILATION ON
                            INTERPROCEDURAL_OPTIMIZATION OFF)
      target_link_options(${target} PRIVATE "$<$<NOT:$<LINK_LANG_AND_ID:CXX,NVHPC>>:-fno-lto>")
    endif()
  endif()
endfunction()
