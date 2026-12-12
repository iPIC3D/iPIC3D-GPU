include_guard(DIRECTORY)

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
# Both solver builds and particle kernel tests include this generated header.
set(IPIC3D_CONFIG_DIR "${CMAKE_BINARY_DIR}/config")
configure_file("${CMAKE_CURRENT_LIST_DIR}/ParticleArrayConfig.h.in"
               "${IPIC3D_CONFIG_DIR}/ParticleArrayConfig.h" @ONLY)
include_directories("${IPIC3D_CONFIG_DIR}")
