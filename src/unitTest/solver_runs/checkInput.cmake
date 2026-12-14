# Each assignment overrides the shipped value. No GPU or output files are
# needed. Both ranks must terminate and only rank zero should report errors.
file(READ "${DECK}" base)
set(deck "${CMAKE_CURRENT_BINARY_DIR}/solver_input.inp")
function(check_input overrides expected_status)
  file(WRITE "${deck}" "${base}\n${overrides}\n")
  execute_process(COMMAND sh "${LAUNCH}" 2 "${EXE}" --check "${deck}"
                  OUTPUT_VARIABLE log ERROR_VARIABLE log
                  RESULT_VARIABLE result TIMEOUT 30)
  if(NOT result STREQUAL "${expected_status}")
    message(FATAL_ERROR "${overrides} returned ${result}\n${log}")
  endif()
  if(expected_status)
    list(APPEND ARGN "ERROR: in input file")
  endif()
  foreach(pattern IN LISTS ARGN)
    string(REGEX MATCHALL "${pattern}" matches "${log}")
    list(LENGTH matches count)
    if(NOT count EQUAL 1)
      message(FATAL_ERROR "${overrides} expected one '${pattern}', got ${count}\n${log}")
    endif()
  endforeach()
endfunction()

check_input("ncycles = 7.5" 1 "ncycles needs one integer")
check_input("dt = bad" 1 "dt needs one finite number")
check_input("dt = 0" 1 "dt must be positive")
check_input("ncycles = -1" 1 "ncycles must be nonnegative")
check_input("npcelx = 4 4 4 4.5" 1 "npcelx needs 4 values")
check_input("ParticlesOutputSpecies =" 1 "ParticlesOutputSpecies needs one number")
check_input("MovingProbeOutputCycle = 2.5" 1 "MovingProbeOutputCycle needs one integer")
check_input("StationaryProbeOutputCycle = 1\nStationaryProbeAverageCells = 1 2" 1
            "StationaryProbeAverageCells needs one number, or three")
check_input("SmoothNiter = -1" 1 "SmoothNiter must be nonnegative")
check_input("HaloOverlap = 2" 1 "HaloOverlap must be 0 or 1")
check_input("PoissonCorrection = yes\nPoissonCorrectionCycle = 1.5" 1
            "PoissonCorrectionCycle needs one integer")
check_input("divBCorrection = yes\ndivBCorrectionCycle = 0" 1
            "divBCorrectionCycle must be at least 1")
check_input("ncycles = 0\nSmooth = 0.5\nSmoothNiter = 0\nParticleMerging = flase\nPoissonCorrection = YES\ndivBCorrection = 1" 0
            "Smoothing +: off" "Unrecognised ParticleMerging = 'flase'"
            "Unrecognised PoissonCorrection = 'YES'" "Unrecognised divBCorrection = '1'"
            "merging on" "correction +: no" "cleaning +: no" "Input check passed")
# Rank 0 has 256 or 257 guarded x cells. At 509 the last rank still fits.
set(grid "npcelx = 1 1 1 1\nnpcely = 1 1 1 1\nnpcelz = 1 1 1 1\nSortingCycle = 0\nRestartOutputCycle = 0")
set(limit "${grid}\nnyc = 252\nnzc = 252")
set(large "${limit}\nnxc = 509")
check_input("${limit}\nnxc = 508\nSortingCycle = 1" 0 "Input check passed")
check_input("${large}\nSortingCycle = 1" 1 "limit 4194304")
check_input("${large}" 0 "Input check passed")
check_input("${grid}\nnxc = 2600\nnyc = 2600\nnzc = 2600" 1 "local node count")
check_input("${grid}\nnxc = 1788\nnyc = 1788\nnzc = 1788" 1 "Maxwell Krylov length")
check_input("${grid}\nnxc = 1504\nnyc = 1504\nnzc = 1504" 0 "Input check passed")
check_input("${grid}\nnxc = 320\nnyc = 320\nnzc = 320\nVelocityHistogram = 1\nVelocityHistogramMacrocells = 1\nMacrocellNx = 16\nMacrocellNy = 16\nMacrocellNz = 16" 1 "limit 4194304")
if(HDF5 OR ADIOS2)
  check_input("${large}\nncycles = 0\nRestartOutputCycle = 1\nCallFinalize = 1" 1 "limit 4194304")
  check_input("${large}\nncycles = 0\nRestartOutputCycle = 1\nCallFinalize = 0" 0 "Input check passed")
  set(cap "${large}\nParticlesOutputCycle = 1\nParticlesOutputMaxPerCell = 1")
  check_input("${cap}" 1 "limit 4194304")
  check_input("${cap}\nParticlesOutputTrackedFraction = 0.5" 0 "Input check passed")
endif()
file(REMOVE "${deck}")
