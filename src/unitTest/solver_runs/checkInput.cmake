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

# CTest exercises the solver interval, two kinds of invalid lists, paired
# species and a valid deck with legacy warnings. Each one needs two ranks.
set(cheb "SolverType = Chebyshev")
check_input("${cheb}\nChebyshevEigMin = 0\nChebyshevEigMax = 0.5" 1 "invalid Chebyshev interval")
check_input("npcelx = 4 4 4 4.5" 1 "npcelx needs 4 values")
check_input("SimulationName = ../old/run" 1 "SimulationName must be a nonempty filename prefix")
# GCC 11's libstdc++ rejects this subnormal while parsing the qom list,
# before the solver can check its reciprocal.
check_input("qom = -64 1 -64 1e-310" 1 "finite reciprocal|qom needs 4 values")
set(empty "npcelx = 4 4 0 0\nrhoINIT = 1 1 0 0")
set(exo "${empty}\nAddExosphereInjection = 1\nns_solar_wind = 2\nns_planetary = 2
Planet_radius = 1\nRmaxExosphereInjection = 2\nNeutralSurfaceDensity = 1 1
ExosphericScaleHeight = 1 1\nMacroParticleWeightRatio = 1 1\nPhotoionizationFrequency = 1 1")
check_input("${exo}\nNeutralSurfaceDensity = 1 2" 1 "must match for paired species")
check_input("ncycles = 0\nSmooth = 0.5\nSmoothNiter = 0\nParticleMerging = flase\nPoissonCorrection = YES\ndivBCorrection = 1" 0
            "Smoothing +: off" "Unrecognised ParticleMerging = 'flase'"
            "Unrecognised PoissonCorrection = 'YES'" "Unrecognised divBCorrection = '1'"
            "merging on" "correction +: no" "cleaning +: no" "Input check passed")

if(SMOKE)
  file(REMOVE "${deck}")
  return()
endif()

check_input("${cheb}\nChebyshevMaxIter = 0" 1 "ChebyshevMaxIter must be at least 1")
check_input("${cheb}\nChebyshevEigMin = 1\nChebyshevEigMax = 1" 0 "Input check passed")
check_input("${cheb}\nChebyshevEigMax = 0\nBlockJacobiSweeps = 0" 0 "Input check passed")
set(jacobi "SolverType = FGMRESBlockJacobi")
check_input("${jacobi}\nBlockJacobiSweeps = 0" 1 "BlockJacobiSweeps must be at least 1")
check_input("${jacobi}\nBlockJacobiSweeps = 1\nBlockJacobiOmega = 0" 1 "BlockJacobiOmega must be nonzero")
check_input("${jacobi}\nBlockJacobiSweeps = 2\nBlockJacobiOmega = 0" 0 "Input check passed")
check_input("SolverType = GMRES\nChebyshevMaxIter = -1\nBlockJacobiSweeps = 0" 0 "Input check passed")
check_input("ncycles = 7.5" 1 "ncycles needs one integer")
check_input("dt = bad" 1 "dt needs one finite number")
check_input("dt = 0" 1 "dt must be positive")
check_input("ncycles = -1" 1 "ncycles must be nonnegative")
check_input("${empty}\nqom = -64 1 -0 1" 1 "species 2 needs nonzero qom")
check_input("AddExosphereInjection = 2" 1 "AddExosphereInjection must be 0 or 1")
check_input("MaxExosphereParticlesPerSpecies = -2" 1 "MaxExosphereParticlesPerSpecies must be nonnegative")
check_input("${exo}\nRmaxExosphereInjection = 1" 1 "Planet_radius < RmaxExosphereInjection")
check_input("${exo}\nLx = -1\nLy = -1" 1 "positive grid spacings")
check_input("${exo}\nExosphericScaleHeight = 0 0" 1 "positive for active species")
check_input("${exo}\nMacroParticleWeightRatio = 0 0" 1 "positive for active species")
check_input("${exo}\nPhotoionizationFrequency = -1 -1" 1 "nonnegative for species")
check_input("${exo}\nqom = -64 1 1 1" 1 "opposite qom signs")
check_input("${exo}\nNeutralSurfaceDensity = 1e12 1e12" 1 "exceeds the particle count range")
check_input("${exo}\nNeutralSurfaceDensity = 1e308 1e308\nMaxExosphereParticlesPerSpecies = 1" 1
            "peak rate must be positive and finite")
check_input("${exo}\nPhotoionizationFrequency = 0 0" 0 "Input check passed"
            "Species 2 [(]neutral 0[)]" "Species 3 [(]neutral 0[)]")
check_input("${exo}\nns_solar_wind = 3\nns_planetary = 1\nNeutralSurfaceDensity = 1
ExosphericScaleHeight = 1\nMacroParticleWeightRatio = 1\nPhotoionizationFrequency = 1" 0
            "Input check passed")
check_input("${exo}\nns_solar_wind = 1\nns_planetary = 3\nNeutralSurfaceDensity = 1 1 1
ExosphericScaleHeight = 1 1 1\nMacroParticleWeightRatio = 1 1 1\nPhotoionizationFrequency = 1 1 1" 1
            "one species or adjacent pairs")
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
set(histogram "${grid}\nnxc = 320\nnyc = 320\nnzc = 320\nVelocityHistogram = 1\nVelocityHistogramMacrocells = 1\nMacrocellNx = 16\nMacrocellNy = 16\nMacrocellNz = 16")
check_input("${histogram}" 1 "limit 4194304")
check_input("${histogram}\nnpcelx = 0 1 1 1\nrhoINIT = 0 1 0.1 0.1\nVelocityHistGMMSpecies = 1 0 0 0" 0
            "population-dependent sort" "Input check passed")
if(HDF5 OR ADIOS2)
  check_input("${large}\nncycles = 0\nRestartOutputCycle = 1\nCallFinalize = 1" 1 "limit 4194304")
  check_input("${large}\nncycles = 0\nRestartOutputCycle = 1\nCallFinalize = 0" 0 "Input check passed")
  set(cap "${large}\nParticlesOutputCycle = 1\nParticlesOutputMaxPerCell = 1")
  check_input("${cap}" 1 "limit 4194304")
  check_input("${cap}\nParticlesOutputTrackedFraction = 0.5" 0 "Input check passed")
endif()
file(REMOVE "${deck}")
