# Common source inventory. The application selects its analysis and
# diagnostics sources according to the build options. Tests use the full list.
include_guard(DIRECTORY)

set(solver "${IPIC3D_SRC}/ipic3d")
file(GLOB IPIC3D_SOLVER_CXX_SOURCES CONFIGURE_DEPENDS
     "${solver}/ConfigFile/src/*.cpp" "${solver}/PSKOutput3D/*.cpp"
     "${solver}/bc/*.cpp" "${solver}/communication/*.cpp"
     "${solver}/fields/*.cpp" "${solver}/grids/*.cpp"
     "${solver}/inputoutput/*.cpp" "${solver}/mathlib/*.cpp"
     "${solver}/particles/*.cpp" "${solver}/performances/*.cpp"
     "${solver}/solvers/*.cpp" "${solver}/utility/*.cpp" "${solver}/main/*.cpp")
file(GLOB IPIC3D_SOLVER_GPU_SOURCES CONFIGURE_DEPENDS
     "${solver}/cudaKernel/*.cu" "${solver}/main/*.cu")
file(GLOB IPIC3D_ANALYSIS_SOURCES CONFIGURE_DEPENDS "${solver}/dataAnalysis/*.cu")
unset(solver)
