#include "outputHostTest.h"
#include "OutputBackend.h"
#include "OutputTagConfig.h"
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {
int failures = 0;

void testOutputTags() {
  const auto current = parseOutputTags("", "J_tot", 4);
  int vectors = 0, scalars = 0;
  current.forEach(
      [&](OutputVariable v) { ++(v.isVector() ? vectors : scalars); });
  check(vectors == 1 && scalars == 0, "total current needs only a vector slot");
  const auto gpu = fieldOutputArraysOf(current);
  check(gpu.J && !gpu.speciesJ,
        "a current total alone copies only the GPU total");
  check(parseFieldBackend("shdf5") == FieldBackend::SHDF5 &&
            parseFieldBackend("phdf5") == FieldBackend::PARALLEL_HDF5 &&
            parseFieldBackend("pvtk") == FieldBackend::PVTK &&
            parseFieldBackend("nbcvtk") == FieldBackend::NBCVTK &&
            parseFieldBackend("adios2") == FieldBackend::NONE,
        "field backend names exclude particle-only writers");
  const auto& [bp, h5] = kFileBackends;
  check(bp.backend == FileBackend::ADIOS2 && h5.backend == FileBackend::SHDF5 &&
            bp.rankFileName(7) == "restart_7.bp" &&
            h5.rankFileName(7) == "restart7.hdf" &&
            std::string_view(h5.input) == "shdf5" &&
            std::string_view(h5.manifest) == "hdf5",
        "checkpoint backend preference, manifest spelling and rank files");
  const auto serial = ParticleDatasets::checkpoint(h5.backend, 3, 7);
  const auto adios = ParticleDatasets::checkpoint(bp.backend, 3, 7);
  check(std::string_view(ParticleDatasets::dimensions(h5.backend)) ==
                "/particles/active_cell_dims" &&
            std::string_view(ParticleDatasets::dimensions(bp.backend)) ==
                "activeCellDims" &&
            serial.path(serial.offsets) ==
                "/particles/species_3/cell_offsets/cycle_7" &&
            serial.path("ID") == "/particles/species_3/ID/cycle_7" &&
            ParticleDatasets::hdf5(3, 7, true).path("q") ==
                "/testparticles/species_3/q/cycle_7" &&
            adios.path(adios.counts) == "part3CellCounts" &&
            adios.path("PositionX") == "part3PositionX",
        "particle metadata, test particles and column names remain compatible");
  const auto checkpoint = OutputTagConfig::checkpoint(4);
  vectors = scalars = 0;
  checkpoint.forEach(
      [&](OutputVariable v) { ++(v.isVector() ? vectors : scalars); });
  check(vectors == 6 && scalars == 28 && !checkpoint.needsAnyHeatFlux() &&
            !checkpoint.current.total && !checkpoint.rho.total,
        "both checkpoint backends keep E, B, species currents, densities and "
        "pressures");

  const auto copies = fieldOutputArraysOf(checkpoint);
  const auto both = fieldOutputArraysOf(current, copies);
  check(copies.E && copies.nodeB && copies.speciesJ && copies.speciesRho &&
            copies.pressure && !copies.cellB && !copies.rho && !copies.J &&
            !copies.phi && both.J && both.speciesJ && both.pressure,
        "simultaneous field output and checkpoint copy the union of their "
        "arrays");

  const OutputVariable pressure{Quantity::Pressure, 3, 1};
  const OutputVariable js{Quantity::J, 2};
  check(pressure.serialPath(0, 7) == "/moments/species_3/pXY/cycle_7" &&
            pressure.adiosName(0) == "pXYSpecies3" &&
            js.serialPath(2, 7) == "/moments/species_2/Jz/cycle_7" &&
            js.adiosName(2) == "JzsSpecies2" &&
            OutputVariable{Quantity::Rho, 0}.adiosName(0) == "rhosSpecies0" &&
            OutputVariable{Quantity::J}.serialPath(1, 7) ==
                "/moments/Jy/cycle_7",
        "checkpoint and diagnostic dataset names preserve the file formats");

  const auto mixed =
      parseOutputTags(" B + Je + rho ", "J0+rho1+PXY10+Qxyz_tot", 12);
  std::vector<std::string> ordered;
  mixed.forEach(
      [&](OutputVariable v) { ordered.push_back(v.name() + v.suffix()); });
  check(ordered == std::vector<std::string>{"B", "J0", "rho1", "rho_tot",
                                            "PXY10", "Qxyz_tot"},
        "field aliases, mixed scalar selections and two-digit indices");
  const auto all = parseOutputTags(
      "B+E+Je+Ji+rho", "rho+J+P+P0+PXX0+P_tot+Q+Qxyz2+Q_tot+rho_tot+J_tot", 4);
  vectors = scalars = 0;
  all.forEach([&](OutputVariable v) { ++(v.isVector() ? vectors : scalars); });
  check(vectors == 7 && scalars == 85 && all.needsAnyPressure() &&
            all.needsAnyHeatFlux(),
        "overlapping tensor and species tags deduplicate");
  check(!parseOutputTags("", "PXX4+Qxyz9999999999999999999+PXX1_tot", 4).any(),
        "out-of-range, overflowing and malformed species tags are ignored");
  const auto heat = parseOutputTags("", "Q2+Qxxx_tot", 4);
  check(heat.needsAnyHeatFlux() && !fieldOutputArraysOf(heat).any(),
        "heat flux has a separate host transfer");
}
} // namespace

std::string read(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
}

void write(const fs::path& path, const std::string& text) {
  std::ofstream(path, std::ios::binary | std::ios::trunc) << text;
}

void check(bool ok, const std::string& what) {
  std::cout << "Test " << (ok ? "passed" : "failed") << ": " << what << "\n";
  failures += !ok;
}

int main() {
  const fs::path dir = fs::temp_directory_path() /
                       ("outputHostTest_" + std::to_string(getpid()));
  try {
    testOutputTags();
    testAsyncOutput();
    testAnalysisRecords(dir);
    testRestartCuts(dir);
#ifdef TEST_SHDF5
    testRestartOutputFiles(dir);
#endif
  } catch (const std::exception& error) {
    std::cerr << "outputHostTest failed: " << error.what() << "\n";
    ++failures;
  }
  fs::remove_all(dir);
  return failures ? 1 : 0;
}
