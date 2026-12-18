#ifndef OUTPUT_TAG_CONFIG_H
#define OUTPUT_TAG_CONFIG_H

#include "HeatFluxComponents.h"
#include "MomentComponents.h"
#include "OutputBackend.h"
#include "parseNumber.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

/** The factor of the charge densities (rho) in the field output and in the
 *  probes: they are written times 4 pi, with these digits of pi. */
inline constexpr double kOutputDensityScale = 4 * 3.1415926535897;
/** The groups at the top of a serial-HDF5 rank file that hold the outputs of
 *  the cycles (datasets cycle_<N>): the field quantities, the moments, the
 *  particles and the test particles. */
inline constexpr const char* kHdf5FieldsGroup = "fields";
inline constexpr const char* kHdf5MomentsGroup = "moments";
inline constexpr const char* kHdf5ParticlesGroup = "particles";
inline constexpr const char* kHdf5TestParticlesGroup = "testparticles";

inline constexpr std::string_view kHdf5CyclePrefix = "cycle_";
inline std::string hdf5CycleSuffix(int cycle) {
  return "/" + std::string(kHdf5CyclePrefix) + std::to_string(cycle);
}

inline constexpr std::string_view kTotalSuffix = "_tot";

struct MomentSelection {
  std::set<int> species;
  bool total = false;

  bool any() const { return total || !species.empty(); }
  void selectAll(int ns) {
    for (int s = 0; s < ns; ++s)
      species.insert(s);
  }
};

enum class Quantity { B, E, J, Rho, Pressure, HeatFlux };

/** A single vector or scalar. Species -1 denotes a field or a total. */
struct OutputVariable {
  Quantity kind;
  int species = -1;
  int component = 0;

  bool isField() const { return kind == Quantity::B || kind == Quantity::E; }
  bool isVector() const { return isField() || kind == Quantity::J; }
  std::size_t components() const { return isVector() ? 3 : 1; }
  std::string suffix(const char* separator = "") const {
    if (species >= 0)
      return separator + std::to_string(species);
    return isField() ? std::string{} : std::string(kTotalSuffix);
  }
  // The checkpoint reader and both dataset writers use these exact paths.
  std::string componentName(int axis) const {
    std::string key = name();
    if (isVector())
      key += "xyz"[axis];
    else if (kind == Quantity::Pressure)
      key[0] = 'p';
    return key;
  }
  std::string serialPath(int axis, int cycle) const {
    std::string path = "/";
    path += isField() ? kHdf5FieldsGroup : kHdf5MomentsGroup;
    path += "/";
    if (species >= 0)
      path += "species_" + std::to_string(species) + "/";
    path += componentName(axis);
    if (species < 0 &&
        (kind == Quantity::Pressure || kind == Quantity::HeatFlux))
      path += suffix();
    return path + hdf5CycleSuffix(cycle);
  }
  std::string adiosName(int axis) const {
    std::string key = componentName(axis);
    if (species >= 0) {
      key += kind == Quantity::Pressure ? "Species" : "sSpecies";
      key += std::to_string(species);
    }
    return key;
  }
  const char* name() const {
    switch (kind) {
    case Quantity::B:
      return "B";
    case Quantity::E:
      return "E";
    case Quantity::J:
      return "J";
    case Quantity::Rho:
      return "rho";
    case Quantity::Pressure:
      return Moments::Names.pressure[component];
    case Quantity::HeatFlux:
      return HeatFlux::ComponentNames[component];
    }
    return "";
  }
};

/** Field and moment tags share selections. Sets deduplicate aliases and keep
 *  species in the same order on every rank. */
struct OutputTagConfig {
  bool writeB = false, writeE = false;
  MomentSelection rho, current;
  std::array<MomentSelection, Moments::PressureCount> pressure;
  std::array<MomentSelection, HeatFlux::ComponentCount> heatFlux;

  // A checkpoint always stores the evolved fields and each species' raw
  // moments, independently of the diagnostic output tags.
  static OutputTagConfig checkpoint(int ns) {
    OutputTagConfig cfg;
    cfg.writeB = cfg.writeE = true;
    cfg.rho.selectAll(ns);
    cfg.current.selectAll(ns);
    for (auto& p : cfg.pressure)
      p.selectAll(ns);
    return cfg;
  }

  bool needsAnyPressure() const {
    return std::any_of(pressure.begin(), pressure.end(),
                       [](const auto& p) { return p.any(); });
  }
  bool needsAnyHeatFlux() const {
    return std::any_of(heatFlux.begin(), heatFlux.end(),
                       [](const auto& q) { return q.any(); });
  }
  bool anyMoments() const {
    return current.any() || rho.any() || needsAnyPressure() ||
           needsAnyHeatFlux();
  }
  bool any() const { return writeB || writeE || anyMoments(); }

  // All writers and VTK buffer sizing traverse this exact sequence. A tensor
  // total sums all species regardless of which individual species are output.
  template <typename Emit> void forEach(Emit&& emit) const {
    auto moment = [&](Quantity kind, const MomentSelection& selection,
                      int component = 0) {
      for (int s : selection.species)
        emit(OutputVariable{kind, s, component});
      if (selection.total)
        emit(OutputVariable{kind, -1, component});
    };
    if (writeB)
      emit(OutputVariable{Quantity::B});
    if (writeE)
      emit(OutputVariable{Quantity::E});
    moment(Quantity::J, current);
    moment(Quantity::Rho, rho);
    for (int c = 0; c < int(pressure.size()); ++c)
      moment(Quantity::Pressure, pressure[c], c);
    for (int c = 0; c < int(heatFlux.size()); ++c)
      moment(Quantity::HeatFlux, heatFlux[c], c);
  }
};

/** Input tags and VTK filenames share the species and total suffixes. */
inline std::string_view splitMomentSuffix(std::string_view& name) {
  auto end = name.size();
  if (end >= kTotalSuffix.size() &&
      name.substr(end - kTotalSuffix.size()) == kTotalSuffix)
    end -= kTotalSuffix.size();
  else
    while (end && name[end - 1] >= '0' && name[end - 1] <= '9')
      --end;
  const auto suffix = name.substr(end);
  name = name.substr(0, end);
  return suffix;
}

/** Apply the selection to a single quantity or a whole tensor. */
inline bool parseMomentToken(const std::string& tok, int ns,
                             OutputTagConfig& cfg) {
  std::string_view name(tok);
  const auto suffix = splitMomentSuffix(name);
  const bool total = suffix == kTotalSuffix;
  int species = -1;
  const bool invalid = !total && !suffix.empty() &&
                       (!iPic3D::parseNumber(suffix, species) || species >= ns);

  auto select = [&](MomentSelection& selection) {
    if (invalid)
      return;
    if (total)
      selection.total = true;
    else if (species >= 0)
      selection.species.insert(species);
    else
      selection.selectAll(ns);
  };
  auto tensor = [&](std::string_view group, const auto& names, auto& entries) {
    if (name == group) {
      for (auto& entry : entries)
        select(entry);
      return true;
    }
    for (size_t c = 0; c < names.size(); ++c)
      if (name == names[c]) {
        select(entries[c]);
        return true;
      }
    return false;
  };
  if (name == "rho")
    select(cfg.rho);
  else if (name == "J")
    select(cfg.current);
  else if (!tensor("P", Moments::Names.pressure, cfg.pressure) &&
           !tensor("Q", HeatFlux::ComponentNames, cfg.heatFlux))
    return false;
  if (invalid)
    fprintf(stderr,
            "WARNING: MomentsOutputTag token '%s' references a species "
            "outside [0, %d) — ignored.\n",
            tok.c_str(), ns);
  return true;
}

/**
 * @brief Parse a FieldOutputTag token: B, E, Je, Ji, Je2, Ji3, rho.
 *
 * @return true if the token was recognised.
 */
inline bool parseFieldToken(const std::string& tok, int ns,
                            OutputTagConfig& cfg) {
  if (tok == "B") {
    cfg.writeB = true;
    return true;
  }
  if (tok == "E") {
    cfg.writeE = true;
    return true;
  }

  // --- species currents (Je, Ji, Je2, Ji3 = species 0-3) ---
  static const char* const speciesCurrentTokens[] = {"Je", "Ji", "Je2", "Ji3"};
  for (int si = 0; si < int(std::size(speciesCurrentTokens)); ++si) {
    if (tok != speciesCurrentTokens[si])
      continue;
    if (si >= ns)
      fprintf(stderr,
              "WARNING: FieldOutputTag token '%s' references "
              "species %d but ns=%d — ignored.\n",
              tok.c_str(), si, ns);
    else
      cfg.current.species.insert(si);
    return true; // consumed, valid or not
  }

  // --- total charge density ---
  if (tok == "rho") {
    cfg.rho.total = true;
    return true;
  }

  return false;
}

/**
 * @brief Split a tag string on '+' and return trimmed tokens.
 */
inline std::vector<std::string> splitTags(const std::string& s) {
  std::vector<std::string> tokens;
  std::istringstream iss(s);
  std::string tok;
  while (std::getline(iss, tok, '+')) {
    // trim whitespace
    size_t a = tok.find_first_not_of(" \t");
    size_t b = tok.find_last_not_of(" \t");
    if (a != std::string::npos)
      tokens.push_back(tok.substr(a, b - a + 1));
  }
  return tokens;
}

// Column paths and cell metadata must agree between each writer and reader.
struct ParticleDatasets {
  std::string prefix, suffix;
  const char* offsets;
  const char* counts;

  // The mandatory X column also gives the particle count on restart.
  static constexpr const char* hdf5X = "x";
  static constexpr const char* adiosX = "PositionX";
  static constexpr const char* dimensions(FileBackend backend) {
    return backend == FileBackend::ADIOS2 ? "activeCellDims"
                                          : "/particles/active_cell_dims";
  }

  static ParticleDatasets checkpoint(FileBackend backend, int species,
                                     int cycle) {
    return backend == FileBackend::ADIOS2 ? adios(species)
                                          : hdf5(species, cycle);
  }

  static ParticleDatasets hdf5(int species, int cycle, bool test = false) {
    const char* group = test ? kHdf5TestParticlesGroup : kHdf5ParticlesGroup;
    return {std::string("/") + group + "/species_" + std::to_string(species) +
                "/",
            hdf5CycleSuffix(cycle), "cell_offsets", "cell_counts"};
  }
  static ParticleDatasets adios(int species) {
    return {"part" + std::to_string(species), "", "CellOffsets", "CellCounts"};
  }
  std::string path(const char* column) const {
    return prefix + column + suffix;
  }
};

/** The arrays of every particle that the particle output writes: the
 *  tokens position, velocity, q and ID of ParticlesOutputTag. */
struct ParticleOutputArrays {
  bool position = false, velocity = false, charge = false, id = false;

  bool any() const { return position || velocity || charge || id; }
  /** Every array: a checkpoint. */
  static ParticleOutputArrays all() { return {true, true, true, true}; }

  // A column is a pointer for output and a destination vector on restart.
  template <class Columns, class Visit>
  void forEach(Columns& p, bool trackIDs, Visit visit) const {
    if (position) {
      visit(ParticleDatasets::hdf5X, ParticleDatasets::adiosX, p.x);
      visit("y", "PositionY", p.y);
      visit("z", "PositionZ", p.z);
    }
    if (velocity) {
      visit("u", "VelocityU", p.u);
      visit("v", "VelocityV", p.v);
      visit("w", "VelocityW", p.w);
    }
    if (charge)
      visit("q", "charge", p.q);
    if (id && trackIDs)
      visit("ID", "ID", p.id);
  }
};

/** The arrays of a ParticlesOutputTag; false, the first token that names
 *  none in unknown, for a token other than position, velocity, q or ID. */
inline bool parseParticleTag(const std::string& tag,
                             ParticleOutputArrays& arrays,
                             std::string& unknown) {
  arrays = {};
  for (const std::string& tok : splitTags(tag)) {
    bool* array = tok == "position"   ? &arrays.position
                  : tok == "velocity" ? &arrays.velocity
                  : tok == "q"        ? &arrays.charge
                  : tok == "ID"       ? &arrays.id
                                      : nullptr;
    if (!array) {
      unknown = tok;
      return false;
    }
    *array = true;
  }
  return true;
}

/**
 * @brief Parse both tag strings into a single OutputTagConfig.
 *
 * @param fieldTag   Raw FieldOutputTag string from input file.
 * @param momentsTag Raw MomentsOutputTag string from input file.
 * @param ns         Number of particle species.
 */
inline OutputTagConfig parseOutputTags(const std::string& fieldTag,
                                       const std::string& momentsTag, int ns) {
  OutputTagConfig cfg;

  for (const auto& tok : splitTags(fieldTag)) {
    if (!parseFieldToken(tok, ns, cfg)) {
      fprintf(stderr,
              "WARNING: unrecognised FieldOutputTag token '%s' — ignored.\n",
              tok.c_str());
    }
  }

  for (const auto& tok : splitTags(momentsTag)) {
    if (!parseMomentToken(tok, ns, cfg)) {
      fprintf(stderr,
              "WARNING: unrecognised MomentsOutputTag token '%s' — ignored.\n",
              tok.c_str());
    }
  }

  return cfg;
}

/** The groups of the field solver's arrays that the host outputs of a cycle
 *  read, which EMfields3D::gpuSolverSyncD2H copies to the host arrays. */
struct FieldOutputArrays {
  bool E = false;          // Ex, Ey, Ez
  bool nodeB = false;      // Bxn, Byn, Bzn
  bool cellB = false;      // Bxc, Byc, Bzc
  bool rho = false;        // rhon, the total charge density
  bool speciesRho = false; // rhons
  bool J = false;          // Jx, Jy, Jz, the total current
  bool speciesJ = false;   // Jxs, Jys, Jzs
  bool pressure = false;   // pXXsn ... pZZsn
  bool phi = false;        // PHI

  bool any() const {
    return E || nodeB || cellB || rho || speciesRho || J || speciesJ ||
           pressure || phi;
  }
  static FieldOutputArrays all() {
    return {true, true, true, true, true, true, true, true, true};
  }
};

/** Combine simultaneous consumers. All configured writers consume the GPU
 *  total. Heat flux has its own transfer (ScheduleHeatFlux). */
inline FieldOutputArrays fieldOutputArraysOf(const OutputTagConfig& cfg,
                                             FieldOutputArrays arrays = {}) {
  arrays.E |= cfg.writeE;
  arrays.nodeB |= cfg.writeB;
  arrays.rho |= cfg.rho.total;
  arrays.speciesRho |= !cfg.rho.species.empty();
  arrays.J |= cfg.current.total;
  arrays.speciesJ |= !cfg.current.species.empty();
  arrays.pressure |= cfg.needsAnyPressure();
  return arrays;
}

#endif // OUTPUT_TAG_CONFIG_H
