#include "RestartSlotManager.h"

#include "BuildInfo.h"
#include "MPIdata.h"
#include "debug.h"
#include "outputPrepare.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace fs = std::filesystem;

namespace {

constexpr char kManifest[] = "/manifest.json";
constexpr char kIndex[] = "/latest_restart.json";
constexpr const char* spaces = " \t\r\n";

// All names are unique at their level. A duplicate value could make
// different readers disagree on the cycle, slot or decomposition.
bool memberStart(const std::string& object, const char* key, size_t& first) {
  const std::string quoted = std::string("\"") + key + "\"";
  const auto pos = object.find(quoted);
  first = std::string::npos;
  if (pos == std::string::npos)
    return true;
  const auto after = pos + quoted.size();
  if (object.find(quoted, after) != std::string::npos)
    return false;
  const auto colon = object.find_first_not_of(spaces, after);
  if (colon == std::string::npos || object[colon] != ':')
    return false;
  first = object.find_first_not_of(spaces, colon + 1);
  return first != std::string::npos;
}

bool extractObject(const std::string& text, const char* key,
                   std::string& object) {
  size_t bracePos;
  if (!memberStart(text, key, bracePos) || bracePos == std::string::npos ||
      text[bracePos] != '{')
    return false;

  int depth = 0;
  for (std::size_t i = bracePos; i < text.size(); ++i) {
    if (text[i] == '{')
      ++depth;
    if (text[i] == '}') {
      --depth;
      if (depth == 0) {
        object = text.substr(bracePos, i - bracePos + 1);
        return true;
      }
    }
  }
  return false;
}

// The manifest contains scalar members and one nested mesh object.
// Read complete tokens directly into their destination types. In particular
// an out-of-range cycle must not wrap or throw before trying the other slot.
template <class T>
bool readMember(const std::string& object, const char* key, T& value,
                bool required = true) {
  size_t first;
  if (!memberStart(object, key, first))
    return false;
  if (first == std::string::npos)
    return !required;
  auto last = first;
  if constexpr (std::is_same_v<T, std::string>) {
    if (object[first] != '"')
      return false;
    last = object.find('"', first + 1);
    if (last == std::string::npos)
      return false;
    value.assign(object, first + 1, last - first - 1);
    ++last;
  } else {
    last = object.find_first_of(",} \t\r\n", first);
    if (last == std::string::npos || first == last)
      return false;
    const std::string_view token(object.data() + first, last - first);
    if constexpr (std::is_same_v<T, bool>) {
      if (token == "true" || token == "1")
        value = true;
      else if (token == "false" || token == "0")
        value = false;
      else
        return false;
    } else {
      auto end = token.data() + token.size();
      auto result = std::from_chars(token.data(), end, value);
      if (result.ec != std::errc{} || result.ptr != end)
        return false;
      if constexpr (std::is_floating_point_v<T>)
        if (!std::isfinite(value))
          return false;
    }
  }
  const auto next = object.find_first_not_of(spaces, last);
  return next != std::string::npos &&
         (object[next] == ',' || object[next] == '}');
}

// Readers and writers use the same keys, types and order. Older manifests
// can omit physical lengths, spacings, periodicity and storage flags.
template <class Mesh, class Visit> void meshMembers(Mesh& m, Visit visit) {
  visit("xlen", m.xlen);
  visit("ylen", m.ylen);
  visit("zlen", m.zlen);
  visit("nranks", m.nranks);
  visit("nxc", m.nxc);
  visit("nyc", m.nyc);
  visit("nzc", m.nzc);
  visit("ns", m.ns);
  visit("lx", m.lx);
  visit("ly", m.ly);
  visit("lz", m.lz);
  visit("dx", m.dx);
  visit("dy", m.dy);
  visit("dz", m.dz);
  visit("periodicX", m.periodicX);
  visit("periodicY", m.periodicY);
  visit("periodicZ", m.periodicZ);
  visit("periodicParticleX", m.periodicParticleX);
  visit("periodicParticleY", m.periodicParticleY);
  visit("periodicParticleZ", m.periodicParticleZ);
  visit("fieldsStoreActiveNodesOnly", m.fieldsStoreActiveNodesOnly);
  visit("particlesStoreActiveCellsOnly", m.particlesStoreActiveCellsOnly);
  visit("particlesSortedByActiveCell", m.particlesSortedByActiveCell);
}

bool parseCheckpointBlock(const std::string& block, const std::string& rootDir,
                          RestartCheckpoint& checkpoint,
                          std::string* reason = nullptr) {
  std::string mesh;
  if (!extractObject(block, "mesh", mesh))
    return false;
  bool valid = true;
  meshMembers(checkpoint.mesh, [&](const char* key, auto& value) {
    constexpr bool required =
        std::is_same_v<std::decay_t<decltype(value)>, int>;
    valid = valid && readMember(mesh, key, value, required);
  });
  if (!valid || !checkpoint.mesh.valid())
    return false;

  // The rank count occurs at both levels, in either order. Never let the
  // nested count stand in for the outer one when checking the rank files.
  std::string header = block;
  header.replace(header.find(mesh), mesh.size(), "null");
  const auto start = header.find_first_not_of(spaces);
  const auto end = header.find_last_not_of(spaces);
  if (start == std::string::npos || header[start] != '{' || header[end] != '}')
    return false;
  int nranks = 0;
  std::string savedBackend;
  if (!readMember(header, "slot", checkpoint.slot) ||
      (checkpoint.slot != "A" && checkpoint.slot != "B") ||
      !readMember(header, "cycle", checkpoint.cycle) || checkpoint.cycle < 0 ||
      !readMember(header, "generation", checkpoint.generation, false) ||
      checkpoint.generation < 0 || !readMember(header, "nranks", nranks) ||
      nranks != checkpoint.mesh.nranks ||
      !readMember(header, "backend", savedBackend, false) ||
      !readMember(header, "ipic3d_version", checkpoint.buildVersion, false) ||
      !readMember(header, "build_signature", checkpoint.buildSignature, false))
    return false;
  // Legacy manifests without a backend used the build's default.
  const FileBackendInfo* format = nullptr;
  if (savedBackend.empty()) {
    format = defaultFileBackend();
  } else {
    for (const auto& entry : kFileBackends)
      if (savedBackend == entry.manifest)
        format = &entry;
  }
  if (!format || !format->built) {
    if (reason)
      *reason =
          "written by the " + savedBackend + " backend, which this build lacks";
    return false;
  }

  checkpoint.found = true;
  checkpoint.rootDir = rootDir;
  checkpoint.dataDir = RestartSlotManager::slotDir(rootDir, checkpoint.slot);
  checkpoint.format = format;
  return true;
}

std::string otherSlot(const std::string& slot) {
  return slot == "A" ? "B" : "A";
}

// Opening an incomplete BP5 stream can wait for a writer. Check its
// index, metadata and data before selecting a slot, without opening any
// backend or reading particle data. A serial engine writes one subfile.
bool rankFilesReady(const RestartCheckpoint& checkpoint, std::string& reason) {
  auto nonempty = [&](const fs::path& path) {
    std::error_code ec;
    const auto bytes = fs::file_size(path, ec);
    if (!ec && bytes != 0)
      return true;
    reason = "missing, empty or inaccessible rank file " + path.string();
    return false;
  };
  for (int rank = 0; rank < checkpoint.mesh.nranks; ++rank) {
    const fs::path file = checkpoint.rankPath(rank);
    if (checkpoint.format->backend == FileBackend::ADIOS2) {
      for (const char* part : kAdiosRankFiles)
        if (!nonempty(file / part))
          return false;
    } else if (!nonempty(file)) {
      return false;
    }
  }
  return true;
}

/** The "slot" named by the "latest" object of latest_restart.json, or "". */
std::string latestSlotName(const std::string& rootDir) {
  const std::string text = readTextFile(rootDir + kIndex);
  std::string block, slot;
  if (!text.empty() && extractObject(text, "latest", block) &&
      readMember(block, "slot", slot) && (slot == "A" || slot == "B"))
    return slot;
  return std::string();
}

struct Slot {
  RestartCheckpoint checkpoint;
  std::string manifest;
  std::string reason;

  Slot(const std::string& rootDir, const std::string& name) {
    manifest =
        readTextFile(RestartSlotManager::slotDir(rootDir, name) + kManifest);
    if (manifest.empty()) {
      reason = "no manifest.json (the slot was never completed, or its rewrite "
               "was cut off)";
    } else if (!parseCheckpointBlock(manifest, rootDir, checkpoint, &reason)) {
      if (reason.empty())
        reason = "manifest.json is malformed";
    } else if (checkpoint.slot != name) {
      reason = "manifest.json belongs to restart_" + checkpoint.slot;
    }
  }
  bool usable() { return reason.empty() && rankFilesReady(checkpoint, reason); }
};

void writeMeshObject(std::ostream& out, const RestartMeshMetadata& mesh,
                     const std::string& indent) {
  out << indent << "{\n" << std::setprecision(17) << std::boolalpha;
  bool first = true;
  meshMembers(mesh, [&](const char* key, auto value) {
    if (!first)
      out << ",\n";
    out << indent << "  \"" << key << "\": " << value;
    first = false;
  });
  out << "\n" << indent << "}";
}

void writeCheckpointObject(std::ostream& out,
                           const RestartCheckpoint& checkpoint,
                           const std::string& indent) {
  out << indent << "{\n"
      << indent << "  \"slot\": \"" << checkpoint.slot << "\",\n"
      << indent << "  \"generation\": " << checkpoint.generation << ",\n"
      << indent << "  \"cycle\": " << checkpoint.cycle << ",\n"
      << indent << "  \"backend\": \"" << checkpoint.format->manifest << "\",\n"
      << indent << "  \"nranks\": " << checkpoint.mesh.nranks << ",\n"
      << indent << "  \"ipic3d_version\": \"" << checkpoint.buildVersion
      << "\",\n"
      << indent << "  \"build_signature\": \"" << checkpoint.buildSignature
      << "\",\n"
      << indent << "  \"mesh\": ";
  writeMeshObject(out, checkpoint.mesh, indent + "  ");
  out << "\n";
  out << indent << "}";
}

std::string latestJson(const RestartCheckpoint& latest,
                       const RestartCheckpoint& previous) {
  std::ostringstream out;
  out << "{\n"
      << "  \"latest\": ";
  writeCheckpointObject(out, latest, "  ");
  out << ",\n"
      << "  \"previous\": ";
  if (previous.found) {
    writeCheckpointObject(out, previous, "  ");
    out << "\n";
  } else {
    out << "null\n";
  }
  out << "}\n";
  return out.str();
}

} // namespace

void RestartSlotManager::init(const std::string& rootDir,
                              const FileBackendInfo* format, int rank,
                              const RestartMeshMetadata& mesh,
                              const RestartCheckpoint* previous) {
  rootDir_ = rootDir;
  format_ = format;
  rank_ = rank;
  mesh_ = mesh;
  latest_ = previous ? *previous : RestartCheckpoint{};
  // Only the publisher needs to inspect old generations. Do not have
  // every rank open the same two metadata files on a parallel filesystem.
  maxGeneration_ = latest_.generation;
  if (rank_ == 0) {
    for (const char* slot : {"A", "B"}) {
      if (latest_.slot == slot)
        continue;
      long long generation = 0;
      const auto path = slotDir(rootDir_, slot) + kManifest;
      if (readMember(readTextFile(path), "generation", generation))
        maxGeneration_ = std::max(maxGeneration_, generation);
    }
  }
#ifndef NO_MPI
  MPI_Bcast(&maxGeneration_, 1, MPI_LONG_LONG_INT, 0,
            MPIdata::get_PicGlobalComm());
#endif
}

RestartCheckpoint RestartSlotManager::beginWrite(int cycle) {
  if (!format_) {
    eprintf("ERROR: RestartSlotManager used before init()");
  }

  RestartCheckpoint target;
  target.rootDir = rootDir_;
  target.format = format_;
  target.cycle = cycle;
  target.mesh = mesh_;
  target.buildVersion = iPic3D::build::version();
  target.buildSignature = iPic3D::build::signature();

  // A new checkpoint gets a generation above every one in the root, also
  // when the run continues from a slot older than the other one.
  target.slot = latest_.found ? otherSlot(latest_.slot) : "A";
  if (maxGeneration_ == std::numeric_limits<long long>::max())
    eprintf("Restart generation exhausted in %s", rootDir_.c_str());
  target.generation = maxGeneration_ + 1;

  target.dataDir = slotDir(rootDir_, target.slot);

  fs::create_directories(target.dataDir);
  if (rank_ == 0) {
    // Mark the slot incomplete before any rank file is replaced.
    std::error_code ec;
    fs::remove(target.dataDir + kManifest, ec);
    if (ec) {
      eprintf("ERROR: could not remove old restart manifest in %s",
              target.dataDir.c_str());
    }
  }

  return target;
}

std::string
RestartSlotManager::prepareRankFile(const RestartCheckpoint& target) const {
  // the file of this rank of either backend: a slot that an earlier run
  // wrote with the other one (RestartWriteMethod) keeps no stale copy
  for (const auto& entry : kFileBackends) {
    const fs::path file = fs::path(target.dataDir) / entry.rankFileName(rank_);
    std::error_code ec;
    fs::remove_all(file, ec);
    if (ec) {
      eprintf("ERROR: could not remove old restart rank file: %s",
              file.string().c_str());
    }
  }
  return target.rankPath(rank_);
}

void RestartSlotManager::completeWrite(RestartCheckpoint target) {
  // Only one write is in flight. Keep latest_ until both manifests are
  // published.
  if (rank_ == 0) {
    std::ostringstream manifest;
    writeCheckpointObject(manifest, target, "");
    try {
      replaceTextFile(target.dataDir + kManifest, manifest.str() + "\n");
      replaceTextFile(target.rootDir + kIndex, latestJson(target, latest_));
    } catch (const std::exception& e) {
      eprintf("Could not publish restart metadata: %s", e.what());
    }
  }
  target.found = true;
  latest_ = std::move(target);
  maxGeneration_ = latest_.generation;
}

RestartCheckpoint RestartSlotManager::resolve(const std::string& rootDir,
                                              const std::string& requestedSlot,
                                              std::string& report) {
  report.clear();
  RestartCheckpoint chosen;
  std::string manifest;
  const bool root = MPIdata::get_rank() == 0;
  if (root) {
    Slot a(rootDir, "A"), b(rootDir, "B");
    std::string first = requestedSlot;
    std::string label = "requested";
    if (first.empty()) {
      first = latestSlotName(rootDir);
      label = "latest";
      if (first.empty()) {
        first = b.reason.empty() &&
                        (!a.reason.empty() ||
                         b.checkpoint.generation > a.checkpoint.generation)
                    ? "B"
                    : "A";
        label = "newest";
        report += "latest_restart.json is missing or names no slot; trying the "
                  "slots by generation.\n";
      }
    }
    Slot& preferred = first == "A" ? a : b;
    Slot& other = first == "A" ? b : a;
    const auto second = otherSlot(first);
    auto select = [&](Slot& slot) {
      chosen = std::move(slot.checkpoint);
      manifest = std::move(slot.manifest);
    };
    if (preferred.usable()) {
      select(preferred);
      // The older slot is not read. Avoid probing every one of its rank files.
      if (other.checkpoint.generation > chosen.generation && other.usable())
        report += "restart_" + second + " holds a newer checkpoint (cycle " +
                  std::to_string(other.checkpoint.cycle) +
                  "); the first checkpoint of this run will overwrite it.\n";
    } else {
      report += label + " restart_" + first +
                " is not usable: " + preferred.reason + "\n";
      if (other.usable()) {
        select(other);
        report += "Falling back to restart_" + second + ".\n";
      } else {
        report +=
            "restart_" + second + " is not usable: " + other.reason + "\n";
      }
    }
  }
#ifndef NO_MPI
  // Send the exact text that passed selection. Rereading the chosen path
  // on each rank could observe different generations of the same slot.
  if (manifest.size() > std::numeric_limits<int>::max())
    eprintf("Restart manifest exceeds MPI size limit");
  int bytes = static_cast<int>(manifest.size());
  const auto comm = MPIdata::get_PicGlobalComm();
  MPI_Bcast(&bytes, 1, MPI_INT, 0, comm);
  if (bytes) {
    manifest.resize(bytes);
    MPI_Bcast(manifest.data(), bytes, MPI_CHAR, 0, comm);
    if (!root && !parseCheckpointBlock(manifest, rootDir, chosen))
      eprintf("Cannot parse the restart manifest selected by rank zero");
  }
#endif
  return chosen;
}

bool RestartSlotManager::parseSlotName(const std::string& text,
                                       std::string& slot) {
  if (text.empty() || text == "latest") {
    slot.clear();
    return true;
  }
  if (text == "A" || text == "a") {
    slot = "A";
    return true;
  }
  if (text == "B" || text == "b") {
    slot = "B";
    return true;
  }
  return false;
}

std::string RestartSlotManager::slotDir(const std::string& rootDir,
                                        const std::string& slot) {
  return (fs::path(rootDir) / ("restart_" + slot)).string();
}
