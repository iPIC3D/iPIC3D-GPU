#ifndef OUTPUT_BACKEND_H
#define OUTPUT_BACKEND_H

#include <string>
#include <string_view>

enum class FieldBackend { NONE, SHDF5, PARALLEL_HDF5, PVTK, NBCVTK };

constexpr FieldBackend parseFieldBackend(std::string_view name) {
  if (name == "pvtk")
    return FieldBackend::PVTK;
  if (name == "nbcvtk")
    return FieldBackend::NBCVTK;
  if (name == "shdf5")
    return FieldBackend::SHDF5;
  if (name == "phdf5")
    return FieldBackend::PARALLEL_HDF5;
  return FieldBackend::NONE;
}

#ifdef NO_HDF5
inline constexpr bool kBuildHasHDF5 = false;
#else
inline constexpr bool kBuildHasHDF5 = true;
#endif
#ifdef PHDF5
inline constexpr bool kBuildHasParallelHDF5 = true;
#else
inline constexpr bool kBuildHasParallelHDF5 = false;
#endif
#ifdef USE_ADIOS2
inline constexpr bool kBuildHasAdios2 = true;
#else
inline constexpr bool kBuildHasAdios2 = false;
#endif

// A serial BP5 engine per rank. Check the index and payloads before
// opening a checkpoint so ADIOS2 does not wait for a missing writer.
inline constexpr char kAdiosEngine[] = "BP5";
inline constexpr const char* kAdiosRankFiles[] = {"md.idx", "md.0", "data.0"};

// Particles and checkpoints share the same preference order and capabilities.
// The input spelling and the one stored in a restart manifest differ for HDF5.
enum class FileBackend { NONE, ADIOS2, SHDF5 };
struct FileBackendInfo {
  FileBackend backend;
  const char* input;
  const char* manifest;
  const char* label;
  const char* rankPrefix;
  const char* rankExtension;
  const char* buildOption;
  bool built;

  std::string rankFileName(int rank) const {
    return rankPrefix + std::to_string(rank) + rankExtension;
  }
};
inline constexpr FileBackendInfo kFileBackends[] = {
    {FileBackend::ADIOS2, "adios2", "adios2", "ADIOS2", "restart_", ".bp",
     "USE_ADIOS2", kBuildHasAdios2},
    {FileBackend::SHDF5, "shdf5", "hdf5", "HDF5", "restart", ".hdf", "USE_HDF5",
     kBuildHasHDF5}};

constexpr const FileBackendInfo* defaultFileBackend() {
  for (const auto& entry : kFileBackends)
    if (entry.built)
      return &entry;
  return nullptr;
}

#endif
