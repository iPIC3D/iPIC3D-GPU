#include "outputPrepare.h"

#include "OutputTagConfig.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;

namespace {

/** The start of the name of the records file of a rank (recordsStem). */
constexpr char kRankPrefix[] = "subDomain";

bool containsPath(const fs::path& root, const fs::path& path) {
  return std::mismatch(root.begin(), root.end(), path.begin(), path.end())
             .first == root.end();
}

// A table uses the separator of its header throughout. Count tokens as
// text because a planet interval without a cutoff contains nan.
std::size_t tableColumns(std::string_view line, bool csv) {
  if (csv)
    return 1 + std::count(line.begin(), line.end(), ',');
  std::size_t columns = 0;
  bool inColumn = false;
  for (char c : line) {
    const bool space = c == ' ' || c == '\t' || c == '\r';
    columns += !space && !inColumn;
    inColumn = !space;
  }
  return columns;
}

// Only names emitted by VTKWriter. A longer simulation name can start
// with the entire prefix of this run.
bool vtkTag(std::string_view tag) {
  if (tag == OutputVariable{Quantity::B}.name() ||
      tag == OutputVariable{Quantity::E}.name())
    return true;
  const auto suffix = splitMomentSuffix(tag);
  int species;
  if (suffix != kTotalSuffix && !parseOutputIndex(suffix, species))
    return false;
  const auto matches = [tag](const auto& names) {
    return std::find(names.begin(), names.end(), tag) != names.end();
  };
  return tag == OutputVariable{Quantity::J}.name() ||
         tag == OutputVariable{Quantity::Rho}.name() ||
         matches(Moments::Names.pressure) || matches(HeatFlux::ComponentNames);
}

// Match literal writer names. A record pair contributes the same stem twice.
std::vector<std::pair<int, std::string>>
numberedFiles(const std::string& folder, std::string_view prefix,
              std::string_view suffix, bool records) {
  std::vector<std::pair<int, std::string>> files;
  if (!fs::is_directory(folder))
    return files;
  for (const auto& entry : fs::directory_iterator(folder)) {
    auto path = entry.path();
    if (records) {
      const auto ext = path.extension();
      if (ext != ".json" && ext != ".bin")
        continue;
      path.replace_extension();
    }
    const auto name = path.filename().string();
    if (name.size() <= prefix.size() + suffix.size() ||
        name.compare(0, prefix.size(), prefix) != 0 ||
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
      continue;
    int id;
    if (parseOutputIndex(
            std::string_view(name).substr(
                prefix.size(), name.size() - prefix.size() - suffix.size()),
            id))
      files.emplace_back(id, path.string());
  }
  std::sort(files.begin(), files.end());
  return files;
}

// Check the schema and trim the table in a single pass. Return false
// when a new header is needed. A read failure must never truncate data.
bool trimTable(const std::string& path, int last, const std::string* expected) {
  if (!outputFileExists(path) || fs::file_size(path) == 0)
    return false;
  std::ifstream in(path, std::ios::binary);
  std::string header, line;
  if (!std::getline(in, header))
    throw std::runtime_error("Cannot read " + path);
  if (in.eof() || (expected && header != *expected))
    return false;
  const bool csv = header.find(',') != std::string::npos;
  const auto columns = tableColumns(header, csv);
  // Count bytes including the newline instead of seeking on every row.
  std::uintmax_t start = header.size() + 1;
  while (std::getline(in, line)) {
    const auto first = line.find_first_not_of(" \t");
    const auto end = line.find_first_of(csv ? "," : " \t\r", first);
    int cycle;
    // Legacy particle counts can contain repeated headers.
    const bool valid =
        line == header ||
        (first != std::string::npos &&
         iPic3D::parseNumber(std::string_view(line).substr(first, end - first),
                             cycle) &&
         cycle <= last && tableColumns(line, csv) == columns);
    if (in.eof() || !valid) {
      in.close();
      fs::resize_file(path, start);
      return true;
    }
    start += line.size() + 1;
  }
  if (in.bad() || !in.eof())
    throw std::runtime_error("Cannot read " + path);
  return true;
}

} // namespace

bool outputFileExists(const std::string& path) {
  const auto status = fs::symlink_status(path);
  if (fs::is_symlink(status))
    throw std::runtime_error("Refusing to modify output link " + path);
  return fs::exists(status);
}

void prepareOutputFolders(const std::vector<std::string>& folders,
                          const std::string& input, bool isRestart) {
  if (!isRestart) {
    // Validate every existing folder before deleting anything.
    const auto cwd = fs::current_path();
    const auto deck = fs::canonical(input);
    std::vector<std::pair<fs::path, fs::path>> existing;
    for (const auto& folder : folders) {
      if (!fs::exists(folder))
        continue;
      const auto root = fs::canonical(folder);
      if (!fs::is_directory(root) || containsPath(root, cwd) ||
          containsPath(root, deck))
        throw std::runtime_error("Cannot clear output directory " + folder +
                                 ": it is not a directory, or it holds the "
                                 "working directory or the input file");
      existing.emplace_back(folder, root);
    }
    // A link inside an output root will disappear when that root is cleared.
    // Never clear its target just because the child was listed first.
    const auto losesLink = [&](const fs::path& path) {
      fs::path prefix;
      for (const auto& part : fs::absolute(path)) {
        prefix /= part;
        if (fs::is_symlink(prefix)) {
          const auto parent = fs::canonical(prefix.parent_path());
          for (const auto& [folder, root] : existing)
            if (containsPath(root, parent))
              return true;
        }
      }
      return false;
    };
    if (losesLink(input))
      throw std::runtime_error("Cannot clear a link to input file " + input);
    std::set<fs::path> clear;
    for (const auto& [folder, root] : existing)
      if (!losesLink(folder))
        clear.insert(root);
    for (const auto& folder : clear)
      if (fs::exists(folder))
        for (const auto& entry : fs::directory_iterator(folder))
          fs::remove_all(entry);
  }
  // A cleared parent may have contained another output directory.
  for (const auto& folder : folders)
    fs::create_directories(folder);
}

std::string readTextFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  // An unreadable manifest (including a directory at its path) is
  // unavailable. Stream extraction lets the caller try another slot.
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

void replaceTextFile(const std::string& path, const std::string& text) {
  const std::string temporary = path + ".tmp";
  std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
  out << text;
  out.close();
  if (!out)
    throw std::runtime_error("cannot write " + temporary);
  fs::rename(temporary, path);
}

bool keepAside(const std::vector<std::string>& paths, int cycle) {
  auto aside = [cycle](const fs::path& file, int copy) {
    fs::path name = file;
    name.replace_filename(file.stem().string() + "_before_cycle" +
                          std::to_string(cycle) +
                          (copy > 1 ? "_" + std::to_string(copy) : "") +
                          file.extension().string());
    return name;
  };
  // a suffix free for every file: a later restart from the same cycle keeps
  // its records too
  int copy = 1;
  while (std::any_of(paths.begin(), paths.end(), [&](const std::string& path) {
    return fs::exists(aside(path, copy));
  }))
    copy++;
  bool kept = false;
  for (const std::string& path : paths)
    if (fs::exists(path)) {
      fs::rename(path, aside(path, copy));
      kept = true;
    }
  return kept;
}

std::vector<std::pair<int, std::string>>
RankFiles::in(const std::string& folder) const {
  return numberedFiles(folder, prefix, extension, false);
}

std::string recordsStem(const std::string& folder, const std::string& name,
                        int rank) {
  return (fs::path(folder) / (kRankPrefix + std::to_string(rank) + "_" + name))
      .string();
}

std::vector<std::string> recordsStemsIn(const std::string& folder,
                                        std::string_view prefix,
                                        std::string_view suffix) {
  std::vector<std::string> stems;
  for (const auto& [id, stem] : numberedFiles(folder, prefix, suffix, true))
    if (stems.empty() || stems.back() != stem)
      stems.push_back(stem);
  return stems;
}

int keepAsideRecords(const std::vector<std::string>& stems, int cycle) {
  int kept = 0;
  for (const std::string& stem : stems)
    kept += keepAside({stem + ".json", stem + ".bin"}, cycle);
  return kept;
}

std::vector<std::string> recordsStems(const std::string& folder,
                                      const std::string& name) {
  return recordsStemsIn(folder, kRankPrefix, "_" + name);
}

int keepAsideRecords(const std::string& folder, const std::string& name,
                     int cycle) {
  return keepAsideRecords(recordsStems(folder, name), cycle);
}

void openTextTable(const std::string& path, const std::string& header,
                   bool isRestart, int firstCycle, bool writtenAgain) {
  if (isRestart) {
    if (trimTable(path, lastCycleKept(firstCycle, writtenAgain), &header))
      return;
    if (fs::exists(path) && fs::file_size(path) > 0) {
      keepAside({path}, firstCycle);
      std::fprintf(stderr,
                   "[!] Warning: %s has incompatible columns. Kept as "
                   "*_before_cycle%d*.\n",
                   path.c_str(), firstCycle);
    }
  }
  replaceTextFile(path, header + "\n");
}

void cutTextTableAfter(const std::string& path, int last) {
  trimTable(path, last, nullptr);
}

int removeCycleFilesAfter(const std::string& prefix, int last) {
  const fs::path start(prefix);
  const std::string name = start.filename().string();
  const fs::path folder =
      start.has_parent_path() ? start.parent_path() : fs::path(".");
  if (!fs::is_directory(folder))
    return 0;
  std::vector<fs::path> later;
  for (const auto& entry : fs::directory_iterator(folder)) {
    const std::string file = entry.path().filename().string();
    if (file.compare(0, name.size(), name) != 0)
      continue;
    const auto dot = file.rfind('.');
    if (dot == std::string::npos || dot <= name.size())
      continue;
    const std::string_view extension(file.data() + dot, file.size() - dot);
    std::string_view number(file.data() + name.size(), dot - name.size());
    std::size_t width = 1; // the least digits of the cycle
    if (extension == kVtkExtension) {
      const auto sep = number.rfind('_');
      if (sep == number.npos || !vtkTag(number.substr(0, sep)))
        continue;
      number.remove_prefix(sep + 1);
    } else if (extension == kParallelHdf5Extension) {
      width = kParallelHdf5CycleWidth;
    } else {
      continue;
    }
    int cycle;
    if (parseOutputIndex(number, cycle, width) && cycle > last &&
        fs::is_regular_file(entry.symlink_status()))
      later.push_back(entry.path());
  }
  for (const auto& file : later)
    fs::remove(file);
  return static_cast<int>(later.size());
}

bool RecordFile::open(const std::string& stem, const std::string& json,
                      const std::vector<std::string>& layout, bool isRestart,
                      int firstCycle) {
  binPath = stem + ".bin";
  const std::string jsonPath = stem + ".json";
  bool keptAside = false;
  const bool continuing = isRestart && outputFileExists(binPath);
  if (continuing) {
    const std::string old = readTextFile(jsonPath);
    // the records need the layout and the same format (the "endian" and
    // "record_" lines of describeRecords)
    std::vector<std::string> needed = layout;
    std::istringstream lines(json);
    for (std::string line; std::getline(lines, line);)
      if (line.rfind("  \"record_", 0) == 0 ||
          line.rfind("  \"endian\"", 0) == 0)
        needed.push_back(line);
    if (std::any_of(needed.begin(), needed.end(), [&](const std::string& line) {
          return old.find(line) == std::string::npos;
        })) {
      keepAside({jsonPath, binPath}, firstCycle);
      keptAside = true;
    } else {
      dropRecordsAfter(binPath, magic, lastCycleKept(firstCycle, true));
    }
  }
  if (!continuing || keptAside) {
    std::ofstream create(binPath, std::ios::binary | std::ios::trunc);
    if (!create)
      throw std::runtime_error("RecordFile: cannot create " + binPath);
  }
  // never a partial description beside records
  replaceTextFile(jsonPath, json);
  return keptAside;
}

bool RecordFile::cut(const std::string& stem, int firstCycle) const {
  const std::string bin = stem + ".bin";
  std::uint32_t first = magic; // of a missing or empty file
  std::ifstream(bin, std::ios::binary)
      .read(reinterpret_cast<char*>(&first), sizeof(first));
  if (first != magic)
    return keepAside({stem + ".json", bin}, firstCycle);
  dropRecordsAfter(bin, magic, lastCycleKept(firstCycle, false));
  return false;
}

void RecordFile::end() {
  pending.resize((pending.size() + kRecordAlignment - 1) / kRecordAlignment *
                     kRecordAlignment,
                 0);
  const std::uint64_t bytes = pending.size() - recordStart;
  std::memcpy(pending.data() + recordStart + kRecordSizeOffset, &bytes,
              sizeof(bytes));
}

void RecordFile::flush() {
  if (pending.empty())
    return;
  if (binPath.empty())
    throw std::logic_error("RecordFile: records added before open()");
  // appended: the records in the file are never written again
  std::error_code missing, ignored;
  const std::uintmax_t before = fs::file_size(binPath, missing);
  std::ofstream out(binPath, std::ios::binary | std::ios::app);
  out.write(pending.data(), (std::streamsize)pending.size());
  out.close();
  if (!out) { // the part written taken back: the file ends as it did
    fs::resize_file(binPath, missing ? 0 : before, ignored);
    throw std::runtime_error("RecordFile: cannot write " + binPath);
  }
  pending.clear();
}

void dropRecordsAfter(const std::string& path, std::uint32_t magic, int last) {
  if (!outputFileExists(path))
    return;
  const auto size = fs::file_size(path);
  std::ifstream in(path, std::ios::binary);
  std::uintmax_t keep = 0; // the bytes of the whole records kept
  char header[kRecordHeaderBytes];
  while (size - keep >= kRecordHeaderBytes) {
    if (!in.seekg(keep).read(header, kRecordHeaderBytes))
      throw std::runtime_error("Cannot read record header in " + path);
    std::uint32_t first;
    std::int32_t cycle;
    std::uint64_t bytes;
    std::memcpy(&first, header, sizeof(first));
    std::memcpy(&cycle, header + sizeof(first), sizeof(cycle));
    std::memcpy(&bytes, header + kRecordSizeOffset, sizeof(bytes));
    if (first != magic || bytes < kRecordHeaderBytes || bytes > size - keep ||
        cycle > last)
      break;
    keep += bytes;
  }
  in.close();
  if (keep < size)
    fs::resize_file(path, keep);
}

bool bigEndianHost() {
  const int test = 1;
  return *reinterpret_cast<const char*>(&test) != 1;
}

std::string describeRecords(const std::string& members, std::uint32_t magic,
                            const std::vector<RecordField>& header,
                            const std::vector<RecordField>& arrays,
                            const std::string& content) {
  auto fields = [](const std::vector<RecordField>& list) {
    std::string text;
    for (const RecordField& f : list)
      text += std::string(text.empty() ? "" : ", ") + "[\"" + f.name +
              "\", \"" + f.dtype + "\"" +
              (f.shape.empty() ? "" : ", [" + f.shape + "]") + "]";
    return "[" + text + "]";
  };
  return "{\n" + members + "  \"endian\": \"" +
         (bigEndianHost() ? "big" : "little") + "\",\n" +
         "  \"record_magic\": " + std::to_string(magic) + ",\n" +
         "  \"record_alignment\": " + std::to_string(kRecordAlignment) + ",\n" +
         "  \"record_header\": " + fields(header) + ",\n" +
         "  \"record_arrays\": " + fields(arrays) + ",\n" +
         "  \"content\": \"" + content + "\"\n}\n";
}
