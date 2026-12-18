#ifndef OUTPUT_PREPARE_H
#define OUTPUT_PREPARE_H

#include "parseNumber.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

/** Binary records of the data analysis (RecordFile): the bytes of the
 *  header that starts every record, the offset of its size (uint64, the last
 *  field of the header), and the multiple of bytes of every record. */
inline constexpr std::size_t kRecordHeaderBytes = 32;
inline constexpr std::size_t kRecordSizeOffset = 24;
inline constexpr std::size_t kRecordAlignment = 8;

/** Rank zero prepares all run folders before opening any output. Fresh runs
 *  empty each root once, restarts preserve the contents. A fresh run throws
 *  runtime_error before it deletes anything when a folder holds the working
 *  directory or the input file. */
void prepareOutputFolders(const std::vector<std::string>& folders,
                          const std::string& input, bool isRestart);
/** Check an output before modifying it in place. A symlink could redirect
 *  a restart's truncation to another run. */
bool outputFileExists(const std::string& path);
/** The content of a text file; "" if it cannot be read. */
std::string readTextFile(const std::string& path);
/** Write text as the file at path, replaced at once (written beside it, then
 *  renamed): a run that ends here leaves the old file or the new one, never
 *  a part of it. Throws runtime_error if it cannot be written. */
void replaceTextFile(const std::string& path, const std::string& text);
/** Rename the files that exist to <stem>_before_cycle<cycle><extension>,
 *  or with _2, _3, ... after the cycle when a file of that name exists, the
 *  same suffix for all (a JSON and its binary): records that a restart does
 *  not continue are kept, never overwritten. @return whether one existed. */
bool keepAside(const std::vector<std::string>& paths, int cycle);
/** Accept exactly the decimal spelling of a rank, probe, species or cycle.
 *  Only parallel HDF5 pads the number to a minimum width. */
inline bool parseOutputIndex(std::string_view token, int& value,
                             std::size_t width = 1) {
  return !token.empty() && token.size() >= width && token.front() != '-' &&
         (token.size() == width || token.front() != '0') &&
         iPic3D::parseNumber(token, value);
}

/** The files of the ranks in a folder, <folder>/<prefix><rank><extension>:
 *  that of a rank (path), and those that exist, by rank (in). */
struct RankFiles {
  const char* prefix;
  const char* extension;

  std::string path(const std::string& folder, int rank) const {
    return folder + "/" + prefix + std::to_string(rank) + extension;
  }
  std::vector<std::pair<int, std::string>> in(const std::string& folder) const;
};
/** The records file of a rank in folder, without its extension (.json,
 *  .bin): <folder>/subDomain<rank>_<name>. */
std::string recordsStem(const std::string& folder, const std::string& name,
                        int rank);
/** Paths of <prefix><number><suffix>.json or .bin, without extension,
 *  sorted by number and listed once per pair. */
std::vector<std::string> recordsStemsIn(const std::string& folder,
                                        std::string_view prefix,
                                        std::string_view suffix = {});
/** The records files of every rank in folder (recordsStem), without their
 *  extension, by rank. */
std::vector<std::string> recordsStems(const std::string& folder,
                                      const std::string& name);
/** Keep aside (keepAside) the .json and the .bin of each of the records
 *  files stems (paths without the extension). @return how many had one. */
int keepAsideRecords(const std::vector<std::string>& stems, int cycle);
/** The same for the records files of every rank in folder (recordsStems).
 *  @return the ranks that had one. */
int keepAsideRecords(const std::string& folder, const std::string& name,
                     int cycle);

// ======= A restart in the folder of the run it continues =======
/**
 * A restart from cycle firstCycle continues the output files of the run it
 * resumes, so that each holds one history. Before its first cycle it removes
 * from a file what follows the last cycle kept: every later cycle (the rest
 * of an abandoned run), and firstCycle itself where the restart writes it
 * again, as every output that is on does at its first cycle
 * (Collective::outputDue). Where it does not (an output that is off, the
 * interval rows of PlanetBC.txt), what the earlier run wrote at firstCycle
 * stays. A file that the restart cannot continue (other columns, layout,
 * format or decomposition) is kept aside (keepAside) and starts again.
 *
 * Each kind of file has its cut after a cycle: cutTextTableAfter,
 * dropRecordsAfter and removeCycleFilesAfter here, removeCyclesAfter for the
 * serial-HDF5 rank files (restartOutputFiles.h), ADIOS2IO::cutParticleSteps
 * for the ADIOS2 particle files.
 */
inline int lastCycleKept(int firstCycle, bool writtenAgain) {
  return firstCycle - writtenAgain;
}

// ======= Text tables =======
// A header line, then the rows in cycle order, each starting with its cycle;
// the columns separated by commas when the header has one, by blanks
// otherwise.
/** The table at path with this header, ready to be appended to. A fresh
 *  start creates it. A restart keeps its rows up to lastCycleKept
 *  (cutTextTableAfter) or, when its header is another one (other columns),
 *  keeps the file aside (keepAside), warns and starts it again. Throws
 *  runtime_error if the file cannot be read or written. */
void openTextTable(const std::string& path, const std::string& header,
                   bool isRestart, int firstCycle, bool writtenAgain);
/** Cut the table at path after its rows up to cycle last: before its first
 *  row of a later cycle, cut short (no end of line) or of another number of
 *  columns than its header. A header repeated among the rows (by a restart
 *  of an earlier version) is kept. A missing file is left so. */
void cutTextTableAfter(const std::string& path, int last);

// ======= One file per cycle =======
/** Remove later VTK and parallel HDF5 outputs matching cycleFilePrefix.
 *  Return the number of files removed. */
int removeCycleFilesAfter(const std::string& prefix, int last);

// ======= Binary records of the data analysis =======
/** A field of a record: its name, its numpy dtype and, for an array, its
 *  shape as the members of a JSON array: names of header fields and numbers
 *  (e.g. "\"regions\", 6"). */
struct RecordField {
  std::string name, dtype, shape;
};

/** The numpy name of an arithmetic type: float32, int32, uint16, ... */
template <typename T> std::string dtypeName() {
  return std::string(std::is_floating_point_v<T> ? "float"
                     : std::is_signed_v<T>       ? "int"
                                                 : "uint") +
         std::to_string(8 * sizeof(T));
}

/** True on a big-endian host. */
bool bigEndianHost();

/**
 * @brief The JSON description of a records file: members (JSON members,
 * each line ending with ",\n": the rank, the regions, ...), then the format
 * of the records: endianness, magic, alignment, the fields of the header and
 * the arrays that follow it, in order, and content, a text on what they
 * hold.
 */
std::string describeRecords(const std::string& members, std::uint32_t magic,
                            const std::vector<RecordField>& header,
                            const std::vector<RecordField>& arrays,
                            const std::string& content);

/**
 * @brief A file of binary records appended in cycle order, <stem>.bin,
 * described by <stem>.json (describeRecords). A record starts with a header
 * of kRecordHeaderBytes: the magic of the file (uint32), the cycle (int32),
 * fields of its kind, and its size in bytes (uint64 at kRecordSizeOffset,
 * header and padding included, a multiple of kRecordAlignment); the records
 * are read by scanning the headers. The records of a cycle are built in
 * memory (begin, put, end) and written at once (flush), appended: the
 * records of the cycles before are never written again, so a run that ends
 * during a write leaves them whole, followed at most by records of that
 * cycle and one cut short, which the readers skip and a restart drops
 * (dropRecordsAfter).
 */
class RecordFile {
public:
  /** @param magic The first word of every record of the file. */
  explicit RecordFile(std::uint32_t magic) : magic(magic) {}

  /**
   * @brief Open the file and write its description: a fresh start creates
   * it empty; a restart, which writes firstCycle again, keeps its records
   * before it (lastCycleKept), or, when the JSON on disk lacks a part of
   * layout or a line of the record format of json (records of another
   * layout, format or byte order), keeps both files aside and starts again.
   * @param json The description, written to <stem>.json.
   * @param layout Parts of json that records of this file need.
   * @return true when a restart kept the files aside
   */
  bool open(const std::string& stem, const std::string& json,
            const std::vector<std::string>& layout, bool isRestart,
            int firstCycle);

  /** Of an output switched off, which a restart from firstCycle does not
   *  write again: cut the records of an earlier run after firstCycle
   *  (lastCycleKept); a file whose first word is not the magic (another
   *  format or byte order) is kept aside instead (keepAside).
   *  @return whether it was kept aside. */
  bool cut(const std::string& stem, int firstCycle) const;

  /** Start a record with its header: kRecordHeaderBytes, a member cycle
   *  after the magic and a member bytes at kRecordSizeOffset; its first word
   *  is set to the magic of the file. */
  template <typename Header> void begin(const Header& header) {
    static_assert(sizeof(Header) == kRecordHeaderBytes &&
                      offsetof(Header, cycle) == sizeof(magic) &&
                      offsetof(Header, bytes) == kRecordSizeOffset,
                  "a record header");
    recordStart = pending.size();
    put(&header, 1);
    std::memcpy(pending.data() + recordStart, &magic, sizeof(magic));
  }

  /** Add count values to the record, as their bytes. */
  template <typename T> void put(const T* values, std::size_t count) {
    const char* bytes = reinterpret_cast<const char*>(values);
    pending.insert(pending.end(), bytes, bytes + sizeof(T) * count);
  }

  /** End the record: padded to a multiple of kRecordAlignment bytes, its
   *  size written into its header. */
  void end();

  /** Write the records ended since the last flush, in one write. A write
   *  that fails (a full disk) throws runtime_error with its part of the file
   *  taken back, the records still pending. */
  void flush();

private:
  std::uint32_t magic;
  std::string binPath;       // of open()
  std::vector<char> pending; // records not written yet
  std::size_t recordStart = 0;
};

/** Cut a records file after its records up to cycle last: before its first
 *  record of a later cycle, cut short or of another magic (a missing file is
 *  left so). */
void dropRecordsAfter(const std::string& path, std::uint32_t magic, int last);

#endif // OUTPUT_PREPARE_H
