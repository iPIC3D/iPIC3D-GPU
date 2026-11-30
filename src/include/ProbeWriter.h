#ifndef PROBE_WRITER_H
#define PROBE_WRITER_H

/**
 * @file ProbeWriter.h
 * @brief Appends the samples of the probes of a rank to their records files,
 * one per probe (Probes.h), on a thread of its own, while the simulation goes
 * on.
 *
 * The samples go to one of two buffers; when it is full, or its first sample
 * is kWriteSeconds old, the thread writes it and the samples go to the
 * other one. A write opens the file of each probe once for the many samples
 * of a buffer: one per sample would load the metadata servers of a parallel
 * file system. The main thread waits only for a disk that falls a full buffer
 * behind.
 *
 * The thread is that of an AsyncOutput of its own: the one of the outputs
 * completes its jobs in the order submitted, so the samples would pile up
 * behind a checkpoint. Host only, no MPI call.
 */

#include "AsyncOutput.h"
#include "outputPrepare.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

/** The first word of a record, "PRB1" in the little-endian file. */
inline constexpr std::uint32_t kProbeRecordMagic = 0x31425250;

/** Bytes of the values of a buffer (one sample at least). */
inline constexpr std::size_t kProbeBufferBytes = 4 << 20;
/** Seconds from the first sample in a buffer to its write, at the latest at
 *  the next sample (unless the other one is still being written). */
inline constexpr double kProbeWriteSeconds = 30.0;

/** The header of a record (RecordFile), a sample of a probe, followed by its
 *  values, doubles in the order of the columns. */
struct ProbeRecordHeader {
  std::uint32_t magic; // kProbeRecordMagic
  std::int32_t cycle;
  double time;          // cycle dt
  std::uint32_t probe;  // its id
  std::uint32_t values; // the columns
  std::uint64_t bytes;  // of the record, this header included
};

class ProbeWriter {
public:
  /** The samples of the probes `ids` (one at least), of `values` values
   *  each, a file per probe. The main thread writes them itself without
   *  async. A buffer holds bufferBytes of values, one sample at least, for
   *  writeSeconds (kProbeWriteSeconds). */
  ProbeWriter(bool async, const std::vector<int>& ids, int values,
              std::size_t bufferBytes = kProbeBufferBytes,
              double writeSeconds = kProbeWriteSeconds);
  ProbeWriter(const ProbeWriter&) = delete;
  ProbeWriter& operator=(const ProbeWriter&) = delete;

  /** Opens the file of the probe at `index` in ids, before the first sample:
   *  created, or continued by a restart from firstCycle (RecordFile::open),
   *  which is for the file of the same probe only. */
  void open(int index, const std::string& stem, const std::string& json,
            bool isRestart, int firstCycle);

  /** Adds a sample: the values of each probe, in the order of ids (copied).
   *  Throws the error of an earlier write. */
  void add(int cycle, double time, const double* data);

  /** Waits until every sample is written (before a checkpoint is, and at the
   *  end). Throws the error of a write. */
  void flush();

private:
  /** Samples, filled by the main thread, then read by a write. */
  struct Buffer {
    struct Sample {
      int cycle;
      double time;
    };
    std::vector<Sample> samples;
    std::vector<double> data; // per sample, probe and value
  };
  class WriteJob;

  /** Writes the buffer being filled and goes on with the other one, once it
   *  is written. */
  void submit();

  const std::vector<int> ids_; // of the probes
  const int values_;
  const std::size_t sampleDoubles_; // of a sample: of every probe
  const std::size_t capacity_;      // samples of a buffer
  const double writeSeconds_;
  std::vector<RecordFile> files_; // of each probe; used by the writes alone
                                  // (WriteJob) after open()
  Buffer buffers_[2];             // buffer b: the HostBuffers bit b
  int filling_ = 0;
  std::chrono::steady_clock::time_point firstAdded_; // of that buffer
  // last member: destroyed first, its thread ends before the buffers and the
  // file go
  AsyncOutput output_;
};

#endif // PROBE_WRITER_H
