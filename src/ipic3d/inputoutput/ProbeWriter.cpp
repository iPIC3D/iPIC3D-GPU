/**
 * @file ProbeWriter.cpp
 * @brief The two buffers of samples of the probes and their writes
 * (ProbeWriter.h).
 */

#include "ProbeWriter.h"

#include <algorithm>
#include <memory>

/** Appends the samples of a buffer to the file of each probe of a writer, in
 *  one write per file. */
class ProbeWriter::WriteJob final : public OutputJob {
public:
  WriteJob(ProbeWriter& writer, const Buffer& buffer)
      : writer_(writer), buffer_(buffer),
        name_("probe samples of cycles " +
              std::to_string(buffer.samples.front().cycle) + " to " +
              std::to_string(buffer.samples.back().cycle)) {}
  std::string name() const override { return name_; }
  void write() override {
    // The records of every file, then the writes: one that fails leaves its
    // records and those of the files after it pending, each in its order
    // (RecordFile::flush), so that no file ever misses samples between two
    // that it holds
    for (std::size_t p = 0; p < writer_.ids_.size(); p++) {
      RecordFile& file = writer_.files_[p];
      const double* data = buffer_.data.data() + p * writer_.values_;
      for (const Buffer::Sample& sample : buffer_.samples) {
        ProbeRecordHeader header{};
        header.cycle = sample.cycle;
        header.time = sample.time;
        header.probe = writer_.ids_[p];
        header.values = writer_.values_;
        file.begin(header); // sets the magic, and end() the bytes
        file.put(data, writer_.values_);
        file.end();
        data += writer_.sampleDoubles_;
      }
    }
    for (RecordFile& file : writer_.files_)
      file.flush();
  }

private:
  ProbeWriter& writer_;
  const Buffer& buffer_;
  const std::string name_;
};

ProbeWriter::ProbeWriter(bool async, const std::vector<int>& ids, int values,
                         std::size_t bufferBytes, double writeSeconds)
    : ids_(ids), values_(values), sampleDoubles_(ids.size() * values),
      capacity_(std::max<std::size_t>(
          bufferBytes / (sampleDoubles_ * sizeof(double)), 1)),
      writeSeconds_(writeSeconds),
      files_(ids.size(), RecordFile(kProbeRecordMagic)), output_(async) {}

void ProbeWriter::open(int index, const std::string& stem,
                       const std::string& json, bool isRestart,
                       int firstCycle) {
  files_[index].open(stem, json, {}, isRestart, firstCycle);
}

void ProbeWriter::add(int cycle, double time, const double* data) {
  output_.poll(); // the error of an earlier write
  Buffer& buffer = buffers_[filling_];
  const auto now = std::chrono::steady_clock::now();
  if (buffer.samples.empty())
    firstAdded_ = now;
  buffer.samples.push_back({cycle, time});
  buffer.data.insert(buffer.data.end(), data, data + sampleDoubles_);
  const bool full = buffer.samples.size() >= capacity_;
  const bool old =
      std::chrono::duration<double>(now - firstAdded_).count() >= writeSeconds_;
  if (full || (old && !output_.hasReaders(1u << (1 - filling_))))
    submit();
}

void ProbeWriter::flush() {
  if (!buffers_[filling_].samples.empty())
    submit();
  output_.drain();
}

void ProbeWriter::submit() {
  output_.submit(OutputLane::Probes,
                 std::make_unique<WriteJob>(*this, buffers_[filling_]),
                 1u << filling_);
  filling_ = 1 - filling_;
  output_.waitForReaders(1u << filling_);
  buffers_[filling_].samples.clear();
  buffers_[filling_].data.clear();
}
