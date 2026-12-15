#include "sparseBins.cuh"

#include "dataAnalysisConfig.cuh"

#include <algorithm>
#include <climits>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace sparseBins {

// ======= Kernels =======
// The bins of each region in blocks of kCompactBlockBins consecutive bins,
// none across two regions: CUDA block blk handles block blk %
// blocksPerRegion of region blk / blocksPerRegion, in kCompactRounds rounds
// of kCompactThreads bins; launch kCompactThreads threads per block.

/** Number of non-empty bins of each block of bins. */
__global__ void countNonEmptyKernel(const binType* bins, int regionBins,
                                    int blocksPerRegion, int* blockCount) {
  const binType* region =
      bins + (size_t)(blockIdx.x / blocksPerRegion) * regionBins;
  const int firstBin = blockIdx.x % blocksPerRegion * kCompactBlockBins;
  int count = 0;
  for (int round = 0; round < kCompactRounds; round++) {
    const int bin = firstBin + round * kCompactThreads + threadIdx.x;
    count += __syncthreads_count(bin < regionBins && region[bin] > 0);
  }
  if (threadIdx.x == 0)
    blockCount[blockIdx.x] = count;
}

/** In-place exclusive scan with the total at blockCount[numBlocks].
 *  One block of kScanThreads. Each warp owns a consecutive strip and
 *  reads it one coalesced row at a time, including a zero-padded tail. */
__global__ void scanBinBlocksKernel(int* blockCount, int numBlocks,
                                    int* packedOffsets, int regions,
                                    int blocksPerRegion) {
  constexpr int warps = kScanThreads / WARP_SIZE;
  static_assert(kScanThreads % WARP_SIZE == 0 && warps <= WARP_SIZE);
  __shared__ int warpEnd[warps];
  const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
  const auto inclusive = [lane](int value) {
    for (int d = 1; d < WARP_SIZE; d *= 2) {
      const int prev = __shfl_sync(WARP_FULL_MASK, value,
                                   (lane - d) & (WARP_SIZE - 1));
      if (lane >= d)
        value += prev;
    }
    return value;
  };

  const int rows = getGridSize(numBlocks, kScanThreads);
  const int begin = warp * WARP_SIZE * rows;
  const int end = min(begin + WARP_SIZE * rows, numBlocks);
  int sum = 0;
  // NVCC otherwise expands 16 loads. HIP keeps this loop compact by default.
#ifndef HIPIFLY
#pragma unroll 4
#endif
  for (int b = begin + lane; b < end; b += WARP_SIZE)
    sum += blockCount[b];
  sum = warp_reduce_sum(sum);
  if (lane == 0)
    warpEnd[warp] = sum;
  __syncthreads();

  // The first warp scans the strip totals before any strip is overwritten.
  if (warp == 0) {
    const int prefix = inclusive(lane < warps ? warpEnd[lane] : 0);
    if (lane < warps)
      warpEnd[lane] = prefix;
  }
  __syncthreads();

  int carry = warp == 0 ? 0 : warpEnd[warp - 1];
#pragma unroll 1
  for (int row = begin; row < end; row += WARP_SIZE) {
    const int b = row + lane;
    const int count = b < end ? blockCount[b] : 0;
    const int prefix = inclusive(count);
    if (b < end)
      blockCount[b] = carry + prefix - count;
    carry += __shfl_sync(WARP_FULL_MASK, prefix, WARP_SIZE - 1);
  }
  if (threadIdx.x == 0)
    blockCount[numBlocks] = warpEnd[warps - 1];

  // The host needs only the region boundaries. Keep the full scan for
  // scatter and bin centres, and gather the boundaries in this same block.
  if (packedOffsets) {
    __syncthreads();
    for (int r = threadIdx.x; r <= regions; r += blockDim.x)
      packedOffsets[r] = blockCount[r * blocksPerRegion];
  }
}

/** The content and the index in its region of every non-empty bin of a
 *  block of bins at blockOffset + its rank in the block: the bins keep
 *  their order. */
__global__ void scatterNonEmptyKernel(const binType* bins, int regionBins,
                                      int blocksPerRegion,
                                      const int* blockOffset, binType* weight,
                                      int* binIndex) {
  __shared__ int warpTotal[kCompactThreads / WARP_SIZE];
  const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
  const unsigned long long lanesBelow = (1ull << lane) - 1;
  const binType* region =
      bins + (size_t)(blockIdx.x / blocksPerRegion) * regionBins;
  const int firstBin = blockIdx.x % blocksPerRegion * kCompactBlockBins;

  int next = blockOffset[blockIdx.x];
  for (int round = 0; round < kCompactRounds; round++) {
    const int bin = firstBin + round * kCompactThreads + threadIdx.x;
    const bool keep = bin < regionBins && region[bin] > 0;
    const unsigned long long ballot = __ballot_sync(WARP_FULL_MASK, keep);
    if (lane == 0)
      warpTotal[warp] = __popcll(ballot);
    __syncthreads();

    int rank = __popcll(ballot & lanesBelow), roundTotal = 0;
    for (int w = 0; w < kCompactThreads / WARP_SIZE; w++) {
      rank += w < warp ? warpTotal[w] : 0;
      roundTotal += warpTotal[w];
    }
    if (keep) {
      weight[next + rank] = region[bin];
      binIndex[next + rank] = bin;
    }
    next += roundTotal;
    __syncthreads(); // warpTotal is rewritten by the next round
  }
}

// ======= SparseBins =======

SparseBins::SparseBins(int regions, int regionBins)
    : regions(regions), regionBins(regionBins),
      regionBlocks(getGridSize(regionBins, kCompactBlockBins)),
      regionOffsets(regions + 1, 0) {
  if ((size_t)regions * regionBins > INT_MAX) // the int offsets and counts
    throw std::invalid_argument("SparseBins: " + std::to_string(regions) +
                                " regions of " + std::to_string(regionBins) +
                                " bins, more than INT_MAX bins");
  blockOffsetCUDA.reserveDiscard((size_t)regions * regionBlocks + 1);
  if (regions > 1 && regionBlocks > 1)
    packedOffsets.reserveDiscard(regionOffsets.size());
}

int SparseBins::compact(const binType* bins, cudaStream_t stream) {
  const int numBlocks = regions * regionBlocks;
  int* blocks = blockOffsetCUDA.devPtr();
  countNonEmptyKernel<<<numBlocks, kCompactThreads, 0, stream>>>(
      bins, regionBins, regionBlocks, blocks);
  scanBinBlocksKernel<<<1, kScanThreads, 0, stream>>>(
      blocks, numBlocks, packedOffsets.devPtr(), regions, regionBlocks);
  cudaErrChk(cudaGetLastError());

  // A single histogram needs only the total. For one block per region
  // (spectra), the block offsets already are the region offsets.
  if (regions == 1)
    cudaErrChk(cudaMemcpyAsync(regionOffsets.data() + 1, blocks + numBlocks,
                               sizeof(int), cudaMemcpyDeviceToHost, stream));
  else {
    const auto& offsets =
        packedOffsets.size() ? packedOffsets : blockOffsetCUDA;
    offsets.copyToHostAsync(regionOffsets.data(), stream);
  }
  cudaErrChk(cudaStreamSynchronize(stream));
  const int nonEmpty = count();

  if ((size_t)nonEmpty > weightCUDA.size()) {
    const size_t capacity =
        DAConfig::grownCapacity(nonEmpty, (size_t)regions * regionBins);
    indexCUDA.reserveDiscard(capacity);
    weightCUDA.reserveDiscard(capacity);
  }
  if (nonEmpty > 0) {
    scatterNonEmptyKernel<<<numBlocks, kCompactThreads, 0, stream>>>(
        bins, regionBins, regionBlocks, blocks, weightCUDA.devPtr(),
        indexCUDA.devPtr());
    cudaErrChk(cudaGetLastError());
  }
  return nonEmpty;
}

std::string
SparseBins::describe(const std::string& rank, const std::string& regionsText,
                     const std::string& binsText, const std::string& rangeName,
                     const std::string& rangeShape, std::uint32_t magic,
                     const std::string& content,
                     std::vector<std::string>& layout) const {
  std::ostringstream scale, encoding;
  scale << std::setprecision(std::numeric_limits<double>::max_digits10)
        << "  \"weight_scale\": " << DAConfig::VELOCITY_WEIGHT_SCALE << ",\n";
  layout = {regionsText, binsText, scale.str()};
  encoding << "  \"index_encoding\": {\"list_dtype\": \""
           << (binIndexBytes(regionBins) == 2 ? dtypeName<std::uint16_t>()
                                              : dtypeName<std::uint32_t>())
           << "\", \"bitmap_bytes\": " << bitmapBytes(regionBins) << "},\n";
  using Header = SparseRecordHeader;
  return describeRecords(
      rank + regionsText + binsText + scale.str() + encoding.str(), magic,
      {{"magic", dtypeName<decltype(Header::magic)>(), ""},
       {"cycle", dtypeName<decltype(Header::cycle)>(), ""},
       {"species", dtypeName<decltype(Header::species)>(), ""},
       {"regions", dtypeName<decltype(Header::regions)>(), ""},
       {"non_empty", dtypeName<decltype(Header::nonEmpty)>(), ""},
       {"index_bytes", dtypeName<decltype(Header::indexBytes)>(), ""},
       {"record_bytes", dtypeName<decltype(Header::bytes)>(), ""}},
      {{rangeName, dtypeName<double>(), rangeShape},
       {"counts", dtypeName<std::uint32_t>(), "\"regions\""},
       {"weights", dtypeName<binType>(), "\"non_empty\""},
       {"index", dtypeName<std::uint8_t>(), "\"index_bytes\""}},
      content + "; index region after region: the bins of its weights, as "
                "their counts[r] indices (index_encoding list_dtype) or, when "
                "those take more than index_encoding bitmap_bytes, as the "
                "bitmap of the region (bit b % 8 of byte b / 8 set for a "
                "non-empty bin b)");
}

void SparseBins::writeRecord(RecordFile& file, int species, int cycle,
                             const double* range, std::size_t rangeSize,
                             cudaStream_t stream) {
  const int nonEmpty = count();
  if (nonEmpty == 0) // a record says something only with bins
    return;
  // the staging as large as the device arrays, which grow with a margin
  const size_t capacity = weightCUDA.size();
  if (weightHost.size() < capacity) {
    weightHost.resize(capacity);
    indexHost.resize(capacity);
  }
  cudaErrChk(cudaMemcpyAsync(weightHost.data(), weightCUDA.devPtr(),
                             sizeof(binType) * nonEmpty, cudaMemcpyDeviceToHost,
                             stream));
  cudaErrChk(cudaMemcpyAsync(indexHost.data(), indexCUDA.devPtr(),
                             sizeof(int) * nonEmpty, cudaMemcpyDeviceToHost,
                             stream));
  counts.resize(regions);
  for (int r = 0; r < regions; r++)
    counts[r] = regionOffsets[r + 1] - regionOffsets[r];
  cudaErrChk(cudaStreamSynchronize(stream));
  encodeBinIndex(counts, indexHost.data(), regionBins, encodedIndex);
  file.begin(SparseRecordHeader{0, cycle, species, (std::uint32_t)regions,
                                (std::uint32_t)nonEmpty,
                                (std::uint32_t)encodedIndex.size(), 0});
  file.put(range, rangeSize);
  file.put(counts.data(), counts.size());
  file.put(weightHost.data(), nonEmpty);
  file.put(encodedIndex.data(), encodedIndex.size());
  file.end();
}

} // namespace sparseBins
