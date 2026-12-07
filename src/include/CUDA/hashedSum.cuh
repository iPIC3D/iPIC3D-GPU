#ifndef HASHED_SUM_CUH
#define HASHED_SUM_CUH

#include "cudaTypeDef.cuh"

/** Spread counter contention across ten buckets. A particle keeps its index
 *  within its bucket until extraction or compaction computes its final slot. */
class hashedSum {
public:
  static constexpr int bucketCount = 10;
  using Buckets = int[bucketCount];

  __host__ __device__ static unsigned bucketOf(unsigned key) {
    return key % bucketCount;
  }

#if defined(__CUDACC__) || defined(__HIPCC__)
  __device__ int add(unsigned key) {
    return atomicAdd(&counts_[bucketOf(key)], 1);
  }
#endif

  __host__ __device__ int getIndex(unsigned key, int slot) const {
    for (unsigned i = 0; i < bucketOf(key); ++i)
      slot += counts_[i];
    return slot;
  }

  int getSum() const {
    int sum = 0;
    for (int count : counts_)
      sum += count;
    return sum;
  }

  /** First output slot of each bucket, and the next free slot after them. */
  int writeOffsets(Buckets& offsets, int next) const {
    for (int i = 0; i < bucketCount; ++i) {
      offsets[i] = next;
      next += counts_[i];
    }
    return next;
  }

private:
  Buckets counts_{};
};

#endif // HASHED_SUM_CUH
