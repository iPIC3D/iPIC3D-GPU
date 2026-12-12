#ifndef IPIC3D_FAST_DIV_CUH
#define IPIC3D_FAST_DIV_CUH

#include "cudaTypeDef.cuh"
#include <cstdint>

/** Division by d >= 1 fixed at launch, for 0 <= n < 2^31: n / d =
 *  (umulhi(n, mul) + n) >> shift, the round-up reciprocal 2^(32+shift) / d
 *  with its 33rd bit implicit (Granlund-Montgomery).  The same operations
 *  work for d = 1. Empty ranges can carry d = 0 and are never decoded. */
struct FastDiv {
  int d;
  unsigned mul, shift;
  FastDiv(int divisor = 1) : d(divisor), mul(1), shift(0) {
    if (d <= 1)
      return;
    unsigned l = 0; // ceil(log2(d))
    while ((1u << l) < static_cast<unsigned>(d))
      l++;
    mul = static_cast<unsigned>((std::uint64_t(1) << (32 + l)) / d + 1);
    shift = l;
  }
  __host__ __device__ static inline int divide(int n, unsigned mul,
                                               unsigned shift) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const unsigned hi = __umulhi(static_cast<unsigned>(n), mul);
#else
    const unsigned hi = static_cast<unsigned>(
        (std::uint64_t(static_cast<unsigned>(n)) * mul) >> 32);
#endif
    return static_cast<int>((hi + static_cast<unsigned>(n)) >> shift);
  }
  __host__ __device__ int div(int n) const { return divide(n, mul, shift); }
};

#endif
