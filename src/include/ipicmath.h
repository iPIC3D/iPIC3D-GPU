/* iPIC3D was originally developed by Stefano Markidis and Giovanni Lapenta.
 * This release was contributed by Alec Johnson and Ivy Bo Peng.
 * Publications that use results from iPIC3D need to properly cite
 * 'S. Markidis, G. Lapenta, and Rizwan-uddin. "Multi-scale simulations of
 * plasma with iPIC3D." Mathematics and Computers in Simulation 80.7 (2010):
 * 1509-1519.'
 *
 *        Copyright 2015 KTH Royal Institute of Technology
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef IPIC_MATH_H
#define IPIC_MATH_H
#include "assert.h"
#include "cudaTypeDef.cuh" // __host__, __device__
#include "math.h"
#include <cstdint>
#include <string.h> // memcpy

namespace iPic3D {
inline constexpr double FourPI = 4.0 * M_PI;

// Physical species have finite, nonzero qom, validated by Collective.
constexpr double chargeSign(double qom) { return qom < 0.0 ? -1.0 : 1.0; }

// Validation and rejection must round the same way on host and device.
// With zero thermal spread a rejected velocity can never change on retry.
__host__ __device__ inline double speedSquared(double u, double v, double w) {
  return fma(w, w, fma(v, v, u * u));
}

/** The splitmix64 finalizer: a bijection of 64-bit values that spreads
 *  every input bit over the output. */
__host__ __device__ inline std::uint64_t mix64(std::uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

/** The bits of a double. */
__host__ __device__ inline std::uint64_t bitsOf(double x) {
  std::uint64_t bits;
  memcpy(&bits, &x, sizeof bits);
  return bits;
}
/** A hash of a position, with a seed: 64 random bits per particle. */
__host__ __device__ inline std::uint64_t
hashPosition(std::uint64_t seed, double x, double y, double z) {
  return mix64(mix64(mix64(seed ^ bitsOf(x)) ^ bitsOf(y)) ^ bitsOf(z));
}
} // namespace iPic3D

// valid if roundup power is representable.
inline int pow2roundup(int x) {
  assert(x >= 0);
  // if (x < 0)
  //     return 0;
  --x;
  x |= x >> 1;
  x |= x >> 2;
  x |= x >> 4;
  x |= x >> 8;
  x |= x >> 16;
  return x + 1;
}

// does not work if highest non-sign bit is set
inline int pow2rounddown(int x) {
  assert(x >= 0);
  // if (x < 0)
  //     return 0;

  // set all bits below highest bit
  x |= x >> 1;
  x |= x >> 2;
  x |= x >> 4;
  x |= x >> 8;
  x |= x >> 16;
  // set the bit higher than the highest bit
  x++;
  // shift it down and return it
  return (x >> 1);
}

// add or subtract multiples of L until x lies
// between 0 and L.
//
/** RIFAI QUESTA PARTE questo e' la tomba delle performance*/
// inline void MODULO(double *x, double L)
//{
//   *x = *x - floor(*x / L) * L;
// }
//  version of previous method that assumes Linv = 1/L
//  (faster if 1/L is precomputed)
/** The periodic wrap of a coordinate into [0, L], with Linv = 1 / L: the host
 *  exchange and the mover (on an axis where the rank is its own neighbour)
 *  use it.  The coordinate may have another precision than the lengths. */
template <typename T, typename U>
__host__ __device__ inline T modulo(T x, U L, U Linv) {
  return x - floor(x * Linv) * L;
}

/** A speed a particle may have, from its square and c^2: strictly below c
 *  (at c the Lorentz factor is infinite).  The one rule of the drift check
 *  of the initial state, the open-inflow check of the input and the
 *  samplers of the loaders and of the injection: every particle starts its
 *  first push below c (Collective::pushReach). */
__host__ __device__ inline bool subluminal(double speedSq, double cSq) {
  return speedSq < cSq;
}

#endif // IPIC_MATH_H
