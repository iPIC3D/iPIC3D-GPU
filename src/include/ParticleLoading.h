#ifndef IPIC3D_PARTICLE_LOADING_H
#define IPIC3D_PARTICLE_LOADING_H

#include "FastDiv.cuh"
#include "NodeInterpolation.h"
#include "ParticleIDGenerator.cuh"
#include "ipicfwd.h"
#include "ipicmath.h"

namespace iPic3D::loading {

struct Index {
  int x, y, z;
};
struct Vector {
  double x, y, z;
  __host__ __device__ double squared() const { return speedSquared(x, y, z); }
};

template <class Arrays>
__host__ __device__ inline void
storeParticle(Arrays& dst, uint32_t i, Vector x, Vector v, double q,
              const ParticleIDGenerator& ids,
              ParticleIDGenerator::counter_type seq) {
  dst.u[i] = v.x;
  dst.v[i] = v.y;
  dst.w[i] = v.z;
  dst.q[i] = q;
  dst.x[i] = x.x;
  dst.y[i] = x.y;
  dst.z[i] = x.z;
  if (dst.tracksParticleID())
    dst.id[i] = ids.idFromSequence(seq);
}

struct Site {
  Index cell; // local, interior begins at 1
  Index sub;  // zero based
  int subIndex;
};

// The interior, a disjoint inflow slab and the subcells all run fastest
// along z. Recover the remainders from the two exact quotients.
__host__ __device__ inline Index
decode(int p, const FastDiv& ny, const FastDiv& nz, Index first = {0, 0, 0}) {
  const int row = nz.div(p), x = ny.div(row);
  return {first.x + x, first.y + (row - x * ny.d), first.z + (p - row * nz.d)};
}

struct Lattice {
  struct {
    int x = 0;
    FastDiv y, z;
    Vector inverse{x ? 1. / x : 0., y.d ? 1. / y.d : 0., z.d ? 1. / z.d : 0.};

    // Precompute reciprocals once. An FMA residual corrects the product to
    // the same rounding as (sub + 1/2) / count. For 31-bit counts a non-tie
    // is at least 2^-32 ulp from a midpoint, beyond the correction error.
    __host__ __device__ Vector fractions(Index sub) const {
      const auto fraction = [](double a, double n, double inv) {
        const double q = a * inv;
        return fma(fma(-q, n, a), inv, q);
      };
      return {fraction(sub.x + .5, x, inverse.x),
              fraction(sub.y + .5, y.d, inverse.y),
              fraction(sub.z + .5, z.d, inverse.z)};
    }
  } perCell;
  Index offset;
  FastDiv count;
  int globalY, globalZ;
  Vector spacing, step;

  __host__ __device__ Site subcell(Index cell, int sub) const {
    return {cell, decode(sub, perCell.y, perCell.z), sub};
  }
  __host__ __device__ Site site(int p, const FastDiv& ny, const FastDiv& nz,
                                Index first = {1, 1, 1}) const {
    const int cell = count.div(p), sub = p - cell * count.d;
    return subcell(decode(cell, ny, nz, first), sub);
  }
  __host__ __device__ Index global(Index cell) const {
    return {offset.x + (cell.x - 1), offset.y + (cell.y - 1),
            offset.z + (cell.z - 1)};
  }
  __host__ __device__ uint64_t cellKey(Index cell) const {
    const auto g = global(cell);
    return (uint64_t(g.x) * globalY + g.y) * globalZ + g.z;
  }
  __host__ __device__ uint64_t slot(Site s) const {
    return cellKey(s.cell) * count.d + s.subIndex;
  }
  __host__ __device__ Vector position(Index sub, Vector corner,
                                      Vector phase) const {
    return {(sub.x + phase.x) * step.x + corner.x,
            (sub.y + phase.y) * step.y + corner.y,
            (sub.z + phase.z) * step.z + corner.z};
  }
};

// The startup and thermal-wall laws truncate the Box-Muller radius.
// Exosphere pairs use an untruncated law and a separate shared draw order.
__host__ __device__ inline double maxwellianRadius(double uniform) {
  return sqrt(-2. * log(1. - .999999 * uniform));
}

__host__ __device__ inline Vector cylindrical(double radius, double phase,
                                              double z) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  double sn, cs;
  sincos(phase, &sn, &cs);
  return {radius * cs, radius * sn, z};
#else
  return {radius * cos(phase), radius * sin(phase), z};
#endif
}

template <class Uniform>
__host__ __device__ inline Vector normal(Uniform draw) {
  const double a = maxwellianRadius(draw());
  const double alpha = 2. * M_PI * draw();
  const double b = maxwellianRadius(draw());
  const double beta = 2. * M_PI * draw();
  return cylindrical(a, alpha, b * cos(beta));
}

struct Distribution {
  Vector drift, thermal;

  __host__ __device__ Vector velocity(Vector normal) const {
    return {thermal.x * normal.x + drift.x, thermal.y * normal.y + drift.y,
            thermal.z * normal.z + drift.z};
  }

  __host__ __device__ double driftSquared() const {
    const double sq = drift.squared();
    return isnan(sq) ? INFINITY : sq;
  }

  __host__ __device__ bool validThermal() const {
    return isfinite(thermal.x) && isfinite(thermal.y) && isfinite(thermal.z);
  }

  // Call only after validating the drift and thermal widths.
  template <class Uniform>
  __host__ __device__ Vector sample(double cSq, Uniform draw) const {
    Vector v;
    do {
      v = velocity(normal(draw));
    } while (!subluminal(v.squared(), cSq));
    return v;
  }
};

struct Source {
  Lattice lattice;
  Distribution distribution;
  double cSq;
};

enum class Profile { Uniform, DoubleHarris, Current, LocalThermal, Pitch };
Profile profile(const Collective& col, int species);
__host__ __device__ constexpr bool usesCurrent(Profile p) {
  return p == Profile::Current || p == Profile::LocalThermal;
}

// Read-only node slices, either all on the host or all on the device.
struct Nodes {
  const double *rho, *jx, *jy, *jz, *pxx, *pyy, *pzz;
  int ny, nz;

  __host__ __device__ int origin(Index c) const {
    return stencilIdx(c.x, c.y, c.z, ny, nz);
  }

  __host__ __device__ double cellDensity(Index c) const {
    // Use the same base as subcell interpolation to reuse the eight loads.
    const auto* base = rho + origin(c);
    return interpN2CAt(base, 0, 0, 0, ny, nz);
  }
};

struct Initial {
  Source source;
  Profile profile;
  int species, count;
  FastDiv ny, nz; // interior cell extents
  Vector start;
  double chargeSign, chargeFactor, halfLy;
  double parallel, perpendicular; // pitch-angle species only
  ParticleIDGenerator::counter_type base;

  __host__ __device__ Vector position(Site s) const {
    const auto h = source.lattice.spacing;
    const Vector corner{start.x + (s.cell.x - 1) * h.x,
                        start.y + (s.cell.y - 1) * h.y,
                        start.z + (s.cell.z - 1) * h.z};
    return source.lattice.position(s.sub, corner, {.5, .5, .5});
  }
  __host__ __device__ Distribution prescribed(double y) const {
    auto d = source.distribution;
    if (profile == Profile::DoubleHarris && y > halfLy)
      d.drift.z = -d.drift.z;
    return d;
  }
  template <class Uniform>
  __host__ __device__ Vector velocity(Profile mode, const Distribution& d,
                                      Uniform draw) const {
    if (mode == Profile::Pitch)
      return cylindrical(perpendicular, 2. * M_PI * draw(), parallel);
    return d.sample(source.cSq, draw);
  }
};

// Interpolate J and rho separately before division. The particle charge uses
// the cell mean instead, identical for all subcells.
__host__ __device__ inline Distribution currentDistribution(const Initial& load,
                                                            const Nodes& nodes,
                                                            Site site,
                                                            bool localThermal) {
  Distribution d = load.source.distribution;
  const auto f = load.source.lattice.perCell.fractions(site.sub);
  const int row = nodes.nz, plane = nodes.ny * row;
  const int origin = nodes.origin(site.cell);
  const auto interpolate = [&](const double* field) {
    const auto* v = field + origin;
    const auto line = [&](int i) { return (1. - f.z) * v[i] + f.z * v[i + 1]; };
    return (1. - f.x) * ((1. - f.y) * line(0) + f.y * line(row)) +
           f.x * ((1. - f.y) * line(plane) + f.y * line(plane + row));
  };
  const double rho = interpolate(nodes.rho);
  const auto drift = [&](const double* current) {
    const double j = interpolate(current);
    return j == 0. ? 0. : j / (load.chargeSign * rho);
  };
  d.drift = {drift(nodes.jx), drift(nodes.jy), drift(nodes.jz)};
  if (localThermal && rho > 0.)
    d.thermal = {sqrt(interpolate(nodes.pxx) / rho),
                 sqrt(interpolate(nodes.pyy) / rho),
                 sqrt(interpolate(nodes.pzz) / rho)};
  return d;
}

// The host supplies the runtime profile. Each GPU specialization passes
// a constant here, with both prescribed drifts sharing the uniform path.
template <class Reject>
__host__ __device__ inline bool
prepareDistribution(Profile mode, const Initial& load, const Nodes& nodes,
                    Site site, double y, Distribution& d, Reject reject) {
  if (!usesCurrent(mode)) {
    d = load.prescribed(y);
    return true;
  }
  const bool local = mode == Profile::LocalThermal;
  d = currentDistribution(load, nodes, site, local);
  // Never enter rejection sampling with invalid local parameters.
  const double sq = d.driftSquared();
  if (!subluminal(sq, load.source.cSq)) {
    reject(sq, false);
    return false;
  }
  if (local && !d.validThermal()) {
    reject(INFINITY, true);
    return false;
  }
  return true;
}

// Particle counts and the number of ranks are both bounded by INT_MAX.
// Global slots therefore fit below bit 63, even on an uneven decomposition.
inline constexpr uint64_t kInitialStream = uint64_t{1} << 63;

} // namespace iPic3D::loading

#endif
