/** GPU regressions for energy ordering, rank-local charge conservation,
 *  diagnostics and reflection on spherical and cylindrical planets. */

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "arrayCUDA.cuh"
#include "planetKernel.cuh"

// ─── helpers ───────────────────────────────────────────────────

/** One value to the device. */
template <typename T> static void setDevice(T* device, const T& value) {
  const PinnedVector<T> host(1, value);
  cudaErrChk(
      cudaMemcpy(device, host.data(), sizeof(T), cudaMemcpyHostToDevice));
}

/** Host copy of n device values. */
template <typename T>
static PinnedVector<T> fromDevice(const T* device, size_t n) {
  PinnedVector<T> host(n);
  if (n)
    cudaErrChk(
        cudaMemcpy(host.data(), device, n * sizeof(T), cudaMemcpyDeviceToHost));
  return host;
}

/** The bitonic network of planetSortByEnergy on the host, over a power of
 *  two of entries: the pairs (i, i + j) of the stages k = 2 .. size and the
 *  steps j = k / 2 .. 1, ascending where (i & k) != 0, descending
 *  elsewhere. */
static void hostBitonicSort(std::vector<cudaParticleType>& keys,
                            std::vector<uint32_t>& values) {
  const int size = (int)keys.size();
  for (int k = 2; k <= size; k <<= 1)
    for (int j = k >> 1; j > 0; j >>= 1)
      for (int i = 0; i < size; i++) {
        if (i & j)
          continue;
        const bool ascending = (i & k) != 0;
        if (ascending ? keys[i] > keys[i + j] : keys[i] < keys[i + j]) {
          std::swap(keys[i], keys[i + j]);
          std::swap(values[i], values[i + j]);
        }
      }
}

/** planetSortByEnergy for n pairs whose keys take few values, so that many
 *  are tied: the sorted keys are descending, every pair is there once with
 *  its key, and the order is that of the network on the host, bit for bit.
 *  The host network gets its padding below any key; the device buffers hold
 *  keys above any pair past the pairs, which the sort must not read. */
static bool sortMatchesReference(int n) {
  const int capacity = planetSortCapacity(n);
  std::mt19937 gen(n);
  std::vector<cudaParticleType> refKeys(capacity, -1e30);
  std::vector<uint32_t> refValues(capacity, 0xFFFFFFFFu);
  for (int i = 0; i < n; i++) {
    refKeys[i] = 0.125 * (gen() % (n / 3 + 2));
    refValues[i] = (uint32_t)i;
  }
  PinnedVector<cudaParticleType> keys(refKeys.begin(), refKeys.end());
  std::fill(keys.begin() + n, keys.end(), 1e30);
  auto d_keys = DeviceArray<cudaParticleType>::fromHost(keys);
  auto d_values = DeviceArray<uint32_t>::fromHost(
      PinnedVector<uint32_t>(refValues.begin(), refValues.end()));
  planetSortByEnergy(d_keys.devPtr(), d_values.devPtr(), n, 0);
  cudaErrChk(cudaDeviceSynchronize());
  const PinnedVector<cudaParticleType> sortedKeys =
      fromDevice(d_keys.devPtr(), n);
  const PinnedVector<uint32_t> sortedValues = fromDevice(d_values.devPtr(), n);

  hostBitonicSort(refKeys, refValues);
  bool ok = true;
  std::vector<bool> seen(n, false);
  for (int i = 0; i < n; i++) {
    const uint32_t value = sortedValues[i];
    ok &= value < (uint32_t)n && !seen[value] && sortedKeys[i] == keys[value] &&
          (i == 0 || sortedKeys[i] <= sortedKeys[i - 1]) &&
          sortedKeys[i] == refKeys[i] && value == refValues[i];
    if (value < (uint32_t)n)
      seen[value] = true;
  }
  return ok;
}

/** The particles of one charge sign that hit the planet, on the device and
 *  ranked as the solver ranks them: planetEnergyKernel per species, the
 *  sort, then the block sums (planetBlockChargeKernel). Its diagnostics, if
 *  any, start from 0 and its survivor counters from -1. */
struct DeviceSet {
  std::vector<PinnedVector<SpeciesParticle>> pcls;
  std::vector<DeviceArray<SpeciesParticle>> arrays;
  PinnedVector<PlanetSpeciesHits> ranges;
  DeviceArray<PlanetSpeciesHits> d_preceding;
  DeviceArray<cudaParticleType> d_energy;
  DeviceArray<uint32_t> d_idx;
  DeviceArray<PlanetCharge> d_blockCharge;
  DeviceArray<cudaParticleType> d_diag; // hit, then absorbed |q| per species
  DeviceArray<int> d_survivors;
  PlanetHits hits{};

  DeviceSet(std::vector<PinnedVector<SpeciesParticle>> species,
            const std::vector<cudaParticleType>& qom, bool diagnostics = true)
      : pcls(std::move(species)) {
    const int nSpecies = (int)pcls.size();
    if (nSpecies == 0)
      return;
    arrays.resize(nSpecies);
    ranges.resize(nSpecies);
    int total = 0;
    for (int s = 0; s < nSpecies; s++) {
      const int n = (int)pcls[s].size();
      arrays[s].reserveDiscard(n);
      arrays[s].copyFromHost(pcls[s].data());
      ranges[s] = {arrays[s].devPtr(), total};
      total += n;
    }
    d_preceding.reserveDiscard(nSpecies - 1);
    d_preceding.copyFromHost(ranges.data());
    d_energy.reserveDiscard(planetSortCapacity(total));
    d_idx.reserveDiscard(planetSortCapacity(total));
    d_blockCharge.reserveDiscard(
        std::max(planetBlockChargeCount(total, nSpecies), (size_t)1));
    if (diagnostics)
      d_diag = DeviceArray<cudaParticleType>::zeroed(2 * size_t(nSpecies));
    d_survivors.reserveDiscard(nSpecies);
    setSurvivors(-1);
    hits = {ranges.back(),
            d_preceding.devPtr(),
            d_idx.devPtr(),
            d_energy.devPtr(),
            d_blockCharge.devPtr(),
            d_diag.devPtr(),
            d_survivors.devPtr(),
            nSpecies,
            total};
    for (int s = 0; s < nSpecies; s++) {
      const int n = (int)pcls[s].size();
      if (n > 0)
        planetEnergyKernel<<<getGridSize(n, DEFAULT_BLOCK_SIZE),
                             DEFAULT_BLOCK_SIZE>>>(
            arrays[s].devPtr(), n, qom[s], 1.0, d_energy.devPtr(),
            d_idx.devPtr(), ranges[s].offset);
    }
    if (total > 0) {
      planetSortByEnergy(d_energy.devPtr(), d_idx.devPtr(), total, 0);
      planetBlockChargeKernel<<<getGridSize(total, DEFAULT_BLOCK_SIZE),
                                DEFAULT_BLOCK_SIZE>>>(hits);
    }
    cudaErrChk(cudaDeviceSynchronize());
  }
  /** The sorted energies and merged indices, on the host. */
  PinnedVector<cudaParticleType> sortedEnergy() const {
    return fromDevice(d_energy.devPtr(), hits.total);
  }
  PinnedVector<uint32_t> sortedIdx() const {
    return fromDevice(d_idx.devPtr(), hits.total);
  }
  /** The diagnostics: hit |q| per species, then absorbed |q|. */
  PinnedVector<cudaParticleType> diag() const {
    return fromDevice(d_diag.devPtr(), 2 * hits.nSpecies);
  }
  /** The survivor counters, on the host; all of them set to a value. */
  PinnedVector<int> survivors() const {
    return fromDevice(d_survivors.devPtr(), hits.nSpecies);
  }
  void setSurvivors(int count) {
    const PinnedVector<int> host(ranges.size(), count);
    d_survivors.copyFromHost(host.data());
  }
  /** The particle of merged index gidx, and its species. */
  const SpeciesParticle& at(uint32_t gidx, int& species) const {
    species = (int)ranges.size() - 1;
    while (species > 0 && (uint32_t)ranges[species].offset > gidx)
      species--;
    return pcls[species][gidx - ranges[species].offset];
  }
  /** The particles the reflection kernel reflects past the cutoff on the
   *  device, per species, in the kernel's order. The survivor counters must
   *  be zero (chargeCutoffKernel, or setSurvivors). */
  std::vector<PinnedVector<SpeciesParticle>>
  reflect(const int* d_cutoff, const PlanetReflection& reflection) const {
    std::vector<PinnedVector<SpeciesParticle>> reflected(hits.nSpecies);
    if (hits.total == 0)
      return reflected;
    DeviceArray<SpeciesParticle> d_out(hits.total);
    planetReflectCompactKernel<<<getGridSize(hits.total, DEFAULT_BLOCK_SIZE),
                                 DEFAULT_BLOCK_SIZE>>>(
        hits, d_cutoff, reflection, d_out.devPtr());
    cudaErrChk(cudaDeviceSynchronize());
    const PinnedVector<int> counts = survivors();
    for (int s = 0; s < hits.nSpecies; s++)
      reflected[s] = fromDevice(d_out.devPtr() + ranges[s].offset, counts[s]);

    return reflected;
  }
};

/** The cutoffs of one cycle (chargeCutoffKernel) for the electron and ion
 *  sets; d_cutoff holds 2 values. */
static void runCutoff(const DeviceSet& e, const DeviceSet& i,
                      PlanetBCState* d_state, int* d_cutoff) {
  chargeCutoffKernel<<<1, 1>>>(e.hits, i.hits, d_state, d_cutoff);
  cudaErrChk(cudaDeviceSynchronize());
}

/** Reference kinetic energy per unit charge, (gamma - 1) c^2 / |qom|,
 *  computed directly in long double. */
static cudaParticleType hostEnergy(const SpeciesParticle& p,
                                   cudaParticleType qom, cudaParticleType c) {
  const long double v2 = (long double)p.get_u() * p.get_u() +
                         (long double)p.get_v() * p.get_v() +
                         (long double)p.get_w() * p.get_w();
  const long double c2 = (long double)c * c;
  const long double gamma = 1.0L / sqrtl(1.0L - v2 / c2);
  return (cudaParticleType)((gamma - 1.0L) * c2 / fabsl((long double)qom));
}

/** The energy a equals b to a relative 1e-12, down to small energies. */
static bool sameEnergy(cudaParticleType a, cudaParticleType b) {
  return fabs(a - b) <= 1e-12 * fabs(b);
}

/** The charge a equals b, of order one or 0, to 1e-12 of max(1, |b|). */
static bool sameCharge(cudaParticleType a, cudaParticleType b) {
  return fabs(a - b) <= 1e-12 * std::max((cudaParticleType)1.0, fabs(b));
}

/** The IDs of particles, sorted. */
static std::vector<cudaPclType_ID>
sortedIds(const PinnedVector<SpeciesParticle>& particles) {
  std::vector<cudaPclType_ID> ids;
  for (const SpeciesParticle& p : particles)
    ids.push_back(p.get_id());
  std::sort(ids.begin(), ids.end());
  return ids;
}

/** Warp reservations can reorder survivors within a species. */
static bool
reflectedIdsMatch(const DeviceSet& set, const PinnedVector<uint32_t>& sorted,
                  int cutoff,
                  const std::vector<PinnedVector<SpeciesParticle>>& reflected) {
  std::vector<std::vector<cudaPclType_ID>> expected(set.hits.nSpecies);
  for (int i = cutoff; i < set.hits.total; ++i) {
    int species;
    const auto& p = set.at(sorted[i], species);
    expected[species].push_back(p.get_id());
  }
  for (int s = 0; s < set.hits.nSpecies; ++s) {
    std::sort(expected[s].begin(), expected[s].end());
    if (expected[s] != sortedIds(reflected[s]))
      return false;
  }
  return true;
}

// ─── printing helpers ──────────────────────────────────────────

static void printParticle(const char* tag, int idx, const SpeciesParticle& p) {
  std::cout << "  " << std::left << std::setw(12) << tag << " [" << std::setw(2)
            << idx << "]"
            << "  pos=(" << std::setw(8) << p.get_x() << ", " << std::setw(8)
            << p.get_y() << ", " << std::setw(8) << p.get_z() << ")"
            << "  vel=(" << std::setw(8) << p.get_u() << ", " << std::setw(8)
            << p.get_v() << ", " << std::setw(8) << p.get_w() << ")"
            << "  q=" << std::setw(8) << p.get_q() << "\n";
}

static void printSeparator(const char* title) {
  std::cout << "\n═══════════════════════════════════════════════════\n"
            << " " << title
            << "\n═══════════════════════════════════════════════════\n";
}

static void check(bool ok, const std::string& what, bool& allPassed) {
  if (ok) {
    std::cout << "  ok    " << what << "\n";
  } else {
    std::cerr << "  *** FAIL: " << what << " ***\n";
    allPassed = false;
  }
}

static PlanetBCState readState(const PlanetBCState* d_state) {
  return fromDevice(d_state, 1)[0];
}

/** Radius at which a reflected particle that ended its push at distance r from
 *  the centre is placed: max(m R, 2R - r), m = PlanetReflectMinRadius. */
static double expectedReflectedRadius(double r, double R, double m = 1.05) {
  return std::max(m * R, 2.0 * R - r);
}

/** Distance from the planet centre and outward unit normal at a position; for
 *  the 2D circle (doSphere == 2) both in the x-z plane. */
static double planetNormalAt(const SpeciesParticle& p, int doSphere, double ox,
                             double oy, double oz, double nv[3]) {
  const double d[3] = {p.get_x() - ox, doSphere == 1 ? p.get_y() - oy : 0.0,
                       p.get_z() - oz};
  const double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  for (int k = 0; k < 3; k++)
    nv[k] = d[k] / r;
  return r;
}

/** Orthonormal tangent basis (t1, t2) of the unit normal nv, built as in the
 *  diffuse kernel; for an x-z plane normal t1 or t2 is the y axis. */
static void tangentBasis(const double nv[3], double t1[3], double t2[3]) {
  if (std::fabs(nv[0]) < 0.9) {
    const double l = std::sqrt(nv[1] * nv[1] + nv[2] * nv[2]);
    t1[0] = 0, t1[1] = nv[2] / l, t1[2] = -nv[1] / l;
  } else {
    const double l = std::sqrt(nv[0] * nv[0] + nv[2] * nv[2]);
    t1[0] = -nv[2] / l, t1[1] = 0, t1[2] = nv[0] / l;
  }
  t2[0] = nv[1] * t1[2] - nv[2] * t1[1];
  t2[1] = nv[2] * t1[0] - nv[0] * t1[2];
  t2[2] = nv[0] * t1[1] - nv[1] * t1[0];
}

/** Run the reflection kernel, specular or diffuse, on one species with every
 *  particle surviving (cutoff 0), placed at max(m R, 2R - r).  Returns the
 *  compacted output, in the kernel's order. */
static PinnedVector<SpeciesParticle>
reflectAll(const PinnedVector<SpeciesParticle>& in, bool diffuse, int doSphere,
           cudaCommonType ox, cudaCommonType oy, cudaCommonType oz,
           cudaCommonType R, cudaCommonType m = 1.05, uint32_t seed = 12345u) {
  DeviceSet set({in}, {-1.0});
  set.setSurvivors(0);
  auto d_cutoff = DeviceArray<int>::fromHost({0});
  const PlanetReflection reflection = {ox, oy,       oz,      R,
                                       m,  doSphere, diffuse, seed};
  PinnedVector<SpeciesParticle> out =
      set.reflect(d_cutoff.devPtr(), reflection)[0];

  return out;
}

/** Diffuse reflection of n electrons that ended their push inside the planet
 *  at distances uniform in [0, R) from the centre, with random velocities,
 *  all survivors (cutoff 0): the speed and, for the 2D circle in the x-z
 *  plane, y are kept; the particles sit at max(1.05 R, 2R - r) moving
 *  outward; mu = cos θ about the outward normal follows the Lambert law,
 *  <mu> = 2/3 and mu² uniform; the two tangential direction cosines have mean
 *  0 and mean square 1/4.  The bounds are 5 standard deviations, and
 *  1.95 / sqrt(n) (0.1 %) for the KS distance. */
static bool diffuseReflectionCase(int doSphere, cudaCommonType ox,
                                  cudaCommonType oy, cudaCommonType oz,
                                  cudaCommonType R) {
  const int n = 200000;
  std::mt19937_64 gen(17 + doSphere);
  std::normal_distribution<double> normal;
  PinnedVector<SpeciesParticle> in(n);
  for (int i = 0; i < n; i++) {
    double d[3] = {normal(gen), doSphere == 1 ? normal(gen) : 0.0, normal(gen)};
    const double len = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    const double r0 = R * std::uniform_real_distribution<double>()(gen);
    in[i].set(0.1 * normal(gen), 0.1 * normal(gen), 0.1 * normal(gen), -1.0,
              ox + r0 * d[0] / len,
              doSphere == 1 ? oy + r0 * d[1] / len : oy + 0.3,
              oz + r0 * d[2] / len, (cudaPclType_ID)i);
  }
  const PinnedVector<SpeciesParticle> out =
      reflectAll(in, true, doSphere, ox, oy, oz, R);
  const int count = (int)out.size();

  double errSpeed = 0, errRadius = 0, errRay = 0, errY = 0, minMu = 1;
  double sMu = 0, sT1 = 0, sT2 = 0, sT1q = 0, sT2q = 0;
  std::vector<double> mu2;
  mu2.reserve(n);
  for (int i = 0; i < count; i++) {
    const SpeciesParticle& p = out[i];
    const SpeciesParticle& q = in[p.get_id()];
    double nv[3], nq[3];
    const double r = planetNormalAt(p, doSphere, ox, oy, oz, nv);
    const double rq = planetNormalAt(q, doSphere, ox, oy, oz, nq);
    const double v[3] = {p.get_u(), p.get_v(), p.get_w()};
    const double s = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    const double s0 = std::sqrt(q.get_u() * q.get_u() + q.get_v() * q.get_v() +
                                q.get_w() * q.get_w());
    errSpeed = std::max(errSpeed, std::fabs(s - s0) / s0);
    errRadius =
        std::max(errRadius, std::fabs(r - expectedReflectedRadius(rq, R)) / R);
    for (int k = 0; k < 3; k++)
      errRay = std::max(errRay, std::fabs(nv[k] - nq[k]));
    if (doSphere == 2)
      errY = std::max(errY, std::fabs(p.get_y() - q.get_y()));
    double t1[3], t2[3];
    tangentBasis(nv, t1, t2);
    const double mu = (v[0] * nv[0] + v[1] * nv[1] + v[2] * nv[2]) / s;
    const double e1 = (v[0] * t1[0] + v[1] * t1[1] + v[2] * t1[2]) / s;
    const double e2 = (v[0] * t2[0] + v[1] * t2[1] + v[2] * t2[2]) / s;
    minMu = std::min(minMu, mu);
    sMu += mu;
    sT1 += e1;
    sT2 += e2;
    sT1q += e1 * e1;
    sT2q += e2 * e2;
    mu2.push_back(mu * mu);
  }
  std::sort(mu2.begin(), mu2.end());
  double ks = 0;
  for (size_t i = 0; i < mu2.size(); i++)
    ks = std::max({ks, std::fabs((i + 1.0) / mu2.size() - mu2[i]),
                   std::fabs((double)i / mu2.size() - mu2[i])});
  const double N = count, meanMu = sMu / N;
  const double sigMu = std::sqrt(1.0 / 18.0 / N), sigT = std::sqrt(0.25 / N),
               sigTq = std::sqrt(1.0 / 16.0 / N);
  const char* geom = doSphere == 1 ? "3D sphere" : "2D circle";
  std::cout << "  " << geom << ": <mu> = " << meanMu << " (2/3), KS " << ks
            << ", tangential means " << sT1 / N << " " << sT2 / N
            << ", mean squares " << sT1q / N << " " << sT2q / N
            << " (1/4), speed error " << errSpeed << ", radius error "
            << errRadius << ", ray error " << errRay << ", min mu " << minMu
            << "\n";
  bool ok = count == n;
  ok &= errSpeed < 1e-12 && errRadius < 1e-12 && errRay < 1e-12 &&
        errY == 0.0 && minMu > 0.0;
  ok &= std::fabs(meanMu - 2.0 / 3.0) < 5 * sigMu;
  ok &= ks < 1.95 / std::sqrt(N);
  ok &= std::fabs(sT1 / N) < 5 * sigT && std::fabs(sT2 / N) < 5 * sigT;
  ok &= std::fabs(sT1q / N - 0.25) < 5 * sigTq &&
        std::fabs(sT2q / N - 0.25) < 5 * sigTq;
  return ok;
}

/** Specular reflection geometry for one geometry and PlanetReflectMinRadius
 *  m.  Particles end their push on five rays (in 2D in the x-z plane, y
 *  offsets kept) at r = 0.999, 0.97, 0.9, 0.5, 0.05 R (with m = 1.05 the
 *  first two are placed at m R, the others at 2R - r), each with an inward,
 *  an outward and a tangential velocity.  Checks: the particle is on the ray
 *  of its end point at max(m R, 2R - r), 2D keeps y, |v| and the tangential
 *  component are kept, v'·n = |v·n|, and an outward velocity is unchanged bit
 *  for bit. */
static bool specularGeometryCase(int doSphere, cudaCommonType ox,
                                 cudaCommonType oy, cudaCommonType oz,
                                 cudaCommonType R, cudaCommonType m) {
  const double rays3D[][3] = {
      {1, 0, 0}, {0, 0, -1}, {0.6, -0.8, 0}, {1, 2, -2}, {-2, 3, 6}};
  const double rays2D[][3] = {
      {1, 0, 0}, {0, 0, -1}, {0.6, 0, 0.8}, {-0.8, 0, -0.6}, {-1, 0, 3}};
  const double radii[] = {0.999, 0.97, 0.9, 0.5, 0.05}; // r / R
  // velocity components along (n, t1, t2)
  enum { INWARD, OUTWARD, TANGENTIAL, NUM_KINDS };
  const double velNT[NUM_KINDS][3] = {
      {-0.3, 0.2, -0.1}, {0.25, -0.15, 0.05}, {0, 0.3, 0.1}};

  PinnedVector<SpeciesParticle> in;
  std::vector<int> kind;
  for (int a = 0; a < 5; a++) {
    const double* ray = doSphere == 1 ? rays3D[a] : rays2D[a];
    const double len =
        std::sqrt(ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2]);
    const double nv[3] = {ray[0] / len, ray[1] / len, ray[2] / len};
    double t1[3], t2[3];
    tangentBasis(nv, t1, t2);
    for (double rr : radii) {
      for (int k = 0; k < NUM_KINDS; k++) {
        double v[3];
        for (int c = 0; c < 3; c++)
          v[c] =
              velNT[k][0] * nv[c] + velNT[k][1] * t1[c] + velNT[k][2] * t2[c];
        const int id = (int)in.size();
        const double y =
            doSphere == 1 ? oy + rr * R * nv[1] : oy + 0.3 + 0.01 * id;
        SpeciesParticle p;
        p.set(v[0], v[1], v[2], -1.0, ox + rr * R * nv[0], y,
              oz + rr * R * nv[2], (cudaPclType_ID)id);
        in.push_back(p);
        kind.push_back(k);
      }
    }
  }
  const PinnedVector<SpeciesParticle> out =
      reflectAll(in, false, doSphere, ox, oy, oz, R, m);

  int nOutwardChanged = 0;
  double errRadius = 0, errRay = 0, errY = 0, errSpeed = 0;
  double errTangential = 0, errNormal = 0;
  for (const SpeciesParticle& p : out) {
    const SpeciesParticle& q = in[p.get_id()];
    double nv[3], nq[3];
    const double r = planetNormalAt(p, doSphere, ox, oy, oz, nv);
    const double rq = planetNormalAt(q, doSphere, ox, oy, oz, nq);
    errRadius = std::max(errRadius,
                         std::fabs(r - expectedReflectedRadius(rq, R, m)) / R);
    for (int c = 0; c < 3; c++)
      errRay = std::max(errRay, std::fabs(nv[c] - nq[c]));
    if (doSphere == 2)
      errY = std::max(errY, std::fabs(p.get_y() - q.get_y()));
    const double v[3] = {p.get_u(), p.get_v(), p.get_w()};
    const double v0[3] = {q.get_u(), q.get_v(), q.get_w()};
    const double s = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    const double s0 = std::sqrt(v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2]);
    errSpeed = std::max(errSpeed, std::fabs(s - s0) / s0);
    const double vn = v[0] * nq[0] + v[1] * nq[1] + v[2] * nq[2];
    const double vn0 = v0[0] * nq[0] + v0[1] * nq[1] + v0[2] * nq[2];
    errNormal = std::max(errNormal, std::fabs(vn - std::fabs(vn0)) / s0);
    for (int c = 0; c < 3; c++)
      errTangential =
          std::max(errTangential,
                   std::fabs((v[c] - vn * nq[c]) - (v0[c] - vn0 * nq[c])) / s0);
    if (kind[p.get_id()] == OUTWARD &&
        !(v[0] == v0[0] && v[1] == v0[1] && v[2] == v0[2]))
      nOutwardChanged++;
  }

  std::cout << "  " << (doSphere == 1 ? "3D sphere" : "2D circle")
            << ", m = " << m << ": " << out.size() << " of " << in.size()
            << " reflected, radius error " << errRadius << ", ray error "
            << errRay << ", speed error " << errSpeed << ", normal error "
            << errNormal << ", tangential error " << errTangential
            << ", outward velocities changed " << nOutwardChanged << "\n";
  return out.size() == in.size() && errRadius < 1e-12 && errRay < 1e-12 &&
         errY == 0.0 && errSpeed < 1e-12 && errNormal < 1e-12 &&
         errTangential < 1e-12 && nOutwardChanged == 0;
}

/** An electron exactly at the planet centre: either rule places it at
 *  origin + 2R along +x (y kept in 2D) with a finite velocity of the same
 *  speed. */
static bool centreCase(bool diffuse, int doSphere, cudaCommonType ox,
                       cudaCommonType oy, cudaCommonType oz, cudaCommonType R) {
  SpeciesParticle p;
  p.set(0.1, -0.2, 0.3, -1.0, ox, oy, oz, (cudaPclType_ID)0);
  const PinnedVector<SpeciesParticle> out =
      reflectAll({p}, diffuse, doSphere, ox, oy, oz, R);
  if (out.size() != 1)
    return false;
  const SpeciesParticle& q = out[0];
  const double s = std::sqrt(q.get_u() * q.get_u() + q.get_v() * q.get_v() +
                             q.get_w() * q.get_w());
  return q.get_x() == ox + 2 * R && q.get_y() == oy && q.get_z() == oz &&
         std::isfinite(s) && std::fabs(s - std::sqrt(0.14)) < 1e-12;
}

/** The diffuse directions are a function of the seed and the particle: the
 *  same seed gives the same velocities bit for bit, another seed others. */
static bool diffuseSeedCase(cudaCommonType ox, cudaCommonType oy,
                            cudaCommonType oz, cudaCommonType R) {
  const int n = 2000;
  PinnedVector<SpeciesParticle> in(n);
  for (int i = 0; i < n; i++)
    in[i].set(0.01 * (1 + i % 17), 0.02, -0.03, -1.0, ox + 0.3 * R, oy, oz,
              (cudaPclType_ID)i);
  auto byId = [&](uint32_t seed) {
    PinnedVector<SpeciesParticle> out =
        reflectAll(in, true, 1, ox, oy, oz, R, 1.05, seed);
    std::sort(out.begin(), out.end(),
              [](const SpeciesParticle& a, const SpeciesParticle& b) {
                return a.get_id() < b.get_id();
              });
    return out;
  };
  const PinnedVector<SpeciesParticle> first = byId(1u), again = byId(1u),
                                      other = byId(2u);
  if (first.size() != (size_t)n || again.size() != (size_t)n ||
      other.size() != (size_t)n)
    return false;
  int same = 0, different = 0;
  for (int i = 0; i < n; i++) {
    same += first[i].get_u() == again[i].get_u() &&
            first[i].get_v() == again[i].get_v() &&
            first[i].get_w() == again[i].get_w();
    different += first[i].get_u() != other[i].get_u();
  }
  return same == n && different == n;
}

/** The sort and the cutoff over many particles of one sign: 5077 of two
 *  species behind an empty leading one, with random energies and weights, so
 *  the sort spans several blocks and the cutoff steps over many blocks and
 *  ends in a partial one.  The sorted energies must be descending and hold
 *  every particle once.
 *   - Electrons (no ion hit): for targets from below the first electron to
 *     above all of them, a negative one and an exact tie (half the first
 *     electron, which is reflected), set as the carried charge.
 *   - Ions (no electron hit): for the same targets, set as minus the carried
 *     charge; the ion charge is that of the ions that hit.
 *  The cutoff index must equal that of the rule applied one particle at a
 *  time on the host, and the carried charge and the hit and absorbed charge
 *  per species, accumulated over the targets, must match it to round-off;
 *  the set without particles has no charge, and the survivor counters of
 *  both are zeroed. The reflection must pack the exact sorted suffix in its
 *  species segments across block and warp boundaries. */
static bool manyCutoffCase(bool ions) {
  const int nSpecies = 3; // species 0 has no hits
  const int counts[nSpecies] = {0, 3000, 2077};
  const double sign = ions ? 1.0 : -1.0;
  std::mt19937_64 gen(41);
  std::uniform_real_distribution<double> uniform;
  std::normal_distribution<double> normal;
  std::vector<PinnedVector<SpeciesParticle>> pcls(nSpecies);
  for (int s = 0; s < nSpecies; s++) {
    pcls[s].resize(counts[s]);
    for (int i = 0; i < counts[s]; i++)
      pcls[s][i].set(0.1 * normal(gen), 0.1 * normal(gen), 0.1 * normal(gen),
                     sign * s * (0.5 + uniform(gen)), 5.3, 5.0, 5.0,
                     (cudaPclType_ID)i);
  }
  const std::vector<cudaParticleType> qom(nSpecies, sign);
  DeviceSet cut(pcls, qom);
  DeviceSet none(std::vector<PinnedVector<SpeciesParticle>>(1), {-sign});
  const DeviceSet& electrons = ions ? none : cut;
  const DeviceSet& ionSet = ions ? cut : none;
  const int n = cut.hits.total;
  const char* what = ions ? "ions" : "electrons";

  const PinnedVector<uint32_t> sorted = cut.sortedIdx();
  const PinnedVector<cudaParticleType> sortedEnergy = cut.sortedEnergy();
  // the sort over several blocks: descending energies, every particle once
  PinnedVector<uint32_t> seen(sorted);
  std::sort(seen.begin(), seen.end());
  bool ok = true;
  for (int i = 0; i < n; i++)
    ok &= seen[i] == (uint32_t)i &&
          (i == 0 || sortedEnergy[i] <= sortedEnergy[i - 1]);
  std::cout << "  sorted order of " << n << " " << what << " "
            << (ok ? "is" : "is NOT") << " descending and holds every one\n";
  int species;
  double total = 0, speciesTotal[nSpecies] = {0, 0, 0};
  for (int i = 0; i < n; i++) {
    const double absq = std::fabs(cut.at(sorted[i], species).get_q());
    total += absq;
    speciesTotal[species] += absq;
  }

  DeviceArray<int> d_cutoff(2);
  DeviceArray<PlanetBCState> d_state(1);
  const double first = std::fabs(cut.at(sorted[0], species).get_q());
  const double targets[] = {
      -1.0,         0.0,          0.4 * first, 0.5 * first,   0.6 * first,
      0.01 * total, 0.37 * total, 0.5 * total, 0.999 * total, 1.5 * total};
  // the diagnostics accumulate over the targets
  double hitSum[nSpecies] = {0, 0, 0}, absorbedSum[nSpecies] = {0, 0, 0};
  for (const double target : targets) {
    PlanetBCState st = {};
    st.residualCharge = ions ? -target : target;
    setDevice(d_state.devPtr(), st);
    cut.setSurvivors(-1);
    none.setSurvivors(-1);
    runCutoff(electrons, ionSet, d_state.devPtr(), d_cutoff.devPtr());

    // the rule, one particle at a time
    int expectedCutoff = 0;
    double absorbed = 0;
    for (; expectedCutoff < n; expectedCutoff++) {
      const double absq =
          std::fabs(cut.at(sorted[expectedCutoff], species).get_q());
      if (absorbed + 0.5 * absq >= target)
        break;
      absorbed += absq;
      absorbedSum[species] += absq;
    }
    for (int s = 0; s < nSpecies; s++)
      hitSum[s] += speciesTotal[s];
    // The ions are cut when charge is left after the electrons, of which
    // there are none: the ion charge above the target. The electrons leave
    // charge only when all of them are absorbed below the target.
    const bool limited = ions ? target < total : target > total;

    const PinnedVector<int> cutoffs = fromDevice(d_cutoff.devPtr(), 2);
    const PinnedVector<cudaParticleType> diag = cut.diag();
    const PinnedVector<cudaParticleType> noneDiag = none.diag();
    st = readState(d_state.devPtr());
    // the sums differ from the host's by their order: round-off of the total
    const double tol = 1e-12 * total * (sizeof(targets) / sizeof(targets[0]));
    bool pass =
        cutoffs[ions ? 1 : 0] == expectedCutoff && cutoffs[ions ? 0 : 1] == 0 &&
        std::fabs(st.residualCharge -
                  (ions ? absorbed - target : target - absorbed)) <= tol &&
        st.interval.electronLimitedCycles == (limited ? 1u : 0u) &&
        st.interval.ionsOnlyCycles == (ions ? 1u : 0u);
    for (int s = 0; s < nSpecies; s++)
      pass &= std::fabs(diag[s] - hitSum[s]) <= tol &&
              std::fabs(diag[nSpecies + s] - absorbedSum[s]) <= tol;
    pass &= noneDiag[0] == 0 && noneDiag[1] == 0;
    for (const int count : cut.survivors())
      pass &= count == 0;
    pass &= none.survivors()[0] == 0;
    const PlanetReflection specular{5, 5, 5, 1, 1, 1, false, 0};
    const auto reflected =
        cut.reflect(d_cutoff.devPtr() + (ions ? 1 : 0), specular);
    pass &= reflectedIdsMatch(cut, sorted, expectedCutoff, reflected);
    std::cout << "  " << what << ", target " << std::setw(12) << target
              << " → cutoff " << std::setw(4) << cutoffs[ions ? 1 : 0]
              << " (expected " << expectedCutoff << "), residual "
              << st.residualCharge << (pass ? "" : "  ***") << "\n";
    ok &= pass;
  }

  return ok;
}

// ═══════════════════════════════════════════════════════════════
//  MAIN
// ═══════════════════════════════════════════════════════════════

static int runTest() {
  bool allPassed = true;

  // ─── Planet sphere parameters ──────────────────────────────
  const cudaCommonType originX = 5.0;
  const cudaCommonType originY = 5.0;
  const cudaCommonType originZ = 5.0;
  const cudaCommonType sphereRadius = 1.0;
  const int doSphere = 1; // 3-D
  const PlanetReflection specular = {originX, originY,  originZ, sphereRadius,
                                     1.05,    doSphere, false,   0u};

  // ─── Species parameters ────────────────────────────────────
  const cudaParticleType c = 1.0;
  const std::vector<cudaParticleType> qomElec = {-1.0, -2.0};
  const std::vector<cudaParticleType> qomIon = {1.0};
  const int nElecSpecies = 2;

  // ────────────────────────────────────────────────────────────
  //  Particles (all inside the sphere at (5.3, 5, 5), moving along +x)
  // ────────────────────────────────────────────────────────────
  using Species = std::vector<PinnedVector<SpeciesParticle>>;
  auto speciesOf = [](std::initializer_list<double> qs,
                      std::initializer_list<double> us) {
    PinnedVector<SpeciesParticle> p(qs.size());
    auto u = us.begin();
    int id = 0;
    for (double q : qs) {
      p[id].set(*u++, 0.0, 0.0, q, 5.3, 5.0, 5.0, (cudaPclType_ID)id);
      id++;
    }
    return p;
  };
  const Species sevenElectrons = {
      speciesOf({-0.25, -4.0, -1.0, -0.5}, {0.40, 0.30, 0.20, 0.10}),
      speciesOf({-2.5, -1.5, -1.0}, {0.50, 0.35, 0.05})};
  const int nElec0 = (int)sevenElectrons[0].size();
  const int totalElecPlanet = nElec0 + (int)sevenElectrons[1].size(); // 7
  DeviceSet seven(sevenElectrons, qomElec);

  // ─── Expected values ───────────────────────────────────────
  const uint32_t expectedSortedGidx[] = {0, 4, 1, 5, 2, 3, 6};
  PinnedVector<cudaParticleType> expectedEnergy(totalElecPlanet);
  for (int g = 0; g < totalElecPlanet; g++) {
    int species;
    const SpeciesParticle& p = seven.at(g, species);
    expectedEnergy[g] = hostEnergy(p, qomElec[species], c);
  }

  auto d_state = DeviceArray<PlanetBCState>::fromHost({PlanetBCState{}});
  DeviceArray<int> d_cutoff(2);

  // ════════════════════════════════════════════════════════════
  //  TEST 1: Energies per unit charge
  // ════════════════════════════════════════════════════════════
  printSeparator("TEST 1 — Energy per unit charge (weight independent)");
  const PinnedVector<cudaParticleType> sevenEnergy = seven.sortedEnergy();
  const PinnedVector<uint32_t> sevenIdx = seven.sortedIdx();
  {
    bool energyPass = true;
    for (int i = 0; i < totalElecPlanet; i++) {
      int species;
      const uint32_t g = sevenIdx[i];
      std::cout << "    rank " << i << "  gidx=" << g
                << "  |q|=" << std::setw(5)
                << fabs(seven.at(g, species).get_q()) << "  E=" << std::setw(12)
                << sevenEnergy[i] << "  (expected " << expectedEnergy[g]
                << ")\n";
      energyPass &= sameEnergy(sevenEnergy[i], expectedEnergy[g]);
    }
    check(energyPass, "energies match (gamma-1) c^2 / |qom|", allPassed);

    // Two particles of the same velocity with weights 40x apart, a slow one
    // and one with a NaN velocity, all of |q| summing to 6.1.
    PinnedVector<SpeciesParticle> special(4);
    special[0].set(0.3, 0.1, -0.2, -0.1, 5.3, 5.0, 5.0, 0);
    special[1].set(0.3, 0.1, -0.2, -4.0, 5.3, 5.0, 5.0, 1);
    special[2].set(1e-3, 0.0, 0.0, -1.0, 5.3, 5.0, 5.0, 2);
    special[3].set(std::numeric_limits<cudaParticleType>::quiet_NaN(), 0.0, 0.0,
                   -1.0, 5.3, 5.0, 5.0, 3);
    const DeviceSet set({special}, {-1.0});
    const DeviceSet noIons({}, {});
    const PinnedVector<cudaParticleType> energy = set.sortedEnergy();
    const PinnedVector<uint32_t> idx = set.sortedIdx();
    check(energy[1] == energy[2] && idx[1] + idx[2] == 1,
          "energy independent of macroparticle weight (|q| 0.1 vs 4)",
          allPassed);
    check(idx[3] == 2 && sameEnergy(energy[3], hostEnergy(special[2], -1, c)),
          "energy to a relative 1e-12 at v = 1e-3 c", allPassed);
    // nothing to absorb (target 0): every particle is counted as hit
    runCutoff(set, noIons, d_state.devPtr(), d_cutoff.devPtr());
    check(idx[0] == 3 && energy[0] > energy[1] &&
              fromDevice(d_cutoff.devPtr(), 1)[0] == 0 &&
              sameCharge(set.diag()[0], 6.1),
          "a non-finite velocity gets the largest key; the other particles "
          "keep their place and every charge is counted",
          allPassed);
  }

  // ════════════════════════════════════════════════════════════
  //  TEST 2: Sort (descending by energy)
  // ════════════════════════════════════════════════════════════
  printSeparator("TEST 2 — Sort (descending energy)");
  {
    bool sortPass = true;
    for (int i = 0; i < totalElecPlanet; i++) {
      sortPass &= sevenIdx[i] == expectedSortedGidx[i];
      if (i > 0)
        sortPass &= sevenEnergy[i] <= sevenEnergy[i - 1];
    }
    check(sortPass,
          "descending order A0 B0 A1 B1 A2 A3 B2: the light fast electron A0 "
          "outranks the heavy slow A1",
          allPassed);

    // One block (up to 2048 pairs), several blocks with steps across them,
    // sizes that are and are not powers of two.
    bool samePass = true;
    for (const int n : {1, 2, 3, 7, 100, 1000, 2048, 2049, 5077, 70001}) {
      const bool same = sortMatchesReference(n);
      std::cout << "    " << std::setw(5) << n
                << " pairs: " << (same ? "same order" : "*** differs ***")
                << "\n";
      samePass &= same;
    }
    check(samePass,
          "descending, every pair once, in the order of the network on the "
          "host",
          allPassed);
  }

  // ════════════════════════════════════════════════════════════
  //  TEST 3: Charge cutoff with carry-over across cycles, and reflection
  // ════════════════════════════════════════════════════════════
  printSeparator("TEST 3 — Charge cutoff, carry-over & reflection");

  // The sets that hit in the cycles: the 7 electrons, or none; ions of one
  // species (qom = +1) with charges q and speeds u (descending energy in the
  // given order).
  struct CycleCase {
    const char* label;
    Species electrons;
    Species ions;
    int expectedCutoff;    // electrons
    int expectedIonCutoff; // ions
    cudaParticleType expectedResidual;
  };
  const CycleCase cycles[] = {
      {"cycle 1: ions 10, 7 electrons", sevenElectrons,
       Species{speciesOf({2.0, 2.0, 2.0, 2.0, 2.0},
                         {0.01, 0.01, 0.01, 0.01, 0.01})},
       6, 5, 0.25},
      {"cycle 2: ions 3, no electrons", Species(2),
       Species{speciesOf({1.5, 1.0, 0.5}, {0.03, 0.02, 0.01})}, 0, 0, 0.25},
      {"cycle 3: no ions, 7 electrons", sevenElectrons, Species(1), 1, 0, 0.0},
      {"cycle 4: ions 2, 7 electrons", sevenElectrons,
       Species{speciesOf({2.0}, {0.01})}, 2, 1, -0.75},
      {"cycle 5: ions 13, 7 electrons", sevenElectrons,
       Species{speciesOf({4.0, 3.0, 2.5, 2.0, 1.5},
                         {0.05, 0.04, 0.03, 0.02, 0.01})},
       7, 4, 0.0},
  };

  setDevice(d_state.devPtr(), PlanetBCState{});
  auto d_stateNoDiag = DeviceArray<PlanetBCState>::fromHost({PlanetBCState{}});
  DeviceArray<int> d_cutoffNoDiag(2);
  // the absorbed charge of the electrons, then of the ions
  cudaParticleType totalAbsorbed[2] = {0, 0};
  // the diagnostics of the sets, summed over the cycles: hit and absorbed
  // |q| of the electron species A and B, then of the ions
  cudaParticleType hitCharge[3] = {0, 0, 0}, absorbedCharge[3] = {0, 0, 0};
  for (const CycleCase& cc : cycles) {
    const DeviceSet e(cc.electrons, qomElec);
    const DeviceSet ions(cc.ions, qomIon);

    runCutoff(e, ions, d_state.devPtr(), d_cutoff.devPtr());
    const PinnedVector<int> cutoffs = fromDevice(d_cutoff.devPtr(), 2);
    const PlanetBCState st = readState(d_state.devPtr());
    const PinnedVector<cudaParticleType> eDiag = e.diag();
    const PinnedVector<cudaParticleType> iDiag = ions.diag();
    for (int s = 0; s < nElecSpecies; s++) {
      hitCharge[s] += eDiag[s];
      absorbedCharge[s] += eDiag[nElecSpecies + s];
    }
    hitCharge[2] += iDiag[0];
    absorbedCharge[2] += iDiag[1];
    const PinnedVector<int> eSurvivors = e.survivors();
    const bool zeroed =
        eSurvivors[0] == 0 && eSurvivors[1] == 0 && ions.survivors()[0] == 0;

    // The reflection that follows (it counts from the zeroed counters): the
    // particles past the cutoff of their set, per species.
    bool reflectedPass = zeroed;
    const DeviceSet* sets[2] = {&e, &ions};
    for (int k = 0; zeroed && k < 2; k++) {
      const DeviceSet& set = *sets[k];
      const Species reflected = set.reflect(d_cutoff.devPtr() + k, specular);
      const PinnedVector<uint32_t> idx = set.sortedIdx();
      reflectedPass &= reflectedIdsMatch(set, idx, cutoffs[k], reflected);
      for (int i = 0; i < cutoffs[k]; ++i) {
        int species;
        totalAbsorbed[k] += fabs(set.at(idx[i], species).get_q());
      }
    }

    // The same cycle without diagnostics.
    const DeviceSet eNoDiag(cc.electrons, qomElec, false);
    const DeviceSet ionsNoDiag(cc.ions, qomIon, false);
    runCutoff(eNoDiag, ionsNoDiag, d_stateNoDiag.devPtr(),
              d_cutoffNoDiag.devPtr());
    const PinnedVector<int> cutoffsNoDiag =
        fromDevice(d_cutoffNoDiag.devPtr(), 2);
    const auto noDiag = readState(d_stateNoDiag.devPtr());
    const bool sameNoDiag = cutoffsNoDiag[0] == cutoffs[0] &&
                            cutoffsNoDiag[1] == cutoffs[1] &&
                            noDiag.residualCharge == st.residualCharge &&
                            noDiag.interval.cutoffSamples[0] == 0 &&
                            noDiag.interval.cutoffSamples[1] == 0 &&
                            noDiag.interval.electronLimitedCycles == 0 &&
                            noDiag.interval.ionsOnlyCycles == 0;

    std::cout << "  " << cc.label << " → electron cutoff " << cutoffs[0]
              << ", ion cutoff " << cutoffs[1] << ", residual "
              << st.residualCharge << "\n";
    check(cutoffs[0] == cc.expectedCutoff &&
              cutoffs[1] == cc.expectedIonCutoff &&
              sameCharge(st.residualCharge, cc.expectedResidual) && zeroed &&
              reflectedPass && sameNoDiag,
          std::string(cc.label) +
              ": cutoffs, residual, survivor counters zeroed, the particles "
              "past the cutoffs reflected, the same without diagnostics",
          allPassed);
  }

  {
    const PlanetBCState st = readState(d_state.devPtr());
    std::cout << "  ∑|q_ion absorbed| = " << totalAbsorbed[1]
              << "  ∑|q_electron absorbed| = " << totalAbsorbed[0]
              << "  residual = " << st.residualCharge << "\n";
    check(sameCharge(totalAbsorbed[1] - totalAbsorbed[0], st.residualCharge),
          "charge conserved: ∑ ion - ∑ electron absorbed == residual",
          allPassed);

    // Hit: the electrons A 5.75 and B 5 in each of 4 cycles, the ions
    // 10 + 3 + 2 + 13. Absorbed: the electrons A 12 and B 11.5, the ions
    // all but 3 (cycle 2) and 1.5 (cycle 5).
    std::cout << "  hit |Q|: A = " << hitCharge[0]
              << " (expected 23), B = " << hitCharge[1]
              << " (expected 20), ions = " << hitCharge[2]
              << " (expected 28); absorbed |Q|: A = " << absorbedCharge[0]
              << " (expected 12), B = " << absorbedCharge[1]
              << " (expected 11.5), ions = " << absorbedCharge[2]
              << " (expected 23.5)\n";
    check(sameCharge(hitCharge[0], 23.0) && sameCharge(hitCharge[1], 20.0) &&
              sameCharge(hitCharge[2], 28.0) &&
              sameCharge(absorbedCharge[0], 12.0) &&
              sameCharge(absorbedCharge[1], 11.5) &&
              sameCharge(absorbedCharge[2], 23.5),
          "hit and absorbed charge per species", allPassed);

    // Electron cutoff energies: between A3/B2 (cycle 1), A0/B0 (cycle 3) and
    // B0/A1 (cycle 4); ion cutoff energy: between the ions of u = 0.02 and
    // 0.01 (cycle 5).
    SpeciesParticle slow, slower;
    slow.set(0.02, 0, 0, 2.0, 5.3, 5.0, 5.0, 0);
    slower.set(0.01, 0, 0, 1.5, 5.3, 5.0, 5.0, 0);
    const cudaParticleType expectedCutSum =
        0.5 * (expectedEnergy[3] + expectedEnergy[6]) +
        0.5 * (expectedEnergy[0] + expectedEnergy[4]) +
        0.5 * (expectedEnergy[4] + expectedEnergy[1]);
    const cudaParticleType expectedIonCut =
        0.5 * (hostEnergy(slow, 1.0, c) + hostEnergy(slower, 1.0, c));
    std::cout << "  cutoff samples = " << st.interval.cutoffSamples[0]
              << "  energy sum = " << st.interval.cutoffEnergySum[0]
              << " (expected " << expectedCutSum
              << "); ion samples = " << st.interval.cutoffSamples[1]
              << "  energy sum = " << st.interval.cutoffEnergySum[1]
              << " (expected " << expectedIonCut
              << "); electron-limited cycles = "
              << st.interval.electronLimitedCycles
              << ", ions-only cycles = " << st.interval.ionsOnlyCycles << "\n";
    check(st.interval.cutoffSamples[0] == 3 &&
              sameEnergy(st.interval.cutoffEnergySum[0], expectedCutSum) &&
              st.interval.cutoffSamples[1] == 1 &&
              sameEnergy(st.interval.cutoffEnergySum[1], expectedIonCut) &&
              st.interval.electronLimitedCycles == 2 &&
              st.interval.ionsOnlyCycles == 1,
          "cutoff-energy, electron-limited and ions-only diagnostics",
          allPassed);
  }

  // A residual at the round-off of the sums is no shortage of electrons:
  // the ions 0.1 + 0.2 exceed the one electron of 0.3 by 6e-17.
  {
    const DeviceSet e({speciesOf({-0.3}, {0.2}), {}}, qomElec);
    const DeviceSet ions({speciesOf({0.1, 0.2}, {0.02, 0.01})}, qomIon);
    setDevice(d_state.devPtr(), PlanetBCState{});
    runCutoff(e, ions, d_state.devPtr(), d_cutoff.devPtr());
    const PinnedVector<int> cutoffs = fromDevice(d_cutoff.devPtr(), 2);
    const PlanetBCState st = readState(d_state.devPtr());
    std::cout << "  ions 0.1 + 0.2, electron 0.3 → residual "
              << st.residualCharge << ", electron-limited cycles "
              << st.interval.electronLimitedCycles << "\n";
    check(cutoffs[0] == 1 && cutoffs[1] == 2 && st.residualCharge > 0 &&
              st.residualCharge < 1e-15 &&
              st.interval.electronLimitedCycles == 0,
          "a residual at the round-off of the sums is not electron-limited",
          allPassed);
  }

  // The carried unit still balances a second electron after a large pair
  // cancels.
  {
    const DeviceSet electrons({speciesOf({-0x1p54, -1.0}, {0.2, 0.1})}, {-1.0});
    const DeviceSet ions({speciesOf({0x1p54}, {0.1})}, qomIon);
    PlanetBCState initial{};
    initial.residualCharge = 1.0;
    setDevice(d_state.devPtr(), initial);
    runCutoff(electrons, ions, d_state.devPtr(), d_cutoff.devPtr());
    const auto cutoffs = fromDevice(d_cutoff.devPtr(), 2);
    check(cutoffs[0] == 2 && cutoffs[1] == 1 &&
              readState(d_state.devPtr()).residualCharge == 0,
          "a matched large pair preserves the carried charge for the next hit",
          allPassed);
  }

  // An exact block match still reflects trailing zero-weight hits on a tie.
  {
    const DeviceSet electrons({speciesOf({-1.0, 0.0}, {0.2, 0.1})}, {-1.0});
    const DeviceSet ions({speciesOf({1.0}, {0.1})}, qomIon);
    setDevice(d_state.devPtr(), PlanetBCState{});
    runCutoff(electrons, ions, d_state.devPtr(), d_cutoff.devPtr());
    const auto cut = fromDevice(d_cutoff.devPtr(), 2);
    check(cut[0] == 1 && cut[1] == 1, "reflect a zero-weight marginal hit",
          allPassed);
  }

  // A single double cannot represent the combined charge of these ions.
  {
    const DeviceSet e({speciesOf({-0x1p54}, {0.1})}, {-1.0});
    const DeviceSet ions({speciesOf({0x1p54, 1.0}, {0.2, 0.1})}, qomIon);
    setDevice(d_state.devPtr(), PlanetBCState{});
    runCutoff(e, ions, d_state.devPtr(), d_cutoff.devPtr());
    check(
        fromDevice(d_cutoff.devPtr(), 2)[1] == 1 &&
            readState(d_state.devPtr()).residualCharge == 0,
        "reflect the lighter ion when its charge exceeds the remaining target",
        allPassed);
    const DeviceSet matched({speciesOf({-0x1p54, -1.0}, {0.2, 0.1})}, {-1.0});
    setDevice(d_state.devPtr(), PlanetBCState{});
    runCutoff(matched, ions, d_state.devPtr(), d_cutoff.devPtr());
    const auto both = fromDevice(d_cutoff.devPtr(), 2);
    check(both[0] == 2 && both[1] == 2 &&
              readState(d_state.devPtr()).residualCharge == 0,
          "block sums retain the light pair alongside the heavy pair",
          allPassed);
  }

  std::cout << "  5077 particles of two species, " << DEFAULT_BLOCK_SIZE
            << " per block:\n";
  check(manyCutoffCase(false),
        "many electrons: sorted by descending energy; cutoff, carried, hit "
        "and absorbed charge match the rule applied one electron at a time",
        allPassed);
  check(manyCutoffCase(true),
        "many ions, no electron: sorted by descending energy; cutoff, "
        "carried, hit and absorbed charge match the rule applied one ion at "
        "a time",
        allPassed);

  // ════════════════════════════════════════════════════════════
  //  TEST 4: Reflect + compact (electron cutoff 2)
  // ════════════════════════════════════════════════════════════
  printSeparator("TEST 4 — Reflect & compact surviving electrons");
  setDevice(d_cutoff.devPtr(), 2);
  seven.setSurvivors(0);
  const Species reflected = seven.reflect(d_cutoff.devPtr(), specular);
  check(sortedIds(reflected[0]) == std::vector<cudaPclType_ID>{1, 2, 3} &&
            sortedIds(reflected[1]) == std::vector<cudaPclType_ID>{1, 2},
        "survivors A1 A2 A3 and B1 B2", allPassed);

  bool reflectPass = true;
  for (int s = 0; s < nElecSpecies; s++) {
    for (size_t i = 0; i < reflected[s].size(); i++) {
      const SpeciesParticle& p = reflected[s][i];
      printParticle(s == 0 ? "reflected A" : "reflected B", (int)i, p);
      // Ended at r = 0.3 R on the ray (1,0,0) moving outward: placed at
      // 2R - r = 1.7 R on that ray, velocity unchanged.
      const SpeciesParticle& q = sevenElectrons[s][p.get_id()];
      reflectPass &=
          std::fabs(p.get_x() - originX - 1.7 * sphereRadius) < 1e-12 &&
          p.get_y() == originY && p.get_z() == originZ &&
          p.get_u() == q.get_u() && p.get_v() == 0.0 && p.get_w() == 0.0 &&
          p.get_q() == q.get_q();
    }
  }
  check(reflectPass,
        "survivors at 2R - r on their ray, outward velocity and charge "
        "unchanged",
        allPassed);

  // ════════════════════════════════════════════════════════════
  //  TEST 5: Diffuse reflection (Lambert law), 3D sphere and 2D circle
  // ════════════════════════════════════════════════════════════
  printSeparator("TEST 5 — Diffuse reflection");
  check(diffuseReflectionCase(1, originX, originY, originZ, sphereRadius),
        "3D sphere: speed kept, at max(1.05 R, 2R - r), outward, Lambert law",
        allPassed);
  check(diffuseReflectionCase(2, originX, originY, originZ, sphereRadius),
        "2D circle: speed and y kept, at max(1.05 R, 2R - r), outward, "
        "Lambert law",
        allPassed);
  check(diffuseSeedCase(originX, originY, originZ, sphereRadius),
        "the same seed gives the same directions, another seed others",
        allPassed);

  // ════════════════════════════════════════════════════════════
  //  TEST 6: Specular reflection geometry; an electron at the centre
  // ════════════════════════════════════════════════════════════
  printSeparator("TEST 6 — Specular geometry, particle at the centre");
  for (int geometry = 1; geometry <= 2; geometry++) {
    const std::string geom = geometry == 1 ? "3D sphere" : "2D circle";
    for (const cudaCommonType m : {1.0, 1.05, 1.5})
      check(specularGeometryCase(geometry, originX, originY, originZ,
                                 sphereRadius, m),
            geom + ": at max(" + std::to_string(m).substr(0, 4) +
                " R, 2R - r), v'.n = |v.n|, |v| and tangential kept, outward "
                "velocity unchanged",
            allPassed);
    for (const bool diffuse : {false, true})
      check(centreCase(diffuse, geometry, originX, originY, originZ,
                       sphereRadius),
            geom + (diffuse ? ", diffuse" : ", specular") +
                ": a particle at the centre leaves along +x, finite velocity",
            allPassed);
  }

  // ════════════════════════════════════════════════════════════
  //  TEST 7: Seeds of the diffuse directions
  // ════════════════════════════════════════════════════════════
  printSeparator("TEST 7 — Seeds of the diffuse directions");
  {
    std::vector<uint32_t> seeds;
    for (int cycle = 0; cycle < 100; cycle++)
      for (int rank = 0; rank < 16; rank++)
        for (int set = 0; set < 2; set++)
          seeds.push_back(planetReflectionSeed(cycle, rank, set));
    const size_t n = seeds.size();
    std::sort(seeds.begin(), seeds.end());
    const size_t distinct =
        std::unique(seeds.begin(), seeds.end()) - seeds.begin();
    std::cout << "  " << distinct << " distinct seeds of " << n
              << " (100 cycles x 16 ranks x 2 sets)\n";
    check(distinct == n, "seeds distinct per cycle, rank and set", allPassed);
  }

  // ════════════════════════════════════════════════════════════
  //  Summary
  // ════════════════════════════════════════════════════════════
  printSeparator("SUMMARY");
  std::cout << (allPassed ? "  ALL TESTS PASSED\n\n"
                          : "  SOME TESTS FAILED\n\n");

  return allPassed ? 0 : 1;
}

int main() {
  try {
    return runTest();
  } catch (const std::exception& error) {
    std::cerr << "planetTest failed: " << error.what() << "\n";
    return EXIT_FAILURE;
  }
}
