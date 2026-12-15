#ifndef MOVER_PUSH_CUH
#define MOVER_PUSH_CUH

/**
 * @file moverPush.cuh
 * @brief The particle push of the mover kernels: the implicit push of one
 *        step, non-relativistic and relativistic, and the push of a step
 *        with specular reflection at the reflecting walls.
 *
 * Reflecting walls.  A push that ends beyond a reflecting wall is shortened
 * until it ends on the wall, the normal velocity is reversed there, and the
 * rest of the step is pushed from the wall (pushWithWalls).  Every part is
 * the kernel's own push, with its own mid-point fields, so no force acts
 * across the wall.  Mirroring the end of the free push would be a reflection
 * only if the fields beyond the wall were the mirror image of those inside;
 * the ghost nodes hold the conductor image, the opposite, and every bounce
 * would shift the velocity along the wall and the energy, always in the same
 * sense.
 *
 * The pushes are templated on the field gather and the wall loop on the
 * push: the unit test runs them with analytic fields.
 *
 * Open-inflow layers.  The geometry of a push that crosses the inner planes
 * of the refill layers (inflowFaceOnAxis, inflowCrossing, inflowTransit):
 * which plane the straight segment from start to end meets first, and
 * whether a segment between two layers passes through the box.  Host and
 * device functions: the unit test runs them on the host.
 */

#include <cmath>

#include "BoundaryFaces.h"
#include "ParticleGridLayout.cuh"

/** Square of the tolerance of the predictor-corrector iteration of a push,
 *  on the relative change of the average velocity. */
inline constexpr cudaParticleType kPushTolerance2 = 1E-12;
/** Landing tolerance of a push on a reflecting wall, in units of the
 *  smallest cell size. */
inline constexpr cudaParticleType kWallTolerance = 1e-6;
/** Most refinements of the duration of a push towards one wall. */
inline constexpr int kMaxWallRefinements = 5;
/** Most pushes of one step with reflecting walls, the free push included;
 *  beyond them the rest of the step is one free push. */
inline constexpr int kMaxWallPushes = 10;
/** Limit the cost of a relativistic push in a very large field. */
inline constexpr int kMaxSubcycles = 1024;

/** Position and velocity of a particle in a mover kernel.  The velocity is
 *  in the kernel's unit: physical, or in units of c (relativistic push). */
struct MoverState {
  cudaParticleType x[3], v[3];
};

// =========================================================================
//  Crossings of the inner planes of the open-inflow layers
// =========================================================================

/** The layer face of axis d that coordinate x lies beyond (edge: the inner
 *  planes of the layers, in Face order, ± the largest value on a face
 *  without one), or -1.  The low face owns an overlap of the two layers of
 *  a thin axis; a point on a plane belongs to the box. */
__host__ __device__ inline int
inflowFaceOnAxis(int d, cudaParticleType x, const cudaParticleType edge[6]) {
  const int low = 2 * d;
  if (x < edge[low])
    return low;
  return x > edge[low + 1] ? low + 1 : -1;
}

/** The layer face whose inner plane the straight segment from `box` (in the
 *  box) towards `layer` (in one layer or more) meets first, with the point
 *  where it meets it in `hit`.  With the segment reversed, the last plane a
 *  particle that enters the box from `layer` crosses.  Exact ties keep Face
 *  order. */
__host__ __device__ inline int inflowCrossing(const cudaParticleType box[3],
                                              const cudaParticleType layer[3],
                                              const cudaParticleType edge[6],
                                              cudaParticleType hit[3]) {
  int face = -1;
  cudaParticleType distance = 0, travel = 0, plane = 0;
#pragma unroll
  for (int d = 0; d < 3; ++d) {
    const int candidate = inflowFaceOnAxis(d, layer[d], edge);
    if (candidate < 0)
      continue;
    const cudaParticleType boundary = edge[candidate];
    const cudaParticleType before = fabs(boundary - box[d]);
    const cudaParticleType delta = fabs(layer[d] - box[d]);
    // the fraction of the segment before the plane, before / delta, the
    // smallest yet (without the divisions)
    if (face < 0 || before * travel < distance * delta) {
      face = candidate;
      distance = before;
      travel = delta;
      plane = boundary;
    }
  }
  const cudaParticleType t = travel > 0 ? fmin(distance / travel, 1.0) : 0.0;
#pragma unroll
  for (int d = 0; d < 3; ++d)
    hit[d] = faceAxis(face) == d ? plane : box[d] + t * (layer[d] - box[d]);
  return face;
}

/** Whether the segment from `start` to `end`, both in layers (of different
 *  faces), passes through the box: clipped to the inner planes, it has a
 *  part between its entry and its exit, whose middle goes in `inside`.  A
 *  segment that only touches the box at a corner does not. */
__host__ __device__ inline bool inflowTransit(const cudaParticleType start[3],
                                              const cudaParticleType end[3],
                                              const cudaParticleType edge[6],
                                              cudaParticleType inside[3]) {
  cudaParticleType enter = 0, leave = 1;
  for (int face = 0; face < kFaces; ++face) {
    const int d = faceAxis(face);
    const bool high = faceHigh(face);
    const bool from = high ? start[d] > edge[face] : start[d] < edge[face];
    const bool to = high ? end[d] > edge[face] : end[d] < edge[face];
    if (!from && !to)
      continue;
    if (from && to)
      return false;
    const cudaParticleType t = (edge[face] - start[d]) / (end[d] - start[d]);
    if (from)
      enter = fmax(enter, t);
    else
      leave = fmin(leave, t);
    if (enter >= leave)
      return false;
  }
  const cudaParticleType mid = 0.5 * (enter + leave);
  for (int d = 0; d < 3; ++d)
    inside[d] = start[d] + mid * (end[d] - start[d]);
  return true;
}

// =========================================================================
//  The implicit push of one step
// =========================================================================

/** Gyration over one step in units of pi/4 per unit of magnetic field. */
__host__ __device__ __forceinline__ cudaParticleType
moverSubcycleScale(const cudaParticleType& qom, const cudaParticleType& dt,
                   cudaParticleType invc) {
  return (4 / M_PI) * fabs(qom) * dt * invc;
}

/** Split the step using the field at the particle's starting position.
 *  Bound the result before converting to int. NaN takes one subcycle so
 *  the push can discard the particle. Positive infinity reaches the cap.
 *  Pass qom and dt by reference so CUDA can load them from the launch
 *  parameters after computing the field magnitude. */
__host__ __device__ __forceinline__ int
moverSubcycles(const cudaParticleType& qom, const cudaParticleType& dt,
               cudaParticleType invc, cudaParticleType bx, cudaParticleType by,
               cudaParticleType bz) {
  const cudaParticleType b = sqrt(bx * bx + by * by + bz * bz);
  const cudaParticleType nsub = moverSubcycleScale(qom, dt, invc) * b;
  if (!(nsub >= 0))
    return 1;
  return nsub < kMaxSubcycles - 1 ? static_cast<int>(nsub) + 1 : kMaxSubcycles;
}

/**
 * @brief Predictor-corrector convergence test.
 *
 * The relative squared change between two successive average-velocity
 * estimates, |v - v_old|^2 / |v_old|^2, is compared with kPushTolerance2
 * without the division.  As with the division, a NaN stops the iteration, and
 * so does a zero change of a zero velocity.
 */
__host__ __device__ __forceinline__ bool
pcNotConverged(cudaParticleType uavg, cudaParticleType vavg,
               cudaParticleType wavg, cudaParticleType uavg_old,
               cudaParticleType vavg_old, cudaParticleType wavg_old) {
  const cudaParticleType change2 = (uavg_old - uavg) * (uavg_old - uavg) +
                                   (vavg_old - vavg) * (vavg_old - vavg) +
                                   (wavg_old - wavg) * (wavg_old - wavg);
  return change2 >
         kPushTolerance2 *
             (uavg_old * uavg_old + vavg_old * vavg_old + wavg_old * wavg_old);
}

// The pushers supply their own electric kick and Lorentz factor.
__host__ __device__ __forceinline__ void
rotateVelocity(const cudaParticleType& ut, const cudaParticleType& vt,
               const cudaParticleType& wt, const cudaParticleType& Omx,
               const cudaParticleType& Omy, const cudaParticleType& Omz,
               const cudaParticleType& denom, cudaParticleType& uavg,
               cudaParticleType& vavg, cudaParticleType& wavg) {
  const cudaParticleType udotOm = ut * Omx + vt * Omy + wt * Omz;
  uavg = (ut + (vt * Omz - wt * Omy + udotOm * Omx)) * denom;
  vavg = (vt + (wt * Omx - ut * Omz + udotOm * Omy)) * denom;
  wavg = (wt + (ut * Omy - vt * Omx + udotOm * Omz)) * denom;
}

/**
 * @brief One implicit push of duration h from s (non-relativistic).
 *
 * The average velocity of the step, from the fields at the mid position
 * x + vavg h / 2, is iterated at most niter times; then e.x = x + vavg h and
 * e.v = 2 vavg - v.  e may be s: the start is read before the end is
 * written.  Gaussian Lorentz force q (E + v x B / c): the half-step
 * E kick is q h / (2 m) E, the rotation vector q h / (2 m c) B.
 *
 * @param niter Most iterations.  A reference: a kernel passes the value in
 *        its parameter block, which the loop then reads at every iteration.
 *        Held in a register it makes the compiler hoist the gather's
 *        loop-invariant grid loads and keep them alive across the loop, 18
 *        registers beyond the bound of the mover kernels.
 * @param fields The gather: fields(x, y, z, f) fills f = {Bx, By, Bz, Ex,
 *        Ey, Ez}.
 */
template <typename Fields>
__host__ __device__ __forceinline__ void
implicitPush(const MoverState& s, cudaParticleType h, cudaParticleType qom,
             cudaParticleType invc, const int& niter, const Fields& fields,
             MoverState& e) {
  const cudaParticleType dto2 = .5 * h;
  const cudaParticleType qdto2m = qom * dto2;
  const cudaParticleType qdto2mc = qdto2m * invc;
  const cudaParticleType xorig = s.x[0], yorig = s.x[1], zorig = s.x[2];
  const cudaParticleType uorig = s.v[0], vorig = s.v[1], worig = s.v[2];
  cudaParticleType xavg = xorig, yavg = yorig, zavg = zorig;
  cudaParticleType uavg, vavg, wavg;
  cudaParticleType uavg_old = uorig, vavg_old = vorig, wavg_old = worig;

  int innter = 0;
  bool notConverged = true;

  // calculate the average velocity iteratively
  while (notConverged && innter < niter) {
    // E and B at the current average position
    cudaParticleType f[PackedField::Components];
    fields(xavg, yavg, zavg, f);
    const cudaParticleType Omx = qdto2mc * f[PackedField::Bx];
    const cudaParticleType Omy = qdto2mc * f[PackedField::By];
    const cudaParticleType Omz = qdto2mc * f[PackedField::Bz];
    const cudaParticleType omsq = (Omx * Omx + Omy * Omy + Omz * Omz);
    const cudaParticleType denom = 1.0 / (1.0 + omsq);
    // half electric kick
    const cudaParticleType ut = uorig + qdto2m * f[PackedField::Ex];
    const cudaParticleType vt = vorig + qdto2m * f[PackedField::Ey];
    const cudaParticleType wt = worig + qdto2m * f[PackedField::Ez];
    rotateVelocity(ut, vt, wt, Omx, Omy, Omz, denom, uavg, vavg, wavg);
    // update average position
    xavg = xorig + uavg * dto2;
    yavg = yorig + vavg * dto2;
    zavg = zorig + wavg * dto2;

    innter++;
    notConverged =
        pcNotConverged(uavg, vavg, wavg, uavg_old, vavg_old, wavg_old);
    // capture the new velocity for the next iteration
    uavg_old = uavg;
    vavg_old = vavg;
    wavg_old = wavg;
  }

  e.x[0] = xorig + uavg * h;
  e.x[1] = yorig + vavg * h;
  e.x[2] = zorig + wavg * h;
  e.v[0] = 2.0 * uavg - uorig;
  e.v[1] = 2.0 * vavg - vorig;
  e.v[2] = 2.0 * wavg - worig;
}

/**
 * @brief One relativistic implicit push of duration h from s.
 *
 * The velocities are beta = v / c (gamma = 1 / sqrt(1 - beta^2), momentum
 * u = gamma beta), and the positions advance with c beta.  The caller keeps
 * |beta| < 1.  e may be s.
 *
 * @param niter Most iterations (a reference, as in implicitPush).
 * @param fields The gather, as in implicitPush; its first call is at s.x.
 */
template <typename Fields>
__device__ __forceinline__ void
relativisticPush(const MoverState& s, cudaParticleType h, cudaParticleType qom,
                 cudaParticleType c, cudaParticleType invc, const int& niter,
                 const Fields& fields, MoverState& e) {

  const cudaParticleType dto2 = .5 * h;
  const cudaParticleType qdto2mc = qom * dto2 * invc;
  // position steps for a velocity in units of c
  const cudaParticleType cdto2 = c * dto2;
  const cudaParticleType cdt = c * h;
  const cudaParticleType xorig = s.x[0], yorig = s.x[1], zorig = s.x[2];
  const cudaParticleType uorig = s.v[0], vorig = s.v[1], worig = s.v[2];
  cudaParticleType xavg = xorig, yavg = yorig, zavg = zorig;
  cudaParticleType uavg, vavg, wavg;
  cudaParticleType uavg_old = uorig, vavg_old = vorig, wavg_old = worig;

  const cudaParticleType vorig_sq =
      uorig * uorig + vorig * vorig + worig * worig;
  const cudaParticleType gamma0 = rsqrt(1.0 - vorig_sq);
  cudaParticleType invGamma1; // 1 / gamma~

  for (int iteration = 0; iteration < niter; ++iteration) {
    // E and B at the current average position
    cudaParticleType f[PackedField::Components];
    fields(xavg, yavg, zavg, f);

    // half electric kick: u~ = gamma(m) beta(m) + (q h / 2 m c) E
    const cudaParticleType ut = uorig * gamma0 + qdto2mc * f[PackedField::Ex];
    const cudaParticleType vt = vorig * gamma0 + qdto2mc * f[PackedField::Ey];
    const cudaParticleType wt = worig * gamma0 + qdto2mc * f[PackedField::Ez];
    invGamma1 = rsqrt(1.0 + ut * ut + vt * vt + wt * wt);

    // rotation vector w / gamma~ with w = (q h / 2 m c) B (Peng et al.
    // 2015, Eq. 2.8): the relativistic gyrofrequency is Omega / gamma
    const cudaParticleType qdto2mcg = qdto2mc * invGamma1;
    const cudaParticleType Omx = qdto2mcg * f[PackedField::Bx];
    const cudaParticleType Omy = qdto2mcg * f[PackedField::By];
    const cudaParticleType Omz = qdto2mcg * f[PackedField::Bz];
    const cudaParticleType omsq = (Omx * Omx + Omy * Omy + Omz * Omz);
    // beta_bar = alpha(w / gamma~) u~ / gamma~
    const cudaParticleType denom = invGamma1 / (1.0 + omsq);

    rotateVelocity(ut, vt, wt, Omx, Omy, Omz, denom, uavg, vavg, wavg);
    if (!pcNotConverged(uavg, vavg, wavg, uavg_old, vavg_old, wavg_old))
      break;
    // update average position
    xavg = xorig + uavg * cdto2;
    yavg = yorig + vavg * cdto2;
    zavg = zorig + wavg * cdto2;
    // capture the new velocity for the next iteration
    uavg_old = uavg;
    vavg_old = vavg;
    wavg_old = wavg;
  }

  // p_new = gamma_new * beta_avg + d, with d = gamma0 * (beta_avg -
  // beta_old). The mass shell gamma_new² = 1 + |p_new|² then gives
  // a gamma_new² - 2 b gamma_new - c0 = 0. Forming d first also avoids
  // subtracting terms of order gamma0² for a nearly unaccelerated particle.
  const cudaParticleType du = gamma0 * (uavg - uorig);
  const cudaParticleType dv = gamma0 * (vavg - vorig);
  const cudaParticleType dw = gamma0 * (wavg - worig);
  const cudaParticleType a = 1.0 - (uavg * uavg + vavg * vavg + wavg * wavg);
  const cudaParticleType b = uavg * du + vavg * dv + wavg * dw;
  const cudaParticleType c0 = 1.0 + (du * du + dv * dv + dw * dw);
  const cudaParticleType discriminant = b * b + a * c0;

  e.x[0] = xorig + uavg * cdt;
  e.x[1] = yorig + vavg * cdt;
  e.x[2] = zorig + wavg * cdt;
  if (discriminant < 0.0) {
    // Unreachable in exact arithmetic (a > 0 because |beta_bar| < 1, and
    // c0 > 0); only round-off with |beta_bar| -> 1 lands here.  Estimate
    // the momentum u(m+1) = 2 gamma~ beta_bar - u(m) and store it as a
    // velocity, beta = u / sqrt(1 + u^2), which keeps |beta| < 1.
    const cudaParticleType twoGamma1 = 2.0 / invGamma1;
    const cudaParticleType un = twoGamma1 * uavg - gamma0 * uorig;
    const cudaParticleType vn = twoGamma1 * vavg - gamma0 * vorig;
    const cudaParticleType wn = twoGamma1 * wavg - gamma0 * worig;
    const cudaParticleType invGammaNew =
        rsqrt(1.0 + un * un + vn * vn + wn * wn);
    e.v[0] = un * invGammaNew;
    e.v[1] = vn * invGammaNew;
    e.v[2] = wn * invGammaNew;
  } else {
    // 1 / gamma_new, the positive root of c0 y² + 2 b y - a = 0.  One form
    // for both signs of b: c0 >= 1, so the division is always defined, and
    // the subtraction loses no more digits than gamma0 and a already have
    // (their 1 - beta² loses a factor gamma²).
    const cudaParticleType invGammaNew = (sqrt(discriminant) - b) / c0;
    e.v[0] = uavg + invGammaNew * du;
    e.v[1] = vavg + invGammaNew * dv;
    e.v[2] = wavg + invGammaNew * dw;
  }
}

// =========================================================================
//  Reflecting walls
// =========================================================================

/** The end of a push lies beyond a reflecting wall (lo, hi: the coordinates
 *  of the low and the high wall per axis, -/+ infinity where the face does
 *  not reflect). */
__host__ __device__ __forceinline__ bool
beyondWalls(const MoverState& e, const cudaParticleType lo[3],
            const cudaParticleType hi[3]) {
  return e.x[0] < lo[0] || e.x[0] > hi[0] || e.x[1] < lo[1] || e.x[1] > hi[1] ||
         e.x[2] < lo[2] || e.x[2] > hi[2];
}

/**
 * @brief The duration of the push that reaches a wall.
 *
 * A particle starts at the signed distance F0 <= 0 from the wall (positive
 * beyond it) with the outward speed g0, and its push of duration h ends at
 * F1 > 0.  The distance of the end of a push of duration t is F0 + g0 t +
 * a t^2 / 2 + O(t^3): the smallest positive root of the quadratic through
 * the three data.  The second form is the particle that starts inwards (or
 * on the wall, after a bounce) and is turned back to the wall.
 */
__host__ __device__ __forceinline__ cudaParticleType
wallTime(cudaParticleType F0, cudaParticleType g0, cudaParticleType h,
         cudaParticleType F1) {
  const cudaParticleType a = 2.0 * (F1 - F0 - g0 * h) / (h * h);
  const cudaParticleType D = g0 * g0 - 2.0 * a * F0;
  const cudaParticleType root = sqrt(D > 0.0 ? D : 0.0);
  return g0 > 0.0 ? -2.0 * F0 / (g0 + root) : (root - g0) / a;
}

/**
 * @brief The push of duration T from s with specular reflection at the
 *        reflecting walls.
 *
 * The step is a sequence of pushes, the first over the whole of it.  A push
 * that ends beyond a wall is a landing attempt on the wall the particle
 * reaches first: its duration is refined (wallTime, then the secant on the
 * distance of the end to the wall, kept inside a bracket) until the end is
 * within tol of the wall.  There the normal velocity is reversed, on every
 * wall the end is beyond (an edge or a corner), and the rest of the step is
 * pushed from the wall, with further bounces the same way.  After
 * kMaxWallPushes pushes the rest is one free push, which may end beyond a
 * wall (the host mirrors it).
 *
 * @param s In: the start of the step.  Out: its end.
 * @param lo, hi The low and the high wall per axis (see beyondWalls).
 * @param tol Landing tolerance, a distance.
 * @param speed Physical speed per unit of the state's velocity.
 * @param push push(from, h, to): the kernel's push; false stops the step
 *        (the particle was deleted).
 * @return False when a push stopped the step.
 */
template <typename Push>
__host__ __device__ __forceinline__ bool
pushWithWalls(MoverState& s, cudaParticleType T, const cudaParticleType lo[3],
              const cudaParticleType hi[3], cudaParticleType tol,
              cudaParticleType speed, const Push& push) {

  MoverState e;           // end of the trial push from s
  cudaParticleType h = T; // its duration
  int face = -1;          // wall of the landing attempt (2 axis + side)
  int refinements = 0;    // of this attempt
  // its bracket (a duration that ends inside the wall, one beyond, with the
  // distances F of their ends) and its previous trial
  cudaParticleType hLo = 0, FLo = 0, hHi = 0, FHi = 0, hPrev = 0, FPrev = 0;

  for (int pushes = 0;; pushes++) {
    // pushes exhausted: the rest of the step as one free push
    const bool rest = pushes == kMaxWallPushes;
    if (rest)
      h = T;
    if (!push(s, h, e))
      return false;
    if (rest) {
      s = e;
      return true;
    }

    // The wall of this trial, with the distance F of the end beyond it
    // (F0 at the start, g0 the outward speed there): of the walls the end
    // is beyond, the one reached first along the straight line (the
    // smallest -F0 / (F - F0), compared without the divisions); else the
    // wall of the attempt
    int f = -1;
    cudaParticleType F = 0, F0 = 0, g0 = 0;
    cudaParticleType Fatt = 0;
#pragma unroll
    for (int a = 0; a < 3; a++) {
#pragma unroll
      for (int side = 0; side < 2; side++) {
        const cudaParticleType wall = side ? hi[a] : lo[a];
        const cudaParticleType sign = side ? 1.0 : -1.0;
        const cudaParticleType Fe = sign * (e.x[a] - wall);
        if (Fe > 0) {
          const cudaParticleType Fs = sign * (s.x[a] - wall);
          if (f < 0 || -Fs * (F - F0) < -F0 * (Fe - Fs)) {
            f = 2 * a + side;
            F = Fe;
            F0 = Fs;
            g0 = sign * speed * s.v[a];
          }
        } else if (2 * a + side == face) {
          Fatt = Fe;
        }
      }
    }
    if (f < 0 && face >= 0) {
      f = face;
      F = Fatt;
    }

    // no wall: the push was over the rest of the step, which is complete
    if (f < 0) {
      s = e;
      return true;
    }

    if (fabs(F) <= tol || (f == face && refinements == kMaxWallRefinements)) {
      // Landed.  On every wall the end is beyond: the position on the wall,
      // the normal velocity reversed.  An end inside all of them is at the
      // wall of the attempt: the velocity normal to that one.  (The axes
      // are compared, not indexed: an index would put the state in memory.)
      const int axis = f >> 1;
#pragma unroll
      for (int a = 0; a < 3; a++) {
        const bool beyond = e.x[a] < lo[a] || e.x[a] > hi[a];
        if (beyond)
          e.x[a] = e.x[a] < lo[a] ? lo[a] : hi[a];
        if (beyond || a == axis)
          e.v[a] = -e.v[a];
      }
      s = e;
      T -= h;
      h = T;
      face = -1;
    } else {
      // Refine the duration.  A new attempt starts from the start of the
      // segment and this trial, with the estimate of wallTime.  A later
      // trial replaces its end of the bracket, and the next duration is the
      // secant through the last two trials.
      cudaParticleType hn;
      if (f != face) {
        face = f;
        refinements = 0;
        hLo = 0;
        FLo = F0;
        hHi = h;
        FHi = F;
        hn = wallTime(F0, g0, h, F);
      } else {
        if (F > 0) {
          hHi = h;
          FHi = F;
        } else {
          hLo = h;
          FLo = F;
        }
        hn = h - F * (h - hPrev) / (F - FPrev);
      }
      hPrev = h;
      FPrev = F;
      // strictly inside the bracket: else the secant through its ends, else
      // (a NaN, a flat secant) its middle
      if (!(hn > hLo && hn < hHi))
        hn = hLo - FLo * (hHi - hLo) / (FHi - FLo);
      if (!(hn > hLo && hn < hHi))
        hn = 0.5 * (hLo + hHi);
      h = hn;
      refinements++;
    }

    // a landing may have used up the step
    if (!(T > 0))
      return true;
  }
}

#endif // MOVER_PUSH_CUH
