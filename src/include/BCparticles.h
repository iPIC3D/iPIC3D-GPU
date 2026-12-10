#ifndef BC_PARTICLES_H
#define BC_PARTICLES_H

#include "BoundaryFaces.h"
#include "cudaTypeDef.cuh" // __host__, __device__

namespace BCparticles {
/** The face a point outside the box [lo, hi] leaves through, the first in
 *  Face order of those it lies beyond, or -1 inside the box.  A point
 *  exactly on a face is inside.  The one rule of the host exchange and of
 *  the mover.  Early returns: with a chain of selects the host send loop
 *  is 30 % slower per particle, and the mover no faster. */
__host__ __device__ inline int departureFace(double x, double y, double z,
                                             double xLo, double xHi, double yLo,
                                             double yHi, double zLo,
                                             double zHi) {
  if (x < xLo)
    return FACE_XL;
  if (x > xHi)
    return FACE_XR;
  if (y < yLo)
    return FACE_YL;
  if (y > yHi)
    return FACE_YR;
  if (z < zLo)
    return FACE_ZL;
  return z > zHi ? FACE_ZR : -1;
}

/** Whether a coordinate lies beyond [lo, hi]: departureFace along one axis. */
__host__ __device__ inline bool beyond(double x, double lo, double hi) {
  return departureFace(x, 0., 0., lo, hi, 0., 0., 0., 0.) >= 0;
}
} // namespace BCparticles

#endif // BC_PARTICLES_H
