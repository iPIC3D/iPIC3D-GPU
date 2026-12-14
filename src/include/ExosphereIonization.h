#ifndef EXOSPHERE_IONIZATION_H
#define EXOSPHERE_IONIZATION_H

#include "Particle.h"
#include <random>
#include <vector>

class Collective;
class Grid3DCU;
class VCtopology3D;

// CPU photoionization. Each species owns its RNG and reusable output buffer.
// Different species may be sampled concurrently, including a neutral pair.
class ExosphereIonization {
public:
  ExosphereIonization(const Collective* collective, const Grid3DCU* grid,
                      const VCtopology3D* topology);

  // The global species index selects a planetary species. maxToAdd is an
  // explicit allowance, including zero. The result lasts until that species
  // is sampled again.
  const std::vector<SpeciesParticle>& sampleIonizedParticles(int species,
                                                             int maxToAdd);

  // Last sample, local to this MPI rank.
  double getTotalInjectedCharge() const;
  double getSpeciesInjectedCharge(int species) const;
  int getLastInjectedCount(int species) const;

private:
  struct State {
    std::mt19937_64 rng;
    std::vector<SpeciesParticle> particles;
  };
  int localIndex(int species) const;

  const Collective& col;
  const Grid3DCU& grid;
  std::vector<State> states;
};

#endif
