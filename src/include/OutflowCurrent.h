#ifndef OUTFLOW_CURRENT_H
#define OUTFLOW_CURRENT_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

/** Limits of the copy factor g. */
inline constexpr double kOutflowCurrentMinFactor = 0.5;
inline constexpr double kOutflowCurrentMaxFactor = 2.0;
/** Weight of one cycle in the running mean of the source charge copied. */
inline constexpr double kOutflowCurrentMeanWeight = 0.01;
/** Gain of the integral on the net charge, over the relaxation time. */
inline constexpr double kOutflowCurrentIntegralGain = 0.25;
/** The dataset of the state in a checkpoint rank file. */
inline constexpr const char* kOutflowCurrentName = "outflow_current";

/**
 * @brief The control that the selected outflow bands of a rank share.
 *
 * The state is the integral and, per species, the net charge the box gained
 * through the bands and the running mean of the source charge the copies
 * carry per cycle.  The copy factor g of the next push is a function of it
 * (copyFactor).  A checkpoint holds the state as one array (record): the
 * bands, the integral, then the net charge and the mean of each species.
 */
struct OutflowCurrent {
  struct Species {
    double netCharge = 0.0;
    double meanCopyCharge = 0.0;

    void addFlux(double copied, double lost, double appliedFactor) {
      netCharge += copied - lost;
      const double source = std::fabs(copied) / appliedFactor;
      meanCopyCharge = meanCopyCharge > 0
                           ? meanCopyCharge + kOutflowCurrentMeanWeight *
                                                  (source - meanCopyCharge)
                           : source;
    }
  };
  double integral = 0.0;
  /** Empty on a rank without selected bands. */
  std::vector<Species> species;

  /** Negative-species weight for the next push. On restart, evaluate the
   *  saved integral without advancing the controller by another cycle. */
  double copyFactor(double charge, double negativeSource, double tau,
                    bool advance) {
    if (negativeSource == 0)
      return 1.0;
    const double response = negativeSource * tau;
    if (advance) {
      // Only integrate as far as the actuator can respond this cycle. This
      // also lets an integral unwind when a changing source moves the limits.
      const double error = charge + integral;
      const double step = (kOutflowCurrentIntegralGain / tau) * charge;
      const double lower = (kOutflowCurrentMinFactor - 1.0) * response - error;
      const double upper = (kOutflowCurrentMaxFactor - 1.0) * response - error;
      integral += std::clamp(step, std::min(lower, 0.0), std::max(upper, 0.0));
    }
    return std::clamp(1.0 + (charge + integral) / response,
                      kOutflowCurrentMinFactor, kOutflowCurrentMaxFactor);
  }

  /** The state as a checkpoint record of the rank's bands `faces` (bit f:
   *  the band of face f, MoverBoundaries::countOutflowFaces); empty without
   *  bands. */
  std::vector<double> record(unsigned faces) const {
    if (!faces)
      return {};
    std::vector<double> values;
    values.reserve(2 + 2 * species.size());
    values.push_back(faces);
    values.push_back(integral);
    for (const Species& s : species) {
      values.push_back(s.netCharge);
      values.push_back(s.meanCopyCharge);
    }
    return values;
  }

  /** The state of a record of the bands `faces` and of the same number of
   *  species: false, and the state unchanged, for any other record. */
  bool restore(const std::vector<double>& values, unsigned faces) {
    if (values.size() != 2 + 2 * species.size() || values[0] != double(faces))
      return false;
    integral = values[1];
    for (std::size_t i = 0; i < species.size(); ++i)
      species[i] = {values[2 + 2 * i], values[3 + 2 * i]};
    return true;
  }
};

#endif
