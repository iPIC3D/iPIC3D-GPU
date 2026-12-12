#ifndef FIELD_OUTPUT_H
#define FIELD_OUTPUT_H

#include "EMfields3D.h"
#include "Grid3DCU.h"
#include "HostFieldLoops.h"
#include "OutputTagConfig.h"
#include <memory>

namespace fieldOutput {

// Per-rank files include the node shared by adjacent ranks.
using Shape = std::array<int, 3>;
inline Shape activeNodes(const Grid3DCU& grid) {
  return {grid.getNXN() - 2, grid.getNYN() - 2, grid.getNZN() - 2};
}

// Resolve views once per quantity. The imposed magnetic field is added
// while packing diagnostics and is reconstructed on restart.
using Vector = std::array<arr3_double, 3>;
inline Vector externalB(EMfields3D& f) {
  return {f.getBx_ext(), f.getBy_ext(), f.getBz_ext()};
}
inline Vector vectorComponents(EMfields3D& f, OutputVariable v) {
  if (v.kind == Quantity::B)
    return {f.getBx(), f.getBy(), f.getBz()};
  if (v.kind == Quantity::E)
    return {f.getEx(), f.getEy(), f.getEz()};
  if (v.species >= 0)
    return {f.getJxs(v.species), f.getJys(v.species), f.getJzs(v.species)};
  return {f.getJx(), f.getJy(), f.getJz()};
}

inline arr3_double density(EMfields3D& f, OutputVariable v) {
  return v.species < 0 ? f.getRHOn() : f.getRHOns(v.species);
}

// Pressure has one array per component. Heat flux stores all components
// in a single array, interleaved by species on the leading axis.
struct TensorComponent {
  const_arr4_double values;
  int heatComponent;

  const double* row(int species, int i, int j, int k) const {
    const int index = heatComponent < 0
                          ? species
                          : HeatFlux::componentIndex(species, heatComponent);
    return &values.get(index, i, j, k);
  }
};

inline TensorComponent tensor(EMfields3D& f, OutputVariable v) {
  if (v.kind == Quantity::HeatFlux)
    return {f.getHeatFlux(), v.component};
  using Getter = arr4_double (EMfields3D::*)();
  static constexpr Getter pressure[] = {
      &EMfields3D::getpXXsn, &EMfields3D::getpXYsn, &EMfields3D::getpXZsn,
      &EMfields3D::getpYYsn, &EMfields3D::getpYZsn, &EMfields3D::getpZZsn};
  static_assert(std::size(pressure) == kPressureNames.size());
  return {(f.*pressure[v.component])(), -1};
}

// Only the serial adapter accepts individual axes from legacy direct calls.
struct Packing {
  bool evolvedB = false, rawSpeciesDensity = false;
  unsigned magnetic = 7, electric = 7, current = 7, speciesCurrent = 7;

  unsigned axes(OutputVariable v) const {
    if (v.kind == Quantity::B)
      return magnetic;
    if (v.kind == Quantity::E)
      return electric;
    return v.species < 0 ? current : speciesCurrent;
  }
};
inline constexpr Packing checkpointValues{true, true};

/** One reusable slab per writer. Both HDF5 backends and ADIOS2 checkpoints
 *  consume each component before the next component overwrites the slab. */
class PackedFields {
  std::unique_ptr<double[]> storage_;
  std::size_t capacity_ = 0;

public:
  template <typename Write>
  void forEach(const OutputTagConfig& cfg, EMfields3D& f, int ns, Shape shape,
               Write&& write, Packing options = {}) {
    const int nx = shape[0], ny = shape[1], nz = shape[2];
    const auto count = std::size_t(nx) * ny * nz;
    if (capacity_ < count) {
      storage_.reset(new double[count]);
      capacity_ = count;
    }
    double* const packed = storage_.get();
    auto pack = [&](const_arr3_double field, double scale = 1.0) {
      packRows(
          packed, nx, ny, nz,
          [&](int i, int j) { return &field.get(i + 1, j + 1, 1); }, scale);
    };
    cfg.forEach([&](OutputVariable v) {
      if (v.isVector()) {
        const auto xyz = vectorComponents(f, v);
        const auto axes = options.axes(v);
        for (int c = 0; c < 3; ++c) {
          if (!(axes & (1u << c)))
            continue;
          if (v.kind == Quantity::B && !options.evolvedB) {
            const auto ext = externalB(f)[c];
            fillRows(packed, nx, ny, nz, [&](double* dst, int i, int j) {
              const auto* b = &xyz[c].get(i + 1, j + 1, 1);
              const auto* imposed = &ext.get(i + 1, j + 1, 1);
              for (int k = 0; k < nz; ++k)
                dst[k] = b[k] + imposed[k];
            });
          } else {
            pack(xyz[c]);
          }
          write(v, c, packed);
        }
        return;
      }
      if (v.kind == Quantity::Rho) {
        pack(density(f, v), options.rawSpeciesDensity && v.species >= 0
                                ? 1.0
                                : kOutputDensityScale);
      } else {
        const auto data = tensor(f, v);
        if (v.species >= 0) {
          packRows(packed, nx, ny, nz, [&](int i, int j) {
            return data.row(v.species, i + 1, j + 1, 1);
          });
        } else {
          fillRows(packed, nx, ny, nz, [&](double* dst, int i, int j) {
            std::fill_n(dst, nz, 0.0);
            for (int s = 0; s < ns; ++s) {
              const double* src = data.row(s, i + 1, j + 1, 1);
              for (int k = 0; k < nz; ++k)
                dst[k] += src[k];
            }
          });
        }
      }
      write(v, 0, packed);
    });
  }
};

} // namespace fieldOutput
#endif
