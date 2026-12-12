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

/*******************************************************************************************
  PSKOutput.h  -  Framework classes for PARSEK output
  -------------------
developers: D. Burgess, June/July 2006
 ********************************************************************************************/
#ifndef PSK_OUTPUT_H
#define PSK_OUTPUT_H

#include <algorithm>
#include <fstream>
#include <iostream>
#include <limits>
#include <list>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "Collective.h"
#include "Field.h"
#include "FieldOutput.h"
#include "MPIdata.h"
#include "OutputTagConfig.h"
#include "PSKException.h"
#include "ParticleSample.h"
#include "ParticleSoAHost.h"
#include "RestartSlotManager.h"
#include "VCtopology3D.h"
#include "errors.h"
#include "ipicdefs.h"
#include "restartOutputFiles.h"

using std::cout;
using std::endl;
using std::ofstream;
using std::string;
using std::stringstream;

/**
 *
 * Framework classes for PARSEK output
 * @date June/July 2006
 * @author David Burgess
 * @version 2.0
 *
 */

namespace PSK {

/** class for handling IO exception*/
class OutputException : public Exception {
public:
  OutputException(const std::string& err_str, const std::string fn_str = "",
                  int sys_errno = 0)
      : Exception(err_str, fn_str, sys_errno) {
    _type_str += "::OutputException";
  }
  OutputException(const char* err_str, const char* fn_str = "",
                  int sys_errno = 0)
      : Exception(err_str, fn_str, sys_errno) {
    _type_str += "::OutputException";
  }
};

/** Extents in file order. */
class Dimens {
  std::vector<int> _dimens;

public:
  Dimens() = default;
  Dimens(std::vector<int> dims) : _dimens(std::move(dims)) {
    for (int d : _dimens)
      if (d < 0) {
        eprintf("Negative output extent %d", d);
      }
  }
  Dimens(int x) : Dimens(std::vector<int>{x}) {}
  Dimens(int x, int y) : Dimens(std::vector<int>{x, y}) {}
  Dimens(int x, int y, int z) : Dimens(std::vector<int>{x, y, z}) {}
  Dimens(int x, int y, int z, int w) : Dimens(std::vector<int>{x, y, z, w}) {}

  int size() const { return _dimens.size(); }
  int operator[](int i) const { return _dimens[i]; }
  size_t nels() const {
    size_t n = 1;
    for (int d : _dimens) {
      if (d && n > std::numeric_limits<size_t>::max() / d) {
        eprintf("Output dimensions exceed addressable memory");
      }
      n *= d;
    }
    return n;
  }
};

/**
 *  !\brief Virtual base class
 *
 */
class OutputAdaptor {

public:
  OutputAdaptor(void) { ; }
  virtual void open(const std::string& outf) {
    eprintf("Function not implemented");
  }
  virtual void close(void) { eprintf("Function not implemented"); }

  // write int functions
  virtual void write(const std::string& objname, int i) {
    eprintf("Function not implemented");
  }
  virtual void write(const std::string& objname, const Dimens dimens,
                     const int* i_array) {
    eprintf("Function not implemented");
  }
  virtual void write(const std::string& objname, const Dimens dimens,
                     const longid* i_array) {
    eprintf("Function not implemented");
  }
  virtual void write(const std::string& objname, const Dimens dimens,
                     const std::vector<int>& i_array) {
    eprintf("Function not implemented");
  }

  // write float functions
  virtual void write(const std::string& objname, float f) {
    eprintf("Function not implemented");
  }
  virtual void write(const std::string& objname, const Dimens dimens,
                     const float* f_array) {
    eprintf("Function not implemented");
  }
  virtual void write(const std::string& objname, const Dimens dimens,
                     const std::vector<float>& f_array) {
    eprintf("Function not implemented");
  }

  // write double functions
  virtual void write(const std::string& objname, double d) {
    eprintf("Function not implemented");
  }
  virtual void write(const std::string& objname, const Dimens dimens,
                     const double* d_array) {
    eprintf("Function not implemented");
  }
  virtual void write(const std::string& objname, const Dimens dimens,
                     const std::vector<double>& d_array) {
    eprintf("Function not implemented");
  }
};
/** bse class for output agent */
class OutputAgentBase {

public:
  OutputAgentBase(void) { ; }
  OutputAgentBase(const OutputAgentBase& a) { ; }

  virtual void output(const std::string& tag, int cycle) = 0;

  virtual void open(const std::string& outf) = 0;
  virtual void close(void) = 0;
};

/** \brief Base class for OutputAgents using template for output adaptor */
template <class Toa> class OutputAgent : public OutputAgentBase {

protected:
  Toa output_adaptor;

public:
  OutputAgent(void) { ; }
  OutputAgent(const OutputAgent& a) { ; }

  virtual void output(const std::string& tag, int cycle) = 0;

  void open(const std::string& outf) { output_adaptor.open(outf); }
  void open_append(const std::string& outf) {
    output_adaptor.open_append(outf);
  }

  void close(void) { output_adaptor.close(); }
  /** One double as the dataset objname of the open file. */
  void write(const std::string& objname, double value) {
    output_adaptor.write(objname, value);
  }
  /** A one-dimensional array as the dataset objname of the open file. */
  template <class Array>
  void write(const std::string& objname, const Array& values) {
    output_adaptor.write(objname, Dimens(static_cast<int>(values.size())),
                         values.data());
  }
  // grid
  Grid* mygrid;
};

/** \brief Container (list) class for OutputAgents */
template <class Toa> class OutputManager {
  std::list<OutputAgentBase*> agents_list;

public:
  OutputManager(void) { ; }

  void push_back(OutputAgentBase* a_p) { agents_list.push_back(a_p); }

  void output(const std::string& tag, int cycle) {
    typename std::list<OutputAgentBase*>::iterator p = agents_list.begin();
    while (p != agents_list.end())
      (*p++)->output(tag, cycle);
  }
};

// ======================================================================

class coutOutputAdaptor : public OutputAdaptor {

public:
  coutOutputAdaptor(void) { ; }
  void open(const std::string& outf) {
    std::cout << "coutPSKOutputAdaptor open() file: " << outf << "\n";
  }
  void close(void) { std::cout << "coutPSKOutputAdaptor close()\n"; }

  // write int functions
  void write(const std::string& objname, int i) {
    std::cout << "coutPSKOutputAdaptor write int: <" << objname << "> : " << i
              << "\n";
  }

  void write(const std::string& objname, const Dimens dimens,
             const int* i_array) {
    std::cout << "coutPSKOutputAdaptor write int* array: <" << objname
              << "> : " << "\n";
  }
  void write(const std::string& objname, const Dimens dimens,
             const longid* i_array) {
    std::cout << "coutPSKOutputAdaptor write longid* array: <" << objname
              << "> : " << "\n";
  }
  void write(const std::string& objname, const Dimens dimens,
             const std::vector<int>& i_array) {
    std::cout << "coutPSKOutputAdaptor write vector<int> array: <" << objname
              << "> : " << "\n";
  }

  // write float functions
  void write(const std::string& objname, float f) {
    std::cout << "coutPSKOutputAdaptor write float: <" << objname << "> : " << f
              << "\n";
  }
  void write(const std::string& objname, const Dimens dimens,
             const float* f_array) {
    std::cout << "coutPSKOutputAdaptor write float* array: <" << objname
              << "> : " << "\n";
  }
  void write(const std::string& objname, const Dimens dimens,
             const std::vector<float>& f_array) {
    std::cout << "coutPSKOutputAdaptor write vector<float> array: <" << objname
              << "> : " << "\n";
  }

  // write double functions
  void write(const std::string& objname, double d) {
    std::cout << "coutPSKOutputAdaptor write double: <" << objname
              << "> : " << d << "\n";
  }
  void write(const std::string& objname, const Dimens dimens,
             const double* d_array) {
    std::cout << "coutPSKOutputAdaptor write double* array: <" << objname
              << "> : " << "\n";
  }
  void write(const std::string& objname, const Dimens dimens,
             const std::vector<double>& d_array) {
    std::cout << "coutPSKOutputAdaptor write vector<double> array: <" << objname
              << "> : " << "\n";
  }
};

} // end namespace PSK

template <class Toa> class myOutputAgent : public PSK::OutputAgent<Toa> {
  Field* _field;
  Grid* _grid;
  VCtopology3D* _vct;
  Collective* _col;
  std::vector<Particles*> _part;
  fieldOutput::PackedFields packed_;

public:
  void set_simulation_pointers(Field* field, Grid* grid, VCtopology3D* vct,
                               Collective* col) {
    _field = field;
    _grid = grid;
    _vct = vct;
    _col = col;
  }

  void set_simulation_pointers_part(Particles* part) { _part.push_back(part); }

  /** method to write on disk. Acceptable tags are:

    collective
    total_topology
    proc_topology
    Ball --> to write all B components
    Bx,By,Bz
    Eall --> to write all E components
    Ex,Ey,Ez
    phi --> scalar vector
    Jall --> to write all J (current density) components
    Jx,Jy,Jz
    Jsall --> to write all Js (current densities for each species) components
    Jxs,Jys,Jzs
    rhos -> charge densities for each species
    pressure -> pressure tensor for each species
    k_energy -> kinetic energy for each species
    B_energy -> magnetic field energy of this rank
    E_energy -> electric field energy of this rank

    The solver uses these tags for metadata. Checkpoint fields share their
    typed selection with ADIOS2.
*/

  void output(const string& tag, int cycle) {
    const auto suffix = "/cycle_" + std::to_string(cycle);
    const auto tags = splitTags(tag);
    auto has = [&](const char* name) { return hasTag(tags, name); };
    const int ns = _col->getNs();
    if (has("last_cycle"))
      this->output_adaptor.write(RestartCheckpoint::hdf5CycleName, cycle);
    if (has("collective")) {

      this->output_adaptor.write("/collective/Lx", _col->getLx());
      this->output_adaptor.write("/collective/Ly", _col->getLy());
      this->output_adaptor.write("/collective/Lz", _col->getLz());
      this->output_adaptor.write("/collective/x_center_dipole",
                                 _col->getx_center_dipole());
      this->output_adaptor.write("/collective/y_center_dipole",
                                 _col->gety_center_dipole());
      this->output_adaptor.write("/collective/z_center_dipole",
                                 _col->getz_center_dipole());
      this->output_adaptor.write("/collective/x_center_planet",
                                 _col->getx_center_planet());
      this->output_adaptor.write("/collective/y_center_planet",
                                 _col->gety_center_planet());
      this->output_adaptor.write("/collective/z_center_planet",
                                 _col->getz_center_planet());
      this->output_adaptor.write("/collective/Planet_radius",
                                 _col->getPlanet_radius());
      this->output_adaptor.write("/collective/Bx0", _col->getB0x());
      this->output_adaptor.write("/collective/By0", _col->getB0y());
      this->output_adaptor.write("/collective/Bz0", _col->getB0z());
      this->output_adaptor.write("/collective/Nxc", _col->getNxc());
      this->output_adaptor.write("/collective/Nyc", _col->getNyc());
      this->output_adaptor.write("/collective/Nzc", _col->getNzc());
      this->output_adaptor.write("/collective/Dx", _col->getDx());
      this->output_adaptor.write("/collective/Dy", _col->getDy());
      this->output_adaptor.write("/collective/Dz", _col->getDz());
      this->output_adaptor.write("/collective/Dt", _col->getDt());
      this->output_adaptor.write("/collective/Th", _col->getTh());
      this->output_adaptor.write("/collective/Ncycles", _col->getNcycles());
      this->output_adaptor.write("/collective/Ns", _col->getNs());
      this->output_adaptor.write("/collective/NsTestPart",
                                 _col->getNsTestPart());
      this->output_adaptor.write("/collective/c", _col->getC());
      this->output_adaptor.write("/collective/Smooth", _col->getSmooth());

      for (int f = 0; f < kFaces; f++) {
        const std::string name = kFaceNames[f];
        this->output_adaptor.write("/collective/bc/Pface" + name,
                                   _col->getBcPface(f));
        this->output_adaptor.write("/collective/bc/PHIface" + name,
                                   _col->getBcPHIface(f));
        this->output_adaptor.write("/collective/bc/EMface" + name,
                                   _col->getBcEMface(f));
      }

      for (int i = 0; i < ns; ++i) {
        const auto species = std::to_string(i);
        this->output_adaptor.write("/collective/species_" + species + "/Npcelx",
                                   _col->getNpcelx(i));
        this->output_adaptor.write("/collective/species_" + species + "/Npcely",
                                   _col->getNpcely(i));
        this->output_adaptor.write("/collective/species_" + species + "/Npcelz",
                                   _col->getNpcelz(i));
        this->output_adaptor.write("/collective/species_" + species + "/qom",
                                   _col->getQOM(i));
        this->output_adaptor.write("/collective/species_" + species + "/uth",
                                   _col->getUth(i));
        this->output_adaptor.write("/collective/species_" + species + "/vth",
                                   _col->getVth(i));
        this->output_adaptor.write("/collective/species_" + species + "/wth",
                                   _col->getWth(i));
        this->output_adaptor.write("/collective/species_" + species + "/u0",
                                   _col->getU0(i));
        this->output_adaptor.write("/collective/species_" + species + "/v0",
                                   _col->getV0(i));
        this->output_adaptor.write("/collective/species_" + species + "/w0",
                                   _col->getW0(i));
      };

      const int nstestpart = _col->getNsTestPart();
      for (int i = 0; i < nstestpart; ++i) {
        const auto species = std::to_string(i + ns);
        this->output_adaptor.write("/collective/testspecies_" + species +
                                       "/Npcelx",
                                   _col->getNpcelx(i + ns));
        this->output_adaptor.write("/collective/testspecies_" + species +
                                       "/Npcely",
                                   _col->getNpcely(i + ns));
        this->output_adaptor.write("/collective/testspecies_" + species +
                                       "/Npcelz",
                                   _col->getNpcelz(i + ns));
        this->output_adaptor.write("/collective/testspecies_" + species +
                                       "/qom",
                                   _col->getQOM(i + ns));
        this->output_adaptor.write("/collective/testspecies_" + species +
                                       "/pitch_angle",
                                   _col->getPitchAngle(i));
        this->output_adaptor.write("/collective/testspecies_" + species +
                                       "/energy",
                                   _col->getEnergy(i));
      };
    }

    if (has("total_topology")) {
      this->output_adaptor.write("/topology/XLEN", _vct->getXLEN());
      this->output_adaptor.write("/topology/YLEN", _vct->getYLEN());
      this->output_adaptor.write("/topology/ZLEN", _vct->getZLEN());
      this->output_adaptor.write("/topology/Nprocs", _vct->getNprocs());
      this->output_adaptor.write("/topology/periodicX", _vct->getPERIODICX());
      this->output_adaptor.write("/topology/periodicY", _vct->getPERIODICY());
      this->output_adaptor.write("/topology/periodicZ", _vct->getPERIODICZ());
    }

    if (has("proc_topology")) {
      const auto topology = RankTopology::from(*_vct);
      this->output_adaptor.write(
          RankTopology::hdf5Path(RankTopology::coordinatesName), PSK::Dimens(3),
          topology.coordinates.data());
      auto scalar = [&](const char* name, int value) {
        this->output_adaptor.write(RankTopology::hdf5Path(name), value);
      };
      scalar(RankTopology::rankName, _vct->getCartesian_rank());
      topology.forEachNeighbour(scalar);
    }

    // Translate direct component requests once. Normal field output and
    // checkpoint writes already have a typed selection.
    auto axes = [&](const char* all, const char* x, const char* y,
                    const char* z) {
      return has(all) ? 7u
                      : unsigned(has(x)) | (unsigned(has(y)) << 1) |
                            (unsigned(has(z)) << 2);
    };
    const fieldOutput::Packing packing{has("Ball"),
                                       true,
                                       axes("Ball", "Bx", "By", "Bz"),
                                       axes("Eall", "Ex", "Ey", "Ez"),
                                       axes("Jall", "Jx", "Jy", "Jz"),
                                       axes("Jsall", "Jxs", "Jys", "Jzs")};
    OutputTagConfig cfg;
    cfg.writeB = packing.magnetic;
    cfg.writeE = packing.electric;
    cfg.current.total = packing.current;
    if (packing.speciesCurrent)
      cfg.current.selectAll(ns);
    if (has("rhos"))
      cfg.rho.selectAll(ns);
    if (has("pressure"))
      for (auto& component : cfg.pressure)
        component.selectAll(ns);
    if (cfg.current.total)
      _field->sumOverSpeciesJ();
    if (cfg.any())
      outputFieldsMoments(cfg, cycle, packing);

    if (has("phi"))
      this->output_adaptor.write("/potentials/phi" + suffix,
                                 PSK::Dimens(_grid->getNXC() - 2,
                                             _grid->getNYC() - 2,
                                             _grid->getNZC() - 2),
                                 _field->getPHI());

    // kinetic energy of species i on this rank, of the host particles as
    // last copied from the GPU (Ke[i] of ConservedQuantities.txt is summed
    // on the GPU, particleSums.cuh). Not used: no output requests this tag
    if (has("k_energy")) {
      for (int i = 0; i < ns; ++i) {
        const auto species = std::to_string(i);
        this->output_adaptor.write("/energy/kinetic/species_" + species +
                                       suffix,
                                   _part[i]->getLocalKinetic().energy);
      }
    }

    // magnetic and electric energy of this rank (getLocalBenergy: its cells,
    // getLocalEenergy: its owned nodes, trapezoidal weights); the sums over
    // the ranks are Benergy / Eenergy of ConservedQuantities.txt
    if (has("B_energy"))
      this->output_adaptor.write("/energy/magnetic" + suffix,
                                 _field->getLocalBenergy());
    if (has("E_energy"))
      this->output_adaptor.write("/energy/electric" + suffix,
                                 _field->getLocalEenergy());
  }

  /**
   * @brief Write field and moment data controlled by OutputTagConfig.
   *
   * Writes the selected datasets under /fields and /moments, the paths
   * output(tag) also uses.
   */
  void outputFieldsMoments(const OutputTagConfig& cfg, int cycle,
                           fieldOutput::Packing options = {}) {
    const auto shape = fieldOutput::activeNodes(*_grid);
    const PSK::Dimens dims(shape[0], shape[1], shape[2]);
    packed_.forEach(
        cfg, *_field, _col->getNs(), shape,
        [&](OutputVariable var, int axis, const double* data) {
          this->output_adaptor.write(var.serialPath(axis, cycle), dims, data);
        },
        options);
  }

  void writeCheckpointFields(int cycle) {
    outputFieldsMoments(_col->getCheckpointConfig(), cycle,
                        fieldOutput::checkpointValues);
  }

  /** Write the requested arrays for each selected species, including ID
   *  when the species tracks particle IDs. The dataset paths are
   *  /particles/species_<s>/<x|y|z|u|v|w|q|ID>/cycle_<cycle>. */
  void writeParticles(const ParticleOutputArrays& arrays, int cycle,
                      const std::vector<int>& species,
                      const std::vector<ParticleView>& views) {
    for (const int s : species)
      writeArrays(ParticleDatasets::hdf5(s, cycle), views[s], arrays);
  }

  /** The same arrays of every particle of every test-particle species:
   *  /testparticles/species_<s>/<x|y|z|u|v|w|q|ID>/cycle_<cycle>. */
  void writeTestParticles(const ParticleOutputArrays& arrays, int cycle) {
    const int ns = _col->getNs();
    for (int i = 0; i < _col->getNsTestPart(); ++i) {
      const ParticleSoAHost& p = *_part[i + ns];
      writeArrays(ParticleDatasets::hdf5(p.get_species_num(), cycle, true),
                  viewOf(p), arrays);
    }
  }

  /** Every array of every particle of every species and test-particle
   *  species: a checkpoint. */
  void writeAllParticles(int cycle,
                         const std::vector<ParticleView>& particles) {
    writeParticles(ParticleOutputArrays::all(), cycle, _col->getAllSpecies(),
                   particles);
    writeTestParticles(ParticleOutputArrays::all(), cycle);
  }

private:
  static bool hasTag(const std::vector<string>& tags, const char* name) {
    return std::find(tags.begin(), tags.end(), name) != tags.end();
  }

  void writeArrays(const ParticleDatasets& names, const ParticleView& p,
                   const ParticleOutputArrays& arrays) {
    const PSK::Dimens n((int)p.nop);
    arrays.forEach(
        p, p.hasID, [&](const char* name, const char*, const auto* data) {
          this->output_adaptor.write(names.path(name), n, nonNull(data, p.nop));
        });
  }
};

#endif // PSK_OUTPUT_H
