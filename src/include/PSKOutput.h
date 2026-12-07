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
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "Collective.h"
#include "Field.h"
#include "MPIdata.h"
#include "OutputTagConfig.h"
#include "PSKException.h"
#include "ParticleSample.h"
#include "ParticleSoAHost.h"
#include "RestartParticleCellMetadata.h"
#include "VCtopology3D.h"
#include "errors.h"
#include "ipicdefs.h"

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
  const RestartParticleCellMetadata* restartParticleCellMetadata_ = nullptr;

public:
  void set_simulation_pointers(Field* field, Grid* grid, VCtopology3D* vct,
                               Collective* col) {
    _field = field;
    _grid = grid;
    _vct = vct;
    _col = col;
  }

  void set_simulation_pointers_part(Particles* part) { _part.push_back(part); }

  void set_restart_particle_cell_metadata(
      const RestartParticleCellMetadata* metadata) {
    restartParticleCellMetadata_ = metadata;
  }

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

    The solver requests collective, total_topology, proc_topology,
    particle_cell_metadata, last_cycle and the restart tag
    "Eall + Ball + rhos + Jsall + pressure"; the other tags are not requested
    currently.
*/

  void output(const string& tag, int cycle) {
    const auto suffix = "/cycle_" + std::to_string(cycle);
    const auto tags = splitTags(tag);
    auto has = [&](const char* name) { return hasTag(tags, name); };
    const int ns = _col->getNs();
    if (has("last_cycle"))
      this->output_adaptor.write("/last_cycle", cycle);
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

      this->output_adaptor.write("/collective/bc/PfaceXright",
                                 _col->getBcPfaceXright());
      this->output_adaptor.write("/collective/bc/PfaceXleft",
                                 _col->getBcPfaceXleft());
      this->output_adaptor.write("/collective/bc/PfaceYright",
                                 _col->getBcPfaceYright());
      this->output_adaptor.write("/collective/bc/PfaceYleft",
                                 _col->getBcPfaceYleft());
      this->output_adaptor.write("/collective/bc/PfaceZright",
                                 _col->getBcPfaceZright());
      this->output_adaptor.write("/collective/bc/PfaceZleft",
                                 _col->getBcPfaceZleft());

      this->output_adaptor.write("/collective/bc/PHIfaceXright",
                                 _col->getBcPHIfaceXright());
      this->output_adaptor.write("/collective/bc/PHIfaceXleft",
                                 _col->getBcPHIfaceXleft());
      this->output_adaptor.write("/collective/bc/PHIfaceYright",
                                 _col->getBcPHIfaceYright());
      this->output_adaptor.write("/collective/bc/PHIfaceYleft",
                                 _col->getBcPHIfaceYleft());
      this->output_adaptor.write("/collective/bc/PHIfaceZright",
                                 _col->getBcPHIfaceZright());
      this->output_adaptor.write("/collective/bc/PHIfaceZleft",
                                 _col->getBcPHIfaceZleft());

      this->output_adaptor.write("/collective/bc/EMfaceXright",
                                 _col->getBcEMfaceXright());
      this->output_adaptor.write("/collective/bc/EMfaceXleft",
                                 _col->getBcEMfaceXleft());
      this->output_adaptor.write("/collective/bc/EMfaceYright",
                                 _col->getBcEMfaceYright());
      this->output_adaptor.write("/collective/bc/EMfaceYleft",
                                 _col->getBcEMfaceYleft());
      this->output_adaptor.write("/collective/bc/EMfaceZright",
                                 _col->getBcEMfaceZright());
      this->output_adaptor.write("/collective/bc/EMfaceZleft",
                                 _col->getBcEMfaceZleft());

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
      const int coord[] = {_vct->getCoordinates(0), _vct->getCoordinates(1),
                           _vct->getCoordinates(2)};
      this->output_adaptor.write("/topology/cartesian_coord", PSK::Dimens(3),
                                 coord);
      this->output_adaptor.write("/topology/cartesian_rank",
                                 _vct->getCartesian_rank());
      this->output_adaptor.write("/topology/Xleft_neighbor",
                                 _vct->getXleft_neighbor());
      this->output_adaptor.write("/topology/Xright_neighbor",
                                 _vct->getXright_neighbor());
      this->output_adaptor.write("/topology/Yleft_neighbor",
                                 _vct->getYleft_neighbor());
      this->output_adaptor.write("/topology/Yright_neighbor",
                                 _vct->getYright_neighbor());
      this->output_adaptor.write("/topology/Zleft_neighbor",
                                 _vct->getZleft_neighbor());
      this->output_adaptor.write("/topology/Zright_neighbor",
                                 _vct->getZright_neighbor());
    }

    if (has("particle_cell_metadata")) {
      if (!restartParticleCellMetadata_ ||
          !restartParticleCellMetadata_->valid) {
        eprintf("Restart particle cell metadata was not prepared before HDF5 "
                "restart write");
        return;
      }

      const int activeCells = restartParticleCellMetadata_->activeCellCount();
      this->output_adaptor.write(
          "/particles/active_cell_dims", PSK::Dimens(3),
          restartParticleCellMetadata_->activeCellDims.data());

      for (int i = 0; i < ns; ++i) {
        const auto species = std::to_string(i);
        const auto& speciesMetadata = restartParticleCellMetadata_->species[i];
        this->output_adaptor.write(
            "/particles/species_" + species + "/cell_offsets" + suffix,
            PSK::Dimens(activeCells), speciesMetadata.cellOffsets.data());
        this->output_adaptor.write(
            "/particles/species_" + species + "/cell_counts" + suffix,
            PSK::Dimens(activeCells), speciesMetadata.cellCounts.data());
      }
    }

    // Full vectors, densities and tensors share their writer with regular
    // output. The checkpoint stores evolved B and unscaled species density.
    OutputTagConfig cfg;
    cfg.writeB = has("Ball") || has("Bx") || has("By") || has("Bz");
    cfg.writeE = has("Eall") || has("Ex") || has("Ey") || has("Ez");
    cfg.writeJTot = has("Jall") || has("Jx") || has("Jy") || has("Jz");
    if (has("Jsall") || has("Jxs") || has("Jys") || has("Jzs"))
      addAllSpecies(cfg.JSpecies, ns);
    if (has("rhos"))
      addAllSpecies(cfg.rhoSpecies, ns);
    if (has("pressure"))
      addAllPressureSpecies(cfg, ns);
    if (cfg.needsAnyField() || cfg.needsAnyMoments())
      outputFieldsMoments(cfg, cycle, tags);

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
                           const std::vector<string>& legacyTags = {}) {
    const auto suffix = "/cycle_" + std::to_string(cycle);
    const int ns = _col->getNs();
    // Exclude the two guard nodes. Adjacent ranks share a boundary node.
    const PSK::Dimens dims(_grid->getNXN() - 2, _grid->getNYN() - 2,
                           _grid->getNZN() - 2);
    auto selected = [&](const char* all, const char* component) {
      return legacyTags.empty() || hasTag(legacyTags, all) ||
             hasTag(legacyTags, component);
    };
    const bool evolvedB = hasTag(legacyTags, "Ball");

    // --- B field ---
    if (cfg.writeB) {
      if (selected("Ball", "Bx"))
        this->output_adaptor.write("/fields/Bx" + suffix, dims,
                                   evolvedB ? _field->getBx()
                                            : _field->getBxTot());
      if (selected("Ball", "By"))
        this->output_adaptor.write("/fields/By" + suffix, dims,
                                   evolvedB ? _field->getBy()
                                            : _field->getByTot());
      if (selected("Ball", "Bz"))
        this->output_adaptor.write("/fields/Bz" + suffix, dims,
                                   evolvedB ? _field->getBz()
                                            : _field->getBzTot());
    }

    // --- E field ---
    if (cfg.writeE) {
      if (selected("Eall", "Ex"))
        this->output_adaptor.write("/fields/Ex" + suffix, dims,
                                   _field->getEx());
      if (selected("Eall", "Ey"))
        this->output_adaptor.write("/fields/Ey" + suffix, dims,
                                   _field->getEy());
      if (selected("Eall", "Ez"))
        this->output_adaptor.write("/fields/Ez" + suffix, dims,
                                   _field->getEz());
    }

    // --- Per-species rho ---
    for (int si : cfg.rhoSpecies) {
      this->output_adaptor.write(
          "/moments/species_" + std::to_string(si) + "/rho" + suffix, dims, si,
          _field->getRHOns(), legacyTags.empty() ? kOutputDensityScale : 1.0);
    }

    // --- Total rho ---
    if (cfg.writeRhoTot) {
      this->output_adaptor.write("/moments/rho" + suffix, dims,
                                 _field->getRHOn(), kOutputDensityScale);
    }

    // --- Per-species J ---
    for (int si : cfg.JSpecies) {
      string s = std::to_string(si);
      if (selected("Jsall", "Jxs"))
        this->output_adaptor.write("/moments/species_" + s + "/Jx" + suffix,
                                   dims, si, _field->getJxs());
      if (selected("Jsall", "Jys"))
        this->output_adaptor.write("/moments/species_" + s + "/Jy" + suffix,
                                   dims, si, _field->getJys());
      if (selected("Jsall", "Jzs"))
        this->output_adaptor.write("/moments/species_" + s + "/Jz" + suffix,
                                   dims, si, _field->getJzs());
    }

    // --- Total J ---
    if (cfg.writeJTot) {
      // The configured output receives the total from the GPU. Direct tag
      // requests can also be used with host-only species moments.
      if (!legacyTags.empty())
        _field->sumOverSpeciesJ();
      if (selected("Jall", "Jx"))
        this->output_adaptor.write("/moments/Jx" + suffix, dims,
                                   _field->getJx());
      if (selected("Jall", "Jy"))
        this->output_adaptor.write("/moments/Jy" + suffix, dims,
                                   _field->getJy());
      if (selected("Jall", "Jz"))
        this->output_adaptor.write("/moments/Jz" + suffix, dims,
                                   _field->getJz());
    }

    // Pressure and heat flux use the same per-species field layout. The
    // leading index selects a species or a species and heat-flux component.
    std::unique_ptr<double[]> total;
    // Finish the per-species writes before allocating the total. Both paths
    // pack a physical field, and their field-sized buffers need not coexist.
    for (bool totals : {false, true}) {
      auto writeMoment = [&](const char* name, const std::set<int>& species,
                             bool writeTotal, const_arr4_double field,
                             auto index) {
        if (!totals) {
          for (int s : species)
            this->output_adaptor.write("/moments/species_" + std::to_string(s) +
                                           "/" + name + suffix,
                                       dims, index(s), field);
          return;
        }
        if (!writeTotal)
          return;
        if (!total)
          total.reset(new double[dims.nels()]);
        const int nx = dims[0], ny = dims[1], nz = dims[2];
#pragma omp parallel for collapse(2) schedule(static)
        for (int i = 0; i < nx; ++i)
          for (int j = 0; j < ny; ++j) {
            double* dst = total.get() + (size_t(i) * ny + j) * nz;
            std::fill_n(dst, nz, 0.0);
            for (int s = 0; s < ns; ++s) {
              const double* src = &field.get(index(s), i + 1, j + 1, 1);
              for (int k = 0; k < nz; ++k)
                dst[k] += src[k];
            }
          }
        this->output_adaptor.write("/moments/" + std::string(name) + "_tot" +
                                       suffix,
                                   dims, total.get());
      };
      const auto speciesIndex = [](int s) { return s; };
      writeMoment("pXX", cfg.PXXSpecies, cfg.writePXXTot, _field->getpXXsn(),
                  speciesIndex);
      writeMoment("pXY", cfg.PXYSpecies, cfg.writePXYTot, _field->getpXYsn(),
                  speciesIndex);
      writeMoment("pXZ", cfg.PXZSpecies, cfg.writePXZTot, _field->getpXZsn(),
                  speciesIndex);
      writeMoment("pYY", cfg.PYYSpecies, cfg.writePYYTot, _field->getpYYsn(),
                  speciesIndex);
      writeMoment("pYZ", cfg.PYZSpecies, cfg.writePYZTot, _field->getpYZsn(),
                  speciesIndex);
      writeMoment("pZZ", cfg.PZZSpecies, cfg.writePZZTot, _field->getpZZsn(),
                  speciesIndex);
      for (int c = 0; c < HeatFlux::ComponentCount; ++c)
        if (!cfg.heatFluxSpecies[c].empty() || cfg.writeHeatFluxTot[c])
          writeMoment(HeatFlux::ComponentNames[c], cfg.heatFluxSpecies[c],
                      cfg.writeHeatFluxTot[c], _field->getHeatFlux(),
                      [c](int s) { return HeatFlux::componentIndex(s, c); });
    }
  }

  /** Write the requested arrays for each selected species, including ID
   *  when the species tracks particle IDs. The dataset paths are
   *  /particles/species_<s>/<x|y|z|u|v|w|q|ID>/cycle_<cycle>. */
  void writeParticles(const ParticleOutputArrays& arrays, int cycle,
                      const std::vector<int>& species,
                      const std::vector<ParticleView>& views) {
    for (const int s : species)
      writeArrays("/particles/species_" + std::to_string(s) + "/", cycle,
                  views[s], arrays);
  }

  /** The same arrays of every particle of every test-particle species:
   *  /testparticles/species_<s>/<x|y|z|u|v|w|q|ID>/cycle_<cycle>. */
  void writeTestParticles(const ParticleOutputArrays& arrays, int cycle) {
    const int ns = _col->getNs();
    for (int i = 0; i < _col->getNsTestPart(); ++i) {
      const ParticleSoAHost& p = *_part[i + ns];
      writeArrays("/testparticles/species_" +
                      std::to_string(p.get_species_num()) + "/",
                  cycle, viewOf(p), arrays);
    }
  }

  /** Every array of every particle of every species and test-particle
   *  species: a checkpoint. */
  void writeAllParticles(int cycle) {
    writeParticles(ParticleOutputArrays::all(), cycle, _col->getAllSpecies(),
                   viewsOf(_part.data(), _col->getNs()));
    writeTestParticles(ParticleOutputArrays::all(), cycle);
  }

private:
  static bool hasTag(const std::vector<string>& tags, const char* name) {
    return std::find(tags.begin(), tags.end(), name) != tags.end();
  }

  /** The arrays of p that arrays names: <group><name>/cycle_<cycle>. */
  void writeArrays(const string& group, int cycle, const ParticleView& p,
                   const ParticleOutputArrays& arrays) {
    const string suffix = "/cycle_" + std::to_string(cycle);
    const PSK::Dimens n((int)p.nop);
    auto write = [&](const char* name, const auto* data) {
      this->output_adaptor.write(group + name + suffix, n,
                                 nonNull(data, p.nop));
    };
    if (arrays.position) {
      write("x", p.x);
      write("y", p.y);
      write("z", p.z);
    }
    if (arrays.velocity) {
      write("u", p.u);
      write("v", p.v);
      write("w", p.w);
    }
    if (arrays.charge)
      write("q", p.q);
    if (arrays.id && p.hasID)
      write("ID", p.id);
  }
};

#endif // PSK_OUTPUT_H
