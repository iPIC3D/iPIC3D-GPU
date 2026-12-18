#ifndef RESTART_OUTPUT_FILES_H
#define RESTART_OUTPUT_FILES_H

/**
 * @file restartOutputFiles.h
 * @brief The serial-HDF5 output files of a run (proc<rank>.hdf and
 * settings.hdf, OutputWrapperFPP) on a restart in its folder: the datasets
 * after the last cycle kept are removed (lastCycleKept, outputPrepare.h), so
 * that each file holds one history; files of another decomposition (a
 * remapped restart) are recognised, to be kept aside (keepAside).
 */

#include "outputPrepare.h" // RankFiles, lastCycleKept

#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

/** The place of a rank in its decomposition, as the proc_topology output
 *  writes it into the rank's file: its Cartesian coordinates and its
 *  neighbours (X left, X right, Y left, Y right, Z left, Z right). */
struct RankTopology {
  std::array<int, 3> coordinates;
  std::array<int, 6> neighbours;

  static constexpr const char* coordinatesName = "cartesian_coord";
  static constexpr const char* rankName = "cartesian_rank";
  static constexpr std::array<const char*, 6> neighbourNames{
      "Xleft_neighbor",  "Xright_neighbor", "Yleft_neighbor",
      "Yright_neighbor", "Zleft_neighbor",  "Zright_neighbor"};

  template <class Topology> static RankTopology from(const Topology& vct) {
    return {
        {vct.getCoordinates(0), vct.getCoordinates(1), vct.getCoordinates(2)},
        {vct.getXleft_neighbor(), vct.getXright_neighbor(),
         vct.getYleft_neighbor(), vct.getYright_neighbor(),
         vct.getZleft_neighbor(), vct.getZright_neighbor()}};
  }

  static std::string hdf5Path(const char* name) {
    return std::string("/topology/") + name;
  }

  template <class Visit> void forEachNeighbour(Visit visit) const {
    for (std::size_t i = 0; i < neighbours.size(); ++i)
      visit(neighbourNames[i], neighbours[i]);
  }
};

/** The output files of the ranks, proc<rank>.hdf. */
inline constexpr RankFiles kRankOutputFiles{"proc", ".hdf"};

/** Whether the output file at path was written by the rank at topology (its
 *  /topology datasets; no neighbour, MPI_PROC_NULL, counts as any negative
 *  value, which differs between MPI libraries): false without them, nothing
 *  if the file cannot be opened. */
std::optional<bool> writtenAt(const std::string& path,
                              const RankTopology& topology);

/** Whether settings.hdf at path was written on the decomposition xlen ylen
 *  zlen (its /topology datasets): false without the datasets, nothing if
 *  the file is missing or cannot be opened. */
std::optional<bool> sameDecomposition(const std::string& path, int xlen,
                                      int ylen, int zlen);

/** Remove from the HDF5 file at path the datasets cycle_<N> (a group
 *  cycle_<N> with what it holds) after the last cycle that a restart from
 *  firstCycle keeps (lastCycleKept): from firstCycle on in the top-level
 *  groups of writtenAgain, whose outputs the restart writes at firstCycle;
 *  after firstCycle in the other groups. HDF5 may keep the space they took
 *  (h5repack frees it).
 *  @return how many, -1 if the file cannot be opened or a removal fails. */
int removeCyclesAfter(const std::string& path, int firstCycle,
                      const std::vector<std::string>& writtenAgain);

#endif // RESTART_OUTPUT_FILES_H
