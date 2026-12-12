#include "RestartRemapPlan.h"

#include "RankSplit.h"
#include "debug.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {

RestartInterval makeInterval(int begin, int end) {
  RestartInterval interval;
  interval.begin = begin;
  interval.end = end;
  return interval;
}

RestartInterval intersectInterval(RestartInterval a, RestartInterval b) {
  return makeInterval(std::max(a.begin, b.begin), std::min(a.end, b.end));
}

RestartBox3D intersectBox(RestartBox3D a, RestartBox3D b) {
  RestartBox3D box;
  box.x = intersectInterval(a.x, b.x);
  box.y = intersectInterval(a.y, b.y);
  box.z = intersectInterval(a.z, b.z);
  return box;
}

RestartInterval localInterval(RestartInterval global, RestartInterval owner) {
  return makeInterval(global.begin - owner.begin, global.end - owner.begin);
}

RestartBox3D localBox(RestartBox3D global, RestartBox3D owner) {
  RestartBox3D box;
  box.x = localInterval(global.x, owner.x);
  box.y = localInterval(global.y, owner.y);
  box.z = localInterval(global.z, owner.z);
  return box;
}

bool isPowerOfTwo(int value) { return value > 0 && (value & (value - 1)) == 0; }

bool isPowerOfTwoMultiple(int destination, int source) {
  if (source <= 0 || destination <= 0)
    return false;
  if (destination % source != 0)
    return false;
  return isPowerOfTwo(destination / source);
}

RestartInterval rankCellInterval(int globalCells, int ranks, int coord) {
  const RankSplit split{globalCells, ranks};
  const int begin = split.firstCell(coord);
  const int count = split.cellsOf(coord);
  return makeInterval(begin, begin + count);
}

std::array<int, 3> coordFromRank(const RestartMeshMetadata& mesh, int rank) {
  std::array<int, 3> coord = {{0, 0, 0}};
  coord[0] = rank / (mesh.ylen * mesh.zlen);
  const int rem = rank - coord[0] * mesh.ylen * mesh.zlen;
  coord[1] = rem / mesh.zlen;
  coord[2] = rem - coord[1] * mesh.zlen;
  return coord;
}

} // namespace

void RestartRemapPlan::validateMeshes(const RestartMeshMetadata& source,
                                      const RestartMeshMetadata& destination) {
  if (!source.valid() || !destination.valid())
    eprintf("ERROR: invalid restart mesh or rank decomposition");

  if (source.nxc != destination.nxc || source.nyc != destination.nyc ||
      source.nzc != destination.nzc) {
    eprintf("ERROR: restart remap requires identical global cell counts");
  }

  // Older manifests omit physical lengths and spacings. Check each
  // recorded value against the new deck before restoring any particles.
  auto matches = [](double stored, double current) {
    return stored == 0.0 ||
           (stored > 0.0 &&
            std::abs(stored - current) <=
                8 * std::numeric_limits<double>::epsilon() * stored);
  };
  if (!matches(source.lx, destination.lx) ||
      !matches(source.ly, destination.ly) ||
      !matches(source.lz, destination.lz) ||
      !matches(source.dx, destination.dx) ||
      !matches(source.dy, destination.dy) ||
      !matches(source.dz, destination.dz))
    eprintf("Restart requires the original domain lengths and cell spacing");

  if (source.ns < destination.ns)
    eprintf("Restart manifest has fewer species than this run");

  if (!isPowerOfTwoMultiple(destination.xlen, source.xlen) ||
      !isPowerOfTwoMultiple(destination.ylen, source.ylen) ||
      !isPowerOfTwoMultiple(destination.zlen, source.zlen)) {
    eprintf("ERROR: restart remap requires destination topology "
            "XLEN/YLEN/ZLEN to be source topology times 2^p in each direction");
  }
}

RestartRankBox restartRankBoxFor(const RestartMeshMetadata& mesh, int rank) {
  if (rank < 0 || rank >= mesh.nranks) {
    eprintf("ERROR: restart rank %d is outside source topology", rank);
  }

  RestartRankBox box;
  box.rank = rank;
  box.coord = coordFromRank(mesh, rank);

  box.activeCells.x = rankCellInterval(mesh.nxc, mesh.xlen, box.coord[0]);
  box.activeCells.y = rankCellInterval(mesh.nyc, mesh.ylen, box.coord[1]);
  box.activeCells.z = rankCellInterval(mesh.nzc, mesh.zlen, box.coord[2]);

  box.activeNodes.x =
      makeInterval(box.activeCells.x.begin, box.activeCells.x.end + 1);
  box.activeNodes.y =
      makeInterval(box.activeCells.y.begin, box.activeCells.y.end + 1);
  box.activeNodes.z =
      makeInterval(box.activeCells.z.begin, box.activeCells.z.end + 1);

  box.ownedActiveNodes = box.activeNodes;
  if (box.coord[0] != mesh.xlen - 1)
    box.ownedActiveNodes.x.end -= 1;
  if (box.coord[1] != mesh.ylen - 1)
    box.ownedActiveNodes.y.end -= 1;
  if (box.coord[2] != mesh.zlen - 1)
    box.ownedActiveNodes.z.end -= 1;

  return box;
}

RestartRemapPlan::RestartRemapPlan(const RestartMeshMetadata& source,
                                   const RestartMeshMetadata& destination,
                                   int destinationRank)
    : source_(source), destination_(destination),
      destinationRank_(destinationRank) {
  validateMeshes(source_, destination_);

  destinationBox_ = restartRankBoxFor(destination_, destinationRank_);

  nodeCopies_.reserve(8);
  cellCopies_.reserve(8);

  // Only visit source ranks that own a requested node. This range also
  // covers every requested cell. A shared node belongs to the upper rank.
  auto owners = [](RankSplit split, RestartInterval nodes) {
    return RestartInterval{split.coordOf(nodes.begin),
                           split.coordOf(std::min(nodes.end, split.cells) - 1) +
                               1};
  };
  const auto& nodes = destinationBox_.activeNodes;
  const auto x = owners({source.nxc, source.xlen}, nodes.x);
  const auto y = owners({source.nyc, source.ylen}, nodes.y);
  const auto z = owners({source.nzc, source.zlen}, nodes.z);
  for (int i = x.begin; i < x.end; ++i)
    for (int j = y.begin; j < y.end; ++j)
      for (int k = z.begin; k < z.end; ++k) {
        const int rank = (i * source.ylen + j) * source.zlen + k;
        const auto box = restartRankBoxFor(source, rank);
        auto add = [&](auto& copies, const RestartBox3D& owned,
                       const RestartBox3D& active, const RestartBox3D& dst) {
          const auto overlap = intersectBox(owned, dst);
          if (!overlap.empty())
            copies.push_back({rank, overlap, localBox(overlap, active),
                              localBox(overlap, dst)});
        };
        add(nodeCopies_, box.ownedActiveNodes, box.activeNodes, nodes);
        add(cellCopies_, box.activeCells, box.activeCells,
            destinationBox_.activeCells);
      }

  if (nodeCopies_.empty()) {
    eprintf("ERROR: restart remap generated no active-node reads");
  }
  if (cellCopies_.empty()) {
    eprintf("ERROR: restart remap generated no active-cell reads");
  }
}
