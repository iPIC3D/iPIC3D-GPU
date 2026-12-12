#include "RestartMeshMetadata.h"

#include "Collective.h"
#include "RankSplit.h"
#include <climits>

bool RestartMeshMetadata::valid() const {
  // Avoid overflow even for corrupt dimensions. The last active node
  // has global index nxc (likewise y and z), plus one for the end offset.
  return RankSplit{nxc, xlen}.valid() && RankSplit{nyc, ylen}.valid() &&
         RankSplit{nzc, zlen}.valid() && nxc < INT_MAX && nyc < INT_MAX &&
         nzc < INT_MAX && ns > 0 && xlen <= INT_MAX / ylen / zlen &&
         nranks == xlen * ylen * zlen && fieldsStoreActiveNodesOnly &&
         particlesStoreActiveCellsOnly && particlesSortedByActiveCell;
}

RestartMeshMetadata RestartMeshMetadata::from(const Collective& col) {
  RestartMeshMetadata metadata;
  metadata.nxc = col.getNxc();
  metadata.nyc = col.getNyc();
  metadata.nzc = col.getNzc();
  metadata.ns = col.getNs();

  metadata.lx = col.getLx();
  metadata.ly = col.getLy();
  metadata.lz = col.getLz();
  metadata.dx = col.getDx();
  metadata.dy = col.getDy();
  metadata.dz = col.getDz();

  metadata.xlen = col.getXLEN();
  metadata.ylen = col.getYLEN();
  metadata.zlen = col.getZLEN();
  metadata.nranks = metadata.xlen * metadata.ylen * metadata.zlen;

  metadata.periodicX = col.getPERIODICX();
  metadata.periodicY = col.getPERIODICY();
  metadata.periodicZ = col.getPERIODICZ();
  metadata.periodicParticleX = col.getPERIODICX_P();
  metadata.periodicParticleY = col.getPERIODICY_P();
  metadata.periodicParticleZ = col.getPERIODICZ_P();

  return metadata;
}
