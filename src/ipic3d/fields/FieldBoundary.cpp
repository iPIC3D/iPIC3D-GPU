// =========================================================================
//  FieldBoundary.cpp - the field boundary conditions: the spec of this rank
//  (FieldBoundary.h) and the GPU plan derived from it (GPUFieldBoundary.cuh).
//
//  Everything the solver does at a boundary is decided here, once: the ghost
//  rule of every array on every face, the special rows of the Maxwell system
//  on the face nodes, and the ordered layer operations of the open faces and
//  the case walls.  A ghost set is a sequence of passes whose rules compose
//  at edges in pass order (GhostRuleDev::rank).
// =========================================================================

#include "FieldBoundary.h"

#include "Collective.h"
#include "GPUFieldBoundary.cuh"
#include "RankSplit.h"
#include "VCtopology3D.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <mpi.h>

// =========================================================================
//  The spec
// =========================================================================

namespace {

FieldBoundarySpec checkedLayerLayout(const Collective& col,
                                     const VirtualTopology3D& topology,
                                     const int coords[3], const int cells[3],
                                     int rank) {
  FieldBoundarySpec s;
  for (int a = 0; a < 3; ++a) {
    s.cells[a] = cells[a];
    s.nodes[a] = cells[a] + 1;
    s.periodic[a] = topology.getPeriods(a);
    if (!s.periodic[a]) {
      if (coords[a] == 0)
        s.face[2 * a].kind = col.getFieldKind(2 * a);
      if (coords[a] == topology.getDims()[a] - 1)
        s.face[2 * a + 1].kind = col.getFieldKind(2 * a + 1);
    }
  }
  s.sal = col.getYes_sal() != 0;
  s.salLayers = col.getN_layers_sal();
  s.salTangentialB = col.getSal_tangential_B() != 0;
  s.inflowRows = col.getApplyInflowBcsEImage() != 0;
  s.outflowSolved = col.getOutflowLayerSolved();

  // The open-face layer operations index their layer count directly
  // (n_layers_sal, or outflowLayers on an outflow face): it has to fit the
  // local extent, with one untouched reference layer beyond a copy
  auto validate = [&](int f, int layers, int minLayers, int maxLayers,
                      const char* field) {
    if (layers >= minLayers && layers <= maxLayers)
      return;
    std::cerr << "ERROR: invalid layer count " << layers << " for " << field
              << " at " << kFaceNames[f] << " on rank " << rank
              << " (n_layers_sal=" << s.salLayers << ", valid local range ["
              << minLayers << "," << maxLayers << "])" << std::endl;
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  };
  for (int f = 0; f < kFaces; ++f) {
    const int a = faceAxis(f), opposite = f ^ 1;
    // The E layers run after the halo exchange (finishE).  With a neighbour
    // rank across the axis they end before the nodes both ranks hold, the
    // shared node and the neighbour's ghost beyond it, so that both ranks
    // keep the same E there: at least layers + 1 cells per rank
    const bool besideRank = s.face[opposite].kind == FaceKind::Neighbour;
    const int eLayersMax = s.nodes[a] - (besideRank ? 4 : 1);
    if (s.inflow(f))
      validate(f, s.salLayers, int(s.sal), eLayersMax,
               besideRank ? "electric inflow beside a neighbour rank"
                          : "electric inflow");
    if (s.outflow(f)) {
      // The reference node must be interior and outside both moment copies.
      const int other = s.outflow(opposite) ? s.outflowLayers() : 0;
      validate(f, s.outflowLayers(), 0, s.nodes[a] - 3 - other,
               "outflow moments");
      if (besideRank)
        validate(f, s.outflowCopyLayers(), 0, eLayersMax,
                 "outflow E copy beside a neighbour rank");
    }
    if (s.openBLayers(f)) {
      if (s.openBCopy(f)) {
        const int other =
            s.openBCopy(opposite) ? s.magneticCopyLayers(opposite) : 0;
        validate(f, s.magneticCopyLayers(f), 0, s.cells[a] - 3 - other,
                 "magnetic copy");
      } else {
        validate(f, s.salLayers, int(s.sal), s.cells[a] - 1, "magnetic layers");
      }
    }
  }
  return s;
}

} // namespace

FieldBoundarySpec FieldBoundarySpec::build(const Collective& col,
                                           const VirtualTopology3D& vct,
                                           const int cells[3],
                                           const double E0[3], double yStart,
                                           double dy) {
  const int self = vct.getCartesian_rank();
  auto s = checkedLayerLayout(col, vct, vct.getCoordinates(), cells, self);
  const auto flat = col.flatFieldAxes();
  for (int a = 0; a < 3; ++a) {
    s.flat[a] = flat[a];
    s.conductorAxis[a] = !s.periodic[a] &&
                         col.getBcEMface(2 * a) == BCfields::CONDUCTOR &&
                         col.getBcEMface(2 * a + 1) == BCfields::CONDUCTOR;
  }
  for (int f = 0; f < kFaces; f++) {
    s.face[f].particlePhysical = vct.neighbourP(f) == MPI_PROC_NULL;
    const int nb = vct.neighbour(f);
    s.outflowRows[f] = nb == MPI_PROC_NULL ? GHOST_ROW_KEEP
                       : nb == self        ? GHOST_ROW_PERIODIC
                                           : GHOST_ROW_ADJACENT;
  }

  for (int c = 0; c < 3; c++)
    s.E0[c] = E0[c];
  s.B0[0] = col.getB0x();
  s.B0[1] = col.getB0y();
  s.B0[2] = col.getB0z();

  using iPic3D::CaseType;
  const CaseType simCase = col.getCaseType();
  // the case's B forced on the wall layers only with ForceWallB
  const bool gem = simCase == CaseType::GEM || simCase == CaseType::GEMnoPert ||
                   simCase == CaseType::GEMDoubleHarris;
  s.caseWall = !col.getForceWallB()             ? CaseWall::None
               : gem                            ? CaseWall::Gem
               : simCase == CaseType::ForceFree ? CaseWall::ForceFree
                                                : CaseWall::None;
  s.yStart = yStart;
  s.dy = dy;
  s.halfLy = col.getLy() / 2.0;
  s.delta = col.getDelta();
  return s;
}

void FieldBoundarySpec::checkLayout(const Collective& col,
                                    const VirtualTopology3D& topology) {
  const int globalCells[] = {col.getNxc(), col.getNyc(), col.getNzc()};
  const int ranks = topology.getNprocs();
  // Each width depends only on the two faces and the local cell count along
  // its axis. The first and last Cartesian ranks cover all six faces,
  // including the smaller remainder on the last rank of an uneven split.
  for (int rank : {0, ranks - 1}) {
    int coords[3], cells[3];
    for (int a = 0; a < 3; ++a) {
      const RankSplit split{globalCells[a], topology.getDims()[a]};
      coords[a] = rank == 0 ? 0 : split.ranks - 1;
      cells[a] = split.cellsOf(coords[a]) + 2;
    }
    const FieldBoundarySpec s =
        checkedLayerLayout(col, topology, coords, cells, rank);
    // The open-face B layers are skipped on a rank too thin for them, a
    // gate meant for the flat direction of a 2D run (one cell): flag a
    // thinner split of any other direction, the low faces on the first
    // rank, the high ones on the last
    for (int f = 0; f < kFaces; ++f) {
      const int a = faceAxis(f);
      if ((rank == ranks - 1) == faceHigh(f) && s.face[f].open() &&
          !s.openBLayers(f) && globalCells[a] > 1)
        std::cout << "WARNING: open face " << kFaceNames[f] << " has "
                  << s.cells[a] - 2 << " cells per rank along " << "xyz"[a]
                  << ": the open-face B treatment needs at least "
                  << kOpenBLayersMinCells << " and is skipped; use fewer "
                  << "ranks along " << "xyz"[a] << " (at least "
                  << kOpenBLayersMinCells << " cells per rank on that face)"
                  << std::endl;
    }
    if (ranks == 1)
      break;
  }
}

// =========================================================================
//  The physics table: ghost rules
// =========================================================================

namespace {

constexpr GhostRuleDev kKeep{};
GhostRuleDev ruleOf(int kind) {
  GhostRuleDev r;
  r.kind = kind;
  r.copy = kind == GHOST_EVEN_NODE ? 2 : 1;
  if (kind == GHOST_ODD_CELL)
    r.value = -0.0; // -0 - x preserves the sign of -x, even for zero
  return r;
}
GhostRuleDev constRule(cudaSolverType value) {
  GhostRuleDev r;
  r.kind = GHOST_CONST;
  r.value = value;
  return r;
}
GhostRuleDev copyRule(int layer) {
  GhostRuleDev r;
  r.kind = GHOST_COPY;
  r.copy = layer;
  return r;
}
/** The ghost of the conductor image, odd or even (imageOdd): a node array
 *  about the face node (its odd components are 0 there), a cell array about
 *  the face. */
GhostRuleDev imageNode(bool odd) {
  return ruleOf(odd ? GHOST_ODD_NODE : GHOST_EVEN_NODE);
}
GhostRuleDev imageCell(bool odd) {
  return ruleOf(odd ? GHOST_ODD_CELL : GHOST_EVEN_CELL);
}

/** The expressions of the regions of a slot, appended to reads and
 *  differences: the rules of the faces holding a point composed in (rank,
 *  axis) order, the last one outermost, each rule a read or the difference
 *  of its formula (GhostRule), operands in that order.  deviceSlot: the slot
 *  on the device, whose rule values the constant reads point to. */
void buildGhostExpressions(GhostSlot& slot, const GhostSlot* deviceSlot,
                           const int n[3], PinnedVector<GhostRead>& reads,
                           PinnedVector<GhostDifference>& differences) {
  using Coord = std::array<int, 3>;
  const Coord fieldStride = {n[1] * n[2], n[2], 1};
  for (int region = 1; region < int(std::size(slot.region)); ++region) {
    auto& expr = slot.region[region];
    int faces[3], count = 0, activeRegion = 0;
    for (int a = 0, digit = 1; a < 3; ++a, digit *= 3) {
      const int side = region / digit % 3, f = 2 * a + side - 1;
      if (side && slot.face[f].kind != GHOST_KEEP) {
        faces[count++] = f;
        activeRegion += side * digit;
      }
    }
    if (activeRegion != region) {
      expr = slot.region[activeRegion];
      continue;
    }
    std::stable_sort(faces, faces + count, [&](int f, int g) {
      return slot.face[f].rank < slot.face[g].rank;
    });
    expr.firstRead = reads.size();
    expr.firstDifference = differences.size();
    const auto read = [&](const cudaSolverType* source, Coord stride, Coord p) {
      const int offset = p[0] * stride[0] + p[1] * stride[1] + p[2] * stride[2];
      reads.push_back({source, {stride[0], stride[1], stride[2]}, offset});
      return expr.reads++;
    };
    const auto subtract = [&](unsigned char scale, unsigned char lhs,
                              unsigned char rhs) {
      differences.push_back({lhs, rhs, scale});
      return kGhostLeaves + expr.differences++;
    };
    const auto build = [&](const auto& self, int depth, Coord p) -> int {
      if (depth == 0)
        return read(nullptr, fieldStride, p);
      const int f = faces[depth - 1], a = faceAxis(f);
      const auto& r = slot.face[f];
      const auto inward = [&](int m) {
        Coord next = p;
        next[a] += faceHigh(f) ? -m : m;
        return self(self, depth - 1, next);
      };
      switch (r.kind) {
      case GHOST_ZERO:
      case GHOST_CONST:
        return read(&deviceSlot->face[f].value, {}, p);
      case GHOST_ODD_CELL:
        return subtract(1, read(&deviceSlot->face[f].value, {}, p), inward(1));
      case GHOST_ODD_NODE:
        return subtract(2, inward(1), inward(2));
      case GHOST_WALL: {
        const int slow = slowAxis(a), fast = fastAxis(a);
        Coord stride{};
        stride[slow] = n[fast];
        stride[fast] = 1;
        return subtract(1, read(r.wall, stride, p), inward(1));
      }
      default: // even cell/node or copy: one inward value
        return inward(r.copy);
      }
    };
    build(build, count, {});
  }
}

/** The GEM and ForceFree wall profiles on side s (0 low, 1 high): {B0x
 *  tanh(a0), B0z / cosh(a0), B0z / cosh(a1), B0z / cosh(a2)}, a_m the
 *  profile argument at the centre of the m-th cell from the ghost cell. */
void caseWallProfile(const FieldBoundarySpec& S, int side,
                     cudaSolverType out[4]) {
  const int nyc = S.cells[1];
  double a[3];
  for (int m = 0; m < 3; m++) {
    const int j = side == 0 ? m : nyc - 1 - m;
    a[m] = (S.yStart + (j - 0.5) * S.dy - S.halfLy) / S.delta;
  }
  out[0] = S.B0[0] * std::tanh(a[0]);
  for (int m = 0; m < 3; m++)
    out[1 + m] = S.B0[2] / std::cosh(a[m]);
}

/** The n arrays p as the batch of one launch (at most kGhostBatchMax). */
GhostBatch batchOf(cudaSolverType* const* p, int n) {
  if (n > kGhostBatchMax) {
    std::cerr << "ERROR: FieldBoundary: a launch takes at most "
              << kGhostBatchMax << " arrays, got " << n << "\n";
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  GhostBatch b;
  b.n = n;
  for (int i = 0; i < n; i++)
    b.p[i] = p[i];
  return b;
}

/** E on a physical face (component c, face axis n): a perfect conductor is
 *  the image of E in the wall, E_n even and E_t odd about the face node (E_t
 *  = 0 there); elsewhere E_n 0 and E_t a copy of the face node. */
GhostRuleDev eNodeRule(const FaceSpec& face, int c, int n) {
  if (face.conductor())
    return imageNode(imageOdd(Image::Polar, c, n));
  return ruleOf(c == n ? GHOST_ZERO : GHOST_EVEN_CELL);
}

/** Node B: on a conductor the image of B in the wall, B_t even and B_n odd
 *  about the face value (frozen there); elsewhere B_n a copy of the face
 *  node and B_t 0. */
GhostRuleDev bNodeRule(const FaceSpec& face, int c, int n) {
  if (face.conductor())
    return imageNode(imageOdd(Image::Axial, c, n));
  return ruleOf(c == n ? GHOST_EVEN_CELL : GHOST_ZERO);
}

/** Cell B, the base codes (copyMagneticGhost): on a conductor B_n 0
 *  (replaced by the wall rule) and B_t a copy of the first cell; elsewhere
 *  B_n a copy, B_t 0. */
GhostRuleDev bCellCode(const FaceSpec& face, int c, int n) {
  return ruleOf(copyMagneticGhost(face.conductor(), c, n) ? GHOST_EVEN_CELL
                                                          : GHOST_ZERO);
}

} // namespace

// =========================================================================
//  The plan
// =========================================================================

FieldBoundary::~FieldBoundary() { releaseDevice(); }

void FieldBoundary::releaseDevice() {
  d_rules_.free();
  d_reads_.free();
  d_differences_.free();
  PinnedVector<GhostSlot>().swap(rules_);
  for (SetPlan& P : sets_) {
    P.rule = nullptr;
    P.d_rule = nullptr;
  }
  for (GPUFieldArray3& w : wall_)
    w.free();
  planned_ = false;
}

void FieldBoundary::requirePlan(const char* what) const {
  if (planned_)
    return;
  std::cerr << "ERROR: FieldBoundary: " << what
            << " used before buildPlan (or after releaseDevice)\n";
  MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
}

void FieldBoundary::buildPlan() {
  if (planned_)
    return;
  const FieldBoundarySpec& S = spec_;
  const int* cells = S.cells;
  const int* nodes = S.nodes;

  // ---- conductor wall values (2 W per cell of the face's ghost plane) ----
  for (int f = 0; f < kFaces; f++)
    if (S.face[f].conductor()) {
      const int a = faceAxis(f);
      wall_[f] = GPUFieldArray3(1, cells[slowAxis(a)], cells[fastAxis(a)]);
    }

  // ---- case-wall profiles ----
  if (S.caseWall != CaseWall::None)
    for (int side = 0; side < 2; side++)
      caseWallProfile(S, side, caseProfile_[side]);

  // ---- ghost sets ----
  // The rules of all sets in one host table, a part of it per set.
  // Keep the host pointers stable as each set claims exactly its slots.
  rules_.reserve(std::size(sets_) * kGhostBatchMax);
  // A set is a sequence of passes: a pass gives the rule of (slot, face),
  // GHOST_KEEP for none, and the last rule of a face wins; its rank, the
  // index of its pass, orders the composition at edges
  // (GhostRuleDev::rank).  The passes are a fold over the lambdas, each of
  // its own type: resolved and inlined at compile time.
  auto define = [&](GhostSet id, bool onCells, bool particle, int slots,
                    const auto&... passes) {
    SetPlan& P = sets_[static_cast<int>(id)];
    P.cells = onCells;
    P.particle = particle;
    P.slots = slots;
    const auto first = rules_.size();
    rules_.resize(first + slots);
    P.rule = rules_.data() + first;
    bool active[kFaces] = {};
    for (int slot = 0; slot < slots; slot++)
      for (int f = 0; f < kFaces; f++) {
        GhostRuleDev r = kKeep;
        int rank = 0;
        const auto take = [&](const GhostRuleDev& p) {
          if (p.kind != GHOST_KEEP) {
            r = p;
            r.rank = rank;
          }
          rank++;
        };
        (take(passes(slot, f)), ...);
        P.rule[slot].face[f] = r;
        active[f] = active[f] || r.kind != GHOST_KEEP;
      }
    P.shell = ghostShell(onCells ? cells : nodes, active);
    // Rules that are all 0 or a signed copy of one point compose in any
    // order (k_fillSingleSource), but for the sign of a 0 under an odd rule:
    // a set with both takes the expressions, which keep it
    bool zero = false, odd = false;
    P.singleSource = true;
    for (int f = 0; f < kFaces; ++f)
      for (int slot = 0; active[f] && slot < slots; ++slot) {
        const int kind = P.rule[slot].face[f].kind;
        zero |= kind == GHOST_ZERO;
        odd |= kind == GHOST_ODD_CELL;
        P.singleSource &= kind == GHOST_ZERO || kind == GHOST_EVEN_CELL ||
                          kind == GHOST_ODD_CELL || kind == GHOST_EVEN_NODE ||
                          kind == GHOST_COPY;
      }
    P.singleSource &= !(zero && odd);
  };
  // the faces a rule may act on: physical in the set's topology
  auto physical = [&](int f) { return S.face[f].physical(); };
  auto physicalP = [&](int f) { return S.face[f].particlePhysical; };
  auto conductor = [&](int f) { return S.face[f].conductor(); };

  // E at start-up, E(n+theta) and the smoothed E after the solve, E^n after
  // the div(E) correction
  define(GhostSet::ENode, false, false, 3, [&](int c, int f) {
    return physical(f) ? eNodeRule(S.face[f], c, faceAxis(f)) : kKeep;
  });
  // the smoothing passes of E: every component even about the face node
  define(GhostSet::ENodeSmooth, false, false, 1, [&](int, int f) {
    return physical(f) ? ruleOf(GHOST_EVEN_NODE) : kKeep;
  });
  define(GhostSet::BNode, false, false, 3, [&](int c, int f) {
    return physical(f) ? bNodeRule(S.face[f], c, faceAxis(f)) : kKeep;
  });
  define(GhostSet::BNodeConductor, false, false, 3, [&](int c, int f) {
    return conductor(f) ? bNodeRule(S.face[f], c, faceAxis(f)) : kKeep;
  });

  // Cell B.  The passes: the base codes, the ghost layer of the open
  // faces, the case walls, the conductor wall (B_n odd about W).
  const auto codes = [&](int c, int f) {
    return physical(f) ? bCellCode(S.face[f], c, faceAxis(f)) : kKeep;
  };
  // the ghost layer of the open-face B layers (LayerSet::B): the absorbing
  // blend's weight is 0 there (B0; B_n kept with salTangentialB), an inflow
  // face without it holds B0, the others copy the reference layer
  const auto openGhosts = [&](int c, int f) {
    if (!S.openBLayers(f))
      return kKeep;
    if (S.openBCopy(f))
      return copyRule(S.magneticCopyLayers(f) + 1);
    if (S.sal && S.salTangentialB && c == faceAxis(f))
      return kKeep;
    return constRule(S.B0[c]);
  };
  // the case walls on the y faces: the wall profile in the ghost cells (on
  // a conductor wall the wall rule of B_y comes after it: BCell's last
  // pass, or BCellWall with a case wall)
  const auto caseGhosts = [&](CaseWall which) {
    return [&, which](int c, int f) {
      if (S.caseWall != which || faceAxis(f) != 1 || !physical(f))
        return kKeep;
      const cudaSolverType* p = caseProfile_[faceHigh(f) ? 1 : 0];
      if (c == 1)
        return constRule(S.B0[1]);
      if (c == 0)
        return constRule(p[0]);
      return constRule(which == CaseWall::Gem ? S.B0[2] : p[1]);
    };
  };
  const auto wallGhosts = [&](int c, int f) {
    if (!conductor(f) || c != faceAxis(f))
      return kKeep;
    GhostRuleDev r = ruleOf(GHOST_WALL);
    r.wall = wall_[f].devPtr();
    return r;
  };
  // With a case wall its interior layers (LayerSet::CaseCells) come between
  // the case ghosts and the conductor wall, which then is BCellWall.
  const bool caseWall = S.caseWall != CaseWall::None;
  const auto wallUnlessCase = [&](int c, int f) {
    return caseWall ? kKeep : wallGhosts(c, f);
  };
  const auto wallIfCase = [&](int c, int f) {
    return caseWall ? wallGhosts(c, f) : kKeep;
  };
  define(GhostSet::BCell, true, false, 3, codes, openGhosts,
         caseGhosts(CaseWall::Gem), caseGhosts(CaseWall::ForceFree),
         wallUnlessCase);
  define(GhostSet::BCellWall, true, false, 3, wallIfCase);
  define(GhostSet::BCellStart, true, false, 3, codes, wallGhosts);
  // before the source curl: the ForceFree ghosts, the open faces, the GEM
  // ghosts (no codes; the wall is BCellWall)
  define(GhostSet::BCellSource, true, false, 3, caseGhosts(CaseWall::ForceFree),
         openGhosts, caseGhosts(CaseWall::Gem));

  // The operator's 10 cell arrays: the 9 gradients grad_d E_c (a = 3 c + d)
  // and div(mu E) (a = 9).  On a conductor their image: grad_d of the polar
  // E_c (the derivative along the normal reverses the parity of E_c) and the
  // charge-like div(mu E), odd; the face rows are then the interior rows of
  // the image, whose Gauss term sums by parts up to the wall.  Other physical
  // faces: gradients 0, div(mu E) a copy.  An outflow face keeps the ghost
  // plane its stencils computed.
  const auto opCode = [&](int a, int f) {
    if (S.outflow(f))
      return kKeep;
    const int n = faceAxis(f);
    if (conductor(f))
      return imageCell(a == MaxwellCells::divergence
                           ? imageOdd(Image::Scalar, 0, n)
                           : imageOdd(Image::Polar, a / 3, n) != (a % 3 == n));
    return ruleOf(a == MaxwellCells::divergence ? GHOST_EVEN_CELL : GHOST_ZERO);
  };
  define(GhostSet::OpCells, true, false, MaxwellCells::count,
         [&](int a, int f) { return physical(f) ? opCode(a, f) : kKeep; });
  // The local operator: no exchange, every ghost cell 0 (the neighbours'
  // too), then the conductor faces as in OpCells
  define(
      GhostSet::OpCellsLocal, true, false, MaxwellCells::count,
      [&](int, int f) { return S.outflow(f) ? kKeep : ruleOf(GHOST_ZERO); },
      [&](int a, int f) { return conductor(f) ? opCode(a, f) : kKeep; });

  // The derived moments the field solve reads (particle topology): the
  // conductor image on a conductor, even on the other particle-physical
  // faces (cells about the face, nodes about the face node).
  //  - The charge (rho_c, rhohat): odd.
  //  - The pressure term -dt/2 div(Pi) of Jhat (cells): a current, its
  //    tangential components odd.  The ghost enters only the interpolation
  //    to the face node, where the image gives 0, as for Jhat_t.
  //  - Jhat (smoothing): a current, as E.  Even about the face node
  //    elsewhere, the rule of the E smoothing, so that the smoothing
  //    conserves the total and is self-adjoint in the lumped inner
  //    product.  With Jhat_t = 0 on a conductor face (zeroTangential) its odd
  //    ghost cancels node 2 in every pass, so Jhat_t stays 0 there as E_t
  //    does: the Jhat smoothing is the adjoint of the E smoothing.
  const auto defineMoment = [&](GhostSet id, bool onCells, int slots, Image k) {
    define(id, onCells, true, slots, [&](int c, int f) {
      if (!conductor(f) && !physicalP(f))
        return kKeep;
      const bool odd = conductor(f) && imageOdd(k, c, faceAxis(f));
      return onCells ? imageCell(odd) : imageNode(odd);
    });
  };
  defineMoment(GhostSet::CellChargeP, true, 1, Image::Scalar);
  defineMoment(GhostSet::CellCurrentP, true, 3, Image::Polar);
  defineMoment(GhostSet::NodeCurrentP, false, 3, Image::Polar);
  // The cleaning potentials.  phi (cells) is charge-like: the conductor
  // image is odd, so phi = 0 on the wall (an equipotential) and the
  // correction gradC2N phi has no tangential part there; 0 half a cell
  // outside the other physical faces.  psi (nodes) has no rule: the physical
  // face nodes are identity rows of the div(B) operator, which reads no
  // ghost beyond them; the set gives its exchange the geometry.
  define(GhostSet::Phi, true, false, 1, [&](int, int f) {
    return conductor(f)  ? imageCell(imageOdd(Image::Scalar, 0, faceAxis(f)))
           : physical(f) ? ruleOf(GHOST_ZERO)
                         : kKeep;
  });
  define(GhostSet::Psi, false, false, 1);

  d_rules_ = DeviceArray<GhostSlot>(rules_.size());
  PinnedVector<GhostRead> reads;
  PinnedVector<GhostDifference> differences;
  for (SetPlan& P : sets_) {
    P.d_rule = d_rules_.devPtr() + (P.rule - rules_.data());
    if (!P.singleSource)
      for (int i = 0; i < P.slots; ++i)
        buildGhostExpressions(P.rule[i], P.d_rule + i, P.shell.n, reads,
                              differences);
  }
  d_rules_.copyFromHost(rules_.data());
  d_reads_ = DeviceArray<GhostRead>::fromHost(reads);
  d_differences_ = DeviceArray<GhostDifference>::fromHost(differences);

  // ---- rows of the Maxwell system ----
  {
    bool active[kFaces];
    for (int f = 0; f < kFaces; f++) {
      rows_.kind[f] = S.face[f].conductor()         ? ROW_CONDUCTOR
                      : S.inflowRows && S.inflow(f) ? ROW_INFLOW
                                                    : ROW_NONE;
      active[f] = rows_.kind[f] != ROW_NONE;
    }
    for (int c = 0; c < 3; c++)
      rows_.E0[c] = S.E0[c];
    rows_.planes = nodePlanes(nodes, active);
  }
  {
    bool active[kFaces];
    for (int f = 0; f < kFaces; f++)
      active[f] = S.face[f].particlePhysical;
    momentPlanes_ = nodePlanes(nodes, active);
  }
  // the cells next to the conductors: cell 1 and cell n-2
  for (int a = 0; a < 3; a++) {
    imageWalls_.lo[a] = conductor(2 * a) ? 1 : -1;
    imageWalls_.hi[a] = conductor(2 * a + 1) ? cells[a] - 2 : -1;
  }

  // ---- layer lists ----
  const int N = S.salLayers;
  const cudaSolverType invN = N > 0 ? 1.0 / (double)N : 1.0;
  auto range = [&](int f, int extent, int layers, LayerOp& op) {
    op.axis = faceAxis(f);
    op.first = faceHigh(f) ? extent - layers - 1 : 0;
    op.last = faceHigh(f) ? extent - 1 : layers;
  };
  auto blend = [&](int f, int extent, const double* target, int mask) {
    LayerOp op;
    op.kind = LAYER_BLEND;
    range(f, extent, N, op);
    for (int c = 0; c < 3; c++)
      op.target[c] = target[c];
    op.mask = mask;
    op.invLayers = invN;
    op.ascending = faceHigh(f) ? 0 : 1;
    return op;
  };
  auto set3 = [&](int f, int extent, int layers, const double* target) {
    LayerOp op;
    op.kind = LAYER_SET;
    range(f, extent, layers, op);
    for (int c = 0; c < 3; c++)
      op.target[c] = target[c];
    return op;
  };
  auto copy = [&](int f, int extent, int layers) {
    LayerOp op;
    op.kind = LAYER_COPY;
    range(f, extent, layers, op);
    op.ref = faceHigh(f) ? extent - 2 - layers : layers + 1;
    return op;
  };
  for (auto& ops : layers_)
    ops.clear();
  auto push = [&](LayerSet id, const LayerOp& op) {
    const bool onCells = id == LayerSet::B || id == LayerSet::CaseCells ||
                         id == LayerSet::OutflowCharge;
    layers_[static_cast<int>(id)].emplace_back(op, onCells ? cells : nodes);
  };

  // E after the solve, face by face (at an edge the later face writes the
  // shared nodes): an inflow face holds E0 (or blends toward it) on the node
  // layers 0..N, an outflow face copies its reference plane
  for (int f = 0; f < kFaces; f++) {
    const int extent = nodes[faceAxis(f)];
    if (S.inflow(f))
      push(LayerSet::E,
           S.sal ? blend(f, extent, S.E0, 7) : set3(f, extent, N, S.E0));
    else if (S.outflow(f))
      push(LayerSet::E, copy(f, extent, S.outflowCopyLayers()));
  }
  // cell B after Faraday's law, on the open faces with layers (openBLayers)
  for (int f = 0; f < kFaces; f++) {
    if (!S.openBLayers(f))
      continue;
    const int a = faceAxis(f), extent = cells[a];
    const int mask = S.salTangentialB ? 7 & ~(1 << a) : 7;
    if (S.openBCopy(f))
      push(LayerSet::B, copy(f, extent, S.magneticCopyLayers(f)));
    else if (S.sal)
      push(LayerSet::B, blend(f, extent, S.B0, mask));
    else
      push(LayerSet::B, set3(f, extent, N, S.B0));
  }
  // the case walls: the interior wall layers (the ghosts are BCell rules);
  // the y-right side first, as the case kernels did
  if (S.caseWall != CaseWall::None)
    for (int f : {FACE_YR, FACE_YL}) {
      if (!physical(f))
        continue;
      const cudaSolverType* p = caseProfile_[faceHigh(f) ? 1 : 0];
      const int ny = cells[1], nyn = nodes[1];
      const int j1 = faceHigh(f) ? ny - 2 : 1, j2 = faceHigh(f) ? ny - 3 : 2;
      auto layer = [&](int first, int last, cudaSolverType x, cudaSolverType z,
                       int mask) {
        LayerOp op;
        op.kind = LAYER_SET;
        op.axis = 1;
        op.first = first;
        op.last = last;
        op.target[0] = x;
        op.target[2] = z;
        op.mask = mask;
        return op;
      };
      if (S.caseWall == CaseWall::Gem) {
        push(LayerSet::CaseCells,
             layer(std::min(j1, j2), std::max(j1, j2), p[0], S.B0[2], 5));
        // node B: the wall planes j0..j2 (B_x, B_z) and the ghost's B_y
        // (on a conductor wall BNodeConductor sets its image after it)
        const int n0 = faceHigh(f) ? nyn - 1 : 0,
                  n2 = faceHigh(f) ? nyn - 3 : 2;
        push(LayerSet::CaseNodes,
             layer(std::min(n0, n2), std::max(n0, n2), p[0], S.B0[2], 5));
        LayerOp by = layer(n0, n0, 0, 0, 2);
        by.target[1] = S.B0[1];
        push(LayerSet::CaseNodes, by);
      } else {
        push(LayerSet::CaseCells, layer(j1, j1, 0, p[2], 4));
        push(LayerSet::CaseCells, layer(j2, j2, 0, p[3], 4));
      }
    }
  // the outflow faces: the operator's ghost node plane (a copy of the face
  // plane), the moments on the outflow layer, and no predicted charge on
  // the cells beyond the reference plane (node n-2-L, or L+1 on a low face),
  // the ghost cell included
  outflowRows_.clear();
  for (int f = 0; f < kFaces; f++) {
    if (!S.outflow(f))
      continue;
    const int a = faceAxis(f), L = S.outflowLayers();
    push(LayerSet::OutflowNodes, copy(f, nodes[a], 0));
    push(LayerSet::OutflowMoments, copy(f, nodes[a], L));
    LayerOp charge; // its first array set to target[0] = 0
    range(f, cells[a], L, charge);
    charge.mask = 1;
    push(LayerSet::OutflowCharge, charge);
    // Fill the slower transverse rows first. The faster rows then read
    // their corners from the completed slower rows on the same stream.
    const int u = slowAxis(a), w = fastAxis(a);
    const int stride[] = {cells[1] * cells[2], cells[2], 1};
    const int base = (faceHigh(f) ? cells[a] - 1 : 0) * stride[a];
    const auto planRows = [&](int r, int span, int first, int count) {
      GhostRows op{stride[span], count};
      const int origin = base + first * op.stride;
      for (int side = 0; side < 2; ++side) {
        const int kind = S.outflowRows[2 * r + side];
        if (kind == GHOST_ROW_KEEP)
          continue;
        const bool fromHigh = (kind == GHOST_ROW_PERIODIC) != bool(side);
        op.dst[op.rows] = origin + (side ? cells[r] - 1 : 0) * stride[r];
        op.src[op.rows++] = origin + (fromHigh ? cells[r] - 2 : 1) * stride[r];
      }
      if (op.rows && count > 0)
        outflowRows_.push_back(op);
    };
    planRows(u, w, 1, cells[w] - 2);
    planRows(w, u, 0, cells[u]);
  }
  planned_ = true;
}

void FieldBoundary::initWall(const cudaSolverType* const Bn[3],
                             cudaStream_t stream) {
  requirePlan("initWall");
  for (int f = 0; f < kFaces; f++)
    if (spec_.face[f].conductor())
      gpuConductorWallSum(wall_[f].devPtr(), Bn[faceAxis(f)], spec_.nodes, f,
                          stream);
}

void FieldBoundary::fill(GhostSet s, cudaSolverType* const* p, int n,
                         cudaStream_t stream) const {
  const SetPlan& P = set(s);
  if (P.shell.count() == 0 || n == 0)
    return;
  GhostBatch b = batchOf(p, n);
  b.slots = P.slots;
  b.rules = P.d_rule;
  b.reads = d_reads_.devPtr();
  b.differences = d_differences_.devPtr();
  gpuFillGhosts(b, P.shell, stream, P.singleSource);
}

void FieldBoundary::imageRows(cudaSolverType* im,
                              const cudaSolverType* const v[3],
                              cudaStream_t stream) const {
  requirePlan("imageRows");
  gpuBoundaryImageRows(rows_, im, v, stream);
}

void FieldBoundary::rowValues(cudaSolverType* const E[3],
                              cudaStream_t stream) const {
  requirePlan("rowValues");
  gpuBoundaryFaceValues(rows_, E, true, stream);
}

void FieldBoundary::zeroTangential(cudaSolverType* const v[3],
                                   cudaStream_t stream) const {
  requirePlan("zeroTangential");
  if (spec_.anyConductor()) // else nothing to write
    gpuBoundaryFaceValues(rows_, v, false, stream);
}

void FieldBoundary::layers(LayerSet s, cudaSolverType* X, cudaSolverType* Y,
                           cudaSolverType* Z, cudaStream_t stream) const {
  for (const auto& op : list(s))
    gpuLayerOp(op, X, Y, Z, stream);
}

void FieldBoundary::sourceCellB(cudaSolverType* const Bc[3],
                                cudaStream_t stream) const {
  if (spec_.caseWall == CaseWall::ForceFree)
    layers(LayerSet::CaseCells, Bc[0], Bc[1], Bc[2], stream);
  fill(GhostSet::BCellSource, Bc, 3, stream);
  if (spec_.caseWall == CaseWall::Gem)
    layers(LayerSet::CaseCells, Bc[0], Bc[1], Bc[2], stream);
  fill(GhostSet::BCellWall, Bc, 3, stream);
}

void FieldBoundary::caseWallCells(cudaSolverType* const Bc[3],
                                  cudaStream_t stream) const {
  layers(LayerSet::CaseCells, Bc[0], Bc[1], Bc[2], stream);
  fill(GhostSet::BCellWall, Bc, 3, stream);
}

void FieldBoundary::caseWallNodes(cudaSolverType* const Bn[3],
                                  cudaStream_t stream) const {
  if (spec_.caseWall != CaseWall::Gem)
    return;
  layers(LayerSet::CaseNodes, Bn[0], Bn[1], Bn[2], stream);
  fill(GhostSet::BNodeConductor, Bn, 3, stream);
}

void FieldBoundary::foldMoments(cudaSolverType* const* d_ptrs, int nFields,
                                cudaStream_t stream) const {
  requirePlan("foldMoments");
  gpuFoldMoments(momentPlanes_, d_ptrs, nFields, stream);
}

void FieldBoundary::outflowGhostRows(cudaSolverType* const* p, int n,
                                     cudaStream_t stream) const {
  requirePlan("outflowGhostRows");
  if (outflowRows_.empty() || n == 0)
    return;
  const auto batch = batchOf(p, n);
  for (const auto& rows : outflowRows_)
    gpuGhostRows(batch, rows, stream);
}

void FieldBoundary::neutralizeOutflow(cudaSolverType* rhons,
                                      const cudaSolverType* qom, int ns,
                                      cudaStream_t stream) const {
  for (const auto& op : list(LayerSet::OutflowMoments))
    gpuNeutralizeLayers(rhons, qom, ns, op, spec_.nodes, stream);
}

void FieldBoundary::zeroOutflowCharge(cudaSolverType* rhoh,
                                      cudaStream_t stream) const {
  layers(LayerSet::OutflowCharge, rhoh, rhoh, rhoh, stream);
}
