#ifndef RANK_SPLIT_H
#define RANK_SPLIT_H

/**
 * @file RankSplit.h
 * @brief How the cells of the domain along an axis are split among the ranks
 * along it: every rank has the same number of cells, cells / ranks rounded
 * up, but the last one, which has the rest (fewer rather than more, for the
 * load balance). The input must leave it one cell at least (Collective).
 *
 * The one definition of the split: of the grid of a rank (Grid3DCU), and of
 * what follows from the input alone, for any rank. Host only.
 */
struct RankSplit {
  int cells; // of the domain along the axis
  int ranks; // along the axis

  /** The cells of every rank but the last. */
  constexpr int regularCells() const {
    return cells / ranks + (cells % ranks != 0);
  }
  /** A ceiling split must leave at least one cell for the last rank. */
  constexpr bool valid() const {
    return cells > 0 && ranks > 0 && 1LL * (ranks - 1) * regularCells() < cells;
  }
  /** The first global cell of the rank at a coordinate of the
   *  decomposition. */
  constexpr int firstCell(int coord) const { return coord * regularCells(); }
  /** The cells of that rank. */
  constexpr int cellsOf(int coord) const {
    return coord == ranks - 1 ? cells - firstCell(coord) : regularCells();
  }
  /** The coordinate of the rank of a global cell. */
  constexpr int coordOf(int cell) const { return cell / regularCells(); }
};

#endif // RANK_SPLIT_H
