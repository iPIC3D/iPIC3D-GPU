#ifndef IPIC3D_CELL_SORT_LAYOUT_CUH
#define IPIC3D_CELL_SORT_LAYOUT_CUH

#include "cudaTypeDef.cuh"

inline constexpr int SORT_SCAN_BLOCK_SIZE = 256;
inline constexpr int SORT_SCAN_ELEMENTS_PER_BLOCK = 2 * SORT_SCAN_BLOCK_SIZE;

namespace CellSort {
// Phase 2 scans the tile totals in one block of shared memory.
inline constexpr int MaxCells = 8192 * SORT_SCAN_ELEMENTS_PER_BLOCK;

// Every guarded axis has at least three cells and one more node.
// A sorted grid therefore has at most (4/3)^3 nodes per guarded cell.
inline constexpr size_t MaxNodes = size_t(MaxCells) * 64 / 27;

constexpr bool supports(int cells) { return cells > 0 && cells <= MaxCells; }
inline int tiles(int cells) {
  return cells > 0 ? getGridSize(cells, SORT_SCAN_ELEMENTS_PER_BLOCK) : 0;
}
inline size_t scratchBytes(uint32_t capacity) {
  return size_t(capacity) * sizeof(cudaPclType_U);
}
inline size_t bytes(int cells, uint32_t capacity) {
  // counts, offsets and start offsets, plus the tile sums and their snapshot
  const size_t sums = tiles(cells);
  size_t entries = 3 * size_t(cells) + sums;
#if defined(IPIC3D_GPU_CYCLE_DIAGNOSTICS)
  entries += sums;
#endif
  return entries * sizeof(int) + capacity * sizeof(unsigned int) +
         scratchBytes(capacity);
}
} // namespace CellSort
#endif
