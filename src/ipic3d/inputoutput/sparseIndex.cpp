#include "sparseIndex.h"

#include "errors.h"

#include <cstring>

namespace sparseBins {

void encodeBinIndex(const std::vector<std::uint32_t>& counts, const int* index,
                    int regionBins, std::vector<std::uint8_t>& out) {
  if (regionBins <= 0)
    diagnostics::throwInvalidArgument(
        "encodeBinIndex: expected a positive bin count");
  out.clear();
  for (const auto count : counts) {
    if (!count)
      continue;
    const int* bins = index;
    index += count;
    const size_t at = out.size();
    if (isBitmap(count, regionBins)) {
      out.resize(at + bitmapBytes(regionBins), 0);
      for (std::uint32_t i = 0; i < count; i++)
        out[at + bins[i] / kBinsPerBitmapByte] |=
            (std::uint8_t)(1u << (bins[i] % kBinsPerBitmapByte));
      continue;
    }
    auto list = [&](auto type) {
      using T = decltype(type);
      out.resize(at + sizeof(T) * count);
      for (std::uint32_t i = 0; i < count; i++) {
        const T bin = (T)bins[i];
        std::memcpy(&out[at + sizeof(T) * i], &bin, sizeof(T));
      }
    };
    if (binIndexBytes(regionBins) == 2)
      list(std::uint16_t{});
    else
      list(std::uint32_t{});
  }
}

} // namespace sparseBins
