#ifndef IPIC3D_PARSE_NUMBER_H
#define IPIC3D_PARSE_NUMBER_H

#include <charconv>
#include <cmath>
#include <string_view>
#include <type_traits>

namespace iPic3D {

// Each caller supplies one token using its own separators and sign rules.
template <class T> bool parseNumber(std::string_view token, T& value) {
  if (token.empty())
    return false;
  const auto end = token.data() + token.size();
  const auto result = std::from_chars(token.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end)
    return false;
  if constexpr (std::is_floating_point_v<T>)
    return std::isfinite(value);
  return true;
}

} // namespace iPic3D

#endif
