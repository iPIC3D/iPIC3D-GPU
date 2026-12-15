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

#ifndef ERRORS_H
#define ERRORS_H
#include <cstdio>
#include <stdexcept>
#include <type_traits>

// Debug messages and warnings return. Fatal messages flush and terminate.
[[noreturn, gnu::format(printf, 6, 7)]] void
eprintf_fileLine(FILE* fptr, const char* type, const char* func,
                 const char* file, int line_number, const char* format, ...);
[[gnu::format(printf, 6, 7)]] void
fprintf_fileLine(FILE* fptr, const char* type, const char* func,
                 const char* file, int line_number, const char* format, ...);

#define eprintf(...)                                                           \
  eprintf_fileLine(stdout, "ERROR", __func__, __FILE__, __LINE__, __VA_ARGS__)
#define error_printf eprintf
#define warning_printf(...)                                                    \
  fprintf_fileLine(stdout, "WARNING", __func__, __FILE__, __LINE__, __VA_ARGS__)

namespace diagnostics {
// Keep exception construction out of inlined checks.
[[noreturn, gnu::cold, gnu::noinline]] inline void
throwInvalidArgument(const char* message) {
  throw std::invalid_argument(message);
}

[[noreturn, gnu::cold, gnu::noinline]] inline void
throwLengthError(const char* message) {
  throw std::length_error(message);
}

// Maximum bytes in a record, including the final newline.
inline constexpr std::size_t kRecordBytes = 1024;

// Convert typed values before crossing the printf varargs boundary. Strings
// pass through to the bounded record formatter. Each operand has its own
// scratch space, so formatting two operands never overwrites the first.
using Buffer = char[64];

template <class T>
const char* valueText(Buffer& buffer, T value, const char* realFormat) {
  if constexpr (std::is_convertible_v<T, const char*>) {
    return value ? value : "(null)";
  } else if constexpr (std::is_enum_v<T>) {
    return valueText(buffer, static_cast<std::underlying_type_t<T>>(value),
                     realFormat);
  } else if constexpr (std::is_pointer_v<T>) {
    std::snprintf(buffer, sizeof(buffer), "%p",
                  static_cast<const void*>(value));
  } else if constexpr (std::is_floating_point_v<T>) {
    std::snprintf(buffer, sizeof(buffer), realFormat,
                  static_cast<double>(value));
  } else if constexpr (std::is_signed_v<T>) {
    std::snprintf(buffer, sizeof(buffer), "%lld",
                  static_cast<long long>(value));
  } else {
    std::snprintf(buffer, sizeof(buffer), "%llu",
                  static_cast<unsigned long long>(value));
  }
  return buffer;
}
} // namespace diagnostics

template <class T>
[[noreturn]] void
invalid_value_error_fileLine(const char* file, int line, const char* func,
                             const char* type, const char* expr, T value) {
  diagnostics::Buffer buffer;
  eprintf_fileLine(stdout, "ERROR", func, file, line, "%s value: %s = %s", type,
                   expr, diagnostics::valueText(buffer, value, "%g"));
}

#define unsupported_value_error(val)                                           \
  invalid_value_error_fileLine(__FILE__, __LINE__, __func__, "unsupported",    \
                               #val, val)
#define invalid_value_error(val)                                               \
  invalid_value_error_fileLine(__FILE__, __LINE__, __func__, "invalid", #val,  \
                               val)

#endif // ERRORS_H
