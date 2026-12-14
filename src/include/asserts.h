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

#ifndef ASSERTS_H
#define ASSERTS_H

#include "errors.h"
#include <cfloat>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifndef MAX_ASSERT_LEVEL
#define MAX_ASSERT_LEVEL 2
#endif

extern "C" int fcmp(double x1, double x2, double epsilon);

#if !defined(NDEBUG) && MAX_ASSERT_LEVEL >= 1
#define assert1(e)                                                             \
  (__builtin_expect(!(e), 0) ? eprintf("failed assertion: (%s)", #e) : (void)0)
#define assert_printf1(e, ...)                                                 \
  (__builtin_expect(!(e), 0) ? eprintf(__VA_ARGS__) : (void)0)
#else
#define assert1(e) ((void)0)
#define assert_printf1(...) ((void)0)
#endif
#if !defined(NDEBUG) && MAX_ASSERT_LEVEL >= 2
#define assert2 assert1
#define assert_printf2 assert_printf1
#else
#define assert2(e) ((void)0)
#define assert_printf2(...) ((void)0)
#endif
#define assert_printf assert_printf2
#if !defined(NDEBUG) && MAX_ASSERT_LEVEL >= 3
#define assert3 assert1
#define assert_printf3 assert_printf1
#else
#define assert3(e) ((void)0)
#define assert_printf3(...) ((void)0)
#endif

#ifdef NDEBUG
#define assert_op(op, lhs, rhs) ((void)0)
#define assert_almost_eq(lhs, rhs, tol) ((void)0)
#define assert_not_almost_eq(lhs, rhs, tol) ((void)0)
#define assert_divides(lhs, rhs) ((void)0)
#define assert_streq(lhs, rhs) ((void)0)
#define assert_isfinite(a) ((void)0)
#define assert_isnum(a) ((void)0)
#define report_nan(a) 0
#else

namespace diagnostics {
// Keep formatting independent of the call site's predicate. All comparisons
// of the same two operand types share one failure path, even without inlining.
template <class L, class R>
[[noreturn]] void failedComparison(const char* file, int line, const char* func,
                                   const char* op, const char* lhsName,
                                   const char* rhsName, L lhs, R rhs) {
  Buffer left, right;
  constexpr bool real =
      std::is_floating_point_v<L> || std::is_floating_point_v<R>;
  eprintf_fileLine(real ? stdout : stderr, "ERROR", func, file, line,
                   "assertion failed: %s %s %s, i.e., %s %s %s", lhsName, op,
                   rhsName, valueText(left, lhs, "%24.16e"), op,
                   valueText(right, rhs, "%24.16e"));
}

template <class L, class R, class Predicate>
void checkComparison(const char* file, int line, const char* func,
                     const char* op, const char* lhsName, const char* rhsName,
                     L lhs, R rhs, Predicate matches) {
  if (__builtin_expect(!matches(lhs, rhs), 0))
    failedComparison(file, line, func, op, lhsName, rhsName, lhs, rhs);
}

// Unsigned magnitudes avoid both signed-minimum overflow and implicit
// conversion of a negative operand to the other operand's unsigned type.
inline constexpr auto divides = [](auto divisor, auto value) {
  const auto magnitude = [](auto x) {
    const auto u = static_cast<std::uintmax_t>(x);
    return x < 0 ? -u : u;
  };
  return divisor != 0 && magnitude(value) % magnitude(divisor) == 0;
};

enum class NumberCheck { Finite, NotNaN, WarnNaN };

inline int checkNumber(const char* file, int line, const char* func,
                       const char* name, double value, NumberCheck check) {
  const bool finite = check == NumberCheck::Finite;
  if (finite ? (value >= -DBL_MAX && value <= DBL_MAX) : value == value)
    return 0;
  if (check == NumberCheck::WarnNaN) {
    fprintf_fileLine(stdout, "WARNING", func, file, line, "%s = %24.16e is nan",
                     name, value);
    return 1;
  }
  eprintf_fileLine(stdout, "ERROR", func, file, line, "%s = %24.16e is %s",
                   name, value, finite ? "not finite" : "nan");
}
} // namespace diagnostics

#define assert_op(op, lhs, rhs)                                                \
  diagnostics::checkComparison(__FILE__, __LINE__, __func__, #op, #lhs, #rhs,  \
                               lhs, rhs,                                       \
                               [](auto a, auto b) { return a op b; })
#define assert_almost_eq(lhs, rhs, tol)                                        \
  diagnostics::checkComparison(__FILE__, __LINE__, __func__, "=~=", #lhs,      \
                               #rhs, lhs, rhs,                                 \
                               [epsilon = (tol)](double a, double b) {         \
                                 return fcmp(a, b, epsilon) == 0;              \
                               })
#define assert_not_almost_eq(lhs, rhs, tol)                                    \
  diagnostics::checkComparison(__FILE__, __LINE__, __func__, "!=~=", #lhs,     \
                               #rhs, lhs, rhs,                                 \
                               [epsilon = (tol)](double a, double b) {         \
                                 return fcmp(a, b, epsilon) != 0;              \
                               })
#define assert_divides(lhs, rhs)                                               \
  diagnostics::checkComparison(__FILE__, __LINE__, __func__, "(divides)",      \
                               #lhs, #rhs, lhs, rhs, diagnostics::divides)
#define assert_streq(lhs, rhs)                                                 \
  diagnostics::checkComparison(__FILE__, __LINE__, __func__, "==", #lhs, #rhs, \
                               lhs, rhs, [](const char* a, const char* b) {    \
                                 return a == b ||                              \
                                        (a && b && std::strcmp(a, b) == 0);    \
                               })
#define assert_isfinite(a)                                                     \
  (void)diagnostics::checkNumber(__FILE__, __LINE__, __func__, #a, a,          \
                                 diagnostics::NumberCheck::Finite)
#define report_nan(a)                                                          \
  diagnostics::checkNumber(__FILE__, __LINE__, __func__, #a, a,                \
                           diagnostics::NumberCheck::WarnNaN)
#define assert_isnum(a)                                                        \
  (void)diagnostics::checkNumber(__FILE__, __LINE__, __func__, #a, a,          \
                                 diagnostics::NumberCheck::NotNaN)
#endif // NDEBUG

#define assert_eq(a, b) assert_op(==, a, b)
#define assert_ne(a, b) assert_op(!=, a, b)
#define assert_gt(a, b) assert_op(>, a, b)
#define assert_lt(a, b) assert_op(<, a, b)
#define assert_ge(a, b) assert_op(>=, a, b)
#define assert_le(a, b) assert_op(<=, a, b)

#endif // ASSERTS_H
