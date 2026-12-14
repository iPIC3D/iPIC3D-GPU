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

#include "errors.h"
#ifndef NO_MPI
#include "MPIdata.h"
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#include <cstdarg>
#include <cstdlib>
#include <cstring>

namespace {
enum class Style { Compact, Detailed };

// All state belongs to this call. Workers use the cached rank, never MPI.
// Assemble the entire record before taking the stream lock in fwrite.
void writeDiagnostic(FILE* stream, Style style, const char* type,
                     const char* function, const char* file, int line,
                     const char* format, std::va_list args) {
  const bool compact = style == Style::Compact;
  char context[64] = {};
#ifndef NO_MPI
  const int rank = MPIdata::get_rank();
#ifdef _OPENMP
  std::snprintf(context, sizeof(context),
                compact ? "(%d.%d) " : ", process %d, thread %d", rank,
                omp_get_thread_num());
#else
  std::snprintf(context, sizeof(context), compact ? "(%d)" : ", process %d",
                rank);
#endif
#elif defined(_OPENMP)
  std::snprintf(context, sizeof(context), compact ? "(.%d) " : ", thread %d",
                omp_get_thread_num());
#endif

  // snprintf returns the requested length. Only advance by bytes stored.
  // The final newline replaces the terminator, since fwrite takes a length.
  char message[diagnostics::kRecordBytes];
  int prefix;
  if (compact) {
    const char* slash = std::strrchr(file, '/');
    prefix =
        std::snprintf(message, sizeof(message), "%s%s %s(), %s:%d: ", context,
                      type, function, slash ? slash + 1 : file, line);
  } else {
    prefix = std::snprintf(message, sizeof(message),
                           "%s in method %s(), file %s, line %d%s:\n\t", type,
                           function, file, line, context);
  }

  int body = 0;
  if (prefix >= 0 && static_cast<std::size_t>(prefix) < sizeof(message))
    body = std::vsnprintf(message + prefix, sizeof(message) - prefix, format,
                          args);

  std::size_t used;
  if (prefix < 0 || body < 0) {
    constexpr char fallback[] = "[diagnostic formatting failed]";
    used = sizeof(fallback) - 1;
    std::memcpy(message, fallback, used);
  } else {
    used = static_cast<std::size_t>(prefix) + body;
    if (used >= sizeof(message)) {
      used = sizeof(message) - 1;
      std::memcpy(message + used - 3, "...", 3);
    }
  }
  message[used++] = '\n';
  std::fwrite(message, 1, used, stream);
  std::fflush(stream);
}
} // namespace

void fprintf_fileLine(FILE* stream, const char* type, const char* function,
                      const char* file, int line, const char* format, ...) {
  std::va_list args;
  va_start(args, format);
  writeDiagnostic(stream, Style::Compact, type, function, file, line, format,
                  args);
  va_end(args);
}

[[noreturn]] void eprintf_fileLine(FILE* stream, const char* type,
                                   const char* function, const char* file,
                                   int line, const char* format, ...) {
  std::va_list args;
  va_start(args, format);
  writeDiagnostic(stream, Style::Detailed, type, function, file, line, format,
                  args);
  va_end(args);
  std::abort();
}
