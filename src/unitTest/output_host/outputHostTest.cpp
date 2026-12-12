#include "outputHostTest.h"
#include <exception>
#include <iostream>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {
int failures = 0;
}

void check(bool ok, const std::string& what) {
  std::cout << "Test " << (ok ? "passed" : "failed") << ": " << what << "\n";
  failures += !ok;
}

int main() {
  const fs::path dir = fs::temp_directory_path() /
                       ("outputHostTest_" + std::to_string(getpid()));
  try {
    testAsyncOutput();
    testAnalysisRecords(dir);
#ifdef TEST_SHDF5
    testRestartOutputFiles(dir);
#endif
  } catch (const std::exception& error) {
    std::cerr << "outputHostTest failed: " << error.what() << "\n";
    ++failures;
  }
  fs::remove_all(dir);
  return failures ? 1 : 0;
}
