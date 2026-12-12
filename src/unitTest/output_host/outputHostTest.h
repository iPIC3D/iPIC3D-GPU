#pragma once

#include <filesystem>
#include <string>

void check(bool ok, const std::string& what);
void testAsyncOutput();
void testAnalysisRecords(const std::filesystem::path& dir);
#ifdef TEST_SHDF5
void testRestartOutputFiles(const std::filesystem::path& dir);
#endif
