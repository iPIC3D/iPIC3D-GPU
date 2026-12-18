#ifndef OUTPUT_HOST_TEST_H
#define OUTPUT_HOST_TEST_H

#include <filesystem>
#include <string>

std::string read(const std::filesystem::path& path);
void write(const std::filesystem::path& path, const std::string& text);
void check(bool ok, const std::string& what);
void testAsyncOutput();
void testAnalysisRecords(const std::filesystem::path& dir);
void testRestartCuts(const std::filesystem::path& dir);
#ifdef TEST_SHDF5
void testRestartOutputFiles(const std::filesystem::path& dir);
#endif

#endif // OUTPUT_HOST_TEST_H
