/**
 * @file restartCutsTest.cpp
 * @brief What a restart removes from the text tables and from the outputs of
 *        one file per cycle of the run it continues (outputPrepare.h).
 */

#include "outputHostTest.h"
#include "outputPrepare.h"

#include <iterator>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

namespace {

void testOutputFolders(const fs::path& dir) {
  const auto deck = dir / "deck.inp", save = dir / "save";
  const auto child = save / "analysis", alias = dir / "alias";
  const auto sibling = dir / "sibling";
  fs::create_directories(save);
  fs::create_directories(sibling);
  fs::create_directory_symlink(save, alias);
  fs::create_directory_symlink(sibling, child);
  write(deck, "input");
  write(sibling / "keep", "other run");
  write(save / "old", "old run");
  prepareOutputFolders({save, alias, child}, deck, false);
  check(fs::is_empty(child) && !fs::is_symlink(child) &&
            !fs::exists(save / "old") && read(sibling / "keep") == "other run",
        "fresh output recreates children without clearing removed symlink "
        "targets");
  write(child / "keep", "checkpoint");
  prepareOutputFolders({child, save}, deck, true);
  check(read(child / "keep") == "checkpoint",
        "restart preserves nested output");
  bool rejected = false;
  try {
    prepareOutputFolders({alias, dir}, deck, false);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  check(rejected && read(child / "keep") == "checkpoint" &&
            read(deck) == "input",
        "reject clearing the input directory before touching other output");
  prepareOutputFolders({child, alias}, deck, false);
  check(fs::is_empty(child),
        "fresh output recreates nested directories in either order");
  fs::remove(child);
  fs::create_directory_symlink(sibling, child);
  prepareOutputFolders({child, alias}, deck, false);
  check(!fs::is_symlink(child) && read(sibling / "keep") == "other run",
        "a child listed first must not clear a link target outside its parent");

  fs::create_symlink(deck, save / "input");
  rejected = false;
  try {
    prepareOutputFolders({save}, alias / "input", false);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  check(rejected && fs::is_symlink(save / "input"),
        "fresh output preserves the link used to open the input deck");
}

void testTextTables(const fs::path& dir) {
  const std::string table = (dir / "table.txt").string();
  const std::string header = "Cycle   A  B", top = header + "\n";
  const std::string rows = "0 1 2\n4 1 nan\n8 3 4\n12 5 6\n";
  write(table, top + rows);
  fs::create_symlink(table, dir / "link");
  bool rejected = false;
  try {
    cutTextTableAfter((dir / "link").string(), 0);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  check(rejected && read(table) == top + rows,
        "restart cleanup cannot truncate the target of an output symlink");
  openTextTable(table, header, false, 0, true);
  check(read(table) == top, "openTextTable on a fresh start: the header");

  write(table, top + rows);
  openTextTable(table, header, true, 8, true);
  check(read(table) == top + "0 1 2\n4 1 nan\n",
        "openTextTable on a restart that writes its first cycle again: the "
        "rows before it");
  write(table, top + rows);
  openTextTable(table, header, true, 8, false);
  check(read(table) == top + "0 1 2\n4 1 nan\n8 3 4\n",
        "openTextTable on a restart that does not: the row of its first "
        "cycle too");

  // rows that are no rows of the table end it, a repeated header does not
  write(table, top + "0 1 2\n4 1\n8 3 4\n");
  cutTextTableAfter(table, 100);
  bool ok = read(table) == top + "0 1 2\n";
  write(table, top + "0 1 2\n4 1 2");
  cutTextTableAfter(table, 100);
  ok &= read(table) == top + "0 1 2\n";
  write(table, top + "0 1 2\n" + top + "4 1 2\n8 3 4\n");
  cutTextTableAfter(table, 4);
  ok &= read(table) == top + "0 1 2\n" + top + "4 1 2\n";
  check(ok, "cutTextTableAfter: a row of other columns or cut short ends "
            "the table, a repeated header is kept");

  const std::string csv = (dir / "counts.csv").string();
  write(csv, "cycle,species0,species1\n0,5,6\n1,5,6\n2,5,7\n");
  cutTextTableAfter(csv, 1);
  cutTextTableAfter((dir / "missing.txt").string(), 0);
  check(read(csv) == "cycle,species0,species1\n0,5,6\n1,5,6\n" &&
            !fs::exists(dir / "missing.txt"),
        "cutTextTableAfter: columns separated by commas, a missing file left "
        "so");

  // other columns: kept aside, and the table starts again
  write(table, "Cycle Pz\n0 0\n");
  openTextTable(table, header, true, 8, true);
  check(read(table) == top &&
            read(dir / "table_before_cycle8.txt") == "Cycle Pz\n0 0\n",
        "openTextTable on a restart: a table of other columns kept aside");
}

void testCycleFiles(const fs::path& dir) {
  const fs::path folder = dir / "cycles";
  fs::create_directories(folder);
  const char* kept[] = {
      "run_B_0.vtk",         "run_B_8.vtk",         "run_00008.h5",
      "run_notes.vtk",       "run_B12.vtk",         "other_B_12.vtk",
      "run_B_12.txt",        "run_backup_B_12.vtk", "run_12.vtk",
      "run_E_012.vtk",       "run_rho01_12.vtk",    "run_000012.h5",
      "run_backup_00012.h5", "run_12.h5",           "run_notes_12.vtk"};
  const char* removed[] = {"run_B_12.vtk", "run_rho0_12.vtk", "run_00012.h5",
                           "run_Qxyz_tot_15.vtk", "run_PXX10_16.vtk"};
  for (const char* file : kept)
    write(folder / file, file);
  for (const char* file : removed)
    write(folder / file, file);
  fs::create_directory(folder / "run_E_15.vtk");
  const auto prefix = (folder / "run_").string();
  check(removeCycleFilesAfter(prefix, 8) ==
                static_cast<int>(std::size(removed)) &&
            removeCycleFilesAfter(prefix, 8) == 0 &&
            removeCycleFilesAfter((dir / "none" / "run_").string(), 0) == 0,
        "only later field files are removed, once");
  bool ok = fs::is_directory(folder / "run_E_15.vtk");
  for (const char* file : kept)
    ok &= read(folder / file) == file;
  for (const char* file : removed)
    ok &= !fs::exists(folder / file);
  check(ok, "preserve directories, earlier cycles and similarly named runs");
}

} // namespace

void testRestartCuts(const fs::path& dir) {
  fs::create_directories(dir);
  testOutputFolders(dir);
  check(lastCycleKept(8, true) == 7 && lastCycleKept(8, false) == 8,
        "lastCycleKept: the first cycle of a restart goes where it is "
        "written again");
  testTextTables(dir);
  testCycleFiles(dir);
}
