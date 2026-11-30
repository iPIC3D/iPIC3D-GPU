#ifndef RANK_RECORDS_H
#define RANK_RECORDS_H

/**
 * @file rankRecords.h
 * @brief The part of the description of a records file (describeRecords) that
 * names its rank: written by the data analysis and the probes, and read again
 * on a restart. Host only, no MPI call.
 */

#include <string>

class VCtopology3D;

/** The JSON members of the records files of a rank on its place in the MPI
 *  topology and on the build that wrote them (describeRecords). */
std::string rankDescription(int rank, const VCtopology3D* vct);

/** The decomposition "XLEN YLEN ZLEN" of the records file described by the
 *  JSON at path, its "topology" (rankDescription); "" without one. */
std::string writtenDecomposition(const std::string& path);

/** The decomposition "XLEN YLEN ZLEN" of this run, to compare with
 *  writtenDecomposition. */
std::string currentDecomposition(const VCtopology3D* vct);

#endif // RANK_RECORDS_H
