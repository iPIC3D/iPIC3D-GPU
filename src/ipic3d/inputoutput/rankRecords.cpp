/**
 * @file rankRecords.cpp
 * @brief The rank of a records file in its description (rankRecords.h).
 */

#include "rankRecords.h"
#include "BuildInfo.h"
#include "VCtopology3D.h"

#include <algorithm>
#include <fstream>
#include <sstream>

std::string rankDescription(int rank, const VCtopology3D* vct) {
  std::ostringstream out;
  out << "  \"subdomain_rank\": " << rank << ",\n"
      << "  \"cartesian_rank\": " << vct->getCartesian_rank() << ",\n"
      << "  \"cartesian_coords\": [" << vct->getCoordinates(0) << ","
      << vct->getCoordinates(1) << "," << vct->getCoordinates(2) << "],\n"
      << "  \"topology\": [" << vct->getXLEN() << "," << vct->getYLEN() << ","
      << vct->getZLEN() << "],\n"
      << "  \"periodic\": [" << vct->getPERIODICX() << ","
      << vct->getPERIODICY() << "," << vct->getPERIODICZ() << "],\n"
      << "  \"ipic3d_version\": \"" << iPic3D::build::version() << "\",\n"
      << "  \"ipic3d_build\": \"" << iPic3D::build::signature() << "\",\n";
  return out.str();
}

std::string writtenDecomposition(const std::string& path) {
  const std::string key = "\"topology\": [";
  std::ifstream in(path);
  for (std::string line; std::getline(in, line);) {
    const size_t at = line.find(key);
    if (at == std::string::npos)
      continue;
    const size_t first = at + key.size();
    std::string decomposition =
        line.substr(first, line.find(']', first) - first);
    std::replace(decomposition.begin(), decomposition.end(), ',', ' ');
    return decomposition;
  }
  return "";
}

std::string currentDecomposition(const VCtopology3D* vct) {
  return std::to_string(vct->getXLEN()) + " " + std::to_string(vct->getYLEN()) +
         " " + std::to_string(vct->getZLEN());
}
