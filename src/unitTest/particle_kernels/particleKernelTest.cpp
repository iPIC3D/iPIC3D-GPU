#include "particleKernelTest.h"
#include <cstdio>
#include <cstring>

void ParticleTests::run(const char* name, int (*test)()) {
  if (only && std::strcmp(only, name) != 0)
    return;
  ++ran;
  const int bad = test();
  if (bad)
    std::fprintf(stderr, "%s failed\n", name);
  failures += bad;
}

int main(int argc, char** argv) {
  ParticleTests tests;
  if (argc == 3 && std::strcmp(argv[1], "--case") == 0)
    tests.only = argv[2];
  else if (argc != 1) {
    std::fprintf(stderr, "usage: particleKernelTest [--case name]\n");
    return 2;
  }
  testMoverWalls(tests);
  testParticleControl(tests);
  tests.run("output-select", testParticleOutputSelect);
  if (!tests.ran) {
    std::fprintf(stderr, "unknown case %s\n", tests.only);
    return 2;
  }
  std::printf("%d cases: %s\n", tests.ran,
              tests.failures ? "FAILED" : "PASSED");
  return tests.failures ? 1 : 0;
}
