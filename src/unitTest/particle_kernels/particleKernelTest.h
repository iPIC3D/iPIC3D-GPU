#pragma once

struct ParticleTests {
  const char* only = nullptr;
  int ran = 0;
  int failures = 0;

  void run(const char* name, int (*test)());
};

void testMoverWalls(ParticleTests& tests);
void testParticleControl(ParticleTests& tests);
int testParticleOutputSelect();
