#ifndef MOMENT_KERNEL_CUH
#define MOMENT_KERNEL_CUH

#include "cudaTypeDef.cuh"
#include "gridCUDA.cuh"
#include "particleArrayCUDA.cuh"
#include "particleExchange.cuh"

struct CellSorter;

// Skip departures. The device append counter extends the range after
// open-boundary duplication while the original count sizes the launch.
void launchMomentStayed(ParticleSoADevice* particles,
                        departureArrayElementType* departures,
                        const uint32_t* appended, const grid3DCUDA& grid,
                        cudaMomentType* moments, uint32_t count,
                        cudaStream_t stream);

// Deposit count particles starting at prefix. The caller has already
// accounted for [0, prefix) or cleared the whole buffer for a fresh deposit.
void launchMomentTail(ParticleSoADevice* particles, const grid3DCUDA& grid,
                      cudaMomentType* moments, int prefix, uint32_t count,
                      int blockSize, cudaStream_t stream);

// One warp per guarded cell of a sorted prefix. In the last cell, count
// serves as the end offset and excludes the unsorted tail.
void launchMomentSorted(ParticleSoADevice* particles, const grid3DCUDA& grid,
                        cudaMomentType* moments, const CellSorter& sorter,
                        uint32_t count, cudaStream_t stream);

// Third central moments using the communicated density and three currents.
void launchHeatFlux(ParticleSoADevice* particles, const grid3DCUDA& grid,
                    const cudaMomentType* bulk, cudaMomentType* heatFlux,
                    cudaMomentType qom, cudaMomentType rhoFloor, uint32_t count,
                    cudaStream_t stream);

#endif // MOMENT_KERNEL_CUH
