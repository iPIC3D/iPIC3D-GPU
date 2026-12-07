#include "particleArrayCUDA.cuh"

__global__ void
scatterAoSToSoAKernel(const SpeciesParticle* __restrict__ aosStagingBuf,
                      const KERNEL_CONSTANT ParticleSoADevice pclsArray,
                      uint32_t destOffset, uint32_t count,
                      ParticleIDGenerator particleIDGenerator) {
  const uint32_t tidx = blockIdx.x * blockDim.x + threadIdx.x;
  if (tidx >= count)
    return;
  const uint32_t pidx = destOffset + tidx;
  const SpeciesParticle& pcl = aosStagingBuf[tidx];
  pclsArray.getU()[pidx] = pcl.get_u();
  pclsArray.getV()[pidx] = pcl.get_v();
  pclsArray.getW()[pidx] = pcl.get_w();
  pclsArray.getQ()[pidx] = pcl.get_q();
  pclsArray.getX()[pidx] = pcl.get_x();
  pclsArray.getY()[pidx] = pcl.get_y();
  pclsArray.getZ()[pidx] = pcl.get_z();
  if (pclsArray.tracksParticleID()) {
    const cudaPclType_ID particleID = pcl.get_id();
    pclsArray.getID()[pidx] = particleID != PARTICLE_ID_INVALID
                                  ? particleID
                                  : particleIDGenerator.generateID();
  }
}
