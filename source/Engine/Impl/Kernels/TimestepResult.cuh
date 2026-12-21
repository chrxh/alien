#pragma once

#include <cstdint>

// State after a timestep that the host needs between the timesteps
struct TimestepResult
{
    uint64_t numObjects;
    uint64_t objectCapacity;
    uint64_t numEnergyParticles;
    uint64_t energyParticleCapacity;
    uint64_t heapSize;
    uint64_t heapCapacity;
    float externalEnergy;
};
