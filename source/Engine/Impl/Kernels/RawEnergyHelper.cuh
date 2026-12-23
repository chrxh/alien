#pragma once

#include "Entities.cuh"

class RawEnergyHelper
{
public:
    __inline__ __device__ static void clear(Cell& cell);
    __inline__ __device__ static void add(Cell& cell, int color, float energy);
    __inline__ __device__ static void remove(Cell& cell, int color, float energy);
    __inline__ __device__ static void removeFromAllColors(Cell& cell, float energy);
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/

__inline__ __device__ void RawEnergyHelper::clear(Cell& cell)
{
    for (auto& rawEnergy : cell.rawEnergies) {
        rawEnergy = 0.0f;
    }
}

__inline__ __device__ void RawEnergyHelper::add(Cell& cell, int color, float energy)
{
    cell.rawEnergies[calcMod(color, MAX_COLORS)] += energy;
}

__inline__ __device__ void RawEnergyHelper::remove(Cell& cell, int color, float energy)
{
    auto& rawEnergy = cell.rawEnergies[calcMod(color, MAX_COLORS)];
    rawEnergy = max(rawEnergy - energy, 0.0f);
}

__inline__ __device__ void RawEnergyHelper::removeFromAllColors(Cell& cell, float energy)
{
    auto totalRawEnergy = cell.getRawEnergy();
    auto remainingFraction = energy < totalRawEnergy ? 1.0f - energy / totalRawEnergy : 0.0f;
    for (auto& rawEnergy : cell.rawEnergies) {
        rawEnergy *= remainingFraction;
    }
}
