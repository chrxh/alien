#pragma once

#include <Data/CellTypeConstants.h>

#include "ConstantMemory.cuh"
#include "RawEnergyHelper.cuh"
#include "SimulationData.cuh"
#include "SimulationStatistics.cuh"

class DigestorProcessor
{
public:
    __inline__ __device__ static void process(SimulationData& data, SimulationStatistics& result);

private:
    __inline__ __device__ static void processCell(SimulationData& data, SimulationStatistics& statistics, Object* object);
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/

__device__ __inline__ void DigestorProcessor::process(SimulationData& data, SimulationStatistics& result)
{
    auto& operations = data.cellTypeOperations[CellType_Digestor];
    auto partition = calcSystemThreadPartition(operations.getNumEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; i += partition.step) {
        processCell(data, result, operations.at(i).object);
    }
}

__device__ __inline__ void DigestorProcessor::processCell(SimulationData& data, SimulationStatistics& statistics, Object* object)
{
    auto& cell = object->typeData.cell;
    auto maxConvertedEnergy = (1.0f - cell.cellTypeData.digestor.rawEnergyConductivity) * cudaSimulationParameters.maxRawEnergyConversion.value[object->color]
        * TIMESTEPS_PER_CELL_FUNCTION;
    auto convertedEnergy = min(cell.getRawEnergy(), maxConvertedEnergy);

    RawEnergyHelper::removeFromAllColors(cell, convertedEnergy);
    cell.usableEnergy += convertedEnergy;
}
