#pragma once

#include "SimulationData.cuh"

// Many sensors may detect the same creature at the same time. Therefore the detections of a timestep are not stored in the creatures but in a hash
// table, which needs no locks: data.firstSensorDetections contains the first detection for each hash value, the others are linked.
class SensorDetectionHelper
{
public:
    __device__ __inline__ static void clear(SimulationData& data);

    // The index must be used only once per timestep. Detections beyond the available memory are ignored.
    __device__ __inline__ static void add(SimulationData& data, int index, Creature* creature, Creature* detectingCreature, uint16_t restrictToColors);

    __device__ __inline__ static bool isDetected(SimulationData& data, Creature* creature, Creature* detectingCreature, int color);

private:
    __device__ __inline__ static uint16_t getCreatureIdPart(Creature* creature);
    __device__ __inline__ static int& getFirstIndex(SimulationData& data, Creature* creature, uint16_t detectingCreatureIdPart);
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/

__device__ __inline__ void SensorDetectionHelper::clear(SimulationData& data)
{
    auto partition = calcSystemThreadPartition(data.firstSensorDetections.getSize());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        data.firstSensorDetections.at(index) = -1;
    }
}

__device__ __inline__ void
SensorDetectionHelper::add(SimulationData& data, int index, Creature* creature, Creature* detectingCreature, uint16_t restrictToColors)
{
    if (index >= data.sensorDetections.getSize()) {
        return;
    }
    auto creatureIdPart = getCreatureIdPart(detectingCreature);
    auto nextIndex = atomicExch(&getFirstIndex(data, creature, creatureIdPart), index);
    data.sensorDetections.at(index) = SensorDetection{creature, creatureIdPart, restrictToColors, nextIndex};
}

__device__ __inline__ bool SensorDetectionHelper::isDetected(SimulationData& data, Creature* creature, Creature* detectingCreature, int color)
{
    auto creatureIdPart = getCreatureIdPart(detectingCreature);
    for (int index = getFirstIndex(data, creature, creatureIdPart); index != -1;) {
        auto const& detection = data.sensorDetections.at(index);
        if (detection.creature == creature && detection.detectingCreatureIdPart == creatureIdPart && ((detection.restrictToColors >> color) & 1)) {
            return true;
        }
        index = detection.nextDetectionIndex;
    }
    return false;
}

__device__ __inline__ uint16_t SensorDetectionHelper::getCreatureIdPart(Creature* creature)
{
    return static_cast<uint16_t>(creature->id & 0xffff);
}

__device__ __inline__ int& SensorDetectionHelper::getFirstIndex(SimulationData& data, Creature* creature, uint16_t detectingCreatureIdPart)
{
    auto hash = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(creature) / GpuMemoryAlignmentBytes) * 2654435761u;
    hash = (hash ^ (hash >> 15) ^ detectingCreatureIdPart) * 2246822519u;
    hash ^= hash >> 13;
    return data.firstSensorDetections.at(toInt(hash % static_cast<uint32_t>(data.firstSensorDetections.getSize())));
}
