#pragma once

#include "SimulationData.cuh"

class PointerArrayCompactor
{
public:
    __inline__ __device__ static void init_oneThread(SimulationData& data)
    {
        data.processMemory.reset();
        allocateRemainingEntities(data, data.remainingObjects, data.entities.objects);
        allocateRemainingEntities(data, data.remainingEnergies, data.entities.energies);
        allocateRemainingEntities(data, data.remainingSpawningPoints, data.entities.spawningPoints);
        data.processMemory.reset();
    }

    template <typename Entity>
    __inline__ __device__ static void collectRemainingEntities_block(Array<Entity> const& entities, UnmanagedArray<Entity>& remainingEntities)
    {
        auto partition = calcSystemThreadPartition(entities.getNumEntries());

        __shared__ int numEntities;
        if (0 == threadIdx.x) {
            numEntities = 0;
        }
        __syncthreads();

        for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
            if (entities.at(index) != nullptr) {
                atomicAdd_block(&numEntities, 1);
            }
        }
        __syncthreads();

        __shared__ int startIndex;
        if (0 == threadIdx.x) {
            if (numEntities > 0) {
                startIndex = remainingEntities.tryGetEntries(numEntities);
            }
            numEntities = 0;
        }
        __syncthreads();

        for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
            auto const& entity = entities.at(index);
            if (entity != nullptr) {
                remainingEntities.at(startIndex + atomicAdd_block(&numEntities, 1)) = entity;
            }
        }
        __syncthreads();
    }

    template <typename Entity>
    __inline__ __device__ static void adoptRemainingEntities(Array<Entity>& entities, UnmanagedArray<Entity> const& remainingEntities)
    {
        auto numRemainingEntities = remainingEntities.getNumEntries();
        if (numRemainingEntities == toInt(entities.getNumEntries())) {
            return;
        }
        auto partition = calcSystemThreadPartition(numRemainingEntities);
        for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
            entities.at(index) = remainingEntities.at(index);
        }
    }

    __inline__ __device__ static void adoptNumRemainingEntities_oneThread(SimulationData& data)
    {
        data.entities.objects.setNumEntries(data.remainingObjects.getNumEntries());
        data.entities.energies.setNumEntries(data.remainingEnergies.getNumEntries());
    }

private:
    template <typename Entity>
    __inline__ __device__ static void allocateRemainingEntities(SimulationData& data, UnmanagedArray<Entity>& remainingEntities, Array<Entity> const& entities)
    {
        auto capacity = entities.getCapacity();
        remainingEntities.setMemory(data.processMemory.getTypedSubArray<Entity>(capacity), toInt(capacity));
    }
};
