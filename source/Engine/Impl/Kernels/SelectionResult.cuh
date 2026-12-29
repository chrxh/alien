#pragma once

#include <Engine/Interface/SelectionShallowData.h>

#include "Entities.cuh"
#include "WorldGeometry.cuh"

class SelectionResult
{
public:
    __host__ void init()
    {
        CudaMemoryManager::getInstance().acquireMemory(1, _data);
        CHECK_FOR_DEVICE_ERRORS(cudaMemset(_data, 0, sizeof(Data)));
    }

    __host__ void free() { CudaMemoryManager::getInstance().freeMemory(_data); }

    __host__ SelectionShallowData getSelectionShallowData() { return copyToHost(&_data->result); }

    __device__ void reset()
    {
        _data->result.numObjects = 0;
        _data->result.numCreatures = 0;
        _data->result.numClusterCells = 0;
        _data->result.numEnergyParticles = 0;
        _data->result.numSpawningPoints = 0;

        _data->sums.posX = 0;
        _data->sums.posY = 0;
        _data->sums.velX = 0;
        _data->sums.velY = 0;

        _data->clusterSums.posX = 0;
        _data->clusterSums.posY = 0;
        _data->clusterSums.velX = 0;
        _data->clusterSums.velY = 0;

        _data->result.minPosX = Infinity<float>::value;
        _data->result.minPosY = Infinity<float>::value;
        _data->result.maxPosX = -Infinity<float>::value;
        _data->result.maxPosY = -Infinity<float>::value;
        _data->result.clusterMinPosX = Infinity<float>::value;
        _data->result.clusterMinPosY = Infinity<float>::value;
        _data->result.clusterMaxPosX = -Infinity<float>::value;
        _data->result.clusterMaxPosY = -Infinity<float>::value;
    }

    __device__ void collectObject(Object* object, float2 pos)
    {
        if (1 == object->selected) {
            atomicAdd(&_data->result.numObjects, 1);
            atomicAdd(&_data->sums.posX, pos.x);
            atomicAdd(&_data->sums.posY, pos.y);
            atomicAdd(&_data->sums.velX, object->vel.x);
            atomicAdd(&_data->sums.velY, object->vel.y);
            collectBounds(pos);
        }

        atomicAdd(&_data->result.numClusterCells, 1);
        atomicAdd(&_data->clusterSums.posX, pos.x);
        atomicAdd(&_data->clusterSums.posY, pos.y);
        atomicAdd(&_data->clusterSums.velX, object->vel.x);
        atomicAdd(&_data->clusterSums.velY, object->vel.y);
        collectClusterBounds(pos);
    }

    __device__ void collectCreature() { atomicAdd(&_data->result.numCreatures, 1); }

    __device__ void collectParticle(Energy* particle, float2 pos)
    {
        atomicAdd(&_data->result.numEnergyParticles, 1);
        atomicAdd(&_data->sums.posX, pos.x);
        atomicAdd(&_data->sums.posY, pos.y);
        atomicAdd(&_data->sums.velX, particle->vel.x);
        atomicAdd(&_data->sums.velY, particle->vel.y);
        atomicAdd(&_data->clusterSums.posX, pos.x);
        atomicAdd(&_data->clusterSums.posY, pos.y);
        atomicAdd(&_data->clusterSums.velX, particle->vel.x);
        atomicAdd(&_data->clusterSums.velY, particle->vel.y);
        collectBounds(pos);
        collectClusterBounds(pos);
    }

    __device__ void collectSpawningPoint(float2 pos)
    {
        atomicAdd(&_data->result.numSpawningPoints, 1);
        atomicAdd(&_data->sums.posX, pos.x);
        atomicAdd(&_data->sums.posY, pos.y);
        atomicAdd(&_data->clusterSums.posX, pos.x);
        atomicAdd(&_data->clusterSums.posY, pos.y);
        collectBounds(pos);
        collectClusterBounds(pos);
    }

    __device__ void finalize(WorldGeometry const& world, bool mapCorrection)
    {
        auto& result = _data->result;
        auto numEntities = result.numObjects + result.numEnergyParticles + result.numSpawningPoints;
        if (numEntities > 0) {
            result.centerPosX = toFloat(_data->sums.posX) / numEntities;
            result.centerPosY = toFloat(_data->sums.posY) / numEntities;
            result.centerVelX = toFloat(_data->sums.velX) / numEntities;
            result.centerVelY = toFloat(_data->sums.velY) / numEntities;
            if (mapCorrection) {
                auto correctedPos = world.getCorrectedPosition({result.centerPosX, result.centerPosY});
                auto correction = correctedPos - float2{result.centerPosX, result.centerPosY};
                result.centerPosX = correctedPos.x;
                result.centerPosY = correctedPos.y;
                result.minPosX += correction.x;
                result.minPosY += correction.y;
                result.maxPosX += correction.x;
                result.maxPosY += correction.y;
            }
        } else {
            result.centerPosX = 0;
            result.centerPosY = 0;
            result.centerVelX = 0;
            result.centerVelY = 0;
            result.minPosX = 0;
            result.minPosY = 0;
            result.maxPosX = 0;
            result.maxPosY = 0;
        }

        auto numExtEntities = result.numClusterCells + result.numEnergyParticles + result.numSpawningPoints;
        if (numExtEntities > 0) {
            result.clusterCenterPosX = toFloat(_data->clusterSums.posX) / numExtEntities;
            result.clusterCenterPosY = toFloat(_data->clusterSums.posY) / numExtEntities;
            result.clusterCenterVelX = toFloat(_data->clusterSums.velX) / numExtEntities;
            result.clusterCenterVelY = toFloat(_data->clusterSums.velY) / numExtEntities;
            if (mapCorrection) {
                auto correctedPos = world.getCorrectedPosition({result.clusterCenterPosX, result.clusterCenterPosY});
                auto correction = correctedPos - float2{result.clusterCenterPosX, result.clusterCenterPosY};
                result.clusterCenterPosX = correctedPos.x;
                result.clusterCenterPosY = correctedPos.y;
                result.clusterMinPosX += correction.x;
                result.clusterMinPosY += correction.y;
                result.clusterMaxPosX += correction.x;
                result.clusterMaxPosY += correction.y;
            }
        } else {
            result.clusterCenterPosX = 0;
            result.clusterCenterPosY = 0;
            result.clusterCenterVelX = 0;
            result.clusterCenterVelY = 0;
            result.clusterMinPosX = 0;
            result.clusterMinPosY = 0;
            result.clusterMaxPosX = 0;
            result.clusterMaxPosY = 0;
        }
    }

private:
    __device__ void collectBounds(float2 const& pos)
    {
        alienAtomicMin(&_data->result.minPosX, pos.x);
        alienAtomicMin(&_data->result.minPosY, pos.y);
        alienAtomicMax(&_data->result.maxPosX, pos.x);
        alienAtomicMax(&_data->result.maxPosY, pos.y);
    }

    __device__ void collectClusterBounds(float2 const& pos)
    {
        alienAtomicMin(&_data->result.clusterMinPosX, pos.x);
        alienAtomicMin(&_data->result.clusterMinPosY, pos.y);
        alienAtomicMax(&_data->result.clusterMaxPosX, pos.x);
        alienAtomicMax(&_data->result.clusterMaxPosY, pos.y);
    }

    struct Sums
    {
        AtomicSum<20> posX;
        AtomicSum<20> posY;
        AtomicSum<32> velX;
        AtomicSum<32> velY;
    };
    struct Data
    {
        SelectionShallowData result;
        Sums sums;
        Sums clusterSums;
    };
    Data* _data;
};