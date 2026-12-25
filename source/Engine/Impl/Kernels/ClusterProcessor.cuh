#pragma once

#include "ParameterCalculator.cuh"
#include "Physics.cuh"

class ClusterProcessor
{
public:
    __device__ __inline__ static void initClusterData(SimulationData& data);
    __device__ __inline__ static void findClusterIteration(SimulationData& data);
    __device__ __inline__ static void findClusterBoundaries(SimulationData& data);
    __device__ __inline__ static void accumulateClusterPosAndVel(SimulationData& data);
    __device__ __inline__ static void accumulateClusterAngularProp(SimulationData& data);
    __device__ __inline__ static void applyClusterData(SimulationData& data);

private:
    __device__ __inline__ static bool isSolid(SimulationData& data, int objectIndex);
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/

__device__ __inline__ bool ClusterProcessor::isSolid(SimulationData& data, int objectIndex)
{
#ifdef USE_WEBGPU
    // Loads of the entities are slower in kernels with atomic operations on them
    return objectIndex < data.objectGrid.getNumObjects() && data.objectGrid.getRecords()[objectIndex].type == ObjectType_Solid;
#else
    return data.entities.objects.at(objectIndex)->type == ObjectType_Solid;
#endif
}

__device__ __inline__ void ClusterProcessor::initClusterData(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        if (!isSolid(data, index)) {
            continue;
        }
        auto& object = objects.at(index);
        object->typeData.solid.clusterIndex = index;
        object->typeData.solid.clusterBoundaries = 0;
        object->typeData.solid.clusterPos = {};
        object->typeData.solid.clusterVel = {};
        object->typeData.solid.clusterAngularMass = 0;
        object->typeData.solid.clusterAngularMomentum = 0;
        object->typeData.solid.numCellsInCluster = 0;
    }
}

__device__ __inline__ void ClusterProcessor::findClusterIteration(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        if (!isSolid(data, index)) {
            continue;
        }
        auto currentObject = objects.at(index);

        // Heuristics to cover connected cells
        for (int i = 0; i < 30; ++i) {
            bool found = false;
            for (int j = 0; j < currentObject->numConnections; ++j) {
                auto candidateObject = currentObject->connections[j].object;
                if (candidateObject->type != ObjectType_Solid) {
                    continue;
                }
                auto cellTag = currentObject->typeData.solid.clusterIndex;
                auto origTag = atomicMin(&candidateObject->typeData.solid.clusterIndex, cellTag);
                if (cellTag < origTag) {
                    currentObject = candidateObject;
                    found = true;
                    break;
                }
            }
            if (!found) {
                break;
            }
        }
    }
}

__device__ __inline__ void ClusterProcessor::findClusterBoundaries(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        if (!isSolid(data, index)) {
            continue;
        }
        auto object = objects.at(index);
        auto cluster = objects.at(object->typeData.solid.clusterIndex);
        if (object->pos.x < data.world.getSize().x / 3) {
            atomicOr(&cluster->typeData.solid.clusterBoundaries, 1);
        }
        if (object->pos.y < data.world.getSize().y / 3) {
            atomicOr(&cluster->typeData.solid.clusterBoundaries, 2);
        }
    }
}

__device__ __inline__ void ClusterProcessor::accumulateClusterPosAndVel(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        if (!isSolid(data, index)) {
            continue;
        }
        auto object = objects.at(index);
        auto cluster = objects.at(object->typeData.solid.clusterIndex);
        atomicAdd(&cluster->typeData.solid.clusterVel.x, object->vel.x);
        atomicAdd(&cluster->typeData.solid.clusterVel.y, object->vel.y);

        // Topology correction
        auto cellPos = object->pos;
        if ((cluster->typeData.solid.clusterBoundaries & 1) == 1 && cellPos.x > data.world.getSize().x * 2 / 3) {
            cellPos.x -= data.world.getSize().x;
        }
        if ((cluster->typeData.solid.clusterBoundaries & 2) == 2 && cellPos.y > data.world.getSize().y * 2 / 3) {
            cellPos.y -= data.world.getSize().y;
        }

        atomicAdd(&cluster->typeData.solid.clusterPos.x, cellPos.x);
        atomicAdd(&cluster->typeData.solid.clusterPos.y, cellPos.y);

        atomicAdd(&cluster->typeData.solid.numCellsInCluster, 1);
    }
}

__device__ __inline__ void ClusterProcessor::accumulateClusterAngularProp(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        if (!isSolid(data, index)) {
            continue;
        }
        auto object = objects.at(index);
        auto cluster = objects.at(object->typeData.solid.clusterIndex);
        auto clusterVel = cluster->typeData.solid.clusterVel / cluster->typeData.solid.numCellsInCluster;
        auto clusterPos = cluster->typeData.solid.clusterPos / cluster->typeData.solid.numCellsInCluster;

        // Topology correction
        auto cellPos = object->pos;
        if ((cluster->typeData.solid.clusterBoundaries & 1) == 1 && cellPos.x > data.world.getSize().x * 2 / 3) {
            cellPos.x -= data.world.getSize().x;
        }
        if ((cluster->typeData.solid.clusterBoundaries & 2) == 2 && cellPos.y > data.world.getSize().y * 2 / 3) {
            cellPos.y -= data.world.getSize().y;
        }
        auto r = cellPos - clusterPos;

        auto angularMass = Math::lengthSquared(r);
        auto angularMomentum = Physics::angularMomentum(r, object->vel - clusterVel);
        atomicAdd(&cluster->typeData.solid.clusterAngularMass, angularMass);
        atomicAdd(&cluster->typeData.solid.clusterAngularMomentum, angularMomentum);
    }
}

__device__ __inline__ void ClusterProcessor::applyClusterData(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        if (!isSolid(data, index)) {
            continue;
        }
        auto object = objects.at(index);
        auto cluster = objects.at(object->typeData.solid.clusterIndex);
        auto clusterPos = cluster->typeData.solid.clusterPos / cluster->typeData.solid.numCellsInCluster;
        auto clusterVel = cluster->typeData.solid.clusterVel / cluster->typeData.solid.numCellsInCluster;

        auto cellPos = object->pos;
        if ((cluster->typeData.solid.clusterBoundaries & 1) == 1 && cellPos.x > data.world.getSize().x * 2 / 3) {
            cellPos.x -= data.world.getSize().x;
        }
        if ((cluster->typeData.solid.clusterBoundaries & 2) == 2 && cellPos.y > data.world.getSize().y * 2 / 3) {
            cellPos.y -= data.world.getSize().y;
        }
        auto r = cellPos - clusterPos;

        auto angularVel = Physics::angularVelocity(cluster->typeData.solid.clusterAngularMomentum, cluster->typeData.solid.clusterAngularMass);

        auto rigidity = ParameterCalculator::calcParameter(cudaSimulationParameters.rigidity, data, object->pos) * object->stiffness * object->stiffness;
        object->vel = object->vel * (1.0f - rigidity) + Physics::tangentialVelocity(r, clusterVel, angularVel) * rigidity;
    }
}
