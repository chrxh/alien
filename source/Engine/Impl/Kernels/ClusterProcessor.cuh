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
    __device__ __inline__ static bool isElasticSolid(SimulationData& data, int objectIndex);
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/

__device__ __inline__ bool ClusterProcessor::isElasticSolid(SimulationData& data, int objectIndex)
{
    // The compact copies in the grid are faster to read than the objects. Objects created in the current timestep are not contained and never elastic solids.
    return objectIndex < data.objectGrid.getNumObjects() && data.objectGrid.getRecords()[objectIndex].type == ObjectType_ElasticSolid;
}

__device__ __inline__ void ClusterProcessor::initClusterData(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        if (!isElasticSolid(data, index)) {
            continue;
        }
        auto& object = objects.at(index);
        object->typeData.elasticSolid.clusterIndex = index;
        object->typeData.elasticSolid.clusterBoundaries = 0;
        object->typeData.elasticSolid.clusterPos = {};
        object->typeData.elasticSolid.clusterVel = {};
        object->typeData.elasticSolid.clusterAngularMass = 0;
        object->typeData.elasticSolid.clusterAngularMomentum = 0;
        object->typeData.elasticSolid.numCellsInCluster = 0;
    }
}

__device__ __inline__ void ClusterProcessor::findClusterIteration(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        if (!isElasticSolid(data, index)) {
            continue;
        }
        auto currentObject = objects.at(index);

        // Heuristics to cover connected cells
        for (int i = 0; i < 30; ++i) {
            bool found = false;
            for (int j = 0; j < currentObject->numConnections; ++j) {
                auto candidateObject = currentObject->connections[j].object;
                if (candidateObject->type != ObjectType_ElasticSolid) {
                    continue;
                }
                auto cellTag = currentObject->typeData.elasticSolid.clusterIndex;
                auto origTag = atomicMin(&candidateObject->typeData.elasticSolid.clusterIndex, cellTag);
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
        if (!isElasticSolid(data, index)) {
            continue;
        }
        auto object = objects.at(index);
        auto cluster = objects.at(object->typeData.elasticSolid.clusterIndex);
        if (object->pos.x < data.world.getSize().x / 3) {
            atomicOr(&cluster->typeData.elasticSolid.clusterBoundaries, 1);
        }
        if (object->pos.y < data.world.getSize().y / 3) {
            atomicOr(&cluster->typeData.elasticSolid.clusterBoundaries, 2);
        }
    }
}

__device__ __inline__ void ClusterProcessor::accumulateClusterPosAndVel(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        if (!isElasticSolid(data, index)) {
            continue;
        }
        auto object = objects.at(index);
        auto cluster = objects.at(object->typeData.elasticSolid.clusterIndex);
        atomicAdd(&cluster->typeData.elasticSolid.clusterVel.x, object->vel.x);
        atomicAdd(&cluster->typeData.elasticSolid.clusterVel.y, object->vel.y);

        // Topology correction
        auto cellPos = object->pos;
        if ((cluster->typeData.elasticSolid.clusterBoundaries & 1) == 1 && cellPos.x > data.world.getSize().x * 2 / 3) {
            cellPos.x -= data.world.getSize().x;
        }
        if ((cluster->typeData.elasticSolid.clusterBoundaries & 2) == 2 && cellPos.y > data.world.getSize().y * 2 / 3) {
            cellPos.y -= data.world.getSize().y;
        }

        atomicAdd(&cluster->typeData.elasticSolid.clusterPos.x, cellPos.x);
        atomicAdd(&cluster->typeData.elasticSolid.clusterPos.y, cellPos.y);

        atomicAdd(&cluster->typeData.elasticSolid.numCellsInCluster, 1);
    }
}

__device__ __inline__ void ClusterProcessor::accumulateClusterAngularProp(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        if (!isElasticSolid(data, index)) {
            continue;
        }
        auto object = objects.at(index);
        auto cluster = objects.at(object->typeData.elasticSolid.clusterIndex);
        auto clusterVel = cluster->typeData.elasticSolid.clusterVel / cluster->typeData.elasticSolid.numCellsInCluster;
        auto clusterPos = cluster->typeData.elasticSolid.clusterPos / cluster->typeData.elasticSolid.numCellsInCluster;

        // Topology correction
        auto cellPos = object->pos;
        if ((cluster->typeData.elasticSolid.clusterBoundaries & 1) == 1 && cellPos.x > data.world.getSize().x * 2 / 3) {
            cellPos.x -= data.world.getSize().x;
        }
        if ((cluster->typeData.elasticSolid.clusterBoundaries & 2) == 2 && cellPos.y > data.world.getSize().y * 2 / 3) {
            cellPos.y -= data.world.getSize().y;
        }
        auto r = cellPos - clusterPos;

        auto angularMass = Math::lengthSquared(r);
        auto angularMomentum = Physics::angularMomentum(r, object->vel - clusterVel);
        atomicAdd(&cluster->typeData.elasticSolid.clusterAngularMass, angularMass);
        atomicAdd(&cluster->typeData.elasticSolid.clusterAngularMomentum, angularMomentum);
    }
}

__device__ __inline__ void ClusterProcessor::applyClusterData(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        if (!isElasticSolid(data, index)) {
            continue;
        }
        auto object = objects.at(index);
        auto cluster = objects.at(object->typeData.elasticSolid.clusterIndex);
        auto clusterPos = cluster->typeData.elasticSolid.clusterPos / cluster->typeData.elasticSolid.numCellsInCluster;
        auto clusterVel = cluster->typeData.elasticSolid.clusterVel / cluster->typeData.elasticSolid.numCellsInCluster;

        auto cellPos = object->pos;
        if ((cluster->typeData.elasticSolid.clusterBoundaries & 1) == 1 && cellPos.x > data.world.getSize().x * 2 / 3) {
            cellPos.x -= data.world.getSize().x;
        }
        if ((cluster->typeData.elasticSolid.clusterBoundaries & 2) == 2 && cellPos.y > data.world.getSize().y * 2 / 3) {
            cellPos.y -= data.world.getSize().y;
        }
        auto r = cellPos - clusterPos;

        auto angularVel = Physics::angularVelocity(cluster->typeData.elasticSolid.clusterAngularMomentum, cluster->typeData.elasticSolid.clusterAngularMass);

        auto rigidity = ParameterCalculator::calcParameter(cudaSimulationParameters.rigidity, data, object->pos) * object->stiffness * object->stiffness;
        object->vel = object->vel * (1.0f - rigidity) + Physics::tangentialVelocity(r, clusterVel, angularVel) * rigidity;
    }
}
