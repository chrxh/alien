#pragma once

struct SelectionShallowData
{
    int numObjects = 0;
    int numCreatures = 0;
    int numClusterCells = 0;
    int numEnergyParticles = 0;
    int numSpawningPoints = 0;

    float centerPosX = 0;
    float centerPosY = 0;
    float centerVelX = 0;
    float centerVelY = 0;

    float clusterCenterPosX = 0;
    float clusterCenterPosY = 0;
    float clusterCenterVelX = 0;
    float clusterCenterVelY = 0;

    float minPosX = 0;
    float minPosY = 0;
    float maxPosX = 0;
    float maxPosY = 0;
    float clusterMinPosX = 0;
    float clusterMinPosY = 0;
    float clusterMaxPosX = 0;
    float clusterMaxPosY = 0;

    bool compareSizes(SelectionShallowData const& other) const
    {
        return numObjects == other.numObjects && numCreatures == other.numCreatures && numClusterCells == other.numClusterCells
            && numEnergyParticles == other.numEnergyParticles && numSpawningPoints == other.numSpawningPoints;
    }

    bool operator==(SelectionShallowData const& other) const = default;
};
