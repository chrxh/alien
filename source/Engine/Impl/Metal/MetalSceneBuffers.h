#pragma once

#include <cstdint>
#include <vector>

#include "MetalTypes.h"
#include "MetalUploadAllocator.h"

namespace AlienMetal
{
    struct SceneBuffers
    {
        UploadVector<Particle> particles;
        UploadVector<Connection> connections;
        UploadVector<ParticleProperties> properties;
        std::vector<std::uint64_t> objectIds;
        UploadVector<EnergyParticle> energies;
        std::vector<std::uint64_t> energyIds;
        UploadVector<ObjectEnergy> objectEnergies;
        UploadVector<CellStateData> cellStates;
        std::vector<CreatureStateData> creatureStates;
        std::vector<UInt> geneNodeCounts;
        std::vector<ConstructorGeneData> constructorGenes;
        std::vector<ConstructorNodeData> constructorNodes;
        std::vector<GenomeGeneData> genomeGenes;
        std::vector<GenomeNodeTemplate> genomeNodes;
        std::vector<SignalEntryData> genomeEntries;
        std::vector<GenomeStateData> genomeStates;
        UploadVector<NeuralNetworkData> neuralNetworks;
        UploadVector<NeuralStateData> neuralStates;
        UploadVector<SignalCellData> signalCells;
        std::vector<SignalEntryData> signalEntries;
        UploadVector<SensorCellData> sensorCells;
        UploadVector<MuscleCellData> muscleCells;
        std::uint64_t nextEntityId = 1;
    };

}
