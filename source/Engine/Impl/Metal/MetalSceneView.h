#pragma once

#include <span>
#include <stdexcept>

#include "MetalTypes.h"

namespace AlienMetal
{
    struct SceneView
    {
        std::span<Particle const> particles;
        std::span<Connection const> connections;
        std::span<ParticleProperties const> properties;
        std::span<ObjectEnergy const> objectEnergies;
        std::span<EnergyParticle const> energies;
        std::span<CellStateData const> cellStates;
        std::span<CreatureStateData const> creatureStates;
        std::span<NeuralStateData const> neuralStates;
        std::span<SignalCellData const> signalCells;
        std::span<SignalEntryData const> signalEntries;
        std::span<SensorCellData const> sensorCells;
        std::span<MuscleCellData const> muscleCells;
        std::span<GenomeStateData const> genomeStates;
        std::span<GenomeNodeTemplate const> genomeNodes;
        std::span<NeuralNetworkData const> neuralNetworks;
        std::span<UInt const> neuralNetworkIndices;
        std::span<GenomeGeneData const> genomeGenes;
        std::span<SignalEntryData const> genomeEntries;
        std::span<ConstructorNodeData const> genomeConstructors;

        std::span<UInt const> sensorCellIndices;

        bool hasCompleteSensorCells() const
        {
            return sensorCellIndices.empty() ? sensorCells.size() == particles.size()
                                             : sensorCellIndices.size() == particles.size() && !sensorCells.empty();
        }

        SensorCellData const& getSensorCell(std::size_t objectIndex) const
        {
            if (objectIndex >= particles.size() || (!sensorCellIndices.empty() && objectIndex >= sensorCellIndices.size()))
            {
                throw std::invalid_argument("Metal sensor object index exceeds live storage");
            }
            auto index = sensorCellIndices.empty() ? objectIndex : sensorCellIndices[objectIndex];
            if (index >= sensorCells.size())
            {
                throw std::invalid_argument("Metal sensor slot exceeds live storage");
            }
            return sensorCells[index];
        }

        bool hasCompleteNeuralNetworks() const
        {
            return neuralNetworkIndices.empty() ? neuralNetworks.size() == particles.size()
                                               : neuralNetworkIndices.size() == particles.size() && !neuralNetworks.empty();
        }

        NeuralNetworkData const& getNeuralNetwork(std::size_t objectIndex) const
        {
            if (objectIndex >= particles.size() || (!neuralNetworkIndices.empty() && objectIndex >= neuralNetworkIndices.size()))
            {
                throw std::invalid_argument("Metal neural object index exceeds live storage");
            }
            auto index = neuralNetworkIndices.empty() ? objectIndex : neuralNetworkIndices[objectIndex];
            if (index >= neuralNetworks.size())
            {
                throw std::invalid_argument("Metal neural network index exceeds live storage");
            }
            return neuralNetworks[index];
        }
    };
}
