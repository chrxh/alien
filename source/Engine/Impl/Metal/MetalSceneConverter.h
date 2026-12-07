#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include <Data/Descs.h>

#include "MetalSceneBuffers.h"
#include "MetalSceneView.h"

namespace AlienMetal
{
    struct LiveSceneMetadata
    {
        std::vector<std::size_t> creatures;
        std::vector<std::size_t> genomes;
    };

    class MetalSceneConverter
    {
    public:
        struct ObjectMetadata
        {
            struct CellFields
            {
                CellType type = CellType_Base;
                bool hasBounds = false;
                bool hasConstructor = false;
                std::optional<int> minNumCells;
                std::optional<int> maxNumCells;
                std::optional<int> autoTriggerInterval;
            };
            std::unordered_map<uint64_t, CellFields> cells;
            std::unordered_map<uint64_t, float> fluidGlow;
        };

        static SceneBuffers toBuffers(ContentDesc const& description);
        static ObjectMetadata captureObjectMetadata(ContentDesc const& description);
        static LiveSceneMetadata selectLiveMetadata(ContentDesc const& description);
        static ContentDesc getLiveScene(ContentDesc description);
        static ContentDesc getInspectedScene(
            ContentDesc const& cachedDescription,
            ObjectMetadata const& objectMetadata,
            SceneView const& view,
            std::span<std::uint64_t const> energyIds,
            std::span<std::uint64_t const> requestedIds,
            std::optional<std::span<UInt const>> objectIndices = std::nullopt);
        static ContentDesc getSubsetScene(
            ContentDesc const& cachedDescription,
            ObjectMetadata const& objectMetadata,
            SceneView const& view,
            std::span<std::uint64_t const> energyIds,
            std::span<UInt const> objectIndices,
            std::span<std::uint64_t const> selectedEnergyIds);
        // Passing an rvalue transfers storage; callers must discard that source if conversion fails.
        // Captured object metadata reconstructs an empty object cache from complete live planes.
        static ContentDesc updateOwnedScene(
            ContentDesc description,
            SceneView const& view,
            std::span<std::uint64_t const> energyIds,
            bool allowObjectRemoval = false,
            ObjectMetadata const* objectMetadata = nullptr);
        static void updateScene(
            ContentDesc& description,
            std::span<Particle const> particles,
            std::span<Connection const> connections,
            std::span<ParticleProperties const> properties,
            std::span<ObjectEnergy const> objectEnergies,
            std::span<EnergyParticle const> energies,
            std::span<std::uint64_t const> energyIds,
            std::span<CellStateData const> cellStates = {},
            std::span<CreatureStateData const> creatureStates = {},
            std::span<NeuralStateData const> neuralStates = {},
            std::span<SignalCellData const> signalCells = {},
            std::span<SignalEntryData const> signalEntries = {},
            std::span<SensorCellData const> sensorCells = {},
            std::span<MuscleCellData const> muscleCells = {},
            bool allowObjectRemoval = false,
            std::span<GenomeStateData const> genomeStates = {},
            std::span<GenomeNodeTemplate const> genomeNodes = {},
            std::span<NeuralNetworkData const> neuralNetworks = {},
            std::span<GenomeGeneData const> genomeGenes = {},
            std::span<SignalEntryData const> genomeEntries = {},
            std::span<ConstructorNodeData const> genomeConstructors = {});
        static void updateEnergies(
            ContentDesc& description,
            std::span<EnergyParticle const> energies,
            std::span<std::uint64_t const> energyIds,
            bool allowNewParticles = false);
        static void updateObjectEnergies(ContentDesc& description, std::span<ObjectEnergy const> energies, std::span<std::uint64_t const> objectIds);
        static void updateDescription(ContentDesc& description, std::span<Particle const> particles, std::span<std::uint64_t const> objectIds);
        static void updateDescription(
            ContentDesc& description,
            std::span<Particle const> particles,
            std::span<Connection const> connections,
            std::span<std::uint64_t const> objectIds);

    private:
        static void updateObjectEnergiesAtIndices(ContentDesc& description, std::span<ObjectEnergy const> energies, std::span<UInt const> destinations);
        static void updateDescriptionAtIndices(
            ContentDesc& description,
            std::span<Particle const> particles,
            std::span<Connection const> connections,
            std::span<std::uint64_t const> objectIds,
            std::span<UInt const> destinations,
            bool reuseConnectionStorage = false);
    };
}
