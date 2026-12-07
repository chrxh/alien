#include "MetalSceneConverter.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include <Engine/Interface/InspectedEntityIds.h>

namespace AlienMetal
{
    ContentDesc MetalSceneConverter::getInspectedScene(
        ContentDesc const& cachedDescription,
        ObjectMetadata const& objectMetadata,
        SceneView const& view,
        std::span<std::uint64_t const> energyIds,
        std::span<std::uint64_t const> requestedIds,
        std::optional<std::span<UInt const>> objectIndices)
    {
        if (requestedIds.empty() || requestedIds.size() > Const::MaxInspectedObjects)
        {
            return {};
        }
        std::unordered_set<UInt64> requested;
        for (auto id : requestedIds)
        {
            if (id == Const::MaxInspectedObjects_Break)
            {
                break;
            }
            requested.insert(id);
        }
        if (requested.empty())
        {
            return {};
        }
        auto count = view.particles.size();
        if (count >= INVALID_INDEX || view.properties.size() != count || view.objectEnergies.size() != count
            || view.cellStates.size() != count || view.neuralStates.size() != count || view.signalCells.size() != count
            || !view.hasCompleteSensorCells() || view.muscleCells.size() != count || !view.hasCompleteNeuralNetworks()
            || view.energies.size() != energyIds.size())
        {
            throw std::invalid_argument("Metal inspection requires complete live scene planes");
        }

        std::vector<UInt> selected;
        if (objectIndices)
        {
            selected.assign(objectIndices->begin(), objectIndices->end());
            for (std::size_t i = 0; i < selected.size(); ++i)
            {
                if (selected.at(i) >= count || (i != 0 && selected.at(i - 1) >= selected.at(i)))
                {
                    throw std::invalid_argument("Metal inspection indices must be valid, unique, and ordered");
                }
            }
        }
        else
        {
            for (std::size_t i = 0; i < count; ++i)
            {
                auto const& particle = view.particles[i];
                if (particle.connectionStart > view.connections.size() || particle.connectionCount > view.connections.size() - particle.connectionStart)
                {
                    throw std::invalid_argument("Metal inspection connection range exceeds live storage");
                }
                bool include = requested.contains(view.objectEnergies[i].id);
                for (UInt j = 0; j < particle.connectionCount; ++j)
                {
                    auto target = view.connections[particle.connectionStart + j].particleIndex;
                    if (target >= count)
                    {
                        throw std::invalid_argument("Metal inspection connection target exceeds live storage");
                    }
                    include |= requested.contains(view.objectEnergies[target].id);
                }
                if (include)
                {
                    selected.push_back(UInt(i));
                }
            }
        }

        std::vector<UInt64> selectedEnergyIds(requested.begin(), requested.end());
        return getSubsetScene(cachedDescription, objectMetadata, view, energyIds, selected, selectedEnergyIds);
    }

    ContentDesc MetalSceneConverter::getSubsetScene(
        ContentDesc const& cachedDescription,
        ObjectMetadata const& objectMetadata,
        SceneView const& view,
        std::span<std::uint64_t const> energyIds,
        std::span<UInt const> selected,
        std::span<std::uint64_t const> requestedEnergyIds)
    {
        auto count = view.particles.size();
        if (count >= INVALID_INDEX || view.properties.size() != count || view.objectEnergies.size() != count
            || view.cellStates.size() != count || view.neuralStates.size() != count || view.signalCells.size() != count
            || !view.hasCompleteSensorCells() || view.muscleCells.size() != count || !view.hasCompleteNeuralNetworks()
            || view.energies.size() != energyIds.size())
        {
            throw std::invalid_argument("Metal subset requires complete live scene planes");
        }
        for (std::size_t i = 0; i < selected.size(); ++i)
        {
            if (selected[i] >= count || (i != 0 && selected[i - 1] >= selected[i]))
            {
                throw std::invalid_argument("Metal subset indices must be valid, unique, and ordered");
            }
        }
        std::unordered_set<UInt64> requested(requestedEnergyIds.begin(), requestedEnergyIds.end());
        std::unordered_set<UInt64> cachedCreatures;
        std::unordered_set<UInt64> cachedGenomes;
        std::unordered_map<UInt64, UInt> creatureIndices;
        std::unordered_map<UInt64, UInt> genomeIndices;
        bool indexMetadata = selected.size() > 64;
        if (indexMetadata)
        {
            for (auto const& creature : cachedDescription._creatures)
            {
                cachedCreatures.insert(creature._id);
            }
            for (auto const& genome : cachedDescription._genomes)
            {
                cachedGenomes.insert(genome._id);
            }
            for (std::size_t i = 0; i < view.creatureStates.size(); ++i)
            {
                creatureIndices.emplace(view.creatureStates[i].id, UInt(i));
            }
            for (std::size_t i = 0; i < view.genomeStates.size(); ++i)
            {
                genomeIndices.emplace(view.genomeStates[i].id, UInt(i));
            }
        }
        auto findLiveIndex = [&](auto states, auto const& indices, UInt64 id) -> UInt
        {
            if (indexMetadata)
            {
                auto found = indices.find(id);
                return found == indices.end() ? UInt(INVALID_INDEX) : found->second;
            }
            auto found = std::ranges::find(states, id, [](auto const& state) { return state.id; });
            return found == states.end() ? UInt(INVALID_INDEX) : UInt(found - states.begin());
        };
        std::vector<UInt> creatureSources;
        std::unordered_set<UInt> neededCreatures;
        for (auto index : selected)
        {
            if (view.properties[index].type != CELL_PARTICLE)
            {
                continue;
            }
            auto creatureIndex = view.cellStates[index].creatureIndex;
            std::unordered_set<UInt> visited;
            while (true)
            {
                if (creatureIndex >= view.creatureStates.size() || !visited.insert(creatureIndex).second)
                {
                    throw std::invalid_argument("Metal inspection requires valid creature ancestry");
                }
                if (!neededCreatures.insert(creatureIndex).second)
                {
                    break;
                }
                creatureSources.push_back(creatureIndex);
                auto const& creature = view.creatureStates[creatureIndex];
                if (indexMetadata ? cachedCreatures.contains(creature.id)
                                  : std::ranges::find(cachedDescription._creatures, creature.id, &CreatureDesc::_id) != cachedDescription._creatures.end())
                {
                    break;
                }
                auto ancestor = findLiveIndex(view.creatureStates, creatureIndices, creature.ancestorId);
                if (ancestor == INVALID_INDEX)
                {
                    throw std::invalid_argument("Metal inspection creature has no cached ancestor");
                }
                creatureIndex = ancestor;
            }
        }
        std::ranges::sort(creatureSources);
        ContentDesc metadata;
        std::unordered_set<UInt64> creatureIds;
        std::vector<UInt64> genomeRoots;
        std::vector<CreatureStateData> creatures;
        std::unordered_map<UInt, UInt> creatureDestinations;
        for (auto index : creatureSources)
        {
            auto const& state = view.creatureStates[index];
            creatureDestinations.emplace(index, UInt(creatures.size()));
            creatures.push_back(state);
            creatureIds.insert(state.id);
            genomeRoots.push_back(state.genomeId);
        }
        for (auto const& creature : cachedDescription._creatures)
        {
            if (creatureIds.contains(creature._id))
            {
                metadata._creatures.push_back(creature);
                genomeRoots.push_back(creature._genomeId);
            }
        }
        std::unordered_set<UInt64> neededGenomes;
        std::vector<UInt> genomeSources;
        for (auto id : genomeRoots)
        {
            std::unordered_set<UInt64> visited;
            while (id != BIOLOGY_NO_CONSTRUCTED_CELL)
            {
                if (!visited.insert(id).second)
                {
                    throw std::invalid_argument("Metal inspection genome ancestry is cyclic");
                }
                if (!neededGenomes.insert(id).second)
                {
                    break;
                }
                auto state = findLiveIndex(view.genomeStates, genomeIndices, id);
                if (state == INVALID_INDEX)
                {
                    if (indexMetadata ? !cachedGenomes.contains(id)
                                      : std::ranges::find(cachedDescription._genomes, id, &GenomeDesc::_id) == cachedDescription._genomes.end())
                    {
                        throw std::invalid_argument("Metal inspection genome has no cached ancestor");
                    }
                    break;
                }
                genomeSources.push_back(state);
                id = view.genomeStates[state].ancestorId;
            }
        }
        for (auto const& genome : cachedDescription._genomes)
        {
            if (neededGenomes.contains(genome._id))
            {
                metadata._genomes.push_back(genome);
            }
        }
        std::ranges::sort(genomeSources);
        std::vector<GenomeStateData> genomes;
        for (auto index : genomeSources)
        {
            genomes.push_back(view.genomeStates[index]);
        }

        std::vector<Particle> particles;
        std::vector<Connection> connections;
        std::vector<ParticleProperties> properties;
        std::vector<ObjectEnergy> objectEnergies;
        std::vector<CellStateData> cells;
        std::vector<NeuralStateData> neuralStates;
        std::vector<NeuralNetworkData> networks;
        std::vector<SignalCellData> signals;
        std::vector<SignalEntryData> entries;
        std::vector<UInt> memoryStarts;
        std::vector<SensorCellData> sensors;
        std::vector<MuscleCellData> muscles;
        std::unordered_map<UInt, UInt> destinations;
        for (std::size_t i = 0; i < selected.size(); ++i)
        {
            destinations.emplace(selected[i], UInt(i));
        }
        for (auto index : selected)
        {
            auto particle = view.particles[index];
            if (particle.connectionStart > view.connections.size() || particle.connectionCount > view.connections.size() - particle.connectionStart)
            {
                throw std::invalid_argument("Metal inspection connection range exceeds live storage");
            }
            auto start = UInt(connections.size());
            float droppedAngle = 0;
            std::unordered_set<UInt> targets;
            for (UInt j = 0; j < particle.connectionCount; ++j)
            {
                auto connection = view.connections[particle.connectionStart + j];
                if (connection.particleIndex >= count || !targets.insert(connection.particleIndex).second
                    || !std::isfinite(connection.distance) || connection.distance < 0
                    || !std::isfinite(connection.angleFromPrevious) || connection.angleFromPrevious < 0)
                {
                    throw std::invalid_argument("Metal inspection contains invalid connection data");
                }
                auto target = destinations.find(connection.particleIndex);
                if (target == destinations.end())
                {
                    droppedAngle += connection.angleFromPrevious;
                    continue;
                }
                connection.particleIndex = target->second;
                connection.angleFromPrevious += droppedAngle;
                droppedAngle = 0;
                connections.push_back(connection);
            }
            if (connections.size() > start)
            {
                connections.at(start).angleFromPrevious += droppedAngle;
            }
            particle.connectionStart = start;
            particle.connectionCount = UInt(connections.size() - start);
            particles.push_back(particle);
            properties.push_back(view.properties[index]);
            objectEnergies.push_back(view.objectEnergies[index]);
            auto cell = view.cellStates[index];
            if (view.properties[index].type == CELL_PARTICLE)
            {
                cell.creatureIndex = creatureDestinations.at(cell.creatureIndex);
            }
            cells.push_back(cell);
            neuralStates.push_back(view.neuralStates[index]);
            networks.push_back(view.getNeuralNetwork(index));
            auto signal = view.signalCells[index];
            if (signal.type == SIGNAL_MEMORY_CELL)
            {
                if (signal.entryStart > view.signalEntries.size() || MEMORY_ENTRY_LIMIT > view.signalEntries.size() - signal.entryStart)
                {
                    throw std::invalid_argument("Metal inspection memory storage exceeds live entries");
                }
                if (entries.size() > UInt(INVALID_INDEX) - UInt(MEMORY_ENTRY_LIMIT))
                {
                    throw std::length_error("Metal inspection memory storage exceeds the index limit");
                }
                memoryStarts.push_back(signal.entryStart);
                auto source = view.signalEntries.subspan(signal.entryStart, MEMORY_ENTRY_LIMIT);
                signal.entryStart = UInt(entries.size());
                entries.insert(entries.end(), source.begin(), source.end());
            }
            signals.push_back(signal);
            sensors.push_back(view.getSensorCell(index));
            muscles.push_back(view.muscleCells[index]);
        }
        std::ranges::sort(memoryStarts);
        for (std::size_t i = 1; i < memoryStarts.size(); ++i)
        {
            if (memoryStarts.at(i) - memoryStarts.at(i - 1) < MEMORY_ENTRY_LIMIT)
            {
                throw std::invalid_argument("Metal inspection memory-cell storage regions overlap");
            }
        }
        std::vector<EnergyParticle> energies;
        std::vector<UInt64> selectedEnergyIds;
        for (std::size_t i = 0; i < energyIds.size(); ++i)
        {
            if (requested.contains(energyIds[i]))
            {
                energies.push_back(view.energies[i]);
                selectedEnergyIds.push_back(energyIds[i]);
            }
        }
        for (auto const& energy : cachedDescription._energies)
        {
            if (requested.contains(energy._id))
            {
                metadata._energies.push_back(energy);
            }
        }
        auto compact = view;
        compact.particles = particles;
        compact.connections = connections;
        compact.properties = properties;
        compact.objectEnergies = objectEnergies;
        compact.energies = energies;
        compact.cellStates = cells;
        compact.creatureStates = creatures;
        compact.neuralStates = neuralStates;
        compact.neuralNetworks = networks;
        compact.neuralNetworkIndices = {};
        compact.signalCells = signals;
        compact.signalEntries = entries;
        compact.sensorCells = sensors;
        compact.sensorCellIndices = {};
        compact.muscleCells = muscles;
        compact.genomeStates = genomes;
        return getLiveScene(updateOwnedScene(std::move(metadata), compact, selectedEnergyIds, true, &objectMetadata));
    }
}
