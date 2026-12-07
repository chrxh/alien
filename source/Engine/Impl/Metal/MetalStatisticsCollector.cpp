#include "MetalStatisticsCollector.h"

#include <algorithm>
#include <bit>
#include <map>
#include <unordered_map>
#include <unordered_set>

#include "MetalGenomeStateConverter.h"
#include "MetalStatisticsEnergy.h"

namespace AlienMetal
{
    namespace
    {
        float getEnergy(ObjectDesc const& object)
        {
            if (object.getObjectType() == ObjectType_Solid)
            {
                return object.getSolidRef()._energy;
            }
            if (object.getObjectType() == ObjectType_Fluid)
            {
                return object.getFluidRef()._energy;
            }
            if (object.getObjectType() == ObjectType_FreeCell)
            {
                return object.getFreeCellRef()._energy;
            }
            auto const& cell = object.getCellRef();
            auto energy = cell._usableEnergy + cell._rawEnergy;
            if (cell._constructor)
            {
                energy += cell._constructor->_reservedEnergy;
            }
            if (auto depot = std::get_if<DepotDesc>(&cell._cellType))
            {
                energy += depot->_storedUsableEnergy;
            }
            return energy;
        }

        float meanMutationRate(MutationRatesData const& rates)
        {
            float sum = 0;
            int count = 0;
            auto add = [&](float value)
            {
                sum += value;
                ++count;
            };
            for (int i = 0; i < 2; ++i)
            {
                add(rates.neurons[i][0]);
                add(rates.connections[i][0]);
                add(rates.cellTypeProperties[i][0]);
                add(rates.geometry[i][0]);
                add(rates.constructors[i][0]);
            }
            add(rates.cellTypeMode);
            add(rates.cellType);
            add(rates.customization);
            add(rates.voidCell);
            for (auto probability : rates.structural)
            {
                add(probability);
            }
            return sum / static_cast<float>(count);
        }
    }

    StatisticsEntry MetalStatisticsCollector::collect(ContentDesc const& scene, std::span<LineageEventTotals const> events)
    {
        StatisticsEntry result;
        auto& objects = result.objectStatistics;
        std::unordered_map<uint64_t, CreatureDesc const*> creatures;
        std::unordered_map<uint64_t, GenomeDesc const*> genomes;
        for (auto const& creature : scene._creatures)
        {
            creatures.emplace(creature._id, &creature);
        }
        for (auto const& genome : scene._genomes)
        {
            genomes.emplace(genome._id, &genome);
        }
        std::unordered_set<uint64_t> countedCreatures;
        std::unordered_set<uint64_t> countedGenomes;
        std::map<uint32_t, LineageStatisticsEntry> lineages;
        std::unordered_map<uint32_t, int> maxGenerations;
        for (auto const& object : scene._objects)
        {
            auto energy = getEnergy(object);
            objects.totalInternalEnergy += energy;
            switch (object.getObjectType())
            {
            case ObjectType_Solid:
                ++objects.numSolidObjects;
                break;
            case ObjectType_Fluid:
                ++objects.numFluidObjects;
                break;
            case ObjectType_FreeCell:
                ++objects.numFreeCellObjects;
                break;
            case ObjectType_Cell:
                ++objects.numCellObjects;
                break;
            }
            if (object.getObjectType() != ObjectType_Cell)
            {
                continue;
            }
            auto const& creature = *creatures.at(object.getCellRef()._creatureId);
            auto lineageId = static_cast<uint32_t>(creature._lineageId);
            auto& lineage = lineages[lineageId];
            lineage.lineageId = lineageId;
            lineage.sumCreatureEnergy += energy;
            if (countedCreatures.insert(creature._id).second)
            {
                ++lineage.numCreatures;
                lineage.sumCreatureCells += creature._numCells;
                lineage.sumCreatureGenerations += creature._generation;
            }
            if (lineage.representativeCellId == 0 || creature._generation > maxGenerations[lineageId])
            {
                maxGenerations[lineageId] = creature._generation;
                lineage.representativeCellId = object._id;
            }
            if (countedGenomes.insert(creature._genomeId).second)
            {
                auto const& genome = *genomes.at(creature._genomeId);
                ++lineage.numGenomes;
                lineage.sumMutationRates += meanMutationRate(toMutationRatesData(genome._mutationRates));
                for (auto const& gene : genome._genes)
                {
                    lineage.sumGenomeNodes += gene._nodes.size();
                    for (auto const& node : gene._nodes)
                    {
                        lineage.colorBitset |= 1u << node._color;
                    }
                }
            }
        }
        objects.numEnergyParticles = static_cast<uint32_t>(scene._energies.size());
        for (auto const& energy : scene._energies)
        {
            objects.totalInternalEnergy += energy._energy;
        }
        for (auto const& event : events)
        {
            if (auto it = lineages.find(event.lineageId); it != lineages.end())
            {
                auto& lineage = it->second;
                lineage.numCreatedCreatures += event.numCreatedCreatures;
                lineage.totalMutations += event.totalMutations;
                lineage.totalAttackedEnergy += event.totalAttackedEnergy;
                lineage.totalMuscleActivity += event.totalMuscleActivity;
            }
        }
        for (auto const& [id, lineage] : lineages)
        {
            result.lineageEntries.push_back(lineage);
        }
        return result;
    }

    StatisticsEntry MetalStatisticsCollector::collect(MetalPhysics const& physics, std::span<LineageEventTotals const> events)
    {
        auto scene = physics.getSceneView();
        auto reduced = physics.getStatisticsReadback();
        if (reduced.requiresCpuEnergy)
        {
            return collect(scene, events);
        }
        StatisticsEntry result;
        auto& objects = result.objectStatistics;
        objects.numSolidObjects = reduced.typeCounts.at(SOLID_PARTICLE);
        objects.numFluidObjects = reduced.typeCounts.at(FLUID_PARTICLE);
        objects.numFreeCellObjects = reduced.typeCounts.at(FREE_CELL_PARTICLE);
        objects.numCellObjects = reduced.typeCounts.at(CELL_PARTICLE);
        objects.numEnergyParticles = UInt(scene.energies.size());
        objects.totalInternalEnergy = statisticsEnergyToDouble(reduced.energy);
        struct LineageState
        {
            LineageStatisticsEntry statistics;
            StatisticsEnergy energy{};
            int maxGeneration = 0;
        };
        std::map<UInt, LineageState> lineages;
        std::vector<UInt> living;
        living.reserve(reduced.creatures.size());
        for (std::size_t i = 0; i < reduced.creatures.size(); ++i)
        {
            if (reduced.creatures.at(i).firstObjectIndex != INVALID_INDEX)
            {
                living.push_back(UInt(i));
            }
        }
        std::ranges::sort(living, [&](UInt first, UInt second)
        {
            return reduced.creatures.at(first).firstObjectIndex < reduced.creatures.at(second).firstObjectIndex;
        });
        std::unordered_set<UInt> countedGenomes;
        for (auto index : living)
        {
            auto const& creature = scene.creatureStates[index];
            auto const& compact = reduced.creatures.at(index);
            auto& state = lineages[creature.lineageId];
            auto& lineage = state.statistics;
            lineage.lineageId = creature.lineageId;
            ++lineage.numCreatures;
            lineage.sumCreatureCells += std::bit_cast<int>(creature.numCells);
            auto generation = std::bit_cast<int>(creature.generation);
            lineage.sumCreatureGenerations += generation;
            addStatisticsEnergy(state.energy, compact.energy);
            auto genomeIndex = reduced.creatureGenomeIndices.at(index);
            if (countedGenomes.insert(genomeIndex).second)
            {
                auto const& genome = scene.genomeStates[genomeIndex];
                ++lineage.numGenomes;
                lineage.sumMutationRates += meanMutationRate(genome.rates);
                lineage.sumGenomeNodes += genome.nodeCount;
                lineage.colorBitset |= reduced.genomeColors.at(genomeIndex);
            }
            if (lineage.representativeCellId == 0 || generation > state.maxGeneration)
            {
                state.maxGeneration = generation;
                lineage.representativeCellId = scene.objectEnergies[compact.firstObjectIndex].id;
            }
        }
        if (reduced.hasZeroCellId)
        {
            for (auto& [id, state] : lineages)
            {
                state.statistics.representativeCellId = 0;
                state.maxGeneration = 0;
            }
            for (std::size_t i = 0; i < scene.properties.size(); ++i)
            {
                if (scene.properties[i].type != CELL_PARTICLE)
                {
                    continue;
                }
                auto const& creature = scene.creatureStates[scene.cellStates[i].creatureIndex];
                auto& state = lineages.at(creature.lineageId);
                auto generation = std::bit_cast<int>(creature.generation);
                if (state.statistics.representativeCellId == 0 || generation > state.maxGeneration)
                {
                    state.maxGeneration = generation;
                    state.statistics.representativeCellId = scene.objectEnergies[i].id;
                }
            }
        }
        for (auto const& event : events)
        {
            if (auto found = lineages.find(event.lineageId); found != lineages.end())
            {
                auto& lineage = found->second.statistics;
                lineage.numCreatedCreatures += event.numCreatedCreatures;
                lineage.totalMutations += event.totalMutations;
                lineage.totalAttackedEnergy += event.totalAttackedEnergy;
                lineage.totalMuscleActivity += event.totalMuscleActivity;
            }
        }
        for (auto& [id, state] : lineages)
        {
            state.statistics.sumCreatureEnergy = statisticsEnergyToDouble(state.energy);
            result.lineageEntries.push_back(state.statistics);
        }
        return result;
    }

    StatisticsEntry MetalStatisticsCollector::collect(SceneView const& scene, std::span<LineageEventTotals const> events)
    {
        auto count = scene.objectEnergies.size();
        if (scene.properties.size() != count || scene.cellStates.size() != count || scene.signalCells.size() != count)
        {
            throw std::invalid_argument("Metal statistics require matching live object planes");
        }
        StatisticsEntry result;
        auto& objects = result.objectStatistics;
        std::unordered_map<UInt64, GenomeStateData const*> genomes;
        for (auto const& genome : scene.genomeStates)
        {
            genomes.emplace(genome.id, &genome);
        }
        struct LineageState
        {
            LineageStatisticsEntry statistics;
            int maxGeneration = 0;
        };
        std::vector<LineageState*> creatureLineages(scene.creatureStates.size());
        std::unordered_set<UInt64> countedGenomes;
        std::map<UInt, LineageState> lineages;
        for (std::size_t i = 0; i < count; ++i)
        {
            auto const& property = scene.properties[i];
            auto const& objectEnergy = scene.objectEnergies[i];
            auto energy = objectEnergy.energy;
            switch (property.type)
            {
            case SOLID_PARTICLE:
                ++objects.numSolidObjects;
                break;
            case FLUID_PARTICLE:
                ++objects.numFluidObjects;
                break;
            case FREE_CELL_PARTICLE:
                ++objects.numFreeCellObjects;
                break;
            case CELL_PARTICLE:
                ++objects.numCellObjects;
                energy = objectEnergy.usableEnergy + energy;
                if ((scene.cellStates[i].flags & BIOLOGY_CONSTRUCTOR) != 0)
                {
                    energy += scene.cellStates[i].constructorReservedEnergy;
                }
                if (scene.signalCells[i].type == SIGNAL_DEPOT_CELL)
                {
                    energy += scene.signalCells[i].depotStored;
                }
                break;
            default:
                throw std::invalid_argument("Invalid Metal object type during statistics collection");
            }
            objects.totalInternalEnergy += energy;
            if (property.type != CELL_PARTICLE)
            {
                continue;
            }
            auto creatureIndex = scene.cellStates[i].creatureIndex;
            if (creatureIndex >= scene.creatureStates.size())
            {
                throw std::invalid_argument("Metal statistics require a live creature for each cell");
            }
            auto const& creature = scene.creatureStates[creatureIndex];
            auto generation = std::bit_cast<int>(creature.generation);
            auto& state = creatureLineages.at(creatureIndex);
            if (state == nullptr)
            {
                state = &lineages[creature.lineageId];
                auto& lineage = state->statistics;
                lineage.lineageId = creature.lineageId;
                ++lineage.numCreatures;
                lineage.sumCreatureCells += std::bit_cast<int>(creature.numCells);
                lineage.sumCreatureGenerations += generation;
                if (countedGenomes.insert(creature.genomeId).second)
                {
                    auto const& genome = *genomes.at(creature.genomeId);
                    if (std::uint64_t(genome.nodeStart) + genome.nodeCount > scene.genomeNodes.size())
                    {
                        throw std::invalid_argument("Metal statistics genome nodes exceed live storage");
                    }
                    ++lineage.numGenomes;
                    lineage.sumMutationRates += meanMutationRate(genome.rates);
                    lineage.sumGenomeNodes += genome.nodeCount;
                    for (auto const& node : scene.genomeNodes.subspan(genome.nodeStart, genome.nodeCount))
                    {
                        if (node.color >= COLOR_COUNT)
                        {
                            throw std::invalid_argument("Invalid Metal genome color during statistics collection");
                        }
                        lineage.colorBitset |= 1u << node.color;
                    }
                }
            }
            auto& lineage = state->statistics;
            lineage.sumCreatureEnergy += energy;
            if (lineage.representativeCellId == 0 || generation > state->maxGeneration)
            {
                state->maxGeneration = generation;
                lineage.representativeCellId = objectEnergy.id;
            }
        }
        objects.numEnergyParticles = static_cast<uint32_t>(scene.energies.size());
        for (auto const& energy : scene.energies)
        {
            objects.totalInternalEnergy += energy.energy;
        }
        for (auto const& event : events)
        {
            if (auto it = lineages.find(event.lineageId); it != lineages.end())
            {
                auto& lineage = it->second.statistics;
                lineage.numCreatedCreatures += event.numCreatedCreatures;
                lineage.totalMutations += event.totalMutations;
                lineage.totalAttackedEnergy += event.totalAttackedEnergy;
                lineage.totalMuscleActivity += event.totalMuscleActivity;
            }
        }
        for (auto const& [id, state] : lineages)
        {
            result.lineageEntries.push_back(state.statistics);
        }
        return result;
    }
}
