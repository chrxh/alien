#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>
#include <unordered_set>

#include "MetalBiologyValidation.h"
#include "MetalMuscleValidation.h"
#include "MetalSensorValidation.h"
#include "MetalSignalCellValidation.h"

namespace AlienMetal
{
    inline UInt activeMutationRates(MutationRatesData const& rates)
    {
        for (UInt i = 0; i < 2; ++i)
        {
            if (rates.neurons[i][0] > 0 || rates.connections[i][0] > 0 || rates.cellTypeProperties[i][0] > 0
                || rates.geometry[i][0] > 0 || rates.constructors[i][0] > 0)
            {
                return 1;
            }
        }
        return rates.cellTypeMode > 0 || rates.cellType > 0 || rates.customization > 0 || rates.voidCell > 0
            || std::ranges::any_of(rates.structural, [](float value) { return value > 0; });
    }

    inline UInt maximumAddedGenomeGenes(UInt count, MutationRatesData const& rates)
    {
        return rates.structural[8] > 0 && count < GENOME_MAX_ADDED_GENES ? std::min(count, UInt(GENOME_MAX_ADDED_GENES) - count) : 0u;
    }

    inline std::uint64_t maximumExpandedGenomeGenes(UInt count, MutationRatesData const& rates)
    {
        auto result = std::uint64_t(count) + maximumAddedGenomeGenes(count, rates);
        return rates.structural[9] > 0 ? result * 2 : result;
    }

    inline UInt maximumMutatedGeneNodes(UInt count, MutationRatesData const& rates)
    {
        auto result = std::uint64_t(count);
        if (result < GENOME_MAX_MUTATED_NODES && rates.structural[0] > 0)
        {
            ++result;
        }
        if (result < GENOME_MAX_MUTATED_NODES && rates.structural[1] > 0)
        {
            result = std::min<std::uint64_t>(GENOME_MAX_MUTATED_NODES, result * 2 + 1);
        }
        return UInt(result);
    }

    inline std::uint64_t maximumRepeatedGenomeNodes(
        std::span<UInt const> counts,
        std::span<ConstructorNodeData const> constructors,
        MutationRatesData const& rates,
        std::uint64_t preceding,
        UInt* repeatFactor = nullptr)
    {
        if (repeatFactor != nullptr)
        {
            *repeatFactor = 1;
        }
        if (rates.structural[6] <= 0)
        {
            return preceding;
        }
        std::vector<UInt> factors(counts.size());
        bool finite = false;
        UInt maximumFactor = 1;
        for (auto const& constructor : constructors)
        {
            if (constructor.available != 0 && constructor.geneIndex < counts.size() && constructor.numConcatenations != 0x7fffffffu)
            {
                finite = true;
                auto& factor = factors.at(constructor.geneIndex);
                factor = std::max(factor, constructor.numConcatenations);
                maximumFactor = std::max(maximumFactor, factor);
            }
        }
        bool changeValues = false;
        bool retarget = false;
        bool toggle = false;
        for (auto const& mutation : rates.constructors)
        {
            if (mutation[0] > 0)
            {
                changeValues |= mutation[1] > 0;
                retarget |= mutation[2] > 0;
                toggle |= mutation[3] > 0;
            }
        }
        if (changeValues && (finite || toggle))
        {
            maximumFactor = std::max(maximumFactor, UInt(GENOME_MAX_MUTATED_CONCATENATIONS));
        }
        maximumFactor = std::min(maximumFactor, UInt(GENOME_MAX_MUTATED_NODES));
        if (repeatFactor != nullptr)
        {
            *repeatFactor = maximumFactor;
        }
        std::uint64_t total = 0;
        for (std::size_t i = 0; i < counts.size(); ++i)
        {
            auto factor = factors.at(i);
            if (retarget)
            {
                factor = maximumFactor;
            }
            else if (changeValues && (factor > 0 || (toggle && i == 0)))
            {
                factor = std::max(factor, UInt(GENOME_MAX_MUTATED_CONCATENATIONS));
            }
            factor = std::max(factor, UInt(1));
            auto count = std::uint64_t(maximumMutatedGeneNodes(counts[i], rates));
            if (rates.structural[4] > 0 || rates.structural[5] > 0)
            {
                count = std::max<std::uint64_t>(counts[i], std::min<std::uint64_t>(GENOME_MAX_MUTATED_NODES, preceding));
            }
            total += std::max(count, std::min<std::uint64_t>(GENOME_MAX_MUTATED_NODES, count * factor));
        }
        return std::min(total, preceding * maximumFactor);
    }

    inline bool isValidGenomeState(GenomeStateData const& state)
    {
        auto values = std::bit_cast<std::array<float, 48>>(state.rates);
        if (state.id == BIOLOGY_NO_CONSTRUCTED_CELL || state.applyMetaMutations > 1 || state.resistanceToInjection > 1
            || !std::isfinite(state.frontAngle) || state.activeMutations != activeMutationRates(state.rates)
            || std::ranges::any_of(values, [](float value) { return !std::isfinite(value) || value < 0; }))
        {
            return false;
        }
        for (UInt i = 0; i < 2; ++i)
        {
            if (state.rates.neurons[i][0] > 1 || state.rates.neurons[i][3] > 1 || state.rates.connections[i][0] > 1
                || state.rates.cellTypeProperties[i][0] > 1 || state.rates.cellTypeProperties[i][2] > 1
                || state.rates.geometry[i][0] > 1 || state.rates.geometry[i][2] > 1
                || state.rates.constructors[i][0] > 1 || state.rates.constructors[i][2] > 1 || state.rates.constructors[i][3] > 1)
            {
                return false;
            }
        }
        return state.rates.cellTypeMode <= 1 && state.rates.cellType <= 1 && state.rates.customization <= 1 && state.rates.voidCell <= 1
            && std::ranges::all_of(state.rates.structural, [](float value) { return value <= 1; });
    }

    inline void validateGenomeStates(std::span<GenomeStateData const> states, std::span<ConstructorGeneData const> ranges,
        std::span<GenomeGeneData const> genes, std::span<GenomeNodeTemplate const> nodes, std::span<SignalEntryData const> entries)
    {
        std::uint64_t nextGene = 0;
        std::uint64_t nextNode = 0;
        std::uint64_t nextEntry = 0;
        std::unordered_set<UInt64> ids;
        for (auto const& state : states)
        {
            if (state.ancestorId != BIOLOGY_NO_CONSTRUCTED_CELL && !ids.contains(state.ancestorId))
            {
                throw std::invalid_argument("Metal genome ancestry must refer to an earlier allocation");
            }
            if (!isValidGenomeState(state) || !ids.insert(state.id).second || state.geneStart != nextGene || state.nodeStart != nextNode
                || state.entryStart != nextEntry || nextGene + state.geneCount > genes.size() || genes.size() != ranges.size()
                || nextNode + state.nodeCount > nodes.size() || nextEntry + state.entryCount > entries.size())
            {
                throw std::invalid_argument("Invalid Metal genome metadata or allocation ranges");
            }
            std::uint64_t count = 0;
            for (UInt i = 0; i < state.geneCount; ++i)
            {
                auto const& gene = genes[state.geneStart + i];
                auto const& range = ranges[state.geneStart + i];
                if (gene.genomeStart != state.geneStart || gene.genomeSize != state.geneCount || range.nodeStart != nextNode + count)
                {
                    throw std::invalid_argument("Metal genome metadata does not match its gene or node table");
                }
                count += range.nodeCount;
            }
            if (count != state.nodeCount)
            {
                throw std::invalid_argument("Metal genome metadata node count differs");
            }
            for (UInt i = 0; i < state.nodeCount; ++i)
            {
                auto const& node = nodes[state.nodeStart + i];
                if (node.signal.type == SIGNAL_MEMORY_CELL && (node.signal.entryStart < state.entryStart
                    || std::uint64_t(node.signal.entryStart) + MEMORY_ENTRY_LIMIT > nextEntry + state.entryCount))
                {
                    throw std::invalid_argument("Metal genome memory template exceeds its own entry allocation");
                }
            }
            nextGene += state.geneCount;
            nextNode += state.nodeCount;
            nextEntry += state.entryCount;
        }
        if (nextGene != genes.size() || nextNode != nodes.size() || nextEntry != entries.size())
        {
            throw std::invalid_argument("Metal genome metadata does not cover its allocation tables");
        }
    }

    inline void validateGenomeTemplates(std::span<ConstructorGeneData const> ranges, std::span<ConstructorNodeData const> constructors,
        std::span<GenomeGeneData const> genes, std::span<GenomeNodeTemplate const> nodes, std::span<SignalEntryData const> entries)
    {
        if (genes.empty() && nodes.empty() && entries.empty())
        {
            return;
        }
        if (genes.size() != ranges.size() || nodes.size() != constructors.size() || entries.size() >= INVALID_INDEX)
        {
            throw std::invalid_argument("Metal genome template and constructor tables differ");
        }
        std::vector<SignalCellData> signals;
        std::vector<SensorCellData> sensors;
        std::vector<MuscleCellData> muscles;
        std::uint64_t nextNode = 0;
        for (std::size_t i = 0; i < genes.size(); ++i)
        {
            auto const& gene = genes[i];
            auto const& range = ranges[i];
            if (!std::isfinite(gene.stiffness) || gene.stiffness < 0 || !std::isfinite(gene.connectionDistance) || gene.connectionDistance < 0
                || gene.shape >= GENOME_SHAPE_COUNT || gene.homogeneous > 1 || std::uint64_t(gene.genomeStart) + gene.genomeSize > genes.size()
                || gene.geneIndex >= gene.genomeSize || std::uint64_t(gene.genomeStart) + gene.geneIndex != i
                || range.nodeStart != nextNode || std::uint64_t(range.nodeStart) + range.nodeCount > nodes.size())
            {
                throw std::invalid_argument("Invalid Metal genome template gene or node range");
            }
            if (genes[gene.genomeStart].genomeStart != gene.genomeStart || genes[gene.genomeStart].genomeSize != gene.genomeSize
                || genes[gene.genomeStart].geneIndex != 0)
            {
                throw std::invalid_argument("Inconsistent Metal genome template group");
            }
            if (i != 0)
            {
                auto const& previous = genes[i - 1];
                if ((gene.geneIndex == 0 && std::uint64_t(previous.genomeStart) + previous.genomeSize != i)
                    || (gene.geneIndex != 0 && (previous.genomeStart != gene.genomeStart || previous.genomeSize != gene.genomeSize
                        || previous.geneIndex + 1 != gene.geneIndex)))
                {
                    throw std::invalid_argument("Metal genome template groups overlap or have gaps");
                }
            }
            nextNode += range.nodeCount;
            for (UInt j = 0; j < range.nodeCount; ++j)
            {
                auto const& node = nodes[range.nodeStart + j];
                auto const& cell = node.cell;
                if (!isValidCellState(cell) || cell.state != BIOLOGY_UNDER_CONSTRUCTION || cell.creatureIndex != INVALID_INDEX
                    || cell.activationTime != 0 || cell.lastUpdate != 0 || cell.headUpdateId != 0 || (cell.flags & BIOLOGY_HEAD_CELL) != 0
                    || cell.frontAngle != BIOLOGY_UNSET_FRONT_ANGLE || cell.lastConstructedCellId != BIOLOGY_NO_CONSTRUCTED_CELL
                    || cell.constructorReservedEnergy != 0 || cell.constructorCurrentOffspring != 0 || cell.constructorReady != 0
                    || cell.constructorEnergyNeeded != 0 || cell.constructorOffspringIndex != INVALID_INDEX
                    || cell.nodeIndex != UInt(std::uint16_t(j)) || cell.geneIndex != UInt(std::uint16_t(gene.geneIndex))
                    || node.geneIndex != gene.geneIndex || node.nodeIndex != j || node.color >= COLOR_COUNT
                    || !std::isfinite(node.referenceAngle) || !std::isfinite(node.shapeAngle) || node.shapeConnections > 3
                    || (node.flags & ~(GENOME_FIRST_NODE | GENOME_LAST_NODE | GENOME_RESTART_NODE | GENOME_HOMOGENEOUS_TYPE)) != 0
                    || ((node.flags & GENOME_HOMOGENEOUS_TYPE) != 0) != (gene.homogeneous != 0)
                    || ((node.flags & GENOME_RESTART_NODE) != 0 && (node.flags & GENOME_FIRST_NODE) == 0)
                    || (j == 0 && (node.flags & GENOME_FIRST_NODE) == 0) || (j + 1 == range.nodeCount && (node.flags & GENOME_LAST_NODE) == 0))
                {
                    throw std::invalid_argument("Invalid Metal newborn state or genome node template");
                }
                auto const& constructor = constructors[range.nodeStart + j];
                if (((cell.flags & BIOLOGY_CONSTRUCTOR) != 0) != (constructor.available != 0)
                    || (constructor.available != 0 && (cell.constructorGeneIndex != constructor.geneIndex
                        || cell.constructorNumConcatenations != constructor.numConcatenations || cell.constructorProvideEnergy != constructor.provideEnergy
                        || cell.constructorSeparation != constructor.separation
                        || cell.constructorBranchLimit != (constructor.separation != 0 ? UInt(INVALID_INDEX) : constructor.numBranches))))
                {
                    throw std::invalid_argument("Metal newborn constructor differs from its budget record");
                }
                if (constructor.available != 0)
                {
                    auto validGene = constructor.geneIndex < gene.genomeSize;
                    if (((cell.flags & BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE) != 0) != validGene
                        || (validGene && cell.constructorNodeCount != ranges[gene.genomeStart + constructor.geneIndex].nodeCount))
                    {
                        throw std::invalid_argument("Metal newborn constructor gene cache differs");
                    }
                }
                for (UInt k = 0; k < 3; ++k)
                {
                    if (!std::isfinite(node.requiredAngles1[k]) || !std::isfinite(node.requiredAngles2[k])
                        || (k < node.shapeConnections && (node.requiredNodeIds[k] < 0 || UInt(node.requiredNodeIds[k]) >= range.nodeCount)))
                    {
                        throw std::invalid_argument("Invalid Metal construction shape references");
                    }
                }
                if (std::ranges::any_of(node.network.biases, [](float value) { return !std::isfinite(value); })
                    || std::ranges::any_of(node.network.connectionWeights, [](float value) { return !std::isfinite(value); })
                    || std::ranges::any_of(node.network.activationFunctions, [](UInt value) { return value >= NEURAL_ACTIVATION_COUNT; }))
                {
                    throw std::invalid_argument("Invalid Metal genome neural network");
                }
                signals.push_back(node.signal);
                auto sensor = node.sensor;
                sensor.minNumCells = std::min(sensor.minNumCells, 65535u);
                sensor.maxNumCells = std::min(sensor.maxNumCells, 65535u);
                sensors.push_back(sensor);
                muscles.push_back(node.muscle);
            }
        }
        if (nextNode != nodes.size())
        {
            throw std::invalid_argument("Metal genome templates contain unreachable node records");
        }
        validateSignalCells(signals, entries);
        validateSensorCells(sensors);
        validateMuscleCells(muscles);
    }
}
