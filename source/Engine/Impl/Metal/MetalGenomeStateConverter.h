#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <charconv>
#include <span>

#include <Data/Descs.h>

#include "MetalTypes.h"
#include "MetalGenomePropertyConverter.h"
#include "MetalGenomeValidation.h"
#include "MetalCellFunctionConverter.h"

namespace AlienMetal
{
    inline CellTypeGenomeDesc defaultGenomeCellType(UInt type)
    {
        switch (type)
        {
        case CellType_Base: return BaseGenomeDesc();
        case CellType_Depot: return DepotGenomeDesc();
        case CellType_Sensor: return SensorGenomeDesc();
        case CellType_Generator: return GeneratorGenomeDesc();
        case CellType_Attacker: return AttackerGenomeDesc();
        case CellType_Injector: return InjectorGenomeDesc();
        case CellType_Muscle: return MuscleGenomeDesc();
        case CellType_Defender: return DefenderGenomeDesc();
        case CellType_Reconnector: return ReconnectorGenomeDesc();
        case CellType_Detonator: return DetonatorGenomeDesc();
        case CellType_Digestor: return DigestorGenomeDesc();
        case CellType_Memory: return MemoryGenomeDesc();
        case CellType_Communicator: return CommunicatorGenomeDesc();
        case CellType_Void: return VoidGenomeDesc();
        default: throw std::invalid_argument("Invalid Metal default genome cell type");
        }
    }

    template <typename Descriptor, typename... Modes>
    inline void applyGenomeMode(Descriptor& descriptor, UInt mode, bool allowed, Modes... defaults)
    {
        std::array<decltype(descriptor._mode), sizeof...(Modes)> values{defaults...};
        if (mode >= values.size())
        {
            throw std::invalid_argument("Invalid Metal genome cell mode");
        }
        if (mode != UInt(descriptor.getMode()))
        {
            if (!allowed)
            {
                throw std::invalid_argument("Metal genome cell mode changed without an enabled mutation");
            }
            descriptor._mode = values.at(mode);
        }
    }

    inline void applyGenomeCellMode(CellTypeGenomeDesc& cell, GenomeNodeTemplate const& node, bool allowed)
    {
        std::visit(
            [&](auto& descriptor)
            {
                using Type = std::decay_t<decltype(descriptor)>;
                if constexpr (std::is_same_v<Type, SensorGenomeDesc>)
                {
                    applyGenomeMode(
                        descriptor,
                        node.sensor.mode,
                        allowed,
                        DetectEnergyGenomeDesc(),
                        DetectSolidGenomeDesc(),
                        DetectFreeCellGenomeDesc(),
                        DetectCreatureGenomeDesc());
                }
                else if constexpr (std::is_same_v<Type, GeneratorGenomeDesc>)
                {
                    applyGenomeMode(descriptor, node.signal.mode, allowed, SquareSignalGenomeDesc(), SawtoothSignalGenomeDesc());
                }
                else if constexpr (std::is_same_v<Type, AttackerGenomeDesc>)
                {
                    applyGenomeMode(descriptor, node.signal.mode, allowed, AttackFreeCellGenomeDesc(), AttackCreatureGenomeDesc());
                }
                else if constexpr (std::is_same_v<Type, MuscleGenomeDesc>)
                {
                    applyGenomeMode(
                        descriptor,
                        node.muscle.mode,
                        allowed,
                        AutoBendingGenomeDesc(),
                        ManualBendingGenomeDesc(),
                        AngleBendingGenomeDesc(),
                        AutoCrawlingGenomeDesc(),
                        ManualCrawlingGenomeDesc(),
                        DirectMovementGenomeDesc());
                }
                else if constexpr (std::is_same_v<Type, DefenderGenomeDesc>)
                {
                    if (node.signal.mode >= DefenderMode_Count || (node.signal.mode != UInt(descriptor._mode) && !allowed))
                    {
                        throw std::invalid_argument("Invalid Metal genome defender mode change");
                    }
                    descriptor._mode = DefenderMode(node.signal.mode);
                }
                else if constexpr (std::is_same_v<Type, ReconnectorGenomeDesc>)
                {
                    applyGenomeMode(
                        descriptor, node.signal.mode, allowed, ReconnectSolidGenomeDesc(), ReconnectFreeCellGenomeDesc(), ReconnectCreatureGenomeDesc());
                }
                else if constexpr (std::is_same_v<Type, MemoryGenomeDesc>)
                {
                    applyGenomeMode(
                        descriptor,
                        node.signal.mode,
                        allowed,
                        SignalDelayGenomeDesc(),
                        SignalRecorderGenomeDesc(),
                        SignalStorageGenomeDesc(),
                        SignalIntegratorGenomeDesc());
                }
                else if constexpr (std::is_same_v<Type, CommunicatorGenomeDesc>)
                {
                    applyGenomeMode(descriptor, node.signal.mode, allowed, SenderGenomeDesc(), ReceiverGenomeDesc());
                }
            },
            cell);
    }

    template <typename Rates, typename Transfer>
    inline void transferMutationRates(Rates& descriptor, MutationRatesData& data, Transfer transfer)
    {
        for (UInt i = 0; i < 2; ++i)
        {
            auto& neurons = descriptor._neuronMutations.at(i);
            transfer(neurons._nodeProbability, data.neurons[i][0]);
            transfer(neurons._weightChangeSigma, data.neurons[i][1]);
            transfer(neurons._biasChangeSigma, data.neurons[i][2]);
            transfer(neurons._actfnChangeProbability, data.neurons[i][3]);
            auto& connections = descriptor._connectionMutations.at(i);
            transfer(connections._nodeProbability, data.connections[i][0]);
            transfer(connections._valueChangeSigma, data.connections[i][1]);
            auto& properties = descriptor._cellTypePropertiesMutations.at(i);
            transfer(properties._nodeProbability, data.cellTypeProperties[i][0]);
            transfer(properties._valueChangeSigma, data.cellTypeProperties[i][1]);
            transfer(properties._enumChangeProbability, data.cellTypeProperties[i][2]);
            auto& geometry = descriptor._geometryMutations.at(i);
            transfer(geometry._geneProbability, data.geometry[i][0]);
            transfer(geometry._valueChangeSigma, data.geometry[i][1]);
            transfer(geometry._enumChangeProbability, data.geometry[i][2]);
            auto& constructors = descriptor._constructorMutations.at(i);
            transfer(constructors._nodeProbability, data.constructors[i][0]);
            transfer(constructors._valueChangeSigma, data.constructors[i][1]);
            transfer(constructors._enumChangeProbability, data.constructors[i][2]);
            transfer(constructors._constructorToggleProbability, data.constructors[i][3]);
        }
        transfer(descriptor._cellTypeModeMutation._nodeProbability, data.cellTypeMode);
        transfer(descriptor._cellTypeMutation._nodeProbability, data.cellType);
        transfer(descriptor._customizationMutation._genomeProbability, data.customization);
        transfer(descriptor._voidMutation._nodeProbability, data.voidCell);
        transfer(descriptor._extendGeneMutation._geneProbability, data.structural[0]);
        transfer(descriptor._addNodeMutation._nodeProbability, data.structural[1]);
        transfer(descriptor._trimGeneMutation._geneProbability, data.structural[2]);
        transfer(descriptor._deleteNodeMutation._nodeProbability, data.structural[3]);
        transfer(descriptor._copyNodeSectionMutation._geneProbability, data.structural[4]);
        transfer(descriptor._moveNodeSectionMutation._geneProbability, data.structural[5]);
        transfer(descriptor._rollOutGeneMutation._geneProbability, data.structural[6]);
        transfer(descriptor._compactGeneMutation._geneProbability, data.structural[7]);
        transfer(descriptor._addGeneMutation._geneProbability, data.structural[8]);
        transfer(descriptor._duplicateGeneMutation._geneProbability, data.structural[9]);
        transfer(descriptor._deleteGeneMutation._geneProbability, data.structural[10]);
        transfer(descriptor._swapGeneMutation._geneProbability, data.structural[11]);
    }

    inline MutationRatesData toMutationRatesData(MutationRatesDesc const& descriptor)
    {
        MutationRatesData result{};
        transferMutationRates(descriptor, result, [](float value, float& target) { target = value; });
        return result;
    }

    inline MutationRatesDesc fromMutationRatesData(MutationRatesData data)
    {
        MutationRatesDesc result;
        transferMutationRates(result, data, [](float& target, float value) { target = value; });
        return result;
    }

    inline std::vector<std::string> newGenomeGeneNames(GenomeDesc const& source, UInt count)
    {
        if (count == 0)
        {
            return {};
        }
        std::unordered_set<UInt> used;
        constexpr std::string_view prefix = "Mutation_";
        for (auto const& gene : source._genes)
        {
            auto name = std::string_view(gene._name);
            if (!name.starts_with(prefix))
            {
                continue;
            }
            UInt number = 0;
            auto parsed = std::from_chars(name.data() + prefix.size(), name.data() + name.size(), number);
            if (parsed.ec == std::errc{} && parsed.ptr == name.data() + name.size())
            {
                used.insert(number);
            }
        }
        std::vector<std::string> result;
        result.reserve(count);
        UInt number = 1;
        while (result.size() < count)
        {
            if (used.insert(number).second)
            {
                result.push_back(std::string(prefix) + std::to_string(number));
            }
            ++number;
        }
        return result;
    }

    inline void appendGenomeReadback(
        ContentDesc& description,
        std::span<GenomeStateData const> states,
        std::span<GenomeNodeTemplate const> nodes,
        std::span<GenomeGeneData const> genes,
        std::span<SignalEntryData const> entries = {},
        std::span<ConstructorNodeData const> constructors = {})
    {
        std::unordered_map<UInt64, std::size_t> indices;
        for (std::size_t i = 0; i < description._genomes.size(); ++i)
        {
            if (!indices.emplace(description._genomes.at(i)._id, i).second)
            {
                throw std::invalid_argument("Duplicate ALIEN genome during Metal genome readback");
            }
        }
        std::unordered_map<UInt64, GenomeStateData const*> pending;
        for (auto const& state : states)
        {
            if (!isValidGenomeState(state) || !pending.emplace(state.id, &state).second)
            {
                throw std::invalid_argument("Duplicate Metal genome state");
            }
        }
        while (!pending.empty())
        {
            auto previous = pending.size();
            for (auto it = pending.begin(); it != pending.end();)
            {
                auto const& state = *it->second;
                if (indices.contains(state.id))
                {
                    it = pending.erase(it);
                    continue;
                }
                auto ancestor = indices.find(state.ancestorId);
                if (ancestor == indices.end())
                {
                    ++it;
                    continue;
                }
                if (state.id == 0 || state.id == BIOLOGY_NO_CONSTRUCTED_CELL
                    || std::ranges::any_of(description._objects, [&](auto const& object) { return object._id == state.id; })
                    || std::ranges::any_of(description._energies, [&](auto const& energy) { return energy._id == state.id; })
                    || std::ranges::any_of(description._creatures, [&](auto const& creature) { return creature._id == state.id; }))
                {
                    throw std::invalid_argument("New Metal genome has a colliding or invalid ID");
                }
                auto const& originalGenome = description._genomes.at(ancestor->second);
                auto genome = originalGenome;
                auto structuralMutations = std::ranges::any_of(state.rates.structural, [](float rate) { return rate > 0; });
                auto addedLimit = maximumAddedGenomeGenes(UInt(genome._genes.size()), state.rates);
                std::uint64_t maximumNodes = 0;
                std::uint64_t nodeLimit = 0;
                std::vector<UInt> originalCounts;
                std::vector<ConstructorNodeData> originalConstructors;
                for (auto const& gene : genome._genes)
                {
                    nodeLimit += std::max<std::uint64_t>(gene._nodes.size(), GENOME_MAX_MUTATED_NODES);
                    maximumNodes += maximumMutatedGeneNodes(UInt(gene._nodes.size()), state.rates);
                    if (state.rates.structural[6] > 0)
                    {
                        originalCounts.push_back(UInt(gene._nodes.size()));
                        for (auto const& node : gene._nodes)
                        {
                            if (node._constructor)
                            {
                                originalConstructors.push_back({1, UInt(node._constructor->_geneIndex), 0, UInt(node._constructor->_numConcatenations), 0, 0});
                            }
                        }
                    }
                }
                if (state.rates.structural[4] > 0)
                {
                    maximumNodes = std::min(maximumNodes * 2, nodeLimit);
                }
                maximumNodes = maximumRepeatedGenomeNodes(originalCounts, originalConstructors, state.rates, maximumNodes);
                maximumNodes += addedLimit;
                if (state.rates.structural[9] > 0)
                {
                    maximumNodes *= 2;
                }
                if (state.nodeCount > maximumNodes)
                {
                    throw std::invalid_argument("Metal mutated genome exceeds its node allocation bound");
                }
                if (state.geneCount > maximumExpandedGenomeGenes(UInt(genome._genes.size()), state.rates)
                    || std::uint64_t(state.geneStart) + state.geneCount > genes.size() || (state.geneCount == 0 && !genome._genes.empty()))
                {
                    throw std::invalid_argument("Invalid Metal expanded genome gene table");
                }
                UInt largestOrdinal = 0;
                for (UInt i = 0; i < state.geneCount; ++i)
                {
                    largestOrdinal = std::max(largestOrdinal, genes[state.geneStart + i].newGeneOrdinal);
                }
                if (largestOrdinal > addedLimit)
                {
                    throw std::invalid_argument("Invalid Metal generated gene ordinal");
                }
                auto names = newGenomeGeneNames(originalGenome, largestOrdinal);
                std::vector<UInt> mapping(genome._genes.size(), INVALID_INDEX);
                std::vector<UInt> originUses(genome._genes.size());
                std::vector<UInt> ordinalUses(largestOrdinal + 1u);
                std::vector<UInt> originalSizes;
                std::vector<GeneDesc> retained;
                originalSizes.reserve(state.geneCount);
                retained.reserve(state.geneCount);
                std::uint64_t previousOrigin = 0;
                for (UInt i = 0; i < state.geneCount; ++i)
                {
                    auto const& gene = genes[state.geneStart + i];
                    auto origin = gene.ancestorGeneIndex;
                    auto ordinal = gene.newGeneOrdinal;
                    auto multiplicity = state.rates.structural[9] > 0 ? 2u : 1u;
                    std::uint64_t order = origin;
                    if (ordinal != 0)
                    {
                        if (origin != INVALID_INDEX || ++ordinalUses.at(ordinal) > multiplicity)
                        {
                            throw std::invalid_argument("Invalid Metal generated gene ancestry");
                        }
                        retained.push_back(GeneDesc().name(names.at(ordinal - 1u)));
                        originalSizes.push_back(1);
                        order = std::uint64_t(originalGenome._genes.size()) + ordinal - 1u;
                    }
                    else
                    {
                        if (origin >= originalGenome._genes.size() || ++originUses.at(origin) > multiplicity)
                        {
                            throw std::invalid_argument("Invalid Metal retained gene ancestry");
                        }
                        auto const& original = originalGenome._genes.at(origin);
                        originalSizes.push_back(UInt(original._nodes.size()));
                        if (structuralMutations)
                        {
                            retained.push_back(GeneDesc()
                                                   .name(original._name)
                                                   .shape(original._shape)
                                                   .stiffness(original._stiffness)
                                                   .connectionDistance(original._connectionDistance)
                                                   .homogeneousCellType(original._homogeneousCellType));
                        }
                        else
                        {
                            retained.push_back(std::move(genome._genes.at(origin)));
                        }
                        if (mapping.at(origin) == INVALID_INDEX)
                        {
                            mapping.at(origin) = i;
                        }
                    }
                    if ((state.rates.structural[9] <= 0 && state.rates.structural[11] <= 0 && i != 0 && order <= previousOrigin)
                        || gene.genomeStart != state.geneStart || gene.genomeSize != state.geneCount || gene.geneIndex != i)
                    {
                        throw std::invalid_argument("Invalid Metal retained gene ancestry or ordering");
                    }
                    previousOrigin = order;
                }
                genome._genes = std::move(retained);
                genome._id = state.id;
                genome._frontAngle = state.frontAngle;
                genome._resistanceToInjection = state.resistanceToInjection != 0;
                genome._applyMetaMutations = state.applyMetaMutations != 0;
                genome._mutationRates = fromMutationRatesData(state.rates);
                auto constructorMutations = structuralMutations || state.rates.constructors[0][0] > 0 || state.rates.constructors[1][0] > 0;
                if (constructorMutations && constructors.size() != nodes.size())
                {
                    throw std::invalid_argument("Metal genome mutation readback requires its complete constructor table");
                }
                if (structuralMutations)
                {
                    if (std::uint64_t(state.nodeStart) + state.nodeCount > nodes.size())
                    {
                        throw std::invalid_argument("Metal node mutation readback requires its complete node table");
                    }
                    std::vector<UInt> nodeCounts(state.geneCount);
                    UInt previousGene = 0;
                    for (UInt i = 0; i < state.nodeCount; ++i)
                    {
                        auto const& node = nodes[state.nodeStart + i];
                        if (node.geneIndex >= state.geneCount || node.geneIndex < previousGene || node.nodeIndex != nodeCounts.at(node.geneIndex)
                            || node.cell.nodeIndex != node.nodeIndex || node.cell.geneIndex != node.geneIndex)
                        {
                            throw std::invalid_argument("Invalid Metal mutated node ordering or indices");
                        }
                        ++nodeCounts.at(node.geneIndex);
                        previousGene = node.geneIndex;
                    }
                    for (UInt i = 0; i < state.geneCount; ++i)
                    {
                        auto& gene = genome._genes.at(i);
                        auto original = originalSizes.at(i);
                        auto minimum =
                            state.rates.structural[2] > 0 || state.rates.structural[3] > 0 || state.rates.structural[5] > 0 || state.rates.structural[7] > 0
                            ? std::min(original, UInt(1))
                            : original;
                        auto maximum = state.rates.structural[4] > 0 || state.rates.structural[5] > 0 || state.rates.structural[6] > 0
                            ? std::max(original, UInt(GENOME_MAX_MUTATED_NODES))
                            : maximumMutatedGeneNodes(original, state.rates);
                        if (genes[state.geneStart + i].newGeneOrdinal != 0)
                        {
                            minimum = maximum = 1;
                        }
                        if (nodeCounts.at(i) < minimum || nodeCounts.at(i) > maximum)
                        {
                            throw std::invalid_argument("Metal mutated node count exceeds its permitted structural bounds");
                        }
                        gene._nodes = std::vector<NodeDesc>(nodeCounts.at(i));
                    }
                }
                std::uint64_t count = 0;
                for (auto& gene : genome._genes)
                {
                    count += gene._nodes.size();
                }
                if (count != state.nodeCount || std::uint64_t(state.nodeStart) + count > nodes.size())
                {
                    throw std::invalid_argument("Metal genome readback requires its complete node table");
                }
                UInt index = state.nodeStart;
                UInt geneIndex = state.geneStart;
                for (auto& gene : genome._genes)
                {
                    auto const& data = genes[geneIndex++];
                    if (data.shape >= GENOME_SHAPE_COUNT || data.homogeneous > 1 || !std::isfinite(data.stiffness) || data.stiffness < 0
                        || !std::isfinite(data.connectionDistance) || data.connectionDistance < 0)
                    {
                        throw std::invalid_argument("Invalid Metal mutated gene geometry");
                    }
                    gene._shape = ConstructorShape(data.shape);
                    gene._stiffness = data.stiffness;
                    gene._connectionDistance = data.connectionDistance;
                    gene._homogeneousCellType = data.homogeneous != 0;
                    for (auto& node : gene._nodes)
                    {
                        auto const& value = nodes[index++];
                        if (value.color >= COLOR_COUNT || (value.flags & ~(GENOME_FIRST_NODE | GENOME_LAST_NODE | GENOME_RESTART_NODE | GENOME_HOMOGENEOUS_TYPE)) != 0
                            || ((value.flags & GENOME_HOMOGENEOUS_TYPE) != 0) != gene._homogeneousCellType)
                        {
                            throw std::invalid_argument("Invalid Metal mutated node customization or restart flag");
                        }
                        node._color = int(value.color);
                        node._restartConstruction = (value.flags & GENOME_RESTART_NODE) != 0;
                        if (structuralMutations)
                        {
                            if (!std::isfinite(value.referenceAngle))
                            {
                                throw std::invalid_argument("Invalid Metal mutated node reference angle");
                            }
                            node._referenceAngle = value.referenceAngle;
                            node._cellType = defaultGenomeCellType(value.signal.type);
                        }
                        else if (value.signal.type != UInt(node.getCellType()))
                        {
                            auto fromVoid = node.getCellType() == CellType_Void && state.rates.voidCell > 0;
                            auto fromCellType = node.getCellType() != CellType_Void && state.rates.cellType > 0 && value.signal.type != SIGNAL_VOID_CELL;
                            if (value.signal.type != SIGNAL_VOID_CELL && !fromVoid && !fromCellType)
                            {
                                throw std::invalid_argument("Unsupported Metal genome cell-type change during graph cleanup");
                            }
                            node._cellType = defaultGenomeCellType(value.signal.type);
                        }
                        applyGenomeCellMode(node._cellType, value, structuralMutations || state.rates.cellTypeMode > 0);
                        if (constructorMutations)
                        {
                            auto const& constructor = constructors[index - 1];
                            auto const& cell = value.cell;
                            auto available = (cell.flags & BIOLOGY_CONSTRUCTOR) != 0;
                            if (!isValidCellState(cell) || constructor.available > 1 || available != (constructor.available != 0))
                            {
                                throw std::invalid_argument("Invalid Metal mutated constructor availability");
                            }
                            if (available)
                            {
                                if (constructor.geneIndex >= genome._genes.size() || constructor.numBranches > 255 || constructor.provideEnergy > 1
                                    || constructor.separation > 1 || cell.constructorGeneIndex != constructor.geneIndex
                                    || cell.constructorNumConcatenations != constructor.numConcatenations
                                    || cell.constructorProvideEnergy != constructor.provideEnergy || cell.constructorSeparation != constructor.separation
                                    || cell.constructorBranchLimit != (constructor.separation != 0 ? UInt(INVALID_INDEX) : constructor.numBranches)
                                    || (cell.flags & BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE) == 0
                                    || cell.constructorNodeCount != genome._genes.at(constructor.geneIndex)._nodes.size())
                                {
                                    throw std::invalid_argument("Metal mutated constructor differs from its configuration table");
                                }
                                node._constructor = ConstructorGenomeDesc()
                                                        .autoTriggerInterval(
                                                            cell.constructorAutoTriggerInterval == 0
                                                                ? std::nullopt
                                                                : std::optional<int>(std::bit_cast<int>(cell.constructorAutoTriggerInterval)))
                                                        .geneIndex(int(constructor.geneIndex))
                                                        .constructionAngle(cell.constructorAngle)
                                                        .provideEnergy(ProvideEnergyGenome(constructor.provideEnergy))
                                                        .numBranches(int(constructor.numBranches))
                                                        .numConcatenations(std::bit_cast<int>(constructor.numConcatenations))
                                                        .separation(constructor.separation != 0);
                            }
                            else
                            {
                                node._constructor.reset();
                            }
                        }
                        else if (node._constructor)
                        {
                            auto original = UInt(std::uint16_t(node._constructor->_geneIndex));
                            auto mapped = original < mapping.size() ? mapping.at(original) : INVALID_INDEX;
                            auto available = (value.cell.flags & BIOLOGY_CONSTRUCTOR) != 0;
                            if (available && (mapped == INVALID_INDEX || value.cell.constructorGeneIndex != mapped
                                || (value.cell.constructorSeparation != 0 && !node._constructor->_separation)))
                            {
                                throw std::invalid_argument("Metal pruned constructor differs from its retained gene mapping");
                            }
                            if (available)
                            {
                                node._constructor->_geneIndex = int(mapped);
                                node._constructor->_separation = value.cell.constructorSeparation != 0;
                            }
                            else
                            {
                                node._constructor.reset();
                            }
                        }
                        else if ((value.cell.flags & BIOLOGY_CONSTRUCTOR) != 0)
                        {
                            throw std::invalid_argument("Metal graph cleanup introduced a constructor");
                        }
                        if (auto injector = std::get_if<InjectorGenomeDesc>(&node._cellType); injector && !structuralMutations)
                        {
                            auto original = UInt(std::uint16_t(injector->_geneIndex));
                            auto mapped = original < mapping.size() ? mapping.at(original) : INVALID_INDEX;
                            injector->_geneIndex = mapped == INVALID_INDEX ? 0 : int(mapped);
                        }
                        if (structuralMutations || state.rates.cellTypeProperties[0][0] > 0 || state.rates.cellTypeProperties[1][0] > 0)
                        {
                            applyGenomeCellProperties(node._cellType, value, entries);
                        }
                        applyNeuralNetworkData(node._neuralNetwork, value.network);
                    }
                }
                indices.emplace(state.id, description._genomes.size());
                description._genomes.push_back(std::move(genome));
                it = pending.erase(it);
            }
            if (pending.size() == previous)
            {
                throw std::invalid_argument("New Metal genome has missing or cyclic ancestry");
            }
        }
    }
}
