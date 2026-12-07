#pragma once

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <Data/Descs.h>
#include <Data/ShapeGenerator.h>

#include "MetalCellFunctionConverter.h"
#include "MetalTypes.h"

namespace AlienMetal
{
    static_assert(UInt(ConstructorShape_Count) == GENOME_SHAPE_COUNT);
    static_assert(UInt(CellType_Count) == UInt(SIGNAL_CELL_TYPE_COUNT) && UInt(CellType_Void) == UInt(SIGNAL_VOID_CELL));
    static_assert(UInt(Const::MaxGenesWithSeparation) == GENOME_MAX_SEPARATION_TARGETS);
    static_assert(UInt(SensorMode_Count) == SENSOR_CREATURE + 1u && UInt(GeneratorMode_Count) == GENERATOR_SAWTOOTH + 1u);
    static_assert(UInt(AttackerMode_Count) == ATTACK_CREATURE + 1u && UInt(DefenderMode_Count) == DEFEND_AGAINST_INJECTOR + 1u);
    static_assert(UInt(ReconnectorMode_Count) == RECONNECT_CREATURE + 1u && UInt(MemoryMode_Count) == MEMORY_INTEGRATOR + 1u);
    static_assert(UInt(CommunicatorMode_Count) == COMMUNICATOR_RECEIVER + 1u);
    static_assert(ConstructorShape_Segment == 0 && ConstructorShape_Triangle == 1 && ConstructorShape_Rectangle == 2 && ConstructorShape_Hexagon == 3
        && ConstructorShape_Tube == 4 && ConstructorShape_LargeLolli == 5 && ConstructorShape_SmallLolli == 6 && ConstructorShape_Zigzag == 7);
    inline CellTypeDesc genomeCellTypeToDescription(CellTypeGenomeDesc const& source)
    {
        return std::visit([](auto const& type) -> CellTypeDesc
        {
            using Type = std::decay_t<decltype(type)>;
            if constexpr (std::is_same_v<Type, BaseGenomeDesc>)
            {
                return BaseDesc();
            }
            else if constexpr (std::is_same_v<Type, DepotGenomeDesc>)
            {
                return DepotDesc().storageLimit(type._storageLimit).storedUsableEnergy(0);
            }
            else if constexpr (std::is_same_v<Type, SensorGenomeDesc>)
            {
                auto mode = std::visit([](auto const& value) -> SensorModeDesc
                {
                    using Mode = std::decay_t<decltype(value)>;
                    if constexpr (std::is_same_v<Mode, DetectEnergyGenomeDesc>)
                    {
                        return DetectEnergyDesc().minDensity(value._minDensity);
                    }
                    else if constexpr (std::is_same_v<Mode, DetectSolidGenomeDesc>)
                    {
                        return DetectSolidDesc();
                    }
                    else if constexpr (std::is_same_v<Mode, DetectFreeCellGenomeDesc>)
                    {
                        return DetectFreeCellDesc().minDensity(value._minDensity).restrictToColors(value._restrictToColors);
                    }
                    else
                    {
                        return DetectCreatureDesc().minNumCells(int(std::min(UInt(value._minNumCells.value_or(0)), 65535u)))
                            .maxNumCells(int(std::min(UInt(value._maxNumCells.value_or(0)), 65535u)))
                            .restrictToColors(value._restrictToColors).restrictToLineage(value._restrictToLineage);
                    }
                }, type._mode);
                return SensorDesc().autoTrigger(type._autoTrigger).tagForAttackers(type._tagForAttackers)
                    .minRange(type._minRange).maxRange(type._maxRange).mode(mode).lastMatch(std::nullopt);
            }
            else if constexpr (std::is_same_v<Type, GeneratorGenomeDesc>)
            {
                auto mode = std::visit([](auto const& value) -> GeneratorModeDesc
                {
                    using Mode = std::decay_t<decltype(value)>;
                    if constexpr (std::is_same_v<Mode, SquareSignalGenomeDesc>)
                    {
                        return SquareSignalDesc().period(value._period);
                    }
                    else
                    {
                        return SawtoothSignalDesc().period(value._period);
                    }
                }, type._mode);
                return GeneratorDesc().additive(type._additive).minValue(type._minValue).maxValue(type._maxValue)
                    .timeOffset(type._timeOffset).mode(mode).numPulses(0);
            }
            else if constexpr (std::is_same_v<Type, AttackerGenomeDesc>)
            {
                auto mode = std::visit([](auto const& value) -> AttackerModeDesc
                {
                    using Mode = std::decay_t<decltype(value)>;
                    if constexpr (std::is_same_v<Mode, AttackFreeCellGenomeDesc>)
                    {
                        return AttackFreeCellDesc().restrictToColors(value._restrictToColors);
                    }
                    else
                    {
                        return AttackCreatureDesc();
                    }
                }, type._mode);
                return AttackerDesc().mode(mode);
            }
            else if constexpr (std::is_same_v<Type, InjectorGenomeDesc>)
            {
                return InjectorDesc().geneIndex(type._geneIndex);
            }
            else if constexpr (std::is_same_v<Type, MuscleGenomeDesc>)
            {
                auto mode = std::visit([](auto const& value) -> MuscleModeDesc
                {
                    using Mode = std::decay_t<decltype(value)>;
                    if constexpr (std::is_same_v<Mode, AutoBendingGenomeDesc>)
                    {
                        return AutoBendingDesc().maxAngleDeviation(value._maxAngleDeviation).forwardBackwardRatio(value._forwardBackwardRatio);
                    }
                    else if constexpr (std::is_same_v<Mode, ManualBendingGenomeDesc>)
                    {
                        return ManualBendingDesc().maxAngleDeviation(value._maxAngleDeviation).forwardBackwardRatio(value._forwardBackwardRatio);
                    }
                    else if constexpr (std::is_same_v<Mode, AngleBendingGenomeDesc>)
                    {
                        return AngleBendingDesc().maxAngleDeviation(value._maxAngleDeviation).attractionRepulsionRatio(value._attractionRepulsionRatio);
                    }
                    else if constexpr (std::is_same_v<Mode, AutoCrawlingGenomeDesc>)
                    {
                        return AutoCrawlingDesc().maxDistanceDeviation(value._maxDistanceDeviation).forwardBackwardRatio(value._forwardBackwardRatio);
                    }
                    else if constexpr (std::is_same_v<Mode, ManualCrawlingGenomeDesc>)
                    {
                        return ManualCrawlingDesc().maxDistanceDeviation(value._maxDistanceDeviation).forwardBackwardRatio(value._forwardBackwardRatio);
                    }
                    else
                    {
                        return DirectMovementDesc();
                    }
                }, type._mode);
                return MuscleDesc().mode(mode).lastMovementX(0).lastMovementY(0);
            }
            else if constexpr (std::is_same_v<Type, DefenderGenomeDesc>)
            {
                return DefenderDesc().mode(type._mode);
            }
            else if constexpr (std::is_same_v<Type, ReconnectorGenomeDesc>)
            {
                auto mode = std::visit([](auto const& value) -> ReconnectorModeDesc
                {
                    using Mode = std::decay_t<decltype(value)>;
                    if constexpr (std::is_same_v<Mode, ReconnectSolidGenomeDesc>)
                    {
                        return ReconnectSolidDesc();
                    }
                    else if constexpr (std::is_same_v<Mode, ReconnectFreeCellGenomeDesc>)
                    {
                        return ReconnectFreeCellDesc().restrictToColors(value._restrictToColors);
                    }
                    else
                    {
                        return ReconnectCreatureDesc().minNumCells(value._minNumCells).maxNumCells(value._maxNumCells)
                            .restrictToColors(value._restrictToColors).restrictToLineage(value._restrictToLineage);
                    }
                }, type._mode);
                return ReconnectorDesc().mode(mode);
            }
            else if constexpr (std::is_same_v<Type, DetonatorGenomeDesc>)
            {
                return DetonatorDesc().state(DetonatorState_Ready).countdown(type._countdown);
            }
            else if constexpr (std::is_same_v<Type, DigestorGenomeDesc>)
            {
                return DigestorDesc().rawEnergyConductivity(type._rawEnergyConductivity);
            }
            else if constexpr (std::is_same_v<Type, MemoryGenomeDesc>)
            {
                auto mode = std::visit([](auto const& value) -> MemoryModeDesc
                {
                    using Mode = std::decay_t<decltype(value)>;
                    if constexpr (std::is_same_v<Mode, SignalDelayGenomeDesc>)
                    {
                        return SignalDelayDesc().delay(value._delay).numSignalEntriesInitialized(0).ringBufferIndex(0);
                    }
                    else if constexpr (std::is_same_v<Mode, SignalRecorderGenomeDesc>)
                    {
                        return SignalRecorderDesc().readOnly(value._readOnly).numWrittenSignalEntries(value._numWrittenSignalEntries)
                            .state(SignalRecorderState_Idle).numReadSignalEntries(0);
                    }
                    else if constexpr (std::is_same_v<Mode, SignalStorageGenomeDesc>)
                    {
                        return SignalStorageDesc().readOnly(value._readOnly);
                    }
                    else
                    {
                        return SignalIntegratorDesc().newSignalWeight(value._newSignalWeight);
                    }
                }, type._mode);
                std::vector<SignalEntryDesc> entries;
                for (auto const& entry : type._signalEntries)
                {
                    entries.push_back(SignalEntryDesc().channels(entry._channels));
                }
                return MemoryDesc().mode(mode).signalEntries(entries).channelBitMask(type._channelBitMask);
            }
            else if constexpr (std::is_same_v<Type, CommunicatorGenomeDesc>)
            {
                auto mode = std::visit([](auto const& value) -> CommunicatorModeDesc
                {
                    using Mode = std::decay_t<decltype(value)>;
                    if constexpr (std::is_same_v<Mode, SenderGenomeDesc>)
                    {
                        return SenderDesc().range(value._range).oneway(value._oneway);
                    }
                    else
                    {
                        return ReceiverDesc().restrictToColors(value._restrictToColors).restrictToLineage(value._restrictToLineage);
                    }
                }, type._mode);
                return CommunicatorDesc().mode(mode);
            }
            else
            {
                static_assert(std::is_same_v<Type, VoidGenomeDesc>);
                return VoidDesc();
            }
        }, source);
    }

    inline void appendGenomeTemplates(GenomeDesc const& genome, std::vector<GenomeGeneData>& genes,
        std::vector<GenomeNodeTemplate>& nodes, std::vector<SignalEntryData>& entries)
    {
        if (genome._genes.size() >= INVALID_INDEX || genes.size() >= INVALID_INDEX - genome._genes.size())
        {
            throw std::length_error("Too many Metal genome template genes");
        }
        auto start = UInt(genes.size());
        for (UInt geneIndex = 0; geneIndex < genome._genes.size(); ++geneIndex)
        {
            auto const& gene = genome._genes.at(geneIndex);
            if (gene._nodes.size() >= INVALID_INDEX || nodes.size() >= INVALID_INDEX - gene._nodes.size())
            {
                throw std::length_error("Too many Metal genome node templates");
            }
            if (!std::isfinite(gene._stiffness) || gene._stiffness < 0 || !std::isfinite(gene._connectionDistance) || gene._connectionDistance < 0
                || gene._shape < 0 || gene._shape >= ConstructorShape_Count)
            {
                throw std::invalid_argument("Invalid Metal construction gene settings");
            }
            genes.push_back(
                {gene._stiffness,
                 gene._connectionDistance,
                 UInt(gene._shape),
                 gene._homogeneousCellType ? 1u : 0u,
                 start,
                 UInt(genome._genes.size()),
                 geneIndex,
                 geneIndex,
                 0});
            ShapeGenerator generator;
            for (UInt nodeIndex = 0; nodeIndex < gene._nodes.size(); ++nodeIndex)
            {
                auto const& node = gene._nodes.at(nodeIndex);
                if (node._color < 0 || node._color >= int(COLOR_COUNT) || !std::isfinite(node._referenceAngle))
                {
                    throw std::invalid_argument("Invalid Metal construction node color or angle");
                }
                auto cell = CellDesc().cellType(genomeCellTypeToDescription(node._cellType));
                GenomeNodeTemplate result{};
                result.network = toNeuralNetworkData(node._neuralNetwork);
                encodeCellFunctions(cell, result.signal, result.sensor, result.muscle, entries);
                if (auto sensor = std::get_if<SensorGenomeDesc>(&node._cellType))
                {
                    if (auto mode = std::get_if<DetectCreatureGenomeDesc>(&sensor->_mode))
                    {
                        result.sensor.minNumCells = UInt(mode->_minNumCells.value_or(0));
                        result.sensor.maxNumCells = UInt(mode->_maxNumCells.value_or(0));
                    }
                }
                result.cell.state = BIOLOGY_UNDER_CONSTRUCTION;
                result.cell.nodeIndex = std::uint16_t(nodeIndex);
                result.cell.geneIndex = std::uint16_t(geneIndex);
                if (cell.getCellType() == CellType_Digestor)
                {
                    result.cell.rawEnergyConductivity = std::get<DigestorDesc>(cell._cellType)._rawEnergyConductivity;
                }
                if (node._constructor)
                {
                    auto const& constructor = *node._constructor;
                    if (constructor._provideEnergy > ProvideEnergyGenome_TransitiveCells || !std::isfinite(constructor._constructionAngle))
                    {
                        throw std::invalid_argument("Invalid Metal newborn constructor configuration");
                    }
                    result.cell.flags = BIOLOGY_CONSTRUCTOR;
                    result.cell.constructorAutoTriggerInterval = UInt(constructor._autoTriggerInterval.value_or(0));
                    result.cell.constructorAngle = constructor._constructionAngle;
                    result.cell.constructorProvideEnergy = UInt(constructor._provideEnergy);
                    result.cell.constructorSeparation = constructor._separation ? 1u : 0u;
                    result.cell.constructorNumConcatenations = UInt(constructor._numConcatenations);
                    result.cell.constructorBranchLimit = constructor._separation ? UInt(INVALID_INDEX) : UInt(std::uint8_t(constructor._numBranches));
                    result.cell.constructorNumBranches = UInt(std::uint8_t(constructor._numBranches));
                    result.cell.constructorGeneIndex = std::uint16_t(constructor._geneIndex);
                    if (result.cell.constructorGeneIndex < genome._genes.size())
                    {
                        result.cell.flags |= BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE;
                        result.cell.constructorNodeCount = UInt(genome._genes.at(result.cell.constructorGeneIndex)._nodes.size());
                    }
                }
                auto first = nodeIndex == 0 || node._restartConstruction;
                auto last = nodeIndex + 1 == gene._nodes.size() || gene._nodes.at(nodeIndex + 1)._restartConstruction;
                auto shape = generator.generateNextConstructionData(gene._shape, node._restartConstruction);
                result.referenceAngle = node._referenceAngle;
                result.color = UInt(node._color);
                result.flags = (first ? UInt(GENOME_FIRST_NODE) : 0u) | (last ? UInt(GENOME_LAST_NODE) : 0u)
                    | (node._restartConstruction ? UInt(GENOME_RESTART_NODE) : 0u)
                    | (gene._homogeneousCellType ? UInt(GENOME_HOMOGENEOUS_TYPE) : 0u);
                result.geneIndex = geneIndex;
                result.nodeIndex = nodeIndex;
                result.shapeConnections = UInt(shape.numAdditionalConnections);
                result.shapeAngle = shape.angle;
                std::ranges::copy(shape.requiredNodeId, result.requiredNodeIds);
                std::ranges::copy(shape.requiredNodeAngle1, result.requiredAngles1);
                std::ranges::copy(shape.requiredNodeAngle2, result.requiredAngles2);
                nodes.push_back(result);
            }
        }
    }
}
