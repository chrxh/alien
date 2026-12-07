#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include <span>

#include <Data/Descs.h>

#include "MetalTypes.h"

namespace AlienMetal
{
    inline void applyGenomeCellProperties(CellTypeGenomeDesc& cell, GenomeNodeTemplate const& node, std::span<SignalEntryData const> entries)
    {
        auto const& signal = node.signal;
        auto const& sensor = node.sensor;
        auto const& muscle = node.muscle;
        if (signal.type != cell.index() || !std::isfinite(signal.minimum) || !std::isfinite(signal.maximum) || !std::isfinite(signal.depotLimit)
            || !std::isfinite(signal.newSignalWeight) || !std::isfinite(sensor.minDensity) || !std::isfinite(muscle.maxDeviation)
            || !std::isfinite(muscle.ratio) || !std::isfinite(node.cell.rawEnergyConductivity) || signal.channelMask > 65535
            || (signal.flags & ~(SIGNAL_ADDITIVE | SIGNAL_READ_ONLY | COMMUNICATOR_ONEWAY)) != 0
            || (sensor.flags & ~(SENSOR_AUTO_TRIGGER | SENSOR_TAG_FOR_ATTACKERS)) != 0)
        {
            throw std::invalid_argument("Invalid Metal genome property readback");
        }
        auto optionalCount = [](UInt value) -> std::optional<int> { return value == 0 ? std::nullopt : std::optional<int>(int(value)); };
        std::visit(
            [&](auto& descriptor)
            {
                using Type = std::decay_t<decltype(descriptor)>;
                if constexpr (std::is_same_v<Type, DepotGenomeDesc>)
                {
                    descriptor._storageLimit = signal.depotLimit;
                }
                else if constexpr (std::is_same_v<Type, SensorGenomeDesc>)
                {
                    descriptor._autoTrigger = (sensor.flags & SENSOR_AUTO_TRIGGER) != 0;
                    descriptor._tagForAttackers = (sensor.flags & SENSOR_TAG_FOR_ATTACKERS) != 0;
                    descriptor._minRange = int(sensor.minRange);
                    descriptor._maxRange = int(sensor.maxRange);
                    std::visit(
                        [&](auto& mode)
                        {
                            if constexpr (requires { mode._minDensity; })
                            {
                                mode._minDensity = sensor.minDensity;
                                if constexpr (requires { mode._restrictToColors; })
                                {
                                    mode._restrictToColors = int(sensor.restrictToColors);
                                }
                            }
                            else if constexpr (requires { mode._minNumCells; })
                            {
                                mode._minNumCells = optionalCount(sensor.minNumCells);
                                mode._maxNumCells = optionalCount(sensor.maxNumCells);
                                mode._restrictToColors = int(sensor.restrictToColors);
                                mode._restrictToLineage = LineageRestriction(sensor.restrictToLineage);
                            }
                        },
                        descriptor._mode);
                }
                else if constexpr (std::is_same_v<Type, GeneratorGenomeDesc>)
                {
                    descriptor._additive = (signal.flags & SIGNAL_ADDITIVE) != 0;
                    descriptor._minValue = signal.minimum;
                    descriptor._maxValue = signal.maximum;
                    descriptor._timeOffset = signal.timeOffset;
                    std::visit([&](auto& mode) { mode._period = signal.period; }, descriptor._mode);
                }
                else if constexpr (std::is_same_v<Type, AttackerGenomeDesc>)
                {
                    if (auto mode = std::get_if<AttackFreeCellGenomeDesc>(&descriptor._mode))
                    {
                        mode->_restrictToColors = int(signal.attackColors);
                    }
                }
                else if constexpr (std::is_same_v<Type, InjectorGenomeDesc>)
                {
                    descriptor._geneIndex = int(signal.injectorGeneIndex);
                }
                else if constexpr (std::is_same_v<Type, MuscleGenomeDesc>)
                {
                    std::visit(
                        [&](auto& mode)
                        {
                            if constexpr (requires { mode._maxAngleDeviation; })
                            {
                                mode._maxAngleDeviation = muscle.maxDeviation;
                                if constexpr (requires { mode._forwardBackwardRatio; })
                                {
                                    mode._forwardBackwardRatio = muscle.ratio;
                                }
                                else
                                {
                                    mode._attractionRepulsionRatio = muscle.ratio;
                                }
                            }
                            else if constexpr (requires { mode._maxDistanceDeviation; })
                            {
                                mode._maxDistanceDeviation = muscle.maxDeviation;
                                mode._forwardBackwardRatio = muscle.ratio;
                            }
                        },
                        descriptor._mode);
                }
                else if constexpr (std::is_same_v<Type, ReconnectorGenomeDesc>)
                {
                    std::visit(
                        [&](auto& mode)
                        {
                            if constexpr (requires { mode._restrictToColors; })
                            {
                                mode._restrictToColors = int(signal.reconnectorColors);
                            }
                            if constexpr (requires { mode._minNumCells; })
                            {
                                mode._minNumCells = optionalCount(signal.reconnectorMinCells);
                                mode._maxNumCells = optionalCount(signal.reconnectorMaxCells);
                                mode._restrictToLineage = LineageRestriction(signal.lineageRestriction);
                            }
                        },
                        descriptor._mode);
                }
                else if constexpr (std::is_same_v<Type, DetonatorGenomeDesc>)
                {
                    descriptor._countdown = signal.detonatorCountdown;
                }
                else if constexpr (std::is_same_v<Type, DigestorGenomeDesc>)
                {
                    descriptor._rawEnergyConductivity = node.cell.rawEnergyConductivity;
                }
                else if constexpr (std::is_same_v<Type, MemoryGenomeDesc>)
                {
                    if (signal.entryCount > MEMORY_ENTRY_LIMIT || std::uint64_t(signal.entryStart) + MEMORY_ENTRY_LIMIT > entries.size())
                    {
                        throw std::invalid_argument("Metal genome property readback requires its complete memory pool");
                    }
                    descriptor._channelBitMask = std::uint16_t(signal.channelMask);
                    descriptor._signalEntries.clear();
                    for (UInt i = 0; i < signal.entryCount; ++i)
                    {
                        auto const& value = entries[signal.entryStart + i];
                        if (std::ranges::any_of(value.channels, [](float channel) { return !std::isfinite(channel); }))
                        {
                            throw std::invalid_argument("Invalid Metal mutated genome signal entry");
                        }
                        descriptor._signalEntries.push_back(
                            SignalEntryGenomeDesc().channels(std::vector<float>(value.channels, value.channels + NEURAL_SIGNAL_COUNT)));
                    }
                    std::visit(
                        [&](auto& mode)
                        {
                            if constexpr (requires { mode._delay; })
                            {
                                mode._delay = int(signal.delay);
                            }
                            else if constexpr (requires { mode._readOnly; })
                            {
                                mode._readOnly = (signal.flags & SIGNAL_READ_ONLY) != 0;
                                if constexpr (requires { mode._numWrittenSignalEntries; })
                                {
                                    mode._numWrittenSignalEntries = int(signal.written);
                                }
                            }
                            else
                            {
                                mode._newSignalWeight = signal.newSignalWeight;
                            }
                        },
                        descriptor._mode);
                }
                else if constexpr (std::is_same_v<Type, CommunicatorGenomeDesc>)
                {
                    std::visit(
                        [&](auto& mode)
                        {
                            if constexpr (requires { mode._range; })
                            {
                                mode._range = int(signal.senderRange);
                                mode._oneway = (signal.flags & COMMUNICATOR_ONEWAY) != 0;
                            }
                            else
                            {
                                mode._restrictToColors = int(signal.receiverColors);
                                mode._restrictToLineage = LineageRestriction(signal.lineageRestriction);
                            }
                        },
                        descriptor._mode);
                }
            },
            cell);
    }
}
