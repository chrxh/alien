#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <Data/Descs.h>

#include "MetalMuscleConverter.h"
#include "MetalTypes.h"

namespace AlienMetal
{
    template <typename Network>
    inline void applyNeuralNetworkData(Network& target, NeuralNetworkData const& data)
    {
        if (target._weights.size() != NEURAL_INPUT_COUNT * NEURAL_OUTPUT_COUNT || target._biases.size() != NEURAL_OUTPUT_COUNT
            || target._activationFunctions.size() != NEURAL_OUTPUT_COUNT || target._connectionWeights.size() != CONNECTION_LIMIT
            || std::ranges::any_of(data.biases, [](float value) { return !std::isfinite(value); })
            || std::ranges::any_of(data.connectionWeights, [](float value) { return !std::isfinite(value); })
            || std::ranges::any_of(data.activationFunctions, [](UInt value) { return value >= NEURAL_ACTIVATION_COUNT; }))
        {
            throw std::invalid_argument("Invalid Metal neural network readback");
        }
        for (UInt i = 0; i < NEURAL_INPUT_COUNT * NEURAL_OUTPUT_COUNT; ++i)
        {
            target._weights.at(i) = NeuralNetWeight::fromRawValue(std::uint8_t(data.weights[i]));
        }
        std::ranges::copy(data.biases, target._biases.begin());
        std::ranges::copy(data.activationFunctions, target._activationFunctions.begin());
        std::ranges::copy(data.connectionWeights, target._connectionWeights.begin());
    }

    template <typename Network>
    NeuralNetworkData toNeuralNetworkData(Network const& source)
    {
        if (source._weights.size() != NEURAL_INPUT_COUNT * NEURAL_OUTPUT_COUNT || source._biases.size() != NEURAL_OUTPUT_COUNT
            || source._activationFunctions.size() != NEURAL_OUTPUT_COUNT || source._connectionWeights.size() != CONNECTION_LIMIT)
        {
            throw std::invalid_argument("Invalid ALIEN neural network dimensions");
        }
        NeuralNetworkData result;
        for (UInt i = 0; i < NEURAL_INPUT_COUNT * NEURAL_OUTPUT_COUNT; ++i)
        {
            result.weights[i] = source._weights.at(i).rawValue;
        }
        std::ranges::copy(source._biases, result.biases);
        std::ranges::copy(source._activationFunctions, result.activationFunctions);
        std::ranges::copy(source._connectionWeights, result.connectionWeights);
        if (std::ranges::any_of(result.biases, [](float value) { return !std::isfinite(value); })
            || std::ranges::any_of(result.connectionWeights, [](float value) { return !std::isfinite(value); })
            || std::ranges::any_of(result.activationFunctions, [](UInt value) { return value >= NEURAL_ACTIVATION_COUNT; }))
        {
            throw std::invalid_argument("Invalid ALIEN neural network values");
        }
        return result;
    }

    inline void encodeCellFunctions(
        CellDesc const& cell, SignalCellData& signal, SensorCellData& sensor, MuscleCellData& muscle, std::vector<SignalEntryData>& entries)
    {
        signal.type = UInt(cell.getCellType());
        if (cell.getCellType() == CellType_Sensor)
        {
            auto const& description = std::get<SensorDesc>(cell._cellType);
            sensor.mode = UInt(description.getMode());
            sensor.flags = (description._autoTrigger ? UInt(SENSOR_AUTO_TRIGGER) : 0u)
                | (description._tagForAttackers ? UInt(SENSOR_TAG_FOR_ATTACKERS) : 0u);
            sensor.minRange = std::uint16_t(description._minRange);
            sensor.maxRange = std::uint16_t(description._maxRange);
            if (description._lastMatch)
            {
                sensor.lastMatchAvailable = 1;
                sensor.lastMatchCreatureIdPart = description._lastMatch->_creatureIdPart;
                sensor.lastMatchPosition = {description._lastMatch->_pos.x, description._lastMatch->_pos.y};
            }
            if (sensor.mode == SENSOR_ENERGY)
            {
                sensor.minDensity = std::get<DetectEnergyDesc>(description._mode)._minDensity;
            }
            else if (sensor.mode == SENSOR_FREE_CELL)
            {
                auto const& mode = std::get<DetectFreeCellDesc>(description._mode);
                sensor.minDensity = mode._minDensity;
                sensor.restrictToColors = std::uint16_t(mode._restrictToColors);
            }
            else if (sensor.mode == SENSOR_CREATURE)
            {
                auto const& mode = std::get<DetectCreatureDesc>(description._mode);
                sensor.minNumCells = std::uint16_t(mode._minNumCells.value_or(0));
                sensor.maxNumCells = std::uint16_t(mode._maxNumCells.value_or(0));
                sensor.restrictToColors = std::uint16_t(mode._restrictToColors);
                sensor.restrictToLineage = UInt(mode._restrictToLineage);
            }
        }
        else if (cell.getCellType() == CellType_Attacker)
        {
            auto const& attacker = std::get<AttackerDesc>(cell._cellType);
            signal.mode = UInt(attacker.getMode());
            if (signal.mode == ATTACK_FREE_CELL)
            {
                signal.attackColors = std::uint16_t(std::get<AttackFreeCellDesc>(attacker._mode)._restrictToColors);
            }
        }
        else if (cell.getCellType() == CellType_Injector)
        {
            signal.injectorGeneIndex = std::uint16_t(std::get<InjectorDesc>(cell._cellType)._geneIndex);
        }
        else if (cell.getCellType() == CellType_Reconnector)
        {
            auto const& reconnector = std::get<ReconnectorDesc>(cell._cellType);
            signal.mode = UInt(reconnector.getMode());
            if (signal.mode == RECONNECT_FREE_CELL)
            {
                signal.reconnectorColors = std::uint16_t(std::get<ReconnectFreeCellDesc>(reconnector._mode)._restrictToColors);
            }
            else if (signal.mode == RECONNECT_CREATURE)
            {
                auto const& mode = std::get<ReconnectCreatureDesc>(reconnector._mode);
                signal.reconnectorColors = std::uint16_t(mode._restrictToColors);
                signal.reconnectorMinCells = UInt(mode._minNumCells.value_or(0));
                signal.reconnectorMaxCells = UInt(mode._maxNumCells.value_or(0));
                signal.lineageRestriction = UInt(mode._restrictToLineage);
            }
        }
        else if (cell.getCellType() == CellType_Detonator)
        {
            auto const& detonator = std::get<DetonatorDesc>(cell._cellType);
            signal.detonatorState = UInt(detonator._state);
            signal.detonatorCountdown = detonator._countdown;
        }
        else if (cell.getCellType() == CellType_Muscle)
        {
            muscle = toMuscleData(std::get<MuscleDesc>(cell._cellType));
        }
        else if (cell.getCellType() == CellType_Defender)
        {
            signal.mode = UInt(std::get<DefenderDesc>(cell._cellType)._mode);
        }
        else if (cell.getCellType() == CellType_Depot)
        {
            auto const& depot = std::get<DepotDesc>(cell._cellType);
            signal.depotLimit = depot._storageLimit;
            signal.depotStored = depot._storedUsableEnergy;
        }
        else if (cell.getCellType() == CellType_Communicator)
        {
            auto const& communicator = std::get<CommunicatorDesc>(cell._cellType);
            signal.mode = UInt(communicator.getMode());
            if (signal.mode == COMMUNICATOR_SENDER)
            {
                auto const& sender = std::get<SenderDesc>(communicator._mode);
                signal.senderRange = std::uint8_t(sender._range);
                signal.flags = sender._oneway ? UInt(COMMUNICATOR_ONEWAY) : 0u;
            }
            else
            {
                auto const& receiver = std::get<ReceiverDesc>(communicator._mode);
                signal.receiverColors = std::uint16_t(receiver._restrictToColors);
                signal.lineageRestriction = UInt(receiver._restrictToLineage);
            }
        }
        else if (cell.getCellType() == CellType_Generator)
        {
            auto const& generator = std::get<GeneratorDesc>(cell._cellType);
            signal.mode = UInt(generator.getMode());
            signal.flags = generator._additive ? UInt(SIGNAL_ADDITIVE) : 0u;
            signal.minimum = generator._minValue;
            signal.maximum = generator._maxValue;
            signal.timeOffset = generator._timeOffset;
            signal.numPulses = UInt(generator._numPulses);
            signal.period = signal.mode == GENERATOR_SQUARE ? std::get<SquareSignalDesc>(generator._mode)._period
                                                          : std::get<SawtoothSignalDesc>(generator._mode)._period;
        }
        else if (cell.getCellType() == CellType_Memory)
        {
            auto const& memory = std::get<MemoryDesc>(cell._cellType);
            if (memory._signalEntries.size() > MEMORY_ENTRY_LIMIT || entries.size() >= INVALID_INDEX - UInt(MEMORY_ENTRY_LIMIT))
            {
                throw std::length_error("ALIEN memory-cell storage exceeds Metal limits");
            }
            signal.mode = UInt(memory.getMode());
            signal.channelMask = memory._channelBitMask;
            signal.entryStart = UInt(entries.size());
            signal.entryCount = UInt(memory._signalEntries.size());
            entries.resize(entries.size() + MEMORY_ENTRY_LIMIT);
            for (std::size_t i = 0; i < memory._signalEntries.size(); ++i)
            {
                auto const& channels = memory._signalEntries.at(i)._channels;
                if (channels.size() != NEURAL_SIGNAL_COUNT)
                {
                    throw std::invalid_argument("ALIEN memory entries must contain eight channels");
                }
                std::ranges::copy(channels, entries.at(signal.entryStart + i).channels);
            }
            if (signal.mode == MEMORY_DELAY)
            {
                auto const& delay = std::get<SignalDelayDesc>(memory._mode);
                signal.delay = std::uint8_t(delay._delay);
                signal.initialized = std::uint8_t(delay._numSignalEntriesInitialized);
                signal.ringIndex = std::uint8_t(delay._ringBufferIndex);
                if (signal.delay != 0 && signal.entryCount == signal.delay && signal.initialized < signal.delay)
                {
                    auto firstWritten = (signal.ringIndex + signal.delay - signal.initialized) % signal.delay;
                    for (UInt j = 0; j < signal.entryCount; ++j)
                    {
                        if ((j + signal.delay - firstWritten) % signal.delay >= signal.initialized)
                        {
                            for (auto& value : entries.at(signal.entryStart + j).channels)
                            {
                                if (!std::isfinite(value))
                                {
                                    value = 0;
                                }
                            }
                        }
                    }
                }
            }
            else if (signal.mode == MEMORY_RECORDER)
            {
                auto const& recorder = std::get<SignalRecorderDesc>(memory._mode);
                signal.flags = recorder._readOnly ? UInt(SIGNAL_READ_ONLY) : 0u;
                signal.recorderState = UInt(recorder._state);
                signal.written = std::uint8_t(recorder._numWrittenSignalEntries);
                signal.read = std::uint8_t(recorder._numReadSignalEntries);
            }
            else if (signal.mode == MEMORY_STORAGE)
            {
                signal.flags = std::get<SignalStorageDesc>(memory._mode)._readOnly ? UInt(SIGNAL_READ_ONLY) : 0u;
            }
            else
            {
                signal.newSignalWeight = std::get<SignalIntegratorDesc>(memory._mode)._newSignalWeight;
            }
        }
    }
}
