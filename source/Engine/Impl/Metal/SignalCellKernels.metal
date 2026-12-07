#include "MetalMath.h"

using namespace metal;
using namespace AlienMetal;

static_assert(sizeof(SignalCellData) == 124 && sizeof(SignalEntryData) == 32, "Signal cell layouts must match the host");

inline bool signalCellReady(uint index, device const ParticleProperties* properties, device const CellStateData* cells)
{
    return properties[index].type == CELL_PARTICLE && cells[index].state != BIOLOGY_UNDER_CONSTRUCTION
        && cells[index].state != BIOLOGY_BEING_ACTIVATED && cells[index].activationTime == 0;
}

kernel void processGenerators(
    device const ParticleProperties* properties [[buffer(0)]],
    device const CellStateData* cells [[buffer(1)]],
    device SignalCellData* data [[buffer(2)]],
    device NeuralStateData* states [[buffer(3)]],
    constant CellFunctionParameters& arguments [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.physics.particleCount || data[index].type != SIGNAL_GENERATOR_CELL || !signalCellReady(index, properties, cells))
    {
        return;
    }
    auto generator = data[index];
    if (generator.period <= 0)
    {
        return;
    }
    auto phase = (generator.numPulses + uint(generator.timeOffset)) % uint(generator.period);
    auto value = generator.mode == GENERATOR_SQUARE
        ? (phase < uint(generator.period / 2) ? generator.maximum : generator.minimum)
        : generator.minimum + (generator.maximum - generator.minimum) * float(phase) / float(generator.period);
    if ((generator.flags & SIGNAL_ADDITIVE) != 0)
    {
        value += states[index].activity.signals[0];
    }
    states[index].activity.signals[0] = max(-2.0f, min(2.0f, value));
    generator.numPulses += CELL_FUNCTION_INTERVAL;
    if (generator.numPulses >= uint(generator.period))
    {
        generator.numPulses -= uint(generator.period);
    }
    data[index] = generator;
}

kernel void processMemoryCells(
    device const ParticleProperties* properties [[buffer(0)]],
    device const CellStateData* cells [[buffer(1)]],
    device SignalCellData* data [[buffer(2)]],
    device SignalEntryData* entries [[buffer(3)]],
    device NeuralStateData* states [[buffer(4)]],
    constant CellFunctionParameters& arguments [[buffer(5)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.physics.particleCount || data[index].type != SIGNAL_MEMORY_CELL || !signalCellReady(index, properties, cells))
    {
        return;
    }
    auto memory = data[index];
    auto input = states[index].activity;
    if (memory.mode == MEMORY_INTEGRATOR)
    {
        if (memory.entryCount != 1)
        {
            memory.entryCount = 1;
            for (uint i = 0; i < NEURAL_SIGNAL_COUNT; ++i)
            {
                entries[memory.entryStart].channels[i] = input.signals[i];
            }
        }
        else
        {
            for (uint i = 0; i < NEURAL_SIGNAL_COUNT; ++i)
            {
                auto previous = entries[memory.entryStart].channels[i];
                auto value = fma(memory.newSignalWeight, input.signals[i], (1.0f - memory.newSignalWeight) * previous);
                entries[memory.entryStart].channels[i] = value;
                if ((memory.channelMask & (1u << i)) != 0)
                {
                    states[index].activity.signals[i] = value;
                }
            }
        }
    }
    else if (memory.mode == MEMORY_DELAY)
    {
        if (memory.delay == 0)
        {
            return;
        }
        if (memory.entryCount != memory.delay)
        {
            memory.entryCount = memory.delay;
            memory.initialized = 0;
            memory.ringIndex = 0;
            for (uint i = 0; i < memory.entryCount; ++i)
            {
                entries[memory.entryStart + i] = SignalEntryData{};
            }
        }
        auto slot = memory.entryStart + memory.ringIndex;
        auto previous = entries[slot];
        for (uint i = 0; i < NEURAL_SIGNAL_COUNT; ++i)
        {
            entries[slot].channels[i] = input.signals[i];
            if (memory.initialized == memory.entryCount && (memory.channelMask & (1u << i)) != 0)
            {
                states[index].activity.signals[i] = previous.channels[i];
            }
        }
        memory.ringIndex = (memory.ringIndex + 1u) % memory.entryCount;
        if (memory.initialized < memory.entryCount)
        {
            ++memory.initialized;
        }
    }
    else if (memory.entryCount != 0 && memory.mode == MEMORY_RECORDER)
    {
        if (memory.written > memory.entryCount)
        {
            memory.written = 0;
        }
        if (memory.read >= memory.written || memory.read >= memory.entryCount)
        {
            memory.read = 0;
        }
        auto readOnly = (memory.flags & SIGNAL_READ_ONLY) != 0;
        if (memory.recorderState == 0)
        {
            if (input.signals[0] > 0.1f && !readOnly)
            {
                memory.written = 0;
                memory.recorderState = 1;
            }
            else if (input.signals[0] < -0.1f || (readOnly && abs(input.signals[0]) > 0.1f))
            {
                memory.read = 0;
                memory.recorderState = 2;
            }
        }
        if (memory.recorderState == 1)
        {
            if (memory.written < memory.entryCount)
            {
                for (uint i = 0; i < NEURAL_SIGNAL_COUNT; ++i)
                {
                    entries[memory.entryStart + memory.written].channels[i] = input.signals[i];
                }
                ++memory.written;
            }
            if (memory.written >= memory.entryCount)
            {
                memory.recorderState = 0;
            }
        }
        else if (memory.recorderState == 2)
        {
            if (memory.read < memory.written)
            {
                for (uint i = 0; i < NEURAL_SIGNAL_COUNT; ++i)
                {
                    if ((memory.channelMask & (1u << i)) != 0)
                    {
                        states[index].activity.signals[i] = entries[memory.entryStart + memory.read].channels[i];
                    }
                }
                ++memory.read;
            }
            if (memory.read >= memory.written)
            {
                memory.read = 0;
                memory.recorderState = 0;
            }
        }
    }
    else if (memory.entryCount != 0 && memory.mode == MEMORY_STORAGE)
    {
        auto slot = uint(min(float(memory.entryCount - 1u), abs(input.signals[0]) * float(memory.entryCount - 1u) + 0.5f));
        if ((memory.flags & SIGNAL_READ_ONLY) != 0 || input.signals[0] >= 0.0f)
        {
            for (uint i = 0; i < NEURAL_SIGNAL_COUNT; ++i)
            {
                if ((memory.channelMask & (1u << i)) != 0)
                {
                    states[index].activity.signals[i] = entries[memory.entryStart + slot].channels[i];
                }
            }
        }
        else
        {
            for (uint i = 0; i < NEURAL_SIGNAL_COUNT; ++i)
            {
                entries[memory.entryStart + slot].channels[i] = input.signals[i];
            }
        }
    }
    data[index] = memory;
}
