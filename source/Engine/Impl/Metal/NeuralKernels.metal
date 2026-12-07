#include "MetalMath.h"

using namespace metal;
using namespace AlienMetal;

static_assert(sizeof(NeuralNetworkData) == 312 && sizeof(NeuralStateData) == 72 && sizeof(CellFunctionParameters) == 336,
    "Neural layouts must match the host");

inline float activateNeuron(uint function, float value)
{
    switch (function)
    {
    case NEURAL_TANH:
        return tanh(value);
    case NEURAL_BINARY_STEP:
        return value >= 1.0e-4f ? 1.0f : 0.0f;
    case NEURAL_IDENTITY:
        return value;
    case NEURAL_ABS:
        return abs(value);
    case NEURAL_GAUSSIAN:
        return exp(-2.0f * value * value);
    case NEURAL_MOD:
        return fmod(fmod(value + 1.0f, 2.0f) + 2.0f, 2.0f) - 1.0f;
    }
    return 0.0f;
}

kernel void calculateNeuralSignals(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device const Connection* connections [[buffer(2)]],
    device const CellStateData* cells [[buffer(3)]],
    device const ObjectEnergy* energies [[buffer(4)]],
    device const NeuralNetworkData* networks [[buffer(5)]],
    device const NeuralStateData* states [[buffer(6)]],
    device NeuralActivityData* future [[buffer(7)]],
    device const uint* networkIndices [[buffer(8)]],
    constant CellFunctionParameters& arguments [[buffer(9)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.physics.particleCount || properties[index].type != CELL_PARTICLE || cells[index].state == BIOLOGY_UNDER_CONSTRUCTION)
    {
        return;
    }
    auto object = particles[index];
    device const auto& network = networks[networkIndices[index]];
    float inputs[NEURAL_INPUT_COUNT];
    for (uint channel = 0; channel < NEURAL_SIGNAL_COUNT; ++channel)
    {
        float accumulated = 0.0f;
        for (uint i = 0; i < object.connectionCount; ++i)
        {
            auto other = connections[object.connectionStart + i].particleIndex;
            if (properties[other].type == CELL_PARTICLE && cells[other].state != BIOLOGY_UNDER_CONSTRUCTION)
            {
                accumulated = fma(states[other].activity.signals[channel], network.connectionWeights[i], accumulated);
            }
        }
        inputs[channel] = accumulated;
    }
    for (uint channel = 0; channel < NEURAL_MEMORY_COUNT; ++channel)
    {
        inputs[NEURAL_SIGNAL_COUNT + channel] = states[index].activity.memory[channel];
    }
    inputs[12] = min(2.0f, energies[index].usableEnergy / max(1.0e-4f, arguments.normalCellEnergy[properties[index].color]));
    inputs[13] = states[index].event == CELL_EVENT_ATTACKED && states[index].eventCounter > 0 ? 1.0f : 0.0f;
    inputs[14] = min(1.0f, float(energies[index].age) / 100000.0f);
    inputs[15] = min(2.0f, length(object.velocity) * 20.0f);
    auto gateOpen = inputs[0] > 0.1f;
    for (uint row = 0; row < NEURAL_OUTPUT_COUNT; ++row)
    {
        auto memoryRow = row >= NEURAL_SIGNAL_COUNT;
        if (memoryRow && !gateOpen)
        {
            future[index].memory[row - NEURAL_SIGNAL_COUNT] = states[index].activity.memory[row - NEURAL_SIGNAL_COUNT];
            continue;
        }
        float result = 0.0f;
        for (uint column = 0; column < NEURAL_INPUT_COUNT; ++column)
        {
            if (!memoryRow || column != 0)
            {
                auto weight = float(network.weights[row * NEURAL_INPUT_COUNT + column]) / 32.0f;
                result = fma(weight, inputs[column], result);
            }
        }
        result += network.biases[row];
        result = max(-2.0f, min(2.0f, activateNeuron(network.activationFunctions[row], result)));
        if (memoryRow)
        {
            future[index].memory[row - NEURAL_SIGNAL_COUNT] = result;
        }
        else
        {
            future[index].signals[row] = result;
        }
    }
}

kernel void applyNeuralSignals(
    device const ParticleProperties* properties [[buffer(0)]],
    device const CellStateData* cells [[buffer(1)]],
    device NeuralStateData* states [[buffer(2)]],
    device const NeuralActivityData* future [[buffer(3)]],
    constant CellFunctionParameters& arguments [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.physics.particleCount || properties[index].type != CELL_PARTICLE)
    {
        return;
    }
    if (cells[index].state == BIOLOGY_UNDER_CONSTRUCTION)
    {
        states[index].highlightIntensity = 0;
        return;
    }
    auto deviation = abs(states[index].activity.signals[0] - future[index].signals[0]);
    deviation += states[index].event == CELL_EVENT_ATTACKED && states[index].eventCounter > 0 ? 1.0f : 0.0f;
    states[index].highlightIntensity = uint(min(255.0f, deviation * 255.0f / 2.0f));
    states[index].activity = future[index];
}

kernel void updateCellEvents(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device NeuralStateData* states [[buffer(2)]],
    constant CellFunctionParameters& arguments [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.physics.particleCount
        && (properties[index].type == CELL_PARTICLE || properties[index].type == FREE_CELL_PARTICLE) && states[index].eventCounter > 0)
    {
        --states[index].eventCounter;
        if (states[index].event == CELL_EVENT_ATTACKED)
        {
            states[index].eventPosition = wrapPosition(states[index].eventPosition
                + particles[index].velocity * (arguments.physics.timestepSize * float(CELL_FUNCTION_INTERVAL)), arguments.physics.worldSize);
        }
    }
}

kernel void convertDigestorEnergy(
    device const ParticleProperties* properties [[buffer(0)]],
    device const CellStateData* cells [[buffer(1)]],
    device ObjectEnergy* energies [[buffer(2)]],
    constant CellFunctionParameters& arguments [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.physics.particleCount && properties[index].type == CELL_PARTICLE && (energies[index].flags & ENERGY_DIGESTOR) != 0
        && cells[index].state != BIOLOGY_UNDER_CONSTRUCTION && cells[index].state != BIOLOGY_BEING_ACTIVATED && cells[index].activationTime == 0)
    {
        auto limit = (1.0f - cells[index].rawEnergyConductivity) * arguments.maxRawEnergyConversion[properties[index].color] * float(CELL_FUNCTION_INTERVAL);
        auto converted = min(energies[index].energy, limit);
        energies[index].energy -= converted;
        energies[index].usableEnergy += converted;
    }
}
