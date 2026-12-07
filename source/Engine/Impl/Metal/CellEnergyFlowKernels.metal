#include "MetalMath.h"

using namespace metal;
using namespace AlienMetal;

static_assert(sizeof(EnergyFlowProposal) == 16, "Energy flow proposal layout must match the host");

inline float cellFlowAddEnergy(device float* energy, float amount)
{
    auto bits = reinterpret_cast<device atomic_uint*>(energy);
    auto expected = atomic_load_explicit(bits, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(bits, &expected, as_type<uint>(as_type<float>(expected) + amount),
        memory_order_relaxed, memory_order_relaxed))
    {
    }
    return as_type<float>(expected);
}

kernel void proposeCellEnergyFlow(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device const Connection* connections [[buffer(2)]],
    device const CellStateData* cells [[buffer(3)]],
    coherent(device) device const ObjectEnergy* energies [[buffer(4)]],
    device const Layer* layers [[buffer(5)]],
    device EnergyFlowProposal* proposals [[buffer(6)]],
    constant EnergyFlowParameters& arguments [[buffer(7)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.physics.particleCount)
    {
        return;
    }
    proposals[index] = {INVALID_INDEX, 0.0f, 0.0f, 0.0f};
    auto object = particles[index];
    if (properties[index].type != CELL_PARTICLE || object.connectionCount == 0)
    {
        return;
    }
    auto slot = uint(arguments.timestep % 60u) % object.connectionCount;
    auto other = connections[object.connectionStart + slot].particleIndex;
    if (other == index || properties[other].type != CELL_PARTICLE)
    {
        return;
    }
    auto cell = cells[index];
    auto neighbor = cells[other];
    auto color = properties[index].color;
    auto otherColor = properties[other].color;
    auto minimum = arguments.minCellEnergy[color];
    for (uint i = 0; i < arguments.physics.layerCount; ++i)
    {
        if ((layers[i].flags & LAYER_MIN_CELL_ENERGY_ENABLED) != 0)
        {
            auto weight = layerWeight(layers[i], object.position, arguments.physics.worldSize);
            minimum = minimum * weight + layers[i].minCellEnergy[color] * (1.0f - weight);
        }
    }
    auto normal = arguments.normalCellEnergy[color];
    auto needsEnergy = constructorNeedsEnergy(index, particles, properties, connections, cells, energies);
    auto otherNeedsEnergy = constructorNeedsEnergy(other, particles, properties, connections, cells, energies);
    auto source = energies[index].usableEnergy;
    auto target = energies[other].usableEnergy;
    float flow = 0.0f;
    if (source < normal || needsEnergy == otherNeedsEnergy)
    {
        flow = max((source - target) / 2.0f, 0.0f);
    }
    else if (!needsEnergy && otherNeedsEnergy && source > normal)
    {
        flow = source - normal;
    }
    flow = min(2.0f, flow);
    proposals[index] = {other, flow, 0.0f, minimum};
    if (cell.state == BIOLOGY_READY && neighbor.state == BIOLOGY_READY && energies[other].energy < 100.0f)
    {
        float maxFlow = 0.0f;
        float rawFlow = 0.0f;
        if ((energies[other].flags & ENERGY_DIGESTOR) != 0)
        {
            maxFlow = neighbor.rawEnergyConductivity * arguments.maxRawEnergyConductivity[otherColor] * 3.0f;
            if ((energies[index].flags & ENERGY_DIGESTOR) != 0)
            {
                maxFlow += cell.rawEnergyConductivity * arguments.maxRawEnergyConductivity[color] * 3.0f;
                auto conversion = 1.0f - cell.rawEnergyConductivity;
                auto otherConversion = 1.0f - neighbor.rawEnergyConductivity;
                if (conversion == 0.0f && otherConversion == 0.0f)
                {
                    conversion = 1.0f;
                    otherConversion = 1.0f;
                }
                auto targetEnergy = (energies[index].energy + energies[other].energy) * conversion / (conversion + otherConversion);
                rawFlow = max(energies[index].energy - targetEnergy, 0.0f);
            }
            else
            {
                rawFlow = energies[index].energy;
            }
        }
        rawFlow = min(maxFlow, rawFlow);
        proposals[index].raw = rawFlow;
    }
}

kernel void commitCellEnergyFlow(
    device ObjectEnergy* energies [[buffer(0)]],
    device const EnergyFlowProposal* proposals [[buffer(1)]],
    constant EnergyFlowParameters& arguments [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.physics.particleCount)
    {
        return;
    }
    auto proposal = proposals[index];
    if (proposal.target == INVALID_INDEX)
    {
        return;
    }
    if (proposal.usable > 0.0f)
    {
        auto original = cellFlowAddEnergy(&energies[index].usableEnergy, -proposal.usable);
        if (original < proposal.minimum)
        {
            cellFlowAddEnergy(&energies[index].usableEnergy, proposal.usable);
        }
        else
        {
            cellFlowAddEnergy(&energies[proposal.target].usableEnergy, proposal.usable);
        }
    }
    if (proposal.raw > 0.0f)
    {
        auto original = cellFlowAddEnergy(&energies[index].energy, -proposal.raw);
        if (original < 0.0f)
        {
            cellFlowAddEnergy(&energies[index].energy, proposal.raw);
        }
        else
        {
            cellFlowAddEnergy(&energies[proposal.target].energy, proposal.raw);
        }
    }
}
