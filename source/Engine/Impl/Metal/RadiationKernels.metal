#include "MetalMath.h"

using namespace metal;
using namespace AlienMetal;

static_assert(sizeof(RadiationParameters) == 448, "Radiation layout must match the host");
static_assert(sizeof(AgingParameters) == 336, "Aging layout must match the host");

kernel void proposeObjectRadiation(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device const ObjectEnergy* energies [[buffer(2)]],
    device RandomState* randomStates [[buffer(3)]],
    device const Layer* layers [[buffer(4)]],
    device uint* flags [[buffer(5)]],
    device float2* losses [[buffer(6)]],
    device EnergyParticle* proposals [[buffer(7)]],
    device const RadiationSource* sources [[buffer(8)]],
    device const uint* activeSources [[buffer(9)]],
    constant RadiationParameters& arguments [[buffer(10)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.objectCount)
    {
        return;
    }
    flags[index] = 0u;
    losses[index] = float2(0.0f);
    auto object = particles[index];
    auto property = properties[index];
    if ((object.flags & STATIC_PARTICLE) != 0 || property.type == SOLID_PARTICLE || property.type == FLUID_PARTICLE)
    {
        return;
    }
    auto random = randomStates[index];
    if (randomUnit(random) < arguments.probability)
    {
        auto state = energies[index];
        auto usable = property.type == CELL_PARTICLE ? state.usableEnergy : 0.0f;
        auto raw = state.energy;
        auto color = property.color;
        auto strength = arguments.type1Strength[color];
        for (uint i = 0; i < arguments.physics.layerCount; ++i)
        {
            if ((layers[i].flags & LAYER_RADIATION_ENABLED) != 0)
            {
                auto weight = layerWeight(layers[i], object.position, arguments.physics.worldSize);
                strength = strength * weight + layers[i].radiationStrength[color] * (1.0f - weight);
            }
        }
        auto type1 = state.age > arguments.type1MinimumAge[color] ? strength : 0.0f;
        auto first = (type1 + (usable > arguments.type2Threshold[color] ? arguments.type2Strength[color] : 0.0f)) * usable;
        auto second = (type1 + (raw > arguments.type2Threshold[color] ? arguments.type2Strength[color] : 0.0f)) * raw;
        first = max(min(first / arguments.probability * randomUnit(random) * 2.0f, usable - 1.0f), 0.0f);
        second = max(min(second / arguments.probability * randomUnit(random) * 2.0f, raw - 1.0f), 0.0f);
        losses[index] = float2(first, second);
        if (first > 0.0f || second > 0.0f)
        {
            auto angle = randomUnit(random) * (2.0f * M_PI_F);
            auto velocity = object.velocity * arguments.velocityMultiplier + float2(sin(angle), -cos(angle)) * arguments.velocityPerturbation;
            auto speed = length(velocity);
            auto direction = speed > 1.0e-4f ? velocity / speed : float2(1.0f, 0.0f);
            auto position = wrapPosition(object.position + direction * 1.5f - velocity, arguments.physics.worldSize);
            routeRadiationThroughSource(sources, activeSources, arguments.sourceCount, position, velocity, random);
            proposals[index] = {wrapPosition(position, arguments.physics.worldSize), velocity, first + second, color};
            flags[index] = arguments.backflowEnabled != 0 || first + second > 1.0e-4f ? 1u : 0u;
        }
    }
    randomStates[index] = random;
}

kernel void commitObjectRadiation(
    device ObjectEnergy* energies [[buffer(0)]],
    device const uint* flags [[buffer(1)]],
    device const uint* offsets [[buffer(2)]],
    device const float2* losses [[buffer(3)]],
    device const EnergyParticle* proposals [[buffer(4)]],
    device EnergyParticle* output [[buffer(5)]],
    device EnergyMetadata* metadata [[buffer(6)]],
    device RandomState* randomStates [[buffer(7)]],
    device uint* result [[buffer(8)]],
    constant RadiationParameters& arguments [[buffer(9)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.objectCount)
    {
        return;
    }
    auto last = arguments.objectCount - 1;
    auto total = offsets[last] + flags[last];
    auto exhausted = total != 0 && (arguments.nextId == 0 || arguments.nextId > ~ulong(0) - ulong(total - 1));
    if (index == last)
    {
        result[0] = exhausted ? 0u : total;
        result[1] = exhausted ? 1u : 0u;
    }
    if (exhausted)
    {
        return;
    }
    energies[index].usableEnergy -= losses[index].x;
    energies[index].energy -= losses[index].y;
    if (flags[index] != 0)
    {
        auto destination = offsets[index];
        auto id = arguments.nextId + ulong(destination);
        output[destination] = proposals[index];
        metadata[destination] = {id, INVALID_INDEX, 1u};
        randomStates[destination] = makeRandom(arguments.randomSeed ^ id, id);
    }
}

kernel void appendObjectRadiation(
    device const EnergyParticle* radiation [[buffer(0)]],
    device const EnergyMetadata* metadata [[buffer(1)]],
    device const RandomState* randomStates [[buffer(2)]],
    device const uint* result [[buffer(3)]],
    device const uint* originalCount [[buffer(4)]],
    device EnergyParticle* output [[buffer(5)]],
    device EnergyMetadata* outputMetadata [[buffer(6)]],
    device RandomState* outputRandomStates [[buffer(7)]],
    device uint* finalCount [[buffer(8)]],
    constant Parameters& parameters [[buffer(9)]],
    uint index [[thread_position_in_grid]])
{
    auto count = result[0];
    auto base = *originalCount;
    if (index == 0)
    {
        *finalCount = base + count;
    }
    if (index < count && index < parameters.particleCount)
    {
        output[base + index] = radiation[index];
        outputMetadata[base + index] = metadata[index];
        outputRandomStates[base + index] = randomStates[index];
    }
}

kernel void advanceObjectAges(
    device const Particle* particles [[buffer(0)]],
    device ParticleProperties* properties [[buffer(1)]],
    device ObjectEnergy* energies [[buffer(2)]],
    device const Layer* layers [[buffer(3)]],
    device CellStateData* cellStates [[buffer(4)]],
    constant AgingParameters& arguments [[buffer(5)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.physics.particleCount && (particles[index].flags & STATIC_PARTICLE) == 0
        && (properties[index].type == FREE_CELL_PARTICLE || properties[index].type == CELL_PARTICLE))
    {
        ++energies[index].age;
        if (arguments.cellStatesEnabled != 0 && properties[index].type == CELL_PARTICLE
            && cellStates[index].state == BIOLOGY_READY && cellStates[index].activationTime > 0)
        {
            --cellStates[index].activationTime;
        }
        if (arguments.colorTransitionsEnabled != 0)
        {
            auto color = properties[index].color;
            auto transition = arguments.colorTransitions[color];
            for (uint layer = 0; layer < arguments.physics.layerCount; ++layer)
            {
                if ((layers[layer].flags & LAYER_COLOR_TRANSITION_ENABLED) != 0
                    && layerWeight(layers[layer], particles[index].position, arguments.physics.worldSize) < 1.0e-4f)
                {
                    transition = layers[layer].colorTransitions[color];
                    break;
                }
            }
            if (transition.duration > 0 && energies[index].age > uint(transition.duration))
            {
                properties[index].color = transition.targetColor;
                energies[index].age = 0u;
            }
        }
    }
}
