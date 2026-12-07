#include "MetalMath.h"

using namespace metal;
using namespace AlienMetal;

static_assert(sizeof(TransformationParameters) == 320, "Transformation layout must match the host");

kernel void proposeEnergyTransformations(
    device const EnergyParticle* energies [[buffer(0)]],
    device const EnergyMetadata* metadata [[buffer(1)]],
    device uint* flags [[buffer(2)]],
    constant TransformationParameters& arguments [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.energy.capacity)
    {
        flags[index] = index < arguments.energy.count && metadata[index].alive != 0
                && energies[index].energy >= arguments.thresholds[energies[index].color]
            ? 1u : 0u;
    }
}

kernel void countEnergyTransformations(
    device const uint* flags [[buffer(0)]],
    device const uint* offsets [[buffer(1)]],
    device const uint* radiation [[buffer(2)]],
    device const uint* splits [[buffer(3)]],
    device const uint* inflow [[buffer(4)]],
    device const uint* attackRadiation [[buffer(5)]],
    device const uint* injections [[buffer(6)]],
    device uint* result [[buffer(7)]],
    device const uint* muscleRadiation [[buffer(8)]],
    device const uint* removals [[buffer(9)]],
    constant TransformationParameters& arguments [[buffer(10)]],
    uint index [[thread_position_in_grid]])
{
    if (index == 0 && arguments.energy.count != 0)
    {
        auto last = arguments.energy.count - 1;
        auto count = offsets[last] + flags[last];
        auto preceding = ulong(radiation[0]) + ulong(splits[0]) + ulong(inflow[0]) + ulong(attackRadiation[0]) + ulong(injections[3]) + ulong(muscleRadiation[0]) + ulong(removals[0]);
        auto invalidStart = arguments.nextId == 0 || preceding > ~ulong(0) - arguments.nextId;
        auto firstId = invalidStart ? 0ul : arguments.nextId + preceding;
        auto exhausted = count != 0 && (firstId == 0 || ulong(count - 1) > ~ulong(0) - firstId);
        auto objectCount = ulong(arguments.energy.physics.particleCount) + ulong(count);
        auto overflow = objectCount >= ulong(INVALID_INDEX)
            || ((arguments.allocationFlags & 1u) != 0 && objectCount * CONNECTION_LIMIT >= ulong(INVALID_INDEX));
        result[0] = exhausted || overflow ? 0u : count;
        result[1] = overflow ? 2u : (exhausted ? 1u : 0u);
    }
}

kernel void commitEnergyTransformations(
    device const EnergyParticle* energies [[buffer(0)]],
    device EnergyMetadata* metadata [[buffer(1)]],
    device const uint* flags [[buffer(2)]],
    device const uint* offsets [[buffer(3)]],
    device const uint* result [[buffer(4)]],
    device Particle* particles [[buffer(5)]],
    device ParticleProperties* properties [[buffer(6)]],
    device ObjectEnergy* objectEnergies [[buffer(7)]],
    device float* densities [[buffer(8)]],
    device float2* initialAccelerations [[buffer(9)]],
    device float2* updatedAccelerations [[buffer(10)]],
    device IndexRange* incomingRanges [[buffer(11)]],
    device RandomState* randomStates [[buffer(12)]],
    device RandomState* radiationRandomStates [[buffer(13)]],
    device uint* forceDecayFlags [[buffer(14)]],
    device uint* rigidLabels [[buffer(15)]],
    device RigidCluster* rigidClusters [[buffer(16)]],
    device const uint* radiation [[buffer(17)]],
    device const uint* splits [[buffer(18)]],
    device const uint* inflow [[buffer(19)]],
    device CellStateData* cellStates [[buffer(20)]],
    device NeuralStateData* neuralStates [[buffer(21)]],
    device SignalCellData* signalCells [[buffer(22)]],
    device SensorCellData* sensorCells [[buffer(23)]],
    device const uint* attackRadiation [[buffer(24)]],
    device const uint* injections [[buffer(25)]],
    device MuscleCellData* muscleCells [[buffer(26)]],
    device const uint* muscleRadiation [[buffer(27)]],
    device MuscleResult* muscleResults [[buffer(28)]],
    device const uint* removals [[buffer(29)]],
    constant TransformationParameters& arguments [[buffer(30)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.energy.count || flags[index] == 0 || result[1] != 0)
    {
        return;
    }
    auto energy = energies[index];
    auto destination = arguments.energy.physics.particleCount + offsets[index];
    auto id = arguments.nextId + ulong(radiation[0]) + ulong(splits[0]) + ulong(inflow[0]) + ulong(attackRadiation[0]) + ulong(injections[3]) + ulong(muscleRadiation[0]) + ulong(removals[0]) + ulong(offsets[index]);
    auto random = makeRandom(arguments.randomSeed ^ id ^ 0x94d049bb133111ebull, id);
    auto connectionStart = (arguments.allocationFlags & 1u) != 0 ? destination * CONNECTION_LIMIT : arguments.energy.physics.connectionCount;
    particles[destination] = {energy.position, energy.velocity, randomUnit(random), 0u, connectionStart, 0u};
    properties[destination] = {FREE_CELL_PARTICLE, 0u, 0u, 0u, energy.color};
    objectEnergies[destination] = {energy.energy, 0u, 0.0f, 0u, id};
    cellStates[destination] = {BIOLOGY_READY, 0u, 0u, 0u, BIOLOGY_UNSET_FRONT_ANGLE, 0u, INVALID_INDEX, 0u, BIOLOGY_NO_CONSTRUCTED_CELL};
    cellStates[destination].constructorOffspringIndex = INVALID_INDEX;
    neuralStates[destination] = NeuralStateData{};
    signalCells[destination] = SignalCellData{};
    resetPackedCell(sensorCells, destination);
    muscleResults[destination] = MuscleResult{};
    muscleCells[destination] = {MUSCLE_AUTO_BENDING, 0.2f, 0.8f, BIOLOGY_UNSET_FRONT_ANGLE, 0.0f, 0.0f, 1u, 0u, float2(0.0f)};
    densities[destination] = 1.0f;
    initialAccelerations[destination] = float2(0.0f);
    updatedAccelerations[destination] = float2(0.0f);
    incomingRanges[destination] = {0u, 0u};
    randomStates[destination] = makeRandom(arguments.randomSeed, ulong(destination));
    forceDecayFlags[destination] = 0u;
    if ((arguments.allocationFlags & 2u) != 0)
    {
        radiationRandomStates[destination] = makeRandom(arguments.randomSeed ^ id ^ 0x9e3779b97f4a7c15ull, ulong(destination));
    }
    if ((arguments.allocationFlags & 4u) != 0)
    {
        rigidLabels[destination] = INVALID_INDEX;
        rigidClusters[destination] = {};
    }
    metadata[index].alive = 0u;
}
