#include "MetalMath.h"

using namespace metal;
using namespace AlienMetal;

static_assert(sizeof(EnergyParticle) == 24 && sizeof(EnergyParameters) == 256, "Energy layouts must match the host");
static_assert(sizeof(EnergyMetadata) == 16, "Energy metadata layout must match the host");
static_assert(sizeof(ObjectEnergy) == 24, "Object energy layout must match the host");
static_assert(sizeof(EnergySplitParameters) == 320, "Energy split layout must match the host");

kernel void resetEnergyGrid(
    device atomic_uint* heads [[buffer(0)]],
    constant Parameters& parameters [[buffer(1)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.gridCellCount)
    {
        atomic_store_explicit(&heads[index], 0u, memory_order_relaxed);
    }
}

kernel void fillEnergyGrid(
    device const EnergyParticle* energies [[buffer(0)]],
    device atomic_uint* heads [[buffer(1)]],
    constant EnergyParameters& arguments [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.count)
    {
        return;
    }
    auto position = wrapPosition(energies[index].position, arguments.physics.worldSize);
    auto x = min(uint(position.x), arguments.physics.gridWidth - 1);
    auto y = min(uint(position.y), arguments.physics.gridHeight - 1);
    atomic_fetch_max_explicit(&heads[x + y * arguments.physics.gridWidth], index + 1u, memory_order_relaxed);
}

kernel void prepareEnergyInteractions(
    device atomic_uint* locks [[buffer(0)]],
    device uint* mergeSuppression [[buffer(1)]],
    device uint* splitFlags [[buffer(2)]],
    constant EnergyParameters& arguments [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.count)
    {
        atomic_store_explicit(&locks[index], 0u, memory_order_relaxed);
        mergeSuppression[index] = 0u;
        splitFlags[index] = 0u;
    }
}

kernel void resetObjectEnergyLocks(
    device atomic_uint* locks [[buffer(0)]],
    constant Parameters& parameters [[buffer(1)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.particleCount)
    {
        atomic_store_explicit(&locks[index], 0u, memory_order_relaxed);
    }
}

kernel void mergeEnergyParticles(
    coherent(device) device EnergyParticle* energies [[buffer(0)]],
    coherent(device) device EnergyMetadata* metadata [[buffer(1)]],
    device const uint* heads [[buffer(2)]],
    coherent(device) device atomic_uint* locks [[buffer(3)]],
    device uint* mergeSuppression [[buffer(4)]],
    constant EnergyParameters& arguments [[buffer(5)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.count)
    {
        return;
    }
    auto position = energies[index].position;
    auto x = wrapCell(int(floor(position.x)), arguments.physics.gridWidth);
    auto y = wrapCell(int(floor(position.y)), arguments.physics.gridHeight);
    auto entry = heads[x + y * arguments.physics.gridWidth];
    if (entry == 0 || entry == index + 1)
    {
        return;
    }
    auto targetIndex = entry - 1;
    auto displacement = position - energies[targetIndex].position;
    if (dot(displacement, displacement) >= 0.5f)
    {
        return;
    }
    mergeSuppression[index] = 1u;
    if (!lockConnectionPair(locks, index, targetIndex))
    {
        return;
    }
    auto energy = energies[index].energy;
    auto targetEnergy = energies[targetIndex].energy;
    if (metadata[index].alive != 0 && metadata[targetIndex].alive != 0 && energy > 1.0e-4f && targetEnergy > 1.0e-4f)
    {
        auto factor = energy / (energy + targetEnergy);
        energies[targetIndex].velocity = energies[index].velocity * factor + energies[targetIndex].velocity * (1.0f - factor);
        energies[targetIndex].energy += energy;
        metadata[targetIndex].lastAbsorbedObject = INVALID_INDEX;
        energies[index].energy = 0;
        metadata[index].alive = 0;
    }
    unlockConnectionPair(locks, index, targetIndex);
}

kernel void absorbEnergyParticles(
    coherent(device) device EnergyParticle* energies [[buffer(0)]],
    coherent(device) device EnergyMetadata* metadata [[buffer(1)]],
    device const Particle* particles [[buffer(2)]],
    device const ParticleProperties* properties [[buffer(3)]],
    coherent(device) device ObjectEnergy* objectEnergies [[buffer(4)]],
    device const uint* gridHeads [[buffer(5)]],
    device const GridEntry* gridEntries [[buffer(6)]],
    device const Layer* layers [[buffer(7)]],
    coherent(device) device atomic_uint* energyLocks [[buffer(8)]],
    coherent(device) device atomic_uint* objectLocks [[buffer(9)]],
    device const uint* mergeSuppression [[buffer(10)]],
    constant EnergyParameters& arguments [[buffer(11)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.count || arguments.physics.particleCount == 0 || metadata[index].alive == 0 || mergeSuppression[index] != 0)
    {
        return;
    }
    constant auto& parameters = arguments.physics;
    auto position = energies[index].position + energies[index].velocity;
    auto x = wrapCell(int(floor(position.x)), parameters.gridWidth);
    auto y = wrapCell(int(floor(position.y)), parameters.gridHeight);
    auto entry = gridHeads[x + y * parameters.gridWidth];
    if (entry == INVALID_INDEX)
    {
        return;
    }
    auto objectIndex = gridEntries[entry].particleIndex;
    auto property = properties[objectIndex];
    auto object = particles[objectIndex];
    auto flags = objectEnergies[objectIndex].flags;
    if (property.type == SOLID_PARTICLE || property.type == FLUID_PARTICLE
        || ((object.flags & STATIC_PARTICLE) != 0 && (property.type != CELL_PARTICLE || (flags & ENERGY_DIGESTOR) == 0))
        || (property.type == CELL_PARTICLE && (flags & ENERGY_UNDER_CONSTRUCTION) != 0)
        || metadata[index].lastAbsorbedObject == objectIndex)
    {
        return;
    }
    auto absorption = parameters.radiationAbsorption[property.color];
    for (uint i = 0; i < parameters.layerCount; ++i)
    {
        if ((layers[i].flags & LAYER_ABSORPTION_ENABLED) != 0)
        {
            auto weight = layerWeight(layers[i], object.position, parameters.worldSize);
            absorption = absorption * weight + layers[i].radiationAbsorption[property.color] * (1.0f - weight);
        }
    }
    if (absorption < 1.0e-4f || atomic_exchange_explicit(&objectLocks[objectIndex], 1u, memory_order_relaxed) != 0)
    {
        return;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (atomic_exchange_explicit(&energyLocks[index], 1u, memory_order_relaxed) == 0)
    {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        auto energy = energies[index].energy;
        auto transfer = energy < 0.01f ? energy : energy * absorption;
        objectEnergies[objectIndex].energy += transfer;
        energies[index].energy -= transfer;
        if (energies[index].energy < 1.0e-4f)
        {
            metadata[index].alive = 0u;
        }
        else
        {
            metadata[index].lastAbsorbedObject = objectIndex;
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_store_explicit(&energyLocks[index], 0u, memory_order_relaxed);
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    atomic_store_explicit(&objectLocks[objectIndex], 0u, memory_order_relaxed);
}

kernel void countLivingEnergies(
    device const EnergyMetadata* metadata [[buffer(0)]],
    device uint* counts [[buffer(1)]],
    device const uint* splitFlags [[buffer(2)]],
    device const uint* splitResult [[buffer(3)]],
    constant EnergyParameters& arguments [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.capacity)
    {
        counts[index] = index < arguments.count ? metadata[index].alive + (splitResult[1] == 0 ? splitFlags[index] : 0u) : 0u;
    }
}

kernel void compactEnergyParticles(
    device const EnergyParticle* energies [[buffer(0)]],
    device const EnergyMetadata* metadata [[buffer(1)]],
    device const uint* counts [[buffer(2)]],
    device const uint* offsets [[buffer(3)]],
    device EnergyParticle* outputEnergies [[buffer(4)]],
    device EnergyMetadata* outputMetadata [[buffer(5)]],
    device uint* liveCount [[buffer(6)]],
    device const RandomState* randomStates [[buffer(7)]],
    device RandomState* outputRandomStates [[buffer(8)]],
    device const EnergyParticle* children [[buffer(9)]],
    device const EnergyMetadata* childMetadata [[buffer(10)]],
    device const RandomState* childRandomStates [[buffer(11)]],
    constant EnergyParameters& arguments [[buffer(12)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.count)
    {
        return;
    }
    if (counts[index] != 0)
    {
        auto destination = offsets[index];
        auto alive = metadata[index].alive;
        if (alive != 0)
        {
            outputEnergies[destination] = energies[index];
            outputMetadata[destination] = metadata[index];
            outputRandomStates[destination] = randomStates[index];
        }
        if (counts[index] > alive)
        {
            outputEnergies[destination + alive] = children[index];
            outputMetadata[destination + alive] = childMetadata[index];
            outputRandomStates[destination + alive] = childRandomStates[index];
        }
    }
    if (index == arguments.count - 1)
    {
        *liveCount = offsets[index] + counts[index];
    }
}

kernel void proposeEnergySplits(
    device const EnergyParticle* energies [[buffer(0)]],
    device const EnergyMetadata* metadata [[buffer(1)]],
    device RandomState* randomStates [[buffer(2)]],
    device uint* flags [[buffer(3)]],
    device float2* directions [[buffer(4)]],
    constant EnergySplitParameters& arguments [[buffer(5)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.energy.capacity)
    {
        return;
    }
    flags[index] = 0u;
    if (index >= arguments.energy.count || metadata[index].alive == 0)
    {
        return;
    }
    auto random = randomStates[index];
    auto sample = randomUnit(random);
    auto particle = energies[index];
    if (sample < arguments.probability && particle.energy > arguments.thresholds[particle.color])
    {
        auto angle = randomUnit(random) * (2.0f * M_PI_F);
        directions[index] = float2(sin(angle), -cos(angle));
        flags[index] = 1u;
    }
    randomStates[index] = random;
}

kernel void commitEnergySplits(
    device EnergyParticle* energies [[buffer(0)]],
    device const EnergyMetadata* metadata [[buffer(1)]],
    device const uint* flags [[buffer(2)]],
    device const uint* offsets [[buffer(3)]],
    device const float2* directions [[buffer(4)]],
    device EnergyParticle* children [[buffer(5)]],
    device EnergyMetadata* childMetadata [[buffer(6)]],
    device RandomState* childRandomStates [[buffer(7)]],
    device uint* result [[buffer(8)]],
    device const uint* radiationResult [[buffer(9)]],
    constant EnergySplitParameters& arguments [[buffer(10)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.energy.count)
    {
        return;
    }
    auto last = arguments.energy.count - 1;
    auto total = offsets[last] + flags[last];
    auto nextId = arguments.nextId + ulong(radiationResult[0]);
    auto exhausted = radiationResult[1] != 0 || (total != 0 && (arguments.nextId == 0 || nextId < arguments.nextId
        || nextId == 0 || nextId > ~ulong(0) - ulong(total - 1)));
    if (index == last)
    {
        result[0] = exhausted ? 0u : total;
        result[1] = exhausted ? 1u : 0u;
    }
    if (exhausted)
    {
        return;
    }
    if (flags[index] == 0)
    {
        return;
    }
    auto parent = energies[index];
    parent.energy *= 0.5f;
    auto child = parent;
    auto direction = directions[index];
    parent.position = wrapPosition(parent.position - direction / 5.0f, arguments.energy.physics.worldSize);
    child.position = wrapPosition(child.position + direction / 5.0f, arguments.energy.physics.worldSize);
    auto perturbation = direction * (arguments.velocityPerturbation / (parent.energy + 1.0f));
    parent.velocity -= perturbation;
    child.velocity += perturbation;
    energies[index] = parent;
    children[index] = child;
    auto id = nextId + ulong(offsets[index]);
    childMetadata[index] = {id, INVALID_INDEX, 1u};
    childRandomStates[index] = makeRandom(arguments.randomSeed ^ id, id);
}

kernel void clearSolidReach(device atomic_uint* reach [[buffer(0)]], uint index [[thread_position_in_grid]])
{
    if (index == 0)
    {
        atomic_store_explicit(reach, 0u, memory_order_relaxed);
    }
}

kernel void calculateSolidReach(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device const Connection* connections [[buffer(2)]],
    device atomic_uint* reach [[buffer(3)]],
    constant Parameters& parameters [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount || properties[index].type != SOLID_PARTICLE)
    {
        return;
    }
    auto particle = particles[index];
    float connectionLength = 0.0f;
    for (uint i = 0; i < particle.connectionCount; ++i)
    {
        auto other = particles[connections[particle.connectionStart + i].particleIndex];
        connectionLength = max(connectionLength, length(wrapDirection(other.position - particle.position, parameters.worldSize)));
    }
    auto value = connectionLength / 2 + length(particle.velocity) * parameters.timestepSize;
    atomic_fetch_max_explicit(reach, as_type<uint>(value), memory_order_relaxed);
}

struct EnergyConnectionHit
{
    float fraction;
    float2 normal;
    float2 velocity;
};

inline void updateEnergyConnectionHit(
    device const Particle* particles,
    device const ParticleProperties* properties,
    device const Connection* connections,
    uint solidIndex,
    float2 position,
    float2 velocity,
    float timeLeft,
    float elapsedTime,
    constant Parameters& parameters,
    thread EnergyConnectionHit& hit)
{
    auto solid = particles[solidIndex];
    auto connectionStart = wrapDirection(solid.position - position, parameters.worldSize) + solid.velocity * elapsedTime;
    for (uint i = 0; i < solid.connectionCount; ++i)
    {
        auto otherIndex = connections[solid.connectionStart + i].particleIndex;
        if (properties[otherIndex].type != SOLID_PARTICLE)
        {
            continue;
        }
        auto other = particles[otherIndex];
        auto connection = wrapDirection(other.position - solid.position, parameters.worldSize) + (other.velocity - solid.velocity) * elapsedTime;
        auto displacement = (velocity - (solid.velocity + other.velocity) / 2) * timeLeft;
        auto crossProduct = displacement.x * connection.y - displacement.y * connection.x;
        if (crossProduct == 0.0f)
        {
            continue;
        }
        auto fraction = (connectionStart.x * connection.y - connectionStart.y * connection.x) / crossProduct;
        if (fraction <= 0.0f || fraction > 1.0f || fraction >= hit.fraction)
        {
            continue;
        }
        auto connectionFraction = (connectionStart.x * displacement.y - connectionStart.y * displacement.x) / crossProduct;
        if (connectionFraction < 0.0f || connectionFraction > 1.0f)
        {
            continue;
        }
        auto connectionVelocity = solid.velocity + (other.velocity - solid.velocity) * connectionFraction;
        auto normal = float2(-connection.y, connection.x) / length(connection);
        if (crossProduct < 0.0f)
        {
            normal = -normal;
        }
        if (dot(velocity - connectionVelocity, normal) >= 0.0f)
        {
            continue;
        }
        hit = {fraction, normal, connectionVelocity};
    }
}

kernel void moveEnergyParticles(
    device EnergyParticle* energies [[buffer(0)]],
    device const Particle* particles [[buffer(1)]],
    device const ParticleProperties* properties [[buffer(2)]],
    device const Connection* connections [[buffer(3)]],
    device const uint* gridHeads [[buffer(4)]],
    device const GridEntry* gridEntries [[buffer(5)]],
    device const uint* reach [[buffer(6)]],
    constant EnergyParameters& arguments [[buffer(7)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.count)
    {
        return;
    }
    constant auto& parameters = arguments.physics;
    auto energy = energies[index];
    auto position = energy.position;
    auto velocity = energy.velocity;
    auto timeLeft = parameters.timestepSize;
    auto searchRadius = as_type<float>(*reach) + 0.5f + parameters.maxAcceleration * parameters.timestepSize;
    for (uint bounce = 0; bounce < 3; ++bounce)
    {
        EnergyConnectionHit hit{2.0f, float2(0.0f), float2(0.0f)};
        if (parameters.particleCount != 0)
        {
            auto displacement = velocity * timeLeft;
            auto scanRadius = min(searchRadius + length(displacement) / 2, 8.0f);
            auto center = position + displacement / 2;
            auto minCell = int2(floor(center - scanRadius));
            auto maxCell = int2(floor(center + scanRadius));
            auto width = uint(maxCell.x - minCell.x + 1);
            auto height = uint(maxCell.y - minCell.y + 1);
            for (uint y = 0; y < height; ++y)
            {
                auto cellY = wrapCell(minCell.y + int(y), parameters.gridHeight);
                for (uint x = 0; x < width; ++x)
                {
                    auto scanPosition = float2(minCell + int2(x, y));
                    auto delta = max(max(scanPosition - center, center - scanPosition - 1), 0.0f);
                    if (dot(delta, delta) > scanRadius * scanRadius)
                    {
                        continue;
                    }
                    auto cellX = wrapCell(minCell.x + int(x), parameters.gridWidth);
                    auto slot = gridHeads[cellX + cellY * parameters.gridWidth];
                    while (slot != INVALID_INDEX)
                    {
                        auto entry = gridEntries[slot];
                        if (properties[entry.particleIndex].type == SOLID_PARTICLE)
                        {
                            updateEnergyConnectionHit(particles, properties, connections, entry.particleIndex,
                                position, velocity, timeLeft, parameters.timestepSize - timeLeft, parameters, hit);
                        }
                        slot = entry.next;
                    }
                }
            }
        }
        if (hit.fraction == 2.0f)
        {
            position += velocity * timeLeft;
            break;
        }
        position += velocity * (timeLeft * hit.fraction) + hit.normal * 0.01f;
        auto relativeVelocity = velocity - hit.velocity;
        velocity = relativeVelocity - hit.normal * (2 * dot(relativeVelocity, hit.normal)) + hit.velocity;
        timeLeft *= 1.0f - hit.fraction;
    }
    energies[index].position = wrapPosition(position, parameters.worldSize);
    energies[index].velocity = velocity;
}
