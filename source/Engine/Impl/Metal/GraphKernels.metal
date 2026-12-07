#include "MetalMath.h"

kernel void findInspectionObjects(
    device const Particle* particles [[buffer(0)]],
    device const ObjectEnergy* energies [[buffer(1)]],
    device const Connection* connections [[buffer(2)]],
    device const ulong* requestedIds [[buffer(3)]],
    device atomic_uint* status [[buffer(4)]],
    device uint* output [[buffer(5)]],
    constant uint* arguments [[buffer(6)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments[0])
    {
        return;
    }
    auto particle = particles[index];
    if (particle.connectionStart > arguments[1] || particle.connectionCount > arguments[1] - particle.connectionStart)
    {
        atomic_store_explicit(&status[1], 1u, memory_order_relaxed);
        return;
    }
    bool include = false;
    for (uint i = 0; i < arguments[2]; ++i)
    {
        include |= energies[index].id == requestedIds[i];
    }
    for (uint j = 0; j < particle.connectionCount; ++j)
    {
        auto target = connections[particle.connectionStart + j].particleIndex;
        if (target >= arguments[0])
        {
            atomic_store_explicit(&status[1], 1u, memory_order_relaxed);
            return;
        }
        if (!include)
        {
            for (uint i = 0; i < arguments[2]; ++i)
            {
                include |= energies[target].id == requestedIds[i];
            }
        }
    }
    if (include)
    {
        auto destination = atomic_fetch_add_explicit(&status[0], 1u, memory_order_relaxed);
        if (destination < arguments[3])
        {
            output[destination] = index;
        }
    }
}

kernel void detectForceDecay(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device const SphResult* sphResults [[buffer(2)]],
    device const float2* boundaryForces [[buffer(3)]],
    device const Layer* layers [[buffer(4)]],
    device RandomState* randomStates [[buffer(5)]],
    device uint* decayFlags [[buffer(6)]],
    constant Parameters& parameters [[buffer(7)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount)
    {
        return;
    }
    decayFlags[index] = 0u;
    auto particle = particles[index];
    if ((particle.flags & STATIC_PARTICLE) != 0)
    {
        return;
    }
    auto color = properties[index].color;
    auto limit = parameters.maxForce[color];
    for (uint i = 0; i < parameters.layerCount; ++i)
    {
        if ((layers[i].flags & LAYER_MAX_FORCE_ENABLED) != 0)
        {
            auto weight = layerWeight(layers[i], particle.position, parameters.worldSize);
            limit = limit * weight + layers[i].maxForce[color] * (1.0f - weight);
        }
    }
    auto force = sphResults[index].force + boundaryForces[index];
    if (length(force) > limit)
    {
        auto random = randomStates[index];
        decayFlags[index] = randomUnit(random) < parameters.forceDecayProbability ? 1u : 0u;
        randomStates[index] = random;
    }
}

kernel void markConnectionDeletions(
    device const Particle* particles [[buffer(0)]],
    device const Connection* connections [[buffer(1)]],
    device const ParticleProperties* properties [[buffer(2)]],
    device uint* deletionFlags [[buffer(3)]],
    device const uint* decayFlags [[buffer(4)]],
    constant Parameters& parameters [[buffer(5)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount)
    {
        return;
    }
    auto particle = particles[index];
    for (uint i = 0; i < particle.connectionCount; ++i)
    {
        auto connectionIndex = particle.connectionStart + i;
        auto other = connections[connectionIndex].particleIndex;
        auto displacement = wrapDirection(particle.position - particles[other].position, parameters.worldSize);
        auto limit = min(parameters.maxBindingDistance[properties[index].color], parameters.maxBindingDistance[properties[other].color]);
        bool remove = decayFlags[index] != 0 || (parameters.bondBreaking != 0 && length(displacement) > limit);
        if (!remove && decayFlags[other] != 0)
        {
            auto target = particles[other];
            for (uint j = 0; j < target.connectionCount; ++j)
            {
                remove = remove || connections[target.connectionStart + j].particleIndex == index;
            }
        }
        deletionFlags[connectionIndex] = remove ? 1u : 0u;
    }
}

kernel void commitConnectionDeletions(
    device Particle* particles [[buffer(0)]],
    device Connection* connections [[buffer(1)]],
    device const uint* deletionFlags [[buffer(2)]],
    device atomic_uint* removedCount [[buffer(3)]],
    constant Parameters& parameters [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount)
    {
        return;
    }
    auto particle = particles[index];
    uint remaining = 0;
    float carriedAngle = 0.0f;
    for (uint i = 0; i < particle.connectionCount; ++i)
    {
        auto connection = connections[particle.connectionStart + i];
        if (deletionFlags[particle.connectionStart + i] != 0)
        {
            carriedAngle += connection.angleFromPrevious;
        }
        else
        {
            connection.angleFromPrevious += carriedAngle;
            carriedAngle = 0.0f;
            connections[particle.connectionStart + remaining++] = connection;
        }
    }
    if (remaining > 0)
    {
        connections[particle.connectionStart].angleFromPrevious += carriedAngle;
    }
    if (remaining != particle.connectionCount)
    {
        atomic_fetch_add_explicit(removedCount, particle.connectionCount - remaining, memory_order_relaxed);
        particles[index].connectionCount = remaining;
    }
}

kernel void clearIncomingCounts(
    device atomic_uint* counts [[buffer(0)]],
    constant Parameters& parameters [[buffer(1)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.particleCount)
    {
        atomic_store_explicit(&counts[index], 0u, memory_order_relaxed);
    }
}

kernel void countIncomingConnections(
    device const Particle* particles [[buffer(0)]],
    device const Connection* connections [[buffer(1)]],
    device atomic_uint* counts [[buffer(2)]],
    constant Parameters& parameters [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount)
    {
        return;
    }
    auto particle = particles[index];
    for (uint i = 0; i < particle.connectionCount; ++i)
    {
        auto target = connections[particle.connectionStart + i].particleIndex;
        atomic_fetch_add_explicit(&counts[target], 1u, memory_order_relaxed);
    }
}

kernel void scanConnectionCounts(
    device const uint* counts [[buffer(0)]],
    device uint* offsets [[buffer(1)]],
    device uint* blockSums [[buffer(2)]],
    constant ScanParameters& parameters [[buffer(3)]],
    uint threadIndex [[thread_index_in_threadgroup]],
    uint groupIndex [[threadgroup_position_in_grid]])
{
    threadgroup uint values[SCAN_THREAD_LIMIT * 2];
    auto first = groupIndex * parameters.blockWidth + 2 * threadIndex;
    values[2 * threadIndex] = first < parameters.count ? counts[first] : 0u;
    values[2 * threadIndex + 1] = first + 1 < parameters.count ? counts[first + 1] : 0u;
    uint offset = 1;
    for (uint active = parameters.blockWidth / 2; active > 0; active /= 2)
    {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (threadIndex < active)
        {
            auto left = offset * (2 * threadIndex + 1) - 1;
            auto right = offset * (2 * threadIndex + 2) - 1;
            values[right] += values[left];
        }
        offset *= 2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (threadIndex == 0)
    {
        blockSums[groupIndex] = values[parameters.blockWidth - 1];
        values[parameters.blockWidth - 1] = 0u;
    }
    for (uint active = 1; active < parameters.blockWidth; active *= 2)
    {
        offset /= 2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (threadIndex < active)
        {
            auto left = offset * (2 * threadIndex + 1) - 1;
            auto right = offset * (2 * threadIndex + 2) - 1;
            auto previous = values[left];
            values[left] = values[right];
            values[right] += previous;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (first < parameters.count)
    {
        offsets[first] = values[2 * threadIndex];
    }
    if (first + 1 < parameters.count)
    {
        offsets[first + 1] = values[2 * threadIndex + 1];
    }
}

kernel void addConnectionBlockOffsets(
    device uint* offsets [[buffer(0)]],
    device const uint* blockOffsets [[buffer(1)]],
    constant ScanParameters& parameters [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.count)
    {
        offsets[index] += blockOffsets[index / parameters.blockWidth];
    }
}

kernel void buildIncomingRanges(
    device atomic_uint* counts [[buffer(0)]],
    device const uint* offsets [[buffer(1)]],
    device IndexRange* ranges [[buffer(2)]],
    constant Parameters& parameters [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.particleCount)
    {
        ranges[index] = {offsets[index], atomic_load_explicit(&counts[index], memory_order_relaxed)};
        atomic_store_explicit(&counts[index], 0u, memory_order_relaxed);
    }
}

kernel void scatterIncomingConnections(
    device const Particle* particles [[buffer(0)]],
    device const Connection* connections [[buffer(1)]],
    device atomic_uint* counts [[buffer(2)]],
    device const IndexRange* ranges [[buffer(3)]],
    device IncomingConnection* incoming [[buffer(4)]],
    constant Parameters& parameters [[buffer(5)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount)
    {
        return;
    }
    auto particle = particles[index];
    for (uint i = 0; i < particle.connectionCount; ++i)
    {
        auto current = particle.connectionStart + i;
        auto next = particle.connectionStart + (i + 1) % particle.connectionCount;
        auto target = connections[current].particleIndex;
        auto slot = atomic_fetch_add_explicit(&counts[target], 1u, memory_order_relaxed);
        incoming[ranges[target].start + slot] = {current, next};
    }
}
