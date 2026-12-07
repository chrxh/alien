#include "MetalMath.h"

float fusionThreshold(device const Layer* layers, float2 position, constant Parameters& parameters)
{
    auto result = parameters.fusionVelocity;
    for (uint i = 0; i < parameters.layerCount; ++i)
    {
        if ((layers[i].flags & LAYER_FUSION_VELOCITY_ENABLED) != 0)
        {
            auto weight = layerWeight(layers[i], position, parameters.worldSize);
            result = result * weight + layers[i].fusionVelocity * (1.0f - weight);
        }
    }
    return result;
}

kernel void detectFusionCandidates(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device const Connection* connections [[buffer(2)]],
    device const atomic_uint* heads [[buffer(3)]],
    device const GridEntry* entries [[buffer(4)]],
    device const Layer* layers [[buffer(5)]],
    device FusionCandidate* candidates [[buffer(6)]],
    device atomic_uint* counters [[buffer(7)]],
    constant Parameters& parameters [[buffer(8)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount)
    {
        return;
    }
    auto particle = particles[index];
    auto property = properties[index];
    if ((particle.flags & STATIC_PARTICLE) != 0 || property.type == FLUID_PARTICLE || particle.connectionCount >= CONNECTION_LIMIT)
    {
        return;
    }
    auto cutoff = 2.0f * parameters.smoothingLength;
    auto scan = makeGridScan(particle.position, cutoff, parameters);
    auto ownThreshold = fusionThreshold(layers, particle.position, parameters);
    for (uint dy = 0; dy < scan.height; ++dy)
    {
        auto y = wrapCell(scan.origin.y + int(dy), parameters.gridHeight);
        for (uint dx = 0; dx < scan.width; ++dx)
        {
            auto x = wrapCell(scan.origin.x + int(dx), parameters.gridWidth);
            auto entry = atomic_load_explicit(&heads[x + y * parameters.gridWidth], memory_order_relaxed);
            while (entry != INVALID_INDEX)
            {
                auto otherIndex = entries[entry].particleIndex;
                entry = entries[entry].next;
                if (otherIndex <= index)
                {
                    continue;
                }
                auto other = particles[otherIndex];
                auto otherProperty = properties[otherIndex];
                if ((other.flags & STATIC_PARTICLE) != 0 || otherProperty.type == FLUID_PARTICLE || areDetached(particle, other)
                    || other.connectionCount >= CONNECTION_LIMIT || ((particle.flags | other.flags) & STICKY_PARTICLE) == 0)
                {
                    continue;
                }
                auto distance = length(wrapDirection(particle.position - other.position, parameters.worldSize));
                if ((particle.connectionCount < 3 || other.connectionCount < 3) && property.type == CELL_PARTICLE && otherProperty.type == CELL_PARTICLE
                    && property.creatureIdLow == otherProperty.creatureIdLow && property.creatureIdHigh == otherProperty.creatureIdHigh
                    && property.constructionId != otherProperty.constructionId)
                {
                    distance *= 2.0f;
                }
                if (distance > cutoff || length(particle.velocity - other.velocity) < min(ownThreshold, fusionThreshold(layers, other.position, parameters)))
                {
                    continue;
                }
                bool connected = false;
                for (uint i = 0; i < particle.connectionCount; ++i)
                {
                    connected = connected || connections[particle.connectionStart + i].particleIndex == otherIndex;
                }
                if (connected)
                {
                    continue;
                }
                auto slot = atomic_load_explicit(&counters[0], memory_order_relaxed);
                while (slot < parameters.fusionCandidateCapacity
                    && !atomic_compare_exchange_weak_explicit(&counters[0], &slot, slot + 1u, memory_order_relaxed, memory_order_relaxed))
                {}
                if (slot < parameters.fusionCandidateCapacity)
                {
                    candidates[slot] = {index, otherIndex};
                }
                else
                {
                    atomic_store_explicit(&counters[1], 1u, memory_order_relaxed);
                }
            }
        }
    }
}

bool lockConnectionPair(coherent(device) device atomic_uint* locks, uint first, uint second)
{
    auto low = min(first, second);
    auto high = max(first, second);
    if (low == high || atomic_exchange_explicit(&locks[low], 1u, memory_order_relaxed) != 0)
    {
        return false;
    }
    if (atomic_exchange_explicit(&locks[high], 1u, memory_order_relaxed) != 0)
    {
        atomic_store_explicit(&locks[low], 0u, memory_order_relaxed);
        return false;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    return true;
}

void unlockConnectionPair(coherent(device) device atomic_uint* locks, uint first, uint second)
{
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    atomic_store_explicit(&locks[max(first, second)], 0u, memory_order_relaxed);
    atomic_store_explicit(&locks[min(first, second)], 0u, memory_order_relaxed);
}

struct LocalConnections
{
    Connection values[CONNECTION_LIMIT];
    uint deletions[CONNECTION_LIMIT];
    uint count;
};

bool insertConnection(
    thread LocalConnections& list,
    uint owner,
    uint target,
    coherent(device) device const Particle* particles,
    constant Parameters& parameters)
{
    if (list.count >= CONNECTION_LIMIT)
    {
        return false;
    }
    for (uint i = 0; i < list.count; ++i)
    {
        if (list.values[i].particleIndex == target)
        {
            return false;
        }
    }
    auto delta = wrapDirection(particles[target].position - particles[owner].position, parameters.worldSize);
    auto distance = length(delta);
    auto newAngle = angleOfVector(delta);
    if (list.count == 0)
    {
        list.values[0] = {target, distance, 360.0f};
        list.deletions[0] = 0u;
        list.count = 1;
        return true;
    }
    if (list.count == 1)
    {
        auto previous = angleOfVector(wrapDirection(particles[list.values[0].particleIndex].position - particles[owner].position, parameters.worldSize));
        auto difference = normalizedAngle(newAngle - previous, 0.0f);
        if (difference < 1.0e-4f || abs(difference - 360.0f) < 1.0e-4f)
        {
            return false;
        }
        list.values[0].angleFromPrevious = 360.0f - difference;
        list.values[1] = {target, distance, difference};
        list.deletions[1] = 0u;
        list.count = 2;
        return true;
    }
    uint insertion = 0;
    float previous = 0.0f;
    float next = 0.0f;
    for (; insertion < list.count; ++insertion)
    {
        auto previousIndex = (insertion + list.count - 1) % list.count;
        previous = angleOfVector(wrapDirection(particles[list.values[previousIndex].particleIndex].position - particles[owner].position, parameters.worldSize));
        next = angleOfVector(wrapDirection(particles[list.values[insertion].particleIndex].position - particles[owner].position, parameters.worldSize));
        if (isAngleInBetween(previous, next, newAngle))
        {
            break;
        }
    }
    if (insertion == list.count)
    {
        return false;
    }
    auto reference = list.values[insertion].angleFromPrevious;
    auto span = normalizedAngle(next - previous, 0.0f);
    auto fraction = span != 0.0f ? normalizedAngle(newAngle - previous, 0.0f) / span : 0.5f;
    auto angle = min(reference * fraction, reference);
    if (angle < 1.0e-4f)
    {
        return false;
    }
    if (insertion == 0)
    {
        insertion = list.count;
    }
    for (auto i = list.count; i > insertion; --i)
    {
        list.values[i] = list.values[i - 1];
        list.deletions[i] = list.deletions[i - 1];
    }
    list.values[insertion] = {target, distance, angle};
    list.deletions[insertion] = 0u;
    list.values[(insertion + 1) % (list.count + 1)].angleFromPrevious = reference - angle;
    ++list.count;
    return true;
}

bool commitConnectionPair(
    FusionCandidate pair,
    coherent(device) device Particle* particles,
    coherent(device) device Connection* connections,
    coherent(device) device uint* deletionFlags,
    coherent(device) device atomic_uint* locks,
    constant Parameters& parameters)
{
    if (!lockConnectionPair(locks, pair.first, pair.second))
    {
        return false;
    }
    LocalConnections first;
    LocalConnections second;
    auto firstStart = particles[pair.first].connectionStart;
    auto secondStart = particles[pair.second].connectionStart;
    first.count = particles[pair.first].connectionCount;
    second.count = particles[pair.second].connectionCount;
    for (uint i = 0; i < first.count; ++i)
    {
        first.values[i] = connections[firstStart + i];
        first.deletions[i] = deletionFlags[firstStart + i];
    }
    for (uint i = 0; i < second.count; ++i)
    {
        second.values[i] = connections[secondStart + i];
        second.deletions[i] = deletionFlags[secondStart + i];
    }
    auto added = insertConnection(first, pair.first, pair.second, particles, parameters)
        && insertConnection(second, pair.second, pair.first, particles, parameters);
    if (added)
    {
        for (uint i = 0; i < first.count; ++i)
        {
            connections[firstStart + i] = first.values[i];
            deletionFlags[firstStart + i] = first.deletions[i];
        }
        for (uint i = 0; i < second.count; ++i)
        {
            connections[secondStart + i] = second.values[i];
            deletionFlags[secondStart + i] = second.deletions[i];
        }
        particles[pair.first].connectionCount = first.count;
        particles[pair.second].connectionCount = second.count;
    }
    unlockConnectionPair(locks, pair.first, pair.second);
    return added;
}

kernel void commitFusionCandidates(
    coherent(device) device Particle* particles [[buffer(0)]],
    coherent(device) device Connection* connections [[buffer(1)]],
    coherent(device) device uint* deletionFlags [[buffer(2)]],
    coherent(device) device atomic_uint* locks [[buffer(3)]],
    device const FusionCandidate* candidates [[buffer(4)]],
    device const atomic_uint* counters [[buffer(5)]],
    device atomic_uint* addedConnections [[buffer(6)]],
    constant Parameters& parameters [[buffer(7)]],
    uint index [[thread_position_in_grid]])
{
    if (index < atomic_load_explicit(&counters[0], memory_order_relaxed)
        && commitConnectionPair(candidates[index], particles, connections, deletionFlags, locks, parameters))
    {
        atomic_fetch_add_explicit(addedConnections, 2u, memory_order_relaxed);
    }
}

kernel void clearFrictionRemaining(device atomic_uint* remaining [[buffer(0)]], uint index [[thread_position_in_grid]])
{
    if (index == 0)
    {
        atomic_store_explicit(remaining, 0u, memory_order_relaxed);
    }
}

kernel void applyDynamicInnerFriction(
    coherent(device) device Particle* particles [[buffer(0)]],
    device const Connection* connections [[buffer(1)]],
    coherent(device) device atomic_uint* locks [[buffer(2)]],
    device uint* completed [[buffer(3)]],
    device atomic_uint* remaining [[buffer(4)]],
    constant Parameters& parameters [[buffer(5)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.connectionCount || completed[index] != 0)
    {
        return;
    }
    auto owner = index / CONNECTION_LIMIT;
    auto slot = index % CONNECTION_LIMIT;
    if (slot >= particles[owner].connectionCount)
    {
        completed[index] = 1u;
        return;
    }
    auto target = connections[index].particleIndex;
    if (owner == target || ((particles[owner].flags | particles[target].flags) & STATIC_PARTICLE) != 0)
    {
        completed[index] = 1u;
        return;
    }
    if (!lockConnectionPair(locks, owner, target))
    {
        atomic_fetch_add_explicit(remaining, 1u, memory_order_relaxed);
        return;
    }
    auto displacement = particles[owner].position - particles[target].position;
    auto distance = length(displacement);
    if (distance > 1.0e-4f)
    {
        auto direction = displacement / distance;
        auto first = particles[owner].velocity;
        auto second = particles[target].velocity;
        auto delta = direction * parameters.innerFriction * dot(first - second, direction) * 0.5f;
        particles[owner].velocity = first - delta;
        particles[target].velocity = second + delta;
    }
    completed[index] = 1u;
    unlockConnectionPair(locks, owner, target);
}
