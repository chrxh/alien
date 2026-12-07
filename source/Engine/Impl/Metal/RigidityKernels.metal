#include "MetalMath.h"

kernel void initializeRigidity(
    device const ParticleProperties* properties [[buffer(0)]],
    device atomic_uint* labels [[buffer(1)]],
    device atomic_uint* counts [[buffer(2)]],
    device atomic_uint* boundaries [[buffer(3)]],
    device RigidCluster* clusters [[buffer(4)]],
    device atomic_uint* indirectArguments [[buffer(5)]],
    constant Parameters& parameters [[buffer(6)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.particleCount)
    {
        atomic_store_explicit(&labels[index], properties[index].type == SOLID_PARTICLE ? index : uint(INVALID_INDEX), memory_order_relaxed);
        atomic_store_explicit(&counts[index], 0u, memory_order_relaxed);
        atomic_store_explicit(&boundaries[index], 0u, memory_order_relaxed);
        clusters[index] = {float2(0.0f), float2(0.0f), 0.0f, 0.0f, 0u, 0u};
    }
    if (index == 0)
    {
        atomic_store_explicit(&indirectArguments[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&indirectArguments[1], 1u, memory_order_relaxed);
        atomic_store_explicit(&indirectArguments[2], 1u, memory_order_relaxed);
    }
}

kernel void propagateRigidClusters(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device const Connection* connections [[buffer(2)]],
    device atomic_uint* labels [[buffer(3)]],
    constant Parameters& parameters [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount || properties[index].type != SOLID_PARTICLE)
    {
        return;
    }
    auto current = index;
    for (uint iteration = 0; iteration < 30; ++iteration)
    {
        bool found = false;
        auto particle = particles[current];
        for (uint j = 0; j < particle.connectionCount; ++j)
        {
            auto candidate = connections[particle.connectionStart + j].particleIndex;
            if (properties[candidate].type != SOLID_PARTICLE)
            {
                continue;
            }
            auto tag = atomic_load_explicit(&labels[current], memory_order_relaxed);
            auto previous = atomic_fetch_min_explicit(&labels[candidate], tag, memory_order_relaxed);
            if (tag < previous)
            {
                current = candidate;
                found = true;
                break;
            }
        }
        if (!found)
        {
            break;
        }
    }
}

kernel void countRigidMembers(
    device const Particle* particles [[buffer(0)]],
    device const atomic_uint* labels [[buffer(1)]],
    device atomic_uint* counts [[buffer(2)]],
    device atomic_uint* boundaries [[buffer(3)]],
    constant Parameters& parameters [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount)
    {
        return;
    }
    auto label = atomic_load_explicit(&labels[index], memory_order_relaxed);
    if (label != INVALID_INDEX)
    {
        auto position = particles[index].position;
        auto mask = (position.x < float(parameters.gridWidth / 3) ? 1u : 0u) | (position.y < float(parameters.gridHeight / 3) ? 2u : 0u);
        atomic_fetch_add_explicit(&counts[label], 1u, memory_order_relaxed);
        atomic_fetch_or_explicit(&boundaries[label], mask, memory_order_relaxed);
    }
}

kernel void scatterRigidMembers(
    device const atomic_uint* labels [[buffer(0)]],
    device atomic_uint* counts [[buffer(1)]],
    device const IndexRange* ranges [[buffer(2)]],
    device uint* members [[buffer(3)]],
    constant Parameters& parameters [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount)
    {
        return;
    }
    auto label = atomic_load_explicit(&labels[index], memory_order_relaxed);
    if (label != INVALID_INDEX)
    {
        auto slot = atomic_fetch_add_explicit(&counts[label], 1u, memory_order_relaxed);
        members[ranges[label].start + slot] = index;
    }
}

kernel void buildRigidTasks(
    device const IndexRange* ranges [[buffer(0)]],
    device uint* tasks [[buffer(1)]],
    device atomic_uint* indirectArguments [[buffer(2)]],
    constant Parameters& parameters [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.particleCount && ranges[index].count > 32)
    {
        auto slot = atomic_fetch_add_explicit(&indirectArguments[0], 1u, memory_order_relaxed);
        tasks[slot] = index;
    }
}

float2 rigidPosition(float2 position, uint boundaries, constant Parameters& parameters)
{
    if ((boundaries & 1u) != 0 && position.x > float(parameters.gridWidth * 2 / 3))
    {
        position.x -= parameters.worldSize.x;
    }
    if ((boundaries & 2u) != 0 && position.y > float(parameters.gridHeight * 2 / 3))
    {
        position.y -= parameters.worldSize.y;
    }
    return position;
}

kernel void reduceSmallRigidClusters(
    device const Particle* particles [[buffer(0)]],
    device const IndexRange* ranges [[buffer(1)]],
    device const uint* members [[buffer(2)]],
    device const atomic_uint* boundaries [[buffer(3)]],
    device RigidCluster* clusters [[buffer(4)]],
    constant Parameters& parameters [[buffer(5)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount)
    {
        return;
    }
    auto range = ranges[index];
    if (range.count == 0 || range.count > 32)
    {
        return;
    }
    auto flags = atomic_load_explicit(&boundaries[index], memory_order_relaxed);
    float4 sum = float4(0.0f);
    for (uint j = 0; j < range.count; ++j)
    {
        auto particle = particles[members[range.start + j]];
        sum += float4(rigidPosition(particle.position, flags, parameters), particle.velocity);
    }
    auto means = sum / float(range.count);
    float2 angular = float2(0.0f);
    for (uint j = 0; j < range.count; ++j)
    {
        auto particle = particles[members[range.start + j]];
        auto r = rigidPosition(particle.position, flags, parameters) - means.xy;
        auto velocity = particle.velocity - means.zw;
        angular += float2(dot(r, r), r.x * velocity.y - r.y * velocity.x);
    }
    clusters[index] = {means.xy, means.zw, angular.x, angular.y, range.count, flags};
}

kernel void reduceRigidMeans(
    device const Particle* particles [[buffer(0)]],
    device const IndexRange* ranges [[buffer(1)]],
    device const uint* members [[buffer(2)]],
    device const uint* tasks [[buffer(3)]],
    device const atomic_uint* boundaries [[buffer(4)]],
    device RigidCluster* clusters [[buffer(5)]],
    constant Parameters& parameters [[buffer(6)]],
    uint index [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]],
    uint groupSize [[threads_per_threadgroup]])
{
    threadgroup float4 partials[SCAN_THREAD_LIMIT];
    auto label = tasks[group];
    auto range = ranges[label];
    auto flags = atomic_load_explicit(&boundaries[label], memory_order_relaxed);
    float4 sum = float4(0.0f);
    for (uint j = index; j < range.count; j += groupSize)
    {
        auto particle = particles[members[range.start + j]];
        sum += float4(rigidPosition(particle.position, flags, parameters), particle.velocity);
    }
    partials[index] = sum;
    for (uint width = groupSize / 2; width > 0; width /= 2)
    {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (index < width)
        {
            partials[index] += partials[index + width];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (index == 0)
    {
        auto means = partials[0] / float(range.count);
        clusters[label] = {means.xy, means.zw, 0.0f, 0.0f, range.count, flags};
    }
}

kernel void reduceRigidAngularProperties(
    device const Particle* particles [[buffer(0)]],
    device const IndexRange* ranges [[buffer(1)]],
    device const uint* members [[buffer(2)]],
    device const uint* tasks [[buffer(3)]],
    device RigidCluster* clusters [[buffer(4)]],
    constant Parameters& parameters [[buffer(5)]],
    uint index [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]],
    uint groupSize [[threads_per_threadgroup]])
{
    threadgroup float2 partials[SCAN_THREAD_LIMIT];
    auto label = tasks[group];
    auto range = ranges[label];
    auto cluster = clusters[label];
    float2 sum = float2(0.0f);
    for (uint j = index; j < range.count; j += groupSize)
    {
        auto particle = particles[members[range.start + j]];
        auto r = rigidPosition(particle.position, cluster.boundaries, parameters) - cluster.center;
        auto velocity = particle.velocity - cluster.velocity;
        sum += float2(dot(r, r), r.x * velocity.y - r.y * velocity.x);
    }
    partials[index] = sum;
    for (uint width = groupSize / 2; width > 0; width /= 2)
    {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (index < width)
        {
            partials[index] += partials[index + width];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (index == 0)
    {
        clusters[label].angularMass = partials[0].x;
        clusters[label].angularMomentum = partials[0].y;
    }
}

kernel void applyRigidity(
    device Particle* particles [[buffer(0)]],
    device const atomic_uint* labels [[buffer(1)]],
    device const RigidCluster* clusters [[buffer(2)]],
    device const Layer* layers [[buffer(3)]],
    constant Parameters& parameters [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount)
    {
        return;
    }
    auto label = atomic_load_explicit(&labels[index], memory_order_relaxed);
    if (label == INVALID_INDEX)
    {
        return;
    }
    auto particle = particles[index];
    auto cluster = clusters[label];
    auto r = rigidPosition(particle.position, cluster.boundaries, parameters) - cluster.center;
    auto angularVelocity = abs(cluster.angularMass) < 1.0e-4f ? 0.0f : cluster.angularMomentum / cluster.angularMass * (180.0f / M_PI_F);
    auto target = float2(cluster.velocity.x - angularVelocity * r.y * (M_PI_F / 180.0f), cluster.velocity.y + angularVelocity * r.x * (M_PI_F / 180.0f));
    auto rigidity = parameters.rigidity;
    for (uint i = 0; i < parameters.layerCount; ++i)
    {
        if ((layers[i].flags & LAYER_RIGIDITY_ENABLED) != 0)
        {
            auto weight = layerWeight(layers[i], particle.position, parameters.worldSize);
            rigidity = rigidity * weight + layers[i].rigidity * (1.0f - weight);
        }
    }
    rigidity *= particle.stiffness * particle.stiffness;
    particles[index].velocity = particle.velocity * (1.0f - rigidity) + target * rigidity;
}
