#include "MetalMath.h"

static_assert(sizeof(ReconnectorParameters) == 336, "Reconnector parameters must match the host");

struct ReconnectorContext
{
    device const Particle* particles;
    device const ParticleProperties* properties;
    device const Connection* connections;
    device const CellStateData* cells;
    device const CreatureStateData* creatures;
    device const SignalCellData* signals;
    device const atomic_uint* heads;
    device const GridEntry* entries;
    constant ReconnectorParameters* arguments;
};

inline uint reconnectorFirstEntry(thread const ReconnectorContext& context, int2 position)
{
    constant auto& physics = context.arguments->physics;
    auto cell = wrapCell(position.x, physics.gridWidth) + wrapCell(position.y, physics.gridHeight) * physics.gridWidth;
    return atomic_load_explicit(&context.heads[cell], memory_order_relaxed);
}

inline bool reconnectorInRange(thread const ReconnectorContext& context, uint index, uint other, float radius)
{
    return precise::length(context.particles[other].position - context.particles[index].position) <= radius
        && ((context.particles[index].flags ^ context.particles[other].flags) & DETACHED_PARTICLE) == 0;
}

inline bool reconnectorCloselyConnected(thread const ReconnectorContext& context, uint index, uint other)
{
    if (index == other)
    {
        return true;
    }
    auto target = context.particles[other];
    for (uint i = 0; i < target.connectionCount; ++i)
    {
        auto neighbor = context.connections[target.connectionStart + i].particleIndex;
        if (neighbor == index)
        {
            return true;
        }
        auto next = context.particles[neighbor];
        for (uint j = 0; j < next.connectionCount; ++j)
        {
            if (context.connections[next.connectionStart + j].particleIndex == index)
            {
                return true;
            }
        }
    }
    return false;
}

inline bool reconnectorEligible(thread const ReconnectorContext& context, uint index, uint other)
{
    auto settings = context.signals[index];
    auto target = context.properties[other];
    if (settings.mode == RECONNECT_SOLID)
    {
        return target.type == SOLID_PARTICLE;
    }
    if (((settings.reconnectorColors >> target.color) & 1u) == 0)
    {
        return false;
    }
    if (settings.mode == RECONNECT_FREE_CELL)
    {
        return target.type == FREE_CELL_PARTICLE;
    }
    if (target.type != CELL_PARTICLE || context.cells[other].creatureIndex == context.cells[index].creatureIndex
        || context.cells[other].creatureIndex >= context.arguments->creatureCount || context.cells[index].creatureIndex >= context.arguments->creatureCount)
    {
        return false;
    }
    auto creature = context.cells[other].creatureIndex;
    if ((settings.reconnectorMinCells != 0 && context.creatures[creature].numCells < settings.reconnectorMinCells)
        || (settings.reconnectorMaxCells != 0 && context.creatures[creature].numCells > settings.reconnectorMaxCells))
    {
        return false;
    }
    auto related = context.creatures[creature].lineageId == context.creatures[context.cells[index].creatureIndex].lineageId;
    return settings.lineageRestriction == 0 || (settings.lineageRestriction == 1 && related) || (settings.lineageRestriction == 2 && !related);
}

inline bool reconnectorBlocked(thread const ReconnectorContext& context, uint index, uint target)
{
    auto origin = context.particles[index].position;
    auto center = int2(floor(origin));
    auto radius = context.arguments->blockerRadius[context.properties[index].color];
    auto range = int(ceil(radius));
    for (int y = -range; y <= range; ++y)
    {
        for (int x = -range; x <= range; ++x)
        {
            auto entry = reconnectorFirstEntry(context, center + int2(x, y));
            for (uint level = 0; level < 10u && entry != INVALID_INDEX; ++level)
            {
                auto record = context.entries[entry];
                auto near = record.particleIndex;
                entry = record.next;
                if (near == index || near == target || !reconnectorInRange(context, index, near, radius)
                    || (context.properties[near].type == CELL_PARTICLE && context.cells[near].creatureIndex != context.cells[index].creatureIndex))
                {
                    continue;
                }
                auto object = context.particles[near];
                for (uint connection = 0; connection < object.connectionCount; ++connection)
                {
                    auto other = context.connections[object.connectionStart + connection].particleIndex;
                    if (sensorSegmentsCross(object.position, context.particles[other].position, origin, context.particles[target].position))
                    {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

kernel void processReconnectors(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device const Connection* connections [[buffer(2)]],
    device const CellStateData* cells [[buffer(3)]],
    device const CreatureStateData* creatures [[buffer(4)]],
    device const SignalCellData* signals [[buffer(5)]],
    device NeuralStateData* neural [[buffer(6)]],
    device const atomic_uint* heads [[buffer(7)]],
    device const GridEntry* entries [[buffer(8)]],
    device uint* targets [[buffer(9)]],
    coherent(device) device atomic_uint* locks [[buffer(10)]],
    device atomic_uint* deletionFlags [[buffer(11)]],
    constant ReconnectorParameters& arguments [[buffer(12)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.physics.particleCount)
    {
        return;
    }
    targets[index] = INVALID_INDEX;
    if (signals[index].type != SIGNAL_RECONNECTOR_CELL || !signalCellReady(index, properties, cells)
        || abs(neural[index].activity.signals[0]) < 0.1f)
    {
        return;
    }
    neural[index].activity.signals[RECONNECTOR_SUCCESS_CHANNEL] = 0.0f;
    auto object = particles[index];
    if (neural[index].activity.signals[0] < 0)
    {
        if (atomic_exchange_explicit(&locks[index], 1u, memory_order_relaxed) != 0)
        {
            return;
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        for (uint i = 0; i < object.connectionCount; ++i)
        {
            auto other = connections[object.connectionStart + i].particleIndex;
            if (properties[other].type != CELL_PARTICLE || cells[index].creatureIndex != cells[other].creatureIndex)
            {
                atomic_store_explicit(&deletionFlags[object.connectionStart + i], 1u, memory_order_relaxed);
                auto neighbor = particles[other];
                for (uint j = 0; j < neighbor.connectionCount; ++j)
                {
                    if (connections[neighbor.connectionStart + j].particleIndex == index)
                    {
                        atomic_store_explicit(&deletionFlags[neighbor.connectionStart + j], 1u, memory_order_relaxed);
                    }
                }
                neural[index].activity.signals[RECONNECTOR_SUCCESS_CHANNEL] = 1.0f;
            }
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_store_explicit(&locks[index], 0u, memory_order_relaxed);
        return;
    }
    ReconnectorContext context{particles, properties, connections, cells, creatures, signals, heads, entries, &arguments};
    auto radius = arguments.radius[properties[index].color];
    auto range = int(ceil(radius));
    auto center = int2(floor(object.position));
    uint closest = INVALID_INDEX;
    float closestDistance = 0.0f;
    for (int y = -range; y <= range; ++y)
    {
        for (int x = -range; x <= range; ++x)
        {
            auto entry = reconnectorFirstEntry(context, center + int2(x, y));
            for (uint level = 0; level < 10u && entry != INVALID_INDEX; ++level)
            {
                auto record = entries[entry];
                auto other = record.particleIndex;
                entry = record.next;
                if (!reconnectorInRange(context, index, other, radius) || reconnectorCloselyConnected(context, index, other)
                    || !reconnectorEligible(context, index, other) || reconnectorBlocked(context, index, other))
                {
                    continue;
                }
                auto distance = precise::length(wrapDirection(particles[other].position - object.position, arguments.physics.worldSize));
                if (closest == INVALID_INDEX || distance < closestDistance)
                {
                    closest = other;
                    closestDistance = distance;
                }
            }
        }
    }
    if (closest != INVALID_INDEX && lockConnectionPair(locks, index, closest))
    {
        if (object.connectionCount < CONNECTION_LIMIT && particles[closest].connectionCount < CONNECTION_LIMIT)
        {
            targets[index] = closest;
            neural[index].activity.signals[RECONNECTOR_SUCCESS_CHANNEL] = 1.0f;
        }
        unlockConnectionPair(locks, index, closest);
    }
}

kernel void commitReconnectorPairs(
    coherent(device) device Particle* particles [[buffer(0)]],
    coherent(device) device Connection* connections [[buffer(1)]],
    coherent(device) device uint* deletionFlags [[buffer(2)]],
    coherent(device) device atomic_uint* locks [[buffer(3)]],
    device const uint* targets [[buffer(4)]],
    device atomic_uint* addedConnections [[buffer(5)]],
    constant Parameters& parameters [[buffer(6)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.particleCount && targets[index] != INVALID_INDEX
        && commitConnectionPair(FusionCandidate{index, targets[index]}, particles, connections, deletionFlags, locks, parameters))
    {
        atomic_fetch_add_explicit(addedConnections, 2u, memory_order_relaxed);
    }
}
