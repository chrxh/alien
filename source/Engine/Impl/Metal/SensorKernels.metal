#include "MetalMath.h"

static_assert(sizeof(SensorCellData) == 56 && sizeof(SensorParameters) == 304, "Sensor layouts must match the host");

constant ulong SENSOR_NO_MATCH = 0xffffffffffffffffull;

struct SensorContext
{
    device const Particle* particles;
    device const ParticleProperties* properties;
    device const Connection* connections;
    device const CellStateData* cells;
    device const CreatureStateData* creatures;
    device const atomic_uint* heads;
    device const atomic_uint* links;
    device const SensorDensitySlot* densities;
    device const atomic_uint* tiles;
    device const atomic_uint* blocks;
    constant SensorParameters* arguments;
};

inline float2 sensorDirection(float angle)
{
    auto radians = angle * (M_PI_F / 180.0f);
    return float2(sin(radians), -cos(radians));
}

inline ulong packSensorMatch(float distance, float angle, float density, uint creaturePart = 0)
{
    auto encodedAngle = uint(int(normalizedAngle(angle, -180.0f) / 180.0f * 32768.0f)) & 65535u;
    auto encodedDensity = uint(min(65535.0f, density * 100.0f));
    auto encodedDistance = ulong(min(65535.0f, distance * 64.0f));
    return (encodedDistance << 48) | (ulong(encodedDensity) << 32) | (ulong(encodedAngle) << 16) | ulong(creaturePart);
}

inline float sensorMatchAngle(ulong match)
{
    auto value = uint((match >> 16) & 65535u);
    return (value < 32768 ? 0.5f + float(value) : -65536.5f + float(value)) * (180.0f / 32768.0f);
}

inline float sensorCreatureDensity(uint numCells)
{
    return numCells == 0 ? 0.0f : clamp(0.25f * log2(float(max(8u, numCells)) / 30.0f) + 0.5f, 0.0f, 1.0f);
}

inline uint sensorFirstObject(thread const SensorContext& context, float2 position)
{
    constant auto& parameters = context.arguments->grid.physics;
    auto cell = uint2(floor(wrapPosition(position, parameters.worldSize)));
    return atomic_load_explicit(&context.heads[cell.x + cell.y * parameters.gridWidth], memory_order_relaxed);
}

inline bool sensorMatchingCreature(thread const SensorContext& context, uint index, uint other, thread const SensorCellData& sensor)
{
    if (context.properties[other].type != CELL_PARTICLE || context.cells[other].creatureIndex == context.cells[index].creatureIndex
        || ((sensor.restrictToColors >> context.properties[other].color) & 1u) == 0)
    {
        return false;
    }
    auto target = context.cells[other].creatureIndex;
    auto own = context.cells[index].creatureIndex;
    auto count = context.creatures[target].numCells;
    auto related = context.creatures[target].lineageId == context.creatures[own].lineageId;
    return (sensor.minNumCells == 0 || count >= sensor.minNumCells) && (sensor.maxNumCells == 0 || count <= sensor.maxNumCells)
        && (sensor.restrictToLineage != 1 || related) && (sensor.restrictToLineage != 2 || !related);
}

inline ulong sensorMatchAt(thread const SensorContext& context, uint index, thread const SensorCellData& sensor,
    float2 position, float2 delta, float distance, bool relocation)
{
    float density = 0;
    if (sensor.mode == SENSOR_ENERGY || sensor.mode == SENSOR_FREE_CELL)
    {
        density = sensor.mode == SENSOR_ENERGY ? sensorEnergyDensity(context.densities, position, context.arguments->grid)
            : sensorFreeCellDensity(context.densities, position, sensor.restrictToColors, context.arguments->grid);
        return density >= sensor.minDensity ? packSensorMatch(distance, angleOfVector(delta), density) : SENSOR_NO_MATCH;
    }
    if (sensor.mode == SENSOR_CREATURE)
    {
        auto other = sensorFirstObject(context, position);
        while (other != INVALID_INDEX)
        {
            auto creature = context.cells[other].creatureIndex;
            auto matches = relocation
                ? context.properties[other].type == CELL_PARTICLE && uint(context.creatures[creature].id & 65535u) == sensor.lastMatchCreatureIdPart
                : sensorMatchingCreature(context, index, other, sensor);
            if (matches)
            {
                return packSensorMatch(distance, angleOfVector(delta), sensorCreatureDensity(context.creatures[creature].numCells),
                    uint(context.creatures[creature].id & 65535u));
            }
            other = atomic_load_explicit(&context.links[other], memory_order_relaxed);
        }
    }
    return SENSOR_NO_MATCH;
}

inline bool sensorSegmentsCross(float2 start, float2 end, float2 otherStart, float2 otherEnd)
{
    if (all(start == otherStart) || all(start == otherEnd) || all(end == otherStart) || all(end == otherEnd))
    {
        return false;
    }
    auto first = end - start;
    auto second = otherEnd - otherStart;
    auto divisor = second.x * first.y - second.y * first.x;
    if (abs(divisor) < 1.0e-4f)
    {
        return false;
    }
    auto relative = otherStart - start;
    auto parameter = (first.x * relative.y - first.y * relative.x) / divisor;
    if (parameter < -1.0e-4f || parameter > 1.0001f)
    {
        return false;
    }
    float along;
    if (abs(first.x) > 1.0e-4f)
    {
        along = (relative.x + parameter * second.x) / first.x;
    }
    else if (abs(first.y) > 1.0e-4f)
    {
        along = (relative.y + parameter * second.y) / first.y;
    }
    else
    {
        return false;
    }
    return along >= 1.0e-4f && along <= 0.9999f;
}

inline bool sensorBlockedByConnections(thread const SensorContext& context, float2 origin, float angle,
    threadgroup const uint* nearby, uint count)
{
    auto direction = sensorDirection(angle);
    auto end = origin + direction * 10.0f;
    for (uint i = 0; i < count; ++i)
    {
        auto object = context.particles[nearby[i]];
        auto delta = object.position - origin;
        auto side = direction.x * delta.y - direction.y * delta.x;
        for (uint j = 0; j < object.connectionCount; ++j)
        {
            auto target = context.particles[context.connections[object.connectionStart + j].particleIndex].position;
            auto otherDelta = target - origin;
            auto otherSide = direction.x * otherDelta.y - direction.y * otherDelta.x;
            if (side * otherSide <= 0.0f && sensorSegmentsCross(object.position, target, origin, end))
            {
                return true;
            }
        }
    }
    return false;
}

inline float2 sensorRayRangeInSquare(float2 position, float2 direction, float size)
{
    auto enter = -2.0f * size;
    auto leave = 2.0f * size;
    for (uint axis = 0; axis < 2; ++axis)
    {
        if (abs(direction[axis]) > 1.0e-4f)
        {
            auto start = floor(position[axis] / size) * size;
            auto inverse = 1.0f / direction[axis];
            auto first = (start - position[axis]) * inverse;
            auto second = (start + size - position[axis]) * inverse;
            enter = max(enter, min(first, second));
            leave = min(leave, max(first, second));
        }
    }
    return float2(enter, leave);
}

inline bool sensorSolidNearSegment(thread const SensorContext& context, float2 position, float2 direction, float2 range)
{
    if (!sensorHasSolidNearBlockOf(context.blocks, position, context.arguments->grid))
    {
        return false;
    }
    auto start = position + direction * range.x;
    auto end = position + direction * range.y;
    return sensorHasSolidInArea(context.tiles, int2(floor(min(start, end) - 0.75f)), int2(floor(max(start, end) + 0.75f)), context.arguments->grid);
}

inline bool sensorSolidNearPosition(thread const SensorContext& context, float2 position, float2 direction, float distance)
{
    constant auto& parameters = context.arguments->grid.physics;
    auto minimum = int2(floor(position - 0.75f));
    auto maximum = int2(floor(position + 0.75f));
    if (!sensorHasSolidInArea(context.tiles, minimum, maximum, context.arguments->grid))
    {
        return false;
    }
    for (int y = minimum.y; y <= maximum.y; ++y)
    {
        for (int x = minimum.x; x <= maximum.x; ++x)
        {
            uint2 cell{wrapCell(x, parameters.gridWidth), wrapCell(y, parameters.gridHeight)};
            if (!sensorHasSolid(context.tiles, int2(cell), context.arguments->grid))
            {
                continue;
            }
            auto other = atomic_load_explicit(&context.heads[cell.x + cell.y * parameters.gridWidth], memory_order_relaxed);
            for (uint level = 0; level < 10 && other != INVALID_INDEX; ++level)
            {
                if (context.properties[other].type == SOLID_PARTICLE)
                {
                    auto delta = wrapDirection(context.particles[other].position - position, parameters.worldSize);
                    if (dot(delta, delta) <= 0.75f * 0.75f && dot(delta, direction) + distance >= 0.0f)
                    {
                        return true;
                    }
                }
                other = atomic_load_explicit(&context.links[other], memory_order_relaxed);
            }
        }
    }
    return false;
}

inline bool sensorRayHit(thread const SensorContext& context, float2 origin, float2 direction, float distance)
{
    return sensorSolidNearPosition(context, wrapPosition(origin + direction * distance, context.arguments->grid.physics.worldSize), direction, distance);
}

inline float sensorSolidInSegment(thread const SensorContext& context, float2 origin, float2 direction, float start, float end, uint refinements)
{
    for (float distance = start; distance <= end; distance += 1.0f)
    {
        if (!sensorRayHit(context, origin, direction, distance))
        {
            continue;
        }
        auto lower = max(distance - 1.0f, 0.0f);
        auto upper = distance;
        if (sensorRayHit(context, origin, direction, lower))
        {
            return lower;
        }
        for (uint i = 0; i < refinements; ++i)
        {
            auto middle = 0.5f * (lower + upper);
            if (sensorRayHit(context, origin, direction, middle))
            {
                upper = middle;
            }
            else
            {
                lower = middle;
            }
        }
        return upper;
    }
    return -1.0f;
}

inline float sensorSolidAlongRay(thread const SensorContext& context, float2 origin, float angle, float minimum, float maximum, float seed, uint refinements)
{
    auto direction = sensorDirection(angle);
    auto distance = seed;
    while (distance <= maximum)
    {
        auto position = wrapPosition(origin + direction * distance, context.arguments->grid.physics.worldSize);
        if (!sensorHasSolidNearBlockOf(context.blocks, position, context.arguments->grid))
        {
            distance += max(sensorRayRangeInSquare(position, direction, 32.0f).y, 0.0f) + 0.05f;
            continue;
        }
        auto range = sensorRayRangeInSquare(position, direction, 8.0f);
        if (sensorSolidNearSegment(context, position, direction, range))
        {
            auto hit = sensorSolidInSegment(context, origin, direction, max(seed, distance + range.x - 0.75f), min(maximum, distance + range.y + 0.75f), refinements);
            if (hit >= 0.0f)
            {
                return hit >= minimum ? hit : -1.0f;
            }
        }
        distance += max(range.y, 0.0f) + 0.05f;
    }
    return -1.0f;
}

inline bool sensorOccluded(thread const SensorContext& context, float2 origin, float angle, float distance)
{
    auto hit = sensorSolidAlongRay(context, origin, angle, -1.0f, distance, 0.0f, 2);
    return hit >= 0.0f && min(distance, hit) < distance;
}

inline ulong sensorScanRay(thread const SensorContext& context, uint index, thread const SensorCellData& sensor, float angle,
    float seed, float minimum, float maximum)
{
    auto origin = context.particles[index].position;
    if (sensor.mode == SENSOR_SOLID)
    {
        auto hit = sensorSolidAlongRay(context, origin, angle, minimum, maximum, seed, 6);
        return hit >= 0.0f ? packSensorMatch(hit, angle, 1.0f) : SENSOR_NO_MATCH;
    }
    auto direction = sensorDirection(angle);
    auto freeLength = maximum;
    for (float distance = seed; distance <= freeLength; distance += 8.0f)
    {
        auto delta = direction * distance;
        auto position = wrapPosition(origin + delta, context.arguments->grid.physics.worldSize);
        if (distance > minimum)
        {
            auto match = sensorMatchAt(context, index, sensor, position, delta, distance, false);
            if (match != SENSOR_NO_MATCH)
            {
                return sensorOccluded(context, origin, angle, distance) ? SENSOR_NO_MATCH : match;
            }
        }
        auto range = sensorRayRangeInSquare(position, direction, 8.0f);
        if (sensorSolidNearSegment(context, position, direction, range))
        {
            auto hit = sensorSolidInSegment(context, origin, direction, max(distance + range.x - 0.75f, 0.0f), min(distance + range.y + 0.75f, maximum), 2);
            if (hit >= 0.0f)
            {
                freeLength = min(freeLength, hit);
            }
        }
    }
    return SENSOR_NO_MATCH;
}

inline uint sensorNearestCreature(thread const SensorContext& context, uint index, thread const SensorCellData& sensor,
    bool matched, thread const uint* excluded, uint excludedCount)
{
    constant auto& parameters = context.arguments->grid.physics;
    auto center = int2(floor(sensor.lastMatchPosition));
    uint bestKey = INVALID_INDEX;
    uint bestCreature = INVALID_INDEX;
    auto detached = (context.particles[index].flags & DETACHED_PARTICLE) != 0;
    for (int y = -4; y <= 4; ++y)
    {
        for (int x = -4; x <= 4; ++x)
        {
            uint2 cell{wrapCell(center.x + x, parameters.gridWidth), wrapCell(center.y + y, parameters.gridHeight)};
            auto other = atomic_load_explicit(&context.heads[cell.x + cell.y * parameters.gridWidth], memory_order_relaxed);
            for (uint level = 0; level < 10 && other != INVALID_INDEX; ++level)
            {
                auto candidate = other;
                other = atomic_load_explicit(&context.links[other], memory_order_relaxed);
                if (context.properties[candidate].type != CELL_PARTICLE || length(context.particles[candidate].position - sensor.lastMatchPosition) > 4.0f
                    || detached != ((context.particles[candidate].flags & DETACHED_PARTICLE) != 0))
                {
                    continue;
                }
                auto creature = context.cells[candidate].creatureIndex;
                auto part = uint(context.creatures[creature].id & 65535u);
                if (matched ? creature == context.cells[index].creatureIndex || part != sensor.lastMatchCreatureIdPart
                            : !sensorMatchingCreature(context, index, candidate, sensor))
                {
                    continue;
                }
                bool skip = false;
                for (uint i = 0; i < excludedCount; ++i)
                {
                    skip = skip || excluded[i] == creature;
                }
                if (skip)
                {
                    continue;
                }
                auto distance = length(wrapDirection(context.particles[candidate].position - sensor.lastMatchPosition, parameters.worldSize));
                auto key = (uint(distance * 64.0f) << 16) | part;
                if (key < bestKey)
                {
                    bestKey = key;
                    bestCreature = creature;
                }
            }
        }
    }
    return bestCreature;
}

kernel void processSensors(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device const Connection* connections [[buffer(2)]],
    device const CellStateData* cells [[buffer(3)]],
    device const CreatureStateData* creatures [[buffer(4)]],
    device const atomic_uint* heads [[buffer(5)]],
    device const atomic_uint* links [[buffer(6)]],
    device const SensorDensitySlot* densities [[buffer(7)]],
    device const atomic_uint* tiles [[buffer(8)]],
    device const atomic_uint* blocks [[buffer(9)]],
    device const uint* sensorIndices [[buffer(10)]],
    device SensorCellData* sensors [[buffer(11)]],
    device NeuralStateData* states [[buffer(12)]],
    device RandomState* randomStates [[buffer(13)]],
    device SensorDetectionData* detections [[buffer(14)]],
    constant SensorParameters& arguments [[buffer(15)]],
    uint lane [[thread_index_in_threadgroup]],
    uint3 group [[threadgroup_position_in_grid]])
{
    if (group.x >= arguments.sensorCount)
    {
        return;
    }
    auto index = sensorIndices[group.x];
    auto sensor = packedCell(sensors, index);
    if (lane < SENSOR_TAG_LIMIT)
    {
        detections[group.x * SENSOR_TAG_LIMIT + lane] = {INVALID_INDEX, 0, 0, 0};
    }
    if (!signalCellReady(index, properties, cells) || cells[index].frontAngle == BIOLOGY_UNSET_FRONT_ANGLE
        || ((sensor.flags & SENSOR_AUTO_TRIGGER) == 0 && abs(states[index].activity.signals[0]) < 0.1f))
    {
        return;
    }
    SensorContext context{particles, properties, connections, cells, creatures, heads, links, densities, tiles, blocks, &arguments};
    auto origin = particles[index].position;
    auto minimum = float(sensor.minRange);
    auto maximum = min(arguments.radius[properties[index].color], float(sensor.maxRange));
    auto relocation = states[index].activity.signals[0] < -1.0e-4f && sensor.lastMatchAvailable != 0;
    threadgroup ulong results[SENSOR_RAY_COUNT];
    threadgroup uint nearby[81];
    threadgroup atomic_uint nearCount;
    threadgroup float seedAngle;
    threadgroup uint raySeed;
    if (lane == 0)
    {
        atomic_store_explicit(&nearCount, 0u, memory_order_relaxed);
        if (!relocation)
        {
            auto random = randomStates[packedCellSlot(sensors, index)];
            seedAngle = randomUnit(random) * 360.0f;
            raySeed = nextRandom(random);
            randomStates[packedCellSlot(sensors, index)] = random;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong best = SENSOR_NO_MATCH;
    if (relocation)
    {
        for (int y = -32; y < 32; ++y)
        {
            auto position = sensor.lastMatchPosition + float2(float(int(lane) - 32), float(y));
            auto delta = wrapDirection(position - origin, arguments.grid.physics.worldSize);
            auto match = sensorMatchAt(context, index, sensor, position, delta, length(delta), true);
            if (match != SENSOR_NO_MATCH)
            {
                best = match;
                break;
            }
        }
    }
    else
    {
        auto center = int2(floor(origin));
        auto detached = (particles[index].flags & DETACHED_PARTICLE) != 0;
        for (uint positionIndex = lane; positionIndex < 81; positionIndex += SENSOR_RAY_COUNT)
        {
            int2 position = center + int2(int(positionIndex % 9) - 4, int(positionIndex / 9) - 4);
            auto other = sensorFirstObject(context, float2(position));
            for (uint level = 0; level < 10 && other != INVALID_INDEX; ++level)
            {
                if (properties[other].type == CELL_PARTICLE && cells[other].creatureIndex == cells[index].creatureIndex
                    && length(particles[other].position - origin) <= 4.0f && detached == ((particles[other].flags & DETACHED_PARTICLE) != 0))
                {
                    auto offset = atomic_fetch_add_explicit(&nearCount, 1u, memory_order_relaxed);
                    if (offset < 81)
                    {
                        nearby[offset] = other;
                    }
                }
                other = atomic_load_explicit(&links[other], memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto count = min(81u, atomic_load_explicit(&nearCount, memory_order_relaxed));
        if (sensor.mode == SENSOR_CREATURE)
        {
            for (uint positionIndex = lane; positionIndex < 289; positionIndex += SENSOR_RAY_COUNT)
            {
                auto delta = float2(float(int(positionIndex % 17) - 8), float(int(positionIndex / 17) - 8));
                auto distance = length(delta);
                if (distance <= minimum || distance > maximum)
                {
                    continue;
                }
                auto match = sensorMatchAt(context, index, sensor, wrapPosition(origin + delta, arguments.grid.physics.worldSize), delta, distance, false);
                if (match != SENSOR_NO_MATCH)
                {
                    auto angle = angleOfVector(delta);
                    if (!sensorBlockedByConnections(context, origin, angle, nearby, count) && !sensorOccluded(context, origin, angle, distance))
                    {
                        best = min(best, match);
                    }
                }
            }
        }
        results[lane] = best;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint offset = SENSOR_RAY_COUNT / 2; offset != 0; offset /= 2)
        {
            if (lane < offset)
            {
                results[lane] = min(results[lane], results[lane + offset]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        best = results[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (best == SENSOR_NO_MATCH)
        {
            auto angle = 360.0f * float(lane) / float(SENSOR_RAY_COUNT) + seedAngle;
            if (!sensorBlockedByConnections(context, origin, angle, nearby, count))
            {
                auto random = makeRandom(ulong(raySeed), ulong(lane));
                auto seed = randomUnit(random) * (sensor.mode == SENSOR_SOLID ? 1.0f : 8.0f);
                best = sensorScanRay(context, index, sensor, angle, seed, minimum, maximum);
            }
        }
    }
    results[lane] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint offset = SENSOR_RAY_COUNT / 2; offset != 0; offset /= 2)
    {
        if (lane < offset)
        {
            results[lane] = min(results[lane], results[lane + offset]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0)
    {
        auto match = results[0];
        auto distance = float(match >> 48) / 64.0f;
        auto angle = sensorMatchAngle(match);
        auto valid = match != SENSOR_NO_MATCH && (!relocation || (distance >= minimum && distance <= maximum && !sensorOccluded(context, origin, angle, distance)));
        if (valid)
        {
            auto reference = angleOfVector(communicationReference(index, particles, connections, arguments.grid.physics.worldSize));
            states[index].activity.signals[0] = 1.0f;
            states[index].activity.signals[1] = normalizedAngle(angle - reference - cells[index].frontAngle, -180.0f) / 180.0f;
            states[index].activity.signals[2] = min(1.0f, float((match >> 32) & 65535u) / 100.0f);
            states[index].activity.signals[3] = 1.0f / (1.0f + distance / 128.0f);
            if (sensor.mode != SENSOR_SOLID)
            {
                sensor.lastMatchAvailable = 1;
                sensor.lastMatchCreatureIdPart = uint(match & 65535u);
                sensor.lastMatchPosition = wrapPosition(origin + sensorDirection(angle) * distance, arguments.grid.physics.worldSize);
            }
        }
        else
        {
            sensor.lastMatchAvailable = 0;
            states[index].activity.signals[0] = 0.0f;
        }
        packedCell(sensors, index) = sensor;
        if ((sensor.flags & SENSOR_TAG_FOR_ATTACKERS) != 0 && sensor.mode == SENSOR_CREATURE && sensor.lastMatchAvailable != 0)
        {
            uint excluded[SENSOR_TAG_LIMIT] = {INVALID_INDEX, INVALID_INDEX, INVALID_INDEX, INVALID_INDEX};
            for (uint i = 0; i < SENSOR_TAG_LIMIT; ++i)
            {
                auto target = sensorNearestCreature(context, index, sensor, i == 0, excluded, i);
                if (target == INVALID_INDEX && i != 0)
                {
                    break;
                }
                excluded[i] = target;
                detections[group.x * SENSOR_TAG_LIMIT + i] = {target, uint(creatures[cells[index].creatureIndex].id & 65535u), sensor.restrictToColors, 0};
            }
        }
    }
}
