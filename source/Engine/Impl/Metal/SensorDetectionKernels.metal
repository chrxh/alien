#include "MetalMath.h"

static_assert(sizeof(SensorDetectionParameters) == 8, "Sensor detection parameters must match the host");

kernel void resetSensorDetectionCounts(
    device atomic_uint* counts [[buffer(0)]],
    constant SensorDetectionParameters& parameters [[buffer(1)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.creatureCount)
    {
        atomic_store_explicit(&counts[index], 0u, memory_order_relaxed);
    }
}

kernel void countSensorDetections(
    device const SensorDetectionData* tags [[buffer(0)]],
    device atomic_uint* counts [[buffer(1)]],
    constant SensorDetectionParameters& parameters [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.tagCount && tags[index].targetCreatureIndex < parameters.creatureCount)
    {
        atomic_fetch_add_explicit(&counts[tags[index].targetCreatureIndex], 1u, memory_order_relaxed);
    }
}

kernel void makeSensorDetectionRanges(
    device const uint* counts [[buffer(0)]],
    device const uint* offsets [[buffer(1)]],
    device IndexRange* ranges [[buffer(2)]],
    device atomic_uint* cursors [[buffer(3)]],
    constant SensorDetectionParameters& parameters [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.creatureCount)
    {
        ranges[index] = {offsets[index], counts[index]};
        atomic_store_explicit(&cursors[index], 0u, memory_order_relaxed);
    }
}

kernel void scatterSensorDetections(
    device const SensorDetectionData* tags [[buffer(0)]],
    device const IndexRange* ranges [[buffer(1)]],
    device atomic_uint* cursors [[buffer(2)]],
    device uint* indices [[buffer(3)]],
    constant SensorDetectionParameters& parameters [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.tagCount && tags[index].targetCreatureIndex < parameters.creatureCount)
    {
        auto creature = tags[index].targetCreatureIndex;
        auto offset = atomic_fetch_add_explicit(&cursors[creature], 1u, memory_order_relaxed);
        indices[ranges[creature].start + offset] = index;
    }
}

inline bool isSensorDetectedBy(uint creature, uint detectorCreatureIdPart, uint color,
    device const SensorDetectionData* tags, device const IndexRange* ranges, device const uint* indices)
{
    auto range = ranges[creature];
    for (uint i = 0; i < range.count; ++i)
    {
        auto tag = tags[indices[range.start + i]];
        if (tag.detectorCreatureIdPart == detectorCreatureIdPart && ((tag.restrictToColors >> color) & 1u) != 0)
        {
            return true;
        }
    }
    return false;
}
