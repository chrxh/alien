#include "MetalMath.h"

using namespace metal;
using namespace AlienMetal;

static_assert(sizeof(RadiationSource) == 48 && sizeof(SourceParameters) == 256, "Source layouts must match the host");

inline float2 normalizedSourceDirection(float2 value)
{
    auto magnitude = length(value);
    return magnitude > 1.0e-4f ? value / magnitude : float2(1.0f, 0.0f);
}

inline void sampleRadiationSource(
    device const RadiationSource& source,
    thread float2& position,
    thread float2& velocity,
    thread RandomState& random)
{
    position = source.position;
    float2 delta;
    if (source.shape == CIRCULAR_SOURCE)
    {
        auto radius = max(1.0f, source.radius);
        delta = float2(0.0f);
        for (uint attempt = 0; attempt < 10; ++attempt)
        {
            delta.x = randomUnit(random) * radius * 2 - radius;
            delta.y = randomUnit(random) * radius * 2 - radius;
            if (length(delta) <= radius)
            {
                break;
            }
        }
        velocity = normalizedSourceDirection(delta);
    }
    else
    {
        delta.x = randomUnit(random) * source.rect.x - source.rect.x / 2;
        delta.y = randomUnit(random) * source.rect.y - source.rect.y / 2;
        auto roundSize = min(source.rect.x, source.rect.y) / 2;
        auto corner1 = -source.rect / 2;
        auto corner2 = float2(source.rect.x, -source.rect.y) / 2;
        auto corner3 = float2(-source.rect.x, source.rect.y) / 2;
        auto corner4 = source.rect / 2;
        auto distance1 = abs(corner1 - delta);
        auto distance2 = abs(corner2 - delta);
        auto distance3 = abs(corner3 - delta);
        auto distance4 = abs(corner4 - delta);
        if (max(distance1.x, distance1.y) <= roundSize)
        {
            velocity = normalizedSourceDirection(delta - (corner1 + float2(roundSize)));
        }
        else if (max(distance2.x, distance2.y) <= roundSize)
        {
            velocity = normalizedSourceDirection(delta - (corner2 + float2(-roundSize, roundSize)));
        }
        else if (max(distance3.x, distance3.y) <= roundSize)
        {
            velocity = normalizedSourceDirection(delta - (corner3 + float2(roundSize, -roundSize)));
        }
        else if (max(distance4.x, distance4.y) <= roundSize)
        {
            velocity = normalizedSourceDirection(delta - (corner4 - float2(roundSize)));
        }
        else
        {
            velocity = float2(0.0f);
            auto dx1 = source.rect.x / 2 + delta.x;
            auto dx2 = source.rect.x / 2 - delta.x;
            auto dy1 = source.rect.y / 2 + delta.y;
            auto dy2 = source.rect.y / 2 - delta.y;
            if (dx1 <= dy1 && dx1 <= dy2 && delta.x <= 0)
            {
                velocity.x = -1;
            }
            if (dy1 <= dx1 && dy1 <= dx2 && delta.y <= 0)
            {
                velocity.y = -1;
            }
            if (dx2 <= dy1 && dx2 <= dy2 && delta.x > 0)
            {
                velocity.x = 1;
            }
            if (dy2 <= dx1 && dy2 <= dx2 && delta.y > 0)
            {
                velocity.y = 1;
            }
        }
    }
    position += delta;
    if (source.angleEnabled != 0)
    {
        auto angle = source.angle * (M_PI_F / 180.0f);
        velocity = float2(sin(angle), -cos(angle));
    }
    velocity *= 0.5f + randomUnit(random) * 0.5f;
}

inline void routeRadiationThroughSource(
    device const RadiationSource* sources,
    device const uint* active,
    uint count,
    thread float2& position,
    thread float2& velocity,
    thread RandomState& random)
{
    float total = 0.0f;
    for (uint i = 0; i < count; ++i)
    {
        if (active[i] != 0)
        {
            total += sources[i].relativeStrength;
        }
    }
    if (total <= 0.0f)
    {
        return;
    }
    auto selection = randomUnit(random);
    float cumulative = 0.0f;
    for (uint i = 0; i < count; ++i)
    {
        if (active[i] != 0)
        {
            cumulative += sources[i].relativeStrength;
            if (selection <= cumulative)
            {
                sampleRadiationSource(sources[i], position, velocity, random);
                return;
            }
        }
    }
}

kernel void calculateActiveSources(
    device const RadiationSource* sources [[buffer(0)]],
    device const Layer* layers [[buffer(1)]],
    device uint* active [[buffer(2)]],
    constant SourceParameters& arguments [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.count)
    {
        return;
    }
    uint enabled = 1u;
    for (uint i = 0; i < arguments.physics.layerCount; ++i)
    {
        if ((layers[i].flags & LAYER_DISABLE_SOURCES) != 0
            && layerWeight(layers[i], sources[index].position, arguments.physics.worldSize) < 1.0e-4f)
        {
            enabled = 0u;
        }
    }
    active[index] = enabled;
}

kernel void advanceRadiationSources(
    device RadiationSource* sources [[buffer(0)]],
    constant SourceParameters& arguments [[buffer(1)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.count)
    {
        auto source = sources[index];
        auto velocity = select(float2(0.0f), source.velocity, abs(source.velocity) > 1.0e-4f);
        sources[index].position = wrapPosition(source.position + velocity * arguments.physics.timestepSize, arguments.physics.worldSize);
    }
}
