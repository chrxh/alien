#pragma once

#include "MetalTypes.h"

#ifdef __METAL_VERSION__

using namespace metal;
using namespace AlienMetal;

inline float2 wrapPosition(float2 position, float2 worldSize)
{
    return position - floor(position / worldSize) * worldSize;
}

inline float2 wrapDirection(float2 displacement, float2 worldSize)
{
    return fma(-worldSize, rint(displacement / worldSize), displacement);
}

inline uint wrapCell(int coordinate, uint size)
{
    int result = coordinate % int(size);
    return uint(result < 0 ? result + int(size) : result);
}

inline float normalizedAngle(float angle, float base)
{
    angle -= floor(angle / 360.0f) * 360.0f;
    if (angle < base)
    {
        angle += 360.0f;
    }
    if (angle >= base + 360.0f)
    {
        angle -= 360.0f;
    }
    return angle;
}

inline float angleOfVector(float2 displacement)
{
    auto distance = length(displacement);
    if (distance < 1.0e-4f)
    {
        return 0.0f;
    }
    auto sineAngle = asin(clamp(-displacement.y / distance, -1.0f, 1.0f)) * (180.0f / M_PI_F);
    return displacement.x >= 0.0f ? 90.0f - sineAngle : sineAngle + 270.0f;
}

#endif
