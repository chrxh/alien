#pragma once

#include <string_view>

#include <Engine/Interface/PerlinNoiseSource.h>

namespace Shaders
{
    std::string_view const LocationFS = R"(
#version 450
out vec4 FragColor;

in vec3 gColor;
flat in int gShapeType;
in float gDimension1;
in float gDimension2;
in float gFadeoutRadius;
in float gOpacity;
flat in int gFieldType;
in float gFieldParam1;
in float gFieldParam2;
flat in int gColored;
in vec2 gOffset;

uniform float zoom;
uniform float radius;
uniform float renderScale;

const int ForceField_None = 0;
const int ForceField_Radial = 1;
const int ForceField_Central = 2;
const int ForceField_Linear = 3;
const int ForceField_PerlinNoise = 4;

const float DegToRad = 0.0174532925;
const float CentralForceFieldOffset = 50.0;
const float MaxDarkening = 0.4;
)" PERLIN_NOISE_GLSL R"(

// Returns the height of the Perlin noise height map in [0, 1]
float perlinNoiseHeight(vec2 relPos)
{
    vec2 scaledPos = relPos / max(gFieldParam1, 0.1);
    int timeIndex = int(floor(gFieldParam2));
    float timeFraction = gFieldParam2 - float(timeIndex);
    float height0 = perlinNoise(scaledPos.x, scaledPos.y, perlinHash(timeIndex));
    float height1 = perlinNoise(scaledPos.x, scaledPos.y, perlinHash(timeIndex + 1));
    return mix(height0, height1, timeFraction) + 0.5;
}

// Returns the height map of the force field in [0, 1], normalized over the extent of the layer
float fieldHeight(vec2 relPos, float outerRadius)
{
    if (gFieldType == ForceField_Radial) {
        float height = sqrt(length(relPos) / outerRadius);
        return gFieldParam1 > 0.0 ? height : 1.0 - height;
    }
    if (gFieldType == ForceField_Central) {
        float distSquared = dot(relPos, relPos);
        float outerDistSquared = outerRadius * outerRadius;
        return log(1.0 + distSquared / CentralForceFieldOffset) / log(1.0 + outerDistSquared / CentralForceFieldOffset);
    }
    if (gFieldType == ForceField_Linear) {
        // The height increases along the field direction, where an angle of 0 points upwards
        float angle = gFieldParam1 * DegToRad;
        vec2 direction = vec2(sin(angle), -cos(angle));
        return 0.5 + dot(relPos, direction) / (2.0 * outerRadius);
    }
    return perlinNoiseHeight(relPos);
}

void main()
{
    vec2 pixelOffset = gOffset;
    float alpha = 0.0;
    
    if (gShapeType == 0) {
        // Circular shape
        // Calculate distance from center using pixel offset in world space
        float distFromCenter = length(pixelOffset);
        
        // Discard pixels outside the circle + fadeout radius
        if (distFromCenter > gDimension1 + gFadeoutRadius) {
            discard;
        }
        
        // Calculate alpha based on distance
        if (distFromCenter <= gDimension1) {
            // Inside core radius - full opacity with anti-aliasing at edge
            float edgeStart = gDimension1 - 2.0 * renderScale / zoom;
            float edgeEnd = gDimension1;
            alpha = 1.0;// - smoothstep(edgeStart, edgeEnd, distFromCenter);
        } else {
            // In fadeout zone - smooth transition from core to edge
            float fadeoutStart = gDimension1;
            float fadeoutEnd = gDimension1 + gFadeoutRadius;
            alpha = 1.0 - smoothstep(fadeoutStart, fadeoutEnd, distFromCenter);
        }
        
    } else {
        // Rectangular shape
        vec2 halfSize = vec2(gDimension1 * 0.5, gDimension2 * 0.5);
        vec2 absOffset = abs(pixelOffset);
        
        // Calculate distance to rectangle edge (positive = outside, negative = inside)
        vec2 distanceFromRect = vec2(
            max(0.0, absOffset.x - halfSize.x),
            max(0.0, absOffset.y - halfSize.y)
        );
        float distToEdge = length(distanceFromRect);
        
        // Discard pixels outside the rectangle + fadeout radius
        if (distToEdge > gFadeoutRadius) {
            discard;
        }

        // Calculate alpha based on distance to edge
        if (distToEdge > 0.0) {
            // Outside rectangle, in fadeout zone
            alpha = 1.0 - smoothstep(0.0, gFadeoutRadius, distToEdge);
        } else {
            // Inside rectangle - full opacity with anti-aliasing 
            alpha = 1.0f;
        }
    }
    
    // Apply layer opacity to the calculated alpha
    alpha *= gOpacity;

    // Darken the color where the height map of the force field is high
    float darkening = 0.0;
    if (gFieldType != ForceField_None) {
        float outerRadius = (gShapeType == 0) ? gDimension1 + gFadeoutRadius : length(vec2(gDimension1, gDimension2)) * 0.5 + gFadeoutRadius;
        darkening = MaxDarkening * clamp(fieldHeight(pixelOffset, max(outerRadius, 1.0)), 0.0, 1.0);
    }

    // Without coloring, a translucent black darkens the underlying background by the same factor
    if (gColored == 0) {
        FragColor = vec4(0.0, 0.0, 0.0, alpha * darkening);
    } else {
        FragColor = vec4(gColor * (1.0 - darkening), alpha);
    }
}
)";
}
