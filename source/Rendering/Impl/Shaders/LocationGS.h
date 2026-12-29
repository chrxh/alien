#pragma once

#include <string_view>

namespace Shaders
{
    std::string_view const LocationGS = R"(
#version 450
layout (points) in;
layout (triangle_strip, max_vertices = 4) out;

in vec3 vColor[];
in vec2 vWorldPos[];
flat in int vShapeType[];
in float vDimension1[];
in float vDimension2[];
in float vFadeoutRadius[];
in float vOpacity[];
flat in int vFieldType[];
in float vFieldParam1[];
in float vFieldParam2[];
flat in int vColored[];

out vec3 gColor;
flat out int gShapeType;
out float gDimension1;
out float gDimension2;
out float gFadeoutRadius;
out float gOpacity;
flat out int gFieldType;
out float gFieldParam1;
out float gFieldParam2;
flat out int gColored;
out vec2 gOffset;  // From the center in world coordinates

uniform vec2 viewportSize;
uniform float zoom;
uniform float renderScale;
uniform vec2 worldSize;
uniform bool borderlessRendering;

// Outputs are undefined after EmitVertex, so each vertex sets all of them
void emitVertex(vec2 offset)
{
    // The y axis of the normalized device coordinates runs upwards
    vec4 center = gl_in[0].gl_Position;
    gl_Position = vec4(center.xy + vec2(offset.x, -offset.y) * zoom / viewportSize * 2.0, center.z, 1.0);
    gOffset = offset;
    gColor = vColor[0];
    gShapeType = vShapeType[0];
    gDimension1 = vDimension1[0];
    gDimension2 = vDimension2[0];
    gFadeoutRadius = vFadeoutRadius[0];
    gOpacity = vOpacity[0];
    gFieldType = vFieldType[0];
    gFieldParam1 = vFieldParam1[0];
    gFieldParam2 = vFieldParam2[0];
    gColored = vColored[0];
    EmitVertex();
}

void main()
{
    // Extent of the quad relative to the center in world coordinates, with some padding for anti-aliasing (4 pixels worth in world space)
    vec2 halfSize;
    if (vShapeType[0] == 0) {
        halfSize = vec2(vDimension1[0] + vFadeoutRadius[0]);
    } else {
        halfSize = vec2(vDimension1[0], vDimension2[0]) * 0.5 + vFadeoutRadius[0];
    }
    halfSize += 4.0 * renderScale / zoom;

    // A rectangle ends where its periodic copy is closer
    if (vShapeType[0] != 0) {
        halfSize = min(halfSize, worldSize * 0.5);
    }
    vec2 lower = -halfSize;
    vec2 upper = halfSize;

    // Clip the quad at the world boundaries
    if (!borderlessRendering) {
        lower = max(lower, -vWorldPos[0]);
        upper = min(upper, worldSize - vWorldPos[0]);
    }
    if (lower.x >= upper.x || lower.y >= upper.y) {
        return;
    }

    // Generate quad (4 vertices as triangle strip)
    emitVertex(vec2(lower.x, upper.y));
    emitVertex(upper);
    emitVertex(lower);
    emitVertex(vec2(upper.x, lower.y));

    EndPrimitive();
}
)";
}
