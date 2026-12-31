#pragma once

#include <string_view>

namespace Shaders
{
    std::string_view const CellTypeOverlayVS = R"(
#version 450
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aColor;
layout (location = 2) in int aState;

out vec3 vColor;
out int vCellType;
out int vObjectType;
out vec2 vWorldPos;

uniform vec2 worldSize;
uniform vec2 rectUpperLeft;
uniform vec2 rectLowerRight;
uniform float zoom;
uniform float radius;
uniform vec2 viewportSize;

const int ObjectType_RigidSolid = 4;

void main()
{
    vColor = aColor;
    // Unpack cellType (bits 0-7), objectType (bits 8-15) and isRigid (bit 17)
    vCellType = aState & 0xFF;
    vObjectType = ((aState >> 17) & 1) == 1 ? ObjectType_RigidSolid : (aState >> 8) & 0xFF;
    vWorldPos = aPos.xy;
    
    // Transform world position to normalized device coordinates
    vec2 relativePos = aPos.xy - rectUpperLeft;
    vec2 screenPos = relativePos * zoom;
    vec2 ndc = (screenPos / viewportSize) * 2.0 - 1.0;
    ndc.y = -ndc.y; // Flip Y coordinate
    gl_Position = vec4(ndc, 0.0, 1.0);
})";
}
