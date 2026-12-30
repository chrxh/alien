#pragma once

#include <string_view>

namespace Shaders
{
    // Computes the first level of the light field: the light that the objects, the energy particles and the gas emit per world unit of a ray and
    // the share of the light that they block per world unit in the alpha channel. The following levels are downsampled from it, see
    // Shaders/RayTracingOcclusionCS.h.
    std::string_view const RayTracingLightFieldCS = R"(
// A node takes the three nodes around it along each axis, so that the light of an object changes smoothly when it moves
const float BlurWeights[3] = float[3](0.25, 0.5, 0.25);

const float GasEmission = 3.0;

// Dense objects shine only at their surface. Coarser nodes carry more light out of them, which would brighten the picture when zooming out.
float getSelfShadowing(float extinction)
{
    float opticalDepth = extinction * frame.gasGrid.z;
    return opticalDepth > 1e-3 ? (1.0 - exp(-opticalDepth)) / opticalDepth : 1.0;
}

// Empty space swallows the light slowly, so that a lamp lights its surroundings but not the whole world
const float HazeExtinction = 0.012;

// Lamps outside the view fade towards the edge of the grid, so that they do not appear suddenly when the view moves
float getEdgeFade(ivec2 node)
{
    vec2 position = frame.gasGrid.xy + vec2(node) * frame.gasGrid.z;
    vec2 halfExtent = 0.5 * frame.view.xy / frame.view.z;
    vec2 offset = abs(position - frame.rect.xy - halfExtent) - halfExtent;
    return 1.0 - smoothstep(0.0, 0.95 * frame.lighting.w, max(offset.x, offset.y));
}

// With borderless rendering, each object exists once, in a part of the size of the world that is centered on the view or starts at the upper
// left corner of a larger view. The nodes outside this part take the light of the nodes at the same place of the periodic world.
ivec2 getPeriodicNode(ivec2 node)
{
    if (frame.world.z < 0.5) {
        return node;
    }
    vec2 position = frame.gasGrid.xy + vec2(node) * frame.gasGrid.z;
    vec2 start = frame.rect.xy - max(vec2(0.0), 0.5 * (frame.world.xy - frame.view.xy / frame.view.z));
    vec2 copies = floor((position - start) / frame.world.xy);
    return node - ivec2(round(copies * frame.world.xy / frame.gasGrid.z));
}

void main()
{
    ivec2 targetNode = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(targetNode, frame.gasSize.xy))) {
        return;
    }
    ivec2 node = clamp(getPeriodicNode(targetNode), ivec2(0), frame.gasSize.xy - 1);
    vec4 sum = vec4(0.0);
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            ivec2 other = node + ivec2(x, y);
            if (all(greaterThanEqual(other, ivec2(0))) && all(lessThan(other, frame.gasSize.xy))) {
                uint entry = getGasNodeIndex(other) * LightFieldStride;
                vec4 value = vec4(
                    float(lightFieldAccumulation[entry]),
                    float(lightFieldAccumulation[entry + 1u]),
                    float(lightFieldAccumulation[entry + 2u]),
                    float(lightFieldAccumulation[entry + 3u]));
                sum += BlurWeights[x + 1] * BlurWeights[y + 1] * value;
            }
        }
    }
    vec4 objects = sum / (LightFieldFixedPointScale * frame.gasGrid.z * frame.gasGrid.z);
    vec4 gas = texelFetch(gasSampler, node, 0);
    objects.rgb *= getSelfShadowing(objects.a);
    vec4 result = objects + vec4(GasEmission * gas.rgb, GasExtinction * gas.a + HazeExtinction);
    result.rgb *= getEdgeFade(targetNode);
    imageStore(lightFieldImage, targetNode, result);
}
)";
}
