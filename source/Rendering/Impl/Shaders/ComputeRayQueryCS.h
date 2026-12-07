#pragma once

#include <string_view>

namespace Shaders
{
    std::string_view const ComputeRayQueryCS = R"(
struct ComputeSceneNode
{
    vec4 bounds;
    // x: geometry kind, y: primitive index, z: Morton key, w: original ordinal
    uvec4 primitive;
};
layout(set = 0, binding = 1, std430) buffer ComputeSceneBuffer { ComputeSceneNode sceneNodes[]; };
const uint scene = 0u;
const uint RayFlagsNone = 0u;

struct rayQueryEXT
{
    vec3 origin;
    vec3 direction;
    float minDistance;
    float maxDistance;
    uint cursor;
    uint kind;
    uint primitive;
};

uint nextComputeSceneNode(uint index)
{
    while (index > 1u && (index & 1u) != 0u)
    {
        index >>= 1u;
    }
    return index <= 1u ? 0u : index + 1u;
}

bool intersectsComputeSceneNode(rayQueryEXT query, vec4 bounds)
{
    if (any(greaterThan(bounds.xy, bounds.zw)))
    {
        return false;
    }
    vec3 lower = vec3(bounds.xy, -1.0);
    vec3 upper = vec3(bounds.zw, 2.0);
    float nearDistance = query.minDistance;
    float farDistance = query.maxDistance;
    for (int axis = 0; axis < 3; ++axis)
    {
        if (query.direction[axis] == 0.0)
        {
            if (query.origin[axis] < lower[axis] || query.origin[axis] > upper[axis])
            {
                return false;
            }
        }
        else
        {
            float a = (lower[axis] - query.origin[axis]) / query.direction[axis];
            float b = (upper[axis] - query.origin[axis]) / query.direction[axis];
            nearDistance = max(nearDistance, min(a, b));
            farDistance = min(farDistance, max(a, b));
            if (nearDistance > farDistance)
            {
                return false;
            }
        }
    }
    return true;
}

void rayQueryInitializeEXT(inout rayQueryEXT query, uint sceneIndex, uint flags, uint mask,
    vec3 origin, float minDistance, vec3 direction, float maxDistance)
{
    query.origin = origin;
    query.direction = direction;
    query.minDistance = minDistance;
    query.maxDistance = maxDistance;
    query.cursor = 1u;
    query.kind = 0u;
    query.primitive = 0u;
}

bool rayQueryProceedEXT(inout rayQueryEXT query)
{
    while (query.cursor != 0u)
    {
        uint index = query.cursor;
        ComputeSceneNode node = sceneNodes[index];
        bool intersects = intersectsComputeSceneNode(query, node.bounds);
        if (intersects && node.primitive.x == 0u)
        {
            query.cursor = index * 2u;
        }
        else
        {
            query.cursor = nextComputeSceneNode(index);
            if (intersects)
            {
                query.kind = node.primitive.x;
                query.primitive = node.primitive.y;
                return true;
            }
        }
    }
    return false;
}

uint rayQueryGetIntersectionGeometryIndexEXT(rayQueryEXT query, bool committed) { return query.kind - 1u; }
uint rayQueryGetIntersectionPrimitiveIndexEXT(rayQueryEXT query, bool committed) { return query.primitive; }
void rayQueryTerminateEXT(inout rayQueryEXT query) { query.cursor = 0u; }
)";

    std::string_view const ComputeSceneBuildCS = R"(
layout(push_constant) uniform ComputeBuildConstants { uint firstNode; uint numNodes; uint sortStage; uint sortDistance; } build;

uint spreadComputeMortonBits(uint value)
{
    value = (value | (value << 8u)) & 0x00ff00ffu;
    value = (value | (value << 4u)) & 0x0f0f0f0fu;
    value = (value | (value << 2u)) & 0x33333333u;
    return (value | (value << 1u)) & 0x55555555u;
}

uint computeMortonKey(vec4 bounds)
{
    vec2 center = 0.5 * (bounds.xy + bounds.zw);
    vec2 position = clamp((center - frame.rect.xy) / (frame.view.xy / frame.view.z), vec2(0.0), vec2(1.0));
    uvec2 cell = uvec2(position * 32767.0);
    return spreadComputeMortonBits(cell.x) | (spreadComputeMortonBits(cell.y) << 1u);
}

void main()
{
    uint offset = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * gl_WorkGroupSize.x;
    if (offset >= build.numNodes) return;
    uint index = build.firstNode + offset;
    if (build.sortStage != 0u)
    {
        uint partner = offset ^ build.sortDistance;
        if (partner <= offset) return;
        ComputeSceneNode a = sceneNodes[index];
        ComputeSceneNode b = sceneNodes[build.firstNode + partner];
        bool greater = a.primitive.z > b.primitive.z || (a.primitive.z == b.primitive.z && a.primitive.w > b.primitive.w);
        bool less = a.primitive.z < b.primitive.z || (a.primitive.z == b.primitive.z && a.primitive.w < b.primitive.w);
        bool ascending = (offset & build.sortStage) == 0u;
        if (ascending ? greater : less)
        {
            sceneNodes[index] = b;
            sceneNodes[build.firstNode + partner] = a;
        }
        return;
    }
    ComputeSceneNode node;
    if (index >= frame.counts.w)
    {
        uint primitive = index - frame.counts.w;
        uint count = frame.counts.x + frame.counts.y + frame.counts.z;
        node.bounds = vec4(1.0, 1.0, -1.0, -1.0);
        node.primitive = uvec4(1u, 0u, 0xffffffffu, primitive);
        if (primitive < count)
        {
            Aabb bounds;
            if (primitive < frame.counts.x)
            {
                bounds = sphereAabbs[primitive];
                node.primitive = uvec4(1u, primitive, 0u, 0u);
            }
            else if (primitive < frame.counts.x + frame.counts.y)
            {
                primitive -= frame.counts.x;
                bounds = capsuleAabbs[primitive];
                node.primitive = uvec4(2u, primitive, 0u, 0u);
            }
            else
            {
                primitive -= frame.counts.x + frame.counts.y;
                bounds = triangleAabbs[primitive];
                node.primitive = uvec4(3u, primitive, 0u, 0u);
            }
            if (!isnan(bounds.minX))
            {
                node.bounds = vec4(bounds.minX, bounds.minY, bounds.maxX, bounds.maxY);
                node.primitive.z = computeMortonKey(node.bounds);
            }
            else node.primitive.z = 0xffffffffu;
            node.primitive.w = index - frame.counts.w;
        }
    }
    else
    {
        vec4 a = sceneNodes[index * 2u].bounds;
        vec4 b = sceneNodes[index * 2u + 1u].bounds;
        bool aEmpty = any(greaterThan(a.xy, a.zw));
        bool bEmpty = any(greaterThan(b.xy, b.zw));
        node.bounds = aEmpty ? b : (bEmpty ? a : vec4(min(a.xy, b.xy), max(a.zw, b.zw)));
        node.primitive = uvec4(0u);
    }
    sceneNodes[index] = node;
}
)";
}
