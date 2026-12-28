#pragma once

#include <string_view>

namespace Shaders
{
    // Derives the objects from the geometry buffers and creates the bounding boxes of the groups that form the tissue: each cell alone, each
    // connection together with its two cells and each triangle together with its corners. With radiation sources, the spheres also add their
    // occlusion to the gas grid, see Shaders/RayTracingOcclusionCS.h. With ray queries, the strands and the triangles do not: they overlap the
    // spheres and each other, while the occlusion of the gas grid adds up as if the objects lay independently of each other. With them, the
    // creatures would shade the far part of the beams several times as much as the ray query sees them shade the near part. The spheres alone
    // come close to it. Without ray queries, the whole beams are shaded by the gas grid, see getResolvedOcclusion.
    std::string_view const RayTracingPrepareCS = R"(
// A cell being digested by an attacker pales and loses brightness
const float DigestionPaling = 0.35;
const float DigestionDimming = 0.15;

Sphere createSphere(uint index)
{
    ObjectVertex object = objects[index];
    int objectType = getObjectType(object);
    vec3 color = vec3(object.color[0], object.color[1], object.color[2]);
    vec3 hue = getHue(color);
    hue = mix(hue, vec3(luminance(hue)), DigestionPaling * object.digestion);

    float radius = CellRadius;
    float material = Material_Tissue;
    if (objectType == ObjectType_Solid) {
        radius = SolidRadius;
        material = Material_Solid;
    } else if (objectType == ObjectType_FreeCell) {
        radius = FreeCellRadius;
    } else if (objectType == ObjectType_Fluid) {
        material = Material_Inactive;
    }

    // The height of an object derives from its id and the id of its creature and therefore stays the same over time
    float seed = fract(object.pos[2] * 997.13 + 0.31);

    Sphere result;
    result.centerRadius = vec4(object.pos[0], object.pos[1], 0.0, radius);
    result.hueMaterial = vec4(hue, material);
    result.details = vec4(getBrightness(color) * (1.0 - DigestionDimming * object.digestion), seed, float((object.state >> 16) & 1), object.digestion);
    result.neuron = vec4(objectType == ObjectType_Cell ? 1.0 : 0.0, object.activity, float(object.state & 0xff), 0.0);
    result.food = unpackUnorm4x8(object.food);
    return result;
}

// Without visible tissue, the scene only serves the shadows of the light of the radiation sources, which need the sizes of the objects close
// up
bool isSceneForShadowsOnly()
{
    return frame.tissue.w <= 0.0;
}

// The rays to a radiation source start at most about one node of the source light grid beyond its range around the area of the source.
// Sources without shadows trace no rays.
bool isInSourceLightRange(vec2 lower, vec2 upper)
{
    vec2 center = 0.5 * (lower + upper);
    float radius = 0.5 * length(upper - lower) + getSourceLightNodeDistance();
    for (int i = 0; i < frame.numSourceLights.x; ++i) {
        SourceLight light = frame.sourceLights[i];
        if (light.color.w <= 0.0) {
            continue;
        }
        light.centerRangeShape.xy = getNearestSourceCenter(light, center);
        if (length(getClosestSourcePoint(light, center) - center) <= light.centerRangeShape.z + radius) {
            return true;
        }
    }
    return false;
}

// A NaN as minimum deactivates the bounding box for the acceleration structure, a minimum above the maximum for the scene grid
float getInactiveMinimum()
{
#ifdef HARDWARE_RAY_TRACING
    return uintBitsToFloat(0x7fc00000u);
#else
    return 1e20;
#endif
}

// The boxes extend over all heights, since the rays run vertically. Shadows only need the objects in the range of the sources.
Aabb createAabb(vec2 lower, vec2 upper, bool enabled)
{
    enabled = enabled && (!isSceneForShadowsOnly() || isInSourceLightRange(lower, upper));
    return Aabb(enabled ? lower.x : getInactiveMinimum(), lower.y, -1.0, upper.x, upper.y, 2.0);
}

float getCellExtent(Sphere sphere)
{
    float shadowExtent = sphere.centerRadius.w + getShadowBeamMargin();
    return isSceneForShadowsOnly() ? shadowExtent : max(getMaxCellKernelRadius(sphere), shadowExtent);
}

// Each object is distributed bilinearly over the four nodes of the gas grid around its center
void addOcclusion(vec2 position, vec3 occlusion)
{
    vec2 node = (position - frame.gasGrid.xy) / frame.gasGrid.z;
    ivec2 base = ivec2(floor(node));
    vec2 fraction = node - vec2(base);
    for (int i = 0; i < 4; ++i) {
        ivec2 offset = ivec2(i & 1, i >> 1);
        ivec2 target = base + offset;
        if (any(lessThan(target, ivec2(0))) || any(greaterThanEqual(target, frame.gasSize.xy))) {
            continue;
        }
        vec3 value = occlusion * (getBilinearWeight(fraction, offset) * OcclusionFixedPointScale);
        uint entry = getGasNodeIndex(target) * OcclusionStride;
        atomicAdd(occlusionAccumulation[entry], uint(value.r + 0.5));
        atomicAdd(occlusionAccumulation[entry + 1u], uint(value.g + 0.5));
        atomicAdd(occlusionAccumulation[entry + 2u], uint(value.b + 0.5));
    }
}

#ifndef HARDWARE_RAY_TRACING
// Without ray queries, the occlusion pyramid also holds the objects close to the nodes of the source light grid. Hence the strands and the
// triangles close the gaps between the cells. While the nodes of the gas grid resolve the objects, their full absorption counts.
vec3 getResolvedOcclusion(float perimeter, float area, vec3 absorption)
{
    if (perimeter < 1e-4 || area < 1e-6) {
        return vec3(0.0);
    }
    float averagePathLength = min(Pi * area / perimeter, 0.5 * frame.gasGrid.z);
    return area / averagePathLength * (1.0 - exp(-absorption * averagePathLength));
}

void addStrandOcclusion(Sphere a, Sphere b)
{
    float strandLength = length(b.centerRadius.xy - a.centerRadius.xy);
    vec3 absorption = 0.5 * (getAbsorption(a) + getAbsorption(b));
    vec3 occlusion = getResolvedOcclusion(2.0 * (strandLength + 2.0 * StrandHalfWidth), 2.0 * StrandHalfWidth * strandLength, absorption);
    int numPoints = clamp(int(ceil(strandLength / (2.0 * frame.gasGrid.z))), 1, 4);
    for (int i = 0; i < numPoints; ++i) {
        addOcclusion(mix(a.centerRadius.xy, b.centerRadius.xy, (float(i) + 0.5) / float(numPoints)), occlusion / float(numPoints));
    }
}

void addTriangleOcclusion(Sphere a, Sphere b, Sphere c)
{
    vec2 ab = b.centerRadius.xy - a.centerRadius.xy;
    vec2 ac = c.centerRadius.xy - a.centerRadius.xy;
    float perimeter = length(ab) + length(ac) + length(ac - ab);
    vec3 absorption = (getAbsorption(a) + getAbsorption(b) + getAbsorption(c)) / 3.0;
    addOcclusion(a.centerRadius.xy + (ab + ac) / 3.0, getResolvedOcclusion(perimeter, 0.5 * abs(ab.x * ac.y - ab.y * ac.x), absorption));
}
#endif

void main()
{
    uint index = gl_GlobalInvocationID.x;
    if (index < frame.counts.x) {
        Sphere sphere = createSphere(index);
        spheres[index] = sphere;
        vec2 center = sphere.centerRadius.xy;
        float extent = getCellExtent(sphere);
        bool enabled = sphere.hueMaterial.w != Material_Inactive;
        sphereAabbs[index] = createAabb(center - extent, center + extent, enabled);
        if (isSourceLightActive() && enabled) {
            float radius = sphere.centerRadius.w;
#ifdef HARDWARE_RAY_TRACING
            addOcclusion(center, getOcclusion(2.0 * Pi * radius, Pi * radius * radius, getAbsorption(sphere)));
#else
            addOcclusion(center, getResolvedOcclusion(2.0 * Pi * radius, Pi * radius * radius, getAbsorption(sphere)));
#endif
        }
    }
    if (index < frame.counts.y) {
        uint sphereA;
        uint sphereB;
        getCapsuleSpheres(index, sphereA, sphereB);
        Sphere a = createSphere(sphereA);
        Sphere b = createSphere(sphereB);
        float strandShadowExtent = StrandHalfWidth + getShadowBeamMargin();
        float strandExtent = isSceneForShadowsOnly() ? strandShadowExtent : max(getStrandKernelRadius(getStrandSolidSmoothing(a, b)), strandShadowExtent);
        float extent = max(strandExtent, max(getCellExtent(a), getCellExtent(b)));
        bool enabled = a.hueMaterial.w != Material_Inactive && b.hueMaterial.w != Material_Inactive;
        capsuleAabbs[index] =
            createAabb(min(a.centerRadius.xy, b.centerRadius.xy) - extent, max(a.centerRadius.xy, b.centerRadius.xy) + extent, enabled);
#ifdef HARDWARE_RAY_TRACING
        if (isSourceLightActive()) {
            uint entry = getCapsuleShadowEntry(index);
            shadowCasters[entry] = vec4(a.centerRadius.xy, b.centerRadius.xy);
            shadowCasters[entry + 1u] = vec4(getAbsorption(a) + getAbsorption(b), 0.0);
        }
#else
        if (isSourceLightActive() && enabled) {
            addStrandOcclusion(a, b);
        }
#endif
    }
    if (index < frame.counts.z) {
        uint sphereA;
        uint sphereB;
        uint sphereC;
        getTriangleSpheres(index, sphereA, sphereB, sphereC);
        Sphere a = createSphere(sphereA);
        Sphere b = createSphere(sphereB);
        Sphere c = createSphere(sphereC);
        float fillExtent = isSceneForShadowsOnly() ? 0.0 : getFillFalloff();
        float extent = max(fillExtent, max(getCellExtent(a), max(getCellExtent(b), getCellExtent(c))));
        bool enabled = a.hueMaterial.w != Material_Inactive && b.hueMaterial.w != Material_Inactive && c.hueMaterial.w != Material_Inactive;
        vec2 lower = min(min(a.centerRadius.xy, b.centerRadius.xy), c.centerRadius.xy);
        vec2 upper = max(max(a.centerRadius.xy, b.centerRadius.xy), c.centerRadius.xy);
        triangleAabbs[index] = createAabb(lower - extent, upper + extent, enabled);
#ifdef HARDWARE_RAY_TRACING
        if (isSourceLightActive()) {
            uint entry = getTriangleShadowEntry(index);
            shadowCasters[entry] = vec4(a.centerRadius.xy, b.centerRadius.xy);
            shadowCasters[entry + 1u] = vec4(c.centerRadius.xy, 0.0, 0.0);
            shadowCasters[entry + 2u] = vec4(getAbsorption(a) + getAbsorption(b) + getAbsorption(c), 0.0);
        }
#else
        if (isSourceLightActive() && enabled) {
            addTriangleOcclusion(a, b, c);
        }
#endif
    }
}
)";
}
