#pragma once

#include <string_view>

namespace Shaders
{
    // Declarations shared by the compute shaders of the ray tracing, which shows the creatures as living tissue under a microscope. The
    // polygons of connected cells form translucent bodies, the cells bulge slightly out of them, free connections become thin strands.
    // Everything is computed without random samples, so that the frames are free of noise.
    // The objects of the scene are found by ray queries if HARDWARE_RAY_TRACING is defined, and in the scene grid otherwise, see
    // Shaders/RayTracingSceneGridCS.h.
    // Pixel coordinates of the internal images start at the upper left corner of the view, i.e. their rows run along the world y axis. The
    // version, the work group size and the sizes shared with Rendering/Impl/RayTracingResources.cpp are declared before, see createPipeline.
    std::string_view const RayTracingCommonCS = R"(
const float Pi = 3.14159265;
const float CameraHeight = 20.0;

// Visible size of the fills close up in world units, the sizes of the cells and the strands are declared before
const float FillOffset = 0.105;

// Zoomed out, the tissue approaches the thin lines and dots of the rasterized view, but stays at least as large as a pixel
const float FarStrandHalfWidth = 0.075;
const float FarDotRadius = 0.25;
const float MinStrandHalfWidthInPixels = 1.0;
const float MinDotRadiusInPixels = 1.75;
const float MinFillOffsetInPixels = 0.25;

// The contributions of connected objects add up to a density whose threshold forms the outline. A contribution vanishes at the range
// of its kernel, which exceeds its visible size, so that connected objects blend smoothly.
const float DensityThreshold = 0.33;
const float CellWeight = 0.8;
const float StrandWeight = 0.75;
const float FillWeight = 1.0;

// Relative deviation of the cells from a round shape
const float CellShapeVariation = 0.1;

const uint Kind_Sphere = 1u;
const uint Kind_Capsule = 2u;
const uint Kind_Triangle = 3u;
const uint NoEntry = 0xffffffffu;

const float Material_Tissue = 0.0;
const float Material_Solid = 1.0;
const float Material_Inactive = 2.0;

const int ObjectType_Solid = 0;
const int ObjectType_Fluid = 1;
const int ObjectType_FreeCell = 2;
const int ObjectType_Cell = 3;

struct ObjectVertex
{
    float pos[3];
    float color[3];
    int state;
    float highlightIntensity;
    float activity;
    float digestion;
    uint food;
};

struct Sphere
{
    vec4 centerRadius;  // xy: center, w: radius
    vec4 hueMaterial;   // rgb: hue, w: material
    vec4 details;       // x: brightness of the color, y: random seed that stays with the object, z: 1 if isolated or at the end of a chain,
                        // w: digestion by an attacker
    vec4 neuron;        // x: 1 for a cell with a neuron, y: activity of the neuron, z: cell type
    vec4 food;          // rgb: hue of the prey, w: feeding of an attacker or filling of a digestor
};

struct Aabb
{
    float minX;
    float minY;
    float minZ;
    float maxX;
    float maxY;
    float maxZ;
};

struct FluidParticle
{
    float pos[3];
    float color[3];
    float glow;
    float vel[2];
};

// Fixed point sums of the objects outside the extracted region, see ShadowGridNodeData in Engine/Interface/GeometryBuffers.h
struct ShadowGridNode
{
    uint numFluids;
    uint tissueArea;
    uint tissueHueArea[3];
    uint solidArea;
};

// A radiation source that shines from its circular or rectangular area
struct SourceLight
{
    vec4 centerRangeShape;  // xy: world position of the center, z: range of the light beyond the area, w: 0 for a circular, 1 for a
                            // rectangular area
    vec4 color;             // rgb: color times brightness, w: share of the light that the objects and the gas on the way can block
    vec4 extent;            // xy: radius of a circular area in both components or half the size of a rectangular area
};

layout(set = 0, binding = 0, std140) uniform FrameConstants
{
    vec4 view;        // xy: size in pixels, z: pixels per world unit, w: screen pixels per world unit
    vec4 rect;        // xy: world position of the upper left corner, zw: jitter of the rays in pixels
    uvec4 counts;     // x: number of objects, y: number of connections, z: number of triangles
    vec4 tissue;      // x: 1 close up, 0 zoomed out, y: visibility of the cell details, z: world size of a pixel, w: visibility of the tissue
    vec4 parameters;  // x: scale of the background color, y: 1 for anti-aliasing within the frame, z: weight of the frame in the average with
                      // the previous frames, 1 if there is no average, w: visibility of the structure of the solids
    vec4 gasGrid;     // xy: world position of the first node of the gas grid, z: distance of the nodes, w: standard deviation of the blur in nodes
    ivec4 gasSize;    // xy: number of nodes of the gas grid, z: blur radius in nodes, w: number of fluid particles
    vec4 lighting;    // x: strength of the light that everything that shines casts on its surroundings, y: strength of the light in the gas,
                      // z: distance of the nodes of the source light grid, w: width of the gas grid outside the view
    vec4 world;        // xy: size of the world, z: 1 for borderless rendering, w: time step of the animations of the food
    vec4 shadowGrid;  // xy: world position of the first node of the shadow grid, z: distance of the nodes, w: standard deviation of the blur in
                      // nodes
    ivec4 shadowGridSize;  // xy: number of nodes of the shadow grid, z: blur radius in nodes
    ivec4 numSourceLights;  // x: number of source lights, zw: number of nodes of the source light grid
    vec4 sceneGrid;      // x: size of the slots of the scene grid in world units
    uvec4 sceneGridSize;  // xy: number of slots of the scene grid, z: maximum number of its entries
    SourceLight sourceLights[MaxSourceLights];
} frame;

#ifdef HARDWARE_RAY_TRACING
layout(set = 0, binding = 1) uniform accelerationStructureEXT scene;
#endif
layout(set = 0, binding = 2, std430) readonly buffer ObjectBuffer { ObjectVertex objects[]; };
layout(set = 0, binding = 3, std430) readonly buffer LineIndexBuffer { uint lineIndices[]; };
layout(set = 0, binding = 4, std430) readonly buffer TriangleIndexBuffer { uint triangleIndices[]; };
layout(set = 0, binding = 5, std430) buffer SphereBuffer { Sphere spheres[]; };
layout(set = 0, binding = 6, std430) buffer SphereAabbBuffer { Aabb sphereAabbs[]; };
layout(set = 0, binding = 7, std430) buffer CapsuleAabbBuffer { Aabb capsuleAabbs[]; };
layout(set = 0, binding = 8, std430) buffer TriangleAabbBuffer { Aabb triangleAabbs[]; };
layout(set = 0, binding = 9, rgba16f) uniform image2D sceneColor;
layout(set = 0, binding = 10, rgba16f) uniform image2D antiAliased;
layout(set = 0, binding = 11) uniform sampler2D previousAntiAliased;
layout(set = 0, binding = 12) uniform sampler2D groundTexture;
layout(set = 0, binding = 13) uniform sampler2D gasSampler;
layout(set = 0, binding = 14) uniform sampler2D sceneColorSampler;
layout(set = 0, binding = 15, std430) readonly buffer FluidParticleBuffer { FluidParticle fluidParticles[]; };
layout(set = 0, binding = 16, std430) buffer GasAccumulationBuffer { uint gasAccumulation[]; };
layout(set = 0, binding = 17, std430) buffer GasIntermediateBuffer { vec4 gasIntermediate[]; };
layout(set = 0, binding = 18, rgba16f) uniform image2D gasImage;
layout(set = 0, binding = 19) uniform sampler2D energyParticleTexture;
layout(set = 0, binding = 20, std430) buffer LightFieldAccumulationBuffer { uint lightFieldAccumulation[]; };
layout(set = 0, binding = 21, rgba16f) uniform image2D gasIrradianceImage;
layout(set = 0, binding = 22) uniform sampler2D gasIrradianceSampler;
layout(set = 0, binding = 23, std430) readonly buffer ShadowGridNodeBuffer { ShadowGridNode shadowGridNodes[]; };
layout(set = 0, binding = 24, rgba16f) uniform image2D shadowGridImage;
layout(set = 0, binding = 25) uniform sampler2D shadowGridSampler;
layout(set = 0, binding = 26, std430) buffer ShadowCasterBuffer { vec4 shadowCasters[]; };
layout(set = 0, binding = 27, std430) buffer OcclusionAccumulationBuffer { uint occlusionAccumulation[]; };
layout(set = 0, binding = 28, rgba16f) uniform image2D occlusionImage;
layout(set = 0, binding = 29) uniform sampler2D occlusionSampler;
layout(set = 0, binding = 30, std430) buffer SceneGridCounterBuffer { uint sceneGridCounters[]; };
layout(set = 0, binding = 31, std430) buffer SceneGridStartBuffer { uint sceneGridStarts[]; };
layout(set = 0, binding = 32, std430) buffer SceneGridEntryBuffer { uvec2 sceneGridEntries[]; };
layout(set = 0, binding = 33, rgba16f) uniform image2D lightFieldImage;
layout(set = 0, binding = 34) uniform sampler2D lightFieldSampler;
layout(set = 0, binding = 35, rgba16f) uniform image2D lightCascadeImage0;
layout(set = 0, binding = 36) uniform sampler2D lightCascadeSampler0;
layout(set = 0, binding = 37, rgba16f) uniform image2D lightCascadeImage1;
layout(set = 0, binding = 38) uniform sampler2D lightCascadeSampler1;

//*******************
//* General helpers
//*******************

bool isInView(ivec2 pixel)
{
    return pixel.x >= 0 && pixel.y >= 0 && pixel.x < int(frame.view.x) && pixel.y < int(frame.view.y);
}

// Pixel positions are continuous, the center of the upper left pixel lies at (0.5, 0.5)
vec2 pixelToWorld(vec2 pixelPosition)
{
    return frame.rect.xy + pixelPosition / frame.view.z;
}

vec2 worldToPixel(vec2 world)
{
    return (world - frame.rect.xy) * frame.view.z;
}

// Texture coordinates of the textures of the render graph, whose rows run from the bottom to the top
vec2 worldToGraphTextureCoord(vec2 world)
{
    vec2 coord = worldToPixel(world) / frame.view.xy;
    return vec2(coord.x, 1.0 - coord.y);
}

float luminance(vec3 color)
{
    return dot(color, vec3(0.2126, 0.7152, 0.0722));
}

float maxComponent(vec3 value)
{
    return max(value.x, max(value.y, value.z));
}

float minComponent(vec3 value)
{
    return min(value.x, min(value.y, value.z));
}

float hash(vec2 position)
{
    vec3 mixed = fract(vec3(position.xyx) * 0.1031);
    mixed += dot(mixed, mixed.yzx + 33.33);
    return fract((mixed.x + mixed.y) * mixed.z);
}

float valueNoise(vec2 position)
{
    vec2 cell = floor(position);
    vec2 offset = fract(position);
    vec2 weight = offset * offset * (3.0 - 2.0 * offset);
    return mix(
        mix(hash(cell), hash(cell + vec2(1.0, 0.0)), weight.x), mix(hash(cell + vec2(0.0, 1.0)), hash(cell + vec2(1.0, 1.0)), weight.x), weight.y);
}

// Weight of the corner at the offset when a value is distributed bilinearly to the four corners around a position with the fraction
float getBilinearWeight(vec2 fraction, ivec2 offset)
{
    vec2 axisWeights = mix(1.0 - fraction, fraction, vec2(offset));
    return axisWeights.x * axisWeights.y;
}

int getObjectType(ObjectVertex object)
{
    return (object.state >> 8) & 0xff;
}

bool isRigid(ObjectVertex object)
{
    return ((object.state >> 17) & 1) == 1;
}

// The color of an object scales with its energy, the hue does not
vec3 getHue(vec3 color)
{
    float colorBrightness = maxComponent(color);
    return colorBrightness > 0.02 ? clamp(color / colorBrightness, 0.0, 1.0) : vec3(0.5);
}

// Objects with much energy have colors far above 1, which would outshine their structure
float getBrightness(vec3 color)
{
    float colorBrightness = maxComponent(color);
    return min(colorBrightness, 1.0) + 0.5 * log(max(colorBrightness, 1.0));
}

// The tissue shows the hue of its objects slightly desaturated and absorbs light mainly in the complementary colors
const float TissueSaturation = 0.9;
const float TissueHueTransmission = 0.85;

vec3 getSaturatedHue(vec3 hue)
{
    return mix(vec3(luminance(hue)), hue, TissueSaturation);
}

// Share of each color component that the tissue absorbs
vec3 getAbsorbedShare(vec3 saturatedHue)
{
    return vec3(1.0) - TissueHueTransmission * saturatedHue;
}

//*******************
//* Tissue geometry
//*******************

float getPixelSize()
{
    return frame.tissue.z;
}

float getCloseUpWeight()
{
    return frame.tissue.x;
}

float getSolidDetailVisibility()
{
    return frame.parameters.w;
}

// Ratio of the visible size of a single contribution to the range of its kernel
float getContourFraction(float weight)
{
    return sqrt(1.0 - pow(DensityThreshold / weight, 1.0 / 3.0));
}

// Connected solids appear as smooth areas unless their structure is visible. Their strands are then as wide as their particles, which do not
// add to the density of their strands and polygons, so that the particles do not bulge out of the outlines.
float getSolidSmoothing(Sphere sphere)
{
    return sphere.hueMaterial.w == Material_Solid && sphere.details.z < 0.5 ? 1.0 - getSolidDetailVisibility() : 0.0;
}

float getStrandHalfWidth(float solidSmoothing)
{
    float closeUpHalfWidth = mix(StrandHalfWidth, SolidRadius, solidSmoothing);
    return max(mix(FarStrandHalfWidth, closeUpHalfWidth, getCloseUpWeight()), MinStrandHalfWidthInPixels * getPixelSize());
}

// Zoomed out, connected cells shrink to the width of the strands, while isolated cells and the ends of chains remain dots
float getCellRadius(Sphere sphere)
{
    float farRadius = sphere.details.z > 0.5 ? max(FarDotRadius, MinDotRadiusInPixels * getPixelSize()) : getStrandHalfWidth(0.0);
    float radius = mix(farRadius, max(sphere.centerRadius.w, farRadius), getCloseUpWeight());
    return mix(radius, getStrandHalfWidth(1.0), getSolidSmoothing(sphere));
}

float getCellKernelRadius(Sphere sphere)
{
    return getCellRadius(sphere) / getContourFraction(CellWeight);
}

// The outline of a cell deviates from a circle by up to this range
float getMaxCellKernelRadius(Sphere sphere)
{
    return getCellKernelRadius(sphere) * (1.0 + CellShapeVariation);
}

float getStrandSolidSmoothing(Sphere a, Sphere b)
{
    return min(getSolidSmoothing(a), getSolidSmoothing(b));
}

float getStrandKernelRadius(float solidSmoothing)
{
    return getStrandHalfWidth(solidSmoothing) / getContourFraction(StrandWeight);
}

float getFillFalloff()
{
    float offset = max(FillOffset * getCloseUpWeight(), MinFillOffsetInPixels * getPixelSize());
    return offset / getContourFraction(FillWeight);
}

void getCapsuleSpheres(uint capsule, out uint sphereA, out uint sphereB)
{
    sphereA = lineIndices[2u * capsule];
    sphereB = lineIndices[2u * capsule + 1u];
}

void getTriangleSpheres(uint triangle, out uint sphereA, out uint sphereB, out uint sphereC)
{
    sphereA = triangleIndices[3u * triangle];
    sphereB = triangleIndices[3u * triangle + 1u];
    sphereC = triangleIndices[3u * triangle + 2u];
}

//*************************
//* Background
//*************************

// The tone mapping of Shaders/FinalMergeFS.h for non-negative colors
vec3 toneMapping(vec3 color)
{
    vec3 mapped = clamp((color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14), 0.0, 1.0);
    return pow(mapped, vec3(1.0 / 1.6));
}

// The background color is meant as the color after the tone mapping, so that empty regions keep their look
vec3 inverseToneMapping(vec3 color)
{
    vec3 mapped = min(pow(clamp(color, 0.0, 1.0), vec3(1.6)), vec3(0.98));
    vec3 qa = mapped * 2.43 - 2.51;
    vec3 qb = mapped * 0.59 - 0.03;
    vec3 qc = mapped * 0.14;
    return (-qb - sqrt(max(qb * qb - 4.0 * qa * qc, vec3(0.0)))) / (2.0 * qa);
}

vec3 getBackgroundRadiance(vec2 world)
{
    return inverseToneMapping(texture(groundTexture, worldToGraphTextureCoord(world)).rgb) * frame.parameters.x;
}

)"
                                                R"(
//*******************************
//* Gas of the fluid particles
//*******************************

// The fluids accumulate fixed point sums at the nodes of the gas grid, which are blurred into the gas image. The GasAccumulationStride sums per
// node are the number of fluids and their color sum.
const float GasFixedPointScale = 1024.0;

// The objects and the energy particles add their emission and their extinction to the LightFieldStride sums per node of the light field, see
// Shaders/RayTracingLightFieldCS.h
const float LightFieldFixedPointScale = 1024.0;

bool isFluid(FluidParticle particle)
{
    return particle.pos[2] >= 0.5;
}

uint getGasNodeIndex(ivec2 node)
{
    return uint(node.y * frame.gasSize.x + node.x);
}

// Fast linear sampling within a region of a texture, which starts at the given texel and has the given size in texels
vec4 sampleRegionLinear(sampler2D image, vec2 texel, vec2 regionStart, vec2 regionSize, vec2 imageSize)
{
    return texture(image, (regionStart + clamp(texel, vec2(0.5), regionSize - 0.5)) / imageSize);
}

// Smooth sampling with a cubic B-spline, which avoids the kinks of the linear interpolation of coarse grids. Four linear samples combine the
// sixteen weights.
vec4 sampleRegionCubic(sampler2D image, vec2 texel, vec2 regionStart, vec2 regionSize, vec2 imageSize)
{
    vec2 coord = texel - 0.5;
    vec2 index = floor(coord);
    vec2 fraction = coord - index;
    vec2 inverse = 1.0 - fraction;
    vec2 weight0 = inverse * inverse * inverse / 6.0;
    vec2 weight1 = (4.0 - 6.0 * fraction * fraction + 3.0 * fraction * fraction * fraction) / 6.0;
    vec2 weight3 = fraction * fraction * fraction / 6.0;
    vec2 weight2 = 1.0 - weight0 - weight1 - weight3;
    vec2 lowerWeight = weight0 + weight1;
    vec2 upperWeight = weight2 + weight3;
    vec2 lowerTexel = index - 0.5 + weight1 / lowerWeight;
    vec2 upperTexel = index + 1.5 + weight3 / upperWeight;
    return lowerWeight.y * (lowerWeight.x * sampleRegionLinear(image, vec2(lowerTexel.x, lowerTexel.y), regionStart, regionSize, imageSize)
                            + upperWeight.x * sampleRegionLinear(image, vec2(upperTexel.x, lowerTexel.y), regionStart, regionSize, imageSize))
        + upperWeight.y * (lowerWeight.x * sampleRegionLinear(image, vec2(lowerTexel.x, upperTexel.y), regionStart, regionSize, imageSize)
                           + upperWeight.x * sampleRegionLinear(image, vec2(upperTexel.x, upperTexel.y), regionStart, regionSize, imageSize));
}

vec2 getGasTexel(vec2 world)
{
    return (world - frame.gasGrid.xy) / frame.gasGrid.z + 0.5;
}

// Color sum and number of the fluids per area, fast sampling for the many samples along the paths to the lights
vec4 sampleGas(vec2 world)
{
    return sampleRegionLinear(gasSampler, getGasTexel(world), vec2(0.0), vec2(frame.gasSize.xy), vec2(GasImageSize));
}

// Smooth sampling for the visible gas
vec4 sampleGasSmooth(vec2 world)
{
    return sampleRegionCubic(gasSampler, getGasTexel(world), vec2(0.0), vec2(frame.gasSize.xy), vec2(GasImageSize));
}

void addToLightField(vec2 position, vec3 emission, float extinction)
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
        vec4 value = vec4(emission, extinction) * (getBilinearWeight(fraction, offset) * LightFieldFixedPointScale) + 0.5;
        uint entry = getGasNodeIndex(target) * LightFieldStride;
        atomicAdd(lightFieldAccumulation[entry], uint(value.r));
        atomicAdd(lightFieldAccumulation[entry + 1u], uint(value.g));
        atomicAdd(lightFieldAccumulation[entry + 2u], uint(value.b));
        atomicAdd(lightFieldAccumulation[entry + 3u], uint(value.a));
    }
}

// The irradiance image holds side by side the light of everything that shines, the light of the radiation sources and the direction from which
// the first one comes
vec4 sampleIrradiance(vec2 world, float regionStart, float nodeDistance, ivec2 numNodes)
{
    vec2 texel = (world - frame.gasGrid.xy) / nodeDistance + 0.5;
    vec2 imageSize = vec2(3 * GasIrradianceImageSize, GasIrradianceImageSize);
    return sampleRegionCubic(gasIrradianceSampler, texel, vec2(regionStart, 0.0), vec2(numNodes), imageSize);
}

// The light of everything that shines is not computed at the strength 0
bool isGlobalLightActive()
{
    return frame.lighting.x > 0.0;
}

// Light of everything that shines, averaged over all directions
vec3 sampleGlobalLight(vec2 world)
{
    if (!isGlobalLightActive()) {
        return vec3(0.0);
    }
    return frame.lighting.x * max(sampleIrradiance(world, 0.0, frame.gasGrid.z, frame.gasSize.xy).rgb, vec3(0.0));
}

// Points to where most of this light comes from, its length is the luminance that arrives from there in excess of the opposite direction
vec2 sampleGlobalLightDirection(vec2 world)
{
    if (!isGlobalLightActive()) {
        return vec2(0.0);
    }
    return frame.lighting.x * sampleIrradiance(world, float(2 * GasIrradianceImageSize), frame.gasGrid.z, frame.gasSize.xy).xy;
}
)"
                                                R"(
//*******************************
//* Light of the radiation sources
//*******************************

const float GasExtinction = 0.2;

// Light passing through tissue takes on its color, solids block it
const float TissueExtinction = 6.0;
const float SolidExtinction = 8.0;

vec3 getAbsorption(Sphere sphere)
{
    if (sphere.hueMaterial.w == Material_Solid) {
        return vec3(SolidExtinction);
    }
    return TissueExtinction * getAbsorbedShare(getSaturatedHue(sphere.hueMaterial.rgb));
}

// The capsules and the triangles cast their shadows with the positions of their spheres and the sum of their absorptions, which are kept
// together in the buffer of the shadow casters: two entries per capsule followed by three per triangle
uint getCapsuleShadowEntry(uint capsule)
{
    return 2u * capsule;
}

uint getTriangleShadowEntry(uint triangle)
{
    return 2u * frame.counts.y + 3u * triangle;
}

// The shadow rays to the radiation sources stand for beams that lead from the parts of a node of the source light grid to the parts of the
// shining area side by side, see Shaders/RayTracingGasIrradianceCS.h. At least this many rays start from a node.
const int NodeRayStarts = 4;

// In their near part, the beams may be as wide as the parts of a node, but at least half a world unit, so that large areas need not too many
// rays when zoomed in
const float MinBeamWidthLimit = 0.5;

float getSourceLightNodeDistance()
{
    return frame.lighting.z;
}

float getMaxBeamWidth()
{
    return max(sqrt(2.0) * getSourceLightNodeDistance() / float(NodeRayStarts), MinBeamWidthLimit);
}

bool isSourceLightActive()
{
    return frame.numSourceLights.x > 0;
}

bool isCircular(SourceLight light)
{
    return light.centerRangeShape.w < 0.5;
}

vec2 getClosestSourcePoint(SourceLight light, vec2 position)
{
    vec2 center = light.centerRangeShape.xy;
    vec2 offset = position - center;
    if (isCircular(light)) {
        float distance = length(offset);
        return distance > light.extent.x ? center + offset * (light.extent.x / distance) : position;
    }
    return center + clamp(offset, -light.extent.xy, light.extent.xy);
}

// Center of the periodic copy of a source next to the position
vec2 getNearestSourceCenter(SourceLight light, vec2 position)
{
    vec2 world = frame.world.xy;
    return light.centerRangeShape.xy + world * round((position - light.centerRangeShape.xy) / world);
}

// The bounding boxes of the objects are enlarged by half the maximum width of the beams in their near part, so that the beams meet the
// objects next to them, see getNearFade in Shaders/RayTracingGasIrradianceCS.h. Without ray queries, the beams have no near part.
float getShadowBeamMargin()
{
#ifdef HARDWARE_RAY_TRACING
    return isSourceLightActive() ? 0.5 * getMaxBeamWidth() : 0.0;
#else
    return 0.0;
#endif
}

// The objects shade the light by their occlusion: the width of a shadow that blocks the light completely and takes as much of it as the
// object, i.e. the average width of the object over all directions times the share of the light that it absorbs on its average path. Unlike
// the absorption of its area, it does not depend on the width of the beam that passes the object. The shadows treat the objects as convex
// shapes, see Shaders/RayTracingGasIrradianceCS.h. The average width of a convex shape over all directions is its perimeter divided by pi, the
// average length of the paths through it is pi times its area divided by its perimeter.
vec3 getOcclusion(float perimeter, float area, vec3 absorption)
{
    if (perimeter < 1e-4) {
        return vec3(0.0);
    }
    return perimeter / Pi * (1.0 - exp(-absorption * Pi * area / perimeter));
}

// The extracted objects add their occlusion to the nodes of the gas grid, see Shaders/RayTracingPrepareCS.h. The OcclusionStride sums at a
// node are fixed point numbers of the three colors.
const float OcclusionFixedPointScale = 1024.0;

// The occlusion per area at the nodes of the gas grid and of the shadow grid is blurred and downsampled into a pyramid each, see
// Shaders/RayTracingOcclusionCS.h, so that a beam finds the occlusion across its width at the level whose node distance matches it. The
// OcclusionLevels levels of a pyramid lie side by side in the image of its grid: the first level has the nodes of the grid, each following
// level half as many nodes along both axes, stacked to the right of the first level.
vec2 getPyramidImageSize(int gridImageSize)
{
    return vec2(gridImageSize + gridImageSize / 2, gridImageSize);
}

ivec2 getPyramidLevelStart(int gridImageSize, int level)
{
    return level == 0 ? ivec2(0) : ivec2(gridImageSize, gridImageSize - 2 * (gridImageSize >> level));
}

ivec2 getPyramidLevelSize(ivec2 gridSize, int level)
{
    return (gridSize + (1 << level) - 1) >> level;
}

struct OcclusionPyramid
{
    vec2 gridOrigin;
    float nodeDistance;
    ivec2 gridSize;
    int gridImageSize;
};

OcclusionPyramid getGasGridPyramid()
{
    return OcclusionPyramid(frame.gasGrid.xy, frame.gasGrid.z, frame.gasSize.xy, GasImageSize);
}

OcclusionPyramid getShadowGridPyramid()
{
    return OcclusionPyramid(frame.shadowGrid.xy, frame.shadowGrid.z, frame.shadowGridSize.xy, ShadowGridImageSize);
}

// Linear map from world positions to the texels of a level and the texels within the level that linear sampling may use. A node of a level
// lies in the middle of the nodes of the first level that it covers.
struct PyramidLevel
{
    vec2 texelOffset;
    float texelsPerWorldUnit;
    vec2 lowerTexel;
    vec2 upperTexel;
};

PyramidLevel getPyramidLevel(OcclusionPyramid pyramid, int level)
{
    float nodesPerTexel = float(1 << level);
    vec2 start = vec2(getPyramidLevelStart(pyramid.gridImageSize, level));
    vec2 size = vec2(getPyramidLevelSize(pyramid.gridSize, level));
    float texelsPerWorldUnit = 1.0 / (pyramid.nodeDistance * nodesPerTexel);
    return PyramidLevel(start - pyramid.gridOrigin * texelsPerWorldUnit + 0.5 / nodesPerTexel, texelsPerWorldUnit, start + 0.5, start + size - 0.5);
}

vec4 samplePyramidLevel(sampler2D image, OcclusionPyramid pyramid, PyramidLevel level, vec2 world)
{
    vec2 texel = clamp(world * level.texelsPerWorldUnit + level.texelOffset, level.lowerTexel, level.upperTexel);
    return texture(image, texel / getPyramidImageSize(pyramid.gridImageSize));
}

// The light of each source approaches its brightness close to it, see Shaders/RayTracingGasIrradianceCS.h
vec3 getSourceLight(vec2 world)
{
    return max(sampleIrradiance(world, float(GasIrradianceImageSize), getSourceLightNodeDistance(), frame.numSourceLights.zw).rgb, vec3(0.0));
}

// Without borderless rendering, the space outside the world stays dark
bool isInWorld(vec2 world)
{
    return frame.world.z > 0.5 || (all(greaterThanEqual(world, vec2(0.0))) && all(lessThanEqual(world, frame.world.xy)));
}

// The energy particles and the cores of glowing fluids keep the look of the rasterized view
vec3 getEnergyParticleRadiance(vec2 world)
{
    return texture(energyParticleTexture, worldToGraphTextureCoord(world)).rgb;
}
)";
}
