#pragma once

#include <string_view>

namespace Shaders
{
    // Lets everything that shines light its surroundings: the glowing gas, the energy particles and the cells with much energy. The light that
    // reaches a node of the gas grid is the average over the rays in all directions through the light field, see
    // Shaders/RayTracingLightFieldCS.h. Radiance cascades trace these rays without random samples: the first cascade traces 4 short rays at each
    // node, each following cascade halves the nodes along both axes, quadruples the rays and their length and continues where the cascade before
    // ends, since distant light needs a finer resolution of the directions but a coarser one of the positions. The cascades are computed from
    // the last to the first, each merges its rays with those of the cascade after it. LIGHT_CASCADE is defined in front of the source.
    std::string_view const RayTracingLightCascadeCS = R"(
// Length of the rays of the first cascade in nodes
const float FirstIntervalLength = 1.5;

// A ray stops once it is blocked
const float MinTransmittance = 0.004;

ivec2 getCascadeSize(int cascade)
{
    return (frame.gasSize.xy + (1 << cascade) - 1) >> cascade;
}

float getIntervalStart(int cascade)
{
    return FirstIntervalLength * float((1 << (2 * cascade)) - 1) / 3.0;
}

// Light that the ray collects between the distances, in the alpha channel the share of the light from behind that passes
vec4 traceInterval(vec2 origin, vec2 direction, float start, float end)
{
    vec4 result = vec4(0.0, 0.0, 0.0, 1.0);
    vec2 lowerBound = frame.gasGrid.xy;
    vec2 upperBound = lowerBound + vec2(frame.gasSize.xy - 1) * frame.gasGrid.z;
    vec2 inverse = 1.0 / direction;
    vec2 t0 = (lowerBound - origin) * inverse;
    vec2 t1 = (upperBound - origin) * inverse;
    vec2 nearest = min(t0, t1);
    vec2 farthest = max(t0, t1);
    float enter = max(start, max(nearest.x, nearest.y));
    float exit = min(end, min(farthest.x, farthest.y));
    if (exit <= enter) {
        return result;
    }

    // Distant objects are sampled at a coarser level, which makes their shadows softer
    int level = clamp(LIGHT_CASCADE - 1, 0, LightFieldLevels - 1);
    OcclusionPyramid pyramid = getGasGridPyramid();
    PyramidLevel pyramidLevel = getPyramidLevel(pyramid, level);
    int numSteps = max(int(ceil((exit - enter) * pyramidLevel.texelsPerWorldUnit)), 1);
    float stepLength = (exit - enter) / float(numSteps);
    for (int i = 0; i < numSteps; ++i) {
        vec4 field = samplePyramidLevel(lightFieldSampler, pyramid, pyramidLevel, origin + direction * (enter + stepLength * (float(i) + 0.5)));
        float opticalDepth = field.a * stepLength;
        float transmittance = exp(-opticalDepth);

        // The light emitted along the step is blocked by the rest of the step itself
        float emittingLength = opticalDepth > 1e-3 ? (1.0 - transmittance) / field.a : stepLength;
        result.rgb += result.a * emittingLength * field.rgb;
        result.a *= transmittance;
        if (result.a < MinTransmittance) {
            result.a = 0.0;
            break;
        }
    }
    return result;
}

#ifndef LAST_CASCADE
// The next cascade holds a block of nodes for each ray of this cascade with the average of the four rays that continue it
vec3 sampleNextCascade(vec2 node, int ray)
{
    int next = LIGHT_CASCADE + 1;
    ivec2 size = getCascadeSize(next);
    ivec2 block = ivec2(ray & ((1 << next) - 1), ray >> next);
    vec2 texel = (node + 0.5) * 0.5;
    return sampleRegionLinear(NEXT_CASCADE, texel, vec2(block * size), vec2(size), vec2(GasImageSize)).rgb;
}
#endif

#if LIGHT_CASCADE == 0
void storeResult(ivec2 texel, vec3 light, vec2 flux)
{
    imageStore(gasIrradianceImage, texel, vec4(light, 1.0));
    imageStore(gasIrradianceImage, texel + ivec2(2 * GasIrradianceImageSize, 0), vec4(flux, 0.0, 1.0));
}
#else
void storeResult(ivec2 texel, vec3 light, vec2 flux)
{
    imageStore(CASCADE_IMAGE, texel, vec4(light, 1.0));
}
#endif

void main()
{
    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = getCascadeSize(LIGHT_CASCADE);
    ivec2 block = texel / size;
    int blocksPerAxis = 1 << LIGHT_CASCADE;
    if (any(greaterThanEqual(block, ivec2(blocksPerAxis)))) {
        return;
    }
    ivec2 node = texel - block * size;
    vec2 position = frame.gasGrid.xy + ((vec2(node) + 0.5) * float(blocksPerAxis) - 0.5) * frame.gasGrid.z;
    int numRays = 4 << (2 * LIGHT_CASCADE);
    int firstRay = 4 * (block.y * blocksPerAxis + block.x);
    float start = getIntervalStart(LIGHT_CASCADE) * frame.gasGrid.z;
    float end = getIntervalStart(LIGHT_CASCADE + 1) * frame.gasGrid.z;
    vec3 sum = vec3(0.0);
    vec2 flux = vec2(0.0);
    for (int i = 0; i < 4; ++i) {
        int ray = firstRay + i;
        float angle = 2.0 * Pi * (float(ray) + 0.5) / float(numRays);
        vec2 direction = vec2(cos(angle), sin(angle));
        vec4 radiance = traceInterval(position, direction, start, end);
#ifndef LAST_CASCADE
        radiance.rgb += radiance.a * sampleNextCascade(vec2(node), ray);
#endif
        sum += radiance.rgb;
        flux += luminance(radiance.rgb) * direction;
    }
    storeResult(texel, sum * 0.25, flux * 0.25);
}
)";
}
