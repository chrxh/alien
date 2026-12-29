#pragma once

// GLSL functions that can be concatenated into the sources of several shaders

// Dense regions of a blurred layer form blobs with smooth edges
#define METABALLS_GLSL \
    R"(
float getMetaballCoverage(float density)
{
    const float Threshold = 0.3;
    const float SmoothRange = 0.25;
    return smoothstep(Threshold - SmoothRange, Threshold + SmoothRange, density);
}
)"

// The glow takes its light from the bright regions, see SimulationRenderer.cpp. A soft threshold keeps the brightness continuous there.
#define BRIGHT_REGIONS_GLSL \
    R"(
vec3 getBrightRegions(vec3 color)
{
    return color * smoothstep(0.08, 0.28, dot(color, vec3(1.0)));
}
)"
