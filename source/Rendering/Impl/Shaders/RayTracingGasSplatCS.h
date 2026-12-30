#pragma once

#include <string_view>

namespace Shaders
{
    // Distributes each fluid bilinearly over the four surrounding nodes of the gas grid, energy particles and the cores of glowing fluids keep
    // the rasterized look. The sums are fixed point numbers, so that the atomic additions give the same result in any order.
    std::string_view const RayTracingGasSplatCS = R"(
// Glowing fluids appear brighter as in the rasterized view
const float GlowBrightening = 3.0;

const float EnergyParticleEmission = 1.0;

void main()
{
    uint index = gl_GlobalInvocationID.x;
    if (index >= uint(frame.gasSize.w)) {
        return;
    }
    FluidParticle particle = fluidParticles[index];
    vec2 position = vec2(particle.pos[0], particle.pos[1]);
    vec3 particleColor = vec3(particle.color[0], particle.color[1], particle.color[2]);
    if (!isFluid(particle)) {
        addToLightField(position, EnergyParticleEmission * particleColor, 0.0);
        return;
    }
    vec2 node = (position - frame.gasGrid.xy) / frame.gasGrid.z;
    ivec2 base = ivec2(floor(node));
    vec2 fraction = node - vec2(base);
    float glow = clamp(particle.glow, 0.0, 1.0);
    vec3 color = particleColor * (1.0 + GlowBrightening * glow);
    for (int i = 0; i < 4; ++i) {
        ivec2 offset = ivec2(i & 1, i >> 1);
        ivec2 target = base + offset;
        if (any(lessThan(target, ivec2(0))) || any(greaterThanEqual(target, frame.gasSize.xy))) {
            continue;
        }
        float weight = getBilinearWeight(fraction, offset) * GasFixedPointScale;
        uint entry = getGasNodeIndex(target) * GasAccumulationStride;
        atomicAdd(gasAccumulation[entry], uint(weight + 0.5));
        atomicAdd(gasAccumulation[entry + 1u], uint(weight * color.r + 0.5));
        atomicAdd(gasAccumulation[entry + 2u], uint(weight * color.g + 0.5));
        atomicAdd(gasAccumulation[entry + 3u], uint(weight * color.b + 0.5));
    }
}
)";
}
