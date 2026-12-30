#pragma once

#include <string_view>

namespace Shaders
{
    // Gaussian blur of the gas grid in two passes. The horizontal pass reads the fixed point sums, the vertical pass writes the sums per area
    // into the gas image. The direction is defined in front of the source.
    std::string_view const RayTracingGasBlurCS = R"(
#ifdef VERTICAL
const ivec2 BlurDirection = ivec2(0, 1);
#else
const ivec2 BlurDirection = ivec2(1, 0);
#endif

vec4 readInput(ivec2 node)
{
#ifdef VERTICAL
    return gasIntermediate[getGasNodeIndex(node)];
#else
    uint entry = getGasNodeIndex(node) * GasAccumulationStride;
    return vec4(
               float(gasAccumulation[entry + 1u]),
               float(gasAccumulation[entry + 2u]),
               float(gasAccumulation[entry + 3u]),
               float(gasAccumulation[entry]))
        / GasFixedPointScale;
#endif
}

void main()
{
    ivec2 node = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(node, frame.gasSize.xy))) {
        return;
    }
    float sigma = max(frame.gasGrid.w, 1e-3);
    vec4 sum = vec4(0.0);
    float weightSum = 0.0;
    int radius = frame.gasSize.z;
    for (int offset = -radius; offset <= radius; ++offset) {
        float weight = exp(-0.5 * float(offset * offset) / (sigma * sigma));
        weightSum += weight;
        ivec2 source = node + BlurDirection * offset;
        if (any(lessThan(source, ivec2(0))) || any(greaterThanEqual(source, frame.gasSize.xy))) {
            continue;
        }
        sum += weight * readInput(source);
    }
#ifdef VERTICAL
    imageStore(gasImage, node, sum / (weightSum * frame.gasGrid.z * frame.gasGrid.z));
#else
    gasIntermediate[getGasNodeIndex(node)] = sum / weightSum;
#endif
}
)";
}
