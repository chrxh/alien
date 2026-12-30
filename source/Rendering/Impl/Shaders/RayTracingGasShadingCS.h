#pragma once

#include <string_view>

namespace Shaders
{
    // Shows the fluids as a glowing nebula. Each fluid contributes as much light as its soft disk in the rasterized view and the clouds take
    // the outline of the rasterized fluids, so that brightness and shapes match the rasterized view at every zoom level. Thin gas glows in
    // saturated colors, dense gas towards warm white, and the edges of the clouds glow brighter. The gas also scatters the light of
    // everything that shines around it, see Shaders/RayTracingLightCascadeCS.h, and the light of the radiation sources, see
    // Shaders/RayTracingGasIrradianceCS.h. A faint haze everywhere scatters this light as well, so that it appears as a glow around the lamps
    // and as columns of light and shadow in empty space.
    std::string_view const RayTracingGasShadingCS = R"(
// Light of a fluid in the rasterized view: a soft disk of radius 7.5 with a peak of 0.15
const float RasterDiskIntegral = 7.95;
const float RasterCloudFactor = 0.8;
const float RasterThresholdLow = 0.05;
const float RasterThresholdHigh = 0.55;

const float NebulaSaturation = 1.8;
const float NebulaMaxLuminanceGain = 1.3;
const vec3 NebulaCoreColor = vec3(1.0, 0.88, 0.75);
const float NebulaCoreWeight = 0.75;
const float NebulaCoreStart = 2.0;
const float NebulaCoreEnd = 8.0;
const float NebulaEdgeGlow = 1.5;

const float GasScattering = 0.6;
const float LightTint = 0.5;
const float GasLightLimit = 0.25;
const float HazeScattering = 0.45;
const float GlobalHazeScattering = 1.0;
const float GlobalHazeContrast = 1.5;
const float GlobalHazeLimit = 0.7;

// Light is limited softly, so that weak light stays unchanged
vec3 limitLight(vec3 light, float limit)
{
    float level = luminance(light) / limit;
    return light / sqrt(1.0 + level * level);
}

// Weak light vanishes in the haze and strong light is limited, so that the surroundings of a lamp stand out from the dark
vec3 getHazeLight(vec3 globalLight)
{
    float level = maxComponent(globalLight);
    return globalLight * (GlobalHazeScattering * level / ((level + GlobalHazeContrast) * (1.0 + GlobalHazeScattering * level / GlobalHazeLimit)));
}

float getThickness(vec2 position)
{
    vec4 clouds = sampleGasSmooth(position);
    return RasterDiskIntegral * max(clouds.r + clouds.g + clouds.b, 0.0);
}

// Gradient of the logarithmic thickness, which is high at the edges of the clouds
vec2 getThicknessGradient(vec2 position)
{
    float offset = max(frame.gasGrid.z, 0.5);
    float right = log(1.0 + getThickness(position + vec2(offset, 0.0)));
    float left = log(1.0 + getThickness(position - vec2(offset, 0.0)));
    float lower = log(1.0 + getThickness(position + vec2(0.0, offset)));
    float upper = log(1.0 + getThickness(position - vec2(0.0, offset)));
    return vec2(right - left, lower - upper) / (2.0 * offset);
}

vec3 shadeGas(vec2 position, vec3 background, vec3 sourceLight, vec3 globalLight)
{
    if (isInWorld(position)) {
        background += sourceLight * HazeScattering + getHazeLight(globalLight);
    }
    vec4 clouds = sampleGasSmooth(position);
    float density = max(clouds.a, 0.0);
    if (density < 1e-4) {
        return background;
    }

    // The soft disks of the fluids add up and a threshold cuts the clouds as in the rasterized view, which dims the fluids when zoomed out
    // very far
    vec3 rasterClouds = RasterDiskIntegral * max(clouds.rgb, vec3(0.0));
    float thickness = rasterClouds.r + rasterClouds.g + rasterClouds.b;
    float coverage = smoothstep(RasterThresholdLow, RasterThresholdHigh, thickness);
    float zoomCorrection = min(1.0, 8.0 * frame.view.w);
    float brightness = RasterCloudFactor * maxComponent(rasterClouds) * coverage * zoomCorrection;

    // The saturated colors keep the luminance of the original colors up to a limit, so that the nebula is about as bright as the rasterized
    // fluids without overexposing deep blue
    vec3 color = clouds.rgb / density;
    vec3 hue = color / max(maxComponent(color), 1e-4);
    vec3 saturatedHue = pow(hue, vec3(NebulaSaturation));
    saturatedHue *= min(luminance(hue) / max(luminance(saturatedHue), 1e-4), NebulaMaxLuminanceGain);
    float core = NebulaCoreWeight * smoothstep(NebulaCoreStart, NebulaCoreEnd, thickness);
    vec3 nebulaColor = mix(saturatedHue, NebulaCoreColor, core);
    float edge = coverage > 0.0 ? smoothstep(0.1, 0.5, length(getThicknessGradient(position))) * coverage : 0.0;
    vec3 nebula = brightness * nebulaColor * (1.0 + NebulaEdgeGlow * edge);

    // The light of many cells, for example along chains of cells, would outshine the gas, hence it is limited. The simulation parameter
    // fluid illumination scales the light in the gas.
    float scattering = 1.0 - exp(-GasScattering * density);
    vec3 tint = mix(vec3(1.0), hue, LightTint) * scattering;
    return background + nebula + frame.lighting.y * (limitLight(globalLight * tint, GasLightLimit) + sourceLight * tint);
}
)";
}
