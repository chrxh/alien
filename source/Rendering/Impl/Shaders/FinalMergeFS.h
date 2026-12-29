#pragma once

#include <string_view>

#include <Rendering/Impl/Shaders/SharedFunctions.h>

namespace Shaders
{
    std::string_view const FinalMergeFS = R"(
#version 450
out vec4 FragColor;

in vec2 texCoord;

// The glow fills the part around the center of its texture, see Shaders/GlowSourceFS.h
uniform sampler2D inputTexture1;

// Scene and background
uniform sampler2D inputTexture2;
uniform sampler2D inputTexture3;
uniform float glowWeight;
uniform float sceneWeight;
uniform float brightRegionsWeight;
)" BRIGHT_REGIONS_GLSL R"(
// ACES filmic tone mapping (approximation) for HDR content
vec3 toneMapACES(vec3 color)
{
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return clamp((color * (a * color + b)) / (color * (c * color + d) + e), 0.0, 1.0);
}

vec3 gammaCorrect(vec3 color, float gamma)
{
    return pow(color, vec3(1.0 / gamma));
}

void main()
{
    vec3 glow = texture(inputTexture1, texCoord * 0.5 + 0.25).rgb;
    vec3 scene = texture(inputTexture2, texCoord).rgb;
    vec3 color = glow * glowWeight + scene * sceneWeight + getBrightRegions(scene) * brightRegionsWeight;

    // Negative colors darken the background, see Shaders/RayTracingTissueCS.h. The background is added after the tone mapping, so that it keeps
    // its color and does not glow.
    vec3 foreground = sign(color) * gammaCorrect(toneMapACES(abs(color)), 1.6);
    FragColor = vec4(foreground + texture(inputTexture3, texCoord).rgb, 1.0);
}
)";
}
