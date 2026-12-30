#pragma once

#include <string_view>

#include <Rendering/Impl/Shaders/SharedFunctions.h>

namespace Shaders
{
    // Merges the ray tracing and the rasterized objects, which replace the tissue when zoomed out. Like the tissue, the rasterized objects
    // absorb the background in high dynamic range and scatter the light of the radiation sources and of everything that shines. The absorption
    // in the output of the ray tracing is therefore decoded, combined with the one of the rasterized objects and encoded again, see
    // getForeground in Shaders/RayTracingTissueCS.h.
    std::string_view const RayTracingMergeFS = R"(
#version 450
out vec4 FragColor;

in vec2 texCoord;

uniform sampler2D rayTracingTexture;

// Light of everything that shines at the nodes of the gas grid, the coordinates of its texels result from those of the picture
uniform sampler2D globalLightTexture;
uniform vec2 globalLightStart;
uniform vec2 globalLightExtent;
uniform vec2 globalLightTextureSize;
uniform float globalLightStrength;

// Ground and rasterized objects
uniform sampler2D inputTexture1;
uniform sampler2D inputTexture3;
uniform vec2 viewportSize;
uniform vec2 worldSize;
uniform float zoom;
uniform bool borderlessRendering;
uniform float objectGain;
uniform float tissueVisibility;
uniform float backgroundScale;

// The objects still have to be turned into metaballs
uniform bool objectMetaballs;

const float ObjectGlobalLight = 0.9;
const float GlobalLightLimit = 0.8;

)" METABALLS_GLSL R"(
// Brightness of the rasterized objects above which they cover the background completely
const float CoverageBrightness = 0.3;

// The rasterized objects shine like the tissue, so that the colors do not change when zooming. Brighter objects would also shift the hues
// in the tone mapping.
const float ObjectBrightness = 0.88;

// The absorption of the tissue, see Shaders/RayTracingTissueCS.h
const float Saturation = 0.9;
const float Absorption = 2.2;

// The tone mapping of Shaders/RayTracingCommonCS.h
vec3 toneMapping(vec3 color)
{
    vec3 mapped = clamp((color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14), 0.0, 1.0);
    return pow(mapped, vec3(1.0 / 1.6));
}

vec3 inverseToneMapping(vec3 color)
{
    vec3 mapped = min(pow(clamp(color, 0.0, 1.0), vec3(1.6)), vec3(0.98));
    vec3 qa = mapped * 2.43 - 2.51;
    vec3 qb = mapped * 0.59 - 0.03;
    vec3 qc = mapped * 0.14;
    return (-qb - sqrt(max(qb * qb - 4.0 * qa * qc, vec3(0.0)))) / (2.0 * qa);
}

// The background is added after the tone mapping, so an absorption is encoded such that adding the background yields the tone mapped
// absorbed background. The light and the background are given in the scale of the bloom.
vec3 encodeAbsorption(vec3 light, vec3 background)
{
    vec3 darkening = toneMapping(background) - toneMapping(max(background + light, vec3(0.0)));
    return mix(-inverseToneMapping(darkening), light, step(vec3(0.0), light));
}

vec3 decodeAbsorption(vec3 light, vec3 background)
{
    vec3 absorption = inverseToneMapping(toneMapping(background) - toneMapping(max(-light, vec3(0.0)))) - background;
    return mix(absorption, light, step(vec3(0.0), light));
}

void main()
{
    // The rows of the ray traced picture run from the top to the bottom. Its first period is repeated in a borderless world, see
    // Shaders/ModuloCopyFS.h.
    vec2 rayTracingTexCoord = vec2(texCoord.x, 1.0 - texCoord.y);
    if (borderlessRendering) {
        vec2 period = worldSize * zoom / viewportSize;
        rayTracingTexCoord -= period * floor(rayTracingTexCoord / period);
    }
    vec4 rayTracingOutput = texture(rayTracingTexture, rayTracingTexCoord);

    vec3 objects = vec3(0.0);
    if (tissueVisibility < 1.0) {
        vec4 objectColor = texture(inputTexture3, texCoord);
        objects = objectColor.rgb * (objectMetaballs ? getMetaballCoverage(objectColor.a) : 1.0) * objectGain;
    }
    float brightness = max(objects.r, max(objects.g, objects.b));
    if (brightness <= 0.0) {
        FragColor = vec4(rayTracingOutput.rgb, 1.0);
        return;
    }

    float bloomScale = 1.0 / backgroundScale;
    vec3 background = inverseToneMapping(texture(inputTexture1, vec2(rayTracingTexCoord.x, 1.0 - rayTracingTexCoord.y)).rgb);
    vec3 rayTracing = decodeAbsorption(rayTracingOutput.rgb * bloomScale, background);
    vec3 hue = objects / max(brightness, 1e-4);
    vec3 color = mix(vec3(dot(hue, vec3(0.2126, 0.7152, 0.0722))), hue, Saturation);
    vec3 transmittance = exp(-Absorption * (vec3(1.0) - color * 0.85));
    float coverage = clamp(brightness / CoverageBrightness, 0.0, 1.0);

    // The ray tracing passes on the strength of the light of the radiation sources that the tissue scatters in its alpha channel
    vec3 sourceLight = coverage * color * rayTracingOutput.a;
    vec2 globalLightTexel = globalLightStart + rayTracingTexCoord * globalLightExtent;
    vec3 globalLight =
        globalLightStrength > 0.0 ? globalLightStrength * texture(globalLightTexture, globalLightTexel / globalLightTextureSize).rgb : vec3(0.0);
    globalLight *= coverage * color * ObjectGlobalLight / (1.0 + max(globalLight.r, max(globalLight.g, globalLight.b)) / GlobalLightLimit);
    vec3 objectLight = (objects * ObjectBrightness + sourceLight + globalLight) * bloomScale - background * coverage * (vec3(1.0) - transmittance);

    vec3 light = rayTracing + objectLight * (1.0 - tissueVisibility);
    FragColor = vec4(encodeAbsorption(light, background) * backgroundScale, 1.0);
}
)";
}
