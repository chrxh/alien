#pragma once

#include <string_view>

#include <Rendering/Impl/Shaders/SharedFunctions.h>

namespace Shaders
{
    std::string_view const FluidMergeFS = R"(
#version 450
out vec4 FragColor;

in vec2 texCoord;

// The clouds and the cores of one or two layers of particles, optionally followed by the objects
uniform sampler2D inputTexture1;
uniform sampler2D inputTexture2;
uniform sampler2D inputTexture3;
uniform sampler2D inputTexture4;
uniform sampler2D inputTexture5;
uniform int numTextures;
uniform vec2 viewportSize;
uniform float zoom;
uniform float renderScale;
uniform float objectGain;

// The objects still have to be turned into metaballs
uniform bool objectMetaballs;

const vec2 UpperLeftTexCoord = vec2(0.0, 1.0);
const float CloudBrightness = 0.8;

// Zoomed out very far, the particles become darker
const float DimmingStrength = 8.0;
)" METABALLS_GLSL R"(
vec3 applyMetaballs(vec3 color, float weight)
{
    return color * getMetaballCoverage((color.r + color.g + color.b) * weight);
}

vec3 mergeLayer(vec3 clouds, vec3 cores)
{
    return max(applyMetaballs(clouds, 1.0) * CloudBrightness, cores);
}

void main()
{
    // The clouds have half the resolution, rounded up, and start in the upper left corner
    vec2 cloudTexCoord = UpperLeftTexCoord + (texCoord - UpperLeftTexCoord) * viewportSize / (ceil(viewportSize * 0.5) * 2.0);

    vec3 color = mergeLayer(texture(inputTexture1, cloudTexCoord).rgb, texture(inputTexture2, texCoord).rgb);
    if (numTextures >= 4) {
        color += mergeLayer(texture(inputTexture3, cloudTexCoord).rgb, texture(inputTexture4, texCoord).rgb);
    }
    color *= min(1.0, zoom / renderScale * DimmingStrength);
    if (numTextures >= 5) {
        vec4 objects = texture(inputTexture5, texCoord);
        color += (objectMetaballs ? applyMetaballs(objects.rgb, objects.a) : objects.rgb) * objectGain;
    }
    FragColor = vec4(color, 1.0);
}
)";
}
