#pragma once

#include <string_view>

#include <Rendering/Impl/Shaders/SharedFunctions.h>

namespace Shaders
{
    std::string_view const MetaballsFS = R"(
#version 450
out vec4 FragColor;

in vec2 texCoord;

uniform sampler2D inputTexture1;
uniform vec2 viewportSize;
uniform float zoom;

// The objects can also be drawn on a target cleared to a transparent black, so that the alpha channel holds their coverage. The density then
// derives from the coverage alone and dim objects keep their brightness.
uniform bool coverageDensity;
)" METABALLS_GLSL R"(
void main()
{
    // Sample the input texture
    vec4 color = texture(inputTexture1, texCoord);
    
    // For metaballs effect, use the luminance/brightness as the density
    // This works even when alpha is 1 by treating bright colors as "dense" areas
    float luminance = color.r + color.g + color.b;//dot(color.rgb, vec3(0.299, 0.587, 0.114));
    
    // Also incorporate alpha for smoother edges from anti-aliasing
    float density = coverageDensity ? color.a : luminance * color.a;
    
    FragColor = vec4(color.rgb * getMetaballCoverage(density), 1.0f);
}
)";
}
