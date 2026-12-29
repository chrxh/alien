#pragma once

#include <string_view>

#include <Rendering/Impl/Shaders/SharedFunctions.h>

namespace Shaders
{
    std::string_view const GlowSourceFS = R"(
#version 450
out vec4 FragColor;

in vec2 texCoord;

uniform sampler2D inputTexture1;
uniform vec2 viewportSize;

// The target has half the size of the input, whose bright regions fill the part around its center at a quarter of their size. Each texel thus
// averages 4 x 4 texels of the input, so that small bright objects do not flicker when they move.
)" BRIGHT_REGIONS_GLSL R"(
void main()
{
    vec2 inputTexCoord = texCoord * 2.0 - 0.5;
    if (any(lessThan(inputTexCoord, vec2(0.0))) || any(greaterThan(inputTexCoord, vec2(1.0)))) {
        FragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    vec2 inputTexelSize = 0.5 / viewportSize;
    vec3 sum = vec3(0.0);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            vec2 offset = (vec2(x, y) - 1.5) * inputTexelSize;
            sum += getBrightRegions(texture(inputTexture1, inputTexCoord + offset).rgb);
        }
    }
    FragColor = vec4(sum / 16.0, 1.0);
}
)";
}
