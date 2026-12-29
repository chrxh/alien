#pragma once

#include <string_view>

namespace Shaders
{
    std::string_view const DeNoiseFS = R"(
#version 450
out vec4 FragColor;

in vec2 texCoord;

uniform sampler2D inputTexture1;
uniform vec2 viewportSize;

void main()
{
    // The linear lookup between four texels averages them
    FragColor = texture(inputTexture1, texCoord + 0.5 / viewportSize);
}
)";
}
